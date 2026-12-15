"""
adapters/train_gui_diffusion.py: Train Tiny Parallel Discrete Diffusion Planner over Frozen GUI-JEPA.

Discretizes browser actions onto GUI-JEPA's exact 16x10 spatial patch grid:
  - 0..159: click at grid cell (gx, gy)  -> x_norm=(gx+0.5)/16, y_norm=(gy+0.5)/10
  - 160:    scroll_down
  - 161:    scroll_up
  - 162:    STOP (task complete / no-op)
  - 163:    [MASK] token (diffusion mask)

Trains a ~1.9M-param Bidirectional DiscreteDiffusionPlanner on:
  1. All real 1..3-step sub-trajectories from the train split (episodes 0..320) of data/gui_traces.npz
  2. Dyna-JEPA imagined multi-step rollouts inside the frozen GUI-JEPA-P + SADL world model!

At inference, denoises K=16 full 3-step click plans in parallel in 3-4 steps (~2 ms total),
scores all 16 plans in parallel through GUI-JEPA (~0.6 ms), and picks the lowest-energy plan.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.gui_world import build_gui_world_model
from jepa_core.planners import DiscreteDiffusionPlanner

GRID_W, GRID_H = 16, 10
TOK_SCROLL_DOWN = GRID_W * GRID_H      # 160
TOK_SCROLL_UP = GRID_W * GRID_H + 1    # 161
TOK_STOP = GRID_W * GRID_H + 2         # 162
VOCAB_SIZE = GRID_W * GRID_H + 3       # 163


def action_vec_to_token(act: np.ndarray) -> int:
    """Convert [action_type, x_norm, y_norm] -> discrete token in [0..161]."""
    atype = int(round(float(act[0])))
    if atype == 2:
        return TOK_SCROLL_DOWN
    if atype == 3:
        return TOK_SCROLL_UP
    gx = min(max(int(float(act[1]) * GRID_W), 0), GRID_W - 1)
    gy = min(max(int(float(act[2]) * GRID_H), 0), GRID_H - 1)
    return gy * GRID_W + gx


def tokens_to_action_vecs(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Vectorized conversion of discrete tokens (...,) -> (action_vecs (..., 3), is_stop (...,) bool).
    """
    device = tokens.device
    is_stop = tokens == TOK_STOP
    is_sd = tokens == TOK_SCROLL_DOWN
    is_su = tokens == TOK_SCROLL_UP

    clamped = tokens.clamp(0, GRID_W * GRID_H - 1)
    gx = (clamped % GRID_W).float()
    gy = (clamped // GRID_W).float()

    x_norm = (gx + 0.5) / float(GRID_W)
    y_norm = (gy + 0.5) / float(GRID_H)
    atype = torch.zeros_like(x_norm)

    atype = torch.where(is_sd, torch.full_like(atype, 2.0), atype)
    atype = torch.where(is_su, torch.full_like(atype, 3.0), atype)
    x_norm = torch.where(is_sd | is_su, torch.full_like(x_norm, 0.5), x_norm)
    y_norm = torch.where(is_sd | is_su, torch.full_like(y_norm, 0.5), y_norm)

    vecs = torch.stack([atype, x_norm, y_norm], dim=-1)
    return vecs, is_stop


@torch.no_grad()
def score_plans_with_jepa(
    wm,
    z_start: torch.Tensor,
    goal_probs: torch.Tensor,
    plan_tokens: torch.Tensor,
) -> torch.Tensor:
    """
    Roll K parallel H-step discrete plans through frozen GUI-JEPA in one batched pass.
      z_start:     (B, N, D)
      goal_probs:  (B, N, P)
      plan_tokens: (B, K, H) int64
    Returns terminal prototype energies (B, K).
    """
    B, K, H = plan_tokens.shape
    N, D = z_start.shape[1], z_start.shape[2]
    P = goal_probs.shape[2]

    act_vecs, is_stop = tokens_to_action_vecs(plan_tokens)  # (B, K, H, 3), (B, K, H)
    z_cur = z_start.unsqueeze(1).expand(B, K, N, D).reshape(B * K, N, D)
    # Track logits at each step; if STOP, keep previous z/logits unchanged!
    # Start logits from z_start via prototype head
    cur_logits = wm.state_encoder.proto_head(z_cur)

    act_flat = act_vecs.reshape(B * K, H, 3)
    stop_flat = is_stop.reshape(B * K, H)

    for t in range(H):
        z_next, log_next = wm.predict_step(z_cur, act_flat[:, t])
        s_mask = stop_flat[:, t].view(B * K, 1, 1)
        z_cur = torch.where(s_mask, z_cur, z_next)
        cur_logits = torch.where(s_mask, cur_logits, log_next)

    gp_exp = goal_probs.unsqueeze(1).expand(B, K, N, P).reshape(B * K, N, P)
    energies = wm.prototype_energy(cur_logits, gp_exp).reshape(B, K)
    return energies


@torch.no_grad()
def precompute_latents(wm, frames: torch.Tensor, device, batch_size: int = 64):
    """Encode all (N_ep, L+1, 3, 80, 128) frames once with frozen GUI-JEPA."""
    wm.eval()
    N_ep, Lp1 = frames.shape[:2]
    flat = frames.reshape(N_ep * Lp1, *frames.shape[2:])
    z_list = []
    tp_list = []
    for i in range(0, flat.shape[0], batch_size):
        xb = flat[i : i + batch_size].to(device)
        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, _, z, _ = wm.encode(xb)
            tp = wm.encode_target_probs(xb)
        z_list.append(z.float().cpu())
        tp_list.append(tp.float().cpu())
    Z = torch.cat(z_list, dim=0).reshape(N_ep, Lp1, -1, wm.d_model)
    TP = torch.cat(tp_list, dim=0).reshape(N_ep, Lp1, -1, wm.num_prototypes)
    return Z, TP


def build_subtrajectories(Z: torch.Tensor, actions: np.ndarray, changed: np.ndarray, max_h: int = 3):
    """
    Extract all real 1..max_h step sub-trajectories (z_s, z_g, tokens[max_h]) from episodes.
    Drops completely static sub-trajectories where nothing visibly changed.
    """
    N_ep, Lp1 = Z.shape[:2]
    L = Lp1 - 1
    zs_list, zg_list, tok_list = [], [], []
    act_pool = []

    for ep in range(N_ep):
        ep_toks = [action_vec_to_token(actions[ep, t]) for t in range(L)]
        for t in range(L):
            if changed[ep, t]:
                act_pool.append(ep_toks[t])

        for s in range(L):
            for e in range(s + 1, min(L, s + max_h) + 1):
                if not changed[ep, s:e].any():
                    continue
                # Keep only steps that actually changed or lead up to a change
                seq = ep_toks[s:e]
                while len(seq) < max_h:
                    seq.append(TOK_STOP)
                zs_list.append(Z[ep, s])
                zg_list.append(Z[ep, e])
                tok_list.append(seq)

    return (
        torch.stack(zs_list, dim=0),
        torch.stack(zg_list, dim=0),
        torch.tensor(tok_list, dtype=torch.long),
        torch.tensor(act_pool, dtype=torch.long),
    )


def train_gui_diffusion(
    traces_path: str = "data/gui_traces.npz",
    jepa_ckpt: str = "checkpoints/gui_jepa.pt",
    steps: int = 2500,
    batch_size: int = 64,
    lr: float = 4e-4,
    out_ckpt: str = "checkpoints/gui_diffusion_planner.pt",
    out_json: str = "results_gui_diffusion.json",
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(traces_path)
    frames = torch.from_numpy(data["frames"]).float() / 255.0
    actions = data["actions"]
    changed = data["changed"]
    N_ep = frames.shape[0]
    n_tr = int(N_ep * 0.8)  # exact same 320/80 split as train_gui_jepa.py!

    wm = build_gui_world_model(d_model=192, n_heads=6, pred_layers=4, num_prototypes=64, use_sadl=True, sadl_weight=0.15).to(device)
    wm.load_state_dict(torch.load(jepa_ckpt, map_location=device, weights_only=True))
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)

    print("Precomputing frozen GUI-JEPA latents for 400 real browser episodes...", flush=True)
    Z_all, TP_all = precompute_latents(wm, frames, device)

    zs_tr, zg_tr, tok_tr, act_pool = build_subtrajectories(Z_all[:n_tr], actions[:n_tr], changed[:n_tr], max_h=3)
    zs_te, zg_te, tok_te, _ = build_subtrajectories(Z_all[n_tr:], actions[n_tr:], changed[n_tr:], max_h=3)
    # Also keep target probs for held-out test sub-trajectories for JEPA energy evaluation
    tp_te_list = []
    for ep in range(n_tr, N_ep):
        for s in range(3):
            for e in range(s + 1, 4):
                if changed[ep, s:e].any():
                    tp_te_list.append(TP_all[ep, e])
    tp_te = torch.stack(tp_te_list, dim=0)

    print(f"Real changed sub-trajectories: {len(zs_tr)} train | {len(zs_te)} held-out test", flush=True)

    # Move compact latent tensors directly to GPU for ultra-fast training
    zs_tr_g = zs_tr.to(device)
    zg_tr_g = zg_tr.to(device)
    tok_tr_g = tok_tr.to(device)
    z_pool_g = Z_all[:n_tr].reshape(-1, Z_all.shape[2], Z_all.shape[3]).to(device)
    act_pool_g = act_pool.to(device)

    planner = DiscreteDiffusionPlanner(
        d_model=192,
        num_patches=160,
        vocab_size=VOCAB_SIZE,
        max_horizon=3,
        d_plan=192,
        n_layers=4,
        n_heads=6,
    ).to(device)
    n_params = sum(p.numel() for p in planner.parameters())
    print(f"DiscreteDiffusionPlanner: {n_params/1e6:.2f}M params | vocab={VOCAB_SIZE} (+MASK)", flush=True)

    opt = torch.optim.AdamW(planner.parameters(), lr=lr, weight_decay=0.01)

    def lr_lambda(s):
        if s < 100:
            return float(s + 1) / 100.0
        prog = float(s - 100) / float(max(1, steps - 100))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        planner.train()
        half = batch_size // 2

        # 1. Real browser sub-trajectories
        idx_r = torch.randint(0, len(zs_tr_g), (half,), device=device)
        z_s_real = zs_tr_g[idx_r]
        z_g_real = zg_tr_g[idx_r]
        tok_real = tok_tr_g[idx_r]

        # 2. Dyna-JEPA latent imagination rollouts (1..3 steps from real train screens!)
        idx_p = torch.randint(0, len(z_pool_g), (half,), device=device)
        z_s_img = z_pool_g[idx_p]
        lengths = torch.randint(1, 4, (half,), device=device)
        tok_img = torch.full((half, 3), TOK_STOP, dtype=torch.long, device=device)
        rand_acts = act_pool_g[torch.randint(0, len(act_pool_g), (half, 3), device=device)]
        for t in range(3):
            tok_img[:, t] = torch.where(lengths > t, rand_acts[:, t], tok_img[:, t])

        with torch.no_grad():
            act_vecs, is_stop = tokens_to_action_vecs(tok_img)
            z_cur = z_s_img
            with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                for t in range(3):
                    z_nxt, _ = wm.predict_step(z_cur, act_vecs[:, t])
                    z_cur = torch.where(is_stop[:, t].view(half, 1, 1), z_cur, z_nxt)
            z_g_img = z_cur.float()

        z_s_b = torch.cat([z_s_real, z_s_img], dim=0)
        z_g_b = torch.cat([z_g_real, z_g_img], dim=0)
        tok_b = torch.cat([tok_real, tok_img], dim=0)

        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss = planner.training_loss(z_s_b, z_g_b, tok_b)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 500 == 0 or step == steps:
            print(f"  step {step:4d}/{steps} | diff_loss={loss.item():.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    # Evaluate on held-out test sub-trajectories
    planner.eval()
    zs_te_g = zs_te.to(device)
    zg_te_g = zg_te.to(device)
    tp_te_g = tp_te.to(device)
    tok_te_g = tok_te.to(device)

    # Warmup GPU for accurate latency timing
    with torch.no_grad():
        _ = planner.sample(zs_te_g[:1], zg_te_g[:1], horizon=3, num_samples=16, num_steps=3)
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Single-query latency benchmark (realistic live browser usage: B=1, K=16 parallel plans, 3 diffusion steps)
    diff_times = []
    verif_times = []
    for i in range(min(30, len(zs_te_g))):
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts = time.perf_counter()
        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cands = planner.sample(zs_te_g[i : i + 1], zg_te_g[i : i + 1], horizon=3, num_samples=16, num_steps=3)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tv = time.perf_counter()
        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _ = score_plans_with_jepa(wm, zs_te_g[i : i + 1], tp_te_g[i : i + 1], cands)
        if device.type == "cuda":
            torch.cuda.synchronize()
        te_t = time.perf_counter()
        diff_times.append((tv - ts) * 1000.0)
        verif_times.append((te_t - tv) * 1000.0)

    # Quality eval across ALL held-out test sub-trajectories
    with torch.no_grad(), torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        cand_all = planner.sample(zs_te_g, zg_te_g, horizon=3, num_samples=16, num_steps=3, temperature=0.85)
        e_diff = score_plans_with_jepa(wm, zs_te_g, tp_te_g, cand_all)
        best_idx = e_diff.argmin(dim=1)
        best_plans = cand_all[torch.arange(len(zs_te_g), device=device), best_idx]
        e_best = e_diff.min(dim=1).values.mean().item()
        e_greedy = e_diff[:, 0].mean().item()

        # Compare against 16 random plans from click distribution + ground-truth actions
        rand_plans = act_pool_g[torch.randint(0, len(act_pool_g), (len(zs_te_g), 16, 3), device=device)]
        e_rand = score_plans_with_jepa(wm, zs_te_g, tp_te_g, rand_plans).min(dim=1).values.mean().item()
        e_gt = score_plans_with_jepa(wm, zs_te_g, tp_te_g, tok_te_g.unsqueeze(1)).mean().item()

        # Exact first-action match within 1 grid cell (spatial proximity)
        gt0 = tok_te_g[:, 0]
        pr0 = best_plans[:, 0]
        both_click = (gt0 < 160) & (pr0 < 160)
        gx_gt, gy_gt = gt0[both_click] % GRID_W, gt0[both_click] // GRID_W
        gx_pr, gy_pr = pr0[both_click] % GRID_W, pr0[both_click] // GRID_W
        near_hit = (((gx_gt - gx_pr).abs() <= 1) & ((gy_gt - gy_pr).abs() <= 1)).float().mean().item() * 100.0
        exact_hit = (gt0 == pr0).float().mean().item() * 100.0

    Path(out_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(planner.state_dict(), out_ckpt)

    summary = {
        "planner_params": n_params,
        "train_subtrajectories": int(len(zs_tr)),
        "test_subtrajectories": int(len(zs_te)),
        "diffusion_16plans_ms": float(np.mean(diff_times)),
        "jepa_verify_16plans_ms": float(np.mean(verif_times)),
        "total_plan_ms": float(np.mean(diff_times) + np.mean(verif_times)),
        "energy_random16": e_rand,
        "energy_diffusion_greedy": e_greedy,
        "energy_diffusion_jepa16": e_best,
        "energy_ground_truth": e_gt,
        "step0_exact_match_pct": exact_hit,
        "step0_within_1cell_pct": near_hit,
    }
    Path(out_json).write_text(json.dumps(summary, indent=2))
    print("\n=== HELD-OUT DIFFUSION + GUI-JEPA RESULTS ===")
    print(f"  Diffusion (16 parallel 3-step plans, T=3): {summary['diffusion_16plans_ms']:.2f} ms")
    print(f"  JEPA Energy Verification (16 plans):       {summary['jepa_verify_16plans_ms']:.2f} ms")
    print(f"  TOTAL Planning Latency:                    {summary['total_plan_ms']:.2f} ms")
    print(f"  Goal Energy: Random-16={e_rand:.3f} | Diff-Greedy={e_greedy:.3f} | Diff+JEPA-16={e_best:.3f} | GroundTruth={e_gt:.3f}")
    print(f"  Step-0 Action Match: exact={exact_hit:.1f}% | within 1 patch cell={near_hit:.1f}%")
    print(f"  Saved checkpoint -> {out_ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2500)
    args = parser.parse_args()
    train_gui_diffusion(steps=args.steps)
