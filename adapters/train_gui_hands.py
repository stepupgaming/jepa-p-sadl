"""
adapters/train_gui_hands.py: End-to-End Training of 256x160 GUI-JEPA-P + SADL
and English-Commanded Parallel Diffusion Hands (Zero Target Screenshots at Runtime!).

Stage 1 (~80s): Train 256x160 GUI-JEPA-P + SADL on 800 real browser episodes (640 train / 160 test).
Stage 2 (~50s): Precompute frozen JEPA latents and train TextConditionedDiffusionHands
                on paraphrased 1-step & 2-step English commands built from real DOM labels.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.gui_world_v2 import (
    GRID_H,
    GRID_W,
    TOK_STOP,
    VOCAB_SIZE_V2,
    TextConditionedDiffusionHands,
    batch_encode_prompts,
    build_gui_world_model_v2,
    encode_prompt_to_ids,
)

TEMPLATES_1 = [
    "click {a}",
    "open {a}",
    "select {a}",
    "go to {a}",
    "press {a}",
    "{a}",
]

TEMPLATES_2 = [
    "click {a} then {b}",
    "open {a} and click {b}",
    "go to {a}, then select {b}",
    "select {a} then open {b}",
    "click {a}, then {b}",
    "{a} then {b}",
]


def act_to_tok(act: np.ndarray) -> int:
    gx = min(max(int(float(act[1]) * GRID_W), 0), GRID_W - 1)
    gy = min(max(int(float(act[2]) * GRID_H), 0), GRID_H - 1)
    return gy * GRID_W + gx


def tokens_to_vecs_v2(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    is_stop = tokens == TOK_STOP
    clamped = tokens.clamp(0, GRID_W * GRID_H - 1)
    gx = (clamped % GRID_W).float()
    gy = (clamped // GRID_W).float()
    x_norm = (gx + 0.5) / float(GRID_W)
    y_norm = (gy + 0.5) / float(GRID_H)
    atype = torch.zeros_like(x_norm)
    return torch.stack([atype, x_norm, y_norm], dim=-1), is_stop


@torch.no_grad()
def score_plans_v2(wm, z_start: torch.Tensor, goal_probs: torch.Tensor, plan_tokens: torch.Tensor) -> torch.Tensor:
    B, K, H = plan_tokens.shape
    N, D = z_start.shape[1], z_start.shape[2]
    P = goal_probs.shape[2]

    act_vecs, is_stop = tokens_to_vecs_v2(plan_tokens)
    z_cur = z_start.unsqueeze(1).expand(B, K, N, D).reshape(B * K, N, D)
    cur_logits = wm.state_encoder.proto_head(z_cur)

    act_flat = act_vecs.reshape(B * K, H, 3)
    stop_flat = is_stop.reshape(B * K, H)
    for t in range(H):
        z_nxt, log_nxt = wm.predict_step(z_cur, act_flat[:, t])
        sm = stop_flat[:, t].view(B * K, 1, 1)
        z_cur = torch.where(sm, z_cur, z_nxt)
        cur_logits = torch.where(sm, cur_logits, log_nxt)

    gp_exp = goal_probs.unsqueeze(1).expand(B, K, N, P).reshape(B * K, N, P)
    return wm.prototype_energy(cur_logits, gp_exp).reshape(B, K)


def make_cosine_sched(opt, total_steps: int, warmup: int = 100):
    def fn(s):
        if s < warmup:
            return float(s + 1) / float(max(1, warmup))
        prog = float(s - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


@torch.no_grad()
def precompute_latents_v2(wm, frames_u8: np.ndarray, device, batch_size: int = 64):
    wm.eval()
    N, T = frames_u8.shape[:2]
    flat = frames_u8.reshape(N * T, *frames_u8.shape[2:])
    zs, tps = [], []
    for i in range(0, len(flat), batch_size):
        xb = torch.from_numpy(flat[i : i + batch_size]).float().to(device) / 255.0
        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, _, z, _ = wm.encode(xb)
            tp = wm.encode_target_probs(xb)
        zs.append(z.float().cpu())
        tps.append(tp.float().cpu())
    Z = torch.cat(zs, dim=0).reshape(N, T, -1, wm.d_model)
    TP = torch.cat(tps, dim=0).reshape(N, T, -1, wm.num_prototypes)
    return Z, TP


def build_text_dataset(Z: torch.Tensor, TP: torch.Tensor, actions: np.ndarray, labels: np.ndarray, changed: np.ndarray):
    """
    Build all valid 1-step (s=0->1, s=1->2) and 2-step (s=0->2) labeled tasks.
    Returns (z_s, tp_g, tok_seq[2], lbl_pairs[(a, b_or_none)]).
    """
    N = Z.shape[0]
    zs, tpg, toks, pairs = [], [], [], []
    for ep in range(N):
        l0 = str(labels[ep, 0]).strip()
        l1 = str(labels[ep, 1]).strip()
        t0 = act_to_tok(actions[ep, 0])
        t1 = act_to_tok(actions[ep, 1])

        if changed[ep, 0] and l0:
            zs.append(Z[ep, 0])
            tpg.append(TP[ep, 1])
            toks.append([t0, TOK_STOP])
            pairs.append((l0, None))
        if changed[ep, 1] and l1:
            zs.append(Z[ep, 1])
            tpg.append(TP[ep, 2])
            toks.append([t1, TOK_STOP])
            pairs.append((l1, None))
        if changed[ep, 0] and changed[ep, 1] and l0 and l1:
            zs.append(Z[ep, 0])
            tpg.append(TP[ep, 2])
            toks.append([t0, t1])
            pairs.append((l0, l1))

    return torch.stack(zs, 0), torch.stack(tpg, 0), torch.tensor(toks, dtype=torch.long), pairs


def sample_prompt_for_pair(pair: tuple[str, str | None], rng: random.Random, canonical: bool = False) -> str:
    a, b = pair
    if b is None:
        tpl = TEMPLATES_1[0] if canonical else rng.choice(TEMPLATES_1)
        return tpl.format(a=a)
    tpl = TEMPLATES_2[0] if canonical else rng.choice(TEMPLATES_2)
    return tpl.format(a=a, b=b)


def train_all(
    traces_path: str = "data/gui_traces_v2.npz",
    jepa_steps: int = 1600,
    hands_steps: int = 2500,
    batch_size: int = 48,
    skip_jepa: bool = False,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(traces_path)
    frames_u8 = data["frames"]    # (N, 3, 3, 160, 256)
    actions = data["actions"]     # (N, 2, 3)
    labels = data["labels"]       # (N, 2)
    changed = data["changed"]     # (N, 2)
    N = frames_u8.shape[0]
    n_tr = int(N * 0.8)
    print(f"Loaded {N} episodes ({n_tr} train / {N-n_tr} test) at 256x160 | step_chg={changed.mean()*100:.1f}%", flush=True)

    # ---- STAGE 1: Train or Load 256x160 GUI-JEPA-P + SADL ----
    wm = build_gui_world_model_v2(d_model=192, n_heads=6, pred_layers=4, num_prototypes=64, use_sadl=True, sadl_weight=0.15).to(device)
    if skip_jepa and Path("checkpoints/gui_jepa_v2.pt").exists():
        print("\n[Stage 1] Loading existing checkpoints/gui_jepa_v2.pt...", flush=True)
        wm.load_state_dict(torch.load("checkpoints/gui_jepa_v2.pt", map_location=device, weights_only=True))
    else:
        print(f"\n[Stage 1] Training 256x160 GUI-JEPA-P + SADL ({sum(p.numel() for p in wm.parameters())/1e6:.2f}M params)...", flush=True)

        opt_w = torch.optim.AdamW(wm.parameters(), lr=5e-4, weight_decay=0.01)
        sched_w = make_cosine_sched(opt_w, jepa_steps, warmup=100)
        t0 = time.perf_counter()

        for step in range(1, jepa_steps + 1):
            wm.train()
            idx = np.random.randint(0, n_tr, size=batch_size)
            fb = torch.from_numpy(frames_u8[idx]).float().to(device) / 255.0
            ab = torch.from_numpy(actions[idx]).float().to(device)
            lengths = torch.full((batch_size,), fb.shape[1] - 1, dtype=torch.long, device=device)
            noise = torch.randn_like(fb[:, :1]) * 0.03
            f_student = torch.cat([(fb[:, :1] + noise).clamp(0.0, 1.0), fb[:, 1:]], dim=1)

            with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, metrics, _, _ = wm.compute_jepa_loss(f_student, ab, lengths, target_obs_seq=fb)

            opt_w.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
            opt_w.step()
            wm.update_ema()
            sched_w.step()

            if step % 400 == 0 or step == jepa_steps:
                print(
                    f"  JEPA step {step:4d}/{jepa_steps} | roll={metrics['roll']:.3f} | sadl={metrics['sadl']:.3f} | "
                    f"{time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        Path("checkpoints").mkdir(exist_ok=True)
        torch.save(wm.state_dict(), "checkpoints/gui_jepa_v2.pt")
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)

    # Quick held-out 1-step & 2-step retrieval check for 256x160 GUI-JEPA
    print("Precomputing frozen 256x160 JEPA latents...", flush=True)
    Z_all, TP_all = precompute_latents_v2(wm, frames_u8, device)

    with torch.no_grad():
        f_te = torch.from_numpy(frames_u8[n_tr:]).float().to(device) / 255.0
        a_te = torch.from_numpy(actions[n_tr:]).float().to(device)
        M = f_te.shape[0]
        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, _, z0, _ = wm.encode(f_te[:, 0])
            z1, log1 = wm.predict_step(z0, a_te[:, 0])
            z2, log2 = wm.predict_step(z1, a_te[:, 1])
        tp1 = TP_all[n_tr:, 1].to(device)
        tp2 = TP_all[n_tr:, 2].to(device)

        def r_at_1(pred_log, tp):
            lp = F.log_softmax(pred_log.float() / wm.temp_s, dim=-1).reshape(M, -1)
            E = -(lp @ tp.float().reshape(M, -1).T) / 160.0
            ranks = (E < E.diag().unsqueeze(1)).sum(dim=1) + 1
            return (ranks == 1).float().mean().item() * 100.0, (ranks <= 5).float().mean().item() * 100.0

        r1_1, r5_1 = r_at_1(log1, tp1)
        r1_2, r5_2 = r_at_1(log2, tp2)
        print(f"  256x160 GUI-JEPA Held-Out ({M} screens): 1-step R@1={r1_1:.1f}% (R@5={r5_1:.1f}%) | 2-step R@1={r1_2:.1f}% (R@5={r5_2:.1f}%)", flush=True)

    # ---- STAGE 2: Train English-Commanded Parallel Diffusion Hands ----
    zs_tr, tpg_tr, tok_tr, pairs_tr = build_text_dataset(Z_all[:n_tr], TP_all[:n_tr], actions[:n_tr], labels[:n_tr], changed[:n_tr])
    zs_te, tpg_te, tok_te, pairs_te = build_text_dataset(Z_all[n_tr:], TP_all[n_tr:], actions[n_tr:], labels[n_tr:], changed[n_tr:])
    print(f"\n[Stage 2] English-labeled tasks: {len(zs_tr)} train | {len(zs_te)} held-out test", flush=True)

    zs_tr_g, tpg_tr_g, tok_tr_g = zs_tr.to(device), tpg_tr.to(device), tok_tr.to(device)
    hands = TextConditionedDiffusionHands(d_model=192, n_heads=6, num_prototypes=64, max_horizon=2).to(device)
    n_h_params = sum(p.numel() for p in hands.parameters())
    print(f"Training TextConditionedDiffusionHands ({n_h_params/1e6:.2f}M params)...", flush=True)

    opt_h = torch.optim.AdamW(hands.parameters(), lr=4e-4, weight_decay=0.01)
    sched_h = make_cosine_sched(opt_h, hands_steps, warmup=100)
    t1 = time.perf_counter()

    for step in range(1, hands_steps + 1):
        hands.train()
        idx = torch.randint(0, len(zs_tr_g), (64,), device=device)
        idx_cpu = idx.tolist()
        prompts = [sample_prompt_for_pair(pairs_tr[i], rng, canonical=False) for i in idx_cpu]
        p_ids = batch_encode_prompts(prompts, device)

        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss, m = hands.training_loss(zs_tr_g[idx], p_ids, tok_tr_g[idx], tpg_tr_g[idx], temp_s=wm.temp_s)

        opt_h.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(hands.parameters(), 1.0)
        opt_h.step()
        sched_h.step()

        if step % 500 == 0 or step == hands_steps:
            print(
                f"  Hands step {step:4d}/{hands_steps} | diff={m['diff']:.3f} | goal={m['goal']:.3f} | "
                f"{time.perf_counter()-t1:.1f}s",
                flush=True,
            )

    torch.save(hands.state_dict(), "checkpoints/gui_text_hands.pt")

    # Held-out evaluation (ZERO target screenshots — English prompt ONLY!)
    hands.eval()
    zs_te_g, tok_te_g = zs_te.to(device), tok_te.to(device)
    test_prompts = [sample_prompt_for_pair(p, rng, canonical=True) for p in pairs_te]
    p_te_ids = batch_encode_prompts(test_prompts, device)

    with torch.no_grad(), torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        cands, gprobs_hat = hands.sample_plans(zs_te_g, p_te_ids, num_samples=8, num_steps=3, temperature=0.7)
        energies = score_plans_v2(wm, zs_te_g, gprobs_hat, cands)
        best_idx = energies.argmin(dim=1)
        best_plans = cands[torch.arange(len(zs_te_g), device=device), best_idx]

        exact_s0 = (best_plans[:, 0] == tok_te_g[:, 0]).float().mean().item() * 100.0
        gx0, gy0 = tok_te_g[:, 0] % GRID_W, tok_te_g[:, 0] // GRID_W
        px0, py0 = best_plans[:, 0] % GRID_W, best_plans[:, 0] // GRID_W
        near_s0 = (((gx0 - px0).abs() <= 1) & ((gy0 - py0).abs() <= 1)).float().mean().item() * 100.0

        is_2step = tok_te_g[:, 1] != TOK_STOP
        if is_2step.any():
            gx1, gy1 = tok_te_g[is_2step, 1] % GRID_W, tok_te_g[is_2step, 1] // GRID_W
            px1, py1 = best_plans[is_2step, 1] % GRID_W, best_plans[is_2step, 1] // GRID_W
            near_s1 = (((gx1 - px1).abs() <= 1) & ((gy1 - py1).abs() <= 1) & (best_plans[is_2step, 1] < TOK_STOP)).float().mean().item() * 100.0
        else:
            near_s1 = 0.0

    summary = {
        "jepa_v2_1step_R1": r1_1,
        "jepa_v2_1step_R5": r5_1,
        "jepa_v2_2step_R1": r1_2,
        "jepa_v2_2step_R5": r5_2,
        "hands_params": n_h_params,
        "heldout_text_step0_exact_pct": exact_s0,
        "heldout_text_step0_near1cell_pct": near_s0,
        "heldout_text_step1_near1cell_pct": near_s1,
    }
    Path("results_gui_hands.json").write_text(json.dumps(summary, indent=2))
    print("\n=== HELD-OUT ENGLISH-PROMPT DIFFUSION HANDS (ZERO TARGET SCREENSHOTS) ===")
    print(f"  Step-0 Click Match: exact={exact_s0:.1f}% | within 1 patch cell={near_s0:.1f}%")
    print(f"  Step-1 Click Match (2-step prompts): within 1 patch cell={near_s1:.1f}%")
    print("  Saved -> checkpoints/gui_jepa_v2.pt & checkpoints/gui_text_hands.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jepa-steps", type=int, default=1600)
    parser.add_argument("--hands-steps", type=int, default=2500)
    parser.add_argument("--skip-jepa", action="store_true")
    args = parser.parse_args()
    train_all(jepa_steps=args.jepa_steps, hands_steps=args.hands_steps, skip_jepa=args.skip_jepa)
