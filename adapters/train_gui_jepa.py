"""
adapters/train_gui_jepa.py: Train & Benchmark GUI-JEPA-P + SADL on Real Browser Traces.

Trains a 3.74M-param PrototypeJEPAWorldModel (built on jepa_core) from scratch on real
128x80 browser screenshots + [action_type, x_norm, y_norm] trajectories collected from
nodecode-desktop's offline CUA lab apps (crm, mail, shop, ops, travel) — ZERO pretrained
weights, ZERO pixel reconstruction loss!

Evaluates on held-out test trajectories (strictly disjoint episodes):
  1. 1-step & 3-step Future-Screen Retrieval (R@1, R@5, Median Rank out of all test screens)
     purely in prototype latent space!
  2. Counterfactual Action Discrimination (Action-Verif Accuracy %):
     Given (start_screen, true_action, wrong_action, true_next_screen) on changed transitions,
     can GUI-JEPA-P tell which click/action actually leads to true_next_screen purely in
     latent space — and how fast (ms/action)?
  3. Baseline comparison against Static-Frame Identity (copying z_0 without predicting)
     and Untrained Random JEPA.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.gui_world import build_gui_world_model


def make_scheduler(optimizer, total_steps: int, warmup: int = 100):
    def lr_lambda(step: int):
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate_gui_world_model(wm, frames_te: torch.Tensor, actions_te: torch.Tensor, changed_te: torch.Tensor, device):
    """
    frames_te:  (M, L+1, 3, 80, 128) float32 in [0, 1]
    actions_te: (M, L, 3) float32
    changed_te: (M, L) bool
    """
    wm.eval()
    M, Lp1 = frames_te.shape[:2]
    L = Lp1 - 1

    f_dev = frames_te.to(device)
    a_dev = actions_te.to(device)

    t0 = time.perf_counter()
    with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        _, _, z0, log0 = wm.encode(f_dev[:, 0])
        # Roll out L steps purely in latent space!
        z_cur = z0
        pred_logits_steps = []
        for t in range(L):
            z_cur, pred_log = wm.predict_step(z_cur, a_dev[:, t])
            pred_logits_steps.append(pred_log)
    roll_ms = ((time.perf_counter() - t0) / M) * 1000.0

    # Encode gallery of true target screens at step 1 and step L
    t_probs_1 = wm.encode_target_probs(f_dev[:, 1])   # (M, 160, K)
    t_probs_L = wm.encode_target_probs(f_dev[:, L])   # (M, 160, K)

    def retrieval_metrics(pred_logits, target_probs):
        # Compute (M, M) pairwise prototype energy matrix
        log_p = F.log_softmax(pred_logits.float() / wm.temp_s, dim=-1)  # (M, 160, K)
        # Flatten (160*K) for fast matmul: E[i, j] = -mean_n sum_k target_probs[j, n, k] * log_p[i, n, k]
        N_tok = log_p.shape[1]
        lp_flat = log_p.reshape(M, -1)
        tp_flat = target_probs.float().reshape(M, -1)
        E_mat = -(lp_flat @ tp_flat.T) / float(N_tok)  # (M, M), lower = better match
        # Rank of true index i for each query i
        diag = E_mat.diag().unsqueeze(1)
        ranks = (E_mat < diag).sum(dim=1) + 1  # 1-indexed
        r1 = (ranks == 1).float().mean().item() * 100.0
        r5 = (ranks <= 5).float().mean().item() * 100.0
        med_rank = float(ranks.float().median().item())
        return {"R@1": r1, "R@5": r5, "med_rank": med_rank}

    ret_1step = retrieval_metrics(pred_logits_steps[0], t_probs_1)
    ret_Lstep = retrieval_metrics(pred_logits_steps[-1], t_probs_L)
    # Static baseline: using frame 0 logits without taking any action!
    ret_static_L = retrieval_metrics(log0, t_probs_L)

    # Counterfactual Click / Action Verification on changed transitions:
    # Given (frame_0, true_action_0 vs 7 random wrong actions from other screens, true_frame_1),
    # does GUI-JEPA assign the LOWEST energy to the TRUE action?
    chg_idx = torch.where(changed_te[:, 0])[0]
    if len(chg_idx) >= 8:
        n_q = len(chg_idx)
        z0_q = z0[chg_idx]
        tp1_q = t_probs_1[chg_idx]
        true_a = a_dev[chg_idx, 0]  # (n_q, 3)

        # Build 8 candidate actions per query: [true_action, 7 wrong actions from other episodes]
        cand_energies = []
        for k in range(8):
            if k == 0:
                a_cand = true_a
            else:
                shift = (k * 7) % M
                a_cand = a_dev[(chg_idx + shift) % M, 0]
            with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, log_c = wm.predict_step(z0_q, a_cand)
            e_c = wm.prototype_energy(log_c, tp1_q)
            cand_energies.append(e_c)
        E_cand = torch.stack(cand_energies, dim=1)  # (n_q, 8)
        action_acc_8way = (E_cand.argmin(dim=1) == 0).float().mean().item() * 100.0
    else:
        action_acc_8way = 0.0

    return {
        "1step": ret_1step,
        "3step": ret_Lstep,
        "static_3step_baseline": ret_static_L,
        "action_select_8way_pct": action_acc_8way,
        "rollout_3step_ms": roll_ms,
        "gallery_size": M,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/gui_traces.npz")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="results_gui_jepa.json")
    parser.add_argument("--ckpt", type=str, default="checkpoints/gui_jepa.pt")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw = np.load(args.data)
    frames = torch.from_numpy(raw["frames"]).float() / 255.0  # (N, L+1, 3, 80, 128)
    actions = torch.from_numpy(raw["actions"]).float()        # (N, L, 3)
    changed = torch.from_numpy(raw["changed"]).bool()         # (N, L)
    N, Lp1 = frames.shape[:2]
    L = Lp1 - 1

    # Strictly disjoint 80/20 train/test episode split
    perm = torch.randperm(N)
    n_train = int(N * 0.8)
    tr_idx, te_idx = perm[:n_train], perm[n_train:]

    train_ds = TensorDataset(frames[tr_idx], actions[tr_idx])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    wm = build_gui_world_model(d_model=192, n_heads=6, pred_layers=4, num_prototypes=64, use_sadl=True, sadl_weight=0.15).to(device)
    n_params = sum(p.numel() for p in wm.parameters() if p.requires_grad)
    print(f"Training GUI-JEPA-P + SADL ({n_params:,d} params) on {n_train} real browser trajectories ({len(te_idx)} held-out test) on {device}...", flush=True)

    # Evaluate untrained baseline first
    init_metrics = evaluate_gui_world_model(wm, frames[te_idx], actions[te_idx], changed[te_idx], device)
    print(f"  [Init   ] 3-step R@1={init_metrics['3step']['R@1']:.1f}% | 8-way Action Select={init_metrics['action_select_8way_pct']:.1f}%", flush=True)

    opt = torch.optim.AdamW([p for p in wm.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.05)
    sched = make_scheduler(opt, args.steps)
    wm.train()
    it = iter(train_loader)
    t0 = time.perf_counter()
    acc = {"roll": 0.0, "sadl": 0.0, "Q": 0.0, "K": 0.0, "perp": 0.0}
    cnt = 0

    for step in range(1, args.steps + 1):
        try:
            f_b, a_b = next(it)
        except StopIteration:
            it = iter(train_loader)
            f_b, a_b = next(it)
        f_b, a_b = f_b.to(device), a_b.to(device)
        lengths = torch.full((f_b.shape[0],), L, dtype=torch.long, device=device)

        # Mild cross-noise student augmentation (brightness/noise jitter on student frames, clean teacher)
        noise = torch.randn_like(f_b[:, :1]) * 0.03
        f_student = torch.cat([(f_b[:, :1] + noise).clamp(0.0, 1.0), f_b[:, 1:]], dim=1)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss, info, _, _ = wm.compute_jepa_loss(f_student, a_b, lengths, target_obs_seq=f_b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in wm.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        wm.update_ema()

        for k in acc:
            acc[k] += info[k]
        cnt += 1

        if step % 300 == 0 or step == args.steps:
            print(
                f"  [GUIJEPA] step {step:4d}/{args.steps} | roll {acc['roll']/cnt:.4f} | "
                f"sadl {acc['sadl']/cnt:.4f} (Q={acc['Q']/cnt:.2f} K={acc['K']/cnt:.2f}) | "
                f"perp {acc['perp']/cnt:.1f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            acc = {k: 0.0 for k in acc}
            cnt = 0

    final_metrics = evaluate_gui_world_model(wm, frames[te_idx], actions[te_idx], changed[te_idx], device)
    print("\n=== REAL BROWSER GUI-JEPA-P + SADL RESULTS (Held-out Test Gallery) ===")
    print(f"  Gallery size:              {final_metrics['gallery_size']} real screens")
    print(f"  Static copy 3-step R@1:    {final_metrics['static_3step_baseline']['R@1']:.1f}% (R@5: {final_metrics['static_3step_baseline']['R@5']:.1f}%)")
    print(f"  GUI-JEPA 1-step R@1:       {final_metrics['1step']['R@1']:.1f}% (R@5: {final_metrics['1step']['R@5']:.1f}%, med rank: {final_metrics['1step']['med_rank']:.1f})")
    print(f"  GUI-JEPA 3-step R@1:       {final_metrics['3step']['R@1']:.1f}% (R@5: {final_metrics['3step']['R@5']:.1f}%, med rank: {final_metrics['3step']['med_rank']:.1f})")
    print(f"  8-way Click/Action Select: {final_metrics['action_select_8way_pct']:.1f}% (random = 12.5%)")
    print(f"  3-step Latent Rollout:     {final_metrics['rollout_3step_ms']:.2f} ms / trajectory")

    Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(wm.state_dict(), args.ckpt)
    Path(args.out).write_text(json.dumps({"params": n_params, "init": init_metrics, "final": final_metrics}, indent=2))
    print(f"\nSaved checkpoint to {args.ckpt} and metrics to {args.out}")


if __name__ == "__main__":
    main()
