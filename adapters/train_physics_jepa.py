"""
adapters/train_physics_jepa.py:
End-to-end 3D Deformable Physics World Model (JEPA-P + SADL) + Unsupervised NeDOLatentOptimizer.

1. Trains 3D-Physics-JEPA-P + SADL on live GPU-simulated 3D deformable cloth trajectories
   (16 vertices x 6D state, 6-DoF continuous manipulation forces, horizon H=4).
   Zero pretrained weights, zero vertex-reconstruction loss!
2. Freezes the JEPA world model and trains a tiny ~54K-param NeDOLatentOptimizer
   100% UNSUPERVISED directly on the final JEPA goal energy E(z_H(U_M), z_goal).
3. Benchmarks continuous 3D deformable manipulation on 128 held-out goals in the REAL 3D
   physics simulator (zero simulator calls during planning):
     - Random Forces
     - CEM-64 (classic JEPA search: 64 candidates x 5 rounds = 320 rollouts)
     - Vanilla Latent GD (5 gradient steps without NeDO preconditioner)
     - NeDOLatentOptimizer (5 learned preconditioned steps, ~54K params)
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jepa_core import NeDOLatentOptimizer
from adapters.physics_world import (
    ACTION_DIM,
    DeformableCloth3DSim,
    build_physics_world_model,
)


def make_scheduler(optimizer, total_steps: int, warmup: int = 100):
    def lr_lambda(step: int):
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def plan_cem(wm, start_obs, goal_obs, horizon: int, pop_size: int = 64, elites: int = 12, iters: int = 5):
    """Classic JEPA Cross-Entropy Method (CEM) continuous trajectory planner."""
    B = start_obs.shape[0]
    device = start_obs.device
    _, _, z0, _ = wm.encode(start_obs)
    t_probs_goal = wm.encode_target_probs(goal_obs)

    mean = torch.zeros(B, horizon, ACTION_DIM, device=device)
    std = torch.ones(B, horizon, ACTION_DIM, device=device) * 0.8

    for _ in range(iters):
        # Sample pop_size trajectories per problem: (B, P, H, A)
        eps = torch.randn(B, pop_size, horizon, ACTION_DIM, device=device)
        cands = (mean.unsqueeze(1) + std.unsqueeze(1) * eps).clamp(-1.5, 1.5)

        z = z0.unsqueeze(1).expand(B, pop_size, -1, -1).reshape(B * pop_size, wm.num_tokens, wm.d_model)
        c_flat = cands.reshape(B * pop_size, horizon, ACTION_DIM)
        pred_log = None
        for t in range(horizon):
            z, pred_log = wm.predict_step(z, c_flat[:, t])
        tp_exp = t_probs_goal.unsqueeze(1).expand(B, pop_size, -1, -1).reshape(B * pop_size, wm.num_tokens, wm.num_prototypes)
        energies = wm.prototype_energy(pred_log, tp_exp).reshape(B, pop_size)

        elite_idx = energies.topk(elites, dim=1, largest=False).indices  # (B, E)
        gather_idx = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(B, elites, horizon, ACTION_DIM)
        elite_cands = torch.gather(cands, 1, gather_idx)
        mean = elite_cands.mean(dim=1)
        std = elite_cands.std(dim=1).clamp(min=0.05)

    return mean


def plan_vanilla_gd(wm, start_obs, goal_obs, horizon: int, num_iters: int = 5, lr: float = 0.25):
    """Vanilla normalized gradient descent on JEPA prototype energy (no NeDO preconditioner)."""
    with torch.no_grad():
        _, _, z0, _ = wm.encode(start_obs)
        t_probs_goal = wm.encode_target_probs(goal_obs)
    U = torch.zeros(start_obs.shape[0], horizon, ACTION_DIM, device=start_obs.device)
    for _ in range(num_iters):
        U_req = U.detach().requires_grad_(True)
        z = z0
        pred_log = None
        for t in range(horizon):
            z, pred_log = wm.predict_step(z, U_req[:, t])
        e = wm.prototype_energy(pred_log, t_probs_goal)
        g = torch.autograd.grad(e.sum(), U_req)[0]
        g = g / g.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        U = (U - lr * g).clamp(-1.5, 1.5)
    return U.detach()


def eval_3d_vertex_error(sim: DeformableCloth3DSim, start_s: torch.Tensor, goal_s: torch.Tensor, U: torch.Tensor) -> dict:
    """Execute planned 6-DoF continuous forces U in the REAL 3D physics sim and measure vertex error (cm)."""
    traj = sim.rollout(start_s, U)
    final_pos = traj[:, -1, :, :3]
    goal_pos = goal_s[:, :, :3]
    # Per-vertex Euclidean distance in meters -> convert to centimeters
    v_err_cm = (final_pos - goal_pos).norm(dim=-1).mean(dim=-1) * 100.0  # (B,)
    return {
        "mean_err_cm": float(v_err_cm.mean().item()),
        "med_err_cm": float(v_err_cm.median().item()),
        "within_10cm_pct": float((v_err_cm < 10.0).float().mean().item() * 100.0),
        "within_15cm_pct": float((v_err_cm < 15.0).float().mean().item() * 100.0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wm-steps", type=int, default=2000)
    parser.add_argument("--nedo-steps", type=int, default=600)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="results_physics_nedo.json")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sim = DeformableCloth3DSim(device=device)
    wm = build_physics_world_model(
        d_model=192, n_heads=6, pred_layers=4, num_prototypes=64, use_sadl=True, sadl_weight=0.15
    ).to(device)
    n_wm = sum(p.numel() for p in wm.parameters() if p.requires_grad)

    # ------------------------------------------------------------------
    # Stage 1: Train 3D-Physics-JEPA-P + SADL on live 3D deformable cloth
    # ------------------------------------------------------------------
    print(f"\n=== Stage 1: Training 3D-Physics-JEPA-P + SADL ({n_wm:,d} params, {args.wm_steps} steps) ===", flush=True)
    opt_wm = torch.optim.AdamW([p for p in wm.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.05)
    sched_wm = make_scheduler(opt_wm, args.wm_steps)
    wm.train()
    t0 = time.perf_counter()
    acc = {"roll": 0.0, "sadl": 0.0, "Q": 0.0, "K": 0.0, "perp": 0.0}
    cnt = 0

    for step in range(1, args.wm_steps + 1):
        s0 = sim.sample_initial_state(args.batch_size)
        acts = torch.empty(args.batch_size, args.horizon, ACTION_DIM, device=device).uniform_(-1.0, 1.0)
        traj = sim.rollout(s0, acts)  # (B, H+1, 16, 6)
        lengths = torch.full((args.batch_size,), args.horizon, dtype=torch.long, device=device)

        # Cross-noise sensor jitter on student input, clean targets for EMA teacher
        traj_student = traj.clone()
        traj_student[:, 0] = traj_student[:, 0] + torch.randn_like(traj_student[:, 0]) * 0.015

        opt_wm.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss, info, _, _ = wm.compute_jepa_loss(traj_student, acts, lengths, target_obs_seq=traj)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in wm.parameters() if p.requires_grad], 1.0)
        opt_wm.step()
        sched_wm.step()
        wm.update_ema()

        for k in acc:
            acc[k] += info[k]
        cnt += 1
        if step % 500 == 0 or step == args.wm_steps:
            print(
                f"  [3D-JEPA ] step {step:4d}/{args.wm_steps} | roll {acc['roll']/cnt:.4f} | "
                f"sadl {acc['sadl']/cnt:.4f} (Q={acc['Q']/cnt:.2f} K={acc['K']/cnt:.2f}) | "
                f"perp {acc['perp']/cnt:.1f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            acc = {k: 0.0 for k in acc}
            cnt = 0

    # Freeze world model
    wm.eval()
    for p in wm.parameters():
        p.requires_grad = False

    # ------------------------------------------------------------------
    # Stage 2: Train NeDOLatentOptimizer 100% UNSUPERVISED on JEPA energy
    # ------------------------------------------------------------------
    nedo = NeDOLatentOptimizer(action_dim=ACTION_DIM, hidden_dim=96, step_scale=0.35).to(device)
    n_nedo = sum(p.numel() for p in nedo.parameters() if p.requires_grad)
    print(f"\n=== Stage 2: Training Unsupervised NeDOLatentOptimizer ({n_nedo:,d} params, {args.nedo_steps} steps, ZERO action labels) ===", flush=True)
    opt_n = torch.optim.AdamW(nedo.parameters(), lr=1e-3, weight_decay=1e-4)
    sched_n = make_scheduler(opt_n, args.nedo_steps, warmup=50)
    nedo.train()
    t1 = time.perf_counter()
    e0_acc, e5_acc, ncnt = 0.0, 0.0, 0

    for step in range(1, args.nedo_steps + 1):
        s0 = sim.sample_initial_state(64)
        true_acts = torch.empty(64, args.horizon, ACTION_DIM, device=device).uniform_(-1.0, 1.0)
        goal_s = sim.rollout(s0, true_acts)[:, -1]  # only pass (s0, goal_s) -- NEVER true_acts!

        opt_n.zero_grad(set_to_none=True)
        _, trace = nedo.optimize(wm, s0, goal_s, horizon=args.horizon, num_iters=5, create_graph=False)
        loss_n = trace[-1].mean()
        loss_n.backward()
        torch.nn.utils.clip_grad_norm_(nedo.parameters(), 1.0)
        opt_n.step()
        sched_n.step()

        e0_acc += trace[0].mean().item()
        e5_acc += trace[-1].mean().item()
        ncnt += 1
        if step % 150 == 0 or step == args.nedo_steps:
            print(
                f"  [NeDO-Opt] step {step:4d}/{args.nedo_steps} | E_init {e0_acc/ncnt:.4f} -> E_final {e5_acc/ncnt:.4f} | "
                f"{time.perf_counter()-t1:.1f}s",
                flush=True,
            )
            e0_acc, e5_acc, ncnt = 0.0, 0.0, 0

    # ------------------------------------------------------------------
    # Stage 3: Head-to-Head Continuous 3D Control Benchmark (128 held-out goals)
    # ------------------------------------------------------------------
    print("\n=== Stage 3: Held-Out 3D Deformable Manipulation Benchmark (128 goals, REAL 3D sim) ===", flush=True)
    torch.manual_seed(999)
    test_s0 = sim.sample_initial_state(128)
    test_true_acts = torch.empty(128, args.horizon, ACTION_DIM, device=device).uniform_(-1.0, 1.0)
    test_goal = sim.rollout(test_s0, test_true_acts)[:, -1]

    # Warmup CUDA kernels once before timing
    _ = plan_vanilla_gd(wm, test_s0[:4], test_goal[:4], args.horizon, num_iters=2)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # 1. Random Forces
    U_rand = torch.empty(128, args.horizon, ACTION_DIM, device=device).uniform_(-1.0, 1.0)
    m_rand = eval_3d_vertex_error(sim, test_s0, test_goal, U_rand)
    m_rand["ms_per_goal"] = 0.0

    # 2. CEM-64 (classic JEPA search: 64 x 5 = 320 rollouts)
    t_s = time.perf_counter()
    U_cem = plan_cem(wm, test_s0, test_goal, args.horizon, pop_size=64, elites=12, iters=5)
    if device.type == "cuda":
        torch.cuda.synchronize()
    cem_ms = ((time.perf_counter() - t_s) / 128) * 1000.0
    m_cem = eval_3d_vertex_error(sim, test_s0, test_goal, U_cem)
    m_cem["ms_per_goal"] = cem_ms

    # 3. Vanilla Latent GD (5 iters)
    t_s = time.perf_counter()
    U_gd = plan_vanilla_gd(wm, test_s0, test_goal, args.horizon, num_iters=5, lr=0.35)
    if device.type == "cuda":
        torch.cuda.synchronize()
    gd_ms = ((time.perf_counter() - t_s) / 128) * 1000.0
    m_gd = eval_3d_vertex_error(sim, test_s0, test_goal, U_gd)
    m_gd["ms_per_goal"] = gd_ms

    # 4. NeDOLatentOptimizer (5 learned preconditioned iters)
    nedo.eval()
    t_s = time.perf_counter()
    U_nedo, _ = nedo.optimize(wm, test_s0, test_goal, horizon=args.horizon, num_iters=5, create_graph=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    nedo_ms = ((time.perf_counter() - t_s) / 128) * 1000.0
    m_nedo = eval_3d_vertex_error(sim, test_s0, test_goal, U_nedo.detach().clamp(-1.5, 1.5))
    m_nedo["ms_per_goal"] = nedo_ms

    rows = [
        ("Random Forces", m_rand),
        ("CEM-64 (320 rolls)", m_cem),
        ("Vanilla Latent GD", m_gd),
        ("NeDO Latent Opt", m_nedo),
    ]
    print(f"\n{'Planner':<20} | {'Mean Err (cm)':>13} | {'Med Err (cm)':>12} | {'<10cm (%)':>9} | {'<15cm (%)':>9} | {'Latency (ms)':>12}")
    print("-" * 92)
    for name, m in rows:
        print(
            f"{name:<20} | {m['mean_err_cm']:>12.2f}  | {m['med_err_cm']:>11.2f}  | "
            f"{m['within_10cm_pct']:>8.1f}% | {m['within_15cm_pct']:>8.1f}% | {m['ms_per_goal']:>11.2f}"
        )

    out_data = {
        "wm_params": n_wm,
        "nedo_params": n_nedo,
        "horizon": args.horizon,
        "results": {name: m for name, m in rows},
    }
    Path(args.out).write_text(json.dumps(out_data, indent=2))
    print(f"\nSaved 3D physics + NeDO results to {args.out}")


if __name__ == "__main__":
    main()
