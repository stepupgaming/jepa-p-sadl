"""
adapters/bench_intact_cloth.py: Apples-to-Apples Shootout of INTACT Direct (Zero-Search!)
vs CEM-64 vs Differentiable Latent GD vs INTACT + Guarded Latent GD on 3D Deformable Cloth!

Trains our PrototypeJEPAWorldModel + SADL jointly with Junhan Sun's exact 4-slot isomorphic
IntentActionActor (arXiv:2607.26056):
    L = L_jepa_rollout + 0.15 * L_SADL + 0.10 * L_local_NLL + 0.05 * L_goal_NLL

Then evaluates ALL 5 planners on 128 held-out 3D cloth manipulation goals in the real
spring-mass simulator (zero simulator calls during planning!):
  1. Random Forces
  2. Classic JEPA CEM-64 (320 imagined rollouts)
  3. Differentiable Latent GD (5 steps of dE/dU)
  4. INTACT Direct (ZERO search! Single 4-slot IntentActionActor rollout)
  5. INTACT + Guarded Latent GD (INTACT Direct warm-start + 3 steps of Latent GD)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.physics_world import ACTION_DIM, DeformableCloth3DSim, build_physics_world_model
from jepa_core.intact import IntentActionActor


def solve_latent_gd(wm, start_obs, goal_obs, horizon=4, num_iters=5, lr=0.45, init_U=None):
    with torch.no_grad():
        _, _, z0, _ = wm.encode(start_obs)
        tp_goal = wm.encode_target_probs(goal_obs)
    B = start_obs.shape[0]
    U = init_U.clone() if init_U is not None else torch.zeros(B, horizon, ACTION_DIM, device=start_obs.device)
    for _ in range(num_iters):
        U_req = U.detach().requires_grad_(True)
        z = z0
        pred_log = None
        for t in range(horizon):
            z, pred_log = wm.predict_step(z, U_req[:, t])
        e = wm.prototype_energy(pred_log, tp_goal)
        g = torch.autograd.grad(e.sum(), U_req)[0]
        gn = g.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        U = (U - lr * (g / gn)).clamp(-1.0, 1.0)
    return U


@torch.no_grad()
def solve_cem64(wm, start_obs, goal_obs, horizon=4, pop=64, iters=5, elite=8):
    _, _, z0, _ = wm.encode(start_obs)
    tp_goal = wm.encode_target_probs(goal_obs)
    B, N, D = z0.shape
    P = tp_goal.shape[2]
    dev = start_obs.device
    mean = torch.zeros(B, horizon, ACTION_DIM, device=dev)
    std = torch.ones(B, horizon, ACTION_DIM, device=dev) * 0.7

    for _ in range(iters):
        eps = torch.randn(B, pop, horizon, ACTION_DIM, device=dev)
        cands = (mean.unsqueeze(1) + std.unsqueeze(1) * eps).clamp(-1.0, 1.0)
        z = z0.unsqueeze(1).expand(B, pop, N, D).reshape(B * pop, N, D)
        pred_log = None
        for t in range(horizon):
            z, pred_log = wm.predict_step(z, cands[:, :, t].reshape(B * pop, ACTION_DIM))
        tp_e = tp_goal.unsqueeze(1).expand(B, pop, N, P).reshape(B * pop, N, P)
        energies = wm.prototype_energy(pred_log, tp_e).reshape(B, pop)
        top_idx = energies.topk(elite, dim=1, largest=False).indices
        elites = torch.gather(cands, 1, top_idx.unsqueeze(-1).unsqueeze(-1).expand(B, elite, horizon, ACTION_DIM))
        mean = elites.mean(dim=1)
        std = elites.std(dim=1).clamp(min=0.05)
    return mean


def run_benchmark(steps: int = 1200, horizon: int = 4, seed: int = 42):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = DeformableCloth3DSim(device)

    wm = build_physics_world_model(d_model=192, n_heads=6, pred_layers=4, num_prototypes=64, use_sadl=True, sadl_weight=0.15).to(device)
    actor = IntentActionActor(embed_dim=192, action_emb_dim=192, action_dim=ACTION_DIM, hidden_dim=512, depth=3).to(device)

    n_wm = sum(p.numel() for p in wm.parameters())
    n_act = sum(p.numel() for p in actor.parameters())
    print(f"Training Joint Prototype-JEPA-P + SADL ({n_wm/1e6:.2f}M) + INTACT IntentActionActor ({n_act/1e6:.2f}M)...", flush=True)

    params = [p for p in wm.parameters() if p.requires_grad] + list(actor.parameters())
    opt = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.01)

    def lr_fn(s):
        if s < 80:
            return float(s + 1) / 80.0
        prog = float(s - 80) / float(max(1, steps - 80))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        wm.train()
        actor.train()
        B = 64
        with torch.no_grad():
            s0 = sim.sample_initial_state(B)
            acts = torch.empty(B, horizon, ACTION_DIM, device=device).uniform_(-1.0, 1.0)
            traj = sim.rollout(s0, acts)  # (B, H+1, 16, 6)
        lens = torch.full((B,), horizon, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            # 1. Forward JEPA + SADL loss
            l_jepa, info, _, _ = wm.compute_jepa_loss(traj, acts, lens)
            # 2. Encode all trajectory frames for INTACT's dual isomorphic local/goal NLL
            flat = traj.reshape(B * (horizon + 1), 16, 6)
            _, _, z_flat, _ = wm.encode(flat)
            z_seq = z_flat.reshape(B, horizon + 1, 16, 192)
            l_local, l_goal, m_intact = actor.compute_intact_losses(wm, z_seq, acts)
            total = l_jepa + 0.10 * l_local + 0.05 * l_goal

        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        wm.update_ema()
        sched.step()

        if step % 300 == 0 or step == steps:
            print(
                f"  step {step:4d}/{steps} | roll={info['roll']:.3f} | sadl={info['sadl']:.3f} | "
                f"local_nll={m_intact['local_nll']:.3f} | goal_nll={m_intact['goal_nll']:.3f} | "
                f"goal_mae={m_intact['goal_mae']:.3f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    # Evaluate ALL 5 planners on 128 held-out 3D cloth goals!
    wm.eval()
    actor.eval()
    torch.manual_seed(999)
    with torch.no_grad():
        s0_te = sim.sample_initial_state(128)
        gt_acts = torch.empty(128, horizon, ACTION_DIM, device=device).uniform_(-1.0, 1.0)
        gt_traj = sim.rollout(s0_te, gt_acts)
        goal_te = gt_traj[:, -1]

    # Warmup GPU
    _ = actor.direct_rollout(wm, s0_te[:1], goal_te[:1], horizon=horizon)
    if device.type == "cuda":
        torch.cuda.synchronize()

    def grade(name: str, fn):
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts = time.perf_counter()
        U = fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_batch = (time.perf_counter() - ts) * 1000.0
        # Also time single-goal B=1 latency accurately (average of 20 runs)
        with torch.no_grad():
            s1, g1 = s0_te[:1], goal_te[:1]
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts1 = time.perf_counter()
        if name == "Random Forces":
            b1_ms = 0.0
        elif name == "CEM-64":
            for _ in range(10):
                _ = solve_cem64(wm, s1, g1, horizon=horizon)
            torch.cuda.synchronize()
            b1_ms = ((time.perf_counter() - ts1) / 10.0) * 1000.0
        elif name == "Latent GD (5 steps)":
            for _ in range(20):
                _ = solve_latent_gd(wm, s1, g1, horizon=horizon, num_iters=5)
            torch.cuda.synchronize()
            b1_ms = ((time.perf_counter() - ts1) / 20.0) * 1000.0
        elif name == "INTACT Direct (0 search!)":
            for _ in range(50):
                _ = actor.direct_rollout(wm, s1, g1, horizon=horizon)
            torch.cuda.synchronize()
            b1_ms = ((time.perf_counter() - ts1) / 50.0) * 1000.0
        else:
            for _ in range(20):
                u0 = actor.direct_rollout(wm, s1, g1, horizon=horizon)
                _ = solve_latent_gd(wm, s1, g1, horizon=horizon, num_iters=3, lr=0.25, init_U=u0)
            torch.cuda.synchronize()
            b1_ms = ((time.perf_counter() - ts1) / 20.0) * 1000.0

        with torch.no_grad():
            pred_end = sim.rollout(s0_te, U.clamp(-1.0, 1.0))[:, -1]
            # Mean 3D vertex position error in cm (positions are channels 0..3)
            v_err_cm = (pred_end[:, :, :3] - goal_te[:, :, :3]).norm(dim=-1).mean(dim=-1) * 100.0
            mean_cm = float(v_err_cm.mean().item())
            p10 = float((v_err_cm < 10.0).float().mean().item() * 100.0)
            p15 = float((v_err_cm < 15.0).float().mean().item() * 100.0)
        print(f"  {name:30s} | err={mean_cm:5.2f} cm | <10cm={p10:5.1f}% | <15cm={p15:5.1f}% | {b1_ms:6.2f} ms", flush=True)
        return {"mean_err_cm": round(mean_cm, 2), "under_10cm_pct": round(p10, 1), "under_15cm_pct": round(p15, 1), "b1_ms": round(b1_ms, 2)}

    print("\n=== 3D DEFORMABLE CLOTH SHOOTOUT: INTACT DIRECT (0-SEARCH) vs CEM vs LATENT GD (128 goals) ===", flush=True)
    res = {}
    res["random"] = grade("Random Forces", lambda: torch.empty(128, horizon, ACTION_DIM, device=device).uniform_(-1.0, 1.0))
    res["cem64"] = grade("CEM-64", lambda: solve_cem64(wm, s0_te, goal_te, horizon=horizon))
    res["latent_gd_5"] = grade("Latent GD (5 steps)", lambda: solve_latent_gd(wm, s0_te, goal_te, horizon=horizon, num_iters=5))
    u_intact = actor.direct_rollout(wm, s0_te, goal_te, horizon=horizon)
    res["intact_direct"] = grade("INTACT Direct (0 search!)", lambda: u_intact)
    res["intact_guarded_gd3"] = grade(
        "INTACT + Guarded GD (3 steps)",
        lambda: solve_latent_gd(wm, s0_te, goal_te, horizon=horizon, num_iters=3, lr=0.25, init_U=u_intact),
    )

    Path("results_intact_cloth.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    run_benchmark()
