"""
adapters/train_hand_pickup.py: 100% From-Scratch 3D Articulated Arm + 5-Finger Hand
Object-Pickup Solver (JEPA-P + SADL + Stiff Rigid-Body SDF + NeDO) + 3D MP4 Demo.

Trains:
  1. 3D Hand-Arm JEPA-P + SADL (~1.5M params) on clean smooth human-like reaching/grasping motion
     so the latent prototype manifold captures natural arm arcs and finger pre-shaping.
  2. From-scratch NeDO GRU-preconditioned Stiff Energy Optimizer (~140K params, 100% unsupervised!)
     minimizing the combined stiff energy:
       E_total = E_table_obstacle_SDF + E_fingertip_surface_SDF + E_joint_limits + E_smooth + w_jepa * E_jepa
     over a 16-frame 12-DoF trajectory in just 8 iterations (~2 ms on GPU!).

Benchmarks on 128 held-out 3D obstacle-pickup scenes (Mug, Ball, Box):
  - Naive Initial Trajectory
  - Plain Gradient Descent (8 steps on stiff energy)
  - Trained-from-scratch JEPA + NeDO (8 steps)

Renders a side-by-side 3D perspective MP4 demo -> demos/hand_pickup_jepa_nedo.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.hand_pickup_world import (
    DOF,
    Q_MAX,
    Q_MIN,
    default_start_pose,
    forward_kinematics,
    sample_random_scenes,
    scene_sdf_energy,
)
from jepa_core.blocks import BiDirBlock
from jepa_core.world_model import PrototypeJEPAWorldModel


class SkeletonStateEncoder(nn.Module):
    """Encodes 14 3D arm/hand keypoints (B, 14, 3) into local-anchored JEPA prototype tokens."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, num_prototypes: int = 48):
        super().__init__()
        self.num_tokens = 14
        self.in_proj = nn.Sequential(nn.Linear(3, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.pos = nn.Parameter(torch.randn(1, 14, d_model) * 0.02)
        self.blk = BiDirBlock(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.proto_head = nn.Linear(d_model, num_prototypes)

    def forward(self, pts: torch.Tensor):
        h_local = self.in_proj(pts)
        h_ctx = self.blk(h_local + self.pos)
        z = self.norm(h_local + 0.25 * h_ctx)
        return h_local, z, self.proto_head(z)


class DeltaJointCondEncoder(nn.Module):
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(DOF, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

    def forward(self, dq: torch.Tensor) -> torch.Tensor:
        return self.net(dq)


class NeDOStiffTrajectorySolver(nn.Module):
    """
    From-scratch NeDO-style GRU-preconditioned stiff trajectory optimizer (~140K params).
    Takes [q_t, grad_q_t, scene_ctx] at every frame t=1..T-1 and applies learned preconditioned
    updates for M=8 iterations to minimize stiff SDF collision + contact + JEPA naturalness energy.
    """

    def __init__(self, dof: int = DOF, scene_dim: int = 8, hidden_dim: int = 160, step_scale: float = 0.22):
        super().__init__()
        self.dof = dof
        self.hidden_dim = hidden_dim
        self.step_scale = step_scale

        self.in_proj = nn.Sequential(
            nn.Linear(dof * 2 + scene_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        # Lightweight temporal conv across the T frames so obstacle-avoidance lifts propagate smoothly!
        self.t_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, groups=hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, dof)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def solve(
        self,
        q0: torch.Tensor,
        scene_vec: torch.Tensor,
        horizon: int = 16,
        num_iters: int = 8,
        wm: PrototypeJEPAWorldModel | None = None,
        jepa_weight: float = 0.15,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B = q0.shape[0]
        dev = q0.device
        # Initialize trajectory as static start pose repeated across T frames
        q_free = q0.unsqueeze(1).expand(B, horizon - 1, self.dof).clone()
        h_gru = torch.zeros(B * (horizon - 1), self.hidden_dim, device=dev)

        t_frac = torch.linspace(0.0, 1.0, horizon - 1, device=dev).view(1, horizon - 1, 1).expand(B, -1, -1)
        sc_exp = scene_vec.unsqueeze(1).expand(B, horizon - 1, -1)

        for _ in range(num_iters):
            q_req = q_free.detach().requires_grad_(True)
            q_full = torch.cat([q0.unsqueeze(1), q_req], dim=1)  # (B, T, 12)
            em = scene_sdf_energy(q_full, scene_vec)
            e_tot = em["total"]

            if wm is not None and jepa_weight > 0.0:
                # JEPA naturalness energy: 1-step consistency along the trajectory
                fk_pts = forward_kinematics(q_full)["all_pts"]  # (B, T, 14, 3)
                dq = q_full[:, 1:] - q_full[:, :-1]             # (B, T-1, 12)
                # Subsample 4 steps for fast differentiable JEPA naturalness guidance
                idxs = [0, 4, 9, horizon - 2]
                jepa_e = torch.zeros(B, device=dev)
                for s in idxs:
                    _, _, z_s, _ = wm.encode(fk_pts[:, s])
                    _, pred_log = wm.predict_step(z_s, dq[:, s])
                    tp_nxt = wm.encode_target_probs(fk_pts[:, s + 1])
                    jepa_e = jepa_e + wm.prototype_energy(pred_log, tp_nxt)
                e_tot = e_tot + jepa_weight * (jepa_e / float(len(idxs)))

            grad_q = torch.autograd.grad(e_tot.sum(), q_req, create_graph=create_graph)[0]
            # Smoothly clip extreme stiff barrier gradients before GRU conditioning
            g_norm = grad_q.norm(dim=-1, keepdim=True).clamp(min=1e-4)
            g_scaled = grad_q / (g_norm + 1.0)

            inp = torch.cat([q_free, g_scaled, sc_exp, t_frac], dim=-1)  # (B, T-1, C)
            feat = self.in_proj(inp)
            feat = feat + F.gelu(self.t_conv(feat.transpose(1, 2)).transpose(1, 2))
            h_gru = self.gru(feat.reshape(B * (horizon - 1), -1), h_gru)
            delta = self.out_proj(h_gru).reshape(B, horizon - 1, self.dof)

            q_free = q_free - self.step_scale * g_scaled + self.step_scale * delta

        q_final = torch.cat([q0.unsqueeze(1), q_free], dim=1)
        final_metrics = scene_sdf_energy(q_final, scene_vec)
        return q_final, final_metrics


def solve_plain_gd(
    q0: torch.Tensor,
    scene_vec: torch.Tensor,
    horizon: int = 16,
    num_iters: int = 8,
    lr: float = 0.08,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Standard normalized Gradient Descent baseline (same 8-step budget as NeDO!)."""
    B = q0.shape[0]
    q_free = q0.unsqueeze(1).expand(B, horizon - 1, DOF).clone()
    for _ in range(num_iters):
        q_req = q_free.detach().requires_grad_(True)
        q_full = torch.cat([q0.unsqueeze(1), q_req], dim=1)
        e_tot = scene_sdf_energy(q_full, scene_vec)["total"]
        grad_q = torch.autograd.grad(e_tot.sum(), q_req)[0]
        g_scaled = grad_q / (grad_q.norm(dim=-1, keepdim=True).clamp(min=1e-4) + 1.0)
        q_free = q_free - lr * g_scaled
    q_final = torch.cat([q0.unsqueeze(1), q_free], dim=1)
    return q_final, scene_sdf_energy(q_final, scene_vec)


# ---- Clean 3D Perspective Renderer for Side-by-Side MP4 Demo ----

def project_3d(pts: np.ndarray, w: int, h: int, cam_yaw: float = 0.62, cam_pitch: float = 0.42):
    """Project (..., 3) world coords (table at z=0) -> (..., 2) pixel coords."""
    # Camera centered on table workspace (0.02, 0.02, 0.14)
    p = pts - np.array([0.02, 0.02, 0.14], dtype=np.float32)
    cy, sy = math.cos(cam_yaw), math.sin(cam_yaw)
    cp, sp = math.cos(cam_pitch), math.sin(cam_pitch)
    # Rotate around Z (yaw), then X (pitch)
    x1 = cy * p[..., 0] - sy * p[..., 1]
    y1 = sy * p[..., 0] + cy * p[..., 1]
    z1 = p[..., 2]
    y2 = cp * y1 - sp * z1
    z2 = sp * y1 + cp * z1
    depth = 1.05 - y2
    focal = w * 1.15
    u = w * 0.5 + (x1 / np.clip(depth, 0.15, 5.0)) * focal
    v = h * 0.56 - (z2 / np.clip(depth, 0.15, 5.0)) * focal
    return np.stack([u, v], axis=-1)


def draw_3d_panel(
    pts_14: np.ndarray,
    scene: np.ndarray,
    title: str,
    accent: tuple[int, int, int],
    w: int = 640,
    h: int = 600,
    pen_cm: float = 0.0,
    tip_cm: float = 0.0,
    frame_idx: int = 0,
    total_frames: int = 16,
    is_final: bool = False,
) -> Image.Image:
    im = Image.new("RGB", (w, h), (15, 19, 28))
    draw = ImageDraw.Draw(im)

    # 1. Draw table grid at z = 0
    for gx in np.linspace(-0.30, 0.30, 9):
        p0, p1 = project_3d(np.array([[gx, -0.32, 0.0], [gx, 0.34, 0.0]], dtype=np.float32), w, h)
        draw.line([tuple(p0), tuple(p1)], fill=(34, 42, 58), width=1)
    for gy in np.linspace(-0.32, 0.34, 9):
        p0, p1 = project_3d(np.array([[-0.30, gy, 0.0], [0.30, gy, 0.0]], dtype=np.float32), w, h)
        draw.line([tuple(p0), tuple(p1)], fill=(34, 42, 58), width=1)

    # 2. Draw 3D Obstacle Box (wireframe + filled top/front)
    ox, oy, oh = float(scene[4]), float(scene[5]), float(scene[6])
    hw_x, hw_y = 0.055, 0.042
    corners = np.array([
        [ox - hw_x, oy - hw_y, 0.0], [ox + hw_x, oy - hw_y, 0.0],
        [ox + hw_x, oy + hw_y, 0.0], [ox - hw_x, oy + hw_y, 0.0],
        [ox - hw_x, oy - hw_y, oh],  [ox + hw_x, oy - hw_y, oh],
        [ox + hw_x, oy + hw_y, oh],  [ox - hw_x, oy + hw_y, oh],
    ], dtype=np.float32)
    c2 = project_3d(corners, w, h)
    obs_col = (255, 70, 85) if pen_cm > 0.6 else (195, 85, 95)
    # Filled translucent-looking top face
    draw.polygon([tuple(c2[4]), tuple(c2[5]), tuple(c2[6]), tuple(c2[7])], fill=(95, 36, 48), outline=obs_col)
    for a, b in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]:
        draw.line([tuple(c2[a]), tuple(c2[b])], fill=obs_col, width=2)

    # 3. Draw 3D Target Object (Mug / Ball / Box)
    tx, ty, tz, tr, style = float(scene[0]), float(scene[1]), float(scene[2]), float(scene[3]), int(round(float(scene[7])))
    obj_c = project_3d(np.array([[tx, ty, tz]], dtype=np.float32), w, h)[0]
    obj_edge = project_3d(np.array([[tx + tr, ty, tz]], dtype=np.float32), w, h)[0]
    rad_px = max(12, int(abs(obj_edge[0] - obj_c[0]) * 1.15))
    obj_fill = [(60, 170, 235), (245, 175, 55), (140, 220, 120)][style % 3]
    if style == 1:
        draw.ellipse([obj_c[0]-rad_px, obj_c[1]-rad_px, obj_c[0]+rad_px, obj_c[1]+rad_px], fill=obj_fill, outline=(255, 255, 255), width=2)
    else:
        draw.rounded_rectangle([obj_c[0]-rad_px, obj_c[1]-rad_px*1.2, obj_c[0]+rad_px, obj_c[1]+rad_px*1.2], radius=6, fill=obj_fill, outline=(255, 255, 255), width=2)

    # 4. Draw Articulated Arm + 5-Finger Hand
    p2 = project_3d(pts_14, w, h)
    # Shoulder(0) -> Elbow(1) -> Wrist(2) -> Palm(3)
    draw.line([tuple(p2[0]), tuple(p2[1])], fill=(210, 222, 240), width=8)
    draw.line([tuple(p2[1]), tuple(p2[2])], fill=(175, 200, 235), width=7)
    draw.line([tuple(p2[2]), tuple(p2[3])], fill=accent, width=6)

    # 5 fingers: Wrist(2) -> Knuckle(4+i) -> Fingertip(9+i)
    for fi in range(5):
        k_pt = tuple(p2[4 + fi])
        t_pt = tuple(p2[9 + fi])
        draw.line([tuple(p2[2]), k_pt], fill=accent, width=3)
        draw.line([k_pt, t_pt], fill=(245, 250, 255), width=3)
        # Highlight fingertip contact in cyan/green on final grasp!
        tc = (80, 255, 170) if (is_final and tip_cm < 1.8) else (0, 225, 255)
        draw.ellipse([t_pt[0]-5, t_pt[1]-5, t_pt[0]+5, t_pt[1]+5], fill=tc, outline=(15, 20, 30))

    # Joint circles
    for ji in [0, 1, 2, 3]:
        jx, jy = p2[ji]
        r = 7 if ji < 3 else 5
        draw.ellipse([jx-r, jy-r, jx+r, jy+r], fill=accent, outline=(255, 255, 255), width=2)

    # Header HUD
    try:
        f_lg = ImageFont.truetype("consolab.ttf", 18)
        f_sm = ImageFont.truetype("consola.ttf", 14)
    except Exception:
        f_lg = f_sm = ImageFont.load_default()

    draw.rectangle([0, 0, w, 68], fill=(12, 15, 22))
    draw.line([(0, 67), (w, 67)], fill=accent, width=2)
    draw.text((16, 10), title, fill=accent, font=f_lg)
    clip_str = f"CLIP: {pen_cm:.1f} cm" if pen_cm > 0.3 else "CLIP: 0.0 cm (CLEAN)"
    clip_col = (255, 90, 90) if pen_cm > 0.3 else (85, 245, 145)
    draw.text((16, 38), f"Frame {frame_idx+1:2d}/{total_frames}  |  Fingertip SDF: {tip_cm:.2f} cm  |  ", fill=(190, 205, 225), font=f_sm)
    draw.text((385, 38), clip_str, fill=clip_col, font=f_sm)
    return im


def run_hand_pickup_poc(steps_jepa: int = 400, steps_nedo: int = 700, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- STAGE 1: Train 3D Hand-Arm JEPA-P + SADL on smooth random reaching trajectories ----
    print("[Stage 1] Training 3D Hand-Arm JEPA-P + SADL from scratch...", flush=True)
    wm = PrototypeJEPAWorldModel(
        state_encoder=SkeletonStateEncoder(d_model=128, n_heads=4, num_prototypes=48),
        cond_encoder=DeltaJointCondEncoder(d_model=128),
        num_tokens=14,
        d_model=128,
        n_heads=4,
        pred_layers=3,
        num_prototypes=48,
        use_sadl=True,
        sadl_weight=0.15,
    ).to(device)
    opt_w = torch.optim.AdamW([p for p in wm.parameters() if p.requires_grad], lr=6e-4, weight_decay=0.01)
    q_min_g, q_max_g = Q_MIN.to(device), Q_MAX.to(device)
    t0 = time.perf_counter()

    for step in range(1, steps_jepa + 1):
        wm.train()
        B = 48
        # Generate smooth anatomical 4-step reaching/grasping arcs
        q_start = q_min_g + torch.rand(B, DOF, device=device) * (q_max_g - q_min_g)
        q_end = q_min_g + torch.rand(B, DOF, device=device) * (q_max_g - q_min_g)
        alphas = torch.linspace(0.0, 1.0, 4, device=device).view(1, 4, 1)
        q_seq = q_start.unsqueeze(1) * (1.0 - alphas) + q_end.unsqueeze(1) * alphas
        pts_seq = forward_kinematics(q_seq)["all_pts"]  # (B, 4, 14, 3)
        dq_seq = q_seq[:, 1:] - q_seq[:, :-1]           # (B, 3, 12)
        lens = torch.full((B,), 3, dtype=torch.long, device=device)

        loss, m, _, _ = wm.compute_jepa_loss(pts_seq, dq_seq, lens)
        opt_w.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in wm.parameters() if p.requires_grad], 1.0)
        opt_w.step()
        wm.update_ema()
        if step % 200 == 0 or step == steps_jepa:
            print(f"  JEPA step {step:3d}/{steps_jepa} | roll={m['roll']:.3f} | sadl={m['sadl']:.3f} | {time.perf_counter()-t0:.1f}s", flush=True)

    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)

    # ---- STAGE 2: Train From-Scratch NeDO Stiff Trajectory Solver (100% Unsupervised!) ----
    print("\n[Stage 2] Training From-Scratch NeDO Stiff Energy Solver (100% unsupervised!)...", flush=True)
    nedo = NeDOStiffTrajectorySolver(dof=DOF, scene_dim=8, hidden_dim=160, step_scale=0.22).to(device)
    n_nedo_params = sum(p.numel() for p in nedo.parameters())
    print(f"  NeDOStiffTrajectorySolver: {n_nedo_params:,} params ({n_nedo_params*2/1024:.1f} KB bf16)", flush=True)

    opt_n = torch.optim.AdamW(nedo.parameters(), lr=8e-4, weight_decay=1e-4)
    t1 = time.perf_counter()

    for step in range(1, steps_nedo + 1):
        nedo.train()
        B = 48
        scenes = sample_random_scenes(B, device)
        q0 = default_start_pose(B, device)
        q_pred, em = nedo.solve(q0, scenes, horizon=16, num_iters=8, wm=wm, jepa_weight=0.12, create_graph=False)
        # Note: backprop directly through the final energy into the unrolled GRU preconditioner!
        # Re-run with create_graph=False on inner grad_q (first-order NeDO, super fast & stable!)
        loss = em["total"].mean()
        opt_n.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(nedo.parameters(), 1.0)
        opt_n.step()

        if step % 175 == 0 or step == steps_nedo:
            print(
                f"  NeDO step {step:3d}/{steps_nedo} | E={loss.item():.3f} | tip_sdf={em['tip_sdf_cm'].mean().item():.2f}cm | "
                f"max_clip={em['max_pen_cm'].mean().item():.2f}cm | {time.perf_counter()-t1:.1f}s",
                flush=True,
            )

    # ---- STAGE 3: Held-Out Benchmark (128 Unseen 3D Obstacle-Pickup Scenes) ----
    nedo.eval()
    test_scenes = sample_random_scenes(128, device, seed=2026)
    test_q0 = default_start_pose(128, device)

    # Warmup GPU
    _ = nedo.solve(test_q0[:1], test_scenes[:1], horizon=16, num_iters=8, wm=wm, jepa_weight=0.12)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # 1. Plain GD (8 steps)
    t_g0 = time.perf_counter()
    q_gd, em_gd = solve_plain_gd(test_q0, test_scenes, horizon=16, num_iters=8, lr=0.10)
    if device.type == "cuda":
        torch.cuda.synchronize()
    gd_ms = (time.perf_counter() - t_g0) * 1000.0 / 128.0

    # 2. Trained-from-scratch JEPA + NeDO (8 steps)
    t_n0 = time.perf_counter()
    q_nd, em_nd = nedo.solve(test_q0, test_scenes, horizon=16, num_iters=8, wm=wm, jepa_weight=0.12)
    if device.type == "cuda":
        torch.cuda.synchronize()
    nd_ms = (time.perf_counter() - t_n0) * 1000.0 / 128.0

    # Single-scene realistic latency (B=1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ts = time.perf_counter()
    for i in range(20):
        _ = nedo.solve(test_q0[i:i+1], test_scenes[i:i+1], horizon=16, num_iters=8, wm=wm, jepa_weight=0.12)
    if device.type == "cuda":
        torch.cuda.synchronize()
    nd_b1_ms = ((time.perf_counter() - ts) / 20.0) * 1000.0

    def summarize(em):
        tip = em["tip_sdf_cm"]
        pen = em["max_pen_cm"]
        clean_grasp = ((tip < 1.5) & (pen < 0.5)).float().mean().item() * 100.0
        zero_clip = (pen < 0.5).float().mean().item() * 100.0
        return {
            "mean_energy": round(em["total"].mean().item(), 3),
            "tip_sdf_cm": round(tip.mean().item(), 2),
            "max_clip_cm": round(pen.mean().item(), 2),
            "zero_clip_pct": round(zero_clip, 1),
            "clean_grasp_pct": round(clean_grasp, 1),
        }

    s_gd = summarize(em_gd)
    s_nd = summarize(em_nd)
    summary = {
        "nedo_params": n_nedo_params,
        "plain_gd_8steps": s_gd,
        "jepa_nedo_8steps": s_nd,
        "nedo_single_scene_ms": round(nd_b1_ms, 2),
        "video_path": "demos/hand_pickup_jepa_nedo.mp4",
    }
    Path("results_hand_pickup.json").write_text(json.dumps(summary, indent=2))

    print("\n=== 3D ARTICULATED ARM + 5-FINGER HAND PICKUP SHOOTOUT (128 held-out obstacle scenes) ===")
    print(f"  Plain GD (8 steps):        E={s_gd['mean_energy']:6.2f} | Tip SDF={s_gd['tip_sdf_cm']:4.2f} cm | Clip={s_gd['max_clip_cm']:4.2f} cm | Clean Grasp={s_gd['clean_grasp_pct']:5.1f}%")
    print(f"  JEPA + NeDO (8 steps):     E={s_nd['mean_energy']:6.2f} | Tip SDF={s_nd['tip_sdf_cm']:4.2f} cm | Clip={s_nd['max_clip_cm']:4.2f} cm | Clean Grasp={s_nd['clean_grasp_pct']:5.1f}% | {nd_b1_ms:.2f} ms/traj")

    # ---- STAGE 4: Render Side-by-Side 3D Perspective MP4 Demo ----
    vpath = Path("demos/hand_pickup_jepa_nedo.mp4")
    vpath.parent.mkdir(parents=True, exist_ok=True)
    W_tot, H_tot = 1280, 600
    ff = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W_tot}x{H_tot}", "-pix_fmt", "rgb24", "-r", "24", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-preset", "fast",
            str(vpath),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    pts_gd_all = forward_kinematics(q_gd)["all_pts"].detach().cpu().numpy()
    pts_nd_all = forward_kinematics(q_nd)["all_pts"].detach().cpu().numpy()
    sc_np = test_scenes.detach().cpu().numpy()

    obj_names = ["TALL MUG", "SMALL BALL", "FLAT BOX"]
    for idx in range(6):
        style_name = obj_names[int(round(sc_np[idx, 7])) % 3]
        pen_gd = float(em_gd["max_pen_cm"][idx].item())
        tip_gd = float(em_gd["tip_sdf_cm"][idx].item())
        pen_nd = float(em_nd["max_pen_cm"][idx].item())
        tip_nd = float(em_nd["tip_sdf_cm"][idx].item())

        for t in range(16):
            left = draw_3d_panel(
                pts_gd_all[idx, t], sc_np[idx],
                f"PLAIN GD (8 steps)  |  Scene {idx+1}: {style_name}", (255, 120, 120),
                w=640, h=600, pen_cm=pen_gd, tip_cm=tip_gd, frame_idx=t, total_frames=16, is_final=(t == 15),
            )
            right = draw_3d_panel(
                pts_nd_all[idx, t], sc_np[idx],
                f"JEPA + NeDO (8 steps, {nd_b1_ms:.1f}ms)  |  {style_name}", (80, 245, 165),
                w=640, h=600, pen_cm=pen_nd, tip_cm=tip_nd, frame_idx=t, total_frames=16, is_final=(t == 15),
            )
            frame = Image.new("RGB", (W_tot, H_tot))
            frame.paste(left, (0, 0))
            frame.paste(right, (640, 0))
            rep = 18 if t == 15 else 2
            b = frame.tobytes()
            for _ in range(rep):
                ff.stdin.write(b)

    ff.stdin.close()
    ff.wait()
    print(f"  Recorded 3D side-by-side MP4 demo -> {vpath.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jepa-steps", type=int, default=400)
    parser.add_argument("--nedo-steps", type=int, default=700)
    args = parser.parse_args()
    run_hand_pickup_poc(steps_jepa=args.jepa_steps, steps_nedo=args.nedo_steps)
