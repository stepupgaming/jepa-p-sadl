"""
adapters/hand_pickup_world.py: Differentiable 3D Articulated Arm + 5-Finger Hand + SDF Scene.

100% PyTorch differentiable forward kinematics (FK) + signed-distance (SDF) collision/contact:
  - 12-DoF Articulated Arm & 5-Finger Hand:
      q[0..2]: shoulder yaw/pitch/roll -> upper arm (0.30m)
      q[3]:    elbow flexion [0.05, 2.55 rad] (hard anatomical limit!) -> forearm (0.26m)
      q[4..6]: wrist pitch/yaw/roll -> palm center
      q[7..11]: 5-finger grasp flexion (thumb + index/middle/ring/pinky) [0.0, 1.4 rad]
  - Exact 3D Scene:
      - Solid table plane at z = 0.0 (hard non-penetration SDF)
      - Target 3D object resting on table (mug/cylinder, box, or sphere) at (ox, oy, oz) with radius r
      - Table obstacle barrier between start pose and object (arm/hand must arc OVER it!)
  - Exact differentiable stiff physics energy:
      E_physics(Q, scene) = w_sdf * E_table_obstacle_collision
                          + w_grasp * E_fingertip_object_SDF_contact
                          + w_lim * E_joint_limits
                          + w_smooth * E_jerk_smoothness
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

L_UPPER = 0.30
L_FORE = 0.26
L_PALM = 0.08
L_FING = 0.065

# Joint limits (radians)
Q_MIN = torch.tensor([-1.4, -0.4, -1.2, 0.10, -1.2, -1.0, -1.2, 0.0, 0.0, 0.0, 0.0, 0.0])
Q_MAX = torch.tensor([1.4, 1.6, 1.2, 2.55, 1.2, 1.0, 1.2, 1.45, 1.45, 1.45, 1.45, 1.45])
DOF = 12


def _rot_x(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([
        torch.stack([o, z, z], dim=-1),
        torch.stack([z, c, -s], dim=-1),
        torch.stack([z, s, c], dim=-1),
    ], dim=-2)


def _rot_y(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([
        torch.stack([c, z, s], dim=-1),
        torch.stack([z, o, z], dim=-1),
        torch.stack([-s, z, c], dim=-1),
    ], dim=-2)


def _rot_z(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([
        torch.stack([c, -s, z], dim=-1),
        torch.stack([s, c, z], dim=-1),
        torch.stack([z, z, o], dim=-1),
    ], dim=-2)


def forward_kinematics(q: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Differentiable 3D Forward Kinematics for the 12-DoF Arm + 5-Finger Hand.
      q: (..., 12) joint angles
    Returns dict of 3D world positions (..., 3) or (..., 5, 3):
      shoulder, elbow, wrist, palm, knuckles (5), fingertips (5), all_joints (14, 3).
    """
    shape = q.shape[:-1]
    dev, dt = q.device, q.dtype

    # Shoulder fixed above back-left of table: (0.0, -0.32, 0.42)
    shoulder = torch.tensor([0.0, -0.32, 0.42], device=dev, dtype=dt).expand(*shape, 3)

    R_sh = _rot_z(q[..., 0]) @ _rot_x(q[..., 1]) @ _rot_y(q[..., 2])
    v_upper = torch.tensor([0.0, L_UPPER, -0.10], device=dev, dtype=dt).expand(*shape, 3)
    v_upper = v_upper / v_upper.norm(dim=-1, keepdim=True) * L_UPPER
    elbow = shoulder + torch.einsum("...ij,...j->...i", R_sh, v_upper)

    # Elbow bends along local X
    R_el = R_sh @ _rot_x(-q[..., 3] + 0.6)
    v_fore = torch.tensor([0.0, L_FORE, 0.0], device=dev, dtype=dt).expand(*shape, 3)
    wrist = elbow + torch.einsum("...ij,...j->...i", R_el, v_fore)

    R_wr = R_el @ _rot_x(q[..., 4]) @ _rot_z(q[..., 5]) @ _rot_y(q[..., 6])
    v_palm = torch.tensor([0.0, L_PALM, 0.0], device=dev, dtype=dt).expand(*shape, 3)
    palm = wrist + torch.einsum("...ij,...j->...i", R_wr, v_palm)

    # 5 fingers arranged around palm: thumb opposes from -X, 4 fingers spread across +Y/+X
    knuckle_offsets = torch.tensor([
        [-0.042, 0.025, -0.015],  # thumb
        [-0.028, 0.075,  0.005],  # index
        [-0.008, 0.080,  0.008],  # middle
        [ 0.014, 0.076,  0.005],  # ring
        [ 0.034, 0.068,  0.000],  # pinky
    ], device=dev, dtype=dt)  # (5, 3)

    knuckles = wrist.unsqueeze(-2) + torch.einsum("...ij,kj->...ki", R_wr, knuckle_offsets)

    # Finger curl directions (thumb curls inward toward +X/-Z, 4 fingers curl inward toward -Z/-Y)
    f_ang = q[..., 7:12]  # (..., 5)
    fingertips_list = []
    for fi in range(5):
        a = f_ang[..., fi]
        if fi == 0:
            # Thumb opposes inward (+X, +Y, -Z)
            fx = L_FING * (0.35 + 0.65 * torch.sin(a))
            fy = L_FING * (0.55 * torch.cos(a))
            fz = -L_FING * (0.45 * torch.sin(a))
        else:
            # 4 fingers extend along +Y and curl down (-Z) and back (-Y)
            fx = torch.zeros_like(a)
            fy = L_FING * torch.cos(a)
            fz = -L_FING * torch.sin(a)
        local_tip = torch.stack([fx, fy, fz], dim=-1)  # (..., 3)
        tip_w = knuckles[..., fi, :] + torch.einsum("...ij,...j->...i", R_wr, local_tip)
        fingertips_list.append(tip_w)

    fingertips = torch.stack(fingertips_list, dim=-2)  # (..., 5, 3)

    # Pack 14 semantic 3D keypoints for JEPA state encoding:
    # [shoulder, elbow, wrist, palm, 5 knuckles, 5 fingertips]
    all_pts = torch.cat([
        shoulder.unsqueeze(-2),
        elbow.unsqueeze(-2),
        wrist.unsqueeze(-2),
        palm.unsqueeze(-2),
        knuckles,
        fingertips,
    ], dim=-2)  # (..., 14, 3)

    return {
        "shoulder": shoulder,
        "elbow": elbow,
        "wrist": wrist,
        "palm": palm,
        "knuckles": knuckles,
        "fingertips": fingertips,
        "all_pts": all_pts,
    }


def scene_sdf_energy(q_seq: torch.Tensor, scene_vec: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Compute stiff differentiable rigid-body & SDF contact energies over a trajectory Q: (B, T, 12).
      scene_vec: (B, 8) -> [obj_x, obj_y, obj_z, obj_r, obs_x, obs_y, obs_h, grasp_style]
        grasp_style: 0=wide wrap (mug), 1=pinch (small ball), 2=top box
    """
    B, T, _ = q_seq.shape
    dev = q_seq.device
    q_min = Q_MIN.to(dev)
    q_max = Q_MAX.to(dev)

    fk = forward_kinematics(q_seq)
    pts = fk["all_pts"]            # (B, T, 14, 3)
    palm = fk["palm"]              # (B, T, 3)
    tips = fk["fingertips"]        # (B, T, 5, 3)

    obj_pos = scene_vec[:, 0:3]    # (B, 3)
    obj_r = scene_vec[:, 3]        # (B,)
    obs_x = scene_vec[:, 4]        # (B,)
    obs_y = scene_vec[:, 5]        # (B,)
    obs_h = scene_vec[:, 6]        # (B,)

    # 1. Hard Table Plane Non-Penetration (z >= 0.015m for all arm/hand joints)
    table_pen = F.relu(0.015 - pts[..., 2])
    e_table = (table_pen ** 2).mean(dim=(1, 2)) * 200.0

    # 2. Hard 3D Obstacle Box Non-Penetration (box at [obs_x +/- 0.055, obs_y +/- 0.045, z in [0, obs_h]])
    dx = (pts[..., 0] - obs_x[:, None, None]).abs() - 0.06
    dy = (pts[..., 1] - obs_y[:, None, None]).abs() - 0.045
    dz = pts[..., 2] - obs_h[:, None, None]
    # Signed distance inside box is negative when dx<0 & dy<0 & dz<0
    inside = F.relu(-dx) * F.relu(-dy) * F.relu(-dz)
    # Stronger linear+quadratic barrier so gradients push cleanly UP and OVER the obstacle!
    box_pen = torch.minimum(torch.minimum(F.relu(-dx), F.relu(-dy)), F.relu(-dz))
    e_obs = (box_pen ** 2).mean(dim=(1, 2)) * 350.0 + inside.mean(dim=(1, 2)) * 500.0

    # 3. Terminal Grasp Contact SDF (final frame T-1: fingertips clamp to exact object surface |d - r| = 0!)
    tips_end = tips[:, -1]                                 # (B, 5, 3)
    palm_end = palm[:, -1]                                 # (B, 3)
    d_tips = (tips_end - obj_pos[:, None, :]).norm(dim=-1) # (B, 5)
    # Exact surface contact (zero penetration AND zero air gap!)
    sdf_err = (d_tips - obj_r[:, None]).abs()
    pen_obj = F.relu(obj_r[:, None] - d_tips)              # extra stiff penalty for poking INSIDE the object!
    e_contact = (sdf_err ** 2).mean(dim=-1) * 80.0 + (pen_obj ** 2).mean(dim=-1) * 180.0

    # Palm should sit just behind/above the object (~r + 0.045m)
    d_palm = (palm_end - (obj_pos + torch.tensor([0.0, -0.02, 0.03], device=dev))).norm(dim=-1)
    e_palm = ((d_palm - (obj_r + 0.03)) ** 2) * 35.0

    # 4. Hard Anatomical Joint Limits
    lim_lo = F.relu(q_min - q_seq)
    lim_hi = F.relu(q_seq - q_max)
    e_lim = ((lim_lo ** 2) + (lim_hi ** 2)).mean(dim=(1, 2)) * 80.0

    # 5. Smoothness / Low Jerk (natural fluid motion, no teleporting!)
    vel = q_seq[:, 1:] - q_seq[:, :-1]
    acc = vel[:, 1:] - vel[:, :-1]
    e_smooth = (vel ** 2).mean(dim=(1, 2)) * 2.5 + (acc ** 2).mean(dim=(1, 2)) * 8.0

    total = e_table + e_obs + e_contact + e_palm + e_lim + e_smooth
    return {
        "total": total,
        "table": e_table,
        "obs": e_obs,
        "contact": e_contact,
        "palm": e_palm,
        "lim": e_lim,
        "smooth": e_smooth,
        "tip_sdf_cm": sdf_err.mean(dim=-1) * 100.0,
        "max_pen_cm": torch.maximum(table_pen.amax(dim=(1, 2)), box_pen.amax(dim=(1, 2))) * 100.0,
    }


def sample_random_scenes(B: int, device: torch.device, seed: int | None = None) -> torch.Tensor:
    """Sample diverse 3D table-top pickup scenes: [obj_x, obj_y, obj_z, obj_r, obs_x, obs_y, obs_h, style]."""
    g = torch.Generator(device=device)
    if seed is not None:
        g.manual_seed(seed)
    obj_x = torch.empty(B, device=device).uniform_(-0.14, 0.16, generator=g)
    obj_y = torch.empty(B, device=device).uniform_(0.08, 0.22, generator=g)
    style = torch.randint(0, 3, (B,), device=device, generator=g).float()
    # Radius & height depend on object type: 0=mug (0.042), 1=ball (0.030), 2=box (0.050)
    obj_r = torch.where(style == 0, 0.042, torch.where(style == 1, 0.030, 0.050))
    obj_z = obj_r + 0.015
    # Obstacle placed directly along the path between start (-0.12, -0.04) and object!
    obs_x = 0.5 * (obj_x - 0.04)
    obs_y = 0.5 * (obj_y - 0.04)
    obs_h = torch.empty(B, device=device).uniform_(0.11, 0.18, generator=g)
    return torch.stack([obj_x, obj_y, obj_z, obj_r, obs_x, obs_y, obs_h, style], dim=-1)


def default_start_pose(B: int, device: torch.device) -> torch.Tensor:
    """Natural relaxed start pose hovering cleanly above back-left of table."""
    q0 = torch.tensor([-0.35, 0.35, 0.0, 1.05, -0.15, 0.0, 0.0, 0.20, 0.20, 0.20, 0.20, 0.20], device=device)
    return q0.unsqueeze(0).expand(B, -1).clone()
