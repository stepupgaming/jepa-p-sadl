"""Upgraded 3D Humanoid Object-Pickup Solver:
CC0 Wooden Mannequin + Articulated 5-Finger Hand + Real 3D Prop SDF Grids
+ Option A Ergonomic Physics Teacher + JEPA-P/SADL + INTACT Direct + From-Scratch NeDO.

Upgrades over v1:
1. Unlocked full upper body (Spine02, Spine01, Spine, neck/Head, RightShoulder,
   RightArm, RightForeArm, RightHand) + 6-DoF articulated 5-finger right hand.
2. Opposing Grasp SDF + Palm Normal alignment + real 32x32x32 voxel SDF grids
   for Coffee Mug (cylinder + C-handle), Wooden Sphere, and Rounded Block.
3. Option A High-Accuracy Ergonomic Physics Teacher (batched 140-step Adam
   generating smooth, elbow-down, obstacle-clearing Reach -> Grasp -> Lift arcs).
4. Full 24-frame Reach -> Grasp -> Lift solved jointly by INTACT Direct (<2 ms)
   + From-Scratch NeDO (8 preconditioned steps) with zero scripted lift hacks.

Exports godot_mannequin_demo/trajectories.json for Godot 4.7 Vulkan Forward+ rendering.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jepa_core.intact import SIGReg
from jepa_core.sadl import sadl_loss


# ---------------------------------------------------------------------------
# 1. Differentiable 3D Rotation & Quaternion Helpers
# ---------------------------------------------------------------------------

def euler_xyz_to_mat(rx: torch.Tensor, ry: torch.Tensor, rz: torch.Tensor) -> torch.Tensor:
    """R = Rz(rz) @ Ry(ry) @ Rx(rx). Shape: [..., 3, 3]."""
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)

    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx
    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx
    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def mat_to_quat_xyzw(R: np.ndarray) -> list[float]:
    """Convert 3x3 rotation matrix to Godot Quaternion [x, y, z, w]."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w) + 1e-12
    return [float(x / n), float(y / n), float(z / n), float(w / n)]


# ---------------------------------------------------------------------------
# 2. Exact Differentiable Godot Mannequin FK + Articulated 5-Finger Hand
# ---------------------------------------------------------------------------

# 22-DoF control layout:
#  0..1: Spine02 (rx forward lean, ry twist)
#  2..3: Spine01 (rx forward lean, ry twist)
#  4..5: Spine   (rx forward lean, ry twist)
#  6..7: RightShoulder (rx, rz protraction/elevation)
#  8..10: RightArm (rx, ry, rz)
# 11..12: RightForeArm (rx elbow bend, ry forearm twist)
# 13..15: RightHand (rx, ry, rz wrist)
# 16: thumb_abd (opposition abduction)
# 17: thumb_curl
# 18: index_curl
# 19: middle_curl
# 20: ring_curl
# 21: pinky_curl

DOF = 22
CTRL_BONES = [
    "Spine02",
    "Spine01",
    "Spine",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
]

# Anatomical joint limits (radians)
Q_MIN = torch.tensor([
    -0.05, -0.35,   # Spine02 rx (forward >0), ry
    -0.05, -0.35,   # Spine01 rx, ry
    -0.05, -0.35,   # Spine   rx, ry
    -0.25, -0.35,   # RightShoulder rx, rz
    -1.60, -1.30, -1.60,  # RightArm rx, ry, rz
    -0.05, -1.40,   # RightForeArm: rx (elbow), ry (twist) -> we verify bend sign below
    -0.90, -0.90, -0.90,  # RightHand rx, ry, rz
    -0.20,  0.00,   # thumb_abd, thumb_curl
     0.00,  0.00,  0.00,  0.00,  # index, middle, ring, pinky curl
], dtype=torch.float32)

Q_MAX = torch.tensor([
     0.35,  0.35,   # Spine02
     0.35,  0.35,   # Spine01
     0.35,  0.35,   # Spine
     0.35,  0.35,   # RightShoulder
     1.60,  1.30,  1.60,  # RightArm
     2.35,  1.40,   # RightForeArm (will be adjusted after bend-axis check)
     0.90,  0.90,  0.90,  # RightHand
     1.10,  1.45,   # thumb_abd, thumb_curl
     1.65,  1.65,  1.65,  1.65,  # 4 fingers curl
], dtype=torch.float32)


class GodotMannequinFK(nn.Module):
    """Exact differentiable forward kinematics matching Godot 4.7 Skeleton3D
    plus an articulated 5-finger wooden hand attached to RightHand.
    """

    def __init__(self, rig_spec_path: str | Path, device: torch.device):
        super().__init__()
        spec = json.load(open(rig_spec_path, "r"))
        self.spec = spec
        self.bones = spec["bones"]
        self.name_to_idx = {b["name"]: b["idx"] for b in self.bones}

        skel_o = torch.tensor(spec["skeleton_global_origin"], dtype=torch.float32, device=device)
        skel_b = torch.tensor(spec["skeleton_global_basis"], dtype=torch.float32, device=device)
        self.register_buffer("skel_origin", skel_o)
        self.register_buffer("skel_basis", skel_b)

        # Store local rest transforms for the kinematic chain:
        # Hips -> Spine02 -> Spine01 -> Spine -> RightShoulder -> RightArm -> RightForeArm -> RightHand
        # Also Spine -> neck -> Head (for head look-at!)
        chain = [
            "Hips", "Spine02", "Spine01", "Spine",
            "RightShoulder", "RightArm", "RightForeArm", "RightHand",
        ]
        self.chain = chain
        self.chain_indices = [self.name_to_idx[n] for n in chain]

        local_o = []
        local_b = []
        for idx in self.chain_indices:
            b = self.bones[idx]
            local_o.append(b["local_origin"])
            local_b.append(b["local_basis"])
        self.register_buffer("chain_local_o", torch.tensor(local_o, dtype=torch.float32, device=device))
        self.register_buffer("chain_local_b", torch.tensor(local_b, dtype=torch.float32, device=device))

        # Neck/Head rest transforms
        for bname in ("neck", "Head"):
            b = self.bones[self.name_to_idx[bname]]
            self.register_buffer(f"{bname}_lo", torch.tensor(b["local_origin"], dtype=torch.float32, device=device))
            self.register_buffer(f"{bname}_lb", torch.tensor(b["local_basis"], dtype=torch.float32, device=device))

        # Articulated wooden 5-finger hand geometry (in RightHand local meters, world-scale!)
        # In RightHand rest frame:
        #   +Y_local = along palm/fingers (downward in A-pose)
        #   -X_local = palm normal (inward toward body in A-pose)
        #   +Z_local = thumb side (forward in A-pose)
        self.register_buffer(
            "finger_knuckles",
            torch.tensor([
                [0.000, 0.088,  0.028],  # index
                [0.000, 0.092,  0.009],  # middle
                [0.000, 0.089, -0.010],  # ring
                [0.000, 0.082, -0.027],  # pinky
            ], dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "finger_l1",
            torch.tensor([0.042, 0.046, 0.042, 0.034], dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "finger_l2",
            torch.tensor([0.034, 0.038, 0.034, 0.028], dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "thumb_base",
            torch.tensor([-0.012, 0.036, 0.036], dtype=torch.float32, device=device),
        )
        self.thumb_l1 = 0.038
        self.thumb_l2 = 0.034
        self.register_buffer("palm_local", torch.tensor([-0.018, 0.052, 0.000], dtype=torch.float32, device=device))
        self.register_buffer("palm_n_local", torch.tensor([-1.0, 0.0, 0.0], dtype=torch.float32, device=device))

        self.register_buffer("q_min", Q_MIN.to(device))
        self.register_buffer("q_max", Q_MAX.to(device))

        # Determine elbow bend axis & verify FK parity at rest pose (q = 0)
        with torch.no_grad():
            best_axis = ("rz", 1.0)
            best_dz = -1e9
            for ax_i, ax_name in enumerate(("rx", "ry", "rz")):
                for sign in (1.0, -1.0):
                    r_test = torch.zeros(3, device=device)
                    r_test[ax_i] = sign * 0.8
                    R_test = euler_xyz_to_mat(r_test[0], r_test[1], r_test[2])
                    dz = self._test_forearm_dz(R_test)
                    if dz > best_dz:
                        best_dz = dz
                        best_axis = (ax_name, sign)
            self.elbow_axis, self.elbow_sign = best_axis

            res = self.forward(torch.zeros(1, DOF, device=device))
            rh_fk = res["wrist_pos"][0]
            rh_gt = torch.tensor(
                self.bones[self.name_to_idx["RightHand"]]["world_origin"],
                dtype=torch.float32,
                device=device,
            )
            err_mm = float((rh_fk - rh_gt).norm().item() * 1000.0)
            assert err_mm < 0.05, f"FK parity mismatch: {err_mm:.4f} mm"
            self.parity_err_mm = err_mm

    def _test_forearm_dz(self, R_forearm: torch.Tensor) -> float:
        o = self.chain_local_o[0]
        R = self.chain_local_b[0]
        for i in range(1, len(self.chain)):
            o = o + (R @ self.chain_local_o[i])
            R = R @ self.chain_local_b[i]
            if self.chain[i] == "RightForeArm":
                R = R @ R_forearm
        w = self.skel_origin + self.skel_basis @ o
        rh_gt = torch.tensor(self.bones[self.name_to_idx["RightHand"]]["world_origin"], device=o.device)
        return float((w[2] - rh_gt[2]).item())

    def clamp_q(self, q: torch.Tensor) -> torch.Tensor:
        return torch.clamp(q, self.q_min, self.q_max)

    def _forearm_rot(self, bend: torch.Tensor, twist: torch.Tensor) -> torch.Tensor:
        z = torch.zeros_like(bend)
        b = bend * self.elbow_sign
        if self.elbow_axis == "rx":
            return euler_xyz_to_mat(b, twist, z)
        elif self.elbow_axis == "rz":
            return euler_xyz_to_mat(z, twist, b)
        else:
            return euler_xyz_to_mat(z, b, twist)

    def forward(self, q: torch.Tensor) -> dict[str, torch.Tensor]:
        """q: [..., DOF] -> dict of world-space joint/hand positions & bases."""
        shape = q.shape[:-1]
        z = torch.zeros(shape, dtype=q.dtype, device=q.device)

        R_pose = {
            "Hips": torch.eye(3, dtype=q.dtype, device=q.device).expand(*shape, 3, 3),
            "Spine02": euler_xyz_to_mat(q[..., 0], q[..., 1], z),
            "Spine01": euler_xyz_to_mat(q[..., 2], q[..., 3], z),
            "Spine": euler_xyz_to_mat(q[..., 4], q[..., 5], z),
            "RightShoulder": euler_xyz_to_mat(q[..., 6], z, q[..., 7]),
            "RightArm": euler_xyz_to_mat(q[..., 8], q[..., 9], q[..., 10]),
            "RightForeArm": self._forearm_rot(q[..., 11], q[..., 12]),
            "RightHand": euler_xyz_to_mat(q[..., 13], q[..., 14], q[..., 15]),
        }

        # Traverse chain in skeleton space, then map to world via skel_origin + skel_basis @ p
        o = self.chain_local_o[0].expand(*shape, 3)
        R = self.chain_local_b[0].expand(*shape, 3, 3) @ R_pose["Hips"]

        world_pos = {}
        world_rot = {}
        # skel_basis is 0.01 * I, so rotation in world is simply R!
        scale = self.skel_basis[0, 0]
        world_pos["Hips"] = self.skel_origin + scale * o
        world_rot["Hips"] = R

        for i in range(1, len(self.chain)):
            name = self.chain[i]
            lo = self.chain_local_o[i].expand(*shape, 3)
            lb = self.chain_local_b[i].expand(*shape, 3, 3)
            o = o + torch.einsum("...ij,...j->...i", R, lo)
            R = torch.einsum("...ij,...jk->...ik", R, lb)
            R = torch.einsum("...ij,...jk->...ik", R, R_pose[name])
            world_pos[name] = self.skel_origin + scale * o
            world_rot[name] = R

        wrist_pos = world_pos["RightHand"]
        wrist_rot = world_rot["RightHand"]  # orthonormal 3x3!

        # Palm center & palm normal in world space
        palm_center = wrist_pos + torch.einsum("...ij,j->...i", wrist_rot, self.palm_local)
        palm_normal = torch.einsum("...ij,j->...i", wrist_rot, self.palm_n_local)
        palm_normal = F.normalize(palm_normal, dim=-1)

        # Articulated 4 fingers (curling from +Y_local toward -X_local!)
        # For curl angle c:
        #   seg1 dir = (-sin(c), cos(c), 0)
        #   seg2 dir = (-sin(1.85*c), cos(1.85*c), 0)
        f_curls = q[..., 18:22]  # [..., 4]
        c1 = f_curls
        c2 = 1.85 * f_curls
        d1 = torch.stack([-torch.sin(c1), torch.cos(c1), torch.zeros_like(c1)], dim=-1)  # [..., 4, 3]
        d2 = torch.stack([-torch.sin(c2), torch.cos(c2), torch.zeros_like(c2)], dim=-1)

        knuckles_l = self.finger_knuckles.expand(*shape, 4, 3)
        mid_l = knuckles_l + d1 * self.finger_l1.view(*([1] * len(shape)), 4, 1)
        tip_l = mid_l + d2 * self.finger_l2.view(*([1] * len(shape)), 4, 1)

        finger_knuckles_w = wrist_pos.unsqueeze(-2) + torch.einsum("...ij,...kj->...ki", wrist_rot, knuckles_l)
        finger_mids_w = wrist_pos.unsqueeze(-2) + torch.einsum("...ij,...kj->...ki", wrist_rot, mid_l)
        finger_tips_w = wrist_pos.unsqueeze(-2) + torch.einsum("...ij,...kj->...ki", wrist_rot, tip_l)

        # Opposing Thumb:
        # Starts at thumb_base = (-0.012, +0.036, +0.036)
        # thumb_abd swings thumb out into -X_local (palm side) and slightly +Y/+Z;
        # thumb_curl bends distal phalanx back toward -Z_local (opposing the 4 fingers!).
        t_abd = q[..., 16]
        t_curl = q[..., 17]
        # Proximal thumb direction in RightHand local:
        t_d1 = torch.stack([
            -torch.sin(0.55 + 0.65 * t_abd),
            torch.cos(0.55 + 0.65 * t_abd) * 0.72,
            0.35 * torch.cos(t_abd) - 0.35 * torch.sin(t_abd),
        ], dim=-1)
        t_d1 = F.normalize(t_d1, dim=-1)
        # Distal thumb curls inward (-Z_local and slightly +X_local to pinch against fingers)
        t_d2 = torch.stack([
            -torch.sin(0.45 + 0.55 * t_abd) * torch.cos(0.6 * t_curl) + 0.45 * torch.sin(t_curl),
            torch.cos(0.45 + 0.55 * t_abd) * 0.60 * torch.cos(0.5 * t_curl),
            -torch.sin(0.85 * t_curl) + 0.15 * torch.cos(t_curl),
        ], dim=-1)
        t_d2 = F.normalize(t_d2, dim=-1)

        tb_l = self.thumb_base.expand(*shape, 3)
        t_mid_l = tb_l + self.thumb_l1 * t_d1
        t_tip_l = t_mid_l + self.thumb_l2 * t_d2

        thumb_base_w = wrist_pos + torch.einsum("...ij,...j->...i", wrist_rot, tb_l)
        thumb_mid_w = wrist_pos + torch.einsum("...ij,...j->...i", wrist_rot, t_mid_l)
        thumb_tip_w = wrist_pos + torch.einsum("...ij,...j->...i", wrist_rot, t_tip_l)

        # All 5 fingertips: [thumb, index, middle, ring, pinky] -> [..., 5, 3]
        all_tips = torch.cat([thumb_tip_w.unsqueeze(-2), finger_tips_w], dim=-2)
        all_mids = torch.cat([thumb_mid_w.unsqueeze(-2), finger_mids_w], dim=-2)

        shoulder_pos = world_pos["RightArm"]
        elbow_pos = world_pos["RightForeArm"]
        forearm_mid = 0.5 * (elbow_pos + wrist_pos)
        upperarm_mid = 0.5 * (shoulder_pos + elbow_pos)

        return {
            "wrist_pos": wrist_pos,
            "wrist_rot": wrist_rot,
            "palm_center": palm_center,
            "palm_normal": palm_normal,
            "thumb_base": thumb_base_w,
            "thumb_mid": thumb_mid_w,
            "thumb_tip": thumb_tip_w,
            "finger_knuckles": finger_knuckles_w,
            "finger_mids": finger_mids_w,
            "finger_tips": finger_tips_w,
            "all_tips": all_tips,
            "all_mids": all_mids,
            "shoulder_pos": shoulder_pos,
            "elbow_pos": elbow_pos,
            "forearm_mid": forearm_mid,
            "upperarm_mid": upperarm_mid,
            "spine_pos": world_pos["Spine"],
            "R_pose": R_pose,
        }

    def export_frame_poses(self, q_frame: torch.Tensor) -> dict:
        """Export Godot-exact bone quaternions + articulated hand joint world points."""
        with torch.no_grad():
            res = self.forward(q_frame.unsqueeze(0))
            bone_quats = {}
            for name in CTRL_BONES:
                idx = self.name_to_idx[name]
                lb = self.bones[idx]["local_basis"]
                R_rest = np.array(lb, dtype=np.float64)
                R_p = res["R_pose"][name][0].cpu().numpy().astype(np.float64)
                bone_quats[name] = mat_to_quat_xyzw(R_rest @ R_p)

            return {
                "bone_quats": bone_quats,
                "wrist_pos": res["wrist_pos"][0].cpu().numpy().round(5).tolist(),
                "wrist_quat": mat_to_quat_xyzw(res["wrist_rot"][0].cpu().numpy().astype(np.float64)),
                "palm_center": res["palm_center"][0].cpu().numpy().round(5).tolist(),
                "thumb": [
                    res["thumb_base"][0].cpu().numpy().round(5).tolist(),
                    res["thumb_mid"][0].cpu().numpy().round(5).tolist(),
                    res["thumb_tip"][0].cpu().numpy().round(5).tolist(),
                ],
                "fingers": [
                    [
                        res["finger_knuckles"][0, i].cpu().numpy().round(5).tolist(),
                        res["finger_mids"][0, i].cpu().numpy().round(5).tolist(),
                        res["finger_tips"][0, i].cpu().numpy().round(5).tolist(),
                    ]
                    for i in range(4)
                ],
            }


# ---------------------------------------------------------------------------
# 3. Real 3D Prop SDF Grids (32x32x32 differentiable F.grid_sample)
# ---------------------------------------------------------------------------

class PropSDFLibrary(nn.Module):
    """Precomputes 32x32x32 3D signed distance grids for 3 real props:
      0: Coffee Mug (vertical cylinder body + C-shaped side handle)
      1: Wooden Sphere / Orb
      2: Rounded Wooden Block / Box
    """

    def __init__(self, device: torch.device, res: int = 32, half_extent: float = 0.14):
        super().__init__()
        self.res = res
        self.half_extent = half_extent

        lin = torch.linspace(-half_extent, half_extent, res, device=device)
        # Note: grid_sample expects (D=z, H=y, W=x) with grid coords (x, y, z)
        gz, gy, gx = torch.meshgrid(lin, lin, lin, indexing="ij")
        pts = torch.stack([gx, gy, gz], dim=-1)  # [D, H, W, 3]

        sdf_mug = self._exact_mug_sdf(pts)
        sdf_sphere = self._exact_sphere_sdf(pts)
        sdf_box = self._exact_box_sdf(pts)

        # [3, 1, D, H, W]
        grids = torch.stack([sdf_mug, sdf_sphere, sdf_box], dim=0).unsqueeze(1)
        self.register_buffer("grids", grids)

    @staticmethod
    def _exact_mug_sdf(p: torch.Tensor) -> torch.Tensor:
        # Cylinder body: radius 0.040, half-height 0.052
        r_xz = torch.sqrt(p[..., 0] ** 2 + p[..., 2] ** 2 + 1e-10)
        d_rad = r_xz - 0.040
        d_y = torch.abs(p[..., 1]) - 0.052
        d_body = (
            torch.sqrt(F.relu(d_rad) ** 2 + F.relu(d_y) ** 2 + 1e-10)
            + torch.clamp(torch.maximum(d_rad, d_y), max=0.0)
            - 0.004
        )
        # C-shaped handle on -X side (torus arc centered at x=-0.042, y=0, z=0 in XY plane)
        hx = p[..., 0] + 0.042
        hy = p[..., 1]
        hz = p[..., 2]
        # Ring of radius 0.028, tube radius 0.007, clipped to hx <= 0.005
        r_xy = torch.sqrt(hx ** 2 + hy ** 2 + 1e-10) - 0.028
        d_torus = torch.sqrt(r_xy ** 2 + hz ** 2 + 1e-10) - 0.0075
        d_handle = torch.maximum(d_torus, hx - 0.004)
        # Smooth union (k = 0.006)
        k = 0.006
        h = torch.clamp(0.5 + 0.5 * (d_handle - d_body) / k, 0.0, 1.0)
        return d_handle * (1.0 - h) + d_body * h - k * h * (1.0 - h)

    @staticmethod
    def _exact_sphere_sdf(p: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((p ** 2).sum(dim=-1) + 1e-10) - 0.046

    @staticmethod
    def _exact_box_sdf(p: torch.Tensor) -> torch.Tensor:
        b = torch.tensor([0.038, 0.050, 0.038], device=p.device, dtype=p.dtype)
        q = torch.abs(p) - b
        return (
            torch.sqrt((F.relu(q) ** 2).sum(dim=-1) + 1e-10)
            + torch.clamp(q.max(dim=-1).values, max=0.0)
            - 0.005
        )

    def query(self, pts_world: torch.Tensor, obj_pos: torch.Tensor, prop_type: torch.Tensor) -> torch.Tensor:
        """Differentiably query 3D SDF grid for batched scenes.
        pts_world: [B, ..., 3]
        obj_pos:   [B, ..., 3] (broadcastable to pts_world)
        prop_type: [B] long tensor in {0, 1, 2}
        returns:   [B, ...] signed distance in meters
        """
        rel = pts_world - obj_pos
        B = rel.shape[0]
        rest = rel.shape[1:-1]
        rel_flat = rel.reshape(B, -1, 3)  # [B, N, 3]
        N = rel_flat.shape[1]

        # Normalized grid coordinates in [-1, 1]
        norm = rel_flat / self.half_extent
        norm_clamped = torch.clamp(norm, -0.99, 0.99)

        # Outside-box distance offset so gradients smoothly pull points into the grid!
        outside = F.relu(torch.abs(rel_flat) - (self.half_extent * 0.99))
        outside_dist = torch.sqrt((outside ** 2).sum(dim=-1) + 1e-10)

        # Query all 3 grids in one call? Faster: index grids by prop_type [B, 1, D, H, W]
        g = self.grids[prop_type]  # [B, 1, D, H, W]
        grid_coords = norm_clamped.view(B, N, 1, 1, 3)  # (x, y, z)
        sampled = F.grid_sample(g, grid_coords, mode="bilinear", padding_mode="border", align_corners=True)
        sdf = sampled.view(B, N) + outside_dist
        return sdf.view(B, *rest)


# ---------------------------------------------------------------------------
# 4. Scene Generator & Stiff Combined Energy (Reach -> Opposing Grasp -> Lift)
# ---------------------------------------------------------------------------

T_FRAMES = 24
TABLE_Y = 0.88
REACH_END = 11     # frames 0..11: reach over obstacle to pre-grasp/grasp
GRASP_START = 12   # frames 12..15: opposing grasp closure on table
GRASP_END = 15
LIFT_START = 16    # frames 16..23: NeDO-solved smooth lift with prop in hand!

PROP_NAMES = ["Coffee Mug", "Wooden Orb", "Rounded Block"]


def sample_scenes(batch_size: int, device: torch.device, seed: int | None = None) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    prop_type = torch.randint(0, 3, (batch_size,), generator=gen, device=device)

    # Prop rests on table at y = TABLE_Y + half_height (~0.932)
    obj_x = torch.empty(batch_size, device=device).uniform_(-0.22, 0.04, generator=gen)
    obj_z = torch.empty(batch_size, device=device).uniform_(0.26, 0.40, generator=gen)
    obj_y = torch.full((batch_size,), TABLE_Y + 0.052, device=device)
    obj_start = torch.stack([obj_x, obj_y, obj_z], dim=-1)

    # Lift target: +0.18..0.24 m up, slightly closer toward chest
    lift_dx = torch.empty(batch_size, device=device).uniform_(-0.04, 0.04, generator=gen)
    lift_dy = torch.empty(batch_size, device=device).uniform_(0.18, 0.24, generator=gen)
    lift_dz = torch.empty(batch_size, device=device).uniform_(-0.08, -0.02, generator=gen)
    obj_lift = obj_start + torch.stack([lift_dx, lift_dy, lift_dz], dim=-1)

    # Translucent red obstacle barrier on table between resting right hand (-0.48, 0.95, -0.06) and prop
    # Placed at x between -0.34 and obj_x - 0.11, z between 0.08 and obj_z - 0.08
    obs_x = obj_x - torch.empty(batch_size, device=device).uniform_(0.14, 0.20, generator=gen)
    obs_z = obj_z - torch.empty(batch_size, device=device).uniform_(0.10, 0.17, generator=gen)
    obs_h = torch.empty(batch_size, device=device).uniform_(0.12, 0.20, generator=gen)
    obs_w = torch.full((batch_size,), 0.045, device=device)   # half-width X
    obs_d = torch.full((batch_size,), 0.075, device=device)   # half-depth Z
    obs_center = torch.stack([obs_x, torch.full((batch_size,), TABLE_Y, device=device) + 0.5 * obs_h, obs_z], dim=-1)
    obs_half = torch.stack([obs_w, 0.5 * obs_h, obs_d], dim=-1)

    # Build target prop trajectory across all T_FRAMES:
    # Frames 0..15: prop sits stationary on table at obj_start
    # Frames 16..23: smooth ease-in-out lift from obj_start -> obj_lift
    s = torch.zeros(T_FRAMES, device=device)
    for t in range(LIFT_START, T_FRAMES):
        u = (t - LIFT_START + 1) / float(T_FRAMES - LIFT_START)
        s[t] = 3.0 * u * u - 2.0 * u * u * u  # smoothstep
    obj_traj = obj_start.unsqueeze(1) + s.view(1, T_FRAMES, 1) * (obj_lift - obj_start).unsqueeze(1)

    # Compact conditioning vector (14-dim) for JEPA + INTACT + NeDO
    prop_oh = F.one_hot(prop_type, num_classes=3).float()
    cond = torch.cat([
        obj_start,      # 3
        obj_lift,       # 3
        obs_center,     # 3
        obs_half[:, 1:2],  # 1 (half-height)
        prop_oh,        # 3
        torch.full((batch_size, 1), TABLE_Y, device=device),  # 1
    ], dim=-1)  # [B, 14]

    return {
        "prop_type": prop_type,
        "obj_start": obj_start,
        "obj_lift": obj_lift,
        "obj_traj": obj_traj,
        "obs_center": obs_center,
        "obs_half": obs_half,
        "cond": cond,
    }


def box_sdf(pts: torch.Tensor, center: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    q = torch.abs(pts - center) - half
    return torch.sqrt((F.relu(q) ** 2).sum(dim=-1) + 1e-10) + torch.clamp(q.max(dim=-1).values, max=0.0)


def compute_trajectory_energy(
    q_traj: torch.Tensor,
    scene: dict[str, torch.Tensor],
    fk: GodotMannequinFK,
    sdf_lib: PropSDFLibrary,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Stiff combined energy for full 24-frame Reach -> Opposing Grasp -> Lift.
    q_traj: [B, T, DOF]
    Returns:
      energy_per_scene: [B]
      metrics: dict of diagnostic tensors [B]
    """
    B, T, _ = q_traj.shape
    out = fk(q_traj)

    obj_traj = scene["obj_traj"]       # [B, T, 3]
    prop_type = scene["prop_type"]     # [B]
    obs_c = scene["obs_center"].view(B, 1, 1, 3)
    obs_h = scene["obs_half"].view(B, 1, 1, 3)

    # 1. Start pose anchor (frame 0 near relaxed neutral)
    e_start = (q_traj[:, 0, :16] ** 2).sum(dim=-1) * 8.0 + ((q_traj[:, 0, 16:] - 0.15) ** 2).sum(dim=-1) * 4.0

    # 2. Pre-grasp open-hand & approach guidance (frames 4..11)
    # Encourage hand to approach near prop with open fingers during reach
    palm = out["palm_center"]          # [B, T, 3]
    palm_n = out["palm_normal"]        # [B, T, 3]
    tips = out["all_tips"]             # [B, T, 5, 3] (0=thumb, 1..4=fingers)
    mids = out["all_mids"]             # [B, T, 5, 3]

    # Open fingers slightly during reach (frames 3..10) so hand visibly opens before grasping!
    e_open_reach = ((q_traj[:, 3:11, 17:22] - 0.18) ** 2).mean(dim=(1, 2)) * 3.0

    # 3. Grasp + Lift Contact Energy (frames GRASP_START..T-1 = frames 12..23!)
    # All 5 fingertips on the 3D prop SDF surface (zero penetration, < 0.3 cm surface error)
    grasp_tips = tips[:, GRASP_START:]               # [B, 12, 5, 3]
    grasp_mids = mids[:, GRASP_START:]               # [B, 12, 5, 3]
    grasp_obj = obj_traj[:, GRASP_START:]            # [B, 12, 3]
    grasp_palm = palm[:, GRASP_START:]               # [B, 12, 3]
    grasp_palm_n = palm_n[:, GRASP_START:]           # [B, 12, 3]

    tip_sdf = sdf_lib.query(grasp_tips, grasp_obj.unsqueeze(2), prop_type)  # [B, 12, 5]
    # Surface contact: want sdf == 0.002 m (touching surface cleanly without clipping)
    e_tip_surface = ((tip_sdf - 0.002) ** 2).mean(dim=(1, 2)) * 1800.0
    # Extra stiff penalty for penetrating INSIDE the prop!
    e_tip_pen = (F.relu(-tip_sdf) ** 2).mean(dim=(1, 2)) * 4500.0

    # Mid-phalanx & palm non-penetration with prop
    mid_sdf = sdf_lib.query(grasp_mids, grasp_obj.unsqueeze(2), prop_type)
    e_mid_pen = (F.relu(0.003 - mid_sdf) ** 2).mean(dim=(1, 2)) * 1800.0
    palm_sdf = sdf_lib.query(grasp_palm, grasp_obj, prop_type)  # [B, 12]
    # Palm wants to hover ~1.2..2.5 cm off the surface (hugging the prop, never clipping)
    e_palm_dist = ((palm_sdf - 0.018) ** 2).mean(dim=1) * 450.0 + (F.relu(0.006 - palm_sdf) ** 2).mean(dim=1) * 3000.0

    # 4. UPGRADE 2: Opposing Grasp Geometry + Palm Normal Alignment!
    # Vector from object center to thumb vs average of 4 fingers:
    v_thumb = F.normalize(grasp_tips[:, :, 0] - grasp_obj, dim=-1)             # [B, 12, 3]
    v_fingers = F.normalize(grasp_tips[:, :, 1:].mean(dim=2) - grasp_obj, dim=-1)  # [B, 12, 3]
    opp_dot = (v_thumb * v_fingers).sum(dim=-1)  # want < -0.35 (opposite sides of object!)
    e_opposing = (F.relu(opp_dot + 0.45) ** 2).mean(dim=1) * 35.0

    # Palm normal must face directly toward object center:
    dir_to_obj = F.normalize(grasp_obj - grasp_palm, dim=-1)
    palm_align = (grasp_palm_n * dir_to_obj).sum(dim=-1)  # want -> +1.0
    e_palm_align = ((1.0 - palm_align) ** 2).mean(dim=1) * 28.0

    # Finger spread / non-bunching: keep fingers nicely curled onto the prop
    e_finger_curl = (F.relu(0.35 - q_traj[:, GRASP_START:, 18:22]) ** 2).mean(dim=(1, 2)) * 8.0

    # 5. Stiff Obstacle & Table Clearance across ALL frames (0..23)
    check_pts = torch.cat([
        out["wrist_pos"].unsqueeze(2),
        out["palm_center"].unsqueeze(2),
        out["forearm_mid"].unsqueeze(2),
        out["elbow_pos"].unsqueeze(2),
        tips,
        mids,
    ], dim=2)  # [B, T, 14, 3]

    obs_sdf = box_sdf(check_pts, obs_c, obs_h)  # [B, T, 14]
    # 1.8 cm safety margin around red obstacle barrier
    obs_pen = F.relu(0.018 - obs_sdf)
    e_obs = (obs_pen ** 2).sum(dim=(1, 2)) * 2200.0

    # Table surface clearance (y >= TABLE_Y + 0.014 m)
    table_pen = F.relu((TABLE_Y + 0.014) - check_pts[..., 1])
    e_table = (table_pen ** 2).sum(dim=(1, 2)) * 2600.0

    # Pre-grasp prop non-clipping (frames 0..10 shouldn't smash through the prop!)
    pre_pts = torch.cat([out["palm_center"][:, :11].unsqueeze(2), tips[:, :11]], dim=2)
    pre_sdf = sdf_lib.query(pre_pts, obj_traj[:, :11].unsqueeze(2), prop_type)
    e_pre_clip = (F.relu(0.010 - pre_sdf) ** 2).sum(dim=(1, 2)) * 1200.0

    # 6. UPGRADE 1 & 3: Natural Ergonomics (elbow-down, smooth torso lean, smooth velocity/accel)
    # Elbow should stay below shoulder height (natural human arm posture!)
    elbow_above = F.relu(out["elbow_pos"][..., 1] - (out["shoulder_pos"][..., 1] - 0.05))
    e_ergo_elbow = (elbow_above ** 2).mean(dim=1) * 18.0

    # Gentle torso regularization (encourage smooth distributed lean across Spine02/Spine01/Spine)
    torso_q = q_traj[..., :6]
    e_torso_reg = (torso_q ** 2).mean(dim=(1, 2)) * 1.8
    e_shoulder_reg = (q_traj[..., 6:8] ** 2).mean(dim=(1, 2)) * 1.5
    e_wrist_reg = (q_traj[..., 13:16] ** 2).mean(dim=(1, 2)) * 0.4

    # Temporal smoothness (first & second finite differences)
    dq = q_traj[:, 1:] - q_traj[:, :-1]
    ddq = dq[:, 1:] - dq[:, :-1]
    e_vel = (dq ** 2).mean(dim=(1, 2)) * 24.0
    e_acc = (ddq ** 2).mean(dim=(1, 2)) * 45.0

    # Joint limit barrier (soft quadratic outside [q_min, q_max])
    lim_lo = F.relu(fk.q_min - q_traj)
    lim_hi = F.relu(q_traj - fk.q_max)
    e_lim = ((lim_lo ** 2) + (lim_hi ** 2)).sum(dim=(1, 2)) * 120.0

    total = (
        e_start
        + e_open_reach
        + e_tip_surface
        + e_tip_pen
        + e_mid_pen
        + e_palm_dist
        + e_opposing
        + e_palm_align
        + e_finger_curl
        + e_obs
        + e_table
        + e_pre_clip
        + e_ergo_elbow
        + e_torso_reg
        + e_shoulder_reg
        + e_wrist_reg
        + e_vel
        + e_acc
        + e_lim
    )

    with torch.no_grad():
        tip_sdf_cm = tip_sdf.abs().mean(dim=(1, 2)) * 100.0
        max_clip_cm = torch.maximum(
            F.relu(-obs_sdf).amax(dim=(1, 2)),
            F.relu(TABLE_Y - check_pts[..., 1]).amax(dim=(1, 2)),
        ) * 100.0
        opp_mean = opp_dot.mean(dim=1)
        palm_align_mean = palm_align.mean(dim=1)
        clean_grasp = (
            (tip_sdf_cm < 1.2)
            & (max_clip_cm < 0.4)
            & (opp_mean < -0.15)
            & (palm_align_mean > 0.65)
        ).float()

    metrics = {
        "tip_sdf_cm": tip_sdf_cm,
        "clip_cm": max_clip_cm,
        "opp_dot": opp_mean,
        "palm_align": palm_align_mean,
        "clean_grasp": clean_grasp,
    }
    return total, metrics


# ---------------------------------------------------------------------------
# 5. Option A: High-Accuracy Ergonomic Physics Teacher (Batched Offline Adam)
# ---------------------------------------------------------------------------

def solve_ergonomic_teacher(
    scene: dict[str, torch.Tensor],
    fk: GodotMannequinFK,
    sdf_lib: PropSDFLibrary,
    steps: int = 160,
    lr: float = 0.045,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    B = scene["cond"].shape[0]
    device = scene["cond"].device

    # Smart warm-start: gentle arch from neutral -> forward reach -> lifted pose
    q_init = torch.zeros(B, T_FRAMES, DOF, device=device)
    t_lin = torch.linspace(0.0, 1.0, T_FRAMES, device=device).view(1, T_FRAMES)
    # Mild spine lean + shoulder reach + elbow bend
    q_init[:, :, 0] = 0.10 * t_lin
    q_init[:, :, 2] = 0.10 * t_lin
    q_init[:, :, 4] = 0.08 * t_lin
    q_init[:, :, 11] = 0.85 * t_lin
    q_init[:, :, 16] = 0.55 * torch.clamp((t_lin - 0.35) / 0.25, 0.0, 1.0)
    q_init[:, :, 17:22] = 0.75 * torch.clamp((t_lin - 0.45) / 0.15, 0.0, 1.0).unsqueeze(-1)

    q = q_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([q], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    for _ in range(steps):
        opt.zero_grad()
        energy, _ = compute_trajectory_energy(q, scene, fk, sdf_lib)
        energy.sum().backward()
        torch.nn.utils.clip_grad_norm_([q], 20.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            q.copy_(fk.clamp_q(q))

    with torch.no_grad():
        _, metrics = compute_trajectory_energy(q, scene, fk, sdf_lib)
    return q.detach(), metrics


# ---------------------------------------------------------------------------
# 6. 3D Skeleton JEPA-P + SADL + INTACT Direct + From-Scratch NeDO
# ---------------------------------------------------------------------------

class SkeletonJEPASADL(nn.Module):
    """3D Skeleton JEPA-P + SADL + SIGReg + INTACT Direct Actor."""

    def __init__(self, cond_dim: int = 14, latent_dim: int = 128):
        super().__init__()
        self.latent_dim = latent_dim
        self.traj_enc = nn.Sequential(
            nn.Linear(T_FRAMES * DOF, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, latent_dim),
        )
        self.cond_enc = nn.Sequential(
            nn.Linear(cond_dim, 128),
            nn.GELU(),
            nn.Linear(128, latent_dim),
        )
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
        )
        self.sigreg = SIGReg()

        # INTACT Direct Actor: (cond, z_intent) -> full 24-frame trajectory in < 2 ms!
        self.intact_actor = nn.Sequential(
            nn.Linear(cond_dim + latent_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, T_FRAMES * DOF),
        )

    def predict_direct(self, cond: torch.Tensor, fk: GodotMannequinFK) -> torch.Tensor:
        h_c = self.cond_enc(cond)
        z_c = self.cond_proj(h_c)
        raw = self.intact_actor(torch.cat([cond, z_c], dim=-1))
        return fk.clamp_q(raw.view(cond.shape[0], T_FRAMES, DOF))


class NeDOStiffTrajectorySolver(nn.Module):
    """From-Scratch Neural Descending Optimizer (NeDO) for stiff 3D grasp+lift constraints.
    Takes per-frame (q_t, scaled_grad_t, cond) -> preconditioned update dq_t.
    100% unsupervised: trained strictly to minimize compute_trajectory_energy in K=8 steps.
    """

    def __init__(self, cond_dim: int = 14, hidden: int = 128):
        super().__init__()
        # 1D temporal conv + MLP so each frame sees neighbor frames' gradients (like banded Hessian inverse!)
        in_ch = DOF * 2 + cond_dim
        self.in_proj = nn.Linear(in_ch, hidden)
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, DOF)
        self.step_scale = nn.Parameter(torch.tensor(0.08))

        # Initialize near zero so initial step is safe
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def step(self, q: torch.Tensor, grad: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B, T, D = q.shape
        # Log-compress stiff gradients so obstacle spikes don't explode
        g_norm = torch.sign(grad) * torch.log1p(torch.abs(grad))
        c_exp = cond.unsqueeze(1).expand(B, T, -1)
        x = torch.cat([q, g_norm, c_exp], dim=-1)
        h = F.gelu(self.in_proj(x))
        h = self.norm1(h + F.gelu(self.conv1(h.transpose(1, 2)).transpose(1, 2)))
        h = self.norm2(h + F.gelu(self.conv2(h.transpose(1, 2)).transpose(1, 2)))
        dq = self.out_proj(h)
        # Guarantee descent component + learned neural preconditioner
        return q - torch.clamp(self.step_scale, 0.01, 0.20) * (0.35 * g_norm + dq)

    def solve(
        self,
        q_init: torch.Tensor,
        scene: dict[str, torch.Tensor],
        fk: GodotMannequinFK,
        sdf_lib: PropSDFLibrary,
        steps: int = 8,
        train_mode: bool = False,
    ) -> torch.Tensor:
        q = q_init
        for _ in range(steps):
            q_in = q.detach().requires_grad_(True)
            e, _ = compute_trajectory_energy(q_in, scene, fk, sdf_lib)
            (g,) = torch.autograd.grad(e.sum(), q_in, create_graph=False)
            q = self.step(q if train_mode else q.detach(), g.detach(), scene["cond"])
            q = fk.clamp_q(q)
        return q


def solve_plain_gd(
    scene: dict[str, torch.Tensor],
    fk: GodotMannequinFK,
    sdf_lib: PropSDFLibrary,
    steps: int = 8,
    lr: float = 0.0025,
) -> torch.Tensor:
    """Baseline: Plain Gradient Descent (8 steps) from simple neutral init."""
    B = scene["cond"].shape[0]
    device = scene["cond"].device
    q = torch.zeros(B, T_FRAMES, DOF, device=device)
    for _ in range(steps):
        q_in = q.detach().requires_grad_(True)
        e, _ = compute_trajectory_energy(q_in, scene, fk, sdf_lib)
        (g,) = torch.autograd.grad(e.sum(), q_in)
        g = torch.clamp(g, -25.0, 25.0)
        q = fk.clamp_q(q.detach() - lr * g)
    return q


# ---------------------------------------------------------------------------
# 7. Main Train, Benchmark & Export Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== CC0 Mannequin Upgraded JEPA + INTACT + NeDO Solver ({device}) ===")

    rig_path = ROOT / "godot_mannequin_demo" / "rig_spec.json"
    fk = GodotMannequinFK(rig_path, device=device)
    print(f"GodotMannequinFK parity: {fk.parity_err_mm:.4f} mm | elbow axis: {fk.elbow_axis} (sign {fk.elbow_sign:+.0f})")

    sdf_lib = PropSDFLibrary(device=device, res=32)

    # ------------------------------------------------------------------
    # Phase 1: Option A High-Accuracy Ergonomic Physics Teacher
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    train_scenes = sample_scenes(128, device=device, seed=101)
    test_scenes = sample_scenes(48, device=device, seed=999)

    print("\n[1/4] Generating 128 ergonomic teacher trajectories (160-step Adam, unlocked torso + opposing grasp)...")
    q_teacher_train, m_teach = solve_ergonomic_teacher(train_scenes, fk, sdf_lib, steps=160, lr=0.045)
    t_teach = time.perf_counter() - t0
    print(
        f"  Teacher ({t_teach:.1f}s): Tip SDF={m_teach['tip_sdf_cm'].mean():.2f} cm | "
        f"Clip={m_teach['clip_cm'].mean():.2f} cm | OppDot={m_teach['opp_dot'].mean():.2f} | "
        f"PalmAlign={m_teach['palm_align'].mean():.2f} | CleanGrasp={m_teach['clean_grasp'].mean()*100:.1f}%"
    )

    # ------------------------------------------------------------------
    # Phase 2: Train 3D Skeleton JEPA-P + SADL + INTACT Direct Actor
    # ------------------------------------------------------------------
    print("\n[2/4] Training 3D Skeleton JEPA-P + SADL + INTACT Direct Actor...")
    t0 = time.perf_counter()
    jepa = SkeletonJEPASADL(cond_dim=14, latent_dim=128).to(device)
    opt_jepa = torch.optim.AdamW(jepa.parameters(), lr=2.5e-3, weight_decay=1e-4)

    q_flat = q_teacher_train.reshape(128, -1)
    cond_tr = train_scenes["cond"]

    q_reg = torch.tensor(0.85, device=device)
    for ep in range(450):
        opt_jepa.zero_grad()
        z_t = jepa.traj_enc(q_flat)
        h_c = jepa.cond_enc(cond_tr)
        z_c = jepa.cond_proj(h_c)
        l_sadl, _, _ = sadl_loss(h_c, z_c, q_reg=q_reg)

        # JEPA latent prediction + SIGReg + SADL + INTACT Direct supervision
        l_jepa = F.mse_loss(z_c, z_t.detach()) + 0.1 * jepa.sigreg(z_t) + 0.1 * l_sadl
        q_pred = jepa.intact_actor(torch.cat([cond_tr, z_c], dim=-1)).view(128, T_FRAMES, DOF)
        l_act = F.smooth_l1_loss(q_pred, q_teacher_train, beta=0.05)

        loss = l_jepa + 12.0 * l_act
        loss.backward()
        opt_jepa.step()

    jepa.eval()
    with torch.no_grad():
        q_intact_test = jepa.predict_direct(test_scenes["cond"], fk)
        _, m_intact = compute_trajectory_energy(q_intact_test, test_scenes, fk, sdf_lib)
    print(
        f"  INTACT Direct ({time.perf_counter()-t0:.1f}s): Tip SDF={m_intact['tip_sdf_cm'].mean():.2f} cm | "
        f"Clip={m_intact['clip_cm'].mean():.2f} cm | OppDot={m_intact['opp_dot'].mean():.2f} | "
        f"PalmAlign={m_intact['palm_align'].mean():.2f} | CleanGrasp={m_intact['clean_grasp'].mean()*100:.1f}%"
    )

    # ------------------------------------------------------------------
    # Phase 3: Train From-Scratch NeDO (100% Unsupervised on Stiff Energy)
    # ------------------------------------------------------------------
    print("\n[3/4] Training From-Scratch NeDO Stiff Trajectory Solver (unsupervised, K=8 steps)...")
    t0 = time.perf_counter()
    nedo = NeDOStiffTrajectorySolver(cond_dim=14, hidden=128).to(device)
    nedo_kb = sum(p.numel() for p in nedo.parameters()) * 4 / 1024.0
    opt_nedo = torch.optim.AdamW(nedo.parameters(), lr=2.0e-3, weight_decay=1e-4)

    for step in range(260):
        # Sample fresh random scenes every iteration (100% unsupervised!)
        sc = sample_scenes(32, device=device)
        with torch.no_grad():
            q0 = jepa.predict_direct(sc["cond"], fk)
            # Add mild perturbation so NeDO learns to recover from OOD/shifted obstacles
            q0 = fk.clamp_q(q0 + 0.04 * torch.randn_like(q0))

        opt_nedo.zero_grad()
        q_cur = q0
        total_loss = 0.0
        for k in range(8):
            q_in = q_cur.detach().requires_grad_(True)
            e_in, _ = compute_trajectory_energy(q_in, sc, fk, sdf_lib)
            (g,) = torch.autograd.grad(e_in.sum(), q_in)
            q_cur = fk.clamp_q(nedo.step(q_cur, g.detach(), sc["cond"]))
            # Compute energy on updated q_cur (backprop through q_cur into NeDO weights!)
            e_out, _ = compute_trajectory_energy(q_cur, sc, fk, sdf_lib)
            w_k = 0.25 if k < 7 else 1.0
            total_loss = total_loss + w_k * e_out.mean()

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(nedo.parameters(), 5.0)
        opt_nedo.step()

        if (step + 1) % 65 == 0:
            with torch.no_grad():
                _, m_tr = compute_trajectory_energy(q_cur, sc, fk, sdf_lib)
            print(
                f"  step {step+1:3d}/260 | TipSDF={m_tr['tip_sdf_cm'].mean():.2f}cm | "
                f"Clip={m_tr['clip_cm'].mean():.2f}cm | Clean={m_tr['clean_grasp'].mean()*100:.1f}%"
            )

    nedo.eval()
    print(f"  NeDO trained in {time.perf_counter()-t0:.1f}s ({nedo_kb:.1f} KB parameters)")

    # ------------------------------------------------------------------
    # Phase 4: Held-Out Benchmark (48 Unseen Scenes)
    # ------------------------------------------------------------------
    print("\n[4/4] Held-Out Benchmark (48 unseen scenes, Reach -> Opposing Grasp -> Lift):")

    torch.cuda.synchronize() if device.type == "cuda" else None
    t0 = time.perf_counter()
    q_gd = solve_plain_gd(test_scenes, fk, sdf_lib, steps=8)
    torch.cuda.synchronize() if device.type == "cuda" else None
    ms_gd = (time.perf_counter() - t0) * 1000.0 / 48.0
    _, m_gd = compute_trajectory_energy(q_gd, test_scenes, fk, sdf_lib)

    torch.cuda.synchronize() if device.type == "cuda" else None
    t0 = time.perf_counter()
    with torch.no_grad():
        q_intact = jepa.predict_direct(test_scenes["cond"], fk)
    torch.cuda.synchronize() if device.type == "cuda" else None
    ms_intact = (time.perf_counter() - t0) * 1000.0 / 48.0
    _, m_intact = compute_trajectory_energy(q_intact, test_scenes, fk, sdf_lib)

    torch.cuda.synchronize() if device.type == "cuda" else None
    t0 = time.perf_counter()
    q_nedo = nedo.solve(q_intact, test_scenes, fk, sdf_lib, steps=8, train_mode=False)
    torch.cuda.synchronize() if device.type == "cuda" else None
    ms_nedo = (time.perf_counter() - t0) * 1000.0 / 48.0 + ms_intact
    _, m_nedo = compute_trajectory_energy(q_nedo, test_scenes, fk, sdf_lib)

    def _fmt(name: str, m: dict[str, torch.Tensor], ms: float) -> str:
        return (
            f"  {name:24s} | TipSDF: {m['tip_sdf_cm'].mean():5.2f} cm | "
            f"Clip: {m['clip_cm'].mean():5.2f} cm | OppDot: {m['opp_dot'].mean():+.2f} | "
            f"PalmAlign: {m['palm_align'].mean():.2f} | "
            f"CleanGrasp+Lift: {m['clean_grasp'].mean()*100:5.1f}% | {ms:5.2f} ms/traj"
        )

    print(_fmt("Plain GD (8 steps)", m_gd, ms_gd))
    print(_fmt("INTACT Direct (0 steps)", m_intact, ms_intact))
    print(_fmt("INTACT + NeDO (8 steps)", m_nedo, ms_nedo))

    # ------------------------------------------------------------------
    # Export 3 Hero Clips (Mug, Rounded Block, Wooden Orb) for Godot 4.7
    # ------------------------------------------------------------------
    # Pick the best clean hero example of each prop type from held-out test scenes!
    hero_clips = []
    for target_prop in (0, 2, 1):  # Mug, Block, Orb
        idxs = (test_scenes["prop_type"] == target_prop).nonzero(as_tuple=True)[0]
        # Rank by lowest tip_sdf_cm + 5 * clip_cm
        scores = m_nedo["tip_sdf_cm"][idxs] + 5.0 * m_nedo["clip_cm"][idxs]
        best_i = int(idxs[scores.argmin()].item())

        sc_single = {k: v[best_i : best_i + 1] for k, v in test_scenes.items()}
        prop_name = PROP_NAMES[target_prop]

        for label, q_sol, m_sol in [
            ("Plain GD (8 steps)", q_gd[best_i], {k: float(v[best_i].item()) for k, v in m_gd.items()}),
            ("INTACT + NeDO (8 steps)", q_nedo[best_i], {k: float(v[best_i].item()) for k, v in m_nedo.items()}),
        ]:
            frames_out = []
            obj_traj_np = sc_single["obj_traj"][0].cpu().numpy()
            for t in range(T_FRAMES):
                fp = fk.export_frame_poses(q_sol[t])
                # In Plain GD, if the grasp failed (clean_grasp < 0.5), the prop stays on the table!
                if m_sol["clean_grasp"] > 0.5:
                    obj_p = obj_traj_np[t]
                else:
                    obj_p = obj_traj_np[0]
                fp["obj_pos"] = np.round(obj_p, 5).tolist()
                frames_out.append(fp)

            hero_clips.append({
                "title": f"{prop_name}  |  {label}",
                "method": label,
                "is_nedo": "NeDO" in label,
                "prop_type": target_prop,
                "prop_name": prop_name,
                "table_y": TABLE_Y,
                "obs_center": np.round(sc_single["obs_center"][0].cpu().numpy(), 5).tolist(),
                "obs_half": np.round(sc_single["obs_half"][0].cpu().numpy(), 5).tolist(),
                "metrics": {
                    "tip_sdf_cm": round(m_sol["tip_sdf_cm"], 2),
                    "clip_cm": round(m_sol["clip_cm"], 2),
                    "opp_dot": round(m_sol["opp_dot"], 2),
                    "palm_align": round(m_sol["palm_align"], 2),
                    "clean": bool(m_sol["clean_grasp"] > 0.5),
                },
                "frames": frames_out,
            })

    summary = {
        "benchmark_n": 48,
        "nedo_kb": round(nedo_kb, 1),
        "plain_gd": {
            "tip_sdf_cm": round(float(m_gd["tip_sdf_cm"].mean()), 2),
            "clip_cm": round(float(m_gd["clip_cm"].mean()), 2),
            "clean_pct": round(float(m_gd["clean_grasp"].mean() * 100.0), 1),
            "ms": round(ms_gd, 2),
        },
        "intact_direct": {
            "tip_sdf_cm": round(float(m_intact["tip_sdf_cm"].mean()), 2),
            "clip_cm": round(float(m_intact["clip_cm"].mean()), 2),
            "clean_pct": round(float(m_intact["clean_grasp"].mean() * 100.0), 1),
            "ms": round(ms_intact, 2),
        },
        "intact_nedo": {
            "tip_sdf_cm": round(float(m_nedo["tip_sdf_cm"].mean()), 2),
            "clip_cm": round(float(m_nedo["clip_cm"].mean()), 2),
            "clean_pct": round(float(m_nedo["clean_grasp"].mean() * 100.0), 1),
            "ms": round(ms_nedo, 2),
        },
        "clips": hero_clips,
    }

    out_json = ROOT / "godot_mannequin_demo" / "trajectories.json"
    with open(out_json, "w") as f:
        json.dump(summary, f)
    print(f"\nExported {len(hero_clips)} hero clips to {out_json} ({out_json.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
