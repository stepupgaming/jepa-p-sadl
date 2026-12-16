"""MPFB2 53-Bone Stock CC0 Human + Dense 84-Point Hand-Web Contact Net
+ Real BitRobot/RoboMoCap (CC BY 4.0) Human Motion Priors
+ 6-Object 3D SDF Grids + JEPA-P/SADL + INTACT Direct + From-Scratch NeDO.

Key upgrades:
1. Real 53-bone stock CC0 MakeHuman2 (MPFB2 game_engine) rig with all 15
   real skinned right-hand finger bones (3 joints per finger + thumb).
2. Dense 84-point Hand-Web Contact Net draped across the inner palm (24 pts),
   thumb-index webbing (10 pts), and all 15 palmar finger pads (50 pts).
3. Real 120 Hz BitRobot/RoboMoCap (CC BY 4.0) human reach speed & mid-air
   finger pre-shaping profiles extracted from SM01-SM06.
4. 6 diverse 3D objects voxelized into differentiable 32x32x32 SDF grids:
   Coffee Mug, Water Bottle, Claw Hammer, Ceramic Bowl, Rounded Block, Copper Orb.
5. Full 24-frame Reach -> Hand-Web Wrap -> Lift solved by INTACT Direct (<1 ms)
   + From-Scratch Unsupervised NeDO (8 steps, ~450 KB).
"""
from __future__ import annotations

import json
import math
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
# 1. Rotation & Quaternion Helpers
# ---------------------------------------------------------------------------

def euler_xyz_to_mat(rx: torch.Tensor, ry: torch.Tensor, rz: torch.Tensor) -> torch.Tensor:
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


def rodrigues_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Differentiable Rodrigues rotation matrix around unit axis [3] by angle [...]."""
    # axis: [3], angle: [...] -> [..., 3, 3]
    c = torch.cos(angle)
    s = torch.sin(angle)
    one_c = 1.0 - c
    ux, uy, uz = axis[0], axis[1], axis[2]

    r00 = c + ux * ux * one_c
    r01 = ux * uy * one_c - uz * s
    r02 = ux * uz * one_c + uy * s
    r10 = uy * ux * one_c + uz * s
    r11 = c + uy * uy * one_c
    r12 = uy * uz * one_c - ux * s
    r20 = uz * ux * one_c - uy * s
    r21 = uz * uy * one_c + ux * s
    r22 = c + uz * uz * one_c

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def mat_to_quat_xyzw(R: np.ndarray) -> list[float]:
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
# 2. Extract Real Human Motion Priors from BitRobot/RoboMoCap (CC BY 4.0)
# ---------------------------------------------------------------------------

def load_robomocap_priors(data_dir: Path, t_frames: int = 24) -> dict[str, np.ndarray]:
    """Extract real 120 Hz human reach velocity & mid-air finger pre-shaping
    profiles from BitRobot/robomocap (CC BY 4.0, SM01-SM06).
    """
    sm_files = sorted(data_dir.glob("SM*_smplx.npz"))
    if not sm_files:
        return {
            "n_frames": 0,
            "preshape_curl": np.linspace(0.25, 0.15, 12, dtype=np.float32),
            "lift_curve": np.linspace(0.0, 1.0, 8, dtype=np.float32),
            "finger_synergy": np.array([1.0, 1.05, 0.95], dtype=np.float32),
        }

    total_frames = 0
    curl_samples = []
    lift_curves = []

    for fpath in sm_files:
        d = np.load(fpath, allow_pickle=True)
        rh = d["right_hand_pose"]      # [N, 15, 3] axis-angle
        tw = d["T_world_wrist"][:, 1]  # [N, 4, 4] right wrist
        valid = d["valid"]
        total_frames += int(valid.sum())

        # Compute per-frame right-hand curl magnitude (mean norm over 12 finger joints)
        curl_mag = np.linalg.norm(rh[valid, :12, :], axis=-1).mean(axis=-1)
        if len(curl_mag) > 240:
            # Sample 1.5s windows (180 frames at 120 Hz) around wrist height rises (real lifts!)
            wy = tw[valid, 1, 3]
            # Smooth derivative of wrist Y
            dy = wy[60:] - wy[:-60]
            peaks = np.argsort(dy)[-12:]
            for p in peaks:
                if p >= 60 and p + 120 < len(wy):
                    seg_y = wy[p : p + 90]
                    span = float(seg_y.max() - seg_y.min())
                    if span > 0.12:
                        norm_y = (seg_y - seg_y[0]) / (span + 1e-6)
                        idx8 = np.linspace(0, len(norm_y) - 1, 8).astype(int)
                        lift_curves.append(np.clip(norm_y[idx8], 0.0, 1.0))
                    seg_c = curl_mag[p - 60 : p + 30]
                    idx12 = np.linspace(0, len(seg_c) - 1, 12).astype(int)
                    curl_samples.append(seg_c[idx12])

    if lift_curves:
        lift_curve = np.median(np.stack(lift_curves, axis=0), axis=0).astype(np.float32)
        lift_curve = np.maximum.accumulate(lift_curve)
        if lift_curve[-1] > 0.1:
            lift_curve = lift_curve / lift_curve[-1]
    else:
        lift_curve = np.linspace(0.0, 1.0, 8, dtype=np.float32)

    if curl_samples:
        c_med = np.median(np.stack(curl_samples, axis=0), axis=0).astype(np.float32)
        # Normalize to [0.12, 0.35] rad natural pre-shape opening before grasp
        c_min, c_max = float(c_med.min()), float(c_med.max()) + 1e-6
        preshape_curl = 0.12 + 0.22 * (c_med - c_min) / (c_max - c_min)
    else:
        preshape_curl = np.full(12, 0.18, dtype=np.float32)

    # Extract MCP/PIP/DIP natural curl ratio from real MANO right_hand_pose
    d0 = np.load(sm_files[0], allow_pickle=True)["right_hand_pose"]
    mcp = float(np.linalg.norm(d0[:, [0, 3, 6, 9], :], axis=-1).mean())
    pip = float(np.linalg.norm(d0[:, [1, 4, 7, 10], :], axis=-1).mean())
    dip = float(np.linalg.norm(d0[:, [2, 5, 8, 11], :], axis=-1).mean())
    base = max(mcp, 1e-4)
    synergy = np.clip(np.array([1.0, pip / base, dip / base], dtype=np.float32), 0.55, 1.35)

    return {
        "n_frames": total_frames,
        "n_files": len(sm_files),
        "preshape_curl": preshape_curl.astype(np.float32),
        "lift_curve": lift_curve.astype(np.float32),
        "finger_synergy": synergy,
    }


# ---------------------------------------------------------------------------
# 3. Exact Differentiable 53-Bone Godot MPFB2 FK + 84-Point Hand-Web Net
# ---------------------------------------------------------------------------

ROOT_Y_OFFSET = 0.86  # Places MPFB2 feet cleanly on y = 0.0 floor

# 27-DoF Control Layout:
#  0..5:   spine_01 (rx,ry), spine_02 (rx,ry), spine_03 (rx,ry)
#  6..7:   clavicle_r (rx, rz)
#  8..10:  upperarm_r (rx, ry, rz)
# 11..12:  lowerarm_r (bend, twist)
# 13..15:  hand_r     (rx, ry, rz)
# 16..18:  thumb_01_r (opp, flex), thumb_02_r (flex), thumb_03_r (flex) -> 4 DoF (16..19)
# 20..21:  index_01_r (curl), index_02/03_r (distal curl)
# 22..23:  middle_01_r (curl), middle_02/03_r (distal curl)
# 24..25:  ring_01_r (curl), ring_02/03_r (distal curl)
# 26:      pinky_01/02/03_r (coupled curl)
DOF = 27

ARM_CHAIN = [
    "Root", "pelvis", "spine_01", "spine_02", "spine_03",
    "clavicle_r", "upperarm_r", "lowerarm_r", "hand_r",
]

FINGER_CHAINS = {
    "thumb":  ["thumb_01_r", "thumb_02_r", "thumb_03_r"],
    "index":  ["index_01_r", "index_02_r", "index_03_r"],
    "middle": ["middle_01_r", "middle_02_r", "middle_03_r"],
    "ring":   ["ring_01_r", "ring_02_r", "ring_03_r"],
    "pinky":  ["pinky_01_r", "pinky_02_r", "pinky_03_r"],
}

CTRL_BONES = [
    "spine_01", "spine_02", "spine_03",
    "clavicle_r", "upperarm_r", "lowerarm_r", "hand_r",
    "thumb_01_r", "thumb_02_r", "thumb_03_r",
    "index_01_r", "index_02_r", "index_03_r",
    "middle_01_r", "middle_02_r", "middle_03_r",
    "ring_01_r", "ring_02_r", "ring_03_r",
    "pinky_01_r", "pinky_02_r", "pinky_03_r",
]

Q_MIN = torch.tensor([
    -0.05, -0.30,  # spine_01
    -0.05, -0.30,  # spine_02
    -0.05, -0.30,  # spine_03
    -0.22, -0.25,  # clavicle_r
    -1.60, -1.30, -1.60,  # upperarm_r
    -0.05, -1.40,  # lowerarm_r (bend >= 0, twist)
    -0.95, -0.95, -0.95,  # hand_r
    -0.30, -0.20, -0.10, -0.10,  # thumb_01 (opp, flex), thumb_02, thumb_03
    -0.10, -0.05,  # index mcp, pip/dip
    -0.10, -0.05,  # middle
    -0.10, -0.05,  # ring
    -0.10,         # pinky
], dtype=torch.float32)

Q_MAX = torch.tensor([
     0.32,  0.30,
     0.32,  0.30,
     0.32,  0.30,
     0.30,  0.30,
     1.60,  1.30,  1.60,
     2.25,  1.40,
     0.95,  0.95,  0.95,
     1.20,  1.15,  1.25,  1.25,
     1.45,  1.50,
     1.45,  1.50,
     1.45,  1.50,
     1.45,
], dtype=torch.float32)


class GodotMPFB2FK(nn.Module):
    """Exact differentiable FK for the 53-bone stock CC0 MPFB2 rig
    plus a dense 84-point Hand-Web Contact Net draped over the inner hand.
    """

    def __init__(self, rig_spec_path: str | Path, device: torch.device, finger_synergy: np.ndarray | None = None):
        super().__init__()
        spec = json.load(open(rig_spec_path, "r"))
        self.bones = spec["bones"]
        self.name_to_idx = {b["name"]: b["idx"] for b in self.bones}

        self.register_buffer("root_offset", torch.tensor([0.0, ROOT_Y_OFFSET, 0.0], dtype=torch.float32, device=device))

        # Store local_origin and local_basis for arm chain and all 5 finger chains
        arm_lo, arm_lb = [], []
        for n in ARM_CHAIN:
            b = self.bones[self.name_to_idx[n]]
            arm_lo.append(b["local_origin"])
            arm_lb.append(b["local_basis"])
        self.register_buffer("arm_lo", torch.tensor(arm_lo, dtype=torch.float32, device=device))
        self.register_buffer("arm_lb", torch.tensor(arm_lb, dtype=torch.float32, device=device))

        self.finger_names = ["thumb", "index", "middle", "ring", "pinky"]
        for fn in self.finger_names:
            fl_o, fl_b = [], []
            for bn in FINGER_CHAINS[fn]:
                b = self.bones[self.name_to_idx[bn]]
                fl_o.append(b["local_origin"])
                fl_b.append(b["local_basis"])
            self.register_buffer(f"{fn}_lo", torch.tensor(fl_o, dtype=torch.float32, device=device))
            self.register_buffer(f"{fn}_lb", torch.tensor(fl_b, dtype=torch.float32, device=device))

        # Compute exact bone lengths for distal phalanges (tip offset along local +Y of *_03_r)
        # Derived from 02 -> 03 length * 0.85
        tip_lens = {}
        for fn in self.finger_names:
            p2 = np.array(self.bones[self.name_to_idx[FINGER_CHAINS[fn][1]]]["world_origin"])
            p3 = np.array(self.bones[self.name_to_idx[FINGER_CHAINS[fn][2]]]["world_origin"])
            tip_lens[fn] = float(np.linalg.norm(p3 - p2)) * 0.90
        self.tip_lens = tip_lens

        # In MPFB2 hand_r rest frame: +Y = along palm/fingers, +Z = inward palm normal, +X = toward thumb
        self.register_buffer("palm_n_local", torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=device))
        self.register_buffer("palm_c_local", torch.tensor([0.004, 0.052, 0.014], dtype=torch.float32, device=device))

        # Dense 24-point inner-palm grid (4 along X [-0.032..+0.032] x 6 along Y [0.020..0.095], Z = +0.015 skin surface)
        px = torch.linspace(-0.030, 0.032, 4, device=device)
        py = torch.linspace(0.020, 0.092, 6, device=device)
        gx, gy = torch.meshgrid(px, py, indexing="ij")
        # Slight natural palmar cup curvature
        gz = 0.015 - 0.004 * (gx / 0.032) ** 2
        palm_grid = torch.stack([gx, gy, gz], dim=-1).reshape(24, 3)
        self.register_buffer("palm_grid_local", palm_grid)

        self.register_buffer("q_min", Q_MIN.to(device))
        self.register_buffer("q_max", Q_MAX.to(device))
        syn = finger_synergy if finger_synergy is not None else np.array([1.0, 1.05, 0.90], dtype=np.float32)
        self.dip_ratio = float(syn[2] / max(syn[1], 1e-4))

        # Auto-calibrate exact curl hinge axes (per-phalanx Rodrigues axis!) from rest pose!
        with torch.no_grad():
            self.elbow_axis, self.elbow_sign = self._calibrate_elbow_axis()
            # Compute exact anatomical hinge axis u_hinge = normalize(y_local x (R_bone^T @ palm_n))
            # for EVERY SINGLE ONE of the 15 finger phalanges so 33-57 deg Blender bone roll
            # never twists fingers sideways!
            self._calibrate_all_finger_hinges(device)

            # Verify 0.0000 mm FK parity against Godot Skeleton3D at rest pose
            res = self.forward(torch.zeros(1, DOF, device=device))
            hr_gt = torch.tensor(
                self.bones[self.name_to_idx["hand_r"]]["world_origin"], dtype=torch.float32, device=device
            ) + self.root_offset
            idx3_gt = torch.tensor(
                self.bones[self.name_to_idx["index_03_r"]]["world_origin"], dtype=torch.float32, device=device
            ) + self.root_offset
            err_wrist = float((res["wrist_pos"][0] - hr_gt).norm().item() * 1000.0)
            err_idx3 = float((res["finger_j3"][0, 1] - idx3_gt).norm().item() * 1000.0)
            assert max(err_wrist, err_idx3) < 0.05, f"MPFB2 FK parity mismatch: {err_wrist:.4f}, {err_idx3:.4f} mm"
            self.parity_err_mm = max(err_wrist, err_idx3)

    def _calibrate_elbow_axis(self) -> tuple[str, float]:
        best = ("rx", 1.0)
        best_score = -1e9
        hr_gt = torch.tensor(self.bones[self.name_to_idx["hand_r"]]["world_origin"], device=self.arm_lo.device)
        for ax_i, ax_name in enumerate(("rx", "ry", "rz")):
            for sign in (1.0, -1.0):
                r = torch.zeros(3, device=self.arm_lo.device)
                r[ax_i] = sign * 0.7
                Rm = euler_xyz_to_mat(r[0], r[1], r[2])
                o = self.arm_lo[0]
                R = self.arm_lb[0]
                for i in range(1, len(ARM_CHAIN)):
                    o = o + R @ self.arm_lo[i]
                    R = R @ self.arm_lb[i]
                    if ARM_CHAIN[i] == "lowerarm_r":
                        R = R @ Rm
                # Natural elbow bend moves hand_r UP (+Y) and FORWARD (+Z)
                score = float((o[1] - hr_gt[1]).item() + 0.7 * (o[2] - hr_gt[2]).item())
                if score > best_score:
                    best_score = score
                    best = (ax_name, sign)
        return best

    def _calibrate_all_finger_hinges(self, device: torch.device) -> None:
        """Compute exact per-phalanx unit hinge axis in each bone's local frame
        so curling by +theta bends local +Y cleanly toward the palm normal (+Z_hand)
        with ZERO sideways twist regardless of Blender's rest bone roll!
        """
        o_hand = self.arm_lo[0]
        R_hand = self.arm_lb[0]
        for i in range(1, len(ARM_CHAIN)):
            o_hand = o_hand + R_hand @ self.arm_lo[i]
            R_hand = R_hand @ self.arm_lb[i]
        palm_n_w = R_hand @ self.palm_n_local
        # For thumb opposition, also bend slightly inward toward -X_hand (across palm)
        thumb_dir_w = F.normalize(0.75 * palm_n_w - 0.65 * (R_hand @ torch.tensor([1.0, 0.0, 0.0], device=device)), dim=0)
        y_local = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=device)

        for fn in self.finger_names:
            fl_b = getattr(self, f"{fn}_lb")
            R_cur = R_hand
            target_w = thumb_dir_w if fn == "thumb" else palm_n_w
            hinges = []
            for j in range(3):
                R_cur = R_cur @ fl_b[j]
                # Target inward bend direction in bone j's local frame
                p_local = R_cur.T @ target_w
                # Rotating +Y toward p_local by +theta uses axis = normalize(y_local x p_local)
                u = torch.cross(y_local, p_local, dim=0)
                u = F.normalize(u, dim=0)
                hinges.append(u)
            self.register_buffer(f"{fn}_hinges", torch.stack(hinges, dim=0))  # [3, 3]
        # Thumb abduction/opposition axis (perpendicular to both y_local and thumb hinge)
        t_h0 = getattr(self, "thumb_hinges")[0]
        self.register_buffer("thumb_opp_axis", F.normalize(torch.cross(t_h0, y_local, dim=0), dim=0))

    def clamp_q(self, q: torch.Tensor) -> torch.Tensor:
        return torch.clamp(q, self.q_min, self.q_max)

    @staticmethod
    def _rot_single_axis(angle: torch.Tensor, axis: str, sign: float, extra_twist: torch.Tensor | None = None) -> torch.Tensor:
        z = torch.zeros_like(angle)
        a = angle * sign
        t = extra_twist if extra_twist is not None else z
        if axis == "rx":
            return euler_xyz_to_mat(a, t, z)
        elif axis == "rz":
            return euler_xyz_to_mat(z, t, a)
        else:
            return euler_xyz_to_mat(t, a, z)

    def forward(self, q: torch.Tensor) -> dict[str, torch.Tensor]:
        shape = q.shape[:-1]
        z = torch.zeros(shape, dtype=q.dtype, device=q.device)
        eye3 = torch.eye(3, dtype=q.dtype, device=q.device).expand(*shape, 3, 3)

        R_pose = {
            "Root": eye3,
            "pelvis": eye3,
            "spine_01": euler_xyz_to_mat(q[..., 0], q[..., 1], z),
            "spine_02": euler_xyz_to_mat(q[..., 2], q[..., 3], z),
            "spine_03": euler_xyz_to_mat(q[..., 4], q[..., 5], z),
            "clavicle_r": euler_xyz_to_mat(q[..., 6], z, q[..., 7]),
            "upperarm_r": euler_xyz_to_mat(q[..., 8], q[..., 9], q[..., 10]),
            "lowerarm_r": self._rot_single_axis(q[..., 11], self.elbow_axis, self.elbow_sign, extra_twist=q[..., 12]),
            "hand_r": euler_xyz_to_mat(q[..., 13], q[..., 14], q[..., 15]),
        }

        o = self.arm_lo[0].expand(*shape, 3) + self.root_offset
        R = self.arm_lb[0].expand(*shape, 3, 3) @ R_pose["Root"]
        w_pos = {"Root": o}
        w_rot = {"Root": R}

        for i in range(1, len(ARM_CHAIN)):
            name = ARM_CHAIN[i]
            lo = self.arm_lo[i].expand(*shape, 3)
            lb = self.arm_lb[i].expand(*shape, 3, 3)
            o = o + torch.einsum("...ij,...j->...i", R, lo)
            R = torch.einsum("...ij,...jk->...ik", R, lb)
            R = torch.einsum("...ij,...jk->...ik", R, R_pose[name])
            w_pos[name] = o
            w_rot[name] = R

        wrist_pos = w_pos["hand_r"]
        wrist_rot = w_rot["hand_r"]
        palm_center = wrist_pos + torch.einsum("...ij,j->...i", wrist_rot, self.palm_c_local)
        palm_normal = F.normalize(torch.einsum("...ij,j->...i", wrist_rot, self.palm_n_local), dim=-1)

        # 24 inner-palm web points in world space
        palm_web = wrist_pos.unsqueeze(-2) + torch.einsum("...ij,kj->...ki", wrist_rot, self.palm_grid_local)  # [..., 24, 3]

        # All 5 real skinned MPFB2 finger chains (15 real bones!)
        finger_angles = {
            "thumb":  (q[..., 16], q[..., 17], q[..., 18], q[..., 19]),  # (opp, c1, c2, c3)
            "index":  (z, q[..., 20], q[..., 21], q[..., 21] * self.dip_ratio),
            "middle": (z, q[..., 22], q[..., 23], q[..., 23] * self.dip_ratio),
            "ring":   (z, q[..., 24], q[..., 25], q[..., 25] * self.dip_ratio),
            "pinky":  (z, q[..., 26], q[..., 26] * 1.05, q[..., 26] * 0.90),
        }

        j1_list, j2_list, j3_list, tip_list = [], [], [], []
        pad_pts_list = []

        for fn in self.finger_names:
            opp, c1, c2, c3 = finger_angles[fn]
            hinges = getattr(self, f"{fn}_hinges")  # [3, 3]
            fl_o = getattr(self, f"{fn}_lo")
            fl_b = getattr(self, f"{fn}_lb")
            bnames = FINGER_CHAINS[fn]

            # Exact per-phalanx Rodrigues hinge curl (ZERO sideways twist!)
            R_p1 = rodrigues_mat(hinges[0], c1)
            if fn == "thumb":
                R_p1 = torch.einsum("...ij,...jk->...ik", rodrigues_mat(self.thumb_opp_axis, opp), R_p1)
            R_p2 = rodrigues_mat(hinges[1], c2)
            R_p3 = rodrigues_mat(hinges[2], c3)
            R_pose[bnames[0]] = R_p1
            R_pose[bnames[1]] = R_p2
            R_pose[bnames[2]] = R_p3

            o1 = wrist_pos + torch.einsum("...ij,j->...i", wrist_rot, fl_o[0])
            R1 = torch.einsum("...ij,jk->...ik", wrist_rot, fl_b[0])
            R1 = torch.einsum("...ij,...jk->...ik", R1, R_p1)

            o2 = o1 + torch.einsum("...ij,j->...i", R1, fl_o[1])
            R2 = torch.einsum("...ij,jk->...ik", R1, fl_b[1])
            R2 = torch.einsum("...ij,...jk->...ik", R2, R_p2)

            o3 = o2 + torch.einsum("...ij,j->...i", R2, fl_o[2])
            R3 = torch.einsum("...ij,jk->...ik", R2, fl_b[2])
            R3 = torch.einsum("...ij,...jk->...ik", R3, R_p3)

            tip_dir = torch.tensor([0.0, self.tip_lens[fn], 0.0], dtype=q.dtype, device=q.device)
            tip = o3 + torch.einsum("...ij,j->...i", R3, tip_dir)

            j1_list.append(o1)
            j2_list.append(o2)
            j3_list.append(o3)
            tip_list.append(tip)

            # 10 palmar surface contact pad points per finger (50 total across 5 fingers!)
            # Offset 7 mm onto palmar skin surface along palm_normal / finger inner normal
            pad_off = 0.007 * palm_normal
            f_pads = torch.stack([
                0.70 * o1 + 0.30 * o2 + pad_off,
                0.30 * o1 + 0.70 * o2 + pad_off,
                o2 + pad_off,
                0.65 * o2 + 0.35 * o3 + pad_off,
                0.25 * o2 + 0.75 * o3 + pad_off,
                o3 + pad_off,
                0.70 * o3 + 0.30 * tip + pad_off,
                0.40 * o3 + 0.60 * tip + pad_off,
                0.15 * o3 + 0.85 * tip + pad_off,
                tip,
            ], dim=-2)  # [..., 10, 3]
            pad_pts_list.append(f_pads)

        # 10 Thumb-Index Webbing points (bridges thumb_01/02 <-> index_01/02 for power grasps!)
        t1, t2 = j1_list[0], j2_list[0]
        i1, i2 = j1_list[1], j2_list[1]
        web_bridge = []
        for u in (0.2, 0.4, 0.6, 0.8):
            web_bridge.append((1.0 - u) * t1 + u * i1 + 0.008 * palm_normal)
            web_bridge.append((1.0 - u) * t2 + u * i1 + 0.006 * palm_normal)
        web_bridge.append(0.5 * t2 + 0.5 * i2 + 0.005 * palm_normal)
        web_bridge.append(0.35 * t1 + 0.35 * t2 + 0.30 * i1 + 0.008 * palm_normal)
        thumb_index_web = torch.stack(web_bridge, dim=-2)  # [..., 10, 3]

        finger_pads = torch.cat(pad_pts_list, dim=-2)      # [..., 50, 3]
        # Full 84-point Hand-Web Contact Net:
        #   [0..23]  inner palm (24)
        #   [24..33] thumb-index web (10)
        #   [34..43] thumb pads (10)
        #   [44..83] 4-finger pads (40)
        hand_web = torch.cat([palm_web, thumb_index_web, finger_pads], dim=-2)  # [..., 84, 3]

        all_tips = torch.stack(tip_list, dim=-2)  # [..., 5, 3]
        finger_j1 = torch.stack(j1_list, dim=-2)
        finger_j2 = torch.stack(j2_list, dim=-2)
        finger_j3 = torch.stack(j3_list, dim=-2)

        shoulder_pos = w_pos["upperarm_r"]
        elbow_pos = w_pos["lowerarm_r"]
        forearm_mid = 0.5 * (elbow_pos + wrist_pos)

        return {
            "wrist_pos": wrist_pos,
            "palm_center": palm_center,
            "palm_normal": palm_normal,
            "hand_web": hand_web,
            "all_tips": all_tips,
            "finger_j1": finger_j1,
            "finger_j2": finger_j2,
            "finger_j3": finger_j3,
            "shoulder_pos": shoulder_pos,
            "elbow_pos": elbow_pos,
            "forearm_mid": forearm_mid,
            "R_pose": R_pose,
        }

    def export_frame_poses(self, q_frame: torch.Tensor) -> dict:
        with torch.no_grad():
            res = self.forward(q_frame.unsqueeze(0))
            bone_quats = {}
            for name in CTRL_BONES:
                idx = self.name_to_idx[name]
                R_rest = np.array(self.bones[idx]["local_basis"], dtype=np.float64)
                R_p = res["R_pose"][name][0].cpu().numpy().astype(np.float64)
                bone_quats[name] = mat_to_quat_xyzw(R_rest @ R_p)
            return {
                "bone_quats": bone_quats,
                "hand_web": np.round(res["hand_web"][0].cpu().numpy(), 4).tolist(),
            }


# ---------------------------------------------------------------------------
# 4. 6 Diverse 3D Objects (32x32x32 Differentiable SDF Grids)
# ---------------------------------------------------------------------------

PROP_NAMES = [
    "Coffee Mug",
    "Water Bottle",
    "Claw Hammer",
    "Ceramic Bowl",
    "Rounded Block",
    "Copper Orb",
]

# Half-heights so each prop rests flush on TABLE_Y
PROP_HALF_Y = [0.052, 0.095, 0.110, 0.038, 0.050, 0.046]


class SixObjectSDFLibrary(nn.Module):
    def __init__(self, device: torch.device, res: int = 32, half_extent: float = 0.16):
        super().__init__()
        self.res = res
        self.half_extent = half_extent

        lin = torch.linspace(-half_extent, half_extent, res, device=device)
        gz, gy, gx = torch.meshgrid(lin, lin, lin, indexing="ij")
        pts = torch.stack([gx, gy, gz], dim=-1)

        grids = torch.stack([
            self._mug_sdf(pts),
            self._bottle_sdf(pts),
            self._hammer_sdf(pts),
            self._bowl_sdf(pts),
            self._box_sdf(pts),
            self._orb_sdf(pts),
        ], dim=0).unsqueeze(1)  # [6, 1, D, H, W]
        self.register_buffer("grids", grids)

    @staticmethod
    def _cyl(p: torch.Tensor, r: float, hy: float, round_r: float = 0.003) -> torch.Tensor:
        rxz = torch.sqrt(p[..., 0] ** 2 + p[..., 2] ** 2 + 1e-10) - r
        dy = torch.abs(p[..., 1]) - hy
        return torch.sqrt(F.relu(rxz) ** 2 + F.relu(dy) ** 2 + 1e-10) + torch.clamp(torch.maximum(rxz, dy), max=0.0) - round_r

    @staticmethod
    def _smin(a: torch.Tensor, b: torch.Tensor, k: float = 0.006) -> torch.Tensor:
        h = torch.clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
        return b * (1.0 - h) + a * h - k * h * (1.0 - h)

    def _mug_sdf(self, p: torch.Tensor) -> torch.Tensor:
        body = self._cyl(p, 0.040, 0.050, 0.003)
        hx = p[..., 0] + 0.042
        r_xy = torch.sqrt(hx ** 2 + p[..., 1] ** 2 + 1e-10) - 0.028
        d_tor = torch.sqrt(r_xy ** 2 + p[..., 2] ** 2 + 1e-10) - 0.0075
        handle = torch.maximum(d_tor, hx - 0.004)
        return self._smin(body, handle, 0.006)

    def _bottle_sdf(self, p: torch.Tensor) -> torch.Tensor:
        # Main lower cylinder + slender upper neck
        p_body = p.clone()
        p_body[..., 1] = p[..., 1] + 0.022
        body = self._cyl(p_body, 0.035, 0.068, 0.005)
        p_neck = p.clone()
        p_neck[..., 1] = p[..., 1] - 0.062
        neck = self._cyl(p_neck, 0.017, 0.032, 0.003)
        return self._smin(body, neck, 0.012)

    def _hammer_sdf(self, p: torch.Tensor) -> torch.Tensor:
        # Standing wooden handle (radius 0.018, height 0.21) + steel head at top (y = +0.085)
        handle = self._cyl(p, 0.018, 0.105, 0.003)
        p_head = p.clone()
        p_head[..., 1] = p[..., 1] - 0.088
        b = torch.tensor([0.058, 0.018, 0.018], device=p.device, dtype=p.dtype)
        q = torch.abs(p_head) - b
        head = torch.sqrt((F.relu(q) ** 2).sum(dim=-1) + 1e-10) + torch.clamp(q.max(dim=-1).values, max=0.0) - 0.003
        return self._smin(handle, head, 0.005)

    def _bowl_sdf(self, p: torch.Tensor) -> torch.Tensor:
        # Wide curved ceramic bowl (radius 0.062, height 0.072)
        p_s = p.clone()
        p_s[..., 1] = p[..., 1] - 0.024
        d_sph = torch.sqrt((p_s ** 2).sum(dim=-1) + 1e-10) - 0.064
        # Cut flat top at y = +0.036 and flat bottom at y = -0.036
        return torch.maximum(d_sph, torch.abs(p[..., 1]) - 0.036)

    @staticmethod
    def _box_sdf(p: torch.Tensor) -> torch.Tensor:
        b = torch.tensor([0.038, 0.048, 0.038], device=p.device, dtype=p.dtype)
        q = torch.abs(p) - b
        return torch.sqrt((F.relu(q) ** 2).sum(dim=-1) + 1e-10) + torch.clamp(q.max(dim=-1).values, max=0.0) - 0.005

    @staticmethod
    def _orb_sdf(p: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((p ** 2).sum(dim=-1) + 1e-10) - 0.046

    def query(self, pts_world: torch.Tensor, obj_pos: torch.Tensor, prop_type: torch.Tensor) -> torch.Tensor:
        rel = pts_world - obj_pos
        B = rel.shape[0]
        rest = rel.shape[1:-1]
        rel_flat = rel.reshape(B, -1, 3)
        N = rel_flat.shape[1]

        norm_c = torch.clamp(rel_flat / self.half_extent, -0.99, 0.99)
        outside = F.relu(torch.abs(rel_flat) - (self.half_extent * 0.99))
        outside_dist = torch.sqrt((outside ** 2).sum(dim=-1) + 1e-10)

        g = self.grids[prop_type]  # [B, 1, D, H, W]
        sampled = F.grid_sample(g, norm_c.view(B, N, 1, 1, 3), mode="bilinear", padding_mode="border", align_corners=True)
        return (sampled.view(B, N) + outside_dist).view(B, *rest)


# ---------------------------------------------------------------------------
# 5. Scene Sampling & Stiff 84-Point Hand-Web Energy
# ---------------------------------------------------------------------------

T_FRAMES = 24
TABLE_Y = 0.88
GRASP_START = 12
LIFT_START = 16


def sample_scenes(
    batch_size: int,
    device: torch.device,
    lift_curve: np.ndarray,
    seed: int | None = None,
    prop_types_override: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    if prop_types_override is not None:
        prop_type = prop_types_override.to(device)
    else:
        prop_type = torch.randint(0, 6, (batch_size,), generator=gen, device=device)

    hy_table = torch.tensor(PROP_HALF_Y, dtype=torch.float32, device=device)[prop_type]
    obj_x = torch.empty(batch_size, device=device).uniform_(-0.22, 0.04, generator=gen)
    obj_z = torch.empty(batch_size, device=device).uniform_(0.28, 0.42, generator=gen)
    obj_y = TABLE_Y + hy_table
    obj_start = torch.stack([obj_x, obj_y, obj_z], dim=-1)

    lift_dx = torch.empty(batch_size, device=device).uniform_(-0.04, 0.04, generator=gen)
    lift_dy = torch.empty(batch_size, device=device).uniform_(0.17, 0.23, generator=gen)
    lift_dz = torch.empty(batch_size, device=device).uniform_(-0.08, -0.02, generator=gen)
    obj_lift = obj_start + torch.stack([lift_dx, lift_dy, lift_dz], dim=-1)

    # Translucent red obstacle barrier on table
    obs_x = obj_x - torch.empty(batch_size, device=device).uniform_(0.15, 0.21, generator=gen)
    obs_z = obj_z - torch.empty(batch_size, device=device).uniform_(0.08, 0.14, generator=gen)
    obs_h = torch.empty(batch_size, device=device).uniform_(0.11, 0.18, generator=gen)
    obs_center = torch.stack([obs_x, torch.full((batch_size,), TABLE_Y, device=device) + 0.5 * obs_h, obs_z], dim=-1)
    obs_half = torch.stack([
        torch.full((batch_size,), 0.042, device=device),
        0.5 * obs_h,
        torch.full((batch_size,), 0.068, device=device),
    ], dim=-1)

    # Use real RoboMoCap human lift velocity curve!
    s = torch.zeros(T_FRAMES, device=device)
    lc = torch.tensor(lift_curve, dtype=torch.float32, device=device)
    s[LIFT_START:] = lc
    obj_traj = obj_start.unsqueeze(1) + s.view(1, T_FRAMES, 1) * (obj_lift - obj_start).unsqueeze(1)

    prop_oh = F.one_hot(prop_type, num_classes=6).float()
    cond = torch.cat([
        obj_start,            # 3
        obj_lift,             # 3
        obs_center,           # 3
        obs_half[:, 1:2],     # 1
        prop_oh,              # 6
        hy_table.unsqueeze(1),  # 1
    ], dim=-1)  # [B, 17]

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


def compute_handweb_energy(
    q_traj: torch.Tensor,
    scene: dict[str, torch.Tensor],
    fk: GodotMPFB2FK,
    sdf_lib: SixObjectSDFLibrary,
    preshape_curl: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Stiff 84-point Hand-Web Contact Net + Obstacle/Table + RoboMoCap Human Prior Energy."""
    B, T, _ = q_traj.shape
    out = fk(q_traj)

    obj_traj = scene["obj_traj"]     # [B, T, 3]
    prop_type = scene["prop_type"]   # [B]
    obs_c = scene["obs_center"].view(B, 1, 1, 3)
    obs_h = scene["obs_half"].view(B, 1, 1, 3)

    web = out["hand_web"]            # [B, T, 84, 3]
    tips = out["all_tips"]           # [B, T, 5, 3]
    palm_c = out["palm_center"]      # [B, T, 3]
    palm_n = out["palm_normal"]      # [B, T, 3]

    # 1. Start pose near neutral standing pose
    e_start = (q_traj[:, 0, :16] ** 2).sum(dim=-1) * 7.0 + ((q_traj[:, 0, 16:] - 0.15) ** 2).sum(dim=-1) * 3.0

    # 2. Real RoboMoCap mid-air finger pre-shaping during reach (frames 0..11)
    ps = preshape_curl.view(1, 12, 1)
    e_preshape = ((q_traj[:, :12, 20:] - ps) ** 2).mean(dim=(1, 2)) * 4.5

    # 3. DENSE 84-POINT HAND-WEB CONTACT NET (frames 12..23 = Grasp + Lift!)
    grasp_web = web[:, GRASP_START:]                     # [B, 12, 84, 3]
    grasp_obj = obj_traj[:, GRASP_START:]                # [B, 12, 3]
    web_sdf = sdf_lib.query(grasp_web, grasp_obj.unsqueeze(2), prop_type)  # [B, 12, 84]

    # (a) ZERO penetration across ALL 84 inner-hand web points!
    e_web_pen = (F.relu(0.001 - web_sdf) ** 2).mean(dim=(1, 2)) * 5500.0

    # (b) Inner palm + thumb-web conformal wrap (pull closest 12 of 34 palm+web points flush to 3 mm!)
    palm_web_sdf = web_sdf[:, :, :34]  # [B, 12, 34]
    closest_palm = torch.topk(palm_web_sdf, k=12, dim=-1, largest=False).values
    e_palm_wrap = ((closest_palm - 0.004) ** 2).mean(dim=(1, 2)) * 900.0

    # (c) Full-phalanx finger pad wrap (all 5 fingers' distal & middle pads hug the object contour!)
    # Each finger has 10 pad points; pull the 5 distal/mid pad points of each finger onto the surface!
    finger_pad_sdfs = web_sdf[:, :, 34:].view(B, 12, 5, 10)  # [B, 12, 5, 10]
    distal_pads = finger_pad_sdfs[:, :, :, 4:]  # middle + distal + tip pads [B, 12, 5, 6]
    e_pad_wrap = ((distal_pads - 0.002) ** 2).mean(dim=(1, 2, 3)) * 1600.0

    # (d) Opposing thumb-vs-4-fingers force closure across the web + palm normal alignment
    thumb_pad_c = grasp_web[:, :, 34:44].mean(dim=2)   # [B, 12, 3]
    fingers_pad_c = grasp_web[:, :, 44:84].mean(dim=2) # [B, 12, 3]
    v_thumb = F.normalize(thumb_pad_c - grasp_obj, dim=-1)
    v_fingers = F.normalize(fingers_pad_c - grasp_obj, dim=-1)
    opp_dot = (v_thumb * v_fingers).sum(dim=-1)
    e_opposing = (F.relu(opp_dot + 0.42) ** 2).mean(dim=1) * 42.0

    dir_to_obj = F.normalize(grasp_obj - palm_c[:, GRASP_START:], dim=-1)
    palm_align = (palm_n[:, GRASP_START:] * dir_to_obj).sum(dim=-1)
    e_palm_align = ((1.0 - palm_align) ** 2).mean(dim=1) * 32.0

    # 4. Stiff Obstacle Barrier & Table Clearance (all 24 frames, checking arm + sampled hand web!)
    # Subsample 18 web points + wrist + forearm + elbow for fast exact barrier checks
    web_sub = web[:, :, ::5, :]  # [B, T, 17, 3]
    check_pts = torch.cat([
        out["wrist_pos"].unsqueeze(2),
        out["forearm_mid"].unsqueeze(2),
        out["elbow_pos"].unsqueeze(2),
        web_sub,
    ], dim=2)  # [B, T, 20, 3]

    obs_sdf = box_sdf(check_pts, obs_c, obs_h)
    e_obs = (F.relu(0.018 - obs_sdf) ** 2).sum(dim=(1, 2)) * 1800.0

    table_pen = F.relu((TABLE_Y + 0.012) - check_pts[..., 1])
    e_table = (table_pen ** 2).sum(dim=(1, 2)) * 2200.0

    # Pre-grasp prop clearance (frames 0..10)
    pre_sdf = sdf_lib.query(web[:, :11, ::4, :], obj_traj[:, :11].unsqueeze(2), prop_type)
    e_pre_clip = (F.relu(0.010 - pre_sdf) ** 2).sum(dim=(1, 2)) * 900.0

    # 5. Natural Ergonomics & Smoothness
    elbow_above = F.relu(out["elbow_pos"][..., 1] - (out["shoulder_pos"][..., 1] - 0.04))
    e_ergo = (elbow_above ** 2).mean(dim=1) * 18.0 + (q_traj[..., :8] ** 2).mean(dim=(1, 2)) * 1.6

    dq = q_traj[:, 1:] - q_traj[:, :-1]
    ddq = dq[:, 1:] - dq[:, :-1]
    e_smooth = (dq ** 2).mean(dim=(1, 2)) * 22.0 + (ddq ** 2).mean(dim=(1, 2)) * 42.0

    lim_pen = (F.relu(fk.q_min - q_traj) ** 2 + F.relu(q_traj - fk.q_max) ** 2).sum(dim=(1, 2)) * 120.0

    total = (
        e_start
        + e_preshape
        + e_web_pen
        + e_palm_wrap
        + e_pad_wrap
        + e_opposing
        + e_palm_align
        + e_obs
        + e_table
        + e_pre_clip
        + e_ergo
        + e_smooth
        + lim_pen
    )

    with torch.no_grad():
        pad_sdf_cm = distal_pads.abs().mean(dim=(1, 2, 3)) * 100.0
        # Count how many of the 84 hand-web points are in clean surface contact (< 1.4 cm, no pen > 0.3 cm)
        active_web_pts = ((web_sdf < 0.014) & (web_sdf > -0.004)).float().sum(dim=-1).mean(dim=1)
        max_clip_cm = torch.maximum(
            F.relu(-obs_sdf).amax(dim=(1, 2)),
            F.relu(TABLE_Y - check_pts[..., 1]).amax(dim=(1, 2)),
        ) * 100.0
        opp_mean = opp_dot.mean(dim=1)
        palm_mean = palm_align.mean(dim=1)
        clean_grasp = (
            (pad_sdf_cm < 1.3)
            & (max_clip_cm < 0.4)
            & (active_web_pts >= 25.0)
            & (opp_mean < -0.10)
            & (palm_mean > 0.60)
        ).float()

    return total, {
        "pad_sdf_cm": pad_sdf_cm,
        "active_web_pts": active_web_pts,
        "clip_cm": max_clip_cm,
        "opp_dot": opp_mean,
        "palm_align": palm_mean,
        "clean_grasp": clean_grasp,
    }


# ---------------------------------------------------------------------------
# 6. Teacher, JEPA-P + SADL + INTACT Direct, and From-Scratch NeDO
# ---------------------------------------------------------------------------

def solve_teacher(
    scene: dict[str, torch.Tensor],
    fk: GodotMPFB2FK,
    sdf_lib: SixObjectSDFLibrary,
    preshape_curl: torch.Tensor,
    steps: int = 160,
    lr: float = 0.045,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    B = scene["cond"].shape[0]
    device = scene["cond"].device
    q = torch.zeros(B, T_FRAMES, DOF, device=device)
    t_lin = torch.linspace(0.0, 1.0, T_FRAMES, device=device).view(1, T_FRAMES)
    q[:, :, 0] = 0.08 * t_lin
    q[:, :, 2] = 0.08 * t_lin
    q[:, :, 4] = 0.08 * t_lin
    q[:, :, 11] = 0.80 * t_lin
    q[:, :, 16] = 0.55 * torch.clamp((t_lin - 0.35) / 0.25, 0.0, 1.0)
    q[:, :, 17:] = 0.70 * torch.clamp((t_lin - 0.45) / 0.15, 0.0, 1.0).unsqueeze(-1)
    q = q.clone().detach().requires_grad_(True)

    opt = torch.optim.Adam([q], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    for _ in range(steps):
        opt.zero_grad()
        e, _ = compute_handweb_energy(q, scene, fk, sdf_lib, preshape_curl)
        e.sum().backward()
        torch.nn.utils.clip_grad_norm_([q], 20.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            q.copy_(fk.clamp_q(q))

    with torch.no_grad():
        _, m = compute_handweb_energy(q, scene, fk, sdf_lib, preshape_curl)
    return q.detach(), m


class HandWebJEPASADL(nn.Module):
    def __init__(self, cond_dim: int = 17, latent_dim: int = 128):
        super().__init__()
        self.traj_enc = nn.Sequential(
            nn.Linear(T_FRAMES * DOF, 320),
            nn.LayerNorm(320),
            nn.GELU(),
            nn.Linear(320, latent_dim),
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
        self.intact_actor = nn.Sequential(
            nn.Linear(cond_dim + latent_dim, 448),
            nn.LayerNorm(448),
            nn.GELU(),
            nn.Linear(448, 448),
            nn.LayerNorm(448),
            nn.GELU(),
            nn.Linear(448, T_FRAMES * DOF),
        )

    def predict_direct(self, cond: torch.Tensor, fk: GodotMPFB2FK) -> torch.Tensor:
        z_c = self.cond_proj(self.cond_enc(cond))
        raw = self.intact_actor(torch.cat([cond, z_c], dim=-1))
        return fk.clamp_q(raw.view(cond.shape[0], T_FRAMES, DOF))


class NeDOHandWebSolver(nn.Module):
    """From-Scratch Unsupervised NeDO (Neural Descending Optimizer) for stiff 84-point Hand-Web SDF."""

    def __init__(self, cond_dim: int = 17, hidden: int = 128):
        super().__init__()
        self.in_proj = nn.Linear(DOF * 2 + cond_dim, hidden)
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, DOF)
        self.step_scale = nn.Parameter(torch.tensor(0.08))
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def step(self, q: torch.Tensor, grad: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B, T, _ = q.shape
        g_norm = torch.sign(grad) * torch.log1p(torch.abs(grad))
        c_exp = cond.unsqueeze(1).expand(B, T, -1)
        h = F.gelu(self.in_proj(torch.cat([q, g_norm, c_exp], dim=-1)))
        h = self.norm1(h + F.gelu(self.conv1(h.transpose(1, 2)).transpose(1, 2)))
        h = self.norm2(h + F.gelu(self.conv2(h.transpose(1, 2)).transpose(1, 2)))
        dq = self.out_proj(h)
        return q - torch.clamp(self.step_scale, 0.01, 0.20) * (0.35 * g_norm + dq)

    def solve(
        self,
        q_init: torch.Tensor,
        scene: dict[str, torch.Tensor],
        fk: GodotMPFB2FK,
        sdf_lib: SixObjectSDFLibrary,
        preshape_curl: torch.Tensor,
        steps: int = 8,
    ) -> torch.Tensor:
        q = q_init
        for _ in range(steps):
            q_in = q.detach().requires_grad_(True)
            e, _ = compute_handweb_energy(q_in, scene, fk, sdf_lib, preshape_curl)
            (g,) = torch.autograd.grad(e.sum(), q_in)
            q = fk.clamp_q(self.step(q.detach(), g.detach(), scene["cond"]))
        return q


def solve_plain_gd(
    scene: dict[str, torch.Tensor],
    fk: GodotMPFB2FK,
    sdf_lib: SixObjectSDFLibrary,
    preshape_curl: torch.Tensor,
    steps: int = 8,
    lr: float = 0.0025,
) -> torch.Tensor:
    B = scene["cond"].shape[0]
    q = torch.zeros(B, T_FRAMES, DOF, device=scene["cond"].device)
    for _ in range(steps):
        q_in = q.detach().requires_grad_(True)
        e, _ = compute_handweb_energy(q_in, scene, fk, sdf_lib, preshape_curl)
        (g,) = torch.autograd.grad(e.sum(), q_in)
        q = fk.clamp_q(q.detach() - lr * torch.clamp(g, -25.0, 25.0))
    return q


# ---------------------------------------------------------------------------
# 7. Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== MPFB2 53-Bone + 84-Pt Hand-Web + RoboMoCap (CC BY 4.0) + JEPA x NeDO ({device}) ===")

    priors = load_robomocap_priors(ROOT / "data" / "robomocap", t_frames=T_FRAMES)
    print(
        f"Loaded BitRobot/RoboMoCap (CC BY 4.0): {priors['n_files']} sessions, "
        f"{priors['n_frames']:,} real 120 Hz frames | finger synergy={priors['finger_synergy'].round(2).tolist()}"
    )
    preshape_t = torch.tensor(priors["preshape_curl"], dtype=torch.float32, device=device)

    fk = GodotMPFB2FK(ROOT / "godot_mpfb2_demo" / "rig_spec.json", device=device, finger_synergy=priors["finger_synergy"])
    print(
        f"GodotMPFB2FK parity: {fk.parity_err_mm:.4f} mm | elbow={fk.elbow_axis}({fk.elbow_sign:+.0f}) | "
        f"exact per-phalanx Rodrigues hinge axes calibrated for all 15 finger bones"
    )

    sdf_lib = SixObjectSDFLibrary(device=device, res=32)

    # 1. Generate 144 diverse training scenes across all 6 objects + 72 balanced held-out scenes (12 per object)
    train_scenes = sample_scenes(144, device=device, lift_curve=priors["lift_curve"], seed=42)
    test_props = torch.arange(6, device=device).repeat_interleave(12)  # 72 held-out scenes, 12 per object
    test_scenes = sample_scenes(72, device=device, lift_curve=priors["lift_curve"], seed=777, prop_types_override=test_props)

    print("\n[1/4] Generating 144 human-prior 84-pt Hand-Web trajectories across 6 objects...")
    t0 = time.perf_counter()
    q_teach, m_teach = solve_teacher(train_scenes, fk, sdf_lib, preshape_t, steps=160, lr=0.045)
    print(
        f"  Teacher ({time.perf_counter()-t0:.1f}s): PadSDF={m_teach['pad_sdf_cm'].mean():.2f}cm | "
        f"ActiveWeb={m_teach['active_web_pts'].mean():.1f}/84 | Clip={m_teach['clip_cm'].mean():.2f}cm | "
        f"Clean={m_teach['clean_grasp'].mean()*100:.1f}%"
    )

    # 2. Train 3D Skeleton JEPA-P + SADL + SIGReg + INTACT Direct
    print("\n[2/4] Training 3D Skeleton JEPA-P + SADL + SIGReg + INTACT Direct...")
    t0 = time.perf_counter()
    jepa = HandWebJEPASADL(cond_dim=17, latent_dim=128).to(device)
    opt_j = torch.optim.AdamW(jepa.parameters(), lr=2.5e-3, weight_decay=1e-4)
    q_flat = q_teach.reshape(144, -1)
    cond_tr = train_scenes["cond"]
    q_reg = torch.tensor(0.85, device=device)

    for _ in range(450):
        opt_j.zero_grad()
        z_t = jepa.traj_enc(q_flat)
        h_c = jepa.cond_enc(cond_tr)
        z_c = jepa.cond_proj(h_c)
        l_sadl, _, _ = sadl_loss(h_c, z_c, q_reg=q_reg)
        l_jepa = F.mse_loss(z_c, z_t.detach()) + 0.1 * jepa.sigreg(z_t) + 0.1 * l_sadl
        q_pred = jepa.intact_actor(torch.cat([cond_tr, z_c], dim=-1)).view(144, T_FRAMES, DOF)
        loss = l_jepa + 12.0 * F.smooth_l1_loss(q_pred, q_teach, beta=0.05)
        loss.backward()
        opt_j.step()

    jepa.eval()
    with torch.no_grad():
        q_intact_test = jepa.predict_direct(test_scenes["cond"], fk)
        _, m_int = compute_handweb_energy(q_intact_test, test_scenes, fk, sdf_lib, preshape_t)
    print(
        f"  INTACT Direct ({time.perf_counter()-t0:.1f}s): PadSDF={m_int['pad_sdf_cm'].mean():.2f}cm | "
        f"ActiveWeb={m_int['active_web_pts'].mean():.1f}/84 | Clip={m_int['clip_cm'].mean():.2f}cm | "
        f"Clean={m_int['clean_grasp'].mean()*100:.1f}%"
    )

    # 3. Train From-Scratch Unsupervised NeDO on the Stiff 84-Pt Hand-Web Energy
    print("\n[3/4] Training From-Scratch NeDO Hand-Web Solver (100% unsupervised, K=8 steps)...")
    t0 = time.perf_counter()
    nedo = NeDOHandWebSolver(cond_dim=17, hidden=128).to(device)
    nedo_kb = sum(p.numel() for p in nedo.parameters()) * 4 / 1024.0
    opt_n = torch.optim.AdamW(nedo.parameters(), lr=2.0e-3, weight_decay=1e-4)

    for step in range(260):
        sc = sample_scenes(32, device=device, lift_curve=priors["lift_curve"])
        with torch.no_grad():
            q0 = fk.clamp_q(jepa.predict_direct(sc["cond"], fk) + 0.04 * torch.randn(32, T_FRAMES, DOF, device=device))

        opt_n.zero_grad()
        q_cur = q0
        total_loss = 0.0
        for k in range(8):
            q_in = q_cur.detach().requires_grad_(True)
            e_in, _ = compute_handweb_energy(q_in, sc, fk, sdf_lib, preshape_t)
            (g,) = torch.autograd.grad(e_in.sum(), q_in)
            q_cur = fk.clamp_q(nedo.step(q_cur, g.detach(), sc["cond"]))
            e_out, _ = compute_handweb_energy(q_cur, sc, fk, sdf_lib, preshape_t)
            total_loss = total_loss + (0.25 if k < 7 else 1.0) * e_out.mean()

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(nedo.parameters(), 5.0)
        opt_n.step()

        if (step + 1) % 65 == 0:
            with torch.no_grad():
                _, m_tr = compute_handweb_energy(q_cur, sc, fk, sdf_lib, preshape_t)
            print(
                f"  step {step+1:3d}/260 | PadSDF={m_tr['pad_sdf_cm'].mean():.2f}cm | "
                f"ActiveWeb={m_tr['active_web_pts'].mean():.1f}/84 | Clip={m_tr['clip_cm'].mean():.2f}cm | "
                f"Clean={m_tr['clean_grasp'].mean()*100:.1f}%"
            )

    nedo.eval()
    print(f"  NeDO trained in {time.perf_counter()-t0:.1f}s ({nedo_kb:.1f} KB parameters)")

    # 4. Held-Out Benchmark (72 unseen scenes across all 6 objects!)
    print("\n[4/4] Held-Out Benchmark (72 unseen scenes, 6 Objects x 12, 84-Pt Hand-Web Contact Net):")

    torch.cuda.synchronize() if device.type == "cuda" else None
    t0 = time.perf_counter()
    q_gd = solve_plain_gd(test_scenes, fk, sdf_lib, preshape_t, steps=8)
    torch.cuda.synchronize() if device.type == "cuda" else None
    ms_gd = (time.perf_counter() - t0) * 1000.0 / 72.0
    _, m_gd = compute_handweb_energy(q_gd, test_scenes, fk, sdf_lib, preshape_t)

    torch.cuda.synchronize() if device.type == "cuda" else None
    t0 = time.perf_counter()
    with torch.no_grad():
        q_int = jepa.predict_direct(test_scenes["cond"], fk)
    torch.cuda.synchronize() if device.type == "cuda" else None
    ms_int = (time.perf_counter() - t0) * 1000.0 / 72.0
    _, m_int = compute_handweb_energy(q_int, test_scenes, fk, sdf_lib, preshape_t)

    torch.cuda.synchronize() if device.type == "cuda" else None
    t0 = time.perf_counter()
    q_nedo = nedo.solve(q_int, test_scenes, fk, sdf_lib, preshape_t, steps=8)
    torch.cuda.synchronize() if device.type == "cuda" else None
    ms_nedo = (time.perf_counter() - t0) * 1000.0 / 72.0 + ms_int
    _, m_nedo = compute_handweb_energy(q_nedo, test_scenes, fk, sdf_lib, preshape_t)

    def _fmt(name: str, m: dict[str, torch.Tensor], ms: float) -> str:
        return (
            f"  {name:24s} | PadSDF: {m['pad_sdf_cm'].mean():5.2f}cm | "
            f"WebPts: {m['active_web_pts'].mean():4.1f}/84 | Clip: {m['clip_cm'].mean():4.2f}cm | "
            f"Opp: {m['opp_dot'].mean():+.2f} | Clean: {m['clean_grasp'].mean()*100:5.1f}% | {ms:5.2f} ms"
        )

    print(_fmt("Plain GD (8 steps)", m_gd, ms_gd))
    print(_fmt("INTACT Direct (0 steps)", m_int, ms_int))
    print(_fmt("INTACT + NeDO (8 steps)", m_nedo, ms_nedo))

    # Per-object breakdown for INTACT + NeDO
    print("\n  Per-Object INTACT + NeDO Breakdown:")
    for pi, pname in enumerate(PROP_NAMES):
        mask = test_scenes["prop_type"] == pi
        print(
            f"    {pname:14s}: Clean={m_nedo['clean_grasp'][mask].mean()*100:5.1f}% | "
            f"PadSDF={m_nedo['pad_sdf_cm'][mask].mean():.2f}cm | "
            f"WebPts={m_nedo['active_web_pts'][mask].mean():4.1f}/84 | "
            f"Clip={m_nedo['clip_cm'][mask].mean():.2f}cm"
        )

    # Export 7 Hero Clips: Plain GD baseline on Mug + INTACT + NeDO on ALL 6 OBJECTS!
    hero_clips = []
    for p_idx in range(6):
        idxs = (test_scenes["prop_type"] == p_idx).nonzero(as_tuple=True)[0]
        # Pick best clean hero for this object (high active web points, lowest SDF & clip)
        score = m_nedo["pad_sdf_cm"][idxs] + 6.0 * m_nedo["clip_cm"][idxs] - 0.03 * m_nedo["active_web_pts"][idxs]
        best_i = int(idxs[score.argmin()].item())

        sc1 = {k: v[best_i : best_i + 1] for k, v in test_scenes.items()}
        pname = PROP_NAMES[p_idx]

        pairs = []
        if p_idx == 0:
            pairs.append(("Plain GD (8 steps)", q_gd[best_i], {k: float(v[best_i].item()) for k, v in m_gd.items()}))
        pairs.append(("INTACT + NeDO (8 steps)", q_nedo[best_i], {k: float(v[best_i].item()) for k, v in m_nedo.items()}))

        for label, q_sol, m_sol in pairs:
            frames_out = []
            obj_np = sc1["obj_traj"][0].cpu().numpy()
            # Also compute per-frame web SDF so Godot lights up the EXACT touching hand-web points!
            with torch.no_grad():
                out_f = fk(q_sol.unsqueeze(0))
                w_sdf_all = sdf_lib.query(
                    out_f["hand_web"], sc1["obj_traj"].unsqueeze(2), sc1["prop_type"]
                )[0].cpu().numpy()  # [T, 84]

            for t in range(T_FRAMES):
                fp = fk.export_frame_poses(q_sol[t])
                obj_p = obj_np[t] if m_sol["clean_grasp"] > 0.5 else obj_np[0]
                fp["obj_pos"] = np.round(obj_p, 5).tolist()
                fp["web_contact"] = [1 if (w_sdf_all[t, j] < 0.015 and w_sdf_all[t, j] > -0.005) else 0 for j in range(84)]
                frames_out.append(fp)

            hero_clips.append({
                "title": f"{pname}  |  {label}",
                "method": label,
                "is_nedo": "NeDO" in label,
                "prop_type": p_idx,
                "prop_name": pname,
                "table_y": TABLE_Y,
                "obs_center": np.round(sc1["obs_center"][0].cpu().numpy(), 5).tolist(),
                "obs_half": np.round(sc1["obs_half"][0].cpu().numpy(), 5).tolist(),
                "metrics": {
                    "pad_sdf_cm": round(m_sol["pad_sdf_cm"], 2),
                    "active_web_pts": round(m_sol["active_web_pts"], 1),
                    "clip_cm": round(m_sol["clip_cm"], 2),
                    "opp_dot": round(m_sol["opp_dot"], 2),
                    "clean": bool(m_sol["clean_grasp"] > 0.5),
                },
                "frames": frames_out,
            })

    summary = {
        "benchmark_n": 72,
        "nedo_kb": round(nedo_kb, 1),
        "robomocap_frames": priors["n_frames"],
        "plain_gd": {
            "pad_sdf_cm": round(float(m_gd["pad_sdf_cm"].mean()), 2),
            "web_pts": round(float(m_gd["active_web_pts"].mean()), 1),
            "clip_cm": round(float(m_gd["clip_cm"].mean()), 2),
            "clean_pct": round(float(m_gd["clean_grasp"].mean() * 100.0), 1),
            "ms": round(ms_gd, 2),
        },
        "intact_direct": {
            "pad_sdf_cm": round(float(m_int["pad_sdf_cm"].mean()), 2),
            "web_pts": round(float(m_int["active_web_pts"].mean()), 1),
            "clip_cm": round(float(m_int["clip_cm"].mean()), 2),
            "clean_pct": round(float(m_int["clean_grasp"].mean() * 100.0), 1),
            "ms": round(ms_int, 2),
        },
        "intact_nedo": {
            "pad_sdf_cm": round(float(m_nedo["pad_sdf_cm"].mean()), 2),
            "web_pts": round(float(m_nedo["active_web_pts"].mean()), 1),
            "clip_cm": round(float(m_nedo["clip_cm"].mean()), 2),
            "clean_pct": round(float(m_nedo["clean_grasp"].mean() * 100.0), 1),
            "ms": round(ms_nedo, 2),
        },
        "clips": hero_clips,
    }

    out_json = ROOT / "godot_mpfb2_demo" / "trajectories.json"
    with open(out_json, "w") as f:
        json.dump(summary, f)
    print(f"\nExported {len(hero_clips)} hero clips (all 6 objects) to {out_json} ({out_json.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
