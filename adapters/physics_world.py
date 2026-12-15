"""
adapters/physics_world.py: 3D Deformable Cloth/Soft-Body Physics Simulator & jepa_core Adapter.

Real vectorized 3D spring-mass deformable sheet (4x4 = 16 vertices in R^3) with:
  - Structural + shear elastic springs (Hooke's law + velocity damping)
  - Gravity and hard floor contact (z >= 0) with friction
  - 6-DoF continuous manipulation control: 3D force vectors (fx, fy, fz) applied
    to two opposite corner grasp handles (vertex 0 and vertex 15)

Plugs directly into jepa_core.PrototypeJEPAWorldModel:
  - MeshNodeEncoder: local per-vertex encoder (pos + vel -> H -> BatchNorm -> Z -> 64 prototypes)
  - ContinuousForceEncoder: maps 6-DoF continuous control vector -> d_model conditioning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core import PrototypeJEPAWorldModel

MESH_H, MESH_W = 4, 4
NUM_NODES = MESH_H * MESH_W  # 16 3D vertices
NODE_FEAT_DIM = 6            # (x, y, z, vx, vy, vz)
ACTION_DIM = 6               # (fx0, fy0, fz0, fx1, fy1, fz1) on 2 grasp corners


class DeformableCloth3DSim:
    """
    Fast vectorized 3D deformable cloth/soft-body simulator in PyTorch.
    Runs thousands of parallel 3D physics rollouts directly on GPU or CPU.
    """

    def __init__(self, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        self.spacing = 0.25
        self.dt = 0.025
        self.substeps = 5
        self.stiffness = 38.0
        self.damping = 2.8
        self.gravity = -4.5
        self.mass = 1.0

        # Build rest-pose 4x4 grid centered at x,y=0, z=0.6
        ys, xs = torch.meshgrid(
            torch.arange(MESH_H, dtype=torch.float32, device=self.device),
            torch.arange(MESH_W, dtype=torch.float32, device=self.device),
            indexing="ij",
        )
        rest_x = (xs - (MESH_W - 1) / 2.0) * self.spacing
        rest_y = (ys - (MESH_H - 1) / 2.0) * self.spacing
        rest_z = torch.full_like(rest_x, 0.65)
        self.rest_pos = torch.stack([rest_x, rest_y, rest_z], dim=-1).reshape(NUM_NODES, 3)

        # Build structural + shear springs (edge pairs + rest lengths)
        edges = []
        for r in range(MESH_H):
            for c in range(MESH_W):
                i = r * MESH_W + c
                for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < MESH_H and 0 <= nc < MESH_W:
                        j = nr * MESH_W + nc
                        edges.append((i, j))
        self.edge_i = torch.tensor([e[0] for e in edges], dtype=torch.long, device=self.device)
        self.edge_j = torch.tensor([e[1] for e in edges], dtype=torch.long, device=self.device)
        diff = self.rest_pos[self.edge_i] - self.rest_pos[self.edge_j]
        self.rest_len = diff.norm(dim=-1)  # (E,)

    @torch.no_grad()
    def sample_initial_state(self, batch_size: int) -> torch.Tensor:
        """Sample diverse initial 3D cloth poses (pos + vel): (B, 16, 6)."""
        pos = self.rest_pos.unsqueeze(0).expand(batch_size, -1, -1).clone()
        # Random global translation + slight tilt/ripple
        shift = torch.empty(batch_size, 1, 3, device=self.device)
        shift[:, :, 0].uniform_(-0.35, 0.35)
        shift[:, :, 1].uniform_(-0.35, 0.35)
        shift[:, :, 2].uniform_(-0.15, 0.25)
        pos = pos + shift + torch.randn_like(pos) * 0.02
        pos[:, :, 2] = pos[:, :, 2].clamp(min=0.05)
        vel = torch.randn(batch_size, NUM_NODES, 3, device=self.device) * 0.05
        return torch.cat([pos, vel], dim=-1)

    @torch.no_grad()
    def step(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Advance 3D deformable cloth by one macro-step (substeps x dt) under 6-DoF force.
          state:  (B, 16, 6) -> [pos(3), vel(3)]
          action: (B, 6)     -> [force_corner0(3), force_corner15(3)] in [-1, 1]
        """
        B = state.shape[0]
        pos = state[:, :, :3].clone()
        vel = state[:, :, 3:].clone()
        act = action.clamp(-1.5, 1.5) * 14.0  # physical Newtons

        f_ext = torch.zeros_like(pos)
        f_ext[:, :, 2] = self.gravity * self.mass
        # Apply continuous 3D manipulation forces to the two grasp corners (0 and 15)
        f_ext[:, 0, :] += act[:, 0:3]
        f_ext[:, NUM_NODES - 1, :] += act[:, 3:6]

        for _ in range(self.substeps):
            forces = f_ext.clone()
            # Vectorized spring forces across all structural + shear edges
            pi = pos[:, self.edge_i]  # (B, E, 3)
            pj = pos[:, self.edge_j]
            vi = vel[:, self.edge_i]
            vj = vel[:, self.edge_j]

            d = pj - pi
            dist = d.norm(dim=-1, keepdim=True).clamp(min=1e-5)
            dir_ij = d / dist
            stretch = dist.squeeze(-1) - self.rest_len.unsqueeze(0)  # (B, E)
            rel_v = ((vj - vi) * dir_ij).sum(dim=-1)

            f_mag = (self.stiffness * stretch + self.damping * rel_v).unsqueeze(-1)
            f_vec = f_mag * dir_ij  # (B, E, 3)

            forces.index_add_(1, self.edge_i, f_vec)
            forces.index_add_(1, self.edge_j, -f_vec)

            # Global air drag for stability
            forces = forces - 0.6 * vel

            # Symplectic Euler update
            vel = vel + (forces / self.mass) * self.dt
            pos = pos + vel * self.dt

            # Floor collision (z >= 0) with friction
            hit = pos[:, :, 2] < 0.0
            pos[:, :, 2] = pos[:, :, 2].clamp(min=0.0)
            vel[:, :, 2] = torch.where(hit & (vel[:, :, 2] < 0.0), torch.zeros_like(vel[:, :, 2]), vel[:, :, 2])
            vel[:, :, 0] = torch.where(hit, vel[:, :, 0] * 0.7, vel[:, :, 0])
            vel[:, :, 1] = torch.where(hit, vel[:, :, 1] * 0.7, vel[:, :, 1])

        return torch.cat([pos, vel], dim=-1)

    @torch.no_grad()
    def rollout(self, init_state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Roll out actions (B, H, 6) from init_state (B, 16, 6) -> states (B, H+1, 16, 6)."""
        states = [init_state]
        cur = init_state
        for t in range(actions.shape[1]):
            cur = self.step(cur, actions[:, t])
            states.append(cur)
        return torch.stack(states, dim=1)


class MeshNodeEncoder(nn.Module):
    """
    Local per-vertex 3D physics encoder: (B, 16, 6) -> H -> BatchNorm1d -> Z -> K prototypes.
    Protected by SADL against BatchNorm Jacobian nullspace collapse.
    """

    def __init__(self, d_model: int = 192, num_prototypes: int = 64):
        super().__init__()
        self.in_mlp = nn.Sequential(
            nn.Linear(NODE_FEAT_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.proj_bn = nn.BatchNorm1d(d_model)
        self.proj_fc = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.proto_head = nn.Linear(d_model, num_prototypes, bias=False)

    def forward(self, state: torch.Tensor):
        # state: (B, 16, 6)
        B = state.shape[0]
        H = self.in_mlp(state)
        h_bn = self.proj_bn(H.reshape(B * NUM_NODES, -1)).reshape(B, NUM_NODES, -1)
        Z = self.out_norm(h_bn + self.proj_fc(h_bn))
        logits = self.proto_head(F.normalize(Z, dim=-1))
        return H, Z, logits


class ContinuousForceEncoder(nn.Module):
    """Maps continuous 6-DoF 3D manipulation forces (B, 6) -> conditioning vector (B, D)."""

    def __init__(self, d_model: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ACTION_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        return self.net(action.float())


def build_physics_world_model(
    d_model: int = 192,
    n_heads: int = 6,
    pred_layers: int = 4,
    num_prototypes: int = 64,
    use_sadl: bool = True,
    sadl_weight: float = 0.15,
) -> PrototypeJEPAWorldModel:
    return PrototypeJEPAWorldModel(
        state_encoder=MeshNodeEncoder(d_model=d_model, num_prototypes=num_prototypes),
        cond_encoder=ContinuousForceEncoder(d_model=d_model),
        d_model=d_model,
        num_tokens=NUM_NODES,
        n_heads=n_heads,
        pred_layers=pred_layers,
        num_prototypes=num_prototypes,
        use_sadl=use_sadl,
        sadl_weight=sadl_weight,
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    sim = DeformableCloth3DSim("cpu")
    s0 = sim.sample_initial_state(4)
    acts = torch.empty(4, 4, ACTION_DIM).uniform_(-1.0, 1.0)
    traj = sim.rollout(s0, acts)
    assert not torch.isnan(traj).any(), "NaN in 3D cloth sim!"
    wm = build_physics_world_model()
    loss, info, _, _ = wm.compute_jepa_loss(traj, acts, torch.full((4,), 4, dtype=torch.long))
    loss.backward()
    print(f"3D Deformable Physics + JEPA CPU check OK! traj={tuple(traj.shape)} | info={ {k: round(v, 3) for k, v in info.items()} }")
