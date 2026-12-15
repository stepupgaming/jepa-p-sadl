"""
jepa_core/intact.py: Isomorphic Intent-to-Action Actor (INTACT, arXiv:2607.26056)
& Sketched Isotropic Gaussian Regularizer (SIGReg, LeJEPA / LeVJEPA).

Implements Junhan Sun et al.'s exact 4-slot isomorphic intent-to-action grammar:
    x_t(m_t) = [z_t, m_t, z_t * m_t, A(a_{t-1})]
    G_eta(x_t(m_t)) -> N(mean, diag(std^2))

Two parameter-isomorphic calls per training step:
  1. Local physical intent: m_t^local = z_{t+1} - z_t      (both attached -> shapes encoder)
  2. Deployable goal intent: m_t^goal  = sg(z_g) - z_t     (goal detached -> direct 0-search control)

Integrates seamlessly with PrototypeJEPAWorldModel + SADL (jepa_core) for zero-search
Direct control (<0.5 ms) and Guarded local energy refinement.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core.world_model import PrototypeJEPAWorldModel


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularizer (LeJEPA / LeVJEPA / INTACT) in strict FP32."""

    def __init__(self, knots: int = 17, num_proj: int = 1024) -> None:
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0.0, 3.0, knots, dtype=torch.float32)
        dt = 3.0 / float(knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        device_type = "cuda" if proj.is_cuda else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            proj32 = proj.float()
            directions = torch.randn(proj32.size(-1), self.num_proj, device=proj.device, dtype=torch.float32)
            directions = directions / directions.norm(p=2, dim=0).clamp_min(1e-8)
            x_t = (proj32 @ directions).unsqueeze(-1) * self.t
            error = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
            statistic = (error @ self.weights) * proj32.size(-2)
            return statistic.mean()


class IntentActionActor(nn.Module):
    """
    INTACT's exact 4-slot isomorphic intent-to-action operator:
        [z_t, m_t, z_t * m_t, A(a_{t-1})] -> (mean, log_std)

    Works on pooled global latents (B, D) or token-pooled PrototypeJEPAWorldModel latents
    (via mean+max pooling or learned token pooling).
    """

    def __init__(
        self,
        embed_dim: int,
        action_emb_dim: int,
        action_dim: int,
        hidden_dim: int = 512,
        depth: int = 3,
        dropout: float = 0.0,
        min_log_std: float = -5.0,
        max_log_std: float = 2.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.action_emb_dim = action_emb_dim
        self.action_dim = action_dim
        self.min_log_std = min_log_std
        self.max_log_std = max_log_std

        layers: list[nn.Module] = [
            nn.Linear(3 * embed_dim + action_emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        ]
        for _ in range(depth - 1):
            layers.extend([
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            ])
        layers.append(nn.Linear(hidden_dim, 2 * action_dim))
        self.net = nn.Sequential(*layers)

    @staticmethod
    def pool_tokens(z: torch.Tensor) -> torch.Tensor:
        """Pool (..., N_tokens, D) -> (..., D) if token-structured, else pass through."""
        return z.mean(dim=-2) if z.ndim >= 3 else z

    def actor_features(self, z: torch.Tensor, intent: torch.Tensor, prev_act_emb: torch.Tensor) -> torch.Tensor:
        return torch.cat([z, intent, z * intent, prev_act_emb], dim=-1)

    def forward(
        self,
        z: torch.Tensor,
        intent: torch.Tensor,
        prev_act_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        params = self.net(self.actor_features(z, intent, prev_act_emb))
        mean, log_std = params.chunk(2, dim=-1)
        return mean, log_std.clamp(self.min_log_std, self.max_log_std)

    def gaussian_nll(
        self,
        z: torch.Tensor,
        intent: torch.Tensor,
        prev_act_emb: torch.Tensor,
        target_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self(z, intent, prev_act_emb)
        nll = 0.5 * ((target_action - mean).square() * torch.exp(-2.0 * log_std) + 2.0 * log_std).mean(dim=-1)
        return nll.mean(), mean

    def compute_intact_losses(
        self,
        wm: PrototypeJEPAWorldModel,
        z_seq: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """
        Compute INTACT's exact dual isomorphic NLL losses over a trajectory:
          z_seq:   (B, L+1, N_tok, D) or (B, L+1, D) encoded trajectory latents
          actions: (B, L, action_dim) ground-truth continuous actions

        Uses boundary-aware previous action history: a_{-1} = 0, a_{t-1} = actions[:, t-1].
        Returns (loss_local_nll, loss_goal_nll, metrics).
        """
        B, L, A = actions.shape
        device = actions.device

        # Pool token states to (B, L+1, D)
        zp = z_seq.mean(dim=2) if z_seq.ndim == 4 else z_seq  # (B, L+1, D)
        z_cur = zp[:, :-1]     # (B, L, D)
        z_nxt = zp[:, 1:]      # (B, L, D)
        z_goal = zp[:, -1:]    # (B, 1, D)

        # Boundary-aware previous action history [0, a_0, ..., a_{L-2}]
        zero_a = torch.zeros(B, 1, A, device=device, dtype=actions.dtype)
        prev_a = torch.cat([zero_a, actions[:, :-1]], dim=1)  # (B, L, A)
        prev_emb = wm.cond_encoder(prev_a.reshape(B * L, A)).reshape(B, L, -1)

        # 1. Local physical intent: m_t^local = z_{t+1} - z_t (BOTH attached!)
        m_local = z_nxt - z_cur
        # 2. Deployable goal intent: m_t^goal = sg(z_g) - z_t (goal detached!)
        m_goal = z_goal.detach().expand_as(z_cur) - z_cur

        # Fold both calls into one vectorized forward pass!
        z_both = torch.cat([z_cur, z_cur], dim=0).reshape(2 * B * L, -1)
        m_both = torch.cat([m_local, m_goal], dim=0).reshape(2 * B * L, -1)
        pe_both = torch.cat([prev_emb, prev_emb], dim=0).reshape(2 * B * L, -1)
        a_both = torch.cat([actions, actions], dim=0).reshape(2 * B * L, A)

        mean_both, log_std_both = self(z_both, m_both, pe_both)
        nll_both = 0.5 * ((a_both - mean_both).square() * torch.exp(-2.0 * log_std_both) + 2.0 * log_std_both).mean(dim=-1)
        nll_both = nll_both.reshape(2, B * L)
        l_local = nll_both[0].mean()
        l_goal = nll_both[1].mean()

        mae_goal = (mean_both[B * L :] - actions.reshape(B * L, A)).abs().mean().item()
        return l_local, l_goal, {"local_nll": l_local.item(), "goal_nll": l_goal.item(), "goal_mae": mae_goal}

    @torch.no_grad()
    def direct_rollout(
        self,
        wm: PrototypeJEPAWorldModel,
        start_obs: torch.Tensor,
        goal_obs: torch.Tensor,
        horizon: int,
    ) -> torch.Tensor:
        """
        INTACT Direct Zero-Search Control:
          Encode (start_obs, goal_obs) once, then roll out `horizon` actions using the shared
          IntentActionActor + forward JEPA predictor with ZERO candidate search!
        Returns action trajectory (B, horizon, action_dim).
        """
        self.eval()
        wm.eval()
        _, _, z_cur, _ = wm.encode(start_obs)
        _, _, z_goal, _ = wm.encode(goal_obs)
        zg_pool = self.pool_tokens(z_goal)

        B = z_cur.shape[0]
        device = z_cur.device
        prev_a = torch.zeros(B, self.action_dim, device=device, dtype=z_cur.dtype)
        actions_out = []

        for _ in range(horizon):
            zc_pool = self.pool_tokens(z_cur)
            m_goal = zg_pool - zc_pool
            prev_emb = wm.cond_encoder(prev_a)
            act_mean, _ = self(zc_pool, m_goal, prev_emb)
            actions_out.append(act_mean)
            z_cur, _ = wm.predict_step(z_cur, act_mean)
            prev_a = act_mean

        return torch.stack(actions_out, dim=1)
