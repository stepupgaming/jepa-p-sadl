"""jepa_core/exp_jepa.py: ExpJEPA Online Experience Self-Learning Primitives.

Implements the core online exploration primitives from ExpJEPA (Zheyuan Zhang, Dec 2026):
  1. ErrorValueCritic Q_psi(c_t, a_t): off-policy TD critic predicting the discounted sum
     of future latent prediction errors (gamma = 0.9), with live error recomputation on
     replay batches under the current world model.
  2. Combined Exploration Planner Objective C_mix(a) = standardize(C_goal) - beta * standardize(Q_psi)
     for combining goal-conditioned CEM/beam planning with multi-step curiosity.
  3. Linear exploration phase-in schedule epsilon(n) = 1 - 0.9 * min(n / N_warmup, 1).
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


def exploration_epsilon(update_step: int, warmup_updates: int = 50_000, min_eps: float = 0.1) -> float:
    """Linearly decays random-action probability from 1.0 -> min_eps over warmup_updates."""
    frac = min(float(update_step) / max(float(warmup_updates), 1.0), 1.0)
    return 1.0 - (1.0 - min_eps) * frac


def combine_goal_and_curiosity(
    goal_costs: torch.Tensor,
    error_values: torch.Tensor,
    beta: float = 0.25,
    eps: float = 1e-6,
) -> torch.Tensor:
    """ExpJEPA Eq. (10): C_mix = zscore(C_goal) - beta * zscore(Q_psi). Lower is better."""
    c_std = (goal_costs - goal_costs.mean(dim=-1, keepdim=True)) / (goal_costs.std(dim=-1, keepdim=True) + eps)
    q_std = (error_values - error_values.mean(dim=-1, keepdim=True)) / (error_values.std(dim=-1, keepdim=True) + eps)
    return c_std - beta * q_std


class ErrorValueCritic(nn.Module):
    """Off-policy TD critic Q_psi(context, action) estimating discounted future JEPA error.

    Credit-assigns multi-step setup actions (e.g., navigating to an object or opening a submenu)
    that unlock high prediction-error interactions several steps later, without training a policy
    or requiring an auxiliary ensemble.
    """

    def __init__(
        self,
        context_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        gamma: float = 0.9,
        ema_decay: float = 0.995,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.ema_decay = ema_decay
        self.q_net = nn.Sequential(
            nn.Linear(context_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.target_net = copy.deepcopy(self.q_net)
        for p in self.target_net.parameters():
            p.requires_grad = False

    def forward(self, context: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """context: [..., context_dim], action: [..., action_dim] -> Q [...,]."""
        return self.q_net(torch.cat([context.detach(), action], dim=-1)).squeeze(-1)

    @torch.no_grad()
    def target_value(self, context: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.target_net(torch.cat([context, action], dim=-1)).squeeze(-1)

    @torch.no_grad()
    def update_target(self) -> None:
        for p_o, p_t in zip(self.q_net.parameters(), self.target_net.parameters()):
            p_t.data.mul_(self.ema_decay).add_(p_o.data, alpha=1.0 - self.ema_decay)

    def td_loss(
        self,
        context_t: torch.Tensor,
        action_t: torch.Tensor,
        pred_z_next: torch.Tensor,
        true_z_next: torch.Tensor,
        context_next: torch.Tensor,
        next_best_action: torch.Tensor,
        done: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Recomputes live JEPA error r_t = mean((pred_z - true_z)^2) and returns (TD loss, mean r_t).
        Blocks gradients into the world model via detach().
        """
        with torch.no_grad():
            r_t = ((pred_z_next.detach() - true_z_next.detach()) ** 2).mean(dim=-1)
            q_next = self.target_value(context_next.detach(), next_best_action.detach())
            not_done = 1.0 - done.float() if done is not None else 1.0
            y_t = r_t + self.gamma * not_done * q_next

        q_pred = self.forward(context_t, action_t)
        return F.mse_loss(q_pred, y_t), r_t.mean()
