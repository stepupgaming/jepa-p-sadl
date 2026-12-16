"""jepa_core/platonic_intact.py: Tangent-Space Language-to-Delta Alignment (Platonic INTACT).

Implements the core tangent-bundle alignment mechanism (inspired by SADL/INTACT-JEPA and
vanwayplus/open_solved_jepa's siglip_cka_delta_hybrid reproduction):
  - Keeps the visual-motor JEPA latent manifold M_z pure via stop-gradient sg(z_t).
  - Decomposes frozen text embeddings e(u) orthogonally into:
      1. e_locus(u) = (I - Pi_A) e(u)   (static object / spatial locus)
      2. v_dir(u)                        (bias-free odd-symmetric direction/polarity fiber)
      3. gamma_tempo(u)                  (positive speed / tempo multiplier)
  - Fiber-Linear Tangent-Bundle Morphism:
      m_hat_t(z_t, u) = gamma_tempo(u) * J_psi(sg(z_t), e_locus(u)) @ v_dir(u)
  - Hybrid Tangent Loss: Linear CKA + Cosine + Norm + Pairwise Delta alignment
    against physical state displacements delta_z_t = z_{t+tau} - z_t.
  - Feeds m_hat_t directly into jepa_core.intact.IntentActionActor for <2 ms zero-search control.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def linear_cka_loss(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """1 - Linear CKA similarity between two [B, D] representations (strict FP32)."""
    with torch.amp.autocast("cuda" if x.is_cuda else "cpu", enabled=False):
        xf = x.float()
        yf = y.float()
        xc = xf - xf.mean(dim=0, keepdim=True)
        yc = yf - yf.mean(dim=0, keepdim=True)
        xy = xc.T @ yc
        xx = xc.T @ xc
        yy = yc.T @ yc
        hsic_xy = (xy * xy).sum()
        denom = torch.sqrt((xx * xx).sum().clamp(min=eps) * (yy * yy).sum().clamp(min=eps))
        cka = (hsic_xy / denom.clamp(min=eps)).clamp(0.0, 1.0)
        return 1.0 - cka


def tangent_hybrid_loss(
    m_pred: torch.Tensor,
    delta_z: torch.Tensor,
    w_cos: float = 1.0,
    w_cka: float = 0.5,
    w_norm: float = 0.25,
    w_pair: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Hybrid tangent-space alignment loss: Cosine + Linear CKA + Norm + Pairwise Delta."""
    dz = delta_z.detach()
    cos_sim = F.cosine_similarity(m_pred, dz, dim=-1).mean()
    l_cos = 1.0 - cos_sim
    l_cka = linear_cka_loss(m_pred, dz)
    l_norm = F.smooth_l1_loss(m_pred.norm(dim=-1), dz.norm(dim=-1), beta=0.2)

    # Pairwise difference structure (preserves relative directions & antonym flips!)
    if m_pred.shape[0] >= 2:
        dp_pred = m_pred.unsqueeze(1) - m_pred.unsqueeze(0)  # [B, B, D]
        dp_true = dz.unsqueeze(1) - dz.unsqueeze(0)
        l_pair = F.smooth_l1_loss(dp_pred, dp_true, beta=0.2)
    else:
        l_pair = torch.zeros((), device=m_pred.device, dtype=m_pred.dtype)

    total = w_cos * l_cos + w_cka * l_cka + w_norm * l_norm + w_pair * l_pair
    return {
        "loss": total,
        "cos": cos_sim.detach(),
        "l_cos": l_cos.detach(),
        "l_cka": l_cka.detach(),
        "l_norm": l_norm.detach(),
        "l_pair": l_pair.detach(),
    }


class OrthogonalTextDecomposer(nn.Module):
    """Splits a frozen text embedding e(u) into orthogonal locus + odd-symmetric direction + tempo."""

    def __init__(self, text_dim: int, dir_dim: int = 16) -> None:
        super().__init__()
        self.text_dim = text_dim
        self.dir_dim = dir_dim
        # Orthonormalizable basis A [text_dim, dir_dim] for action/polarity subspace Pi_A
        self.action_basis = nn.Parameter(torch.randn(text_dim, dir_dim) * 0.02)
        # Bias-free odd-symmetric direction projection & tempo head
        self.dir_proj = nn.Linear(dir_dim, dir_dim, bias=False)
        self.tempo_head = nn.Linear(dir_dim, 1, bias=False)

    def forward(self, text_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """text_emb: [B, text_dim] -> (e_locus [B, text_dim], v_dir [B, dir_dim], gamma_tempo [B, 1])."""
        # QR orthogonalization keeps Pi_A = Q Q^T strictly an orthogonal projector!
        Q, _ = torch.linalg.qr(self.action_basis)  # [text_dim, dir_dim]
        coords = text_emb @ Q                      # [B, dir_dim]
        e_locus = text_emb - coords @ Q.T          # (I - Pi_A) e(u)
        v_dir = self.dir_proj(coords)              # odd-symmetric: v_dir(-c) = -v_dir(c)
        gamma_tempo = F.softplus(self.tempo_head(coords)) + 0.25
        return e_locus, v_dir, gamma_tempo


class TangentBundleMorphism(nn.Module):
    """Fiber-linear map m_hat_t = gamma_tempo(u) * J_psi(sg(z_t), e_locus(u)) @ v_dir(u).

    Guarantees exact sign-flip equivariance with respect to v_dir (antonym reversals) and
    multiplicative speed scaling via gamma_tempo, while blocking text gradients from
    corrupting z_t via stop-gradient.
    """

    def __init__(
        self,
        latent_dim: int,
        text_dim: int,
        dir_dim: int = 16,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.dir_dim = dir_dim
        self.decomposer = OrthogonalTextDecomposer(text_dim=text_dim, dir_dim=dir_dim)
        self.jacobian_net = nn.Sequential(
            nn.Linear(latent_dim + text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim * dir_dim),
        )

    def forward(self, z_t: torch.Tensor, text_emb: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        e_locus, v_dir, gamma_tempo = self.decomposer(text_emb)
        # Stop-gradient on z_t preserves the pure visual-motor JEPA manifold!
        inp = torch.cat([z_t.detach(), e_locus], dim=-1)
        J = self.jacobian_net(inp).view(z_t.shape[0], self.latent_dim, self.dir_dim)
        m_hat = gamma_tempo * torch.einsum("bij,bj->bi", J, v_dir)
        return m_hat, {
            "e_locus": e_locus,
            "v_dir": v_dir,
            "gamma_tempo": gamma_tempo,
        }
