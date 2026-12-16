"""jepa_core/identifiability.py: Reconstruction-Free Latent Identifiability Primitives.

Implements two complementary identifiability modules for JEPA world models:
  1. DSRegUnmixer (Klindt, Balestriero, Schölkopf, arXiv:2610.09457, Algorithm 1):
     Post-hoc (or decoupled) Dependency-Sparsity Regularization that whitens frozen
     LeJEPA latents h, estimates local observation-to-latent Jacobians B_a = dx/dh via
     k-NN ridge regression, and optimizes an exact orthogonal unmixing matrix R in O(d)
     (via skew-symmetric matrix exponential) to minimize the sparsity of B_a R^T.
     Recovers individual causal world factors 1-to-1 up to signed permutation with zero
     reconstruction and zero encoder retraining.
  2. SplitJEPAHead (arXiv:2610.12349):
     Partitions an orthogonal LeJEPA (SIGReg) latent into invariant (r_inv: task/object)
     and variant (r_var: camera/lighting/theme) blocks using a single matched-pair
     consistency loss ||r_inv(x1) - r_inv(x2)||^2 without any observation decoder.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core.intact import SIGReg


class DSRegUnmixer(nn.Module):
    """Post-hoc Dependency-Sparsity Regularization (DSReg, arXiv:2610.09457)."""

    def __init__(self, latent_dim: int, ridge_eps: float = 1e-2) -> None:
        super().__init__()
        self.d = latent_dim
        self.ridge_eps = ridge_eps
        self.register_buffer("mean", torch.zeros(latent_dim))
        self.register_buffer("whiten_mat", torch.eye(latent_dim))
        # Skew-symmetric parameter A -> R = exp(A - A^T) is strictly orthogonal in O(d)
        self.skew_param = nn.Parameter(torch.zeros(latent_dim, latent_dim))

    def rotation_matrix(self) -> torch.Tensor:
        A = self.skew_param - self.skew_param.T
        return torch.linalg.matrix_exp(A)

    def whiten(self, h: torch.Tensor) -> torch.Tensor:
        return (h - self.mean) @ self.whiten_mat.T

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Map raw JEPA latents h [..., d] -> unmixed causal latents z_tilde [..., d]."""
        h_w = self.whiten(h)
        R = self.rotation_matrix()
        return h_w @ R.T

    @torch.no_grad()
    def _fit_whitening(self, H: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        mu = H.mean(dim=0)
        Hc = H - mu
        cov = (Hc.T @ Hc) / max(H.shape[0] - 1, 1)
        cov = 0.5 * (cov + cov.T) + eps * torch.eye(self.d, device=H.device, dtype=H.dtype)
        evals, evecs = torch.linalg.eigh(cov)
        inv_sqrt = evecs @ torch.diag(evals.clamp(min=eps).rsqrt()) @ evecs.T
        self.mean.copy_(mu)
        self.whiten_mat.copy_(inv_sqrt)
        return Hc @ inv_sqrt.T

    def fit_posthoc(
        self,
        H: torch.Tensor,
        X: torch.Tensor,
        num_anchors: int = 64,
        k_neighbors: int = 32,
        steps: int = 200,
        lr: float = 0.05,
        l1_eps: float = 1e-4,
    ) -> dict[str, float]:
        """Algorithm 1 of DSReg: fit orthogonal unmixing matrix R on frozen (H, X).
        H: [N, d] frozen LeJEPA latents
        X: [N, p] flattened observations (or feature patches)
        """
        device = H.device
        H_f = H.float().detach()
        X_f = X.float().detach().reshape(H.shape[0], -1)
        N, d = H_f.shape
        k = min(k_neighbors, N - 1)
        m = min(num_anchors, N)

        # 1. Whiten frozen latents
        Hw = self._fit_whitening(H_f)

        # 2. Sample m anchors and estimate local Jacobians B_a = dx/dh [m, p, d] via k-NN ridge regression
        with torch.no_grad():
            anchor_idx = torch.randperm(N, device=device)[:m]
            Ha = Hw[anchor_idx]  # [m, d]
            dists = torch.cdist(Ha, Hw)  # [m, N]
            nn_idx = dists.topk(k + 1, largest=False).indices[:, 1:]  # [m, k] (exclude self)

            dH = Hw[nn_idx] - Ha.unsqueeze(1)              # [m, k, d]
            dX = X_f[nn_idx] - X_f[anchor_idx].unsqueeze(1)  # [m, k, p]

            # Ridge regression: B_a^T = (dH^T dH + eps I)^{-1} dH^T dX -> [m, d, p]
            HtH = torch.einsum("mkd,mke->mde", dH, dH) + self.ridge_eps * torch.eye(d, device=device).unsqueeze(0)
            HtX = torch.einsum("mkd,mkp->mdp", dH, dX)
            B_T = torch.linalg.solve(HtH, HtX)  # [m, d, p]
            B = B_T.transpose(1, 2)             # [m, p, d]

        # 3. Optimize orthogonal R in O(d) to minimize smooth L1 sparsity of B @ R^T
        opt = torch.optim.Adam([self.skew_param], lr=lr)
        init_loss = 0.0
        final_loss = 0.0
        for s in range(steps):
            opt.zero_grad()
            R = self.rotation_matrix()
            J_rot = torch.einsum("mpd,ed->mpe", B, R)  # B_a @ R^T
            loss = torch.sqrt(J_rot * J_rot + l1_eps).mean()
            if s == 0:
                init_loss = float(loss.item())
            loss.backward()
            opt.step()
            final_loss = float(loss.item())

        return {"init_sparsity": init_loss, "final_sparsity": final_loss}


class SplitJEPAHead(nn.Module):
    """SplitJEPA (arXiv:2610.12349): partitions orthogonal LeJEPA latents into [r_inv | r_var]."""

    def __init__(self, latent_dim: int, inv_dim: int) -> None:
        super().__init__()
        assert 0 < inv_dim < latent_dim
        self.latent_dim = latent_dim
        self.inv_dim = inv_dim
        self.var_dim = latent_dim - inv_dim
        self.sigreg = SIGReg(knots=17, num_proj=256)

    def split(self, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split r [..., D] -> (r_inv [..., inv_dim], r_var [..., var_dim])."""
        return r[..., : self.inv_dim], r[..., self.inv_dim :]

    def split_loss(
        self,
        r1: torch.Tensor,
        r2: torch.Tensor,
        pred_next: torch.Tensor | None = None,
        tgt_next: torch.Tensor | None = None,
        w_inv: float = 1.0,
        w_sig: float = 0.25,
        w_pred: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Reconstruction-free SplitJEPA loss on matched invariant pairs (x1, x2).
        r1, r2: [B, D] representations of two views sharing invariant task/object content
                under different camera/lighting/style/theme conditions.
        """
        r1_inv, _ = self.split(r1)
        r2_inv, _ = self.split(r2)

        # Invariant block consistency: forces variant nuisance factors into orthogonal complement r_var!
        l_inv = F.mse_loss(r1_inv, r2_inv)

        # SIGReg Gaussian/orthogonality constraint over the full representation r = [r_inv | r_var]
        r_all = torch.cat([r1, r2], dim=0)
        l_sig = self.sigreg(r_all) / float(r_all.shape[0])

        if pred_next is not None and tgt_next is not None:
            l_pred = F.mse_loss(pred_next, tgt_next.detach())
        else:
            l_pred = torch.zeros((), device=r1.device, dtype=r1.dtype)

        total = w_inv * l_inv + w_sig * l_sig + w_pred * l_pred
        return {
            "loss": total,
            "l_inv": l_inv.detach(),
            "l_sig": l_sig.detach(),
            "l_pred": l_pred.detach(),
        }
