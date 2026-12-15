"""
jepa_core.sadl: FP32-safe Supply And Demand Loss (Junhan Sun et al., arXiv:2611.21596).

Monitors upstream encoder representation H before a BatchNorm/LayerNorm projector
against downstream projector demand Q from Z (stop-gradient), activating only when
upstream supply K = min(F_excitation(H), F_tr(H, sg(Z))) falls short of Q.
"""

import math
import torch
import torch.nn.functional as F


def logdet_excitation(X: torch.Tensor, gamma: float = 10.0, eps: float = 1e-4) -> torch.Tensor:
    """
    Uncentered-denominator excitation F_excitation(X) in (0, 1].
    Normalizes centered sample-difference covariance Sigma_X by the scalar mean
    uncentered energy e_X = mean(X^2) = tr(Sigma_X)/D + ||mu_X||^2/D.
    Any shared mean shift ||mu_X|| >> std(X) shrinks ALL eigenvalues of Sigma_X / e_X
    toward 0 immediately, catching BatchNorm Jacobian nullspace collapse.
    """
    N, D = X.shape
    mu = X.mean(dim=0, keepdim=True)
    Xc = X - mu
    Sigma = (Xc.T @ Xc) / max(N, 1)
    # Scalar total uncentered energy per dimension: tr(Sigma)/D + ||mu||^2/D
    e_x = (X * X).mean() + eps
    R = Sigma / e_x
    R = 0.5 * (R + R.T)

    I_D = torch.eye(D, device=X.device, dtype=X.dtype)
    _, logdet = torch.linalg.slogdet(I_D + gamma * R)
    m = min(D, max(N - 1, 1))
    denom = m * math.log(1.0 + gamma)
    return (logdet / denom).clamp(min=1e-6, max=1.0)


def logdet_transmission(H: torch.Tensor, Z: torch.Tensor, gamma: float = 10.0, eps: float = 1e-3) -> torch.Tensor:
    """
    Whitened linear transmission F_tr(H, Z) in (0, 1].
    Measures how strongly variations in upstream H transmit linearly into downstream Z.
    """
    N, Dh = H.shape
    Dz = Z.shape[1]
    Hc = H - H.mean(dim=0, keepdim=True)
    Zc = Z - Z.mean(dim=0, keepdim=True)

    Sh = (Hc.T @ Hc) / max(N, 1) + eps * torch.eye(Dh, device=H.device, dtype=H.dtype)
    Sz = (Zc.T @ Zc) / max(N, 1) + eps * torch.eye(Dz, device=Z.device, dtype=Z.dtype)
    Shz = (Hc.T @ Zc) / max(N, 1)

    Lh = torch.linalg.cholesky(Sh)
    Lz = torch.linalg.cholesky(Sz)
    M1 = torch.linalg.solve_triangular(Lh, Shz, upper=False)
    C = torch.linalg.solve_triangular(Lz, M1.T, upper=False).T

    CtC = 0.5 * (C.T @ C + (C.T @ C).T)
    I_z = torch.eye(Dz, device=Z.device, dtype=Z.dtype)
    _, logdet = torch.linalg.slogdet(I_z + gamma * CtC)
    m = min(Dh, Dz, max(N - 1, 1))
    denom = m * math.log(1.0 + gamma)
    return (logdet / denom).clamp(min=1e-6, max=1.0)


def sadl_loss(
    H: torch.Tensor,
    Z: torch.Tensor,
    q_reg: torch.Tensor,
    max_tokens: int = 512,
    gamma: float = 10.0,
    eps: float = 1e-3,
) -> tuple[torch.Tensor, float, float]:
    """
    Supply And Demand Loss in strict FP32 (disables autocast for Cholesky stability).
    Returns: (loss, Q_float, K_float)
    """
    device_type = "cuda" if H.is_cuda else "cpu"
    with torch.amp.autocast(device_type, enabled=False):
        Hf = H.float().reshape(-1, H.shape[-1])
        Zf = Z.float().detach().reshape(-1, Z.shape[-1])
        if Hf.shape[0] > max_tokens:
            idx = torch.randperm(Hf.shape[0], device=H.device)[:max_tokens]
            Hf = Hf[idx]
            Zf = Zf[idx]

        with torch.no_grad():
            f_exc_z = logdet_excitation(Zf, gamma=gamma, eps=eps)
            Q = torch.sqrt((f_exc_z * q_reg.float().detach().clamp(min=1e-6, max=1.0)).clamp(min=1e-6))

        f_exc_h = logdet_excitation(Hf, gamma=gamma, eps=eps)
        f_tr = logdet_transmission(Hf, Zf, gamma=gamma, eps=eps)
        K = torch.minimum(f_exc_h, f_tr)

        loss = F.relu(torch.log(Q + 1e-6) - torch.log(K + 1e-6))
        return loss, Q.item(), K.item()
