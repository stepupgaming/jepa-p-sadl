"""
Multimodal Reasoning-JEPA-P + SADL (Supply And Demand Loss).

Takes RAW NOISY 64x64x3 continuous RGB images + compositional natural-language
instructions (NO discrete op IDs, NO pretrained weights, ZERO pixel reconstruction
gradients into encoder, text encoder, or predictor).

Integrates Junhan Sun's SADL (Supply And Demand Loss) directly between the
upstream RGB patch encoder representation H and the BatchNorm projector output Z,
preventing Jacobian nullspace collapse while training from scratch on noisy pixels.
"""

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from grid_world import GRID_SIZE, NUM_CELLS, NUM_COLORS
from multimodal_world import MAX_TEXT_LEN, PATCH_SIZE, VOCAB
from jepa_p import AsymAdaLNBlock
from models import BiDirBlock, count_trainable_params


# ---------------------------------------------------------------------------
# SADL: Supply And Demand Loss (Junhan Sun et al., arXiv:2611.21596)
# ---------------------------------------------------------------------------
def _logdet_excitation(X: torch.Tensor, gamma: float = 10.0, eps: float = 1e-4) -> torch.Tensor:
    """
    Uncentered-denominator excitation F_excitation(X) in (0, 1].
    Measures sample-difference covariance Sigma_X relative to total uncentered energy
    E_X = Sigma_X + mu_X mu_X^T. Detects BatchNorm mean-shift collapse immediately.
    X: (N, D) float32
    """
    N, D = X.shape
    mu = X.mean(dim=0, keepdim=True)
    Xc = X - mu
    Sigma = (Xc.T @ Xc) / max(N, 1)                 # (D, D)
    E = (X.T @ X) / max(N, 1) + eps * torch.eye(D, device=X.device, dtype=X.dtype)
    # Ratio matrix R = E^{-1/2} Sigma E^{-1/2} has same eigenvalues as Sigma E^{-1}
    # Use Cholesky of E for fast, symmetric, numerically stable logdet:
    L = torch.linalg.cholesky(E)
    # Solve L Y = Sigma -> Y = L^{-1} Sigma; then L^{-1} Sigma L^{-T}
    Y = torch.linalg.solve_triangular(L, Sigma, upper=False)
    R = torch.linalg.solve_triangular(L, Y.T, upper=False).T
    R = 0.5 * (R + R.T)
    I_D = torch.eye(D, device=X.device, dtype=X.dtype)
    sign, logdet = torch.linalg.slogdet(I_D + gamma * R)
    m = min(D, max(N - 1, 1))
    denom = m * math.log(1.0 + gamma)
    return (logdet / denom).clamp(min=1e-6, max=1.0)


def _logdet_transmission(H: torch.Tensor, Z: torch.Tensor, gamma: float = 10.0, eps: float = 1e-4) -> torch.Tensor:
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
    # Whitened cross-covariance C = Lh^{-1} Shz Lz^{-T}
    M1 = torch.linalg.solve_triangular(Lh, Shz, upper=False)
    C = torch.linalg.solve_triangular(Lz, M1.T, upper=False).T
    CtC = C.T @ C
    CtC = 0.5 * (CtC + CtC.T)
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
) -> tuple[torch.Tensor, float, float]:
    """
    Supply And Demand Loss:
      Demand Q = sqrt(F_excitation(sg(Z)) * sg(q_reg))
      Supply K = min(F_excitation(H), F_tr(H, sg(Z)))
      Loss     = ReLU(log(Q + eps) - log(K + eps))
    Operates strictly on upstream H without distorting Z.
    Runs in strict FP32 (autocast disabled) for numerical stability of Cholesky/logdet.
    """
    with torch.amp.autocast("cuda", enabled=False):
        Hf = H.float().reshape(-1, H.shape[-1])
        Zf = Z.float().detach().reshape(-1, Z.shape[-1])
        if Hf.shape[0] > max_tokens:
            idx = torch.randperm(Hf.shape[0], device=H.device)[:max_tokens]
            Hf = Hf[idx]
            Zf = Zf[idx]

        with torch.no_grad():
            f_exc_z = _logdet_excitation(Zf, gamma=gamma, eps=1e-3)
            Q = torch.sqrt((f_exc_z * q_reg.float().detach().clamp(min=1e-6, max=1.0)).clamp(min=1e-6))

        f_exc_h = _logdet_excitation(Hf, gamma=gamma, eps=1e-3)
        f_tr = _logdet_transmission(Hf, Zf, gamma=gamma, eps=1e-3)
        K = torch.minimum(f_exc_h, f_tr)

        loss = F.relu(torch.log(Q + 1e-6) - torch.log(K + 1e-6))
        return loss, Q.item(), K.item()


# ---------------------------------------------------------------------------
# Multimodal Visual + Language Encoders
# ---------------------------------------------------------------------------
class NoisyRGBPatchEncoder(nn.Module):
    """
    Local-anchored continuous RGB patch encoder with explicit upstream H -> BatchNorm Projector -> Z.
    Processes raw 64x64x3 noisy RGB images (8x8 patches) completely from scratch.
    """

    def __init__(self, d_model: int, num_prototypes: int):
        super().__init__()
        # Local multi-layer CNN stem operating strictly within each 8x8 patch (kernel/stride preserves 8x8 grid)
        self.stem = nn.Sequential(
            nn.Conv2d(3, d_model // 2, kernel_size=4, stride=4),  # 64 -> 16 (2x2 sub-patches per cell)
            nn.GELU(),
            nn.Conv2d(d_model // 2, d_model, kernel_size=2, stride=2),  # 16 -> 8 (exact 8x8 cell grid)
            nn.GELU(),
        )
        # Upstream representation H (before BatchNorm projector — where SADL monitors supply!)
        self.enc_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        # Projector with BatchNorm1d (the exact structure that creates Jacobian nullspaces in SSL/JEPA!)
        self.proj_bn = nn.BatchNorm1d(d_model)
        self.proj_fc = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.proto_head = nn.Linear(d_model, num_prototypes, bias=False)

    def forward(self, rgb: torch.Tensor):
        # rgb: (B, 3, 64, 64)
        B = rgb.shape[0]
        feat = self.stem(rgb).flatten(2).transpose(1, 2)  # (B, 64, D)
        H = feat + self.enc_mlp(feat)                     # upstream encoder rep H: (B, 64, D)
        # BatchNorm projector: (B*64, D) -> (B, 64, D)
        h_bn = self.proj_bn(H.reshape(B * NUM_CELLS, -1)).reshape(B, NUM_CELLS, -1)
        Z = self.out_norm(h_bn + self.proj_fc(h_bn))      # downstream projector rep Z
        logits = self.proto_head(F.normalize(Z, dim=-1))
        return H, Z, logits


class TextInstructionEncoder(nn.Module):
    """Encodes a natural-language instruction (B, MAX_TEXT_LEN) into a continuous operator vector (B, D)."""

    def __init__(self, d_model: int, n_heads: int = 6, n_layers: int = 2):
        super().__init__()
        self.word_emb = nn.Embedding(VOCAB.size, d_model, padding_idx=VOCAB.pad_id)
        self.pos_emb = nn.Embedding(MAX_TEXT_LEN, d_model)
        self.register_buffer("pos_ids", torch.arange(MAX_TEXT_LEN), persistent=False)
        self.blocks = nn.ModuleList([BiDirBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, text_ids: torch.Tensor) -> torch.Tensor:
        # text_ids: (B, MAX_TEXT_LEN)
        mask = (text_ids != VOCAB.pad_id).float().unsqueeze(-1)  # (B, T, 1)
        x = self.word_emb(text_ids) + self.pos_emb(self.pos_ids).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        # Masked mean pool over non-padding words
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return pooled


# ---------------------------------------------------------------------------
# Multimodal Reasoning-JEPA-P + SADL
# ---------------------------------------------------------------------------
class MultimodalReasoningJEPA(nn.Module):
    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 6,
        pred_layers: int = 4,
        num_prototypes: int = 32,
        temp_s: float = 0.1,
        temp_t: float = 0.04,
        ema_momentum: float = 0.992,
        use_sadl: bool = True,
        sadl_weight: float = 0.5,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_prototypes = num_prototypes
        self.temp_s = temp_s
        self.temp_t = temp_t
        self.ema_momentum = ema_momentum
        self.use_sadl = use_sadl
        self.sadl_weight = sadl_weight

        self.visual_encoder = NoisyRGBPatchEncoder(d_model, num_prototypes)
        self.target_encoder = copy.deepcopy(self.visual_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.text_encoder = TextInstructionEncoder(d_model, n_heads=n_heads, n_layers=2)

        # Shared prototype embedding table for differentiable Hopfield rollout snap
        self.proto_embed = nn.Parameter(torch.randn(num_prototypes, d_model) * (1.0 / math.sqrt(d_model)))
        self.snap_norm = nn.LayerNorm(d_model)

        self.row_emb = nn.Embedding(GRID_SIZE, d_model)
        self.col_emb = nn.Embedding(GRID_SIZE, d_model)
        rows = torch.arange(GRID_SIZE).repeat_interleave(GRID_SIZE)
        cols = torch.arange(GRID_SIZE).repeat(GRID_SIZE)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("cols", cols, persistent=False)

        self.blocks = nn.ModuleList([AsymAdaLNBlock(d_model, n_heads) for _ in range(pred_layers)])
        self.pred_norm = nn.LayerNorm(d_model)
        self.pred_proto_head = nn.Linear(d_model, num_prototypes, bias=False)

        self.register_buffer("center", torch.zeros(1, 1, num_prototypes))

        # Strictly DETACHED linear readout probe (zero pixel/label gradients into encoders or predictor!)
        self.readout = nn.Linear(d_model, NUM_COLORS)

    @torch.no_grad()
    def update_ema(self):
        m = self.ema_momentum
        for p_s, p_t in zip(self.visual_encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(m).add_(p_s.data, alpha=1.0 - m)
        for b_s, b_t in zip(self.visual_encoder.buffers(), self.target_encoder.buffers()):
            b_t.data.copy_(b_s.data)

    def encode_rgb(self, rgb: torch.Tensor):
        H, Z, logits = self.visual_encoder(rgb)
        probs = F.softmax(logits / self.temp_s, dim=-1)
        z_snapped = self.snap_norm(Z + torch.matmul(probs, self.proto_embed))
        return H, Z, z_snapped, logits

    def predict_step_text(self, z: torch.Tensor, text_ids: torch.Tensor):
        cond = self.text_encoder(text_ids)
        pos = self.row_emb(self.rows) + self.col_emb(self.cols)
        h = z
        for blk in self.blocks:
            h = blk(h, cond, pos)
        h = self.pred_norm(h)
        logits = self.pred_proto_head(F.normalize(h, dim=-1))
        probs = F.softmax(logits / self.temp_s, dim=-1)
        z_next = self.snap_norm(h + torch.matmul(probs, self.proto_embed))
        return z_next, logits

    def decode_detached(self, z: torch.Tensor) -> torch.Tensor:
        return self.readout(z.detach())

    def compute_loss(
        self,
        rgb_seq: torch.Tensor,
        text_seq: torch.Tensor,
        gt_states: torch.Tensor,
        lengths: torch.Tensor,
    ):
        """
        rgb_seq:   (B, max_L+1, 3, 64, 64) noisy continuous RGB frames
        text_seq:  (B, max_L, MAX_TEXT_LEN) natural-language instruction tokens
        gt_states: (B, max_L+1, 64) used ONLY for strictly detached linear probe!
        """
        B, max_Lp1 = rgb_seq.shape[:2]
        max_L = max_Lp1 - 1

        H0, Z0, z0, logits0 = self.encode_rgb(rgb_seq[:, 0])

        # Detached EMA target prototype distributions on future noisy RGB frames
        with torch.no_grad():
            flat_rgb = rgb_seq[:, 1:].reshape(B * max_L, 3, 64, 64)
            _, _, t_logits_flat = self.target_encoder(flat_rgb)
            t_logits = t_logits_flat.reshape(B, max_L, NUM_CELLS, self.num_prototypes)
            batch_center = t_logits.mean(dim=(0, 1, 2), keepdim=True).squeeze(1)
            self.center.mul_(0.95).add_(batch_center, alpha=0.05)
            t_probs = F.softmax((t_logits - self.center.unsqueeze(1)) / self.temp_t, dim=-1)

        # Marginal entropy regularizer (me-max) on student prototype usage
        p0_mean = F.softmax(logits0 / self.temp_s, dim=-1).mean(dim=(0, 1))
        ent = -(p0_mean * torch.log(p0_mean + 1e-8)).sum()
        me_max_loss = -ent + math.log(self.num_prototypes)
        q_reg = torch.exp(ent) / float(self.num_prototypes)  # in (0, 1]

        # SADL: protect upstream encoder H from BatchNorm Jacobian nullspace collapse
        if self.use_sadl:
            s_loss, q_val, k_val = sadl_loss(H0, Z0, q_reg)
        else:
            s_loss = torch.tensor(0.0, device=rgb_seq.device)
            q_val, k_val = 0.0, 0.0

        # 1. Recursive multi-step latent rollout driven by natural-language instructions
        z_cur = z0
        roll_losses = []
        readout_losses = [
            F.cross_entropy(self.readout(z0.detach()).reshape(-1, NUM_COLORS), gt_states[:, 0].reshape(-1))
        ]

        for step in range(max_L):
            valid = lengths > step
            if not valid.any():
                break
            z_cur, pred_logits = self.predict_step_text(z_cur, text_seq[:, step])
            log_p_s = F.log_softmax(pred_logits[valid] / self.temp_s, dim=-1)
            p_t = t_probs[valid, step]
            roll_losses.append(-(p_t * log_p_s).sum(dim=-1).mean())

            logits_k = self.readout(z_cur[valid].detach())
            readout_losses.append(
                F.cross_entropy(logits_k.reshape(-1, NUM_COLORS), gt_states[valid, step + 1].reshape(-1))
            )

        # 2. Teacher-forced 1-step transitions on intermediate noisy RGB frames
        tf_losses = []
        for step in range(1, max_L):
            valid = lengths > step
            if not valid.any():
                break
            _, _, z_prev, _ = self.encode_rgb(rgb_seq[valid, step])
            _, pred_logits = self.predict_step_text(z_prev, text_seq[valid, step])
            log_p_s = F.log_softmax(pred_logits / self.temp_s, dim=-1)
            p_t = t_probs[valid, step]
            tf_losses.append(-(p_t * log_p_s).sum(dim=-1).mean())

        roll_loss = sum(roll_losses) / len(roll_losses)
        tf_loss = sum(tf_losses) / len(tf_losses) if tf_losses else torch.tensor(0.0, device=rgb_seq.device)
        readout_loss = sum(readout_losses) / len(readout_losses)

        total_loss = (
            roll_loss
            + 0.5 * tf_loss
            + 1.0 * me_max_loss
            + self.sadl_weight * s_loss
            + readout_loss
        )

        return total_loss, {
            "roll": roll_loss.item(),
            "probe": readout_loss.item(),
            "sadl": s_loss.item(),
            "Q": q_val,
            "K": k_val,
            "perp": math.exp(ent.item()),
        }


if __name__ == "__main__":
    from grid_world import CompositionalGridDataset
    from multimodal_world import render_grids_to_rgb, sample_text_tokens

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = MultimodalReasoningJEPA(d_model=192, n_heads=6, pred_layers=4, use_sadl=True).to(device)
    print(f"MultimodalReasoningJEPA trainable params: {count_trainable_params(m):,d}")

    ds = CompositionalGridDataset(8, [1, 2, 3], mode="train", seed=42)
    states = torch.stack([ds[i][0] for i in range(8)]).to(device)
    ops = torch.stack([ds[i][1] for i in range(8)]).to(device)
    lengths = torch.tensor([ds[i][2] for i in range(8)], device=device)
    rgb = render_grids_to_rgb(states)
    txt = sample_text_tokens(ops)

    loss, info = m.compute_loss(rgb, txt, states, lengths)
    loss.backward()
    print("Forward/backward OK! Info:", {k: round(v, 4) for k, v in info.items()})
