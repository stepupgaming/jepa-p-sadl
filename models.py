"""
Parameter-matched architectures for head-to-head comparison:
  1. AutoregressiveTransformer (used for both AR-Direct and AR-CoT) with RoPE.
  2. ReasoningJEPA: Pure latent-space encoder + AdaLN-Zero operator predictor
     with EMA target encoder, VICReg/SADL-style anti-collapse regularization,
     recursive multi-step latent rollouts, and a strictly DETACHED readout head
     (zero pixel reconstruction gradients into encoder or predictor).
"""

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from grid_world import GRID_SIZE, NUM_CELLS, NUM_COLORS, NUM_OPS


# ---------------------------------------------------------------------------
# Rotary Positional Embeddings (RoPE) for fair length generalization in AR
# ---------------------------------------------------------------------------
def build_rope_cache(max_seq_len: int, head_dim: int, device: torch.device, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)  # (T, D/2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D), cos/sin: (T, D/2)
    T = x.shape[2]
    cos = cos[:T].unsqueeze(0).unsqueeze(0)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


# ---------------------------------------------------------------------------
# 1. Autoregressive Transformer (GPT + RoPE) for AR-Direct and AR-CoT
# ---------------------------------------------------------------------------
# Token vocabulary for AR models:
#   0..5      : grid colors
#   6..17     : operator tokens (6 + op_id)
#   18        : <SEP>
#   19        : <GO>
#   20        : <PAD>
AR_OP_OFFSET = NUM_COLORS
AR_SEP_TOKEN = NUM_COLORS + NUM_OPS
AR_GO_TOKEN = AR_SEP_TOKEN + 1
AR_PAD_TOKEN = AR_GO_TOKEN + 1
AR_VOCAB_SIZE = AR_PAD_TOKEN + 1


class CausalRoPEBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(attn)
        x = x + self.mlp(self.norm2(x))
        return x


class AutoregressiveTransformer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int, max_seq_len: int = 1024):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(AR_VOCAB_SIZE, d_model)
        self.blocks = nn.ModuleList([CausalRoPEBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, AR_VOCAB_SIZE, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        self.register_buffer("rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("rope_sin", torch.empty(0), persistent=False)

    def _ensure_rope(self, seq_len: int, device: torch.device):
        if self.rope_cos.numel() == 0 or self.rope_cos.shape[0] < seq_len or self.rope_cos.device != device:
            cos, sin = build_rope_cache(max(seq_len, self.max_seq_len), self.head_dim, device)
            self.rope_cos = cos
            self.rope_sin = sin

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        self._ensure_rope(T, idx.device)
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        return self.lm_head(self.norm_f(x))

    @torch.no_grad()
    def generate_colors(self, prefix: torch.Tensor, n_tokens: int = NUM_CELLS) -> torch.Tensor:
        """Greedy autoregressive generation restricted to grid color tokens 0..NUM_COLORS-1."""
        seq = prefix
        for _ in range(n_tokens):
            logits = self.forward(seq)[:, -1, :NUM_COLORS]
            nxt = logits.argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=1)
        return seq[:, -n_tokens:]


# ---------------------------------------------------------------------------
# 2. Reasoning-JEPA: Pure Latent Encoder + AdaLN-Zero Operator Predictor
# ---------------------------------------------------------------------------
class BiDirBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.proj(attn)
        x = x + self.mlp(self.norm2(x))
        return x


class AdaLNZeroBlock(nn.Module):
    """Operator-conditioned bidirectional Transformer block with Q/K-only 2D position injection."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)
        # Initialize gates to 1.0 so gradients flow immediately into attention & MLP
        with torch.no_grad():
            self.adaLN[-1].bias[2 * d_model : 3 * d_model].fill_(1.0)
            self.adaLN[-1].bias[5 * d_model : 6 * d_model].fill_(1.0)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(cond).chunk(6, dim=-1)
        # Operator-modulated Q/K routing: modulate (x + pos) so every operator can compute
        # its own spatial permutation/routing map, while V uses pure content x (no pos pollution).
        h_content = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        h_spatial = self.norm1(x + pos.unsqueeze(0)) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        q = self.q_proj(h_spatial).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h_spatial).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h_content).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + gate_msa.unsqueeze(1) * self.proj(attn)

        h2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return x


class GridEncoder(nn.Module):
    """
    Local-anchored spatial encoder: encodes each cell's state independently
    so the encoder CANNOT cheat via global invariance collapse (blurring away
    spatial positions into transformation-invariant histograms).
    All cross-cell spatial & symbolic reasoning must happen inside the Latent Predictor.
    """

    def __init__(self, d_model: int, n_heads: int = 4, n_layers: int = 1):
        super().__init__()
        self.color_emb = nn.Embedding(NUM_COLORS, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, grid: torch.Tensor, return_pre_norm: bool = False):
        # grid: (B, 64) -> local latent state per cell (B, 64, D)
        x = self.color_emb(grid)
        x = x + self.mlp(x)
        z = self.out_norm(x)
        if return_pre_norm:
            return z, x
        return z


class LatentOperatorPredictor(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int):
        super().__init__()
        self.op_emb = nn.Embedding(NUM_OPS, d_model)
        self.row_emb = nn.Embedding(GRID_SIZE, d_model)
        self.col_emb = nn.Embedding(GRID_SIZE, d_model)
        rows = torch.arange(GRID_SIZE).repeat_interleave(GRID_SIZE)
        cols = torch.arange(GRID_SIZE).repeat(GRID_SIZE)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("cols", cols, persistent=False)
        self.blocks = nn.ModuleList([AdaLNZeroBlock(d_model, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, z: torch.Tensor, op_id: torch.Tensor) -> torch.Tensor:
        # z: (B, 64, D), op_id: (B,)
        cond = self.op_emb(op_id)
        pos = self.row_emb(self.rows) + self.col_emb(self.cols)
        h = z
        for blk in self.blocks:
            h = blk(h, cond, pos)
        return self.out_norm(h)


def vicreg_anti_collapse_loss(x: torch.Tensor, eps: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Applied directly to encoder pre-norm representations x: (B, N, D).
    Computes variance ACROSS THE BATCH dimension independently at each spatial site n,
    so static positional embeddings have zero variance and cannot satisfy the loss.
    """
    B, N, D = x.shape
    xf = x.float()
    # Center across batch at each spatial site n: (B, N, D)
    xc = xf - xf.mean(dim=0, keepdim=True)
    std = torch.sqrt(xc.var(dim=0, unbiased=False) + eps)  # (N, D)
    var_loss = F.relu(1.0 - std).mean()

    # Covariance across batch+sites after removing per-site spatial mean (removes static pos bias)
    flat = xc.reshape(B * N, D)
    cov = (flat.T @ flat) / max(B * N - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / D
    return var_loss, cov_loss


def uniformity_loss(z: torch.Tensor, max_tokens: int = 256, t: float = 2.0) -> torch.Tensor:
    """
    Wang & Isola hyperspherical uniformity loss on normalized latent tokens.
    Prevents the encoder from collapsing distinct discrete states (e.g. colors 1..5)
    into a single shared vector, using zero labels.
    """
    flat = F.normalize(z.float().reshape(-1, z.shape[-1]), dim=-1)
    if flat.shape[0] > max_tokens:
        idx = torch.randperm(flat.shape[0], device=z.device)[:max_tokens]
        flat = flat[idx]
    sq_dists = torch.pdist(flat, p=2).pow(2)
    return torch.log(torch.exp(-t * sq_dists).mean() + 1e-8)


def latent_infonce_loss(pred: torch.Tensor, target: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    """
    Whole-grid latent InfoNCE: pred, target of shape (B, N, D).
    Prevents semantic/color shortcut collapse by requiring every rolled-out grid latent
    to match its exact EMA target grid over all other grids in the batch.
    """
    B = pred.shape[0]
    p = F.normalize(pred.float().reshape(B, -1), dim=-1)
    t = F.normalize(target.float().reshape(B, -1), dim=-1)
    logits = (p @ t.T) / temp
    labels = torch.arange(B, device=pred.device)
    return F.cross_entropy(logits, labels)


class LatentHopfieldAttractor(nn.Module):
    """
    Continuous, differentiable Modern Hopfield attractor in latent space.
    Snaps noisy multi-step rolled-out latents back onto a sharp learned prototype
    manifold (K annotation-free prototypes) to prevent rollout drift over long chains.
    """

    def __init__(self, d_model: int, num_prototypes: int = 32, temp: float = 0.15):
        super().__init__()
        self.temp = temp
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, d_model) * (1.0 / math.sqrt(d_model)))
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_n = F.normalize(z, dim=-1)
        p_n = F.normalize(self.prototypes, dim=-1)
        attn = F.softmax(torch.matmul(z_n, p_n.T) / self.temp, dim=-1)
        snapped = torch.matmul(attn, self.prototypes)
        return self.out_norm(z + snapped)


class ReasoningJEPA(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        enc_layers: int,
        pred_layers: int,
        ema_momentum: float = 0.992,
    ):
        super().__init__()
        self.d_model = d_model
        self.ema_momentum = ema_momentum
        self.encoder = GridEncoder(d_model, n_heads, enc_layers)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.predictor = LatentOperatorPredictor(d_model, n_heads, pred_layers)
        self.attractor = LatentHopfieldAttractor(d_model, num_prototypes=32, temp=0.15)
        # Strictly detached linear readout probe (receives NO grads into encoder/predictor)
        self.readout = nn.Linear(d_model, NUM_COLORS)

    @torch.no_grad()
    def update_ema(self):
        m = self.ema_momentum
        for p_s, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(m).add_(p_s.data, alpha=1.0 - m)

    def predict_step(self, z: torch.Tensor, op_id: torch.Tensor) -> torch.Tensor:
        return self.attractor(self.predictor(z, op_id))

    def rollout_latent(self, z0: torch.Tensor, ops: torch.Tensor, steps: int) -> list[torch.Tensor]:
        preds = []
        z = z0
        for t in range(steps):
            z = self.predict_step(z, ops[:, t])
            preds.append(z)
        return preds

    def decode_detached(self, z: torch.Tensor) -> torch.Tensor:
        return self.readout(z.detach())

    def compute_loss(
        self,
        states: torch.Tensor,
        ops: torch.Tensor,
        lengths: torch.Tensor,
        var_weight: float = 1.0,
        cov_weight: float = 0.04,
        tf_weight: float = 0.5,
    ):
        """
        Pure latent prediction loss + anti-collapse regularization + strictly detached readout loss.
        states: (B, max_L+1, 64), ops: (B, max_L), lengths: (B,)
        """
        B, max_Lp1, _ = states.shape
        max_L = max_Lp1 - 1

        # Encode initial state with student encoder
        z0, z0_pre = self.encoder(states[:, 0], return_pre_norm=True)

        # Anti-collapse directly on encoder representations:
        # Hyperspherical uniformity pushes distinct cell states into a maximal-margin simplex
        # without imposing an impossible full-rank covariance constraint on discrete colors.
        unif_loss = uniformity_loss(z0)
        var_loss = torch.tensor(0.0, device=states.device)
        cov_loss = torch.tensor(0.0, device=states.device)

        # Compute detached EMA targets for all steps 1..max_L
        with torch.no_grad():
            flat_targets = states[:, 1:].reshape(B * max_L, NUM_CELLS)
            t_all = self.target_encoder(flat_targets).reshape(B, max_L, NUM_CELLS, self.d_model)

        # 1. Recursive multi-step latent rollout (kills rollout drift!)
        z_cur = z0
        rollout_losses = []
        readout_losses = []

        # Train detached readout on clean z0 as well
        logits_0 = self.readout(z0.detach())
        readout_losses.append(F.cross_entropy(logits_0.reshape(-1, NUM_COLORS), states[:, 0].reshape(-1)))

        for step in range(max_L):
            valid = lengths > step  # (B,)
            if not valid.any():
                break
            # Clamp invalid op_ids to 0 for safe embedding lookup (masked out immediately)
            op_t = ops[:, step].clamp(min=0)
            z_cur = self.predict_step(z_cur, op_t)

            t_k = t_all[:, step]  # (B, 64, D)
            l1 = (z_cur - t_k).abs().mean(dim=(1, 2))
            cos = (1.0 - F.cosine_similarity(z_cur, t_k, dim=-1)).mean(dim=1)
            nce = latent_infonce_loss(z_cur[valid], t_k[valid]) if valid.sum() > 1 else 0.0
            step_loss = (l1 + cos)[valid].mean() + 0.1 * nce
            rollout_losses.append(step_loss)

            # Detached readout supervision on rolled-out latent states
            logits_k = self.readout(z_cur[valid].detach())
            readout_losses.append(
                F.cross_entropy(logits_k.reshape(-1, NUM_COLORS), states[valid, step + 1].reshape(-1))
            )

        rollout_loss = sum(rollout_losses) / len(rollout_losses)

        # 2. Teacher-forced 1-step transitions on intermediate states (k >= 1)
        tf_losses = []
        for step in range(1, max_L):
            valid = lengths > step
            if not valid.any():
                break
            z_prev = self.encoder(states[valid, step])
            z_next_hat = self.predict_step(z_prev, ops[valid, step])
            t_k = t_all[valid, step]
            l1 = (z_next_hat - t_k).abs().mean()
            cos = (1.0 - F.cosine_similarity(z_next_hat, t_k, dim=-1)).mean()
            tf_losses.append(l1 + cos)

        tf_loss = sum(tf_losses) / len(tf_losses) if tf_losses else torch.tensor(0.0, device=states.device)
        readout_loss = sum(readout_losses) / len(readout_losses)

        jepa_loss = rollout_loss + tf_weight * tf_loss + 0.5 * unif_loss
        total_loss = jepa_loss + readout_loss

        with torch.no_grad():
            # True per-site batch std (0 if encoder ignores grid and relies on pos emb!)
            z_std = z0_pre.float().std(dim=0).mean().item()

        return total_loss, {
            "rollout": rollout_loss.item(),
            "tf": tf_loss.item(),
            "var": var_loss.item(),
            "cov": cov_loss.item(),
            "readout": readout_loss.item(),
            "z_std": z_std,
        }


# ---------------------------------------------------------------------------
# Scale configurations (matched trainable parameter counts!)
# ---------------------------------------------------------------------------
SCALES = {
    "tiny": {
        "ar": dict(d_model=128, n_heads=4, n_layers=5),
        "jepa": dict(d_model=128, n_heads=4, enc_layers=1, pred_layers=3),
    },
    "small": {
        "ar": dict(d_model=192, n_heads=6, n_layers=7),
        "jepa": dict(d_model=192, n_heads=6, enc_layers=1, pred_layers=4),
    },
    "medium": {
        "ar": dict(d_model=256, n_heads=8, n_layers=9),
        "jepa": dict(d_model=256, n_heads=8, enc_layers=1, pred_layers=5),
    },
}


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for name, cfg in SCALES.items():
        ar = AutoregressiveTransformer(**cfg["ar"])
        jepa = ReasoningJEPA(**cfg["jepa"])
        print(
            f"[{name:6s}] AR trainable: {count_trainable_params(ar):>9,d} | "
            f"JEPA trainable: {count_trainable_params(jepa):>9,d}"
        )
