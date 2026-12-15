"""
jepa_core.blocks: Core Transformer and prototype-manifold building blocks.

Key architectural principles validated in our experiments:
  1. AsymAdaLNBlock: separate Q, K, and V conditioning from operator/action embedding,
     with spatial/token positional embeddings injected ONLY into Q and K so multi-step
     latent rollouts never accumulate positional drift.
  2. PrototypeManifoldSnap: differentiable Modern Hopfield attractor onto K learned
     annotation-free prototypes, acting as a continuous error-corrector across rollouts.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BiDirBlock(nn.Module):
    """Standard pre-norm bidirectional Transformer block."""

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


class AsymAdaLNBlock(nn.Module):
    """
    Operator-conditioned bidirectional block with separate Q, K, V AdaLN modulation.
    Spatial/token positional embeddings `pos` are added ONLY to Q and K (never to V
    or the residual stream `x`), keeping latent state `z` clean across long rollouts.
    """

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
            nn.Linear(d_model, 10 * d_model),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)
        with torch.no_grad():
            self.adaLN[-1].bias[6 * d_model : 7 * d_model].fill_(1.0)
            self.adaLN[-1].bias[9 * d_model : 10 * d_model].fill_(1.0)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        sq, gq, sk, gk, sv, gv, gate_msa, sm, gm, gate_mlp = self.adaLN(cond).chunk(10, dim=-1)

        xp = self.norm1(x + pos.unsqueeze(0)) if pos is not None else self.norm1(x)
        xn = self.norm1(x)

        hq = xp * (1.0 + gq.unsqueeze(1)) + sq.unsqueeze(1)
        hk = xp * (1.0 + gk.unsqueeze(1)) + sk.unsqueeze(1)
        hv = xn * (1.0 + gv.unsqueeze(1)) + sv.unsqueeze(1)

        q = self.q_proj(hq).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hk).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hv).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + gate_msa.unsqueeze(1) * self.proj(attn)

        h2 = self.norm2(x) * (1.0 + gm.unsqueeze(1)) + sm.unsqueeze(1)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return x


class PrototypeManifoldSnap(nn.Module):
    """
    Differentiable Hopfield-style prototype snap:
      z_snapped = LN(h + softmax(proto_logits / temp) @ proto_embed)
    Snaps continuous rolled-out latents onto a sharp learned prototype manifold
    while preserving end-to-end differentiability.
    """

    def __init__(self, d_model: int, num_prototypes: int, temp: float = 0.1):
        super().__init__()
        self.temp = temp
        self.proto_embed = nn.Parameter(torch.randn(num_prototypes, d_model) * (1.0 / math.sqrt(d_model)))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, proto_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(proto_logits / self.temp, dim=-1)
        return self.norm(h + torch.matmul(probs, self.proto_embed))
