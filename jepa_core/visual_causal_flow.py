"""jepa_core/visual_causal_flow.py: DeepEncoder V2 (Visual Causal Flow) + JEPA.

Implements DeepSeek-OCR-2's Visual Causal Flow hybrid-attention mechanism paired with
JEPA latent prediction & SIGReg anti-collapse:
  1. Visual Tokenizer (16x spatial compression conv stem) -> raw 2D visual tokens V.
  2. Hybrid-Attention Transformer Backbone:
       - Visual tokens V attend BIDIRECTIONALLY to all visual tokens V (global 2D view).
       - Learnable Causal Flow Queries Q_1..Q_M attend CAUSALLY to all V and prior Q_{<=i},
         dynamically reordering 2D layouts into a 1D semantic reading/reasoning flow!
  3. Visual Causal Flow JEPA:
       - EMA target encoder produces clean semantic flow targets Q_target.
       - Context encoder + Causal Predictor predicts future flow tokens Q_{k+1..M} from
         masked images / prefix flow tokens in latent space, stabilized with SIGReg.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core.intact import SIGReg


def _build_2d_sincos_pos(h: int, w: int, d_model: int, device: torch.device) -> torch.Tensor:
    """2D sinusoidal positional embeddings [1, h*w, d_model]."""
    assert d_model % 4 == 0
    quarter = d_model // 4
    omega = 1.0 / (10000.0 ** (torch.arange(quarter, device=device, dtype=torch.float32) / quarter))
    ys = torch.arange(h, device=device, dtype=torch.float32)
    xs = torch.arange(w, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    fy = torch.outer(gy.reshape(-1), omega)
    fx = torch.outer(gx.reshape(-1), omega)
    pe = torch.cat([torch.sin(fy), torch.cos(fy), torch.sin(fx), torch.cos(fx)], dim=-1)
    return pe.unsqueeze(0)


class HybridAttentionBlock(nn.Module):
    """Pre-RMSNorm + SwiGLU block accepting DeepEncoder V2's custom bidirectional+causal mask."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        hidden = ((int(d_model * 8 / 3) + 31) // 32) * 32
        self.w12 = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, L, D))
        a, b = self.w12(self.norm2(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(a) * b)


class VisualTokenizer8x(nn.Module):
    """8x spatial compression ResNet-style stem preserving crisp glyph details."""

    def __init__(self, in_ch: int = 3, d_model: int = 192) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 144, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(144),
            nn.GELU(),
            nn.Conv2d(144, d_model, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, img: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        feat = self.net(img)  # [B, D, H/8, W/8]
        B, D, H, W = feat.shape
        toks = self.norm(feat.flatten(2).transpose(1, 2))
        return toks, H, W


class DeepEncoderV2(nn.Module):
    """DeepSeek-OCR-2 Visual Causal Flow Encoder.
    Visual tokens attend bidirectionally; Causal Flow Queries attend causally to
    all visual tokens + preceding queries, dynamically reordering 2D -> 1D semantic flow.
    """

    def __init__(
        self,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 6,
        num_flow_queries: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_queries = num_flow_queries
        self.tokenizer = VisualTokenizer8x(in_ch=3, d_model=d_model)
        self.flow_queries = nn.Parameter(torch.randn(1, num_flow_queries, d_model) * 0.02)
        self.blocks = nn.ModuleList([HybridAttentionBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm_f = nn.RMSNorm(d_model)

    @staticmethod
    def build_hybrid_mask(n_vis: int, n_q: int, device: torch.device) -> torch.Tensor:
        """DeepEncoder V2 hybrid mask [1, 1, N_v + M, N_v + M]:
        - Top-left [V, V]:     all True  (bidirectional visual perception)
        - Top-right [V, Q]:    all False (visual tokens do not leak future queries)
        - Bottom-left [Q, V]:  all True  (every causal query sees the full 2D image)
        - Bottom-right [Q, Q]: lower-triangular True (strict 1D causal flow among queries!)
        """
        L = n_vis + n_q
        mask = torch.zeros(L, L, dtype=torch.bool, device=device)
        mask[:n_vis, :n_vis] = True
        mask[n_vis:, :n_vis] = True
        mask[n_vis:, n_vis:] = torch.tril(torch.ones(n_q, n_q, dtype=torch.bool, device=device))
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(self, img: torch.Tensor, vis_mask_ratio: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
        v_toks, H, W = self.tokenizer(img)  # [B, N_v, D]
        B, N_v, D = v_toks.shape
        pos = _build_2d_sincos_pos(H, W, D, img.device).to(v_toks.dtype)
        v_toks = v_toks + pos

        if vis_mask_ratio > 0.0 and self.training:
            keep = (torch.rand(B, N_v, 1, device=img.device) >= vis_mask_ratio).to(v_toks.dtype)
            v_toks = v_toks * keep

        q_toks = self.flow_queries.expand(B, self.num_queries, D)
        x = torch.cat([v_toks, q_toks], dim=1)
        mask = self.build_hybrid_mask(N_v, self.num_queries, img.device)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.norm_f(x)
        return x[:, N_v:, :], x[:, :N_v, :]  # (flow_tokens [B, M, D], vis_tokens [B, N_v, D])


class VisualCausalFlowJEPA(nn.Module):
    """DeepEncoder V2 + EMA Target Encoder + Causal Flow JEPA Predictor + SIGReg."""

    def __init__(
        self,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 6,
        num_flow_queries: int = 16,
    ) -> None:
        super().__init__()
        self.encoder = DeepEncoderV2(d_model=d_model, n_layers=n_layers, n_heads=n_heads, num_flow_queries=num_flow_queries)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        # Lightweight causal flow predictor: predicts next flow query Q_{i+1} from Q_{<=i}
        self.flow_pred = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.sigreg = SIGReg(knots=17, num_proj=256)

    @torch.no_grad()
    def update_ema(self, decay: float = 0.99) -> None:
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)

    def jepa_loss(self, img: torch.Tensor, mask_ratio: float = 0.35) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict full-image EMA causal flow tokens from masked-view causal flow + SIGReg."""
        flow_ctx, _ = self.encoder(img, vis_mask_ratio=mask_ratio)  # [B, M, D]
        with torch.no_grad():
            flow_tgt, _ = self.target_encoder(img, vis_mask_ratio=0.0)

        # Next-query causal flow prediction + masked-to-clean alignment
        pred_flow = self.flow_pred(flow_ctx)
        l_align = F.smooth_l1_loss(pred_flow, flow_tgt.detach(), beta=0.2)
        l_next = F.smooth_l1_loss(pred_flow[:, :-1], flow_tgt[:, 1:].detach(), beta=0.2)
        l_sig = self.sigreg(flow_ctx.reshape(-1, flow_ctx.size(-1))) / float(flow_ctx.shape[0] * flow_ctx.shape[1])
        return l_align + 0.5 * l_next + 0.25 * l_sig, flow_ctx
