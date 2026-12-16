"""jepa_core/step_jepa.py: Step-Level Joint-Embedding Predictive Architecture (StepJEPA).

Implements StepJEPA (Elshabrawy et al., arXiv:2611.40377) with RoPE (Rotary Position
Embeddings) for true out-of-distribution depth/length generalization:
  1. Step Encoder E(s_t) -> z_t in R^{K x d} via learned attention-pooling queries.
  2. Looped Latent Predictor P with M=2 inner draft-refinement passes + sinusoidal
     step-index conditioning + learned dynamic halting head p_done.
  3. Anti-collapse stabilization via SIGReg (jepa_core/intact.py).
  4. On-Demand Step Decoder D(z_t) -> s_t for human-readable thought inspection.
  5. Direct Answer Readout R(x, z_hat_{1:T}) -> y (0 CoT tokens at inference).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core.intact import SIGReg


def _build_rope_cache(max_len: int, head_dim: int, device: torch.device, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [max_len, half]
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, D], cos/sin: [L, D//2]
    B, H, L, D = x.shape
    half = D // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos[:L].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[:L].unsqueeze(0).unsqueeze(0).to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def _sinusoidal_step_embed(step_idx: int, d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Generalizes smoothly to unseen step indices (e.g., t=7, 8, 9 after training on t=0..4)."""
    half = d_model // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half, 1))
    ang = float(step_idx + 1) * freqs
    emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=0)  # [d_model]
    return emb.to(dtype).view(1, 1, d_model) * 0.15


class CausalTransformerBlock(nn.Module):
    """Pre-RMSNorm + RoPE + SwiGLU causal transformer block."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        hidden = int(d_model * 8 / 3)
        hidden = ((hidden + 31) // 32) * 32
        self.w12 = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(y)

        h2 = self.norm2(x)
        a, b = self.w12(h2).chunk(2, dim=-1)
        x = x + self.w3(F.silu(a) * b)
        return x


class CausalLMBackbone(nn.Module):
    """RoPE-enabled causal Transformer backbone supporting token IDs & continuous latent embeddings."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 6,
        max_seq_len: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([CausalTransformerBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)])
        self.norm_f = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        cos, sin = _build_rope_cache(max_seq_len, self.head_dim, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.tok_emb(input_ids)

    def forward_embeds(
        self,
        embeds: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = embeds
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin, attn_mask=attn_mask)
        return self.norm_f(x)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.forward_embeds(self.embed_tokens(input_ids))
        return self.lm_head(h)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_id: int,
    ) -> tuple[torch.Tensor, int]:
        ids = prompt_ids.clone()
        passes = 0
        finished = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        for _ in range(max_new_tokens):
            logits = self.forward(ids)[:, -1, :]
            passes += 1
            nxt = logits.argmax(dim=-1, keepdim=True)
            nxt = torch.where(finished.unsqueeze(1), torch.full_like(nxt, eos_id), nxt)
            ids = torch.cat([ids, nxt], dim=1)
            finished = finished | (nxt.squeeze(1) == eos_id)
            if finished.all():
                break
        return ids, passes


class StepJEPAAdapter(nn.Module):
    """StepJEPA adapter wrapping a RoPE CausalLMBackbone."""

    def __init__(
        self,
        backbone: CausalLMBackbone,
        num_slots: int = 2,
        refine_passes: int = 2,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        d = backbone.d_model
        self.d_model = d
        self.K = num_slots
        self.M = refine_passes

        # Near-identity initialization keeps latents inside the backbone's native manifold!
        self.W_in = nn.Linear(d, d, bias=False)
        self.W_out = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.W_in.weight)
        nn.init.eye_(self.W_out.weight)
        self.z_norm = nn.LayerNorm(d)

        self.pool_queries = nn.Parameter(torch.randn(num_slots, d) * 0.02)
        self.draft_slots = nn.Parameter(torch.randn(num_slots, d) * 0.02)
        self.e_lat = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.e_draft = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.e_ans = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.e_dec = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        self.halt_head = nn.Linear(d, 1)
        self.sigreg = SIGReg(knots=17, num_proj=256)

    def adapter_param_ratio(self) -> float:
        total = sum(p.numel() for p in self.backbone.parameters())
        extra = sum(p.numel() for p in self.parameters()) - total
        return extra / max(total, 1)

    def encode_step(self, step_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
        N, Ls = step_ids.shape
        tok_e = self.backbone.embed_tokens(step_ids)
        q = self.pool_queries.unsqueeze(0).expand(N, self.K, self.d_model)
        seq = torch.cat([tok_e, q], dim=1)

        valid = step_ids != pad_id
        q_valid = torch.ones(N, self.K, dtype=torch.bool, device=step_ids.device)
        full_valid = torch.cat([valid, q_valid], dim=1)
        L_tot = Ls + self.K
        causal = torch.tril(torch.ones(L_tot, L_tot, dtype=torch.bool, device=step_ids.device))
        eye = torch.eye(L_tot, dtype=torch.bool, device=step_ids.device).unsqueeze(0)
        attn_mask = ((causal.unsqueeze(0) & full_valid.unsqueeze(1)) | eye).unsqueeze(1)

        h = self.backbone.forward_embeds(seq, attn_mask=attn_mask)
        return self.z_norm(self.W_out(h[:, -self.K :, :]))

    def project_latent(self, z: torch.Tensor) -> torch.Tensor:
        return self.W_in(z) + self.e_lat

    def predict_next_step(self, prefix_embeds: torch.Tensor, step_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        B = prefix_embeds.shape[0]
        s_emb = _sinusoidal_step_embed(step_idx, self.d_model, prefix_embeds.device, prefix_embeds.dtype)
        draft = self.draft_slots.unsqueeze(0).expand(B, self.K, self.d_model) + self.e_draft + s_emb
        z_hat = None
        h_slots = None
        for m in range(self.M):
            inp = torch.cat([prefix_embeds, draft], dim=1)
            h = self.backbone.forward_embeds(inp)
            h_slots = h[:, -self.K :, :]
            z_hat = self.z_norm(self.W_out(h_slots))
            if m + 1 < self.M:
                draft = self.W_in(z_hat) + self.e_draft + s_emb
        halt_logit = self.halt_head(h_slots.mean(dim=1)).squeeze(-1)
        return z_hat, halt_logit

    def decode_step_loss(self, z_t: torch.Tensor, step_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
        B, Ls = step_ids.shape
        z_emb = self.W_in(z_t) + self.e_dec
        tok_e = self.backbone.embed_tokens(step_ids[:, :-1])
        seq = torch.cat([z_emb, tok_e], dim=1)
        h = self.backbone.forward_embeds(seq)
        logits = self.backbone.lm_head(h[:, self.K - 1 : self.K - 1 + Ls, :])
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), step_ids.reshape(-1), ignore_index=pad_id)

    @torch.no_grad()
    def decode_step_tokens(self, z_t: torch.Tensor, max_len: int, eos_id: int) -> torch.Tensor:
        B = z_t.shape[0]
        seq = self.W_in(z_t) + self.e_dec
        out_tokens = []
        finished = torch.zeros(B, dtype=torch.bool, device=z_t.device)
        for _ in range(max_len):
            h = self.backbone.forward_embeds(seq)
            nxt = self.backbone.lm_head(h[:, -1, :]).argmax(dim=-1)
            nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
            out_tokens.append(nxt)
            finished = finished | (nxt == eos_id)
            if finished.all():
                break
            seq = torch.cat([seq, self.backbone.embed_tokens(nxt.unsqueeze(1))], dim=1)
        return torch.stack(out_tokens, dim=1)

    def readout_answer_loss(
        self,
        prompt_ids: torch.Tensor,
        z_chain: torch.Tensor,
        ans_ids: torch.Tensor,
        pad_id: int,
    ) -> torch.Tensor:
        B, La = ans_ids.shape
        p_emb = self.backbone.embed_tokens(prompt_ids)
        z_emb = self.project_latent(z_chain)
        marker = self.e_ans.expand(B, 1, self.d_model)
        a_emb = self.backbone.embed_tokens(ans_ids[:, :-1])
        seq = torch.cat([p_emb, z_emb, marker, a_emb], dim=1)
        h = self.backbone.forward_embeds(seq)
        start = p_emb.shape[1] + z_emb.shape[1]
        logits = self.backbone.lm_head(h[:, start : start + La, :])
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), ans_ids.reshape(-1), ignore_index=pad_id)

    @torch.no_grad()
    def infer(
        self,
        prompt_ids: torch.Tensor,
        max_steps: int,
        max_ans_tokens: int,
        eos_id: int,
        halt_thresh: float = 0.5,
    ) -> dict[str, Any]:
        B = prompt_ids.shape[0]
        device = prompt_ids.device
        p_emb = self.backbone.embed_tokens(prompt_ids)

        prefix = p_emb
        z_list: list[torch.Tensor] = []
        halted = torch.zeros(B, dtype=torch.bool, device=device)
        steps_taken = torch.zeros(B, dtype=torch.long, device=device)
        forward_passes = 0

        for step_i in range(max_steps):
            z_hat, halt_logit = self.predict_next_step(prefix, step_idx=step_i)
            forward_passes += self.M
            p_done = torch.sigmoid(halt_logit)
            z_list.append(z_hat)

            newly_halted = (~halted) & ((p_done >= halt_thresh) | (step_i == max_steps - 1))
            steps_taken = torch.where(newly_halted, torch.full_like(steps_taken, step_i + 1), steps_taken)
            halted = halted | newly_halted

            prefix = torch.cat([prefix, self.project_latent(z_hat)], dim=1)
            if halted.all():
                break

        ans_outs = []
        for b in range(B):
            t_b = int(steps_taken[b].item())
            z_chain_b = torch.cat([z_list[s][b : b + 1] for s in range(t_b)], dim=1)
            seq_b = torch.cat([p_emb[b : b + 1], self.project_latent(z_chain_b), self.e_ans], dim=1)
            toks_b = []
            for _ in range(max_ans_tokens):
                h_b = self.backbone.forward_embeds(seq_b)
                if b == 0:
                    forward_passes += 1
                nxt = self.backbone.lm_head(h_b[:, -1, :]).argmax(dim=-1)
                toks_b.append(int(nxt.item()))
                if int(nxt.item()) == eos_id:
                    break
                seq_b = torch.cat([seq_b, self.backbone.embed_tokens(nxt.unsqueeze(1))], dim=1)
            ans_outs.append(toks_b)

        return {
            "ans_tokens": ans_outs,
            "steps_taken": steps_taken,
            "z_list": z_list,
            "forward_passes": forward_passes,
        }
