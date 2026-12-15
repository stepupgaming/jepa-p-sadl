"""
Parameter-matched Multimodal Autoregressive VLM (LLaVA / Chameleon-style CoT GPT + RoPE).

Takes raw noisy 64x64x3 RGB image (encoded via the exact same CNN patch stem into 64
visual embeddings) + natural-language instruction tokens, and autoregressively generates
intermediate and final semantic grid states (CoT).

Trained end-to-end with direct cross-entropy supervision on every grid_1..grid_L token
(giving the VLM direct supervised gradients into its visual & language backbone, whereas
MultimodalReasoningJEPA receives ZERO pixel/label gradients into its encoders or predictor!).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from grid_world import NUM_CELLS, NUM_COLORS
from multimodal_world import MAX_TEXT_LEN, VOCAB
from models import CausalRoPEBlock, build_rope_cache, count_trainable_params

# Token vocabulary for MultimodalVLM:
#   0..5              : grid color tokens
#   6..6+VOCAB.size-1 : natural-language word tokens (6 + word_id; pad=6)
#   GO_TOK            : start-of-grid marker
#   PAD_TOK           : sequence padding
VLM_TEXT_OFFSET = NUM_COLORS
VLM_GO_TOKEN = NUM_COLORS + VOCAB.size
VLM_PAD_TOKEN = VLM_GO_TOKEN + 1
VLM_VOCAB_SIZE = VLM_PAD_TOKEN + 1


class MultimodalVLM(nn.Module):
    def __init__(self, d_model: int = 192, n_heads: int = 6, n_layers: int = 9, max_seq_len: int = 1024):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_seq_len = max_seq_len

        # Same local CNN patch stem as MultimodalReasoningJEPA (64x64x3 -> 64 visual tokens)
        self.vis_stem = nn.Sequential(
            nn.Conv2d(3, d_model // 2, kernel_size=4, stride=4),
            nn.GELU(),
            nn.Conv2d(d_model // 2, d_model, kernel_size=2, stride=2),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=1),
        )
        self.vis_norm = nn.LayerNorm(d_model)

        self.tok_emb = nn.Embedding(VLM_VOCAB_SIZE, d_model)
        self.blocks = nn.ModuleList([CausalRoPEBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, VLM_VOCAB_SIZE, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.register_buffer("rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("rope_sin", torch.empty(0), persistent=False)

    def _ensure_rope(self, seq_len: int, device: torch.device):
        if self.rope_cos.numel() == 0 or self.rope_cos.shape[0] < seq_len or self.rope_cos.device != device:
            cos, sin = build_rope_cache(max(seq_len, self.max_seq_len), self.head_dim, device)
            self.rope_cos = cos
            self.rope_sin = sin

    def encode_visual_prefix(self, rgb0: torch.Tensor) -> torch.Tensor:
        # rgb0: (B, 3, 64, 64) -> (B, 64, D)
        return self.vis_norm(self.vis_stem(rgb0).flatten(2).transpose(1, 2))

    def forward_embeds(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        self._ensure_rope(T, x.device)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        return self.lm_head(self.norm_f(x))

    def compute_cot_loss(
        self,
        rgb0: torch.Tensor,
        text_seq: torch.Tensor,
        gt_states: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Sequence: [vis_patches(rgb0) (64), text_1 (6), <GO>, grid_1 (64), ..., text_L (6), <GO>, grid_L (64)]
        Fully vectorized, supervises all grid_1..grid_L tokens.
        """
        B, max_L, _ = text_seq.shape
        device = rgb0.device

        vis_emb = self.encode_visual_prefix(rgb0)  # (B, 64, D)
        emb_chunks = [vis_emb]
        tgt_chunks = [torch.full((B, NUM_CELLS), -100, dtype=torch.long, device=device)]

        go_tok = torch.full((B, 1), VLM_GO_TOKEN, dtype=torch.long, device=device)
        pad_txt = torch.full((B, MAX_TEXT_LEN), VLM_PAD_TOKEN, dtype=torch.long, device=device)
        pad_go = torch.full((B, 1), VLM_PAD_TOKEN, dtype=torch.long, device=device)
        pad_grid = torch.full((B, NUM_CELLS), VLM_PAD_TOKEN, dtype=torch.long, device=device)
        ign_txt = torch.full((B, MAX_TEXT_LEN), -100, dtype=torch.long, device=device)
        ign_go = torch.full((B, 1), -100, dtype=torch.long, device=device)

        for t in range(max_L):
            valid = (lengths > t).unsqueeze(1)  # (B, 1)
            txt_ids = torch.where(valid, text_seq[:, t] + VLM_TEXT_OFFSET, pad_txt)
            go_ids = torch.where(valid, go_tok, pad_go)
            grid_ids = torch.where(valid, gt_states[:, t + 1], pad_grid)
            grid_tgt = torch.where(valid, gt_states[:, t + 1], -100)

            step_toks = torch.cat([txt_ids, go_ids, grid_ids], dim=1)
            emb_chunks.append(self.tok_emb(step_toks))
            tgt_chunks.extend([ign_txt, ign_go, grid_tgt])

        full_emb = torch.cat(emb_chunks, dim=1)     # (B, T, D)
        full_tgt = torch.cat(tgt_chunks, dim=1)     # (B, T)

        logits = self.forward_embeds(full_emb[:, :-1])
        return F.cross_entropy(logits.reshape(-1, VLM_VOCAB_SIZE), full_tgt[:, 1:].reshape(-1), ignore_index=-100)

    @torch.no_grad()
    def generate_cot(self, rgb0: torch.Tensor, text_seq: torch.Tensor, steps: int) -> torch.Tensor:
        """Autoregressively generate grid_1, ..., grid_steps given noisy RGB image and text instructions."""
        B = rgb0.shape[0]
        device = rgb0.device
        emb = self.encode_visual_prefix(rgb0)  # (B, 64, D)
        go_emb = self.tok_emb(torch.full((B, 1), VLM_GO_TOKEN, dtype=torch.long, device=device))

        last_pred = None
        for t in range(steps):
            txt_emb = self.tok_emb(text_seq[:, t] + VLM_TEXT_OFFSET)
            emb = torch.cat([emb, txt_emb, go_emb], dim=1)
            preds = []
            for _ in range(NUM_CELLS):
                logits = self.forward_embeds(emb)[:, -1, :NUM_COLORS]
                nxt = logits.argmax(dim=-1, keepdim=True)
                preds.append(nxt)
                emb = torch.cat([emb, self.tok_emb(nxt)], dim=1)
            last_pred = torch.cat(preds, dim=1)
        return last_pred


if __name__ == "__main__":
    m = MultimodalVLM(d_model=192, n_heads=6, n_layers=9)
    print(f"MultimodalVLM trainable params: {count_trainable_params(m):,d}")
