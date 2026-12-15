"""
adapters/gui_world_v2.py: 256x160 GUI-JEPA-P + SADL + Text-Conditioned Parallel Diffusion Hands.

Upgrades v1 (128x80) to 256x160 (4x sharper pixels for dense shop/ops UIs) while keeping the
exact same 16x10 = 160 patch token count for millisecond Transformer inference.

Adds two lightweight modules (~3.3M total) that turn GUI-JEPA into English-commanded "hands"
callable by Qwen4 35B / nodecode-desktop with ZERO target screenshots at runtime:
  1. SubwordTextEncoder: FastText-style word + char-trigram hash encoder + 2-layer Transformer
     (zero OOVs, zero external tokenizer files, handles paraphrasing via word dropout).
  2. TextToGoalJEPA: Predicts the imagined goal screen latent (z_goal_hat, goal_probs_hat)
     from (z_start, English_prompt) in ~1 ms.
  3. TextDiffusionHands: Wraps DiscreteDiffusionPlanner conditioned on BOTH spatial JEPA
     latents (160 tokens) AND English text tokens (24 tokens) to denoise full multi-step
     click plans in parallel in T=3 steps (~8-15 ms total with JEPA verification).
"""

import re
import torch
import torch.nn as nn
import torch.nn.functional as F

from adapters.gui_world import GUIActionEncoder
from jepa_core.blocks import AsymAdaLNBlock, BiDirBlock
from jepa_core.planners import DiscreteDiffusionPlanner
from jepa_core.world_model import PrototypeJEPAWorldModel

OBS_W_V2, OBS_H_V2 = 256, 160
GRID_W, GRID_H = 16, 10
TOK_STOP = GRID_W * GRID_H  # 160
VOCAB_SIZE_V2 = GRID_W * GRID_H + 1  # 161 (0..159 click grid cells, 160=STOP, 161=MASK)
MAX_TEXT_LEN = 20
TEXT_BUCKETS = 4096


def _fnv1a_32(s: str) -> int:
    h = 2166136261
    for ch in s.encode("utf-8"):
        h ^= ch
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def encode_prompt_to_ids(text: str, max_len: int = MAX_TEXT_LEN, buckets: int = TEXT_BUCKETS) -> list[list[int]]:
    """
    Convert an English prompt into (max_len, 4) subword bucket IDs (0 = PAD).
    Each word gets [whole_word_hash, trigram_0, trigram_1, trigram_2] so similar words
    and minor phrasing changes share embeddings with zero external tokenizer dependencies.
    """
    words = re.findall(r"[a-z0-9]+", text.lower())[:max_len]
    out = []
    for w in words:
        w_id = (_fnv1a_32("w:" + w) % (buckets - 1)) + 1
        padded = f"<{w}>"
        tris = [padded[i : i + 3] for i in range(max(1, len(padded) - 2))]
        t_ids = [(_fnv1a_32("t:" + tris[i % len(tris)]) % (buckets - 1)) + 1 for i in range(3)]
        out.append([w_id] + t_ids)
    while len(out) < max_len:
        out.append([0, 0, 0, 0])
    return out


def batch_encode_prompts(prompts: list[str], device: torch.device) -> torch.Tensor:
    arr = [encode_prompt_to_ids(p) for p in prompts]
    return torch.tensor(arr, dtype=torch.long, device=device)  # (B, MAX_TEXT_LEN, 4)


class GUIPatchEncoderV2(nn.Module):
    """
    Local-anchored 256x160 -> 16x10 (160 tokens) patch encoder for crisp UI perception.
    """

    def __init__(self, d_model: int = 192, n_heads: int = 6, num_prototypes: int = 64):
        super().__init__()
        self.num_patches = GRID_W * GRID_H
        self.d_model = d_model

        self.conv = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1),      # 80x128
            nn.GroupNorm(6, 48),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),     # 40x64
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1),    # 20x32
            nn.GroupNorm(8, 192),
            nn.GELU(),
            nn.Conv2d(192, d_model, kernel_size=3, stride=2, padding=1),  # 10x16
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=1),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        self.block = BiDirBlock(d_model, n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.proto_head = nn.Linear(d_model, num_prototypes)

    def forward(self, img: torch.Tensor):
        feat = self.conv(img)  # (B, D, 10, 16)
        h_local = feat.flatten(2).transpose(1, 2)  # (B, 160, D)
        h_ctx = self.block(h_local + self.pos_emb)
        z = self.norm(h_local + 0.25 * h_ctx)
        logits = self.proto_head(z)
        return h_local, z, logits


def build_gui_world_model_v2(
    d_model: int = 192,
    n_heads: int = 6,
    pred_layers: int = 4,
    num_prototypes: int = 64,
    use_sadl: bool = True,
    sadl_weight: float = 0.15,
) -> PrototypeJEPAWorldModel:
    state_enc = GUIPatchEncoderV2(d_model=d_model, n_heads=n_heads, num_prototypes=num_prototypes)
    cond_enc = GUIActionEncoder(d_model=d_model)
    return PrototypeJEPAWorldModel(
        state_encoder=state_enc,
        cond_encoder=cond_enc,
        num_tokens=GRID_W * GRID_H,
        d_model=d_model,
        n_heads=n_heads,
        pred_layers=pred_layers,
        num_prototypes=num_prototypes,
        use_sadl=use_sadl,
        sadl_weight=sadl_weight,
    )


class SubwordTextEncoder(nn.Module):
    """Lightweight subword-hashed English command encoder with word dropout."""

    def __init__(self, d_model: int = 192, n_heads: int = 6, n_layers: int = 2, word_drop: float = 0.2):
        super().__init__()
        self.word_drop = word_drop
        self.emb = nn.Embedding(TEXT_BUCKETS, d_model, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, MAX_TEXT_LEN, d_model) * 0.02)
        self.blocks = nn.ModuleList([BiDirBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.pool_q = nn.Linear(d_model, 1)

    def forward(self, subword_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        subword_ids: (B, L, 4) int64
        Returns (tokens: (B, L, D), pooled: (B, D))
        """
        pad_mask = subword_ids[:, :, 0] == 0  # (B, L)
        if self.training and self.word_drop > 0.0:
            drop = (torch.rand_like(pad_mask.float()) < self.word_drop) & (~pad_mask)
            # Never drop all words in a prompt
            all_dropped = (drop | pad_mask).all(dim=1, keepdim=True)
            drop = drop & (~all_dropped)
            subword_ids = subword_ids.masked_fill(drop.unsqueeze(-1), 0)

        x = self.emb(subword_ids).mean(dim=2) + self.pos[:, : subword_ids.shape[1]]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        w = self.pool_q(x).squeeze(-1).masked_fill(pad_mask, -1e4)
        alpha = F.softmax(w.float(), dim=-1).to(x.dtype).unsqueeze(-1)
        pooled = (x * alpha).sum(dim=1)
        return x, pooled


class TextConditionedDiffusionHands(nn.Module):
    """
    Full English-Commanded Computer-Use Hands over frozen 256x160 GUI-JEPA:
      1. Encodes English prompt -> (text_tokens, text_vec)
      2. Predicts imagined target screen (z_goal_hat, goal_logits_hat) from (z_start, text_vec)
      3. Runs Parallel Masked Discrete Diffusion over [click_0, click_1] conditioned on BOTH
         spatial JEPA latents (160 tokens) AND English text tokens (20 tokens)
    """

    def __init__(self, d_model: int = 192, n_heads: int = 6, num_prototypes: int = 64, max_horizon: int = 2):
        super().__init__()
        self.d_model = d_model
        self.num_prototypes = num_prototypes
        self.max_horizon = max_horizon

        self.text_enc = SubwordTextEncoder(d_model=d_model, n_heads=n_heads, n_layers=2, word_drop=0.2)

        # Predict imagined goal screen in JEPA latent space from (z_start, text_vec)
        self.goal_pos = nn.Parameter(torch.randn(GRID_W * GRID_H, d_model) * 0.02)
        self.goal_blocks = nn.ModuleList([AsymAdaLNBlock(d_model, n_heads) for _ in range(2)])
        self.goal_norm = nn.LayerNorm(d_model)
        self.goal_proto_head = nn.Linear(d_model, num_prototypes)

        # Project text tokens into diffusion planner context space so diffusion cross-attends to English directly!
        self.text_ctx_proj = nn.Linear(d_model, d_model)
        self.diffusion = DiscreteDiffusionPlanner(
            d_model=d_model,
            num_patches=GRID_W * GRID_H,
            vocab_size=VOCAB_SIZE_V2,
            max_horizon=max_horizon,
            d_plan=d_model,
            n_layers=4,
            n_heads=n_heads,
        )

    def imagine_goal(self, z_start: torch.Tensor, text_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = z_start
        for blk in self.goal_blocks:
            x = blk(x, text_vec, self.goal_pos)
        z_goal_hat = self.goal_norm(x)
        goal_logits_hat = self.goal_proto_head(z_goal_hat)
        return z_goal_hat, goal_logits_hat

    def _build_ctx(self, z_start: torch.Tensor, z_goal_hat: torch.Tensor, text_tokens: torch.Tensor) -> torch.Tensor:
        spatial_ctx = self.diffusion.encode_context(z_start, z_goal_hat)  # (B, 160, D)
        text_ctx = self.text_ctx_proj(text_tokens)                        # (B, 20, D)
        return torch.cat([spatial_ctx, text_ctx], dim=1)                  # (B, 180, D)

    def training_loss(
        self,
        z_start: torch.Tensor,
        subword_ids: torch.Tensor,
        target_tokens: torch.Tensor,
        target_goal_probs: torch.Tensor,
        temp_s: float = 0.1,
    ) -> tuple[torch.Tensor, dict]:
        text_tokens, text_vec = self.text_enc(subword_ids)
        z_goal_hat, goal_logits_hat = self.imagine_goal(z_start, text_vec)

        # 1. Text-to-Goal JEPA prototype cross-entropy
        log_p = F.log_softmax(goal_logits_hat.float() / temp_s, dim=-1)
        loss_goal = -(target_goal_probs.float() * log_p).sum(dim=-1).mean()

        # 2. Masked Discrete Diffusion loss over multi-step click plan
        B, H = target_tokens.shape
        device = target_tokens.device
        mask_frac = torch.empty(B, device=device).uniform_(0.35, 1.0)
        mask = torch.rand(B, H, device=device) < mask_frac.unsqueeze(1)
        none_masked = ~mask.any(dim=1)
        if none_masked.any():
            rpos = torch.randint(0, H, (int(none_masked.sum().item()),), device=device)
            mask[none_masked, rpos] = True

        x_t = target_tokens.clone()
        x_t[mask] = self.diffusion.mask_id

        ctx = self._build_ctx(z_start, z_goal_hat.detach(), text_tokens)
        logits = self.diffusion.forward_logits(x_t, ctx, mask.float().mean(dim=1))
        loss_diff = F.cross_entropy(logits[mask], target_tokens[mask])

        total = loss_diff + 0.5 * loss_goal
        return total, {"diff": loss_diff.item(), "goal": loss_goal.item()}

    @torch.no_grad()
    def sample_plans(
        self,
        z_start: torch.Tensor,
        subword_ids: torch.Tensor,
        num_samples: int = 8,
        num_steps: int = 3,
        temperature: float = 0.8,
        temp_t: float = 0.05,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Given (z_start, English prompt), imagines goal screen AND denoises K parallel plans!
        Returns (plan_tokens: (B, K, H), goal_probs_hat: (B, 160, P)).
        """
        B = z_start.shape[0]
        device = z_start.device
        K = num_samples
        H = self.max_horizon

        text_tokens, text_vec = self.text_enc(subword_ids)
        z_goal_hat, goal_logits_hat = self.imagine_goal(z_start, text_vec)
        goal_probs_hat = F.softmax(goal_logits_hat.float() / temp_t, dim=-1)

        ctx = self._build_ctx(z_start, z_goal_hat, text_tokens)  # (B, 180, D)
        ctx_rep = ctx.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, ctx.shape[1], ctx.shape[2])

        x = torch.full((B * K, H), self.diffusion.mask_id, dtype=torch.long, device=device)
        for step in range(num_steps):
            is_masked = x == self.diffusion.mask_id
            if not is_masked.any():
                break
            logits = self.diffusion.forward_logits(x, ctx_rep, is_masked.float().mean(dim=1))
            probs = F.softmax(logits.float() / max(temperature, 1e-4), dim=-1)
            sampled = torch.multinomial(probs.reshape(-1, VOCAB_SIZE_V2), 1).reshape(B * K, H)
            greedy = logits.argmax(dim=-1)
            sv = sampled.view(B, K, H)
            sv[:, 0] = greedy.view(B, K, H)[:, 0]
            sampled = sv.reshape(B * K, H)

            if step == num_steps - 1:
                x = torch.where(is_masked, sampled, x)
            else:
                conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1).masked_fill(~is_masked, -1.0)
                target_u = max(1, int(round(H * float(step + 1) / float(num_steps))))
                cur_u = (~is_masked).sum(dim=1, keepdim=True)
                need = (target_u - cur_u).clamp(min=0)
                order = conf.argsort(dim=-1, descending=True)
                ranks = torch.empty_like(order)
                ranks.scatter_(1, order, torch.arange(H, device=device).unsqueeze(0).expand(B * K, -1))
                x = torch.where(is_masked & (ranks < need), sampled, x)

        return x.view(B, K, H), goal_probs_hat
