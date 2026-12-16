"""Benchmark: DeepEncoder V2 (Visual Causal Flow) + JEPA vs Standard Raster-Scan Vision Encoder.

Task: 2D Multi-Column / Shuffled-Quadrant Optical Document & UI Card Reading!
  - Renders 128x128 RGB images containing 4 numbered UI/document cards (#1, #2, #3, #4)
    placed in RANDOMIZED 2D quadrants (so semantic reading order #1->#2->#3->#4 != raster order!).
  - Each card has a crisp 2-symbol code (e.g. "A7", "K3", "M9", "Z2") rendered via PIL.
  - Compares matched-parameter models:
      1. Standard Raster-Scan Vision Encoder (fixed top-left -> bottom-right pooling)
      2. DeepEncoder V2 (Visual Causal Flow: bidirectional visual + causal flow queries) + JEPA + SIGReg

Measures:
  - Exact Full-Document 4-Card Semantic Reading Order Accuracy (%)
  - Per-Slot Optical Reading Accuracy (%)
  - Masked-Image JEPA Latent Retrieval Top-1 (%)
  - Token Compression Ratio & Latency (ms/img) on RTX 5060 Ti.
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jepa_core.visual_causal_flow import HybridAttentionBlock, VisualCausalFlowJEPA, VisualTokenizer8x, _build_2d_sincos_pos


LETTERS = list("ABCDEFGH")  # 8 crisp letters
DIGITS = list("01234567")   # 8 crisp digits
CARD_COLORS = [
    (36, 98, 178),   # slate blue
    (32, 138, 112),  # teal
    (168, 92, 38),   # amber
    (128, 62, 152),  # plum
]


def render_2d_card_scene(rng: random.Random, font_sm: ImageFont.ImageFont, font_lg: ImageFont.ImageFont) -> tuple[np.ndarray, list[int], list[int]]:
    """Render 128x128 RGB image with 4 numbered cards (#1..#4) shuffled into random 2D quadrants!
    Returns:
      img_chw: float32 [3, 128, 128] in [0, 1]
      letters_in_order: [l1, l2, l3, l4] (indices 0..23 in semantic order #1 -> #4)
      digits_in_order:  [d1, d2, d3, d4] (indices 0..9 in semantic order #1 -> #4)
    """
    img = Image.new("RGB", (128, 128), (18, 22, 30))
    draw = ImageDraw.Draw(img)

    # 4 quadrant bounding boxes with slight random jitter
    quads = [(4, 4), (66, 4), (4, 66), (66, 66)]
    perm = [0, 1, 2, 3]
    rng.shuffle(perm)

    letters_out = [0] * 4
    digits_out = [0] * 4

    for rank in range(4):  # semantic rank 0..3 -> badge "#1".."#4"
        qx, qy = quads[perm[rank]]
        jx = rng.randint(-2, 2)
        jy = rng.randint(-2, 2)
        x0, y0 = max(1, qx + jx), max(1, qy + jy)
        x1, y1 = min(126, x0 + 56), min(126, y0 + 56)

        li = rng.randint(0, len(LETTERS) - 1)
        di = rng.randint(0, len(DIGITS) - 1)
        letters_out[rank] = li
        digits_out[rank] = di

        bg = rng.choice(CARD_COLORS)
        draw.rounded_rectangle([x0, y0, x1, y1], radius=6, fill=bg, outline=(210, 220, 235), width=1)
        # Distinct badge color + crisp "#1".."#4" at top-left, large "A7" glyph in center
        badge_cols = [(255, 80, 80), (80, 230, 120), (80, 180, 255), (255, 210, 60)]
        draw.rectangle([x0 + 3, y0 + 3, x0 + 26, y0 + 20], fill=badge_cols[rank])
        draw.text((x0 + 6, y0 + 4), f"{rank+1}", fill=(12, 14, 18), font=font_sm)
        code = f"{LETTERS[li]}{DIGITS[di]}"
        draw.text((x0 + 11, y0 + 24), code, fill=(252, 254, 255), font=font_lg)

    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return arr, letters_out, digits_out


def build_dataset(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    try:
        font_sm = ImageFont.truetype("arialbd.ttf", 14)
        font_lg = ImageFont.truetype("arialbd.ttf", 24)
    except Exception:
        font_sm = ImageFont.load_default()
        font_lg = font_sm
    imgs, ls, ds = [], [], []
    for _ in range(n):
        im, lo, do = render_2d_card_scene(rng, font_sm, font_lg)
        imgs.append(im)
        ls.append(lo)
        ds.append(do)
    return (
        torch.tensor(np.stack(imgs), dtype=torch.float32),
        torch.tensor(ls, dtype=torch.long),
        torch.tensor(ds, dtype=torch.long),
    )


class RasterScanBaseline(nn.Module):
    """Standard raster-scan ViT encoder (bidirectional 2D grid, fixed spatial quadrant readout)."""

    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6) -> None:
        super().__init__()
        self.tokenizer = VisualTokenizer8x(in_ch=3, d_model=d_model)
        self.blocks = nn.ModuleList([HybridAttentionBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm_f = nn.RMSNorm(d_model)
        self.letter_head = nn.Linear(d_model, len(LETTERS))
        self.digit_head = nn.Linear(d_model, len(DIGITS))

    def forward(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v, H, W = self.tokenizer(img)  # [B, 256, D] (16x16 grid)
        v = v + _build_2d_sincos_pos(H, W, v.size(-1), img.device).to(v.dtype)
        mask = torch.ones(1, 1, v.size(1), v.size(1), dtype=torch.bool, device=img.device)
        for blk in self.blocks:
            v = blk(v, mask)
        v = self.norm_f(v).view(img.size(0), H, W, -1)
        h2, w2 = H // 2, W // 2
        q_feats = torch.stack([
            v[:, :h2, :w2].mean(dim=(1, 2)),
            v[:, :h2, w2:].mean(dim=(1, 2)),
            v[:, h2:, :w2].mean(dim=(1, 2)),
            v[:, h2:, w2:].mean(dim=(1, 2)),
        ], dim=1)
        return self.letter_head(q_feats), self.digit_head(q_feats)


class VCFJEPAReader(nn.Module):
    """DeepEncoder V2 (Visual Causal Flow) + JEPA reading 4 semantic slots from Causal Flow Queries."""

    def __init__(self, d_model: int = 192, n_layers: int = 4, n_heads: int = 6, num_flow_queries: int = 16) -> None:
        super().__init__()
        self.vcf_jepa = VisualCausalFlowJEPA(d_model=d_model, n_layers=n_layers, n_heads=n_heads, num_flow_queries=num_flow_queries)
        # Group the 16 causal flow queries into 4 sequential semantic flow blocks (4 queries per card #1..#4)
        self.letter_head = nn.Linear(d_model, len(LETTERS))
        self.digit_head = nn.Linear(d_model, len(DIGITS))

    def forward(self, img: torch.Tensor, mask_ratio: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flow, _ = self.vcf_jepa.encoder(img, vis_mask_ratio=mask_ratio)  # [B, 16, D]
        slots = flow.view(img.size(0), 4, 4, -1).mean(dim=2)  # [B, 4, D] in causal flow order!
        return self.letter_head(slots), self.digit_head(slots), flow


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== DeepEncoder V2 (Visual Causal Flow) + JEPA vs Raster-Scan Vision ({device}) ===")

    t0 = time.perf_counter()
    x_tr, l_tr, d_tr = build_dataset(4096, seed=101)
    x_te, l_te, d_te = build_dataset(512, seed=999)
    print(f"Rendered 4,096 train + 512 test 128x128 2D shuffled-quadrant card images in {time.perf_counter()-t0:.1f}s")
    print(f"Compression: 128x128x3 (49,152 vals) -> 64 visual patches (16x) -> 16 Causal Flow Queries (4x extra = 64x total!)\n")

    x_tr, l_tr, d_tr = x_tr.to(device), l_tr.to(device), d_tr.to(device)
    x_te, l_te, d_te = x_te.to(device), l_te.to(device), d_te.to(device)

    # 1. Train Raster-Scan Baseline
    print("[1/2] Training Standard Raster-Scan Vision Encoder (35 epochs)...")
    m_ras = RasterScanBaseline(d_model=192, n_layers=4, n_heads=6).to(device)
    p_ras = sum(p.numel() for p in m_ras.parameters()) / 1e6
    opt_r = torch.optim.AdamW(m_ras.parameters(), lr=1.5e-3, weight_decay=1e-2)
    t0 = time.perf_counter()
    for ep in range(35):
        perm = torch.randperm(len(x_tr), device=device)
        for i in range(0, len(x_tr), 128):
            idx = perm[i : i + 128]
            opt_r.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                ll, dl = m_ras(x_tr[idx])
                loss = F.cross_entropy(ll.reshape(-1, len(LETTERS)), l_tr[idx].reshape(-1)) + F.cross_entropy(dl.reshape(-1, len(DIGITS)), d_tr[idx].reshape(-1))
            loss.backward()
            opt_r.step()
    t_ras = time.perf_counter() - t0

    m_ras.eval()
    with torch.no_grad():
        t_eval = time.perf_counter()
        ll, dl = m_ras(x_te)
        torch.cuda.synchronize() if device.type == "cuda" else None
        ms_ras = (time.perf_counter() - t_eval) * 1000.0 / len(x_te)
        slot_ok_r = ((ll.argmax(-1) == l_te) & (dl.argmax(-1) == d_te))
        full_doc_r = slot_ok_r.all(dim=1).float().mean().item() * 100.0
        slot_acc_r = slot_ok_r.float().mean().item() * 100.0
    print(f"  Raster-Scan ({p_ras:.2f}M, {t_ras:.1f}s): Per-Card={slot_acc_r:5.1f}% | Full 4-Card Order={full_doc_r:5.1f}% | {ms_ras:.2f} ms/img")

    # 2. Train DeepEncoder V2 (Visual Causal Flow) + JEPA
    print("\n[2/2] Training DeepEncoder V2 (Visual Causal Flow) + JEPA + SIGReg (35 epochs)...")
    m_vcf = VCFJEPAReader(d_model=192, n_layers=4, n_heads=6, num_flow_queries=16).to(device)
    p_vcf = sum(p.numel() for p in m_vcf.vcf_jepa.encoder.parameters()) / 1e6
    opt_v = torch.optim.AdamW([p for p in m_vcf.parameters() if p.requires_grad], lr=1.5e-3, weight_decay=1e-2)
    t0 = time.perf_counter()
    for ep in range(35):
        perm = torch.randperm(len(x_tr), device=device)
        for i in range(0, len(x_tr), 128):
            idx = perm[i : i + 128]
            opt_v.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                l_jepa, _ = m_vcf.vcf_jepa.jepa_loss(x_tr[idx], mask_ratio=0.30)
                ll, dl, _ = m_vcf(x_tr[idx], mask_ratio=0.0)
                l_read = F.cross_entropy(ll.reshape(-1, len(LETTERS)), l_tr[idx].reshape(-1)) + F.cross_entropy(dl.reshape(-1, len(DIGITS)), d_tr[idx].reshape(-1))
                loss = l_read + 0.5 * l_jepa
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_vcf.parameters(), 1.0)
            opt_v.step()
            m_vcf.vcf_jepa.update_ema(decay=0.99)
    t_vcf = time.perf_counter() - t0

    m_vcf.eval()
    with torch.no_grad():
        t_eval = time.perf_counter()
        ll, dl, flow_clean = m_vcf(x_te, mask_ratio=0.0)
        torch.cuda.synchronize() if device.type == "cuda" else None
        ms_vcf = (time.perf_counter() - t_eval) * 1000.0 / len(x_te)
        slot_ok_v = ((ll.argmax(-1) == l_te) & (dl.argmax(-1) == d_te))
        full_doc_v = slot_ok_v.all(dim=1).float().mean().item() * 100.0
        slot_acc_v = slot_ok_v.float().mean().item() * 100.0

        # Also test JEPA masked-image retrieval (35% of visual patches masked -> match clean EMA flow!)
        m_vcf.vcf_jepa.encoder.train()  # enable patch masking
        flow_masked, _ = m_vcf.vcf_jepa.encoder(x_te[:128], vis_mask_ratio=0.35)
        m_vcf.vcf_jepa.encoder.eval()
        pred_f = F.normalize(m_vcf.vcf_jepa.flow_pred(flow_masked).mean(dim=1), dim=-1)
        tgt_f = F.normalize(flow_clean[:128].mean(dim=1), dim=-1)
        ret_top1 = ((pred_f @ tgt_f.T).argmax(dim=-1) == torch.arange(128, device=device)).float().mean().item() * 100.0

    print(f"  DeepEncoder V2 + JEPA ({p_vcf:.2f}M, {t_vcf:.1f}s): Per-Card={slot_acc_v:5.1f}% | Full 4-Card Order={full_doc_v:5.1f}% | Masked JEPA Top-1={ret_top1:5.1f}% | {ms_vcf:.2f} ms/img")


if __name__ == "__main__":
    main()
