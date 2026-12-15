"""
Multimodal Continuous-Vision + Natural-Language Compositional World.

Each logical 8x8 state is rendered on-GPU to a 64x64x3 continuous RGB image
with per-frame randomized nuisance factors:
  - Smooth 2D lighting gradients
  - Per-channel color/exposure jitter
  - Per-pixel Gaussian sensor noise + background texture
  - Shape-interior shading

Each transformation step is expressed as a natural-language instruction
(not a discrete op ID), with multiple phrasings per operator and strictly
held-out test phrasings (OOD-Lang) composed of known vocabulary words,
alongside held-out operator pairs (OOD-Comp) and unseen chain lengths (Len4/6/8).
"""

import numpy as np
import torch
import torch.nn.functional as F

from grid_world import CompositionalGridDataset, GRID_SIZE, NUM_CELLS, NUM_COLORS, NUM_OPS

IMG_SIZE = 64
PATCH_SIZE = 8  # 64 / 8 = 8x8 spatial patches

# Natural-language templates per operator:
# First 3 templates are seen during training; the 4th template is HELD OUT (OOD-Lang)
# and composed strictly from words present in the training vocabulary!
OP_TRAIN_PHRASES = {
    0: ["rotate scene clockwise", "turn grid right ninety", "spin clockwise quarter"],
    1: ["rotate scene counter clockwise", "turn grid left ninety", "spin counter clockwise quarter"],
    2: ["flip grid left to right", "mirror scene horizontally", "reverse columns horizontally"],
    3: ["flip grid top to bottom", "mirror scene vertically", "reverse rows vertically"],
    4: ["pull objects down", "drop everything downward", "gravity towards bottom"],
    5: ["pull objects up", "lift everything upward", "gravity towards top"],
    6: ["pull objects left", "slide everything leftward", "gravity towards left"],
    7: ["pull objects right", "slide everything rightward", "gravity towards right"],
    8: ["shift columns right", "wrap grid rightward", "roll scene right"],
    9: ["shift rows down", "wrap grid downward", "roll scene down"],
    10: ["cycle object colors", "advance all hues", "rotate color palette"],
    11: ["swap top two colors", "exchange two frequent hues", "switch dominant colors"],
}

OP_HELDOUT_PHRASES = {
    0: "spin grid right ninety",
    1: "spin grid left ninety",
    2: "flip scene horizontally",
    3: "flip scene vertically",
    4: "drop objects towards bottom",
    5: "lift objects towards top",
    6: "slide objects towards left",
    7: "slide objects towards right",
    8: "roll grid rightward",
    9: "roll grid downward",
    10: "cycle all object hues",
    11: "swap two dominant colors",
}

MAX_TEXT_LEN = 6


class SimpleVocab:
    def __init__(self):
        words = set()
        for phrases in OP_TRAIN_PHRASES.values():
            for p in phrases:
                words.update(p.split())
        # Verify every OOD phrase uses ONLY training vocabulary words!
        for op_id, p in OP_HELDOUT_PHRASES.items():
            for w in p.split():
                assert w in words, f"OOD word '{w}' in op {op_id} not in train vocab!"
        self.pad_id = 0
        self.itos = ["<PAD>"] + sorted(words)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.size = len(self.itos)

    def encode(self, phrase: str, max_len: int = MAX_TEXT_LEN) -> list[int]:
        ids = [self.stoi[w] for w in phrase.split()][:max_len]
        ids += [self.pad_id] * (max_len - len(ids))
        return ids


VOCAB = SimpleVocab()

# Pre-encoded phrase lookup tables:
#   TRAIN_PHRASE_IDS: (12, 3, MAX_TEXT_LEN)
#   HELDOUT_PHRASE_IDS: (12, MAX_TEXT_LEN)
TRAIN_PHRASE_IDS = torch.tensor(
    [[VOCAB.encode(p) for p in OP_TRAIN_PHRASES[op]] for op in range(NUM_OPS)],
    dtype=torch.long,
)
HELDOUT_PHRASE_IDS = torch.tensor(
    [VOCAB.encode(OP_HELDOUT_PHRASES[op]) for op in range(NUM_OPS)],
    dtype=torch.long,
)

# Canonical RGB palette for colors 0..5 (0 = dark slate background, 1..5 = vivid object hues)
BASE_PALETTE = torch.tensor(
    [
        [0.14, 0.16, 0.20],  # 0: background
        [0.88, 0.22, 0.22],  # 1: red
        [0.20, 0.80, 0.32],  # 2: green
        [0.22, 0.48, 0.92],  # 3: blue
        [0.92, 0.80, 0.18],  # 4: yellow
        [0.82, 0.28, 0.86],  # 5: magenta
    ],
    dtype=torch.float32,
)


def sample_text_tokens(
    ops: torch.Tensor,
    ood_lang: bool = False,
) -> torch.Tensor:
    """
    Convert op IDs (...,) into tokenized natural-language phrases (..., MAX_TEXT_LEN).
    Invalid op IDs (<0) map to all <PAD>.
    """
    device = ops.device
    valid = ops >= 0
    clamped = ops.clamp(min=0)
    if ood_lang:
        table = HELDOUT_PHRASE_IDS.to(device)
        toks = table[clamped]  # (..., MAX_TEXT_LEN)
    else:
        table = TRAIN_PHRASE_IDS.to(device)  # (12, 3, MAX_TEXT_LEN)
        choice = torch.randint(0, 3, clamped.shape, device=device)
        toks = table[clamped, choice]
    return torch.where(valid.unsqueeze(-1), toks, torch.zeros_like(toks))


@torch.no_grad()
def render_grids_to_rgb(
    grids: torch.Tensor,
    noise_scale: float = 1.0,
) -> torch.Tensor:
    """
    Vectorized on-GPU renderer: converts logical grids (..., 64) in {0..5}
    into continuous noisy RGB images (..., 3, 64, 64) in [0, 1].

    Every single frame gets independent random nuisance factors:
      - Smooth 2D lighting gradient
      - Per-frame background & foreground color jitter
      - Rounded-block inner shading mask (so objects look like visual tiles, not flat pixels)
      - Per-pixel Gaussian sensor noise
    """
    orig_shape = grids.shape[:-1]
    B = int(np.prod(orig_shape))
    device = grids.device
    g = grids.reshape(B, GRID_SIZE, GRID_SIZE)  # (B, 8, 8)

    palette = BASE_PALETTE.to(device)  # (6, 3)
    # Per-frame palette jitter (lighting / white balance shift)
    pal_jitter = (torch.rand(B, NUM_COLORS, 3, device=device) - 0.5) * (0.18 * noise_scale)
    pal_b = (palette.unsqueeze(0) + pal_jitter).clamp(0.05, 0.95)  # (B, 6, 3)

    # Gather RGB per cell: (B, 8, 8, 3)
    batch_idx = torch.arange(B, device=device).view(B, 1, 1)
    cell_rgb = pal_b[batch_idx, g]  # (B, 8, 8, 3)

    # Upsample to 64x64 via nearest-neighbor block repeat: (B, 3, 64, 64)
    img = cell_rgb.permute(0, 3, 1, 2)  # (B, 3, 8, 8)
    img = img.repeat_interleave(PATCH_SIZE, dim=2).repeat_interleave(PATCH_SIZE, dim=3)

    # Subtle rounded-tile border shading inside each 8x8 patch for foreground objects
    fg_mask = (g != 0).float().unsqueeze(1)
    fg_mask = fg_mask.repeat_interleave(PATCH_SIZE, dim=2).repeat_interleave(PATCH_SIZE, dim=3)
    # 8x8 tile interior mask (slightly darker border on each 8x8 object tile)
    coords = torch.linspace(-1.0, 1.0, PATCH_SIZE, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    tile_shade = (1.0 - 0.18 * (xx ** 2 + yy ** 2)).view(1, 1, PATCH_SIZE, PATCH_SIZE)
    tile_shade = tile_shade.repeat(1, 1, GRID_SIZE, GRID_SIZE)
    img = img * (1.0 - fg_mask + fg_mask * tile_shade)

    # Smooth 2D random lighting gradient across the 64x64 frame
    gy = torch.linspace(-1.0, 1.0, IMG_SIZE, device=device).view(1, 1, IMG_SIZE, 1)
    gx = torch.linspace(-1.0, 1.0, IMG_SIZE, device=device).view(1, 1, 1, IMG_SIZE)
    slope_x = (torch.rand(B, 3, 1, 1, device=device) - 0.5) * (0.16 * noise_scale)
    slope_y = (torch.rand(B, 3, 1, 1, device=device) - 0.5) * (0.16 * noise_scale)
    img = img + slope_x * gx + slope_y * gy

    # Per-pixel Gaussian sensor noise (completely unpredictable frame-to-frame!)
    img = img + torch.randn_like(img) * (0.075 * noise_scale)
    img = img.clamp(0.0, 1.0)

    return img.reshape(*orig_shape, 3, IMG_SIZE, IMG_SIZE)


if __name__ == "__main__":
    print(f"Vocab size: {VOCAB.size} words")
    ds = CompositionalGridDataset(16, [1, 2, 3], mode="train", seed=42)
    states, ops, L = ds[0]
    rgb = render_grids_to_rgb(states.unsqueeze(0))
    toks_tr = sample_text_tokens(ops.unsqueeze(0), ood_lang=False)
    toks_ood = sample_text_tokens(ops.unsqueeze(0), ood_lang=True)
    print("RGB shape:", tuple(rgb.shape), "min/max:", round(rgb.min().item(), 3), round(rgb.max().item(), 3))
    print("Train tokens shape:", tuple(toks_tr.shape), "OOD tokens shape:", tuple(toks_ood.shape))
    print("multimodal_world sanity checks passed!")
