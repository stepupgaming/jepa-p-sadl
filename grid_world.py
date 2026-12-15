"""
2D Compositional Visual-Rule World for testing Latent-Space Reasoning (JEPA)
vs. Autoregressive Next-Token Prediction (AR / AR-CoT).

Grid: 8x8 with 6 colors (0 = background, 1..5 = object colors).
12 non-commuting spatial, physics, and global-conditional operators.
Strictly disjoint splits for:
  - ID (len 1..3, seen adjacent pairs)
  - OOD-Comp (len 2..3, containing held-out adjacent operator pairs)
  - OOD-Len4, OOD-Len6, OOD-Len8 (unseen chain lengths)
  - OOD-Both (len 6 with held-out adjacent pairs)
"""

import numpy as np
import torch
from torch.utils.data import Dataset

GRID_SIZE = 8
NUM_CELLS = GRID_SIZE * GRID_SIZE
NUM_COLORS = 6  # 0 = empty, 1..5 = colors

OP_NAMES = [
    "ROT90",       # 0: 90 deg clockwise
    "ROT270",      # 1: 90 deg counter-clockwise
    "FLIP_H",      # 2: horizontal flip
    "FLIP_V",      # 3: vertical flip
    "GRAV_D",      # 4: gravity down (non-invertible collision physics)
    "GRAV_U",      # 5: gravity up
    "GRAV_L",      # 6: gravity left
    "GRAV_R",      # 7: gravity right
    "SHIFT_R",     # 8: cyclic shift right by 1
    "SHIFT_D",     # 9: cyclic shift down by 1
    "COLOR_CYCLE", # 10: 1->2->3->4->5->1
    "SWAP_TOP2",   # 11: global conditional rule: swap 2 most frequent non-zero colors
]
NUM_OPS = len(OP_NAMES)


def _gravity_down(grid: np.ndarray) -> np.ndarray:
    out = np.zeros_like(grid)
    H, W = grid.shape
    for c in range(W):
        col = grid[:, c]
        nz = col[col != 0]
        if len(nz) > 0:
            out[H - len(nz):, c] = nz
    return out


def _swap_top2_colors(grid: np.ndarray) -> np.ndarray:
    counts = np.bincount(grid.ravel(), minlength=NUM_COLORS)
    counts[0] = 0  # ignore background
    present = [c for c in range(1, NUM_COLORS) if counts[c] > 0]
    if len(present) < 2:
        return grid.copy()
    # Deterministic tie-breaking: higher count first, then lower color ID
    present.sort(key=lambda c: (-counts[c], c))
    c1, c2 = present[0], present[1]
    out = grid.copy()
    m1 = (grid == c1)
    m2 = (grid == c2)
    out[m1] = c2
    out[m2] = c1
    return out


def apply_op(grid: np.ndarray, op_id: int) -> np.ndarray:
    if op_id == 0:  # ROT90 CW
        return np.rot90(grid, k=-1).copy()
    elif op_id == 1:  # ROT270 CW (90 CCW)
        return np.rot90(grid, k=1).copy()
    elif op_id == 2:  # FLIP_H
        return np.fliplr(grid).copy()
    elif op_id == 3:  # FLIP_V
        return np.flipud(grid).copy()
    elif op_id == 4:  # GRAV_D
        return _gravity_down(grid)
    elif op_id == 5:  # GRAV_U
        return np.flipud(_gravity_down(np.flipud(grid))).copy()
    elif op_id == 6:  # GRAV_L
        return _gravity_down(grid.T).T.copy()
    elif op_id == 7:  # GRAV_R
        return np.fliplr(_gravity_down(np.fliplr(grid).T).T).copy()
    elif op_id == 8:  # SHIFT_R
        return np.roll(grid, shift=1, axis=1).copy()
    elif op_id == 9:  # SHIFT_D
        return np.roll(grid, shift=1, axis=0).copy()
    elif op_id == 10:  # COLOR_CYCLE
        out = grid.copy()
        nz = out != 0
        out[nz] = (out[nz] % (NUM_COLORS - 1)) + 1
        return out
    elif op_id == 11:  # SWAP_TOP2
        return _swap_top2_colors(grid)
    else:
        raise ValueError(f"Unknown op_id: {op_id}")


# Predefined shape templates for structured multi-object grids
SHAPES = [
    [(0, 0)],                                  # dot
    [(0, 0), (0, 1)],                          # 1x2 bar
    [(0, 0), (1, 0)],                          # 2x1 bar
    [(0, 0), (0, 1), (1, 0), (1, 1)],          # 2x2 block
    [(0, 0), (1, 0), (1, 1)],                  # L-shape
    [(0, 0), (0, 1), (0, 2)],                  # 1x3 bar
    [(0, 0), (1, 0), (2, 0)],                  # 3x1 bar
    [(0, 1), (1, 0), (1, 1), (1, 2)],          # T-shape
]


def sample_grid(rng: np.random.Generator) -> np.ndarray:
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int64)
    n_objs = int(rng.integers(3, 6))
    for _ in range(n_objs):
        shape = SHAPES[int(rng.integers(0, len(SHAPES)))]
        color = int(rng.integers(1, NUM_COLORS))
        max_r = max(dr for dr, _ in shape)
        max_c = max(dc for _, dc in shape)
        # Try placing without overlap
        for _attempt in range(15):
            r0 = int(rng.integers(0, GRID_SIZE - max_r))
            c0 = int(rng.integers(0, GRID_SIZE - max_c))
            if all(grid[r0 + dr, c0 + dc] == 0 for dr, dc in shape):
                for dr, dc in shape:
                    grid[r0 + dr, c0 + dc] = color
                break
    return grid


def get_heldout_pairs(seed: int = 42, frac: float = 0.30) -> set[tuple[int, int]]:
    """Hold out 30% of all 144 ordered adjacent operator pairs (op_a, op_b)."""
    rng = np.random.default_rng(seed)
    all_pairs = [(i, j) for i in range(NUM_OPS) for j in range(NUM_OPS)]
    idx = rng.choice(len(all_pairs), size=int(len(all_pairs) * frac), replace=False)
    return {all_pairs[i] for i in idx}


def sample_op_sequence(
    rng: np.random.Generator,
    length: int,
    heldout_pairs: set[tuple[int, int]],
    mode: str = "train",
) -> list[int]:
    """
    mode:
      - 'train' / 'id': NO adjacent pair is in heldout_pairs.
      - 'ood_comp': AT LEAST ONE adjacent pair IS in heldout_pairs.
      - 'any': uniform random sequence.
    """
    if length == 1 or mode == "any":
        return [int(x) for x in rng.integers(0, NUM_OPS, size=length)]

    if mode in ("train", "id"):
        seq = [int(rng.integers(0, NUM_OPS))]
        for _ in range(length - 1):
            prev = seq[-1]
            allowed = [op for op in range(NUM_OPS) if (prev, op) not in heldout_pairs]
            seq.append(allowed[int(rng.integers(0, len(allowed)))])
        return seq

    if mode == "ood_comp":
        # Pick a random position for a guaranteed held-out pair
        held_list = sorted(heldout_pairs)
        pos = int(rng.integers(0, length - 1))
        a, b = held_list[int(rng.integers(0, len(held_list)))]
        seq = [int(x) for x in rng.integers(0, NUM_OPS, size=length)]
        seq[pos] = a
        seq[pos + 1] = b
        return seq

    raise ValueError(f"Unknown mode: {mode}")


def generate_trajectory(rng: np.random.Generator, ops: list[int]) -> np.ndarray:
    """Returns array of shape (len(ops) + 1, GRID_SIZE, GRID_SIZE)."""
    states = [sample_grid(rng)]
    cur = states[0]
    for op in ops:
        cur = apply_op(cur, op)
        states.append(cur)
    return np.stack(states, axis=0)


class CompositionalGridDataset(Dataset):
    """Pre-generated dataset of (states, ops, length) padded to max_len."""

    def __init__(
        self,
        num_samples: int,
        lengths: list[int],
        mode: str = "train",
        seed: int = 0,
        heldout_seed: int = 42,
        max_len: int | None = None,
    ):
        self.heldout_pairs = get_heldout_pairs(seed=heldout_seed)
        self.max_len = max_len if max_len is not None else max(lengths)
        rng = np.random.default_rng(seed)

        self.states = np.zeros((num_samples, self.max_len + 1, NUM_CELLS), dtype=np.int64)
        self.ops = np.full((num_samples, self.max_len), -1, dtype=np.int64)
        self.lengths = np.zeros((num_samples,), dtype=np.int64)

        for i in range(num_samples):
            L = lengths[int(rng.integers(0, len(lengths)))]
            ops = sample_op_sequence(rng, L, self.heldout_pairs, mode=mode)
            traj = generate_trajectory(rng, ops)  # (L+1, 8, 8)
            self.states[i, : L + 1] = traj.reshape(L + 1, NUM_CELLS)
            self.ops[i, :L] = ops
            self.lengths[i] = L

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.states[idx]),
            torch.from_numpy(self.ops[idx]),
            int(self.lengths[idx]),
        )


if __name__ == "__main__":
    # Quick sanity check of all 12 operators and split invariants
    rng = np.random.default_rng(123)
    g = sample_grid(rng)
    assert np.array_equal(apply_op(apply_op(g, 0), 1), g), "ROT90/ROT270 inverse failed"
    assert np.array_equal(apply_op(apply_op(g, 2), 2), g), "FLIP_H inverse failed"
    assert np.array_equal(apply_op(apply_op(g, 3), 3), g), "FLIP_V inverse failed"
    g_cyc = g.copy()
    for _ in range(5):
        g_cyc = apply_op(g_cyc, 10)
    assert np.array_equal(g_cyc, g), "COLOR_CYCLE period-5 failed"
    assert np.array_equal(apply_op(apply_op(g, 11), 11), g), "SWAP_TOP2 involution failed"

    held = get_heldout_pairs()
    ds_train = CompositionalGridDataset(500, [1, 2, 3], mode="train", seed=1)
    ds_ood = CompositionalGridDataset(500, [2, 3], mode="ood_comp", seed=2)
    for i in range(len(ds_train)):
        _, ops, L = ds_train[i]
        for t in range(L - 1):
            assert (int(ops[t]), int(ops[t + 1])) not in held
    for i in range(len(ds_ood)):
        _, ops, L = ds_ood[i]
        assert any((int(ops[t]), int(ops[t + 1])) in held for t in range(L - 1))
    print(f"All grid_world sanity checks passed! Held-out pairs: {len(held)}/{NUM_OPS*NUM_OPS}")
