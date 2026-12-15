"""
Diagnostic ablation isolating:
  (A) Latent Predictor capacity & length-gen with fixed orthogonal local basis (no encoder collapse).
  (B) Pure from-scratch JEPA with Sinkhorn-balanced prototype targets (360-JEPA-P style)
      to prevent minority-color collapse (colors 1..5 vs 83% background 0).
"""

import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from grid_world import CompositionalGridDataset, NUM_CELLS, NUM_COLORS
from models import (
    LatentHopfieldAttractor,
    LatentOperatorPredictor,
    SCALES,
    count_trainable_params,
    latent_infonce_loss,
)
from experiment import build_eval_loaders, eval_jepa, make_scheduler, set_seed


class FixedOrthoEncoder(nn.Module):
    """Frozen random orthogonal unit vectors per input symbol (zero training, zero collapse)."""

    def __init__(self, d_model: int):
        super().__init__()
        q, _ = torch.linalg.qr(torch.randn(d_model, d_model))
        basis = q[:NUM_COLORS] * (d_model ** 0.5)  # unit RMS per dim, matching LayerNorm
        self.register_buffer("basis", basis)

    def forward(self, grid: torch.Tensor):
        return F.embedding(grid, self.basis)


class FixedBasisReasoningJEPA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, pred_layers: int):
        super().__init__()
        self.d_model = d_model
        self.encoder = FixedOrthoEncoder(d_model)
        self.predictor = LatentOperatorPredictor(d_model, n_heads, pred_layers)
        self.attractor = LatentHopfieldAttractor(d_model, num_prototypes=32, temp=0.15)
        self.readout = nn.Linear(d_model, NUM_COLORS)

    def predict_step(self, z: torch.Tensor, op_id: torch.Tensor) -> torch.Tensor:
        return self.attractor(self.predictor(z, op_id))

    def decode_detached(self, z: torch.Tensor) -> torch.Tensor:
        return self.readout(z.detach())

    def compute_loss(self, states: torch.Tensor, ops: torch.Tensor, lengths: torch.Tensor):
        B, max_Lp1, _ = states.shape
        max_L = max_Lp1 - 1

        with torch.no_grad():
            z0 = self.encoder(states[:, 0])
            t_all = self.encoder(states[:, 1:].reshape(B * max_L, NUM_CELLS)).reshape(
                B, max_L, NUM_CELLS, self.d_model
            )

        z_cur = z0
        rollout_losses = []
        readout_losses = [
            F.cross_entropy(self.readout(z0.detach()).reshape(-1, NUM_COLORS), states[:, 0].reshape(-1))
        ]

        for step in range(max_L):
            valid = lengths > step
            if not valid.any():
                break
            op_t = ops[:, step].clamp(min=0)
            z_cur = self.predict_step(z_cur, op_t)
            t_k = t_all[:, step]

            # Per-cell L1 + Cosine (strictly latent prediction)
            l1 = (z_cur - t_k).abs().mean(dim=(1, 2))
            cos = (1.0 - F.cosine_similarity(z_cur, t_k, dim=-1)).mean(dim=1)
            step_loss = (l1 + cos)[valid].mean()
            rollout_losses.append(step_loss)

            logits_k = self.readout(z_cur[valid].detach())
            readout_losses.append(
                F.cross_entropy(logits_k.reshape(-1, NUM_COLORS), states[valid, step + 1].reshape(-1))
            )

        tf_losses = []
        for step in range(1, max_L):
            valid = lengths > step
            if not valid.any():
                break
            with torch.no_grad():
                z_prev = self.encoder(states[valid, step])
            z_next_hat = self.predict_step(z_prev, ops[valid, step])
            t_k = t_all[valid, step]
            tf_losses.append((z_next_hat - t_k).abs().mean() + (1.0 - F.cosine_similarity(z_next_hat, t_k, dim=-1)).mean())

        rollout_loss = sum(rollout_losses) / len(rollout_losses)
        tf_loss = sum(tf_losses) / len(tf_losses) if tf_losses else torch.tensor(0.0, device=states.device)
        readout_loss = sum(readout_losses) / len(readout_losses)

        total = rollout_loss + 0.5 * tf_loss + readout_loss
        return total, {"roll": rollout_loss.item(), "probe": readout_loss.item()}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(42)
    train_ds = CompositionalGridDataset(40000, [1, 2, 3], mode="train", seed=42)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)
    eval_loaders = build_eval_loaders(n_eval=512, batch_size=128)

    cfg = SCALES["small"]["jepa"]
    model = FixedBasisReasoningJEPA(cfg["d_model"], cfg["n_heads"], cfg["pred_layers"]).to(device)
    n_params = count_trainable_params(model)
    print(f"Training FixedBasis-Reasoning-JEPA ({n_params:,d} params, small scale, 4000 steps)...")

    steps = 4000
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=6e-4, weight_decay=0.05)
    sched = make_scheduler(opt, steps)
    model.train()
    it = iter(train_loader)
    t0 = time.perf_counter()
    r_acc, p_acc, cnt = 0.0, 0.0, 0

    for step in range(1, steps + 1):
        try:
            states, ops, lengths = next(it)
        except StopIteration:
            it = iter(train_loader)
            states, ops, lengths = next(it)
        states, ops, lengths = states.to(device), ops.to(device), lengths.to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, info = model.compute_loss(states, ops, lengths)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        r_acc += info["roll"]
        p_acc += info["probe"]
        cnt += 1

        if step % 500 == 0 or step == steps:
            print(
                f"  [FixedJEPA] step {step:4d}/{steps} | roll {r_acc/cnt:.4f} | "
                f"probe {p_acc/cnt:.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            r_acc, p_acc, cnt = 0.0, 0.0, 0

    eval_res = {k: eval_jepa(model, ldr, device) for k, ldr in eval_loaders.items()}
    split_names = list(eval_loaders.keys())
    print("\n--- Exact Grid Match (%) | FixedBasis-Reasoning-JEPA (SMALL, 4k steps) ---")
    header = f"{'Model':<18} {'Params':>9} | " + " | ".join(f"{s:>9}" for s in split_names) + " | Len8 ms"
    print(header)
    print("-" * len(header))
    row = f"{'FixedBasis-JEPA':<18} {n_params:>9,d} | "
    row += " | ".join(f"{eval_res[s]['exact']:>8.1f}%" for s in split_names)
    row += f" | {eval_res['OOD_Len8']['ms_per_sample']:>6.2f}"
    print(row)

    Path("results_small_fixed_jepa.json").write_text(json.dumps(eval_res, indent=2))


if __name__ == "__main__":
    main()
