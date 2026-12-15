"""
Reasoning-JEPA-P (v6): Probabilistic Prototype Latent Reasoning.

Fixes the two core bottlenecks exposed by our v1-v5 + FixedBasis diagnostics:
  1. Continuous L1/Cosine regression (JEPA-C) produces blurry averages on minority cells
     and plateaus at ~30% exact grid match even with a perfect orthogonal encoder.
     Switching to annotation-free Prototype Cross-Entropy (360-JEPA-P / DINO style,
     K=32 learned prototypes with Sinkhorn-Knopp / centering) gives logarithmic
     error-correction sharpness purely in latent space (ZERO pixel gradients!).
  2. Asymmetric operator-conditioned Q/K spatial routing (separate Q and K modulation
     from op_emb) so non-symmetric spatial permutations (ROT90, SHIFT, GRAV) route cleanly.
  3. Differentiable latent prototype rollout: z_{t+1} = LN(softmax(logits / tau) @ M)
     snaps every reasoning step onto the sharp latent manifold without decoding to tokens.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from grid_world import CompositionalGridDataset, GRID_SIZE, NUM_CELLS, NUM_COLORS, NUM_OPS
from models import SCALES, count_trainable_params
from experiment import build_eval_loaders, compute_grid_metrics, make_scheduler, set_seed


class AsymAdaLNBlock(nn.Module):
    """Operator-conditioned bidirectional block with SEPARATE Q and K spatial modulation."""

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
        # 10 modulations: (shift_q, scale_q, shift_k, scale_k, shift_v, scale_v, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 10 * d_model),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)
        with torch.no_grad():
            self.adaLN[-1].bias[6 * d_model : 7 * d_model].fill_(1.0)
            self.adaLN[-1].bias[9 * d_model : 10 * d_model].fill_(1.0)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        sq, gq, sk, gk, sv, gv, gate_msa, sm, gm, gate_mlp = self.adaLN(cond).chunk(10, dim=-1)

        xp = self.norm1(x + pos.unsqueeze(0))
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


class LocalProtoEncoder(nn.Module):
    """Local cell encoder mapping each cell to a latent vector and prototype logits."""

    def __init__(self, d_model: int, num_prototypes: int):
        super().__init__()
        self.color_emb = nn.Embedding(NUM_COLORS, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm = nn.LayerNorm(d_model)
        self.proto_head = nn.Linear(d_model, num_prototypes, bias=False)

    def forward(self, grid: torch.Tensor):
        x = self.color_emb(grid)
        x = self.norm(x + self.mlp(x))
        logits = self.proto_head(F.normalize(x, dim=-1))
        return x, logits


class ReasoningJEPA_P(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        pred_layers: int,
        num_prototypes: int = 32,
        temp_s: float = 0.1,
        temp_t: float = 0.04,
        ema_momentum: float = 0.992,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_prototypes = num_prototypes
        self.temp_s = temp_s
        self.temp_t = temp_t
        self.ema_momentum = ema_momentum

        self.encoder = LocalProtoEncoder(d_model, num_prototypes)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        # Shared prototype embedding table for differentiable Hopfield rollout snap
        self.proto_embed = nn.Parameter(torch.randn(num_prototypes, d_model) * (1.0 / math.sqrt(d_model)))
        self.snap_norm = nn.LayerNorm(d_model)

        self.op_emb = nn.Embedding(NUM_OPS, d_model)
        self.row_emb = nn.Embedding(GRID_SIZE, d_model)
        self.col_emb = nn.Embedding(GRID_SIZE, d_model)
        rows = torch.arange(GRID_SIZE).repeat_interleave(GRID_SIZE)
        cols = torch.arange(GRID_SIZE).repeat_interleave(1).repeat(GRID_SIZE)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("cols", cols, persistent=False)

        self.blocks = nn.ModuleList([AsymAdaLNBlock(d_model, n_heads) for _ in range(pred_layers)])
        self.pred_norm = nn.LayerNorm(d_model)
        self.pred_proto_head = nn.Linear(d_model, num_prototypes, bias=False)

        # DINO-style running center for teacher prototype logits (prevents single-prototype collapse)
        self.register_buffer("center", torch.zeros(1, 1, num_prototypes))

        # Strictly DETACHED linear readout probe (zero pixel gradients into encoder/predictor!)
        self.readout = nn.Linear(d_model, NUM_COLORS)

    @torch.no_grad()
    def update_ema(self):
        m = self.ema_momentum
        for p_s, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(m).add_(p_s.data, alpha=1.0 - m)

    def encode_snapped(self, grid: torch.Tensor):
        x, logits = self.encoder(grid)
        probs = F.softmax(logits / self.temp_s, dim=-1)
        z = self.snap_norm(x + torch.matmul(probs, self.proto_embed))
        return z, logits

    def predict_step(self, z: torch.Tensor, op_id: torch.Tensor):
        cond = self.op_emb(op_id)
        pos = self.row_emb(self.rows) + self.col_emb(self.cols)
        h = z
        for blk in self.blocks:
            h = blk(h, cond, pos)
        h = self.pred_norm(h)
        logits = self.pred_proto_head(F.normalize(h, dim=-1))
        probs = F.softmax(logits / self.temp_s, dim=-1)
        # Differentiable prototype manifold snap (kills multi-step rollout drift!)
        z_next = self.snap_norm(h + torch.matmul(probs, self.proto_embed))
        return z_next, logits

    def decode_detached(self, z: torch.Tensor) -> torch.Tensor:
        return self.readout(z.detach())

    def compute_loss(self, states: torch.Tensor, ops: torch.Tensor, lengths: torch.Tensor):
        B, max_Lp1, _ = states.shape
        max_L = max_Lp1 - 1

        z0, logits0 = self.encode_snapped(states[:, 0])

        # Detached EMA teacher prototype distributions (centered & temperature-sharpened)
        with torch.no_grad():
            flat_t = states[:, 1:].reshape(B * max_L, NUM_CELLS)
            _, t_logits_flat = self.target_encoder(flat_t)
            t_logits = t_logits_flat.reshape(B, max_L, NUM_CELLS, self.num_prototypes)
            # Update running center
            batch_center = t_logits.mean(dim=(0, 1, 2), keepdim=True).squeeze(1)
            self.center.mul_(0.95).add_(batch_center, alpha=0.05)
            t_probs = F.softmax((t_logits - self.center.unsqueeze(1)) / self.temp_t, dim=-1)

        # Entropy / marginal uniformity regularizer on student encoder logits (me-max, DINO/iBOT style)
        p0_mean = F.softmax(logits0 / self.temp_s, dim=-1).mean(dim=(0, 1))
        me_max_loss = (p0_mean * torch.log(p0_mean + 1e-8)).sum() + math.log(self.num_prototypes)

        # 1. Recursive multi-step latent prototype rollout
        z_cur = z0
        roll_losses = []
        readout_losses = [
            F.cross_entropy(self.readout(z0.detach()).reshape(-1, NUM_COLORS), states[:, 0].reshape(-1))
        ]

        for step in range(max_L):
            valid = lengths > step
            if not valid.any():
                break
            op_t = ops[:, step].clamp(min=0)
            z_cur, pred_logits = self.predict_step(z_cur, op_t)

            log_p_s = F.log_softmax(pred_logits[valid] / self.temp_s, dim=-1)
            p_t = t_probs[valid, step]
            ce = -(p_t * log_p_s).sum(dim=-1).mean()
            roll_losses.append(ce)

            logits_k = self.readout(z_cur[valid].detach())
            readout_losses.append(
                F.cross_entropy(logits_k.reshape(-1, NUM_COLORS), states[valid, step + 1].reshape(-1))
            )

        # 2. Teacher-forced 1-step transitions
        tf_losses = []
        for step in range(1, max_L):
            valid = lengths > step
            if not valid.any():
                break
            z_prev, _ = self.encode_snapped(states[valid, step])
            _, pred_logits = self.predict_step(z_prev, ops[valid, step])
            log_p_s = F.log_softmax(pred_logits / self.temp_s, dim=-1)
            p_t = t_probs[valid, step]
            tf_losses.append(-(p_t * log_p_s).sum(dim=-1).mean())

        roll_loss = sum(roll_losses) / len(roll_losses)
        tf_loss = sum(tf_losses) / len(tf_losses) if tf_losses else torch.tensor(0.0, device=states.device)
        readout_loss = sum(readout_losses) / len(readout_losses)

        # Pure latent JEPA-P loss + detached readout loss
        total_loss = roll_loss + 0.5 * tf_loss + 1.0 * me_max_loss + readout_loss

        with torch.no_grad():
            # Active prototypes (effective perplexity of encoder assignments)
            ent = -(p0_mean * torch.log(p0_mean + 1e-8)).sum().item()
            perp = math.exp(ent)

        return total_loss, {
            "roll": roll_loss.item(),
            "probe": readout_loss.item(),
            "perp": perp,
        }


@torch.no_grad()
def eval_jepa_p(model: ReasoningJEPA_P, loader: DataLoader, device: torch.device):
    model.eval()
    all_preds, all_targets = [], []
    t0 = time.perf_counter()
    for states, ops, lengths in loader:
        states, ops, lengths = states.to(device), ops.to(device), lengths.to(device)
        for L in lengths.unique().tolist():
            mask = lengths == L
            s_sub, op_sub = states[mask], ops[mask]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z, _ = model.encode_snapped(s_sub[:, 0])
                for step in range(L):
                    z, _ = model.predict_step(z, op_sub[:, step])
                pred = model.decode_detached(z).argmax(dim=-1)
            all_preds.append(pred.cpu())
            all_targets.append(s_sub[:, L].cpu())
    elapsed = time.perf_counter() - t0
    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)
    m = compute_grid_metrics(preds, targets)
    m["ms_per_sample"] = (elapsed / len(preds)) * 1000.0
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=str, default="small", choices=["tiny", "small", "medium"])
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="results_jepa_p.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    train_ds = CompositionalGridDataset(40000, [1, 2, 3], mode="train", seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)
    eval_loaders = build_eval_loaders(n_eval=512, batch_size=128)

    cfg = SCALES[args.scale]["jepa"]
    # Keep params <= AR at the same scale
    model = ReasoningJEPA_P(
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        pred_layers=cfg["pred_layers"],
        num_prototypes=32,
    ).to(device)
    n_params = count_trainable_params(model)
    print(f"Training Reasoning-JEPA-P ({args.scale}, {n_params:,d} params, {args.steps} steps, ZERO pixel grads)...")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.05)
    sched = make_scheduler(opt, args.steps)
    model.train()
    it = iter(train_loader)
    t0 = time.perf_counter()
    acc = {"roll": 0.0, "probe": 0.0, "perp": 0.0}
    cnt = 0

    for step in range(1, args.steps + 1):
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
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        model.update_ema()

        for k in acc:
            acc[k] += info[k]
        cnt += 1

        if step % 500 == 0 or step == args.steps:
            print(
                f"  [JEPA-P   ] step {step:4d}/{args.steps} | roll {acc['roll']/cnt:.4f} | "
                f"probe {acc['probe']/cnt:.4f} | perp {acc['perp']/cnt:.2f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            acc = {k: 0.0 for k in acc}
            cnt = 0

    eval_res = {k: eval_jepa_p(model, ldr, device) for k, ldr in eval_loaders.items()}
    split_names = list(eval_loaders.keys())
    print(f"\n--- Exact Grid Match (%) | Reasoning-JEPA-P ({args.scale.upper()}, {args.steps} steps) ---")
    header = f"{'Model':<18} {'Params':>9} | " + " | ".join(f"{s:>9}" for s in split_names) + " | Len8 ms"
    print(header)
    print("-" * len(header))
    row = f"{'Reasoning-JEPA-P':<18} {n_params:>9,d} | "
    row += " | ".join(f"{eval_res[s]['exact']:>8.1f}%" for s in split_names)
    row += f" | {eval_res['OOD_Len8']['ms_per_sample']:>6.2f}"
    print(row)

    Path(args.out).write_text(json.dumps({"scale": args.scale, "params": n_params, "eval": eval_res}, indent=2))


if __name__ == "__main__":
    main()
