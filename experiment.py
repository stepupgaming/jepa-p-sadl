"""
Head-to-head experiment harness:
  - AR-Direct (GPT + RoPE)
  - AR-CoT    (Chain-of-Thought GPT + RoPE, full intermediate supervision)
  - Reasoning-JEPA (Pure latent prediction + VICReg anti-collapse + detached linear readout)

Supports running single-scale experiments or full scaling curves across tiny/small/medium.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from grid_world import (
    CompositionalGridDataset,
    NUM_CELLS,
    NUM_COLORS,
)
from models import (
    AR_GO_TOKEN,
    AR_OP_OFFSET,
    AR_PAD_TOKEN,
    AR_SEP_TOKEN,
    AutoregressiveTransformer,
    ReasoningJEPA,
    SCALES,
    count_trainable_params,
)


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Sequence builders for AR-Direct and AR-CoT (vectorized, zero GPU syncs)
# ---------------------------------------------------------------------------
def build_ar_direct_batch(states: torch.Tensor, ops: torch.Tensor, lengths: torch.Tensor):
    """
    Build padded sequences on CPU then move, or vectorized:
    [grid_0 (64), <SEP>, op_1..op_L, <GO>, grid_L (64)]
    """
    states_cpu = states.cpu()
    ops_cpu = ops.cpu()
    lengths_cpu = lengths.cpu()
    B = states_cpu.shape[0]
    max_L = int(lengths_cpu.max().item())
    seq_len = NUM_CELLS + 1 + max_L + 1 + NUM_CELLS

    full = torch.full((B, seq_len), AR_PAD_TOKEN, dtype=torch.long)
    targets = torch.full((B, seq_len), -100, dtype=torch.long)
    full[:, :NUM_CELLS] = states_cpu[:, 0]
    full[:, NUM_CELLS] = AR_SEP_TOKEN

    for i in range(B):
        L = int(lengths_cpu[i].item())
        pos = NUM_CELLS + 1
        full[i, pos : pos + L] = ops_cpu[i, :L] + AR_OP_OFFSET
        pos += L
        full[i, pos] = AR_GO_TOKEN
        pos += 1
        full[i, pos : pos + NUM_CELLS] = states_cpu[i, L]
        targets[i, pos : pos + NUM_CELLS] = states_cpu[i, L]

    return full[:, :-1].to(states.device, non_blocking=True), targets[:, 1:].to(states.device, non_blocking=True)


def build_ar_cot_batch(states: torch.Tensor, ops: torch.Tensor, lengths: torch.Tensor):
    """
    Build padded CoT sequences: [grid_0, op_1, grid_1, op_2, grid_2, ..., op_L, grid_L]
    Fully vectorized (zero Python per-sample loops)!
    """
    B, max_Lp1, _ = states.shape
    max_L = max_Lp1 - 1
    device = states.device

    chunks = [states[:, 0]]
    tgt_chunks = [torch.full((B, NUM_CELLS), -100, dtype=torch.long, device=device)]

    for t in range(max_L):
        valid = (lengths > t).unsqueeze(1)  # (B, 1)
        op_tok = torch.where(valid, ops[:, t : t + 1].clamp(min=0) + AR_OP_OFFSET, AR_PAD_TOKEN)
        grid_tok = torch.where(valid, states[:, t + 1], AR_PAD_TOKEN)
        grid_tgt = torch.where(valid, states[:, t + 1], -100)
        chunks.extend([op_tok, grid_tok])
        tgt_chunks.extend([torch.full((B, 1), -100, dtype=torch.long, device=device), grid_tgt])

    full = torch.cat(chunks, dim=1)
    targets = torch.cat(tgt_chunks, dim=1)
    return full[:, :-1], targets[:, 1:]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def compute_grid_metrics(preds: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    # preds, targets: (N, 64)
    exact = (preds == targets).all(dim=1).float().mean().item() * 100.0
    cell_acc = (preds == targets).float().mean().item() * 100.0
    nz_mask = targets != 0
    nz_acc = (preds[nz_mask] == targets[nz_mask]).float().mean().item() * 100.0 if nz_mask.any() else 0.0
    return {"exact": exact, "cell": cell_acc, "nz_cell": nz_acc}


@torch.no_grad()
def eval_ar_direct(model: AutoregressiveTransformer, loader: DataLoader, device: torch.device):
    model.eval()
    all_preds, all_targets = [], []
    t0 = time.perf_counter()
    for states, ops, lengths in loader:
        states, ops, lengths = states.to(device), ops.to(device), lengths.to(device)
        # Group by unique length in batch for batched generation
        for L in lengths.unique().tolist():
            mask = lengths == L
            s_sub, op_sub = states[mask], ops[mask]
            B_sub = s_sub.shape[0]
            sep = torch.full((B_sub, 1), AR_SEP_TOKEN, dtype=torch.long, device=device)
            go = torch.full((B_sub, 1), AR_GO_TOKEN, dtype=torch.long, device=device)
            prefix = torch.cat([s_sub[:, 0], sep, op_sub[:, :L] + AR_OP_OFFSET, go], dim=1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model.generate_colors(prefix, n_tokens=NUM_CELLS)
            all_preds.append(pred.cpu())
            all_targets.append(s_sub[:, L].cpu())
    elapsed = time.perf_counter() - t0
    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)
    m = compute_grid_metrics(preds, targets)
    m["ms_per_sample"] = (elapsed / len(preds)) * 1000.0
    return m


@torch.no_grad()
def eval_ar_cot(model: AutoregressiveTransformer, loader: DataLoader, device: torch.device):
    model.eval()
    all_preds, all_targets = [], []
    t0 = time.perf_counter()
    for states, ops, lengths in loader:
        states, ops, lengths = states.to(device), ops.to(device), lengths.to(device)
        for L in lengths.unique().tolist():
            mask = lengths == L
            s_sub, op_sub = states[mask], ops[mask]
            seq = s_sub[:, 0]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for step in range(L):
                    op_tok = (op_sub[:, step : step + 1] + AR_OP_OFFSET)
                    seq = torch.cat([seq, op_tok], dim=1)
                    pred_step = model.generate_colors(seq, n_tokens=NUM_CELLS)
                    seq = torch.cat([seq, pred_step], dim=1)
            all_preds.append(seq[:, -NUM_CELLS:].cpu())
            all_targets.append(s_sub[:, L].cpu())
    elapsed = time.perf_counter() - t0
    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)
    m = compute_grid_metrics(preds, targets)
    m["ms_per_sample"] = (elapsed / len(preds)) * 1000.0
    return m


@torch.no_grad()
def eval_jepa(model: ReasoningJEPA, loader: DataLoader, device: torch.device):
    model.eval()
    all_preds, all_targets = [], []
    t0 = time.perf_counter()
    for states, ops, lengths in loader:
        states, ops, lengths = states.to(device), ops.to(device), lengths.to(device)
        for L in lengths.unique().tolist():
            mask = lengths == L
            s_sub, op_sub = states[mask], ops[mask]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = model.encoder(s_sub[:, 0])
                for step in range(L):
                    z = model.predict_step(z, op_sub[:, step])
                logits = model.decode_detached(z)
                pred = logits.argmax(dim=-1)
            all_preds.append(pred.cpu())
            all_targets.append(s_sub[:, L].cpu())
    elapsed = time.perf_counter() - t0
    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)
    m = compute_grid_metrics(preds, targets)
    m["ms_per_sample"] = (elapsed / len(preds)) * 1000.0
    return m


# ---------------------------------------------------------------------------
# Training loops
# ---------------------------------------------------------------------------
def make_scheduler(optimizer, total_steps: int, warmup_steps: int = 150):
    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_ar(
    model: AutoregressiveTransformer,
    train_loader: DataLoader,
    device: torch.device,
    steps: int,
    lr: float,
    mode: str,  # "direct" or "cot"
):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = make_scheduler(optimizer, steps)
    model.train()
    it = iter(train_loader)
    t0 = time.perf_counter()
    running_loss = 0.0
    for step in range(1, steps + 1):
        try:
            states, ops, lengths = next(it)
        except StopIteration:
            it = iter(train_loader)
            states, ops, lengths = next(it)
        states, ops, lengths = states.to(device), ops.to(device), lengths.to(device)

        if mode == "direct":
            inp, tgt = build_ar_direct_batch(states, ops, lengths)
        else:
            inp, tgt = build_ar_cot_batch(states, ops, lengths)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inp)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        running_loss += loss.item()

        if step % 500 == 0 or step == steps:
            print(
                f"  [AR-{mode:6s}] step {step:4d}/{steps} | loss {running_loss / min(step, 500):.4f} | "
                f"{time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            running_loss = 0.0
    return time.perf_counter() - t0


def train_jepa(
    model: ReasoningJEPA,
    train_loader: DataLoader,
    device: torch.device,
    steps: int,
    lr: float,
):
    model.to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.05
    )
    scheduler = make_scheduler(optimizer, steps)
    model.train()
    it = iter(train_loader)
    t0 = time.perf_counter()
    acc = {"rollout": 0.0, "var": 0.0, "readout": 0.0, "z_std": 0.0}
    count = 0

    for step in range(1, steps + 1):
        try:
            states, ops, lengths = next(it)
        except StopIteration:
            it = iter(train_loader)
            states, ops, lengths = next(it)
        states, ops, lengths = states.to(device), ops.to(device), lengths.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, info = model.compute_loss(states, ops, lengths)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        scheduler.step()
        model.update_ema()

        for k in acc:
            acc[k] += info[k]
        count += 1

        if step % 500 == 0 or step == steps:
            print(
                f"  [JEPA     ] step {step:4d}/{steps} | roll {acc['rollout']/count:.4f} | "
                f"var {acc['var']/count:.4f} | probe {acc['readout']/count:.4f} | "
                f"z_std {acc['z_std']/count:.2f} | {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            acc = {k: 0.0 for k in acc}
            count = 0
    return time.perf_counter() - t0


def build_eval_loaders(n_eval: int = 512, batch_size: int = 128) -> dict[str, DataLoader]:
    splits = {
        "ID_len1-3": CompositionalGridDataset(n_eval, [1, 2, 3], mode="id", seed=1001),
        "OOD_Comp": CompositionalGridDataset(n_eval, [2, 3], mode="ood_comp", seed=1002),
        "OOD_Len4": CompositionalGridDataset(n_eval, [4], mode="id", seed=1003),
        "OOD_Len6": CompositionalGridDataset(n_eval, [6], mode="id", seed=1004),
        "OOD_Len8": CompositionalGridDataset(n_eval, [8], mode="id", seed=1005),
        "OOD_Both6": CompositionalGridDataset(n_eval, [6], mode="ood_comp", seed=1006),
    }
    return {k: DataLoader(ds, batch_size=batch_size, shuffle=False) for k, ds in splits.items()}


def run_scale(
    scale_name: str,
    train_samples: int,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    models_to_run: list[str],
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n================ SCALE: {scale_name.upper()} (seed={seed}, steps={steps}) ================")
    train_ds = CompositionalGridDataset(train_samples, [1, 2, 3], mode="train", seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    eval_loaders = build_eval_loaders(n_eval=512, batch_size=128)

    cfg = SCALES[scale_name]
    results = {"scale": scale_name, "steps": steps, "train_samples": train_samples, "models": {}}

    if "ar_direct" in models_to_run:
        set_seed(seed)
        ar_direct = AutoregressiveTransformer(**cfg["ar"])
        n_ar = count_trainable_params(ar_direct)
        print(f"\nTraining AR-Direct ({n_ar:,d} params)...")
        t_train = train_ar(ar_direct, train_loader, device, steps, lr, mode="direct")
        eval_res = {k: eval_ar_direct(ar_direct, ldr, device) for k, ldr in eval_loaders.items()}
        results["models"]["AR-Direct"] = {"params": n_ar, "train_sec": t_train, "eval": eval_res}

    if "ar_cot" in models_to_run:
        set_seed(seed)
        ar_cot = AutoregressiveTransformer(**cfg["ar"])
        n_ar = count_trainable_params(ar_cot)
        print(f"\nTraining AR-CoT ({n_ar:,d} params)...")
        t_train = train_ar(ar_cot, train_loader, device, steps, lr, mode="cot")
        eval_res = {k: eval_ar_cot(ar_cot, ldr, device) for k, ldr in eval_loaders.items()}
        results["models"]["AR-CoT"] = {"params": n_ar, "train_sec": t_train, "eval": eval_res}

    if "jepa" in models_to_run:
        set_seed(seed)
        jepa = ReasoningJEPA(**cfg["jepa"])
        n_jepa = count_trainable_params(jepa)
        print(f"\nTraining Reasoning-JEPA ({n_jepa:,d} params, ZERO pixel grads to encoder/predictor)...")
        t_train = train_jepa(jepa, train_loader, device, steps, lr)
        eval_res = {k: eval_jepa(jepa, ldr, device) for k, ldr in eval_loaders.items()}
        results["models"]["Reasoning-JEPA"] = {"params": n_jepa, "train_sec": t_train, "eval": eval_res}

    # Print summary table
    split_names = list(eval_loaders.keys())
    print(f"\n--- Exact Grid Match (%) | Scale: {scale_name.upper()} ---")
    header = f"{'Model':<16} {'Params':>9} | " + " | ".join(f"{s:>9}" for s in split_names) + " | Len8 ms"
    print(header)
    print("-" * len(header))
    for m_name, m_data in results["models"].items():
        row = f"{m_name:<16} {m_data['params']:>9,d} | "
        row += " | ".join(f"{m_data['eval'][s]['exact']:>8.1f}%" for s in split_names)
        row += f" | {m_data['eval']['OOD_Len8']['ms_per_sample']:>6.2f}"
        print(row)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scales", nargs="+", default=["tiny", "small", "medium"])
    parser.add_argument("--models", nargs="+", default=["ar_direct", "ar_cot", "jepa"])
    parser.add_argument("--train-samples", type=int, default=40000)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="results.json")
    args = parser.parse_args()

    all_results = []
    for sc in args.scales:
        res = run_scale(sc, args.train_samples, args.steps, args.batch_size, args.lr, args.seed, args.models)
        all_results.append(res)

    Path(args.out).write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved full results to {args.out}")


if __name__ == "__main__":
    main()
