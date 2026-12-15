"""
Head-to-head Multimodal Visual-Language Reasoning Experiment:
  1. Multimodal-VLM-CoT   (4.57M params, RoPE GPT + CNN patch stem, supervised CoT)
  2. MM-JEPA-P (no SADL)  (4.48M params, pure latent prototype prediction, ZERO pixel/label grads)
  3. MM-JEPA-P + SADL     (4.48M params, exact same + Junhan Sun's SADL loss on upstream H)

Evaluated on 7 splits (noisy 64x64x3 continuous RGB + natural-language instructions):
  - ID_len1-3  : seen lengths, pairs, phrasings, 1x visual noise
  - OOD_Comp   : held-out adjacent operator pairs
  - OOD_Lang   : held-out natural-language phrasings (novel word combinations)
  - OOD_Noise2x: 2x stronger lighting/color/sensor noise at test time
  - OOD_Len4   : unseen chain length 4
  - OOD_Len6   : unseen chain length 6
  - OOD_Len8   : unseen chain length 8
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from grid_world import CompositionalGridDataset, NUM_CELLS
from multimodal_world import render_grids_to_rgb, sample_text_tokens
from multimodal_jepa import MultimodalReasoningJEPA
from multimodal_vlm import MultimodalVLM
from models import count_trainable_params
from experiment import compute_grid_metrics, make_scheduler, set_seed


def build_mm_eval_splits(n_eval: int = 512, batch_size: int = 128):
    # Each entry: (loader, ood_lang, noise_scale)
    return {
        "ID_len1-3": (DataLoader(CompositionalGridDataset(n_eval, [1, 2, 3], mode="id", seed=3001), batch_size=batch_size), False, 1.0),
        "OOD_Comp": (DataLoader(CompositionalGridDataset(n_eval, [2, 3], mode="ood_comp", seed=3002), batch_size=batch_size), False, 1.0),
        "OOD_Lang": (DataLoader(CompositionalGridDataset(n_eval, [1, 2, 3], mode="id", seed=3003), batch_size=batch_size), True, 1.0),
        "OOD_Noise2x": (DataLoader(CompositionalGridDataset(n_eval, [1, 2, 3], mode="id", seed=3004), batch_size=batch_size), False, 2.0),
        "OOD_Len4": (DataLoader(CompositionalGridDataset(n_eval, [4], mode="id", seed=3005), batch_size=batch_size), False, 1.0),
        "OOD_Len6": (DataLoader(CompositionalGridDataset(n_eval, [6], mode="id", seed=3006), batch_size=batch_size), False, 1.0),
        "OOD_Len8": (DataLoader(CompositionalGridDataset(n_eval, [8], mode="id", seed=3007), batch_size=batch_size), False, 1.0),
    }


@torch.no_grad()
def eval_vlm(model: MultimodalVLM, loader: DataLoader, device: torch.device, ood_lang: bool, noise_scale: float):
    model.eval()
    all_preds, all_targets = [], []
    t0 = time.perf_counter()
    # Deterministic eval noise & phrasing seed
    torch.manual_seed(999)
    for states, ops, lengths in loader:
        states, ops, lengths = states.to(device), ops.to(device), lengths.to(device)
        rgb0 = render_grids_to_rgb(states[:, 0], noise_scale=noise_scale)
        txt = sample_text_tokens(ops, ood_lang=ood_lang)
        for L in lengths.unique().tolist():
            mask = lengths == L
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model.generate_cot(rgb0[mask], txt[mask, :L], steps=L)
            all_preds.append(pred.cpu())
            all_targets.append(states[mask, L].cpu())
    elapsed = time.perf_counter() - t0
    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)
    m = compute_grid_metrics(preds, targets)
    m["ms_per_sample"] = (elapsed / len(preds)) * 1000.0
    return m


@torch.no_grad()
def eval_mm_jepa(model: MultimodalReasoningJEPA, loader: DataLoader, device: torch.device, ood_lang: bool, noise_scale: float):
    model.eval()
    all_preds, all_targets = [], []
    t0 = time.perf_counter()
    torch.manual_seed(999)
    for states, ops, lengths in loader:
        states, ops, lengths = states.to(device), ops.to(device), lengths.to(device)
        rgb0 = render_grids_to_rgb(states[:, 0], noise_scale=noise_scale)
        txt = sample_text_tokens(ops, ood_lang=ood_lang)
        for L in lengths.unique().tolist():
            mask = lengths == L
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, _, z, _ = model.encode_rgb(rgb0[mask])
                for step in range(L):
                    z, _ = model.predict_step_text(z, txt[mask, step])
                pred = model.decode_detached(z).argmax(dim=-1)
            all_preds.append(pred.cpu())
            all_targets.append(states[mask, L].cpu())
    elapsed = time.perf_counter() - t0
    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)
    m = compute_grid_metrics(preds, targets)
    m["ms_per_sample"] = (elapsed / len(preds)) * 1000.0
    return m


def train_vlm(model: MultimodalVLM, train_loader: DataLoader, device: torch.device, steps: int, lr: float):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = make_scheduler(opt, steps)
    model.train()
    it = iter(train_loader)
    t0 = time.perf_counter()
    running = 0.0
    for step in range(1, steps + 1):
        try:
            states, ops, lengths = next(it)
        except StopIteration:
            it = iter(train_loader)
            states, ops, lengths = next(it)
        states, ops, lengths = states.to(device), ops.to(device), lengths.to(device)
        rgb0 = render_grids_to_rgb(states[:, 0], noise_scale=1.0)
        txt = sample_text_tokens(ops, ood_lang=False)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model.compute_cot_loss(rgb0, txt, states, lengths)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running += loss.item()
        if step % 1000 == 0 or step == steps:
            print(f"  [MM-VLM   ] step {step:4d}/{steps} | loss {running/min(step,1000):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
            running = 0.0
    return time.perf_counter() - t0


def train_mm_jepa(model: MultimodalReasoningJEPA, train_loader: DataLoader, device: torch.device, steps: int, lr: float, tag: str):
    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.05)
    sched = make_scheduler(opt, steps)
    model.train()
    it = iter(train_loader)
    t0 = time.perf_counter()
    acc = {"probe": 0.0, "sadl": 0.0, "Q": 0.0, "K": 0.0, "perp": 0.0}
    cnt = 0
    for step in range(1, steps + 1):
        try:
            states, ops, lengths = next(it)
        except StopIteration:
            it = iter(train_loader)
            states, ops, lengths = next(it)
        states, ops, lengths = states.to(device), ops.to(device), lengths.to(device)
        # Render EVERY frame independently with fresh continuous lighting & sensor noise!
        rgb_seq = render_grids_to_rgb(states, noise_scale=1.0)
        txt = sample_text_tokens(ops, ood_lang=False)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, info = model.compute_loss(rgb_seq, txt, states, lengths)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        model.update_ema()

        for k in acc:
            acc[k] += info[k]
        cnt += 1
        if step % 1000 == 0 or step == steps:
            print(
                f"  [{tag:<9s}] step {step:4d}/{steps} | probe {acc['probe']/cnt:.4f} | "
                f"sadl {acc['sadl']/cnt:.4f} (Q={acc['Q']/cnt:.2f} K={acc['K']/cnt:.2f}) | "
                f"perp {acc['perp']/cnt:.1f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            acc = {k: 0.0 for k in acc}
            cnt = 0
    return time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="results_multimodal.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    train_ds = CompositionalGridDataset(40000, [1, 2, 3], mode="train", seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)
    eval_splits = build_mm_eval_splits(n_eval=256, batch_size=128)
    split_names = list(eval_splits.keys())
    out_path = Path(args.out)

    results = {"steps": args.steps, "models": {}}

    def save_and_print(m_name: str):
        out_path.write_text(json.dumps(results, indent=2))
        m_data = results["models"][m_name]
        row = f"  >> {m_name:<18} | " + " | ".join(f"{s}:{m_data['eval'][s]['exact']:5.1f}%" for s in split_names)
        row += f" | Len8:{m_data['eval']['OOD_Len8']['ms_per_sample']:.2f}ms"
        print(row, flush=True)

    # 1. Multimodal-VLM-CoT (4.57M params)
    set_seed(args.seed)
    vlm = MultimodalVLM(d_model=192, n_heads=6, n_layers=10)
    n_vlm = count_trainable_params(vlm)
    print(f"\n=== 1. Training Multimodal-VLM-CoT ({n_vlm:,d} params, {args.steps} steps) ===", flush=True)
    t_vlm = train_vlm(vlm, train_loader, device, args.steps, args.lr)
    vlm_eval = {k: eval_vlm(vlm, ldr, device, ood_l, ns) for k, (ldr, ood_l, ns) in eval_splits.items()}
    results["models"]["MM-VLM-CoT"] = {"params": n_vlm, "train_sec": t_vlm, "eval": vlm_eval}
    save_and_print("MM-VLM-CoT")

    # 2. MM-JEPA-P (no SADL, 4.48M params)
    set_seed(args.seed)
    jepa_nosadl = MultimodalReasoningJEPA(d_model=192, n_heads=6, pred_layers=4, use_sadl=False)
    n_jepa = count_trainable_params(jepa_nosadl)
    print(f"\n=== 2. Training MM-JEPA-P without SADL ({n_jepa:,d} params, {args.steps} steps, ZERO pixel grads) ===", flush=True)
    t_j1 = train_mm_jepa(jepa_nosadl, train_loader, device, args.steps, args.lr, tag="JEPA-NoS")
    j1_eval = {k: eval_mm_jepa(jepa_nosadl, ldr, device, ood_l, ns) for k, (ldr, ood_l, ns) in eval_splits.items()}
    results["models"]["MM-JEPA (no SADL)"] = {"params": n_jepa, "train_sec": t_j1, "eval": j1_eval}
    save_and_print("MM-JEPA (no SADL)")

    # 3. MM-JEPA-P + SADL (4.48M params)
    set_seed(args.seed)
    jepa_sadl = MultimodalReasoningJEPA(d_model=192, n_heads=6, pred_layers=4, use_sadl=True, sadl_weight=0.5)
    print(f"\n=== 3. Training MM-JEPA-P + SADL ({n_jepa:,d} params, {args.steps} steps, ZERO pixel grads) ===", flush=True)
    t_j2 = train_mm_jepa(jepa_sadl, train_loader, device, args.steps, args.lr, tag="JEPA+SADL")
    j2_eval = {k: eval_mm_jepa(jepa_sadl, ldr, device, ood_l, ns) for k, (ldr, ood_l, ns) in eval_splits.items()}
    results["models"]["MM-JEPA + SADL"] = {"params": n_jepa, "train_sec": t_j2, "eval": j2_eval}
    save_and_print("MM-JEPA + SADL")

    # Print summary table
    print("\n=== Multimodal Visual-Language Exact Match (%) | Noisy 64x64 RGB + Text ===")
    header = f"{'Model':<18} {'Params':>9} | " + " | ".join(f"{s:>10}" for s in split_names) + " | Len8 ms"
    print(header)
    print("-" * len(header))
    for m_name, m_data in results["models"].items():
        row = f"{m_name:<18} {m_data['params']:>9,d} | "
        row += " | ".join(f"{m_data['eval'][s]['exact']:>9.1f}%" for s in split_names)
        row += f" | {m_data['eval']['OOD_Len8']['ms_per_sample']:>6.2f}"
        print(row)

    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved multimodal results to {args.out}")


if __name__ == "__main__":
    main()
