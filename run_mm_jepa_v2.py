"""
MM-JEPA-P v2 (SADL + Compositional Word-Dropout + Cross-Noise Latent Prediction).

Targets the ONLY two splits where MM-VLM-CoT still led (OOD-Lang 46.5% and OOD-Noise2x 54.3%)
using 100% self-supervised mechanisms (ZERO pixel/label/op-ID gradients into encoders or predictor,
same 4.48M params, same 40k training trajectories, same 4,000 steps):
  1. Word-dropout (p=0.25) on instruction tokens during latent rollouts -> forces per-word
     compositional language grounding instead of memorizing 3-word templates.
  2. Tuned SADL (weight=0.15) -> preserves upstream H supply K without clean-ID drag.
  3. Cross-noise student/teacher targets (student sees variable noise U[0.6, 1.8], EMA teacher
     sees standard 1.0x) -> directly suppresses visual nuisance drift in latent space.
"""

import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from grid_world import CompositionalGridDataset
from multimodal_world import VOCAB, render_grids_to_rgb, sample_text_tokens
from multimodal_jepa import MultimodalReasoningJEPA
from models import count_trainable_params
from experiment import make_scheduler, set_seed
from run_multimodal import build_mm_eval_splits, eval_mm_jepa


def apply_word_dropout(text_ids: torch.Tensor, drop_prob: float = 0.25) -> torch.Tensor:
    """
    Randomly mask individual non-pad words with probability drop_prob,
    always keeping at least 1 word per valid phrase so the instruction stays non-empty.
    """
    if drop_prob <= 0.0:
        return text_ids
    non_pad = text_ids != VOCAB.pad_id  # (..., T)
    n_words = non_pad.sum(dim=-1, keepdim=True)
    # Only drop words when phrase has >= 2 words
    rand = torch.rand(text_ids.shape, device=text_ids.device)
    drop = (rand < drop_prob) & non_pad & (n_words >= 2)
    out = torch.where(drop, torch.full_like(text_ids, VOCAB.pad_id), text_ids)
    # Safety: if all words were dropped for any valid phrase, restore original
    all_dropped = (out != VOCAB.pad_id).sum(dim=-1, keepdim=True) == 0
    return torch.where(all_dropped, text_ids, out)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 42
    steps = 4000
    lr = 6e-4
    set_seed(seed)

    train_ds = CompositionalGridDataset(40000, [1, 2, 3], mode="train", seed=seed)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)
    eval_splits = build_mm_eval_splits(n_eval=256, batch_size=128)
    split_names = list(eval_splits.keys())

    model = MultimodalReasoningJEPA(
        d_model=192, n_heads=6, pred_layers=4, use_sadl=True, sadl_weight=0.15
    ).to(device)
    n_params = count_trainable_params(model)
    print(f"=== Training MM-JEPA-P v2 (SADL + WordDrop + CrossNoise, {n_params:,d} params, {steps} steps) ===", flush=True)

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

        # Cross-noise latent prediction: student sees variable noise scale, teacher sees standard 1.0x
        noise_s = float(torch.empty(1).uniform_(0.6, 1.8).item())
        rgb_student = render_grids_to_rgb(states, noise_scale=noise_s)
        rgb_teacher = render_grids_to_rgb(states, noise_scale=1.0)
        # Replace frame 0 (and intermediate teacher-forced inputs) with student noise, targets with teacher noise
        # Build combined tensor where frame 0 is student-noisy and frames 1..L are teacher-standard
        rgb_seq = torch.cat([rgb_student[:, :1], rgb_teacher[:, 1:]], dim=1)

        txt = sample_text_tokens(ops, ood_lang=False)
        txt = apply_word_dropout(txt, drop_prob=0.25)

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
                f"  [JEPA-v2  ] step {step:4d}/{steps} | probe {acc['probe']/cnt:.4f} | "
                f"sadl {acc['sadl']/cnt:.4f} (Q={acc['Q']/cnt:.2f} K={acc['K']/cnt:.2f}) | "
                f"perp {acc['perp']/cnt:.1f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            acc = {k: 0.0 for k in acc}
            cnt = 0

    train_sec = time.perf_counter() - t0
    v2_eval = {k: eval_mm_jepa(model, ldr, device, ood_l, ns) for k, (ldr, ood_l, ns) in eval_splits.items()}

    # Merge with existing results_multimodal.json and print full 4-way comparison
    prev_path = Path("results_multimodal.json")
    results = json.loads(prev_path.read_text()) if prev_path.exists() else {"steps": steps, "models": {}}
    results["models"]["MM-JEPA v2 (Full)"] = {"params": n_params, "train_sec": train_sec, "eval": v2_eval}
    prev_path.write_text(json.dumps(results, indent=2))

    print("\n=== FULL 4-WAY MULTIMODAL SCOREBOARD | Exact Match (%) | Noisy 64x64 RGB + Text ===")
    header = f"{'Model':<19} {'Params':>9} | " + " | ".join(f"{s:>10}" for s in split_names) + " | Len8 ms"
    print(header)
    print("-" * len(header))
    for m_name, m_data in results["models"].items():
        row = f"{m_name:<19} {m_data['params']:>9,d} | "
        row += " | ".join(f"{m_data['eval'][s]['exact']:>9.1f}%" for s in split_names)
        row += f" | {m_data['eval']['OOD_Len8']['ms_per_sample']:>6.2f}"
        print(row)


if __name__ == "__main__":
    main()
