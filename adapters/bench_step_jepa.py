"""Controlled Shootout: StepJEPA (jepa_core/step_jepa.py) vs Explicit CoT vs Direct Answer.

Task: Multi-step symbolic modular arithmetic chains (mod 23, atomic number/var tokens, iGSM-small style).
  - Train depths: 2, 3, 4, 5 steps (16,000 Python-verified problems).
  - ID Test:      3, 4, 5 steps (120 unseen problems).
  - OOD Test:     7, 8 steps (120 strictly deeper unseen problems).

Tests:
  1. In-distribution (3-5 step) and OOD deeper (7-8 step) exact accuracy.
  2. Dynamic halting (avg latent steps taken at depth 3, 4, 5 vs 7, 8).
  3. Forward-pass & wall-clock speedup vs Explicit CoT.
  4. On-demand latent thought decoding (translating silent z_t back to readable steps).
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jepa_core.step_jepa import CausalLMBackbone, StepJEPAAdapter


# ---------------------------------------------------------------------------
# 1. Atomic Symbol Tokenizer (numbers 0..22, vars v0..v9, ops)
# ---------------------------------------------------------------------------

MOD = 23
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

TOKENS = (
    [str(i) for i in range(MOD)]
    + [f"v{i}" for i in range(10)]
    + ["=", "+", "-", ";", "?", ">"]
)
STOI = {tok: i + 3 for i, tok in enumerate(TOKENS)}
ITOS = {i + 3: tok for i, tok in enumerate(TOKENS)}
ITOS[PAD_ID] = ""
ITOS[BOS_ID] = ""
ITOS[EOS_ID] = ""
VOCAB_SIZE = len(TOKENS) + 3


def encode_toks(toks: list[str], add_eos: bool = False) -> list[int]:
    ids = [STOI[t] for t in toks]
    if add_eos:
        ids.append(EOS_ID)
    return ids


def decode_ids(ids: list[int]) -> str:
    out = []
    for i in ids:
        if i == EOS_ID:
            break
        if i >= 3:
            out.append(ITOS[i])
    return "".join(out)


def make_problem(depth: int, rng: random.Random) -> dict:
    """Atomic-token modular arithmetic chain (mod 23).
    Prompt tokens: ['v0', '=', '14', ';', 'v1', '=', 'v0', '+', '7', ..., '?', 'v3', '>']
    Step tokens:   [['v1', '=', '21'], ['v2', '=', '18'], ['v3', '=', '4']]
    Answer tokens: ['4']
    """
    vals = [rng.randint(0, MOD - 1)]
    p_toks = ["v0", "=", str(vals[0])]
    step_toks = []
    cot_toks = []
    for t in range(1, depth + 1):
        op = rng.choice(["+", "-"])
        c = rng.randint(1, 11)
        nv = (vals[-1] + c) % MOD if op == "+" else (vals[-1] - c) % MOD
        vals.append(nv)
        p_toks += [";", f"v{t}", "=", f"v{t-1}", op, str(c)]
        st = [f"v{t}", "=", str(nv)]
        step_toks.append(st)
        if t > 1:
            cot_toks.append(";")
        cot_toks += st
    p_toks += ["?", f"v{depth}", ">"]
    ans_toks = [str(vals[-1])]
    cot_toks += [">"] + ans_toks
    return {
        "depth": depth,
        "prompt": p_toks,
        "steps": step_toks,
        "answer": ans_toks,
        "cot": cot_toks,
        "answer_str": str(vals[-1]),
    }


def pad_batch(seqs: list[list[int]], pad_val: int = PAD_ID) -> torch.Tensor:
    mx = max(len(s) for s in seqs)
    return torch.tensor([s + [pad_val] * (mx - len(s)) for s in seqs], dtype=torch.long)


# ---------------------------------------------------------------------------
# 2. Training Helpers
# ---------------------------------------------------------------------------

def train_ar_lm(
    model: CausalLMBackbone,
    dataset: list[dict],
    target_key: str,
    device: torch.device,
    epochs: int = 24,
    batch_size: int = 128,
    lr: float = 1.5e-3,
) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * (len(dataset) // batch_size + 1))
    t0 = time.perf_counter()
    model.train()

    pairs = [(encode_toks(ex["prompt"]), encode_toks(ex[target_key], add_eos=True)) for ex in dataset]
    for _ in range(epochs):
        random.shuffle(pairs)
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i : i + batch_size]
            x = pad_batch([p + t for p, t in chunk]).to(device)
            targets = x[:, 1:].clone()
            for b, (p, _) in enumerate(chunk):
                targets[b, : len(p) - 1] = PAD_ID

            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=PAD_ID)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    return time.perf_counter() - t0


def train_step_jepa(
    adapter: StepJEPAAdapter,
    dataset: list[dict],
    device: torch.device,
    epochs: int = 24,
    batch_size: int = 128,
    lr: float = 1.5e-3,
) -> float:
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=0.01)
    by_depth: dict[int, list[dict]] = {}
    for ex in dataset:
        by_depth.setdefault(ex["depth"], []).append(ex)

    steps_per_ep = sum(max(1, len(v) // batch_size) for v in by_depth.values())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep)
    t0 = time.perf_counter()
    adapter.train()

    for ep in range(epochs):
        batches = []
        for d, items in by_depth.items():
            random.shuffle(items)
            for i in range(0, len(items), batch_size):
                if i + 32 <= len(items):
                    batches.append((d, items[i : i + batch_size]))
        random.shuffle(batches)

        for depth, chunk in batches:
            B = len(chunk)
            prompt_ids = pad_batch([encode_toks(ex["prompt"]) for ex in chunk]).to(device)
            ans_ids = pad_batch([encode_toks(ex["answer"], add_eos=True) for ex in chunk]).to(device)
            step_tok_list = [
                pad_batch([encode_toks(ex["steps"][t], add_eos=True) for ex in chunk]).to(device)
                for t in range(depth)
            ]

            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                # Batch-encode all depth*B steps in ONE single transformer call!
                all_st = torch.cat(step_tok_list, dim=0)  # [depth*B, L_s]
                z_gt_all = adapter.encode_step(all_st, pad_id=PAD_ID)  # [depth*B, K, D]
                z_gt_list = list(z_gt_all.split(B, dim=0))

                # 3-epoch encoder/decoder warmup so z_gt is 100% lossless before free rollouts!
                use_pred = (ep >= 6) and (random.random() < 0.70)
                prefix = adapter.backbone.embed_tokens(prompt_ids)
                z_hat_list = []
                l_jepa = 0.0
                l_done = 0.0
                for t in range(depth):
                    z_hat_t, halt_logit = adapter.predict_next_step(prefix, step_idx=t)
                    z_hat_list.append(z_hat_t)
                    l_jepa = l_jepa + F.smooth_l1_loss(z_hat_t, z_gt_list[t].detach(), beta=0.2)
                    done_tgt = torch.full((B,), 1.0 if t == depth - 1 else 0.0, device=device)
                    l_done = l_done + F.binary_cross_entropy_with_logits(halt_logit, done_tgt)
                    z_next = z_hat_t if use_pred else z_gt_list[t].detach()
                    prefix = torch.cat([prefix, adapter.project_latent(z_next)], dim=1)

                l_jepa = l_jepa / depth
                l_done = l_done / depth

                # Batched on-demand step decoder grounding (strong on both z_gt and z_hat!)
                z_hat_all = torch.cat(z_hat_list, dim=0)
                l_dec_gt = adapter.decode_step_loss(z_gt_all, all_st, pad_id=PAD_ID)
                l_dec_hat = adapter.decode_step_loss(z_hat_all, all_st, pad_id=PAD_ID)
                l_dec = l_dec_gt + l_dec_hat

                # SIGReg anti-collapse (normalized by batch size)
                l_sig = 0.5 * (
                    adapter.sigreg(z_gt_all.reshape(depth * B, -1))
                    + adapter.sigreg(z_hat_all.reshape(depth * B, -1))
                ) / float(depth * B)

                # Answer readout R(x, z_chain) -> y (warmup on z_gt, then z_hat!)
                z_chain = torch.cat(z_gt_list if ep < 3 else z_hat_list, dim=1)
                l_ans = adapter.readout_answer_loss(prompt_ids, z_chain, ans_ids, pad_id=PAD_ID)

                if ep < 3:
                    loss = 3.0 * l_dec_gt + 2.0 * l_ans + 0.5 * l_jepa + 0.3 * l_sig + 1.0 * l_done
                else:
                    loss = 2.0 * l_jepa + 0.3 * l_sig + 2.5 * l_dec + 1.0 * l_done + 2.5 * l_ans

            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
            sched.step()

        if (ep + 1) % 6 == 0:
            print(
                f"  [StepJEPA ep {ep+1:2d}/{epochs}] jepa={l_jepa.item():.3f} sig={l_sig.item():.2f} "
                f"dec={l_dec.item():.3f} done={l_done.item():.3f} ans={l_ans.item():.3f}"
            )
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# 3. Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_ar_model(model: CausalLMBackbone, items: list[dict], is_cot: bool, device: torch.device) -> dict:
    model.eval()
    correct = 0
    total_passes = 0
    t0 = time.perf_counter()
    max_new = 48 if is_cot else 4

    for ex in items:
        p = torch.tensor([encode_toks(ex["prompt"])], dtype=torch.long, device=device)
        out_ids, passes = model.generate(p, max_new_tokens=max_new, eos_id=EOS_ID)
        total_passes += passes
        gen = decode_ids(out_ids[0, p.shape[1] :].tolist())
        pred_ans = gen.split(">")[-1].strip() if is_cot else gen.strip()
        if pred_ans == ex["answer_str"]:
            correct += 1

    ms = (time.perf_counter() - t0) * 1000.0 / len(items)
    return {"acc": 100.0 * correct / len(items), "avg_passes": total_passes / len(items), "ms": ms}


@torch.no_grad()
def eval_step_jepa(adapter: StepJEPAAdapter, items: list[dict], device: torch.device, max_steps: int = 10) -> dict:
    adapter.eval()
    correct = 0
    total_passes = 0
    steps_by_depth: dict[int, list[int]] = {}
    t0 = time.perf_counter()

    for ex in items:
        p = torch.tensor([encode_toks(ex["prompt"])], dtype=torch.long, device=device)
        res = adapter.infer(p, max_steps=max_steps, max_ans_tokens=4, eos_id=EOS_ID, halt_thresh=0.5)
        pred_ans = decode_ids(res["ans_tokens"][0]).strip()
        if pred_ans == ex["answer_str"]:
            correct += 1
        total_passes += res["forward_passes"]
        steps_by_depth.setdefault(ex["depth"], []).append(int(res["steps_taken"][0].item()))

    ms = (time.perf_counter() - t0) * 1000.0 / len(items)
    avg_steps = {d: round(sum(v) / len(v), 2) for d, v in sorted(steps_by_depth.items())}
    return {"acc": 100.0 * correct / len(items), "avg_passes": total_passes / len(items), "ms": ms, "avg_steps": avg_steps}


def main() -> None:
    torch.manual_seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== StepJEPA vs Explicit CoT vs Direct Answer Shootout ({device}) ===")

    rng = random.Random(1234)
    train_data = [make_problem(d, rng) for d in (2, 3, 4, 5) for _ in range(4000)]  # 16,000 train
    id_test = [make_problem(d, rng) for d in (3, 4, 5) for _ in range(40)]         # 120 ID test
    ood_test = [make_problem(d, rng) for d in (7, 8) for _ in range(60)]           # 120 OOD deeper test

    cfg = dict(vocab_size=VOCAB_SIZE, d_model=192, n_layers=4, n_heads=6, max_seq_len=256)
    base_params = sum(p.numel() for p in CausalLMBackbone(**cfg).parameters())
    print(f"Matched Backbone: {base_params/1e6:.2f}M params | Atomic Tokens (vocab={VOCAB_SIZE}) | Train: 16,000 (depth 2-5, mod 23)\n")

    print("[1/3] Training Direct Answer baseline (No CoT)...")
    m_direct = CausalLMBackbone(**cfg).to(device)
    t_dir = train_ar_lm(m_direct, train_data, "answer", device=device, epochs=24)
    res_dir_id = eval_ar_model(m_direct, id_test, is_cot=False, device=device)
    res_dir_ood = eval_ar_model(m_direct, ood_test, is_cot=False, device=device)
    print(f"  Direct ({t_dir:.1f}s) | ID(3-5): {res_dir_id['acc']:5.1f}% | OOD(7-8): {res_dir_ood['acc']:5.1f}%")

    print("\n[2/3] Training Explicit CoT baseline (Standard LLM)...")
    m_cot = CausalLMBackbone(**cfg).to(device)
    t_cot = train_ar_lm(m_cot, train_data, "cot", device=device, epochs=24)
    res_cot_id = eval_ar_model(m_cot, id_test, is_cot=True, device=device)
    res_cot_ood = eval_ar_model(m_cot, ood_test, is_cot=True, device=device)
    print(
        f"  Explicit CoT ({t_cot:.1f}s) | ID(3-5): {res_cot_id['acc']:5.1f}% ({res_cot_id['avg_passes']:.1f} passes) | "
        f"OOD(7-8): {res_cot_ood['acc']:5.1f}% ({res_cot_ood['avg_passes']:.1f} passes, {res_cot_ood['ms']:.1f} ms)"
    )

    print("\n[3/3] Adapting Explicit CoT backbone with StepJEPA (<5% extra params, K=2, M=2, SIGReg, dynamic halting)...")
    sj_backbone = CausalLMBackbone(**cfg).to(device)
    sj_backbone.load_state_dict(m_cot.state_dict())  # Adapt pretrained/CoT backbone just like StepJEPA paper!
    adapter = StepJEPAAdapter(sj_backbone, num_slots=2, refine_passes=2).to(device)
    print(f"  Adapter overhead: +{adapter.adapter_param_ratio()*100:.2f}% extra params")
    t_sj = train_step_jepa(adapter, train_data, device=device, epochs=24, lr=1.0e-3)
    res_sj_id = eval_step_jepa(adapter, id_test, device=device, max_steps=10)
    res_sj_ood = eval_step_jepa(adapter, ood_test, device=device, max_steps=10)

    print("\n================ FINAL BENCHMARK (RTX 5060 Ti) ================")
    print(f"  Direct Answer (0 CoT) | ID(3-5): {res_dir_id['acc']:5.1f}% | OOD(7-8): {res_dir_ood['acc']:5.1f}% | {res_dir_ood['avg_passes']:4.1f} passes | {res_dir_ood['ms']:5.1f} ms")
    print(f"  Explicit CoT (LLM)    | ID(3-5): {res_cot_id['acc']:5.1f}% | OOD(7-8): {res_cot_ood['acc']:5.1f}% | {res_cot_ood['avg_passes']:4.1f} passes | {res_cot_ood['ms']:5.1f} ms")
    print(f"  StepJEPA (0 CoT toks) | ID(3-5): {res_sj_id['acc']:5.1f}% | OOD(7-8): {res_sj_ood['acc']:5.1f}% | {res_sj_ood['avg_passes']:4.1f} passes | {res_sj_ood['ms']:5.1f} ms")
    print(f"  StepJEPA Dynamic Halting (avg steps taken by depth): ID={res_sj_id['avg_steps']} | OOD={res_sj_ood['avg_steps']}")
    speedup = res_cot_ood["avg_passes"] / max(res_sj_ood["avg_passes"], 1e-6)
    print(f"  Forward-pass speedup on OOD(7-8) vs Explicit CoT: {speedup:.2f}x")

    print("\n--- On-Demand Latent Thought Decoding (Unseen 8-Step Problem) ---")
    ex8 = [e for e in ood_test if e["depth"] == 8][0]
    p8 = torch.tensor([encode_toks(ex8["prompt"])], dtype=torch.long, device=device)
    out8 = adapter.infer(p8, max_steps=10, max_ans_tokens=4, eos_id=EOS_ID)
    print(f"  Prompt:      {''.join(ex8['prompt'])}")
    print(f"  True Steps:  {[''.join(s) for s in ex8['steps']]}  -> Answer: {ex8['answer_str']}")
    t_taken = int(out8["steps_taken"][0].item())
    dec_steps = [
        decode_ids(adapter.decode_step_tokens(out8["z_list"][s_i], max_len=6, eos_id=EOS_ID)[0].tolist())
        for s_i in range(t_taken)
    ]
    print(f"  StepJEPA ({t_taken} silent steps, decoded on demand): {dec_steps}  -> Pred Answer: {decode_ids(out8['ans_tokens'][0])}")


if __name__ == "__main__":
    main()
