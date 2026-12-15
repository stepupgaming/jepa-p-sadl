"""
Goal-Directed Multi-Step Planning:
Given ONLY (start_grid, goal_grid) -- NO operator sequence given! --
discover a valid operator sequence (op_1, ..., op_K) that transforms
start_grid into goal_grid, verified by executing the plan in the true simulator.

Head-to-head comparison (all trained ONLY on 40k trajectories of length 1..3,
with 30% held-out adjacent operator pairs):
  1. AR-Planner (GPT + RoPE, ~3.1M params):
     [start_grid, <SEP>, goal_grid, <GO>] -> autoregressively emits op_1..op_K, <EOS>.
  2. JEPA-P + Search-Free Policy (INTACT-style, ~3.4M world model + lightweight policy):
     Encodes z_cur = E(start), z_goal = E(goal), predicts op_t = pi(z_cur, z_goal),
     rolls forward in latent space z_cur = P(z_cur, op_t) until z_cur matches z_goal.
  3. JEPA-P + Latent Beam-4 Search (System-2 latent planning, ZERO extra params):
     Expands top-4 ops from pi(z_cur, z_goal) purely inside the imagined latent world
     model P(z, op), scoring candidate states by latent similarity to z_goal.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from grid_world import (
    CompositionalGridDataset,
    NUM_CELLS,
    NUM_COLORS,
    NUM_OPS,
    apply_op,
)
from models import (
    AR_GO_TOKEN,
    AR_OP_OFFSET,
    AR_PAD_TOKEN,
    AR_SEP_TOKEN,
    AR_VOCAB_SIZE,
    AutoregressiveTransformer,
    BiDirBlock,
    SCALES,
    count_trainable_params,
)
from jepa_p import ReasoningJEPA_P
from experiment import make_scheduler, set_seed

# Add <EOS> token for AR-Planner
AR_EOS_TOKEN = AR_VOCAB_SIZE
PLAN_VOCAB_SIZE = AR_VOCAB_SIZE + 1


class ARPlanner(AutoregressiveTransformer):
    """Same RoPE GPT architecture as AR-Direct/AR-CoT, with +1 <EOS> token for planning."""

    def __init__(self, d_model: int, n_heads: int, n_layers: int, max_seq_len: int = 256):
        super().__init__(d_model, n_heads, n_layers, max_seq_len=max_seq_len)
        self.tok_emb = nn.Embedding(PLAN_VOCAB_SIZE, d_model)
        self.lm_head = nn.Linear(d_model, PLAN_VOCAB_SIZE, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    @torch.no_grad()
    def generate_plan(self, start_grid: torch.Tensor, goal_grid: torch.Tensor, max_steps: int = 6) -> list[list[int]]:
        """Greedy autoregressive generation of op sequence up to <EOS> or max_steps."""
        B = start_grid.shape[0]
        device = start_grid.device
        sep = torch.full((B, 1), AR_SEP_TOKEN, dtype=torch.long, device=device)
        go = torch.full((B, 1), AR_GO_TOKEN, dtype=torch.long, device=device)
        seq = torch.cat([start_grid, sep, goal_grid, go], dim=1)

        # Restrict generation to valid op tokens (AR_OP_OFFSET..AR_OP_OFFSET+NUM_OPS-1) + AR_EOS_TOKEN
        valid_ids = list(range(AR_OP_OFFSET, AR_OP_OFFSET + NUM_OPS)) + [AR_EOS_TOKEN]
        valid_t = torch.tensor(valid_ids, device=device)

        plans = [[] for _ in range(B)]
        done = [False] * B

        for _ in range(max_steps + 1):
            logits = self.forward(seq)[:, -1, :][:, valid_t]
            choice_idx = logits.argmax(dim=-1)
            tok = valid_t[choice_idx]
            seq = torch.cat([seq, tok.unsqueeze(1)], dim=1)
            tok_list = tok.tolist()
            for i, t in enumerate(tok_list):
                if not done[i]:
                    if t == AR_EOS_TOKEN or len(plans[i]) >= max_steps:
                        done[i] = True
                    else:
                        plans[i].append(t - AR_OP_OFFSET)
            if all(done):
                break
        return plans


def build_ar_plan_batch(states: torch.Tensor, ops: torch.Tensor, lengths: torch.Tensor):
    """
    [start_grid (64), <SEP>, goal_grid (64), <GO>, op_1..op_L, <EOS>]
    Supervises ONLY op_1..op_L, <EOS>.
    """
    states_c = states.cpu()
    ops_c = ops.cpu()
    lengths_c = lengths.cpu()
    B = states_c.shape[0]
    max_L = int(lengths_c.max().item())
    seq_len = NUM_CELLS + 1 + NUM_CELLS + 1 + max_L + 1

    full = torch.full((B, seq_len), AR_PAD_TOKEN, dtype=torch.long)
    targets = torch.full((B, seq_len), -100, dtype=torch.long)

    full[:, :NUM_CELLS] = states_c[:, 0]
    full[:, NUM_CELLS] = AR_SEP_TOKEN
    full[:, NUM_CELLS + 1 + NUM_CELLS] = AR_GO_TOKEN

    for i in range(B):
        L = int(lengths_c[i].item())
        full[i, NUM_CELLS + 1 : NUM_CELLS + 1 + NUM_CELLS] = states_c[i, L]
        pos = NUM_CELLS + 1 + NUM_CELLS + 1
        full[i, pos : pos + L] = ops_c[i, :L] + AR_OP_OFFSET
        full[i, pos + L] = AR_EOS_TOKEN
        targets[i, pos : pos + L] = ops_c[i, :L] + AR_OP_OFFSET
        targets[i, pos + L] = AR_EOS_TOKEN

    return full[:, :-1].to(states.device, non_blocking=True), targets[:, 1:].to(states.device, non_blocking=True)


class LatentPolicyHead(nn.Module):
    """
    Search-free goal-conditioned latent policy pi(z_cur, z_goal) -> logits over NUM_OPS + STOP.
    Operates purely on frozen JEPA-P latent grids (B, 64, D).
    """

    def __init__(self, d_model: int, n_heads: int = 6, n_layers: int = 2):
        super().__init__()
        self.proj_in = nn.Linear(d_model * 3, d_model)
        self.row_emb = nn.Embedding(8, d_model)
        self.col_emb = nn.Embedding(8, d_model)
        rows = torch.arange(8).repeat_interleave(8)
        cols = torch.arange(8).repeat(8)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("cols", cols, persistent=False)
        self.blocks = nn.ModuleList([BiDirBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        # Predicts next operator (0..11) or STOP (12)
        self.head = nn.Linear(d_model, NUM_OPS + 1)

    def forward(self, z_cur: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        # Combine current latent, goal latent, and latent difference (intent vector!)
        pos = self.row_emb(self.rows) + self.col_emb(self.cols)
        h = self.proj_in(torch.cat([z_cur, z_goal, z_goal - z_cur], dim=-1)) + pos.unsqueeze(0)
        for blk in self.blocks:
            h = blk(h)
        pooled = self.norm(h).mean(dim=1)
        return self.head(pooled)


def verify_plans(start_grids: np.ndarray, goal_grids: np.ndarray, plans: list[list[int]]) -> dict[str, float]:
    """Execute each predicted plan in the true 2D simulator and check exact goal match."""
    n = len(plans)
    exact_hits = 0
    cell_accs = []
    for i in range(n):
        cur = start_grids[i].reshape(8, 8).copy()
        for op in plans[i]:
            cur = apply_op(cur, op)
        goal = goal_grids[i].reshape(8, 8)
        if np.array_equal(cur, goal):
            exact_hits += 1
        cell_accs.append((cur == goal).mean())
    return {
        "goal_reached": (exact_hits / n) * 100.0,
        "cell_acc": float(np.mean(cell_accs)) * 100.0,
        "avg_plan_len": float(np.mean([len(p) for p in plans])),
    }


def proto_energy(pred_logits: torch.Tensor, target_probs: torch.Tensor, temp_s: float = 0.1) -> torch.Tensor:
    """
    Exact JEPA-P energy function: cross-entropy between predictor prototype logits
    and centered, sharpened EMA target_encoder prototype probabilities of the goal.
    Matches the exact objective ReasoningJEPA_P was trained on (zero offset mismatch).
    """
    log_p_s = F.log_softmax(pred_logits.float() / temp_s, dim=-1)
    return -(target_probs.float() * log_p_s).sum(dim=-1).mean(dim=-1)


@torch.no_grad()
def eval_ar_planner(model: ARPlanner, loader: DataLoader, device: torch.device, max_steps: int):
    model.eval()
    all_starts, all_goals, all_plans = [], [], []
    t0 = time.perf_counter()
    for states, ops, lengths in loader:
        states, lengths = states.to(device), lengths.to(device)
        B = states.shape[0]
        starts = states[:, 0]
        goals = states[torch.arange(B, device=device), lengths]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            plans = model.generate_plan(starts, goals, max_steps=max_steps)
        all_starts.append(starts.cpu().numpy())
        all_goals.append(goals.cpu().numpy())
        all_plans.extend(plans)
    elapsed = time.perf_counter() - t0
    m = verify_plans(np.concatenate(all_starts), np.concatenate(all_goals), all_plans)
    m["ms_per_sample"] = (elapsed / len(all_plans)) * 1000.0
    return m


@torch.no_grad()
def eval_jepa_greedy(
    jepa: ReasoningJEPA_P,
    policy: LatentPolicyHead,
    loader: DataLoader,
    device: torch.device,
    max_steps: int,
):
    """Search-free latent planning (INTACT-style): roll z_cur forward using pi(z_cur, z_goal)."""
    jepa.eval()
    policy.eval()
    all_starts, all_goals, all_plans = [], [], []
    t0 = time.perf_counter()

    for states, ops, lengths in loader:
        states, lengths = states.to(device), lengths.to(device)
        B = states.shape[0]
        starts = states[:, 0]
        goals = states[torch.arange(B, device=device), lengths]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_cur, log_cur = jepa.encode_snapped(starts)
            z_goal, log_goal = jepa.encode_snapped(goals)

            plans = [[] for _ in range(B)]
            done = [False] * B
            for _ in range(max_steps):
                logits = policy(z_cur, z_goal)
                acts = logits.argmax(dim=-1).tolist()

                op_batch = torch.zeros(B, dtype=torch.long, device=device)
                for i in range(B):
                    if not done[i]:
                        if acts[i] == NUM_OPS:
                            done[i] = True
                        else:
                            plans[i].append(acts[i])
                            op_batch[i] = acts[i]
                if all(done):
                    break
                z_next, _ = jepa.predict_step(z_cur, op_batch)
                mask = torch.tensor([not d for d in done], device=device).view(B, 1, 1)
                z_cur = torch.where(mask, z_next, z_cur)

        all_starts.append(starts.cpu().numpy())
        all_goals.append(goals.cpu().numpy())
        all_plans.extend(plans)

    elapsed = time.perf_counter() - t0
    m = verify_plans(np.concatenate(all_starts), np.concatenate(all_goals), all_plans)
    m["ms_per_sample"] = (elapsed / len(all_plans)) * 1000.0
    return m


@torch.no_grad()
def eval_jepa_beam(
    jepa: ReasoningJEPA_P,
    policy: LatentPolicyHead,
    loader: DataLoader,
    device: torch.device,
    max_steps: int,
    beam_width: int = 4,
):
    """
    System-2 Latent Beam Search:
    Expands top-k candidate operators proposed by policy purely inside the imagined
    JEPA-P latent world model, scoring every imagined state by latent prototype
    distance to z_goal. ZERO simulator calls during planning!
    """
    jepa.eval()
    policy.eval()
    all_starts, all_goals, all_plans = [], [], []
    t0 = time.perf_counter()

    for states, ops, lengths in loader:
        states, lengths = states.to(device), lengths.to(device)
        B = states.shape[0]
        starts = states[:, 0]
        goals = states[torch.arange(B, device=device), lengths]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z0, log0 = jepa.encode_snapped(starts)       # (B, 64, D), (B, 64, K)
            z_goal, _ = jepa.encode_snapped(goals)
            # Centered, sharpened target prototype distribution for the goal (exact JEPA-P target space)
            _, t_log_goal = jepa.target_encoder(goals)
            t_probs_goal = F.softmax((t_log_goal - jepa.center) / jepa.temp_t, dim=-1)

            D = z0.shape[-1]
            beam_z = z0.unsqueeze(1)  # (B, 1, 64, D)
            beam_paths = [[[]] for _ in range(B)]
            stop0 = F.softmax(policy(z0, z_goal).float(), dim=-1)[:, NUM_OPS]
            best_score = (proto_energy(log0, t_probs_goal, jepa.temp_s) - 0.5 * stop0).tolist()
            best_plan = [[] for _ in range(B)]

            for step in range(max_steps):
                cur_K = beam_z.shape[1]
                z_flat = beam_z.reshape(B * cur_K, NUM_CELLS, D)
                zg_flat = z_goal.unsqueeze(1).expand(B, cur_K, NUM_CELLS, D).reshape(B * cur_K, NUM_CELLS, D)

                pol_logits = policy(z_flat, zg_flat)[:, :NUM_OPS]  # (B*cur_K, NUM_OPS)
                top_ops = pol_logits.topk(beam_width, dim=-1).indices  # (B*cur_K, beam_width)

                z_exp = z_flat.unsqueeze(1).expand(B * cur_K, beam_width, NUM_CELLS, D).reshape(-1, NUM_CELLS, D)
                op_exp = top_ops.reshape(-1)
                z_next_exp, log_next_exp = jepa.predict_step(z_exp, op_exp)

                # Score imagined states by exact JEPA-P prototype energy + learned STOP verifier
                tp_exp = t_probs_goal.unsqueeze(1).expand(B, cur_K * beam_width, NUM_CELLS, jepa.num_prototypes).reshape(
                    -1, NUM_CELLS, jepa.num_prototypes
                )
                energies = proto_energy(log_next_exp, tp_exp, jepa.temp_s).reshape(B, cur_K * beam_width)

                zg_exp = z_goal.unsqueeze(1).expand(B, cur_K * beam_width, NUM_CELLS, D).reshape(-1, NUM_CELLS, D)
                stop_probs = F.softmax(policy(z_next_exp, zg_exp).float(), dim=-1)[:, NUM_OPS].reshape(B, cur_K * beam_width)

                # Lower combined score = closer to goal in latent space
                scores = energies - 0.5 * stop_probs
                z_next_cand = z_next_exp.reshape(B, cur_K * beam_width, NUM_CELLS, D)
                top_ops_b = top_ops.reshape(B, cur_K, beam_width).tolist()

                top_cands = scores.topk(beam_width, dim=-1, largest=False)
                cand_scores = top_cands.values.tolist()
                cand_idxs = top_cands.indices

                gather_idx = cand_idxs.unsqueeze(-1).unsqueeze(-1).expand(B, beam_width, NUM_CELLS, D)
                beam_z = torch.gather(z_next_cand, 1, gather_idx)

                new_paths = []
                idx_list = cand_idxs.tolist()
                for i in range(B):
                    paths_i = []
                    for r, c_idx in enumerate(idx_list[i]):
                        parent_k = c_idx // beam_width
                        op_rank = c_idx % beam_width
                        op_id = top_ops_b[i][parent_k][op_rank]
                        p = beam_paths[i][parent_k] + [op_id]
                        paths_i.append(p)
                        if cand_scores[i][r] < best_score[i]:
                            best_score[i] = cand_scores[i][r]
                            best_plan[i] = p
                    new_paths.append(paths_i)
                beam_paths = new_paths

        all_starts.append(starts.cpu().numpy())
        all_goals.append(goals.cpu().numpy())
        all_plans.extend(best_plan)

    elapsed = time.perf_counter() - t0
    m = verify_plans(np.concatenate(all_starts), np.concatenate(all_goals), all_plans)
    m["ms_per_sample"] = (elapsed / len(all_plans)) * 1000.0
    return m


def train_ar_planner(model: ARPlanner, train_loader: DataLoader, device: torch.device, steps: int, lr: float):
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
        inp, tgt = build_ar_plan_batch(states, ops, lengths)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inp)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running += loss.item()
        if step % 1000 == 0 or step == steps:
            print(f"  [AR-Plan  ] step {step:4d}/{steps} | loss {running/min(step,1000):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
            running = 0.0
    return time.perf_counter() - t0


def train_jepa_world_model(model: ReasoningJEPA_P, train_loader: DataLoader, device: torch.device, steps: int, lr: float):
    model.to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.05)
    sched = make_scheduler(opt, steps)
    model.train()
    it = iter(train_loader)
    t0 = time.perf_counter()
    p_acc, cnt = 0.0, 0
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
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        model.update_ema()
        p_acc += info["probe"]
        cnt += 1
        if step % 1000 == 0 or step == steps:
            print(f"  [JEPA-WM  ] step {step:4d}/{steps} | probe {p_acc/cnt:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
            p_acc, cnt = 0.0, 0
    return time.perf_counter() - t0


def train_latent_policy(
    jepa: ReasoningJEPA_P,
    policy: LatentPolicyHead,
    train_loader: DataLoader,
    device: torch.device,
    steps: int,
    lr: float,
):
    """
    Train search-free policy pi(z_cur, z_goal) -> next op (or STOP) on FROZEN JEPA-P.
    Supervises every sub-trajectory (z_t, z_goal) -> op_{t+1} plus (z_goal, z_goal) -> STOP.
    """
    jepa.eval()
    for p in jepa.parameters():
        p.requires_grad = False
    policy.to(device)
    policy.train()

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.05)
    sched = make_scheduler(opt, steps)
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
        B, max_Lp1, _ = states.shape
        max_L = max_Lp1 - 1

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Encode all trajectory states with frozen JEPA-P
            z_all, _ = jepa.encode_snapped(states.reshape(B * max_Lp1, NUM_CELLS))
            z_all = z_all.reshape(B, max_Lp1, NUM_CELLS, jepa.d_model)
            z_goal = z_all[torch.arange(B, device=device), lengths]  # (B, 64, D)

        opt.zero_grad(set_to_none=True)
        losses = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for t in range(max_L):
                valid = lengths > t
                if not valid.any():
                    break
                logits = policy(z_all[valid, t], z_goal[valid])
                losses.append(F.cross_entropy(logits, ops[valid, t]))
            # STOP supervision when z_cur == z_goal
            stop_logits = policy(z_goal, z_goal)
            stop_tgt = torch.full((B,), NUM_OPS, dtype=torch.long, device=device)
            losses.append(0.5 * F.cross_entropy(stop_logits, stop_tgt))
            loss = sum(losses) / len(losses)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()
        running += loss.item()
        if step % 500 == 0 or step == steps:
            print(f"  [LatPolicy] step {step:4d}/{steps} | loss {running/min(step,500):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
            running = 0.0
    return time.perf_counter() - t0


def build_plan_eval_loaders(n_eval: int = 512, batch_size: int = 128):
    splits = {
        "ID_len1-3": (CompositionalGridDataset(n_eval, [1, 2, 3], mode="id", seed=2001), 4),
        "OOD_Comp": (CompositionalGridDataset(n_eval, [2, 3], mode="ood_comp", seed=2002), 4),
        "OOD_Len4": (CompositionalGridDataset(n_eval, [4], mode="id", seed=2003), 5),
        "OOD_Len5": (CompositionalGridDataset(n_eval, [5], mode="id", seed=2004), 6),
        "OOD_Both4": (CompositionalGridDataset(n_eval, [4], mode="ood_comp", seed=2005), 5),
    }
    return {k: (DataLoader(ds, batch_size=batch_size, shuffle=False), ms) for k, (ds, ms) in splits.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=str, default="small", choices=["tiny", "small"])
    parser.add_argument("--wm-steps", type=int, default=4000)
    parser.add_argument("--ar-steps", type=int, default=4000)
    parser.add_argument("--policy-steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-ar", action="store_true")
    parser.add_argument("--out", type=str, default="results_planning.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    train_ds = CompositionalGridDataset(40000, [1, 2, 3], mode="train", seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True)
    eval_loaders = build_plan_eval_loaders(n_eval=512, batch_size=64)

    cfg = SCALES[args.scale]
    results = {"scale": args.scale, "models": {}}

    # 1. AR-Planner
    if not args.skip_ar:
        set_seed(args.seed)
        ar_plan = ARPlanner(**cfg["ar"])
        n_ar = count_trainable_params(ar_plan)
        print(f"\n=== 1. Training AR-Planner ({n_ar:,d} params, {args.ar_steps} steps) ===")
        t_ar = train_ar_planner(ar_plan, train_loader, device, args.ar_steps, args.lr)
        ar_eval = {k: eval_ar_planner(ar_plan, ldr, device, max_steps=ms) for k, (ldr, ms) in eval_loaders.items()}
        results["models"]["AR-Planner"] = {"params": n_ar, "train_sec": t_ar, "eval": ar_eval}

    # 2. Reasoning-JEPA-P World Model (unsupervised latent prediction)
    set_seed(args.seed)
    jepa = ReasoningJEPA_P(
        d_model=cfg["jepa"]["d_model"],
        n_heads=cfg["jepa"]["n_heads"],
        pred_layers=cfg["jepa"]["pred_layers"],
        num_prototypes=32,
    )
    n_jepa = count_trainable_params(jepa)
    print(f"\n=== 2. Training Reasoning-JEPA-P World Model ({n_jepa:,d} params, {args.wm_steps} steps) ===")
    t_wm = train_jepa_world_model(jepa, train_loader, device, args.wm_steps, args.lr)

    # 3. Search-Free Latent Policy on FROZEN JEPA-P
    set_seed(args.seed)
    policy = LatentPolicyHead(d_model=cfg["jepa"]["d_model"], n_heads=cfg["jepa"]["n_heads"], n_layers=2)
    n_pol = count_trainable_params(policy)
    print(f"\n=== 3. Training Latent Policy on Frozen JEPA-P ({n_pol:,d} params, {args.policy_steps} steps) ===")
    t_pol = train_latent_policy(jepa, policy, train_loader, device, args.policy_steps, args.lr)

    greedy_eval = {k: eval_jepa_greedy(jepa, policy, ldr, device, max_steps=ms) for k, (ldr, ms) in eval_loaders.items()}
    beam_eval = {k: eval_jepa_beam(jepa, policy, ldr, device, max_steps=ms, beam_width=4) for k, (ldr, ms) in eval_loaders.items()}

    results["models"]["JEPA-P Greedy"] = {"params": n_jepa + n_pol, "train_sec": t_wm + t_pol, "eval": greedy_eval}
    results["models"]["JEPA-P Beam-4"] = {"params": n_jepa + n_pol, "train_sec": t_wm + t_pol, "eval": beam_eval}

    split_names = list(eval_loaders.keys())
    print(f"\n=== Goal-Reached Exact Match (%) | Scale: {args.scale.upper()} ===")
    header = f"{'Model':<16} {'Params':>9} | " + " | ".join(f"{s:>9}" for s in split_names) + " | Len5 ms"
    print(header)
    print("-" * len(header))
    for m_name, m_data in results["models"].items():
        row = f"{m_name:<16} {m_data['params']:>9,d} | "
        row += " | ".join(f"{m_data['eval'][s]['goal_reached']:>8.1f}%" for s in split_names)
        row += f" | {m_data['eval']['OOD_Len5']['ms_per_sample']:>6.2f}"
        print(row)

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nSaved planning results to {args.out}")


if __name__ == "__main__":
    main()
