"""
jepa_core.planners: System-2 Latent-Space Planners for PrototypeJEPAWorldModel.

1. LatentBeamPlanner:
   Discrete / hybrid action lookahead search purely inside a frozen JEPA world model
   using aligned prototype energy + optional policy STOP verifier (zero simulator calls).

2. NeDOLatentOptimizer:
   Learned iterative energy-minimization solver inspired by NeDO (Neural Deformable Optimizer,
   Zhou et al. / NVIDIA). Given a continuous action or intent trajectory U = (u_0..u_{H-1}),
   computes the exact differentiable gradient of JEPA's prototype energy dE/dU and applies
   a lightweight learned GRU-preconditioned update step for M iterations.
   Can be trained 100% unsupervised directly on the JEPA goal energy E(z_H, z_goal)!
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core.world_model import PrototypeJEPAWorldModel


class LatentBeamPlanner:
    """System-2 discrete beam search in prototype latent space (zero extra parameters)."""

    def __init__(
        self,
        world_model: PrototypeJEPAWorldModel,
        policy: nn.Module,
        num_actions: int,
        beam_width: int = 4,
        stop_weight: float = 0.5,
    ):
        self.wm = world_model
        self.policy = policy
        self.num_actions = num_actions
        self.beam_width = beam_width
        self.stop_weight = stop_weight

    @torch.no_grad()
    def plan(self, start_obs: torch.Tensor, goal_obs: torch.Tensor, max_steps: int = 5) -> list[list[int]]:
        """Discover action sequences mapping start_obs -> goal_obs purely in latent space."""
        self.wm.eval()
        self.policy.eval()

        _, _, z0, log0 = self.wm.encode(start_obs)
        _, _, z_goal, _ = self.wm.encode(goal_obs)
        t_probs_goal = self.wm.encode_target_probs(goal_obs)

        B, N, D = z0.shape
        K = self.wm.num_prototypes
        bw = self.beam_width

        beam_z = z0.unsqueeze(1)  # (B, 1, N, D)
        beam_paths = [[[]] for _ in range(B)]

        stop0 = F.softmax(self.policy(z0, z_goal).float(), dim=-1)[:, self.num_actions]
        best_score = (self.wm.prototype_energy(log0, t_probs_goal) - self.stop_weight * stop0).tolist()
        best_plan = [[] for _ in range(B)]

        for _ in range(max_steps):
            cur_k = beam_z.shape[1]
            z_flat = beam_z.reshape(B * cur_k, N, D)
            zg_flat = z_goal.unsqueeze(1).expand(B, cur_k, N, D).reshape(B * cur_k, N, D)

            pol_logits = self.policy(z_flat, zg_flat)[:, : self.num_actions]
            top_ops = pol_logits.topk(min(bw, self.num_actions), dim=-1).indices
            branch_k = top_ops.shape[-1]

            z_exp = z_flat.unsqueeze(1).expand(B * cur_k, branch_k, N, D).reshape(-1, N, D)
            op_exp = top_ops.reshape(-1)
            z_next_exp, log_next_exp = self.wm.predict_step(z_exp, op_exp)

            tp_exp = t_probs_goal.unsqueeze(1).expand(B, cur_k * branch_k, N, K).reshape(-1, N, K)
            energies = self.wm.prototype_energy(log_next_exp, tp_exp).reshape(B, cur_k * branch_k)

            zg_exp = z_goal.unsqueeze(1).expand(B, cur_k * branch_k, N, D).reshape(-1, N, D)
            stop_probs = F.softmax(self.policy(z_next_exp, zg_exp).float(), dim=-1)[:, self.num_actions].reshape(
                B, cur_k * branch_k
            )

            scores = energies - self.stop_weight * stop_probs
            z_next_cand = z_next_exp.reshape(B, cur_k * branch_k, N, D)
            top_ops_b = top_ops.reshape(B, cur_k, branch_k).tolist()

            keep_k = min(bw, cur_k * branch_k)
            top_cands = scores.topk(keep_k, dim=-1, largest=False)
            cand_scores = top_cands.values.tolist()
            cand_idxs = top_cands.indices

            gather_idx = cand_idxs.unsqueeze(-1).unsqueeze(-1).expand(B, keep_k, N, D)
            beam_z = torch.gather(z_next_cand, 1, gather_idx)

            new_paths = []
            for i, idxs_i in enumerate(cand_idxs.tolist()):
                paths_i = []
                for r, c_idx in enumerate(idxs_i):
                    parent_k = c_idx // branch_k
                    op_rank = c_idx % branch_k
                    op_id = top_ops_b[i][parent_k][op_rank]
                    p = beam_paths[i][parent_k] + [op_id]
                    paths_i.append(p)
                    if cand_scores[i][r] < best_score[i]:
                        best_score[i] = cand_scores[i][r]
                        best_plan[i] = p
                new_paths.append(paths_i)
            beam_paths = new_paths

        return best_plan


class NeDOLatentOptimizer(nn.Module):
    """
    Learned iterative energy-minimization solver in JEPA latent space (NeDO-style).

    Given a frozen PrototypeJEPAWorldModel and a continuous control/intent trajectory
    U: (B, H, action_dim) (where action_dim == d_model if optimizing directly in
    conditioning-vector space, or mapped via world_model.cond_encoder),
    iteratively minimizes JEPA prototype energy E(z_H(U), goal) using energy gradients
    passed through a lightweight GRU preconditioner (~50K-100K params).
    """

    def __init__(self, action_dim: int, hidden_dim: int = 128, step_scale: float = 0.25):
        super().__init__()
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.step_scale = step_scale

        # Tiny NeDO-style learned preconditioner: takes [u_t, grad_u_t] -> GRU -> delta_u_t
        self.in_proj = nn.Linear(action_dim * 2, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, action_dim)
        # Small init so first iterations stay stable around the gradient direction
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def rollout_energy(
        self,
        wm: PrototypeJEPAWorldModel,
        z0: torch.Tensor,
        t_probs_goal: torch.Tensor,
        U: torch.Tensor,
        direct_cond_space: bool = False,
    ) -> torch.Tensor:
        """
        Differentiable rollout through frozen JEPA world model:
          U: (B, H, action_dim)
        Returns per-sample goal energy (B,).
        """
        z = z0
        H = U.shape[1]
        pred_logits = None
        for t in range(H):
            if direct_cond_space:
                z, pred_logits = wm.predict_step_from_cond(z, U[:, t])
            else:
                z, pred_logits = wm.predict_step(z, U[:, t])
        return wm.prototype_energy(pred_logits, t_probs_goal)

    def optimize(
        self,
        wm: PrototypeJEPAWorldModel,
        start_obs: torch.Tensor,
        goal_obs: torch.Tensor,
        horizon: int,
        num_iters: int = 5,
        init_U: torch.Tensor | None = None,
        direct_cond_space: bool = False,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Run `num_iters` learned energy-minimization steps in latent space.
        When `create_graph=True`, trains this optimizer 100% unsupervised by
        backpropagating the final JEPA energy into the GRU preconditioner!
        """
        with torch.no_grad():
            _, _, z0, _ = wm.encode(start_obs)
            t_probs_goal = wm.encode_target_probs(goal_obs)

        B = z0.shape[0]
        device = z0.device
        U = (
            init_U.clone()
            if init_U is not None
            else torch.zeros(B, horizon, self.action_dim, device=device, dtype=torch.float32)
        )
        h_gru = torch.zeros(B * horizon, self.hidden_dim, device=device, dtype=torch.float32)
        energy_trace = []

        for _ in range(num_iters):
            U_req = U.detach().requires_grad_(True)
            energies = self.rollout_energy(wm, z0, t_probs_goal, U_req, direct_cond_space=direct_cond_space)
            energy_trace.append(energies.detach())

            # Exact energy gradient dE/dU through the differentiable prototype-snapped JEPA rollout
            grad_U = torch.autograd.grad(energies.sum(), U_req, create_graph=create_graph)[0]
            # Normalize gradient per trajectory for scale invariance
            grad_norm = grad_U.norm(dim=-1, keepdim=True).clamp(min=1e-4)
            g_scaled = grad_U / grad_norm

            inp = torch.cat([U, g_scaled], dim=-1).reshape(B * horizon, -1)
            h_gru = self.gru(F.gelu(self.in_proj(inp)), h_gru)
            delta = self.out_proj(h_gru).reshape(B, horizon, self.action_dim)

            # Learned preconditioned descent step (residual on negative normalized gradient)
            U = U - self.step_scale * g_scaled + self.step_scale * delta

        # Final energy after refinement (differentiable w.r.t. optimizer weights when training!)
        final_energy = self.rollout_energy(wm, z0, t_probs_goal, U, direct_cond_space=direct_cond_space)
        energy_trace.append(final_energy)
        return U, energy_trace


class _DiffusionPlanBlock(nn.Module):
    """Bidirectional self-attention over plan steps + cross-attention into JEPA spatial latents."""

    def __init__(self, d_plan: int, n_heads: int = 4, mlp_ratio: float = 3.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_plan)
        self.self_attn = nn.MultiheadAttention(d_plan, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_plan)
        self.cross_attn = nn.MultiheadAttention(d_plan, n_heads, batch_first=True)
        self.norm3 = nn.LayerNorm(d_plan)
        h = int(d_plan * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_plan, h),
            nn.GELU(),
            nn.Linear(h, d_plan),
        )

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        xn = self.norm1(x)
        x = x + self.self_attn(xn, xn, xn, need_weights=False)[0]
        xn2 = self.norm2(x)
        x = x + self.cross_attn(xn2, ctx, ctx, need_weights=False)[0]
        x = x + self.mlp(self.norm3(x))
        return x


class DiscreteDiffusionPlanner(nn.Module):
    """
    Tiny Parallel Masked Discrete Diffusion Planner (~1M params) conditioned on JEPA latents.

    Given (z_start, z_goal) from a frozen PrototypeJEPAWorldModel, denoises an entire
    multi-step discrete action/sub-goal plan [a_0, ..., a_{H-1}] in parallel in T=4 steps
    (~1-2 ms on GPU), then optionally scores K parallel candidate plans through the frozen
    JEPA world model to pick the lowest-energy trajectory.
    """

    def __init__(
        self,
        d_model: int,
        num_patches: int,
        vocab_size: int,
        max_horizon: int = 4,
        d_plan: int = 192,
        n_layers: int = 4,
        n_heads: int = 6,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_patches = num_patches
        self.vocab_size = vocab_size
        self.mask_id = vocab_size
        self.max_horizon = max_horizon
        self.d_plan = d_plan

        # Project spatial [z_start, z_goal, z_goal - z_start] into diffusion cross-attention memory
        self.ctx_proj = nn.Sequential(
            nn.Linear(d_model * 3, d_plan),
            nn.LayerNorm(d_plan),
            nn.GELU(),
            nn.Linear(d_plan, d_plan),
            nn.LayerNorm(d_plan),
        )
        self.ctx_pos = nn.Parameter(torch.randn(1, num_patches, d_plan) * 0.02)

        self.tok_emb = nn.Embedding(vocab_size + 1, d_plan)
        self.step_pos = nn.Parameter(torch.randn(1, max_horizon, d_plan) * 0.02)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, d_plan),
            nn.SiLU(),
            nn.Linear(d_plan, d_plan),
        )

        self.blocks = nn.ModuleList([_DiffusionPlanBlock(d_plan, n_heads=n_heads) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d_plan)
        self.head = nn.Linear(d_plan, vocab_size)

    def encode_context(self, z_start: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        ctx_in = torch.cat([z_start, z_goal, z_goal - z_start], dim=-1)
        return self.ctx_proj(ctx_in) + self.ctx_pos[:, : z_start.shape[1]]

    def forward_logits(
        self,
        x_t: torch.Tensor,
        ctx: torch.Tensor,
        mask_frac: torch.Tensor,
    ) -> torch.Tensor:
        """
        x_t:       (B, H) int64 tokens in [0..vocab_size] (vocab_size == MASK)
        ctx:       (B, N_patches, d_plan) precomputed spatial context
        mask_frac: (B,) float32 in [0, 1]
        Returns logits (B, H, vocab_size).
        """
        H = x_t.shape[1]
        t_emb = self.time_mlp(mask_frac.view(-1, 1)).unsqueeze(1)  # (B, 1, d_plan)
        x = self.tok_emb(x_t) + self.step_pos[:, :H] + t_emb
        for blk in self.blocks:
            x = blk(x, ctx)
        return self.head(self.norm_out(x))

    def training_loss(self, z_start: torch.Tensor, z_goal: torch.Tensor, target_tokens: torch.Tensor) -> torch.Tensor:
        """
        Masked Discrete Diffusion training objective (MDLM-style).
        target_tokens: (B, H) int64 in [0..vocab_size-1]
        """
        B, H = target_tokens.shape
        device = target_tokens.device

        # Sample continuous mask ratio per trajectory in [0.2, 1.0]
        mask_frac = torch.empty(B, device=device).uniform_(0.2, 1.0)
        rand_u = torch.rand(B, H, device=device)
        mask = rand_u < mask_frac.unsqueeze(1)
        # Guarantee at least one masked position per sequence
        none_masked = ~mask.any(dim=1)
        if none_masked.any():
            rand_pos = torch.randint(0, H, (int(none_masked.sum().item()),), device=device)
            mask[none_masked, rand_pos] = True

        x_t = target_tokens.clone()
        x_t[mask] = self.mask_id

        ctx = self.encode_context(z_start, z_goal)
        logits = self.forward_logits(x_t, ctx, mask.float().mean(dim=1))

        loss = F.cross_entropy(logits[mask], target_tokens[mask])
        return loss

    @torch.no_grad()
    def sample(
        self,
        z_start: torch.Tensor,
        z_goal: torch.Tensor,
        horizon: int = 3,
        num_samples: int = 8,
        num_steps: int = 4,
        temperature: float = 0.85,
        return_trace: bool = False,
    ):
        """
        Parallel iterative masked-diffusion denoising.
        Generates `num_samples` full H-step plans per batch item in `num_steps` forward passes.
        Returns tokens (B, K, H) [and optional denoising trace list of (B, K, H)].
        """
        B = z_start.shape[0]
        device = z_start.device
        K = num_samples

        ctx = self.encode_context(z_start, z_goal)  # (B, N, d_plan)
        ctx_rep = ctx.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, ctx.shape[1], ctx.shape[2])

        x = torch.full((B * K, horizon), self.mask_id, dtype=torch.long, device=device)
        trace = [x.view(B, K, horizon).clone()] if return_trace else None

        for step in range(num_steps):
            is_masked = x == self.mask_id
            if not is_masked.any():
                break
            mask_frac = is_masked.float().mean(dim=1)
            logits = self.forward_logits(x, ctx_rep, mask_frac)  # (B*K, H, V)

            probs = F.softmax(logits.float() / max(temperature, 1e-4), dim=-1)
            if step == num_steps - 1:
                # Final step: commit remaining masked tokens
                sampled = torch.multinomial(probs.reshape(-1, self.vocab_size), 1).reshape(B * K, horizon)
                # Keep sample 0 greedy (argmax) for deterministic best-mode coverage
                greedy = logits.argmax(dim=-1)
                sampled_v = sampled.view(B, K, horizon)
                sampled_v[:, 0] = greedy.view(B, K, horizon)[:, 0]
                sampled = sampled_v.reshape(B * K, horizon)
                x = torch.where(is_masked, sampled, x)
            else:
                sampled = torch.multinomial(probs.reshape(-1, self.vocab_size), 1).reshape(B * K, horizon)
                greedy = logits.argmax(dim=-1)
                sampled_v = sampled.view(B, K, horizon)
                sampled_v[:, 0] = greedy.view(B, K, horizon)[:, 0]
                sampled = sampled_v.reshape(B * K, horizon)

                conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
                conf = conf.masked_fill(~is_masked, -1.0)
                # Unmask top-1 most confident remaining token per step (parallel refinement)
                target_unmasked = max(1, int(round(horizon * float(step + 1) / float(num_steps))))
                cur_unmasked = (~is_masked).sum(dim=1, keepdim=True)
                need = (target_unmasked - cur_unmasked).clamp(min=0)
                order = conf.argsort(dim=-1, descending=True)
                ranks = torch.empty_like(order)
                ranks.scatter_(1, order, torch.arange(horizon, device=device).unsqueeze(0).expand(B * K, -1))
                unmask_now = is_masked & (ranks < need)
                x = torch.where(unmask_now, sampled, x)

            if return_trace:
                trace.append(x.view(B, K, horizon).clone())

        out = x.view(B, K, horizon)
        return (out, trace) if return_trace else out
