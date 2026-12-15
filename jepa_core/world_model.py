"""
jepa_core.world_model: Modality-agnostic Prototype JEPA-P + SADL World Model.

Plug in ANY:
  - state_encoder(x) -> (H, Z, proto_logits)
      H: (B, N, D) upstream encoder features before projector/BatchNorm (monitored by SADL)
      Z: (B, N, D) downstream projector features
      proto_logits: (B, N, K) prototype distribution logits
  - cond_encoder(c) -> (B, D) continuous conditioning vector (text, click, force, op ID, etc.)

Handles:
  - EMA target encoder + DINO centering + temperature sharpening
  - me-max prototype entropy regularizer
  - SADL (Supply And Demand Loss) on upstream H
  - Recursive multi-step latent rollouts + teacher-forced 1-step transitions
  - Exact aligned prototype energy E(pred_logits, goal_state) for System-2 planning
"""

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core.blocks import AsymAdaLNBlock, PrototypeManifoldSnap
from jepa_core.sadl import sadl_loss


class PrototypeJEPAWorldModel(nn.Module):
    def __init__(
        self,
        state_encoder: nn.Module,
        cond_encoder: nn.Module,
        d_model: int,
        num_tokens: int,
        n_heads: int = 6,
        pred_layers: int = 4,
        num_prototypes: int = 32,
        temp_s: float = 0.1,
        temp_t: float = 0.04,
        ema_momentum: float = 0.992,
        use_sadl: bool = True,
        sadl_weight: float = 0.15,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_tokens = num_tokens
        self.num_prototypes = num_prototypes
        self.temp_s = temp_s
        self.temp_t = temp_t
        self.ema_momentum = ema_momentum
        self.use_sadl = use_sadl
        self.sadl_weight = sadl_weight

        self.state_encoder = state_encoder
        self.target_encoder = copy.deepcopy(state_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.cond_encoder = cond_encoder
        self.snap = PrototypeManifoldSnap(d_model, num_prototypes, temp=temp_s)

        # Learned token/spatial positional embeddings injected into Q & K only
        self.pos_emb = nn.Parameter(torch.randn(num_tokens, d_model) * 0.02)

        self.blocks = nn.ModuleList([AsymAdaLNBlock(d_model, n_heads) for _ in range(pred_layers)])
        self.pred_norm = nn.LayerNorm(d_model)
        self.pred_proto_head = nn.Linear(d_model, num_prototypes, bias=False)

        self.register_buffer("center", torch.zeros(1, 1, num_prototypes))

    @torch.no_grad()
    def update_ema(self):
        m = self.ema_momentum
        for p_s, p_t in zip(self.state_encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(m).add_(p_s.data, alpha=1.0 - m)
        for b_s, b_t in zip(self.state_encoder.buffers(), self.target_encoder.buffers()):
            b_t.data.copy_(b_s.data)

    def encode(self, x: torch.Tensor):
        """Returns (H, Z, z_snapped, proto_logits)."""
        H, Z, logits = self.state_encoder(x)
        z_snapped = self.snap(Z, logits)
        return H, Z, z_snapped, logits

    @torch.no_grad()
    def encode_target_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Centered, temperature-sharpened target prototype probabilities (B, N, K) for goal energy."""
        _, _, t_logits = self.target_encoder(x)
        return F.softmax((t_logits - self.center) / self.temp_t, dim=-1)

    def predict_step_from_cond(self, z: torch.Tensor, cond_vec: torch.Tensor):
        """Advance latent state z (B, N, D) by one step given continuous conditioning vector cond_vec (B, D)."""
        h = z
        for blk in self.blocks:
            h = blk(h, cond_vec, self.pos_emb)
        h = self.pred_norm(h)
        logits = self.pred_proto_head(F.normalize(h, dim=-1))
        z_next = self.snap(h, logits)
        return z_next, logits

    def predict_step(self, z: torch.Tensor, cond_input):
        """Advance latent state z by one step given raw conditioning input (text, action, etc.)."""
        cond_vec = self.cond_encoder(cond_input)
        return self.predict_step_from_cond(z, cond_vec)

    def prototype_energy(self, pred_logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
        """
        Aligned JEPA-P energy E(pred, target) per sample: (B,).
        Lower energy = closer match to target state in prototype space.
        """
        log_p_s = F.log_softmax(pred_logits.float() / self.temp_s, dim=-1)
        return -(target_probs.float() * log_p_s).sum(dim=-1).mean(dim=-1)

    def compute_jepa_loss(
        self,
        obs_seq: torch.Tensor,
        cond_seq: list | torch.Tensor,
        lengths: torch.Tensor,
        target_obs_seq: torch.Tensor | None = None,
        tf_weight: float = 0.5,
        me_max_weight: float = 1.0,
    ):
        """
        Pure self-supervised JEPA-P + SADL training loss (ZERO pixel/label reconstruction gradients).
          obs_seq:        (B, max_L+1, ...) student observations (can have higher noise/perturbations)
          target_obs_seq: optional (B, max_L+1, ...) clean/canonical observations for EMA teacher
          cond_seq:       indexable by step `cond_seq[:, step]` -> batch of conditioning inputs
          lengths:        (B,) valid rollout length per sample
        Returns: (loss, info_dict, z0_snapped, rolled_z_list)
        """
        t_obs = target_obs_seq if target_obs_seq is not None else obs_seq
        B, max_Lp1 = obs_seq.shape[:2]
        max_L = max_Lp1 - 1

        H0, Z0, z0, logits0 = self.encode(obs_seq[:, 0])

        with torch.no_grad():
            flat_t = t_obs[:, 1:].reshape(B * max_L, *t_obs.shape[2:])
            _, _, t_logits_flat = self.target_encoder(flat_t)
            t_logits = t_logits_flat.reshape(B, max_L, self.num_tokens, self.num_prototypes)
            batch_center = t_logits.mean(dim=(0, 1, 2), keepdim=True).squeeze(1)
            self.center.mul_(0.95).add_(batch_center, alpha=0.05)
            t_probs = F.softmax((t_logits - self.center.unsqueeze(1)) / self.temp_t, dim=-1)

        # me-max marginal entropy regularizer
        p0_mean = F.softmax(logits0 / self.temp_s, dim=-1).mean(dim=(0, 1))
        ent = -(p0_mean * torch.log(p0_mean + 1e-8)).sum()
        me_max_loss = -ent + math.log(self.num_prototypes)
        q_reg = torch.exp(ent) / float(self.num_prototypes)

        if self.use_sadl:
            s_loss, q_val, k_val = sadl_loss(H0, Z0, q_reg)
        else:
            s_loss = torch.tensor(0.0, device=obs_seq.device)
            q_val, k_val = 0.0, 0.0

        # 1. Recursive multi-step latent rollout
        z_cur = z0
        roll_losses = []
        rolled_z = []
        for step in range(max_L):
            valid = lengths > step
            if not valid.any():
                break
            c_step = cond_seq[:, step] if isinstance(cond_seq, torch.Tensor) else cond_seq[step]
            z_cur, pred_logits = self.predict_step(z_cur, c_step)
            rolled_z.append(z_cur)
            e = self.prototype_energy(pred_logits[valid], t_probs[valid, step])
            roll_losses.append(e.mean())

        # 2. Teacher-forced 1-step transitions
        tf_losses = []
        for step in range(1, max_L):
            valid = lengths > step
            if not valid.any():
                break
            _, _, z_prev, _ = self.encode(obs_seq[valid, step])
            c_step = cond_seq[valid, step] if isinstance(cond_seq, torch.Tensor) else cond_seq[step]
            _, pred_logits = self.predict_step(z_prev, c_step)
            tf_losses.append(self.prototype_energy(pred_logits, t_probs[valid, step]).mean())

        roll_loss = sum(roll_losses) / len(roll_losses)
        tf_loss = sum(tf_losses) / len(tf_losses) if tf_losses else torch.tensor(0.0, device=obs_seq.device)
        total = roll_loss + tf_weight * tf_loss + me_max_weight * me_max_loss + self.sadl_weight * s_loss

        info = {
            "roll": roll_loss.item(),
            "tf": tf_loss.item(),
            "sadl": s_loss.item(),
            "Q": q_val,
            "K": k_val,
            "perp": math.exp(ent.item()),
        }
        return total, info, z0, rolled_z
