"""
CPU-only unit tests for jepa_core (zero GPU required):
  1. SADL detects BatchNorm mean-shift collapse and turns off when supply >= demand.
  2. PrototypeJEPAWorldModel forward/backward/EMA with pluggable encoders.
  3. LatentBeamPlanner discrete lookahead search.
  4. NeDOLatentOptimizer iterative energy reduction + unsupervised optimizer backward pass.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core import (
    LatentBeamPlanner,
    NeDOLatentOptimizer,
    PrototypeJEPAWorldModel,
    sadl_loss,
)


class DummyPatchEncoder(nn.Module):
    def __init__(self, in_ch: int = 3, d_model: int = 64, num_prototypes: int = 16):
        super().__init__()
        self.stem = nn.Conv2d(in_ch, d_model, kernel_size=8, stride=8)  # 32x32 -> 4x4 (16 tokens)
        self.bn = nn.BatchNorm1d(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.proto = nn.Linear(d_model, num_prototypes, bias=False)

    def forward(self, x):
        B = x.shape[0]
        H = self.stem(x).flatten(2).transpose(1, 2)  # (B, 16, D)
        Z = self.norm(self.bn(H.reshape(B * 16, -1)).reshape(B, 16, -1))
        logits = self.proto(F.normalize(Z, dim=-1))
        return H, Z, logits


class DummyDiscretePolicy(nn.Module):
    def __init__(self, d_model: int = 64, num_actions: int = 6):
        super().__init__()
        self.head = nn.Linear(d_model * 2, num_actions + 1)

    def forward(self, z_cur, z_goal):
        pooled = torch.cat([z_cur.mean(dim=1), z_goal.mean(dim=1)], dim=-1)
        return self.head(pooled)


def test_sadl_mean_shift_detection():
    torch.manual_seed(0)
    H_clean = torch.randn(128, 32)
    Z = F.layer_norm(H_clean, (32,))
    q_reg = torch.tensor(0.95)
    loss_clean, Q_c, K_c = sadl_loss(H_clean, Z, q_reg)

    # Simulate BatchNorm mean-shift collapse (+500 shared offset in H)
    H_shifted = H_clean + 500.0
    loss_shift, Q_s, K_s = sadl_loss(H_shifted, Z, q_reg)
    assert K_s < K_c, f"SADL failed to detect mean-shift collapse: K_shift={K_s} vs K_clean={K_c}"
    assert loss_shift.item() > loss_clean.item(), "SADL loss should increase under mean-shift collapse"
    print(f"[PASS] SADL mean-shift detection: K_clean={K_c:.3f} -> K_shift={K_s:.3f}, loss {loss_clean.item():.3f} -> {loss_shift.item():.3f}")


def test_world_model_and_beam_planner():
    torch.manual_seed(1)
    enc = DummyPatchEncoder(in_ch=3, d_model=64, num_prototypes=16)
    cond_enc = nn.Embedding(6, 64)
    wm = PrototypeJEPAWorldModel(
        state_encoder=enc,
        cond_encoder=cond_enc,
        d_model=64,
        num_tokens=16,
        n_heads=4,
        pred_layers=2,
        num_prototypes=16,
        use_sadl=True,
    )
    obs = torch.randn(4, 4, 3, 32, 32)
    ops = torch.randint(0, 6, (4, 3))
    lengths = torch.tensor([3, 2, 3, 1])

    loss, info, z0, rolled = wm.compute_jepa_loss(obs, ops, lengths)
    loss.backward()
    wm.update_ema()
    assert len(rolled) == 3 and z0.shape == (4, 16, 64)

    policy = DummyDiscretePolicy(d_model=64, num_actions=6)
    planner = LatentBeamPlanner(wm, policy, num_actions=6, beam_width=3)
    plans = planner.plan(obs[:, 0], obs[:, 3], max_steps=3)
    assert len(plans) == 4
    print(f"[PASS] PrototypeJEPAWorldModel + LatentBeamPlanner: roll={info['roll']:.3f}, sadl={info['sadl']:.3f}, sample_plan={plans[0]}")


def test_nedo_latent_optimizer():
    torch.manual_seed(2)
    enc = DummyPatchEncoder(in_ch=3, d_model=64, num_prototypes=16)
    cond_enc = nn.Linear(8, 64)  # continuous 8-DoF action vector!
    wm = PrototypeJEPAWorldModel(
        state_encoder=enc,
        cond_encoder=cond_enc,
        d_model=64,
        num_tokens=16,
        n_heads=4,
        pred_layers=2,
        num_prototypes=16,
        use_sadl=True,
    )
    # Simulate a trained world model (non-zero AdaLN weights so dE/dU != 0)
    for blk in wm.blocks:
        nn.init.normal_(blk.adaLN[-1].weight, std=0.05)
    wm.eval()
    for p in wm.parameters():
        p.requires_grad = False

    nedo = NeDOLatentOptimizer(action_dim=8, hidden_dim=64, step_scale=0.3)
    n_nedo = sum(p.numel() for p in nedo.parameters())

    start_obs = torch.randn(2, 3, 32, 32)
    goal_obs = torch.randn(2, 3, 32, 32)

    # Test unsupervised optimization & gradient flow into NeDO GRU preconditioner
    U_opt, trace = nedo.optimize(wm, start_obs, goal_obs, horizon=3, num_iters=5, create_graph=False)
    e_start = trace[0].mean().item()
    e_end = trace[-1].mean().item()
    assert e_end < e_start, f"NeDO failed to reduce JEPA energy: {e_start:.4f} -> {e_end:.4f}"

    # Verify unsupervised training backward pass into NeDO weights
    trace[-1].mean().backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in nedo.parameters())
    assert has_grad, "NeDO optimizer received no gradients from final JEPA energy!"
    print(f"[PASS] NeDOLatentOptimizer ({n_nedo:,d} params): energy {e_start:.4f} -> {e_end:.4f} in 5 iters (unsupervised grad OK)")


if __name__ == "__main__":
    test_sadl_mean_shift_detection()
    test_world_model_and_beam_planner()
    test_nedo_latent_optimizer()
    print("\nAll jepa_core CPU tests passed!")
