"""
adapters/gui_world.py: Browser / Computer-Use World Model Adapter built on jepa_core.

Connects real 128x80x3 browser screenshots (16x10 = 160 spatial UI patches)
and GUI actions [action_type, x_norm, y_norm] directly into
jepa_core.PrototypeJEPAWorldModel (JEPA-P + SADL + PrototypeManifoldSnap).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core import PrototypeJEPAWorldModel

GUI_OBS_H, GUI_OBS_W = 80, 128
GUI_PATCH_H, GUI_PATCH_W = 10, 16  # stride-8 patches
GUI_NUM_TOKENS = GUI_PATCH_H * GUI_PATCH_W  # 160 spatial patches
GUI_NUM_ACTION_TYPES = 4  # 0=click, 1=type, 2=scroll_down, 3=scroll_up


class GUIScreenshotEncoder(nn.Module):
    """
    Local-anchored screenshot encoder: 128x80x3 RGB -> 160 spatial UI patch tokens (16x10)
    with explicit upstream H -> BatchNorm1d projector -> Z for SADL protection.
    """

    def __init__(self, d_model: int = 192, num_prototypes: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, d_model // 2, kernel_size=4, stride=4),  # 80x128 -> 20x32
            nn.GELU(),
            nn.Conv2d(d_model // 2, d_model, kernel_size=2, stride=2),  # 20x32 -> 10x16 (160 tokens)
            nn.GELU(),
        )
        self.enc_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.proj_bn = nn.BatchNorm1d(d_model)
        self.proj_fc = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.proto_head = nn.Linear(d_model, num_prototypes, bias=False)

    def forward(self, rgb: torch.Tensor):
        # rgb: (B, 3, 80, 128) in [0, 1]
        B = rgb.shape[0]
        feat = self.stem(rgb).flatten(2).transpose(1, 2)  # (B, 160, D)
        H = feat + self.enc_mlp(feat)
        h_bn = self.proj_bn(H.reshape(B * GUI_NUM_TOKENS, -1)).reshape(B, GUI_NUM_TOKENS, -1)
        Z = self.out_norm(h_bn + self.proj_fc(h_bn))
        logits = self.proto_head(F.normalize(Z, dim=-1))
        return H, Z, logits


class GUIActionEncoder(nn.Module):
    """
    Encodes hybrid GUI action vector [action_type, x_norm, y_norm] -> (B, d_model)
    using action-type embedding + multi-frequency Fourier features for (x, y) coordinates.
    """

    def __init__(self, d_model: int = 192, num_freqs: int = 8):
        super().__init__()
        self.type_emb = nn.Embedding(GUI_NUM_ACTION_TYPES, d_model)
        freqs = (2.0 ** torch.arange(num_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        coord_in = 2 + 4 * num_freqs  # raw (x, y) + sin/cos Fourier features
        self.coord_mlp = nn.Sequential(
            nn.Linear(coord_in, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        # action: (B, 3) float -> [type_id, x_norm, y_norm]
        act_type = action[:, 0].long().clamp(0, GUI_NUM_ACTION_TYPES - 1)
        xy = action[:, 1:3].float()  # (B, 2) in [0, 1]
        # Fourier encode (x, y) so click coordinates have crisp spatial resolution
        angles = xy.unsqueeze(-1) * self.freqs.view(1, 1, -1)  # (B, 2, F)
        fourier = torch.cat([xy, torch.sin(angles).flatten(1), torch.cos(angles).flatten(1)], dim=-1)
        return self.fuse(self.type_emb(act_type) + self.coord_mlp(fourier))


def build_gui_world_model(
    d_model: int = 192,
    n_heads: int = 6,
    pred_layers: int = 4,
    num_prototypes: int = 64,
    use_sadl: bool = True,
    sadl_weight: float = 0.15,
) -> PrototypeJEPAWorldModel:
    return PrototypeJEPAWorldModel(
        state_encoder=GUIScreenshotEncoder(d_model=d_model, num_prototypes=num_prototypes),
        cond_encoder=GUIActionEncoder(d_model=d_model),
        d_model=d_model,
        num_tokens=GUI_NUM_TOKENS,
        n_heads=n_heads,
        pred_layers=pred_layers,
        num_prototypes=num_prototypes,
        use_sadl=use_sadl,
        sadl_weight=sadl_weight,
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    wm = build_gui_world_model()
    n_params = sum(p.numel() for p in wm.parameters() if p.requires_grad)
    rgb = torch.rand(2, 4, 3, GUI_OBS_H, GUI_OBS_W)
    acts = torch.tensor(
        [
            [[0.0, 0.2, 0.3], [1.0, 0.5, 0.1], [2.0, 0.5, 0.5]],
            [[0.0, 0.8, 0.7], [0.0, 0.1, 0.9], [3.0, 0.5, 0.5]],
        ]
    )
    lengths = torch.tensor([3, 3])
    loss, info, _, _ = wm.compute_jepa_loss(rgb, acts, lengths)
    loss.backward()
    print(f"GUI World Model CPU check OK! Params: {n_params:,d} | info: { {k: round(v, 3) for k, v in info.items()} }")
