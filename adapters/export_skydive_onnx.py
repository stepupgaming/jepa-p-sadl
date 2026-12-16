"""Export trained Open-Skydive v0 (2.90M) to standalone ONNX for zero-Python Rust inference."""
from pathlib import Path
import sys
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapters.open_skydive import OpenSkydiveModel


class ONNXSafeRMSNorm(nn.Module):
    def __init__(self, orig: nn.RMSNorm) -> None:
        super().__init__()
        self.weight = nn.Parameter(orig.weight.detach().clone())
        self.eps = float(orig.eps) if orig.eps is not None else 1e-6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def replace_rmsnorm(mod: nn.Module) -> None:
    for name, child in list(mod.named_children()):
        if isinstance(child, nn.RMSNorm):
            setattr(mod, name, ONNXSafeRMSNorm(child))
        else:
            replace_rmsnorm(child)


class SkydiveONNXWrapper(nn.Module):
    def __init__(self, model: OpenSkydiveModel) -> None:
        super().__init__()
        self.model = model
        with torch.no_grad():
            Q, _ = torch.linalg.qr(model.tangent_morphism.decomposer.action_basis)
        self.register_buffer("Q_basis", Q)

    def forward(self, img: torch.Tensor, cmd_ids: torch.Tensor, prev_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_t = self.model.encode_frame(img)
        e_u = self.model.cmd_enc(cmd_ids)
        dec = self.model.tangent_morphism.decomposer
        coords = e_u @ self.Q_basis
        e_locus = e_u - coords @ self.Q_basis.T
        v_dir = dec.dir_proj(coords)
        gamma = torch.nn.functional.softplus(dec.tempo_head(coords)) + 0.25
        inp = torch.cat([z_t, e_locus], dim=-1)
        J = self.model.tangent_morphism.jacobian_net(inp).view(z_t.shape[0], self.model.d_model, dec.dir_dim)
        m_hat = gamma * torch.einsum("bij,bj->bi", J, v_dir)
        return self.model.act_from_intent(z_t, m_hat, prev_a)


class SkydiveLatentONNXWrapper(nn.Module):
    def __init__(self, model: OpenSkydiveModel) -> None:
        super().__init__()
        self.model = model
        with torch.no_grad():
            Q, _ = torch.linalg.qr(model.tangent_morphism.decomposer.action_basis)
        self.register_buffer("Q_basis", Q)

    def forward(self, img: torch.Tensor, e_cmd: torch.Tensor, prev_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_t = self.model.encode_frame(img)
        dec = self.model.tangent_morphism.decomposer
        coords = e_cmd @ self.Q_basis
        e_locus = e_cmd - coords @ self.Q_basis.T
        v_dir = dec.dir_proj(coords)
        gamma = torch.nn.functional.softplus(dec.tempo_head(coords)) + 0.25
        inp = torch.cat([z_t, e_locus], dim=-1)
        J = self.model.tangent_morphism.jacobian_net(inp).view(z_t.shape[0], self.model.d_model, dec.dir_dim)
        m_hat = gamma * torch.einsum("bij,bj->bi", J, v_dir)
        return self.model.act_from_intent(z_t, m_hat, prev_a)


def main() -> None:
    ckpt = ROOT / "checkpoints" / "open_skydive_v0.pt"
    out = ROOT / "checkpoints" / "open_skydive_v0.onnx"
    out_lat = ROOT / "checkpoints" / "open_skydive_latent_v0.onnx"
    m = OpenSkydiveModel(d_model=160, text_dim=128, num_flow_queries=16).eval()
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    replace_rmsnorm(m)
    w = SkydiveONNXWrapper(m).eval()
    w_lat = SkydiveLatentONNXWrapper(m).eval()

    img = torch.randn(1, 3, 160, 256)
    cmd = torch.zeros(1, 36, dtype=torch.long)
    e_cmd = torch.zeros(1, 128, dtype=torch.float32)
    pa = torch.tensor([[0.5, 0.5]], dtype=torch.float32)

    torch.onnx.export(
        w,
        (img, cmd, pa),
        str(out),
        input_names=["img", "cmd_ids", "prev_a"],
        output_names=["xy", "grid_logits"],
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported standalone ONNX: {out} ({out.stat().st_size / 1024 / 1024:.2f} MB)")

    torch.onnx.export(
        w_lat,
        (img, e_cmd, pa),
        str(out_lat),
        input_names=["img", "e_cmd", "prev_a"],
        output_names=["xy", "grid_logits"],
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported standalone ONNX: {out_lat} ({out_lat.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
