"""adapters/distill_bark_audio_jepa.py: Distill Bark 3.0 (841 MB Teacher) -> ~6 MB Audio-JEPA Student.

Offline Teacher:
  Runs G:\bark-onnx\base\encoder.int8.onnx (Underdog Bark 3.0 Parakeet Conformer) ONCE over
  our 10-voice ZONOS3-Mini dataset to extract clean 640-dim phonetic teacher latents (cached
  to data/bark_teacher_latents.npz).

Student (audio_jepa_v0.onnx, ~1.5M params, ~5.8 MB):
  Takes the exact [1, 80, 200] Whisper-Mel spectrogram our pure-Rust `audio_ear.rs` already
  computes, predicts:
    1. Bark 3.0 teacher latents (JEPA latent distillation: Cosine + SmoothL1)
    2. Platonic INTACT command embedding e_cmd [128] -> TangentBundleMorphism -> 4-Slot Actor
    3. 3-way Reflex Gate (IDLE / ACT / HALT)
  with SplitJEPA + SIGReg invariance across speaker/noise views.

Zero Bark 3.0 weights at runtime — ships a tiny ~6 MB ONNX file into c:\Projects\open-skydive!
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapters.open_skydive import OpenSkydiveModel, batch_encode_cmds, load_transitions
from adapters.train_audio_jepa import augment_wav, make_idle_wav
from adapters.train_whisper_audio_jepa import wav_to_whisper_mel
from jepa_core.identifiability import SplitJEPAHead
from jepa_core.intact import SIGReg
from jepa_core.platonic_intact import tangent_hybrid_loss


BARK_ENC_ONNX = Path(r"G:\bark-onnx\base\encoder.int8.onnx")


def extract_bark_teacher_latents(
    zd: dict[str, np.ndarray],
    cache_path: Path,
) -> dict[str, np.ndarray]:
    """Run Bark 3.0 int8 Conformer encoder ONCE over all Zonos3 clips -> pooled [640] teacher latents."""
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=True)
        existing = {str(k): d[k] for k in d.files}
        if len(existing) >= len(zd):
            print(f"[Bark Teacher] Loaded {len(existing)} cached 640-d teacher latents from {cache_path}")
            return existing

    print(f"[Bark Teacher] Loading {BARK_ENC_ONNX} + Parakeet processor...")
    t0 = time.perf_counter()
    proc = AutoProcessor.from_pretrained("nvidia/parakeet-tdt-0.6b-v3")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    sess = ort.InferenceSession(str(BARK_ENC_ONNX), so, providers=["CPUExecutionProvider"])

    out: dict[str, np.ndarray] = {}
    keys = list(zd.keys())
    for i, k in enumerate(keys):
        wav = zd[k].astype(np.float32)
        w = np.concatenate([np.zeros(4000, np.float32), wav])
        inp = proc([w], sampling_rate=16000, return_tensors="pt", padding=True)
        feats = inp["input_features"].float().numpy()
        mask = inp["attention_mask"].long().numpy()
        frames, length = sess.run(None, {"features": feats, "mask": mask})
        n = max(1, int(length[0]))
        f_valid = frames[0, :n]  # [n, 640]
        # Mean + 0.5*max pooling captures both phonetic content and salient peaks
        pooled = (0.7 * f_valid.mean(axis=0) + 0.3 * f_valid.max(axis=0)).astype(np.float32)
        out[k] = pooled
        if (i + 1) % 100 == 0 or (i + 1) == len(keys):
            print(f"  extracted {i + 1}/{len(keys)} Bark teacher latents ({time.perf_counter() - t0:.1f}s)")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    print(f"[Bark Teacher] Cached {len(out)} latents -> {cache_path}")
    return out


class BarkDistilledAudioJEPA(nn.Module):
    """~1.5M-param (~5.8 MB ONNX) Audio-JEPA Student distilled from Bark 3.0 Conformer."""

    def __init__(self, d_model: int = 192, inv_dim: int = 144, cmd_dim: int = 128, bark_dim: int = 640) -> None:
        super().__init__()
        self.d_model = d_model
        self.inv_dim = inv_dim
        # [B, 80, 200] -> [B, 192, 50] (4x temporal compression -> 50 crisp tokens, ultra-fast!)
        self.stem = nn.Sequential(
            nn.Conv1d(80, d_model, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 50, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.norm = nn.LayerNorm(d_model)

        # 4-head attention pooling -> z_audio [B, d_model]
        self.att_pool = nn.Sequential(nn.Linear(d_model, 64), nn.Tanh(), nn.Linear(64, 4))
        self.pool_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.split_head = SplitJEPAHead(latent_dim=d_model, inv_dim=inv_dim)
        self.sigreg = SIGReg(knots=17, num_proj=256)

        # JEPA distillation head: student -> Bark 3.0 640-d teacher latent (training only!)
        self.bark_pred = nn.Sequential(
            nn.LayerNorm(inv_dim),
            nn.Linear(inv_dim, 384),
            nn.GELU(),
            nn.Linear(384, bark_dim),
        )
        # Platonic INTACT Command Projector: z_inv -> Open-Skydive 128-d e_cmd
        self.cmd_proj = nn.Sequential(
            nn.LayerNorm(inv_dim),
            nn.Linear(inv_dim, 256),
            nn.GELU(),
            nn.Linear(256, cmd_dim),
            nn.LayerNorm(cmd_dim),
        )
        # 3-Way Reflex Gate: 0=IDLE, 1=ACT, 2=HALT
        self.gate_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )

    def encode_latent(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: [B, 80, 200]
        h = self.stem(mel).transpose(1, 2) + self.pos_emb  # [B, 50, D]
        h = self.norm(self.transformer(h))
        w = torch.softmax(self.att_pool(h), dim=1)         # [B, 50, 4]
        pooled = torch.einsum("btd,btk->bkd", h, w).reshape(mel.size(0), -1)
        return self.pool_proj(pooled)

    def forward(self, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ONNX-exportable fast path: mel [B, 80, 200] -> (e_cmd [B, 128], gate_probs [B, 3])."""
        z = self.encode_latent(mel)
        e_cmd = self.cmd_proj(z[:, : self.inv_dim])
        gate_probs = torch.softmax(self.gate_head(z), dim=-1)
        return e_cmd, gate_probs


def eval_student(
    ear: BarkDistilledAudioJEPA,
    skydive: OpenSkydiveModel,
    te: dict,
    te_cmd_wavs: dict[str, list[np.ndarray]],
    device: torch.device,
    partial_ratio: float | None = None,
    seed: int = 2026,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    ear.eval()
    skydive.eval()

    mels = np.stack([
        wav_to_whisper_mel(
            augment_wav(
                te_cmd_wavs[c][int(rng.integers(0, len(te_cmd_wavs[c])))],
                rng,
                speed_range=(0.95, 1.05),
                snr_db_range=(14.0, 22.0),
                partial_ratio=partial_ratio,
            )
        )
        for c in te["cmds"]
    ])
    mel_t = torch.from_numpy(mels).to(device)
    s0_t = torch.from_numpy(te["s0"]).float().to(device) / 255.0
    pa_t = torch.from_numpy(te["prev_act"]).to(device)
    act_t = torch.from_numpy(te["act"]).to(device)
    cmd_t = batch_encode_cmds(te["cmds"], device)

    with torch.no_grad():
        e_audio, gate_probs = ear(mel_t)
        z0 = skydive.encode_frame(s0_t)
        e_text = skydive.cmd_enc(cmd_t)
        m_audio, _ = skydive.tangent_morphism(z0, e_audio)
        m_text, _ = skydive.tangent_morphism(z0, e_text)
        xy_reg, grid_logits = skydive.act_from_intent(z0, m_audio, pa_t)

        e_cos = float(F.cosine_similarity(e_audio, e_text, dim=-1).mean().item())
        m_cos = float(F.cosine_similarity(m_audio, m_text, dim=-1).mean().item())
        pred_cell = grid_logits.argmax(dim=-1)
        gt_gx = (act_t[:, 0] * 16.0).long().clamp(0, 15)
        gt_gy = (act_t[:, 1] * 10.0).long().clamp(0, 9)
        gt_cell = gt_gy * 16 + gt_gx
        exact = float((pred_cell == gt_cell).float().mean().item()) * 100.0
        px, py = pred_cell % 16, pred_cell // 16
        near1 = float((((px - gt_gx).abs() <= 1) & ((py - gt_gy).abs() <= 1)).float().mean().item()) * 100.0
        gx_c = (px.float() + 0.5) / 16.0
        gy_c = (py.float() + 0.5) / 10.0
        xy_blend = torch.stack([0.55 * xy_reg[:, 0] + 0.45 * gx_c, 0.55 * xy_reg[:, 1] + 0.45 * gy_c], dim=-1)
        l2 = float(torch.norm(xy_blend - act_t, dim=-1).mean().item()) * 100.0
        act_gate_acc = float((gate_probs.argmax(dim=-1) == 1).float().mean().item()) * 100.0

    return {
        "e_cos": e_cos,
        "m_cos": m_cos,
        "exact_cell_pct": exact,
        "within1_cell_pct": near1,
        "l2_pct": l2,
        "act_gate_acc": act_gate_acc,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Bark 3.0 -> ~6 MB Audio-JEPA Distillation on {device} ===")

    tr, te = load_transitions(ROOT / "data" / "gui_traces_v2.npz")
    skydive = OpenSkydiveModel(d_model=160, text_dim=128, num_flow_queries=16).to(device)
    ckpt = torch.load(ROOT / "checkpoints" / "open_skydive_v0.pt", map_location=device, weights_only=True)
    skydive.load_state_dict(ckpt)
    skydive.eval()
    for p in skydive.parameters():
        p.requires_grad = False

    zd_npz = np.load(ROOT / "data" / "audio_zonos_dataset.npz", allow_pickle=True)
    zd = {str(k): zd_npz[k] for k in zd_npz.files}
    bark_latents = extract_bark_teacher_latents(zd, ROOT / "data" / "bark_teacher_latents.npz")

    all_cmds = sorted(set(tr["cmds"]) | set(te["cmds"]))
    tr_cmd_items: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {c: [] for c in all_cmds}
    te_cmd_wavs: dict[str, list[np.ndarray]] = {c: [] for c in all_cmds}
    tr_halt_items: list[tuple[np.ndarray, np.ndarray]] = []
    te_halt_wavs: list[np.ndarray] = []

    for k, wav in zd.items():
        parts = k.split("|")
        if len(parts) < 3:
            continue
        kind, phrase, v_idx = parts[0], parts[1], int(parts[2])
        bl = bark_latents[k]
        if kind == "tr_cmd" and phrase in tr_cmd_items:
            if v_idx == 3:
                te_cmd_wavs[phrase].append(wav)
            else:
                tr_cmd_items[phrase].append((wav, bl))
        elif kind == "tr_halt":
            if v_idx == 3:
                te_halt_wavs.append(wav)
            else:
                tr_halt_items.append((wav, bl))
    for c in all_cmds:
        if not te_cmd_wavs[c]:
            te_cmd_wavs[c] = [tr_cmd_items[c][-1][0]]

    # Precompute frozen Open-Skydive teacher targets
    s0_tr = torch.from_numpy(tr["s0"]).float().to(device) / 255.0
    pa_tr = torch.from_numpy(tr["prev_act"]).to(device)
    act_tr = torch.from_numpy(tr["act"]).to(device)
    cmd_tr = batch_encode_cmds(tr["cmds"], device)
    with torch.no_grad():
        z0_tr = skydive.encode_frame(s0_tr)
        e_text_tr = skydive.cmd_enc(cmd_tr)
        m_text_tr, _ = skydive.tangent_morphism(z0_tr, e_text_tr)
    gt_gx_tr = (act_tr[:, 0] * 16.0).long().clamp(0, 15)
    gt_gy_tr = (act_tr[:, 1] * 10.0).long().clamp(0, 9)
    gt_cell_tr = gt_gy_tr * 16 + gt_gx_tr

    # Build augmented Mel + paired Bark teacher latent bank
    rng = np.random.default_rng(42)
    n_views = 18
    print(f"[Distill] Building {n_views}-view Whisper-Mel + Bark-640 teacher bank...")
    cmd_bank: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for c in all_cmds:
        items = tr_cmd_items[c]
        cmd_bank[c] = [
            (
                wav_to_whisper_mel(augment_wav(items[k % len(items)][0], rng, speed_range=(0.86, 1.16), snr_db_range=(8.0, 30.0))),
                items[k % len(items)][1],
            )
            for k in range(n_views)
        ]
    halt_bank = [
        (wav_to_whisper_mel(augment_wav(w, rng, speed_range=(0.86, 1.16), snr_db_range=(8.0, 30.0))), bl)
        for w, bl in tr_halt_items
        for _ in range(6)
    ]
    idle_mels = [wav_to_whisper_mel(make_idle_wav(rng)) for _ in range(300)]

    ear = BarkDistilledAudioJEPA(d_model=192, inv_dim=144, cmd_dim=128, bark_dim=640).to(device)
    n_params = sum(p.numel() for p in ear.parameters())
    print(f"[Distill] Student params: {n_params / 1e6:.2f}M (Bark teacher was 600M / 841 MB!)")

    epochs = 120
    batch_size = 48
    N = len(tr["cmds"])
    opt = torch.optim.AdamW(ear.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * (N // batch_size + 1))

    t0 = time.perf_counter()
    ear.train()
    for ep in range(epochs):
        perm = rng.permutation(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            B = len(idx)
            picks_a = [cmd_bank[tr["cmds"][j]][int(rng.integers(0, n_views))] for j in idx]
            picks_b = [cmd_bank[tr["cmds"][j]][int(rng.integers(0, n_views))] for j in idx]
            mel_a = torch.from_numpy(np.stack([p[0] for p in picks_a])).to(device)
            bark_a = torch.from_numpy(np.stack([p[1] for p in picks_a])).to(device)
            mel_b = torch.from_numpy(np.stack([p[0] for p in picks_b])).to(device)

            n_aux = max(16, B // 2)
            m_idle = torch.from_numpy(np.stack([idle_mels[int(rng.integers(0, len(idle_mels)))] for _ in range(n_aux)])).to(device)
            hp = [halt_bank[int(rng.integers(0, len(halt_bank)))] for _ in range(n_aux)]
            m_halt = torch.from_numpy(np.stack([p[0] for p in hp])).to(device)
            bark_h = torch.from_numpy(np.stack([p[1] for p in hp])).to(device)

            idx_t = torch.from_numpy(idx).to(device)
            z0 = z0_tr[idx_t]
            pa = pa_tr[idx_t]
            gt_xy = act_tr[idx_t]
            gt_cell = gt_cell_tr[idx_t]
            e_txt = e_text_tr[idx_t]
            m_txt = m_text_tr[idx_t]

            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                z_a = ear.encode_latent(mel_a)
                z_b = ear.encode_latent(mel_b)
                z_idle = ear.encode_latent(m_idle)
                z_halt = ear.encode_latent(m_halt)

                # 1. Bark 3.0 JEPA Teacher Latent Distillation!
                b_pred_a = ear.bark_pred(z_a[:, : ear.inv_dim])
                b_pred_h = ear.bark_pred(z_halt[:, : ear.inv_dim])
                loss_bark = (
                    (1.0 - F.cosine_similarity(b_pred_a, bark_a, dim=-1).mean())
                    + 0.5 * F.smooth_l1_loss(b_pred_a, bark_a)
                    + (1.0 - F.cosine_similarity(b_pred_h, bark_h, dim=-1).mean()) * 0.5
                )

                # 2. SplitJEPA + SIGReg
                split_loss = ear.split_head.split_loss(z_a, z_b, w_inv=0.5, w_sig=0.25)["loss"]
                sigreg_loss = ear.sigreg(z_a)

                # 3. Platonic INTACT Command + Tangent + 4-Slot Actor
                e_a = ear.cmd_proj(z_a[:, : ear.inv_dim])
                e_b = ear.cmd_proj(z_b[:, : ear.inv_dim])
                loss_emb = (
                    F.mse_loss(e_a, e_txt)
                    + (1.0 - F.cosine_similarity(e_a, e_txt, dim=-1).mean())
                    + 0.5 * (F.mse_loss(e_b, e_txt) + (1.0 - F.cosine_similarity(e_b, e_txt, dim=-1).mean()))
                )
                m_aud, _ = skydive.tangent_morphism(z0, e_a)
                loss_tan = tangent_hybrid_loss(m_aud, m_txt)["loss"]
                xy_pred, grid_logits = skydive.act_from_intent(z0, m_aud, pa)
                loss_act = F.smooth_l1_loss(xy_pred, gt_xy, beta=0.04) * 5.0 + F.cross_entropy(grid_logits, gt_cell) * 0.5

                # 4. 3-Way Reflex Gate
                g_logits = torch.cat([ear.gate_head(z_idle), ear.gate_head(z_a), ear.gate_head(z_halt)], dim=0)
                g_labels = torch.cat([
                    torch.zeros(n_aux, dtype=torch.long, device=device),
                    torch.ones(B, dtype=torch.long, device=device),
                    torch.full((n_aux,), 2, dtype=torch.long, device=device),
                ])
                loss_gate = F.cross_entropy(g_logits, g_labels)

                loss = (
                    loss_bark * 2.0
                    + loss_emb * 2.5
                    + loss_tan * 2.0
                    + loss_act * 1.2
                    + loss_gate * 1.5
                    + split_loss * 0.4
                    + sigreg_loss * 0.05
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(ear.parameters(), 2.0)
            opt.step()
            sched.step()

        if (ep + 1) in (30, 60, 90, epochs):
            m = eval_student(ear, skydive, te, te_cmd_wavs, device)
            print(
                f"  ep {ep+1:03d}/{epochs} | e_cos={m['e_cos']:.3f} | m_cos={m['m_cos']:.3f} | "
                f"ExactCell={m['exact_cell_pct']:.1f}% | Near1={m['within1_cell_pct']:.1f}% | L2={m['l2_pct']:.2f}%"
            )
            ear.train()

    print(f"[Distill] Training complete in {time.perf_counter() - t0:.1f}s")

    full_m = eval_student(ear, skydive, te, te_cmd_wavs, device, partial_ratio=None, seed=2026)
    part_m = eval_student(ear, skydive, te, te_cmd_wavs, device, partial_ratio=0.72, seed=2027)

    rng_ev = np.random.default_rng(777)
    ear.eval()
    with torch.no_grad():
        idle_test = torch.from_numpy(np.stack([wav_to_whisper_mel(make_idle_wav(rng_ev)) for _ in range(100)])).to(device)
        halt_test = torch.from_numpy(np.stack([
            wav_to_whisper_mel(augment_wav(w, rng_ev, speed_range=(0.95, 1.05), snr_db_range=(14.0, 22.0)))
            for w in te_halt_wavs
            for _ in range(2)
        ])).to(device)
        _, p_idle = ear(idle_test)
        _, p_halt = ear(halt_test)
        idle_acc = float((p_idle.argmax(dim=-1) == 0).float().mean().item()) * 100.0
        false_act = float((p_idle.argmax(dim=-1) == 1).float().mean().item()) * 100.0
        halt_acc = float((p_halt.argmax(dim=-1) == 2).float().mean().item()) * 100.0

    dummy = torch.randn(1, 80, 200, device=device)
    with torch.no_grad():
        for _ in range(5):
            ear(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_lat = time.perf_counter()
        for _ in range(50):
            ear(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ear_ms = (time.perf_counter() - t_lat) * 1000.0 / 50.0

    print("\n========= BARK 3.0 DISTILLED TINY AUDIO-JEPA (~6 MB ONNX) =========")
    print(f"Unseen Voice + Unseen Phrasing (full): Exact={full_m['exact_cell_pct']:.1f}% | Near1={full_m['within1_cell_pct']:.1f}% | L2={full_m['l2_pct']:.2f}% | m_cos={full_m['m_cos']:.3f}")
    print(f"Mid-Utterance 72% Partial (talking!):  Exact={part_m['exact_cell_pct']:.1f}% | Near1={part_m['within1_cell_pct']:.1f}% | L2={part_m['l2_pct']:.2f}% | m_cos={part_m['m_cos']:.3f}")
    print(f"Reflex Gate: IDLE={idle_acc:.1f}% (false-act={false_act:.1f}%) | ACT={full_m['act_gate_acc']:.1f}% | HALT={halt_acc:.1f}%")
    print(f"Distilled Student GPU Latency: {ear_ms:.2f} ms/frame ({1000.0/ear_ms:.0f} Hz) | ZERO ASR!")
    print("===================================================================")

    # Export tiny ~6 MB student ONNX (drops bark_pred automatically since forward() doesn't call it!)
    ear_cpu = ear.cpu().eval()
    out_onnx = ROOT / "checkpoints" / "audio_jepa_bark_distilled_v0.onnx"
    torch.onnx.export(
        ear_cpu,
        (torch.zeros(1, 80, 200, dtype=torch.float32),),
        str(out_onnx),
        input_names=["mel"],
        output_names=["e_cmd", "gate_probs"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[ONNX] Exported {out_onnx} ({out_onnx.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
