"""jepa_core/audio_jepa.py: Audio-JEPA Reflex Ear (Speech-to-Platonic-Tangent, Zero ASR).

Maps raw rolling 16 kHz audio (as a 64x96 log-Mel spectrogram, ~1.54s window) directly into
the same Platonic INTACT command embedding / tangent space as text — with ZERO speech-to-text
decoding at runtime:

  1. Masked Audio-JEPA (EMA target encoder + SIGReg): learns non-collapsed acoustic latents
     by predicting masked time-frequency blocks in representation space.
  2. SplitJEPA Acoustic Disentanglement: splits audio latents into speaker/noise-invariant
     command semantics (z_inv) and speaker/room/gain variation (z_var).
  3. Platonic Tangent Alignment: projects z_inv directly into the 128-dim command embedding
     space feeding TangentBundleMorphism -> 4-Slot INTACT Actor.
  4. Continuous Barge-In Gate: classifies rolling audio into {0: IDLE/noise, 1: ACT, 2: HALT}
     so "stop" / "wait" / "no" halts the reflex actor in <10 ms without waiting for ASR.

100% ONNX opset-17 safe (no nn.RMSNorm, no dynamic control flow in forward_infer).
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_core.identifiability import SplitJEPAHead
from jepa_core.intact import SIGReg


# Shared Mel spectrogram constants (matched identically in pure Rust src-tauri/src/audio.rs!)
AUDIO_SR = 16_000
AUDIO_N_FFT = 512
AUDIO_HOP = 256        # 16 ms per frame
AUDIO_N_MELS = 64
AUDIO_N_FRAMES = 96    # 96 * 16 ms = 1.536 s rolling window
AUDIO_SAMPLES = (AUDIO_N_FRAMES - 1) * AUDIO_HOP + AUDIO_N_FFT  # 24,832 samples (~1.55 s)


def build_mel_filterbank_np(
    sr: int = AUDIO_SR,
    n_fft: int = AUDIO_N_FFT,
    n_mels: int = AUDIO_N_MELS,
    fmin: float = 60.0,
    fmax: float = 7600.0,
) -> np.ndarray:
    """Deterministic Slaney-free HTK Mel filterbank [n_mels, n_fft // 2 + 1], identical to Rust."""
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    m_min, m_max = hz_to_mel(fmin), hz_to_mel(fmax)
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    hz_pts = np.array([mel_to_hz(m) for m in m_pts], dtype=np.float64)
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_bins, dtype=np.float64)

    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        left_slope = (freqs - f_left) / max(f_center - f_left, 1e-8)
        right_slope = (f_right - freqs) / max(f_right - f_center, 1e-8)
        fb[m] = np.maximum(0.0, np.minimum(left_slope, right_slope)).astype(np.float32)
    return fb


_MEL_FB_CACHE: np.ndarray | None = None


def wav_to_logmel(wav: np.ndarray) -> np.ndarray:
    """Convert 1D float32 16 kHz waveform -> [1, 64, 96] normalized log-Mel spectrogram.

    Exact math replicated in Rust (`src-tauri/src/audio.rs`) so Python training and
    zero-Python Rust runtime see bit-for-bit aligned features.
    """
    global _MEL_FB_CACHE
    if _MEL_FB_CACHE is None:
        _MEL_FB_CACHE = build_mel_filterbank_np()

    x = np.asarray(wav, dtype=np.float32)
    if len(x) < AUDIO_SAMPLES:
        x = np.pad(x, (AUDIO_SAMPLES - len(x), 0))  # right-align newest speech!
    else:
        x = x[-AUDIO_SAMPLES:]

    # Periodic Hann window
    win = np.hanning(AUDIO_N_FFT).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x, AUDIO_N_FFT)[::AUDIO_HOP][:AUDIO_N_FRAMES]
    spec = np.fft.rfft(frames * win[None, :], axis=-1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)  # [96, 257]
    mel = power @ _MEL_FB_CACHE.T                                # [96, 64]
    log_mel = np.log(np.maximum(mel, 1e-6)).T                    # [64, 96]

    # Per-window standardization (preserves relative energy via a soft floor so silence stays low)
    rms = float(np.sqrt(np.mean(x ** 2)) + 1e-8)
    energy_scale = min(1.0, rms / 0.015)
    mean = float(log_mel.mean())
    std = float(log_mel.std()) + 1e-5
    normed = ((log_mel - mean) / std) * energy_scale
    return normed[None, :, :].astype(np.float32)


class AudioSpectrogramEncoder(nn.Module):
    """Lightweight ONNX-safe 2D-Conv + 2-Layer Transformer encoder for 64x96 log-Mel."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        # [B, 1, 64, 96] -> [B, 128, 8, 12] (96 time-freq tokens)
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, d_model, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 8 * 12, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        # Attention pooling over the 96 time-freq tokens
        self.pool_q = nn.Linear(d_model, 1)

    def encode_tokens(self, mel: torch.Tensor) -> torch.Tensor:
        h = self.stem(mel)                             # [B, D, 8, 12]
        h = h.flatten(2).transpose(1, 2)               # [B, 96, D]
        h = h + self.pos_emb
        h = self.norm(self.transformer(h))             # [B, 96, D]
        return h

    def pool(self, tokens: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.pool_q(tokens), dim=1)  # [B, 96, 1]
        return (tokens * w).sum(dim=1)                 # [B, D]

    def forward(self, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        toks = self.encode_tokens(mel)
        return self.pool(toks), toks


class AudioJEPAEar(nn.Module):
    """Audio-JEPA Reflex Ear: raw log-Mel -> (e_cmd [128], gate_logits [3])."""

    def __init__(self, d_model: int = 192, cmd_dim: int = 128, inv_dim: int = 144, n_layers: int = 3) -> None:
        super().__init__()
        self.d_model = d_model
        self.inv_dim = inv_dim
        self.encoder = AudioSpectrogramEncoder(d_model=d_model, n_heads=4, n_layers=n_layers)
        self.ema_encoder = copy.deepcopy(self.encoder)
        for p in self.ema_encoder.parameters():
            p.requires_grad = False

        # Masked Audio-JEPA token predictor
        self.jepa_predictor = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        # SplitJEPA: first inv_dim=96 dims = command semantics, last 32 dims = speaker/room/noise
        self.split_head = SplitJEPAHead(latent_dim=d_model, inv_dim=inv_dim)
        self.sigreg = SIGReg(knots=17, num_proj=256)

        # Platonic Tangent Projector: z_inv -> Open-Skydive 128-dim command embedding
        self.cmd_proj = nn.Sequential(
            nn.LayerNorm(inv_dim),
            nn.Linear(inv_dim, 256),
            nn.GELU(),
            nn.Linear(256, cmd_dim),
            nn.LayerNorm(cmd_dim),
        )
        # Continuous 3-way Reflex Gate: 0=IDLE/noise, 1=ACTIVE_COMMAND, 2=HALT/BARGE_IN
        self.gate_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 3),
        )

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.99) -> None:
        for p_o, p_t in zip(self.encoder.parameters(), self.ema_encoder.parameters()):
            p_t.data.mul_(momentum).add_(p_o.data, alpha=1.0 - momentum)

    def forward_infer(self, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ONNX-exportable fast path: mel [B, 1, 64, 96] -> (e_cmd [B, 128], gate_probs [B, 3])."""
        z, _ = self.encoder(mel)
        z_inv = z[:, : self.inv_dim]
        e_cmd = self.cmd_proj(z_inv)
        gate_probs = torch.softmax(self.gate_head(z), dim=-1)
        return e_cmd, gate_probs

    def forward_train(
        self,
        mel_a: torch.Tensor,
        mel_b: torch.Tensor,
        mask_ratio: float = 0.35,
    ) -> dict[str, torch.Tensor]:
        """Full Audio-JEPA training pass with Masked JEPA + SplitJEPA + SIGReg."""
        B = mel_a.size(0)
        z_a, toks_a = self.encoder(mel_a)
        z_b, _ = self.encoder(mel_b)

        # 1. Masked Audio-JEPA loss on time-frequency spectrogram masking
        mel_masked = mel_a.clone()
        # Mask 2 time bands + 1 freq band
        t_start = torch.randint(0, AUDIO_N_FRAMES - 16, (B,), device=mel_a.device)
        f_start = torch.randint(0, AUDIO_N_MELS - 12, (B,), device=mel_a.device)
        for i in range(B):
            mel_masked[i, :, :, t_start[i] : t_start[i] + 16] = 0.0
            mel_masked[i, :, f_start[i] : f_start[i] + 12, :] = 0.0
        _, toks_m = self.encoder(mel_masked)
        pred_toks = self.jepa_predictor(toks_m)
        with torch.no_grad():
            _, target_toks = self.ema_encoder(mel_a)
        jepa_loss = F.smooth_l1_loss(pred_toks, target_toks)

        # 2. SplitJEPA invariance loss across speaker/pitch/noise views
        split_loss = self.split_head.split_loss(z_a, z_b, w_inv=0.5, w_sig=0.25)["loss"]

        # 3. SIGReg non-collapse Gaussian regularization
        sigreg_loss = self.sigreg(z_a)

        # 4. Command embedding + Gate logits
        e_cmd_a = self.cmd_proj(z_a[:, : self.inv_dim])
        e_cmd_b = self.cmd_proj(z_b[:, : self.inv_dim])
        gate_logits_a = self.gate_head(z_a)
        gate_logits_b = self.gate_head(z_b)

        return {
            "z_a": z_a,
            "e_cmd_a": e_cmd_a,
            "e_cmd_b": e_cmd_b,
            "gate_logits_a": gate_logits_a,
            "gate_logits_b": gate_logits_b,
            "jepa_loss": jepa_loss,
            "split_loss": split_loss,
            "sigreg_loss": sigreg_loss,
        }
