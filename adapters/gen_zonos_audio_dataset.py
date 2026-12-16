"""adapters/gen_zonos_audio_dataset.py: Generate real 10-speaker Audio-JEPA dataset via ZONOS3-Mini.

Uses the local C++/CUDA zonos3-server.exe (G:\zonos3-mini\servers\ggml\build-cuda) with
8 training voices + 2 strictly held-out unseen test voices (Wyatt M + Imogen F) so we can
benchmark Audio-JEPA on TRUE zero-shot unseen human-quality speakers!

Saves: data/audio_zonos_dataset.npz (gitignored).
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapters.open_skydive import load_transitions
from adapters.train_audio_jepa import HALT_PHRASES
from jepa_core.audio_jepa import AUDIO_SR

ZONOS_BIN = Path(r"G:\zonos3-mini\servers\ggml\build-cuda\zonos3-server.exe")
ZONOS_MODEL = Path(r"G:\models\zonos3-mini\gguf\zonos3-ptq.gguf")
ZONOS_ZAC = Path(r"G:\models\zonos3-mini\gguf\zac-keep2.gguf")
ZONOS_VOICES = Path(r"G:\models\zonos3-mini\gguf\voices\English")
PORT = 1921

UNSEEN_TEST_VOICES = ("Wyatt", "Imogen")  # Strictly held out from training!


def http_json(url: str, payload: dict | None = None, timeout: float = 30.0) -> bytes:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def wav_bytes_to_16k(raw_bytes: bytes) -> np.ndarray:
    sr, data = wavfile.read(io.BytesIO(raw_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        wav = data.astype(np.float32) / max(float(np.iinfo(data.dtype).max), 1.0)
    else:
        wav = data.astype(np.float32)
    if sr != AUDIO_SR:
        n_out = max(1, int(round(len(wav) * AUDIO_SR / sr)))
        wav = signal.resample(wav, n_out).astype(np.float32)
    # Normalize & trim leading/trailing silence (Zonos3 presets are ~-28 LUFS)
    peak = float(np.max(np.abs(wav)) + 1e-6)
    wav = (wav / peak * 0.85).astype(np.float32)
    nz = np.where(np.abs(wav) > 0.02)[0]
    if len(nz) > 10:
        wav = wav[max(0, nz[0] - 400) : min(len(wav), nz[-1] + 400)]
    return wav


def synth_one(base_url: str, text: str, speaker_id: str, seed: int) -> np.ndarray:
    payload = {
        "text": text,
        "stream": False,
        "format": "wav",
        "speaker_embedding_id": speaker_id,
        "speaker_mode": "embedding",
        "seed": seed,
        "max_tokens": 90,
    }
    raw = http_json(f"{base_url}/v2/generate", payload, timeout=45.0)
    return wav_bytes_to_16k(raw)


def main() -> None:
    out_path = ROOT / "data" / "audio_zonos_dataset.npz"
    tr, te = load_transitions(ROOT / "data" / "gui_traces_v2.npz")
    tr_cmds = sorted(set(tr["cmds"]))
    te_cmds = sorted(set(te["cmds"]))
    all_cmds = sorted(set(tr_cmds) | set(te_cmds))

    env = os.environ.copy()
    env["PATH"] = (
        r"G:\zonos3-mini\servers\ggml\build-cuda\bin;"
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\x64;"
        + env.get("PATH", "")
    )
    cmd = [
        str(ZONOS_BIN),
        str(ZONOS_MODEL),
        "--gpu",
        "--zac",
        str(ZONOS_ZAC),
        "--tts-default-voices-dir",
        str(ZONOS_VOICES),
        "--port",
        str(PORT),
    ]
    print(f"[Zonos3] Launching server on :{PORT}...")
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base_url = f"http://127.0.0.1:{PORT}"

    try:
        # Wait for server ready
        for _ in range(60):
            try:
                http_json(f"{base_url}/v2/capabilities", timeout=2.0)
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("zonos3-server did not become ready in 30s")

        spks_raw = json.loads(http_json(f"{base_url}/v2/speakers").decode("utf-8"))
        speakers = spks_raw if isinstance(spks_raw, list) else spks_raw.get("speakers", [])
        train_spks = []
        test_spks = []
        for s in speakers:
            sid = s.get("id") or s.get("speaker_id")
            name = s.get("name", sid)
            if any(u.lower() in name.lower() for u in UNSEEN_TEST_VOICES):
                test_spks.append((sid, name))
            else:
                train_spks.append((sid, name))

        print(f"[Zonos3] Train voices ({len(train_spks)}): {[n for _, n in train_spks]}")
        print(f"[Zonos3] UNSEEN Test voices ({len(test_spks)}): {[n for _, n in test_spks]}")

        rng = np.random.default_rng(42)
        jobs: list[tuple[str, str, str, int]] = []  # (key, text, speaker_id, seed)

        # 1. Train UI commands: 4 diverse real voices per command (with natural phrasing variants!)
        for idx, c in enumerate(all_cmds):
            lbl = c[6:] if c.startswith("click ") else c
            variants = [f"click {lbl}", f"click on {lbl}", f"hit {lbl}", f"{lbl}"]
            chosen = rng.choice(len(train_spks), size=min(4, len(train_spks)), replace=False)
            for v_i, spk_idx in enumerate(chosen):
                sid, sname = train_spks[int(spk_idx)]
                text = variants[v_i % len(variants)]
                jobs.append((f"tr_cmd|{c}|{v_i}", text, sid, 100 + idx * 10 + v_i))

        # 2. Held-out Test UI commands: BOTH unseen speakers (Wyatt M + Imogen F)
        for idx, c in enumerate(te_cmds):
            for v_i, (sid, sname) in enumerate(test_spks):
                jobs.append((f"te_cmd|{c}|{v_i}", c, sid, 5000 + idx * 10 + v_i))

        # 3. HALT commands: 4 train voices + 2 unseen test voices
        for idx, h in enumerate(HALT_PHRASES):
            chosen = rng.choice(len(train_spks), size=min(4, len(train_spks)), replace=False)
            for v_i, spk_idx in enumerate(chosen):
                sid, _ = train_spks[int(spk_idx)]
                jobs.append((f"tr_halt|{h}|{v_i}", h, sid, 9000 + idx * 10 + v_i))
            for v_i, (sid, _) in enumerate(test_spks):
                jobs.append((f"te_halt|{h}|{v_i}", h, sid, 9900 + idx * 10 + v_i))

        print(f"[Zonos3] Synthesizing {len(jobs)} real multi-speaker clips...")
        t0 = time.perf_counter()
        results: dict[str, np.ndarray] = {}
        done = 0
        # 2 concurrent workers keep GPU saturated cleanly
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {pool.submit(synth_one, base_url, text, sid, seed): key for key, text, sid, seed in jobs}
            for fut in as_completed(futs):
                key = futs[fut]
                try:
                    results[key] = fut.result()
                except Exception as e:
                    print(f"  [warn] failed {key}: {e}")
                done += 1
                if done % 100 == 0 or done == len(jobs):
                    dt = time.perf_counter() - t0
                    print(f"  {done}/{len(jobs)} clips ({dt:.1f}s, {done / max(dt, 1e-3):.1f} clips/s)")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **results)
        print(f"[Zonos3] Saved {len(results)} real multi-speaker clips -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
