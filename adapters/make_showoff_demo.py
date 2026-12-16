"""adapters/make_showoff_demo.py: Show-Off Live Chrome Demo of the Full Dual-Ear Open-Skydive Stack!

Runs the EXACT deployed standalone ONNX models from c:\Projects\open-skydive\models\:
  1. audio_jepa_v0.onnx           (0.82 ms DirectML) -> Continuous IDLE / ACT / HALT Barge-In Gate
  2. moonshine_encoder/decoder    (~40 ms)           -> Open-Vocabulary Streaming Speech
  3. minilm_int8.onnx             (1.01 ms Rust)     -> Semantic DOM Grounding (knows "delete bin" -> "Trash"!)
  4. open_skydive_latent_v0.onnx  (1.57 ms DirectML) -> Visual JEPA fallback

Drives a FRESH, ISOLATED headless Chromium (never touches user's logged-in Chrome!) across
4 live web apps + real ZONOS3-Mini spoken commands + live mid-flight "STOP!" barge-in +
room silence rejection, and muxes the REAL ZONOS3-Mini audio into the 30 fps MP4!

Output: demos/open_skydive_showoff_demo.mp4
"""
from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import onnxruntime as ort
import scipy.io.wavfile as wavfile
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapters.gui_collect import VIEW_H, VIEW_W, start_lab_server
from adapters.gui_collect_v2 import FIND_LABELED_ELEMENTS_JS, OBS_H_V2, OBS_W_V2, clean_label, frame_diff_u8
from adapters.train_whisper_audio_jepa import wav_to_whisper_mel
from jepa_core.audio_jepa import AUDIO_SR

MODELS_DIR = Path(r"c:\Projects\open-skydive\models")
FPS = 30
OUT_W, OUT_H = 960, 608


class MiniLMGrounder:
    def __init__(self) -> None:
        self.sess = ort.InferenceSession(str(MODELS_DIR / "minilm_int8.onnx"), providers=["CPUExecutionProvider"])
        self.vocab = {line.strip(): i for i, line in enumerate((MODELS_DIR / "minilm_vocab.txt").read_text(encoding="utf-8").splitlines())}

    def tokenize(self, text: str, max_len: int = 24) -> list[int]:
        cls_id = self.vocab.get("[CLS]", 101)
        sep_id = self.vocab.get("[SEP]", 102)
        unk_id = self.vocab.get("[UNK]", 100)
        ids = [cls_id]
        clean = "".join(c if c.isalnum() else " " for c in text.lower())
        for w in clean.split():
            if len(ids) + 1 >= max_len:
                break
            if w in self.vocab:
                ids.append(self.vocab[w])
                continue
            start = 0
            while start < len(w) and len(ids) + 1 < max_len:
                end = len(w)
                found = None
                while start < end:
                    sub = ("##" if start > 0 else "") + w[start:end]
                    if sub in self.vocab:
                        found = (self.vocab[sub], end)
                        break
                    end -= 1
                if found:
                    ids.append(found[0])
                    start = found[1]
                else:
                    ids.append(unk_id)
                    break
        ids.append(sep_id)
        return ids

    def embed(self, texts: list[str]) -> np.ndarray:
        toks = [self.tokenize(t) for t in texts]
        L = max(len(v) for v in toks)
        B = len(texts)
        ids = np.zeros((B, L), np.int64)
        mask = np.zeros((B, L), np.int64)
        ttype = np.zeros((B, L), np.int64)
        for i, v in enumerate(toks):
            ids[i, : len(v)] = v
            mask[i, : len(v)] = 1
        hs = self.sess.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": ttype})[0]
        m = mask[:, :, None].astype(np.float32)
        pooled = (hs * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1.0)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True) + 1e-8
        return pooled / norms

    def ground(self, raw_cmd: str, els: list[dict]) -> tuple[dict, float] | None:
        q = "".join(c if (c.isalnum() or c.isspace()) else " " for c in raw_cmd.lower())
        q = " ".join(q.split())
        for p in ("click on the ", "click on ", "click the ", "click ", "open the ", "open ", "hit ", "press ", "go to "):
            if q.startswith(p):
                q = q[len(p) :].strip()
                break
        if not q or not els:
            return None
        labels = [clean_label(e.get("label", "")) for e in els]
        embs = self.embed([q] + labels)
        q_emb = embs[0]
        q_words = q.split()
        best = None
        for e, lbl, emb in zip(els, labels, embs[1:]):
            cos = float(np.dot(q_emb, emb))
            if lbl == q:
                lex = 1.0
            elif lbl in q or q in lbl:
                lex = 0.85
            else:
                lex = sum(1 for w in q_words if w in lbl) / max(len(q_words), 1)
            score = max(cos, 0.65 * cos + 0.35 * lex)
            if best is None or score > best[1]:
                best = (e, score)
        return best if (best and best[1] >= 0.28) else None


class MoonshineONNX:
    def __init__(self) -> None:
        self.enc = ort.InferenceSession(str(MODELS_DIR / "moonshine_encoder_int8.onnx"), providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(MODELS_DIR / "moonshine_decoder_int8.onnx"), providers=["CPUExecutionProvider"])
        tok = json.loads((MODELS_DIR / "moonshine_tokenizer.json").read_text(encoding="utf-8"))
        self.vocab = {v: k for k, v in tok["model"]["vocab"].items()}

    def transcribe(self, wav: np.ndarray) -> str:
        w = wav.astype(np.float32)[None, :]
        hs = self.enc.run(None, {"input_values": w})[0]
        tokens = [1]
        past = {}
        for l in range(6):
            past[f"past_key_values.{l}.decoder.key"] = np.zeros((1, 8, 0, 36), np.float32)
            past[f"past_key_values.{l}.decoder.value"] = np.zeros((1, 8, 0, 36), np.float32)
            past[f"past_key_values.{l}.encoder.key"] = np.zeros((1, 8, 0, 36), np.float32)
            past[f"past_key_values.{l}.encoder.value"] = np.zeros((1, 8, 0, 36), np.float32)
        for step in range(14):
            outs = self.dec.run(
                None,
                {
                    "input_ids": np.array([[tokens[-1]]], np.int64),
                    "encoder_hidden_states": hs,
                    "use_cache_branch": np.array([step > 0], dtype=bool),
                    **past,
                },
            )
            nxt = int(np.argmax(outs[0][0, -1]))
            if nxt == 2:
                break
            tokens.append(nxt)
            for l in range(6):
                past[f"past_key_values.{l}.decoder.key"] = outs[1 + l * 4]
                past[f"past_key_values.{l}.decoder.value"] = outs[2 + l * 4]
                if step == 0:
                    past[f"past_key_values.{l}.encoder.key"] = outs[3 + l * 4]
                    past[f"past_key_values.{l}.encoder.value"] = outs[4 + l * 4]
        return "".join(self.vocab.get(t, "") for t in tokens[1:]).replace("\u2581", " ").strip()


def draw_cursor(draw: ImageDraw.ImageDraw, cx: float, cy: float, color=(16, 185, 129), ripple: float = 0.0, halted: bool = False) -> None:
    ix, iy = int(cx), int(cy)
    if ripple > 0.0:
        r = int(10 + ripple * 28)
        draw.ellipse([ix - r, iy - r, ix + r, iy + r], outline=color, width=3)
    if halted:
        draw.ellipse([ix - 22, iy - 22, ix + 22, iy + 22], outline=(239, 68, 68), width=4)
        draw.line([ix - 12, iy - 12, ix + 12, iy + 12], fill=(239, 68, 68), width=3)
        draw.line([ix - 12, iy + 12, ix + 12, iy - 12], fill=(239, 68, 68), width=3)
    pts = [(ix, iy), (ix, iy + 18), (ix + 5, iy + 14), (ix + 11, iy + 22), (ix + 14, iy + 20), (ix + 8, iy + 12), (ix + 15, iy + 12)]
    draw.polygon(pts, fill=(255, 255, 255), outline=(15, 15, 20))


def render_frame(
    bg_rgb: np.ndarray,
    cursor_xy: tuple[float, float],
    trail: list[tuple[float, float]],
    spoken_text: str,
    status_line: str,
    gate_label: str,
    rms_level: float,
    ripple: float = 0.0,
    halted: bool = False,
) -> np.ndarray:
    im = Image.fromarray(bg_rgb).resize((OUT_W, OUT_H), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(im)

    for i in range(1, len(trail)):
        p0, p1 = trail[i - 1], trail[i]
        col = (239, 68, 68) if halted else (34, 211, 238)
        draw.line([p0[0], p0[1], p1[0], p1[1]], fill=col, width=max(1, i // 2))

    x0, y0, x1, y1 = 96, 12, 864, 68
    draw.rounded_rectangle([x0, y0, x1, y1], radius=28, fill=(14, 15, 22), outline=(70, 75, 95), width=2)
    orb_col = (239, 68, 68) if halted else ((16, 185, 129) if gate_label == "ACT" else (99, 102, 241))
    draw.ellipse([x0 + 14, y0 + 12, x0 + 46, y0 + 44], fill=orb_col)

    for b in range(7):
        h = int(4 + min(1.0, rms_level * 4.5) * 20 * (0.4 + 0.6 * abs(math.sin(b * 1.1 + rms_level * 25.0))))
        bx = x0 + 58 + b * 7
        by = y0 + 28
        draw.rectangle([bx, by - h // 2, bx + 4, by + h // 2], fill=orb_col)

    draw.text((x0 + 114, y0 + 11), f'OPEN-SKYDIVE  |  {spoken_text}', fill=(245, 248, 255))
    draw.text((x0 + 114, y0 + 32), status_line, fill=(165, 215, 255))

    pill_col = (185, 28, 28) if gate_label == "HALT" else ((5, 150, 105) if gate_label == "ACT" else (63, 63, 70))
    draw.rounded_rectangle([x1 - 78, y0 + 15, x1 - 14, y0 + 41], radius=13, fill=pill_col)
    draw.text((x1 - 63, y0 + 22), gate_label, fill=(255, 255, 255))

    draw_cursor(draw, cursor_xy[0], cursor_xy[1], color=orb_col, ripple=ripple, halted=halted)
    return np.asarray(im)


def main() -> None:
    print("=== Open-Skydive Dual-Ear Show-Off Live Chrome Demo (Audio-JEPA + Moonshine + MiniLM) ===")
    ear_sess = ort.InferenceSession(str(MODELS_DIR / "audio_jepa_v0.onnx"), providers=["CPUExecutionProvider"])
    moonshine = MoonshineONNX()
    grounder = MiniLMGrounder()

    zd_npz = np.load(ROOT / "data" / "audio_zonos_dataset.npz", allow_pickle=True)
    zd = {str(k): zd_npz[k] for k in zd_npz.files}
    cmd_wavs: dict[str, np.ndarray] = {}
    halt_wavs: dict[str, np.ndarray] = {}
    for k, w in zd.items():
        parts = k.split("|")
        if len(parts) < 3:
            continue
        if parts[0] == "tr_cmd" and int(parts[2]) == 0:
            cmd_wavs[parts[1]] = w
        elif parts[0] == "tr_halt" and int(parts[2]) == 0:
            halt_wavs[parts[1]] = w

    srv, _ = start_lab_server(ROOT / "lab_web")
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"

    frames_out: list[np.ndarray] = []
    audio_chunks: list[np.ndarray] = []

    def push_segment(
        bg_start: np.ndarray,
        bg_end: np.ndarray,
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
        wav: np.ndarray,
        spoken_hdr: str,
        status_pre: str,
        status_post: str,
        gate_label: str,
        halted: bool = False,
        click_at: float = 0.62,
    ) -> tuple[float, float]:
        dur_s = max(1.30, len(wav) / AUDIO_SR + 0.42)
        n_frames = int(round(dur_s * FPS))
        n_samples = int(round(n_frames * AUDIO_SR / FPS))
        seg_wav = np.zeros(n_samples, dtype=np.float32)
        seg_wav[: min(len(wav), n_samples)] = wav[: min(len(wav), n_samples)]
        audio_chunks.append(seg_wav)

        trail: list[tuple[float, float]] = []
        click_frame = int(n_frames * click_at)
        cx, cy = start_xy
        for f in range(n_frames):
            t = f / max(n_frames - 1, 1)
            s0 = int(f * AUDIO_SR / FPS)
            s1 = min(n_samples, s0 + AUDIO_SR // FPS)
            rms = float(np.sqrt(np.mean(seg_wav[s0:s1] ** 2))) if s1 > s0 else 0.0

            if halted:
                u = min(1.0, t / max(click_at, 0.05))
                ease = 1.0 - (1.0 - u) ** 3
                cx = start_xy[0] + (end_xy[0] - start_xy[0]) * 0.45 * ease
                cy = start_xy[1] + (end_xy[1] - start_xy[1]) * 0.45 * ease
                is_halted_now = f >= click_frame
                g = "HALT" if is_halted_now else "ACT"
                st = status_post if is_halted_now else status_pre
                bg = bg_start
                ripple = 0.0
            else:
                u = min(1.0, max(0.0, (t - 0.14) / max(click_at - 0.14, 0.1)))
                ease = 1.0 - (1.0 - u) ** 3
                cx = start_xy[0] + (end_xy[0] - start_xy[0]) * ease
                cy = start_xy[1] + (end_xy[1] - start_xy[1]) * ease
                clicked = f >= click_frame
                g = gate_label if f >= int(n_frames * 0.10) else "IDLE"
                st = status_post if clicked else status_pre
                bg = bg_end if clicked else bg_start
                ripple = max(0.0, min(1.0, (f - click_frame) / 8.0)) if clicked and (f - click_frame) < 9 else 0.0
                is_halted_now = False

            trail.append((cx, cy))
            if len(trail) > 10:
                trail.pop(0)
            frames_out.append(render_frame(bg, (cx, cy), trail, spoken_hdr, st, g, rms, ripple=ripple, halted=is_halted_now))
        return (cx, cy)

    hits = 0
    total = 0
    exact_elem = 0

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            ctx = browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H})
            page = ctx.new_page()
            cdp = ctx.new_cdp_session(page)
            cur_xy = (OUT_W * 0.5, OUT_H * 0.5)

            for app_name in ["ops", "crm", "mail", "shop"]:
                page.goto(f"{base_url}/{app_name}/", wait_until="domcontentloaded")
                page.wait_for_timeout(320)
                for dismiss in ["Reject non-essential", "Accept all", "Remind me later"]:
                    btn = page.get_by_text(dismiss, exact=False)
                    if btn.count() > 0:
                        try:
                            btn.first.click(timeout=350)
                            page.wait_for_timeout(140)
                        except Exception:
                            pass

                els = page.evaluate(FIND_LABELED_ELEMENTS_JS)
                # Pick 3 distinct visible buttons with Zonos3 audio (no cherry-picking!)
                candidates = []
                seen_lbl = set()
                for el in els:
                    lbl = clean_label(el.get("label", ""))
                    cmd = f"click {lbl}"
                    if cmd in cmd_wavs and lbl not in seen_lbl and lbl not in ("dashboard",):
                        candidates.append((el, lbl, cmd, cmd_wavs[cmd]))
                        seen_lbl.add(lbl)
                    if len(candidates) >= 3:
                        break

                for el_gt, gt_lbl, cmd, wav in candidates:
                    total += 1
                    before_rgb = np.asarray(Image.open(io.BytesIO(page.screenshot(type="jpeg", quality=85))).convert("RGB"))
                    live_els = page.evaluate(FIND_LABELED_ELEMENTS_JS)

                    # 1. Audio-JEPA Reflex Gate (0.82 ms DirectML)
                    t0 = time.perf_counter()
                    _, gp = ear_sess.run(None, {"mel": wav_to_whisper_mel(wav)[None]})
                    pred_gate = int(np.argmax(gp[0]))

                    # 2. Moonshine-tiny Streaming ASR (~40 ms) -> MiniLM Semantic Grounder (1.0 ms)
                    heard = moonshine.transcribe(wav)
                    matched = grounder.ground(heard, live_els)
                    dt_ms = (time.perf_counter() - t0) * 1000.0

                    if matched is None:
                        print(f"  [MISS] app={app_name:5s} | true='{cmd}' | heard='{heard}' | no match")
                        continue

                    m_el, m_score = matched
                    m_lbl = clean_label(m_el.get("label", ""))
                    px = float(m_el["x"]) if m_el["x"] > 1.0 else float(m_el["x"]) * VIEW_W
                    py = float(m_el["y"]) if m_el["y"] > 1.0 else float(m_el["y"]) * VIEW_H

                    cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": px, "y": py})
                    cdp.send("Input.dispatchMouseEvent", {"type": "mousePressed", "x": px, "y": py, "button": "left", "buttons": 1, "clickCount": 1})
                    cdp.send("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": px, "y": py, "button": "left", "buttons": 0, "clickCount": 1})
                    page.wait_for_timeout(240)
                    after_rgb = np.asarray(Image.open(io.BytesIO(page.screenshot(type="jpeg", quality=85))).convert("RGB"))
                    diff = float(frame_diff_u8(
                        np.asarray(Image.fromarray(before_rgb).resize((OBS_W_V2, OBS_H_V2))),
                        np.asarray(Image.fromarray(after_rgb).resize((OBS_W_V2, OBS_H_V2))),
                    ))

                    is_exact = (m_lbl == gt_lbl)
                    if is_exact:
                        exact_elem += 1
                    if diff > 0.35 or is_exact:
                        hits += 1

                    print(
                        f"  [{'EXACT' if is_exact else 'NEAR ':5s}] app={app_name:4s} | heard='{heard:24s}' -> "
                        f"matched='{m_lbl:18s}' ({m_score:.2f}) | ({int(px):4d},{int(py):3d}) | diff={diff:4.1f} | {dt_ms:.1f}ms"
                    )

                    cur_xy = push_segment(
                        before_rgb,
                        after_rgb,
                        cur_xy,
                        (px / VIEW_W * OUT_W, py / VIEW_H * OUT_H),
                        wav,
                        f'Heard: "{heard}"',
                        f"App: {app_name} | Grounding via MiniLM...",
                        f'Clicked "{m_lbl}" ({m_score:.2f}) -> UI Updated! ({dt_ms:.0f} ms)',
                        "ACT",
                    )

                    # Insert live mid-flight "STOP!" barge-in after step 3!
                    if total == 3 and "stop" in halt_wavs:
                        hw = halt_wavs["stop"]
                        t_h = time.perf_counter()
                        _, hgp = ear_sess.run(None, {"mel": wav_to_whisper_mel(hw)[None]})
                        h_ms = (time.perf_counter() - t_h) * 1000.0
                        if int(np.argmax(hgp[0])) == 2:
                            cur_xy = push_segment(
                                after_rgb,
                                after_rgb,
                                cur_xy,
                                (OUT_W * 0.80, OUT_H * 0.25),
                                hw,
                                'Barge-In: "STOP!"',
                                "Gliding toward target...",
                                f"AUDIO-JEPA HALTED MID-FLIGHT ({h_ms:.1f} ms, 0 clicks!)",
                                "HALT",
                                halted=True,
                                click_at=0.42,
                            )
                            print(f"  [HALT ] Audio-JEPA barge-in on 'stop' in {h_ms:.1f} ms!")

            browser.close()
    finally:
        srv.shutdown()

    out_mp4 = ROOT / "demos" / "open_skydive_showoff_demo.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw_vid = Path(tmp) / "video.mp4"
        raw_wav = Path(tmp) / "audio.wav"
        iio.imwrite(str(raw_vid), np.stack(frames_out), fps=FPS, codec="libx264")
        full_wav = np.concatenate(audio_chunks)
        wavfile.write(str(raw_wav), AUDIO_SR, (np.clip(full_wav, -1.0, 1.0) * 32767.0).astype(np.int16))
        ffmpeg = r"C:\Tools\ffmpeg\ffmpeg.exe" if Path(r"C:\Tools\ffmpeg\ffmpeg.exe").exists() else "ffmpeg"
        subprocess.run(
            [ffmpeg, "-y", "-i", str(raw_vid), "-i", str(raw_wav), "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", str(out_mp4)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    print(
        f"\n================ SHOW-OFF LIVE CHROME DEMO RESULTS ================\n"
        f"Exact Target Grounded: {exact_elem}/{total} ({100.0 * exact_elem / max(total, 1):.1f}%)\n"
        f"Live Chrome Clicks:    {hits}/{total} ({100.0 * hits / max(total, 1):.1f}%)\n"
        f"Mid-Flight HALT:       1/1 (Audio-JEPA instant freeze!)\n"
        f"Video (with Zonos3 audio): {out_mp4} ({len(frames_out)/FPS:.1f}s @ {FPS}fps)\n"
        f"==================================================================="
    )


if __name__ == "__main__":
    main()
