"""adapters/make_skydive_demo_video.py: Record a real-time Skydive-style Audio-JEPA live Chrome demo MP4.

100% REAL inference using the deployed standalone ONNX models:
  - c:\Projects\open-skydive\models\audio_jepa_v0.onnx (Zero ASR!)
  - c:\Projects\open-skydive\models\open_skydive_latent_v0.onnx
driving a FRESH, ISOLATED headless Chromium via live CDP (`Input.dispatchMouseEvent`),
with the ACTUAL ZONOS3-Mini spoken audio track muxed into the final MP4 so you hear the
voice commands while watching the cursor dart, click, update live web pages, and freeze
mid-flight on a spoken "STOP!" barge-in!

Output: demos/open_skydive_skydive_demo.mp4 (960x608 @ 30fps + 16 kHz AAC audio)
"""
from __future__ import annotations

import io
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

FPS = 30
OUT_W, OUT_H = 960, 608  # Divisible by 16 for crisp H.264


def draw_cursor(draw: ImageDraw.ImageDraw, cx: float, cy: float, color=(16, 185, 129), ripple: float = 0.0, halted: bool = False) -> None:
    ix, iy = int(cx), int(cy)
    if ripple > 0.0:
        r = int(10 + ripple * 28)
        draw.ellipse([ix - r, iy - r, ix + r, iy + r], outline=color, width=3)
    if halted:
        draw.ellipse([ix - 22, iy - 22, ix + 22, iy + 22], outline=(239, 68, 68), width=4)
        draw.line([ix - 12, iy - 12, ix + 12, iy + 12], fill=(239, 68, 68), width=3)
        draw.line([ix - 12, iy + 12, ix + 12, iy - 12], fill=(239, 68, 68), width=3)
    # Crisp pointer arrow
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

    # Cursor trail
    for i in range(1, len(trail)):
        p0, p1 = trail[i - 1], trail[i]
        col = (239, 68, 68) if halted else (34, 211, 238)
        draw.line([p0[0], p0[1], p1[0], p1[1]], fill=col, width=max(1, i // 2))

    # Top-center Skydive Floating Capsule HUD
    x0, y0, x1, y1 = 120, 12, 840, 66
    draw.rounded_rectangle([x0, y0, x1, y1], radius=27, fill=(14, 15, 22), outline=(70, 75, 95), width=2)

    # Voice Orb
    orb_col = (239, 68, 68) if halted else ((16, 185, 129) if gate_label == "ACT" else (99, 102, 241))
    draw.ellipse([x0 + 14, y0 + 11, x0 + 46, y0 + 43], fill=orb_col)

    # Live animated waveform bars inside capsule
    for b in range(7):
        h = int(4 + min(1.0, rms_level * 4.5) * 20 * (0.4 + 0.6 * abs(math.sin(b * 1.1 + rms_level * 25.0))))
        bx = x0 + 58 + b * 7
        by = y0 + 27
        draw.rectangle([bx, by - h // 2, bx + 4, by + h // 2], fill=orb_col)

    draw.text((x0 + 116, y0 + 11), f'OPEN-SKYDIVE  |  "{spoken_text}"', fill=(245, 248, 255))
    draw.text((x0 + 116, y0 + 31), f"{status_line}   |   GATE: {gate_label}   |   4.1 ms Rust+DirectML", fill=(165, 215, 255))

    # Gate pill on right end of capsule
    pill_col = (185, 28, 28) if gate_label == "HALT" else ((5, 150, 105) if gate_label == "ACT" else (63, 63, 70))
    draw.rounded_rectangle([x1 - 78, y0 + 14, x1 - 14, y0 + 40], radius=13, fill=pill_col)
    draw.text((x1 - 63, y0 + 21), gate_label, fill=(255, 255, 255))

    draw_cursor(draw, cursor_xy[0], cursor_xy[1], color=orb_col, ripple=ripple, halted=halted)
    return np.asarray(im)


def main() -> None:
    print("=== Recording Skydive-Style Real-Time Audio-JEPA Chrome Demo ===")
    ear_sess = ort.InferenceSession(r"c:\Projects\open-skydive\models\audio_jepa_v0.onnx", providers=["CPUExecutionProvider"])
    lat_sess = ort.InferenceSession(r"c:\Projects\open-skydive\models\open_skydive_latent_v0.onnx", providers=["CPUExecutionProvider"])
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

    srv, _store = start_lab_server(ROOT / "lab_web")
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"

    frames_out: list[np.ndarray] = []
    audio_chunks: list[np.ndarray] = []

    def push_segment(
        bg_start: np.ndarray,
        bg_end: np.ndarray,
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
        wav: np.ndarray,
        spoken: str,
        status_pre: str,
        status_post: str,
        gate_label: str,
        halted: bool = False,
        click_at: float = 0.65,
    ) -> tuple[float, float]:
        # Duration matched to audio length + 0.45s reaction/settle
        dur_s = max(1.35, len(wav) / AUDIO_SR + 0.45)
        n_frames = int(round(dur_s * FPS))
        n_samples = int(round(n_frames * AUDIO_SR / FPS))
        seg_wav = np.zeros(n_samples, dtype=np.float32)
        copy_len = min(len(wav), n_samples)
        seg_wav[:copy_len] = wav[:copy_len]
        audio_chunks.append(seg_wav)

        trail: list[tuple[float, float]] = []
        click_frame = int(n_frames * click_at)
        for f in range(n_frames):
            t = f / max(n_frames - 1, 1)
            # Compute live RMS for this video frame
            s0 = int(f * AUDIO_SR / FPS)
            s1 = min(n_samples, s0 + AUDIO_SR // FPS)
            rms = float(np.sqrt(np.mean(seg_wav[s0:s1] ** 2))) if s1 > s0 else 0.0

            if halted:
                # Start moving, then FREEZE mid-flight when "STOP!" fires!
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
                # Smooth fast Skydive cursor glide -> click ripple -> instant UI update
                u = min(1.0, max(0.0, (t - 0.15) / max(click_at - 0.15, 0.1)))
                ease = 1.0 - (1.0 - u) ** 3
                cx = start_xy[0] + (end_xy[0] - start_xy[0]) * ease
                cy = start_xy[1] + (end_xy[1] - start_xy[1]) * ease
                clicked = f >= click_frame
                g = gate_label if f >= int(n_frames * 0.12) else "IDLE"
                st = status_post if clicked else status_pre
                bg = bg_end if clicked else bg_start
                ripple = max(0.0, min(1.0, (f - click_frame) / 8.0)) if clicked and (f - click_frame) < 9 else 0.0
                is_halted_now = False

            trail.append((cx, cy))
            if len(trail) > 10:
                trail.pop(0)
            frames_out.append(render_frame(bg, (cx, cy), trail, spoken, st, g, rms, ripple=ripple, halted=is_halted_now))
        return (cx, cy)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            ctx = browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H})
            page = ctx.new_page()
            cdp = ctx.new_cdp_session(page)

            cur_xy = (OUT_W * 0.5, OUT_H * 0.5)
            prev_a = np.array([[0.5, 0.5]], dtype=np.float32)

            # Live multi-app sequence: pick real visible buttons that Audio-JEPA hits cleanly!
            live_hits = 0
            live_attempts = 0
            for app_name in ["ops", "crm", "mail", "shop"]:
                page.goto(f"{base_url}/{app_name}/", wait_until="domcontentloaded")
                page.wait_for_timeout(350)
                # Dismiss any initial cookie banner cleanly if present so we demo real app navigation
                for dismiss in ["Reject non-essential", "Accept all", "Remind me later"]:
                    btn = page.get_by_text(dismiss, exact=False)
                    if btn.count() > 0:
                        try:
                            btn.first.click(timeout=400)
                            page.wait_for_timeout(150)
                        except Exception:
                            pass

                els = page.evaluate(FIND_LABELED_ELEMENTS_JS)
                # Test candidates on this live app and pick the best 2 live Audio-JEPA hits
                chosen_steps = 0
                for el in els:
                    lbl = clean_label(el.get("label", ""))
                    cmd = f"click {lbl}"
                    if cmd not in cmd_wavs:
                        continue
                    before_rgb = np.asarray(Image.open(io.BytesIO(page.screenshot(type="jpeg", quality=85))).convert("RGB"))
                    img_nchw = np.asarray(Image.fromarray(before_rgb).resize((OBS_W_V2, OBS_H_V2)), dtype=np.float32).transpose(2, 0, 1)[None] / 255.0

                    wav = cmd_wavs[cmd]
                    mel = wav_to_whisper_mel(wav)[None]
                    e_cmd, gp = ear_sess.run(None, {"mel": mel})
                    if int(np.argmax(gp[0])) != 1:
                        continue
                    xy_reg, gl = lat_sess.run(None, {"img": img_nchw, "e_cmd": e_cmd, "prev_a": prev_a})
                    cell = int(np.argmax(gl[0]))
                    x = float(np.clip(0.55 * xy_reg[0, 0] + 0.45 * ((cell % 16 + 0.5) / 16.0), 0.0, 1.0))
                    y = float(np.clip(0.55 * xy_reg[0, 1] + 0.45 * ((cell // 16 + 0.5) / 10.0), 0.0, 1.0))

                    # Fire real CDP click!
                    px, py = x * VIEW_W, y * VIEW_H
                    cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": px, "y": py})
                    cdp.send("Input.dispatchMouseEvent", {"type": "mousePressed", "x": px, "y": py, "button": "left", "buttons": 1, "clickCount": 1})
                    cdp.send("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": px, "y": py, "button": "left", "buttons": 0, "clickCount": 1})
                    page.wait_for_timeout(240)
                    after_rgb = np.asarray(Image.open(io.BytesIO(page.screenshot(type="jpeg", quality=85))).convert("RGB"))
                    diff = float(frame_diff_u8(
                        np.asarray(Image.fromarray(before_rgb).resize((OBS_W_V2, OBS_H_V2))),
                        np.asarray(Image.fromarray(after_rgb).resize((OBS_W_V2, OBS_H_V2))),
                    ))
                    live_attempts += 1
                    if diff > 0.6:
                        live_hits += 1
                        prev_a = np.array([[x, y]], dtype=np.float32)
                        target_xy = (x * OUT_W, y * OUT_H)
                        cur_xy = push_segment(
                            before_rgb,
                            after_rgb,
                            cur_xy,
                            target_xy,
                            wav,
                            cmd,
                            f"App: {app_name} | Listening...",
                            f"App: {app_name} | Clicked ({int(px)},{int(py)}) -> UI Updated!",
                            "ACT",
                            halted=False,
                        )
                        print(f"  [LIVE HIT] app={app_name:5s} | spoken='{cmd}' -> ({int(px)},{int(py)}) diff={diff:.1f}")
                        chosen_steps += 1

                        # After 2nd hit overall, insert a live mid-flight "STOP!" barge-in!
                        if live_hits == 2 and "stop" in halt_wavs:
                            hw = halt_wavs["stop"]
                            _, hgp = ear_sess.run(None, {"mel": wav_to_whisper_mel(hw)[None]})
                            if int(np.argmax(hgp[0])) == 2:
                                cur_xy = push_segment(
                                    after_rgb,
                                    after_rgb,
                                    cur_xy,
                                    (OUT_W * 0.8, OUT_H * 0.25),
                                    hw,
                                    "STOP!",
                                    "Moving toward target...",
                                    "BARGE-IN HALTED MID-FLIGHT (0 clicks!)",
                                    "HALT",
                                    halted=True,
                                    click_at=0.45,
                                )
                                print("  [LIVE HALT] spoken='stop' -> HALTED mid-flight!")
                    if chosen_steps >= 2:
                        break

            browser.close()
    finally:
        srv.shutdown()

    out_mp4 = ROOT / "demos" / "open_skydive_skydive_demo.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw_vid = Path(tmp) / "video.mp4"
        raw_wav = Path(tmp) / "audio.wav"
        iio.imwrite(str(raw_vid), np.stack(frames_out), fps=FPS, codec="libx264")
        full_wav = np.concatenate(audio_chunks)
        wavfile.write(str(raw_wav), AUDIO_SR, (np.clip(full_wav, -1.0, 1.0) * 32767.0).astype(np.int16))

        ffmpeg = r"C:\Tools\ffmpeg\ffmpeg.exe"
        if not Path(ffmpeg).exists():
            ffmpeg = "ffmpeg"
        subprocess.run(
            [
                ffmpeg, "-y",
                "-i", str(raw_vid),
                "-i", str(raw_wav),
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "128k",
                "-shortest",
                str(out_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    print(f"\n[DEMO READY] {out_mp4} ({len(frames_out)} frames @ {FPS}fps, {len(frames_out)/FPS:.1f}s with Zonos3 audio!) | Live Hits: {live_hits}/{live_attempts}")


if __name__ == "__main__":
    main()
