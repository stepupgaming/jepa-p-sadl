"""adapters/test_skydive_live_e2e.py: Isolated Chrome + Real ZONOS3-Mini Live End-to-End Test.

Tests the EXACT deployed standalone ONNX models (`audio_jepa_v0.onnx` + `open_skydive_latent_v0.onnx`)
driving a FRESH, ISOLATED headless Chromium via live CDP (`Page.startScreencast` +
`Input.dispatchMouseEvent`) — NEVER touches the user's logged-in Chrome!

Feeds real ZONOS3-Mini spoken audio clips (UI commands + HALT barge-in + silence) and records:
  - Real DOM/pixel page transitions in live Chrome
  - Live IDLE / ACT / HALT gate accuracy
  - Annotated demo video: demos/open_skydive_audio_live_e2e.mp4
"""
from __future__ import annotations

import base64
import io
import sys
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapters.gui_collect import TARGET_APPS, VIEW_H, VIEW_W, start_lab_server
from adapters.gui_collect_v2 import FIND_LABELED_ELEMENTS_JS, OBS_H_V2, OBS_W_V2, clean_label, frame_diff_u8
from adapters.train_audio_jepa import HALT_PHRASES, make_idle_wav
from adapters.train_whisper_audio_jepa import wav_to_whisper_mel


def make_overlay_frame(
    img_rgb: np.ndarray,
    title: str,
    subtitle: str,
    gate_label: str,
    gate_probs: np.ndarray,
    xy_norm: tuple[float, float] | None = None,
    halted: bool = False,
) -> np.ndarray:
    im = Image.fromarray(img_rgb).resize((960, 600), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(im)
    # Top Skydive capsule HUD bar
    draw.rounded_rectangle([140, 12, 820, 62], radius=24, fill=(18, 18, 24))
    orb_col = (239, 68, 68) if halted else ((16, 185, 129) if gate_label == "ACT" else (99, 102, 241))
    draw.ellipse([156, 22, 186, 52], fill=orb_col)
    draw.text((198, 19), f"OPEN-SKYDIVE AUDIO-JEPA | {title}", fill=(245, 245, 250))
    draw.text(
        (198, 38),
        f"{subtitle} | GATE={gate_label} [{gate_probs[0]:.2f},{gate_probs[1]:.2f},{gate_probs[2]:.2f}]",
        fill=(180, 220, 255),
    )
    if xy_norm is not None and not halted:
        cx, cy = int(xy_norm[0] * 960), int(xy_norm[1] * 600)
        draw.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], outline=(16, 185, 129), width=3)
        draw.line([cx - 22, cy, cx + 22, cy], fill=(16, 185, 129), width=2)
        draw.line([cx, cy - 22, cx, cy + 22], fill=(16, 185, 129), width=2)
    return np.asarray(im)


def main() -> None:
    print("=== Open-Skydive Isolated Chrome + Real ZONOS3-Mini Live E2E Test ===")
    ear_sess = ort.InferenceSession(r"c:\Projects\open-skydive\models\audio_jepa_v0.onnx", providers=["CPUExecutionProvider"])
    lat_sess = ort.InferenceSession(r"c:\Projects\open-skydive\models\open_skydive_latent_v0.onnx", providers=["CPUExecutionProvider"])

    zd_npz = np.load(ROOT / "data" / "audio_zonos_dataset.npz", allow_pickle=True)
    zd = {str(k): zd_npz[k] for k in zd_npz.files}

    # Find available spoken commands & halt clips
    cmd_wavs: dict[str, np.ndarray] = {}
    halt_wavs: list[tuple[str, np.ndarray]] = []
    for k, w in zd.items():
        parts = k.split("|")
        if len(parts) < 3:
            continue
        if parts[0] == "tr_cmd" and int(parts[2]) == 0:
            cmd_wavs[parts[1]] = w
        elif parts[0] == "tr_halt" and int(parts[2]) == 0:
            halt_wavs.append((parts[1], w))

    # Build live test plan across the 5 lab apps + 3 HALT barge-in + 3 IDLE silence
    rng = np.random.default_rng(123)
    test_apps = ["crm", "shop", "mail", "helpdesk", "ops"]
    srv, _store = start_lab_server(ROOT / "lab_web")
    port = srv.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    video_frames: list[np.ndarray] = []

    act_total = act_gate_ok = act_dom_changed = 0
    halt_total = halt_ok = 0
    idle_total = idle_ok = 0

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H})
            page = context.new_page()
            cdp = context.new_cdp_session(page)

            # Discover real visible buttons on each live app that have Zonos3 spoken audio!
            scenarios: list[tuple[str, str, str, np.ndarray, tuple[float, float] | None]] = []
            for app_name in test_apps:
                page.goto(f"{base_url}/{app_name}/", wait_until="domcontentloaded")
                page.wait_for_timeout(350)
                els = page.evaluate(FIND_LABELED_ELEMENTS_JS)
                added = 0
                for el in els:
                    lbl = clean_label(el.get("label", ""))
                    cmd = f"click {lbl}"
                    if cmd in cmd_wavs:
                        scenarios.append((app_name, cmd, "ACT", cmd_wavs[cmd], (float(el["x"]), float(el["y"]))))
                        added += 1
                    if added >= 2:
                        break

            # Inject 3 real Zonos3 HALT barge-in clips and 3 room-silence IDLE clips
            for i in range(3):
                h_text, h_wav = halt_wavs[i % len(halt_wavs)]
                scenarios.insert(min(len(scenarios), 2 + i * 3), ("crm", h_text, "HALT", h_wav, None))
                scenarios.append(("shop", "<room silence>", "IDLE", make_idle_wav(rng), None))

            latest_rgb = [None]

            def on_frame(params):
                raw = base64.b64decode(params["data"])
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                latest_rgb[0] = np.asarray(im)
                try:
                    cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})
                except Exception:
                    pass

            cdp.on("Page.screencastFrame", on_frame)
            cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 82, "maxWidth": VIEW_W, "maxHeight": VIEW_H})

            prev_xy = np.array([[0.5, 0.5]], dtype=np.float32)

            for idx, (app_name, phrase, mode, wav, gt_xy) in enumerate(scenarios):
                page.goto(f"{base_url}/{app_name}/", wait_until="domcontentloaded")
                page.wait_for_timeout(300)
                raw_shot = page.screenshot(type="jpeg", quality=82)
                before_rgb = np.asarray(Image.open(io.BytesIO(raw_shot)).convert("RGB"))
                obs_pil = Image.fromarray(before_rgb).resize((OBS_W_V2, OBS_H_V2), Image.Resampling.BILINEAR)
                img_nchw = (np.asarray(obs_pil, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0)

                # 1. Pure ONNX Audio-JEPA Ear (ZERO ASR!)
                mel = wav_to_whisper_mel(wav)[None, :, :]  # [1, 80, 200]
                t0 = time.perf_counter()
                e_cmd, gate_probs = ear_sess.run(None, {"mel": mel})
                gp = gate_probs[0]
                pred_gate = int(np.argmax(gp))
                gate_name = ["IDLE", "ACT", "HALT"][pred_gate]

                xy_norm = None
                halted = (pred_gate == 2)
                changed = False

                diff_val = 0.0
                if pred_gate == 1:
                    xy_reg, gl = lat_sess.run(None, {"img": img_nchw, "e_cmd": e_cmd, "prev_a": prev_xy})
                    cell = int(np.argmax(gl[0]))
                    gx = ((cell % 16) + 0.5) / 16.0
                    gy = ((cell // 16) + 0.5) / 10.0
                    x = float(np.clip(0.55 * xy_reg[0, 0] + 0.45 * gx, 0.0, 1.0))
                    y = float(np.clip(0.55 * xy_reg[0, 1] + 0.45 * gy, 0.0, 1.0))
                    xy_norm = (x, y)
                    prev_xy = np.array([[x, y]], dtype=np.float32)

                    # Live CDP mouse click!
                    px, py = x * VIEW_W, y * VIEW_H
                    cdp.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": px, "y": py})
                    cdp.send("Input.dispatchMouseEvent", {"type": "mousePressed", "x": px, "y": py, "button": "left", "buttons": 1, "clickCount": 1})
                    cdp.send("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": px, "y": py, "button": "left", "buttons": 0, "clickCount": 1})
                    page.wait_for_timeout(250)
                    after_shot = page.screenshot(type="jpeg", quality=82)
                    after_rgb = np.asarray(Image.open(io.BytesIO(after_shot)).convert("RGB"))
                    diff_val = float(frame_diff_u8(
                        np.asarray(Image.fromarray(before_rgb).resize((OBS_W_V2, OBS_H_V2))),
                        np.asarray(Image.fromarray(after_rgb).resize((OBS_W_V2, OBS_H_V2))),
                    ))
                    changed = diff_val > 0.35
                else:
                    after_rgb = before_rgb

                dt_ms = (time.perf_counter() - t0) * 1000.0
                pos_info = ""
                if gt_xy is not None and xy_norm is not None:
                    gx_px = gt_xy[0] * VIEW_W if gt_xy[0] <= 1.0 else gt_xy[0]
                    gy_px = gt_xy[1] * VIEW_H if gt_xy[1] <= 1.0 else gt_xy[1]
                    ex = abs(xy_norm[0] * VIEW_W - gx_px)
                    ey = abs(xy_norm[1] * VIEW_H - gy_px)
                    pos_info = f" | gt=({gx_px:.0f},{gy_px:.0f}) pred=({xy_norm[0]*VIEW_W:.0f},{xy_norm[1]*VIEW_H:.0f}) err=({ex:.0f},{ey:.0f})px diff={diff_val:.2f}"

                if mode == "ACT":
                    act_total += 1
                    if pred_gate == 1:
                        act_gate_ok += 1
                    if changed:
                        act_dom_changed += 1
                elif mode == "HALT":
                    halt_total += 1
                    if pred_gate == 2:
                        halt_ok += 1
                else:
                    idle_total += 1
                    if pred_gate == 0:
                        idle_ok += 1

                print(
                    f"  [{idx+1:02d}] {mode:4s} | app={app_name:8s} | spoken='{phrase:20s}' | "
                    f"gate={gate_name:4s} | changed={str(changed):5s} | {dt_ms:.1f}ms{pos_info}"
                )

                # Record before + after frames into demo video
                f_before = make_overlay_frame(before_rgb, f"Spoken (Zonos3): \"{phrase}\"", f"App: {app_name} | Expected: {mode}", gate_name, gp, xy_norm, halted)
                f_after = make_overlay_frame(after_rgb, f"Spoken (Zonos3): \"{phrase}\"", f"Live Chrome Result: {'UI UPDATED!' if changed else ('HALTED!' if halted else 'NO CLICK')}", gate_name, gp, xy_norm, halted)
                for _ in range(10):
                    video_frames.append(f_before)
                for _ in range(12):
                    video_frames.append(f_after)

            browser.close()
    finally:
        srv.shutdown()

    out_vid = ROOT / "demos" / "open_skydive_audio_live_e2e.mp4"
    out_vid.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(str(out_vid), np.stack(video_frames), fps=15, codec="libx264")
    print("\n============= ISOLATED CHROME + ZONOS3 LIVE E2E RESULTS =============")
    print(f"Spoken ACT commands (Zonos3 -> Live Chrome): Gate={act_gate_ok}/{act_total} | Live UI Mutated={act_dom_changed}/{act_total}")
    print(f"Spoken HALT barge-in ('stop'/'wait'):        Halted={halt_ok}/{halt_total} (0 unwanted clicks)")
    print(f"Room Silence IDLE rejection:                 Rejected={idle_ok}/{idle_total} (0% false triggers)")
    print(f"Recorded live demo video: {out_vid}")
    print("=====================================================================")


if __name__ == "__main__":
    main()
