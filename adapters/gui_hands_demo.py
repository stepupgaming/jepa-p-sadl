"""
adapters/gui_hands_demo.py: Slick Live Chromium MP4 Demo of English-Commanded
Parallel Diffusion + 256x160 GUI-JEPA Hands (ZERO Target Screenshots, ZERO VLM Loop!).

For 15 live 2-step tasks across nodecode-desktop's real offline CUA lab apps
(crm, mail, shop, ops, travel):
  1. Generates a real 2-step visibly-changing UI workflow and records ONLY its English
     command from the DOM labels (e.g. 'click deals, then click new deal') + ground-truth
     end screen for strict post-hoc grading.
  2. Resets Chromium and hands ONLY (live browser, English prompt) to our trained
     TextConditionedDiffusionHands + 256x160 GUI-JEPA-P + SADL model.
  3. Model imagines the goal screen in JEPA latent space, denoises 8 full 2-step click
     plans in parallel in 3 steps, verifies all 8 plans in GUI-JEPA, snaps to live DOM
     buttons, and executes the clicks in real Chromium!
  4. Renders a slick 1280x900 @ 30fps H.264 MP4 video (demos/gui_text_diffusion_jepa.mp4)
     with smooth gliding cursor animation, glowing click ripples, diffused cyan P1->P2
     plan path, Qwen tool-call prompt bar, and honest PASS/MISS grading.
"""

import argparse
import io
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.gui_collect import LAB_WEB_DIR, TARGET_APPS, VIEW_H, VIEW_W, start_lab_server
from adapters.gui_collect_v2 import FIND_LABELED_ELEMENTS_JS, OBS_H_V2, OBS_W_V2, clean_label, frame_diff_u8
from adapters.gui_world_v2 import (
    GRID_H,
    GRID_W,
    TOK_STOP,
    TextConditionedDiffusionHands,
    batch_encode_prompts,
    build_gui_world_model_v2,
)
from adapters.train_gui_hands import score_plans_v2

HUD_H = 100
OUT_W = VIEW_W
OUT_H = VIEW_H + HUD_H


def grab_both_v2(page) -> tuple[Image.Image, np.ndarray]:
    png = page.screenshot(type="png")
    full_im = Image.open(io.BytesIO(png)).convert("RGB")
    obs_im = full_im.resize((OBS_W_V2, OBS_H_V2), Image.BILINEAR)
    arr = np.transpose(np.asarray(obs_im, dtype=np.uint8), (2, 0, 1)).copy()
    return full_im, arr


def snap_token_to_dom(tok: int, elements: list[dict]) -> dict | None:
    if not elements or tok >= GRID_W * GRID_H:
        return None
    gx = tok % GRID_W
    gy = tok // GRID_W
    tx = (gx + 0.5) / float(GRID_W) * VIEW_W
    ty = (gy + 0.5) / float(GRID_H) * VIEW_H
    return min(elements, key=lambda e: (e["x"] - tx) ** 2 + (e["y"] - ty) ** 2)


def tok_to_xy(tok: int) -> tuple[int, int] | None:
    if tok >= GRID_W * GRID_H:
        return None
    gx = tok % GRID_W
    gy = tok // GRID_W
    return int((gx + 0.5) / float(GRID_W) * VIEW_W), int((gy + 0.5) / float(GRID_H) * VIEW_H)


@torch.no_grad()
def plan_from_english(
    wm,
    hands: TextConditionedDiffusionHands,
    cur_obs: np.ndarray,
    prompt: str,
    device,
    num_samples: int = 8,
    num_steps: int = 3,
):
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    obs_t = torch.from_numpy(cur_obs).float().unsqueeze(0).to(device) / 255.0
    p_ids = batch_encode_prompts([prompt], device)

    with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        _, _, z_cur, _ = wm.encode(obs_t)
        cands, gprobs_hat = hands.sample_plans(z_cur, p_ids, num_samples=num_samples, num_steps=num_steps, temperature=0.7)
        energies = score_plans_v2(wm, z_cur, gprobs_hat, cands)

    best_k = int(energies[0].argmin().item())
    best_plan = cands[0, best_k].tolist()

    if device.type == "cuda":
        torch.cuda.synchronize()
    plan_ms = (time.perf_counter() - t0) * 1000.0
    return best_plan, plan_ms


def load_font(size: int, bold: bool = False):
    names = ["consolab.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["consola.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default()


F_TITLE = load_font(20, bold=True)
F_PROMPT = load_font(19, bold=True)
F_MED = load_font(15, bold=False)
F_SM = load_font(13, bold=True)


def draw_cursor(draw: ImageDraw.ImageDraw, x: float, y: float):
    """Draw a crisp pointer cursor with cyan glow."""
    ix, iy = int(x), int(y) + HUD_H
    pts = [(ix, iy), (ix, iy + 24), (ix + 6, iy + 19), (ix + 11, iy + 28), (ix + 15, iy + 26), (ix + 10, iy + 17), (ix + 18, iy + 17)]
    draw.polygon(pts, fill=(255, 255, 255), outline=(15, 20, 30))
    draw.ellipse([ix - 4, iy - 4, ix + 4, iy + 4], fill=(0, 235, 255))


def render_frame(
    browser_im: Image.Image,
    app: str,
    task_idx: int,
    total_tasks: int,
    prompt: str,
    plan_ms: float | None,
    status: str,
    status_col: tuple[int, int, int],
    score_str: str,
    plan_pts: list[tuple[int, int]] | None = None,
    cursor_xy: tuple[float, float] | None = None,
    ripple_xy: tuple[float, float] | None = None,
    ripple_r: int = 0,
) -> Image.Image:
    canvas = Image.new("RGB", (OUT_W, OUT_H), (12, 15, 22))
    canvas.paste(browser_im, (0, HUD_H))
    draw = ImageDraw.Draw(canvas)

    # Top sleek dark HUD
    draw.rectangle([0, 0, OUT_W, HUD_H], fill=(14, 18, 27))
    draw.line([(0, HUD_H - 1), (OUT_W, HUD_H - 1)], fill=(0, 210, 245), width=2)

    # Row 1: Title + App badge
    draw.text((20, 10), f"360-JEPA HANDS  |  256x160 GUI-JEPA + PARALLEL DIFFUSION  |  APP: {app.upper()}", fill=(220, 232, 250), font=F_TITLE)

    # Row 2: Glowing Qwen tool-call prompt box
    draw.rounded_rectangle([18, 44, OUT_W - 290, 86], radius=8, fill=(22, 30, 46), outline=(0, 195, 235), width=2)
    prompt_disp = f'ui_hands("{prompt}")'
    if len(prompt_disp) > 74:
        prompt_disp = prompt_disp[:71] + '...")'
    draw.text((32, 54), prompt_disp, fill=(105, 245, 255), font=F_PROMPT)

    # Status pill + latency on right
    pill_x0 = OUT_W - 268
    draw.rounded_rectangle([pill_x0, 12, OUT_W - 18, 52], radius=8, fill=status_col)
    draw.text((pill_x0 + 16, 21), status, fill=(10, 14, 20), font=F_TITLE)

    ms_s = f"{plan_ms:.1f} ms" if plan_ms is not None else "-- ms"
    draw.text((pill_x0 + 4, 62), f"Task {task_idx}/{total_tasks} | {ms_s} | {score_str}", fill=(165, 185, 215), font=F_MED)

    # Multi-step diffused plan path (cyan dashed/solid line + P1/P2 markers)
    if plan_pts:
        pts_h = [(px, py + HUD_H) for (px, py) in plan_pts]
        for i in range(len(pts_h) - 1):
            draw.line([pts_h[i], pts_h[i + 1]], fill=(0, 230, 255), width=3)
        for i, (px, py) in enumerate(pts_h):
            r = 13 if i == 0 else 10
            col = (0, 255, 200) if i == 0 else (0, 195, 255)
            draw.ellipse([px - r, py - r, px + r, py + r], outline=col, width=3)
            draw.rounded_rectangle([px + 14, py - 12, px + 44, py + 8], radius=4, fill=(14, 18, 27), outline=col, width=1)
            draw.text((px + 20, py - 9), f"P{i+1}", fill=col, font=F_SM)

    # Click ripple
    if ripple_xy is not None and ripple_r > 0:
        rx, ry = int(ripple_xy[0]), int(ripple_xy[1]) + HUD_H
        draw.ellipse([rx - ripple_r, ry - ripple_r, rx + ripple_r, ry + ripple_r], outline=(255, 65, 145), width=4)
        if ripple_r > 12:
            r2 = ripple_r - 12
            draw.ellipse([rx - r2, ry - r2, rx + r2, ry + r2], outline=(0, 235, 255), width=2)

    # Smooth cursor
    if cursor_xy is not None:
        draw_cursor(draw, cursor_xy[0], cursor_xy[1])

    # Sleek bottom-right telemetry badge
    bx, by, bw, bh = OUT_W - 320, OUT_H - 96, 302, 78
    draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=8, fill=(14, 18, 27), outline=(55, 75, 105), width=2)
    draw.text((bx + 12, by + 10), "INPUT: English Prompt ONLY", fill=(105, 245, 255), font=F_SM)
    draw.text((bx + 12, by + 30), "ZERO Target Screenshots | ZERO VLM", fill=(215, 225, 240), font=F_SM)
    draw.text((bx + 12, by + 50), f"Diffusion (8x2 plans) + JEPA Verify", fill=(145, 235, 170), font=F_SM)

    return canvas


def run_hands_demo(
    jepa_ckpt: str = "checkpoints/gui_jepa_v2.pt",
    hands_ckpt: str = "checkpoints/gui_text_hands.pt",
    num_tasks: int = 15,
    port: int = 17630,
    seed: int = 360,
    out_video: str = "demos/gui_text_diffusion_jepa.mp4",
    out_json: str = "results_gui_hands_live.json",
):
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wm = build_gui_world_model_v2(d_model=192, n_heads=6, pred_layers=4, num_prototypes=64, use_sadl=True, sadl_weight=0.15).to(device)
    wm.load_state_dict(torch.load(jepa_ckpt, map_location=device, weights_only=True))
    wm.eval()

    hands = TextConditionedDiffusionHands(d_model=192, n_heads=6, num_prototypes=64, max_horizon=2).to(device)
    hands.load_state_dict(torch.load(hands_ckpt, map_location=device, weights_only=True))
    hands.eval()

    # GPU Warmup
    with torch.no_grad():
        dummy = torch.zeros(1, 3, OBS_H_V2, OBS_W_V2, device=device)
        _, _, zd, _ = wm.encode(dummy)
        pid = batch_encode_prompts(["click orders then pending"], device)
        c, gp = hands.sample_plans(zd, pid, num_samples=8, num_steps=3)
        _ = score_plans_v2(wm, zd, gp, c)
        if device.type == "cuda":
            torch.cuda.synchronize()

    avail_apps = [a for a in TARGET_APPS if (LAB_WEB_DIR / a / "index.html").is_file()]
    srv, store = start_lab_server(LAB_WEB_DIR, port=port)
    base_url = f"http://127.0.0.1:{port}"

    vpath = Path(out_video)
    vpath.parent.mkdir(parents=True, exist_ok=True)
    fps = 30
    ff = subprocess.Popen(
        [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{OUT_W}x{OUT_H}", "-pix_fmt", "rgb24", "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-preset", "fast",
            str(vpath),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    def emit(im: Image.Image, n: int = 1):
        b = im.tobytes()
        for _ in range(n):
            ff.stdin.write(b)

    hits = 0
    rand_hits = 0
    latencies = []
    logs = []
    cur_mouse = (VIEW_W * 0.5, VIEW_H * 0.5)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H})
        page = context.new_page()

        collected = 0
        attempts = 0
        while collected < num_tasks and attempts < num_tasks * 6:
            attempts += 1
            app = avail_apps[collected % len(avail_apps)]

            # 1. Sample a real 2-step visibly-changing labeled workflow to get (prompt, ground_truth_end_screen)
            store.reset(app)
            page.goto(f"{base_url}/{app}/", wait_until="load", timeout=10000)
            page.wait_for_timeout(110)
            _, start_obs = grab_both_v2(page)

            prev_obs = start_obs
            picked_labels = []
            for _ in range(2):
                els = page.evaluate(FIND_LABELED_ELEMENTS_JS)
                if not els:
                    break
                rng.shuffle(els)
                moved = False
                for el in els[:5]:
                    lbl = clean_label(el["label"])
                    if not lbl:
                        continue
                    try:
                        page.mouse.click(el["x"], el["y"])
                        page.wait_for_timeout(85)
                    except Exception:
                        continue
                    _, cand_obs = grab_both_v2(page)
                    if frame_diff_u8(prev_obs, cand_obs) >= 1.0:
                        prev_obs = cand_obs
                        picked_labels.append(lbl)
                        moved = True
                        break
                if not moved:
                    break

            if len(picked_labels) < 2 or frame_diff_u8(start_obs, prev_obs) < 1.5:
                continue

            gt_end_obs = prev_obs
            prompt = f"click {picked_labels[0]}, then click {picked_labels[1]}"
            collected += 1

            # 2. Reset Chromium and run English-Prompt Diffusion + GUI-JEPA Hands (ZERO target screenshots!)
            store.reset(app)
            page.goto(f"{base_url}/{app}/", wait_until="load", timeout=10000)
            page.wait_for_timeout(110)
            live_im, live_obs = grab_both_v2(page)
            score_s = f"Score {hits}/{collected-1}"

            # Brief intro frame showing prompt
            emit(
                render_frame(
                    live_im, app, collected, num_tasks, prompt, None,
                    "NEW COMMAND", (80, 190, 255), score_s, cursor_xy=cur_mouse,
                ),
                n=14,
            )

            # Plan full 2-step trajectory in parallel from English prompt!
            plan_toks, p_ms = plan_from_english(wm, hands, live_obs, prompt, device, num_samples=8, num_steps=3)
            latencies.append(p_ms)

            # Execute step 0 and step 1 (re-snapping step 1 to the newly rendered DOM!)
            ok = False
            plan_pts_vis = [pt for tk in plan_toks if (pt := tok_to_xy(tk)) is not None]

            for step_i in range(2):
                els = page.evaluate(FIND_LABELED_ELEMENTS_JS)
                if not els:
                    break
                if step_i == 0:
                    tok = plan_toks[0]
                    step_ms = p_ms
                else:
                    # Closed-loop re-plan on the new screen for step 2 using the remaining sub-goal!
                    sub_prompt = f"click {picked_labels[1]}"
                    sub_toks, step_ms = plan_from_english(wm, hands, live_obs, sub_prompt, device, num_samples=8, num_steps=3)
                    latencies.append(step_ms)
                    tok = sub_toks[0] if sub_toks[0] != TOK_STOP else plan_toks[1]
                    pt_new = tok_to_xy(tok)
                    plan_pts_vis = [pt_new] if pt_new else []

                if tok == TOK_STOP:
                    break

                el = snap_token_to_dom(tok, els)
                tx, ty = (float(el["x"]), float(el["y"])) if el else (float(tok_to_xy(tok)[0]), float(tok_to_xy(tok)[1]))
                if plan_pts_vis:
                    plan_pts_vis[0] = (int(tx), int(ty))

                # Show diffused plan overlay
                emit(
                    render_frame(
                        live_im, app, collected, num_tasks, prompt, step_ms,
                        f"PLAN STEP {step_i+1}", (0, 225, 255), score_s,
                        plan_pts=plan_pts_vis, cursor_xy=cur_mouse,
                    ),
                    n=10,
                )

                # Smoothly glide cursor from cur_mouse -> (tx, ty)
                sx, sy = cur_mouse
                glide_n = 10
                for g in range(1, glide_n + 1):
                    u = g / float(glide_n)
                    ease = 1.0 - (1.0 - u) ** 3
                    cx = sx + (tx - sx) * ease
                    cy = sy + (ty - sy) * ease
                    emit(
                        render_frame(
                            live_im, app, collected, num_tasks, prompt, step_ms,
                            f"CLICK {step_i+1}/2", (255, 115, 175), score_s,
                            plan_pts=plan_pts_vis, cursor_xy=(cx, cy),
                        ),
                        n=1,
                    )
                cur_mouse = (tx, ty)

                # Click ripple animation
                for r in [8, 16, 24, 34, 44]:
                    emit(
                        render_frame(
                            live_im, app, collected, num_tasks, prompt, step_ms,
                            f"CLICK {step_i+1}/2", (255, 80, 155), score_s,
                            plan_pts=plan_pts_vis, cursor_xy=cur_mouse, ripple_xy=cur_mouse, ripple_r=r,
                        ),
                        n=1,
                    )

                try:
                    page.mouse.click(tx, ty)
                    page.wait_for_timeout(100)
                except Exception:
                    pass

                live_im, live_obs = grab_both_v2(page)
                if frame_diff_u8(live_obs, gt_end_obs) < 1.0:
                    ok = True
                    break

            if ok:
                hits += 1
                emit(
                    render_frame(
                        live_im, app, collected, num_tasks, prompt, latencies[-1],
                        "VERIFIED PASS", (70, 240, 135), f"Score {hits}/{collected}", cursor_xy=cur_mouse,
                    ),
                    n=24,
                )
            else:
                emit(
                    render_frame(
                        live_im, app, collected, num_tasks, prompt, latencies[-1],
                        "MISSED GOAL", (255, 95, 95), f"Score {hits}/{collected}", cursor_xy=cur_mouse,
                    ),
                    n=20,
                )

            # 3. Random baseline check
            store.reset(app)
            page.goto(f"{base_url}/{app}/", wait_until="load", timeout=10000)
            page.wait_for_timeout(100)
            r_ok = False
            for _ in range(2):
                els = page.evaluate(FIND_LABELED_ELEMENTS_JS)
                if not els:
                    break
                el = rng.choice(els)
                try:
                    page.mouse.click(el["x"], el["y"])
                    page.wait_for_timeout(85)
                except Exception:
                    pass
                _, r_obs = grab_both_v2(page)
                if frame_diff_u8(r_obs, gt_end_obs) < 1.0:
                    r_ok = True
                    break
            if r_ok:
                rand_hits += 1

            logs.append({"task": collected, "app": app, "prompt": prompt, "pass": ok, "rand_pass": r_ok})
            print(
                f"  Task {collected:2d}/{num_tasks} [{app:6s}] | {'PASS' if ok else 'FAIL'} | \"{prompt}\"",
                flush=True,
            )

        browser.close()
    srv.shutdown()

    ff.stdin.close()
    ff.wait()

    summary = {
        "tasks_evaluated": collected,
        "english_hands_success_pct": (hits / max(collected, 1)) * 100.0,
        "random_success_pct": (rand_hits / max(collected, 1)) * 100.0,
        "avg_plan_ms": float(np.mean(latencies)) if latencies else 0.0,
        "video_path": str(vpath.resolve()),
        "tasks": logs,
    }
    Path(out_json).write_text(json.dumps(summary, indent=2))
    print(f"\n=== LIVE ENGLISH-COMMAND CHROMIUM DEMO ({collected} real 2-step tasks, ZERO target screenshots) ===")
    print(f"  Random-Click Baseline:                  {rand_hits:2d}/{collected} ({summary['random_success_pct']:5.1f}%)")
    print(f"  English Diffusion + 256x160 GUI-JEPA:   {hits:2d}/{collected} ({summary['english_hands_success_pct']:5.1f}%) | {summary['avg_plan_ms']:.2f} ms/plan")
    print(f"  Recorded MP4 demo ->                    {vpath.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=15)
    args = parser.parse_args()
    run_hands_demo(num_tasks=args.tasks)
