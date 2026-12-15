"""
adapters/gui_diffusion_demo.py: Live Multi-Step Chromium Benchmark + MP4 Demo Recorder
for Tiny Parallel Discrete Diffusion Planner + GUI-JEPA-P + SADL.

Evaluates 3 agents head-to-head on identical live 2-step Chromium UI tasks across
nodecode-desktop's offline CUA lab apps (crm, mail, shop, ops, travel):
  1. Random-Click Baseline
  2. Greedy 1-Step GUI-JEPA (myopic lookahead over all live DOM buttons)
  3. Parallel Discrete Diffusion Planner (T=3 steps, K=16 full plans in parallel) + GUI-JEPA Verifier

Records the live Diffusion + GUI-JEPA runs to a crisp 1280x880 H.264 MP4 video
(demos/gui_diffusion_jepa.mp4) with:
  - Top HUD bar (App, Task #, Plan latency in ms, Step count, Match status)
  - Bottom-right Picture-in-Picture showing the exact Target Goal Screen
  - Overlaid cyan multi-step plan path + click crosshair animation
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

from adapters.gui_collect import (
    FIND_ELEMENTS_JS,
    LAB_WEB_DIR,
    OBS_H,
    OBS_W,
    TARGET_APPS,
    VIEW_H,
    VIEW_W,
    start_lab_server,
)
from adapters.gui_live_eval import choose_best_click_jepa, frame_diff
from adapters.gui_world import build_gui_world_model
from adapters.train_gui_diffusion import (
    GRID_H,
    GRID_W,
    TOK_SCROLL_DOWN,
    TOK_SCROLL_UP,
    TOK_STOP,
    VOCAB_SIZE,
    score_plans_with_jepa,
)
from jepa_core.planners import DiscreteDiffusionPlanner

HUD_H = 80
OUT_W = VIEW_W
OUT_H = VIEW_H + HUD_H


def grab_both(page) -> tuple[Image.Image, np.ndarray]:
    """Capture full 1280x800 PIL image AND 128x80 (3, H, W) uint8 observation."""
    png = page.screenshot(type="png")
    full_im = Image.open(io.BytesIO(png)).convert("RGB")
    obs_im = full_im.resize((OBS_W, OBS_H), Image.BILINEAR)
    arr = np.transpose(np.asarray(obs_im, dtype=np.uint8), (2, 0, 1))
    return full_im, arr


def snap_token_to_element(tok: int, elements: list[dict]) -> dict | None:
    """Snap a discrete 16x10 grid click token to the nearest live clickable DOM element."""
    if not elements or tok >= GRID_W * GRID_H:
        return None
    gx = tok % GRID_W
    gy = tok // GRID_W
    tx = (gx + 0.5) / float(GRID_W) * VIEW_W
    ty = (gy + 0.5) / float(GRID_H) * VIEW_H
    best_el = min(elements, key=lambda e: (e["x"] - tx) ** 2 + (e["y"] - ty) ** 2)
    return best_el


def token_to_xy(tok: int) -> tuple[int, int] | None:
    if tok >= GRID_W * GRID_H:
        return None
    gx = tok % GRID_W
    gy = tok // GRID_W
    return int((gx + 0.5) / float(GRID_W) * VIEW_W), int((gy + 0.5) / float(GRID_H) * VIEW_H)


@torch.no_grad()
def plan_with_diffusion_jepa(
    wm,
    planner: DiscreteDiffusionPlanner,
    cur_frame: np.ndarray,
    z_goal: torch.Tensor,
    goal_probs: torch.Tensor,
    elements: list[dict],
    device,
    num_samples: int = 16,
    num_steps: int = 3,
):
    """
    1. Encode current screen in GUI-JEPA
    2. Denoise K=16 full 3-step plans in parallel in T=3 diffusion steps
    3. Score all 16 full plans in parallel through frozen GUI-JEPA
    4. Snap best plan's step-0 click to the nearest live DOM button
    Returns (best_action_dict, full_plan_tokens_list, plan_ms).
    """
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    cur_t = torch.from_numpy(cur_frame).float().unsqueeze(0).to(device) / 255.0
    with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        _, _, z_cur, _ = wm.encode(cur_t)
        cands = planner.sample(z_cur, z_goal, horizon=3, num_samples=num_samples, num_steps=num_steps, temperature=0.85)
        energies = score_plans_with_jepa(wm, z_cur, goal_probs, cands)  # (1, K)

    best_k = int(energies[0].argmin().item())
    best_plan = cands[0, best_k].tolist()

    if device.type == "cuda":
        torch.cuda.synchronize()
    plan_ms = (time.perf_counter() - t0) * 1000.0

    # Pick first non-STOP token in the plan
    first_tok = best_plan[0]
    if first_tok == TOK_STOP:
        for tk in best_plan[1:]:
            if tk != TOK_STOP:
                first_tok = tk
                break

    if first_tok == TOK_SCROLL_DOWN:
        action = {"type": "scroll_down", "x": VIEW_W // 2, "y": VIEW_H // 2}
    elif first_tok == TOK_SCROLL_UP:
        action = {"type": "scroll_up", "x": VIEW_W // 2, "y": VIEW_H // 2}
    elif first_tok < GRID_W * GRID_H:
        el = snap_token_to_element(first_tok, elements)
        if el is not None:
            action = {"type": "click", "x": float(el["x"]), "y": float(el["y"])}
        else:
            tx, ty = token_to_xy(first_tok)
            action = {"type": "click", "x": float(tx), "y": float(ty)}
    else:
        # Fallback if all STOP: pick best 1-step JEPA click
        el, _ = choose_best_click_jepa(wm, cur_frame, goal_probs, elements, device)
        action = {"type": "click", "x": float(el["x"]), "y": float(el["y"])}

    return action, best_plan, plan_ms


def load_font(size: int):
    for name in ["consola.ttf", "arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default()


FONT_LG = load_font(22)
FONT_MD = load_font(17)
FONT_SM = load_font(14)


def compose_hud_frame(
    browser_im: Image.Image,
    goal_im: Image.Image,
    app: str,
    task_idx: int,
    total_tasks: int,
    step_str: str,
    plan_ms: float | None,
    status: str,
    status_color: tuple[int, int, int],
    plan_points: list[tuple[int, int]] | None = None,
    click_xy: tuple[float, float] | None = None,
    ripple_r: int = 0,
    score_str: str = "",
) -> Image.Image:
    canvas = Image.new("RGB", (OUT_W, OUT_H), (14, 17, 23))
    canvas.paste(browser_im, (0, HUD_H))
    draw = ImageDraw.Draw(canvas)

    # Top HUD bar
    draw.rectangle([0, 0, OUT_W, HUD_H], fill=(16, 20, 28))
    draw.line([(0, HUD_H - 1), (OUT_W, HUD_H - 1)], fill=(45, 58, 80), width=2)

    title = f"360-JEPA  |  PARALLEL DIFFUSION PLANNER (2.2M) + GUI-JEPA (3.7M)  |  APP: {app.upper()}"
    draw.text((20, 12), title, fill=(235, 242, 255), font=FONT_LG)

    ms_txt = f"Plan: {plan_ms:.2f} ms (16x 3-step plans)" if plan_ms is not None else "Plan: --"
    sub = f"Task {task_idx}/{total_tasks}   |   {step_str}   |   {ms_txt}   |   {score_str}"
    draw.text((20, 46), sub, fill=(155, 175, 205), font=FONT_MD)

    # Status pill on top right
    pill_w = 240
    draw.rounded_rectangle([OUT_W - pill_w - 20, 16, OUT_W - 20, 64], radius=10, fill=status_color)
    draw.text((OUT_W - pill_w - 4, 28), status, fill=(10, 14, 20), font=FONT_LG)

    # Overlay multi-step diffused plan path in cyan
    if plan_points and len(plan_points) > 0:
        pts_hud = [(px, py + HUD_H) for (px, py) in plan_points]
        for i in range(len(pts_hud) - 1):
            draw.line([pts_hud[i], pts_hud[i + 1]], fill=(0, 225, 255), width=3)
        for i, (px, py) in enumerate(pts_hud):
            r = 12 if i == 0 else 9
            col = (0, 245, 210) if i == 0 else (0, 180, 255)
            draw.ellipse([px - r, py - r, px + r, py + r], outline=col, width=3)
            draw.text((px + 14, py - 10), f"P{i+1}", fill=col, font=FONT_SM)

    # Overlay active click crosshair + ripple
    if click_xy is not None:
        cx, cy = int(click_xy[0]), int(click_xy[1]) + HUD_H
        if ripple_r > 0:
            draw.ellipse([cx - ripple_r, cy - ripple_r, cx + ripple_r, cy + ripple_r], outline=(255, 70, 140), width=4)
        draw.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=(255, 60, 120), outline=(255, 255, 255), width=2)
        draw.line([(cx - 18, cy), (cx + 18, cy)], fill=(255, 255, 255), width=2)
        draw.line([(cx, cy - 18), (cx, cy + 18)], fill=(255, 255, 255), width=2)

    # Bottom-right Picture-in-Picture of Target Goal Screen
    pip_w, pip_h = 288, 180
    pip_x, pip_y = OUT_W - pip_w - 18, OUT_H - pip_h - 18
    draw.rectangle([pip_x - 4, pip_y - 26, pip_x + pip_w + 4, pip_y + pip_h + 4], fill=(16, 20, 28), outline=(0, 215, 255), width=2)
    draw.text((pip_x + 4, pip_y - 22), "TARGET GOAL SCREEN (2-STEP)", fill=(0, 225, 255), font=FONT_SM)
    goal_thumb = goal_im.resize((pip_w, pip_h), Image.BILINEAR)
    canvas.paste(goal_thumb, (pip_x, pip_y))

    return canvas


def run_demo(
    jepa_ckpt: str = "checkpoints/gui_jepa.pt",
    diff_ckpt: str = "checkpoints/gui_diffusion_planner.pt",
    num_tasks: int = 12,
    goal_steps: int = 2,
    max_agent_steps: int = 4,
    port: int = 17612,
    seed: int = 2026,
    out_video: str = "demos/gui_diffusion_jepa.mp4",
    out_json: str = "results_gui_diffusion_live.json",
):
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wm = build_gui_world_model(d_model=192, n_heads=6, pred_layers=4, num_prototypes=64, use_sadl=True, sadl_weight=0.15).to(device)
    wm.load_state_dict(torch.load(jepa_ckpt, map_location=device, weights_only=True))
    wm.eval()

    planner = DiscreteDiffusionPlanner(
        d_model=192,
        num_patches=160,
        vocab_size=VOCAB_SIZE,
        max_horizon=3,
        d_plan=192,
        n_layers=4,
        n_heads=6,
    ).to(device)
    planner.load_state_dict(torch.load(diff_ckpt, map_location=device, weights_only=True))
    planner.eval()

    # Warmup GPU so latency numbers are accurate from Task 1!
    with torch.no_grad():
        dummy = torch.zeros(1, 3, OBS_H, OBS_W, device=device)
        _, _, zd, _ = wm.encode(dummy)
        tp_d = wm.encode_target_probs(dummy)
        c_d = planner.sample(zd, zd, horizon=3, num_samples=16, num_steps=3)
        _ = score_plans_with_jepa(wm, zd, tp_d, c_d)
        if device.type == "cuda":
            torch.cuda.synchronize()

    avail_apps = [a for a in TARGET_APPS if (LAB_WEB_DIR / a / "index.html").is_file()]
    srv, store = start_lab_server(LAB_WEB_DIR, port=port)
    base_url = f"http://127.0.0.1:{port}"

    video_path = Path(out_video)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    fps = 20
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{OUT_W}x{OUT_H}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-preset", "fast",
        str(video_path),
    ]
    ff_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def write_frame(im: Image.Image, repeat: int = 1):
        raw = im.tobytes()
        for _ in range(repeat):
            ff_proc.stdin.write(raw)

    diff_hits = 0
    greedy_hits = 0
    rand_hits = 0
    diff_times = []
    greedy_times = []
    task_logs = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H})
        page = context.new_page()

        collected = 0
        attempts = 0
        while collected < num_tasks and attempts < num_tasks * 6:
            attempts += 1
            app = avail_apps[collected % len(avail_apps)]

            # 1. Generate a genuine 2-step visibly-changing goal screen
            store.reset(app)
            page.goto(f"{base_url}/{app}/", wait_until="load", timeout=10000)
            page.wait_for_timeout(120)
            start_im, start_obs = grab_both(page)

            prev_obs = start_obs
            cur_im, cur_obs = start_im, start_obs
            steps_changed = 0
            for _ in range(goal_steps):
                els = page.evaluate(FIND_ELEMENTS_JS)
                if not els:
                    break
                # Try up to 4 candidates to ensure each step actually changes the UI!
                rng.shuffle(els)
                moved = False
                for el in els[:4]:
                    try:
                        page.mouse.click(el["x"], el["y"])
                        page.wait_for_timeout(90)
                    except Exception:
                        continue
                    cand_im, cand_obs = grab_both(page)
                    if frame_diff(prev_obs, cand_obs) >= 1.0:
                        prev_obs = cand_obs
                        cur_im, cur_obs = cand_im, cand_obs
                        steps_changed += 1
                        moved = True
                        break
                if not moved:
                    break

            if steps_changed < goal_steps or frame_diff(start_obs, cur_obs) < 1.5:
                continue

            goal_im, goal_obs = cur_im, cur_obs
            collected += 1

            goal_t = torch.from_numpy(goal_obs).float().unsqueeze(0).to(device) / 255.0
            with torch.no_grad():
                _, _, z_goal, _ = wm.encode(goal_t)
                goal_probs = wm.encode_target_probs(goal_t)

            score_str = f"Live Score: {diff_hits}/{collected-1}"

            # 2. Run Diffusion + GUI-JEPA (RECORDED TO VIDEO!)
            store.reset(app)
            page.goto(f"{base_url}/{app}/", wait_until="load", timeout=10000)
            page.wait_for_timeout(120)
            live_im, live_obs = grab_both(page)

            # Hold start screen briefly (0.5s)
            write_frame(
                compose_hud_frame(
                    live_im, goal_im, app, collected, num_tasks,
                    f"Step 0/{max_agent_steps}", None, "NEW TASK", (80, 180, 255), score_str=score_str
                ),
                repeat=10,
            )

            diff_ok = False
            diff_steps_used = max_agent_steps
            for step in range(1, max_agent_steps + 1):
                if frame_diff(live_obs, goal_obs) < 0.9:
                    diff_ok = True
                    diff_steps_used = step - 1
                    break
                els = page.evaluate(FIND_ELEMENTS_JS)
                if not els:
                    break
                act, plan_toks, p_ms = plan_with_diffusion_jepa(wm, planner, live_obs, z_goal, goal_probs, els, device)
                diff_times.append(p_ms)

                # Extract plan coordinates to visualize parallel diffused plan
                plan_pts = [pt for tk in plan_toks if (pt := token_to_xy(tk)) is not None]
                # Replace first point with exact snapped click coordinate
                if act["type"] == "click":
                    if plan_pts:
                        plan_pts[0] = (int(act["x"]), int(act["y"]))
                    else:
                        plan_pts = [(int(act["x"]), int(act["y"]))]

                # Show diffused multi-step plan overlay (0.45s)
                write_frame(
                    compose_hud_frame(
                        live_im, goal_im, app, collected, num_tasks,
                        f"Step {step}/{max_agent_steps}", p_ms, "DIFFUSED PLAN", (0, 225, 255),
                        plan_points=plan_pts, score_str=score_str,
                    ),
                    repeat=9,
                )

                # Animate click crosshair + expanding ripple (0.3s)
                for r in [10, 18, 26, 34, 42, 50]:
                    write_frame(
                        compose_hud_frame(
                            live_im, goal_im, app, collected, num_tasks,
                            f"Step {step}/{max_agent_steps}", p_ms, "CLICKING", (255, 110, 170),
                            plan_points=plan_pts, click_xy=(act["x"], act["y"]), ripple_r=r, score_str=score_str,
                        ),
                        repeat=1,
                    )

                # Execute action in real Chromium!
                try:
                    if act["type"] == "scroll_down":
                        page.mouse.wheel(0, 320)
                    elif act["type"] == "scroll_up":
                        page.mouse.wheel(0, -320)
                    else:
                        page.mouse.click(act["x"], act["y"])
                    page.wait_for_timeout(100)
                except Exception:
                    pass

                live_im, live_obs = grab_both(page)
                cur_diff = frame_diff(live_obs, goal_obs)

                if cur_diff < 0.9:
                    diff_ok = True
                    diff_steps_used = step
                    break
                else:
                    # Show resulting intermediate screen (0.35s)
                    write_frame(
                        compose_hud_frame(
                            live_im, goal_im, app, collected, num_tasks,
                            f"Step {step}/{max_agent_steps}", p_ms, "RE-PLANNING", (255, 200, 70),
                            score_str=score_str,
                        ),
                        repeat=7,
                    )

            if diff_ok:
                diff_hits += 1
                write_frame(
                    compose_hud_frame(
                        live_im, goal_im, app, collected, num_tasks,
                        f"Solved in {diff_steps_used} steps", diff_times[-1] if diff_times else 0.0,
                        "GOAL MATCHED!", (70, 235, 130), score_str=f"Live Score: {diff_hits}/{collected}",
                    ),
                    repeat=18,
                )
            else:
                write_frame(
                    compose_hud_frame(
                        live_im, goal_im, app, collected, num_tasks,
                        f"Stopped ({max_agent_steps} steps)", diff_times[-1] if diff_times else 0.0,
                        "MISSED GOAL", (255, 95, 95), score_str=f"Live Score: {diff_hits}/{collected}",
                    ),
                    repeat=16,
                )

            # 3. Greedy 1-Step GUI-JEPA baseline (unrecorded, same task & budget)
            store.reset(app)
            page.goto(f"{base_url}/{app}/", wait_until="load", timeout=10000)
            page.wait_for_timeout(120)
            greedy_ok = False
            for _ in range(max_agent_steps):
                _, g_obs = grab_both(page)
                if frame_diff(g_obs, goal_obs) < 0.9:
                    greedy_ok = True
                    break
                els = page.evaluate(FIND_ELEMENTS_JS)
                if not els:
                    break
                best_el, g_ms = choose_best_click_jepa(wm, g_obs, goal_probs, els, device)
                greedy_times.append(g_ms)
                try:
                    page.mouse.click(best_el["x"], best_el["y"])
                    page.wait_for_timeout(90)
                except Exception:
                    pass
                _, g_obs2 = grab_both(page)
                if frame_diff(g_obs2, goal_obs) < 0.9:
                    greedy_ok = True
                    break
            if greedy_ok:
                greedy_hits += 1

            # 4. Random-Click baseline
            store.reset(app)
            page.goto(f"{base_url}/{app}/", wait_until="load", timeout=10000)
            page.wait_for_timeout(120)
            rand_ok = False
            for _ in range(max_agent_steps):
                els = page.evaluate(FIND_ELEMENTS_JS)
                if not els:
                    break
                el = rng.choice(els)
                try:
                    page.mouse.click(el["x"], el["y"])
                    page.wait_for_timeout(90)
                except Exception:
                    pass
                _, r_obs = grab_both(page)
                if frame_diff(r_obs, goal_obs) < 0.9:
                    rand_ok = True
                    break
            if rand_ok:
                rand_hits += 1

            task_logs.append({
                "task": collected,
                "app": app,
                "diff_jepa_ok": diff_ok,
                "diff_steps": diff_steps_used,
                "greedy_jepa_ok": greedy_ok,
                "random_ok": rand_ok,
            })
            print(
                f"  Task {collected:2d}/{num_tasks} [{app:6s}] | Diff+JEPA={'PASS' if diff_ok else 'FAIL'} "
                f"| Greedy-JEPA={'PASS' if greedy_ok else 'FAIL'} | Random={'PASS' if rand_ok else 'FAIL'}",
                flush=True,
            )

        browser.close()
    srv.shutdown()

    ff_proc.stdin.close()
    ff_proc.wait()

    summary = {
        "tasks_evaluated": collected,
        "goal_steps": goal_steps,
        "max_agent_steps": max_agent_steps,
        "diffusion_jepa_success_pct": (diff_hits / max(collected, 1)) * 100.0,
        "greedy_jepa_success_pct": (greedy_hits / max(collected, 1)) * 100.0,
        "random_success_pct": (rand_hits / max(collected, 1)) * 100.0,
        "avg_diffusion_jepa_ms": float(np.mean(diff_times)) if diff_times else 0.0,
        "avg_greedy_jepa_ms": float(np.mean(greedy_times)) if greedy_times else 0.0,
        "video_path": str(video_path.resolve()),
        "tasks": task_logs,
    }
    Path(out_json).write_text(json.dumps(summary, indent=2))

    print(f"\n=== LIVE MULTI-STEP CHROMIUM BENCHMARK ({collected} real {goal_steps}-step tasks) ===")
    print(f"  Random-Click Baseline:         {rand_hits:2d}/{collected} ({summary['random_success_pct']:5.1f}%)")
    print(f"  Greedy 1-Step GUI-JEPA:        {greedy_hits:2d}/{collected} ({summary['greedy_jepa_success_pct']:5.1f}%) | {summary['avg_greedy_jepa_ms']:.2f} ms/step")
    print(f"  Diffusion + GUI-JEPA (T=3):    {diff_hits:2d}/{collected} ({summary['diffusion_jepa_success_pct']:5.1f}%) | {summary['avg_diffusion_jepa_ms']:.2f} ms/step")
    print(f"  Recorded MP4 demo saved to ->  {video_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=12)
    parser.add_argument("--goal-steps", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=4)
    args = parser.parse_args()
    run_demo(num_tasks=args.tasks, goal_steps=args.goal_steps, max_agent_steps=args.max_steps)
