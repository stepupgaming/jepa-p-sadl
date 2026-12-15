"""
adapters/gui_live_eval.py: Live Closed-Loop Chromium Evaluation of GUI-JEPA-P + SADL.

For each live trial across the 5 offline CUA lab web apps (crm, mail, shop, ops, travel):
  1. Reset the app and record a real target screen (`goal_frame`) reachable via 1-2 real
     visibly-changing clicks, then reset the app back to the start screen.
  2. Hand ONLY (live browser, goal_frame) to our trained 3.74M-param GUI-JEPA-P + SADL
     world model (checkpoints/gui_jepa.pt).
  3. At each step, GUI-JEPA queries all visible clickable DOM buttons on the live page,
     simulates EVERY button click in parallel in <1 ms purely in prototype latent space,
     picks the click with the lowest JEPA energy to `goal_frame`, and physically clicks it!
  4. Grades live success by actual pixel agreement between the live browser screen and
     `goal_frame`, compared directly against a random-click baseline.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from playwright.sync_api import sync_playwright

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.gui_collect import (
    FIND_ELEMENTS_JS,
    LAB_WEB_DIR,
    TARGET_APPS,
    VIEW_H,
    VIEW_W,
    grab_frame,
    start_lab_server,
)
from adapters.gui_world import build_gui_world_model


def frame_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


@torch.no_grad()
def choose_best_click_jepa(wm, cur_frame: np.ndarray, goal_probs: torch.Tensor, elements: list[dict], device):
    """
    Simulate EVERY visible clickable element on the page in parallel in prototype latent space
    and return (best_element, plan_ms).
    """
    t0 = time.perf_counter()
    M = len(elements)
    cur_t = torch.from_numpy(cur_frame).float().unsqueeze(0).to(device) / 255.0  # (1, 3, 80, 128)
    acts = torch.tensor(
        [[0.0, float(el["x"]) / VIEW_W, float(el["y"]) / VIEW_H] for el in elements],
        dtype=torch.float32,
        device=device,
    )  # (M, 3)

    with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        _, _, z0, _ = wm.encode(cur_t)  # (1, 160, D)
        z_rep = z0.expand(M, -1, -1)
        _, pred_logits = wm.predict_step(z_rep, acts)  # (M, 160, K)
        g_rep = goal_probs.expand(M, -1, -1)
        energies = wm.prototype_energy(pred_logits, g_rep)  # (M,)

    best_idx = int(energies.argmin().item())
    plan_ms = (time.perf_counter() - t0) * 1000.0
    return elements[best_idx], plan_ms


def run_live_eval(
    ckpt_path: str = "checkpoints/gui_jepa.pt",
    num_tasks: int = 25,
    goal_steps: int = 1,
    max_agent_steps: int = 3,
    port: int = 17605,
    seed: int = 123,
    out_path: str = "results_gui_live.json",
):
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wm = build_gui_world_model(d_model=192, n_heads=6, pred_layers=4, num_prototypes=64, use_sadl=True, sadl_weight=0.15).to(device)
    wm.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    wm.eval()

    avail_apps = [a for a in TARGET_APPS if (LAB_WEB_DIR / a / "index.html").is_file()]
    srv, store = start_lab_server(LAB_WEB_DIR, port=port)
    base_url = f"http://127.0.0.1:{port}"

    jepa_hits = 0
    rand_hits = 0
    plan_times = []
    elem_counts = []
    task_logs = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H})
        page = context.new_page()

        collected = 0
        attempts = 0
        while collected < num_tasks and attempts < num_tasks * 4:
            attempts += 1
            app = avail_apps[collected % len(avail_apps)]

            # 1. Generate a real reachable goal screen that visibly differs from start
            store.reset(app)
            page.goto(f"{base_url}/{app}/", wait_until="load", timeout=10000)
            page.wait_for_timeout(120)
            start_frame = grab_frame(page)

            cur = start_frame
            ok_goal = False
            for _ in range(goal_steps):
                els = page.evaluate(FIND_ELEMENTS_JS)
                if not els:
                    break
                el = rng.choice(els)
                try:
                    page.mouse.click(el["x"], el["y"])
                    page.wait_for_timeout(90)
                except Exception:
                    break
                cur = grab_frame(page)
            if frame_diff(start_frame, cur) < 1.2:
                continue  # skip no-op clicks so every task requires a real visible UI change!

            goal_frame = cur
            collected += 1

            # Encode goal frame once
            goal_t = torch.from_numpy(goal_frame).float().unsqueeze(0).to(device) / 255.0
            with torch.no_grad():
                goal_probs = wm.encode_target_probs(goal_t)

            # 2. Live GUI-JEPA agent attempt
            store.reset(app)
            page.goto(f"{base_url}/{app}/", wait_until="load", timeout=10000)
            page.wait_for_timeout(120)
            jepa_ok = False
            jepa_steps_used = max_agent_steps
            for step in range(1, max_agent_steps + 1):
                live_f = grab_frame(page)
                if frame_diff(live_f, goal_frame) < 0.8:
                    jepa_ok = True
                    jepa_steps_used = step - 1
                    break
                els = page.evaluate(FIND_ELEMENTS_JS)
                if not els:
                    break
                elem_counts.append(len(els))
                best_el, p_ms = choose_best_click_jepa(wm, live_f, goal_probs, els, device)
                plan_times.append(p_ms)
                try:
                    page.mouse.click(best_el["x"], best_el["y"])
                    page.wait_for_timeout(90)
                except Exception:
                    pass
                after_f = grab_frame(page)
                if frame_diff(after_f, goal_frame) < 0.8:
                    jepa_ok = True
                    jepa_steps_used = step
                    break
            if jepa_ok:
                jepa_hits += 1

            # 3. Live Random-Click baseline attempt (same step budget)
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
                if frame_diff(grab_frame(page), goal_frame) < 0.8:
                    rand_ok = True
                    break
            if rand_ok:
                rand_hits += 1

            task_logs.append({"app": app, "jepa_ok": jepa_ok, "jepa_steps": jepa_steps_used, "rand_ok": rand_ok})

        browser.close()
    srv.shutdown()

    jepa_rate = (jepa_hits / max(collected, 1)) * 100.0
    rand_rate = (rand_hits / max(collected, 1)) * 100.0
    avg_ms = float(np.mean(plan_times)) if plan_times else 0.0
    avg_els = float(np.mean(elem_counts)) if elem_counts else 0.0

    summary = {
        "tasks_evaluated": collected,
        "goal_steps": goal_steps,
        "max_agent_steps": max_agent_steps,
        "jepa_live_success_pct": jepa_rate,
        "random_live_success_pct": rand_rate,
        "avg_elements_simulated_per_step": avg_els,
        "avg_jepa_plan_ms_per_step": avg_ms,
        "tasks": task_logs,
    }
    Path(out_path).write_text(json.dumps(summary, indent=2))

    print(f"\n=== LIVE CLOSED-LOOP CHROMIUM RESULTS ({collected} real UI tasks, {goal_steps}-step goals) ===")
    print(f"  Avg clickable DOM elements simulated in parallel: {avg_els:.1f} buttons/step")
    print(f"  Avg GUI-JEPA latent lookahead latency:            {avg_ms:.2f} ms/step")
    print(f"  Random-Click Baseline live success:               {rand_hits}/{collected} ({rand_rate:.1f}%)")
    print(f"  GUI-JEPA-P + SADL live success:                   {jepa_hits}/{collected} ({jepa_rate:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=25)
    parser.add_argument("--goal-steps", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=3)
    args = parser.parse_args()
    run_live_eval(num_tasks=args.tasks, goal_steps=args.goal_steps, max_agent_steps=args.max_steps)
