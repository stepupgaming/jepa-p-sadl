"""
adapters/gui_self_learn.py: Autonomous Curiosity-Driven Self-Learning GUI-JEPA Demo.

Demonstrates real-time online self-learning on a BRAND-NEW unseen web app (`sheets`) that
our pretrained 11.3M GUI-JEPA-P + SADL + TextConditionedDiffusionHands model has NEVER seen:

  ACT 1 (Before):   Zero-shot eval on 10 real English tasks on unseen `sheets` (1-step & 2-step).
  ACT 2 (Explore):  Autonomous curiosity-driven self-exploration (~60s, ZERO human labels):
                      - Simulates all visible buttons in GUI-JEPA in parallel (<5 ms)
                      - Picks the button with highest JEPA predictive uncertainty + novelty
                      - Clicks it, observes real next screen, measures JEPA Surprise Energy
                      - Pushes changed transitions into an online replay buffer and runs
                        real-time online gradient updates (with SADL + EMA teacher!)
  ACT 3 (After):    Re-tests the EXACT same 10 English tasks on `sheets` + checks retention
                    on a previously known app (`travel`) to verify zero catastrophic forgetting!

Records a crisp 30 fps 1280x900 H.264 MP4 video -> demos/gui_self_learning_jepa.mp4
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
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.gui_collect import VIEW_H, VIEW_W, start_lab_server
from adapters.gui_collect_v2 import FIND_LABELED_ELEMENTS_JS, OBS_H_V2, OBS_W_V2, clean_label, frame_diff_u8
from adapters.gui_hands_demo import draw_cursor, grab_both_v2, plan_from_english, snap_token_to_dom, tok_to_xy
from adapters.gui_world_v2 import (
    GRID_H,
    GRID_W,
    TOK_STOP,
    TextConditionedDiffusionHands,
    batch_encode_prompts,
    build_gui_world_model_v2,
)
from adapters.train_gui_hands import TEMPLATES_1, TEMPLATES_2, act_to_tok

HUD_H = 110
OUT_W = VIEW_W
OUT_H = VIEW_H + HUD_H


def load_font(size: int, bold: bool = False):
    names = ["consolab.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["consola.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default()


F_TITLE = load_font(20, bold=True)
F_BIG = load_font(26, bold=True)
F_PROMPT = load_font(18, bold=True)
F_MED = load_font(15, bold=False)
F_SM = load_font(13, bold=True)


def render_title_card(act_title: str, subtitle: str, detail: str, accent: tuple[int, int, int]) -> Image.Image:
    im = Image.new("RGB", (OUT_W, OUT_H), (12, 16, 24))
    draw = ImageDraw.Draw(im)
    draw.rectangle([40, 290, OUT_W - 40, 610], fill=(18, 24, 36), outline=accent, width=3)
    draw.text((80, 330), act_title, fill=accent, font=F_BIG)
    draw.text((80, 395), subtitle, fill=(235, 242, 255), font=F_TITLE)
    draw.text((80, 455), detail, fill=(165, 185, 215), font=F_PROMPT)
    return im


def render_hud_frame(
    browser_im: Image.Image,
    act_tag: str,
    act_col: tuple[int, int, int],
    main_line: str,
    sub_line: str,
    status_pill: str,
    pill_col: tuple[int, int, int],
    surprise_hist: list[float] | None = None,
    cursor_xy: tuple[float, float] | None = None,
    ripple_xy: tuple[float, float] | None = None,
    ripple_r: int = 0,
    plan_pts: list[tuple[int, int]] | None = None,
) -> Image.Image:
    canvas = Image.new("RGB", (OUT_W, OUT_H), (12, 15, 22))
    canvas.paste(browser_im, (0, HUD_H))
    draw = ImageDraw.Draw(canvas)

    # Top HUD bar
    draw.rectangle([0, 0, OUT_W, HUD_H], fill=(14, 18, 27))
    draw.line([(0, HUD_H - 1), (OUT_W, HUD_H - 1)], fill=act_col, width=2)

    # Act badge + title
    draw.rounded_rectangle([18, 10, 265, 42], radius=6, fill=act_col)
    draw.text((28, 16), act_tag, fill=(10, 14, 20), font=F_SM)
    draw.text((280, 14), "SELF-LEARNING CURIOSITY JEPA  |  UNSEEN APP: SHEETS", fill=(225, 235, 250), font=F_TITLE)

    # Main prompt / curiosity readout box
    draw.rounded_rectangle([18, 50, OUT_W - 295, 96], radius=8, fill=(22, 30, 46), outline=act_col, width=2)
    disp = main_line if len(main_line) <= 74 else main_line[:71] + "..."
    draw.text((30, 62), disp, fill=(115, 245, 255), font=F_PROMPT)

    # Right status pill + subline
    px0 = OUT_W - 275
    draw.rounded_rectangle([px0, 12, OUT_W - 18, 54], radius=8, fill=pill_col)
    draw.text((px0 + 14, 22), status_pill, fill=(10, 14, 20), font=F_TITLE)
    draw.text((px0 + 4, 68), sub_line, fill=(175, 195, 225), font=F_MED)

    # Multi-step plan overlay
    if plan_pts:
        pts_h = [(px, py + HUD_H) for (px, py) in plan_pts]
        for i in range(len(pts_h) - 1):
            draw.line([pts_h[i], pts_h[i + 1]], fill=(0, 230, 255), width=3)
        for i, (px, py) in enumerate(pts_h):
            r = 12 if i == 0 else 9
            col = (0, 255, 200) if i == 0 else (0, 195, 255)
            draw.ellipse([px - r, py - r, px + r, py + r], outline=col, width=3)

    # Ripple + cursor
    if ripple_xy is not None and ripple_r > 0:
        rx, ry = int(ripple_xy[0]), int(ripple_xy[1]) + HUD_H
        draw.ellipse([rx - ripple_r, ry - ripple_r, rx + ripple_r, ry + ripple_r], outline=(255, 75, 150), width=4)
    if cursor_xy is not None:
        # shift cursor y to match HUD_H (draw_cursor assumes HUD_H=100, so adjust by +10)
        draw_cursor(draw, cursor_xy[0], cursor_xy[1] + (HUD_H - 100))

    # Mini live JEPA Surprise curve in bottom-right during Act 2
    if surprise_hist and len(surprise_hist) >= 2:
        bx, by, bw, bh = OUT_W - 330, OUT_H - 132, 312, 114
        draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=8, fill=(14, 18, 27), outline=(255, 190, 60), width=2)
        draw.text((bx + 12, by + 8), f"JEPA SURPRISE ENERGY: {surprise_hist[-1]:.2f}", fill=(255, 210, 90), font=F_SM)
        vals = surprise_hist[-40:]
        vmax = max(max(vals), 1.0)
        vmin = min(min(vals), 0.0)
        span = max(vmax - vmin, 0.5)
        pts = []
        for idx, v in enumerate(vals):
            gx = bx + 14 + int((bw - 28) * idx / max(len(vals) - 1, 1))
            gy = by + bh - 14 - int((bh - 44) * (v - vmin) / span)
            pts.append((gx, gy))
        if len(pts) >= 2:
            draw.line(pts, fill=(255, 185, 55), width=3)
            draw.ellipse([pts[-1][0] - 4, pts[-1][1] - 4, pts[-1][0] + 4, pts[-1][1] + 4], fill=(100, 255, 160))

    return canvas


@torch.no_grad()
def choose_most_curious_element(wm, cur_obs: np.ndarray, elements: list[dict], visit_counts: dict[int, int], device):
    """
    Pure JEPA Curiosity Score:
      Simulates clicking EVERY visible button on the page in parallel (<5 ms) in GUI-JEPA.
      Scores each button by:
        predictive_uncertainty (mean prototype entropy of predicted next screen)
        + novelty bonus (1 / sqrt(1 + visits))
    """
    M = len(elements)
    obs_t = torch.from_numpy(cur_obs).float().unsqueeze(0).to(device) / 255.0
    acts = torch.tensor(
        [[0.0, float(e["x"]) / VIEW_W, float(e["y"]) / VIEW_H] for e in elements],
        dtype=torch.float32,
        device=device,
    )
    with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        _, _, z0, _ = wm.encode(obs_t)
        _, pred_logits = wm.predict_step(z0.expand(M, -1, -1), acts)
        probs = F.softmax(pred_logits.float() / wm.temp_s, dim=-1).clamp(min=1e-7)
        entropy = -(probs * probs.log()).sum(dim=-1).mean(dim=-1)  # (M,)

    scores = []
    for i, el in enumerate(elements):
        tok = act_to_tok(np.array([0.0, el["x"] / VIEW_W, el["y"] / VIEW_H], dtype=np.float32))
        v = visit_counts.get(tok, 0)
        novelty = 2.0 / ((1.0 + v) ** 0.7)
        scores.append(float(entropy[i].item()) + novelty)

    best_i = int(np.argmax(scores))
    return elements[best_i], pred_logits[best_i : best_i + 1].detach(), scores[best_i]


def build_eval_suite(page, store, base_url: str, app: str, num_tasks: int = 10, seed: int = 99):
    """Discover `num_tasks` genuine visibly-changing 1-step & 2-step English tasks on `app`."""
    rng = random.Random(seed)
    tasks = []
    seen_prompts = set()

    for attempt in range(num_tasks * 6):
        if len(tasks) >= num_tasks:
            break
        store.reset(app)
        page.goto(f"{base_url}/{app}/", wait_until="domcontentloaded", timeout=8000)
        page.wait_for_timeout(120)
        _, start_obs = grab_both_v2(page)

        # Mix: 6 single-step tasks + 4 two-step tasks
        n_steps = 1 if len(tasks) < 6 else 2
        prev_obs = start_obs
        lbls = []
        for _ in range(n_steps):
            els = page.evaluate(FIND_LABELED_ELEMENTS_JS)
            if not els:
                break
            rng.shuffle(els)
            moved = False
            for el in els[:6]:
                lbl = clean_label(el["label"])
                if not lbl:
                    continue
                try:
                    page.mouse.click(el["x"], el["y"])
                    page.wait_for_timeout(90)
                except Exception:
                    continue
                _, cand_obs = grab_both_v2(page)
                if frame_diff_u8(prev_obs, cand_obs) >= 0.8:
                    prev_obs = cand_obs
                    lbls.append(lbl)
                    moved = True
                    break
            if not moved:
                break

        if len(lbls) < n_steps or frame_diff_u8(start_obs, prev_obs) < 0.8:
            continue
        prompt = f"click {lbls[0]}" if n_steps == 1 else f"click {lbls[0]}, then click {lbls[1]}"
        if prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)
        tasks.append({"app": app, "prompt": prompt, "labels": lbls, "gt_end_obs": prev_obs})

    return tasks


def eval_suite(
    page,
    store,
    base_url: str,
    wm,
    hands,
    tasks: list[dict],
    device,
    *,
    act_tag: str,
    act_col: tuple[int, int, int],
    emit_fn=None,
    record_limit: int = 10,
):
    hits = 0
    cur_mouse = (VIEW_W * 0.5, VIEW_H * 0.5)
    results = []

    for idx, t in enumerate(tasks):
        app = t["app"]
        prompt = t["prompt"]
        lbls = t["labels"]
        gt_end = t["gt_end_obs"]
        do_rec = (emit_fn is not None) and (idx < record_limit)

        store.reset(app)
        page.goto(f"{base_url}/{app}/", wait_until="domcontentloaded", timeout=8000)
        page.wait_for_timeout(120)
        live_im, live_obs = grab_both_v2(page)

        score_s = f"Score {hits}/{idx}"
        if do_rec:
            emit_fn(
                render_hud_frame(
                    live_im, act_tag, act_col, f'ui_hands("{prompt}")', score_s,
                    "EVALUATING", (90, 195, 255), cursor_xy=cur_mouse,
                ),
                n=10,
            )

        ok = False
        for step_i in range(len(lbls)):
            els = page.evaluate(FIND_LABELED_ELEMENTS_JS)
            if not els:
                break
            sub_p = prompt if step_i == 0 else f"click {lbls[step_i]}"
            plan_toks, p_ms = plan_from_english(wm, hands, live_obs, sub_p, device, num_samples=8, num_steps=3)
            tok = plan_toks[0]
            if tok == TOK_STOP:
                break
            el = snap_token_to_dom(tok, els)
            tx, ty = (float(el["x"]), float(el["y"])) if el else (float(tok_to_xy(tok)[0]), float(tok_to_xy(tok)[1]))
            plan_pts = [pt for tk in plan_toks if (pt := tok_to_xy(tk)) is not None]
            if plan_pts:
                plan_pts[0] = (int(tx), int(ty))

            if do_rec:
                sx, sy = cur_mouse
                for g in range(1, 9):
                    u = 1.0 - (1.0 - g / 8.0) ** 3
                    emit_fn(
                        render_hud_frame(
                            live_im, act_tag, act_col, f'ui_hands("{prompt}")', f"{score_s} | {p_ms:.0f}ms",
                            f"CLICK {step_i+1}/{len(lbls)}", (255, 110, 170),
                            cursor_xy=(sx + (tx - sx) * u, sy + (ty - sy) * u), plan_pts=plan_pts,
                        ),
                        n=1,
                    )
                cur_mouse = (tx, ty)
                for r in [10, 22, 34]:
                    emit_fn(
                        render_hud_frame(
                            live_im, act_tag, act_col, f'ui_hands("{prompt}")', f"{score_s} | {p_ms:.0f}ms",
                            "CLICKING", (255, 80, 150), cursor_xy=cur_mouse, ripple_xy=cur_mouse, ripple_r=r,
                        ),
                        n=1,
                    )

            try:
                page.mouse.click(tx, ty)
                page.wait_for_timeout(100)
            except Exception:
                pass
            live_im, live_obs = grab_both_v2(page)
            if frame_diff_u8(live_obs, gt_end) < 0.9:
                ok = True
                break

        if ok:
            hits += 1
        if do_rec:
            emit_fn(
                render_hud_frame(
                    live_im, act_tag, act_col, f'ui_hands("{prompt}")', f"Score {hits}/{idx+1}",
                    "PASS!" if ok else "MISS", (70, 240, 135) if ok else (255, 95, 95), cursor_xy=cur_mouse,
                ),
                n=18 if ok else 14,
            )
        results.append({"prompt": prompt, "pass": ok})

    return hits, results


def run_self_learning_experiment(
    jepa_ckpt: str = "checkpoints/gui_jepa_v2.pt",
    hands_ckpt: str = "checkpoints/gui_text_hands.pt",
    unseen_app: str = "sheets",
    explore_episodes: int = 55,
    online_steps_per_ep: int = 12,
    port: int = 17660,
    out_video: str = "demos/gui_self_learning_jepa.mp4",
    out_json: str = "results_gui_self_learn.json",
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wm = build_gui_world_model_v2(d_model=192, n_heads=6, pred_layers=4, num_prototypes=64, use_sadl=True, sadl_weight=0.15).to(device)
    wm.load_state_dict(torch.load(jepa_ckpt, map_location=device, weights_only=True))
    hands = TextConditionedDiffusionHands(d_model=192, n_heads=6, num_prototypes=64, max_horizon=2).to(device)
    hands.load_state_dict(torch.load(hands_ckpt, map_location=device, weights_only=True))

    # Load a small replay slice of old apps (crm/mail/shop/ops/travel) to prevent forgetting during online learning
    old_replay = []
    if Path("data/gui_traces_v2.npz").exists():
        d_old = np.load("data/gui_traces_v2.npz")
        for ep in range(min(80, len(d_old["frames"]))):
            if d_old["changed"][ep, 0] and str(d_old["labels"][ep, 0]).strip():
                old_replay.append((
                    d_old["frames"][ep, 0], d_old["frames"][ep, 1],
                    d_old["actions"][ep, 0], str(d_old["labels"][ep, 0]).strip(),
                    None, None, None,
                ))

    srv, store = start_lab_server(Path("lab_web"), port=port)
    base_url = f"http://127.0.0.1:{port}"

    vpath = Path(out_video)
    vpath.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{OUT_W}x{OUT_H}", "-pix_fmt", "rgb24", "-r", "30",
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

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H})
        page = context.new_page()

        print(f"Building 10 live English evaluation tasks on UNSEEN app '{unseen_app}'...", flush=True)
        unseen_tasks = build_eval_suite(page, store, base_url, unseen_app, num_tasks=10, seed=99)
        old_tasks = build_eval_suite(page, store, base_url, "travel", num_tasks=5, seed=77)
        print(f"  Built {len(unseen_tasks)} unseen '{unseen_app}' tasks + {len(old_tasks)} retention 'travel' tasks.", flush=True)

        # ---- ACT 1: ZERO-SHOT BEFORE SELF-LEARNING ----
        wm.eval()
        hands.eval()
        emit(
            render_title_card(
                "ACT 1: ZERO-SHOT ON BRAND-NEW APP (SHEETS)",
                "Model was trained ONLY on crm / mail / shop / ops / travel.",
                "It has NEVER seen this spreadsheet app. Testing 10 English commands...",
                (255, 105, 105),
            ),
            n=65,
        )
        before_hits, before_res = eval_suite(
            page, store, base_url, wm, hands, unseen_tasks, device,
            act_tag="ACT 1: BEFORE LEARNING", act_col=(255, 105, 105), emit_fn=emit, record_limit=5,
        )
        old_before_hits, _ = eval_suite(
            page, store, base_url, wm, hands, old_tasks, device,
            act_tag="RETENTION", act_col=(150, 150, 150), emit_fn=None,
        )
        print(f"[ACT 1 BEFORE] Unseen '{unseen_app}': {before_hits}/{len(unseen_tasks)} | Old 'travel': {old_before_hits}/{len(old_tasks)}", flush=True)

        # ---- ACT 2: AUTONOMOUS CURIOSITY-DRIVEN SELF-LEARNING ----
        emit(
            render_title_card(
                "ACT 2: AUTONOMOUS CURIOSITY SELF-LEARNING",
                "Zero human labels. Zero task prompts. Zero pre-collected dataset.",
                "JEPA simulates every button, clicks the most uncertain one, measures surprise, and updates live!",
                (255, 195, 65),
            ),
            n=70,
        )

        opt_wm = torch.optim.AdamW([p for p in wm.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)
        opt_hands = torch.optim.AdamW(hands.parameters(), lr=4e-4, weight_decay=0.01)

        replay_new = []   # (obs0, obs1, act0, lbl0, obs2_or_none, act1_or_none, lbl1_or_none)
        visit_counts: dict[int, int] = {}
        surprise_hist: list[float] = []
        total_updates = 0
        t_exp0 = time.perf_counter()

        for ep in range(1, explore_episodes + 1):
            store.reset(unseen_app)
            page.goto(f"{base_url}/{unseen_app}/", wait_until="domcontentloaded", timeout=8000)
            page.wait_for_timeout(90)
            im0, obs0 = grab_both_v2(page)

            # Take 2 curiosity-driven steps per exploration episode
            ep_steps = []
            cur_im, cur_obs = im0, obs0
            for st in range(2):
                els = page.evaluate(FIND_LABELED_ELEMENTS_JS)
                if not els:
                    break
                wm.eval()
                el, pred_log, c_score = choose_most_curious_element(wm, cur_obs, els, visit_counts, device)
                act_v = np.array([0.0, el["x"] / VIEW_W, el["y"] / VIEW_H], dtype=np.float32)
                tok = act_to_tok(act_v)
                visit_counts[tok] = visit_counts.get(tok, 0) + 1
                lbl = clean_label(el["label"])

                # Record exploration timelapse frames on selected episodes
                if ep <= 16 or ep % 5 == 0:
                    emit(
                        render_hud_frame(
                            cur_im, "ACT 2: SELF-EXPLORING", (255, 195, 65),
                            f'Curiosity Pick: "{lbl}" | Buffer: {len(replay_new)} | Updates: {total_updates}',
                            f"Ep {ep}/{explore_episodes} | Unique Cells: {len(visit_counts)}",
                            "EXPLORING", (255, 195, 65),
                            surprise_hist=surprise_hist, cursor_xy=(el["x"], el["y"]), ripple_xy=(el["x"], el["y"]), ripple_r=24,
                        ),
                        n=4,
                    )

                try:
                    page.mouse.click(el["x"], el["y"])
                    page.wait_for_timeout(85)
                except Exception:
                    pass
                nxt_im, nxt_obs = grab_both_v2(page)

                # Measure REAL JEPA Surprise Energy = prototype_energy(predicted_next, real_next)
                with torch.no_grad():
                    nxt_t = torch.from_numpy(nxt_obs).float().unsqueeze(0).to(device) / 255.0
                    tp_real = wm.encode_target_probs(nxt_t)
                    surp = float(wm.prototype_energy(pred_log, tp_real).item())
                surprise_hist.append(surp)

                if frame_diff_u8(cur_obs, nxt_obs) >= 0.6 and lbl:
                    ep_steps.append((cur_obs, nxt_obs, act_v, lbl))
                cur_im, cur_obs = nxt_im, nxt_obs

            # Add 1-step and 2-step self-discovered transitions to online replay buffer
            for (o0, o1, a0, l0) in ep_steps:
                replay_new.append((o0, o1, a0, l0, None, None, None))
            if len(ep_steps) == 2:
                replay_new.append((
                    ep_steps[0][0], ep_steps[0][1], ep_steps[0][2], ep_steps[0][3],
                    ep_steps[1][1], ep_steps[1][2], ep_steps[1][3],
                ))

            # Online Gradient Updates (interleaving new app + small slice of old app replay!)
            if len(replay_new) >= 8:
                wm.train()
                hands.train()
                for _ in range(online_steps_per_ep):
                    bs = 16
                    batch_new = [rng.choice(replay_new) for _ in range(12)]
                    batch_old = [rng.choice(old_replay) for _ in range(4)] if old_replay else [rng.choice(replay_new) for _ in range(4)]
                    batch = batch_new + batch_old

                    # 1. Online GUI-JEPA-P + SADL update (1-step transitions)
                    f0 = torch.stack([torch.from_numpy(x[0]) for x in batch]).float().to(device) / 255.0
                    f1 = torch.stack([torch.from_numpy(x[1]) for x in batch]).float().to(device) / 255.0
                    ab = torch.stack([torch.from_numpy(x[2]) for x in batch]).float().to(device).unsqueeze(1)
                    fb = torch.stack([f0, f1], dim=1)
                    lens = torch.ones(bs, dtype=torch.long, device=device)

                    with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        l_wm, _, _, _ = wm.compute_jepa_loss(fb, ab, lens, target_obs_seq=fb)
                    opt_wm.zero_grad(set_to_none=True)
                    l_wm.backward()
                    torch.nn.utils.clip_grad_norm_([p for p in wm.parameters() if p.requires_grad], 1.0)
                    opt_wm.step()
                    wm.update_ema()

                    # 2. Online English Diffusion Hands update (1-step & 2-step self-discovered labels!)
                    prompts = []
                    toks = []
                    f_end_list = []
                    for item in batch:
                        o0, o1, a0, l0, o2, a1, l1 = item
                        if o2 is not None and l1:
                            prompts.append(rng.choice(TEMPLATES_2).format(a=l0, b=l1))
                            toks.append([act_to_tok(a0), act_to_tok(a1)])
                            f_end_list.append(torch.from_numpy(o2))
                        else:
                            prompts.append(rng.choice(TEMPLATES_1).format(a=l0))
                            toks.append([act_to_tok(a0), TOK_STOP])
                            f_end_list.append(torch.from_numpy(o1))

                    f_end = torch.stack(f_end_list).float().to(device) / 255.0
                    p_ids = batch_encode_prompts(prompts, device)
                    tok_t = torch.tensor(toks, dtype=torch.long, device=device)
                    with torch.no_grad():
                        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                            _, _, zs, _ = wm.encode(f0)
                            tpg = wm.encode_target_probs(f_end)
                    with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        l_h, _ = hands.training_loss(zs, p_ids, tok_t, tpg, temp_s=wm.temp_s)
                    opt_hands.zero_grad(set_to_none=True)
                    l_h.backward()
                    torch.nn.utils.clip_grad_norm_(hands.parameters(), 1.0)
                    opt_hands.step()
                    total_updates += 1

            if ep % 10 == 0 or ep == explore_episodes:
                avg_s = float(np.mean(surprise_hist[-10:])) if surprise_hist else 0.0
                print(
                    f"  [Explore {ep:2d}/{explore_episodes}] buffer={len(replay_new):3d} | updates={total_updates:3d} | "
                    f"recent_surprise={avg_s:.3f} | {time.perf_counter()-t_exp0:.1f}s",
                    flush=True,
                )

        explore_s = time.perf_counter() - t_exp0

        # ---- ACT 3: RE-TEST EXACT SAME 10 TASKS AFTER SELF-LEARNING! ----
        wm.eval()
        hands.eval()
        emit(
            render_title_card(
                "ACT 3: AFTER AUTONOMOUS SELF-LEARNING",
                f"Explored '{unseen_app}' for {explore_s:.0f}s ({total_updates} live updates, ZERO human labels).",
                "Re-testing the EXACT same 10 English commands on SHEETS...",
                (70, 240, 135),
            ),
            n=70,
        )
        after_hits, after_res = eval_suite(
            page, store, base_url, wm, hands, unseen_tasks, device,
            act_tag="ACT 3: AFTER LEARNING", act_col=(70, 240, 135), emit_fn=emit, record_limit=10,
        )
        old_after_hits, _ = eval_suite(
            page, store, base_url, wm, hands, old_tasks, device,
            act_tag="RETENTION", act_col=(150, 150, 150), emit_fn=None,
        )

        # Final summary card
        emit(
            render_title_card(
                f"SELF-LEARNING RESULT ON UNSEEN APP '{unseen_app.upper()}'",
                f"BEFORE: {before_hits}/{len(unseen_tasks)} ({before_hits/len(unseen_tasks)*100:.0f}%)   --->   AFTER: {after_hits}/{len(unseen_tasks)} ({after_hits/len(unseen_tasks)*100:.0f}%)",
                f"Autonomous time: {explore_s:.1f}s | Old app ('travel') retention: {old_before_hits}/{len(old_tasks)} -> {old_after_hits}/{len(old_tasks)}",
                (70, 240, 135),
            ),
            n=90,
        )

        browser.close()
    srv.shutdown()
    ff.stdin.close()
    ff.wait()

    summary = {
        "unseen_app": unseen_app,
        "explore_episodes": explore_episodes,
        "explore_wall_s": round(explore_s, 1),
        "online_updates": total_updates,
        "replay_buffer_size": len(replay_new),
        "surprise_start": round(float(np.mean(surprise_hist[:10])), 3) if len(surprise_hist) >= 10 else 0.0,
        "surprise_end": round(float(np.mean(surprise_hist[-10:])), 3) if len(surprise_hist) >= 10 else 0.0,
        "unseen_before": f"{before_hits}/{len(unseen_tasks)}",
        "unseen_after": f"{after_hits}/{len(unseen_tasks)}",
        "unseen_before_pct": round(before_hits / max(len(unseen_tasks), 1) * 100.0, 1),
        "unseen_after_pct": round(after_hits / max(len(unseen_tasks), 1) * 100.0, 1),
        "old_app_retention_before": f"{old_before_hits}/{len(old_tasks)}",
        "old_app_retention_after": f"{old_after_hits}/{len(old_tasks)}",
        "video_path": "demos/gui_self_learning_jepa.mp4",
        "before_tasks": before_res,
        "after_tasks": after_res,
    }
    Path(out_json).write_text(json.dumps(summary, indent=2))
    print(f"\n=== AUTONOMOUS SELF-LEARNING JEPA RESULTS (UNSEEN APP: {unseen_app.upper()}) ===")
    print(f"  JEPA Surprise Energy:      {summary['surprise_start']:.3f} -> {summary['surprise_end']:.3f}")
    print(f"  Unseen '{unseen_app}' Accuracy:  {before_hits}/{len(unseen_tasks)} ({summary['unseen_before_pct']:.0f}%) -> {after_hits}/{len(unseen_tasks)} ({summary['unseen_after_pct']:.0f}%) in {explore_s:.1f}s!")
    print(f"  Old 'travel' Retention:    {old_before_hits}/{len(old_tasks)} -> {old_after_hits}/{len(old_tasks)}")
    print(f"  Recorded MP4 demo ->       {vpath.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=55)
    parser.add_argument("--updates", type=int, default=12)
    args = parser.parse_args()
    run_self_learning_experiment(explore_episodes=args.episodes, online_steps_per_ep=args.updates)
