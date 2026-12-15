"""
adapters/gui_collect_v2.py: High-Res (256x160) DOM-Labeled Browser Trace Collector.

Collects real 2-step visibly-changing trajectories from nodecode-desktop's offline CUA lab
(crm, mail, shop, ops, travel) at 256x160 RGB (4x sharper than v1) while capturing the exact
visible text label of every clicked UI element from the live DOM.

Saves data/gui_traces_v2.npz:
  - frames:  (N, 3, 3, 160, 256) uint8 real browser screenshots
  - actions: (N, 2, 3) float32 -> [0=click, x_norm, y_norm]
  - labels:  (N, 2) unicode strings -> exact visible button/tab/link text clicked
  - app_ids: (N,) int64
  - changed: (N, 2) bool
"""

import argparse
import io
import random
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.gui_collect import LAB_WEB_DIR, TARGET_APPS, VIEW_H, VIEW_W, start_lab_server

OBS_W_V2, OBS_H_V2 = 256, 160  # exact 16:10 -> 16x10 = 160 patches at stride 16

FIND_LABELED_ELEMENTS_JS = """
() => {
  const sels = 'a, button, input, select, textarea, [role="button"], [role="tab"], [role="menuitem"], tr[onclick], [data-action], .tab, .nav-item, .card, .btn';
  const els = Array.from(document.querySelectorAll(sels));
  const out = [];
  const seen = new Set();
  for (const el of els) {
    const r = el.getBoundingClientRect();
    if (r.width < 10 || r.height < 10) continue;
    if (r.right < 0 || r.bottom < 0 || r.left > window.innerWidth || r.top > window.innerHeight) continue;
    const st = window.getComputedStyle(el);
    if (st.visibility === 'hidden' || st.display === 'none' || parseFloat(st.opacity) < 0.05) continue;
    const cx = Math.min(Math.max(r.left + r.width / 2, 2), window.innerWidth - 2);
    const cy = Math.min(Math.max(r.top + r.height / 2, 2), window.innerHeight - 2);
    const key = Math.round(cx / 12) + '_' + Math.round(cy / 12);
    if (seen.has(key)) continue;
    seen.add(key);

    let txt = (el.innerText || el.textContent || el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.getAttribute('title') || el.value || '').trim();
    txt = txt.replace(/\\s+/g, ' ').slice(0, 40);
    if (!txt || txt.length < 2) continue;

    const tag = el.tagName.toLowerCase();
    const isInput = (tag === 'input' && !['checkbox','radio','submit','button'].includes((el.type||'').toLowerCase())) || tag === 'textarea';
    out.push({ x: cx, y: cy, isInput: isInput, label: txt });
  }
  return out;
}
"""


def clean_label(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9\s\-_/+]", " ", s.lower())
    s = re.sub(r"\s+", " ", s).strip()
    words = s.split()[:4]
    return " ".join(words)


def grab_frame_v2(page) -> np.ndarray:
    png = page.screenshot(type="png")
    im = Image.open(io.BytesIO(png)).convert("RGB").resize((OBS_W_V2, OBS_H_V2), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.uint8)
    return np.transpose(arr, (2, 0, 1))


def frame_diff_u8(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def collect_v2(
    num_episodes: int = 800,
    steps_per_ep: int = 2,
    port: int = 17620,
    out_path: str = "data/gui_traces_v2.npz",
    seed: int = 101,
):
    rng = random.Random(seed)
    avail_apps = [a for a in TARGET_APPS if (LAB_WEB_DIR / a / "index.html").is_file()]
    assert avail_apps, f"No lab apps found in {LAB_WEB_DIR}"
    print(f"Collecting {num_episodes} DOM-labeled {OBS_W_V2}x{OBS_H_V2} episodes across {avail_apps}", flush=True)

    srv, store = start_lab_server(LAB_WEB_DIR, port=port)
    base_url = f"http://127.0.0.1:{port}"

    frames = np.zeros((num_episodes, steps_per_ep + 1, 3, OBS_H_V2, OBS_W_V2), dtype=np.uint8)
    actions = np.zeros((num_episodes, steps_per_ep, 3), dtype=np.float32)
    labels = np.empty((num_episodes, steps_per_ep), dtype="<U48")
    labels[:] = ""
    app_ids = np.zeros((num_episodes,), dtype=np.int64)
    changed = np.zeros((num_episodes, steps_per_ep), dtype=np.bool_)

    t0 = time.perf_counter()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H})
        page = context.new_page()

        for ep in range(num_episodes):
            app_idx = ep % len(avail_apps)
            app = avail_apps[app_idx]
            app_ids[ep] = app_idx

            store.reset(app)
            nav_ok = False
            for _retry in range(2):
                try:
                    page.goto(f"{base_url}/{app}/", wait_until="domcontentloaded", timeout=8000)
                    page.wait_for_timeout(80)
                    nav_ok = True
                    break
                except Exception:
                    try:
                        page.close()
                    except Exception:
                        pass
                    page = context.new_page()
            if not nav_ok:
                continue

            # 30% of episodes take 1 random warmup click so we also cover deeper states
            if rng.random() < 0.30:
                els = page.evaluate(FIND_LABELED_ELEMENTS_JS)
                if els:
                    el = rng.choice(els)
                    try:
                        page.mouse.click(el["x"], el["y"])
                        page.wait_for_timeout(50)
                    except Exception:
                        pass

            cur_frame = grab_frame_v2(page)
            frames[ep, 0] = cur_frame

            for t in range(steps_per_ep):
                els = page.evaluate(FIND_LABELED_ELEMENTS_JS)
                if not els:
                    frames[ep, t + 1] = cur_frame
                    continue

                rng.shuffle(els)
                chosen = None
                nxt_frame = cur_frame
                did_change = False

                # Try up to 3 labeled clicks to get a real visible UI transition!
                for cand in els[:3]:
                    x, y = float(cand["x"]), float(cand["y"])
                    lbl = clean_label(cand["label"])
                    if not lbl:
                        continue
                    try:
                        page.mouse.click(x, y)
                        page.wait_for_timeout(55)
                    except Exception:
                        continue
                    f_after = grab_frame_v2(page)
                    chosen = (x, y, lbl)
                    nxt_frame = f_after
                    if frame_diff_u8(cur_frame, f_after) >= 0.8:
                        did_change = True
                        break

                if chosen is not None:
                    actions[ep, t] = [0.0, chosen[0] / VIEW_W, chosen[1] / VIEW_H]
                    labels[ep, t] = chosen[2]
                frames[ep, t + 1] = nxt_frame
                changed[ep, t] = did_change
                cur_frame = nxt_frame

            if (ep + 1) % 100 == 0 or (ep + 1) == num_episodes:
                c1 = changed[: ep + 1].mean() * 100.0
                c_both = changed[: ep + 1].all(axis=1).mean() * 100.0
                print(
                    f"  [Collect v2] {ep+1:4d}/{num_episodes} eps | step_chg={c1:5.1f}% | both_steps_chg={c_both:5.1f}% | "
                    f"{time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
                # Periodic checkpoint save so progress is never lost
                out_tmp = Path(out_path)
                out_tmp.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    out_tmp,
                    frames=frames[: ep + 1],
                    actions=actions[: ep + 1],
                    labels=labels[: ep + 1],
                    app_ids=app_ids[: ep + 1],
                    changed=changed[: ep + 1],
                    apps=np.array(avail_apps),
                )

        browser.close()
    srv.shutdown()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        frames=frames,
        actions=actions,
        labels=labels,
        app_ids=app_ids,
        changed=changed,
        apps=np.array(avail_apps),
    )
    print(f"Saved {num_episodes} DOM-labeled {OBS_W_V2}x{OBS_H_V2} episodes -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--port", type=int, default=17620)
    parser.add_argument("--out", type=str, default="data/gui_traces_v2.npz")
    args = parser.parse_args()
    collect_v2(args.episodes, args.steps, args.port, args.out)
