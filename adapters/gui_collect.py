"""
adapters/gui_collect.py: Real Browser/GUI Trace Collector for nodecode-desktop's offline CUA lab.

Spins up a lightweight local mirror of CUA_LAB_WEB_DIR (with /api/<app>/state
and /api/<app>/reset) on an ephemeral localhost port, then drives headless Chromium via
Playwright (100% CPU) across the real offline web apps (crm, mail, shop, helpdesk, ops,
calendar, travel, backoffice, sheets) at 1280x800 viewport.

Records compact trajectories of:
  - frames:  (N, L+1, 3, 80, 128) uint8 real browser screenshots
  - actions: (N, L, 3) float32 -> [action_type, x_norm, y_norm]
      action_type: 0=click, 1=type_text, 2=scroll_down, 3=scroll_up
  - app_ids: (N,) int64 app index
  - changed: (N, L) bool whether the action produced a visible screen change
"""

import argparse
import io
import json
import mimetypes
import os
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

LAB_WEB_DIR = Path(os.environ.get("CUA_LAB_WEB_DIR", "./lab_web"))
VIEW_W, VIEW_H = 1280, 800
OBS_W, OBS_H = 128, 80  # exact 16:10 aspect ratio -> 16x10 = 160 patches at stride 8

TARGET_APPS = [
    "crm",
    "mail",
    "shop",
    "helpdesk",
    "ops",
    "calendar",
    "travel",
    "backoffice",
]

SAMPLE_TEXTS = ["acme", "urgent", "invoice", "alice", "order", "2026", "open", "vip"]

# JS helper to discover visible clickable / typeable UI elements in the live DOM
FIND_ELEMENTS_JS = """
() => {
  const sels = 'a, button, input, select, textarea, [role="button"], [role="tab"], [role="menuitem"], tr[onclick], [data-action], .tab, .nav-item';
  const els = Array.from(document.querySelectorAll(sels));
  const out = [];
  for (const el of els) {
    const r = el.getBoundingClientRect();
    if (r.width < 8 || r.height < 8) continue;
    if (r.right < 0 || r.bottom < 0 || r.left > window.innerWidth || r.top > window.innerHeight) continue;
    const st = window.getComputedStyle(el);
    if (st.visibility === 'hidden' || st.display === 'none' || parseFloat(st.opacity) < 0.05) continue;
    const cx = Math.min(Math.max(r.left + r.width / 2, 2), window.innerWidth - 2);
    const cy = Math.min(Math.max(r.top + r.height / 2, 2), window.innerHeight - 2);
    const tag = el.tagName.toLowerCase();
    const isInput = (tag === 'input' && !['checkbox','radio','submit','button'].includes((el.type||'').toLowerCase())) || tag === 'textarea';
    out.push({ x: cx, y: cy, isInput: isInput });
  }
  return out;
}
"""


class LabStateStore:
    def __init__(self, web_dir: Path):
        self.web_dir = web_dir
        self.lock = threading.Lock()
        self.states: dict[str, dict] = {}
        self.events: dict[str, list] = {}

    def _load_seed(self, app: str, variant: str | None = None):
        fname = f"seed.{variant}.json" if variant else "seed.json"
        p = self.web_dir / app / fname
        if not p.exists():
            p = self.web_dir / app / "seed.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8-sig"))
        return {}

    def get_state(self, app: str):
        with self.lock:
            if app not in self.states:
                self.states[app] = self._load_seed(app)
            return self.states[app]

    def put_state(self, app: str, data):
        with self.lock:
            self.states[app] = data

    def reset(self, app: str, variant: str | None = None):
        with self.lock:
            self.states[app] = self._load_seed(app, variant)
            self.events[app] = []
            return self.states[app]

    def add_event(self, app: str, ev):
        with self.lock:
            self.events.setdefault(app, []).append(ev)

    def get_events(self, app: str):
        with self.lock:
            return list(self.events.get(app, []))


def start_lab_server(web_dir: Path, port: int = 17600):
    store = LabStateStore(web_dir)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return  # quiet

        def _send_json(self, code: int, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path.startswith("/api/"):
                parts = path.strip("/").split("/")
                if len(parts) == 2 and parts[1] == "apps":
                    apps = sorted(d.name for d in web_dir.iterdir() if d.is_dir() and (d / "index.html").is_file())
                    return self._send_json(200, apps)
                if len(parts) == 3 and parts[2] == "state":
                    return self._send_json(200, store.get_state(parts[1]))
                if len(parts) == 3 and parts[2] == "events":
                    return self._send_json(200, store.get_events(parts[1]))
                return self._send_json(404, {"error": "not found"})

            rel = path.lstrip("/")
            if rel == "" or rel.endswith("/"):
                rel = rel + "index.html"
            file_path = (web_dir / rel).resolve()
            if not str(file_path).startswith(str(web_dir.resolve())) or not file_path.is_file():
                # Try directory index
                idx_path = (web_dir / rel / "index.html").resolve()
                if idx_path.is_file():
                    file_path = idx_path
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
            # Never serve seeds
            if file_path.name.startswith("seed.") and file_path.suffix == ".json":
                self.send_response(403)
                self.end_headers()
                return
            data = file_path.read_bytes()
            ctype, _ = mimetypes.guess_type(str(file_path))
            self.send_response(200)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_PUT(self):
            parsed = urlparse(self.path)
            parts = parsed.path.strip("/").split("/")
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            if len(parts) == 3 and parts[0] == "api" and parts[2] == "state":
                store.put_state(parts[1], json.loads(raw.decode("utf-8")))
                return self._send_json(200, {"ok": True})
            return self._send_json(404, {"error": "not found"})

        def do_POST(self):
            parsed = urlparse(self.path)
            parts = parsed.path.strip("/").split("/")
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            if len(parts) == 3 and parts[0] == "api" and parts[2] == "reset":
                qs = parse_qs(parsed.query)
                variant = qs.get("variant", [None])[0]
                return self._send_json(200, store.reset(parts[1], variant))
            if len(parts) == 3 and parts[0] == "api" and parts[2] == "event":
                try:
                    ev = json.loads(raw.decode("utf-8"))
                except Exception:
                    ev = {"raw": raw.decode("utf-8", errors="ignore")}
                store.add_event(parts[1], ev)
                return self._send_json(200, {"ok": True})
            return self._send_json(404, {"error": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, store


def grab_frame(page) -> np.ndarray:
    """Capture screenshot as (3, OBS_H, OBS_W) uint8."""
    png = page.screenshot(type="png")
    im = Image.open(io.BytesIO(png)).convert("RGB").resize((OBS_W, OBS_H), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.uint8)  # (H, W, 3)
    return np.transpose(arr, (2, 0, 1))   # (3, H, W)


def collect_traces(
    num_episodes: int = 320,
    steps_per_ep: int = 3,
    port: int = 17600,
    out_path: str = "data/gui_traces.npz",
    seed: int = 42,
):
    rng = random.Random(seed)
    avail_apps = [a for a in TARGET_APPS if (LAB_WEB_DIR / a / "index.html").is_file()]
    assert avail_apps, f"No lab apps found in {LAB_WEB_DIR}"
    print(f"Found {len(avail_apps)} offline lab apps: {avail_apps}", flush=True)

    srv, store = start_lab_server(LAB_WEB_DIR, port=port)
    base_url = f"http://127.0.0.1:{port}"

    frames = np.zeros((num_episodes, steps_per_ep + 1, 3, OBS_H, OBS_W), dtype=np.uint8)
    actions = np.zeros((num_episodes, steps_per_ep, 3), dtype=np.float32)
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

            # Reset app backend state cleanly
            store.reset(app)
            page.goto(f"{base_url}/{app}/", wait_until="load", timeout=10000)
            page.wait_for_timeout(120)

            # Optionally take 0..2 random warmup clicks so trajectories start from diverse screens!
            for _ in range(rng.randint(0, 2)):
                els = page.evaluate(FIND_ELEMENTS_JS)
                if els:
                    el = rng.choice(els)
                    try:
                        page.mouse.click(el["x"], el["y"])
                        page.wait_for_timeout(60)
                    except Exception:
                        pass

            cur_frame = grab_frame(page)
            frames[ep, 0] = cur_frame

            for t in range(steps_per_ep):
                els = page.evaluate(FIND_ELEMENTS_JS)
                # 85% interactive element click/type, 15% scroll
                r = rng.random()
                if els and r < 0.85:
                    el = rng.choice(els)
                    x, y = float(el["x"]), float(el["y"])
                    try:
                        page.mouse.click(x, y)
                        if el["isInput"] and rng.random() < 0.7:
                            txt = rng.choice(SAMPLE_TEXTS)
                            page.keyboard.type(txt, delay=5)
                            page.keyboard.press("Enter")
                            act_type = 1.0
                        else:
                            act_type = 0.0
                    except Exception:
                        act_type = 0.0
                    actions[ep, t] = [act_type, x / VIEW_W, y / VIEW_H]
                else:
                    if rng.random() < 0.6:
                        page.mouse.wheel(0, 320)
                        actions[ep, t] = [2.0, 0.5, 0.5]
                    else:
                        page.mouse.wheel(0, -320)
                        actions[ep, t] = [3.0, 0.5, 0.5]

                page.wait_for_timeout(80)
                nxt_frame = grab_frame(page)
                frames[ep, t + 1] = nxt_frame
                # Visual difference check (mean abs pixel diff > 1.0 out of 255)
                diff = float(np.abs(nxt_frame.astype(np.float32) - cur_frame.astype(np.float32)).mean())
                changed[ep, t] = diff > 0.5
                cur_frame = nxt_frame

            if (ep + 1) % 40 == 0 or (ep + 1) == num_episodes:
                chg_rate = changed[: ep + 1].mean() * 100.0
                print(
                    f"  [Collect] {ep+1:4d}/{num_episodes} eps | {chg_rate:5.1f}% visible state changes | "
                    f"{time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        browser.close()
    srv.shutdown()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        frames=frames,
        actions=actions,
        app_ids=app_ids,
        changed=changed,
        apps=np.array(avail_apps),
    )
    print(f"Saved {num_episodes} real browser trajectories ({num_episodes*steps_per_ep} transitions) to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=320)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--port", type=int, default=17600)
    parser.add_argument("--out", type=str, default="data/gui_traces.npz")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    collect_traces(args.episodes, args.steps, args.port, args.out, args.seed)
