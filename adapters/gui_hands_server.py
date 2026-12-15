"""
adapters/gui_hands_server.py: Local HTTP Tool Server for Qwen4 35B / nodecode-desktop.

Exposes our trained 256x160 GUI-JEPA-P + English-Conditioned Parallel Diffusion Hands
as a fast JSON endpoint so an LLM (e.g. Qwen4 35B in nodecode-desktop/basalt) can delegate
multi-step browser click chains with a single short text tool call:

  POST http://127.0.0.1:17700/plan
  Body: {"image_base64": "<png/jpg base64>", "prompt": "click deals, then click new deal"}
  Resp: {"clicks": [{"x_norm": 0.12, "y_norm": 0.35}, ...], "plan_ms": 18.4}
"""

import argparse
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.gui_world_v2 import (
    GRID_H,
    GRID_W,
    OBS_H_V2,
    OBS_W_V2,
    TOK_STOP,
    TextConditionedDiffusionHands,
    batch_encode_prompts,
    build_gui_world_model_v2,
)
from adapters.train_gui_hands import score_plans_v2


def start_hands_server(
    jepa_ckpt: str = "checkpoints/gui_jepa_v2.pt",
    hands_ckpt: str = "checkpoints/gui_text_hands.pt",
    port: int = 17700,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wm = build_gui_world_model_v2(d_model=192, n_heads=6, pred_layers=4, num_prototypes=64, use_sadl=True, sadl_weight=0.15).to(device)
    wm.load_state_dict(torch.load(jepa_ckpt, map_location=device, weights_only=True))
    wm.eval()

    hands = TextConditionedDiffusionHands(d_model=192, n_heads=6, num_prototypes=64, max_horizon=2).to(device)
    hands.load_state_dict(torch.load(hands_ckpt, map_location=device, weights_only=True))
    hands.eval()

    @torch.no_grad()
    def infer(img_bytes: bytes, prompt: str):
        im = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((OBS_W_V2, OBS_H_V2), Image.BILINEAR)
        arr = np.transpose(np.asarray(im, dtype=np.uint8), (2, 0, 1)).copy()
        obs_t = torch.from_numpy(arr).float().unsqueeze(0).to(device) / 255.0
        p_ids = batch_encode_prompts([prompt], device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, _, z_cur, _ = wm.encode(obs_t)
            cands, gprobs_hat = hands.sample_plans(z_cur, p_ids, num_samples=8, num_steps=3, temperature=0.7)
            energies = score_plans_v2(wm, z_cur, gprobs_hat, cands)
        best_k = int(energies[0].argmin().item())
        plan_toks = cands[0, best_k].tolist()
        if device.type == "cuda":
            torch.cuda.synchronize()
        plan_ms = (time.perf_counter() - t0) * 1000.0

        clicks = []
        for tk in plan_toks:
            if tk == TOK_STOP or tk >= GRID_W * GRID_H:
                continue
            gx = tk % GRID_W
            gy = tk // GRID_W
            clicks.append({"x_norm": (gx + 0.5) / float(GRID_W), "y_norm": (gy + 0.5) / float(GRID_H)})
        return {"clicks": clicks, "plan_ms": round(plan_ms, 2), "prompt": prompt}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                body = json.dumps({"ok": True, "device": str(device)}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path != "/plan":
                self.send_response(404)
                self.end_headers()
                return
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n).decode("utf-8"))
            img_b = base64.b64decode(payload["image_base64"])
            resp = infer(img_b, payload["prompt"])
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"360-JEPA Hands HTTP Tool Server listening on http://127.0.0.1:{port} (device={device})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=17700)
    args = parser.parse_args()
    start_hands_server(port=args.port)
