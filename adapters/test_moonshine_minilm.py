"""Quick smoke test: Moonshine-tiny ONNX (streaming ASR) + MiniLM ONNX (semantic grounding) on real Zonos3 audio."""
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

dst = Path(r"c:\Projects\open-skydive\models")
enc = ort.InferenceSession(str(dst / "moonshine_encoder_int8.onnx"), providers=["CPUExecutionProvider"])
dec = ort.InferenceSession(str(dst / "moonshine_decoder_int8.onnx"), providers=["CPUExecutionProvider"])
tok = json.loads((dst / "moonshine_tokenizer.json").read_text(encoding="utf-8"))
vocab = {v: k for k, v in tok["model"]["vocab"].items()}

zd = np.load("data/audio_zonos_dataset.npz", allow_pickle=True)
for key in [k for k in zd.files if k.startswith("tr_cmd|")][:6]:
    w = zd[key].astype(np.float32)[None, :]
    t0 = time.perf_counter()
    hs = enc.run(None, {"input_values": w})[0]
    tokens = [1]  # BOS=1, EOS=2
    past = {}
    for layer in range(6):
        past[f"past_key_values.{layer}.decoder.key"] = np.zeros((1, 8, 0, 36), np.float32)
        past[f"past_key_values.{layer}.decoder.value"] = np.zeros((1, 8, 0, 36), np.float32)
        past[f"past_key_values.{layer}.encoder.key"] = np.zeros((1, 8, 0, 36), np.float32)
        past[f"past_key_values.{layer}.encoder.value"] = np.zeros((1, 8, 0, 36), np.float32)
    for step in range(20):
        feed = {
            "input_ids": np.array([[tokens[-1]]], np.int64),
            "encoder_hidden_states": hs,
            "use_cache_branch": np.array([step > 0], dtype=bool),
            **past,
        }
        outs = dec.run(None, feed)
        nxt = int(np.argmax(outs[0][0, -1]))
        if nxt == 2:
            break
        tokens.append(nxt)
        for layer in range(6):
            past[f"past_key_values.{layer}.decoder.key"] = outs[1 + layer * 4]
            past[f"past_key_values.{layer}.decoder.value"] = outs[2 + layer * 4]
            if step == 0:
                past[f"past_key_values.{layer}.encoder.key"] = outs[3 + layer * 4]
                past[f"past_key_values.{layer}.encoder.value"] = outs[4 + layer * 4]
    dt = (time.perf_counter() - t0) * 1000
    text = "".join(vocab.get(t, "") for t in tokens[1:]).replace("\u2581", " ").strip()
    print(f'{key:38s} => "{text}" ({dt:.1f} ms)')
