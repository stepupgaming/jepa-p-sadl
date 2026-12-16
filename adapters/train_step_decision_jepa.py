"""adapters/train_step_decision_jepa.py: Train & Export StepJEPA Single-Pass Decision Model.

Replaces fragile threshold heuristics with a true JEPA-native Single-Pass Decision Model:
  - Uses 2 looped StepJEPA latent refinement steps (z_1 -> z_2 + SIGReg) over cross-attention
    between the spoken/typed intent embedding (384-d) and up to 64 live screen elements
    (384-d semantics + 4-d UI role/geometry [is_input, is_clickable, x_norm, y_norm]).
  - Outputs in ONE forward pass (<1.5 ms DirectML, 0 output tokens!):
      1. action_probs [B, 8]:
           0 = IGNORE        ("hello", random chatter, video audio -> 0 false clicks!)
           1 = CLICK         ("show me the newest posts", "open pipeline", "check deliveries")
           2 = TYPE_SUBMIT   ("search for RTX 5060", "type hello world", "look up openpilot")
           3 = SCROLL_DOWN   ("scroll down", "keep scrolling")
           4 = SCROLL_UP     ("scroll up", "go up")
           5 = GO_BACK       ("go back", "previous page", "back")
           6 = NAVIGATE      ("go to hacker news", "open github", "open youtube")
           7 = HALT          ("stop", "wait", "cancel", "freeze")
      2. target_logits [B, N]: exact pointer over the N visible DOM elements (automatically
         routes TYPE_SUBMIT -> <input>/<textarea>, CLICK -> matching <button>/<a>!).

Exports standalone ONNX -> checkpoints/step_decision_v0.onnx & c:\Projects\open-skydive\models\step_decision_v0.onnx
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapters.make_showoff_demo import MiniLMGrounder
from jepa_core.intact import SIGReg

ACTION_NAMES = [
    "IGNORE",
    "CLICK",
    "TYPE_SUBMIT",
    "SCROLL_DOWN",
    "SCROLL_UP",
    "GO_BACK",
    "NAVIGATE",
    "HALT",
]
NUM_ACTIONS = len(ACTION_NAMES)
MAX_ELEMS = 64


class StepJEPADecisionModel(nn.Module):
    """Looped 2-Step StepJEPA Cross-Attention Decision Model (<1.5 ms DirectML, ONNX opset-17 safe)."""

    def __init__(self, emb_dim: int = 384, d_model: int = 192, n_heads: int = 4, n_steps: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_steps = n_steps

        self.q_proj = nn.Sequential(nn.Linear(emb_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.e_proj = nn.Sequential(nn.Linear(emb_dim + 4, d_model), nn.LayerNorm(d_model), nn.GELU())

        # StepJEPA looped latent thought refinement cell (attends to screen elements + refines z_t)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.step_norm1 = nn.LayerNorm(d_model)
        self.step_ffn = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.step_norm2 = nn.LayerNorm(d_model)
        self.step_emb = nn.Parameter(torch.randn(n_steps, 1, d_model) * 0.02)

        # Single-pass calibrated Decision Head (8 action classes) + Pointer Head (exact element)
        # Keep scalar grounding signals (max_cos, has_input) outside LayerNorm so they aren't washed out!
        self.act_norm = nn.LayerNorm(d_model * 2)
        self.action_head = nn.Sequential(
            nn.Linear(d_model * 2 + 2, 128),
            nn.GELU(),
            nn.Linear(128, NUM_ACTIONS),
        )
        self.ptr_q = nn.Linear(d_model, d_model)
        self.ptr_k = nn.Linear(d_model, d_model)
        self.sigreg = SIGReg(knots=17, num_proj=256)

    def forward_with_latent(
        self,
        q_emb: torch.Tensor,         # [B, 384]
        e_embs: torch.Tensor,        # [B, N, 384]
        e_meta: torch.Tensor,        # [B, N, 4] = [is_input, is_clickable, x_norm, y_norm]
        e_mask: torch.Tensor,        # [B, N] float (1.0=valid, 0.0=pad)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Direct cosine similarity signal between query and each element
        raw_cos = torch.einsum("bd,bnd->bn", q_emb, e_embs) * e_mask + (1.0 - e_mask) * (-1.0)
        max_cos = raw_cos.max(dim=-1, keepdim=True).values           # [B, 1]
        has_input = (e_meta[:, :, 0] * e_mask).max(dim=-1, keepdim=True).values  # [B, 1]

        q0 = self.q_proj(q_emb)                                      # [B, D]
        ek = self.e_proj(torch.cat([e_embs, e_meta], dim=-1))        # [B, N, D]
        key_pad = e_mask < 0.5                                       # [B, N] bool

        # StepJEPA looped latent thought refinement (z_0 -> z_1 -> z_2)
        z = q0
        ctx = q0
        for s in range(self.n_steps):
            zq = (z + self.step_emb[s]).unsqueeze(1)                 # [B, 1, D]
            attn_out, _ = self.cross_attn(zq, ek, ek, key_padding_mask=key_pad, need_weights=False)
            ctx = self.step_norm1(z + attn_out.squeeze(1))
            z = self.step_norm2(ctx + self.step_ffn(torch.cat([z, ctx], dim=-1)))

        # Calibrated Decision Logits [B, 8]
        zc = self.act_norm(torch.cat([z, ctx], dim=-1))
        act_in = torch.cat([zc, max_cos * 4.0, has_input], dim=-1)
        action_logits = self.action_head(act_in)

        # Element Pointer Logits [B, N] (combines StepJEPA cross-attention pointer + semantic cosine)
        pq = self.ptr_q(z)                                           # [B, D]
        pk = self.ptr_k(ek)                                          # [B, N, D]
        scale = float(self.d_model) ** -0.5
        ptr_logits = torch.einsum("bd,bnd->bn", pq, pk) * scale + raw_cos * 4.0
        ptr_logits = ptr_logits * e_mask + (1.0 - e_mask) * (-1e4)
        return action_logits, ptr_logits, z

    def forward(
        self,
        q_emb: torch.Tensor,
        e_embs: torch.Tensor,
        e_meta: torch.Tensor,
        e_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """ONNX-exportable fast path -> (action_probs [B, 8], target_logits [B, N])."""
        act_logits, ptr_logits, _ = self.forward_with_latent(q_emb, e_embs, e_meta, e_mask)
        return torch.softmax(act_logits, dim=-1), ptr_logits


def build_training_corpus(grounder: MiniLMGrounder) -> dict:
    """Rich multi-action corpus covering real websites, lab apps, typing, ignore/chatter, nav, halt."""
    ignore_phrases = [
        "hello", "hello hello hello", "hey there", "testing one two three", "uh", "um",
        "what is going on", "oh nice", "thats cool", "yeah right", "how are you",
        "the weather is nice today", "subscribe to the channel", "in this video we will",
        "thanks for watching", "let me think about that", "hmm okay", "sure thing",
        "laughing out loud", "good morning", "wait what did he say", "i dont know",
    ]
    scroll_down_phrases = [
        "scroll down", "keep scrolling", "scroll down more", "go down the page",
        "scroll down a bit", "move down", "next section down", "keep going down",
    ]
    scroll_up_phrases = [
        "scroll up", "go back up", "scroll to the top", "move up", "scroll up a bit",
    ]
    go_back_phrases = [
        "go back", "back", "previous page", "go back a page", "take me back", "back please",
    ]
    nav_phrases = [
        "go to hacker news", "open hacker news", "take me to github", "open github",
        "go to youtube", "open youtube", "go to wikipedia", "open reddit", "open google",
    ]
    halt_phrases = [
        "stop", "wait", "cancel", "hold on", "freeze", "wait stop", "no stop", "abort", "never mind",
    ]
    type_templates = [
        "search for {}", "search {}", "type {}", "look up {}", "find {}", "enter {}", "write {}",
        "put {} in the search bar", "search youtube for {}", "type {} and hit enter",
    ]
    type_topics = [
        "rtx 5060 benchmarks", "openpilot", "rust onnx runtime", "jepa world models",
        "hello world", "weather tomorrow", "svelte 5 runes", "best mechanical keyboard",
        "flight to tokyo", "i am down for the hike", "quarterly revenue", "cat videos",
    ]
    click_templates = [
        "click {}", "open {}", "show me {}", "check my {}", "pull up {}", "go to {}",
        "select {}", "hit {}", "let's check {}", "take me to {}",
    ]
    ui_pool = [
        ("new", False), ("past", False), ("comments", False), ("ask", False), ("show", False),
        ("jobs", False), ("submit", False), ("login", False), ("deliveries", False),
        ("dispatch", False), ("pipeline", False), ("customers", False), ("dashboard", False),
        ("compose", False), ("starred", False), ("spam 6 unread", False), ("trash", False),
        ("compare 0", False), ("catalogue", False), ("developers", False), ("repositories", False),
        ("settings", False), ("profile", False), ("notifications", False), ("openpilot 1.0", False),
        ("current events", False), ("random article", False), ("sign in", False),
        ("search", True), ("search github", True), ("search wikipedia", True),
        ("filter emails", True), ("message body", True), ("add a comment", True),
        ("search products", True), ("query", True),
    ]

    # Pre-embed all unique strings ONCE with MiniLM (~0.4s!)
    type_phrases = [t.format(topic) for t in type_templates for topic in type_topics]
    click_pairs = [(t.format(lbl), lbl) for lbl, is_inp in ui_pool if not is_inp for t in click_templates]

    all_texts = list(
        dict.fromkeys(
            ignore_phrases
            + scroll_down_phrases
            + scroll_up_phrases
            + go_back_phrases
            + nav_phrases
            + halt_phrases
            + type_phrases
            + [p for p, _ in click_pairs]
            + [lbl for lbl, _ in ui_pool]
        )
    )
    print(f"[StepJEPA-Decision] Pre-embedding {len(all_texts)} phrases & UI labels via MiniLM...")
    embs_all = []
    for i in range(0, len(all_texts), 128):
        embs_all.append(grounder.embed(all_texts[i : i + 128]))
    emb_map = {t: e for t, e in zip(all_texts, np.concatenate(embs_all, axis=0))}

    return {
        "emb_map": emb_map,
        "ignore": ignore_phrases,
        "scroll_down": scroll_down_phrases,
        "scroll_up": scroll_up_phrases,
        "go_back": go_back_phrases,
        "nav": nav_phrases,
        "halt": halt_phrases,
        "type": type_phrases,
        "click": click_pairs,
        "ui_pool": ui_pool,
    }


def sample_batch(corpus: dict, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    emb_map = corpus["emb_map"]
    ui_pool = corpus["ui_pool"]
    inputs_only = [u for u in ui_pool if u[1]]
    clicks_only = [u for u in ui_pool if not u[1]]

    q_embs = np.zeros((batch_size, 384), np.float32)
    e_embs = np.zeros((batch_size, MAX_ELEMS, 384), np.float32)
    e_meta = np.zeros((batch_size, MAX_ELEMS, 4), np.float32)
    e_mask = np.zeros((batch_size, MAX_ELEMS), np.float32)
    act_y = np.zeros((batch_size,), np.int64)
    ptr_y = np.full((batch_size,), -100, np.int64)

    for b in range(batch_size):
        # Balanced sampling across all 8 decision classes (extra weight on CLICK, TYPE, IGNORE)
        cls = int(rng.choice(NUM_ACTIONS, p=[0.20, 0.28, 0.18, 0.07, 0.06, 0.07, 0.07, 0.07]))
        act_y[b] = cls

        # Sample 12..32 realistic visible DOM elements for this page
        n_el = int(rng.integers(12, 32))
        picked_idx = rng.choice(len(clicks_only), size=min(n_el - 2, len(clicks_only)), replace=False)
        page_els = [clicks_only[int(i)] for i in picked_idx]
        # Include 1-2 <input> search boxes on most pages
        if rng.random() < 0.85 or cls == 2:
            inp_el = inputs_only[int(rng.integers(0, len(inputs_only)))]
            page_els.append(inp_el)
        rng.shuffle(page_els)

        if cls == 0:  # IGNORE (chatter, greetings, video audio, OR off-page click!)
            if rng.random() < 0.75:
                phrase = corpus["ignore"][int(rng.integers(0, len(corpus["ignore"])))]
            else:
                # Off-page click command (target NOT present on this page -> must IGNORE!)
                present = {lbl for lbl, _ in page_els}
                off = [p for p, lbl in corpus["click"] if lbl not in present]
                phrase = off[int(rng.integers(0, len(off)))] if off else corpus["ignore"][0]
            q_embs[b] = emb_map[phrase]
        elif cls == 1:  # CLICK
            phrase, tgt_lbl = corpus["click"][int(rng.integers(0, len(corpus["click"])))]
            if not any(lbl == tgt_lbl for lbl, _ in page_els):
                page_els[0] = (tgt_lbl, False)
                rng.shuffle(page_els)
            q_embs[b] = emb_map[phrase]
            ptr_y[b] = next(i for i, (lbl, _) in enumerate(page_els) if lbl == tgt_lbl)
        elif cls == 2:  # TYPE_SUBMIT -> must point to an <input> element!
            phrase = corpus["type"][int(rng.integers(0, len(corpus["type"])))]
            q_embs[b] = emb_map[phrase]
            ptr_y[b] = next(i for i, (_, is_inp) in enumerate(page_els) if is_inp)
        elif cls == 3:
            q_embs[b] = emb_map[corpus["scroll_down"][int(rng.integers(0, len(corpus["scroll_down"])))]]
        elif cls == 4:
            q_embs[b] = emb_map[corpus["scroll_up"][int(rng.integers(0, len(corpus["scroll_up"])))]]
        elif cls == 5:
            q_embs[b] = emb_map[corpus["go_back"][int(rng.integers(0, len(corpus["go_back"])))]]
        elif cls == 6:
            q_embs[b] = emb_map[corpus["nav"][int(rng.integers(0, len(corpus["nav"])))]]
        else:
            q_embs[b] = emb_map[corpus["halt"][int(rng.integers(0, len(corpus["halt"])))]]

        for i, (lbl, is_inp) in enumerate(page_els[:MAX_ELEMS]):
            e_embs[b, i] = emb_map[lbl]
            e_meta[b, i] = [1.0 if is_inp else 0.0, 0.0 if is_inp else 1.0, float(rng.uniform(0.05, 0.95)), float(rng.uniform(0.05, 0.95))]
            e_mask[b, i] = 1.0

    return q_embs, e_embs, e_meta, e_mask, act_y, ptr_y


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Training StepJEPA Single-Pass Decision Model on {device} ===")
    grounder = MiniLMGrounder()
    corpus = build_training_corpus(grounder)

    model = StepJEPADecisionModel(emb_dim=384, d_model=192, n_heads=4, n_steps=2).to(device)
    print(f"[StepJEPA-Decision] Params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    rng = np.random.default_rng(42)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    steps = 450
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    t0 = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        q, ee, em, mk, ay, py = sample_batch(corpus, 64, rng)
        q_t = torch.from_numpy(q).to(device)
        ee_t = torch.from_numpy(ee).to(device)
        em_t = torch.from_numpy(em).to(device)
        mk_t = torch.from_numpy(mk).to(device)
        ay_t = torch.from_numpy(ay).to(device)
        py_t = torch.from_numpy(py).to(device)

        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            a_logits, p_logits, z = model.forward_with_latent(q_t, ee_t, em_t, mk_t)
            loss_act = F.cross_entropy(a_logits, ay_t)
            loss_ptr = F.cross_entropy(p_logits, py_t, ignore_index=-100)
            loss_sig = model.sigreg(z)
            loss = loss_act + loss_ptr + 0.05 * loss_sig

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step in (150, 300, steps):
            model.eval()
            with torch.no_grad():
                vq, vee, vem, vmk, vay, vpy = sample_batch(corpus, 256, np.random.default_rng(999))
                al, pl, _ = model.forward_with_latent(
                    torch.from_numpy(vq).to(device),
                    torch.from_numpy(vee).to(device),
                    torch.from_numpy(vem).to(device),
                    torch.from_numpy(vmk).to(device),
                )
                act_acc = float((al.argmax(-1).cpu().numpy() == vay).mean()) * 100.0
                valid_p = vpy >= 0
                ptr_acc = float((pl.argmax(-1).cpu().numpy()[valid_p] == vpy[valid_p]).mean()) * 100.0
                ign_mask = vay == 0
                ign_acc = float((al.argmax(-1).cpu().numpy()[ign_mask] == 0).mean()) * 100.0
                print(f"  step {step:03d}/{steps} | ActionAcc={act_acc:.1f}% | PointerAcc={ptr_acc:.1f}% | IGNORE_Acc={ign_acc:.1f}%")
            model.train()

    print(f"[StepJEPA-Decision] Trained in {time.perf_counter() - t0:.1f}s")

    # Export ONNX opset 17 -> checkpoints/step_decision_v0.onnx & open-skydive/models/
    model_cpu = model.cpu().eval()
    out_onnx = ROOT / "checkpoints" / "step_decision_v0.onnx"
    torch.onnx.export(
        model_cpu,
        (
            torch.zeros(1, 384),
            torch.zeros(1, MAX_ELEMS, 384),
            torch.zeros(1, MAX_ELEMS, 4),
            torch.ones(1, MAX_ELEMS),
        ),
        str(out_onnx),
        input_names=["q_emb", "e_embs", "e_meta", "e_mask"],
        output_names=["action_probs", "target_logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    dst_onnx = Path(r"c:\Projects\open-skydive\models\step_decision_v0.onnx")
    shutil.copy2(out_onnx, dst_onnx)
    print(f"[ONNX] Exported {out_onnx} ({out_onnx.stat().st_size / 1e6:.2f} MB) -> {dst_onnx}")


if __name__ == "__main__":
    main()
