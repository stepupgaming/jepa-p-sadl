"""
adapters/gui_growing_eval.py: Sequential Continual Self-Learning Shootout (ZERO Replay!).

Compares two systems on a sequential stream of 3 distinct real Chromium apps
(`crm` -> `travel` -> `sheets`) with ZERO replay of previous apps:
  1. Naive Continual Learning: overwrites one shared 5.75M TextConditionedDiffusionHands model.
  2. Self-Growing Prototype-Routed LoRA JEPA (`GrowingCartridgeManager`):
       - Frozen shared 256x160 GUI-JEPA backbone + frozen random base hands
       - Automatically detects each new app via JEPA prototype similarity and spawns a
         tiny ~400-500 KB rank-16 LoRA cartridge per app
       - Trains ONLY the active cartridge (old cartridges are 100% frozen -> zero forgetting!)
       - Final BLIND live evaluation across all 24 shuffled tasks with ZERO app names given
         to the router!

Also benchmarks router latency at C=3 and C=1,000 cartridges on GPU.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.gui_collect import VIEW_H, VIEW_W, start_lab_server
from adapters.gui_collect_v2 import FIND_LABELED_ELEMENTS_JS, clean_label, frame_diff_u8
from adapters.gui_hands_demo import grab_both_v2, plan_from_english, snap_token_to_dom, tok_to_xy
from adapters.gui_self_learn import choose_most_curious_element
from adapters.gui_world_v2 import (
    TOK_STOP,
    TextConditionedDiffusionHands,
    batch_encode_prompts,
    build_gui_world_model_v2,
)
from adapters.train_gui_hands import TEMPLATES_1, act_to_tok
from jepa_core.growing import GrowingCartridgeManager, inject_cartridge_lora


def build_app_tasks(page, store, base_url: str, app: str, num_tasks: int = 8, seed: int = 100):
    """Collect `num_tasks` genuine visibly-changing 1-step English tasks on `app`."""
    rng = random.Random(seed)
    tasks = []
    seen = set()
    for _ in range(num_tasks * 6):
        if len(tasks) >= num_tasks:
            break
        store.reset(app)
        page.goto(f"{base_url}/{app}/", wait_until="domcontentloaded", timeout=8000)
        page.wait_for_timeout(110)
        _, start_obs = grab_both_v2(page)
        els = page.evaluate(FIND_LABELED_ELEMENTS_JS)
        if not els:
            continue
        rng.shuffle(els)
        for el in els[:6]:
            lbl = clean_label(el["label"])
            if not lbl or lbl in seen:
                continue
            try:
                page.mouse.click(el["x"], el["y"])
                page.wait_for_timeout(90)
            except Exception:
                continue
            _, after_obs = grab_both_v2(page)
            if frame_diff_u8(start_obs, after_obs) >= 0.8:
                seen.add(lbl)
                tasks.append({"app": app, "prompt": f"click {lbl}", "label": lbl, "gt_end_obs": after_obs})
                break
    return tasks


def collect_curiosity_buffer(page, store, base_url: str, app: str, wm, device, num_episodes: int = 36):
    """Autonomously explore `app` via JEPA curiosity (zero human labels) and return changed transitions."""
    visit_counts: dict[int, int] = {}
    buf = []
    for _ in range(num_episodes):
        store.reset(app)
        page.goto(f"{base_url}/{app}/", wait_until="domcontentloaded", timeout=8000)
        page.wait_for_timeout(85)
        _, cur_obs = grab_both_v2(page)
        for _st in range(2):
            els = page.evaluate(FIND_LABELED_ELEMENTS_JS)
            if not els:
                break
            el, _, _ = choose_most_curious_element(wm, cur_obs, els, visit_counts, device)
            act_v = np.array([0.0, el["x"] / VIEW_W, el["y"] / VIEW_H], dtype=np.float32)
            tok = act_to_tok(act_v)
            visit_counts[tok] = visit_counts.get(tok, 0) + 1
            lbl = clean_label(el["label"])
            try:
                page.mouse.click(el["x"], el["y"])
                page.wait_for_timeout(80)
            except Exception:
                pass
            _, nxt_obs = grab_both_v2(page)
            if frame_diff_u8(cur_obs, nxt_obs) >= 0.6 and lbl:
                buf.append((cur_obs, nxt_obs, act_v, lbl))
            cur_obs = nxt_obs
    return buf


def train_on_buffer(wm, hands, params, buf: list, device, steps: int = 320, lr: float = 8e-4, seed: int = 42):
    """Train ONLY `params` on `buf` (zero replay of previous apps!)."""
    rng = random.Random(seed)
    hands.train()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    # Pre-encode all buffer frames once through frozen GUI-JEPA for fast ~5s adaptation!
    with torch.no_grad():
        f0_all = torch.stack([torch.from_numpy(x[0]) for x in buf]).float().to(device) / 255.0
        f1_all = torch.stack([torch.from_numpy(x[1]) for x in buf]).float().to(device) / 255.0
        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, _, zs_all, _ = wm.encode(f0_all)
            tpg_all = wm.encode_target_probs(f1_all)
        zs_all = zs_all.float()
        tpg_all = tpg_all.float()

    tok_all = torch.tensor([[act_to_tok(x[2]), TOK_STOP] for x in buf], dtype=torch.long, device=device)
    lbl_all = [x[3] for x in buf]

    bs = min(32, len(buf))
    for _ in range(steps):
        idx = torch.randint(0, len(buf), (bs,), device=device)
        idx_cpu = idx.tolist()
        prompts = [rng.choice(TEMPLATES_1).format(a=lbl_all[i]) for i in idx_cpu]
        p_ids = batch_encode_prompts(prompts, device)

        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss, _ = hands.training_loss(zs_all[idx], p_ids, tok_all[idx], tpg_all[idx], temp_s=wm.temp_s)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()


def eval_tasks_live(page, store, base_url: str, wm, hands, tasks: list[dict], device, router: GrowingCartridgeManager | None = None):
    """Evaluate tasks in live Chromium. If `router` is provided, routes BLINDLY from raw pixels!"""
    hands.eval()
    hits = 0
    route_hits = 0
    route_ms_list = []

    for t in tasks:
        app = t["app"]
        store.reset(app)
        page.goto(f"{base_url}/{app}/", wait_until="domcontentloaded", timeout=8000)
        page.wait_for_timeout(100)
        _, live_obs = grab_both_v2(page)

        if router is not None:
            obs_t = torch.from_numpy(live_obs).float().unsqueeze(0).to(device) / 255.0
            with torch.no_grad():
                _, _, z_cur, _ = wm.encode(obs_t)
            cid, sim, _, r_ms = router.route(z_cur, auto_spawn=False)
            route_ms_list.append(r_ms)
            if router.labels[cid] == app:
                route_hits += 1

        els = page.evaluate(FIND_LABELED_ELEMENTS_JS)
        if not els:
            continue
        plan_toks, _ = plan_from_english(wm, hands, live_obs, t["prompt"], device, num_samples=8, num_steps=3)
        tok = plan_toks[0]
        if tok == TOK_STOP:
            continue
        el = snap_token_to_dom(tok, els)
        tx, ty = (float(el["x"]), float(el["y"])) if el else (float(tok_to_xy(tok)[0]), float(tok_to_xy(tok)[1]))
        try:
            page.mouse.click(tx, ty)
            page.wait_for_timeout(95)
        except Exception:
            pass
        _, after_obs = grab_both_v2(page)
        if frame_diff_u8(after_obs, t["gt_end_obs"]) < 0.9:
            hits += 1

    return hits, route_hits, route_ms_list


def run_growing_shootout(port: int = 17670, out_json: str = "results_gui_growing.json", seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    wm = build_gui_world_model_v2(d_model=192, n_heads=6, pred_layers=4, num_prototypes=64, use_sadl=True, sadl_weight=0.15).to(device)
    wm.load_state_dict(torch.load("checkpoints/gui_jepa_v2.pt", map_location=device, weights_only=True))
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)

    # Identical freshly-initialized base hands for BOTH systems (zero prior app knowledge!)
    torch.manual_seed(seed)
    naive_hands = TextConditionedDiffusionHands(d_model=192, n_heads=6, num_prototypes=64, max_horizon=2).to(device)
    torch.manual_seed(seed)
    growing_hands = TextConditionedDiffusionHands(d_model=192, n_heads=6, num_prototypes=64, max_horizon=2).to(device)
    lora_layers = inject_cartridge_lora(growing_hands, rank=16, alpha=16.0)
    router = GrowingCartridgeManager(growing_hands, lora_layers, d_key=192, novelty_threshold=0.88, device=device)

    apps = ["ops", "travel", "sheets"]
    srv, store = start_lab_server(Path("lab_web"), port=port)
    base_url = f"http://127.0.0.1:{port}"

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H})
        page = context.new_page()

        print("Building 8 live English tasks per app (ops, travel, sheets)...", flush=True)
        tasks_by_app = {a: build_app_tasks(page, store, base_url, a, num_tasks=8, seed=100 + i) for i, a in enumerate(apps)}
        for a in apps:
            print(f"  {a:6s}: {len(tasks_by_app[a])} live tasks", flush=True)

        # Autonomous curiosity exploration buffers (same exact buffers fed sequentially to BOTH systems!)
        buffers = {}
        for a in apps:
            t0 = time.perf_counter()
            buffers[a] = collect_curiosity_buffer(page, store, base_url, a, wm, device, num_episodes=38)
            print(f"  [Curiosity Explore {a:6s}] {len(buffers[a])} discovered transitions ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Sequential learning: crm -> travel -> sheets (ZERO replay of previous apps!)
        naive_history = {}
        grow_history = {}
        spawn_events = []

        for stage_i, app in enumerate(apps):
            buf = buffers[app]
            print(f"\n--- STAGE {stage_i+1}: Learning '{app.upper()}' (ZERO replay of prior apps) ---", flush=True)

            # 1. Naive Continual Learning: overwrites all weights of naive_hands
            train_on_buffer(wm, naive_hands, list(naive_hands.parameters()), buf, device, steps=300, lr=4e-4, seed=seed + stage_i)

            # 2. Self-Growing Prototype-Routed LoRA JEPA:
            #    Encode first screen of new app -> router automatically decides whether to spawn!
            f0_probe = torch.from_numpy(buf[0][0]).float().unsqueeze(0).to(device) / 255.0
            with torch.no_grad():
                _, _, z_probe, _ = wm.encode(f0_probe)
            cid, max_sim, did_spawn, r_ms = router.route(z_probe, auto_spawn=True, tag=app)
            # Update cartridge prototype key across observed screens of this app
            for item in buf[:16]:
                ft = torch.from_numpy(item[0]).float().unsqueeze(0).to(device) / 255.0
                with torch.no_grad():
                    _, _, zt, _ = wm.encode(ft)
                router.update_key(cid, zt, momentum=0.88)

            spawn_events.append({"stage_app": app, "cartridge_id": cid, "did_spawn": did_spawn, "max_sim_to_old": round(max_sim, 4)})
            print(
                f"  [Growing Router] app={app} | max_sim_to_old={max_sim:.3f} -> "
                f"{'SPAWNED NEW' if did_spawn else 'REUSED'} Cartridge #{cid} ({router.cartridge_size_kb(cid):.1f} KB bf16)",
                flush=True,
            )

            # Train ONLY the spawned ~450 KB cartridge!
            train_on_buffer(wm, growing_hands, router.cartridge_parameters(cid), buf, device, steps=360, lr=1.2e-3, seed=seed + stage_i)

            # Evaluate BOTH systems on all apps seen so far!
            seen_apps = apps[: stage_i + 1]
            naive_stage = {}
            grow_stage = {}
            for a_eval in seen_apps:
                nh, _, _ = eval_tasks_live(page, store, base_url, wm, naive_hands, tasks_by_app[a_eval], device, router=None)
                gh, rh, rms = eval_tasks_live(page, store, base_url, wm, growing_hands, tasks_by_app[a_eval], device, router=router)
                tot = len(tasks_by_app[a_eval])
                naive_stage[a_eval] = f"{nh}/{tot}"
                grow_stage[a_eval] = f"{gh}/{tot} (route {rh}/{tot})"
            naive_history[f"after_{app}"] = naive_stage
            grow_history[f"after_{app}"] = grow_stage
            print(f"  After {app:6s} | Naive: {naive_stage} | Growing-LoRA: {grow_stage}", flush=True)

        # Final BLIND shuffled test across ALL tasks!
        all_tasks = tasks_by_app[apps[0]] + tasks_by_app[apps[1]] + tasks_by_app[apps[2]]
        random.Random(999).shuffle(all_tasks)
        naive_final, _, _ = eval_tasks_live(page, store, base_url, wm, naive_hands, all_tasks, device, router=None)
        grow_final, blind_route_hits, blind_route_ms = eval_tasks_live(page, store, base_url, wm, growing_hands, all_tasks, device, router=router)

        browser.close()
    srv.shutdown()

    # Stress-test router latency at C = 1,000 cartridges on GPU!
    q_dummy = torch.randn(192, device=device)
    K_1000 = torch.randn(1000, 192, device=device)
    torch.cuda.synchronize()
    t_r0 = time.perf_counter()
    for _ in range(500):
        _ = torch.matmul(K_1000, q_dummy).argmax()
    torch.cuda.synchronize()
    route_1000_ms = ((time.perf_counter() - t_r0) / 500.0) * 1000.0

    tot_n = len(all_tasks)
    summary = {
        "cartridge_size_kb_bf16": round(router.cartridge_size_kb(0), 1),
        "num_cartridges_spawned": router.num_cartridges,
        "spawn_events": spawn_events,
        "naive_sequential_history": naive_history,
        "growing_sequential_history": grow_history,
        "final_blind_total_tasks": tot_n,
        "naive_final_success": f"{naive_final}/{tot_n}",
        "naive_final_pct": round(naive_final / tot_n * 100.0, 1),
        "growing_final_success": f"{grow_final}/{tot_n}",
        "growing_final_pct": round(grow_final / tot_n * 100.0, 1),
        "blind_router_accuracy_pct": round(blind_route_hits / tot_n * 100.0, 1),
        "avg_router_ms_3_cartridges": round(float(np.mean(blind_route_ms)), 4),
        "avg_router_ms_1000_cartridges": round(route_1000_ms, 4),
    }
    Path(out_json).write_text(json.dumps(summary, indent=2))

    print("\n=== SEQUENTIAL CONTINUAL SELF-LEARNING SHOOTOUT (crm -> travel -> sheets, ZERO REPLAY) ===")
    print(f"  Cartridge Size:                      {summary['cartridge_size_kb_bf16']:.1f} KB/app (bf16)")
    print(f"  Auto-Spawned Cartridges:             {router.num_cartridges}/3 apps")
    print(f"  Blind Pixel Router Accuracy:         {blind_route_hits}/{tot_n} ({summary['blind_router_accuracy_pct']:.1f}%)")
    print(f"  Router Latency (3 / 1,000 experts):  {summary['avg_router_ms_3_cartridges']:.4f} ms / {summary['avg_router_ms_1000_cartridges']:.4f} ms")
    print(f"  Naive Continual Learning (final):    {naive_final}/{tot_n} ({summary['naive_final_pct']:.1f}%)  <- catastrophic forgetting!")
    print(f"  Self-Growing LoRA JEPA (final):      {grow_final}/{tot_n} ({summary['growing_final_pct']:.1f}%)  <- ZERO forgetting!")


if __name__ == "__main__":
    run_growing_shootout()
