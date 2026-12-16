# jepa-p-sadl

**Independent Prototype JEPA-P + SADL World Model & Millisecond System-2 Planning Lab.**

> **Transparency note:** This is an independent, from-scratch PyTorch research repo combining **Prototype JEPA-P** (our own architecture), **SADL** (Supply And Demand Loss, `arXiv:2611.21596`), and millisecond **System-2 Planners** (`LatentBeamPlanner`, `NeDOLatentOptimizer` / Latent GD, and `DiscreteDiffusionPlanner`). It is **not** official code from the `360°-JEPA` or `SADL` authors, and it does not use spherical 360-degree camera data.

All experiments below were trained from scratch on a single consumer **NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)** with zero pretrained weights and zero pixel/vertex reconstruction losses.

---

## Highlights & Recorded Demos

### POC 1: Live Chromium Computer-Use Hands (English Prompt -> Parallel Diffusion + `GUI-JEPA`)
* **Video (Autonomous self-learning on brand-new unseen `sheets` app):** [`demos/gui_self_learning_jepa.mp4`](demos/gui_self_learning_jepa.mp4)
* **Video (English commands only, zero target screenshots):** [`demos/gui_text_diffusion_jepa.mp4`](demos/gui_text_diffusion_jepa.mp4)
* **Video (Goal-screenshot multi-step diffusion vs. greedy JEPA):** [`demos/gui_diffusion_jepa.mp4`](demos/gui_diffusion_jepa.mp4)
* **Callable HTTP tool server for LLMs:** [`adapters/gui_hands_server.py`](adapters/gui_hands_server.py) (`POST http://127.0.0.1:17700/plan`)

**Autonomous Curiosity-Driven Self-Learning on Brand-New Unseen App (`sheets`, [`adapters/gui_self_learn.py`](adapters/gui_self_learn.py)):**
Dropped into a spreadsheet app (`sheets`) it had **never seen during training**, our 11.3M JEPA + Diffusion model autonomously simulated buttons, clicked the most uncertain ones, measured its own JEPA Surprise Energy, and ran 624 live online `SADL` + EMA replay updates in **62.7 seconds** (zero human labels):

| Metric | Before Self-Learning | After 62.7s Autonomous Exploration |
|---|---:|---:|
| **JEPA Surprise Energy** (prediction error) | `4.504` | **`1.574`** |
| **Unseen `sheets` English Tasks (10 tasks)** | `1 / 10 (10%)` | **`6 / 10 (60%)`** (`5/6 = 83%` on 1-step + 2-step pass) |
| **Old `travel` Retention (no forgetting)** | `5 / 5 (100%)` | **`4 / 5 (80%)`** |

**Self-Growing Prototype-Routed LoRA Cartridges (`ops` -> `travel` -> `sheets`, ZERO replay of old apps, [`jepa_core/growing.py`](jepa_core/growing.py), [`adapters/gui_growing_eval.py`](adapters/gui_growing_eval.py)):**
Automatically spawns an **`811 KB` (bf16)** rank-16 LoRA cartridge whenever a new app's JEPA prototype similarity falls below threshold, then routes blindly from raw pixels in **`0.037 ms` even at 1,000 experts**:

| System (Sequential `ops` -> `travel` -> `sheets`, ZERO replay) | Final `ops` | Final `travel` | Final `sheets` | Final Total (Blind Shuffled) | Blind Router Acc |
|---|---:|---:|---:|---:|---:|
| Naive Continual Learning (overwrite 5.75M weights) | `0 / 8` | `0 / 8` | `6 / 8` | **6 / 24 (25.0%)** | N/A |
| **Self-Growing LoRA JEPA (`811 KB`/app)** | **`4 / 8`** | **`7 / 8`** | **`5 / 8`** | **16 / 24 (66.7%)** | **24 / 24 (100.0%)** |

A **5.56M** `256x160` `GUI-JEPA-P + SADL` world model paired with a **5.75M** English-conditioned `DiscreteDiffusionPlanner`, trained from scratch in under 3 minutes on 400 random browser traces (zero OCR, zero pretrained weights), executes real 2-step UI tasks in live headless Chromium across 5 offline web apps (`crm`, `mail`, `shop`, `ops`, `travel`):

| Agent (15 live 2-step English tasks, ZERO target screenshots) | Live Success | Avg Plan Latency |
|---|---:|---:|
| Random-Click Baseline | **0 / 15 (0.0%)** | 0 ms |
| **English Parallel Diffusion (5.75M) + `256x160` `GUI-JEPA` (5.56M)** | **9 / 15 (60.0%)** | **86.7 ms** |

On held-out test episodes, step-0 English click localization hit **80.1% exact cell match** (**84.8%** within 1 grid cell out of 160 cells; random is 0.6%).

*Goal-screenshot 2-step live Chromium comparison (12 tasks, `128x80`):*
* Random-Click Baseline: **0 / 12 (0.0%)**
* Greedy 1-Step `GUI-JEPA` (3.74M): **5 / 12 (41.7%)** (`27.95 ms/step`)
* Parallel Diffusion (`T=3`, `K=16`) + `GUI-JEPA`: **6 / 12 (50.0%)** (`51.26 ms/step`)

*1-step live Chromium comparison (15 tasks, avg 38.9 clickable buttons/page):*
* Random-Click Baseline: **3 / 15 (20.0%)**
* `GUI-JEPA-P + SADL`: **14 / 15 (93.3%)**

---

### POC 2: 3D Deformable Cloth Control at 1,100+ Hz (`0.88 ms`)
* **Code:** [`adapters/physics_world.py`](adapters/physics_world.py), [`adapters/train_physics_jepa.py`](adapters/train_physics_jepa.py)
* **Task:** Pull a `75 cm x 75 cm` (`4x4` grid, 16-vertex) elastic spring-mass 3D cloth with 6-DoF continuous corner forces over a 4-step horizon to match a target 3D shape, using **zero simulator calls** during planning and **zero vertex reconstruction loss** during training.

| Planner (128 held-out 3D goals in real physics sim) | Mean Vertex Error | Within 10 cm | Within 15 cm | Plan Latency |
|---|---:|---:|---:|---:|
| Random Forces | `15.31 cm` | `7.0%` | `45.3%` | 0 ms |
| Classic JEPA `CEM-64` (320 imagined rollouts) | `8.33 cm` | `79.7%` | `99.2%` | `18.16 ms` |
| `NeDOLatentOptimizer` (5 steps, 57K params, unsupervised) | `8.32 cm` | `78.1%` | `99.2%` | `0.96 ms` |
| **Differentiable Latent GD (5 steps of $\nabla_U E$)** | **`7.55 cm`** | **`87.5%`** | **`100.0%`** | **`0.88 ms` (20.6x faster)** |

*Honest note:* On this short 4-step cloth horizon, `PrototypeManifoldSnap` kept the JEPA energy landscape smooth enough that 5 steps of plain differentiable Latent GD beat both `CEM-64` and `NeDOLatentOptimizer`.

**Joint INTACT 4-Slot Isomorphic Actor (`arXiv:2607.26056`, [`jepa_core/intact.py`](jepa_core/intact.py), [`adapters/bench_intact_cloth.py`](adapters/bench_intact_cloth.py)):**
Training `PrototypeJEPAWorldModel + SADL` jointly with INTACT's 4-slot `[z_t, m_t, z_t * m_t, A(a_{t-1})]` actor sharpened the world model itself (lifting even actor-disabled `CEM-64` from `8.33 cm` to `7.06 cm` / `90.6% <10cm`) and enabled zero-search `INTACT Direct` (`9.01 ms`, `97.7% <15cm`) plus `INTACT + Guarded GD (3 steps)` (`7.12 cm`, `89.1% <10cm`, `100.0% <15cm`).

---

### POC 3: 3D Articulated Arm + 5-Finger Hand Obstacle Pickup (`JEPA-P + SADL` + From-Scratch `NeDO`)
* **Side-by-Side 3D Video (Plain GD vs. `JEPA + NeDO`):** [`demos/hand_pickup_jepa_nedo.mp4`](demos/hand_pickup_jepa_nedo.mp4)
* **Code:** [`adapters/hand_pickup_world.py`](adapters/hand_pickup_world.py), [`adapters/train_hand_pickup.py`](adapters/train_hand_pickup.py)
* **Task:** Plan a 16-frame 12-DoF articulated arm + 5-finger hand trajectory over a solid table and 3D obstacle barrier to grasp a target object (Tall Mug, Small Ball, or Flat Box) with hard anatomical joint limits, zero table/obstacle clipping, and exact fingertip-to-surface SDF contact. Trained **100% from scratch and 100% unsupervised** (`318.8 KB` bf16 NeDO GRU solver, commercially clean MIT code).

| Solver (128 held-out 3D obstacle-pickup scenes, 8 steps) | Mean Energy | Fingertip SDF Error | Max Clipping | Clean Zero-Clip Grasp (`<1.5cm` & `<0.5cm` clip) |
|---|---:|---:|---:|---:|
| Plain Gradient Descent (8 steps) | `0.170` | `3.34 cm` | `1.28 cm` | `15.6%` |
| **From-Scratch `JEPA + NeDO` (8 steps, `318.8 KB`)** | **`0.010`** | **`0.32 cm` (3.2 mm)** | **`0.04 cm` (0.4 mm)** | **`97.7%` (+82.1 pts)** |

On stiff rigid-body + SDF collision constraints over a 16-frame horizon (unlike the soft 4-step cloth), from-scratch `NeDO` decisively outperforms plain Gradient Descent.

---

### POC 4: Godot 4.7 Vulkan Forward+ CC0 Mannequin Pickup (`INTACT Direct` + From-Scratch `NeDO`)
* **Video (CC0 Wooden Mannequin, 1280x720 @ 30fps):** [`demos/godot_mannequin_jepa_nedo.mp4`](demos/godot_mannequin_jepa_nedo.mp4)
* **Code:** [`adapters/solve_mannequin_pickup.py`](adapters/solve_mannequin_pickup.py), [`godot_mannequin_demo/`](godot_mannequin_demo/)
* **Task:** Unlocked upper-body (`Spine02/01/Spine`, `RightShoulder`, `RightArm`, `RightForeArm`, `RightHand`) + articulated 5-finger opposing grasp over a table and red obstacle barrier on real `32x32x32` differentiable 3D prop SDF grids (Coffee Mug with C-handle, Rounded Block, Copper Orb), with full 24-frame Reach -> Opposing Grasp -> Lift solved jointly by `INTACT Direct` + from-scratch `NeDO` (`427.6 KB`, 100% unsupervised).

| Method (48 held-out unseen 3D scenes) | Tip SDF (cm) | Obstacle/Table Clip (cm) | Opposing Dot | Palm Align | Clean Grasp + Lift | Latency |
|---|---:|---:|---:|---:|---:|---:|
| Plain GD (8 steps) | `24.08` | `1.94` | `+0.94` | `0.65` | `0.0%` | `3.09 ms/traj` |
| `INTACT Direct` (0 search steps) | `1.23` | `0.01` | `-0.18` | `0.91` | `43.8%` | `0.01 ms/traj` |
| **`INTACT + NeDO` (8 steps, `427.6 KB`)** | **`0.51`** | **`0.00`** | **`-0.56`** | **`0.92`** | **`100.0%`** | **`3.03 ms/traj`** |

*(WIP: 53-bone stock CC0 MPFB2 + 84-point Hand-Web Contact Net prototype in [`adapters/solve_mpfb2_handweb.py`](adapters/solve_mpfb2_handweb.py) reaches `98.6%` (`71/72`, `0.86 cm` pad SDF, `0.00 cm` clip) across 6 objects, but still needs real retargeted `RoboMoCap` trajectories and full-phalanx volume collision to eliminate thumb-rim clipping.)*

---

### POC 5: `DeepEncoder V2` (Visual Causal Flow) + JEPA (`jepa_core/visual_causal_flow.py`)
* **Code:** [`jepa_core/visual_causal_flow.py`](jepa_core/visual_causal_flow.py), [`adapters/bench_vcf_jepa.py`](adapters/bench_vcf_jepa.py)
* **Task:** Read 4 numbered UI/document cards (`#1..#4`) placed in randomized 2D quadrants (`128x128` RGB) in exact semantic order while compressing `256` visual patches into **`16` causally ordered flow queries (`16x` token compression)** with EMA JEPA + `SIGReg`:

| Model (`2.19M` params) | Output Tokens | Per-Card Optical Read | Full 4-Card Semantic Order | Masked JEPA Retrieval (35% mask) | Latency |
|---|---:|---:|---:|---:|---:|
| Standard Raster-Scan ViT | `256` spatial patches | `100.0%` | `100.0%` | N/A | `0.48 ms/img` |
| **`DeepEncoder V2` + JEPA** | **`16` causal queries** | **`99.8%`** | **`99.0%`** | **`100.0%` Top-1** | **`0.45 ms/img`** |

---

## Core Engine Benchmarks

### 1. 2D Compositional Visual-Rule Reasoning (`small` ~3M params)
Trained on trajectories of length 1 to 3 with 30% of adjacent rule pairs held out completely during training (`OOD-Comp`):

| Model | Params | ID | OOD-Comp | Len 4 | Len 6 | Len 8 | OOD-Both6 | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `AR-Direct` | 3.11M | 21.3% | 2.3% | 0.4% | 0.0% | 0.0% | 0.0% | 3.83 ms |
| `AR-CoT` | 3.11M | 81.1% | 59.6% | 12.5% | 0.0% | 0.0% | 0.0% | 138.17 ms |
| **`Reasoning-JEPA-P`** | **3.43M** | **98.0%** | **97.7%** | **96.7%** | **94.3%** | **88.5%** | **92.8%** | **0.23 ms (600x faster)** |

### 2. Goal-Directed Multi-Step Planning (Zero Simulator Calls)
| Model | Params | ID | OOD-Comp | Len 4 | Len 5 | OOD-Both4 | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AR-Planner` | 3.11M | 51.0% | 26.2% | 17.8% | 11.7% | 14.3% | 0.34 ms |
| `JEPA-P Greedy` | 4.44M | 43.4% | 43.4% | 25.4% | 18.0% | 21.5% | 0.38 ms |
| **`JEPA-P Beam-4`** | **4.44M** | **92.2%** | **84.8%** | **60.4%** | **52.3%** | **58.6%** | **3.80 ms** |

### 3. Multimodal Noisy `64x64x3` RGB + Natural Language
7-for-7 sweep by `MM-JEPA v2` (4.48M, SADL + word-dropout `p=0.25` + cross-noise, zero pixel/label grads) over supervised `MM-VLM-CoT` (4.57M):

| Model | ID | OOD-Comp | OOD-Lang | OOD-Noise2x | Len 4 | Len 6 | Len 8 | Len 8 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MM-VLM-CoT` (4.57M) | 72.3% | 64.5% | 46.5% | 54.3% | 26.2% | 0.0% | 0.0% | 222.18 ms |
| **`MM-JEPA v2` (4.48M)** | **95.3%** | **89.1%** | **69.9%** | **76.2%** | **89.8%** | **82.0%** | **73.4%** | **0.35 ms (635x faster)** |

*(Ablation: adding `SADL` alone lifted `OOD-Noise2x` by **+13.3 pts**, from `35.9%` to `49.2%`, before cross-noise augmentation pushed it to `76.2%`.)*

---

## Architecture (`jepa_core/`)

* [`jepa_core/sadl.py`](jepa_core/sadl.py): Strict-FP32 **Supply And Demand Loss (SADL)** with scalar uncentered trace excitation (`e_x = (X * X).mean() + eps`) + Cholesky-whitened log-det transmission. Catches both rank collapse and mean-shift collapse.
* [`jepa_core/blocks.py`](jepa_core/blocks.py): `BiDirBlock`, 10-way `AsymAdaLNBlock` (separate Q/K/V operator modulation with Q/K-only positional injection to prevent rollout pollution), and differentiable `PrototypeManifoldSnap` (Modern Hopfield attractor).
* [`jepa_core/world_model.py`](jepa_core/world_model.py): Modality-agnostic `PrototypeJEPAWorldModel` accepting pluggable `state_encoder` and `cond_encoder`.
* [`jepa_core/planners.py`](jepa_core/planners.py): `LatentBeamPlanner`, `NeDOLatentOptimizer`, and `DiscreteDiffusionPlanner`.
* [`jepa_core/intact.py`](jepa_core/intact.py): 4-slot isomorphic `IntentActionActor` (`arXiv:2607.26056`) and strict-FP32 `SIGReg` anti-collapse regularizer.
* [`jepa_core/growing.py`](jepa_core/growing.py): Self-growing prototype-routed `811 KB` LoRA cartridges for continual learning without replay.
* [`jepa_core/step_jepa.py`](jepa_core/step_jepa.py): RoPE-enabled `StepJEPA` adaptive latent reasoning adapter (`M=2` looped draft refinement, sinusoidal step conditioning, dynamic halting, on-demand step decoding).
* [`jepa_core/visual_causal_flow.py`](jepa_core/visual_causal_flow.py): `DeepEncoder V2` (Visual Causal Flow) hybrid-attention encoder + EMA JEPA + `SIGReg`.
* [`jepa_core/platonic_intact.py`](jepa_core/platonic_intact.py): Tangent-space language-to-delta alignment (`OrthogonalTextDecomposer`, `TangentBundleMorphism`, `tangent_hybrid_loss`).
* [`jepa_core/exp_jepa.py`](jepa_core/exp_jepa.py): `ExpJEPA` online self-learning primitives (`ErrorValueCritic`, `combine_goal_and_curiosity`).

See [`docs/architecture.md`](docs/architecture.md), [`docs/adapters.md`](docs/adapters.md), and [`docs/RESEARCH_DIRECTIONS.md`](docs/RESEARCH_DIRECTIONS.md) for full engineering details, failure-mode postmortems, and next research directions.

---

## Quick Start

```bash
# 1. Verify jepa_core on CPU (SADL mean-shift test, PrototypeJEPAWorldModel, NeDOLatentOptimizer)
python tests/test_jepa_core.py

# 2. Run 3D deformable cloth physics POC (trains in ~4 min on GPU)
python adapters/train_physics_jepa.py

# 3. Run 2D compositional reasoning & planning benchmarks
python jepa_p.py
python plan_experiment.py
python run_mm_jepa_v2.py

# 4. Run live Chromium GUI POC (uses bundled offline web apps in ./lab_web out of the box!)
python adapters/gui_collect_v2.py --episodes 500 --steps 2
python adapters/train_gui_hands.py
python adapters/gui_hands_demo.py --tasks 15
```

---

## Honest Limitations

* **Not a replacement for LLMs on open-ended reasoning:** A ~5.7M `GUI-JEPA` model has zero OCR and zero world knowledge outside its training apps. It misses rare unseen table rows and cannot reason over brand-new websites. Its real role is a **System 0 / millisecond reflex layer** called by a larger LLM.
* **Discrete prototypes trade continuous precision for rollout stability:** Prototype snapping eliminates multi-step latent drift in world models and planners, but it is **not** a drop-in upgrade for supervised continuous regression tasks where a frozen teacher already provides exact target hidden states.

---

## Papers, Sources & Attribution

This codebase builds on ideas from the following papers and open research:

1. **360°-JEPA: Latent Prediction Is All You Need** — Yao Zhang, Shijie Lian, Bin Yu, Haishan Liu, Changti Wu, Hang Phung, Zheng Hu, Kai Hu, Yichao Du, Zhirui Zhang, Zhaoyang Zeng, Yu Wu, Kai Chen (Wuhan University / Zhongguancun Academy / DeepCybo). *Inspired the core latent-prediction-without-pixel-decoders thesis.*
2. **SADL: Supply And Demand Loss** — Junhan Sun et al. (`arXiv:2611.21596`, [zju3dv.github.io/SADL](https://zju3dv.github.io/SADL/)). *Basis for our FP32 uncentered trace excitation + whitened log-det transmission anti-collapse regularizer in `jepa_core/sadl.py`.*
3. **I-JEPA / V-JEPA** — Mahmoud Assran, Adrien Bardes, Quentin Garrido, Yann LeCun et al. (Meta FAIR, CVPR 2023 / 2024). *Foundational Joint-Embedding Predictive Architecture and EMA target-encoder framework.*
4. **DINO: Emerging Properties in Self-Supervised Vision Transformers** — Mathilde Caron et al. (ICCV 2021). *Basis for EMA centering and temperature-sharpened prototype cross-entropy.*
5. **Hopfield Networks is All You Need** — Hubert Ramsauer et al. (ICLR 2021). *Inspiration for `PrototypeManifoldSnap` continuous attractor snapping.*
6. **NeDO: Neural Deformable Optimizer** — Zhou et al. / NVIDIA. *Inspiration for `NeDOLatentOptimizer` (GRU-preconditioned iterative gradient-energy minimization in latent space).*
7. **MDLM: Simple and Effective Masked Diffusion Language Models** — Subham Sekhar Sahoo et al. (NeurIPS 2024). *Basis for parallel masked discrete diffusion unmasking in `DiscreteDiffusionPlanner`.*
8. **INTACT-JEPA** — Junhan Sun et al. (`arXiv:2607.26056`). *Basis for the 4-slot isomorphic `IntentActionActor` and `SIGReg` in `jepa_core/intact.py`.*
9. **StepJEPA** — Ahmed Elshabrawy, Masao Utiyama, Alham Fikri Aji (`arXiv:2611.40377`). *Basis for `jepa_core/step_jepa.py`.*
10. **DeepSeek-OCR 2: Visual Causal Flow** — DeepSeek-AI ([github.com/deepseek-ai/DeepSeek-OCR-2](https://github.com/deepseek-ai/DeepSeek-OCR-2)). *Basis for `jepa_core/visual_causal_flow.py`.*
11. **open_solved_jepa (`Platonic INTACT`)** — Community reproduction ([github.com/vanwayplus/open_solved_jepa](https://github.com/vanwayplus/open_solved_jepa)). *Basis for tangent-space language-to-delta alignment in `jepa_core/platonic_intact.py`.*
12. **ExpJEPA: Online World Model Training From Experience** — Zheyuan Zhang ([zheyuanzhang.me/blog/expjepa](https://zheyuanzhang.me/blog/expjepa/)). *Basis for the off-policy `ErrorValueCritic` in `jepa_core/exp_jepa.py`.*
13. **RoboMoCap** — Deshmukh et al. (`arXiv:2611.10994`, `CC BY 4.0`, [BitRobot/robomocap](https://huggingface.co/datasets/BitRobot/robomocap)). *Source of 120 Hz human manipulation priors (kept local/gitignored).*

## License

MIT
