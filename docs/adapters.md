# Building Modality Adapters on `jepa_core`

`PrototypeJEPAWorldModel` is modality-agnostic. To plug a new domain into `jepa_core`, you only write two small modules:

1. **`state_encoder(x) -> (H, Z, proto_logits)`**
   - `H`: `(B, N, D)` upstream encoder representation *before* the BatchNorm/MLP projector (monitored by `SADL`).
   - `Z`: `(B, N, D)` downstream projector representation.
   - `proto_logits`: `(B, N, K)` unnormalized prototype logits over $K$ annotation-free prototypes.
   - **Rule of thumb:** Keep `state_encoder` local-anchored (patch CNN, local spectrogram stem, or per-node encoder) so it cannot cheat by blurring local structure into transformation-invariant global histograms.

2. **`cond_encoder(c) -> cond_vec`**
   - Maps any conditioning input (text tokens, `[action_type, x, y]` clicks, continuous robot forces, camera pose, audio controls) to `(B, D)`.
   - For natural-language conditioning, apply **word-dropout (`p=0.25`)** during training to force compositional per-word grounding instead of template memorization.

## Included adapter: Browser / Computer Use (`adapters/gui_world.py`)

- **Collector (`adapters/gui_collect.py`):** Serves `nodecode-desktop`'s offline CUA lab web apps (`crm`, `mail`, `shop`, `ops`, `travel`) locally and drives headless Chromium via Playwright at `1280x800`, saving `128x80x3` RGB screenshots + `[action_type, x_norm, y_norm]` actions into `data/gui_traces.npz`.
- **Encoder (`GUIScreenshotEncoder`):** Stride-8 local CNN stem (`128x80 -> 16x10 = 160` UI patches) + upstream `enc_mlp` ($H$) + `BatchNorm1d` projector ($Z$) + `64` prototypes.
- **Action Encoder (`GUIActionEncoder`):** Action-type embedding + 8-frequency Fourier features on `(x_norm, y_norm)`.
- **Training (`adapters/train_gui_jepa.py`):** Trains 3.74M-param `GUI-JEPA-P + SADL` from scratch in ~94s on an RTX 5060 Ti with cross-noise student augmentation.
- **Live Closed-Loop Evaluation (`adapters/gui_live_eval.py`):** Queries all visible DOM buttons on a live Chromium page, simulates every button click in parallel in `< 2 ms` purely in latent space, and clicks the lowest-energy candidate.

## Planned adapter patterns

- **Audio / Music (`adapters/audio_world.py`):** Swap `GUIScreenshotEncoder` for a 2D mel-spectrogram patch stem (or codec latent stem) and `GUIActionEncoder` for tempo/chord/energy/text conditioning.
- **3D Physics / Deformable Control (`adapters/physics_world.py`):** Pair a multi-view RGB or point/mesh encoder with continuous action conditioning, using `NeDOLatentOptimizer` for unsupervised iterative energy minimization over continuous action trajectories.
