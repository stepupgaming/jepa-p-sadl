# Research & Engineering Directions (`jepa-p-sadl`)

Consolidated roadmap of high-leverage directions based on our experiments, `BitRobot/RoboMoCap` (`CC BY 4.0`), `StepJEPA` (`arXiv:2611.40377`), and the text/multimodal JEPA literature.

---

## 1. Adaptive Latent Reasoning for LLMs (`StepJEPA` in `jepa_core/`)
- **Source:** `StepJEPA` (`arXiv:2611.40377`), `JEPA-Reasoner` (`arXiv:2512.19171`), `VL-JEPA` (`arXiv:2512.10942`).
- **Core Idea:** Wrap any off-the-shelf causal transformer with `< 1%` extra parameters (`W_in`, `W_out`, step-pooling queries, `M=2` looped draft refinement slots, dynamic halting head `p_done`, and `SIGReg`) so the model predicts one compact latent thought `z_t` per logical step, halts dynamically when ready, and decodes thoughts to text only on demand.
- **Why It Matters:**
  - Eliminates verbose CoT token generation (`2.4x–3.2x` fewer forward passes).
  - Enables out-of-distribution depth generalization (124M `StepJEPA` beats 1B Explicit CoT on 8-step reasoning; 1B reaches `+25 pts` over CoT).
  - Avoids the pitfalls identified in *The JEPA Paradox in Language* (`2607.23531`) and *Representation Without Reward* (`2605.15394`) because the answer readout head directly consumes the predicted latent chain.
- **Concrete First Experiment (RTX 5060 Ti):** Build `jepa_core/step_jepa.py`, train a `19M–124M` transformer on 3–4 step deductive/arithmetic chains, and benchmark on unseen 8-step problems against matched Explicit CoT.

---

## 2. Masked Diffusion LLM + JEPA (`DLLM-JEPA`)
- **Source:** `DLLM-JEPA` (`arXiv:2606.00091`).
- **Core Idea:** Masked Diffusion LLMs (e.g., LLaDA, Dream) already use bidirectional attention. Two different masking rates on the same sequence automatically produce two semantic views for JEPA with **zero paired data** and **1 single gradient-carrying forward pass** (`-33%` FLOPs vs `LLM-JEPA`).
- **Why It Matters:** Simultaneously boosts downstream reasoning (`+11.4` to `+18.7` pts on GSM8K) while *reducing* catastrophic forgetting on general language benchmarks. Fits directly with fast parallel-decoding / low-latency agent ideas.

---

## 3. Cross-Modal "One-Rotation Bridge" (Platonic Representation Theorem)
- **Source:** *Proving and Improving the Platonic Representation Hypothesis with JEPAs* (`arXiv:2610.39302`, Balestriero & LeCun).
- **Core Idea:** Separately trained JEPAs on different modalities (text, vision, video, 3D motion) converge to the same representation up to a single orthogonal rotation when trained on "good views" (two views of the same underlying scene, `42x` more sample-efficient than next-token prediction).
- **Why It Matters:** Direct path to bridging LLMs <-> vision / video / 3D engines (e.g., `neural-skin` or English-to-3D-motion control) without massive joint multimodal pretraining.

---

## 4. Real-Mocap 3D Human Motion + Whole-Hand Volume `NeDO`
- **Data:** `BitRobot/RoboMoCap` (`CC BY 4.0`, 200+ hours, 120 Hz full-body + 15-joint hands + 3D objects) and `ContactPose` (`MIT`, 25 objects with dense thermal palm/finger contact maps).
- **What Must Be Fixed vs Our First Prototype:**
  1. **True retargeting (not summary curves):** Retarget real 120 Hz `RoboMoCap` full-body + 15-joint hand trajectories directly onto the target rig so `JEPA-P + INTACT Direct` learns genuine human movement, weight shift, and pre-shaping.
  2. **Whole-hand volume/capsule collision (not sparse palmar dots):** Replace 84 palmar dots with full-volume phalanx capsules (or skinned hand-mesh vertex SDF checks) inside `NeDO` so the thumb and backs/sides of fingers can never slice through mug rims or edges.

---

## 5. JEPA for Advanced Rigging & Secondary Motion
- **High-Leverage Rigging Uses of JEPA:**
  1. **Cross-Rig Retargeting:** Encode different skeletons (`SMPL-X`, `MPFB2`, `Mixamo`, custom rigs) into a shared JEPA motion latent space to transfer human dynamics cleanly across mismatched proportions and bone rolls.
  2. **Neural Pose-Space Deformation (PSD) & Secondary Motion:** Predict clavicle/scapula follow-through, forearm twist, soft tissue, and cloth secondary motion in `< 1 ms` from latent state transitions without heavy FEM/cloth sims.
- **Not a JEPA Job:** Static auto-rigging / skin-weight painting from a raw mesh (better served by geometry/graph models like UniRig / RigNet).

---

## 6. Action-Conditioned Latent World Models for Agents (GUI / Tool Use)
- **Source:** `Enterprise-JEPA`, `Agentic-JEPA`, and our existing `GUI-JEPA` + `TextConditionedDiffusionHands` (`adapters/gui_hands_server.py`).
- **Next Upgrade:** Add explicit operational heads (error risk, progress, side-effects, task completion) and pair with a tiny fast planner or `StepJEPA` controller so an LLM can delegate multi-step browser/tool execution at sub-10 ms planning latency.

---

## 7. Unified Next-Gen JEPA Stack (`DeepEncoder V2` + `ExpJEPA` + `Platonic INTACT`)
Three newly integrated primitives in `jepa_core/` form one end-to-end multimodal self-learning & control stack:
1. **`DeepSeek-OCR-2` (`jepa_core/visual_causal_flow.py` — `DeepEncoder V2` + JEPA):**
   - Replaces rigid raster-scan patch grids with bidirectional visual tokens + **Learnable Causal Flow Queries** (`16x` token compression, `99.8%` optical card read, `100.0%` masked JEPA retrieval at `0.45 ms/img` on RTX 5060 Ti).
   - Ideal high-res vision front-end for dense UI screens (1,500-DOM websites, spreadsheets) and optical document reading.
2. **`ExpJEPA` (`jepa_core/exp_jepa.py` — Online Experience Self-Learning):**
   - Upgrades 1-step surprise (`adapters/gui_self_learn.py`) to an off-policy **Error-Value Curiosity Critic** `Q_psi(c_t, a_t)` (`gamma = 0.9`, live world-model error recomputation) + optional LLM-agent-written goal curriculum (`C_mix = zscore(C_goal) - beta * zscore(Q_psi)`).
   - Learns world dynamics online with zero rewards and zero human demonstrations while generalizing better than narrow offline expert datasets.
3. **`Platonic INTACT` (`jepa_core/platonic_intact.py` — Tangent-Space Language-to-Delta Alignment):**
   - Inspired by `vanwayplus/open_solved_jepa` (`siglip_cka_delta_hybrid`). Keeps `M_z` pure via `sg(z_t)` and aligns frozen text embeddings ONLY to physical state displacements $\Delta z_t = z_{t+\tau} - z_t$ via orthogonal `e_locus` / odd-symmetric `v_dir` / `gamma_tempo` decomposition + `Linear CKA + Cosine + Norm + Pairwise Delta` loss.
   - Feeds directly into `jepa_core/intact.py`'s 4-slot `IntentActionActor` for `< 2 ms` zero-search English steering (speed modulation, mid-flight reversals).
   - Known limits to pair against: memoryless Markov aliasing on long multi-subgoal horizons (pair with `StepJEPA` / episodic state) and clutter grounding (pair with `DeepEncoder V2`).

---

## 8. True Latent Identifiability (`LeJEPA` + `DSReg` + `SplitJEPA`)
- **Sources (PDFs saved locally in gitignored `external_ref/`):**
  1. *When Does LeJEPA Learn a World Model?* (`arXiv:2605.26379`): Proves `SIGReg` (Gaussian regularization) is uniquely required for **linear/orthogonal identifiability** (`h(z) = Q z`).
  2. **`DSReg` (`arXiv:2610.09457`):** Breaks the unknown orthogonal rotation `Q` by estimating local observation-to-latent Jacobians `B_a ≈ ∂x/∂h` via kNN ridge regression on whitened frozen latents, then optimizing an orthogonal unmixing matrix `R ∈ O(d)` to minimize the sparsity of `B_a R^T`. Recovers individual causal world factors **1-to-1 (up to signed permutation)** with zero reconstruction and works **post-hoc** on any trained JEPA checkpoint.
  3. **`SplitJEPA` (`arXiv:2610.12349`):** Partitions the orthogonal JEPA latent into `r = [r_H | r_L]` (invariant task/object block vs variant camera/lighting/style block) by adding a single consistency loss `||r_H(x1) - r_H(x2)||^2` on matched pairs. Orthogonality automatically pushes all variant nuisance factors into `r_L` without any decoder.
- **Direct Payoff for Our Repo:** Untangles distractor objects from target objects (`DSReg`, directly fixing `Platonic INTACT`'s clutter collapse) and makes `GUI-JEPA` / 3D policies invariant to CSS themes, dark mode, camera shifts, and lighting (`SplitJEPA`).


