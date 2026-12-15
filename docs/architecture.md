# `jepa_core` Architecture

`jepa_core` is a modality-agnostic Joint-Embedding Predictive Architecture (JEPA) engine built for multi-step latent reasoning, zero-drift rollouts, and millisecond System-2 planning without pixel reconstruction or pretrained backbones.

## Core components

### 1. Supply And Demand Loss (`jepa_core/sadl.py`)
Implements Junhan Sun et al.'s **SADL** (*On the Demand-Supply Geometry of Representation Collapse*, arXiv:2611.21596) in strict FP32 (disabling `autocast` around Cholesky/logdet operations for numerical stability):

- **Excitation** $F_{\text{excitation}}(X)$: compares centered sample-difference covariance $\Sigma_X$ against the scalar total uncentered energy $e_X = \text{mean}(X^2) = \frac{1}{D}\text{tr}(\Sigma_X) + \frac{1}{D}\|\mu_X\|^2$. Unlike standard variance/covariance regularizers applied after BatchNorm, any shared mean shift shrinks all eigenvalues of $\Sigma_X / e_X$ toward zero immediately, catching BatchNorm Jacobian nullspace collapse.
- **Transmission** $F_{\text{tr}}(H, Z)$: measures whitened linear correlation between upstream encoder features $H$ and downstream projector features $Z$.
- **Dynamic gate**: sets Demand $Q = \sqrt{F_{\text{excitation}}(\text{sg}(Z)) \cdot \text{sg}(q_{\text{reg}})}$ and Supply $K = \min(F_{\text{excitation}}(H), F_{\text{tr}}(H, \text{sg}(Z)))$, activating $\text{ReLU}(\log Q - \log K)$ only when upstream supply falls short of downstream demand.

### 2. Asymmetric Operator Routing (`jepa_core/blocks.py`)
`AsymAdaLNBlock` modulates attention queries, keys, and values independently from a continuous conditioning vector `cond` (10-way AdaLN projections).

- **Q/K-only positional injection:** Spatial or token positional embeddings `pos` are added strictly to queries and keys, never to values or the residual stream `x`. Adding `pos` into the residual stream accumulates `pos, 2*pos, 3*pos` across multi-step rollouts and causes rapid drift.
- **Separate Q and K modulation:** Allows asymmetric spatial operators (e.g., 90-degree rotations, directional gravity, or coordinate-addressed UI clicks) to form distinct routing matrices per condition.

### 3. Differentiable Prototype Manifold Snapping (`PrototypeManifoldSnap`)
Continuous L1/cosine regression (`JEPA-C`) tolerates blurry minority-cell averages and degrades rapidly over multi-step rollouts. Switching to **probabilistic prototype cross-entropy (`JEPA-P`)** over $K$ learned, annotation-free prototypes (with EMA target encoder, DINO running center, temperature sharpening, and `me-max` entropy regularization) solves both problems:

$$z_{t+1} = \text{LN}\!\left(h_{t+1} + \text{softmax}\!\left(\frac{\ell_{t+1}}{\tau_s}\right) M\right)$$

Because the snap is continuous and differentiable, it acts as an on-manifold error corrector (eliminating rollout fade-out across 8+ steps) while keeping gradients flowing end-to-end through the trajectory.

### 4. System-2 Latent Planners (`jepa_core/planners.py`)
- **`LatentBeamPlanner`**: Expands top-$k$ discrete/hybrid actions purely inside a frozen `PrototypeJEPAWorldModel`, scoring candidate states with the exact aligned prototype energy $E(\ell_{\text{pred}}, p_{\text{goal}})$ plus an optional policy `STOP` verifier. Zero simulator calls at planning time.
- **`NeDOLatentOptimizer`**: Inspired by *NeDO: Neural Deformable Optimizer* (Zhou et al. / NVIDIA). For continuous action or intent trajectories $U = (u_0, \dots, u_{H-1})$, rolls $U$ through the frozen differentiable JEPA world model, computes exact energy gradients $\nabla_U E_{\text{JEPA}}(z_H(U), z_{\text{goal}})$, and passes `[U, grad_U]` through a lightweight GRU preconditioner for $M$ refinement iterations. Trains 100% unsupervised directly on final JEPA goal energy.

## Collapse modes diagnosed and fixed (v1 -> v6)

| Version | Failure mode | Root cause | Fix |
|---|---|---|---|
| v1 | Positional shortcut collapse (`0%`) | VICReg variance pooled across `(B * N)` satisfied variance using static `(row, col)` embeddings alone | Per-site batch variance + prototype entropy |
| v2 | Global invariance collapse (`0%`) | Deep self-attention encoder blurred space into transformation-invariant histograms | Local-anchored encoder; all cross-token reasoning inside predictor |
| v3 | Impossible full-rank covariance (`0%`) | Forcing 128 orthogonal dims on low-rank discrete states hijacked gradients; `pos` added to `z` polluted rollouts | Prototype entropy + Q/K-only `pos` injection |
| v4 | Stalled routing & rollout fade (`13%`) | `pos` added after AdaLN; continuous latents faded toward background mean after 3 steps | Operator-modulated Q/K + Hopfield prototype snap |
| v5 | Continuous L1 ceiling (`29%`) | L1/cosine loss barely penalizes blurry minority-cell errors (confirmed even with frozen orthogonal encoder: `12.9%`) | Prototype cross-entropy (`JEPA-P`) + separate Q/K AdaLN -> **`98.0%` ID / `97.7%` OOD-Comp** |
| v6 + SADL | Visual noise drift & phrase memorization | Upstream BatchNorm nullspace drift under 2x RGB noise; memorizing 3-word templates | `SADL` + cross-noise teacher/student + word-dropout -> **7-for-7 sweep over supervised Multimodal VLM** |
