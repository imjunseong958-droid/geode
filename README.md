# GEODE 0004 — Residual-Free Anderson–Duffin Galerkin V-Cycle Metriplectic 4D Operator

GEODE `0004` is an ultra-compact ($\le 64\text{ KB}$ FP16), structurally SPD, residual-free, parity-graded $O(3)/SE(3)$-gauge neural preconditioner and Metriplectic conservative-flux subgrid operator built for [Industrial Kerf](https://github.com/imjunseong958-droid/industrial-kerf)'s **2-domain (`ZeroModel` + `GEODE`)** 4D virtual spacetime architecture.

- **Versioning (`0004`, +1 per update)**: GEODE uses 4-digit zero-padded sequential revision numbers starting at `0001` (`0001` → `0002` → `0003` → **`0004`** → …). Every model or architectural update, and every change to the operator a set of weights is applied through, increments `GEODE_MODEL_GENERATION` by `+1` in `geode/spec.py` (which sets `GEODE_MODEL_VERSION = "0004"`, …) and re-syncs Industrial Kerf via `python3 -m geode.export_rust_mirror`.
- **`ZeroModel`**: exact, local, closed-form, or reversible laws (analytic rigid kinematics, symplectic advection, local constraints, Coulomb cone projections, exact material evaluations, WKB wavepacket kinematics, and Radiance Cascades geometric ray sweeps).
- **`GEODE`**: one unified multiscale `.kmdl` capsule (revision `0004`) covering all coupled global solves and subgrid closures — cloth, volumetric Neo-Hookean FEM, 3D bending bars, Kirchhoff–Love bending shells, 1D Cosserat rods, native 6-DOF $SE(3)$ rigid/fracture equilibrium, two-way Dirac ports, implicit SPH fluid+buoyancy, Grade-0 $8^3$ coarse-brick fluids (rubble cut-cells + 1000:1 curved multiphase + CSF), implicit MPM Drucker-Prager / $J_2$ elasto-plasticity, monolithic added-mass FSI & RHD $P_1$/VEF saddle-point Schur solves, anisotropic Variable-Eddington volumetric RC-DSA & curved-mesh subsurface scattering (`EDGE_RADIATIVE_ANISO`), 4D vibro-acoustics & multi-room acoustic diffusion (`EDGE_ACOUSTIC_FLUX`), and coarse-grained 3D Metriplectic turbulence + non-exponential Gamma optical clumping closure (`clumping_beta`).
- **Model-Centric Policy**: `geode` is the architectural source of truth — Industrial Kerf (`kerf-geode` / `kerf-kmdl` / `kerf-sim`) adapts forward via `geode/spec.py` + `geode/export_rust_mirror.py` whenever GEODE increments to a new 4-digit revision.

## Core Design (Tracks 1–23)

1. **6-DOF Rigid-Body Near-Nullspace SA-AMG (Track 1)**: Coarse aggregates ($l \ge 1$) carry dimensionless translation + scaled-rotation stalks $B_i = [I_3, -\frac{1}{L_c}[p_i - p_c]_\times]$ with exact adjoint transfers $(R_l, R_l^\top)$ and anisotropy-immune kinematic Gram projectors $G_C = \sum_{i \in C} B_i^\top P_{\text{act},f}[i] B_i$.
2. **Parity-Graded $O(3)/\mathrm{Cl}_{3,0}$ True Cellular Sheaf (Track 2)** + **Anderson–Duffin Anisotropic Edge-Tensor Sheaf (Track 11)**: Replaces scalar edge weights with the $O(d)$-equivariant Anderson–Duffin matrix parallel sum $\tilde{W}_e = W_{\text{raw},e} : \bar{C}_e^+$ (degree-weighted stiffness-only compliance) and exact congruence sandwich $\hat{W}_e^{1/2} M_e(\theta) \hat{W}_e^{1/2}$, preventing $10^5\times$ membrane-to-bending spectral collapse while unconditionally guaranteeing $0 \preceq \hat{A}_l(\theta) \preceq 2 P_{\text{act},l}$ and $\ker(\delta) = \mathfrak{se}(3)$.
3. **Gamblet Learned Smoothed Prolongation (Track 3)** + **Exact Galerkin Steiner Coarsening & Multiplicative V-Cycle (Track 12)**: Coarsens fine normalized edge tensors via exact translational summation + Steiner second-moment interface bending tensors $S_{\delta r}^\top \hat{W}_f S_{\delta r}$ with exact coarse sheaf diagonal $D_c^{\text{gal}}$, intra-cluster Galerkin self-energy $D_{\text{intra}}$, paired with an unconditionally SPD Symmetric Multiplicative V-Cycle $B_l = (2 W_l - W_l \hat{A}_l W_l) + \gamma_l (I - W_l \hat{A}_l)\tilde{P}_l B_{l+1}\tilde{P}_l^\top(I - \hat{A}_l W_l) \succ 0$ and exact FP64 free-node Coarsest Cholesky direct solve ($N_{\text{free}} d_L \le 96$).
4. **Strictly Residual-Free Head-1 Preconditioner (Track 13)** & **Active-Manifold P-LBFGS + Decoupled Spectral Lanczos–Kaporin Training (Tracks 4, 5, 14, 15)**: Head-1 depends solely on the structural graph metric ($P_\theta(G)$ is bit-independent of $g_{\text{phys}}$ and GRU memory), uses RG fixed-point bounded perturbation ($\gamma_l = \exp(0.25\tanh u)$, $s = \exp(0.35\tanh u)$, Tikhonov–Morozov $\varepsilon_L \in [10^{-7}, 1.01\times 10^{-5}]$), and trains decoupled from Stage-1 nonlinear rollouts via unbiased $A$-symmetric Kantorovich + exact closed-form Lanczos–Kaporin spectral divergence + $A$-norm-balanced coarse & mixed unrolled PCG with fixed multi-domain validation checkpoint selection.
5. **Grade-0 Scalar Fields & Cross-Grade FSI (Track 6)**, **Native Level-0 Steiner 6-DOF $SE(3)$ Gauge & `w_rot` (Track 7)**, **Adaptive RG Depth & Vectorized GPU Aggregation (Track 8)**, **Shared-Weight 2-Block SPD Saddle-Point Schur Preconditioner & Variable-Metric PDHG (Track 9)**, and **Metriplectic `(L, M, e_sgs)` Wave-Packet SGS Closure with WKB `k_wave` alignment (Track 10)**.
6. **Unified Radiative, Subsurface & Acoustic Transport + Optical Clumping (Tracks 16, 18, 19, 20, 23 in `0003`)**: Adds canonical `EDGE_RADIATIVE_ANISO = 7` (anisotropic Variable Eddington Factor volumetric RC-DSA, curved-mesh SSS, and Grade-1 polar $P_1$/VEF RHD flux blocks) and `EDGE_ACOUSTIC_FLUX = 8` (coupled multi-room acoustic energy diffusion across doors/apertures), expanding `GEODE_EDGE_SCALARS` to `17` while preserving exact improper $O(3)$ invariance/equivariance; extends the Metriplectic SGS head to 4 channels (`GEODE_SGS_OUT_CHANNELS = 4`) to emit bounded non-exponential Gamma clumping $\beta \in [0, 2]$ with exact Beer–Lambert laminar limit ($e_{\text{sgs}} = 0 \Rightarrow \beta = 0$).

## Model Family

| Tier | Config `(H_node, H_edge, d_mem, Adaptive RG)` | Parameters | FP16 Size | `.kmdl` Storage Buffers |
|---|---|---:|---:|---:|
| `GEODE 0004 Nano` | `(32, 16, 4, L <= 8)` | `3,111` | `6.08 KB` | `6` |
| `GEODE 0004 Core` | `(64, 24, 8, L <= 8)` | `8,107` | `15.83 KB` | `6` |
| `GEODE 0004 Pro` | `(96, 32, 16, L <= 8)` | `16,151` | `31.54 KB` | `6` |

## Quick Start

### 1. Kaggle Notebook (Recommended — Optimized for Free `GPU T4 x2`)

- **GEODE 0004 Nano Research Lab (`GPU T4 x2`)** ([notebooks/geode_kaggle_suite.ipynb](notebooks/geode_kaggle_suite.ipynb)) — fast-iteration research harness focused on **`GEODE 0004 Nano`** (`3,111` params, `6.08 KB` FP16; `Core` and `Pro` presets remain available in `geode` for later scaling). Drives both T4 GPUs jointly via **2-GPU Synchronous NCCL DDP** (`launch_ddp_training`, `B=48`/GPU × `2` GPUs × `K=12` Multi-RHS probes, `pool_size=512`, `accum_steps=2`, `defer_pool_refresh=True`, `saddle_batch_size=12`, `sgs_batch_size=32`, memory-capped CUDA EBE block-diagonal cuBLAS `bmm` HVPs up to `3N <= 1350` / `<= 640 MB`, sync-free branchless GPU aggregation, Head-1 EMA `0.985`, and rank-sharded FP64 validation) with live 2 Hz `nvidia-smi` dual-GPU telemetry; runs 2-GPU sharded **Classical Baselines vs `Nano(Init)` vs `Nano(Trained)`** benchmarks (`launch_sharded_benchmark_suite`) with learned deltas and quality gates (plus optional 2-GPU sharded 14-variant Nano ablations); and exports verified `geode_nano.kmdl` (`version='0003'`, `dtype='f16'`) + `geode_nano_manifest.json`.

Import `notebooks/geode_kaggle_suite.ipynb` into Kaggle, enable **Session options → Accelerator: `GPU T4 x2`** and **Internet: `ON`**, and add a read-only GitHub PAT as **`GITHUB_TOKEN`** in **Add-ons → Secrets** (for private repo cloning and headless **Save & Run All** runs). Override `GEODE_BRANCH` or `GEODE_*` knobs (`GEODE_TOTAL_STEPS`, `GEODE_BATCH_SIZE`, `GEODE_PCG_NUM_PROBES`, `GEODE_RUN_ABLATION`, etc.) to customize runs.

### 2. Local Verification

```bash
pip install -e ".[dev,bench]"  # bench: pyamg, the classical AMG baseline
pytest -v
python -c "from geode import GeodeConfig, GeodeSolver; s = GeodeSolver(GeodeConfig.core()); print(s.num_parameters(), 'params,', round(s.footprint_bytes_fp16()/1024, 2), 'KB FP16')"
```
