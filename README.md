# GEODE 0004 — Residual-Free Anderson–Duffin Galerkin V-Cycle Metriplectic 4D Operator

GEODE `0004` is an ultra-compact ($\le 64\text{ KB}$ FP16), structurally SPD, residual-free, parity-graded $O(3)/SE(3)$-gauge neural preconditioner and Metriplectic conservative-flux subgrid operator built for [Industrial Kerf](https://github.com/imjunseong958-droid/industrial-kerf)'s **2-domain (`ZeroModel` + `GEODE`)** 4D virtual spacetime architecture.

- **Versioning (`0004`, +1 per update)**: GEODE uses 4-digit zero-padded sequential revision numbers starting at `0001` (`0001` → `0002` → `0003` → **`0004`** → …). Every model or architectural update, and every change to the operator a set of weights is applied through, increments `GEODE_MODEL_GENERATION` by `+1` in `geode/spec.py` (which sets `GEODE_MODEL_VERSION = "0004"`, …) and re-syncs Industrial Kerf via `python3 -m geode.export_rust_mirror`.
- **`ZeroModel`**: exact, local, closed-form, or reversible laws (analytic rigid kinematics, symplectic advection, local constraints, Coulomb cone projections, exact material evaluations, WKB wavepacket kinematics, and Radiance Cascades geometric ray sweeps).
- **`GEODE`**: one unified multiscale `.kmdl` capsule (revision `0004`) covering all coupled global solves and subgrid closures — cloth, volumetric Neo-Hookean FEM, 3D bending bars, Kirchhoff–Love bending shells, 1D Cosserat rods, native 6-DOF $SE(3)$ rigid/fracture equilibrium, two-way Dirac ports, implicit SPH fluid+buoyancy, Grade-0 $8^3$ coarse-brick fluids (rubble cut-cells + 1000:1 curved multiphase + CSF), implicit MPM Drucker-Prager / $J_2$ elasto-plasticity, monolithic added-mass FSI & RHD $P_1$/VEF saddle-point Schur solves, anisotropic Variable-Eddington volumetric RC-DSA & curved-mesh subsurface scattering (`EDGE_RADIATIVE_ANISO`), 4D vibro-acoustics & multi-room acoustic diffusion (`EDGE_ACOUSTIC_FLUX`), and coarse-grained 3D Metriplectic turbulence + non-exponential Gamma optical clumping closure (`clumping_beta`).
- **Model-Centric Policy**: `geode` is the architectural source of truth — Industrial Kerf (`kerf-geode` / `kerf-kmdl` / `kerf-sim`) adapts forward via `geode/spec.py` + `geode/export_rust_mirror.py` whenever GEODE increments to a new 4-digit revision.

## GEODE 0005 — in research

`0004` learned to solve a given system sooner. `0005` ([geode/coarse](geode/coarse)) learns **which smaller system to solve instead**: it reads what a body is made of, once, and writes the energy its coarse cells should carry, so that a coarse mesh moves as the fine one would.

- **What it writes is an energy.** Forces and stiffness are its exact derivatives, turning a body costs nothing, every cell is stable at rest whatever was learned, and gradients pass through a settled shape by one linear solve.
- **It is not run while the body moves.** A larger model costs a simulation nothing per step.
- **It learns from fine simulations only.** No target is a formula.
- **One code** for the plane and for space, at rest and in motion.

There are two editions, alike in everything but size and the amount they learn from:

| Edition | For | Parameters (3D) | Taught on |
|---|---|---:|---:|
| **Research** | trying ideas and drawing benchmarks, small and quick | `317,040` | 1,024 bodies, and 4,096 more under small forces alone |
| **Scaled** | the same thing grown, to be used | `3,948,424` | 16,384 bodies, and as many under small forces alone |

First figures of **Research** in 3D, from before it grew to this size and learned from small forces (56,808 parameters), taught on 608 bodies for 1,500 steps on one CPU core (21 minutes, after some 25 on four cores to simulate the bodies). `theory` is classical homogenisation on the same 64 cells; the truth has 4,096. Errors are medians over bodies never seen, in % of the true motion.

| | theory | Research |
|---|---:|---:|
| bodies like those taught (32) | 18.5 | **10.1** |
| stiffer contrasts (16) | 55.2 | **40.1** |
| harder pushed (16) | 21.5 | **13.6** |
| finer grain (16) | 13.8 | **5.3** |
| twice as large (6) | 9.5 | **3.9** |
| plain materials (16) | 7.2 | **2.0** |
| motion, let go from rest (8) | 23.0 | **12.8** |
| derivative by the forces (8) | 20.9 | **9.0** |
| forces found for a shape asked for (8) | 18.5 | **7.9** |

At equal error, the best of theory on finer meshes and the fine mesh itself takes 6.2 times as long for an answer, 2.7 times if what each body costs once is counted. A second seed comes to 9.5 where this one comes to 10.1. Known limits: the worst bodies are no better than in theory (67% against 61%), an answer changes by 4% when the same body is laid another way on the mesh, and bodies are boxes held by one face, without contact. **Scaled** has not been taught yet and its size is provisional: in single runs, eight times the parameters did not help on 608 bodies (12.7 against 11.9 after 1,000 steps), while going from 160 bodies to 608 did a little (13.1 to 11.9). No figure here comes from a GPU.

```bash
python -m geode.coarse --edition research            # simulate, teach, test and report, on every GPU there is
python -m geode.coarse --edition research --dim 2    # the same in the plane, much quicker
```

Every run writes its weights (`.kmdl`, version `0005`; Industrial Kerf turns that version away until it can solve with it), a report (`.json`, `.md`) and two pages of charts:

- **What comes out right**: the settled shape on six kinds of body with 95% ranges, the worst point, the outer surface, the work done, long and short waves; motion step by step; derivatives by the forces; aiming at a shape; the same body turned.
- **Speed at equal error**, against the best of theory on finer meshes and the fine mesh itself.
- **What it asks of a GPU**: waits (50, 90 and 99 of 100), throughput up to the memory's limit, joules a body, load second by second with clock and heat, the kernels a step goes to, and what a second GPU adds.

**Every field.** The maker above knows blocks of solid only. The rule that takes `0005` to what `0004` solves (cloth, shells, rods, rigid bodies, fluids, plastic flow, sound, light), and to what a flow carries, is derived in [docs/geode0005_theory.md](docs/geode0005_theory.md) and written in `geode/coarse/shrink.py`. With half the unknowns and nothing learned its answers are within 1% on all 20 benchmark scenes after four steps; a very soft rod can need more. Turbulence is still `0004`'s.

```bash
python -m geode.coarse.school --edition research     # teach 21 fields at once, test, and say whether it pays
```

**What touches.** `geode/coarse/contact.py` takes a step of cloth or solids that fall on each other, on themselves, on a floor or a ball: it finds what may touch anew every step, keeps it apart all the way through the step, and says how far off its answer can be. Friction, rods and rigid bodies are not in it yet, and on a processor it is slower than the large system up to the 4,374 unknowns tried.

```python
from geode.coarse.contact import fall

for state, last in fall(scene, state, steps=60):
    print(last.held.bound / last.held.free)  # the most this step can be off, as a part of a free step
```

What a network can add to the rule is about one step in three, and on a processor it takes longer than that step; the report puts the two side by side with the times measured. On Kaggle, [notebooks/geode0005_research_kaggle.ipynb](notebooks/geode0005_research_kaggle.ipynb) runs this on `GPU T4 x2`.

`0005` stands beside `0004`, which is still what Industrial Kerf reads; `GEODE_MODEL_GENERATION` moves when `0005` replaces it.

## Core Design of `0004` (Tracks 1–23)

1. **6-DOF Rigid-Body Near-Nullspace SA-AMG (Track 1)**: Coarse aggregates ($l \ge 1$) carry dimensionless translation + scaled-rotation stalks $B_i = [I_3, -\frac{1}{L_c}[p_i - p_c]_\times]$ with exact adjoint transfers $(R_l, R_l^\top)$ and anisotropy-immune kinematic Gram projectors $G_C = \sum_{i \in C} B_i^\top P_{\text{act},f}[i] B_i$.
2. **Parity-Graded $O(3)/\mathrm{Cl}_{3,0}$ True Cellular Sheaf (Track 2)** + **Anderson–Duffin Anisotropic Edge-Tensor Sheaf (Track 11)**: Replaces scalar edge weights with the $O(d)$-equivariant Anderson–Duffin matrix parallel sum $\tilde{W}_e = W_{\text{raw},e} : \bar{C}_e^+$ (degree-weighted stiffness-only compliance) and exact congruence sandwich $\hat{W}_e^{1/2} M_e(\theta) \hat{W}_e^{1/2}$, preventing $10^5\times$ membrane-to-bending spectral collapse while unconditionally guaranteeing $0 \preceq \hat{A}_l(\theta) \preceq 2 P_{\text{act},l}$ and $\ker(\delta) = \mathfrak{se}(3)$.
3. **Gamblet Learned Smoothed Prolongation (Track 3)** + **Exact Galerkin Steiner Coarsening & Multiplicative V-Cycle (Track 12)**: Coarsens fine normalized edge tensors via exact translational summation + Steiner second-moment interface bending tensors $S_{\delta r}^\top \hat{W}_f S_{\delta r}$ with exact coarse sheaf diagonal $D_c^{\text{gal}}$, intra-cluster Galerkin self-energy $D_{\text{intra}}$, paired with an unconditionally SPD Symmetric Multiplicative V-Cycle $B_l = (2 W_l - W_l \hat{A}_l W_l) + \gamma_l (I - W_l \hat{A}_l)\tilde{P}_l B_{l+1}\tilde{P}_l^\top(I - \hat{A}_l W_l) \succ 0$ and exact FP64 free-node Coarsest Cholesky direct solve ($N_{\text{free}} d_L \le 96$).
4. **Strictly Residual-Free Head-1 Preconditioner (Track 13)** & **Active-Manifold P-LBFGS + Decoupled Spectral Lanczos–Kaporin Training (Tracks 4, 5, 14, 15)**: Head-1 depends solely on the structural graph metric ($P_\theta(G)$ is bit-independent of $g_{\text{phys}}$ and GRU memory), uses RG fixed-point bounded perturbation ($\gamma_l = \exp(0.25\tanh u)$, $s = \exp(0.35\tanh u)$, Tikhonov–Morozov $\varepsilon_L \in [10^{-7}, 1.01\times 10^{-5}]$), and trains decoupled from Stage-1 nonlinear rollouts via unbiased $A$-symmetric Kantorovich + exact closed-form Lanczos–Kaporin spectral divergence + $A$-norm-balanced coarse & mixed unrolled PCG with fixed multi-domain validation checkpoint selection.
5. **Grade-0 Scalar Fields & Cross-Grade FSI (Track 6)**, **Native Level-0 Steiner 6-DOF $SE(3)$ Gauge & `w_rot` (Track 7)**, **Adaptive RG Depth & Vectorized GPU Aggregation (Track 8)**, **Shared-Weight 2-Block SPD Saddle-Point Schur Preconditioner & Variable-Metric PDHG (Track 9)**, and **Metriplectic `(L, M, e_sgs)` Wave-Packet SGS Closure with WKB `k_wave` alignment (Track 10)**.
6. **Unified Radiative, Subsurface & Acoustic Transport + Optical Clumping (Tracks 16, 18, 19, 20, 23 in `0003`)**: Adds canonical `EDGE_RADIATIVE_ANISO = 7` (anisotropic Variable Eddington Factor volumetric RC-DSA, curved-mesh SSS, and Grade-1 polar $P_1$/VEF RHD flux blocks) and `EDGE_ACOUSTIC_FLUX = 8` (coupled multi-room acoustic energy diffusion across doors/apertures), expanding `GEODE_EDGE_SCALARS` to `17` while preserving exact improper $O(3)$ invariance/equivariance; extends the Metriplectic SGS head to 4 channels (`GEODE_SGS_OUT_CHANNELS = 4`) to emit bounded non-exponential Gamma clumping $\beta \in [0, 2]$ with exact Beer–Lambert laminar limit ($e_{\text{sgs}} = 0 \Rightarrow \beta = 0$).

## Model Family of `0004`

| Tier | Config `(H_node, H_edge, d_mem, Adaptive RG)` | Parameters | FP16 Size | `.kmdl` Storage Buffers |
|---|---|---:|---:|---:|
| `GEODE 0004 Nano` | `(32, 16, 4, L <= 8)` | `3,111` | `6.08 KB` | `6` |
| `GEODE 0004 Core` | `(64, 24, 8, L <= 8)` | `8,107` | `15.83 KB` | `6` |
| `GEODE 0004 Pro` | `(96, 32, 16, L <= 8)` | `16,151` | `31.54 KB` | `6` |

## Quick Start

### 1. Kaggle Notebook

Import [notebooks/geode0005_research_kaggle.ipynb](notebooks/geode0005_research_kaggle.ipynb) into Kaggle, set **Session options → Accelerator: `GPU T4 x2`** and **Internet: `ON`**, and add a read-only GitHub PAT as **`GITHUB_TOKEN`** in **Add-ons → Secrets**.

### 2. Local Verification

```bash
pip install -e ".[dev,bench]"  # bench: pyamg, the classical AMG baseline
pytest -v
python -c "from geode import GeodeConfig, GeodeSolver; s = GeodeSolver(GeodeConfig.core()); print(s.num_parameters(), 'params,', round(s.footprint_bytes_fp16()/1024, 2), 'KB FP16')"
```
