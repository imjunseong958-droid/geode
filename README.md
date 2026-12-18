# GEODE 2.0 — Graded Hodge-Sheaf Unified 4D Multiphysics Operator

GEODE 2.0 is an ultra-compact ($\le 64\text{ KB}$ FP16), structurally SPD, parity-graded $O(3)$-equivariant neural preconditioner and GENERIC conservative-flux subgrid operator built for [Industrial Kerf](https://github.com/imjunseong958-droid/industrial-kerf)'s **2-domain (`ZeroModel` + `GEODE`)** 4D virtual spacetime architecture.

- **`ZeroModel`**: exact, local, closed-form, or reversible laws (analytic rigid kinematics, symplectic advection, local constraints, exact material evaluations).
- **`GEODE`**: one unified multiscale `.kmdl` capsule covering all coupled global solves and subgrid closures — cloth, volumetric Neo-Hookean FEM, 3D bending bars, Kirchhoff–Love bending shells, 1D Cosserat rods, $SE(3)$ rigid/fracture equilibrium, two-way Dirac ports, implicit SPH fluid+buoyancy, Grade-0 $8^3$ coarse-brick fluids (rubble cut-cells + 1000:1 multiphase), Cross-Grade FSI, 4D vibro-acoustics, and coarse-grained 3D turbulence SGS closure.

## Core Design (Tracks 1–6)

1. **6-DOF Rigid-Body Near-Nullspace SA-AMG (Track 1)**: Coarse aggregates ($l \ge 1$) carry dimensionless translation + scaled-rotation stalks $B_i = [I_3, -\frac{1}{L_c}[p_i - p_c]_\times]$ with exact adjoint transfers $(R_l, R_l^\top)$ and independent polar/rotational SPD heads, eliminating $(L/h)^2\text{--}(L/h)^4$ locking on beams, shells, and fracture towers.
2. **Parity-Graded $O(3)/\mathrm{Cl}_{3,0}$ True Cellular Sheaf Smoother (Track 2)**: Block-normalized Cellular Sheaf Laplacian with exact $\ker(\delta) = \mathfrak{se}(3)$ rigid-body & constant-pressure nullspace preservation, exact improper-reflection ($\det R = -1$) equivariance across polar/axial/scalar stalks, and universal spectral contraction $S_l \in [0.10\,P_{\text{act}}, P_{\text{act}}]$.
3. **Gamblet Learned Smoothed Prolongation (Track 3)**: Symmetric learned edge-adaptive prolongator $\tilde{P}_l = S_{\text{prol},l}(\theta) R_l^\top$ preserving exact global SPD across $10^6\times$ material contrasts and active contact interfaces.
4. **Operator-Fusion Training & Hybrid P-LBFGS (Track 4)**: Jointly trained with dimensionless incremental-potential descent, dual-spectrum 6-DOF Hutchinson inverse-Hessian matching, and exact differentiable unrolled PCG ($K_{\text{pcg}} = 4$) for zero-overhead reuse inside P-LBFGS, SPD-PCG, and IFT adjoint differentiation.
5. **Compute-Budget Slimming (`GEODE-SPD`, Track 5)**: Optional Head-2 momentum & GRU bypass (`GeodeConfig.spd_core()`, `9.27 KB` FP16) for pure-operator P-LBFGS / PCG workloads.
6. **Grade-0 Scalar Fields, Cross-Grade FSI & GENERIC SGS Closure (Track 6)**: Exact Neumann zero-mean projection on closed fluid domains, Cross-Grade normal-flux restriction ($J_{\text{solid}} = e_0 n_e^\top$) for bidirectional FSI & 4D vibro-acoustics, and Head-3 conservative-flux SGS turbulence closure guaranteeing exact linear momentum conservation and discrete-time kinetic-energy passivity ($\|u^{n+1}\|^2 \le \|u^n\|^2$).

## Model Family

| Tier | Config `(H_node, H_edge, d_mem, L_mg)` | Parameters | FP16 Size | `.kmdl` Storage Buffers |
|---|---|---:|---:|---:|
| `GEODE 2.0 Nano` | `(32, 16, 4, 3)` | `3,229` | `6.31 KB` | `6` |
| `GEODE 2.0 SPD-Core` | `(48, 20, 0, 3)` (no GRU/Head-2) | `4,746` | `9.27 KB` | `6` |
| `GEODE 2.0 Core` | `(64, 24, 8, 3)` | `9,205` | `17.98 KB` | `6` |
| `GEODE 2.0 Pro` | `(96, 32, 16, 4)` | `19,574` | `38.23 KB` | `6` |
| `Vanilla NeDO` (baseline) | `(128, k_his=3)` | `118,532` | `231.51 KB` | — |

## Quick Start

### 1. Kaggle Notebooks (Recommended — Free GPU `T4 x2` Training & Benchmarks)

- **GEODE 2.0 Core + SPD-Core Research Lab** ([notebooks/geode_core_kaggle.ipynb](notebooks/geode_core_kaggle.ipynb)) — trains `GEODE 2.0 Core` (`cuda:0`) and `GEODE 2.0 SPD-Core` + `VanillaNeDO` (`cuda:1`) in parallel on `GPU T4 x2`, runs all 12 forward 4D benchmarks + Linear SPD-PCG Acceptance Table + IFT Adjoint + Track 6 SGS + 8-variant ablation, and exports verified `geode_core.kmdl` & `geode_spd_core.kmdl` (`version='2.0.0'`, `dtype='f16'`).
- **GEODE 2.0 Nano Training Lab** ([notebooks/geode_nano_kaggle.ipynb](notebooks/geode_nano_kaggle.ipynb)) — fast L1-cache `.kmdl` export (`geode_nano.kmdl`, `6.31 KB` FP16) + 12-scene 4D benchmark & Linear PCG table.

Import either `.ipynb` into Kaggle, enable **Session options → Accelerator: `GPU T4 x2`** and **Internet: `ON`**, and add a read-only GitHub PAT as **`GITHUB_TOKEN`** in **Add-ons → Secrets** (for private repo cloning and headless **Save & Run All** runs). Both notebooks automatically target the active feature branch before merge and fall back to the default branch after merge (override anytime via `GEODE_BRANCH`).

### 2. Local Verification

```bash
pip install -e ".[dev]"
pytest -v
python -c "from geode import GeodeConfig, GeodeSolver; s = GeodeSolver(GeodeConfig.core()); print(s.num_parameters(), 'params,', round(s.footprint_bytes_fp16()/1024, 2), 'KB FP16')"
```
