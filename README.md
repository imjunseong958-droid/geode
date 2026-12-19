# GEODE 3.0 — Gauge-Equivariant Adaptive-RG Metriplectic Unified 4D Operator

GEODE 3.0 is an ultra-compact ($\le 64\text{ KB}$ FP16), structurally SPD, parity-graded $O(3)/SE(3)$-gauge neural preconditioner and Metriplectic conservative-flux subgrid operator built for [Industrial Kerf](https://github.com/imjunseong958-droid/industrial-kerf)'s **2-domain (`ZeroModel` + `GEODE`)** 4D virtual spacetime architecture.

- **`ZeroModel`**: exact, local, closed-form, or reversible laws (analytic rigid kinematics, symplectic advection, local constraints, Coulomb cone projections, exact material evaluations).
- **`GEODE`**: one unified multiscale `.kmdl` capsule (`v3.0.0`) covering all coupled global solves and subgrid closures — cloth, volumetric Neo-Hookean FEM, 3D bending bars, Kirchhoff–Love bending shells, 1D Cosserat rods, native 6-DOF $SE(3)$ rigid/fracture equilibrium, two-way Dirac ports, implicit SPH fluid+buoyancy, Grade-0 $8^3$ coarse-brick fluids (rubble cut-cells + 1000:1 curved multiphase + CSF), implicit MPM Drucker-Prager / $J_2$ elasto-plasticity, monolithic added-mass FSI saddle-point Schur solves, 4D vibro-acoustics, and coarse-grained 3D Metriplectic turbulence closure.
- **Model-Centric Policy**: `geode` is the architectural source of truth — Industrial Kerf (`kerf-oracle` / `kerf-gpu` / `kerf-sim`) adapts forward whenever GEODE evolves.

## Core Design (Tracks 1–10)

1. **6-DOF Rigid-Body Near-Nullspace SA-AMG (Track 1)**: Coarse aggregates ($l \ge 1$) carry dimensionless translation + scaled-rotation stalks $B_i = [I_3, -\frac{1}{L_c}[p_i - p_c]_\times]$ with exact adjoint transfers $(R_l, R_l^\top)$ and independent polar/rotational SPD heads.
2. **Parity-Graded $O(3)/\mathrm{Cl}_{3,0}$ True Cellular Sheaf Smoother (Track 2)**: Block-normalized Cellular Sheaf Laplacian with exact $\ker(\delta) = \mathfrak{se}(3)$ rigid-body & constant-pressure nullspace preservation, exact improper-reflection ($\det R = -1$) equivariance across polar/axial/scalar stalks, and universal spectral contraction $S_l \in [0.10\,P_{\text{act}}, P_{\text{act}}]$.
3. **Gamblet Learned Smoothed Prolongation (Track 3)**: Symmetric learned edge-adaptive prolongator $\tilde{P}_l = S_{\text{prol},l}(\theta) R_l^\top$ preserving exact global SPD across $10^6\times$ material contrasts and active contact interfaces.
4. **Operator-Fusion Training & Hybrid P-LBFGS (Track 4)**: Jointly trained with dimensionless incremental-potential descent, dual-spectrum 6-DOF Hutchinson inverse-Hessian matching, and exact differentiable unrolled PCG ($K_{\text{pcg}} = 4$) for zero-overhead reuse inside P-LBFGS, SPD-PCG, PDHG, and IFT adjoint differentiation.
5. **Compute-Budget Slimming (`GEODE-SPD`, Track 5)**: Optional Head-2 momentum & GRU bypass (`GeodeConfig.spd_core()`, `9.77 KB` FP16) for pure-operator P-LBFGS / PCG / MINRES workloads.
6. **Grade-0 Scalar Fields & Cross-Grade FSI (Track 6)**: Exact Neumann zero-mean projection on closed fluid domains and Cross-Grade normal-flux restriction ($J_{\text{solid}} = e_0 n_e^\top$) for bidirectional FSI & 4D vibro-acoustics.
7. **Native Level-0 Steiner 6-DOF $SE(3)$ Gauge Sheaf & 4-Channel Anisotropic `w_rot` (Track 7A/7B)**: Transparently fuses split rigid linear/angular pairs into unified Level-0 `FIBER_RIGID_6DOF` stalks and `EDGE_TIMOSHENKO_6DOF` bonds with Steiner gyration-radius scaling $E = \operatorname{diag}(I_3, r_{\text{gyr}}^{-1} I_3)$ — yielding exact $\ker(\delta) = \mathfrak{se}(3)$ at Level 0, exact $1000\times$ length-unit invariance (1 mm screw $\leftrightarrow$ 1 m boulder), and an independent rotational smoother weight `w_rot`.
8. **Adaptive Renormalization-Group Depth & Vectorized GPU Aggregation (Track 8)**: Automatic hierarchy depth $L(N) = \lceil \log_4(N / N_{\min}) \rceil$ up to `max_levels=8`, continuous `rg_gain_mlp` (41 params) generalizing to arbitrary mesh resolutions, and deterministic $O(3)$-equivariant tensor-vectorized heavy-edge matching (`parallel_agg=True`).
9. **Shared-Weight 2-Block SPD Saddle-Point Schur Preconditioner & Variable-Metric PDHG (Track 9)**: `GeodeSaddlePointOperator = diag(P_A, P_S)` reuses ONE GEODE weight set $\theta$ across primal solid $A$ and added-mass Schur complement $\hat{S} = C + \operatorname{diag}(B D_A^{-1} B^\top)$ for exact Preconditioned MINRES on $\rho_f/\rho_s$ up to $1000\times$, paired with Variable-Metric PDHG + exact `ZeroModel` Coulomb cone projection.
10. **True Metriplectic / GENERIC `(L, M, e_sgs)` Wave-Packet SGS Closure (Track 10)**: 6-feature Head-3 `(nu_diss, theta_rev, backscatter_gate)` combining exact momentum-conserving, energy-passive gyroscopic pair-rotation ($L = -L^\top$), Gershgorin Smagorinsky forward cascade ($M \succeq 0$) into subgrid energy $e_{\text{sgs}} \ge 0$, and closed-form energy-budgeted shear backscatter ($e_{\text{sgs}} \to u$) guaranteeing $E_{\text{tot}}^{n+1} \le E_{\text{tot}}^n$ and improper-reflection $O(3)$ equivariance.

## Model Family

| Tier | Config `(H_node, H_edge, d_mem, Adaptive RG)` | Parameters | FP16 Size | `.kmdl` Storage Buffers |
|---|---|---:|---:|---:|
| `GEODE 3.0 Nano` | `(32, 16, 4, L <= 8)` | `3,431` | `6.70 KB` | `6` |
| `GEODE 3.0 SPD-Core` | `(48, 20, 0, L <= 8)` (no GRU/Head-2) | `5,004` | `9.77 KB` | `6` |
| `GEODE 3.0 Core` | `(64, 24, 8, L <= 8)` | `9,519` | `18.59 KB` | `6` |
| `GEODE 3.0 Pro` | `(96, 32, 16, L <= 8)` | `19,999` | `39.06 KB` | `6` |
| `Vanilla NeDO` (baseline) | `(128, k_his=3)` | `118,532` | `231.51 KB` | — |

## Quick Start

### 1. Kaggle Notebooks (Recommended — Free GPU `T4 x2` Training & Benchmarks)

- **GEODE 3.0 Core + SPD-Core Research Lab** ([notebooks/geode_core_kaggle.ipynb](notebooks/geode_core_kaggle.ipynb)) — trains `GEODE 3.0 Core` (`cuda:0`) and `GEODE 3.0 SPD-Core` + `VanillaNeDO` (`cuda:1`) in parallel on `GPU T4 x2`, runs all 14 forward 4D benchmarks + Linear PCG + Track 9 Saddle MINRES + Track 8 Adaptive RG Scaling + IFT Adjoint + Track 10 Metriplectic SGS + 10-variant ablation, and exports verified `geode_core.kmdl` & `geode_spd_core.kmdl` (`version='3.0.0'`, `dtype='f16'`).
- **GEODE 3.0 Nano Training Lab** ([notebooks/geode_nano_kaggle.ipynb](notebooks/geode_nano_kaggle.ipynb)) — fast L1-cache `.kmdl` export (`geode_nano.kmdl`, `6.70 KB` FP16) + 14-scene 4D benchmark, Linear PCG, Saddle MINRES, and RG Scaling tables.

Import either `.ipynb` into Kaggle, enable **Session options → Accelerator: `GPU T4 x2`** and **Internet: `ON`**, and add a read-only GitHub PAT as **`GITHUB_TOKEN`** in **Add-ons → Secrets** (for private repo cloning and headless **Save & Run All** runs). Both notebooks automatically target `feat/geode-3-unified-4d` before merge and fall back to the default branch after merge (override anytime via `GEODE_BRANCH`).

### 2. Local Verification

```bash
pip install -e ".[dev]"
pytest -v
python -c "from geode import GeodeConfig, GeodeSolver; s = GeodeSolver(GeodeConfig.core()); print(s.num_parameters(), 'params,', round(s.footprint_bytes_fp16()/1024, 2), 'KB FP16')"
```
