# GEODE — Gauge-Equivariant Operator for Deformable & Rigid Equilibrium

GEODE is an ultra-lightweight, differentiable, unified multiphysics neural iterative solver and SPD preconditioner designed as a research testbed before integrating into [Industrial Kerf](https://github.com/imjunseong958-droid/industrial-kerf).

## Core Mathematical Design

1. **Unified Cellular Sheaf 3-Fiber Mechanics**: Cloth, volumetric Neo-Hookean tet FEM, 1D Cosserat rods, $SE(3)$ rigid bodies, 6-DOF fracture glue bonds, two-way rigid↔cloth Dirac ports, and **variational implicit near-incompressible viscous fluids + rigid buoyancy** all run through one uniform $\mathbb{R}^3$ fiber solver with exact Lie-group retraction (`so3_exp`).
2. **Exact $O(3)$-Equivariant Weyl SPD Basis**: Node and edge networks consume only $O(3)$-invariant, energy-scale-invariant scalars to assemble a local rank-4 SPD inverse-Hessian metric $P_{\mathrm{loc},i} \succ 0$ and symmetric anisotropic (axial vs. transverse) edge smoother $S_\ell = I - \hat{B}^\top M_e \hat{B} \in [0.1 I, I]$.
3. **Block Jacobi-Riemannian Whitening ($D^{-1/2}$) + Directional Stiffness Projector ($\Phi_\ell$)**: Uses the exact $O(3)$-equivariant symmetric matrix inverse square root (with $C^\infty$ Daleckii–Krein derivative) plus the exact directional stiffness-mass decomposition $M_\ell = D_\ell^{-1/2} D_{\mathrm{mass},\ell} D_\ell^{-1/2}$, $\Phi_\ell = I - M_\ell$ so uncoupled inertia axes retain exact unit inverse while coupled elastic/contact/fluid axes get full multigrid amplification.
4. **$\Phi$-Gated Polynomial SA-AMG V-Cycle ($P_\theta = P_\theta^\top \succ 0$)**: Shares one tiny parameter set across 3–4 scales with an exact adjoint Horner polynomial SPD coarse solve ($\sum_{m=1}^5 \alpha_m S_L^m P_{\text{smooth}} S_L^m$) on the coarsest level ($N_L \le 16$), trained jointly with dual-spectrum Hutchinson inverse-Hessian matching for both Stage-2 Newton-PCG and IFT adjoint differentiation.
5. **Primal-Dual Contact Feedback**: Feeds active Planar-DAT / CCD truncation residuals $r_{\mathrm{trunc}} = \Delta q_{\mathrm{prop}} - \Delta q_{\mathrm{applied}}$ (strictly gated when inactive) back into the equivariant basis so blocked contacts slide tangentially instead of locking.
6. **Zero External Datasets**: Trained 100% self-supervised on procedural multiphysics curricula (no SMPL / non-commercial mocap dependencies), exporting directly to Industrial Kerf's `.kmdl` v2 SHA-256 capsule format (`F16` / `F32`).

## Model Family

| Tier | Config `(H_node, H_edge, d_mem, L_mg)` | Parameters | FP16 Size |
|---|---|---:|---:|
| `GEODE-Nano` | `(32, 16, 4, 3)` | `3,018` | `5.89 KB` |
| `GEODE-Core` | `(64, 24, 8, 3)` | `8,842` | `17.27 KB` |
| `GEODE-Pro` | `(96, 32, 16, 4)` | `19,059` | `37.22 KB` |
| `Vanilla NeDO` (baseline) | `(128, k_his=3)` | `118,532` | `231.51 KB` |

## Quick Start

### 1. Kaggle Notebooks (Recommended — Free GPU `T4 x2` Training & Benchmarks)

- **GEODE-Nano Training Lab** (`notebooks/geode_nano_kaggle.ipynb`) — fast Industrial Kerf baseline `.kmdl` export (`geode_nano.kmdl`, `5.89 KB` FP16) + 8-scene torture benchmark.
- **GEODE-Core Research Lab** (`notebooks/geode_core_kaggle.ipynb`) — full benchmark + `VanillaNeDO` baseline (auto-parallelized across `GPU T4 x2`) + 8-variant ablation + `geode_core.kmdl` export (`17.27 KB` FP16).

Import either `.ipynb` into Kaggle, enable **Session options → Accelerator: `GPU T4 x2`** and **Internet: `ON`**, and add a read-only GitHub PAT as **`GITHUB_TOKEN`** in **Add-ons → Secrets** (required for private repo cloning and headless **Save & Run All** background runs). Artifacts (`.kmdl`, `.pt`, `.json`, `.png`) are saved directly to `/kaggle/working` for download from the **Output** pane.

### 2. Local Verification & CPU Smoke Test

```bash
pip install -e ".[dev]"
pytest -v
python -c "from geode import GeodeConfig, GeodeSolver; s = GeodeSolver(GeodeConfig.core()); print(s.num_parameters(), 'params,', s.footprint_bytes_fp16()/1024, 'KB FP16')"
```
