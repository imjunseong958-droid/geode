# GEODE — Gauge-Equivariant Operator for Deformable & Rigid Equilibrium

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/imjunseong958-droid/geode/blob/main/notebooks/geode_colab_lab.ipynb)

GEODE is an ultra-lightweight, differentiable, unified multiphysics neural iterative solver and SPD preconditioner designed as a research testbed before integrating into [Industrial Kerf](https://github.com/imjunseong958-droid/industrial-kerf).

## Core Mathematical Design

1. **Unified Cellular Sheaf 3-Fiber Mechanics**: Cloth, volumetric Neo-Hookean tet FEM, 1D Cosserat rods, $SE(3)$ rigid bodies, 6-DOF fracture glue bonds, and two-way rigid↔cloth Dirac ports all run through one uniform $\mathbb{R}^3$ fiber solver with exact Lie-group retraction (`so3_exp`).
2. **Exact $O(3)$-Equivariant Weyl SPD Basis**: Node and edge networks consume only $O(3)$-invariant, energy-scale-invariant scalars to assemble a local rank-4 SPD inverse-Hessian metric $P_{\mathrm{loc},i} \succ 0$ and symmetric anisotropic (axial vs. transverse) edge filter $S_\ell = S_\ell^\top$.
3. **Block Jacobi-Riemannian Whitening ($D^{-1/2}$)**: Uses the exact $O(3)$-equivariant symmetric matrix inverse square root (with $C^\infty$ Daleckii–Krein derivative) to map forces, displacements, translations, and rotations into a single dimensionless $\sqrt{\mathrm{Joule}}$ metric, removing diagonal mass/stiffness conditioning up to $10^6\times$ before inference.
4. **Weight-Shared Galerkin AMG V-Cycle ($P_\theta = P_\theta^\top \succ 0$)**: Strength-of-connection algebraic coarsening shares one tiny parameter set across 3–4 scales, guaranteeing exact global SPD so the exact same operator serves both as a standalone iterative optimizer (Stage 1) and as a mathematically valid Conjugate Gradient preconditioner for Newton polishing and Implicit Function Theorem (IFT) adjoint differentiation (Stage 2).
5. **Primal-Dual Contact Feedback**: Feeds Planar-DAT / CCD truncation residuals $r_{\mathrm{trunc}} = \Delta q_{\mathrm{prop}} - \Delta q_{\mathrm{applied}}$ back into the equivariant basis so blocked contacts slide tangentially instead of locking.
6. **Zero External Datasets**: Trained 100% self-supervised on procedural multiphysics curricula (no SMPL / non-commercial mocap dependencies), exporting directly to Industrial Kerf's `.kmdl` v2 SHA-256 capsule format (`F16` / `F32`).

## Model Family

| Tier | Config `(H_node, H_edge, d_mem, L_mg)` | Parameters | FP16 Size |
|---|---|---:|---:|
| `GEODE-Nano` | `(32, 16, 4, 3)` | `2,978` | `5.82 KB` |
| `GEODE-Core` | `(64, 24, 8, 3)` | `8,770` | `17.13 KB` |
| `GEODE-Pro` | `(96, 32, 16, 4)` | `18,954` | `37.02 KB` |
| `Vanilla NeDO` (baseline) | `(128, k_his=3)` | `118,532` | `231.51 KB` |

## Quick Start

### 1. Google Colab (Recommended — 1-Click GPU Training & Benchmarks)

Click the **Open In Colab** badge above (or open `https://colab.research.google.com/github/imjunseong958-droid/geode/blob/main/notebooks/geode_colab_lab.ipynb`), select a GPU runtime (`T4` / `L4` / `A100`), and click **Run all**.

### 2. Local Verification & CPU Smoke Test

```bash
pip install -e ".[dev]"
pytest -v
python -c "from geode import GeodeConfig, GeodeSolver; s = GeodeSolver(GeodeConfig.core()); print(s.num_parameters(), 'params,', s.footprint_bytes_fp16()/1024, 'KB FP16')"
```
