# GEODE — Gauge-Equivariant Operator for Deformable & Rigid Equilibrium

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/imjunseong958-droid/geode/blob/main/notebooks/geode_colab_lab.ipynb)

GEODE is an ultra-lightweight, differentiable, unified multiphysics neural iterative solver and SPD preconditioner designed as a research testbed before integrating into [Industrial Kerf](https://github.com/imjunseong958-droid/industrial-kerf).

## Core Mathematical Design

1. **Unified Cellular Sheaf 3-Fiber Mechanics**: Cloth, volumetric Neo-Hookean tet FEM, 1D Cosserat rods, $SE(3)$ rigid bodies, 6-DOF fracture glue bonds, and two-way rigid↔cloth Dirac ports all run through one uniform $\mathbb{R}^3$ fiber solver with exact Lie-group retraction (`so3_exp`).
2. **Exact $O(3)$-Equivariant Weyl SPD Basis**: Node and edge networks consume only $O(3)$-invariant, energy-scale-invariant scalars to assemble a local rank-4 SPD inverse-Hessian metric $P_{\mathrm{loc},i} \succ 0$ and symmetric anisotropic (axial vs. transverse) edge filter $S_\ell = S_\ell^\top$.
3. **Block Jacobi-Riemannian Whitening ($D^{-1/2}$)**: Uses the exact $O(3)$-equivariant symmetric matrix inverse square root (with $C^\infty$ Daleckii–Krein derivative) to map forces, displacements, translations, and rotations into a single dimensionless $\sqrt{\mathrm{Joule}}$ metric, removing diagonal mass/stiffness conditioning up to $10^6\times$ before inference.
4. **Spectral-Split Smoothed-Aggregation AMG V-Cycle ($P_\theta = P_\theta^\top \succ 0$)**: Shares one tiny parameter set across 3–4 scales via $P_\ell(v) = \epsilon v + P_{\text{diag},\ell}(v) + S_\ell(P_{\text{smooth},\ell}(S_\ell v) + \gamma_{\ell+1} R_\ell^\top P_{\ell+1}(R_\ell S_\ell v))$ using the exact normalized Sheaf smoother $S_\ell = I - \hat{B}^\top M_e \hat{B} \succeq 0.1 I$, eliminating coarse cluster-boundary spikes and overshoot while training Head-1 jointly via dual-spectrum Hutchinson inverse-Hessian matching for both Stage-2 Newton-PCG and IFT adjoint differentiation.
5. **Primal-Dual Contact Feedback**: Feeds active Planar-DAT / CCD truncation residuals $r_{\mathrm{trunc}} = \Delta q_{\mathrm{prop}} - \Delta q_{\mathrm{applied}}$ (strictly gated when inactive) back into the equivariant basis so blocked contacts slide tangentially instead of locking.
6. **Zero External Datasets**: Trained 100% self-supervised on procedural multiphysics curricula (no SMPL / non-commercial mocap dependencies), exporting directly to Industrial Kerf's `.kmdl` v2 SHA-256 capsule format (`F16` / `F32`).

## Model Family

| Tier | Config `(H_node, H_edge, d_mem, L_mg)` | Parameters | FP16 Size |
|---|---|---:|---:|
| `GEODE-Nano` | `(32, 16, 4, 3)` | `3,013` | `5.88 KB` |
| `GEODE-Core` | `(64, 24, 8, 3)` | `8,837` | `17.26 KB` |
| `GEODE-Pro` | `(96, 32, 16, 4)` | `19,054` | `37.21 KB` |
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
