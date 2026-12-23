# GEODE 0006 — 5+2 Operator-Space Foundation Accelerator, Matrix-Free Contact & Mori–Zwanzig Closure

GEODE `0006` is the `+1` learned operator-space accelerator and passive subgrid closure for [Industrial Kerf](https://github.com/imjunseong958-droid/industrial-kerf)'s **`5+2` unified 4D spacetime engine** (`ZeroModel` 5 Exterior-GENERIC Atoms + `GEODE` + `GLINT-Physics`).

Stalled `0005` prototypes (1-cell local CNN coarse energies, inner-Krylov message-passing hooks, and explicit Delassus `C K^{-1} C^T` contact assembly) have been disposed in favor of four mathematically certified components:

1. **Operator-Space Foundation Accelerator (`geode.fm`)**:
   - **Dimensionless Whitening** ($\tilde{K} = D^{-1/2} K D^{-1/2}$, $\operatorname{diag}(\tilde{K}) = I$) ensuring unit- and scale-invariance across 10+ orders of magnitude of stiffness/conductivity.
   - **Discrete Exterior Calculus & Hiptmair–Xu Hodge Auxiliary Preconditioner** ($d_1 d_0 = 0$, $d_2 d_1 = 0$) for `C^1` curl-curl Maxwell operators (`M`).
   - **Transolver-3 Associative Tiled Physics-Attention + Canonical 8-Axiom Prompt** (`T=0x0001`, `D=0x0002`, `P=0x0004`, `W=0x0008`, `E=0x0010`, `S=0x0020`, `M=0x0040`, `R=0x0080`; bitwise OR for coupled Dirac systems) emitting global low-rank basis $V_\theta \in \mathbb{R}^{N\times r}$.
   - **Balanced Neumann–Neumann (BNN) SPD Smoothed Deflation + Grassmann-Drift Amortization**: smooths $V_s = (I - \omega \tilde{K})^{\nu_s} [V_{\text{null}}, V_\theta]$ once per operator and composes with Jacobi, Hiptmair–Xu Hodge, or the residual-free Sheaf V-cycle (`geode.model`) as a strictly SPD preconditioner $M_{\text{BNN}}^{-1}$ reused across timesteps, Newton/contact solves, and IFT adjoints ($K^\top \lambda = \partial \mathcal{L}/\partial u$) with certified raw residual $\le 10^{-6}$.
2. **Matrix-Free Semismooth Newton / Augmented Lagrangian Contact (`geode.contact`)**:
   - Replaces explicit Delassus $C K^{-1} C^\top$ assembly with sparse active-set AL-SSN solving $(K + \rho C_{\mathcal{A}}^\top C_{\mathcal{A}})\Delta u = r$, preserving the exact truth-free Prager–Synge dual energy certificate (`< 1%`) and strict zero penetration.
3. **Mori–Zwanzig Internal-State (`z_c`) + 2-Hop Nonlocal GENERIC Closure (`geode.closure`)**:
   - Positive-definite internal storage $Q_z \succ 0$, skew-symmetric precession $J_z = -J_z^\top$, PSD dissipation $R_z, R_p \succeq 0$, and Gonzalez discrete-gradient implicit midpoint integration guaranteeing exact discrete passivity ($\Delta H \le 0$) on long-horizon nonlinear rollouts.
4. **Unified `.kmdl` v2 (`version = "0006"`) & Zero-Torch Rust/WGSL Mirror (`geode.spec`, `geode.export_rust_mirror`, `geode.kmdl`)**:
   - Single active revision (`GEODE_MODEL_GENERATION = 6`, JSON `manifest.config` with optional `fm_config` / `mz_config`, `fm.*` / `mz.*` tensor namespaces, 16 GPU weight slots, 7 WGSL compute kernels; legacy Stage-1 momentum & `geode_hyper[32]` removed).

## Quick Start

### 1. Local Verification

```bash
pip install -e ".[dev]"
pytest -v tests/test_rust_mirror.py tests/test_contact.py tests/test_geode0006_fm.py tests/test_mori_zwanzig.py tests/test_geode_invariants.py
```

### 2. Sync Industrial Kerf Rust & WGSL Mirror (Zero-Torch)

```bash
python3 -m geode.export_rust_mirror --out-dir ../industrial-kerf/crates/compute/kerf-geode/src/generated
```

### 3. Train Multi-Axiom `GEODE 0006` (`T4 x2` / CPU)

```bash
python3 -m geode.fm.train --tier small --all-axioms --grid-n 16 --steps 300 --out outputs/geode0006
```

On Kaggle, import [notebooks/geode0006_kaggle_t4x2.ipynb](notebooks/geode0006_kaggle_t4x2.ipynb) with **Accelerator: `GPU T4 x2`** and **Internet: `ON`**.
