# GEODE 0006 — 5+2 Operator-Space Foundation Accelerator, Matrix-Free Contact & Mori–Zwanzig Closure

GEODE `0006` is the `+1` learned operator-space accelerator and passive subgrid closure for [GAUGE](https://github.com/imjunseong958-droid/gauge)'s **`5+2` unified 4D spacetime engine** (`ZeroModel` 5 Exterior-GENERIC Atoms + `GEODE` + `GLINT`).

It consists of four mathematically certified components:

1. **Operator-Space Foundation Accelerator (`geode.fm`)**:
   - **Dimensionless Whitening & Canonical 12-Channel Features** ($\tilde{K} = D^{-1/2} K D^{-1/2}$, $\operatorname{diag}(\tilde{K}) = I$) ensuring unit-, scale-, and translation-invariance across 10+ orders of magnitude of stiffness/conductivity, matched byte-for-byte with Rust `gauge-sim`.
   - **Discrete Exterior Calculus & Hiptmair–Xu Hodge Auxiliary Preconditioner** ($d_1 d_0 = 0$, $d_2 d_1 = 0$) for 2D/3D `C^1` curl-curl Maxwell operators (`M`), with sparse PCG fallback on large GPU meshes.
   - **Transolver-3 Associative Tiled Physics-Attention + Canonical 8-Axiom Prompt** (`T=0x0001`, `D=0x0002`, `P=0x0004`, `W=0x0008`, `E=0x0010`, `S=0x0020`, `M=0x0040`, `R=0x0080`; bitwise OR for coupled electro-thermal-elastic `P|D|E` systems) emitting global low-rank basis $V_\theta \in \mathbb{R}^{N\times r}$ (plus optional `fm.warm_head.*` warm-start $u_0$).
   - **Balanced Neumann–Neumann (BNN) SPD Smoothed Deflation + Grassmann-Drift Amortization**: smooths $V_s = (I - \omega \tilde{K})^{\nu_s} [V_{\text{null}}, V_\theta]$ once per operator and composes with Jacobi or Hiptmair–Xu Hodge as a strictly SPD preconditioner $M_{\text{BNN}}^{-1}$ reused across timesteps, Newton/contact solves, and IFT adjoints ($K^\top \lambda = \partial \mathcal{L}/\partial u$) with certified raw residual $\le 10^{-6}$ and isolated `v_null_only` baseline reporting.
2. **Matrix-Free Semismooth Newton / Augmented Lagrangian Contact (`geode.contact`)**:
   - Solves unilateral contact via sparse active-set AL-SSN $(K + \rho C_{\mathcal{A}}^\top C_{\mathcal{A}})\Delta u = r$ with Armijo backtracking, contact-patch $V_{\partial A}$ Ritz augmentation, exact truth-free Prager–Synge dual energy certificates (`< 1%`), and strict zero penetration.
3. **Topology-Agnostic Mori–Zwanzig Internal-State (`z_c`) GENERIC Closure (`geode.closure`)**:
   - Fixed-shape 6-tensor velocity-memory contract (`mz.L_Q_raw`, `mz.A_J`, `mz.L_Rz_raw`, `mz.L_Rp_raw`, `mz.B_z`, `mz.B_z_nbr`, `include_potential=False`) over arbitrary undirected graph adjacency `(src, dst)` with Gonzalez discrete-gradient damped block-Newton implicit midpoint + adaptive substepping guaranteeing exact discrete passivity ($\Delta H \le 0$) even for stiff $\Delta t$.
4. **Pure GEODE 0006 `.gmdl` v2 (`version = "0006"`) & Zero-Torch Rust Mirror (`geode.spec`, `geode.export_rust_mirror`, `geode.gmdl`)**:
   - Single active revision (`GEODE_MODEL_GENERATION = 6`, JSON `manifest.config` with `fm_config` & `mz_config`, pure `0006` capsules carrying `fm.*` + `mz.*`, synced and verified against `gauge` via `export_rust_mirror --check`).

## Quick Start

### 1. Local Verification

```bash
pip install -e ".[dev]"
pytest -v tests/test_rust_mirror.py tests/test_contact.py tests/test_geode0006_fm.py tests/test_mori_zwanzig.py

# Machine-checked Lean 4 proofs & kernel axiom audit (0 sorry, 0 custom axioms)
(cd lean && lake build && lake test)
```

### 2. Sync & Check GAUGE Rust Mirror (Zero-Torch)

```bash
python3 -m geode.export_rust_mirror --out-dir ../gauge/crates/compute/gauge-geode/src/generated
python3 -m geode.export_rust_mirror --check --out-dir ../gauge/crates/compute/gauge-geode/src/generated
```

### 3. Train Multi-Axiom `GEODE 0006` (`T4 x2` / CPU)

```bash
python3 -m geode.fm.train --tier small --all-axioms --grid-n 16 --steps 300 --out outputs/geode0006
```

### 4. Kaggle Console One-Command (`GPU T4 x2`, no `.ipynb` needed)

With **Accelerator: `GPU T4 x2`**, **Internet: `ON`**, and a read-only GitHub token in **Add-ons → Secrets → `GITHUB_TOKEN`**, run one line directly in a Kaggle code cell or IPython Console:

```bash
!python3 -c 'import os,urllib.request as u;t=(os.getenv("GITHUB_TOKEN") or __import__("kaggle_secrets").UserSecretsClient().get_secret("GITHUB_TOKEN")).strip();exec(u.urlopen(u.Request("https://raw.githubusercontent.com/imjunseong958-droid/geode/main/kaggle_run.py",headers={"Authorization":f"Bearer {t}"})).read())'
```

Or from a Kaggle Bash Terminal (`GITHUB_TOKEN` exported):

```bash
curl -fsSL -H "Authorization: Bearer $GITHUB_TOKEN" https://raw.githubusercontent.com/imjunseong958-droid/geode/main/kaggle_run.py | python3 -
```

Pass any flags directly at the end (for example `--branch <pr-branch> --preset kaggle-fast --tiers small:200,medium:300`). Once installed in the session, re-run directly with `geode kaggle [options]` (or `python -m geode.kaggle [options]`). It runs invariant tests, trains the 8-axiom scaling ladder (`S -> M -> L`) across both T4 GPUs via DDP, runs zero-shot transfer & AL-SSN contact benchmarks, certifies Mori–Zwanzig passivity, exports pure GEODE `0006` `.gmdl` capsules (`fm.* + mz.*`), and writes `kaggle_summary.json` under `/kaggle/working/geode`.
