"""Unified Kaggle console runner for GEODE 0006 (`geode kaggle` / `python -m geode.kaggle`).

Replaces `notebooks/geode0006_kaggle_t4x2.ipynb` with a direct console CLI implementing
the shared `glint` / `geode` / `bloch` Kaggle spec:
  1. Run GEODE 0006 invariant tests (contact, FM, Mori-Zwanzig, Rust mirror).
  2. Train the multi-axiom scaling ladder (`S -> M -> L`) on all available GPUs
     (auto `torch.distributed.run` DDP on 2x T4).
  3. Benchmark zero-shot cross-axiom (`P+D+M -> E` & coupled `P|D|E`), 2x resolution
     (`16 -> 32`), 3D Poisson transfer, and amortized 8-RHS / IFT adjoint cache reuse.
  4. Benchmark Matrix-Free AL-SSN contact (zero crossings, certified Prager-Synge dual
     bound <= 1%).
  5. Train topology-agnostic Mori-Zwanzig GENERIC passive closure (strict Delta H <= 0),
     export & verify pure GEODE 0006 `.gmdl` (`fm.* + mz.*`), and emit `kaggle_summary.json`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

DEFAULT_TIERS: dict[str, int] = {"small": 300, "medium": 400, "large": 500}
INVARIANT_TESTS: tuple[str, ...] = (
    "tests/test_rust_mirror.py",
    "tests/test_contact.py",
    "tests/test_geode0006_fm.py",
    "tests/test_mori_zwanzig.py",
)

PRESETS: dict[str, dict[str, Any]] = {
    "kaggle": {
        "tiers": (("small", 300), ("medium", 400), ("large", 500)),
        "all_axioms": True,
        "grid_n": 16,
        "train_per_axiom": 24,
        "eval_per_axiom": 6,
        "lr": 3e-3,
        "zeroshot_steps": 200,
        "zeroshot_per_axiom": 12,
        "zeroshot_grid_n": 16,
        "zeroshot_coupled_n": 12,
        "zeroshot_res2x_n": 32,
        "zeroshot_3d_n": 8,
        "zeroshot_eval_counts": (4, 3, 4, 3),
        "zeroshot_rhs": 8,
        "contact_grid_n": 6,
        "contact_layers": 2,
        "contact_steps": 20,
        "mz_train_steps": 30,
        "mz_rollout_steps": 500,
        "mz_nodes": 8,
        "mz_dt": 0.05,
    },
    "kaggle-fast": {
        "tiers": (("small", 120),),
        "all_axioms": True,
        "grid_n": 16,
        "train_per_axiom": 12,
        "eval_per_axiom": 4,
        "lr": 3e-3,
        "zeroshot_steps": 80,
        "zeroshot_per_axiom": 8,
        "zeroshot_grid_n": 14,
        "zeroshot_coupled_n": 10,
        "zeroshot_res2x_n": 24,
        "zeroshot_3d_n": 6,
        "zeroshot_eval_counts": (3, 2, 3, 2),
        "zeroshot_rhs": 4,
        "contact_grid_n": 5,
        "contact_layers": 2,
        "contact_steps": 10,
        "mz_train_steps": 15,
        "mz_rollout_steps": 200,
        "mz_nodes": 8,
        "mz_dt": 0.05,
    },
    "smoke": {
        "tiers": (("small", 4),),
        "all_axioms": False,
        "grid_n": 6,
        "train_per_axiom": 1,
        "eval_per_axiom": 1,
        "lr": 3e-3,
        "zeroshot_steps": 4,
        "zeroshot_per_axiom": 1,
        "zeroshot_grid_n": 6,
        "zeroshot_coupled_n": 6,
        "zeroshot_res2x_n": 8,
        "zeroshot_3d_n": 4,
        "zeroshot_eval_counts": (1, 1, 1, 1),
        "zeroshot_rhs": 2,
        "contact_grid_n": 4,
        "contact_layers": 2,
        "contact_steps": 2,
        "mz_train_steps": 4,
        "mz_rollout_steps": 10,
        "mz_nodes": 6,
        "mz_dt": 0.05,
    },
}


def is_kaggle() -> bool:
    return Path("/kaggle/working").exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def default_out_dir() -> Path:
    return Path("/kaggle/working/geode") if is_kaggle() else Path("outputs/geode")


def parse_tiers(spec: str, steps_override: int | None = None) -> tuple[tuple[str, int], ...]:
    """Parse `small,medium,large` or `small:300,medium:400` into `(tier, steps)` pairs."""
    out: list[tuple[str, int]] = []
    for raw in spec.split(","):
        item = raw.strip()
        if not item:
            continue
        if ":" in item:
            tier, raw_steps = item.split(":", 1)
            tier = tier.strip().lower()
            steps = int(raw_steps.strip())
        else:
            tier = item.lower()
            steps = DEFAULT_TIERS.get(tier, 300)
        if tier not in ("small", "medium", "large"):
            raise ValueError(f"Unknown GEODE tier {tier!r}; expected small, medium, or large")
        if steps_override is not None:
            steps = int(steps_override)
        if steps <= 0:
            raise ValueError(f"Steps for tier {tier!r} must be > 0, got {steps}")
        out.append((tier, steps))
    if not out:
        raise ValueError("--tiers must specify at least one tier")
    return tuple(out)


def _run_stream(command: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    with subprocess.Popen(
        [str(part) for part in command],
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
    if proc.returncode:
        raise RuntimeError(f"{command[0]} failed with exit code {proc.returncode}")


def _resolve_device(device_arg: str) -> tuple[str, int, list[str]]:
    import torch

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
    if device_arg == "auto":
        return ("cuda" if gpu_count > 0 else "cpu"), gpu_count, gpu_names
    return device_arg, (gpu_count if device_arg == "cuda" else 0), gpu_names


def _find_repo_root() -> Path | None:
    cand = Path(__file__).resolve().parents[1]
    if (cand / "tests").is_dir():
        return cand
    if (Path.cwd() / "tests").is_dir():
        return Path.cwd().resolve()
    return None


def _run_invariant_tests() -> dict[str, Any]:
    repo_root = _find_repo_root()
    if repo_root is None:
        print("[geode:kaggle] tests/ not found alongside install; skipping pytest invariants", flush=True)
        return {"ran": False}
    existing = [t for t in INVARIANT_TESTS if (repo_root / t).is_file()]
    if not existing:
        return {"ran": False}
    t0 = time.perf_counter()
    _run_stream([sys.executable, "-m", "pytest", "-v", "--tb=short", *existing], cwd=repo_root)
    return {"ran": True, "files": existing, "wall_seconds": round(time.perf_counter() - t0, 2)}


def _run_scaling_ladder(
    tiers: tuple[tuple[str, int], ...],
    *,
    all_axioms: bool,
    grid_n: int,
    train_per_axiom: int,
    eval_per_axiom: int,
    lr: float,
    out_dir: Path,
    device: str,
    gpus: int,
    use_ddp: bool,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for tier, steps in tiers:
        base_args = [
            "-m",
            "geode.fm.train",
            "--tier",
            tier,
            "--grid-n",
            str(grid_n),
            "--train-per-axiom",
            str(train_per_axiom),
            "--eval-per-axiom",
            str(eval_per_axiom),
            "--steps",
            str(steps),
            "--lr",
            str(lr),
            "--out",
            str(out_dir),
        ]
        if all_axioms:
            base_args.append("--all-axioms")

        if use_ddp and device == "cuda" and gpus >= 2:
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={gpus}",
                *base_args,
            ]
            env = {**os.environ, "NCCL_IB_DISABLE": os.environ.get("NCCL_IB_DISABLE", "1")}
        else:
            cmd = [sys.executable, "-u", *base_args]
            env = os.environ.copy()
            if device == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = ""

        _run_stream(cmd, env=env)
        rep = json.loads((out_dir / f"geode0006_fm_{tier}.json").read_text(encoding="utf-8"))
        results[tier] = rep

    print("=== GEODE 0006 Scaling Summary (isolated vs v_null_only) ===", flush=True)
    for tier, rep in results.items():
        print(
            f"  {tier:6s} | params={rep['params']:7,d} | "
            f"ID={rep['id']['mean_iter_speedup']:.2f}x (vs V_null={rep['id']['mean_learned_speedup_vs_v_null']:.2f}x) | "
            f"OOD={rep['ood']['mean_iter_speedup']:.2f}x (vs V_null={rep['ood']['mean_learned_speedup_vs_v_null']:.2f}x) | "
            f"max_res={rep['ood']['max_certified_residual']:.2e} | gmdl={rep['gmdl']['total_bytes']/1024:.1f} KB",
            flush=True,
        )
    return results


def _run_zeroshot_and_amortized(cfg: dict[str, Any], *, device: str, seed: int) -> tuple[Any, dict[str, Any]]:
    import torch

    from geode.fm import (
        AmortizedDeflationCache,
        BnnDeflatedOperator,
        certified_deflated_pcg,
        extract_dimensionless_node_features,
        generate_axiom_problem,
        generate_multi_axiom_dataset,
    )
    from geode.fm.train import evaluate_fm_problems, train_geode_fm
    from geode.spec import AXIOM_DIFFUSION, AXIOM_ELASTICITY, AXIOM_MAXWELL, AXIOM_POISSON, GeodeFMConfig

    dev = torch.device("cuda:0" if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    pdm_train = generate_multi_axiom_dataset(
        (AXIOM_POISSON, AXIOM_DIFFUSION, AXIOM_MAXWELL),
        per_axiom=int(cfg["zeroshot_per_axiom"]),
        grid_n=int(cfg["zeroshot_grid_n"]),
        seed=seed + 100,
    )
    fm_zs, _ = train_geode_fm(
        GeodeFMConfig.small(),
        pdm_train,
        steps=int(cfg["zeroshot_steps"]),
        lr=float(cfg["lr"]),
        seed=seed,
        device=dev,
    )

    n_e, n_pde, n_res, n_3d = cfg["zeroshot_eval_counts"]
    eval_e_zs = [
        generate_axiom_problem(AXIOM_ELASTICITY, grid_n=int(cfg["zeroshot_grid_n"]), seed=8000 + k, ood=True)
        for k in range(n_e)
    ]
    eval_pde_zs = [
        generate_axiom_problem(
            AXIOM_POISSON | AXIOM_DIFFUSION | AXIOM_ELASTICITY,
            grid_n=int(cfg["zeroshot_coupled_n"]),
            seed=8500 + k,
            ood=True,
        )
        for k in range(n_pde)
    ]
    eval_res2x = [
        generate_axiom_problem(AXIOM_POISSON, grid_n=int(cfg["zeroshot_res2x_n"]), seed=9000 + k, ood=True)
        for k in range(n_res)
    ]
    eval_3d = [
        generate_axiom_problem(AXIOM_POISSON, grid_n=int(cfg["zeroshot_3d_n"]), seed=9500 + k, ood=True, dim=3)
        for k in range(n_3d)
    ]

    suites: dict[str, Any] = {}
    for label, probs in (
        ("Zero-Shot E (2D OOD)", eval_e_zs),
        ("Zero-Shot Coupled P|D|E (2D OOD)", eval_pde_zs),
        ("Zero-Shot Res 2x (OOD)", eval_res2x),
        ("Zero-Shot 3D Poisson (OOD)", eval_3d),
    ):
        rep = evaluate_fm_problems(fm_zs, probs, tol=1e-6, device=dev)
        suites[label] = rep
        print(
            f"{label:34s} | vs base={rep['mean_iter_speedup']:.2f}x | "
            f"vs V_null={rep['mean_learned_speedup_vs_v_null']:.2f}x | "
            f"max_res={rep['max_certified_residual']:.2e}",
            flush=True,
        )

    prob0 = eval_e_zs[0]
    cache = AmortizedDeflationCache(drift_tol=fm_zs.cfg.grassmann_drift_tol)
    feats0 = extract_dimensionless_node_features(
        prob0.whitened, prob0.coords, prob0.free_mask, prob0.cochain_grade
    ).to(dev)
    rhs_count = int(cfg["zeroshot_rhs"])
    torch.manual_seed(seed + 404)
    for _ in range(rhs_count):
        rhs_k = torch.randn_like(prob0.rhs)
        basis = cache.get_or_build(
            "chip_op",
            prob0.whitened,
            lambda: fm_zs(feats0, prob0.axiom_mask).detach().to(prob0.whitened.device),
            V_null=prob0.V_null,
        )
        res = certified_deflated_pcg(prob0.whitened, rhs_k, BnnDeflatedOperator(basis), tol=1e-6)
        assert res.converged and res.rel_residual <= 1e-6
    print(
        f"Amortized {rhs_count}-RHS / IFT Adjoint reuse: fm_evals={cache.fm_evals}, cache_hits={cache.cache_hits}",
        flush=True,
    )
    return fm_zs, {
        "suites": suites,
        "amortized": {"rhs_count": rhs_count, "fm_evals": cache.fm_evals, "cache_hits": cache.cache_hits},
    }


def _run_contact_benchmark(cfg: dict[str, Any], *, seed: int) -> dict[str, Any]:
    import torch

    from geode.contact import DOUBLE, MatrixFreeALSSN, Skin, fall, make_cloth_scene

    scene, state = make_cloth_scene(
        grid_n=int(cfg["contact_grid_n"]),
        layers=int(cfg["contact_layers"]),
        stiffness_mu=200.0,
        stiffness_lam=500.0,
        pin_corners=False,
    )
    torch.manual_seed(seed + 1)
    x0 = state.x.double()
    x0[:, 1] += 0.004 * torch.randn(len(x0), dtype=DOUBLE)
    state = dataclasses.replace(state, x=x0)
    skin = Skin.of(scene)
    solver = MatrixFreeALSSN()

    t0 = time.perf_counter()
    max_rel_bound, total_crossings, touched_steps = 0.0, 0, 0
    steps = int(cfg["contact_steps"])
    for new_st, last in fall(scene, state, steps=steps, solver=solver):
        total_crossings += skin.crossings(new_st.x)
        max_rel_bound = max(max_rel_bound, last.held.bound / max(1e-12, last.held.free))
        touched_steps += int((last.held.push > 0).any())
    dt_contact = time.perf_counter() - t0
    print(
        f"Matrix-Free AL-SSN Contact ({steps} steps): {dt_contact:.2f}s | "
        f"crossings={total_crossings} | max_dual_bound={max_rel_bound:.4%} | contact_steps={touched_steps}",
        flush=True,
    )
    assert total_crossings == 0 and max_rel_bound <= 0.0101
    return {
        "steps": steps,
        "wall_seconds": round(dt_contact, 3),
        "crossings": int(total_crossings),
        "max_rel_bound": float(max_rel_bound),
        "contact_steps": int(touched_steps),
    }


def _load_fm_from_gmdl(gmdl_path: Path) -> Any:
    import numpy as np
    import torch

    from geode.fm import GeodeFM
    from geode.gmdl import verify_and_read_gmdl
    from geode.spec import GeodeFMConfig

    manifest, tensors, _ = verify_and_read_gmdl(gmdl_path)
    fm_cfg = GeodeFMConfig(**manifest["config"]["fm_config"])
    fm_model = GeodeFM(fm_cfg)
    sd = {
        k.removeprefix("fm."): torch.from_numpy(v.astype(np.float32))
        for k, v in tensors.items()
        if k.startswith("fm.")
    }
    fm_model.load_state_dict(sd, strict=True)
    return fm_model.eval()


def _run_mz_and_pure_export(
    cfg: dict[str, Any],
    *,
    fm_model: Any,
    out_dir: Path,
    seed: int,
) -> dict[str, Any]:
    import torch

    from geode.closure import MoriZwanzigClosure, MoriZwanzigState, rollout_passive
    from geode.gmdl import export_geode_to_gmdl, verify_and_read_gmdl
    from geode.spec import GEODE_MZ_TENSOR_NAMES, MoriZwanzigConfig

    torch.manual_seed(seed)
    mz_cfg = MoriZwanzigConfig.default_closure()
    mz_model = MoriZwanzigClosure(mz_cfg, include_potential=True).double()
    opt_mz = torch.optim.Adam(mz_model.parameters(), lr=2e-2)
    n_c = int(cfg["mz_nodes"])
    dt_mz = float(cfg["mz_dt"])
    x_grid = torch.linspace(0.0, 1.0, n_c, dtype=torch.float64)
    q_init = (0.35 * torch.sin(torch.pi * x_grid)).unsqueeze(-1)
    p_init = (0.15 * torch.sin(2.0 * torch.pi * x_grid)).unsqueeze(-1)

    for _ in range(int(cfg["mz_train_steps"])):
        opt_mz.zero_grad(set_to_none=True)
        st = MoriZwanzigState(q=q_init, p=p_init, z=torch.zeros(n_c, mz_cfg.internal_dim, dtype=torch.float64))
        st1 = mz_model.step_passive(st, dt=dt_mz, fixed_point_iters=4)
        loss_mz = (st1.q - q_init).square().mean() + 0.01 * st1.z.square().mean()
        loss_mz.backward()
        opt_mz.step()

    mz_model.eval()
    rollout_steps = int(cfg["mz_rollout_steps"])
    with torch.no_grad():
        st0 = MoriZwanzigState(q=q_init, p=p_init, z=torch.zeros(n_c, mz_cfg.internal_dim, dtype=torch.float64))
        _, energies = rollout_passive(mz_model, st0, steps=rollout_steps, dt=dt_mz)
        max_dh = float((energies[1:] - energies[:-1]).max())
    print(
        f"Mori-Zwanzig {rollout_steps}-step rollout: E0={float(energies[0]):.5f} -> "
        f"E{rollout_steps}={float(energies[-1]):.5f} | max(Delta H)={max_dh:.2e}",
        flush=True,
    )
    assert max_dh <= 1e-10

    pure_gmdl_path = out_dir / "geode0006_pure_fm_mz.gmdl"
    meta = export_geode_to_gmdl(
        pure_gmdl_path,
        fm_model=fm_model.cpu(),
        mz_model=mz_model.float().cpu(),
        model_id="gauge.geode.0006.pure",
        dtype="f16",
    )
    manifest, tensors, sha = verify_and_read_gmdl(pure_gmdl_path)
    assert manifest["version"] == "0006"
    assert manifest["metadata"]["domain_partition"] == "5+2 (ZeroModel Exterior-GENERIC + GEODE + GLINT)"
    assert manifest["metadata"]["has_fm"] == "1"
    assert manifest["metadata"]["has_mz"] == "1"
    assert sorted(k for k in tensors if k.startswith("mz.")) == sorted(GEODE_MZ_TENSOR_NAMES)
    print(
        f"Exported pure GEODE 0006 .gmdl -> {pure_gmdl_path} "
        f"({meta['total_bytes']/1024:.1f} KB, sha256={sha[:16]}...)",
        flush=True,
    )
    return {
        "rollout_steps": rollout_steps,
        "e0": float(energies[0]),
        "e_final": float(energies[-1]),
        "max_delta_h": max_dh,
        "pure_gmdl_path": str(pure_gmdl_path),
        "total_bytes": int(meta["total_bytes"]),
        "sha256": sha,
    }


def run_kaggle(
    *,
    preset: str = "kaggle",
    out_dir: Path | None = None,
    tiers: tuple[tuple[str, int], ...] | None = None,
    all_axioms: bool | None = None,
    grid_n: int | None = None,
    train_per_axiom: int | None = None,
    eval_per_axiom: int | None = None,
    lr: float | None = None,
    device: str = "auto",
    no_ddp: bool = False,
    seed: int = 0,
    skip_tests: bool = False,
    skip_bench: bool = False,
    skip_mz: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run the end-to-end GEODE 0006 Kaggle console pipeline and return the summary dict."""
    t0 = time.perf_counter()
    cfg = dict(PRESETS[preset])
    resolved_tiers = tiers if tiers is not None else tuple(cfg["tiers"])
    resolved_all_axioms = bool(cfg["all_axioms"] if all_axioms is None else all_axioms)
    resolved_grid_n = int(grid_n if grid_n is not None else cfg["grid_n"])
    resolved_train_per = int(train_per_axiom if train_per_axiom is not None else cfg["train_per_axiom"])
    resolved_eval_per = int(eval_per_axiom if eval_per_axiom is not None else cfg["eval_per_axiom"])
    resolved_lr = float(lr if lr is not None else cfg["lr"])
    resolved_out = (out_dir if out_dir is not None else default_out_dir()).resolve()

    resolved_device, gpus, gpu_names = _resolve_device(device)
    use_ddp = (not no_ddp) and resolved_device == "cuda" and gpus >= 2

    print(
        f"[geode:kaggle:{preset}] device={resolved_device} gpus={gpus} ({', '.join(gpu_names) or 'CPU'}) "
        f"ddp={use_ddp} tiers={list(resolved_tiers)} all_axioms={resolved_all_axioms} grid_n={resolved_grid_n}",
        flush=True,
    )

    summary: dict[str, Any] = {
        "repo": "geode",
        "preset": preset,
        "device": resolved_device,
        "gpus": gpus,
        "ddp": use_ddp,
        "out_dir": str(resolved_out),
        "dry_run": dry_run,
        "config": {
            "tiers": [[t, s] for t, s in resolved_tiers],
            "all_axioms": resolved_all_axioms,
            "grid_n": resolved_grid_n,
            "train_per_axiom": resolved_train_per,
            "eval_per_axiom": resolved_eval_per,
            "lr": resolved_lr,
            "seed": seed,
        },
        "artifacts": {},
        "results": {},
    }

    if dry_run:
        summary["wall_seconds"] = round(time.perf_counter() - t0, 3)
        print(json.dumps(summary, indent=2), flush=True)
        return summary

    resolved_out.mkdir(parents=True, exist_ok=True)

    if not skip_tests:
        summary["results"]["invariants"] = _run_invariant_tests()

    scaling = _run_scaling_ladder(
        resolved_tiers,
        all_axioms=resolved_all_axioms,
        grid_n=resolved_grid_n,
        train_per_axiom=resolved_train_per,
        eval_per_axiom=resolved_eval_per,
        lr=resolved_lr,
        out_dir=resolved_out,
        device=resolved_device,
        gpus=gpus,
        use_ddp=use_ddp,
    )
    summary["results"]["scaling"] = scaling
    for tier, _ in resolved_tiers:
        summary["artifacts"][f"fm_{tier}_gmdl"] = str(resolved_out / f"geode0006_fm_{tier}.gmdl")
        summary["artifacts"][f"fm_{tier}_json"] = str(resolved_out / f"geode0006_fm_{tier}.json")

    fm_for_pure = None
    if not skip_bench:
        fm_for_pure, zs_report = _run_zeroshot_and_amortized(cfg, device=resolved_device, seed=seed)
        summary["results"]["zeroshot"] = zs_report
        summary["results"]["contact"] = _run_contact_benchmark(cfg, seed=seed)

    if not skip_mz:
        if fm_for_pure is None:
            first_tier = resolved_tiers[0][0]
            fm_for_pure = _load_fm_from_gmdl(resolved_out / f"geode0006_fm_{first_tier}.gmdl")
        mz_report = _run_mz_and_pure_export(cfg, fm_model=fm_for_pure, out_dir=resolved_out, seed=seed)
        summary["results"]["mori_zwanzig"] = mz_report
        summary["artifacts"]["pure_fm_mz_gmdl"] = mz_report["pure_gmdl_path"]

    summary["wall_seconds"] = round(time.perf_counter() - t0, 3)
    summary_path = resolved_out / "kaggle_summary.json"
    summary["artifacts"]["summary_json"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[geode:kaggle:{preset}] done in {summary['wall_seconds']:.1f}s -> {summary_path}", flush=True)
    return summary


def add_kaggle_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preset", choices=tuple(PRESETS.keys()), default="kaggle", help="Run preset")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: /kaggle/working/geode on Kaggle else outputs/geode)",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--tiers",
        default=None,
        help="Comma-separated tier list (`small,medium,large` or `small:300,medium:400`)",
    )
    parser.add_argument("--steps", type=int, default=None, help="Override training steps for every selected tier")
    parser.add_argument("--grid-n", type=int, default=None, help="Grid resolution N for multi-axiom ladder")
    parser.add_argument("--train-per-axiom", type=int, default=None)
    parser.add_argument("--eval-per-axiom", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-all-axioms", action="store_true", help="Train 4 core axioms instead of all 8")
    parser.add_argument("--no-ddp", action="store_true", help="Disable multi-GPU torchrun DDP")
    parser.add_argument("--skip-tests", action="store_true", help="Skip pre-flight pytest invariant suite")
    parser.add_argument("--skip-bench", action="store_true", help="Skip zero-shot transfer & AL-SSN contact benchmarks")
    parser.add_argument("--skip-mz", action="store_true", help="Skip Mori-Zwanzig closure & pure fm+mz .gmdl export")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved plan without running training/tests")


def run_from_args(args: argparse.Namespace) -> int:
    if args.tiers:
        tiers = parse_tiers(args.tiers, steps_override=args.steps)
    elif args.steps is not None:
        tiers = tuple((tier, int(args.steps)) for tier, _ in PRESETS[args.preset]["tiers"])
    else:
        tiers = None

    run_kaggle(
        preset=args.preset,
        out_dir=args.out_dir,
        tiers=tiers,
        all_axioms=False if args.no_all_axioms else None,
        grid_n=args.grid_n,
        train_per_axiom=args.train_per_axiom,
        eval_per_axiom=args.eval_per_axiom,
        lr=args.lr,
        device=args.device,
        no_ddp=bool(args.no_ddp),
        seed=args.seed,
        skip_tests=bool(args.skip_tests),
        skip_bench=bool(args.skip_bench),
        skip_mz=bool(args.skip_mz),
        dry_run=bool(args.dry_run),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="geode kaggle",
        description="Unified GEODE 0006 Kaggle console runner (invariants + DDP ladder + zero-shot + contact + MZ .gmdl).",
    )
    add_kaggle_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_from_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
