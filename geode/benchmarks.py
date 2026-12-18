"""Commercial-Grade 7-Benchmark Torture Suite & 6-Item Paper Ablation Runner for GEODE."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch

from geode.baselines import (
    SolveReport,
    VanillaNedoBaseline,
    solve_block_jacobi_vbd,
    solve_geode,
    solve_ift_adjoint,
    solve_lbfgs,
    solve_newton_pcg,
    solve_vanilla_nedo,
)
from geode.model import GeodeConfig, GeodeSolver
from geode.physics import (
    make_cloth_scene,
    make_cosserat_rod_scene,
    make_coupled_multiphysics_scene,
    make_fluid_buoyancy_scene,
    make_rigid_stack_and_fracture_scene,
    make_tet_softbody_scene,
)
from geode.train import TrainConfig, train_geode


@dataclass
class BenchRow:
    benchmark: str
    method: str
    params: int
    fp16_kb: float
    iters: int
    wall_ms: float
    init_energy: float
    final_energy: float
    final_grad_norm: float
    whitened_grad_norm: float
    penetrations: int


def _row(bench: str, method: str, params: int, rep: SolveReport) -> BenchRow:
    return BenchRow(
        benchmark=bench,
        method=method,
        params=params,
        fp16_kb=round(params * 2 / 1024.0, 2),
        iters=rep.iterations,
        wall_ms=round(rep.wall_ms, 2),
        init_energy=round(rep.initial_energy, 5),
        final_energy=round(rep.final_energy, 5),
        final_grad_norm=float(f"{rep.final_grad_norm:.3e}"),
        whitened_grad_norm=float(f"{rep.whitened_grad_norm:.3e}"),
        penetrations=rep.penetrations,
    )


def build_commercial_suite(
    device: str | torch.device = "cpu",
    scale: str = "fast",
) -> list[tuple[str, tuple]]:
    """Construct the 8 forward multiphysics torture benchmarks (Bench 7 is IFT differentiability).

    Covers Cloth, Volumetric Tet FEM, SE(3) Rigid+Fracture, Rigid<->Cloth Dirac Ports,
    Cosserat Rods on SO(3), and Variational Implicit Near-Incompressible Fluid + Buoyancy!
    """
    cloth_n = 8 if scale == "fast" else 24
    hi_n = 12 if scale == "fast" else 48
    tet_nx = 5 if scale == "fast" else 12
    blocks = 6 if scale == "fast" else 16

    # B1: Active multi-layer cloth slamming obliquely onto rigid sphere (fires Planar-DAT, friction & VT contact!)
    b1_scene, b1_state = make_cloth_scene(
        grid_n=cloth_n,
        layers=2,
        stiffness_mu=150.0,
        stiffness_lam=450.0,
        bending_k=0.03,
        with_sphere=True,
        device=device,
    )
    verts_per_b1 = (cloth_n + 1) * (cloth_n + 1)
    b1_state.x[:, 1] -= 0.045  # layer 0 at y=0.505 (5 mm above sphere top y=0.50, 0 initial penetration)
    b1_state.x[verts_per_b1:, 1] -= 0.020  # layer 1 at y=0.530 (25 mm above layer 0, active VT barrier)
    b1_state.x_prev.copy_(b1_state.x)
    b1_free = b1_scene.free_mask.unsqueeze(-1).to(b1_state.x.dtype)
    b1_vel = torch.tensor([1.0, -2.2, 0.5], dtype=b1_state.x.dtype, device=b1_state.x.device)
    b1_scene.x_tilde = b1_state.x + b1_free * (
        b1_scene.dt * b1_vel + (b1_scene.dt * b1_scene.dt) * b1_scene.gravity
    )

    # B2: High-res cloth actively draping onto sphere (tests global low-freq SA-AMG scaling across 2,401 verts!)
    b2_scene, b2_state = make_cloth_scene(
        grid_n=hi_n,
        layers=1,
        stiffness_mu=200.0,
        stiffness_lam=600.0,
        bending_k=0.02,
        with_sphere=True,
        device=device,
    )
    b2_state.x[:, 1] -= 0.040  # y=0.510 (10 mm above sphere top, 0 initial penetration)
    b2_state.x_prev.copy_(b2_state.x)
    b2_free = b2_scene.free_mask.unsqueeze(-1).to(b2_state.x.dtype)
    b2_vel = torch.tensor([0.4, -1.6, 0.0], dtype=b2_state.x.dtype, device=b2_state.x.device)
    b2_scene.x_tilde = b2_state.x + b2_free * (
        b2_scene.dt * b2_vel + (b2_scene.dt * b2_scene.dt) * b2_scene.gravity
    )

    return [
        ("B1_MultiLayer_Cloth_Contact", (b1_scene, b1_state)),
        ("B2_HighRes_Scaling", (b2_scene, b2_state)),
        (
            "B3_Stiffness1e5_Mass1e4_Tet",
            make_tet_softbody_scene(
                nx=tet_nx, ny=2, nz=2, mu=300.0, lam=900.0,
                stiffness_contrast=1.0e5, mass_contrast=1.0e4, device=device,
            ),
        ),
        (
            "B4_Flattened_Recovery_Tet",
            make_tet_softbody_scene(
                nx=4, ny=2, nz=2, mu=400.0, lam=1200.0,
                flattened_init=True, device=device,
            ),
        ),
        (
            "B5_SE3_RigidTower_Fracture",
            make_rigid_stack_and_fracture_scene(
                num_blocks=blocks, glued=True, mass_ratio=100.0, glue_k=5.0e4, device=device,
            ),
        ),
        (
            "B6_Coupled_RigidCloth_Dirac",
            make_coupled_multiphysics_scene(
                cloth_n=cloth_n, rigid_mass=50.0, port_k=3.0e3, device=device,
            ),
        ),
        (
            "B6b_Cosserat_Rod_Darboux",
            make_cosserat_rod_scene(num_pts=14 if scale == "fast" else 40, device=device),
        ),
        (
            "B8_Implicit_Fluid_Buoyancy",
            make_fluid_buoyancy_scene(
                nx=4 if scale == "fast" else 6,
                ny=4 if scale == "fast" else 5,
                nz=4 if scale == "fast" else 6,
                fluid_kappa=8.0e3,
                fluid_visc=0.06,
                rigid_mass=2.5,
                with_rigid_ball=True,
                device=device,
            ),
        ),
    ]


def run_benchmark_suite(
    geode_solver: GeodeSolver,
    nedo_baseline: Optional[VanillaNedoBaseline] = None,
    device: str | torch.device = "cpu",
    scale: str = "fast",
    iters: int = 10,
    out_json: Optional[str | Path] = None,
) -> dict:
    """Run all 8 commercial benchmarks comparing GEODE, GEODE+Stage2, NeDO, VBD, L-BFGS, Newton-PCG."""
    geode_solver.to(device).eval()
    if nedo_baseline is not None:
        nedo_baseline.to(device).eval()

    suite = build_commercial_suite(device=device, scale=scale)
    rows: list[BenchRow] = []

    for name, (scene, state0) in suite:
        rows.append(_row(name, "VBD/BlockJacobi", 0, solve_block_jacobi_vbd(scene, state0, iters=iters)))
        rows.append(_row(name, "L-BFGS", 0, solve_lbfgs(scene, state0, iters=iters)))
        rows.append(_row(name, "Newton-PCG", 0, solve_newton_pcg(scene, state0, iters=max(4, iters // 2))))
        if nedo_baseline is not None:
            rows.append(
                _row(
                    name,
                    "VanillaNeDO(flat)",
                    nedo_baseline.num_parameters(),
                    solve_vanilla_nedo(nedo_baseline, scene, state0, iters=iters),
                )
            )
        rows.append(
            _row(
                name,
                "GEODE(Stage1)",
                geode_solver.num_parameters(),
                solve_geode(geode_solver, scene, state0, iters=iters, polish_newton_pcg_steps=0),
            )
        )
        rows.append(
            _row(
                name,
                "GEODE(Stg1+2_PCG)",
                geode_solver.num_parameters(),
                solve_geode(geode_solver, scene, state0, iters=max(4, iters - 2), polish_newton_pcg_steps=2),
            )
        )

    # Bench 7: Differentiability / IFT Adjoint Backward-Pass Acceleration
    scene_ift, st0_ift = make_coupled_multiphysics_scene(
        cloth_n=12 if scale == "paper" else 8, rigid_mass=20.0, device=device
    )
    rep_star = solve_geode(geode_solver, scene_ift, st0_ift, iters=8, polish_newton_pcg_steps=2)
    dloss_dq = torch.zeros_like(rep_star.state.x)
    dloss_dq[scene_ift.free_mask, 1] = 1.0  # Loss = sum of vertical positions

    t_j = time.perf_counter()
    w_jac, it_jac, res_jac = solve_ift_adjoint(
        scene_ift, rep_star.state, dloss_dq, precond_op=None, max_cg_iters=200
    )
    ms_jac = (time.perf_counter() - t_j) * 1e3

    t_g = time.perf_counter()
    w_geo, it_geo, res_geo = solve_ift_adjoint(
        scene_ift, rep_star.state, dloss_dq, precond_op=rep_star.last_op, max_cg_iters=200
    )
    ms_geo = (time.perf_counter() - t_g) * 1e3

    cos_sim = float(
        (
            (w_jac * w_geo).sum()
            / (torch.linalg.norm(w_jac).clamp_min(1e-12) * torch.linalg.norm(w_geo).clamp_min(1e-12))
        ).item()
    )
    ift_report = {
        "jacobi_cg_iters": it_jac,
        "jacobi_ms": round(ms_jac, 2),
        "jacobi_res": float(f"{res_jac:.3e}"),
        "geode_spd_cg_iters": it_geo,
        "geode_spd_ms": round(ms_geo, 2),
        "geode_spd_res": float(f"{res_geo:.3e}"),
        "cg_iter_speedup": round(it_jac / max(it_geo, 1), 2),
        "adjoint_cosine_similarity": round(cos_sim, 6),
    }

    payload = {
        "scale": scale,
        "iters": iters,
        "geode_params": geode_solver.num_parameters(),
        "geode_fp16_kb": round(geode_solver.footprint_bytes_fp16() / 1024.0, 2),
        "rows": [asdict(r) for r in rows],
        "B7_IFT_Adjoint": ift_report,
    }
    if out_json is not None:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_ablation_study(
    train_steps: int = 200,
    device: str = "cpu",
    eval_iters: int = 10,
) -> list[dict]:
    """Run the 7-item paper ablation study quantifying each mathematical component's gain."""
    variants = [
        ("GEODE-Core v3 (Full)", GeodeConfig.core()),
        ("w/o Multigrid AMG", GeodeConfig(use_multigrid=False)),
        ("w/o Phi Stiffness Gate", GeodeConfig(use_phi_gating=False)),
        ("w/o Anisotropic Edge", GeodeConfig(use_anisotropic_edge=False)),
        ("w/o Rank-4 SPD Basis", GeodeConfig(use_rank_spd_basis=False)),
        ("w/o Primal-Dual r_trunc", GeodeConfig(use_r_trunc_feedback=False)),
        ("w/o Scalar GRU Memory", GeodeConfig(use_scalar_memory=False)),
        ("w/o Momentum Head", GeodeConfig(use_momentum_head=False)),
    ]
    eval_scenes = build_commercial_suite(device=device, scale="fast")
    results = []
    for label, cfg in variants:
        solver = GeodeSolver(cfg)
        train_geode(
            solver,
            TrainConfig(total_steps=train_steps, device=device, log_every=0, seed=42),
        )
        mean_w_grad = 0.0
        mean_drop = 0.0
        total_pens = 0
        for _name, (sc, st0) in eval_scenes:
            rep = solve_geode(solver, sc, st0, iters=eval_iters)
            mean_w_grad += rep.whitened_grad_norm
            mean_drop += (rep.initial_energy - rep.final_energy) / max(abs(rep.initial_energy), 1e-4)
            total_pens += rep.penetrations
        n_s = len(eval_scenes)
        results.append(
            {
                "variant": label,
                "params": solver.num_parameters(),
                "fp16_kb": round(solver.footprint_bytes_fp16() / 1024.0, 2),
                "mean_whitened_grad": float(f"{mean_w_grad / n_s:.4e}"),
                "mean_rel_energy_drop": round(mean_drop / n_s, 4),
                "total_penetrations": total_pens,
            }
        )
    return results


def format_markdown_table(payload: dict) -> str:
    """Format benchmark payload as valid GitHub/Jupyter Markdown (no unescaped pipes in headers!)."""
    lines = [
        "",
        "| Benchmark | Method | Params | FP16 KB | Iters | Time (ms) | E_final | Whitened g_norm | Pens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["rows"]:
        lines.append(
            f"| {r['benchmark']} | {r['method']} | {r['params']:,} | {r['fp16_kb']:.1f} | "
            f"{r['iters']} | {r['wall_ms']:.2f} | {r['final_energy']:.5f} | "
            f"{r['whitened_grad_norm']:.2e} | {r['penetrations']} |"
        )
    ift = payload["B7_IFT_Adjoint"]
    speedup = ift.get("cg_iter_speedup", round(ift["jacobi_cg_iters"] / max(ift["geode_spd_cg_iters"], 1), 2))
    lines.append("")
    lines.append(
        f"**B7 IFT Adjoint Backward Pass**: Jacobi-PCG = `{ift['jacobi_cg_iters']}` iters "
        f"({ift['jacobi_ms']:.2f} ms) vs **GEODE Head-1 SPD-PCG** = `{ift['geode_spd_cg_iters']}` iters "
        f"({ift['geode_spd_ms']:.2f} ms, **{speedup:.2f}x fewer CG iters**) | "
        f"cosine sim = `{ift['adjoint_cosine_similarity']}`"
    )
    lines.append("")
    return "\n".join(lines)


def format_ascii_table(payload: dict) -> str:
    """Format benchmark payload as a crisp fixed-width ASCII table for terminal/notebook stdout."""
    header = (
        f"{'Benchmark':28s} | {'Method':18s} | {'Params':>7s} | {'KB':>5s} | {'It':>2s} | "
        f"{'Time(ms)':>8s} | {'E_final':>10s} | {'‖g̃‖':>9s} | {'Pen':>3s}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    last_bench = None
    for r in payload["rows"]:
        if last_bench is not None and r["benchmark"] != last_bench:
            lines.append(sep)
        last_bench = r["benchmark"]
        lines.append(
            f"{r['benchmark']:28s} | {r['method']:18s} | {r['params']:7,d} | {r['fp16_kb']:5.1f} | "
            f"{r['iters']:2d} | {r['wall_ms']:8.2f} | {r['final_energy']:10.5f} | "
            f"{r['whitened_grad_norm']:9.2e} | {r['penetrations']:3d}"
        )
    ift = payload["B7_IFT_Adjoint"]
    speedup = ift.get("cg_iter_speedup", round(ift["jacobi_cg_iters"] / max(ift["geode_spd_cg_iters"], 1), 2))
    lines.append(sep)
    lines.append(
        f"B7 IFT Adjoint: Jacobi-PCG = {ift['jacobi_cg_iters']} iters ({ift['jacobi_ms']:.2f} ms) vs "
        f"GEODE Head-1 SPD-PCG = {ift['geode_spd_cg_iters']} iters ({ift['geode_spd_ms']:.2f} ms, "
        f"{speedup:.2f}x fewer CG iters) | cos_sim = {ift['adjoint_cosine_similarity']}"
    )
    return "\n".join(lines)
