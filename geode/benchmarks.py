"""Commercial-Grade 14-Benchmark 4D Torture Suite, Linear PCG / Saddle MINRES / RG Scaling & Ablation Runner."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.multiprocessing as mp

from geode.baselines import (
    SolveReport,
    VanillaNedoBaseline,
    benchmark_adaptive_rg_scaling,
    benchmark_linear_pcg,
    benchmark_linear_pcg_fp64,
    benchmark_saddle_minres,
    solve_block_jacobi_vbd,
    solve_geode,
    solve_geode_plbfgs,
    solve_ift_adjoint,
    solve_lbfgs,
    solve_newton_pcg,
    solve_vanilla_nedo,
)
from geode.model import GeodeConfig, GeodeSolver
from geode.physics import (
    make_3d_bending_bar_scene,
    make_cayley_dirac_hybrid_port_scene,
    make_cloth_scene,
    make_coarse_brick_fluid_fsi_scene,
    make_cosserat_rod_scene,
    make_coupled_multiphysics_scene,
    make_fluid_buoyancy_scene,
    make_kirchhoff_bending_shell_scene,
    make_mesh_sss_scene,
    make_metriplectic_clumping_fluid_graph,
    make_metriplectic_fluid_graph,
    make_monolithic_fsi_saddle_scene,
    make_mpm_elastoplastic_grid_scene,
    make_multiphase_variable_density_scene,
    make_multiroom_acoustic_diffusion_scene,
    make_radiative_vef_cloud_scene,
    make_rhd_p1_vef_saddle_scene,
    make_rigid_stack_and_fracture_scene,
    make_static_fracture_cantilever_scene,
    make_surface_radiosity_dsa_scene,
    make_tet_softbody_scene,
    make_vibro_acoustic_scene,
)
from geode.train import TrainConfig, _ensure_safe_cuda_linalg_backend, configure_kaggle_runtime, train_geode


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
    """Construct the 14 forward 4D multiphysics torture benchmarks (+ B7 IFT + PCG + MINRES + RG + SGS).

    Covers Cloth, Volumetric Tet FEM, 4x4x16 3D Bending Bar, Kirchhoff-Love Shell, Native 6-DOF
    SE(3) Rigid+Fracture, Rigid<->Cloth Dirac Ports, Cosserat Rods, Implicit SPH Fluid+Buoyancy,
    8^3 Coarse-Brick Rubble+1000:1 Fluid+FSI, 4D Vibro-Acoustic Cavity, 3D Curved 1000:1
    Variable-Density Multiphase + CSF (Phase B), and Implicit MPM Elasto-Plastic Grid (Phase B)!
    """
    cloth_n = 8 if scale == "fast" else 24
    hi_n = 12 if scale == "fast" else 48
    tet_nx = 5 if scale == "fast" else 12
    blocks = 6 if scale == "fast" else 16
    bar_nx = 8 if scale == "fast" else 16
    bar_yz = 2 if scale == "fast" else 4
    shell_n = 8 if scale == "fast" else 16
    brick_n = 5 if scale == "fast" else 8

    # B1: Active multi-layer cloth slamming obliquely onto rigid sphere (Planar-DAT, friction & VT contact)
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
    b1_state.x[:, 1] -= 0.045
    b1_state.x[verts_per_b1:, 1] -= 0.020
    b1_state.x_prev.copy_(b1_state.x)
    b1_free = b1_scene.free_mask.unsqueeze(-1).to(b1_state.x.dtype)
    b1_vel = torch.tensor([1.0, -2.2, 0.5], dtype=b1_state.x.dtype, device=b1_state.x.device)
    b1_scene.x_tilde = b1_state.x + b1_free * (
        b1_scene.dt * b1_vel + (b1_scene.dt * b1_scene.dt) * b1_scene.gravity
    )

    # B2: High-res cloth draping onto sphere
    b2_scene, b2_state = make_cloth_scene(
        grid_n=hi_n,
        layers=1,
        stiffness_mu=200.0,
        stiffness_lam=600.0,
        bending_k=0.02,
        with_sphere=True,
        device=device,
    )
    b2_state.x[:, 1] -= 0.040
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
        (
            "B9_3D_Bending_Bar_6DOF",
            make_3d_bending_bar_scene(nx=bar_nx, ny=bar_yz, nz=bar_yz, device=device),
        ),
        (
            "B10_Kirchhoff_Bending_Shell",
            make_kirchhoff_bending_shell_scene(
                grid_n=shell_n, stiffness_contrast=1.0e4, device=device
            ),
        ),
        (
            "B11_CoarseBrick_Fluid_FSI",
            make_coarse_brick_fluid_fsi_scene(
                nx=brick_n,
                ny=brick_n,
                nz=brick_n,
                density_contrast=1000.0,
                with_rubble=True,
                with_fsi_solid=True,
                open_top=True,
                device=device,
            ),
        ),
        (
            "B12_4D_VibroAcoustic_Cavity",
            make_vibro_acoustic_scene(
                nx=4 if scale == "fast" else 6,
                ny=4 if scale == "fast" else 6,
                nz=4 if scale == "fast" else 6,
                device=device,
            ),
        ),
        (
            "B13_Multiphase_1000x_CSF",
            make_multiphase_variable_density_scene(
                nx=brick_n,
                ny=brick_n,
                nz=brick_n,
                rho_heavy=1000.0,
                rho_light=1.0,
                open_top=False,
                device=device,
            ),
        ),
        (
            "B14_iMPM_Elastoplastic_1e4",
            make_mpm_elastoplastic_grid_scene(
                nx=4 if scale == "fast" else 6,
                ny=3 if scale == "fast" else 4,
                nz=3 if scale == "fast" else 4,
                contrast=1.0e4,
                device=device,
            ),
        ),
        (
            "B15_Volumetric_VEF_Cloud_1e5",
            make_radiative_vef_cloud_scene(
                nx=brick_n,
                ny=brick_n,
                nz=brick_n,
                optical_contrast=1.0e5,
                albedo=0.995,
                eddington_chi=0.80,
                clumping_beta=1.2,
                device=device,
            ),
        ),
        (
            "B16_Mesh_SSS_Curved",
            make_mesh_sss_scene(
                nu=14 if scale == "fast" else 24,
                nv=8 if scale == "fast" else 14,
                mfp_base=0.14,
                mfp_contrast=10.0,
                aspect_stretch=3.0,
                device=device,
            ),
        ),
        (
            "B17_MultiRoom_Acoustic_Diff",
            make_multiroom_acoustic_diffusion_scene(
                nx=6 if scale == "fast" else 10,
                ny=4 if scale == "fast" else 6,
                nz=4 if scale == "fast" else 6,
                wall_transmission=1.0e-3,
                device=device,
            ),
        ),
        (
            "B18_Surface_Radiosity_DSA",
            make_surface_radiosity_dsa_scene(
                grid_n=4 if scale == "fast" else 6,
                albedo_lit=0.86,
                albedo_dark=0.72,
                device=device,
            ),
        ),
        (
            "B19_Acoustic_Laplace_Pole",
            make_multiroom_acoustic_diffusion_scene(
                nx=6 if scale == "fast" else 10,
                ny=4 if scale == "fast" else 6,
                nz=4 if scale == "fast" else 6,
                wall_transmission=1.0e-3,
                wall_absorption=0.32,
                room_b_wall_absorption=0.03,
                laplace_pole_s=10.0,
                device=device,
            ),
        ),
        (
            "B20_Cayley_Dirac_Hybrid_Port",
            make_cayley_dirac_hybrid_port_scene(
                nx=6 if scale == "fast" else 10,
                ny=4 if scale == "fast" else 6,
                nz=4 if scale == "fast" else 6,
                void_sigma_t=0.005,
                cloud_sigma_t=45.0,
                cloud_albedo=0.96,
                clumping_beta=1.0,
                portal_trans=0.88,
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
    """Run all GEODE 0002 benchmarks: 14 Forward Nonlinear Suites, Linear PCG, Track 9 Saddle MINRES,
    Track 8 Adaptive RG Scaling, B7 IFT Adjoint, and Track 10 Metriplectic SGS."""
    dev = torch.device(device)
    if dev.type == "cuda":
        _ensure_safe_cuda_linalg_backend(dev)
    geode_solver.to(dev).eval()
    if nedo_baseline is not None:
        nedo_baseline.to(dev).eval()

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
                "GEODE(P-LBFGS)",
                geode_solver.num_parameters(),
                solve_geode_plbfgs(geode_solver, scene, state0, iters=iters, refresh_every=max(iters // 2, 4)),
            )
        )

    # Linear PCG Acceptance Table (Solids + 6-DOF Rigid + Fluid + Multiphase + iMPM)
    pcg_tol = 1e-6 if scale == "fast" else 1e-8
    pcg_max = 120 if scale == "fast" else 250
    pcg_cases = _build_pcg_cases(device=device, scale=scale)
    pcg_table: dict[str, dict] = {}
    for pname, (psc, pst) in pcg_cases:
        pcg_table[pname] = benchmark_linear_pcg(
            geode_solver, psc, pst, max_iters=pcg_max, tol=pcg_tol, baseline_max_iters=4 * pcg_max
        )

    # Track 9/20: Monolithic Added-Mass FSI + RHD P1/VEF Saddle-Point MINRES Table
    sad_n = 6 if scale == "paper" else 4
    sad_max = 220 if scale == "paper" else 140
    sad_tol = 1e-5  # FP32 attainable Lanczos accuracy for kappa ~ 1e5 indefinite saddle systems
    saddle_table: dict[str, dict] = {}
    for label, ratio in (("Saddle_FSI_AddedMass_10x", 10.0), ("Saddle_FSI_AddedMass_100x", 100.0)):
        prob = make_monolithic_fsi_saddle_scene(
            nx=sad_n, ny=sad_n, nz=sad_n, plate_n=3, rho_fluid=ratio, rho_solid=1.0, device=device
        )
        saddle_table[label] = benchmark_saddle_minres(
            geode_solver, prob, max_iters=sad_max, tol=sad_tol, baseline_max_iters=4 * sad_max
        )
    rhd_prob = make_rhd_p1_vef_saddle_scene(
        nx=sad_n, ny=sad_n, nz=sad_n, optical_contrast=1.0e4, albedo=0.99, device=device
    )
    saddle_table["Saddle_RHD_P1_VEF_1e4"] = benchmark_saddle_minres(
        geode_solver, rhd_prob, max_iters=sad_max, tol=sad_tol, baseline_max_iters=4 * sad_max
    )

    # Track 8: Adaptive-RG O(N) Multiscale Depth Scaling Table
    rg_grids = (8, 16, 24) if scale == "paper" else (6, 10, 14)
    rg_scaling = benchmark_adaptive_rg_scaling(
        geode_solver,
        grid_sizes=rg_grids,
        device=device,
        max_iters=pcg_max,
        tol=pcg_tol,
        baseline_max_iters=4 * pcg_max,
    )

    # Bench 7: Differentiability / IFT Adjoint Backward-Pass Acceleration
    scene_ift, st0_ift = make_coupled_multiphysics_scene(
        cloth_n=12 if scale == "paper" else 8, rigid_mass=20.0, device=device
    )
    rep_star = solve_geode(geode_solver, scene_ift, st0_ift, iters=8, polish_newton_pcg_steps=2)
    dloss_dq = torch.zeros_like(rep_star.state.x)
    dloss_dq[scene_ift.free_mask, 1] = 1.0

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

    # Track 10/19: Metriplectic (L, M, e_sgs, clumping_beta) Coarse-Fluid SGS Probe
    sgs_n = 8 if scale == "paper" else 6
    u0_sgs, edges_sgs, e0_sgs, u_ref_sgs, _, beta_ref_sgs = make_metriplectic_clumping_fluid_graph(
        nx=sgs_n, ny=sgs_n, nz=sgs_n, voxel_size=0.20, dt=1.0 / 60.0, seed=123, device=device
    )
    t_sgs = time.perf_counter()
    with torch.no_grad():
        u_pred_sgs, e_pred_sgs, beta_pred_sgs, sgs_stats = geode_solver.apply_metriplectic_sgs_with_clumping(
            u0_sgs, edges_sgs, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=e0_sgs
        )
    sgs_ms = (time.perf_counter() - t_sgs) * 1e3
    sgs_rel_err = float(
        (torch.linalg.norm(u_pred_sgs - u_ref_sgs) / torch.linalg.norm(u_ref_sgs - u0_sgs).clamp_min(1e-8)).item()
    )
    clumping_rel_err = float(
        (torch.linalg.norm(beta_pred_sgs - beta_ref_sgs) / torch.linalg.norm(beta_ref_sgs).clamp_min(1e-6)).item()
    )
    sgs_report = {
        "coarse_bricks": sgs_n**3,
        "equiv_fine_voxels": (sgs_n * 8) ** 3,
        "wall_ms": round(sgs_ms, 3),
        "momentum_drift": float(f"{sgs_stats['momentum_drift']:.3e}"),
        "e_tot_passive": sgs_stats["e_tot_after"] <= sgs_stats["e_tot_before"] + 1e-9,
        "e_sgs_nonneg": bool((e_pred_sgs >= -1e-12).all().item()),
        "rev_flux_norm": float(f"{sgs_stats['rev_flux_norm']:.3e}"),
        "backscatter_ke": float(f"{sgs_stats['backscatter_ke']:.3e}"),
        "rel_flux_err": round(sgs_rel_err, 4),
        "clumping_rel_err": round(clumping_rel_err, 4),
    }

    payload = {
        "scale": scale,
        "iters": iters,
        "geode_params": geode_solver.num_parameters(),
        "geode_fp16_kb": round(geode_solver.footprint_bytes_fp16() / 1024.0, 2),
        "rows": [asdict(r) for r in rows],
        "Linear_PCG_Table": pcg_table,
        "Saddle_MINRES_Table": saddle_table,
        "Adaptive_RG_Scaling": rg_scaling,
        "B7_IFT_Adjoint": ift_report,
        "Track10_Metriplectic_SGS": sgs_report,
    }
    if out_json is not None:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _build_pcg_cases(
    device: str | torch.device = "cpu",
    scale: str = "fast",
) -> list[tuple[str, tuple]]:
    """Construct the 15 canonical Linear SPD-PCG acceptance scenes (mechanics + radiative VEF + SSS + acoustic)."""
    sc_het, st_het = make_cloth_scene(
        grid_n=16 if scale == "paper" else 8,
        stiffness_mu=1.0e3,
        stiffness_lam=3.0e3,
        bending_k=0.5,
        stiffness_contrast=1.0e5,
        with_sphere=False,
        device=device,
    )
    het_load = torch.tensor([4.0, -9.81, 3.0], dtype=st_het.x.dtype, device=device)
    sc_het.x_tilde = st_het.x + (sc_het.dt * sc_het.dt) * het_load * sc_het.free_mask.unsqueeze(-1).to(
        st_het.x.dtype
    )
    return [
        (
            "PCG_4x4x16_3D_Bar" if scale == "paper" else "PCG_2x2x8_3D_Bar",
            make_3d_bending_bar_scene(
                nx=16 if scale == "paper" else 8,
                ny=4 if scale == "paper" else 2,
                nz=4 if scale == "paper" else 2,
                device=device,
            ),
        ),
        (
            "PCG_16x16_BendingShell" if scale == "paper" else "PCG_8x8_BendingShell",
            make_kirchhoff_bending_shell_scene(grid_n=16 if scale == "paper" else 8, device=device),
        ),
        (
            "PCG_16x16_Hetero1e5" if scale == "paper" else "PCG_8x8_Hetero1e5",
            (sc_het, st_het),
        ),
        (
            "PCG_Fluid_Neumann_1000x_Maze",
            make_coarse_brick_fluid_fsi_scene(
                nx=8 if scale == "paper" else 5,
                ny=8 if scale == "paper" else 5,
                nz=8 if scale == "paper" else 5,
                density_contrast=1000.0,
                with_rubble=True,
                with_fsi_solid=False,
                open_top=False,
                device=device,
            ),
        ),
        (
            "PCG_CoarseBrick_Fluid_1000x_FSI",
            make_coarse_brick_fluid_fsi_scene(
                nx=6 if scale == "paper" else 4,
                ny=6 if scale == "paper" else 4,
                nz=6 if scale == "paper" else 4,
                density_contrast=1000.0,
                with_rubble=True,
                with_fsi_solid=True,
                open_top=False,
                device=device,
            ),
        ),
        (
            "PCG_4D_VibroAcoustic",
            make_vibro_acoustic_scene(
                nx=5 if scale == "paper" else 4,
                ny=5 if scale == "paper" else 4,
                nz=5 if scale == "paper" else 4,
                device=device,
            ),
        ),
        (
            "PCG_Multiphase_1000x_Curved",
            make_multiphase_variable_density_scene(
                nx=8 if scale == "paper" else 5,
                ny=8 if scale == "paper" else 5,
                nz=8 if scale == "paper" else 5,
                rho_heavy=1000.0,
                rho_light=1.0,
                open_top=False,
                device=device,
            ),
        ),
        (
            "PCG_iMPM_Elastoplastic_1e4",
            make_mpm_elastoplastic_grid_scene(
                nx=6 if scale == "paper" else 4,
                ny=4 if scale == "paper" else 3,
                nz=4 if scale == "paper" else 3,
                contrast=1.0e4,
                device=device,
            ),
        ),
        (
            "PCG_Static_Cantilever_24" if scale == "paper" else "PCG_Static_Cantilever_12",
            make_static_fracture_cantilever_scene(
                num_shards=24 if scale == "paper" else 12,
                device=device,
            ),
        ),
        (
            "PCG_Radiative_VEF_1e5",
            make_radiative_vef_cloud_scene(
                nx=7 if scale == "paper" else 5,
                ny=7 if scale == "paper" else 5,
                nz=7 if scale == "paper" else 5,
                optical_contrast=1.0e5,
                eddington_chi=0.80,
                clumping_beta=1.2,
                device=device,
            ),
        ),
        (
            "PCG_Mesh_SSS_Curved",
            make_mesh_sss_scene(
                nu=24 if scale == "paper" else 14,
                nv=14 if scale == "paper" else 8,
                mfp_base=0.14,
                mfp_contrast=10.0,
                aspect_stretch=3.0,
                device=device,
            ),
        ),
        (
            "PCG_Surface_Radiosity_DSA",
            make_surface_radiosity_dsa_scene(
                grid_n=6 if scale == "paper" else 4,
                albedo_lit=0.86,
                albedo_dark=0.72,
                device=device,
            ),
        ),
        (
            "PCG_MultiRoom_Acoustic_Diff",
            make_multiroom_acoustic_diffusion_scene(
                nx=8 if scale == "paper" else 6,
                ny=5 if scale == "paper" else 4,
                nz=5 if scale == "paper" else 4,
                wall_transmission=1.0e-3,
                device=device,
            ),
        ),
        (
            "PCG_Acoustic_Laplace_Pole",
            make_multiroom_acoustic_diffusion_scene(
                nx=8 if scale == "paper" else 6,
                ny=5 if scale == "paper" else 4,
                nz=5 if scale == "paper" else 4,
                wall_transmission=1.0e-3,
                wall_absorption=0.32,
                room_b_wall_absorption=0.03,
                laplace_pole_s=10.0,
                device=device,
            ),
        ),
        (
            "PCG_Cayley_Dirac_Hybrid_Port",
            make_cayley_dirac_hybrid_port_scene(
                nx=8 if scale == "paper" else 6,
                ny=5 if scale == "paper" else 4,
                nz=5 if scale == "paper" else 4,
                void_sigma_t=0.005,
                cloud_sigma_t=45.0,
                cloud_albedo=0.96,
                clumping_beta=1.0,
                portal_trans=0.88,
                device=device,
            ),
        ),
    ]


def _gmean(values: list[float]) -> float:
    """Geometric mean, 0.0 of nothing."""
    return math.exp(sum(math.log(max(v, 1e-6)) for v in values) / len(values)) if values else 0.0


def _pcg64_gmean_ratio(pcg64_table: dict[str, dict], tier: str, baseline: str) -> Optional[float]:
    """How many times fewer FP64 iterations `tier` takes than `baseline`; None where it did not run."""
    if not pcg64_table or any(v[baseline] is None for v in pcg64_table.values()):
        return None
    ratios = [v[baseline]["iters"] / max(v["models"][tier]["iters"], 1) for v in pcg64_table.values()]
    return round(_gmean(ratios), 2)


def _compute_multi_model_summary(
    tier_names: list[str],
    model_info: dict[str, dict],
    rows: list[dict],
    pcg_table: dict[str, dict],
    saddle_table: dict[str, dict],
    ift_report: dict,
    sgs_report: dict,
    pcg64_table: dict[str, dict],
) -> tuple[dict[str, dict], dict[str, Any], dict[str, Any]]:
    """Compute per-model aggregate metrics, Init-vs-Trained learned deltas, and automated quality gates.

    A gate is a bool. The other entries of the gates are measurements, which nothing passes or fails.
    """
    summary: dict[str, dict] = {}
    for t in tier_names:
        pcg_its = [max(int(v["models"][t]["geode_iters"]), 1) for v in pcg_table.values()]
        pcg_sp = [max(float(v["models"][t]["speedup_vs_jacobi"]), 1e-6) for v in pcg_table.values()]
        sad_its = [max(int(v["models"][t]["geode_iters"]), 1) for v in saddle_table.values()]
        pl_rows = [r for r in rows if r["method"] == f"{t}(P-LBFGS)"]
        total_pens = sum(int(r["penetrations"]) for r in pl_rows)
        summary[t] = {
            **model_info[t],
            "pcg_gmean_iters": (
                round(math.exp(sum(math.log(x) for x in pcg_its) / len(pcg_its)), 2) if pcg_its else 0.0
            ),
            "pcg_gmean_vs_jacobi": (
                round(math.exp(sum(math.log(x) for x in pcg_sp) / len(pcg_sp)), 2) if pcg_sp else 0.0
            ),
            "pcg_gmean_time_vs_jacobi": round(
                _gmean([float(v["models"][t]["time_speedup_vs_jacobi"]) for v in pcg_table.values()]), 3
            ),
            "pcg_unconverged": [p for p, v in pcg_table.items() if not v["models"][t]["geode_converged"]],
            "pcg64_gmean_iters": round(
                _gmean([max(v["models"][t]["iters"], 1) for v in pcg64_table.values()]), 2
            ),
            "pcg64_gmean_vs_jacobi": _pcg64_gmean_ratio(pcg64_table, t, "jacobi"),
            "pcg64_gmean_vs_sa_jacobi": _pcg64_gmean_ratio(pcg64_table, t, "sa_jacobi"),
            "pcg64_gmean_vs_sa_gs": _pcg64_gmean_ratio(pcg64_table, t, "sa_gs"),
            "saddle_gmean_iters": (
                round(math.exp(sum(math.log(x) for x in sad_its) / len(sad_its)), 2) if sad_its else 0.0
            ),
            "ift_speedup_vs_jacobi": ift_report["models"][t]["cg_iter_speedup"] if ift_report else 0.0,
            "sgs_rel_flux_err": sgs_report["models"][t]["rel_flux_err"] if sgs_report else 0.0,
            "sgs_clumping_rel_err": sgs_report["models"][t].get("clumping_rel_err", 0.0) if sgs_report else 0.0,
            "plbfgs_total_penetrations": total_pens,
        }

    learned_deltas: dict[str, Any] = {}
    if len(tier_names) >= 2:
        t_ref, t_new = tier_names[0], tier_names[-1]
        s_ref, s_new = summary[t_ref], summary[t_new]
        if s_ref["pcg_gmean_iters"] > 0.0:
            learned_deltas["ref_tier"] = t_ref
            learned_deltas["target_tier"] = t_new
            learned_deltas["pcg_gmean_reduction_pct"] = round(
                100.0 * (s_ref["pcg_gmean_iters"] - s_new["pcg_gmean_iters"]) / s_ref["pcg_gmean_iters"], 2
            )
        if s_ref["pcg64_gmean_iters"] > 0.0:
            learned_deltas["pcg64_gmean_reduction_pct"] = round(
                100.0 * (1.0 - s_new["pcg64_gmean_iters"] / s_ref["pcg64_gmean_iters"]), 2
            )
        grad_ref, grad_new = (
            {r["benchmark"]: float(r["whitened_grad_norm"]) for r in rows if r["method"] == f"{t}(P-LBFGS)"}
            for t in (t_ref, t_new)
        )
        learned_deltas["plbfgs_scenes_better"] = sum(g < grad_ref[name] for name, g in grad_new.items())
        learned_deltas["plbfgs_scenes"] = len(grad_new)
        if s_ref["saddle_gmean_iters"] > 0.0:
            learned_deltas["saddle_gmean_reduction_pct"] = round(
                100.0 * (s_ref["saddle_gmean_iters"] - s_new["saddle_gmean_iters"]) / s_ref["saddle_gmean_iters"], 2
            )
        if s_ref["sgs_rel_flux_err"] > 0.0:
            learned_deltas["sgs_flux_err_reduction_pct"] = round(
                100.0 * (s_ref["sgs_rel_flux_err"] - s_new["sgs_rel_flux_err"]) / s_ref["sgs_rel_flux_err"], 2
            )
        if s_ref["sgs_clumping_rel_err"] > 0.0:
            learned_deltas["sgs_clumping_err_reduction_pct"] = round(
                100.0
                * (s_ref["sgs_clumping_rel_err"] - s_new["sgs_clumping_rel_err"])
                / s_ref["sgs_clumping_rel_err"],
                2,
            )

    target_t = tier_names[-1]
    max_pcg_rel = max(
        (float(v["models"][target_t].get("geode_rel_res", 0.0)) for v in pcg_table.values()),
        default=0.0,
    )
    max_pcg_true = max(
        (float(v["models"][target_t]["geode_true_rel_res"]) for v in pcg_table.values()), default=0.0
    )
    max_sad_rel = max(
        (float(v["models"][target_t].get("geode_rel_res", 0.0)) for v in saddle_table.values()),
        default=0.0,
    )
    quality_gates = {
        "target_tier": target_t,
        "zero_penetrations": summary[target_t]["plbfgs_total_penetrations"] == 0,
        "pcg_all_converged": not summary[target_t]["pcg_unconverged"],
        "pcg64_all_converged": all(v["models"][target_t]["converged"] for v in pcg64_table.values()),
        "max_pcg_rel_res": float(f"{max_pcg_rel:.3e}"),
        "max_pcg_true_rel_res": float(f"{max_pcg_true:.3e}"),
        "max_saddle_rel_res": float(f"{max_sad_rel:.3e}"),
        "all_saddle_rel_res_le_1e4": max_sad_rel <= 1e-4,
        "ift_cosine_ge_099": (
            float(ift_report["models"][target_t]["adjoint_cosine_similarity"]) >= 0.99 if ift_report else True
        ),
        "sgs_energy_passive": (
            bool(sgs_report["models"][target_t]["e_tot_passive"]) if sgs_report else True
        ),
        "sgs_e_nonneg": (
            bool(sgs_report["models"][target_t]["e_sgs_nonneg"]) if sgs_report else True
        ),
    }
    return summary, learned_deltas, quality_gates


def run_multi_model_benchmark_suite(
    models: dict[str, GeodeSolver],
    device: str | torch.device = "cpu",
    scale: str = "fast",
    iters: int = 10,
    out_json: Optional[str | Path] = None,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> dict:
    """Run the complete GEODE 0004 benchmark suite across one or more models (e.g. `Nano(Init)` vs `Nano(Trained)`,
    or `Nano / Core / Pro`), computing every classical baseline and cached HVP/matvec ONCE.

    Supports multi-GPU sharding via `(shard_idx, num_shards)` combined with `merge_sharded_benchmark_payloads`.
    """
    from geode.baselines import _build_solver_hierarchy

    if not models:
        raise ValueError("run_multi_model_benchmark_suite requires at least one model")

    shard_idx = int(shard_idx)
    num_shards = max(1, int(num_shards))
    dev = torch.device(device)
    if dev.type == "cuda":
        _ensure_safe_cuda_linalg_backend(dev)
    tier_names = list(models.keys())
    for m in models.values():
        m.to(dev).eval()

    model_info = {
        t: {
            "params": m.num_parameters(),
            "fp16_kb": round(m.footprint_bytes_fp16() / 1024.0, 2),
        }
        for t, m in models.items()
    }

    # 1. Forward 20-Scene Nonlinear Suite (sharded evenly across GPUs when num_shards > 1)
    suite = build_commercial_suite(device=device, scale=scale)
    suite_order = [name for name, _ in suite]
    rows: list[BenchRow] = []
    for s_idx, (name, (scene, state0)) in enumerate(suite):
        if num_shards > 1 and (s_idx % num_shards != shard_idx):
            continue
        rows.append(_row(name, "VBD/BlockJacobi", 0, solve_block_jacobi_vbd(scene, state0, iters=iters)))
        rows.append(_row(name, "L-BFGS", 0, solve_lbfgs(scene, state0, iters=iters)))
        rows.append(_row(name, "Newton-PCG", 0, solve_newton_pcg(scene, state0, iters=max(4, iters // 2))))
        for t in tier_names:
            m = models[t]
            rows.append(
                _row(
                    name,
                    f"{t}(Stage1)",
                    m.num_parameters(),
                    solve_geode(m, scene, state0, iters=iters, polish_newton_pcg_steps=0),
                )
            )
            rows.append(
                _row(
                    name,
                    f"{t}(P-LBFGS)",
                    m.num_parameters(),
                    solve_geode_plbfgs(m, scene, state0, iters=iters, refresh_every=max(iters // 2, 4)),
                )
            )

    # 2. Linear SPD-PCG Table (CG, Block-Jacobi, and cached_hvp computed ONCE per scene)
    pcg_tol = 1e-6 if scale == "fast" else 1e-8
    pcg_max = 120 if scale == "fast" else 250
    base_max = 4 * pcg_max
    pcg_cases = _build_pcg_cases(device=device, scale=scale)
    pcg_order = [pname for pname, _ in pcg_cases]
    pcg_table: dict[str, dict] = {}
    pcg64_table: dict[str, dict] = {}
    for p_idx, (pname, (psc, pst)) in enumerate(pcg_cases):
        if num_shards > 1 and (p_idx % num_shards != shard_idx):
            continue
        cached_hvp = psc.build_cached_hvp(pst)
        base_res: Optional[dict] = None
        per_tier: dict[str, dict] = {}
        for t in tier_names:
            res = benchmark_linear_pcg(
                models[t],
                psc,
                pst,
                max_iters=pcg_max,
                tol=pcg_tol,
                precomputed_baselines=base_res,
                cached_hvp=cached_hvp,
                baseline_max_iters=base_max,
            )
            if base_res is None:
                base_res = res
            per_tier[t] = {
                k: v for k, v in res.items() if k.startswith(("geode_", "speedup_", "time_speedup_"))
            }
        assert base_res is not None
        pcg_table[pname] = {
            **{k: v for k, v in base_res.items() if k.startswith(("rhs_", "cg_", "jacobi_"))},
            "models": per_tier,
        }
        fp64 = benchmark_linear_pcg_fp64(models, psc, pst, tol=pcg_tol)
        pcg64_table[pname] = {
            "dofs": fp64["dofs"],
            **{k: v for k, v in fp64["iters"].items() if k not in models},
            "models": {t: fp64["iters"][t] for t in tier_names},
        }

    # 3. Track 9/20 Saddle-Point MINRES Table (assigned to shard 0)
    saddle_table: dict[str, dict] = {}
    if shard_idx == 0:
        sad_n = 6 if scale == "paper" else 4
        sad_max = 220 if scale == "paper" else 140
        sad_tol = 1e-5
        saddle_specs = [
            (
                "Saddle_FSI_AddedMass_10x",
                make_monolithic_fsi_saddle_scene(
                    nx=sad_n, ny=sad_n, nz=sad_n, plate_n=3, rho_fluid=10.0, rho_solid=1.0, device=device
                ),
            ),
            (
                "Saddle_FSI_AddedMass_100x",
                make_monolithic_fsi_saddle_scene(
                    nx=sad_n, ny=sad_n, nz=sad_n, plate_n=3, rho_fluid=100.0, rho_solid=1.0, device=device
                ),
            ),
            (
                "Saddle_RHD_P1_VEF_1e4",
                make_rhd_p1_vef_saddle_scene(
                    nx=sad_n, ny=sad_n, nz=sad_n, optical_contrast=1.0e4, albedo=0.99, device=device
                ),
            ),
        ]
        for label, prob in saddle_specs:
            cached_mv = prob.make_cached_matvec()
            base_s: Optional[dict] = None
            per_tier_s: dict[str, dict] = {}
            for t in tier_names:
                res = benchmark_saddle_minres(
                    models[t],
                    prob,
                    max_iters=sad_max,
                    tol=sad_tol,
                    precomputed_baselines=base_s,
                    cached_matvec=cached_mv,
                    baseline_max_iters=4 * sad_max,
                )
                if base_s is None:
                    base_s = res
                per_tier_s[t] = {k: v for k, v in res.items() if k.startswith(("geode_", "speedup_"))}
            assert base_s is not None
            saddle_table[label] = {
                **{
                    k: v
                    for k, v in base_s.items()
                    if k.startswith(("density_", "rhs_", "minres_", "jacobi_"))
                },
                "models": per_tier_s,
            }

    # 4. Track 8/12 Adaptive-RG Scaling (assigned to shard 0)
    rg_scaling: list[dict] = []
    if shard_idx == 0:
        rg_grids = (8, 16, 24) if scale == "paper" else (6, 10, 14)
        rg_base_map: Optional[dict[int, dict]] = None
        rg_by_grid: dict[int, dict] = {}
        for t in tier_names:
            rg_rows = benchmark_adaptive_rg_scaling(
                models[t],
                grid_sizes=rg_grids,
                device=device,
                max_iters=pcg_max,
                tol=pcg_tol,
                precomputed_baselines=rg_base_map,
                baseline_max_iters=base_max,
            )
            if rg_base_map is None:
                rg_base_map = {int(r["grid_n"]): r for r in rg_rows}
            for r in rg_rows:
                gn = int(r["grid_n"])
                entry = rg_by_grid.setdefault(
                    gn,
                    {
                        "grid_n": gn,
                        "num_nodes": r["num_nodes"],
                        "rg_levels": r["rg_levels"],
                        "jacobi_iters": r["jacobi_iters"],
                        "jacobi_converged": r["jacobi_converged"],
                        "models": {},
                    },
                )
                entry["models"][t] = {
                    "geode_iters": r["geode_iters"],
                    "geode_converged": r["geode_converged"],
                    "speedup_vs_jacobi": r["speedup_vs_jacobi"],
                    "geode_solve_ms": r["geode_solve_ms"],
                }
        rg_scaling = [rg_by_grid[gn] for gn in rg_grids]

    # 5 & 6. B7 IFT Adjoint + Track 10/19 Metriplectic SGS (assigned to last shard so GPU 1 balances GPU 0!)
    ift_sgs_shard = num_shards - 1
    ift_report: dict = {}
    sgs_report: dict = {}
    if shard_idx == ift_sgs_shard:
        scene_ift, st0_ift = make_coupled_multiphysics_scene(
            cloth_n=12 if scale == "paper" else 8, rigid_mass=20.0, device=device
        )
        rep_star = solve_geode(models[tier_names[-1]], scene_ift, st0_ift, iters=8, polish_newton_pcg_steps=2)
        dloss_dq = torch.zeros_like(rep_star.state.x)
        dloss_dq[scene_ift.free_mask, 1] = 1.0
        ift_hvp = scene_ift.build_cached_hvp(rep_star.state)

        t_j = time.perf_counter()
        w_jac, it_jac, res_jac = solve_ift_adjoint(
            scene_ift, rep_star.state, dloss_dq, precond_op=None, max_cg_iters=200, cached_hvp=ift_hvp
        )
        ms_jac = (time.perf_counter() - t_j) * 1e3

        ift_graph = scene_ift.build_sheaf_graph(rep_star.state)
        ift_models: dict[str, dict] = {}
        for t in tier_names:
            m = models[t]
            hier_ift = _build_solver_hierarchy(m, ift_graph)
            with torch.no_grad():
                op_t, _, _ = m.build_operator(ift_graph, hier_ift)
            t_g = time.perf_counter()
            w_geo, it_geo, res_geo = solve_ift_adjoint(
                scene_ift, rep_star.state, dloss_dq, precond_op=op_t, max_cg_iters=200, cached_hvp=ift_hvp
            )
            ms_geo = (time.perf_counter() - t_g) * 1e3
            cos_sim = float(
                (
                    (w_jac * w_geo).sum()
                    / (torch.linalg.norm(w_jac).clamp_min(1e-12) * torch.linalg.norm(w_geo).clamp_min(1e-12))
                ).item()
            )
            ift_models[t] = {
                "geode_spd_cg_iters": it_geo,
                "geode_spd_ms": round(ms_geo, 2),
                "geode_spd_res": float(f"{res_geo:.3e}"),
                "cg_iter_speedup": round(it_jac / max(it_geo, 1), 2),
                "adjoint_cosine_similarity": round(cos_sim, 6),
            }
        ift_report = {
            "jacobi_cg_iters": it_jac,
            "jacobi_ms": round(ms_jac, 2),
            "jacobi_res": float(f"{res_jac:.3e}"),
            "models": ift_models,
        }

        sgs_n = 8 if scale == "paper" else 6
        u0_sgs, edges_sgs, e0_sgs, u_ref_sgs, _, beta_ref_sgs = make_metriplectic_clumping_fluid_graph(
            nx=sgs_n, ny=sgs_n, nz=sgs_n, voxel_size=0.20, dt=1.0 / 60.0, seed=123, device=device
        )
        sgs_models: dict[str, dict] = {}
        for t in tier_names:
            m = models[t]
            t_sgs = time.perf_counter()
            with torch.no_grad():
                u_pred_sgs, e_pred_sgs, beta_pred_sgs, sgs_stats = m.apply_metriplectic_sgs_with_clumping(
                    u0_sgs, edges_sgs, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=e0_sgs
                )
            sgs_ms = (time.perf_counter() - t_sgs) * 1e3
            sgs_rel_err = float(
                (
                    torch.linalg.norm(u_pred_sgs - u_ref_sgs)
                    / torch.linalg.norm(u_ref_sgs - u0_sgs).clamp_min(1e-8)
                ).item()
            )
            clumping_rel_err = float(
                (
                    torch.linalg.norm(beta_pred_sgs - beta_ref_sgs)
                    / torch.linalg.norm(beta_ref_sgs).clamp_min(1e-6)
                ).item()
            )
            sgs_models[t] = {
                "wall_ms": round(sgs_ms, 3),
                "momentum_drift": float(f"{sgs_stats['momentum_drift']:.3e}"),
                "e_tot_passive": sgs_stats["e_tot_after"] <= sgs_stats["e_tot_before"] + 1e-9,
                "e_sgs_nonneg": bool((e_pred_sgs >= -1e-12).all().item()),
                "rev_flux_norm": float(f"{sgs_stats['rev_flux_norm']:.3e}"),
                "backscatter_ke": float(f"{sgs_stats['backscatter_ke']:.3e}"),
                "rel_flux_err": round(sgs_rel_err, 4),
                "clumping_rel_err": round(clumping_rel_err, 4),
            }
        sgs_report = {
            "coarse_bricks": sgs_n**3,
            "equiv_fine_voxels": (sgs_n * 8) ** 3,
            "models": sgs_models,
        }

    row_dicts = [asdict(r) for r in rows]
    summary, learned_deltas, quality_gates = _compute_multi_model_summary(
        tier_names, model_info, row_dicts, pcg_table, saddle_table, ift_report, sgs_report, pcg64_table
    )

    payload = {
        "scale": scale,
        "iters": iters,
        "tiers": tier_names,
        "models": model_info,
        "summary": summary,
        "learned_deltas": learned_deltas,
        "quality_gates": quality_gates,
        "rows": row_dicts,
        "Linear_PCG_Table": pcg_table,
        "Linear_PCG_FP64_Table": pcg64_table,
        "Saddle_MINRES_Table": saddle_table,
        "Adaptive_RG_Scaling": rg_scaling,
        "B7_IFT_Adjoint": ift_report,
        "Track10_Metriplectic_SGS": sgs_report,
        "_suite_order": suite_order,
        "_pcg_order": pcg_order,
    }
    if out_json is not None:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def merge_sharded_benchmark_payloads(
    shards: list[dict],
    out_json: Optional[str | Path] = None,
) -> dict:
    """Merge multi-GPU sharded `run_multi_model_benchmark_suite` payloads in exact deterministic order."""
    if not shards:
        raise ValueError("merge_sharded_benchmark_payloads requires at least one shard")
    if len(shards) == 1:
        merged = dict(shards[0])
        merged.pop("_suite_order", None)
        merged.pop("_pcg_order", None)
        if out_json is not None:
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(json.dumps(merged, indent=2), encoding="utf-8")
        return merged

    ref = shards[0]
    tier_names = list(ref["tiers"])
    model_info = dict(ref["models"])
    suite_order: list[str] = list(ref.get("_suite_order", []))
    pcg_order: list[str] = list(ref.get("_pcg_order", []))

    rows_by_bench: dict[str, list[dict]] = {}
    for sh in shards:
        for r in sh.get("rows", []):
            rows_by_bench.setdefault(r["benchmark"], []).append(r)
    ordered_rows: list[dict] = []
    seen_b: set[str] = set()
    for bname in suite_order:
        if bname in rows_by_bench:
            ordered_rows.extend(rows_by_bench[bname])
            seen_b.add(bname)
    for bname, rlist in rows_by_bench.items():
        if bname not in seen_b:
            ordered_rows.extend(rlist)

    def _merged_in_order(table: str) -> dict[str, dict]:
        raw: dict[str, dict] = {}
        for sh in shards:
            raw.update(sh.get(table, {}))
        ordered = [p for p in pcg_order if p in raw]
        return {p: raw[p] for p in ordered + [p for p in raw if p not in ordered]}

    pcg_table = _merged_in_order("Linear_PCG_Table")
    pcg64_table = _merged_in_order("Linear_PCG_FP64_Table")

    saddle_table: dict[str, dict] = {}
    rg_scaling: list[dict] = []
    ift_report: dict = {}
    sgs_report: dict = {}
    for sh in shards:
        if sh.get("Saddle_MINRES_Table"):
            saddle_table.update(sh["Saddle_MINRES_Table"])
        if sh.get("Adaptive_RG_Scaling") and not rg_scaling:
            rg_scaling = list(sh["Adaptive_RG_Scaling"])
        if sh.get("B7_IFT_Adjoint") and not ift_report:
            ift_report = dict(sh["B7_IFT_Adjoint"])
        if sh.get("Track10_Metriplectic_SGS") and not sgs_report:
            sgs_report = dict(sh["Track10_Metriplectic_SGS"])

    summary, learned_deltas, quality_gates = _compute_multi_model_summary(
        tier_names, model_info, ordered_rows, pcg_table, saddle_table, ift_report, sgs_report, pcg64_table
    )
    merged = {
        "scale": ref["scale"],
        "iters": ref["iters"],
        "tiers": tier_names,
        "models": model_info,
        "summary": summary,
        "learned_deltas": learned_deltas,
        "quality_gates": quality_gates,
        "rows": ordered_rows,
        "Linear_PCG_Table": pcg_table,
        "Linear_PCG_FP64_Table": pcg64_table,
        "Saddle_MINRES_Table": saddle_table,
        "Adaptive_RG_Scaling": rg_scaling,
        "B7_IFT_Adjoint": ift_report,
        "Track10_Metriplectic_SGS": sgs_report,
    }
    if out_json is not None:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def _benchmark_shard_worker(
    rank: int,
    num_shards: int,
    model_specs: list[tuple[str, GeodeConfig, str]],
    gpu_ids: tuple[int, ...],
    scale: str,
    iters: int,
    out_paths: list[str],
) -> None:
    """Top-level picklable worker for 2-GPU sharded `launch_sharded_benchmark_suite`."""
    configure_kaggle_runtime(num_workers=num_shards)
    if gpu_ids:
        gpu_id = int(gpu_ids[rank])
        torch.cuda.set_device(gpu_id)
        dev_str = f"cuda:{gpu_id}"
    else:
        dev_str = "cpu"

    models: dict[str, GeodeSolver] = {}
    for name, cfg, ckpt_path in model_specs:
        m = GeodeSolver(cfg)
        m.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        models[name] = m
    run_multi_model_benchmark_suite(
        models,
        device=dev_str,
        scale=scale,
        iters=iters,
        out_json=out_paths[rank],
        shard_idx=rank,
        num_shards=num_shards,
    )


def launch_sharded_benchmark_suite(
    models: dict[str, GeodeSolver],
    *,
    scale: str = "paper",
    iters: int = 12,
    gpu_ids: Optional[tuple[int, ...]] = None,
    out_json: Optional[str | Path] = None,
) -> dict:
    """Run `run_multi_model_benchmark_suite` sharded across all available GPUs (e.g. Kaggle T4 x2).

    Automatically falls back to single-device execution on CPU or 1-GPU machines.
    """
    use_cuda = torch.cuda.is_available()
    if gpu_ids is None:
        gpu_ids = tuple(range(torch.cuda.device_count())) if use_cuda else ()
    num_shards = len(gpu_ids) if (use_cuda and len(gpu_ids) >= 2) else 1

    if num_shards <= 1:
        dev = f"cuda:{gpu_ids[0]}" if (use_cuda and gpu_ids) else "cpu"
        payload = run_multi_model_benchmark_suite(models, device=dev, scale=scale, iters=iters)
        payload.pop("_suite_order", None)
        payload.pop("_pcg_order", None)
        if out_json is not None:
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    tmp_dir = Path(tempfile.mkdtemp(prefix="geode_bench_shards_"))
    try:
        model_specs: list[tuple[str, GeodeConfig, str]] = []
        for idx, (name, m) in enumerate(models.items()):
            ckpt_p = str(tmp_dir / f"model_{idx}.pt")
            torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, ckpt_p)
            model_specs.append((name, m.cfg, ckpt_p))
        out_paths = [str(tmp_dir / f"shard_{r}.json") for r in range(num_shards)]
        mp.spawn(
            _benchmark_shard_worker,
            args=(num_shards, model_specs, gpu_ids[:num_shards], scale, iters, out_paths),
            nprocs=num_shards,
            join=True,
        )
        shards = [json.loads(Path(p).read_text(encoding="utf-8")) for p in out_paths]
        return merge_sharded_benchmark_payloads(shards, out_json=out_json)
    finally:
        for p in tmp_dir.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            tmp_dir.rmdir()
        except OSError:
            pass


def _iters_cell(row: dict, tier: str) -> str:
    """`iterations (times fewer than Jacobi)`: `!` where the solve stopped short of `tol`, `>=` where
    Jacobi did, which makes the ratio a lower bound."""
    m = row["models"][tier]
    short = "" if m["geode_converged"] else "!"
    bound = "" if row["jacobi_converged"] else ">="
    return f"{m['geode_iters']}{short} ({bound}{m['speedup_vs_jacobi']:.2f}x)"


def _baseline_cell(row: dict, name: str) -> str:
    """A baseline's iterations, `>` where it stopped short of `tol`."""
    return f"{'' if row[f'{name}_converged'] else '>'}{row[f'{name}_iters']}"


def _fp64_cell(entry: Optional[dict]) -> str:
    """FP64 iterations: `-` where the baseline did not run, `!` where it stopped short of `tol`."""
    return "-" if entry is None else f"{entry['iters']}{'' if entry['converged'] else '!'}"


def _ratio_cell(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.2f}x"


def format_multi_model_markdown(payload: dict) -> str:
    """Format multi-model GEODE 0004 benchmark payload (Nano Init vs Trained or Nano/Core/Pro) as Markdown."""
    tiers: list[str] = payload["tiers"]
    lines = [
        "",
        "### GEODE 0004 Lineup Summary (Shared Classical Baselines)",
        "| Model | Params | FP16 KB | PCG GMean Iters | PCG GMean vs Jacobi | Saddle GMean Iters | IFT vs Jacobi | SGS Rel Err | Pens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in tiers:
        s = payload["summary"][t]
        lines.append(
            f"| **{t}** | {s['params']:,} | {s['fp16_kb']:.2f} | **{s['pcg_gmean_iters']:.2f}** | "
            f"**{s['pcg_gmean_vs_jacobi']:.2f}x** | {s['saddle_gmean_iters']:.2f} | "
            f"{s['ift_speedup_vs_jacobi']:.2f}x | {s['sgs_rel_flux_err']:.4f} | {s.get('plbfgs_total_penetrations', 0)} |"
        )

    deltas = payload.get("learned_deltas") or {}
    if deltas.get("ref_tier") and deltas.get("target_tier"):
        lines.append("")
        lines.append(
            f"**Learned Delta (`{deltas['ref_tier']}` -> `{deltas['target_tier']}`)**: "
            f"PCG GMean `{deltas.get('pcg_gmean_reduction_pct', 0.0):+.2f}%` "
            f"(FP64 `{deltas.get('pcg64_gmean_reduction_pct', 0.0):+.2f}%`) | "
            f"P-LBFGS ends at a lower gradient in "
            f"`{deltas.get('plbfgs_scenes_better', 0)}/{deltas.get('plbfgs_scenes', 0)}` scenes | "
            f"Saddle GMean `{deltas.get('saddle_gmean_reduction_pct', 0.0):+.2f}%` | "
            f"SGS Flux Err `{deltas.get('sgs_flux_err_reduction_pct', 0.0):+.2f}%` | "
            f"SGS Clumping Err `{deltas.get('sgs_clumping_err_reduction_pct', 0.0):+.2f}%`"
        )

    tier_hdr = " | ".join(f"{t} (x fewer than Jacobi)" for t in tiers)
    tier_sep = " | ".join("---:" for _ in tiers)
    lines.extend(
        [
            "",
            "### Linear SPD-PCG Iterations in FP32 (CG vs Block-Jacobi vs GEODE 0004)",
            "`!`: stopped short of the tolerance. `>` and `>=`: the baseline did, so its count and the ratio are lower bounds. "
            f"The last two columns are `{tiers[-1]}`: Jacobi's wall time over its own, setup included in both, and `||b - Ax|| / ||b||`.",
            "",
            f"| Problem | CG | Jacobi | {tier_hdr} | Time vs Jacobi | True Rel Res |",
            f"|---|---:|---:| {tier_sep} |---:|---:|",
        ]
    )
    for pname, m in payload["Linear_PCG_Table"].items():
        cols = " | ".join(_iters_cell(m, t) for t in tiers)
        last = m["models"][tiers[-1]]
        lines.append(
            f"| {pname} | {_baseline_cell(m, 'cg')} | {_baseline_cell(m, 'jacobi')} | {cols} | "
            f"{last['time_speedup_vs_jacobi']:.2f}x | `{last['geode_true_rel_res']:.1e}` |"
        )

    lines.extend(
        [
            "",
            "### Linear SPD-PCG Iterations in FP64 (GEODE 0004 vs untuned smoothed-aggregation AMG)",
            "One matrix for all, free of FP32 rounding. `SA` needs `pyamg`, and reads the assembled matrix, which GEODE does not.",
            "",
            f"| Problem | DOFs | Jacobi | SA (Jacobi) | SA (Gauss-Seidel) | {' | '.join(tiers)} |",
            f"|---|---:|---:|---:|---:| {tier_sep} |",
        ]
    )
    for pname, m in payload["Linear_PCG_FP64_Table"].items():
        base_cols = " | ".join(_fp64_cell(m[b]) for b in ("jacobi", "sa_jacobi", "sa_gs"))
        cols = " | ".join(_fp64_cell(m["models"][t]) for t in tiers)
        lines.append(f"| {pname} | {m['dofs']} | {base_cols} | {cols} |")
    for t in tiers:
        s = payload["summary"][t]
        lines.append("")
        lines.append(
            f"**{t}** takes `{s['pcg64_gmean_iters']:.2f}` FP64 iterations (GMean). Jacobi takes "
            f"{_ratio_cell(s['pcg64_gmean_vs_jacobi'])} as many, SA (Jacobi) "
            f"{_ratio_cell(s['pcg64_gmean_vs_sa_jacobi'])}, SA (Gauss-Seidel) "
            f"{_ratio_cell(s['pcg64_gmean_vs_sa_gs'])}. Its FP32 speed in wall time, setup included, is "
            f"{s['pcg_gmean_time_vs_jacobi']:.2f}x Jacobi's."
        )

    lines.extend(
        [
            "",
            "### Track 9/20: Monolithic Added-Mass FSI & RHD Saddle-Point MINRES",
            f"| Problem | Contrast | Unp | Jacobi | {tier_hdr} | Rel Res |",
            f"|---|---:|---:|---:| {tier_sep} |---:|",
        ]
    )
    for sname, m in payload["Saddle_MINRES_Table"].items():
        cols = " | ".join(_iters_cell(m, t) for t in tiers)
        rel_r = m["models"][tiers[-1]].get("geode_rel_res", m["models"][tiers[-1]]["geode_res"])
        lines.append(
            f"| {sname} | {m['density_ratio']:.0f}x | {_baseline_cell(m, 'minres')} | "
            f"{_baseline_cell(m, 'jacobi')} | {cols} | `{rel_r:.2e}` |"
        )

    lines.extend(
        [
            "",
            "### Track 8/12: Adaptive-RG Galerkin V-Cycle Depth L(N) Mesh Scaling",
            f"| Grid | Nodes | Depth L | Jacobi | {tier_hdr} |",
            f"|---|---:|---:|---:| {tier_sep} |",
        ]
    )
    for rg in payload["Adaptive_RG_Scaling"]:
        cols = " | ".join(_iters_cell(rg, t) for t in tiers)
        lines.append(
            f"| {rg['grid_n']}x{rg['grid_n']} | {rg['num_nodes']} | {rg['rg_levels']} | "
            f"{_baseline_cell(rg, 'jacobi')} | {cols} |"
        )

    by_bench: dict[str, dict[str, dict]] = {}
    for r in payload["rows"]:
        by_bench.setdefault(r["benchmark"], {})[r["method"]] = r
    pl_hdr = " | ".join(f"{t} P-LBFGS E / ||g~||" for t in tiers)
    lines.extend(
        [
            "",
            "### 20-Scene Forward Nonlinear Benchmark (L-BFGS vs GEODE 0004 P-LBFGS)",
            f"| Benchmark | L-BFGS E / ||g~|| | {pl_hdr} |",
            f"|---|---:| {tier_sep} |",
        ]
    )
    for bname, mmap in by_bench.items():
        lb = mmap.get("L-BFGS")
        lb_s = f"{lb['final_energy']:.4f} / {lb['whitened_grad_norm']:.2e}" if lb else "-"
        cols = " | ".join(
            f"{mmap[f'{t}(P-LBFGS)']['final_energy']:.4f} / {mmap[f'{t}(P-LBFGS)']['whitened_grad_norm']:.2e} (pen={mmap[f'{t}(P-LBFGS)']['penetrations']})"
            if f"{t}(P-LBFGS)" in mmap
            else "-"
            for t in tiers
        )
        lines.append(f"| {bname} | {lb_s} | {cols} |")

    ift = payload["B7_IFT_Adjoint"]
    ift_parts = ", ".join(
        f"**{t}**={ift['models'][t]['geode_spd_cg_iters']} ({ift['models'][t]['cg_iter_speedup']:.2f}x, cos={ift['models'][t]['adjoint_cosine_similarity']})"
        for t in tiers
    )
    lines.append("")
    lines.append(
        f"**B7 IFT Adjoint**: Jacobi-PCG=`{ift['jacobi_cg_iters']}` iters ({ift['jacobi_ms']:.1f} ms) | {ift_parts}"
    )

    sgs = payload["Track10_Metriplectic_SGS"]
    sgs_parts = ", ".join(
        f"**{t}**={sgs['models'][t]['wall_ms']:.2f}ms (flux_err={sgs['models'][t]['rel_flux_err']:.4f}, clump_err={sgs['models'][t].get('clumping_rel_err', 0.0):.4f}, passive={sgs['models'][t]['e_tot_passive']})"
        for t in tiers
    )
    lines.append(
        f"**Track 10/19 Metriplectic SGS** (`{sgs['coarse_bricks']}` bricks): {sgs_parts}"
    )
    gates = payload.get("quality_gates") or {}
    if gates:
        lines.append(
            f"**Quality Gates (`{gates.get('target_tier', tiers[-1])}`)**: "
            f"0-pen=`{gates.get('zero_penetrations')}` | "
            f"pcg_converged=`{gates.get('pcg_all_converged')}` (fp64=`{gates.get('pcg64_all_converged')}`) | "
            f"max_pcg_rel=`{gates.get('max_pcg_rel_res')}` (true=`{gates.get('max_pcg_true_rel_res')}`) | "
            f"max_sad_rel=`{gates.get('max_saddle_rel_res')}` | "
            f"ift_cos>=0.99=`{gates.get('ift_cosine_ge_099')}` | "
            f"sgs_passive=`{gates.get('sgs_energy_passive')}`"
        )
    lines.append("")
    return "\n".join(lines)


def format_multi_model_ascii(payload: dict) -> str:
    """Format multi-model GEODE 0004 benchmark payload as fixed-width ASCII for stdout."""
    tiers: list[str] = payload["tiers"]
    lines = ["=== GEODE 0004 Multi-Tier Benchmark Summary ==="]
    lines.append(
        f"{'Model':14s} | {'Params':>7s} | {'KB':>6s} | {'PCG GMean':>9s} | {'vsJac':>6s} | {'Sad GMean':>9s} | {'IFT':>6s} | {'SGS Err':>7s} | {'Pens':>4s}"
    )
    lines.append("-" * 88)
    for t in tiers:
        s = payload["summary"][t]
        lines.append(
            f"{t:14s} | {s['params']:7,d} | {s['fp16_kb']:6.2f} | {s['pcg_gmean_iters']:9.2f} | "
            f"{s['pcg_gmean_vs_jacobi']:5.2f}x | {s['saddle_gmean_iters']:9.2f} | "
            f"{s['ift_speedup_vs_jacobi']:5.2f}x | {s['sgs_rel_flux_err']:7.4f} | {s.get('plbfgs_total_penetrations', 0):4d}"
        )
    lines.append("")
    hdr_t = " | ".join(f"{t:>14s}" for t in tiers)
    lines.append(f"{'Linear PCG Iterations (FP32)':32s} | {'CG':>5s} | {'Jac':>5s} | {hdr_t}")
    lines.append("-" * (48 + 17 * len(tiers)))
    for pname, m in payload["Linear_PCG_Table"].items():
        cols = " | ".join(f"{_iters_cell(m, t):>14s}" for t in tiers)
        lines.append(f"{pname:32s} | {_baseline_cell(m, 'cg'):>5s} | {_baseline_cell(m, 'jacobi'):>5s} | {cols}")
    lines.append("")
    lines.append(
        f"{'Linear PCG Iterations (FP64)':32s} | {'Jac':>5s} | {'SA-J':>5s} | {'SA-GS':>5s} | {hdr_t}"
    )
    lines.append("-" * (56 + 17 * len(tiers)))
    for pname, m in payload["Linear_PCG_FP64_Table"].items():
        base_cols = " | ".join(f"{_fp64_cell(m[b]):>5s}" for b in ("jacobi", "sa_jacobi", "sa_gs"))
        cols = " | ".join(f"{_fp64_cell(m['models'][t]):>14s}" for t in tiers)
        lines.append(f"{pname:32s} | {base_cols} | {cols}")
    lines.append("")
    lines.append(f"{'Track 9/20 Saddle MINRES':32s} | {'Unp':>5s} | {'Jac':>5s} | {hdr_t} | {'RelRes':>9s}")
    lines.append("-" * (60 + 17 * len(tiers)))
    for sname, m in payload["Saddle_MINRES_Table"].items():
        cols = " | ".join(f"{_iters_cell(m, t):>14s}" for t in tiers)
        rel_r = m["models"][tiers[-1]].get("geode_rel_res", m["models"][tiers[-1]]["geode_res"])
        lines.append(f"{sname:32s} | {_baseline_cell(m, 'minres'):>5s} | {_baseline_cell(m, 'jacobi'):>5s} | {cols} | {rel_r:9.2e}")
    return "\n".join(lines)


ABLATION_VARIANTS: list[tuple[str, GeodeConfig]] = [
    ("GEODE 0004 Core (Full)", GeodeConfig.core()),
    ("GEODE 0004 SPD-Core (T5/T13)", GeodeConfig.spd_core()),
    ("w/o Aniso Tensor Sheaf (T11)", GeodeConfig(use_aniso_tensor_sheaf=False)),
    ("w/o Galerkin Coarse (T12)", GeodeConfig(use_galerkin_coarse=False)),
    ("w/o Mult V-Cycle (T12)", GeodeConfig(use_multiplicative_vcycle=False)),
    ("w/o Coarsest Cholesky (T12)", GeodeConfig(use_coarsest_direct_solve=False)),
    ("w/o Native 6-DOF Gauge (T7A)", GeodeConfig(use_native_6dof_gauge=False)),
    ("w/o Aniso w_rot (T7B)", GeodeConfig(use_anisotropic_rot_weight=False)),
    ("w/o Adaptive RG Depth/MLP (T8)", GeodeConfig(adaptive_levels=False, use_continuous_rg_gain=False)),
    ("w/o Metriplectic SGS (T10)", GeodeConfig(use_metriplectic_sgs=False)),
    ("w/o 6-DOF Coarse (T1)", GeodeConfig(use_6dof_coarse=False, use_native_6dof_gauge=False)),
    ("w/o True Sheaf (T2)", GeodeConfig(use_true_sheaf=False)),
    ("w/o Gamblet Prol (T3)", GeodeConfig(use_smoothed_prolongation=False)),
    ("w/o Multigrid AMG", GeodeConfig(use_multigrid=False)),
]


def _nano_cfg(**overrides: Any) -> GeodeConfig:
    base = GeodeConfig.nano()
    kw = {k: getattr(base, k) for k in base.__dataclass_fields__}
    kw.update(overrides)
    return GeodeConfig(**kw)


NANO_ABLATION_VARIANTS: list[tuple[str, GeodeConfig]] = [
    ("GEODE 0004 Nano (Full)", GeodeConfig.nano()),
    ("Nano SPD-Only (w/o Stage1)", _nano_cfg(use_momentum_head=False, use_scalar_memory=False)),
    ("Nano w/o Aniso Tensor Sheaf (T11)", _nano_cfg(use_aniso_tensor_sheaf=False)),
    ("Nano w/o Galerkin Coarse (T12)", _nano_cfg(use_galerkin_coarse=False)),
    ("Nano w/o Mult V-Cycle (T12)", _nano_cfg(use_multiplicative_vcycle=False)),
    ("Nano w/o Coarsest Cholesky (T12)", _nano_cfg(use_coarsest_direct_solve=False)),
    ("Nano w/o Native 6-DOF Gauge (T7A)", _nano_cfg(use_native_6dof_gauge=False)),
    ("Nano w/o Aniso w_rot (T7B)", _nano_cfg(use_anisotropic_rot_weight=False)),
    ("Nano w/o Adaptive RG Depth/MLP (T8)", _nano_cfg(adaptive_levels=False, use_continuous_rg_gain=False)),
    ("Nano w/o Metriplectic SGS (T10)", _nano_cfg(use_metriplectic_sgs=False)),
    ("Nano w/o 6-DOF Coarse (T1)", _nano_cfg(use_6dof_coarse=False, use_native_6dof_gauge=False)),
    ("Nano w/o True Sheaf (T2)", _nano_cfg(use_true_sheaf=False)),
    ("Nano w/o Gamblet Prol (T3)", _nano_cfg(use_smoothed_prolongation=False)),
    ("Nano w/o Multigrid AMG", _nano_cfg(use_multigrid=False)),
]


def run_ablation_study(
    train_steps: int = 200,
    device: str = "cpu",
    eval_iters: int = 10,
    variant_indices: Optional[list[int]] = None,
    batch_size: int = 1,
    accum_steps: int = 4,
    compile_operator: bool = False,
    variants: Optional[list[tuple[str, GeodeConfig]]] = None,
    pcg_num_probes: int = 2,
    pool_size: int = 32,
    defer_pool_refresh: bool = False,
) -> list[dict]:
    """Run controlled GEODE 0004 ablations isolating Tracks 1–15 (supports GPU sharding & Nano variants)."""
    var_list = variants if variants is not None else ABLATION_VARIANTS
    selected = (
        [var_list[i] for i in variant_indices]
        if variant_indices is not None
        else var_list
    )
    eval_scenes = build_commercial_suite(device=device, scale="fast")
    bar_sc, bar_st = make_3d_bending_bar_scene(nx=8, ny=2, nz=2, device=device)
    bar_hvp = bar_sc.build_cached_hvp(bar_st)
    bar_base: Optional[dict] = None
    results = []
    for label, cfg in selected:
        solver = GeodeSolver(cfg)
        train_geode(
            solver,
            TrainConfig(
                total_steps=train_steps,
                batch_size=batch_size,
                accum_steps=accum_steps,
                pcg_num_probes=pcg_num_probes,
                pool_size=max(pool_size, batch_size * 4),
                defer_pool_refresh=defer_pool_refresh,
                compile_operator=compile_operator,
                device=device,
                log_every=0,
                seed=42,
            ),
        )
        mean_w_grad = 0.0
        mean_drop = 0.0
        total_pens = 0
        for _name, (sc, st0) in eval_scenes:
            rep = solve_geode_plbfgs(solver, sc, st0, iters=eval_iters)
            mean_w_grad += rep.whitened_grad_norm
            mean_drop += (rep.initial_energy - rep.final_energy) / max(abs(rep.initial_energy), 1e-4)
            total_pens += rep.penetrations
        bar_pcg = benchmark_linear_pcg(
            solver,
            bar_sc,
            bar_st,
            max_iters=120,
            tol=1e-6,
            precomputed_baselines=bar_base,
            cached_hvp=bar_hvp,
        )
        if bar_base is None:
            bar_base = bar_pcg
        n_s = len(eval_scenes)
        results.append(
            {
                "variant": label,
                "params": solver.num_parameters(),
                "fp16_kb": round(solver.footprint_bytes_fp16() / 1024.0, 2),
                "mean_whitened_grad": float(f"{mean_w_grad / n_s:.4e}"),
                "mean_rel_energy_drop": round(mean_drop / n_s, 4),
                "bar_pcg_iters": bar_pcg["geode_iters"],
                "total_penetrations": total_pens,
            }
        )
    return results


def format_markdown_table(payload: dict) -> str:
    """Format GEODE 0004 benchmark payload as valid GitHub Markdown."""
    lines = [
        "",
        "### Forward 4D Multiphysics Benchmark (GEODE 0004)",
        "| Benchmark | Method | Params | FP16 KB | Iters | Time (ms) | E_final | Whitened g_norm | Pens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["rows"]:
        lines.append(
            f"| {r['benchmark']} | {r['method']} | {r['params']:,} | {r['fp16_kb']:.1f} | "
            f"{r['iters']} | {r['wall_ms']:.2f} | {r['final_energy']:.5f} | "
            f"{r['whitened_grad_norm']:.2e} | {r['penetrations']} |"
        )
    if "Linear_PCG_Table" in payload:
        lines.extend(
            [
                "",
                "### Linear SPD-PCG Acceptance Table (CG vs Block-Jacobi vs GEODE 0004)",
                "| Problem | CG Iters | Jacobi Iters | GEODE 0004 Iters | Lvls | vs Jacobi | vs CG | Build (ms) | Solve (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pname, m in payload["Linear_PCG_Table"].items():
            lines.append(
                f"| {pname} | {_baseline_cell(m, 'cg')} | {_baseline_cell(m, 'jacobi')} | **{m['geode_iters']}** | "
                f"{m.get('geode_levels', 3)} | **{m['speedup_vs_jacobi']:.2f}x** | {m['speedup_vs_cg']:.2f}x | "
                f"{m['geode_build_ms']:.2f} | {m['geode_solve_ms']:.2f} |"
            )

    if "Saddle_MINRES_Table" in payload:
        lines.extend(
            [
                "",
                "### Track 9: Monolithic Added-Mass FSI Saddle-Point MINRES (Shared-Weight 2-Block Schur)",
                "| Problem | rho_f/rho_s | MINRES | Block-Jacobi | GEODE 0004 Schur | vs Jacobi | vs MINRES |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sname, m in payload["Saddle_MINRES_Table"].items():
            lines.append(
                f"| {sname} | {m['density_ratio']:.0f}x | {_baseline_cell(m, 'minres')} | {_baseline_cell(m, 'jacobi')} | "
                f"**{m['geode_iters']}** | **{m['speedup_vs_jacobi']:.2f}x** | {m['speedup_vs_minres']:.2f}x |"
            )

    if "Adaptive_RG_Scaling" in payload:
        lines.extend(
            [
                "",
                "### Track 8/12: Adaptive-RG Galerkin V-Cycle Depth L(N) Mesh Scaling",
                "| Grid | Nodes | RG Depth L | Jacobi PCG | GEODE 0004 PCG | vs Jacobi |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for rg in payload["Adaptive_RG_Scaling"]:
            lines.append(
                f"| {rg['grid_n']}x{rg['grid_n']} | {rg['num_nodes']} | {rg['rg_levels']} | "
                f"{_baseline_cell(rg, 'jacobi')} | **{rg['geode_iters']}** | **{rg['speedup_vs_jacobi']:.2f}x** |"
            )

    ift = payload["B7_IFT_Adjoint"]
    speedup = ift.get("cg_iter_speedup", round(ift["jacobi_cg_iters"] / max(ift["geode_spd_cg_iters"], 1), 2))
    lines.append("")
    lines.append(
        f"**B7 IFT Adjoint Backward Pass**: Jacobi-PCG = `{ift['jacobi_cg_iters']}` iters "
        f"({ift['jacobi_ms']:.2f} ms) vs **GEODE 0004 SPD-PCG** = `{ift['geode_spd_cg_iters']}` iters "
        f"({ift['geode_spd_ms']:.2f} ms, **{speedup:.2f}x fewer CG iters**) | "
        f"cosine sim = `{ift['adjoint_cosine_similarity']}`"
    )
    if "Track10_Metriplectic_SGS" in payload:
        sgs = payload["Track10_Metriplectic_SGS"]
        lines.append(
            f"**Track 10 Metriplectic SGS** (`{sgs['coarse_bricks']}` bricks = `{sgs['equiv_fine_voxels']:,}` equiv voxels): "
            f"`{sgs['wall_ms']:.3f} ms` | momentum_drift = `{sgs['momentum_drift']}` | "
            f"e_tot_passive = `{sgs['e_tot_passive']}` | rev_flux = `{sgs['rev_flux_norm']}` | "
            f"backscatter_ke = `{sgs['backscatter_ke']}` | rel_flux_err = `{sgs['rel_flux_err']}`"
        )
    lines.append("")
    return "\n".join(lines)


def format_ascii_table(payload: dict) -> str:
    """Format GEODE 0004 benchmark payload as a crisp fixed-width ASCII table for stdout."""
    header = (
        f"{'Benchmark':28s} | {'Method':18s} | {'Params':>7s} | {'KB':>5s} | {'It':>2s} | "
        f"{'Time(ms)':>8s} | {'E_final':>10s} | {'||g~||':>9s} | {'Pen':>3s}"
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
    if "Linear_PCG_Table" in payload:
        lines.append(sep)
        lines.append(
            f"{'Linear PCG Problem':32s} | {'CG':>4s} | {'Jac':>4s} | {'GEO4':>4s} | {'Lv':>2s} | {'vsJac':>6s} | {'Build':>7s} | {'Solve':>7s}"
        )
        for pname, m in payload["Linear_PCG_Table"].items():
            lines.append(
                f"{pname:32s} | {m['cg_iters']:4d} | {m['jacobi_iters']:4d} | {m['geode_iters']:4d} | "
                f"{m.get('geode_levels', 3):2d} | {m['speedup_vs_jacobi']:5.2f}x | "
                f"{m['geode_build_ms']:6.2f} | {m['geode_solve_ms']:6.2f}"
            )
    if "Saddle_MINRES_Table" in payload:
        lines.append(sep)
        lines.append(
            f"{'Track 9 Saddle MINRES':32s} | {'Unp':>4s} | {'Jac':>4s} | {'GEO4':>4s} | {'vsJac':>6s} | {'vsUnp':>6s}"
        )
        for sname, m in payload["Saddle_MINRES_Table"].items():
            lines.append(
                f"{sname:32s} | {m['minres_iters']:4d} | {m['jacobi_iters']:4d} | {m['geode_iters']:4d} | "
                f"{m['speedup_vs_jacobi']:5.2f}x | {m['speedup_vs_minres']:5.2f}x"
            )
    if "Adaptive_RG_Scaling" in payload:
        lines.append(sep)
        lines.append(
            f"{'Track 8/12 Adaptive RG Grid':24s} | {'Nodes':>6s} | {'Depth':>5s} | {'Jac':>4s} | {'GEO4':>4s} | {'vsJac':>6s}"
        )
        for rg in payload["Adaptive_RG_Scaling"]:
            g_lbl = f"{rg['grid_n']}x{rg['grid_n']}"
            lines.append(
                f"{g_lbl:24s} | {rg['num_nodes']:6d} | {rg['rg_levels']:5d} | "
                f"{rg['jacobi_iters']:4d} | {rg['geode_iters']:4d} | {rg['speedup_vs_jacobi']:5.2f}x"
            )
    ift = payload["B7_IFT_Adjoint"]
    speedup = ift.get("cg_iter_speedup", round(ift["jacobi_cg_iters"] / max(ift["geode_spd_cg_iters"], 1), 2))
    lines.append(sep)
    lines.append(
        f"B7 IFT Adjoint: Jacobi-PCG = {ift['jacobi_cg_iters']} iters ({ift['jacobi_ms']:.2f} ms) vs "
        f"GEODE 0004 SPD-PCG = {ift['geode_spd_cg_iters']} iters ({ift['geode_spd_ms']:.2f} ms, "
        f"{speedup:.2f}x fewer CG iters) | cos_sim = {ift['adjoint_cosine_similarity']}"
    )
    return "\n".join(lines)
