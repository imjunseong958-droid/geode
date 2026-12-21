"""Commercial-Grade 14-Benchmark 4D Torture Suite, Linear PCG / Saddle MINRES / RG Scaling & Ablation Runner."""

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
    benchmark_adaptive_rg_scaling,
    benchmark_linear_pcg,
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
from geode.train import TrainConfig, _ensure_safe_cuda_linalg_backend, train_geode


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
        pcg_table[pname] = benchmark_linear_pcg(geode_solver, psc, pst, max_iters=pcg_max, tol=pcg_tol)

    # Track 9/20: Monolithic Added-Mass FSI + RHD P1/VEF Saddle-Point MINRES Table
    sad_n = 6 if scale == "paper" else 4
    sad_max = 220 if scale == "paper" else 140
    sad_tol = 1e-5  # FP32 attainable Lanczos accuracy for kappa ~ 1e5 indefinite saddle systems
    saddle_table: dict[str, dict] = {}
    for label, ratio in (("Saddle_FSI_AddedMass_10x", 10.0), ("Saddle_FSI_AddedMass_100x", 100.0)):
        prob = make_monolithic_fsi_saddle_scene(
            nx=sad_n, ny=sad_n, nz=sad_n, plate_n=3, rho_fluid=ratio, rho_solid=1.0, device=device
        )
        saddle_table[label] = benchmark_saddle_minres(geode_solver, prob, max_iters=sad_max, tol=sad_tol)
    rhd_prob = make_rhd_p1_vef_saddle_scene(
        nx=sad_n, ny=sad_n, nz=sad_n, optical_contrast=1.0e4, albedo=0.99, device=device
    )
    saddle_table["Saddle_RHD_P1_VEF_1e4"] = benchmark_saddle_minres(
        geode_solver, rhd_prob, max_iters=sad_max, tol=sad_tol
    )

    # Track 8: Adaptive-RG O(N) Multiscale Depth Scaling Table
    rg_grids = (8, 16, 24) if scale == "paper" else (6, 10, 14)
    rg_scaling = benchmark_adaptive_rg_scaling(
        geode_solver, grid_sizes=rg_grids, device=device, max_iters=pcg_max, tol=pcg_tol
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
    """Construct the 12 canonical Linear SPD-PCG acceptance scenes (mechanics + radiative VEF + SSS + acoustic)."""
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


def run_multi_model_benchmark_suite(
    models: dict[str, GeodeSolver],
    device: str | torch.device = "cpu",
    scale: str = "fast",
    iters: int = 10,
    out_json: Optional[str | Path] = None,
) -> dict:
    """Run the complete GEODE 0002 benchmark suite across multiple tiers (e.g. Nano / Core / Pro)
    computing every classical baseline (VBD, L-BFGS, Newton-PCG, CG, Block-Jacobi, MINRES, IFT-Jacobi)
    and cached HVP/matvec ONCE for ~3x faster apples-to-apples multi-tier evaluation.
    """
    import math as _math
    from geode.baselines import _build_solver_hierarchy

    if not models:
        raise ValueError("run_multi_model_benchmark_suite requires at least one model")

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

    # 1. Forward 14-Scene Nonlinear Suite (classical baselines computed ONCE)
    suite = build_commercial_suite(device=device, scale=scale)
    rows: list[BenchRow] = []
    for name, (scene, state0) in suite:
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
    pcg_cases = _build_pcg_cases(device=device, scale=scale)
    pcg_table: dict[str, dict] = {}
    for pname, (psc, pst) in pcg_cases:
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
            )
            if base_res is None:
                base_res = res
            per_tier[t] = {
                "geode_iters": res["geode_iters"],
                "geode_levels": res["geode_levels"],
                "geode_build_ms": res["geode_build_ms"],
                "geode_solve_ms": res["geode_solve_ms"],
                "geode_res": res["geode_res"],
                "speedup_vs_jacobi": res["speedup_vs_jacobi"],
                "speedup_vs_cg": res["speedup_vs_cg"],
            }
        assert base_res is not None
        pcg_table[pname] = {
            "cg_iters": base_res["cg_iters"],
            "cg_ms": base_res["cg_ms"],
            "jacobi_iters": base_res["jacobi_iters"],
            "jacobi_ms": base_res["jacobi_ms"],
            "models": per_tier,
        }

    # 3. Track 9/20 Saddle-Point MINRES Table (Unpreconditioned, Block-Jacobi, & cached_matvec computed ONCE)
    sad_n = 6 if scale == "paper" else 4
    sad_max = 220 if scale == "paper" else 140
    sad_tol = 1e-5
    saddle_table: dict[str, dict] = {}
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
            )
            if base_s is None:
                base_s = res
            per_tier_s[t] = {
                "geode_iters": res["geode_iters"],
                "geode_build_ms": res["geode_build_ms"],
                "geode_solve_ms": res["geode_solve_ms"],
                "geode_res": res["geode_res"],
                "speedup_vs_jacobi": res["speedup_vs_jacobi"],
                "speedup_vs_minres": res["speedup_vs_minres"],
            }
        assert base_s is not None
        saddle_table[label] = {
            "density_ratio": base_s["density_ratio"],
            "minres_iters": base_s["minres_iters"],
            "minres_ms": base_s["minres_ms"],
            "jacobi_iters": base_s["jacobi_iters"],
            "jacobi_ms": base_s["jacobi_ms"],
            "models": per_tier_s,
        }

    # 4. Track 8/12 Adaptive-RG Scaling (Jacobi baseline computed ONCE per grid size)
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
                    "models": {},
                },
            )
            entry["models"][t] = {
                "geode_iters": r["geode_iters"],
                "speedup_vs_jacobi": r["speedup_vs_jacobi"],
                "geode_solve_ms": r["geode_solve_ms"],
            }
    rg_scaling = [rg_by_grid[gn] for gn in rg_grids]

    # 5. B7 IFT Adjoint (shared converged state + single Jacobi baseline)
    scene_ift, st0_ift = make_coupled_multiphysics_scene(
        cloth_n=12 if scale == "paper" else 8, rigid_mass=20.0, device=device
    )
    rep_star = solve_geode(models[tier_names[0]], scene_ift, st0_ift, iters=8, polish_newton_pcg_steps=2)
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

    # 6. Track 10/19 Metriplectic SGS + Optical Clumping (shared fluid graph across all tiers)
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

    # 7. Per-tier aggregate summary
    summary: dict[str, dict] = {}
    for t in tier_names:
        pcg_its = [max(int(v["models"][t]["geode_iters"]), 1) for v in pcg_table.values()]
        pcg_sp = [max(float(v["models"][t]["speedup_vs_jacobi"]), 1e-6) for v in pcg_table.values()]
        sad_its = [max(int(v["models"][t]["geode_iters"]), 1) for v in saddle_table.values()]
        summary[t] = {
            **model_info[t],
            "pcg_gmean_iters": round(_math.exp(sum(_math.log(x) for x in pcg_its) / len(pcg_its)), 2),
            "pcg_gmean_vs_jacobi": round(_math.exp(sum(_math.log(x) for x in pcg_sp) / len(pcg_sp)), 2),
            "saddle_gmean_iters": round(_math.exp(sum(_math.log(x) for x in sad_its) / len(sad_its)), 2),
            "ift_speedup_vs_jacobi": ift_models[t]["cg_iter_speedup"],
            "sgs_rel_flux_err": sgs_models[t]["rel_flux_err"],
        }

    payload = {
        "scale": scale,
        "iters": iters,
        "tiers": tier_names,
        "models": model_info,
        "summary": summary,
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


def format_multi_model_markdown(payload: dict) -> str:
    """Format multi-tier GEODE 0003 benchmark payload (Nano / Core / Pro) as GitHub Markdown."""
    tiers: list[str] = payload["tiers"]
    lines = [
        "",
        "### GEODE 0003 Lineup Summary (Shared Classical Baselines)",
        "| Tier | Params | FP16 KB | PCG GMean Iters | PCG GMean vs Jacobi | Saddle GMean Iters | IFT vs Jacobi | SGS Rel Err |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in tiers:
        s = payload["summary"][t]
        lines.append(
            f"| **{t}** | {s['params']:,} | {s['fp16_kb']:.2f} | **{s['pcg_gmean_iters']:.2f}** | "
            f"**{s['pcg_gmean_vs_jacobi']:.2f}x** | {s['saddle_gmean_iters']:.2f} | "
            f"{s['ift_speedup_vs_jacobi']:.2f}x | {s['sgs_rel_flux_err']:.4f} |"
        )

    tier_hdr = " | ".join(f"{t} (vsJac)" for t in tiers)
    tier_sep = " | ".join("---:" for _ in tiers)
    lines.extend(
        [
            "",
            "### Linear SPD-PCG Comparison (CG vs Block-Jacobi vs GEODE 0003 Tiers)",
            f"| Problem | CG | Jacobi | {tier_hdr} |",
            f"|---|---:|---:| {tier_sep} |",
        ]
    )
    for pname, m in payload["Linear_PCG_Table"].items():
        cols = " | ".join(
            f"**{m['models'][t]['geode_iters']}** ({m['models'][t]['speedup_vs_jacobi']:.2f}x)" for t in tiers
        )
        lines.append(f"| {pname} | {m['cg_iters']} | {m['jacobi_iters']} | {cols} |")

    lines.extend(
        [
            "",
            "### Track 9: Monolithic Added-Mass FSI Saddle-Point MINRES",
            f"| Problem | rho_f/rho_s | Unp | Jacobi | {tier_hdr} |",
            f"|---|---:|---:|---:| {tier_sep} |",
        ]
    )
    for sname, m in payload["Saddle_MINRES_Table"].items():
        cols = " | ".join(
            f"**{m['models'][t]['geode_iters']}** ({m['models'][t]['speedup_vs_jacobi']:.2f}x)" for t in tiers
        )
        lines.append(
            f"| {sname} | {m['density_ratio']:.0f}x | {m['minres_iters']} | {m['jacobi_iters']} | {cols} |"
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
        cols = " | ".join(
            f"**{rg['models'][t]['geode_iters']}** ({rg['models'][t]['speedup_vs_jacobi']:.2f}x)" for t in tiers
        )
        lines.append(
            f"| {rg['grid_n']}x{rg['grid_n']} | {rg['num_nodes']} | {rg['rg_levels']} | {rg['jacobi_iters']} | {cols} |"
        )

    # 14-Scene Forward P-LBFGS comparison
    by_bench: dict[str, dict[str, dict]] = {}
    for r in payload["rows"]:
        by_bench.setdefault(r["benchmark"], {})[r["method"]] = r
    pl_hdr = " | ".join(f"{t} P-LBFGS ||g~||" for t in tiers)
    lines.extend(
        [
            "",
            "### 14-Scene Forward Nonlinear Benchmark (L-BFGS vs GEODE 0003 P-LBFGS)",
            f"| Benchmark | L-BFGS ||g~|| | {pl_hdr} |",
            f"|---|---:| {tier_sep} |",
        ]
    )
    for bname, mmap in by_bench.items():
        lb = mmap.get("L-BFGS")
        lb_s = f"{lb['whitened_grad_norm']:.2e}" if lb else "-"
        cols = " | ".join(
            f"{mmap[f'{t}(P-LBFGS)']['whitened_grad_norm']:.2e} (pen={mmap[f'{t}(P-LBFGS)']['penetrations']})"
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
        f"**{t}**={sgs['models'][t]['wall_ms']:.2f}ms (err={sgs['models'][t]['rel_flux_err']:.4f}, passive={sgs['models'][t]['e_tot_passive']})"
        for t in tiers
    )
    lines.append(
        f"**Track 10 Metriplectic SGS** (`{sgs['coarse_bricks']}` bricks): {sgs_parts}"
    )
    lines.append("")
    return "\n".join(lines)


def format_multi_model_ascii(payload: dict) -> str:
    """Format multi-tier GEODE 0003 benchmark payload as fixed-width ASCII for stdout."""
    tiers: list[str] = payload["tiers"]
    lines = ["=== GEODE 0003 Multi-Tier Benchmark Summary ==="]
    lines.append(
        f"{'Tier':12s} | {'Params':>7s} | {'KB':>6s} | {'PCG GMean':>9s} | {'vsJac':>6s} | {'Sad GMean':>9s} | {'IFT':>6s} | {'SGS Err':>7s}"
    )
    lines.append("-" * 78)
    for t in tiers:
        s = payload["summary"][t]
        lines.append(
            f"{t:12s} | {s['params']:7,d} | {s['fp16_kb']:6.2f} | {s['pcg_gmean_iters']:9.2f} | "
            f"{s['pcg_gmean_vs_jacobi']:5.2f}x | {s['saddle_gmean_iters']:9.2f} | "
            f"{s['ift_speedup_vs_jacobi']:5.2f}x | {s['sgs_rel_flux_err']:7.4f}"
        )
    lines.append("")
    hdr_t = " | ".join(f"{t:>12s}" for t in tiers)
    lines.append(f"{'Linear PCG Problem':32s} | {'CG':>4s} | {'Jac':>4s} | {hdr_t}")
    lines.append("-" * (46 + 15 * len(tiers)))
    for pname, m in payload["Linear_PCG_Table"].items():
        cols = " | ".join(
            f"{m['models'][t]['geode_iters']:4d} ({m['models'][t]['speedup_vs_jacobi']:4.1f}x)" for t in tiers
        )
        lines.append(f"{pname:32s} | {m['cg_iters']:4d} | {m['jacobi_iters']:4d} | {cols}")
    lines.append("")
    lines.append(f"{'Track 9 Saddle MINRES':32s} | {'Unp':>4s} | {'Jac':>4s} | {hdr_t}")
    lines.append("-" * (46 + 15 * len(tiers)))
    for sname, m in payload["Saddle_MINRES_Table"].items():
        cols = " | ".join(
            f"{m['models'][t]['geode_iters']:4d} ({m['models'][t]['speedup_vs_jacobi']:4.1f}x)" for t in tiers
        )
        lines.append(f"{sname:32s} | {m['minres_iters']:4d} | {m['jacobi_iters']:4d} | {cols}")
    return "\n".join(lines)


ABLATION_VARIANTS: list[tuple[str, GeodeConfig]] = [
    ("GEODE 0003 Core (Full)", GeodeConfig.core()),
    ("GEODE 0003 SPD-Core (T5/T13)", GeodeConfig.spd_core()),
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


def run_ablation_study(
    train_steps: int = 200,
    device: str = "cpu",
    eval_iters: int = 10,
    variant_indices: Optional[list[int]] = None,
    batch_size: int = 1,
    accum_steps: int = 4,
    compile_operator: bool = False,
) -> list[dict]:
    """Run the controlled GEODE 0003 ablation study isolating Tracks 1–15 (supports GPU sharding via `variant_indices`)."""
    selected = (
        [ABLATION_VARIANTS[i] for i in variant_indices]
        if variant_indices is not None
        else ABLATION_VARIANTS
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
    """Format GEODE 0003 benchmark payload as valid GitHub Markdown."""
    lines = [
        "",
        "### Forward 4D Multiphysics Benchmark (GEODE 0003)",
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
                "### Linear SPD-PCG Acceptance Table (CG vs Block-Jacobi vs GEODE 0003)",
                "| Problem | CG Iters | Jacobi Iters | GEODE 0003 Iters | Lvls | vs Jacobi | vs CG | Build (ms) | Solve (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pname, m in payload["Linear_PCG_Table"].items():
            lines.append(
                f"| {pname} | {m['cg_iters']} | {m['jacobi_iters']} | **{m['geode_iters']}** | "
                f"{m.get('geode_levels', 3)} | **{m['speedup_vs_jacobi']:.2f}x** | {m['speedup_vs_cg']:.2f}x | "
                f"{m['geode_build_ms']:.2f} | {m['geode_solve_ms']:.2f} |"
            )

    if "Saddle_MINRES_Table" in payload:
        lines.extend(
            [
                "",
                "### Track 9: Monolithic Added-Mass FSI Saddle-Point MINRES (Shared-Weight 2-Block Schur)",
                "| Problem | rho_f/rho_s | MINRES | Block-Jacobi | GEODE 0003 Schur | vs Jacobi | vs MINRES |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sname, m in payload["Saddle_MINRES_Table"].items():
            lines.append(
                f"| {sname} | {m['density_ratio']:.0f}x | {m['minres_iters']} | {m['jacobi_iters']} | "
                f"**{m['geode_iters']}** | **{m['speedup_vs_jacobi']:.2f}x** | {m['speedup_vs_minres']:.2f}x |"
            )

    if "Adaptive_RG_Scaling" in payload:
        lines.extend(
            [
                "",
                "### Track 8/12: Adaptive-RG Galerkin V-Cycle Depth L(N) Mesh Scaling",
                "| Grid | Nodes | RG Depth L | Jacobi PCG | GEODE 0003 PCG | vs Jacobi |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for rg in payload["Adaptive_RG_Scaling"]:
            lines.append(
                f"| {rg['grid_n']}x{rg['grid_n']} | {rg['num_nodes']} | {rg['rg_levels']} | "
                f"{rg['jacobi_iters']} | **{rg['geode_iters']}** | **{rg['speedup_vs_jacobi']:.2f}x** |"
            )

    ift = payload["B7_IFT_Adjoint"]
    speedup = ift.get("cg_iter_speedup", round(ift["jacobi_cg_iters"] / max(ift["geode_spd_cg_iters"], 1), 2))
    lines.append("")
    lines.append(
        f"**B7 IFT Adjoint Backward Pass**: Jacobi-PCG = `{ift['jacobi_cg_iters']}` iters "
        f"({ift['jacobi_ms']:.2f} ms) vs **GEODE 0003 SPD-PCG** = `{ift['geode_spd_cg_iters']}` iters "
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
    """Format GEODE 0003 benchmark payload as a crisp fixed-width ASCII table for stdout."""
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
        f"GEODE 0003 SPD-PCG = {ift['geode_spd_cg_iters']} iters ({ift['geode_spd_ms']:.2f} ms, "
        f"{speedup:.2f}x fewer CG iters) | cos_sim = {ift['adjoint_cosine_similarity']}"
    )
    return "\n".join(lines)
