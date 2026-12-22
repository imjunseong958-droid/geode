"""Rigorous mathematical invariant, Tracks 1–15 (Anderson-Duffin, Galerkin V-Cycle, Residual-Free SPD, RG Fixed-Point, Decoupled Spectral Training, 6-DOF Gauge, Adaptive-RG, Schur, Metriplectic), falsification, and smoke tests for GEODE 0002."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from geode.baselines import (
    VanillaNedoBaseline,
    benchmark_adaptive_rg_scaling,
    benchmark_linear_pcg,
    benchmark_saddle_minres,
    solve_geode,
    solve_geode_pdhg_friction,
    solve_geode_plbfgs,
    solve_ift_adjoint,
)
from geode.benchmarks import format_ascii_table, format_markdown_table, run_benchmark_suite
from geode.kmdl import export_geode_to_kmdl, verify_and_read_kmdl
from geode.math_utils import (
    anderson_duffin_parallel_sum,
    skew,
    so3_exp,
    so3_log,
    sym_pinv_sqrt,
    sym_psd_sqrt,
    sym_sqrt_and_inv_sqrt,
)
from geode.model import GeodeConfig, GeodeSolver, GeodeStepState, _apply_surrogate_sheaf_op
from geode.physics import (
    make_3d_bending_bar_scene,
    make_cayley_dirac_hybrid_port_scene,
    make_cloth_scene,
    make_coarse_brick_fluid_fsi_scene,
    make_coarse_fluid_velocity_graph,
    make_cosserat_rod_scene,
    make_coupled_multiphysics_scene,
    make_fluid_buoyancy_scene,
    make_kirchhoff_bending_shell_scene,
    make_mesh_sss_scene,
    make_metriplectic_fluid_graph,
    make_monolithic_fsi_saddle_scene,
    make_mpm_elastoplastic_grid_scene,
    make_multiphase_variable_density_scene,
    make_multiroom_acoustic_diffusion_scene,
    make_radiative_vef_cloud_scene,
    make_rigid_stack_and_fracture_scene,
    make_surface_radiosity_dsa_scene,
    make_tet_softbody_scene,
    make_vibro_acoustic_scene,
)
from geode.sheaf import (
    EDGE_ELASTIC,
    EDGE_TIMOSHENKO_6DOF,
    FIBER_DEFORMABLE,
    FIBER_RIGID_6DOF,
    FIBER_RIGID_ANG,
    FIBER_ROD_FRAME,
    FIBER_SCALAR_FIELD,
    AmgHierarchy,
    SheafEdgeBatch,
    SheafGraph,
    build_amg_hierarchy,
    prolongate_vec,
    refresh_amg_metrics,
    restrict_vec,
    stalk_lane_mask,
)
from geode.train import TrainConfig, train_geode


@pytest.fixture(autouse=True)
def _reset_rng_state() -> None:
    """Guarantee test-order-independent deterministic RNG state across the entire suite."""
    torch.manual_seed(0)


def _random_orthogonal(seed: int = 0, proper: bool = True, dtype=torch.float64) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    A = torch.randn((3, 3), generator=g, dtype=dtype)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diag(R)).unsqueeze(0)
    if proper and torch.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    if not proper and torch.linalg.det(Q) > 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def _rotate_graph_parity_graded(
    graph: SheafGraph, R: torch.Tensor
) -> tuple[SheafGraph, callable]:
    """Apply an arbitrary orthogonal transformation R in O(3) (proper or det(R)=-1 reflection)
    with exact Cl_{3,0} parity grading:
      - Grade 0 (scalar): invariant
      - Grade 1 (polar):  v -> R v
      - Grade 2 (axial):  w -> det(R) * R w
    """
    det_r = float(torch.linalg.det(R).item())
    s_ax = 1.0 if det_r > 0.0 else -1.0
    R_ax = s_ax * R
    eye3 = torch.eye(3, dtype=R.dtype, device=R.device)

    fk = graph.fiber_kind
    N = graph.num_nodes
    U = torch.empty((N, 3, 3), dtype=R.dtype, device=R.device)
    for i in range(N):
        k = int(fk[i].item())
        if k == FIBER_SCALAR_FIELD:
            U[i] = eye3
        elif k in (FIBER_RIGID_ANG, FIBER_ROD_FRAME):
            U[i] = R_ax
        else:
            U[i] = R

    def rot_node_vec(v: torch.Tensor) -> torch.Tensor:
        return torch.bmm(U, v.unsqueeze(-1)).squeeze(-1)

    def rot_node_mat(M: torch.Tensor) -> torch.Tensor:
        return torch.bmm(U, torch.bmm(M, U.transpose(-1, -2)))

    # Rotate edge restriction maps: J_src' = U_edge @ J_src @ U_src^T
    edges = graph.edges
    J_src_rot = None
    J_dst_rot = None
    if edges.J_src is not None and edges.J_dst is not None:
        E = edges.num_edges
        U_edge = torch.empty((E, 3, 3), dtype=R.dtype, device=R.device)
        for e in range(E):
            ek = int(edges.edge_kind[e].item())
            if ek in (4, 5):  # EDGE_SCALAR_FLUX, EDGE_FSI_COUPLE -> scalar lane 0 invariant
                U_edge[e] = eye3
            else:
                ku = int(fk[edges.src[e]].item())
                U_edge[e] = R_ax if ku in (FIBER_RIGID_ANG, FIBER_ROD_FRAME) else R
        J_src_rot = torch.bmm(U_edge, torch.bmm(edges.J_src, U[edges.src].transpose(-1, -2)))
        J_dst_rot = torch.bmm(U_edge, torch.bmm(edges.J_dst, U[edges.dst].transpose(-1, -2)))

    rot_edges = SheafEdgeBatch(
        src=edges.src,
        dst=edges.dst,
        stiffness=edges.stiffness,
        rest_len=edges.rest_len,
        edge_dir=edges.edge_dir @ R.T,
        strain=edges.strain,
        edge_kind=edges.edge_kind,
        J_src=J_src_rot,
        J_dst=J_dst_rot,
        iso_ratio=edges.iso_ratio,
        stiffness_rot=edges.stiffness_rot,
        edge_aniso=edges.edge_aniso,
        edge_mid=(edges.edge_mid @ R.T) if edges.edge_mid is not None else None,
    )

    D_r6_rot = None
    if graph.rigid_pairs is not None and graph.D_rigid6 is not None and graph.rigid_pairs.numel() > 0:
        U6 = torch.zeros((6, 6), dtype=R.dtype, device=R.device)
        U6[:3, :3] = R
        U6[3:, 3:] = R_ax
        U6_b = U6.unsqueeze(0).expand(graph.D_rigid6.shape[0], 6, 6)
        D_r6_rot = torch.bmm(U6_b, torch.bmm(graph.D_rigid6, U6_b.transpose(-1, -2)))

    rot_graph = SheafGraph(
        num_nodes=graph.num_nodes,
        fiber_kind=graph.fiber_kind,
        free_mask=graph.free_mask,
        D_phys=rot_node_mat(graph.D_phys),
        stiff_ratio=graph.stiff_ratio,
        edges=rot_edges,
        rigid_pairs=graph.rigid_pairs,
        D_rigid6=D_r6_rot,
        D_mass=rot_node_mat(graph.D_mass) if graph.D_mass is not None else None,
        D_ext=rot_node_mat(graph.D_ext) if graph.D_ext is not None else None,
        node_pos=(graph.node_pos @ R.T) if graph.node_pos is not None else None,
        nullspace_zero_mean=graph.nullspace_zero_mean,
        node_radius=graph.node_radius,
        lane_free_mask=graph.lane_free_mask,
    )
    return rot_graph, rot_node_vec


def test_sym_sqrt_inv_sqrt_and_pinv_o3_equivariant():
    """Verify (R A R^T)^{+-1/2} == R A^{+-1/2} R^T and smooth finite Daleckii-Krein grads."""
    torch.manual_seed(0)
    B = torch.randn(4, 3, 3, dtype=torch.float64)
    A = B @ B.transpose(-1, -2) + 0.5 * torch.eye(3, dtype=torch.float64)
    R = _random_orthogonal(7, proper=False, dtype=torch.float64)

    sA, isA = sym_sqrt_and_inv_sqrt(A)
    A_rot = R @ A @ R.T
    sA_rot, isA_rot = sym_sqrt_and_inv_sqrt(A_rot)

    assert torch.allclose(sA @ sA, A, atol=1e-10)
    assert torch.allclose(isA @ isA @ A, torch.eye(3, dtype=torch.float64).expand_as(A), atol=1e-10)
    assert torch.allclose(isA_rot, R @ isA @ R.T, atol=1e-10)

    # Exact repeated eigenvalues (isotropic D = 3.0 * I_3) MUST have finite exact gradient
    iso = (3.0 * torch.eye(3, dtype=torch.float64)).requires_grad_(True)
    _, inv_s = sym_sqrt_and_inv_sqrt(iso)
    (grad,) = torch.autograd.grad(inv_s.trace(), iso)
    assert torch.isfinite(grad).all()
    expected = -0.5 * (3.0**-1.5) * torch.eye(3, dtype=torch.float64)
    assert torch.allclose(grad, expected, atol=1e-10)

    # Rank-deficient 6x6 PSD block (like a 1-node aggregate) must yield exact projector P_active!
    G = torch.zeros((2, 6, 6), dtype=torch.float64)
    G[:, :3, :3] = A[:2]
    Gs, Gpinv, Pact = sym_pinv_sqrt(G, rel_tol=1e-4)
    assert torch.allclose(Gpinv @ G @ Gpinv, Pact, atol=1e-10)
    assert torch.allclose(Gs @ Gpinv, Pact, atol=1e-10)


def test_so3_exp_log_roundtrip():
    torch.manual_seed(1)
    omega = torch.randn(10, 3, dtype=torch.float64) * 0.7
    omega[0] = 0.0
    omega[1] = torch.tensor([1e-7, -2e-7, 3e-7], dtype=torch.float64)
    R = so3_exp(omega)
    assert torch.allclose(R @ R.transpose(-1, -2), torch.eye(3, dtype=torch.float64).expand_as(R), atol=1e-12)
    omega_rec = so3_log(R)
    assert torch.allclose(omega_rec, omega, atol=1e-9)


def test_6dof_coarse_amg_exact_adjoint_and_rigid_body_nullspace():
    """Track 1, 2 & 12 theorem check: exact <v_c, R v_f> == <R^T v_c, v_f>,
    exact Galerkin identity R R^T == D_c^{-1/2} D_sum D_c^{-1/2} (and R R^T == P_active for legacy D_sum),
    and exact rigid-body nullspace L_hat(D^{1/2} u_rigid) == 0!"""
    scene, state = make_3d_bending_bar_scene(nx=6, ny=2, nz=2, dtype=torch.float64)
    scene.free_mask[:] = True  # free-floating 3D bar has exact 6-DOF global rigid nullspace!
    graph = scene.build_sheaf_graph(state)
    hier = build_amg_hierarchy(graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
    hier_legacy = build_amg_hierarchy(
        graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True, use_galerkin_coarse=False
    )
    assert hier.num_levels >= 2
    assert hier.levels[1].dof_dim == 6

    torch.manual_seed(2)
    for l_idx in range(1, hier.num_levels):
        lvl_f = hier.levels[l_idx - 1]
        lvl_c = hier.levels[l_idx]
        vf = torch.randn(lvl_f.num_nodes, lvl_f.dof_dim, dtype=torch.float64)
        vc = torch.randn(lvl_c.num_nodes, lvl_c.dof_dim, dtype=torch.float64)
        lhs = (vc * restrict_vec(vf, lvl_c)).sum()
        rhs = (prolongate_vec(vc, lvl_c) * vf).sum()
        assert torch.allclose(lhs, rhs, atol=1e-11)

        # Verify exact Galerkin identity R R^T == D_c^{-1/2} D_sum D_c^{-1/2}
        R_b = lvl_c.R_blocks
        assert R_b is not None and lvl_c.fine_to_coarse is not None
        assert lvl_c.D_inv_sqrt is not None and lvl_c.D_sum is not None
        rrt = torch.zeros((lvl_c.num_nodes, lvl_c.dof_dim, lvl_c.dof_dim), dtype=torch.float64)
        rrt.index_add_(0, lvl_c.fine_to_coarse, torch.bmm(R_b, R_b.transpose(-1, -2)))
        expected_rrt = torch.bmm(lvl_c.D_inv_sqrt, torch.bmm(lvl_c.D_sum, lvl_c.D_inv_sqrt))
        assert torch.allclose(rrt, expected_rrt, rtol=1e-8, atol=1e-9)

    for l_idx in range(1, hier_legacy.num_levels):
        lvl_c = hier_legacy.levels[l_idx]
        assert lvl_c.R_blocks is not None and lvl_c.fine_to_coarse is not None and lvl_c.P_active is not None
        rrt = torch.zeros((lvl_c.num_nodes, lvl_c.dof_dim, lvl_c.dof_dim), dtype=torch.float64)
        rrt.index_add_(0, lvl_c.fine_to_coarse, torch.bmm(lvl_c.R_blocks, lvl_c.R_blocks.transpose(-1, -2)))
        assert torch.allclose(rrt, lvl_c.P_active, atol=1e-9)

    # Verify coarse 6-DOF Sheaf Laplacian preserves ANY global rigid-body motion (t0 + omega0 x p)
    # in its exact nullspace: L_hat(D^{1/2} u_rigid) == 0!
    lvl1 = hier.levels[1]
    assert lvl1.node_pos is not None and lvl1.coarse_radius is not None and lvl1.D_sqrt is not None
    t0 = torch.tensor([0.3, -0.7, 1.1], dtype=torch.float64)
    w0 = torch.tensor([-0.5, 0.2, 0.9], dtype=torch.float64)
    u_pol = t0.unsqueeze(0) + torch.linalg.cross(w0.unsqueeze(0).expand_as(lvl1.node_pos), lvl1.node_pos, dim=-1)
    u_ax = lvl1.coarse_radius.unsqueeze(-1) * w0.unsqueeze(0)
    u_rigid6 = torch.cat([u_pol, u_ax], dim=-1)  # (N_1, 6)
    v_rigid_w = torch.bmm(lvl1.D_sqrt, u_rigid6.unsqueeze(-1)).squeeze(-1)

    solver = GeodeSolver(GeodeConfig.core()).double()
    op, _, _ = solver.build_operator(graph, hier)
    c1 = op.caches[1]
    lap_v = _apply_surrogate_sheaf_op(
        v_rigid_w,
        lvl1,
        c1.edge_w_par,
        c1.edge_w_perp,
        c1.edge_w_rot,
        c1.inv_sqrt_deg,
        use_anisotropic=True,
        use_true_sheaf=True,
        include_mass=False,
    )
    # A cluster of collinear nodes holds no spin about its own line. Between two such clusters no
    # edge map can tell that spin from strain, so the nullspace is exact at every other cluster.
    assert lvl1.P_active is not None
    line = torch.diagonal(lvl1.P_active[:, 3:, 3:], dim1=-2, dim2=-1).sum(-1) < 2.5
    pair = line[lvl1.edges.src] & line[lvl1.edges.dst]
    exact = torch.ones_like(line)
    exact[lvl1.edges.src[pair]] = False
    exact[lvl1.edges.dst[pair]] = False
    assert exact.sum() > exact.numel() // 2
    drift = lap_v[exact].abs().max().item()
    assert drift < 1e-10, f"Coarse 6-DOF rigid-body nullspace drift: {drift}"


@pytest.mark.parametrize(
    "builder",
    [
        lambda: make_coupled_multiphysics_scene(cloth_n=4, dtype=torch.float64),
        lambda: make_3d_bending_bar_scene(nx=6, ny=2, nz=2, dtype=torch.float64),
        lambda: make_coarse_brick_fluid_fsi_scene(nx=4, ny=4, nz=4, with_fsi_solid=True, dtype=torch.float64),
        lambda: make_vibro_acoustic_scene(nx=4, ny=4, nz=4, dtype=torch.float64),
        lambda: make_multiphase_variable_density_scene(nx=4, ny=4, nz=4, dtype=torch.float64),
        lambda: make_mpm_elastoplastic_grid_scene(nx=3, ny=3, nz=3, dtype=torch.float64),
        lambda: make_rigid_stack_and_fracture_scene(num_blocks=4, glued=True, dtype=torch.float64),
    ],
)
def test_geode3_exact_global_spd_for_random_weights_all_domains(builder):
    """Theorem check: P_theta = P_theta^T > 0 across ALL 4D domains (solids, native 6-DOF rigid,
    FSI fluid, acoustics, curved 1000:1 multiphase, iMPM) for ANY wild random weights!"""
    torch.manual_seed(3)
    scene, state = builder()
    graph = scene.build_sheaf_graph(state)
    hier = build_amg_hierarchy(graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
    _, g = scene.energy_and_grad(state)

    solver = GeodeSolver(GeodeConfig.core()).double()
    with torch.no_grad():
        for p in solver.parameters():
            p.normal_(0.0, 1.5)

    op, _, _ = solver.build_operator(graph, hier, g, iteration=2)
    lane = stalk_lane_mask(graph.fiber_kind, graph.free_mask, torch.float64)

    u = torch.randn_like(g) * lane
    v = torch.randn_like(g) * lane
    u_pv = (u * op.apply_physical(v)).sum()
    v_pu = (v * op.apply_physical(u)).sum()
    assert torch.allclose(u_pv, v_pu, rtol=1e-9, atol=1e-10), f"Asymmetry: {u_pv} vs {v_pu}"

    for trial in range(5):
        w = torch.randn_like(g) * lane
        quad = (w * op.apply_physical(w)).sum().item()
        assert quad > 0.0, f"Non-SPD quadratic form on trial {trial}: {quad}"


def test_parity_graded_o3_reflection_and_scale_homogeneity_mixed_4d():
    """Verify exact parity-graded O(3) equivariance (including improper reflection det(R) = -1!),
    energy-scale homogeneity (E -> 1337 E), exact physical length-unit homogeneity (x -> 7.5 x),
    strict descent <g, dq> < 0, and zero fixed-point g=0 => dq=0 on coupled 4D FSI + Rigid + Cloth!"""
    torch.manual_seed(4)
    for builder in (
        lambda: make_coupled_multiphysics_scene(cloth_n=4, dtype=torch.float64),
        lambda: make_coarse_brick_fluid_fsi_scene(nx=4, ny=4, nz=4, with_fsi_solid=True, dtype=torch.float64),
    ):
        scene, state = builder()
        graph = scene.build_sheaf_graph(state)
        hier = build_amg_hierarchy(graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
        _, g = scene.energy_and_grad(state)

        solver = GeodeSolver(GeodeConfig.core()).double()
        with torch.no_grad():
            for p in solver.parameters():
                p.normal_(0.0, 0.4)

        dq_orig, _, _ = solver.propose_step(graph, hier, g, iteration=2, use_momentum=True)

        # 1. Exact improper reflection O(3) equivariance (det(R) = -1!)
        R_imp = _random_orthogonal(99, proper=False, dtype=torch.float64)
        rot_graph, rot_vec = _rotate_graph_parity_graded(graph, R_imp)
        rot_hier = build_amg_hierarchy(rot_graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
        dq_rot, _, _ = solver.propose_step(rot_graph, rot_hier, rot_vec(g), iteration=2, use_momentum=True)
        assert torch.allclose(dq_rot, rot_vec(dq_orig), rtol=1e-5, atol=1e-6), (
            f"Parity-graded O(3) reflection err: {(dq_rot - rot_vec(dq_orig)).abs().max().item()}"
        )

        # 2. Exact energy-scale homogeneity: E -> lam * E => dq invariant!
        lam = 1337.0
        scaled_edges = SheafEdgeBatch(
            src=graph.edges.src,
            dst=graph.edges.dst,
            stiffness=graph.edges.stiffness * lam,
            rest_len=graph.edges.rest_len,
            edge_dir=graph.edges.edge_dir,
            strain=graph.edges.strain,
            edge_kind=graph.edges.edge_kind,
            J_src=graph.edges.J_src,
            J_dst=graph.edges.J_dst,
            iso_ratio=graph.edges.iso_ratio,
            stiffness_rot=(graph.edges.stiffness_rot * lam) if graph.edges.stiffness_rot is not None else None,
            edge_aniso=graph.edges.edge_aniso,
            edge_mid=graph.edges.edge_mid,
        )
        scaled_graph = SheafGraph(
            num_nodes=graph.num_nodes,
            fiber_kind=graph.fiber_kind,
            free_mask=graph.free_mask,
            D_phys=graph.D_phys * lam,
            stiff_ratio=graph.stiff_ratio,
            edges=scaled_edges,
            rigid_pairs=graph.rigid_pairs,
            D_rigid6=(graph.D_rigid6 * lam) if graph.D_rigid6 is not None else None,
            D_mass=(graph.D_mass * lam) if graph.D_mass is not None else None,
            D_ext=(graph.D_ext * lam) if graph.D_ext is not None else None,
            node_pos=graph.node_pos,
            nullspace_zero_mean=graph.nullspace_zero_mean,
            node_radius=graph.node_radius,
            lane_free_mask=graph.lane_free_mask,
        )
        scaled_hier = build_amg_hierarchy(scaled_graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
        dq_scaled, _, _ = solver.propose_step(scaled_graph, scaled_hier, g * lam, iteration=2, use_momentum=True)
        assert torch.allclose(dq_scaled, dq_orig, rtol=1e-5, atol=1e-7), (
            f"Energy scale err: {(dq_scaled - dq_orig).abs().max().item()}"
        )

        # 3. Exact spatial length-unit homogeneity: L -> alpha * L (including physical I -> alpha^2 I,
        #    lever -> alpha * lever, k_rot -> alpha^2 * k_rot, torque -> alpha * torque on 6-DOF rigid stalks!)
        alpha_x = 7.5
        sp_edges = SheafEdgeBatch(
            src=graph.edges.src,
            dst=graph.edges.dst,
            stiffness=graph.edges.stiffness,
            rest_len=graph.edges.rest_len * alpha_x,
            edge_dir=graph.edges.edge_dir,
            strain=graph.edges.strain,
            edge_kind=graph.edges.edge_kind,
            J_src=graph.edges.J_src,
            J_dst=graph.edges.J_dst,
            iso_ratio=graph.edges.iso_ratio,
            stiffness_rot=(graph.edges.stiffness_rot * (alpha_x * alpha_x))
            if graph.edges.stiffness_rot is not None
            else None,
            edge_aniso=graph.edges.edge_aniso,
            edge_mid=(graph.edges.edge_mid * alpha_x) if graph.edges.edge_mid is not None else None,
        )
        sp_D_phys = graph.D_phys.clone()
        sp_D_mass = graph.D_mass.clone() if graph.D_mass is not None else None
        sp_D_ext = graph.D_ext.clone() if graph.D_ext is not None else None
        sp_D_r6 = graph.D_rigid6.clone() if graph.D_rigid6 is not None else None
        g_sp = g.clone()
        expected_dq_sp = dq_orig.clone()
        if graph.rigid_pairs is not None and sp_D_r6 is not None and graph.rigid_pairs.numel() > 0:
            ang_ids = graph.rigid_pairs[:, 1]
            sp_D_phys[ang_ids] *= alpha_x * alpha_x
            if sp_D_mass is not None:
                sp_D_mass[ang_ids] *= alpha_x * alpha_x
            if sp_D_ext is not None:
                sp_D_ext[ang_ids] *= alpha_x * alpha_x
            sp_D_r6[:, :3, 3:] *= alpha_x
            sp_D_r6[:, 3:, :3] *= alpha_x
            sp_D_r6[:, 3:, 3:] *= alpha_x * alpha_x
            g_sp[ang_ids] *= alpha_x
            expected_dq_sp[ang_ids] /= alpha_x
        sp_graph = SheafGraph(
            num_nodes=graph.num_nodes,
            fiber_kind=graph.fiber_kind,
            free_mask=graph.free_mask,
            D_phys=sp_D_phys,
            stiff_ratio=graph.stiff_ratio,
            edges=sp_edges,
            rigid_pairs=graph.rigid_pairs,
            D_rigid6=sp_D_r6,
            D_mass=sp_D_mass,
            D_ext=sp_D_ext,
            node_pos=(graph.node_pos * alpha_x) if graph.node_pos is not None else None,
            nullspace_zero_mean=graph.nullspace_zero_mean,
            node_radius=(graph.node_radius * alpha_x) if graph.node_radius is not None else None,
            lane_free_mask=graph.lane_free_mask,
        )
        sp_hier = build_amg_hierarchy(sp_graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
        dq_sp, _, _ = solver.propose_step(sp_graph, sp_hier, g_sp, iteration=2, use_momentum=True)
        assert torch.allclose(dq_sp, expected_dq_sp, rtol=1e-5, atol=1e-7), (
            f"Spatial scale err: {(dq_sp - expected_dq_sp).abs().max().item()}"
        )

        # 4. Strict descent & zero fixed-point
        assert (g * dq_orig).sum().item() < 0.0
        dq_zero, _, _ = solver.propose_step(graph, hier, torch.zeros_like(g), iteration=2, use_momentum=True)
        assert torch.linalg.norm(dq_zero).item() < 1e-12


def test_closed_neumann_grade0_fluid_zero_mean_spd():
    """Verify exact zero-mean projection & SPD on closed-wall Grade-0 8^3 brick fluid Poisson."""
    scene, state = make_coarse_brick_fluid_fsi_scene(
        nx=4, ny=4, nz=4, with_fsi_solid=False, open_top=False, dtype=torch.float64
    )
    graph = scene.build_sheaf_graph(state)
    assert graph.nullspace_zero_mean is not None and graph.nullspace_zero_mean.all()
    hier = build_amg_hierarchy(graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
    _, g = scene.energy_and_grad(state)

    solver = GeodeSolver(GeodeConfig.core()).double()
    op, _, _ = solver.build_operator(graph, hier, g, iteration=0)

    # Constant mode must map to exact 0, and output must be strictly zero-mean
    ones_p = torch.zeros_like(g)
    ones_p[:, 0] = 1.0
    assert torch.linalg.norm(op.apply_physical(ones_p)).item() < 1e-12

    r = torch.zeros_like(g)
    r[:, 0] = torch.randn(graph.num_nodes, dtype=torch.float64)
    r[:, 0] -= r[:, 0].mean()
    z = op.apply_physical(r)
    assert abs(z[:, 0].mean().item()) < 1e-12
    assert (r * z).sum().item() > 0.0


def test_generic_sgs_flux_conservation_passivity_and_o3():
    """Track 6 theorem check: Head-3 GENERIC SGS preserves exact linear momentum, discrete-time
    kinetic energy passivity (||u_new|| <= ||u_old||), and O(3) reflection equivariance for wild weights."""
    torch.manual_seed(17)
    u0, edges, _ = make_coarse_fluid_velocity_graph(nx=4, ny=4, nz=4, dtype=torch.float64)
    solver = GeodeSolver(GeodeConfig.core()).double()
    with torch.no_grad():
        for p in solver.parameters():
            p.normal_(0.0, 2.0)

    u_new, stats = solver.apply_sgs_flux(u0, edges, dt=1.0 / 60.0, voxel_size=0.20)
    assert stats["momentum_drift"] < 1e-12, f"Momentum drift: {stats['momentum_drift']}"
    assert stats["ke_after"] <= stats["ke_before"] + 1e-12, (
        f"Energy passivity violated: {stats['ke_after']} > {stats['ke_before']}"
    )

    # Improper reflection O(3) equivariance
    R_imp = _random_orthogonal(31, proper=False, dtype=torch.float64)
    rot_edges = SheafEdgeBatch(
        src=edges.src,
        dst=edges.dst,
        stiffness=edges.stiffness,
        rest_len=edges.rest_len,
        edge_dir=edges.edge_dir @ R_imp.T,
        strain=edges.strain,
        edge_kind=edges.edge_kind,
        iso_ratio=edges.iso_ratio,
    )
    u_rot_new, _ = solver.apply_sgs_flux(u0 @ R_imp.T, rot_edges, dt=1.0 / 60.0, voxel_size=0.20)
    assert torch.allclose(u_rot_new, u_new @ R_imp.T, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize(
    "builder",
    [
        lambda: make_cloth_scene(grid_n=3, layers=2, dtype=torch.float64),
        lambda: make_tet_softbody_scene(nx=2, ny=1, nz=1, dtype=torch.float64),
        lambda: make_3d_bending_bar_scene(nx=4, ny=2, nz=2, dtype=torch.float64),
        lambda: make_kirchhoff_bending_shell_scene(grid_n=3, dtype=torch.float64),
        lambda: make_cosserat_rod_scene(num_pts=5, dtype=torch.float64),
        lambda: make_rigid_stack_and_fracture_scene(num_blocks=3, glued=True, dtype=torch.float64),
        lambda: make_coupled_multiphysics_scene(cloth_n=3, dtype=torch.float64),
        lambda: make_fluid_buoyancy_scene(nx=2, ny=2, nz=2, dtype=torch.float64),
        lambda: make_coarse_brick_fluid_fsi_scene(nx=3, ny=3, nz=3, with_fsi_solid=True, dtype=torch.float64),
        lambda: make_vibro_acoustic_scene(nx=3, ny=3, nz=3, dtype=torch.float64),
        lambda: make_multiphase_variable_density_scene(nx=3, ny=3, nz=3, dtype=torch.float64),
        lambda: make_mpm_elastoplastic_grid_scene(nx=2, ny=2, nz=2, dtype=torch.float64),
        lambda: make_radiative_vef_cloud_scene(nx=3, ny=3, nz=3, clumping_beta=1.2, dtype=torch.float64),
        lambda: make_mesh_sss_scene(nu=6, nv=4, dtype=torch.float64),
        lambda: make_surface_radiosity_dsa_scene(grid_n=3, dtype=torch.float64),
        lambda: make_multiroom_acoustic_diffusion_scene(
            nx=4, ny=3, nz=3, laplace_pole_s=10.0, dtype=torch.float64
        ),
        lambda: make_cayley_dirac_hybrid_port_scene(nx=4, ny=3, nz=3, dtype=torch.float64),
    ],
)
def test_all_physics_energies_match_central_finite_differences(builder):
    """Verify exact Riemannian tangent gradients across ALL 17 4D physics builders vs central FD."""
    scene, state = builder()
    _, g_ana = scene.energy_and_grad(state)
    eps = 1e-6
    lane = stalk_lane_mask(scene.fiber_kind, scene.free_mask, torch.float64)
    free_indices = scene.free_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
    for idx in free_indices[:8]:
        for axis in range(3):
            if lane[idx, axis].item() == 0.0:
                assert abs(g_ana[idx, axis].item()) < 1e-12
                continue
            dq = torch.zeros_like(state.x)
            dq[idx, axis] = eps
            ep = scene.energy(state, dq_tangent=dq).item()
            em = scene.energy(state, dq_tangent=-dq).item()
            fd = (ep - em) / (2.0 * eps)
            ana = g_ana[idx, axis].item()
            assert math.isclose(ana, fd, rel_tol=1e-3, abs_tol=1e-4), (
                f"Grad mismatch node={idx} axis={axis}: ana={ana} vs fd={fd}"
            )


def test_falsification_adversarial_extreme_regimes(tmp_path: Path):
    """Falsification tests: 10^8 contrast, rank-deficient zero-stiffness islands,
    exploding IPC barrier (d -> 1e-7), and FP32 -> FP16 .kmdl v3.0.0 quantization robustness."""
    solver = GeodeSolver(GeodeConfig.core())

    # 1. Extreme 10^8 stiffness contrast + zero-stiffness isolated island
    sc_ext, st_ext = make_cloth_scene(grid_n=4, stiffness_contrast=1.0e8, with_sphere=False)
    sc_ext.base_edges_k = sc_ext.base_edges_k.clone()
    sc_ext.base_edges_k[sc_ext.base_edges_src == 12] = 0.0
    sc_ext.base_edges_k[sc_ext.base_edges_dst == 12] = 0.0
    g_ext = sc_ext.build_sheaf_graph(st_ext)
    h_ext = build_amg_hierarchy(g_ext, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
    _, grad_ext = sc_ext.energy_and_grad(st_ext)
    dq_ext, op_ext, _ = solver.propose_step(g_ext, h_ext, grad_ext)
    assert torch.isfinite(dq_ext).all()
    assert (grad_ext * dq_ext).sum().item() < 0.0

    # 2. Exploding IPC log-barrier (d -> 1e-7)
    sc_ipc, st_ipc = make_cloth_scene(grid_n=4, with_sphere=False)
    sc_ipc.contacts.use_ipc_log_barrier = True
    st_ipc.x[:, 1] = 1.0e-6
    st_ipc.x_prev.copy_(st_ipc.x)
    g_ipc = sc_ipc.build_sheaf_graph(st_ipc)
    h_ipc = build_amg_hierarchy(g_ipc, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
    _, grad_ipc = sc_ipc.energy_and_grad(st_ipc)
    dq_ipc, _, _ = solver.propose_step(g_ipc, h_ipc, grad_ipc)
    assert torch.isfinite(dq_ipc).all()

    # 3. FP32 -> FP16 .kmdl export roundtrip & quantization stability (GEODE 0004)
    out_file = tmp_path / "geode_0004_core.kmdl"
    info = export_geode_to_kmdl(solver, out_file, dtype="f16")
    assert info["total_bytes"] < 48_000  # strictly < 48 KB (and well under 64 KB limit!)
    manifest, tensors, sha = verify_and_read_kmdl(out_file)
    assert sha == info["sha256"]
    assert manifest["family"] == "geode"
    assert manifest["architecture"] == "geode"
    assert manifest["version"] == "0004"
    assert manifest["config"]["hidden_node"] == 64
    assert manifest["config"]["max_levels"] == 8
    assert manifest["metadata"]["generation"] == "0004"
    assert manifest["max_storage_buffers"] <= 8
    assert tensors["geode_hyper"].shape == (32,)

    # Reload FP16 weights back into a fresh solver and verify < 2% PCG degradation
    solver_f16 = GeodeSolver(GeodeConfig.core())
    with torch.no_grad():
        for name, param in solver_f16.named_parameters():
            param.copy_(torch.from_numpy(tensors[name].astype("float32")))
    sc_bar, st_bar = make_3d_bending_bar_scene(nx=6, ny=2, nz=2)
    m32 = benchmark_linear_pcg(solver, sc_bar, st_bar, max_iters=120, tol=1e-6)
    m16 = benchmark_linear_pcg(solver_f16, sc_bar, st_bar, max_iters=120, tol=1e-6)
    assert abs(m16["geode_iters"] - m32["geode_iters"]) <= max(1, int(0.02 * m32["geode_iters"]))


def test_ift_adjoint_and_geode_spd_core_presets():
    """Verify IFT Adjoint, Hybrid P-LBFGS, and all 4 GEODE 0002 model tiers stay strictly under 64 KB FP16."""
    nano = GeodeSolver(GeodeConfig.nano())
    assert nano.footprint_bytes_fp16() < 10 * 1024
    for cfg in (GeodeConfig.nano(), GeodeConfig.spd_core(), GeodeConfig.core(), GeodeConfig.pro()):
        m = GeodeSolver(cfg)
        assert m.footprint_bytes_fp16() < 64 * 1024

    scene, state0 = make_cloth_scene(grid_n=3, with_sphere=False, dtype=torch.float64)
    solver = GeodeSolver(GeodeConfig.spd_core()).double()
    rep = solve_geode_plbfgs(solver, scene, state0, iters=10)
    assert rep.final_energy < rep.initial_energy

    dloss_dq = torch.zeros_like(rep.state.x)
    dloss_dq[scene.free_mask, 1] = 1.0
    w_jac, _, _ = solve_ift_adjoint(scene, rep.state, dloss_dq, precond_op=None, max_cg_iters=80, tol=1e-9)
    w_geo, _, _ = solve_ift_adjoint(scene, rep.state, dloss_dq, precond_op=rep.last_op, max_cg_iters=80, tol=1e-9)
    assert torch.allclose(w_geo, w_jac, rtol=1e-4, atol=1e-5)


def test_refresh_amg_metrics_exact_adjoint_and_smoother_spectral_bounds():
    """Verify GPU-resident 6-DOF refresh_amg_metrics preserves adjointness and A_hat_l spectrum in [0.0, 2.0]."""
    torch.manual_seed(11)
    scene, state = make_coupled_multiphysics_scene(cloth_n=4, dtype=torch.float64)
    g0 = scene.build_sheaf_graph(state)
    h0 = build_amg_hierarchy(g0, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)

    dq = 0.02 * torch.randn_like(state.x) * scene.free_mask.unsqueeze(-1).double()
    st1 = scene.retract(state, dq)
    g1 = scene.build_sheaf_graph(st1)
    h1 = refresh_amg_metrics(h0, g1)
    assert h1.num_levels == h0.num_levels
    for l_idx in range(1, h1.num_levels):
        lf = h1.levels[l_idx - 1]
        lc = h1.levels[l_idx]
        vf = torch.randn(lf.num_nodes, lf.dof_dim, dtype=torch.float64)
        vc = torch.randn(lc.num_nodes, lc.dof_dim, dtype=torch.float64)
        lhs = (vc * restrict_vec(vf, lc)).sum()
        rhs = (prolongate_vec(vc, lc) * vf).sum()
        assert torch.allclose(lhs, rhs, atol=1e-11)

    solver = GeodeSolver(GeodeConfig.core()).double()
    op, _, _ = solver.build_operator(g1, h1)
    for l_idx, c_lvl in enumerate(op.caches):
        lvl = c_lvl.level
        assert lvl.free_mask is not None
        for _ in range(3):
            v = torch.randn(lvl.num_nodes, lvl.dof_dim, dtype=torch.float64) * lvl.free_mask.unsqueeze(-1).double()
            if lvl.P_active is not None:
                v = torch.bmm(lvl.P_active, v.unsqueeze(-1)).squeeze(-1)
            v_sq = (v * v).sum().item()
            if v_sq <= 1e-12:
                continue
            av = _apply_surrogate_sheaf_op(
                v,
                lvl,
                c_lvl.edge_w_par,
                c_lvl.edge_w_perp,
                c_lvl.edge_w_rot,
                c_lvl.inv_sqrt_deg,
                use_anisotropic=True,
                use_true_sheaf=True,
                include_mass=True,
            )
            rq = (v * av).sum().item() / v_sq
            assert -1e-6 <= rq <= 2.0 + 1e-6, f"Level {l_idx} A_hat_l Rayleigh quotient out of [0, 2]: {rq}"


def test_track7_native_6dof_gauge_spd_nullspace_unit_invariance_and_wrot():
    """Track 7A/7B theorem proof:
      1. Native Level-0 FIBER_RIGID_6DOF fusion unites rigid lin/ang DOFs into ONE 6-DOF AMG tree
         and promotes coupled glue bonds to EDGE_TIMOSHENKO_6DOF.
      2. Exact Level-0 ker(delta) = se(3) nullspace preservation (L_hat_0(D_0^{1/2} u_rigid) == 0).
      3. Exact Steiner length-unit invariance across 1000x scale (1mm screw <-> 1m boulder).
      4. Independent rotational weight channel w_rot actively modulates rotational smoothing!"""
    torch.manual_seed(71)
    scene, state = make_rigid_stack_and_fracture_scene(num_blocks=4, glued=True, dtype=torch.float64)
    graph = scene.build_sheaf_graph(state)
    hier = build_amg_hierarchy(
        graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True, use_native_6dof_gauge=True
    )
    assert hier.gauge_map is not None
    lvl0 = hier.levels[0]
    assert lvl0.dof_dim == 6
    assert lvl0.fiber_kind is not None and (lvl0.fiber_kind == FIBER_RIGID_6DOF).all()
    assert (lvl0.edges.edge_kind == EDGE_TIMOSHENKO_6DOF).any()

    # Exact Level-0 se(3) rigid-body nullspace on Steiner-scaled coordinates (u, r_gyr * w0)
    assert lvl0.node_pos is not None and lvl0.coarse_radius is not None and lvl0.D_sqrt is not None
    t0 = torch.tensor([-0.4, 0.9, 0.2], dtype=torch.float64)
    w0 = torch.tensor([0.3, -0.6, 0.5], dtype=torch.float64)
    u_pol = t0.unsqueeze(0) + torch.linalg.cross(w0.unsqueeze(0).expand_as(lvl0.node_pos), lvl0.node_pos, dim=-1)
    u_ax = lvl0.coarse_radius.unsqueeze(-1) * w0.unsqueeze(0)
    u_rigid6 = torch.cat([u_pol, u_ax], dim=-1)
    v_rigid_w = torch.bmm(lvl0.D_sqrt, u_rigid6.unsqueeze(-1)).squeeze(-1)

    solver = GeodeSolver(GeodeConfig.core()).double()
    with torch.no_grad():
        for p in solver.parameters():
            p.normal_(0.0, 0.5)
    _, g_phys = scene.energy_and_grad(state)
    op, _, _ = solver.build_operator(graph, hier)
    c0 = op.caches[0]
    lap0 = _apply_surrogate_sheaf_op(
        v_rigid_w,
        lvl0,
        c0.edge_w_par,
        c0.edge_w_perp,
        c0.edge_w_rot,
        c0.inv_sqrt_deg,
        use_anisotropic=True,
        use_true_sheaf=True,
        include_mass=False,
    )
    assert torch.allclose(lap0, torch.zeros_like(v_rigid_w), rtol=1e-9, atol=1e-10), (
        f"Level-0 Native 6-DOF se(3) nullspace drift: {lap0.abs().max().item()}"
    )

    # Exact 1000x Steiner length-unit invariance (1mm screw <-> 1m boulder!)
    alpha = 1000.0
    dq_orig, _, _ = solver.propose_step(graph, hier, g_phys, iteration=1, use_momentum=False)
    is_ang_node = graph.fiber_kind == FIBER_RIGID_ANG
    both_ang_e = is_ang_node[graph.edges.src] & is_ang_node[graph.edges.dst]
    sp_k = torch.where(both_ang_e, graph.edges.stiffness * (alpha * alpha), graph.edges.stiffness)
    sp_edges = SheafEdgeBatch(
        src=graph.edges.src,
        dst=graph.edges.dst,
        stiffness=sp_k,
        rest_len=graph.edges.rest_len * alpha,
        edge_dir=graph.edges.edge_dir,
        strain=graph.edges.strain,
        edge_kind=graph.edges.edge_kind,
        J_src=graph.edges.J_src,
        J_dst=graph.edges.J_dst,
        iso_ratio=graph.edges.iso_ratio,
        stiffness_rot=graph.edges.stiffness_rot * (alpha * alpha),
        edge_aniso=graph.edges.edge_aniso,
        edge_mid=graph.edges.edge_mid * alpha if graph.edges.edge_mid is not None else None,
    )
    ang_ids = graph.rigid_pairs[:, 1]
    sp_Dp = graph.D_phys.clone()
    sp_Dp[ang_ids] *= alpha * alpha
    sp_Dm = graph.D_mass.clone()
    sp_Dm[ang_ids] *= alpha * alpha
    sp_De = graph.D_ext.clone() if graph.D_ext is not None else None
    if sp_De is not None:
        sp_De[ang_ids] *= alpha * alpha
    sp_Dr6 = graph.D_rigid6.clone()
    sp_Dr6[:, :3, 3:] *= alpha
    sp_Dr6[:, 3:, :3] *= alpha
    sp_Dr6[:, 3:, 3:] *= alpha * alpha
    g_sp = g_phys.clone()
    g_sp[ang_ids] *= alpha
    sp_graph = SheafGraph(
        num_nodes=graph.num_nodes,
        fiber_kind=graph.fiber_kind,
        free_mask=graph.free_mask,
        D_phys=sp_Dp,
        stiff_ratio=graph.stiff_ratio,
        edges=sp_edges,
        rigid_pairs=graph.rigid_pairs,
        D_rigid6=sp_Dr6,
        D_mass=sp_Dm,
        D_ext=sp_De,
        node_pos=graph.node_pos * alpha,
    )
    sp_hier = build_amg_hierarchy(
        sp_graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True, use_native_6dof_gauge=True
    )
    dq_sp, _, _ = solver.propose_step(sp_graph, sp_hier, g_sp, iteration=1, use_momentum=False)
    exp_dq = dq_orig.clone()
    exp_dq[ang_ids] /= alpha
    assert torch.allclose(dq_sp, exp_dq, rtol=1e-5, atol=1e-7), (
        f"1000x Steiner unit-invariance drift: {(dq_sp - exp_dq).abs().max().item()}"
    )

    # Independent w_rot channel modulation check
    dq_before = op.apply_physical(g_phys)
    with torch.no_grad():
        solver.edge_mlp[-1].bias[2] += 3.0
    op_rot, _, _ = solver.build_operator(graph, hier)
    dq_after = op_rot.apply_physical(g_phys)
    assert torch.linalg.norm(dq_after - dq_before).item() > 1e-6


def test_track8_adaptive_rg_depth_and_parallel_gpu_aggregation_o3():
    """Track 8 theorem proof: Adaptive RG depth scales automatically with N (reaching >= 4 levels),
    continuous rg_gain_mlp produces exact SPD at arbitrary depth, and vectorized GPU heavy-edge
    aggregation preserves exact adjointness and improper reflection O(3) equivariance."""
    torch.manual_seed(81)
    sc_sm, st_sm = make_cloth_scene(grid_n=5, with_sphere=False, dtype=torch.float64)
    sc_lg, st_lg = make_cloth_scene(grid_n=18, with_sphere=False, dtype=torch.float64)
    g_sm = sc_sm.build_sheaf_graph(st_sm)
    g_lg = sc_lg.build_sheaf_graph(st_lg)

    h_sm = build_amg_hierarchy(g_sm, adaptive_levels=True, max_levels=8, min_coarse_nodes=12)
    h_lg = build_amg_hierarchy(g_lg, adaptive_levels=True, max_levels=8, min_coarse_nodes=12)
    assert h_lg.num_levels > h_sm.num_levels
    assert h_lg.num_levels >= 4

    solver = GeodeSolver(GeodeConfig.core()).double()
    with torch.no_grad():
        for p in solver.parameters():
            p.normal_(0.0, 0.5)

    # Exact SPD at Adaptive RG depth >= 4
    _, grad_lg = sc_lg.energy_and_grad(st_lg)
    op_lg, _, _ = solver.build_operator(g_lg, h_lg, grad_lg, iteration=1)
    lane_lg = stalk_lane_mask(g_lg.fiber_kind, g_lg.free_mask, torch.float64)
    u = torch.randn_like(grad_lg) * lane_lg
    v = torch.randn_like(grad_lg) * lane_lg
    assert torch.allclose((u * op_lg.apply_physical(v)).sum(), (v * op_lg.apply_physical(u)).sum(), rtol=1e-9, atol=1e-10)
    assert (u * op_lg.apply_physical(u)).sum().item() > 0.0

    # Parallel GPU heavy-edge aggregation: exact adjoint + improper reflection O(3) equivariance!
    sc_bar, st_bar = make_3d_bending_bar_scene(nx=6, ny=2, nz=2, dtype=torch.float64)
    g_bar = sc_bar.build_sheaf_graph(st_bar)
    _, grad_bar = sc_bar.energy_and_grad(st_bar)
    h_par = build_amg_hierarchy(g_bar, adaptive_levels=True)
    assert h_par.num_levels >= 2
    dq_par, _, _ = solver.propose_step(g_bar, h_par, grad_bar, iteration=1, use_momentum=True)

    R_imp = _random_orthogonal(83, proper=False, dtype=torch.float64)
    g_bar_rot, rot_vec = _rotate_graph_parity_graded(g_bar, R_imp)
    h_par_rot = build_amg_hierarchy(g_bar_rot, adaptive_levels=True)
    dq_par_rot, _, _ = solver.propose_step(g_bar_rot, h_par_rot, rot_vec(grad_bar), iteration=1, use_momentum=True)
    assert torch.allclose(dq_par_rot, rot_vec(dq_par), rtol=1e-5, atol=1e-6), (
        f"Parallel agg O(3) reflection err: {(dq_par_rot - rot_vec(dq_par)).abs().max().item()}"
    )

    # Regression: aggregation on uniform N > 256 grids must coarsen >= 4 RG levels (no chain starvation!)
    h_lg_par = build_amg_hierarchy(g_lg, adaptive_levels=True, max_levels=8, min_coarse_nodes=12)
    assert h_lg_par.num_levels >= 4, f"Parallel agg stalled on 18x18 uniform grid: {[l.num_nodes for l in h_lg_par.levels]}"
    for lv in range(1, h_lg_par.num_levels):
        f2c = h_lg_par.levels[lv].fine_to_coarse
        assert f2c is not None
        counts = torch.bincount(f2c)
        assert int(counts.max().item()) <= 6, f"Cluster exceeded max_cluster_size=6: {counts.max().item()}"

    sc_bar_lg, st_bar_lg = make_3d_bending_bar_scene(nx=16, ny=4, nz=4)
    h_bar_par = build_amg_hierarchy(
        sc_bar_lg.build_sheaf_graph(st_bar_lg),
        adaptive_levels=True,
        max_levels=8,
        min_coarse_nodes=12,
    )
    assert h_bar_par.num_levels >= 4, f"Parallel agg stalled on 4x4x16 bar: {[l.num_nodes for l in h_bar_par.levels]}"

    # Adaptive RG scaling benchmark helper smoke check
    rg_rows = benchmark_adaptive_rg_scaling(GeodeSolver(GeodeConfig.nano()), grid_sizes=(6, 12), max_iters=80, tol=1e-5)
    assert len(rg_rows) == 2 and rg_rows[1]["rg_levels"] >= rg_rows[0]["rg_levels"]


def test_track9_saddle_point_block_spd_and_minres_monolithic_fsi():
    """Track 9 theorem proof:
      1. Monolithic added-mass FSI operator K = [[A, B^T], [B, -C]] is exact symmetric indefinite.
      2. Shared-weight 2-block preconditioner GeodeSaddlePointOperator = diag(P_A, P_S) is exact SPD
         for ANY wild random weights.
      3. Preconditioned MINRES converges to < 1e-6 true Euclidean residual at rho_f/rho_s = 100x!"""
    torch.manual_seed(91)
    prob = make_monolithic_fsi_saddle_scene(
        nx=4, ny=4, nz=4, plate_n=3, rho_fluid=100.0, rho_solid=1.0, dtype=torch.float64
    )
    lu, lp = prob.lane_u(), prob.lane_p()
    u1 = torch.randn_like(prob.f_rhs) * lu
    p1 = torch.randn_like(prob.g_rhs) * lp
    u2 = torch.randn_like(prob.f_rhs) * lu
    p2 = torch.randn_like(prob.g_rhs) * lp

    # Exact symmetry of K and exact transpose pair (B, B^T)
    assert torch.allclose((prob.apply_B(u1) * p2).sum(), (u1 * prob.apply_Bt(p2)).sum(), rtol=1e-10, atol=1e-11)
    ku2, kp2 = prob.matvec(u2, p2)
    ku1, kp1 = prob.matvec(u1, p1)
    lhs = (u1 * ku2).sum() + (p1 * kp2).sum()
    rhs = (u2 * ku1).sum() + (p2 * kp1).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-9, atol=1e-10)
    # Confirm indefiniteness (positive on primal u, negative on dual p)
    ku_pos, _ = prob.matvec(u1, torch.zeros_like(p1))
    _, kp_neg = prob.matvec(torch.zeros_like(u1), p1)
    assert (u1 * ku_pos).sum().item() > 0.0
    assert (p1 * kp_neg).sum().item() < 0.0

    # Exact 2-block SPD for wild random GEODE 3.0 weights
    solver = GeodeSolver(GeodeConfig.core()).double()
    with torch.no_grad():
        for param in solver.parameters():
            param.normal_(0.0, 1.2)
    h_u = build_amg_hierarchy(prob.primal_graph, adaptive_levels=True)
    h_p = build_amg_hierarchy(prob.dual_graph, adaptive_levels=True)
    sad_op = solver.build_saddle_point_operator(
        prob.primal_graph, h_u, -prob.f_rhs, prob.dual_graph, h_p, -prob.g_rhs
    )
    zu2, zp2 = sad_op.apply_physical(u2, p2)
    zu1, zp1 = sad_op.apply_physical(u1, p1)
    assert torch.allclose(
        (u1 * zu2).sum() + (p1 * zp2).sum(),
        (u2 * zu1).sum() + (p2 * zp1).sum(),
        rtol=1e-9,
        atol=1e-10,
    )
    assert ((u1 * zu1).sum() + (p1 * zp1).sum()).item() > 0.0

    # Preconditioned MINRES convergence benchmark on added-mass 100x FSI
    solver_init = GeodeSolver(GeodeConfig.core()).double()
    res = benchmark_saddle_minres(solver_init, prob, max_iters=180, tol=1e-6)
    b_norm = math.sqrt(float((prob.f_rhs * prob.f_rhs).sum().item() + (prob.g_rhs * prob.g_rhs).sum().item()))
    assert res["geode_res"] <= 2e-6 * b_norm
    assert res["geode_iters"] <= res["minres_iters"]


def test_track10_metriplectic_sgs_conservation_total_energy_backscatter_and_o3():
    """Track 10 theorem proof: Metriplectic (L=-L^T, M>=0, e_sgs>=0) SGS guarantees:
      1. Exact linear momentum conservation (< 1e-12) for wild random weights.
      2. Exact total energy passivity E_tot^{n+1} <= E_tot^n and e_sgs >= 0.
      3. Nonzero reversible gyroscopic vortex-tilting flux AND nonzero energy-budgeted backscatter.
      4. Exact improper reflection O(3) equivariance (det(R) = -1) for both u and e_sgs!"""
    torch.manual_seed(101)
    u0, edges, e_sgs0, _, _ = make_metriplectic_fluid_graph(nx=4, ny=4, nz=4, dtype=torch.float64)
    solver = GeodeSolver(GeodeConfig.core()).double()
    with torch.no_grad():
        for p in solver.parameters():
            p.normal_(0.0, 1.8)
        # Ensure strong nonzero reversible + backscatter + optical clumping channels under wild weights
        assert solver.sgs_flux_head is not None
        solver.sgs_flux_head[-1].bias.copy_(torch.tensor([0.5, 1.2, 1.5, 0.8], dtype=torch.float64))

    u_new, e_new, stats = solver.apply_metriplectic_sgs(
        u0, edges, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=e_sgs0
    )
    assert stats["momentum_drift"] < 1e-12, f"Momentum drift: {stats['momentum_drift']}"
    assert stats["e_tot_after"] <= stats["e_tot_before"] + 1e-12, (
        f"Total energy passivity violated: {stats['e_tot_after']} > {stats['e_tot_before']}"
    )
    assert (e_new >= -1e-12).all()
    assert stats["rev_flux_norm"] > 1e-6, "Expected nonzero reversible gyroscopic flux L=-L^T"
    assert stats["backscatter_ke"] > 0.0, "Expected nonzero energy-budgeted backscatter from e_sgs"

    # Improper reflection O(3) equivariance (det(R) = -1) for BOTH vector u_new and scalar e_new!
    R_imp = _random_orthogonal(107, proper=False, dtype=torch.float64)
    rot_edges = SheafEdgeBatch(
        src=edges.src,
        dst=edges.dst,
        stiffness=edges.stiffness,
        rest_len=edges.rest_len,
        edge_dir=edges.edge_dir @ R_imp.T,
        strain=edges.strain,
        edge_kind=edges.edge_kind,
        iso_ratio=edges.iso_ratio,
    )
    u_rot_new, e_rot_new, _ = solver.apply_metriplectic_sgs(
        u0 @ R_imp.T, rot_edges, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=e_sgs0
    )
    assert torch.allclose(u_rot_new, u_new @ R_imp.T, rtol=1e-8, atol=1e-9)
    assert torch.allclose(e_rot_new, e_new, rtol=1e-8, atol=1e-9)


def test_pdhg_variable_metric_friction_solver():
    """Verify Variable-Metric PDHG (GEODE 3.0 SPD metric + ZeroModel Coulomb disk projection)."""
    scene, state0 = make_rigid_stack_and_fracture_scene(num_blocks=4, glued=True, dtype=torch.float64)
    solver = GeodeSolver(GeodeConfig.core()).double()
    rep = solve_geode_pdhg_friction(solver, scene, state0, iters=10)
    assert rep.final_energy <= rep.initial_energy + 1e-9
    assert rep.penetrations == 0


def test_end_to_end_mini_training_and_4d_benchmark_smoke():
    """Smoke test: 20-step GEODE 3.0 Operator-Fusion training (Unrolled PCG + Saddle Schur + Metriplectic SGS) + full 14-bench suite."""
    solver = GeodeSolver(GeodeConfig.nano())
    hist = train_geode(
        solver,
        TrainConfig(total_steps=20, unroll_iters=3, pcg_unroll_iters=3, pool_size=8, log_every=0, val_every=20, seed=7),
    )
    assert len(hist["val_step"]) == 2
    assert all(math.isfinite(x) and x >= 1.0 for x in hist["val_gmean_iters"])
    assert len(hist["loss"]) >= 12
    assert all(math.isfinite(x) for x in hist["loss"])
    assert len(hist["pcg_log_ratio"]) == len(hist["loss"])
    assert len(hist["saddle_loss"]) == len(hist["loss"])

    nedo = VanillaNedoBaseline(hidden=64)
    payload = run_benchmark_suite(solver, nedo_baseline=nedo, scale="fast", iters=5)
    md = format_markdown_table(payload)
    ascii_tbl = format_ascii_table(payload)
    assert "B9_3D_Bending_Bar_6DOF" in md
    assert "B13_Multiphase_1000x_CSF" in md
    assert "B14_iMPM_Elastoplastic_1e4" in ascii_tbl
    assert "PCG_Multiphase_1000x_Curved" in payload["Linear_PCG_Table"]
    assert "Saddle_FSI_AddedMass_100x" in payload["Saddle_MINRES_Table"]
    assert len(payload["Adaptive_RG_Scaling"]) == 3
    assert payload["B7_IFT_Adjoint"]["adjoint_cosine_similarity"] > 0.99
    assert payload["Track10_Metriplectic_SGS"]["e_tot_passive"] is True
    assert payload["Track10_Metriplectic_SGS"]["e_sgs_nonneg"] is True


def test_pinned_stalk_masking_and_deterministic_coarse_edge_kind():
    """Verify pinned stalks are always zeroed in D_sqrt/D_inv_sqrt even without scalar nodes,
    6-DOF coarse R R^T == P_active holds with pinned clusters, and coarse edge_kind uses amax."""
    scene, state = make_3d_bending_bar_scene(nx=6, ny=2, nz=2, dtype=torch.float64)
    assert not (scene.fiber_kind == FIBER_SCALAR_FIELD).any()
    assert not scene.free_mask.all()

    graph = scene.build_sheaf_graph(state)
    D_sqrt0, D_inv_sqrt0, _, _ = graph.whiten_blocks()
    pinned = ~graph.free_mask
    assert torch.allclose(D_sqrt0[pinned], torch.zeros_like(D_sqrt0[pinned]), atol=1e-12)
    assert torch.allclose(D_inv_sqrt0[pinned], torch.zeros_like(D_inv_sqrt0[pinned]), atol=1e-12)

    hier6 = build_amg_hierarchy(graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
    hier3 = build_amg_hierarchy(graph, num_levels=3, use_6dof_coarse=False, use_true_sheaf=True)
    hier6_leg = build_amg_hierarchy(
        graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True, use_galerkin_coarse=False
    )
    for hier in (hier6, hier3):
        for l_idx in range(1, hier.num_levels):
            lvl = hier.levels[l_idx]
            assert lvl.free_mask is not None and lvl.D_sqrt is not None and lvl.D_inv_sqrt is not None
            assert lvl.R_blocks is not None and lvl.fine_to_coarse is not None and lvl.P_active is not None
            assert lvl.D_sum is not None
            cpin = ~lvl.free_mask
            if cpin.any():
                assert torch.allclose(lvl.D_sqrt[cpin], torch.zeros_like(lvl.D_sqrt[cpin]), atol=1e-12)
                assert torch.allclose(lvl.D_inv_sqrt[cpin], torch.zeros_like(lvl.D_inv_sqrt[cpin]), atol=1e-12)
                assert torch.allclose(lvl.P_active[cpin], torch.zeros_like(lvl.P_active[cpin]), atol=1e-12)
            rrt = torch.zeros((lvl.num_nodes, lvl.dof_dim, lvl.dof_dim), dtype=torch.float64)
            rrt.index_add_(0, lvl.fine_to_coarse, torch.bmm(lvl.R_blocks, lvl.R_blocks.transpose(-1, -2)))
            expected_rrt = torch.bmm(lvl.D_inv_sqrt, torch.bmm(lvl.D_sum, lvl.D_inv_sqrt))
            assert torch.allclose(rrt, expected_rrt, rtol=1e-8, atol=1e-9)
    for l_idx in range(1, hier6_leg.num_levels):
        lvl = hier6_leg.levels[l_idx]
        assert lvl.R_blocks is not None and lvl.fine_to_coarse is not None and lvl.P_active is not None
        rrt = torch.zeros((lvl.num_nodes, lvl.dof_dim, lvl.dof_dim), dtype=torch.float64)
        rrt.index_add_(0, lvl.fine_to_coarse, torch.bmm(lvl.R_blocks, lvl.R_blocks.transpose(-1, -2)))
        assert torch.allclose(rrt, lvl.P_active, atol=1e-9)

    edges = graph.edges
    rev_perm = torch.arange(edges.num_edges - 1, -1, -1, dtype=torch.long)
    kind_alt = edges.edge_kind.clone()
    kind_alt[::2] = 2  # EDGE_CONTACT
    edges_fwd = SheafEdgeBatch(
        src=edges.src,
        dst=edges.dst,
        stiffness=edges.stiffness,
        rest_len=edges.rest_len,
        edge_dir=edges.edge_dir,
        strain=edges.strain,
        edge_kind=kind_alt,
        J_src=edges.J_src,
        J_dst=edges.J_dst,
        iso_ratio=edges.iso_ratio,
    )
    edges_rev = SheafEdgeBatch(
        src=edges.src[rev_perm],
        dst=edges.dst[rev_perm],
        stiffness=edges.stiffness[rev_perm],
        rest_len=edges.rest_len[rev_perm],
        edge_dir=edges.edge_dir[rev_perm],
        strain=edges.strain[rev_perm],
        edge_kind=kind_alt[rev_perm],
        J_src=edges.J_src[rev_perm] if edges.J_src is not None else None,
        J_dst=edges.J_dst[rev_perm] if edges.J_dst is not None else None,
        iso_ratio=edges.iso_ratio[rev_perm] if edges.iso_ratio is not None else None,
    )
    g_fwd = SheafGraph(
        num_nodes=graph.num_nodes,
        fiber_kind=graph.fiber_kind,
        free_mask=graph.free_mask,
        D_phys=graph.D_phys,
        stiff_ratio=graph.stiff_ratio,
        edges=edges_fwd,
        D_mass=graph.D_mass,
        D_ext=graph.D_ext,
        node_pos=graph.node_pos,
    )
    g_rev = SheafGraph(
        num_nodes=graph.num_nodes,
        fiber_kind=graph.fiber_kind,
        free_mask=graph.free_mask,
        D_phys=graph.D_phys,
        stiff_ratio=graph.stiff_ratio,
        edges=edges_rev,
        D_mass=graph.D_mass,
        D_ext=graph.D_ext,
        node_pos=graph.node_pos,
    )
    h_fwd = build_amg_hierarchy(g_fwd, num_levels=2, use_6dof_coarse=True, use_true_sheaf=True)
    h_rev = build_amg_hierarchy(g_rev, num_levels=2, use_6dof_coarse=True, use_true_sheaf=True)
    assert torch.equal(h_fwd.levels[1].edges.edge_kind, h_rev.levels[1].edges.edge_kind)


def test_schatten_spectral_bound_and_safe_eigh_cusolver_resilience(monkeypatch):
    """Verify eigensolver-free Schatten-64 spectral radius bound and _safe_sym_eigh resilience
    against CUDA cuSOLVER `syevjBatched` non-convergence (`error code: 1`) on repeated or
    ill-conditioned 6x6 blocks."""
    from geode.math_utils import _safe_sym_eigh, sym_psd_spectral_radius_bound

    torch.manual_seed(109)
    # Random improper orthogonal matrix R in O(6) with det(R) = -1
    Q_rand, _ = torch.linalg.qr(torch.randn(6, 6, dtype=torch.float64))
    Q_rand[:, 0] = -Q_rand[:, 0] if torch.linalg.det(Q_rand) > 0 else Q_rand[:, 0]
    assert torch.linalg.det(Q_rand).item() < 0

    spectra = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # zero block (pinned)
            [0.0, 0.0, 0.0, 0.0, 0.0, 1200.0],  # Grade-0 rank-1 (5 repeated zeros)
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # 6 repeated eigenvalues
            [3.56e-12, 0.040162, 0.040167, 0.16207, 1.20741, 1.20748],  # clustered + 3e11 spread
            [8.61e-11, 0.68036, 0.68075, 0.68135, 2.45423, 3.63047],  # 3 clustered + 4e10 spread
            [-1e-6, 0.0, 2.961, 8.427, 142717.6, 142717.6],  # negative roundoff + huge repeated max
        ],
        dtype=torch.float64,
    )
    B64 = torch.stack([Q_rand @ torch.diag(s) @ Q_rand.T for s in spectra], dim=0)
    B32 = B64.float()

    # 1. Exact Schatten-64 bounds: ||B||_2 <= rho(B) <= 6^{1/64} ||B||_2 * (1 + pad)
    max_factor = 6.0 ** (1.0 / 64.0)
    for dt, B in ((torch.float64, B64), (torch.float32, B32)):
        rho = sym_psd_spectral_radius_bound(B, squarings=5)
        assert torch.isfinite(rho).all()
        assert rho[0].item() == 0.0
        true_lmax = spectra[1:].abs().amax(dim=-1).to(dt)
        pad = 1e-12 if dt == torch.float64 else 1e-5
        assert (rho[1:] >= true_lmax * (1.0 - 1e-6)).all(), (rho[1:], true_lmax)
        assert (rho[1:] <= true_lmax * max_factor * (1.0 + 2.0 * pad)).all(), (rho[1:], true_lmax)

        # Improper O(6) invariance
        R2, _ = torch.linalg.qr(torch.randn(6, 6, dtype=dt))
        R2[:, 0] = -R2[:, 0] if torch.linalg.det(R2) > 0 else R2[:, 0]
        B_rot = R2.unsqueeze(0) @ B @ R2.T.unsqueeze(0)
        rho_rot = sym_psd_spectral_radius_bound(B_rot, squarings=5)
        tol = 1e-12 if dt == torch.float64 else 1e-5
        assert torch.allclose(rho_rot, rho, rtol=tol, atol=tol)

    # Overflow/underflow-proof scale homogeneity across 1e-20 .. 1e+20 in FP32
    for alpha in (1e-20, 1e3, 1e20):
        rho_s = sym_psd_spectral_radius_bound(B32 * alpha, squarings=5)
        rho_base = sym_psd_spectral_radius_bound(B32, squarings=5)
        assert torch.isfinite(rho_s).all()
        assert torch.allclose(rho_s, rho_base * alpha, rtol=1e-5, atol=0.0)

    # 2. _safe_sym_eigh + sym_pinv_sqrt accuracy & simulated cuSOLVER error code 1 fallback
    psd_spectra = spectra.clamp_min(0.0)
    A_psd = torch.stack([Q_rand @ torch.diag(s) @ Q_rand.T for s in psd_spectra], dim=0).float()
    A_sq, A_pinv, P_act = sym_pinv_sqrt(A_psd, rel_tol=1e-6, abs_eps=1e-10)
    assert torch.isfinite(A_sq).all() and torch.isfinite(A_pinv).all() and torch.isfinite(P_act).all()
    assert torch.allclose(A_sq @ A_pinv, P_act, rtol=1e-4, atol=1e-4)

    real_eigh = torch.linalg.eigh
    calls = {"n": 0}

    def flaky_cusolver_eigh(mat):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError(
                "linalg.eigh: (Batch element 7): The algorithm failed to converge "
                "because the input matrix is ill-conditioned or has too many repeated eigenvalues (error code: 1)."
            )
        return real_eigh(mat)

    monkeypatch.setattr(torch.linalg, "eigh", flaky_cusolver_eigh)
    ev_fb, Q_fb = _safe_sym_eigh(A_psd)
    assert calls["n"] == 2
    assert torch.isfinite(ev_fb).all() and torch.isfinite(Q_fb).all()
    A_psd_sym64 = 0.5 * (A_psd.double() + A_psd.double().transpose(-1, -2))
    ev_ref, _ = real_eigh(A_psd_sym64)
    mat_scale = A_psd_sym64.abs().amax(dim=(-2, -1)).clamp_min(1.0)
    assert torch.allclose(ev_fb / mat_scale.unsqueeze(-1), ev_ref / mat_scale.unsqueeze(-1), atol=1e-12)
    recon = (Q_fb * ev_fb.unsqueeze(-2)) @ Q_fb.transpose(-1, -2)
    assert torch.allclose(
        recon / mat_scale.unsqueeze(-1).unsqueeze(-1),
        A_psd_sym64 / mat_scale.unsqueeze(-1).unsqueeze(-1),
        atol=1e-12,
    )

    A_psd64 = torch.stack([Q_rand @ torch.diag(s) @ Q_rand.T for s in psd_spectra], dim=0)
    ev64, _ = _safe_sym_eigh(A_psd64)
    scale64 = A_psd64.abs().amax(dim=(-2, -1)).clamp_min(1.0)
    assert torch.allclose(ev64 / scale64.unsqueeze(-1), psd_spectra / scale64.unsqueeze(-1), atol=1e-12)


def test_track11_anderson_duffin_anisotropic_edge_sheaf_invariants():
    """Track 11 theorem proof:
      1. Anderson-Duffin matrix parallel sum `A : B^+` satisfies exact Loewner bounds
         `0 <= A : B^+ <= A` and `0 <= A : B^+ <= B^+`, improper reflection O(3) equivariance,
         and exact scale homogeneity `(c A) : (c^{-1} B)^+ == c (A : B^+)`.
      2. On 10^5x anisotropic cloth (membrane >> bending), Track 11 restores O(1) in-plane
         normalized coupling (vs ~1e-4 collapse with legacy scalar edge weights) while
         guaranteeing `0 <= A_hat_l <= 2 P_active` under wild random weights!"""
    torch.manual_seed(111)
    X = torch.randn(5, 3, 3, dtype=torch.float64)
    Y = torch.randn(5, 3, 3, dtype=torch.float64)
    A = X @ X.transpose(-1, -2) + 0.1 * torch.eye(3, dtype=torch.float64)
    B = Y @ Y.transpose(-1, -2) + 0.2 * torch.eye(3, dtype=torch.float64)
    P_sum = anderson_duffin_parallel_sum(A, B)

    # Exact Loewner bounds 0 <= P_sum <= A and P_sum <= B^{-1}
    assert (torch.linalg.eigvalsh(P_sum) >= -1e-12).all()
    assert (torch.linalg.eigvalsh(A - P_sum) >= -1e-11).all()
    B_inv = torch.linalg.inv(B)
    assert (torch.linalg.eigvalsh(B_inv - P_sum) >= -1e-11).all()

    # Exact improper reflection O(3) equivariance & scale homogeneity
    R_imp = _random_orthogonal(112, proper=False, dtype=torch.float64)
    P_rot = anderson_duffin_parallel_sum(R_imp @ A @ R_imp.T, R_imp @ B @ R_imp.T)
    assert torch.allclose(P_rot, R_imp @ P_sum @ R_imp.T, atol=1e-11)
    c = 42.5
    P_sc = anderson_duffin_parallel_sum(c * A, B / c)
    assert torch.allclose(P_sc, c * P_sum, rtol=1e-11, atol=1e-12)

    # 10^5x membrane-to-bending anisotropic cloth: compare Track 11 vs legacy isotropic scalar
    scene, state = make_cloth_scene(
        grid_n=6, layers=1, stiffness_mu=1.0e5, stiffness_lam=3.0e5, bending_k=0.5, with_sphere=False, dtype=torch.float64
    )
    graph = scene.build_sheaf_graph(state)
    h_aniso = build_amg_hierarchy(graph, num_levels=3, use_aniso_tensor_sheaf=True, use_galerkin_coarse=True)
    h_legacy = build_amg_hierarchy(graph, num_levels=3, use_aniso_tensor_sheaf=False, use_galerkin_coarse=False)

    # Track 11 keeps normalized coupling O(1) across membrane directions; legacy scalar collapses!
    k_aniso = float(h_aniso.levels[0].edge_k_norm.median().item())
    k_legacy = float(h_legacy.levels[0].edge_k_norm.median().item())
    assert k_aniso > 0.05, f"Expected O(1) Track 11 normalized coupling, got {k_aniso}"
    assert k_aniso > 2.5 * k_legacy, f"Expected Track 11 ({k_aniso}) >> legacy ({k_legacy})"

    # Direct in-plane membrane (x, z) coupling comparison: Track 11 stays O(1), legacy collapses >100x!
    lvl_a0 = h_aniso.levels[0]
    lvl_l0 = h_legacy.levels[0]
    assert lvl_a0.edge_W_hat is not None and lvl_a0.D_inv_sqrt is not None and lvl_l0.D_inv_sqrt is not None
    v_xz = torch.randn(graph.num_nodes, 3, dtype=torch.float64) * graph.free_mask.unsqueeze(-1).double()
    v_xz[:, 1] = 0.0
    v_xz = v_xz / torch.linalg.norm(v_xz).clamp_min(1e-12)
    solver_cmp = GeodeSolver(GeodeConfig.core()).double()
    op_a, _, _ = solver_cmp.build_operator(graph, h_aniso)
    op_l, _, _ = solver_cmp.build_operator(graph, h_legacy)
    rq_xz_aniso = float((v_xz * op_a._apply_A_hat(op_a.caches[0], v_xz)).sum().item())
    rq_xz_legacy = float((v_xz * op_l._apply_A_hat(op_l.caches[0], v_xz)).sum().item())
    assert rq_xz_aniso > 0.1, f"Track 11 in-plane A_hat RQ collapsed: {rq_xz_aniso}"
    assert rq_xz_aniso > 100.0 * max(rq_xz_legacy, 1e-12), (
        f"Expected Track 11 in-plane RQ ({rq_xz_aniso}) > 100x legacy ({rq_xz_legacy})"
    )

    # Wild random weights still strictly respect 0 <= A_hat_l <= 2 P_active on every level!
    solver = GeodeSolver(GeodeConfig.core()).double()
    with torch.no_grad():
        for p in solver.parameters():
            p.normal_(0.0, 2.0)
    op, _, _ = solver.build_operator(graph, h_aniso)
    for l_idx, c_lvl in enumerate(op.caches):
        lvl = c_lvl.level
        assert lvl.free_mask is not None and lvl.P_active is not None
        for _ in range(4):
            v = torch.randn(lvl.num_nodes, lvl.dof_dim, dtype=torch.float64) * lvl.free_mask.unsqueeze(-1).double()
            v = torch.bmm(lvl.P_active, v.unsqueeze(-1)).squeeze(-1)
            v_sq = float((v * v).sum().item())
            if v_sq <= 1e-12:
                continue
            av = op._apply_A_hat(c_lvl, v)
            rq = float((v * av).sum().item()) / v_sq
            assert -1e-6 <= rq <= 2.0 + 1e-6, f"Level {l_idx} A_hat_l RQ={rq} outside [0, 2]"


def test_track12_galerkin_vcycle_and_coarsest_cholesky_exact_spd():
    """Track 12 theorem proof:
      1. Anisotropy-immune kinematic Gram projector keeps out-of-plane bending DOFs active on
         10^5x contrast Kirchhoff shells (never annihilated by D_sum rel_tol!).
      2. Free-node Coarsest Cholesky activates even with large clamped/Dirichlet walls.
      3. Both Multiplicative V-Cycle and legacy Additive BPX are strictly global SPD under wild
         random weights, with and without Coarsest Cholesky."""
    torch.manual_seed(121)
    sh, st_h = make_kirchhoff_bending_shell_scene(grid_n=12, stiffness_contrast=1.0e5, dtype=torch.float64)
    gh = sh.build_sheaf_graph(st_h)
    hh = build_amg_hierarchy(gh, adaptive_levels=True, max_levels=6, use_aniso_tensor_sheaf=True, use_galerkin_coarse=True)
    # Out-of-plane y lane (index 1) must remain active on coarse Level 1 despite 10^7 D_xx / D_yy ratio!
    lvl1 = hh.levels[1]
    assert lvl1.P_active is not None and lvl1.free_mask is not None
    y_act = lvl1.P_active[lvl1.free_mask, 1, 1]
    assert (y_act > 0.99).all(), f"Kinematic Gram projector dropped normal y DOFs: min={y_act.min().item()}"

    for cfg in (
        GeodeConfig.core(),
        GeodeConfig(use_multiplicative_vcycle=True, use_coarsest_direct_solve=False),
        GeodeConfig(use_multiplicative_vcycle=False, use_coarsest_direct_solve=True),
    ):
        solver = GeodeSolver(cfg).double()
        with torch.no_grad():
            for p in solver.parameters():
                p.normal_(0.0, 1.5)
        op, _, _ = solver.build_operator(gh, hh)
        if cfg.use_coarsest_direct_solve:
            assert op.caches[-1].coarsest_chol is not None, "Expected free-node Coarsest Cholesky on clamped shell!"
        lane = stalk_lane_mask(gh.fiber_kind, gh.free_mask, torch.float64)
        u = torch.randn(gh.num_nodes, 3, dtype=torch.float64) * lane
        v = torch.randn(gh.num_nodes, 3, dtype=torch.float64) * lane
        assert torch.allclose(
            (u * op.apply_physical(v)).sum(), (v * op.apply_physical(u)).sum(), rtol=1e-9, atol=1e-10
        )
        assert (u * op.apply_physical(u)).sum().item() > 0.0


def test_track13_strictly_residual_free_spd_operator():
    """Track 13 theorem proof: Head-1 SPD preconditioner P_theta(G) is bit-independent of g_phys
    and scalar GRU memory state across PCG / MINRES / P-LBFGS / IFT evaluations."""
    torch.manual_seed(131)
    scene, state = make_coupled_multiphysics_scene(cloth_n=4, dtype=torch.float64)
    graph = scene.build_sheaf_graph(state)
    hier = build_amg_hierarchy(graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
    _, g_real = scene.energy_and_grad(state)

    solver = GeodeSolver(GeodeConfig.core()).double()
    with torch.no_grad():
        for p in solver.parameters():
            p.normal_(0.0, 0.8)

    op_none, _, _ = solver.build_operator(graph, hier)
    op_zero, _, _ = solver.build_operator(graph, hier, torch.zeros_like(g_real), iteration=0)
    op_wild, _, _ = solver.build_operator(
        graph,
        hier,
        1.0e4 * torch.randn_like(g_real),
        state=GeodeStepState(
            mem_levels=[torch.randn(graph.num_nodes, solver.cfg.mem_dim, dtype=torch.float64)]
        ),
        iteration=7,
    )
    probe = torch.randn_like(g_real)
    out_none = op_none.apply_physical(probe)
    out_zero = op_zero.apply_physical(probe)
    out_wild = op_wild.apply_physical(probe)
    assert torch.allclose(out_none, out_zero, rtol=0.0, atol=1e-12)
    assert torch.allclose(out_none, out_wild, rtol=0.0, atol=1e-12)


def test_track14_stable_neohookean_fp32_monotone_pcg_and_active_manifold_plbfgs():
    """Track 14 theorem & bugfix checks:
      1. Stable Neo-Hookean FP32 energy is strictly non-negative on 10^5x contrast Kirchhoff shell
         (eliminates catastrophic cancellation in I2 - 3 + 2(1 - J)).
      2. Exact A-norm unrolled PCG training loss is strictly non-positive (monotone contraction).
      3. Active-Manifold Tangent-Projected P-LBFGS converges cleanly with 0 penetrations under
         multi-layer cloth sphere contact."""
    # 1. FP32 Stable Neo-Hookean non-negativity at 10^5x stiffness contrast
    sh32, st32 = make_kirchhoff_bending_shell_scene(grid_n=8, stiffness_contrast=1.0e5, dtype=torch.float32)
    e32, g32 = sh32.energy_and_grad(st32)
    assert torch.isfinite(e32) and torch.isfinite(g32).all()
    assert float(e32.item()) >= -1e-6, f"FP32 Stable Neo-Hookean cancellation produced negative energy {e32.item()}"

    # 2. Exact A-norm monotone unrolled PCG loss <= 0
    import random
    from geode.train import _hutchinson_and_unrolled_pcg_loss

    torch.manual_seed(141)
    sc_bar, st_bar = make_3d_bending_bar_scene(nx=6, ny=2, nz=2)
    g_bar = sc_bar.build_sheaf_graph(st_bar)
    h_bar = build_amg_hierarchy(g_bar, adaptive_levels=True)
    _, grad_bar = sc_bar.energy_and_grad(st_bar)
    solver = GeodeSolver(GeodeConfig.nano())
    op, _, _ = solver.build_operator(g_bar, h_bar)
    g_ref_tilde = op.whiten_grad(grad_bar)
    hutch_loss, pcg_loss, p_err_val = _hutchinson_and_unrolled_pcg_loss(
        sc_bar, st_bar, g_bar, h_bar, op, g_ref_tilde, random.Random(141), pcg_unroll_iters=5
    )
    assert torch.isfinite(hutch_loss) and torch.isfinite(pcg_loss) and math.isfinite(p_err_val)
    assert float(pcg_loss.item()) < 0.0, f"Exact A-norm PCG log-ratio must be strictly negative, got {pcg_loss.item()}"

    # 3. Active-Manifold Tangent-Projected P-LBFGS under active multi-layer cloth sphere contact
    sc_c, st_c = make_cloth_scene(grid_n=6, layers=2, with_sphere=True, dtype=torch.float64)
    verts_per = 7 * 7
    st_c.x[:, 1] -= 0.045
    st_c.x[verts_per:, 1] -= 0.020
    st_c.x_prev.copy_(st_c.x)
    sc_c.x_tilde = st_c.x + sc_c.free_mask.unsqueeze(-1).double() * (
        sc_c.dt * torch.tensor([0.8, -2.0, 0.4], dtype=torch.float64) + (sc_c.dt**2) * sc_c.gravity
    )
    rep = solve_geode_plbfgs(GeodeSolver(GeodeConfig.nano()).double(), sc_c, st_c, iters=12)
    assert rep.final_energy < rep.initial_energy
    assert rep.penetrations == 0


def test_track10_metriplectic_sgs_wkb_kwave_o3_equivariance():
    """Verify Track 10 Metriplectic SGS with optional ZeroModel WKB wavevector `k_wave`
    preserves exact momentum, total energy passivity, e_sgs >= 0, and improper reflection O(3) equivariance."""
    torch.manual_seed(151)
    u0, edges, e_sgs0, _, _ = make_metriplectic_fluid_graph(nx=4, ny=4, nz=4, dtype=torch.float64)
    k_wave = torch.randn_like(u0)
    solver = GeodeSolver(GeodeConfig.core()).double()
    with torch.no_grad():
        for p in solver.parameters():
            p.normal_(0.0, 1.0)

    u_new, e_new, stats = solver.apply_metriplectic_sgs(
        u0, edges, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=e_sgs0, k_wave=k_wave
    )
    assert stats["momentum_drift"] < 1e-12
    assert stats["e_tot_after"] <= stats["e_tot_before"] + 1e-12
    assert (e_new >= -1e-12).all()

    R_imp = _random_orthogonal(157, proper=False, dtype=torch.float64)
    rot_edges = SheafEdgeBatch(
        src=edges.src,
        dst=edges.dst,
        stiffness=edges.stiffness,
        rest_len=edges.rest_len,
        edge_dir=edges.edge_dir @ R_imp.T,
        strain=edges.strain,
        edge_kind=edges.edge_kind,
        iso_ratio=edges.iso_ratio,
    )
    u_rot, e_rot, _ = solver.apply_metriplectic_sgs(
        u0 @ R_imp.T, rot_edges, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=e_sgs0, k_wave=k_wave @ R_imp.T
    )
    assert torch.allclose(u_rot, u_new @ R_imp.T, rtol=1e-8, atol=1e-9)
    assert torch.allclose(e_rot, e_new, rtol=1e-8, atol=1e-9)


def test_native_6dof_steiner_gauge_and_static_cantilever():
    """Verify native dof_dim == 6 graphs apply exact Steiner congruence E = diag(I_3, r_gyr^{-1} I_3),
    preserving ker(delta) = se(3), exact SPD symmetry, and static cantilever convergence."""
    from geode.physics import make_static_fracture_cantilever_scene

    torch.manual_seed(161)
    sc, st = make_static_fracture_cantilever_scene(num_shards=16, side=0.2, dtype=torch.float64)
    g_split = sc.build_sheaf_graph(st)
    h_split = build_amg_hierarchy(g_split, adaptive_levels=True, use_native_6dof_gauge=True)
    assert h_split.gauge_map is not None
    solver = GeodeSolver(GeodeConfig.nano()).double()
    op_split, _, _ = solver.build_operator(g_split, h_split)

    # Construct an equivalent native dof_dim == 6 graph directly in physical [x, theta] units
    assert g_split.rigid_pairs is not None and g_split.D_rigid6 is not None
    M = int(g_split.rigid_pairs.shape[0])
    lin_ids = g_split.rigid_pairs[:, 0]
    pos6 = g_split.node_pos[lin_ids]
    free6 = g_split.free_mask[lin_ids]
    src6 = torch.arange(0, M - 1, dtype=torch.long)
    dst6 = torch.arange(1, M, dtype=torch.long)
    mid6 = 0.5 * (pos6[src6] + pos6[dst6])
    e_dir6 = torch.zeros((M - 1, 3), dtype=torch.float64)
    e_dir6[:, 0] = 1.0
    assert sc.glue_k_pos is not None and sc.glue_k_rot is not None
    edges6 = SheafEdgeBatch(
        src=src6,
        dst=dst6,
        stiffness=sc.glue_k_pos.double(),
        rest_len=torch.full((M - 1,), 0.2, dtype=torch.float64),
        edge_dir=e_dir6,
        strain=torch.zeros(M - 1, dtype=torch.float64),
        edge_kind=torch.full((M - 1,), EDGE_TIMOSHENKO_6DOF, dtype=torch.long),
        iso_ratio=torch.full((M - 1,), 0.4167, dtype=torch.float64),
        stiffness_rot=sc.glue_k_rot.double(),
        edge_aniso=torch.full((M - 1,), 0.5833, dtype=torch.float64),
        edge_mid=mid6,
    )
    g6 = SheafGraph(
        num_nodes=M,
        fiber_kind=torch.full((M,), FIBER_RIGID_6DOF, dtype=torch.long),
        free_mask=free6,
        D_phys=g_split.D_rigid6.clone(),
        stiff_ratio=torch.ones(M, dtype=torch.float64),
        edges=edges6,
        node_pos=pos6,
    )
    h6 = build_amg_hierarchy(g6, adaptive_levels=True, use_native_6dof_gauge=True)
    assert h6.gauge_map is not None and h6.gauge_map.is_native_6dof
    # Verify ker(delta) = se(3) on Level-0 Steiner-scaled restriction maps (J_src u_u - J_dst u_v == 0)
    lvl0 = h6.levels[0]
    assert lvl0.edges.J_src is not None and lvl0.edges.J_dst is not None and lvl0.coarse_radius is not None
    omega = torch.tensor([0.3, -0.5, 0.7], dtype=torch.float64)
    trans = torch.tensor([1.1, -0.4, 0.2], dtype=torch.float64)
    u_rb = torch.zeros((M, 6), dtype=torch.float64)
    u_rb[:, :3] = trans + torch.cross(omega.unsqueeze(0).expand(M, 3), pos6, dim=-1)
    u_rb[:, 3:] = lvl0.coarse_radius.unsqueeze(-1) * omega.unsqueeze(0)
    delta_rb = torch.bmm(lvl0.edges.J_src, u_rb[src6].unsqueeze(-1)).squeeze(-1) - torch.bmm(
        lvl0.edges.J_dst, u_rb[dst6].unsqueeze(-1)
    ).squeeze(-1)
    assert float(delta_rb.abs().max().item()) < 1e-10, f"se(3) nullspace broken: max |delta|={delta_rb.abs().max().item()}"

    # Exact SPD symmetry on physical (M, 6) vectors
    op6, _, _ = solver.build_operator(g6, h6)
    u = torch.randn((M, 6), dtype=torch.float64)
    v = torch.randn((M, 6), dtype=torch.float64)
    pu = op6.apply_physical(u)
    pv = op6.apply_physical(v)
    sym_err = abs(float((u * pv).sum().item() - (v * pu).sum().item())) / max(abs(float((u * pv).sum().item())), 1e-12)
    assert sym_err < 1e-10
    assert float((u * pu).sum().item()) > 0.0
    assert op_split.caches[-1].coarsest_chol is not None
    assert op6.caches[-1].coarsest_chol is not None


def test_galerkin_intra_cluster_self_energy_d_intra():
    """Verify intra-cluster Galerkin self-energy D_intra is strictly positive on transverse-stiff
    (iso=0.5) meshes coarsened to 6-DOF, identically zero on pure axial (iso=0.0) planar bar meshes
    (even with zero out-of-plane stiffness), and pure isotropic (iso=1.0) stays 3-DOF."""
    # Build a 4x4 flat grid with iso=1.0 vs iso=0.0
    n_side = 4
    N = n_side * n_side
    pos = torch.zeros((N, 3), dtype=torch.float64)
    for r in range(n_side):
        for c in range(n_side):
            pos[r * n_side + c] = torch.tensor([c * 0.25, 0.0, r * 0.25], dtype=torch.float64)
    esrc, edst, edir = [], [], []
    for r in range(n_side):
        for c in range(n_side):
            u = r * n_side + c
            if c + 1 < n_side:
                esrc.append(u)
                edst.append(u + 1)
                edir.append([1.0, 0.0, 0.0])
            if r + 1 < n_side:
                esrc.append(u)
                edst.append(u + n_side)
                edir.append([0.0, 0.0, 1.0])
    src = torch.tensor(esrc, dtype=torch.long)
    dst = torch.tensor(edst, dtype=torch.long)
    e_dir = torch.tensor(edir, dtype=torch.float64)
    E = len(esrc)
    eye3 = torch.eye(3, dtype=torch.float64)

    def _make_grid(iso_val: float) -> AmgHierarchy:
        k_val = 1.0e5
        D = torch.zeros((N, 3, 3), dtype=torch.float64)
        D[:] = 1.0 * eye3
        for ei in range(E):
            eh = e_dir[ei]
            blk = k_val * ((1.0 - iso_val) * torch.outer(eh, eh) + iso_val * eye3)
            D[src[ei]] += blk
            D[dst[ei]] += blk
        g = SheafGraph(
            num_nodes=N,
            fiber_kind=torch.full((N,), FIBER_DEFORMABLE, dtype=torch.long),
            free_mask=torch.ones(N, dtype=torch.bool),
            D_phys=D,
            D_mass=eye3.unsqueeze(0).expand(N, 3, 3).clone(),
            stiff_ratio=torch.full((N,), 0.9999, dtype=torch.float64),
            edges=SheafEdgeBatch(
                src=src,
                dst=dst,
                stiffness=torch.full((E,), k_val, dtype=torch.float64),
                rest_len=torch.full((E,), 0.25, dtype=torch.float64),
                edge_dir=e_dir,
                strain=torch.zeros(E, dtype=torch.float64),
                edge_kind=torch.full((E,), EDGE_ELASTIC, dtype=torch.long),
                iso_ratio=torch.full((E,), iso_val, dtype=torch.float64),
            ),
            node_pos=pos,
        )
        return build_amg_hierarchy(g, min_coarse_nodes=4, adaptive_levels=True)

    h_fem = _make_grid(0.5)
    h_ax = _make_grid(0.0)
    h_iso = _make_grid(1.0)
    assert h_fem.num_levels >= 2 and h_ax.num_levels >= 2 and h_iso.num_levels >= 2
    assert h_fem.levels[1].dof_dim == 6 and h_ax.levels[1].dof_dim == 6
    assert h_iso.levels[1].dof_dim == 3, "Pure isotropic (iso=1.0) 3-DOF Laplacian must stay in 3-DOF coarse fiber"
    assert h_fem.levels[1].D_ext is not None
    rot_ext_fem = float(torch.diagonal(h_fem.levels[1].D_ext[:, 3:, 3:], dim1=-2, dim2=-1).sum().item())
    assert rot_ext_fem > 1.0e3, f"Expected substantial D_intra rotational self-energy on iso=0.5 grid, got {rot_ext_fem}"
    if h_ax.levels[1].D_ext is not None:
        rot_ext_ax = float(torch.diagonal(h_ax.levels[1].D_ext[:, 3:, 3:], dim1=-2, dim2=-1).sum().item())
        assert rot_ext_ax < 1e-8, f"Expected zero D_intra on pure axial (iso=0) bars, got {rot_ext_ax}"


def test_track15_rg_fixed_point_bounds_head1_stage1_decoupling_and_kaporin():
    """Track 15 (GEODE 0002) theorem checks:
      1. Exact Galerkin fixed point at initialization (gamma_l == 1.0, scale_pol == scale_rot == 1.0)
         and strict Lie-group perturbation bounds under extreme +/-100 weights.
      2. Strict Head-1 / Stage-1 gradient decoupling (`detach_spd_op=True`): nonlinear rollout
         energy/residual produces ZERO gradient on Head-1 and finite nonzero gradient on Stage-1
         (including GRU `mem_gate` & `mem_cand` across K>=2 steps).
      3. Unbiased A-symmetric Kantorovich + Lanczos-Kaporin spectral loss is strictly non-negative,
         finite, and scale-invariant in its spectral dispersion terms."""
    from geode.spec import GEODE_RG_GAIN_DELTA_MAX, GEODE_SCALE_DELTA_MAX
    from geode.train import _is_head1_param, _unrolled_pcg_spectral_loss

    torch.manual_seed(171)
    sc, st = make_3d_bending_bar_scene(nx=6, ny=2, nz=2, dtype=torch.float64)
    g = sc.build_sheaf_graph(st)
    h = build_amg_hierarchy(g, adaptive_levels=True)

    # 1. Exact fixed point at init + strict bounds under extreme +/-100 perturbations
    solver = GeodeSolver(GeodeConfig.nano()).double()
    op0, _, _ = solver.build_operator(g, h)
    for c_idx, c_lvl in enumerate(op0.caches):
        if c_idx + 1 < len(op0.caches):
            assert math.isclose(float(c_lvl.coarse_gain.item()), 1.0, abs_tol=1e-6)
        assert (c_lvl.scale_pol >= math.exp(-GEODE_SCALE_DELTA_MAX) - 1e-6).all()
        assert (c_lvl.scale_pol <= math.exp(GEODE_SCALE_DELTA_MAX) + 1e-6).all()
        assert (c_lvl.scale_rot >= math.exp(-GEODE_SCALE_DELTA_MAX) - 1e-6).all()
        assert (c_lvl.scale_rot <= math.exp(GEODE_SCALE_DELTA_MAX) + 1e-6).all()

    solver_wild = GeodeSolver(GeodeConfig.nano()).double()
    with torch.no_grad():
        for p in solver_wild.parameters():
            p.normal_(0.0, 50.0)
    op_w, _, _ = solver_wild.build_operator(g, h)
    lo_g, hi_g = math.exp(-GEODE_RG_GAIN_DELTA_MAX), math.exp(GEODE_RG_GAIN_DELTA_MAX)
    lo_s, hi_s = math.exp(-GEODE_SCALE_DELTA_MAX), math.exp(GEODE_SCALE_DELTA_MAX)
    for c_idx, c_lvl in enumerate(op_w.caches):
        if c_idx + 1 < len(op_w.caches):
            gv = float(c_lvl.coarse_gain.item())
            assert lo_g - 1e-6 <= gv <= hi_g + 1e-6, f"RG gain {gv} escaped [{lo_g}, {hi_g}]"
        assert (c_lvl.scale_pol >= lo_s - 1e-6).all() and (c_lvl.scale_pol <= hi_s + 1e-6).all()
        assert (c_lvl.scale_rot >= lo_s - 1e-6).all() and (c_lvl.scale_rot <= hi_s + 1e-6).all()

    # 2. Strict Head-1 / Stage-1 gradient decoupling with live K-step GRU BPTT
    solver_dec = GeodeSolver(GeodeConfig.nano()).double()
    with torch.no_grad():
        assert solver_dec.mom_head is not None
        solver_dec.mom_head.weight.normal_(0.0, 0.1)
    solver_dec.zero_grad(set_to_none=True)
    _, grad0 = sc.energy_and_grad(st, create_graph=False)
    step_st = GeodeStepState()
    cur_st = st.clone()
    cur_g = grad0.detach()
    roll_loss = torch.zeros((), dtype=torch.float64)
    for k in range(3):
        gk = sc.build_sheaf_graph(cur_st.detach())
        hk = refresh_amg_metrics(h, gk) if k > 0 else h
        dq, _, next_st = solver_dec.propose_step(
            gk, hk, cur_g, state=step_st, iteration=k, use_momentum=True, detach_spd_op=True
        )
        cur_st = sc.retract(cur_st, dq)
        ek, gk_grad = sc.energy_and_grad(cur_st, create_graph=(k == 2))
        roll_loss = roll_loss + ek
        step_st = solver_dec.record_applied_step(
            gk,
            GeodeStepState(
                prev_g_tilde=next_st.prev_g_tilde.detach() if next_st.prev_g_tilde is not None else None,
                prev_s1_tilde=next_st.prev_s1_tilde,
                prev_s2_tilde=next_st.prev_s2_tilde,
                prev_r_trunc_tilde=next_st.prev_r_trunc_tilde,
                prev_trunc_ratio=next_st.prev_trunc_ratio,
                mem_levels=list(next_st.mem_levels),
            ),
            dq.detach(),
            dq.detach(),
            hierarchy=hk,
        )
        cur_g = gk_grad.detach()
    roll_loss.backward()
    for pname, param in solver_dec.named_parameters():
        if _is_head1_param(pname):
            assert param.grad is None, f"Head-1 param {pname} leaked nonlinear rollout grad!"
    assert solver_dec.mom_head is not None and solver_dec.mom_head.weight.grad is not None
    assert float(solver_dec.mom_head.weight.grad.abs().sum().item()) > 0.0
    assert solver_dec.mem_gate is not None and solver_dec.mem_gate.weight.grad is not None
    assert float(solver_dec.mem_gate.weight.grad.abs().sum().item()) > 0.0

    # 3. Unbiased Kantorovich + Lanczos-Kaporin exact non-negativity & monotone PCG contraction
    class _ScaledOp:
        def __init__(self, inner, scale: float):
            self.inner = inner
            self.scale = scale

        def apply_whitened(self, v: torch.Tensor) -> torch.Tensor:
            return self.scale * self.inner.apply_whitened(v)

    dq_h = torch.zeros_like(st.x, requires_grad=True)
    e_h = sc.energy(st, dq_tangent=dq_h)
    (g_h,) = torch.autograd.grad(e_h, dq_h, create_graph=True)
    lane = stalk_lane_mask(g.fiber_kind, g.free_mask, torch.float64)
    g_h = g_h * lane

    def hvp_w(v_t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            vp = op0.unwhiten_disp(v_t)
        (hv,) = torch.autograd.grad((g_h * vp).sum(), dq_h, retain_graph=True)
        with torch.no_grad():
            return op0.whiten_grad((hv * lane).detach()) + 1e-7 * v_t

    x_star = torch.randn(g.num_nodes, 3, dtype=torch.float64) * lane
    b_pcg = hvp_w(x_star).detach()
    ls1, lp1, _ = _unrolled_pcg_spectral_loss(x_star, b_pcg, op0, hvp_w, max_iters=6)
    ls5, lp5, _ = _unrolled_pcg_spectral_loss(x_star, b_pcg, _ScaledOp(op0, 5.0), hvp_w, max_iters=6)
    assert ls1 is not None and lp1 is not None and ls5 is not None and lp5 is not None
    assert float(ls1.item()) >= 0.0 and float(lp1.item()) < 0.0
    # PCG contraction is strictly invariant to positive operator rescaling P -> 5 P!
    assert math.isclose(float(lp1.item()), float(lp5.item()), rel_tol=1e-6, abs_tol=1e-6)


def test_cyclic_jacobi_3x3_and_6x6_exactness_and_o3_equivariance():
    """Verify sync-free 3x3 and Brent-Luk 6x6 Cyclic Jacobi eigensolvers match LAPACK to FP64 machine precision
    across ill-conditioned (1e11 spread), rank-1, zero, and repeated spectra, and preserve O(3) equivariance."""
    from geode.math_utils import _jacobi_sym_eigh_3x3, _jacobi_sym_eigh_6x6, _safe_sym_eigh

    torch.manual_seed(17)
    for d, jfn in ((3, _jacobi_sym_eigh_3x3), (6, _jacobi_sym_eigh_6x6)):
        mats = []
        # Random SPD with condition numbers up to 1e11
        for exp in (0.0, 4.0, 8.0, 11.0):
            Q, _ = torch.linalg.qr(torch.randn(16, d, d, dtype=torch.float64))
            ev = torch.logspace(0.0, -exp, d, dtype=torch.float64).unsqueeze(0).expand(16, d)
            mats.append(Q @ torch.diag_embed(ev) @ Q.transpose(-1, -2))
        # Rank-1, repeated eigenvalues, zero matrix, pure diagonal
        v1 = torch.randn(8, d, 1, dtype=torch.float64)
        mats.append(v1 @ v1.transpose(-1, -2))
        mats.append(torch.eye(d, dtype=torch.float64).unsqueeze(0).expand(4, d, d) * 3.5)
        mats.append(torch.zeros(4, d, d, dtype=torch.float64))
        A = torch.cat(mats, dim=0)
        A = 0.5 * (A + A.transpose(-1, -2))

        evals_j, evecs_j = jfn(A)
        evals_ref, _ = torch.linalg.eigh(A)
        # Check eigenvalues sorted ascending and matching LAPACK
        ev_err = (evals_j - evals_ref).abs().max().item()
        rec = evecs_j @ torch.diag_embed(evals_j) @ evecs_j.transpose(-1, -2)
        rec_err = (rec - A).abs().max().item() / A.abs().max().clamp_min(1.0).item()
        eye_d = torch.eye(d, dtype=torch.float64).unsqueeze(0)
        orth_err = (evecs_j.transpose(-1, -2) @ evecs_j - eye_d).abs().max().item()
        assert ev_err < 1e-12, f"d={d} eval mismatch: {ev_err}"
        assert rec_err < 1e-12, f"d={d} recon mismatch: {rec_err}"
        assert orth_err < 1e-12, f"d={d} orth mismatch: {orth_err}"

        # Improper reflection O(3) equivariance on _safe_sym_eigh(..., use_jacobi=True)
        R_ref, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
        if torch.linalg.det(R_ref) > 0:
            R_ref[:, 0] = -R_ref[:, 0]
        Q_big = R_ref if d == 3 else torch.block_diag(R_ref, R_ref)
        A_rot = Q_big @ A[:8] @ Q_big.T
        ev_orig, V_orig = _safe_sym_eigh(A[:8], use_jacobi=True)
        ev_rot, V_rot = _safe_sym_eigh(A_rot, use_jacobi=True)
        assert (ev_orig - ev_rot).abs().max().item() < 1e-12
        # Reconstructed matrix square-root must satisfy sqrt(Q A Q^T) == Q sqrt(A) Q^T
        S_orig = V_orig @ torch.diag_embed(ev_orig.clamp_min(0.0).sqrt()) @ V_orig.transpose(-1, -2)
        S_rot = V_rot @ torch.diag_embed(ev_rot.clamp_min(0.0).sqrt()) @ V_rot.transpose(-1, -2)
        assert (S_rot - Q_big @ S_orig @ Q_big.T).abs().max().item() < 1e-11


def test_multirhs_vcycle_and_pcg_loss_exactness():
    """Verify 3D Multi-RHS (N, d, K) V-cycle, cached HVP, and unrolled PCG loss+gradients match 2D serial."""
    from geode.train import _unrolled_pcg_spectral_loss

    torch.manual_seed(11)
    solver = GeodeSolver(GeodeConfig.nano())
    for sc, st in (
        make_cloth_scene(grid_n=5, layers=1, stiffness_mu=1e3, stiffness_lam=3e3, with_sphere=False),
        make_coupled_multiphysics_scene(cloth_n=4, rigid_mass=20.0),
    ):
        g = sc.build_sheaf_graph(st)
        h = build_amg_hierarchy(g, num_levels=3)
        op, _, _ = solver.build_operator(g, h)
        N0, d0 = h.levels[0].num_nodes, h.levels[0].dof_dim
        v3 = torch.randn((N0, d0, 2), dtype=st.x.dtype)
        z_bat = op.apply_whitened(v3)
        z_ser = torch.stack([op.apply_whitened(v3[:, :, k]) for k in range(2)], dim=-1)
        assert (z_bat - z_ser).abs().max().item() < 1e-5

        hvp_fn = sc.build_cached_hvp(st)
        lane = sc.lane_mask(st.x.dtype)

        def hvp_w(v_t: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                vp = op.unwhiten_disp(v_t)
            hv = hvp_fn(vp).detach()
            with torch.no_grad():
                return op.whiten_grad(hv) + 1e-7 * v_t

        x0 = torch.randn((N0, d0), dtype=st.x.dtype)
        x1 = torch.randn((N0, d0), dtype=st.x.dtype)
        b0 = hvp_w(x0).detach()
        b1 = hvp_w(x1).detach()

        solver.zero_grad()
        ls0, lp0, _ = _unrolled_pcg_spectral_loss(x0, b0, op, hvp_w, max_iters=5)
        ls1, lp1, _ = _unrolled_pcg_spectral_loss(x1, b1, op, hvp_w, max_iters=3)
        assert ls0 is not None and lp0 is not None and ls1 is not None and lp1 is not None
        loss_ser = 0.5 * (ls0 + ls1) + 0.5 * (lp0 + lp1)
        loss_ser.backward()
        g_ser = {k: p.grad.clone() for k, p in solver.named_parameters() if p.grad is not None}

        solver.zero_grad()
        op2, _, _ = solver.build_operator(g, h)
        ls_b, lp_b, _ = _unrolled_pcg_spectral_loss(
            torch.stack([x0, x1], dim=-1),
            torch.stack([b0, b1], dim=-1),
            op2,
            hvp_w,
            max_iters=5,
            step_limits=(5, 3),
            return_float=False,
        )
        assert ls_b is not None and lp_b is not None
        (ls_b + lp_b).backward()
        g_bat = {k: p.grad.clone() for k, p in solver.named_parameters() if p.grad is not None}

        assert abs((ls_b + lp_b).item() - loss_ser.item()) < 1e-5
        max_rel_g = max(
            (g_ser[k] - g_bat[k]).abs().max().item() / max(g_ser[k].abs().max().item(), 1.0) for k in g_ser
        )
        assert max_rel_g < 1e-4


def test_disjoint_union_supergraph_exactness():
    """Verify Disjoint-Union Super-Graph batching produces exact forward+backward match vs individual graphs."""
    import random
    from geode.sheaf import hierarchy_batch_signature, merge_amg_hierarchies
    from geode.train import (
        _eval_supergraph_spectral_loss,
        _prepare_supergraph_spectral_context,
        _sample_procedural_scene,
    )

    torch.manual_seed(3)
    rng = random.Random(19)
    solver = GeodeSolver(GeodeConfig.core())
    with torch.no_grad():
        for p in solver.parameters():
            p.add_(0.04 * torch.randn_like(p))

    buckets: dict[tuple, list] = {}
    for _ in range(28):
        ent = _sample_procedural_scene(2, rng, torch.device("cpu"), 3)
        buckets.setdefault(hierarchy_batch_signature(ent.hierarchy), []).append(ent)
    big_bucket = max(buckets.values(), key=len)[:4]
    assert len(big_bucket) >= 2
    items = [(e.scene, e.state, e.graph, e.hierarchy) for e in big_bucket]

    # 1. Exact operator forward equivalence
    vs = [torch.randn((e.hierarchy.levels[0].num_nodes, e.hierarchy.levels[0].dof_dim, 2)) for e in big_bucket]
    outs_ser = [solver.build_operator(e.graph, e.hierarchy)[0].apply_whitened(v) for e, v in zip(big_bucket, vs)]
    sg, sh = merge_amg_hierarchies([e.graph for e in big_bucket], [e.hierarchy for e in big_bucket])
    out_sup = solver.build_operator(sg, sh)[0].apply_whitened(torch.cat(vs, dim=0))
    assert (out_sup - torch.cat(outs_ser, dim=0)).abs().max().item() < 1e-5

    # 2. Exact Super-Graph unrolled PCG loss & backward gradient equivalence
    ctx_sup = _prepare_supergraph_spectral_context(items, random.Random(55), pcg_unroll_iters=5)
    solver.zero_grad()
    ls_sup, lp_sup, _ = _eval_supergraph_spectral_loss(solver, ctx_sup, pcg_unroll_iters=5)
    (ls_sup + lp_sup).backward()
    g_sup = {k: p.grad.clone() for k, p in solver.named_parameters() if p.grad is not None}

    offsets = ctx_sup.super_hier.levels[0].batch_node_offsets
    assert offsets is not None
    solver.zero_grad()
    loss_ser = torch.zeros(())
    for b, it_b in enumerate(items):
        s_i, e_i = offsets[b], offsets[b + 1]
        ctx_b = _prepare_supergraph_spectral_context([it_b], random.Random(55), pcg_unroll_iters=5)
        ctx_b.X_batch = ctx_sup.X_batch[s_i:e_i]
        ctx_b.B_batch = ctx_sup.B_batch[s_i:e_i]
        ls_b, lp_b, _ = _eval_supergraph_spectral_loss(solver, ctx_b, pcg_unroll_iters=5)
        loss_ser = loss_ser + (ls_b + lp_b) / float(len(items))
    loss_ser.backward()
    g_ser = {k: p.grad.clone() for k, p in solver.named_parameters() if p.grad is not None}

    assert abs((ls_sup + lp_sup).item() - loss_ser.item()) < 1e-5
    max_rel = max(
        (g_sup[k] - g_ser[k]).abs().max().item() / max(g_ser[k].abs().max().item(), 1.0) for k in g_ser
    )
    assert max_rel < 1e-4


def test_multi_tier_cotraining_and_kaggle_runtime(tmp_path):
    """Verify configure_kaggle_runtime and train_geode_multi_tier co-train Nano+Core cleanly."""
    from geode.train import TrainConfig, configure_kaggle_runtime, train_geode_multi_tier

    rt = configure_kaggle_runtime(num_workers=2)
    assert rt["torch_threads"] >= 1

    core = GeodeSolver(GeodeConfig.core())
    nano = GeodeSolver(GeodeConfig.nano())
    hists = train_geode_multi_tier(
        {"core": core, "nano": nano},
        TrainConfig(
            total_steps=3,
            batch_size=2,
            accum_steps=1,
            unroll_iters=2,
            pcg_unroll_iters=3,
            pool_size=6,
            val_every=3,
            log_every=0,
            seed=42,
            device="cpu",
        ),
    )
    for tier, model in (("core", core), ("nano", nano)):
        assert len(hists[tier]["step"]) >= 1
        assert len(hists[tier]["val_gmean_iters"]) == 2
        assert all(math.isfinite(x) for x in hists[tier]["loss"])
        kmdl_p = tmp_path / f"geode_{tier}.kmdl"
        export_geode_to_kmdl(model, kmdl_p, model_id=f"kerf.geode.{tier}", version="0004", dtype="f16")
        manifest, _, _ = verify_and_read_kmdl(kmdl_p)
        assert manifest["version"] == "0004"


def test_multi_model_benchmark_suite_shared_baselines(tmp_path):
    """Verify run_multi_model_benchmark_suite evaluates Nano & Core with shared classical baselines."""
    from geode.benchmarks import (
        format_multi_model_ascii,
        format_multi_model_markdown,
        run_multi_model_benchmark_suite,
    )

    out_json = tmp_path / "suite_bench.json"
    payload = run_multi_model_benchmark_suite(
        {"Nano": GeodeSolver(GeodeConfig.nano()), "Core": GeodeSolver(GeodeConfig.core())},
        device="cpu",
        scale="fast",
        iters=2,
        out_json=out_json,
    )
    assert out_json.exists()
    assert payload["tiers"] == ["Nano", "Core"]
    assert "Nano" in payload["summary"] and "Core" in payload["summary"]
    md = format_multi_model_markdown(payload)
    asc = format_multi_model_ascii(payload)
    assert "GEODE 0004 Lineup Summary" in md and "VanillaNeDO" not in md
    assert "GEODE 0004 Multi-Tier Benchmark Summary" in asc


def test_cholesky_solve_safe_exactness_and_no_cholesky_solve_call(monkeypatch):
    """Verify _cholesky_solve_safe matches torch.cholesky_solve to FP64 precision (forward + backward)
    and that single-graph and B=4 Super-Graph coarsest solves never invoke torch.cholesky_solve
    (avoiding CUDA MAGMA sm_75 kernel image errors on Tesla T4)."""
    import os
    import random
    from geode.model import _cholesky_solve_safe
    from geode.sheaf import hierarchy_batch_signature
    from geode.train import (
        _ensure_safe_cuda_linalg_backend,
        _eval_supergraph_spectral_loss,
        _prepare_supergraph_spectral_context,
        _sample_procedural_scene,
        configure_kaggle_runtime,
    )

    torch.manual_seed(123)
    for shape_prefix, M in (((), 24), ((4,), 36)):
        for K in (1, 2):
            A_raw = torch.randn((*shape_prefix, M, M), dtype=torch.float64)
            A_base = A_raw @ A_raw.transpose(-1, -2) + 0.5 * torch.eye(M, dtype=torch.float64)
            A_ref = A_base.clone().requires_grad_(True)
            L_ref = torch.linalg.cholesky(A_ref)
            L_ref.retain_grad()
            rhs_ref = torch.randn((*shape_prefix, M, K), dtype=torch.float64, requires_grad=True)
            sol_ref = torch.cholesky_solve(rhs_ref, L_ref)
            (sol_ref.pow(2).sum()).backward()

            A_safe = A_base.clone().requires_grad_(True)
            L_safe = torch.linalg.cholesky(A_safe)
            L_safe.retain_grad()
            rhs_safe = rhs_ref.detach().clone().requires_grad_(True)
            sol_safe = _cholesky_solve_safe(rhs_safe, L_safe)
            (sol_safe.pow(2).sum()).backward()

            assert (sol_safe - sol_ref).abs().max().item() < 1e-12
            assert A_safe.grad is not None and A_ref.grad is not None
            assert L_safe.grad is not None and L_ref.grad is not None
            assert rhs_safe.grad is not None and rhs_ref.grad is not None
            # PyTorch <=2.10 cholesky_solve backward leaves non-zero entries in the unused strict
            # upper triangle of L.grad (discarded by cholesky backward), whereas solve_triangular
            # strictly zeros it. Verify exact match on tril(L.grad), clean triu(L_safe.grad)==0,
            # and exact end-to-end gradient w.r.t. the SPD matrix A.
            assert torch.triu(L_safe.grad, diagonal=1).abs().max().item() == 0.0
            assert (torch.tril(L_safe.grad) - torch.tril(L_ref.grad)).abs().max().item() < 1e-11
            assert (A_safe.grad - A_ref.grad).abs().max().item() < 1e-11
            assert (rhs_safe.grad - rhs_ref.grad).abs().max().item() < 1e-11

    # Verify runtime helper sets cuSOLVER env preference safely on CPU
    rt = configure_kaggle_runtime(num_workers=2)
    assert "linalg_backend" in rt
    assert _ensure_safe_cuda_linalg_backend(torch.device("cpu")) == "cpu"
    assert os.environ.get("TORCH_LINALG_PREFER_CUSOLVER") == "1"

    # Forbid torch.cholesky_solve globally and run single-graph + B=4 Super-Graph forward/backward
    def _forbid_cholesky_solve(*args, **kwargs):
        raise RuntimeError("torch.cholesky_solve must not be called (MAGMA sm_75 hazard)")

    monkeypatch.setattr(torch, "cholesky_solve", _forbid_cholesky_solve)

    solver = GeodeSolver(GeodeConfig.core())
    rng = random.Random(29)
    buckets: dict[tuple, list] = {}
    for _ in range(28):
        ent = _sample_procedural_scene(0, rng, torch.device("cpu"), 3)
        buckets.setdefault(hierarchy_batch_signature(ent.hierarchy), []).append(ent)
    big_bucket = max(buckets.values(), key=len)[:4]
    assert len(big_bucket) >= 2

    # Single-graph 2D + 3D coarsest solve
    e0 = big_bucket[0]
    op0, _, _ = solver.build_operator(e0.graph, e0.hierarchy)
    assert op0.caches[-1].coarsest_chol is not None
    v2 = torch.randn((e0.hierarchy.levels[0].num_nodes, e0.hierarchy.levels[0].dof_dim))
    v3 = torch.randn((e0.hierarchy.levels[0].num_nodes, e0.hierarchy.levels[0].dof_dim, 2))
    assert torch.isfinite(op0.apply_whitened(v2)).all()
    assert torch.isfinite(op0.apply_whitened(v3)).all()

    # Batched Disjoint-Union Super-Graph coarsest solve + backward
    items = [(e.scene, e.state, e.graph, e.hierarchy) for e in big_bucket]
    ctx = _prepare_supergraph_spectral_context(items, random.Random(7), pcg_unroll_iters=4)
    solver.zero_grad()
    lp, lpcg, _ = _eval_supergraph_spectral_loss(solver, ctx, pcg_unroll_iters=4)
    (lp + lpcg).backward()
    assert torch.isfinite(lp) and torch.isfinite(lpcg)


def test_compiled_kernels_per_signature_exactness_and_zero_recompile_limit():
    """Verify per-signature torch.compile(dynamic=True) sheaf & W kernels match eager forward+backward
    across mixed d=3/6, J=None/Tensor (including aliased J_src is J_dst), stride-2 edge indices,
    and 2D no_grad + 3D grad calls without ever hitting Dynamo's config.recompile_limit."""
    import torch._dynamo
    from geode.model import set_compiled_kernels

    torch.manual_seed(41)
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()

    scenes = [
        make_cloth_scene(grid_n=5, layers=1, stiffness_mu=1e3, stiffness_lam=3e3, with_sphere=False),
        make_3d_bending_bar_scene(nx=6, ny=2, nz=2),
        make_coupled_multiphysics_scene(cloth_n=4, rigid_mass=20.0),
    ]
    built = []
    for sc, st in scenes:
        g = sc.build_sheaf_graph(st)
        h = build_amg_hierarchy(g, num_levels=3)
        built.append((g, h))

    # Exercise stride-2 non-contiguous edge indices (as produced by pair-array slicing)
    g_stride, h_stride = built[0]
    for lvl in h_stride.levels:
        if lvl.edges.num_edges > 0:
            pairs = torch.stack([lvl.edges.src, lvl.edges.dst], dim=-1).contiguous()
            lvl.edges.src = pairs[:, 0]
            lvl.edges.dst = pairs[:, 1]
            assert lvl.edges.dst.stride(0) == 2

    solver = GeodeSolver(GeodeConfig.core())
    with torch.no_grad():
        for p in solver.parameters():
            p.add_(0.02 * torch.randn_like(p))

    inputs = [
        (
            torch.randn((h.levels[0].num_nodes, h.levels[0].dof_dim)),
            torch.randn((h.levels[0].num_nodes, h.levels[0].dof_dim, 2)),
        )
        for _, h in built
    ]

    # Eager reference (2D no_grad + 3D grad with backward)
    set_compiled_kernels(False)
    eager_2d = []
    eager_3d = []
    solver.zero_grad()
    eager_loss = torch.zeros(())
    for (g, h), (v2, v3) in zip(built, inputs):
        with torch.no_grad():
            op_ng, _, _ = solver.build_operator(g, h)
            eager_2d.append(op_ng.apply_whitened(v2))
        op, _, _ = solver.build_operator(g, h)
        z3 = op.apply_whitened(v3)
        eager_3d.append(z3.detach())
        eager_loss = eager_loss + z3.pow(2).mean()
    eager_loss.backward()
    g_eager = {k: p.grad.clone() for k, p in solver.named_parameters() if p.grad is not None}

    # Compiled execution with aot_eager on CPU
    try:
        assert set_compiled_kernels(True, backend="aot_eager", allow_cpu=True)
        comp_2d = []
        comp_3d = []
        solver.zero_grad()
        comp_loss = torch.zeros(())
        for (g, h), (v2, v3) in zip(built, inputs):
            with torch.no_grad():
                op_ng, _, _ = solver.build_operator(g, h)
                comp_2d.append(op_ng.apply_whitened(v2))
            op, _, _ = solver.build_operator(g, h)
            z3 = op.apply_whitened(v3)
            comp_3d.append(z3.detach())
            comp_loss = comp_loss + z3.pow(2).mean()
        comp_loss.backward()
        g_comp = {k: p.grad.clone() for k, p in solver.named_parameters() if p.grad is not None}
    finally:
        set_compiled_kernels(False)

    for z_e, z_c in zip(eager_2d, comp_2d):
        assert (z_e - z_c).abs().max().item() < 1e-5
    for z_e, z_c in zip(eager_3d, comp_3d):
        assert (z_e - z_c).abs().max().item() < 1e-5
    max_rel_g = max(
        (g_eager[k] - g_comp[k]).abs().max().item() / max(g_eager[k].abs().max().item(), 1.0)
        for k in g_eager
    )
    assert max_rel_g < 1e-4

    unimpl = dict(torch._dynamo.utils.counters.get("unimplemented", {}))
    assert not any("recompile_limit" in k or "recompile limit" in k.lower() for k in unimpl), (
        f"Unexpected Dynamo recompile_limit hit: {unimpl}"
    )


def test_geode_0003_radiative_vef_sss_and_acoustic_o3_spd_invariants():
    """GEODE 0004 Tracks 16, 18, 20 & 23 theorem checks:
    1. Grade-0 EDGE_RADIATIVE_ANISO (VEF cloud), curved Mesh SSS, and EDGE_ACOUSTIC_FLUX (multi-room
       acoustic diffusion) produce strictly symmetric positive-definite V-cycle preconditioners under
       wild random weights AND preserve exact improper O(3) invariance (det(R) = -1)!
    2. Grade-1 polar EDGE_RADIATIVE_ANISO (RHD P1/VEF flux primal block) preserves exact improper
       O(3) equivariance with full 3x3 directional anisotropy, and Track 20 RHD saddle-point MINRES
       converges cleanly.
    """
    from geode.physics import (
        make_mesh_sss_scene,
        make_multiroom_acoustic_diffusion_scene,
        make_radiative_vef_cloud_scene,
        make_rhd_p1_vef_saddle_scene,
    )
    from geode.spec import EDGE_ACOUSTIC_FLUX, EDGE_RADIATIVE_ANISO

    torch.manual_seed(303)
    solver = GeodeSolver(GeodeConfig.core()).double()
    with torch.no_grad():
        for p in solver.parameters():
            p.normal_(0.0, 0.8)

    R_imp = _random_orthogonal(307, proper=False, dtype=torch.float64)

    # 1. Grade-0 Radiative VEF, Curved Mesh SSS, and Multi-Room Acoustic Diffusion
    cases = [
        ("vef", make_radiative_vef_cloud_scene(nx=4, ny=4, nz=4, optical_contrast=1e5, eddington_chi=0.85, dtype=torch.float64), EDGE_RADIATIVE_ANISO),
        ("sss", make_mesh_sss_scene(nu=10, nv=6, mfp_base=0.14, mfp_contrast=10.0, dtype=torch.float64), EDGE_RADIATIVE_ANISO),
        ("acoustic", make_multiroom_acoustic_diffusion_scene(nx=4, ny=3, nz=3, wall_transmission=1e-3, dtype=torch.float64), EDGE_ACOUSTIC_FLUX),
    ]
    for label, (sc, st), expected_kind in cases:
        g = sc.build_sheaf_graph(st)
        assert (g.edges.edge_kind == expected_kind).all(), f"{label} expected edge_kind {expected_kind}"
        h = build_amg_hierarchy(g, num_levels=3, use_aniso_tensor_sheaf=True, use_galerkin_coarse=True)
        op, _, _ = solver.build_operator(g, h)

        # Strict symmetry & positive definiteness on active Grade-0 lane
        lane = sc.lane_mask(torch.float64)
        u = torch.randn((g.num_nodes, 3), dtype=torch.float64) * lane
        v = torch.randn((g.num_nodes, 3), dtype=torch.float64) * lane
        Mu = op.apply_physical(u)
        Mv = op.apply_physical(v)
        sym_err = abs(float((u * Mv).sum().item() - (v * Mu).sum().item())) / max(
            abs(float((u * Mv).sum().item())), 1e-12
        )
        assert sym_err < 1e-11, f"{label} operator not symmetric: {sym_err}"
        assert float((u * Mu).sum().item()) > 0.0, f"{label} operator not SPD"

        # Exact improper O(3) invariance (Grade-0 scalar field is invariant under rotating positions/edge_dirs)
        g_rot = SheafGraph(
            num_nodes=g.num_nodes,
            fiber_kind=g.fiber_kind,
            free_mask=g.free_mask,
            D_phys=g.D_phys,
            stiff_ratio=g.stiff_ratio,
            edges=SheafEdgeBatch(
                src=g.edges.src,
                dst=g.edges.dst,
                stiffness=g.edges.stiffness,
                rest_len=g.edges.rest_len,
                edge_dir=g.edges.edge_dir @ R_imp.T,
                strain=g.edges.strain,
                edge_kind=g.edges.edge_kind,
                iso_ratio=g.edges.iso_ratio,
                edge_aniso=g.edges.edge_aniso,
            ),
            D_mass=g.D_mass,
            D_ext=g.D_ext,
            node_pos=(g.node_pos @ R_imp.T) if g.node_pos is not None else None,
            nullspace_zero_mean=g.nullspace_zero_mean,
        )
        h_rot = build_amg_hierarchy(g_rot, num_levels=3, use_aniso_tensor_sheaf=True, use_galerkin_coarse=True)
        op_rot, _, _ = solver.build_operator(g_rot, h_rot)
        Mu_rot = op_rot.apply_physical(u)
        assert torch.allclose(Mu_rot, Mu, rtol=1e-7, atol=1e-9), f"{label} Grade-0 O(3) invariance failed"

    # 2. Track 20 RHD P1/VEF Saddle-Point: Grade-1 polar O(3) equivariance + MINRES convergence
    rhd = make_rhd_p1_vef_saddle_scene(nx=4, ny=4, nz=4, optical_contrast=1e4, albedo=0.99, dtype=torch.float64)
    assert (rhd.primal_graph.edges.edge_kind == EDGE_RADIATIVE_ANISO).all()
    assert (rhd.dual_graph.edges.edge_kind == EDGE_RADIATIVE_ANISO).all()

    gp = rhd.primal_graph
    hp = build_amg_hierarchy(gp, num_levels=3, use_aniso_tensor_sheaf=True, use_galerkin_coarse=True)
    opp, _, _ = solver.build_operator(gp, hp)
    fp = torch.randn((gp.num_nodes, 3), dtype=torch.float64) * rhd.lane_u()
    Mfp = opp.apply_physical(fp)

    gp_rot = SheafGraph(
        num_nodes=gp.num_nodes,
        fiber_kind=gp.fiber_kind,
        free_mask=gp.free_mask,
        D_phys=R_imp @ gp.D_phys @ R_imp.T,
        stiff_ratio=gp.stiff_ratio,
        edges=SheafEdgeBatch(
            src=gp.edges.src,
            dst=gp.edges.dst,
            stiffness=gp.edges.stiffness,
            rest_len=gp.edges.rest_len,
            edge_dir=gp.edges.edge_dir @ R_imp.T,
            strain=gp.edges.strain,
            edge_kind=gp.edges.edge_kind,
            iso_ratio=gp.edges.iso_ratio,
            edge_aniso=gp.edges.edge_aniso,
        ),
        D_mass=(R_imp @ gp.D_mass @ R_imp.T) if gp.D_mass is not None else None,
        D_ext=(R_imp @ gp.D_ext @ R_imp.T) if gp.D_ext is not None else None,
        node_pos=(gp.node_pos @ R_imp.T) if gp.node_pos is not None else None,
    )
    hp_rot = build_amg_hierarchy(gp_rot, num_levels=3, use_aniso_tensor_sheaf=True, use_galerkin_coarse=True)
    opp_rot, _, _ = solver.build_operator(gp_rot, hp_rot)
    Mfp_rot = opp_rot.apply_physical(fp @ R_imp.T)
    assert torch.allclose(Mfp_rot, Mfp @ R_imp.T, rtol=1e-7, atol=1e-9), "RHD Grade-1 O(3) equivariance failed"

    # Fresh clean solver MINRES check on RHD saddle-point
    clean_solver = GeodeSolver(GeodeConfig.nano()).double()
    res = benchmark_saddle_minres(clean_solver, rhd, max_iters=140, tol=1e-6)
    b_norm = math.sqrt(float((rhd.f_rhs * rhd.f_rhs).sum().item() + (rhd.g_rhs * rhd.g_rhs).sum().item()))
    assert res["geode_res"] <= 2e-6 * b_norm


def test_geode_0003_track19_metriplectic_clumping_and_non_exponential_transmittance():
    """Track 19 theorem checks:
    1. clumping_beta lies strictly in [0, GEODE_SGS_CLUMPING_MAX].
    2. Exact Beer-Lambert laminar limit: e_sgs == 0 => clumping_beta == 0 and T_gamma == exp(-tau).
    3. Exact Jensen's inequality: beta > 0 and tau > 0 => T_gamma(tau, beta) > exp(-tau).
    4. Exact improper O(3) invariance (det(R) = -1) of per-cell clumping_beta!
    """
    from geode.physics import make_metriplectic_clumping_fluid_graph
    from geode.spec import GEODE_SGS_CLUMPING_MAX

    torch.manual_seed(1919)
    u0, edges, e_sgs0, _, _, beta_ref = make_metriplectic_clumping_fluid_graph(
        nx=4, ny=4, nz=4, dtype=torch.float64
    )
    assert (beta_ref >= 0.0).all() and (beta_ref <= GEODE_SGS_CLUMPING_MAX + 1e-12).all()

    solver = GeodeSolver(GeodeConfig.core()).double()
    with torch.no_grad():
        for p in solver.parameters():
            p.normal_(0.0, 1.2)
        assert solver.sgs_flux_head is not None
        solver.sgs_flux_head[-1].bias.copy_(torch.tensor([0.3, 0.8, 0.6, 0.9], dtype=torch.float64))

    u_new, e_new, beta, stats = solver.apply_metriplectic_sgs_with_clumping(
        u0, edges, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=e_sgs0
    )
    assert stats["momentum_drift"] < 1e-12
    assert stats["e_tot_after"] <= stats["e_tot_before"] + 1e-12
    assert (e_new >= -1e-12).all()
    assert (beta >= 0.0).all() and (beta <= GEODE_SGS_CLUMPING_MAX + 1e-12).all()
    assert float(beta.max().item()) > 1e-4

    # Laminar limit: e_sgs == 0 => clumping_beta == 0 everywhere
    _, _, beta_lam, _ = solver.apply_metriplectic_sgs_with_clumping(
        u0, edges, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=torch.zeros_like(e_sgs0)
    )
    assert torch.allclose(beta_lam, torch.zeros_like(beta_lam), atol=1e-15)

    # Gamma transmittance exact Beer-Lambert limit & strict Jensen's inequality (clumping increases transmittance)
    tau = torch.tensor([0.0, 0.25, 1.0, 5.0, 20.0], dtype=torch.float64)
    t_beer = torch.exp(-tau)
    t_lam = GeodeSolver.non_exponential_gamma_transmittance(tau, torch.zeros_like(tau))
    assert torch.allclose(t_lam, t_beer, rtol=1e-12, atol=1e-12)
    t_clumped = GeodeSolver.non_exponential_gamma_transmittance(tau, torch.full_like(tau, 0.75))
    assert (t_clumped[1:] > t_beer[1:]).all() and (t_clumped <= 1.0 + 1e-12).all() and (t_clumped > 0.0).all()

    # Exact improper O(3) invariance for clumping_beta
    R_imp = _random_orthogonal(193, proper=False, dtype=torch.float64)
    rot_edges = SheafEdgeBatch(
        src=edges.src,
        dst=edges.dst,
        stiffness=edges.stiffness,
        rest_len=edges.rest_len,
        edge_dir=edges.edge_dir @ R_imp.T,
        strain=edges.strain,
        edge_kind=edges.edge_kind,
        iso_ratio=edges.iso_ratio,
    )
    u_rot, e_rot, beta_rot, _ = solver.apply_metriplectic_sgs_with_clumping(
        u0 @ R_imp.T, rot_edges, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=e_sgs0
    )
    assert torch.allclose(u_rot, u_new @ R_imp.T, rtol=1e-8, atol=1e-9)
    assert torch.allclose(e_rot, e_new, rtol=1e-8, atol=1e-9)
    assert torch.allclose(beta_rot, beta, rtol=1e-8, atol=1e-9)


def test_geode_0003_rc_duality_ggl2_clumped_surface_radiosity_and_laplace_acoustics():
    """RC-GEODE duality theorem checks:
    1. 2-pt GGL clumped transmittance is semigroup-invariant under subdivision, matches Gamma moments 0..3,
       obeys Jensen's inequality, and reduces to Larsen-Vasques `(1 + 4 beta) / (1 + beta)` thin-cell diffusivity.
    2. Surface Radiosity Infinite-Bounce DSA graph (`make_surface_radiosity_dsa_scene`) is strictly SPD,
       O(3)-invariant, has zero thin-wall crossing edges (`x < 0` <-> `x > 0`), and converges rapidly with GEODE PCG.
    3. Coupled-room Multi-Pole Real Laplace Acoustics (`laplace_pole_s > 0`) is strictly SPD, O(3)-invariant,
       and yields strictly decreasing positive Laplace transforms `w_hat(0) > w_hat(s1) > w_hat(s2) > 0`.
    """
    from geode.baselines import benchmark_linear_pcg
    from geode.physics import (
        make_multiroom_acoustic_diffusion_scene,
        make_radiative_vef_cloud_scene,
        make_surface_radiosity_dsa_scene,
    )

    # 1. Track 19 2-pt GGL moments, Beer-Lambert limit, Jensen's inequality, and Larsen-Vasques thin-cell limit
    beta_v = torch.tensor([0.0, 0.4, 1.2, 2.0], dtype=torch.float64)
    tau_v = torch.tensor([2.5, 2.5, 2.5, 2.5], dtype=torch.float64)
    t_ggl = GeodeSolver.ggl2_clumped_transmittance(tau_v, beta_v)
    t_beer = torch.exp(-tau_v)
    assert torch.allclose(t_ggl[0], t_beer[0], rtol=1e-12, atol=1e-12)
    assert (t_ggl[1:] > t_beer[1:]).all() and (t_ggl <= 1.0 + 1e-12).all()

    # Exact Larsen-Vasques thin-cell clumped diffusivity limit chi_clump(beta) = (1 + 4*beta)/(1 + beta)
    phi_thin = GeodeSolver.phi_cell_factor_3d_clumped(torch.full_like(beta_v, 1e-6), beta_v)
    expected_lv = (1.0 + 4.0 * beta_v) / (1.0 + beta_v)
    assert torch.allclose(phi_thin, expected_lv, rtol=1e-5, atol=1e-5)

    # Thick-cell clumped Phi_3D strictly decreases with tau_h (optically thin channel lam_- decays for tau_h >> 1)
    phi_thick = GeodeSolver.phi_cell_factor_3d_clumped(
        torch.tensor([0.0, 10.0, 40.0], dtype=torch.float64),
        torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64),
    )
    assert float(phi_thick[0].item()) > float(phi_thick[1].item()) > float(phi_thick[2].item())
    assert float(phi_thick[2].item()) < float(phi_thick[0].item()) * 0.25

    solver = GeodeSolver(GeodeConfig.nano()).double()
    R_imp = _random_orthogonal(409, proper=False, dtype=torch.float64)

    # 2. Clumped VEF cloud + Surface Radiosity Infinite-Bounce DSA + Real-Laplace Acoustic Pole
    sc_clump, st_clump = make_radiative_vef_cloud_scene(
        nx=4, ny=4, nz=4, optical_contrast=1e5, eddington_chi=0.80, clumping_beta=1.4, seed=19, dtype=torch.float64
    )
    sc_rad, st_rad = make_surface_radiosity_dsa_scene(
        grid_n=4, albedo_lit=0.86, albedo_dark=0.72, seed=23, dtype=torch.float64
    )
    # Verify zero thin-wall crossing edges in Surface Radiosity DSA (`x < 0` vs `x > 0`)
    assert sc_rad.scalar_pos is not None and sc_rad.scalar_edges is not None
    x_pos = sc_rad.scalar_pos[:, 0]
    eu, ev = sc_rad.scalar_edges[:, 0], sc_rad.scalar_edges[:, 1]
    assert bool(((x_pos[eu] * x_pos[ev]) > 0.0).all().item()), "Surface radiosity graph leaked across thin wall x=0!"

    sc_lap0, st_lap0 = make_multiroom_acoustic_diffusion_scene(
        nx=6, ny=3, nz=3, wall_transmission=1e-3, wall_absorption=0.32, room_b_wall_absorption=0.03,
        laplace_pole_s=0.0, seed=31, dtype=torch.float64
    )
    sc_lap1, st_lap1 = make_multiroom_acoustic_diffusion_scene(
        nx=6, ny=3, nz=3, wall_transmission=1e-3, wall_absorption=0.32, room_b_wall_absorption=0.03,
        laplace_pole_s=10.0, seed=31, dtype=torch.float64
    )
    sc_lap2, st_lap2 = make_multiroom_acoustic_diffusion_scene(
        nx=6, ny=3, nz=3, wall_transmission=1e-3, wall_absorption=0.32, room_b_wall_absorption=0.03,
        laplace_pole_s=40.0, seed=31, dtype=torch.float64
    )

    for label, sc, st in (
        ("clumped_vef", sc_clump, st_clump),
        ("surface_radiosity_dsa", sc_rad, st_rad),
        ("acoustic_laplace_10", sc_lap1, st_lap1),
    ):
        g = sc.build_sheaf_graph(st)
        h = build_amg_hierarchy(g, num_levels=3, use_aniso_tensor_sheaf=True, use_galerkin_coarse=True)
        op, _, _ = solver.build_operator(g, h)
        lane = sc.lane_mask(torch.float64)
        u = torch.randn((g.num_nodes, 3), dtype=torch.float64) * lane
        v = torch.randn((g.num_nodes, 3), dtype=torch.float64) * lane
        Mu, Mv = op.apply_physical(u), op.apply_physical(v)
        sym_err = abs(float((u * Mv).sum().item() - (v * Mu).sum().item())) / max(abs(float((u * Mv).sum().item())), 1e-12)
        assert sym_err < 1e-11 and float((u * Mu).sum().item()) > 0.0, f"{label} SPD check failed"

        # Exact improper O(3) invariance
        g_rot = SheafGraph(
            num_nodes=g.num_nodes,
            fiber_kind=g.fiber_kind,
            free_mask=g.free_mask,
            D_phys=g.D_phys,
            stiff_ratio=g.stiff_ratio,
            edges=SheafEdgeBatch(
                src=g.edges.src,
                dst=g.edges.dst,
                stiffness=g.edges.stiffness,
                rest_len=g.edges.rest_len,
                edge_dir=g.edges.edge_dir @ R_imp.T,
                strain=g.edges.strain,
                edge_kind=g.edges.edge_kind,
                iso_ratio=g.edges.iso_ratio,
                edge_aniso=g.edges.edge_aniso,
            ),
            D_mass=g.D_mass,
            D_ext=g.D_ext,
            node_pos=(g.node_pos @ R_imp.T) if g.node_pos is not None else None,
            nullspace_zero_mean=g.nullspace_zero_mean,
        )
        h_rot = build_amg_hierarchy(g_rot, num_levels=3, use_aniso_tensor_sheaf=True, use_galerkin_coarse=True)
        op_rot, _, _ = solver.build_operator(g_rot, h_rot)
        assert torch.allclose(op_rot.apply_physical(u), Mu, rtol=1e-7, atol=1e-9), f"{label} O(3) invariance failed"

        pcg_rep = benchmark_linear_pcg(solver, sc, st, max_iters=120, tol=1e-7)
        assert pcg_rep["geode_iters"] <= 60, f"{label} PCG did not converge quickly: {pcg_rep}"

    # 3. Verify strict Laplace pole monotonicity w_hat(0) > w_hat(10) > w_hat(40) > 0
    energies = []
    for sc_l, st_l in ((sc_lap0, st_lap0), (sc_lap1, st_lap1), (sc_lap2, st_lap2)):
        N_l = sc_l.num_nodes
        assert sc_l.scalar_edges is not None and sc_l.scalar_edge_cond is not None
        assert sc_l.scalar_diag_mass is not None and sc_l.scalar_rhs is not None
        A = torch.diag(sc_l.scalar_diag_mass.double())
        for k in range(sc_l.scalar_edges.shape[0]):
            a, b = int(sc_l.scalar_edges[k, 0].item()), int(sc_l.scalar_edges[k, 1].item())
            w = float(sc_l.scalar_edge_cond[k].item())
            A[a, a] += w
            A[b, b] += w
            A[a, b] -= w
            A[b, a] -= w
        sol = torch.linalg.solve(A, sc_l.scalar_rhs.double())
        assert bool((sol > 0.0).all().item())
        energies.append(float(sol.sum().item()))
    assert energies[0] > energies[1] > energies[2] > 0.0, f"Laplace poles not strictly decreasing: {energies}"


def test_geode_0003_cayley_dirac_redheffer_schur_isomorphism_and_hybrid_port():
    """Verify exact Redheffer ★ ≅ Schur/Anderson-Duffin isomorphism via Cayley transform Y=(I-S)(I+S)^{-1},
    exact zero thin-wall light leak, improper O(3) invariance, SPD, and GEODE 0004 PCG convergence."""
    from geode.physics import make_cayley_dirac_hybrid_port_scene
    from geode.sheaf import SheafEdgeBatch, SheafGraph, build_amg_hierarchy

    # 1. Exact Redheffer ★ ≅ Schur complement isomorphism & Cayley round-trip
    pairs = [
        ((0.5, 1.0), (2.0, 1.0)),
        ((0.8, 0.9), (1.7, 0.6)),
        ((3.0, 0.0), (0.4, 0.95)),
        ((18.0, 0.99), (0.05, 0.98)),
    ]
    for (ta, wa), (tb, wb) in pairs:
        ra, t_a = GeodeSolver.redheffer_slab_2port(
            torch.tensor(ta, dtype=torch.float64), torch.tensor(wa, dtype=torch.float64)
        )
        rb, t_b = GeodeSolver.redheffer_slab_2port(
            torch.tensor(tb, dtype=torch.float64), torch.tensor(wb, dtype=torch.float64)
        )
        rl, rr, tr = GeodeSolver.redheffer_star_merge_2port(ra, ra, t_a, rb, rb, t_b)
        yl_s, yr_s, ge_s = GeodeSolver.redheffer_to_cayley_admittance(rl, rr, tr)

        yla, yra, gea = GeodeSolver.redheffer_to_cayley_admittance(ra, ra, t_a)
        ylb, yrb, geb = GeodeSolver.redheffer_to_cayley_admittance(rb, rb, t_b)
        mid = yra + gea + ylb + geb
        ge_c = (gea * geb) / mid
        yl_c = (yla + gea - (gea * gea) / mid) - ge_c
        yr_c = (yrb + geb - (geb * geb) / mid) - ge_c
        assert abs(float((yl_s - yl_c).item())) < 1e-13
        assert abs(float((yr_s - yr_c).item())) < 1e-13
        assert abs(float((ge_s - ge_c).item())) < 1e-13

        rl_rt, rr_rt, tr_rt = GeodeSolver.cayley_admittance_to_redheffer(yl_s, yr_s, ge_s)
        assert abs(float((rl_rt - rl).item())) < 1e-13
        assert abs(float((rr_rt - rr).item())) < 1e-13
        assert abs(float((tr_rt - tr).item())) < 1e-13

    # Thick absorbing Chandrasekhar half-space limit: y -> sqrt(1 - w)
    rt, tt = GeodeSolver.redheffer_slab_2port(
        torch.tensor(100.0, dtype=torch.float64), torch.tensor(0.91, dtype=torch.float64)
    )
    yt_l, _, gt = GeodeSolver.redheffer_to_cayley_admittance(rt, rt, tt)
    assert abs(float(yt_l.item()) - 0.3) < 1e-12
    assert float(gt.item()) < 1e-12

    # 2. Opaque wall (portal_trans=0.0) produces exact ZERO crossing edges across wall_x
    sc_opaque, _ = make_cayley_dirac_hybrid_port_scene(
        nx=6, ny=4, nz=4, portal_trans=0.0, portal_refl=0.25, seed=41, dtype=torch.float64
    )
    assert sc_opaque.scalar_edges is not None
    eu_o, ev_o = sc_opaque.scalar_edges[:, 0], sc_opaque.scalar_edges[:, 1]
    ix_u = eu_o % 6
    ix_v = ev_o % 6
    cross_o = ((ix_u == 2) & (ix_v == 3)) | ((ix_u == 3) & (ix_v == 2))
    assert not bool(cross_o.any().item()), "Opaque Cayley-Dirac wall leaked edges!"

    # 3. Hybrid void + clumped cloud + portal scene: SPD, O(3) invariance, and GEODE PCG convergence
    torch.manual_seed(42)
    sc, st = make_cayley_dirac_hybrid_port_scene(
        nx=6, ny=4, nz=4, portal_trans=0.88, clumping_beta=1.0, seed=42, dtype=torch.float64
    )
    solver = GeodeSolver(GeodeConfig.core()).double()
    g = sc.build_sheaf_graph(st)
    h = build_amg_hierarchy(g, num_levels=3, use_aniso_tensor_sheaf=True, use_galerkin_coarse=True)
    op, _, _ = solver.build_operator(g, h)
    lane = sc.lane_mask(torch.float64)
    u = torch.randn((g.num_nodes, 3), dtype=torch.float64) * lane
    v = torch.randn((g.num_nodes, 3), dtype=torch.float64) * lane
    Mu, Mv = op.apply_physical(u), op.apply_physical(v)
    sym_err = abs(float((u * Mv).sum().item() - (v * Mu).sum().item())) / max(abs(float((u * Mv).sum().item())), 1e-12)
    assert sym_err < 1e-11 and float((u * Mu).sum().item()) > 0.0

    R_imp = _random_orthogonal(42, proper=False, dtype=torch.float64)
    g_rot = SheafGraph(
        num_nodes=g.num_nodes,
        fiber_kind=g.fiber_kind,
        free_mask=g.free_mask,
        D_phys=g.D_phys,
        stiff_ratio=g.stiff_ratio,
        edges=SheafEdgeBatch(
            src=g.edges.src,
            dst=g.edges.dst,
            stiffness=g.edges.stiffness,
            rest_len=g.edges.rest_len,
            edge_dir=g.edges.edge_dir @ R_imp.T,
            strain=g.edges.strain,
            edge_kind=g.edges.edge_kind,
            iso_ratio=g.edges.iso_ratio,
            edge_aniso=g.edges.edge_aniso,
        ),
        D_mass=g.D_mass,
        D_ext=g.D_ext,
        node_pos=(g.node_pos @ R_imp.T) if g.node_pos is not None else None,
        nullspace_zero_mean=g.nullspace_zero_mean,
    )
    h_rot = build_amg_hierarchy(g_rot, num_levels=3, use_aniso_tensor_sheaf=True, use_galerkin_coarse=True)
    op_rot, _, _ = solver.build_operator(g_rot, h_rot)
    assert torch.allclose(op_rot.apply_physical(u), Mu, rtol=1e-7, atol=1e-9)

    pcg_rep = benchmark_linear_pcg(solver, sc, st, max_iters=120, tol=1e-7)
    assert pcg_rep["geode_iters"] <= 60, f"Cayley-Dirac hybrid port PCG did not converge quickly: {pcg_rep}"


def test_supergraph_split_3dof_rigid_whitening_and_scene_cache_invalidation():
    """Verify merge_amg_hierarchies preserves split-3DOF rigid_pairs/D_rigid6 whitening when
    use_native_6dof_gauge=False, and UnifiedScene._get_node_index_cache invalidates on in-place
    free_mask edits."""
    from geode.sheaf import merge_amg_hierarchies

    torch.manual_seed(501)
    sc_r, st_r = make_rigid_stack_and_fracture_scene(num_blocks=4, glued=True, dtype=torch.float64)
    sc_c, st_c = make_cloth_scene(grid_n=4, with_sphere=False, dtype=torch.float64)
    g_r = sc_r.build_sheaf_graph(st_r)
    g_c = sc_c.build_sheaf_graph(st_c)
    h_r = build_amg_hierarchy(g_r, num_levels=2, adaptive_levels=False, use_native_6dof_gauge=False)
    h_c = build_amg_hierarchy(g_c, num_levels=2, adaptive_levels=False, use_native_6dof_gauge=False)
    sg, _ = merge_amg_hierarchies([g_r, g_c], [h_r, h_c])

    assert sg.rigid_pairs is not None and sg.D_rigid6 is not None
    assert sg.rigid_pairs.shape == g_r.rigid_pairs.shape
    _, dr_inv, _, rr6_inv = g_r.whiten_blocks()
    _, dc_inv, _, rc6_inv = g_c.whiten_blocks()
    _, ds_inv, _, rs6_inv = sg.whiten_blocks()
    assert rs6_inv is not None

    xr = torch.randn_like(st_r.x)
    xc = torch.randn_like(st_c.x)
    wr_ser = torch.cat([g_r.whiten_grad(xr, dr_inv, rr6_inv), g_c.whiten_grad(xc, dc_inv, rc6_inv)], dim=0)
    wr_sup = sg.whiten_grad(torch.cat([xr, xc], dim=0), ds_inv, rs6_inv)
    assert torch.allclose(wr_sup, wr_ser, rtol=1e-10, atol=1e-11)

    ur_ser = torch.cat(
        [g_r.unwhiten_disp(wr_ser[: g_r.num_nodes], dr_inv, rr6_inv), g_c.unwhiten_disp(wr_ser[g_r.num_nodes :], dc_inv, rc6_inv)],
        dim=0,
    )
    ur_sup = sg.unwhiten_disp(wr_sup, ds_inv, rs6_inv)
    assert torch.allclose(ur_sup, ur_ser, rtol=1e-10, atol=1e-11)

    # In-place mutation of free_mask after lane_mask/energy must invalidate _node_idx_cache
    sc_bar, _ = make_3d_bending_bar_scene(nx=4, ny=2, nz=2, dtype=torch.float64)
    lm_before = sc_bar.lane_mask(torch.float64)
    assert not bool((lm_before > 0.5).all().item())
    sc_bar.free_mask[:] = True
    lm_after = sc_bar.lane_mask(torch.float64)
    assert bool((lm_after > 0.5).all().item()), "Stale _node_idx_cache after in-place free_mask mutation"


def test_all_presets_kmdl_export_and_kaggle_notebook_contract(tmp_path: Path):
    """Verify Nano/SPD-Core/Core/Pro .kmdl FP16 capsules and Kaggle suite notebook syntax & Pro hyper contract."""
    import ast
    import json
    from geode.spec import GEODE_MODEL_VERSION

    for model_id, cfg in (
        ("kerf.geode.nano", GeodeConfig.nano()),
        ("kerf.geode.spd_core", GeodeConfig.spd_core()),
        ("kerf.geode.core", GeodeConfig.core()),
        ("kerf.geode.pro", GeodeConfig.pro()),
    ):
        solver = GeodeSolver(cfg)
        out_p = tmp_path / f"{model_id.replace('.', '_')}.kmdl"
        meta = export_geode_to_kmdl(solver, out_p, model_id=model_id, version=GEODE_MODEL_VERSION, dtype="f16")
        manifest, tensors, sha = verify_and_read_kmdl(out_p)
        assert sha == meta["sha256"]
        assert manifest["architecture"] == "geode"
        assert manifest["slot"] == "variational_step"
        assert manifest["version"] == GEODE_MODEL_VERSION
        assert manifest["metadata"]["generation"] == GEODE_MODEL_VERSION
        assert manifest["max_storage_buffers"] <= 8
        assert meta["slab_bytes"] <= 64 * 1024
        assert tensors["geode_hyper"].shape == (32,)
        expected_h4 = [
            float(cfg.hidden_node),
            float(cfg.hidden_edge),
            float(cfg.mem_dim if cfg.use_scalar_memory else 0),
            float(cfg.num_levels),
        ]
        assert tensors["geode_hyper"][:4].tolist() == expected_h4

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "geode_kaggle_suite.ipynb"
    if nb_path.exists():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        assert len(code_cells) >= 6
        for cell in code_cells:
            src = "".join(cell.get("source", []))
            ast.parse(src)
        export_src = "".join(code_cells[-1].get("source", []))
        assert "[96.0, 32.0, 16.0, 3.0]" not in export_src, "Stale GeodeConfig.pro() num_levels=3.0 in Cell 6"


def test_safe_optimizer_step_and_kmdl_corruption_guards(tmp_path: Path):
    """Verify non-finite gradients never poison weights and corrupted .kmdl capsules fail fast."""
    from geode.train import _safe_optimizer_step

    w = torch.nn.Parameter(torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32))
    opt = torch.optim.AdamW([w], lr=1e-1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    w_before = w.detach().clone()

    # Non-finite gradient (NaN or Inf) must skip optimizer.step() and leave weights untouched
    w.grad = torch.tensor([1.0, float("nan"), 0.5], dtype=torch.float32)
    assert _safe_optimizer_step([w], opt, sched, grad_clip=1.0) is False
    assert torch.equal(w.detach(), w_before)
    assert w.grad is None

    w.grad = torch.tensor([float("inf"), 0.0, 0.0], dtype=torch.float32)
    assert _safe_optimizer_step([w], opt, sched, grad_clip=1.0) is False
    assert torch.equal(w.detach(), w_before)

    # Healthy finite gradient steps normally
    w.grad = torch.tensor([0.5, -0.5, 0.25], dtype=torch.float32)
    assert _safe_optimizer_step([w], opt, sched, grad_clip=1.0) is True
    assert not torch.equal(w.detach(), w_before)
    assert bool(torch.isfinite(w).all().item())

    # Corrupted SHA-256 and truncated .kmdl files must raise ValueError
    solver = GeodeSolver(GeodeConfig.nano())
    good_p = tmp_path / "good.kmdl"
    export_geode_to_kmdl(solver, good_p, dtype="f16")
    raw = bytearray(good_p.read_bytes())

    bad_sha_p = tmp_path / "bad_sha.kmdl"
    raw_sha = bytearray(raw)
    raw_sha[-1] ^= 0xFF
    bad_sha_p.write_bytes(bytes(raw_sha))
    with pytest.raises(ValueError, match="SHA-256"):
        verify_and_read_kmdl(bad_sha_p)

    trunc_p = tmp_path / "trunc.kmdl"
    trunc_p.write_bytes(bytes(raw[:56]))
    with pytest.raises(ValueError, match="Truncated"):
        verify_and_read_kmdl(trunc_p)


def test_kaggle_t4_fast_jacobi_sync_free_rollout_and_signature_batching():
    """Verify zero-degradation parity for Kaggle T4 optimizations:
    1. Sync-free branchless SGS (`compute_stats=False`) matches `compute_stats=True` bit-identically.
    2. Sync-free `planar_dat_filter(..., compute_count=False)` matches `compute_count=True` across
       planes, spheres, rigid-rigid stacks, and fluid-rigid scenes.
    3. Signature-stratified pool sampling fuses multi-domain batches into fewer Super-Graph buckets
       and caches `hierarchy_batch_signature` on `AmgHierarchy`.
    4. `notebooks/geode_kaggle_suite.ipynb` defaults `USE_COMPILE` off on Kaggle T4 x2 (opt-in via
       `GEODE_COMPILE=1`) so dual-GPU Inductor compilation never stalls GPUs at 0%.
    """
    import json
    import random
    from pathlib import Path

    from geode.physics import (
        make_coupled_multiphysics_scene,
        make_metriplectic_clumping_fluid_graph,
        make_rigid_stack_and_fracture_scene,
    )
    from geode.sheaf import hierarchy_batch_signature
    from geode.train import _sample_procedural_scene, _sample_signature_batch

    torch.manual_seed(23)
    solver = GeodeSolver(GeodeConfig.nano())

    # 1. SGS branchless compute_stats=False vs compute_stats=True parity (active & zero e_sgs)
    u0, edges, e_sgs0, _, _, _ = make_metriplectic_clumping_fluid_graph(nx=4, ny=4, nz=4, seed=9)
    for e_in in (e_sgs0, torch.zeros_like(e_sgs0), None):
        u_a, e_a, b_a, stats_a = solver.apply_metriplectic_sgs_with_clumping(
            u0, edges, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=e_in, compute_stats=True
        )
        u_b, e_b, b_b, stats_b = solver.apply_metriplectic_sgs_with_clumping(
            u0, edges, dt=1.0 / 60.0, voxel_size=0.20, e_sgs=e_in, compute_stats=False
        )
        assert stats_a and stats_b == {}
        assert torch.allclose(u_a, u_b, atol=1e-6, rtol=1e-6)
        assert torch.allclose(e_a, e_b, atol=1e-6, rtol=1e-6)
        assert torch.allclose(b_a, b_b, atol=1e-6, rtol=1e-6)

    # 2. planar_dat_filter(compute_count=False) vs compute_count=True parity
    for sc, st in (
        make_rigid_stack_and_fracture_scene(num_blocks=4),
        make_coupled_multiphysics_scene(cloth_n=4, rigid_mass=20.0),
    ):
        dq = torch.randn_like(st.x) * 0.25
        dq1, _ = sc.planar_dat_filter(st, dq, compute_count=True)
        dq0, cnt0 = sc.planar_dat_filter(st, dq, compute_count=False)
        assert cnt0 == 0
        assert torch.allclose(dq1, dq0, atol=1e-6, rtol=1e-6)

    # 3. Signature-stratified batch sampling & cached hierarchy_batch_signature
    rng = random.Random(7)
    scfg = solver.cfg
    hier_kwargs = dict(
        use_6dof_coarse=scfg.use_6dof_coarse,
        use_true_sheaf=scfg.use_true_sheaf,
        use_native_6dof_gauge=scfg.use_native_6dof_gauge,
        adaptive_levels=scfg.adaptive_levels,
        max_levels=scfg.max_levels,
        min_coarse_nodes=scfg.min_coarse_nodes,
        use_aniso_tensor_sheaf=scfg.use_aniso_tensor_sheaf,
        use_galerkin_coarse=scfg.use_galerkin_coarse,
    )
    pool = [_sample_procedural_scene(0, rng, torch.device("cpu"), scfg.num_levels, **hier_kwargs) for _ in range(24)]
    strat_buckets = []
    rand_buckets = []
    for _ in range(24):
        idx_s = _sample_signature_batch(pool, 4, rng)
        idx_r = rng.sample(range(len(pool)), 4)
        assert len(idx_s) == 4 and len(set(idx_s)) == 4
        strat_buckets.append(len({hierarchy_batch_signature(pool[i].hierarchy) for i in idx_s}))
        rand_buckets.append(len({hierarchy_batch_signature(pool[i].hierarchy) for i in idx_r}))
    assert sum(strat_buckets) < sum(rand_buckets)
    for entry in pool:
        assert entry.hierarchy._cached_batch_signature is not None

    # 4. Kaggle notebook defaults USE_COMPILE off unless GEODE_COMPILE=1
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "geode_kaggle_suite.ipynb"
    if nb_path.exists():
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        cell3_src = "".join(code_cells[2].get("source", []))
        assert "USE_COMPILE = DEVICE == 'cuda'" not in cell3_src
        assert "GEODE_COMPILE" in cell3_src


def test_fused_bilinear_operator_ebe_hessian_and_diagonal_eigh_parity():
    """Verify exact numerical, autograd, SPD, and O(3) parity for GEODE 0004 GPU speed optimizations:
    1. Fused bilinear `_LevelOpStatic` V-cycle (`_apply_S0`, `_apply_W`, `_apply_A_hat`, `_apply_prol_smoother`)
       matches unfused `_surrogate_sheaf_kernel` & `_apply_W_kernel` in both forward outputs and backward
       parameter gradients across 3-DOF cloth, native 6-DOF rigid gauge, and pure Grade-0 scalar scenes.
    2. Analytical pure-scalar fast path and `MergedSceneBatch` vectorized contacts + 1-shot EBE exact
       block-diagonal Hessian (`assemble_ebe_grad_and_block_hessian` + `bmm` HVP) match single-scene
       autograd across perturbed nonlinear, left-trivialized SO(3), VT-contact, FSI, and scalar scenes.
    3. `diagonal_only=True` eigensolver, `sym_psd_sqrt`, and `anderson_duffin_parallel_sum` match dense FP64.
    4. Batched Super-Graph `refresh_amg_metrics` matches individual per-scene `refresh_amg_metrics` + merge.
    """
    from geode.math_utils import _safe_sym_eigh, anderson_duffin_parallel_sum, sym_psd_sqrt
    from geode.physics import (
        make_cloth_scene,
        make_cosserat_rod_scene,
        make_coupled_multiphysics_scene,
        make_kirchhoff_bending_shell_scene,
        make_radiative_vef_cloud_scene,
        make_rigid_stack_and_fracture_scene,
        make_surface_radiosity_dsa_scene,
        make_tet_softbody_scene,
        make_vibro_acoustic_scene,
        merge_scenes_batch,
    )
    from geode.sheaf import merge_amg_hierarchies, merge_sheaf_graphs, refresh_amg_metrics

    torch.manual_seed(301)

    # 1. Fused bilinear operator forward + backward gradient parity vs unfused kernels
    sc_cloth, st_cloth = make_cloth_scene(grid_n=5, with_sphere=True, dtype=torch.float64)
    sc_rigid, st_rigid = make_rigid_stack_and_fracture_scene(num_blocks=8, glued=True, dtype=torch.float64)
    sc_vef, st_vef = make_radiative_vef_cloud_scene(nx=4, ny=4, nz=4, optical_contrast=1e4, dtype=torch.float64)

    for label, sc, st, use_gauge in (
        ("cloth_3dof", sc_cloth, st_cloth, False),
        ("rigid_6dof", sc_rigid, st_rigid, True),
        ("vef_scalar", sc_vef, st_vef, False),
    ):
        g = sc.build_sheaf_graph(st)
        h = build_amg_hierarchy(
            g, num_levels=3, adaptive_levels=True, min_coarse_nodes=3, use_native_6dof_gauge=use_gauge,
            use_aniso_tensor_sheaf=True, use_galerkin_coarse=True,
        )
        solver = GeodeSolver(GeodeConfig.core()).double()
        op, _, _ = solver.build_operator(g, h)
        lvl0 = h.levels[0]
        c0 = op.caches[0]
        assert c0.A_diag is not None and c0.S0_mat is not None and c0.W_mat is not None
        v2 = torch.randn((lvl0.num_nodes, lvl0.dof_dim, 2), dtype=torch.float64)

        # Forward + backward autograd parity: fused bilinear cache vs exact unfused fallback path!
        w_fused = op._apply_W(c0, v2)
        s0_fused = op._apply_S0(c0, v2)
        a_fused = op._apply_A_hat(c0, v2)
        p_fused = op._apply_prol_smoother(c0, v2)
        z_fused = op.apply_whitened(v2)
        params = [p for p in solver.parameters() if p.requires_grad]
        grads_fused = torch.autograd.grad((z_fused * z_fused).sum(), params, allow_unused=True)

        # Rebuild op and disable fused matrices to exercise exact unfused fallback path
        op_ref, _, _ = solver.build_operator(g, h)
        for ck in op_ref.caches:
            ck.S0_mat = None
            ck.W_mat = None
            ck.A_diag = None
            ck.A_off_2e = None
            ck.P_diag = None
            ck.P_off_2e = None
        c0_ref = op_ref.caches[0]
        assert torch.allclose(w_fused, op_ref._apply_W(c0_ref, v2), rtol=1e-11, atol=1e-12), f"{label} _apply_W mismatch"
        assert torch.allclose(s0_fused, op_ref._apply_S0(c0_ref, v2), rtol=1e-11, atol=1e-12), f"{label} _apply_S0 mismatch"
        assert torch.allclose(a_fused, op_ref._apply_A_hat(c0_ref, v2), rtol=1e-11, atol=1e-12), f"{label} _apply_A_hat mismatch"
        assert torch.allclose(p_fused, op_ref._apply_prol_smoother(c0_ref, v2), rtol=1e-11, atol=1e-12), f"{label} _apply_prol mismatch"
        z_ref = op_ref.apply_whitened(v2)
        assert torch.allclose(z_fused, z_ref, rtol=1e-11, atol=1e-12), f"{label} full V-cycle forward mismatch"
        grads_ref = torch.autograd.grad((z_ref * z_ref).sum(), params, allow_unused=True)
        for gf, gr in zip(grads_fused, grads_ref):
            assert (gf is None) == (gr is None)
            if gf is not None and gr is not None:
                assert torch.allclose(gf, gr, rtol=1e-9, atol=1e-10), f"{label} V-cycle grad mismatch"

        # Verify SPD symmetry of fused V-cycle
        u1 = torch.randn((lvl0.num_nodes, lvl0.dof_dim), dtype=torch.float64)
        v1 = torch.randn((lvl0.num_nodes, lvl0.dof_dim), dtype=torch.float64)
        Mu1 = op.apply_whitened(u1)
        Mv1 = op.apply_whitened(v1)
        sym_err = abs(float((u1 * Mv1).sum().item() - (v1 * Mu1).sum().item())) / max(abs(float((u1 * Mv1).sum().item())), 1e-12)
        assert sym_err < 1e-11, f"{label} fused V-cycle symmetry broken: {sym_err}"

    # 2. Pure scalar fast path + MergedSceneBatch (vectorized contacts + EBE bmm HVP) parity
    sc_s1, st_s1 = make_radiative_vef_cloud_scene(nx=4, ny=4, nz=4, optical_contrast=1e3, seed=11)
    sc_s2, st_s2 = make_surface_radiosity_dsa_scene(grid_n=4, seed=12)
    sc_s2.dt = 0.025  # heterogeneous dt check
    assert sc_s1.is_pure_scalar_quadratic() and sc_s2.is_pure_scalar_quadratic()
    mb_sc = merge_scenes_batch([sc_s1, sc_s2], [st_s1, st_s2])
    assert mb_sc.all_pure_scalar
    E_sc_b, g_sc_b = mb_sc.energy_and_grad_per_graph(mb_sc.merged_state)
    v_sc = torch.randn((mb_sc.merged_state.x.shape[0], 3, 2))
    g_sc_h, hvp_sc_fn = mb_sc.build_batched_hvp_and_grad(mb_sc.merged_state)
    hv_sc = hvp_sc_fn(v_sc)
    for b, (sc_i, st_i) in enumerate(((sc_s1, st_s1), (sc_s2, st_s2))):
        s, e = mb_sc.ext_offsets[b], mb_sc.ext_offsets[b + 1]
        # Compare against direct autograd energy
        dq_r = torch.zeros_like(st_i.x, requires_grad=True)
        E_r = sc_i.energy(st_i, dq_tangent=dq_r)
        (g_r,) = torch.autograd.grad(E_r, dq_r, create_graph=True)
        g_r = g_r * sc_i.lane_mask(g_r.dtype)
        assert abs(float(E_sc_b[b].item() - E_r.item())) <= 1e-4 * max(abs(float(E_r.item())), 1.0)
        assert torch.allclose(g_sc_b[s:e], g_r.detach(), rtol=1e-5, atol=1e-5)
        assert torch.allclose(g_sc_h[s:e], g_r.detach(), rtol=1e-5, atol=1e-5)
        for k in range(2):
            (hv_rk,) = torch.autograd.grad((g_r * v_sc[s:e, :, k]).sum(), dq_r, retain_graph=True)
            hv_rk = hv_rk * sc_i.lane_mask(hv_rk.dtype)
            assert torch.allclose(hv_sc[s:e, :, k], hv_rk.detach(), rtol=1e-5, atol=1e-5)

    # Nonlinear mixed batch (cloth + VT multi-cloth + bending shell + tet + rod + rigid + coupled + vibro-acoustic)
    sc_cm, st_cm = make_cloth_scene(grid_n=5, layers=2, with_sphere=True)
    sc_cm.contacts.friction_mu = 0.35
    nl_pairs = [
        (sc_cm, st_cm),
        make_kirchhoff_bending_shell_scene(grid_n=5, bending_k=2.0),
        make_tet_softbody_scene(nx=3, ny=3, nz=3),
        make_cosserat_rod_scene(num_pts=8),
        make_rigid_stack_and_fracture_scene(num_blocks=3, glued=True),
        make_coupled_multiphysics_scene(cloth_n=4, rigid_mass=10.0),
        make_vibro_acoustic_scene(nx=4, ny=3, nz=3),
    ]
    nl_scenes = []
    nl_states = []
    for idx_nl, (sc_i, st_i) in enumerate(nl_pairs):
        sc_i.dt = 1.0 / (50.0 + 10.0 * idx_nl)  # distinct dt per scene
        dq_p = 0.02 * torch.randn_like(st_i.x) * sc_i.lane_mask(st_i.x.dtype)
        nl_scenes.append(sc_i)
        nl_states.append(sc_i.retract(st_i, dq_p).detach())

    mb_nl = merge_scenes_batch(nl_scenes, nl_states)
    assert not mb_nl.all_pure_scalar and not mb_nl.extra_contact_slices and not mb_nl.fluid_slices
    E_nl_b, g_nl_b = mb_nl.energy_and_grad_per_graph(mb_nl.merged_state)
    g_ebe, hvp_ebe_fn = mb_nl.build_batched_hvp_and_grad(mb_nl.merged_state)
    v_nl = torch.randn((mb_nl.merged_state.x.shape[0], 3, 2))
    hv_ebe = hvp_ebe_fn(v_nl)
    for b, (sc_i, st_i) in enumerate(zip(nl_scenes, nl_states)):
        s, e = mb_nl.ext_offsets[b], mb_nl.ext_offsets[b + 1]
        E_r, g_r = sc_i.energy_and_grad(st_i)
        hv_r = sc_i.build_cached_hvp(st_i)(v_nl[s:e])
        assert abs(float(E_nl_b[b].item() - E_r.item())) <= 1e-4 * max(abs(float(E_r.item())), 1.0)
        assert (g_nl_b[s:e] - g_r).norm().item() <= 1e-4 * max(g_r.norm().item(), 1.0)
        assert (g_ebe[s:e] - g_r).norm().item() <= 1e-4 * max(g_r.norm().item(), 1.0)
        assert (hv_ebe[s:e] - hv_r).norm().item() <= 1e-4 * max(hv_r.norm().item(), 1.0)

    # 3. Diagonal-only FP64 eigensolver / sym_psd_sqrt / Anderson-Duffin exact parity
    d_vals = torch.tensor([[3.0, 0.0, 0.0], [1e-4, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    A_diag = torch.diag_embed(d_vals)
    B_diag = torch.diag_embed(torch.tensor([[2.0, 0.0, 0.0], [5.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64))
    ev_d, Q_d = _safe_sym_eigh(A_diag, diagonal_only=True)
    ev_f, Q_f = _safe_sym_eigh(A_diag, diagonal_only=False)
    assert torch.allclose(ev_d, ev_f, rtol=1e-12, atol=1e-12)
    assert torch.allclose(sym_psd_sqrt(A_diag, diagonal_only=True), sym_psd_sqrt(A_diag, diagonal_only=False), rtol=1e-12, atol=1e-12)
    ad_d = anderson_duffin_parallel_sum(A_diag, B_diag, all_A_scalar_eye=True, diagonal_only=True)
    ad_f = anderson_duffin_parallel_sum(A_diag, B_diag, all_A_scalar_eye=False, diagonal_only=False)
    assert torch.allclose(ad_d, ad_f, rtol=1e-12, atol=1e-12)

    # 4. Batched Super-Graph refresh_amg_metrics parity vs individual refresh + merge
    sc_a, st_a = make_cloth_scene(grid_n=5, with_sphere=False)
    sc_b, st_b = make_tet_softbody_scene(nx=3, ny=3, nz=3)
    ga0, gb0 = sc_a.build_sheaf_graph(st_a), sc_b.build_sheaf_graph(st_b)
    ha0 = build_amg_hierarchy(ga0, num_levels=2, adaptive_levels=False, use_native_6dof_gauge=False)
    hb0 = build_amg_hierarchy(gb0, num_levels=2, adaptive_levels=False, use_native_6dof_gauge=False)
    _, sup_h0 = merge_amg_hierarchies([ga0, gb0], [ha0, hb0])
    st_a1 = sc_a.retract(st_a, 0.03 * torch.randn_like(st_a.x) * sc_a.lane_mask(st_a.x.dtype))
    st_b1 = sc_b.retract(st_b, 0.03 * torch.randn_like(st_b.x) * sc_b.lane_mask(st_b.x.dtype))
    ga1, gb1 = sc_a.build_sheaf_graph(st_a1), sc_b.build_sheaf_graph(st_b1)
    sup_g1 = merge_sheaf_graphs([ga1, gb1])
    sup_h_batched = refresh_amg_metrics(sup_h0, sup_g1)
    _, sup_h_ref = merge_amg_hierarchies([ga1, gb1], [refresh_amg_metrics(ha0, ga1), refresh_amg_metrics(hb0, gb1)])
    assert sup_h_batched.levels[0].batch_node_counts == sup_h_ref.levels[0].batch_node_counts
    for l_i in range(sup_h_ref.num_levels):
        assert torch.allclose(sup_h_batched.levels[l_i].D_inv_sqrt, sup_h_ref.levels[l_i].D_inv_sqrt, rtol=1e-5, atol=1e-5)
        assert torch.allclose(sup_h_batched.levels[l_i].edge_W_sqrt_hat, sup_h_ref.levels[l_i].edge_W_sqrt_hat, rtol=1e-4, atol=1e-4)


def test_training_stability_fixes_head1_ema_impm_and_batched_stage1():
    """Regression tests for GEODE 0004 training stability & iMPM physics fixes:
    - Fix 1: `_run_stage1_rollout` refreshes `(graph_precond, hier_precond)` when `k_best > 0`.
    - Fix 2: Head-1 EMA & checkpoint restore NEVER rewind Stage-1 (`mom_*`/`mem_*`) or SGS weights.
    - Fix 3: `_sample_signature_batch(..., exclude_sigs=...)` rotates across distinct signature buckets.
    - Fix 4: `_aggregate_stage1_safe` isolates per-entry residual spikes without dropping healthy updates.
    - Fix 5: `make_mpm_elastoplastic_grid_scene` couples exact FEM cotangent stiffness + yielded isotropy
             and delivers >= 1.8x step-0 PCG speedup vs Block-Jacobi.
    - Fix 6: `_evaluate_validation_suite` avoids the FP32 MINRES round-off cliff on `saddle_fsi_100x`.
    - Opt 3: `_run_stage1_rollout_batched` matches single-scene `_run_stage1_rollout`.
    """
    import random
    from geode.baselines import benchmark_linear_pcg
    from geode.physics import make_cloth_scene, make_mpm_elastoplastic_grid_scene, make_tet_softbody_scene
    from geode.sheaf import hierarchy_batch_signature
    from geode.train import (
        TrainConfig,
        _Head1Ema,
        _PoolEntry,
        _aggregate_stage1_safe,
        _build_validation_suite,
        _evaluate_validation_suite,
        _is_head1_param,
        _restore_head1_state,
        _run_stage1_rollout,
        _run_stage1_rollout_batched,
        _sample_procedural_scene,
        _sample_signature_batch,
        _snapshot_head1_state,
    )

    torch.manual_seed(404)
    device = torch.device("cpu")
    solver = GeodeSolver(GeodeConfig.core())
    cfg = TrainConfig(total_steps=4, batch_size=2, unroll_iters=3, rollout_refresh_every=0, device="cpu")

    # Fix 1 + Opt 3: Rollout refreshes moved nonlinear graph_precond and batched rollout matches single rollout
    sc1, st1 = make_cloth_scene(grid_n=5, with_sphere=True)
    sc2, st2 = make_tet_softbody_scene(nx=3, ny=3, nz=3)
    g1, g2 = sc1.build_sheaf_graph(st1), sc2.build_sheaf_graph(st2)
    h1 = build_amg_hierarchy(g1, num_levels=2, adaptive_levels=False, use_native_6dof_gauge=False)
    h2 = build_amg_hierarchy(g2, num_levels=2, adaptive_levels=False, use_native_6dof_gauge=False)
    e1 = _PoolEntry(scene=sc1, state=st1, graph=g1, hierarchy=h1, age=0, domain="cloth")
    e2 = _PoolEntry(scene=sc2, state=st2, graph=g2, hierarchy=h2, age=0, domain="tet")

    r1_s = _run_stage1_rollout(solver, e1, 2, cfg, True, device)
    r2_s = _run_stage1_rollout(solver, e2, 2, cfg, True, device)
    assert r1_s[0] and r2_s[0] and r1_s[2] is not None and r1_s[3] is not None
    # graph_precond must match exact SheafGraph built at st_precond!
    g1_expected = sc1.build_sheaf_graph(r1_s[2])
    assert torch.allclose(r1_s[3].D_phys, g1_expected.D_phys, rtol=1e-5, atol=1e-5)

    res_b, pack_b, _ = _run_stage1_rollout_batched(solver, [e1, e2], 2, cfg, True, device)
    assert len(res_b) == 2 and res_b[0][0] and res_b[1][0]
    assert torch.allclose(res_b[0][5].detach(), r1_s[5].detach(), rtol=1e-4, atol=1e-4)
    assert torch.allclose(res_b[1][5].detach(), r2_s[5].detach(), rtol=1e-4, atol=1e-4)
    # Secondary co-training tier mode (`need_precond_state=False`) works cleanly reusing `pack_b`
    res_sec, _, pre_sec = _run_stage1_rollout_batched(
        GeodeSolver(GeodeConfig.nano()), [e1, e2], 2, cfg, True, device, pre_merged=pack_b, need_precond_state=False
    )
    assert pre_sec is None and all(r[0] and r[2] is None for r in res_sec)

    # Fix 2: Head-1 snapshot/EMA/restore never touches Stage-1 (`mom_*`/`mem_*`) or SGS (`sgs_flux_head.*`)
    h1_snap = _snapshot_head1_state(solver)
    ema = _Head1Ema(solver, decay=0.9)
    assert any(_is_head1_param(k) for k in solver.state_dict())
    assert any(not _is_head1_param(k) for k in solver.state_dict())
    non_h1_keys = [k for k in solver.state_dict() if not _is_head1_param(k)]
    with torch.no_grad():
        for k, p in solver.named_parameters():
            p.add_(0.25)
    ema.update(solver)
    non_h1_after_step = {k: v.detach().clone() for k, v in solver.state_dict().items() if k in non_h1_keys}
    _restore_head1_state(solver, h1_snap, device)
    for k in non_h1_keys:
        assert torch.equal(solver.state_dict()[k], non_h1_after_step[k]), f"Non-Head-1 param {k} was rewound!"
    for k, v0 in h1_snap.items():
        assert torch.allclose(solver.state_dict()[k], v0, atol=0.0, rtol=0.0)

    # Fix 3: exclude_sigs rotates across distinct signature buckets
    rng = random.Random(19)
    pool = [_sample_procedural_scene(2, rng, device, solver.cfg.num_levels) for _ in range(32)]
    all_sigs = {hierarchy_batch_signature(e.hierarchy) for e in pool}
    assert len(all_sigs) >= 2
    b1 = _sample_signature_batch(pool, 4, rng)
    sig1 = hierarchy_batch_signature(pool[b1[0]].hierarchy)
    b2 = _sample_signature_batch(pool, 4, rng, exclude_sigs={sig1})
    sig2 = hierarchy_batch_signature(pool[b2[0]].hierarchy)
    assert sig2 != sig1, "exclude_sigs failed to select a distinct signature bucket"

    # Fix 4: _aggregate_stage1_safe masks spiked entries without dropping healthy entries
    l_ok = torch.tensor(1.5, requires_grad=True)
    l_bad = torch.tensor(1e6, requires_grad=True)
    loss_agg, r_agg, d_agg = _aggregate_stage1_safe(
        [
            (l_ok, torch.tensor(0.4), torch.tensor(0.8)),
            (l_bad, torch.tensor(1e5), torch.tensor(-50.0)),
        ],
        torch.float32,
        device,
    )
    assert bool(torch.isfinite(loss_agg).item()) and abs(float(loss_agg.item()) - 1.5) < 1e-6
    assert abs(float(r_agg.item()) - 0.4) < 1e-6 and abs(float(d_agg.item()) - 0.8) < 1e-6
    loss_all_bad, _, _ = _aggregate_stage1_safe(
        [(l_bad, torch.tensor(1e5), torch.tensor(-50.0))], torch.float32, device
    )
    assert bool(torch.isfinite(loss_all_bad).item()) and float(loss_all_bad.item()) == 0.0

    # Fix 5: iMPM elastoplastic exact FEM cotangent edge coupling reflects shear band + strong PCG speedup
    sc_mpm, st_mpm = make_mpm_elastoplastic_grid_scene(nx=6, ny=4, nz=4, contrast=1e4)
    assert sc_mpm.base_edges_k is not None and sc_mpm.base_edges_iso is not None
    assert float(sc_mpm.base_edges_k.max().item()) > 100.0 * float(sc_mpm.base_edges_k.min().item()), (
        "iMPM base_edges_k failed to encode yielded shear-band contrast!"
    )
    assert float(sc_mpm.base_edges_iso.max().item()) > float(sc_mpm.base_edges_iso.min().item()) + 0.05
    mpm_rep = benchmark_linear_pcg(GeodeSolver(GeodeConfig.core()), sc_mpm, st_mpm, max_iters=150, tol=1e-6)
    assert mpm_rep["speedup_vs_jacobi"] >= 1.8, f"iMPM PCG speedup regressed: {mpm_rep}"

    # Fix 6: Validation suite saddle_fsi_100x avoids 180-iter FP32 round-off cliff
    val_suite = _build_validation_suite(solver, device, precompute_hessians=True)
    _, val_map = _evaluate_validation_suite(solver, val_suite)
    assert val_map["saddle_fsi_100x"] <= 50, f"saddle_fsi_100x hit MINRES cliff: {val_map}"


def test_nano_research_t4_saturation_plbfgs_and_ddp_invariants():
    """Regression tests for Nano T4 x2 research upgrades and solver/training fixes:
    - Trace-harmony O(3)/scale-invariant edge affinity separates 10^5x contrast interfaces.
    - Sync-free `_parallel_heavy_edge_aggregate` obeys max_cluster_size <= 6.
    - Adaptive-refresh `solve_geode_plbfgs` improves dynamic SPH buoyancy with 0 penetrations.
    - `benchmark_linear_pcg` and `benchmark_saddle_minres` report explicit `*_rel_res` and `rhs_norm`.
    - Multi-RHS `K=4` spectral context, batched Saddle/SGS, `defer_pool_refresh`, and 2-rank Gloo DDP work end-to-end.
    - Sharded benchmark merge preserves exact tables, `learned_deltas`, `quality_gates`, and 14 `NANO_ABLATION_VARIANTS`.
    """
    import random
    from geode.baselines import benchmark_linear_pcg, benchmark_saddle_minres, solve_geode, solve_geode_plbfgs
    from geode.benchmarks import (
        NANO_ABLATION_VARIANTS,
        merge_sharded_benchmark_payloads,
        run_multi_model_benchmark_suite,
    )
    from geode.physics import (
        make_cloth_scene,
        make_fluid_buoyancy_scene,
        make_rhd_p1_vef_saddle_scene,
    )
    from geode.sheaf import _compute_edge_affinity, _parallel_heavy_edge_aggregate
    from geode.train import (
        TrainConfig,
        _eval_supergraph_spectral_loss,
        _prepare_supergraph_spectral_context,
        _saddle_schur_loss_batched,
        _sample_saddle_entry,
        _sgs_flux_loss_batched,
        launch_ddp_training,
    )

    torch.manual_seed(77)
    device = torch.device("cpu")
    nano = GeodeSolver(GeodeConfig.nano()).eval()

    # 1. Trace-harmony affinity separates 10^5x contrast cleanly and is scale-invariant
    sc_het, st_het = make_cloth_scene(grid_n=8, stiffness_contrast=1.0e5, with_sphere=False)
    g_het = sc_het.build_sheaf_graph(st_het)
    h_het = build_amg_hierarchy(g_het, num_levels=3, adaptive_levels=True, use_native_6dof_gauge=False)
    lvl0 = h_het.levels[0]
    assert lvl0.D_inv_sqrt is not None and lvl0.edge_W_tilde is not None
    tr_d = g_het.D_phys.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-12)
    aff = _compute_edge_affinity(
        g_het.edges,
        tr_d,
        D_inv_sqrt=lvl0.D_inv_sqrt,
        edge_W_tilde=lvl0.edge_W_tilde,
        fiber_kind=g_het.fiber_kind,
        free_mask=g_het.free_mask,
    )
    tr_ratio = torch.maximum(tr_d[g_het.edges.src], tr_d[g_het.edges.dst]) / torch.minimum(
        tr_d[g_het.edges.src], tr_d[g_het.edges.dst]
    )
    cross_mask = tr_ratio > 1e3
    same_mask = tr_ratio < 2.0
    assert bool(cross_mask.any().item()) and bool(same_mask.any().item())
    assert float(aff[cross_mask].mean().item()) < 0.05 * float(aff[same_mask].mean().item())
    # Exact scale invariance: scaling stiffness/D_phys by 1000x leaves affinity invariant
    aff_scaled = _compute_edge_affinity(
        g_het.edges,
        tr_d * 1000.0,
        D_inv_sqrt=lvl0.D_inv_sqrt / math.sqrt(1000.0),
        edge_W_tilde=lvl0.edge_W_tilde * 1000.0,
        fiber_kind=g_het.fiber_kind,
        free_mask=g_het.free_mask,
    )
    assert torch.allclose(aff, aff_scaled, rtol=1e-5, atol=1e-6)

    # Sync-free parallel aggregation respects cluster cap and maps every node cleanly
    agg = _parallel_heavy_edge_aggregate(
        g_het.num_nodes,
        g_het.edges,
        tr_d,
        g_het.fiber_kind,
        g_het.free_mask,
        max_cluster_size=6,
        D_inv_sqrt=lvl0.D_inv_sqrt,
        edge_W_tilde=lvl0.edge_W_tilde,
    )
    n_c = int(agg.max().item()) + 1
    assert agg.shape == (g_het.num_nodes,) and 1 <= n_c < g_het.num_nodes
    counts = torch.bincount(agg, minlength=n_c)
    assert int(counts.max().item()) <= 6

    # 2. Adaptive-refresh P-LBFGS stays penetration-free and competitive on dynamic SPH buoyancy
    sc_sph, st_sph = make_fluid_buoyancy_scene(nx=4, ny=4, nz=4, with_rigid_ball=True)
    rep_pl = solve_geode_plbfgs(nano, sc_sph, st_sph, iters=10, refresh_every=6)
    rep_s1 = solve_geode(nano, sc_sph, st_sph, iters=10)
    assert rep_pl.penetrations == 0
    assert rep_pl.final_energy <= rep_pl.initial_energy
    assert rep_pl.final_energy <= rep_s1.final_energy * 1.15

    # 3. Relative residual reporting on PCG and high-RHS RHD Saddle MINRES
    pcg_rep = benchmark_linear_pcg(nano, sc_het, st_het, max_iters=140, tol=1e-6)
    assert "geode_rel_res" in pcg_rep and "rhs_norm" in pcg_rep
    assert pcg_rep["geode_rel_res"] <= 1.5e-6
    rhd = make_rhd_p1_vef_saddle_scene(nx=4, ny=4, nz=4, optical_contrast=1.0e4)
    sad_rep = benchmark_saddle_minres(nano, rhd, max_iters=140, tol=1e-5)
    assert "geode_rel_res" in sad_rep and "rhs_norm" in sad_rep
    assert sad_rep["geode_rel_res"] <= 2.0e-5

    # 4. Multi-RHS K=6 spectral context + batched Saddle + batched SGS
    rng = random.Random(13)
    h_het = build_amg_hierarchy(g_het, num_levels=3, adaptive_levels=True, use_native_6dof_gauge=False)
    ctx_k6 = _prepare_supergraph_spectral_context([(sc_het, st_het, g_het, h_het)], rng, pcg_unroll_iters=4, num_probes=6)
    assert ctx_k6.X_batch.ndim == 3 and ctx_k6.X_batch.shape[2] == 6
    assert ctx_k6.step_limits is not None and len(ctx_k6.step_limits) == 6
    ls, lp, _ = _eval_supergraph_spectral_loss(nano, ctx_k6, pcg_unroll_iters=4)
    assert bool(torch.isfinite(ls).item()) and bool(torch.isfinite(lp).item())

    sad_entries = [_sample_saddle_entry(nano.cfg, rng, device) for _ in range(2)]
    l_sad_b = _saddle_schur_loss_batched(nano, sad_entries, rng, pcg_unroll_iters=3, num_probes=4)
    assert bool(torch.isfinite(l_sad_b).item())

    sgs_pool: list = []
    l_sgs_b = _sgs_flux_loss_batched(nano, sgs_pool, batch_size=3, rng=rng, device=device)
    assert bool(torch.isfinite(l_sgs_b).item()) and len(sgs_pool) >= 16

    # 5. TrainConfig.nano_research + 2-rank CPU Gloo DDP + deferred pool refresh + sharded val telemetry
    cfg_ddp = TrainConfig.nano_research(total_steps=6, device="cpu", world_size=2, seed=21, log_every=0, val_every=6)
    cfg_ddp.pool_size = 12
    cfg_ddp.batch_size = 2
    cfg_ddp.defer_pool_refresh = True
    trained_nano, hist = launch_ddp_training(GeodeConfig.nano(), cfg_ddp, world_size=2, backend="gloo")
    assert len(hist["val_gmean_iters"]) == 2
    assert len(hist["val_domain_iters"]) == 17
    assert len(hist["step_ms"]) == len(hist["step"]) and len(hist["scenes_per_sec"]) == len(hist["step"])
    assert all(math.isfinite(x) for x in hist["loss"])

    # 6. 2-shard benchmark merge + learned_deltas + quality_gates + 14 Nano ablation variants
    models = {"Nano(Init)": nano, "Nano(Trained)": trained_nano}
    sh0 = run_multi_model_benchmark_suite(models, device="cpu", scale="fast", iters=3, shard_idx=0, num_shards=2)
    sh1 = run_multi_model_benchmark_suite(models, device="cpu", scale="fast", iters=3, shard_idx=1, num_shards=2)
    merged = merge_sharded_benchmark_payloads([sh0, sh1])
    assert len(merged["Linear_PCG_Table"]) == 15
    assert list(merged["Linear_PCG_FP64_Table"]) == list(merged["Linear_PCG_Table"])
    assert merged["quality_gates"]["pcg64_all_converged"] is True
    assert len(merged["Saddle_MINRES_Table"]) == 3
    assert merged["learned_deltas"]["ref_tier"] == "Nano(Init)"
    assert merged["learned_deltas"]["target_tier"] == "Nano(Trained)"
    assert merged["quality_gates"]["zero_penetrations"] is True
    assert merged["quality_gates"]["all_saddle_rel_res_le_1e4"] is True
    assert len(NANO_ABLATION_VARIANTS) == 14
    assert all(cfg.hidden_node == 32 and cfg.hidden_edge == 16 for _, cfg in NANO_ABLATION_VARIANTS)


def test_stage1_norm_guard_val_gate_ebe_isolation_and_balanced_val_suite():
    """Regression suite for GEODE 0004 Nano benchmark audit fixes:
    1. Stage-1 relative-norm trust guard bounds `||d_mom||_2 <= eta * ||p_g||_2` even when `||s1|| >> ||p_g||`
       and `d_mom` points downhill (`g^T d_mom < 0`), across both single-graph and batched Super-Graph paths.
    2. `_evaluate_stage1_val_suite` returns exact 1.0 at zero-init `mom_head`, detects degraded Stage-1 weights,
       and `train_geode` restores step-0 Stage-1 weights when no checkpoint improves upon 1.0.
    3. `_entry_batch_signature` isolates `fluid_sph` scenes (`has_fluid=True`) from regular EBE scenes.
    4. `_build_validation_suite` covers 17 balanced domains including mechanics/contact/Neumann-fluid cases.
    """
    from geode.model import GeodeStepState
    from geode.physics import make_cloth_scene, make_fluid_buoyancy_scene
    from geode.sheaf import merge_amg_hierarchies
    from geode.train import (
        TrainConfig,
        _PoolEntry,
        _build_stage1_val_suite,
        _build_validation_suite,
        _entry_batch_signature,
        _evaluate_stage1_val_suite,
        _scene_ebe_key,
        train_geode,
    )

    torch.manual_seed(31)
    device = torch.device("cpu")
    solver = GeodeSolver(GeodeConfig.nano()).eval()
    eta = solver.cfg.momentum_max_ratio

    # 1. Stage-1 relative-norm trust guard on huge downhill previous step s1 (||s1|| >> ||p_g||).
    sc_c, st_c = make_cloth_scene(grid_n=5, with_sphere=False)
    _, g_c = sc_c.energy_and_grad(st_c)
    g_c = g_c.detach()
    graph_c = sc_c.build_sheaf_graph(st_c)
    hier_c = build_amg_hierarchy(graph_c, num_levels=solver.cfg.num_levels, adaptive_levels=True)

    with torch.no_grad():
        # Force strong positive b1 on mom_head so d_mom points strongly along s1.
        assert solver.mom_head is not None
        solver.mom_head.bias.copy_(torch.tensor([4.0, 0.0, 0.0]))
        dq_spd, op_c, _ = solver.propose_step(graph_c, hier_c, g_c, use_momentum=False)
        g_tilde = op_c.whiten_grad(op_c._project_zero_mean(g_c))
        p_g = op_c.apply_whitened(g_tilde)
        # Set huge downhill s1 = -100 * p_g (g^T d_mom < 0 so uphill-only guard would NOT fire!).
        huge_state = GeodeStepState(
            prev_g_tilde=g_tilde.clone(),
            prev_s1_tilde=(-100.0 * p_g).clone(),
            prev_s2_tilde=torch.zeros_like(p_g),
            prev_r_trunc_tilde=torch.zeros_like(p_g),
            prev_trunc_ratio=torch.zeros(g_tilde.shape[0]),
        )
        dq_mom, _, _ = solver.propose_step(graph_c, hier_c, g_c, state=huge_state, iteration=1, use_momentum=True)
        # Convert physical dq back to whitened coordinates to verify exact ||d_mom||_2 <= eta * ||p_g||_2.
        D_sqrt0, _, R6_sqrt0, _ = graph_c.whiten_blocks()
        d_spd_w = graph_c.whiten_disp(dq_spd, D_sqrt0, R6_sqrt0)
        d_tot_w = graph_c.whiten_disp(dq_mom, D_sqrt0, R6_sqrt0)
        d_mom_eff_w = d_tot_w - d_spd_w
        pg_norm = float(torch.linalg.norm(p_g).item())
        dm_norm = float(torch.linalg.norm(d_mom_eff_w).item())
        assert dm_norm <= (eta + 1e-4) * pg_norm, f"Stage-1 norm guard violated: {dm_norm} > {eta} * {pg_norm}"
        assert float((g_tilde * d_tot_w).sum().item()) < 0.0

        # Verify exact parity in batched 2-graph Super-Graph path!
        super_g, super_h = merge_amg_hierarchies([graph_c, graph_c], [hier_c, hier_c])
        g_cat = torch.cat([g_c, g_c * 0.25], dim=0)
        dq_spd_b, op_b, _ = solver.propose_step(super_g, super_h, g_cat, use_momentum=False)
        gt_b = op_b.whiten_grad(op_b._project_zero_mean(g_cat))
        pg_b = op_b.apply_whitened(gt_b)
        st_b = GeodeStepState(
            prev_g_tilde=gt_b.clone(),
            prev_s1_tilde=(-100.0 * pg_b).clone(),
            prev_s2_tilde=torch.zeros_like(pg_b),
            prev_r_trunc_tilde=torch.zeros_like(pg_b),
            prev_trunc_ratio=torch.zeros(gt_b.shape[0]),
        )
        dq_mom_b, _, _ = solver.propose_step(super_g, super_h, g_cat, state=st_b, iteration=1, use_momentum=True)
        N0 = graph_c.num_nodes
        assert torch.allclose(dq_mom_b[:N0], dq_mom, atol=1e-4, rtol=1e-4)

        # Reset mom_head back to exact zero-init -> Stage-1 val suite ratio must be identically 1.0!
        solver.mom_head.weight.zero_()
        solver.mom_head.bias.zero_()

    # 2. Stage-1 nonlinear val suite returns 1.0 at zero-init and train_geode never regresses Stage-1.
    s1_suite = _build_stage1_val_suite(device)
    r0, rmap0 = _evaluate_stage1_val_suite(solver, s1_suite, iters=6)
    assert abs(r0 - 1.0) < 1e-6, f"Zero-init Stage-1 val ratio must be 1.0, got {r0} ({rmap0})"

    # 3. EBE bucket isolation separates fluid_sph from regular cloth/tet scenes.
    sc_sph, st_sph = make_fluid_buoyancy_scene(nx=4, ny=4, nz=4, with_rigid_ball=False)
    g_sph = sc_sph.build_sheaf_graph(st_sph)
    h_sph = build_amg_hierarchy(g_sph, num_levels=solver.cfg.num_levels, adaptive_levels=True)
    assert _scene_ebe_key(sc_c) == (False, False)
    assert _scene_ebe_key(sc_sph) == (True, False)
    e_c = _PoolEntry(sc_c, st_c, graph_c, hier_c, domain="cloth")
    e_s = _PoolEntry(sc_sph, st_sph, g_sph, h_sph, domain="fluid_sph")
    assert _entry_batch_signature(e_c)[1] != _entry_batch_signature(e_s)[1]

    # 4. Balanced 17-domain validation suite covers the 4 added mechanics/contact/fluid domains.
    pcg_cases, saddle_cases = _build_validation_suite(solver, device, precompute_hessians=False)
    names = {c[0] for c in pcg_cases} | {s[0] for s in saddle_cases}
    assert len(names) == 17
    for req in ("cloth_contact", "tet_1e5_1e4", "rigid_tower", "fluid_neumann_1000x"):
        assert req in names, f"Missing validation domain {req}"

    # Short train_geode run produces valid `val_stage1_ratio` telemetry.
    s_tr = GeodeSolver(GeodeConfig.nano())
    hist = train_geode(
        s_tr, TrainConfig(total_steps=2, pool_size=6, batch_size=2, val_every=2, log_every=0, device="cpu")
    )
    assert len(hist["val_stage1_ratio"]) == 2
    assert abs(hist["val_stage1_ratio"][0] - 1.0) < 1e-6




def test_small_graphs_are_aggregated_as_large_ones_are():
    """Industrial Kerf has one aggregation. A graph of 12 nodes must be grouped as the same
    12 nodes are beside a second copy of themselves, whatever the size or device."""
    from geode.sheaf import SheafEdgeBatch, _parallel_heavy_edge_aggregate

    n = 12
    pairs = [(i, i + 1) for i in range(n - 1)] + [(i, i + 4) for i in range(n - 4)]
    stiff = [100.0 * (1.0 + (7 * i % 5)) for i in range(len(pairs))]

    def clusters(copies: int) -> list[int]:
        src = torch.tensor([a + c * n for c in range(copies) for a, _ in pairs])
        dst = torch.tensor([b + c * n for c in range(copies) for _, b in pairs])
        k = torch.tensor(stiff * copies)
        m = src.numel()
        edges = SheafEdgeBatch(
            src, dst, k, torch.ones(m), torch.tensor([[1.0, 0.0, 0.0]]).repeat(m, 1),
            torch.zeros(m), torch.zeros(m, dtype=torch.long),
        )
        d_trace = torch.full((n * copies,), 10.0).index_add(0, src, k).index_add(0, dst, k)
        kind = torch.zeros(n * copies, dtype=torch.long)
        return _parallel_heavy_edge_aggregate(n * copies, edges, d_trace, kind, kind == 0).tolist()

    small = clusters(1)
    assert len(set(small)) < n
    assert small == clusters(2)[:n]


def test_a_fine_smooth_mesh_is_coarsened_all_the_way_down():
    """Along a smooth mesh every node's strongest tie is to the next node, so few choose each other
    and pairing by strength stalls. The mesh of 18,432 nodes used to be left as a single level."""
    from geode.sheaf import build_amg_hierarchy

    scene, state = make_mesh_sss_scene(192, 96, mfp_base=0.05, mfp_contrast=1.0, aspect_stretch=1.0)
    hier = build_amg_hierarchy(scene.build_sheaf_graph(state), num_levels=3, adaptive_levels=True)
    sizes = [lvl.num_nodes for lvl in hier.levels]
    assert sizes[0] == 192 * 96 and sizes[-1] < 200, sizes


def test_pcg_iterations_do_not_depend_on_the_units_of_the_system():
    """`p^T A p` and `r^T z` carry the units of the problem. Measured against fixed floors, a system
    in small units used to stop at once, far from solved."""
    from geode.baselines import _pcg_solve

    n = 80
    a = torch.diag(torch.linspace(2.1, 40.0, n, dtype=torch.float64))
    a = a - torch.diag(torch.ones(n - 1, dtype=torch.float64), 1) - torch.diag(torch.ones(n - 1, dtype=torch.float64), -1)
    b = torch.sin(torch.arange(1, n + 1, dtype=torch.float64)).unsqueeze(-1)
    free = torch.ones(n, dtype=torch.bool)
    counts = set()
    for unit in (1.0, 1e-18, 1e18):
        x, iters, _ = _pcg_solve(lambda v: unit * (a @ v), unit * b, lambda r: r / unit, free, max_iters=400, tol=1e-10)
        counts.add(iters)
        assert torch.linalg.norm(a @ x - b) <= 1e-9 * torch.linalg.norm(b)
    assert len(counts) == 1, counts


def test_linear_benchmark_reports_what_was_and_was_not_solved():
    """A solve that hits its cap says so, its ratio is shown as a bound, and GEODE's setup is timed."""
    from geode.baselines import benchmark_linear_pcg
    from geode.benchmarks import _baseline_cell, _iters_cell

    solver = GeodeSolver(GeodeConfig.nano()).eval()
    scene, state = make_cloth_scene(grid_n=6, stiffness_contrast=1.0e3, with_sphere=False)
    solved = benchmark_linear_pcg(solver, scene, state, max_iters=200, tol=1e-5)
    assert solved["geode_converged"] and solved["jacobi_converged"]
    for name in ("jacobi", "geode"):
        # FP32 cannot reach the residual the recurrence reports, but on this scene it comes close.
        assert solved[f"{name}_rel_res"] <= 1e-5 and solved[f"{name}_true_rel_res"] <= 1e-2
    assert solved["geode_total_ms"] == pytest.approx(solved["geode_build_ms"] + solved["geode_solve_ms"], abs=0.02)
    jacobi_ms = solved["jacobi_setup_ms"] + solved["jacobi_ms"]
    assert solved["time_speedup_vs_jacobi"] == pytest.approx(jacobi_ms / solved["geode_total_ms"], rel=0.05)

    capped = benchmark_linear_pcg(solver, scene, state, max_iters=200, tol=1e-5, baseline_max_iters=3)
    assert capped["jacobi_iters"] == 3 and not capped["jacobi_converged"]
    assert capped["geode_converged"] and capped["geode_iters"] == solved["geode_iters"]
    row = {**capped, "models": {"Nano": capped}}
    assert _baseline_cell(row, "jacobi") == ">3" and "(>=" in _iters_cell(row, "Nano")

    reused = benchmark_linear_pcg(solver, scene, state, max_iters=200, tol=1e-5, precomputed_baselines=capped)
    assert all(reused[k] == v for k, v in capped.items() if k.startswith(("cg_", "jacobi_")))


def test_fp64_benchmark_compares_every_preconditioner_on_one_matrix(monkeypatch):
    """GEODE, Jacobi and classical AMG all reach the true tolerance, and the weights stay FP32."""
    import importlib.util
    import sys

    from geode.baselines import CLASSICAL_AMG_SMOOTHERS, benchmark_linear_pcg_fp64

    solver = GeodeSolver(GeodeConfig.nano()).eval()
    scene, state = make_cloth_scene(grid_n=6, stiffness_contrast=1.0e3, with_sphere=False)
    out = benchmark_linear_pcg_fp64({"Nano": solver}, scene, state, tol=1e-9)
    assert out["dofs"] == int(scene.lane_mask(torch.float32).sum())
    assert all(p.dtype == torch.float32 for p in solver.parameters()) and state.x.dtype == torch.float32
    ran = {name: r for name, r in out["iters"].items() if r is not None}
    assert {"jacobi", "Nano"} <= set(ran)
    assert set(CLASSICAL_AMG_SMOOTHERS) <= set(ran) or importlib.util.find_spec("pyamg") is None
    assert all(r["converged"] and r["true_rel_res"] <= 1e-8 for r in ran.values()), out
    assert ran["Nano"]["iters"] < ran["jacobi"]["iters"]

    monkeypatch.setitem(sys.modules, "pyamg", None)
    without = benchmark_linear_pcg_fp64({"Nano": solver}, scene, state, tol=1e-9)
    assert all(without["iters"][name] is None for name in CLASSICAL_AMG_SMOOTHERS)
    assert without["iters"]["Nano"] == out["iters"]["Nano"]
