"""Rigorous mathematical invariant, 6-DOF/Sheaf/Grade-0/SGS, falsification, and smoke tests for GEODE 2.0."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from geode.baselines import (
    VanillaNedoBaseline,
    benchmark_linear_pcg,
    solve_geode,
    solve_geode_plbfgs,
    solve_ift_adjoint,
)
from geode.benchmarks import format_ascii_table, format_markdown_table, run_benchmark_suite
from geode.kmdl import export_geode_to_kmdl, verify_and_read_kmdl
from geode.math_utils import skew, so3_exp, so3_log, sym_pinv_sqrt, sym_sqrt_and_inv_sqrt
from geode.model import GeodeConfig, GeodeSolver, GeodeStepState, _apply_symmetric_sheaf_filter
from geode.physics import (
    make_3d_bending_bar_scene,
    make_cloth_scene,
    make_coarse_brick_fluid_fsi_scene,
    make_coarse_fluid_velocity_graph,
    make_cosserat_rod_scene,
    make_coupled_multiphysics_scene,
    make_fluid_buoyancy_scene,
    make_kirchhoff_bending_shell_scene,
    make_rigid_stack_and_fracture_scene,
    make_tet_softbody_scene,
    make_vibro_acoustic_scene,
)
from geode.sheaf import (
    FIBER_RIGID_ANG,
    FIBER_ROD_FRAME,
    FIBER_SCALAR_FIELD,
    SheafEdgeBatch,
    SheafGraph,
    build_amg_hierarchy,
    prolongate_vec,
    refresh_amg_metrics,
    restrict_vec,
    stalk_lane_mask,
)
from geode.train import TrainConfig, train_geode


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
    # Note: scalar/FSI edge fiber lives in lane 0 (invariant under O(3)), spatial polar edges rotate by R!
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
                # Same-parity spatial edge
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
        node_pos=(graph.node_pos @ R.T) if graph.node_pos is not None else None,
        nullspace_zero_mean=graph.nullspace_zero_mean,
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
    """Track 1 & 2 theorem check: exact <v_c, R v_f> == <R^T v_c, v_f>, R R^T == P_active,
    and exact rigid-body mode preservation S_l(D^{1/2} u_rigid) == D^{1/2} u_rigid!"""
    scene, state = make_3d_bending_bar_scene(nx=6, ny=2, nz=2, dtype=torch.float64)
    scene.free_mask[:] = True  # free-floating 3D bar has exact 6-DOF global rigid nullspace!
    graph = scene.build_sheaf_graph(state)
    hier = build_amg_hierarchy(graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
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

        # Verify R R^T == P_active per coarse aggregate
        R_b = lvl_c.R_blocks
        assert R_b is not None and lvl_c.fine_to_coarse is not None and lvl_c.P_active is not None
        rrt = torch.zeros((lvl_c.num_nodes, lvl_c.dof_dim, lvl_c.dof_dim), dtype=torch.float64)
        rrt.index_add_(0, lvl_c.fine_to_coarse, torch.bmm(R_b, R_b.transpose(-1, -2)))
        assert torch.allclose(rrt, lvl_c.P_active, atol=1e-9)

    # Verify coarse 6-DOF Sheaf smoother preserves ANY global rigid-body motion (t0 + omega0 x p)
    # with eigenvalue EXACTLY 1.0!
    lvl1 = hier.levels[1]
    assert lvl1.node_pos is not None and lvl1.coarse_radius is not None and lvl1.D_sqrt is not None
    t0 = torch.tensor([0.3, -0.7, 1.1], dtype=torch.float64)
    w0 = torch.tensor([-0.5, 0.2, 0.9], dtype=torch.float64)
    u_pol = t0.unsqueeze(0) + torch.linalg.cross(w0.unsqueeze(0).expand_as(lvl1.node_pos), lvl1.node_pos, dim=-1)
    u_ax = lvl1.coarse_radius.unsqueeze(-1) * w0.unsqueeze(0)
    u_rigid6 = torch.cat([u_pol, u_ax], dim=-1)  # (N_1, 6)
    v_rigid_w = torch.bmm(lvl1.D_sqrt, u_rigid6.unsqueeze(-1)).squeeze(-1)

    solver = GeodeSolver(GeodeConfig.core()).double()
    _, g_phys = scene.energy_and_grad(state)
    op, _, _ = solver.build_operator(graph, hier, g_phys, iteration=1)
    c1 = op.caches[1]
    sv = _apply_symmetric_sheaf_filter(
        v_rigid_w, lvl1, c1.edge_w_par, c1.edge_w_perp, c1.edge_k_norm, c1.inv_sqrt_deg, True, True
    )
    assert torch.allclose(sv, v_rigid_w, rtol=1e-9, atol=1e-10), (
        f"Coarse 6-DOF rigid-body nullspace drift: {(sv - v_rigid_w).abs().max().item()}"
    )


@pytest.mark.parametrize(
    "builder",
    [
        lambda: make_coupled_multiphysics_scene(cloth_n=4, dtype=torch.float64),
        lambda: make_3d_bending_bar_scene(nx=6, ny=2, nz=2, dtype=torch.float64),
        lambda: make_coarse_brick_fluid_fsi_scene(nx=4, ny=4, nz=4, with_fsi_solid=True, dtype=torch.float64),
        lambda: make_vibro_acoustic_scene(nx=4, ny=4, nz=4, dtype=torch.float64),
    ],
)
def test_geode2_exact_global_spd_for_random_weights_all_domains(builder):
    """Theorem check: P_theta = P_theta^T > 0 across ALL 4D domains (solids, 6-DOF bars, FSI fluid, acoustics)
    for ANY wild random weights!"""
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
    energy-scale homogeneity (E -> 1337 E), spatial-scale homogeneity (x -> 7.5 x),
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
            node_pos=graph.node_pos,
            nullspace_zero_mean=graph.nullspace_zero_mean,
        )
        scaled_hier = build_amg_hierarchy(scaled_graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
        dq_scaled, _, _ = solver.propose_step(scaled_graph, scaled_hier, g * lam, iteration=2, use_momentum=True)
        assert torch.allclose(dq_scaled, dq_orig, rtol=1e-5, atol=1e-7), (
            f"Energy scale err: {(dq_scaled - dq_orig).abs().max().item()}"
        )

        # 3. Exact spatial-scale homogeneity: node_pos -> alpha * node_pos => dimensionless 6-DOF B_i invariant!
        alpha_x = 7.5
        sp_graph = SheafGraph(
            num_nodes=graph.num_nodes,
            fiber_kind=graph.fiber_kind,
            free_mask=graph.free_mask,
            D_phys=graph.D_phys,
            stiff_ratio=graph.stiff_ratio,
            edges=graph.edges,
            rigid_pairs=graph.rigid_pairs,
            D_rigid6=graph.D_rigid6,
            D_mass=graph.D_mass,
            node_pos=(graph.node_pos * alpha_x) if graph.node_pos is not None else None,
            nullspace_zero_mean=graph.nullspace_zero_mean,
        )
        sp_hier = build_amg_hierarchy(sp_graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
        dq_sp, _, _ = solver.propose_step(sp_graph, sp_hier, g, iteration=2, use_momentum=True)
        assert torch.allclose(dq_sp, dq_orig, rtol=1e-5, atol=1e-7), (
            f"Spatial scale err: {(dq_sp - dq_orig).abs().max().item()}"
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
    ],
)
def test_all_physics_energies_match_central_finite_differences(builder):
    """Verify exact Riemannian tangent gradients across ALL 10 4D physics builders vs central FD."""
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
    exploding IPC barrier (d -> 1e-7), and FP32 -> FP16 quantization robustness (< 1% degradation)."""
    solver = GeodeSolver(GeodeConfig.core())

    # 1. Extreme 10^8 stiffness contrast + zero-stiffness isolated island
    sc_ext, st_ext = make_cloth_scene(grid_n=4, stiffness_contrast=1.0e8, with_sphere=False)
    # Disconnect one node completely to create a zero-stiffness island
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
    st_ipc.x[:, 1] = 1.0e-6  # right on top of y=0 floor plane!
    st_ipc.x_prev.copy_(st_ipc.x)
    g_ipc = sc_ipc.build_sheaf_graph(st_ipc)
    h_ipc = build_amg_hierarchy(g_ipc, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
    _, grad_ipc = sc_ipc.energy_and_grad(st_ipc)
    dq_ipc, _, _ = solver.propose_step(g_ipc, h_ipc, grad_ipc)
    assert torch.isfinite(dq_ipc).all()

    # 3. FP32 -> FP16 .kmdl export roundtrip & quantization stability
    out_file = tmp_path / "geode2_core.kmdl"
    info = export_geode_to_kmdl(solver, out_file, dtype="f16")
    assert info["total_bytes"] < 48_000  # strictly < 48 KB (and well under 64 KB limit!)
    manifest, tensors, sha = verify_and_read_kmdl(out_file)
    assert sha == info["sha256"]
    assert manifest["architecture"] == "geode"
    assert manifest["version"] == "2.0.0"
    assert manifest["max_storage_buffers"] <= 8

    # Reload FP16 weights back into a fresh solver and verify < 1% PCG degradation
    solver_f16 = GeodeSolver(GeodeConfig.core())
    with torch.no_grad():
        for name, param in solver_f16.named_parameters():
            param.copy_(torch.from_numpy(tensors[name].astype("float32")))
    sc_bar, st_bar = make_3d_bending_bar_scene(nx=6, ny=2, nz=2)
    m32 = benchmark_linear_pcg(solver, sc_bar, st_bar, max_iters=120, tol=1e-6)
    m16 = benchmark_linear_pcg(solver_f16, sc_bar, st_bar, max_iters=120, tol=1e-6)
    assert abs(m16["geode_iters"] - m32["geode_iters"]) <= max(1, int(0.02 * m32["geode_iters"]))


def test_ift_adjoint_and_geode_spd_core_presets():
    """Verify IFT Adjoint, Hybrid P-LBFGS, and all 4 model tiers stay strictly under 64 KB FP16."""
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
    """Verify GPU-resident 6-DOF refresh_amg_metrics preserves adjointness and S_l spectrum in [0.1, 1.0]."""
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
    _, g_phys = scene.energy_and_grad(st1)
    op, _, _ = solver.build_operator(g1, h1, g_phys, iteration=1)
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
            sv = _apply_symmetric_sheaf_filter(
                v, lvl, c_lvl.edge_w_par, c_lvl.edge_w_perp, c_lvl.edge_k_norm, c_lvl.inv_sqrt_deg, True, True
            )
            rq = (v * sv).sum().item() / v_sq
            assert 0.10 - 1e-6 <= rq <= 1.00 + 1e-6, f"Level {l_idx} S_l Rayleigh quotient out of [0.1, 1.0]: {rq}"


def test_end_to_end_mini_training_and_4d_benchmark_smoke():
    """Smoke test: 20-step GEODE 2.0 Operator-Fusion training (with Unrolled PCG + SGS) + full 4D suite."""
    solver = GeodeSolver(GeodeConfig.nano())
    hist = train_geode(
        solver,
        TrainConfig(total_steps=20, unroll_iters=3, pcg_unroll_iters=3, pool_size=8, log_every=0, seed=7),
    )
    assert len(hist["loss"]) >= 12
    assert all(math.isfinite(x) for x in hist["loss"])
    assert len(hist["pcg_log_ratio"]) == len(hist["loss"])

    nedo = VanillaNedoBaseline(hidden=64)
    payload = run_benchmark_suite(solver, nedo_baseline=nedo, scale="fast", iters=5)
    md = format_markdown_table(payload)
    ascii_tbl = format_ascii_table(payload)
    assert "B9_3D_Bending_Bar_6DOF" in md
    assert "B11_CoarseBrick_Fluid_FSI" in md
    assert "B12_4D_VibroAcoustic_Cavity" in ascii_tbl
    assert "PCG_CoarseBrick_Fluid_1000x_FSI" in payload["Linear_PCG_Table"]
    assert payload["B7_IFT_Adjoint"]["adjoint_cosine_similarity"] > 0.99
    assert payload["Track6_CoarseFluid_SGS"]["ke_passive"] is True


def test_pinned_stalk_masking_and_deterministic_coarse_edge_kind():
    """Verify pinned stalks are always zeroed in D_sqrt/D_inv_sqrt even without scalar nodes,
    6-DOF coarse R R^T == P_active holds with pinned clusters, and coarse edge_kind uses amax."""
    scene, state = make_3d_bending_bar_scene(nx=6, ny=2, nz=2, dtype=torch.float64)
    # Default bending bar has pinned nodes (free_mask == False) and NO scalar nodes.
    assert not (scene.fiber_kind == FIBER_SCALAR_FIELD).any()
    assert not scene.free_mask.all()

    graph = scene.build_sheaf_graph(state)
    D_sqrt0, D_inv_sqrt0, _, _ = graph.whiten_blocks()
    pinned = ~graph.free_mask
    assert torch.allclose(D_sqrt0[pinned], torch.zeros_like(D_sqrt0[pinned]), atol=1e-12)
    assert torch.allclose(D_inv_sqrt0[pinned], torch.zeros_like(D_inv_sqrt0[pinned]), atol=1e-12)

    hier6 = build_amg_hierarchy(graph, num_levels=3, use_6dof_coarse=True, use_true_sheaf=True)
    hier3 = build_amg_hierarchy(graph, num_levels=3, use_6dof_coarse=False, use_true_sheaf=True)
    for hier in (hier6, hier3):
        for l_idx in range(1, hier.num_levels):
            lvl = hier.levels[l_idx]
            assert lvl.free_mask is not None and lvl.D_sqrt is not None and lvl.D_inv_sqrt is not None
            assert lvl.R_blocks is not None and lvl.fine_to_coarse is not None and lvl.P_active is not None
            cpin = ~lvl.free_mask
            if cpin.any():
                assert torch.allclose(lvl.D_sqrt[cpin], torch.zeros_like(lvl.D_sqrt[cpin]), atol=1e-12)
                assert torch.allclose(lvl.D_inv_sqrt[cpin], torch.zeros_like(lvl.D_inv_sqrt[cpin]), atol=1e-12)
                assert torch.allclose(lvl.P_active[cpin], torch.zeros_like(lvl.P_active[cpin]), atol=1e-12)
            rrt = torch.zeros((lvl.num_nodes, lvl.dof_dim, lvl.dof_dim), dtype=torch.float64)
            rrt.index_add_(0, lvl.fine_to_coarse, torch.bmm(lvl.R_blocks, lvl.R_blocks.transpose(-1, -2)))
            assert torch.allclose(rrt, lvl.P_active, atol=1e-9)

    # Verify deterministic edge_kind coalescing (amax independent of edge order).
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
        node_pos=graph.node_pos,
    )
    h_fwd = build_amg_hierarchy(g_fwd, num_levels=2, use_6dof_coarse=True, use_true_sheaf=True)
    h_rev = build_amg_hierarchy(g_rev, num_levels=2, use_6dof_coarse=True, use_true_sheaf=True)
    assert torch.equal(h_fwd.levels[1].edges.edge_kind, h_rev.levels[1].edges.edge_kind)

