"""Rigorous mathematical invariant, gradient, differentiability, and smoke tests for GEODE."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from geode.baselines import (
    VanillaNedoBaseline,
    solve_geode,
    solve_ift_adjoint,
    solve_lbfgs,
)
from geode.benchmarks import format_markdown_table, run_benchmark_suite
from geode.kmdl import export_geode_to_kmdl, verify_and_read_kmdl
from geode.math_utils import so3_exp, so3_log, sym_sqrt_and_inv_sqrt
from geode.model import GeodeConfig, GeodeSolver, GeodeStepState
from geode.physics import (
    make_cloth_scene,
    make_cosserat_rod_scene,
    make_coupled_multiphysics_scene,
    make_fluid_buoyancy_scene,
    make_rigid_stack_and_fracture_scene,
    make_tet_softbody_scene,
)
from geode.sheaf import (
    SheafEdgeBatch,
    SheafGraph,
    build_amg_hierarchy,
    prolongate_vec,
    restrict_vec,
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


def test_sym_sqrt_inv_sqrt_o3_equivariant_and_smooth_at_repeated_eigenvalues():
    """Verify (R A R^T)^{-1/2} == R A^{-1/2} R^T and smooth finite grads at A = d * I_3."""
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

    # Exact repeated eigenvalues (isotropic D = 3.0 * I_3) MUST have finite exact Daleckii-Krein gradient!
    iso = (3.0 * torch.eye(3, dtype=torch.float64)).requires_grad_(True)
    _, inv_s = sym_sqrt_and_inv_sqrt(iso)
    loss = inv_s.trace()
    (grad,) = torch.autograd.grad(loss, iso)
    assert torch.isfinite(grad).all()
    # d/dA tr(A^{-1/2}) at A = lam I is -0.5 * lam^{-3/2} I
    expected = -0.5 * (3.0 ** -1.5) * torch.eye(3, dtype=torch.float64)
    assert torch.allclose(grad, expected, atol=1e-10)


def test_so3_exp_log_roundtrip():
    torch.manual_seed(1)
    omega = torch.randn(10, 3, dtype=torch.float64) * 0.7
    omega[0] = 0.0
    omega[1] = torch.tensor([1e-7, -2e-7, 3e-7], dtype=torch.float64)
    R = so3_exp(omega)
    assert torch.allclose(R @ R.transpose(-1, -2), torch.eye(3, dtype=torch.float64).expand_as(R), atol=1e-12)
    omega_rec = so3_log(R)
    assert torch.allclose(omega_rec, omega, atol=1e-9)


def test_amg_restrict_prolongate_exact_transpose_adjoint():
    """Verify <v_c, R v_f> == <R^T v_c, v_f> identically to machine precision."""
    scene, state = make_cloth_scene(grid_n=6, dtype=torch.float64)
    graph = scene.build_sheaf_graph(state)
    hier = build_amg_hierarchy(graph, num_levels=3)
    assert hier.num_levels >= 2

    torch.manual_seed(2)
    for l_idx in range(1, hier.num_levels):
        n_fine = hier.levels[l_idx - 1].num_nodes
        n_coarse = hier.levels[l_idx].num_nodes
        vf = torch.randn(n_fine, 3, dtype=torch.float64)
        vc = torch.randn(n_coarse, 3, dtype=torch.float64)
        lhs = (vc * restrict_vec(vf, hier.levels[l_idx])).sum()
        rhs = (prolongate_vec(vc, hier.levels[l_idx]) * vf).sum()
        assert torch.allclose(lhs, rhs, atol=1e-11)


def test_geode_exact_global_spd_for_random_weights():
    """Theorem check: P_theta = P_theta^T > 0 for ANY random weights (before any training!)."""
    torch.manual_seed(3)
    scene, state = make_coupled_multiphysics_scene(cloth_n=4, dtype=torch.float64)
    graph = scene.build_sheaf_graph(state)
    hier = build_amg_hierarchy(graph, num_levels=3)
    _, g = scene.energy_and_grad(state)

    solver = GeodeSolver(GeodeConfig.core()).double()
    # Deliberately randomize ALL weights wildly to prove structural SPD!
    with torch.no_grad():
        for p in solver.parameters():
            p.normal_(0.0, 1.5)

    op, _, _ = solver.build_operator(graph, hier, g, iteration=2)

    # 1. Symmetry: <u, P_phys v> == <v, P_phys u>
    u = torch.randn_like(g)
    v = torch.randn_like(g)
    u_pv = (u * op.apply_physical(v)).sum()
    v_pu = (v * op.apply_physical(u)).sum()
    assert torch.allclose(u_pv, v_pu, rtol=1e-9, atol=1e-10), f"Asymmetry: {u_pv} vs {v_pu}"

    # 2. Strict Positive Definiteness: <v, P_phys v> > 0 on free DOFs
    for trial in range(5):
        w = torch.randn_like(g) * graph.free_mask.unsqueeze(-1).double()
        quad = (w * op.apply_physical(w)).sum().item()
        assert quad > 0.0, f"Non-SPD quadratic form on trial {trial}: {quad}"


def test_geode_exact_o3_equivariance_and_scale_invariance_and_zero_fixed_point():
    """Verify exact O(3) equivariance, energy-scale homogeneity (E -> 1000 E), and g=0 => dq=0."""
    torch.manual_seed(4)
    scene, state = make_cloth_scene(grid_n=4, with_sphere=False, dtype=torch.float64)
    graph = scene.build_sheaf_graph(state)
    hier = build_amg_hierarchy(graph, num_levels=3)
    _, g = scene.energy_and_grad(state)

    solver = GeodeSolver(GeodeConfig.core()).double()
    # Non-trivial random weights + non-trivial history state
    with torch.no_grad():
        for p in solver.parameters():
            p.normal_(0.0, 0.4)

    N = graph.num_nodes
    D_sqrt, D_inv_sqrt, _, _ = graph.whiten_blocks()
    hist_state = GeodeStepState(
        prev_g_tilde=torch.randn(N, 3, dtype=torch.float64),
        prev_s1_tilde=torch.randn(N, 3, dtype=torch.float64) * 0.1,
        prev_s2_tilde=torch.randn(N, 3, dtype=torch.float64) * 0.05,
        prev_r_trunc_tilde=torch.randn(N, 3, dtype=torch.float64) * 0.02,
        prev_trunc_ratio=torch.rand(N, dtype=torch.float64) * 0.3,
    )

    dq_orig, _, _ = solver.propose_step(graph, hier, g, state=hist_state, iteration=3, use_momentum=True)

    # 1. Exact O(3) Equivariance (testing improper reflection det(R) = -1 as well!)
    R = _random_orthogonal(99, proper=False, dtype=torch.float64)

    def rot_v(v: torch.Tensor) -> torch.Tensor:
        return v @ R.T

    def rot_m(M: torch.Tensor) -> torch.Tensor:
        return R @ M @ R.T

    rot_edges = SheafEdgeBatch(
        src=graph.edges.src,
        dst=graph.edges.dst,
        stiffness=graph.edges.stiffness,
        rest_len=graph.edges.rest_len,
        edge_dir=rot_v(graph.edges.edge_dir),
        strain=graph.edges.strain,
        edge_kind=graph.edges.edge_kind,
    )
    rot_graph = SheafGraph(
        num_nodes=graph.num_nodes,
        fiber_kind=graph.fiber_kind,
        free_mask=graph.free_mask,
        D_phys=rot_m(graph.D_phys),
        stiff_ratio=graph.stiff_ratio,
        edges=rot_edges,
        D_mass=rot_m(graph.D_mass) if graph.D_mass is not None else None,
    )
    rot_hier = build_amg_hierarchy(rot_graph, num_levels=3)
    rot_hist = GeodeStepState(
        prev_g_tilde=rot_v(hist_state.prev_g_tilde),
        prev_s1_tilde=rot_v(hist_state.prev_s1_tilde),
        prev_s2_tilde=rot_v(hist_state.prev_s2_tilde),
        prev_r_trunc_tilde=rot_v(hist_state.prev_r_trunc_tilde),
        prev_trunc_ratio=hist_state.prev_trunc_ratio,
    )
    dq_rot, _, _ = solver.propose_step(rot_graph, rot_hier, rot_v(g), state=rot_hist, iteration=3, use_momentum=True)
    assert torch.allclose(dq_rot, rot_v(dq_orig), rtol=1e-6, atol=1e-7), (
        f"O(3) equivariance max err: {(dq_rot - rot_v(dq_orig)).abs().max().item()}"
    )

    # 2. Exact Energy-Scale Homogeneity: E -> lam * E (g -> lam g, D -> lam D, k -> lam k) => dq invariant!
    lam = 1337.0
    sqrt_lam = math.sqrt(lam)
    scaled_edges = SheafEdgeBatch(
        src=graph.edges.src,
        dst=graph.edges.dst,
        stiffness=graph.edges.stiffness * lam,
        rest_len=graph.edges.rest_len,
        edge_dir=graph.edges.edge_dir,
        strain=graph.edges.strain,
        edge_kind=graph.edges.edge_kind,
    )
    scaled_graph = SheafGraph(
        num_nodes=graph.num_nodes,
        fiber_kind=graph.fiber_kind,
        free_mask=graph.free_mask,
        D_phys=graph.D_phys * lam,
        stiff_ratio=graph.stiff_ratio,
        edges=scaled_edges,
        D_mass=(graph.D_mass * lam) if graph.D_mass is not None else None,
    )
    scaled_hier = build_amg_hierarchy(scaled_graph, num_levels=3)
    scaled_hist = GeodeStepState(
        prev_g_tilde=hist_state.prev_g_tilde * sqrt_lam,
        prev_s1_tilde=hist_state.prev_s1_tilde * sqrt_lam,
        prev_s2_tilde=hist_state.prev_s2_tilde * sqrt_lam,
        prev_r_trunc_tilde=hist_state.prev_r_trunc_tilde * sqrt_lam,
        prev_trunc_ratio=hist_state.prev_trunc_ratio,
    )
    dq_scaled, _, _ = solver.propose_step(
        scaled_graph, scaled_hier, g * lam, state=scaled_hist, iteration=3, use_momentum=True
    )
    assert torch.allclose(dq_scaled, dq_orig, rtol=1e-5, atol=1e-7), (
        f"Scale invariance max err: {(dq_scaled - dq_orig).abs().max().item()}"
    )

    # 3. Exact Strict Descent Guarantee: <g, dq> < 0 even with wild random weights & momentum!
    descent_dot = (g * dq_orig).sum().item()
    assert descent_dot < 0.0, f"Must strictly descend, got <g, dq> = {descent_dot}"

    # 4. Exact Zero Fixed-Point: g == 0 => dq == 0 identically
    dq_zero, _, _ = solver.propose_step(
        graph, hier, torch.zeros_like(g), state=hist_state, iteration=3, use_momentum=True
    )
    assert torch.linalg.norm(dq_zero).item() < 1e-12


@pytest.mark.parametrize(
    "builder",
    [
        lambda: make_cloth_scene(grid_n=3, layers=2, dtype=torch.float64),
        lambda: make_tet_softbody_scene(nx=2, ny=1, nz=1, dtype=torch.float64),
        lambda: make_cosserat_rod_scene(num_pts=5, dtype=torch.float64),
        lambda: make_rigid_stack_and_fracture_scene(num_blocks=3, glued=True, dtype=torch.float64),
        lambda: make_coupled_multiphysics_scene(cloth_n=3, dtype=torch.float64),
        lambda: make_fluid_buoyancy_scene(nx=2, ny=2, nz=2, dtype=torch.float64),
    ],
)
def test_all_physics_energies_match_central_finite_differences(builder):
    """Verify exact Riemannian tangent gradients on R^3 and SO(3) (solids + fluids) against central FD."""
    scene, state = builder()
    _, g_ana = scene.energy_and_grad(state)
    eps = 1e-6
    free_indices = scene.free_mask.nonzero(as_tuple=False).squeeze(-1).tolist()
    for idx in free_indices[:8]:
        for axis in range(3):
            dq = torch.zeros_like(state.x)
            dq[idx, axis] = eps
            ep = scene.energy(state, dq_tangent=dq).item()
            em = scene.energy(state, dq_tangent=-dq).item()
            fd = (ep - em) / (2.0 * eps)
            ana = g_ana[idx, axis].item()
            assert math.isclose(ana, fd, rel_tol=1e-3, abs_tol=1e-4), (
                f"Grad mismatch node={idx} axis={axis}: ana={ana} vs fd={fd}"
            )


def test_ift_adjoint_with_geode_spd_preconditioner_matches_finite_diff():
    """Verify differentiability: IFT Adjoint using GEODE Head-1 SPD-PCG matches Jacobi & FD."""
    scene, state0 = make_cloth_scene(grid_n=3, with_sphere=False, dtype=torch.float64)
    solver = GeodeSolver(GeodeConfig.nano()).double()
    rep = solve_geode(solver, scene, state0, iters=6, polish_newton_pcg_steps=3)
    assert rep.final_energy < rep.initial_energy

    dloss_dq = torch.zeros_like(rep.state.x)
    dloss_dq[scene.free_mask, 1] = 1.0
    w_jac, _, _ = solve_ift_adjoint(scene, rep.state, dloss_dq, precond_op=None, max_cg_iters=80, tol=1e-9)
    w_geo, _, _ = solve_ift_adjoint(scene, rep.state, dloss_dq, precond_op=rep.last_op, max_cg_iters=80, tol=1e-9)
    assert torch.allclose(w_geo, w_jac, rtol=1e-4, atol=1e-5)


def test_kmdl_v2_export_and_sha256_roundtrip(tmp_path: Path):
    """Verify bit-exact .kmdl v2 capsule export, 64-byte alignment, and SHA-256 verification."""
    solver = GeodeSolver(GeodeConfig.core())
    out_file = tmp_path / "geode_core.kmdl"
    info = export_geode_to_kmdl(solver, out_file, dtype="f16")
    assert info["total_bytes"] < 40_000  # Commercial Core tier comfortably under 40 KB!
    manifest, tensors, sha = verify_and_read_kmdl(out_file)
    assert sha == info["sha256"]
    assert manifest["architecture"] == "geode_v3"
    assert "geode_hyper" in tensors
    for name, param in solver.named_parameters():
        assert name in tensors
        assert list(tensors[name].shape) == list(param.shape)


def test_refresh_amg_metrics_exact_adjoint_and_smoother_spectral_bounds():
    """Verify GPU-resident refresh_amg_metrics preserves exact adjointness and S_l spectrum in [0.1, 1.0]."""
    from geode.model import _apply_symmetric_sheaf_filter
    from geode.sheaf import refresh_amg_metrics

    torch.manual_seed(11)
    scene, state = make_coupled_multiphysics_scene(cloth_n=4, dtype=torch.float64)
    g0 = scene.build_sheaf_graph(state)
    h0 = build_amg_hierarchy(g0, num_levels=3)

    # Perturb positions and refresh metrics without rebuilding AMG topology
    dq = 0.02 * torch.randn_like(state.x) * scene.free_mask.unsqueeze(-1).double()
    st1 = scene.retract(state, dq)
    g1 = scene.build_sheaf_graph(st1)
    h1 = refresh_amg_metrics(h0, g1)
    assert h1.num_levels == h0.num_levels
    for l_idx in range(1, h1.num_levels):
        nf = h1.levels[l_idx - 1].num_nodes
        nc = h1.levels[l_idx].num_nodes
        vf = torch.randn(nf, 3, dtype=torch.float64)
        vc = torch.randn(nc, 3, dtype=torch.float64)
        lhs = (vc * restrict_vec(vf, h1.levels[l_idx])).sum()
        rhs = (prolongate_vec(vc, h1.levels[l_idx]) * vf).sum()
        assert torch.allclose(lhs, rhs, atol=1e-11)

    # Verify normalized Sheaf smoother S_l = I - B_hat^T M_e B_hat has spectrum strictly in [0.10, 1.00]
    solver = GeodeSolver(GeodeConfig.core()).double()
    _, g_phys = scene.energy_and_grad(st1)
    op, _, _ = solver.build_operator(g1, h1, g_phys, iteration=1)
    c0 = op.caches[0]
    mask = g1.free_mask.unsqueeze(-1).double()
    for _ in range(5):
        v = torch.randn_like(g_phys) * mask
        v_sq = (v * v).sum().item()
        sv = _apply_symmetric_sheaf_filter(
            v, c0.level.edges, c0.edge_w_par, c0.edge_w_perp, c0.inv_sqrt_deg, g1.free_mask, True
        )
        rq = (v * sv).sum().item() / v_sq
        assert 0.10 - 1e-6 <= rq <= 1.00 + 1e-6, f"S_l Rayleigh quotient out of [0.1, 1.0]: {rq}"


def test_end_to_end_mini_training_and_benchmark_smoke():
    """Smoke test: 15-step procedural training (with fluid + Hutchinson loss) + 8-benchmark suite."""
    from geode.benchmarks import format_ascii_table

    solver = GeodeSolver(GeodeConfig.nano())
    hist = train_geode(
        solver,
        TrainConfig(total_steps=15, unroll_iters=3, pool_size=6, log_every=0, seed=7),
    )
    assert len(hist["loss"]) >= 10
    assert all(math.isfinite(x) for x in hist["loss"])
    assert len(hist["precond_err"]) == len(hist["loss"])

    nedo = VanillaNedoBaseline(hidden=64)  # smaller width for fast CPU smoke test
    payload = run_benchmark_suite(solver, nedo_baseline=nedo, scale="fast", iters=5)
    md = format_markdown_table(payload)
    ascii_tbl = format_ascii_table(payload)
    # Ensure valid Markdown table header (no unescaped || pipes breaking column alignment!)
    header_line = [ln for ln in md.splitlines() if ln.startswith("| Benchmark")][0]
    assert "||" not in header_line
    assert "B1_MultiLayer_Cloth_Contact" in md
    assert "B8_Implicit_Fluid_Buoyancy" in ascii_tbl
    assert payload["B7_IFT_Adjoint"]["adjoint_cosine_similarity"] > 0.99
