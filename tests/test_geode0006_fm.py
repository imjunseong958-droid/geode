"""GEODE 0006 Foundation Accelerator tests: whitening, DEC/Hodge-HX, Transolver-3, BNN deflation, scaling, OOD, & .kmdl."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import torch

from geode.closure import MoriZwanzigClosure
from geode.fm import (
    AmortizedDeflationCache,
    BnnDeflatedOperator,
    DeflationBasis,
    GeodeFM,
    HiptmairXuPreconditioner,
    WhitenedOperator,
    axiom_mask_to_prompt,
    build_grid_complex_2d,
    build_grid_complex_3d,
    certified_deflated_pcg,
    deflation_training_loss,
    extract_dimensionless_node_features,
    generate_axiom_problem,
    generate_multi_axiom_dataset,
)
from geode.fm.train import ALL_8_AXIOMS, evaluate_fm_problems, train_geode_fm
from geode.kmdl import export_geode_to_kmdl, verify_and_read_kmdl
from geode.model import GeodeSolver
from geode.physics import make_cloth_scene
from geode.sheaf import build_amg_hierarchy
from geode.spec import (
    AXIOM_DIFFUSION,
    AXIOM_ELASTICITY,
    AXIOM_MAXWELL,
    AXIOM_POISSON,
    GEODE_FM_NODE_FEATURES,
    GEODE_MODEL_VERSION,
    GeodeConfig,
    GeodeFMConfig,
    MoriZwanzigConfig,
)


@pytest.fixture(autouse=True)
def _t4_magma_guard(monkeypatch):
    """Forbid `cholesky_solve` / `cholesky_inverse` so GEODE 0006 never trips CUDA Turing sm_75 MAGMA bugs."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("Use torch.linalg.solve_triangular (never MAGMA cholesky_solve)")

    monkeypatch.setattr(torch, "cholesky_solve", refuse)
    monkeypatch.setattr(torch, "cholesky_inverse", refuse)


def test_dimensionless_whitening_is_scale_invariant():
    prob = generate_axiom_problem(AXIOM_POISSON, grid_n=8, seed=1)
    K0 = prob.whitened.K_raw
    f0 = extract_dimensionless_node_features(prob.whitened, prob.coords, prob.free_mask, prob.cochain_grade)
    assert f0.shape == (prob.whitened.n, GEODE_FM_NODE_FEATURES)
    # Unit diagonal on K_tilde
    kt_diag = prob.whitened.K_tilde.to_dense().diagonal()
    assert torch.allclose(kt_diag, torch.ones_like(kt_diag), atol=1e-12)

    # Rescaling K by 1e-5 .. 1e+7 must leave K_tilde and node features bit-consistent
    for scale in (1e-5, 1e+7):
        K_sc = torch.sparse_coo_tensor(K0.indices(), K0.values() * scale, K0.shape).coalesce()
        w_sc = WhitenedOperator.from_matrix(K_sc)
        assert torch.allclose(w_sc.K_tilde.to_dense(), prob.whitened.K_tilde.to_dense(), atol=1e-12)
        f_sc = extract_dimensionless_node_features(w_sc, prob.coords, prob.free_mask, prob.cochain_grade)
        assert torch.allclose(f_sc, f0, atol=1e-6)


def test_exterior_de_rham_exactness_and_hodge_maxwell_speedup():
    c2 = build_grid_complex_2d(8, 6, h=0.25)
    e01_2d, e12_2d = c2.verify_de_rham_exactness()
    assert e01_2d == 0.0 and e12_2d == 0.0

    c3 = build_grid_complex_3d(3, 4, 3, h=0.5)
    e01_3d, e12_3d = c3.verify_de_rham_exactness()
    assert e01_3d == 0.0 and e12_3d == 0.0

    # OOD low-frequency curl-curl Maxwell: Hiptmair-Xu must be strictly SPD and >= 3x faster than Jacobi PCG
    prob = generate_axiom_problem(AXIOM_MAXWELL, grid_n=12, seed=3, ood=True)
    assert prob.d0 is not None
    hx = HiptmairXuPreconditioner(prob.whitened, prob.d0)

    torch.manual_seed(0)
    x = torch.randn(prob.whitened.n, dtype=torch.float64)
    y = torch.randn(prob.whitened.n, dtype=torch.float64)
    bx, by = hx(x), hx(y)
    assert float((x @ by - bx @ y).abs()) < 1e-10 * float(x.norm() * by.norm())
    assert float(x @ bx) > 0.0

    jac = certified_deflated_pcg(prob.whitened, prob.rhs, precond_whitened=None, tol=1e-6, max_iters=800)
    hodge = certified_deflated_pcg(prob.whitened, prob.rhs, precond_whitened=hx, tol=1e-6, max_iters=800)
    assert hodge.converged and hodge.rel_residual <= 1e-6
    assert jac.iters >= 3 * hodge.iters


def test_transolver3_tiled_matches_untiled_and_all_8_axioms():
    torch.manual_seed(42)
    cfg = GeodeFMConfig(d_model=32, num_layers=2, num_heads=4, num_tokens=8, rank=6, tile_size=17)
    model = GeodeFM(cfg).eval()
    x = torch.randn(2, 65, cfg.in_features)
    masks = torch.tensor([AXIOM_POISSON, AXIOM_POISSON | AXIOM_DIFFUSION | AXIOM_ELASTICITY])
    with torch.no_grad():
        v_untiled = model(x, masks, tiled=False)
        v_tiled = model(x, masks, tiled=True)
    assert v_untiled.shape == (2, 65, 6)
    assert torch.allclose(v_untiled, v_tiled, atol=1e-5, rtol=1e-5)

    # All 8 canonical axioms generate valid SPD systems
    for ax in ALL_8_AXIOMS:
        prob = generate_axiom_problem(ax, grid_n=6, seed=7)
        prompt = axiom_mask_to_prompt(prob.axiom_mask, torch.device("cpu"), torch.float32)
        assert pytest.approx(float(prompt.norm()), rel=1e-6) == 1.0
        res = certified_deflated_pcg(prob.whitened, prob.rhs, tol=1e-6, max_iters=400)
        assert res.converged and res.rel_residual <= 1e-6


def test_bnn_deflation_spd_sheaf_synergy_and_grassmann_amortization():
    prob = generate_axiom_problem(AXIOM_ELASTICITY, grid_n=8, seed=11)
    torch.manual_seed(0)
    V_raw = torch.randn(prob.whitened.n, 8, dtype=torch.float64)
    basis = DeflationBasis.build(prob.whitened, V_theta=V_raw, V_null=prob.V_null, smooth_steps=2)
    bnn = BnnDeflatedOperator(basis)

    # Exact symmetry and positive definiteness of M_BNN^{-1}
    x = torch.randn(prob.whitened.n, dtype=torch.float64)
    y = torch.randn(prob.whitened.n, dtype=torch.float64)
    mx, my = bnn(x), bnn(y)
    assert float((x @ my - mx @ y).abs()) < 1e-10 * float(x.norm() * my.norm())
    assert float(x @ mx) > 0.0

    # Synergy with Sheaf V-cycle (`GeodeLinearOperator`) as base SPD preconditioner
    sc, st = make_cloth_scene(grid_n=5, with_sphere=False)
    graph = sc.build_sheaf_graph(st)
    hier = build_amg_hierarchy(graph, num_levels=3, adaptive_levels=True)
    sheaf_solver = GeodeSolver(GeodeConfig.nano()).eval()
    sheaf_op, _, _ = sheaf_solver.build_operator(graph, hier)
    # Build dense SPD test operator matching cloth DOFs
    n_cloth = sc.num_nodes * 3
    K_cloth = torch.eye(n_cloth, dtype=torch.float64) * 2.0
    for i in range(n_cloth - 3):
        K_cloth[i, i + 3] = K_cloth[i + 3, i] = -0.4
    w_cloth = WhitenedOperator.from_matrix(K_cloth)
    basis_c = DeflationBasis.build(w_cloth, torch.randn(n_cloth, 6, dtype=torch.float64), smooth_steps=1)

    def sheaf_precond(r_flat: Tensor) -> Tensor:
        r3 = r_flat.to(torch.float32).view(sc.num_nodes, 3)
        z3 = sheaf_op.apply_whitened(r3)
        return (z3.reshape(-1) + 0.1 * r_flat.to(torch.float32)).to(torch.float64)

    bnn_sheaf = BnnDeflatedOperator(basis_c, base_precond=sheaf_precond)
    u_a = torch.randn(n_cloth, dtype=torch.float64)
    u_b = torch.randn(n_cloth, dtype=torch.float64)
    assert float((u_a @ bnn_sheaf(u_b) - bnn_sheaf(u_a) @ u_b).abs()) < 1e-5 * float(u_a.norm() * bnn_sheaf(u_b).norm())
    assert float(u_a @ bnn_sheaf(u_a)) > 0.0

    # AmortizedDeflationCache: 1 FM eval reused across multiple RHS + IFT adjoint + small perturbation
    cache = AmortizedDeflationCache(drift_tol=0.15)
    for rhs_k in range(5):
        b = cache.get_or_build("op_A", prob.whitened, lambda: V_raw, V_null=prob.V_null)
        res = certified_deflated_pcg(prob.whitened, torch.randn_like(prob.rhs), BnnDeflatedOperator(b), tol=1e-6)
        assert res.converged and res.rel_residual <= 1e-6
    assert cache.fm_evals == 1 and cache.cache_hits == 4

    # Large operator change triggers Grassmann drift refresh
    prob_other = generate_axiom_problem(AXIOM_ELASTICITY, grid_n=8, seed=99, ood=True)
    cache.get_or_build("op_A", prob_other.whitened, lambda: V_raw, V_null=prob_other.V_null)
    assert cache.fm_evals == 2


def test_geode_fm_training_ood_certification_and_zero_shot_transfer():
    # Train compact S model on P + D + M (zero E samples!) and evaluate ID, OOD, resolution 2x, and zero-shot E
    train_ops = generate_multi_axiom_dataset(
        (AXIOM_POISSON, AXIOM_DIFFUSION, AXIOM_MAXWELL), per_axiom=4, grid_n=10, seed=0, ood=False
    )
    fm_cfg = GeodeFMConfig(d_model=24, num_layers=2, num_heads=4, num_tokens=8, rank=8, smooth_steps=2)
    model, losses = train_geode_fm(fm_cfg, train_ops, steps=60, lr=5e-3, probes_per_op=5, unroll_steps=1, seed=0)
    assert len(losses) == 60
    # Mean loss over final full pass across all 12 multi-axiom ops must drop below first pass
    assert sum(losses[-12:]) / 12.0 < sum(losses[:12]) / 12.0

    # OOD certified residual < 1e-6 and speedup > 1.15x
    eval_ood = generate_multi_axiom_dataset(
        (AXIOM_POISSON, AXIOM_DIFFUSION, AXIOM_MAXWELL), per_axiom=2, grid_n=10, seed=7000, ood=True
    )
    rep_ood = evaluate_fm_problems(model, eval_ood, tol=1e-6)
    assert rep_ood["max_certified_residual"] <= 1e-6
    assert rep_ood["mean_iter_speedup"] > 1.15

    # Zero-shot cross-axiom transfer to unseen heterogeneous Elasticity (E)
    eval_e_zs = [generate_axiom_problem(AXIOM_ELASTICITY, grid_n=10, seed=8000 + k, ood=True) for k in range(2)]
    rep_zs = evaluate_fm_problems(model, eval_e_zs, tol=1e-6)
    assert rep_zs["max_certified_residual"] <= 1e-6
    assert rep_zs["mean_iter_speedup"] > 1.10

    # Zero-shot resolution transfer: trained at 10x10 -> evaluated at 20x20 (4x DOFs)
    eval_res2x = [generate_axiom_problem(AXIOM_POISSON, grid_n=20, seed=9000 + k, ood=True) for k in range(2)]
    rep_res = evaluate_fm_problems(model, eval_res2x, tol=1e-6)
    assert rep_res["max_certified_residual"] <= 1e-6
    assert rep_res["mean_iter_speedup"] > 1.15
    assert "mean_learned_speedup_vs_v_null" in rep_res
    for stats in rep_res["per_axiom"].values():
        assert "v_null_iters" in stats and "learned_speedup_vs_v_null" in stats


def test_canonical_12ch_features_coupled_pde_3d_axioms_and_iterative_hodge():
    # 1. Canonical 12-channel contract: degenerate axis span < 1e-9 -> 0.0, median over free DOFs only
    K_small = torch.diag(torch.tensor([1.0, 2.0, 4.0, 1e8, 1e8], dtype=torch.float64))
    K_small[0, 1] = K_small[1, 0] = -0.2
    K_small[1, 2] = K_small[2, 1] = -0.4
    coords_flat = torch.tensor([[0.0, 5.0], [0.5, 5.0], [1.0, 5.0], [0.2, 5.0], [0.8, 5.0]], dtype=torch.float64)
    free_mask = torch.tensor([True, True, True, False, False])
    f_a = extract_dimensionless_node_features(WhitenedOperator.from_matrix(K_small), coords_flat, free_mask, cochain_grade=2)
    # Degenerate y-axis (span=0 < 1e-9) and zero-padded z-axis must both be identically 0.0
    assert torch.allclose(f_a[:, 1], torch.zeros(5), atol=1e-12)
    assert torch.allclose(f_a[:, 2], torch.zeros(5), atol=1e-12)
    # One-hot grade 2 at channel 10
    assert torch.allclose(f_a[:, 8:12], torch.tensor([0.0, 0.0, 1.0, 0.0]).expand(5, 4))
    # Changing pinned boundary penalties by 1e4x must NOT alter free DOFs' channel [3] median contrast!
    K_small2 = K_small.clone()
    K_small2[3, 3] = 1e12
    K_small2[4, 4] = 1e12
    f_b = extract_dimensionless_node_features(WhitenedOperator.from_matrix(K_small2), coords_flat, free_mask, cochain_grade=2)
    assert torch.allclose(f_a[:3, 3], f_b[:3, 3], atol=1e-12)

    # 2. Genuine coupled Electro-Thermal-Elastic P|D|E (0x0016): 4*n0 DOFs + non-zero P-D and D-E couplings
    pde = generate_axiom_problem(AXIOM_POISSON | AXIOM_DIFFUSION | AXIOM_ELASTICITY, grid_n=5, seed=5, ood=True)
    n0 = 6 * 6
    assert pde.whitened.n == 4 * n0
    Kd = pde.whitened.K_raw.to_dense()
    assert torch.allclose(Kd, Kd.T, atol=1e-10)
    assert float(Kd[:n0, n0 : 2 * n0].abs().max()) > 0.0  # non-zero P <-> D coupling
    assert float(Kd[n0 : 2 * n0, 2 * n0 :].abs().max()) > 0.0  # non-zero D <-> E coupling
    res_pde = certified_deflated_pcg(pde.whitened, pde.rhs, tol=1e-6, max_iters=600)
    assert res_pde.converged and res_pde.rel_residual <= 1e-6

    # 3. 3D Poisson, Diffusion, and Maxwell generators via build_grid_complex_3d
    for ax in (AXIOM_POISSON, AXIOM_DIFFUSION, AXIOM_MAXWELL):
        p3 = generate_axiom_problem(ax, grid_n=3, seed=13, ood=False, dim=3)
        assert p3.coords.shape[1] == 3
        pre3 = HiptmairXuPreconditioner(p3.whitened, p3.d0) if p3.d0 is not None else None
        res3 = certified_deflated_pcg(p3.whitened, p3.rhs, precond_whitened=pre3, tol=1e-6, max_iters=400)
        assert res3.converged and res3.rel_residual <= 1e-6

    # 4. Sparse iterative PCG fallback in HiptmairXuPreconditioner (zero to_dense() path)
    mx = generate_axiom_problem(AXIOM_MAXWELL, grid_n=10, seed=7, ood=True)
    assert mx.d0 is not None
    hx_iter = HiptmairXuPreconditioner(mx.whitened, mx.d0, force_iterative=True)
    assert hx_iter._lu is None and hx_iter._chol is None and hx_iter._a0_sp is not None
    x = torch.randn(mx.whitened.n, dtype=torch.float64)
    y = torch.randn(mx.whitened.n, dtype=torch.float64)
    bx, by = hx_iter(x), hx_iter(y)
    assert float((x @ by - bx @ y).abs()) < 1e-7 * float(x.norm() * by.norm())
    assert float(x @ bx) > 0.0
    res_jac = certified_deflated_pcg(mx.whitened, mx.rhs, precond_whitened=None, tol=1e-6, max_iters=800)
    res_hx = certified_deflated_pcg(mx.whitened, mx.rhs, precond_whitened=hx_iter, tol=1e-6, max_iters=800)
    assert res_hx.converged and res_jac.iters >= 3 * res_hx.iters


def test_geode0006_kmdl_roundtrip_pure_and_hybrid(tmp_path: Path):
    from geode.spec import GEODE_MZ_TENSOR_NAMES

    sheaf = GeodeSolver(GeodeConfig.nano()).eval()
    fm = GeodeFM(GeodeFMConfig.small()).eval()
    mz = MoriZwanzigClosure(MoriZwanzigConfig.default_closure()).eval()

    # 1. Pure GEODE 0006 capsule (solver=None -> has_sheaf="0", zero legacy Sheaf weights, fm.* + canonical 6 mz.*)
    pure_path = tmp_path / "geode0006_pure.kmdl"
    meta_pure = export_geode_to_kmdl(None, pure_path, model_id="kerf.geode.0006.pure", fm_model=fm, mz_model=mz, dtype="f16")
    man_p, ten_p, sha_p = verify_and_read_kmdl(pure_path)
    assert sha_p == meta_pure["sha256"]
    assert man_p["version"] == GEODE_MODEL_VERSION == "0006"
    assert man_p["metadata"]["has_sheaf"] == "0"
    assert man_p["metadata"]["has_fm"] == "1"
    assert man_p["metadata"]["has_mz"] == "1"
    assert not any(k.startswith("edge_mlp.") for k in ten_p)
    assert sorted(k for k in ten_p if k.startswith("mz.")) == sorted(GEODE_MZ_TENSOR_NAMES)
    assert any(k.startswith("fm.") for k in ten_p)

    # 2. Hybrid capsule with Sheaf + FM + MZ
    out_path = tmp_path / "geode0006_unified.kmdl"
    meta = export_geode_to_kmdl(sheaf, out_path, model_id="kerf.geode.0006", fm_model=fm, mz_model=mz, dtype="f16")
    manifest, tensors, sha = verify_and_read_kmdl(out_path)

    assert sha == meta["sha256"]
    assert manifest["version"] == GEODE_MODEL_VERSION == "0006"
    assert manifest["family"] == "geode"
    assert manifest["config"]["generation"] == 6
    assert manifest["config"]["fm_config"]["rank"] == 8
    assert manifest["config"]["mz_config"]["internal_dim"] == 4
    assert manifest["metadata"]["has_sheaf"] == "1"
    assert "geode_hyper" not in tensors
    assert not any(k.startswith(("mom_enc.", "mom_head.", "mem_gate.", "mem_cand.")) for k in tensors)
    assert any(k.startswith("fm.") for k in tensors)
    assert sorted(k for k in tensors if k.startswith("mz.")) == sorted(GEODE_MZ_TENSOR_NAMES)
    assert any(k.startswith("edge_mlp.") for k in tensors)
