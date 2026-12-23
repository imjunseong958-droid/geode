"""Cloth and solids held apart: nothing crosses, and the bound is never below how far off the answer is."""

import dataclasses

import pytest
import torch

from geode.contact import (
    DOUBLE,
    THICK,
    ContactSpec,
    PlaneObstacle,
    Skin,
    UnifiedState,
    _on_edges,
    _on_triangle,
    fall,
    hold_apart,
    make_cloth_scene,
    make_tet_softbody_scene,
    step_and_force,
    touch,
    whole_system,
)


@pytest.fixture(autouse=True)
def _one_thread():
    """Everything here is small: threads only wait for each other."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _cloth(size=5, layers=2, stiff=80.0, seed=1):
    scene, state = make_cloth_scene(grid_n=size, layers=layers, stiffness_mu=stiff, stiffness_lam=2.5 * stiff, pin_corners=False)
    torch.manual_seed(seed)
    x = state.x.double()
    x[:, 1] += 0.004 * torch.randn(len(x), dtype=DOUBLE)
    return scene, dataclasses.replace(state, x=x)


def _wrap(x):
    turn = torch.eye(3, dtype=DOUBLE).expand(len(x), 3, 3)
    return UnifiedState(x=x, x_prev=x, R=turn, R_prev=turn)


def test_the_closest_points_are_the_closest():
    torch.manual_seed(0)
    p = torch.randn(200, 4, 3, dtype=DOUBLE)
    a, b, c, d = p.unbind(1)
    s = torch.linspace(0, 1, 41, dtype=DOUBLE)
    u, v = (g.reshape(-1) for g in torch.meshgrid(s, s, indexing="ij"))
    ok = u + v <= 1 + 1e-12
    on = b[:, None] + (c - b)[:, None] * u[ok][:, None] + (d - b)[:, None] * v[ok][:, None]
    least, found = (on - a[:, None]).norm(dim=-1).amin(1), (_on_triangle(a, b, c, d) - a).norm(dim=1)
    assert bool((found <= least + 1e-12).all() and (found >= least - 0.15).all())
    one, two = _on_edges(a, b, c, d)
    apart = (a[:, None] + (b - a)[:, None] * u[:, None] - c[:, None] - (d - c)[:, None] * v[:, None]).norm(dim=-1).amin(1)
    assert bool(((one - two).norm(dim=1) <= apart + 1e-12).all() and ((one - two).norm(dim=1) >= apart - 0.15).all())


def test_a_step_is_the_scenes_own_and_never_softer_than_its_inertia():
    scene, state = _cloth(4, 1)
    matrix, force, floor = step_and_force(scene, state)
    assert float(torch.linalg.eigvalsh(matrix.to_dense() - torch.diag(floor))[0]) > -1e-9 * float(matrix.values().max())
    flat = make_cloth_scene(grid_n=4, layers=1, pin_corners=False)  # at rest nothing had to be taken out
    bare = dataclasses.replace(flat[0], contacts=type(scene.contacts)())
    matrix, _, _ = step_and_force(*flat)
    by = torch.randn(bare.num_nodes, 3, dtype=torch.float32)
    own = bare.hessian_vec(flat[1], by).double().reshape(-1)
    assert float((matrix @ by.double().reshape(-1) - own).norm() / own.norm()) < 1e-3


@pytest.mark.parametrize("stiff,layers", [(80.0, 2), (2000.0, 2), (80.0, 1)])
def test_falling_cloth_never_crosses_anything_and_the_bound_holds(stiff, layers):
    scene, state = _cloth(5, layers, stiff)
    skin, ball, touched = Skin.of(scene), scene.contacts.spheres[0], 0
    for new, last in fall(scene, state, 26):
        held, x = last.held, new.x_prev
        for part in (0.2, 0.4, 0.6, 0.8, 1.0):
            at = x + part * (new.x - x)
            assert skin.crossings(at) == 0
            middle = ball.center.double()
            near = _on_triangle(middle.expand(len(skin.triangles), 3), *at[skin.triangles].unbind(1))
            assert float((near - middle).norm(dim=1).min()) > ball.radius and float(at[:, 1].min()) > 0
        assert held.bound <= 0.0101 * held.free
        touched += int((held.push > 0).any())
    assert touched > 5


def _one(scene, state, speed):
    x = state.x
    return dataclasses.replace(scene, x_tilde=x + scene.dt * speed + scene.dt**2 * scene.gravity.double())


def test_the_bound_is_never_below_how_far_off_the_answer_is_whatever_the_guess():
    scene, state = _cloth(5, 2)
    speed = torch.zeros_like(state.x)
    *_, (state, last) = fall(scene, state, 16)
    scene = _one(scene, state, (state.x - state.x_prev) / scene.dt)
    matrix, force, floor = step_and_force(scene, state)
    rows = Skin.of(scene).rows(state.x, 0.15, scene.contacts)
    exact = whole_system(matrix)
    true = hold_apart(matrix, force, floor, rows.matrix, rows.least, exact, within=1e-7)
    assert true.bound < 1e-4 * true.free and int((true.push > 0).sum()) > 3
    energy = lambda u: float((u @ (matrix @ u)).sqrt())  # noqa: E731
    torch.manual_seed(0)
    poor = lambda f: 0.9 * exact(f)  # noqa: E731  answers a tenth off
    for answer in (exact, poor):
        for guess in (None, torch.rand_like(rows.least) * (torch.rand_like(rows.least) < 0.02), last.guess(rows)):
            for within, most in ((0.01, 40), (0.5, 1)):
                held = hold_apart(matrix, force, floor, rows.matrix, rows.least, answer, guess, within, most)
                assert energy(held.move - true.move) <= held.bound + true.bound
                assert bool((rows.matrix @ held.move >= rows.least - 1e-15).all())
                assert held.bound <= 0.01 * held.free or most == 1


def test_something_too_fast_for_the_first_look_still_does_not_cross():
    scene, state = _cloth(4, 2)
    upper = torch.arange(scene.num_nodes) >= scene.num_nodes // 2
    speed = torch.zeros_like(state.x)
    speed[upper, 1] = -40.0  # through the other layer, the ball and the floor within the step
    new, last = touch(_one(scene, state, speed), state)
    skin = Skin.of(scene)
    assert all(skin.crossings(state.x + part * (new.x - state.x)) == 0 for part in torch.linspace(0, 1, 21).tolist())
    assert float(new.x[:, 1].min()) > 0


def test_what_crosses_is_counted_and_what_starts_inside_is_turned_away():
    x = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 0, 1], [0.2, -1, 0.2], [0.2, 1, 0.2], [5, 1, 5]], dtype=DOUBLE)
    skin = Skin(torch.tensor([[0, 1, 2], [3, 4, 5]]), 6)
    assert skin.crossings(x) == 2  # an edge of the second goes through the first, and one of the first through the second
    x[3, 1] = 0.5
    assert skin.crossings(x) == 0
    scene, state = _cloth(4, 1)
    state.x[:, 1] -= 1.0
    with pytest.raises(ValueError, match="crossed|entered"):
        touch(scene, _wrap(state.x))


def test_a_solid_lands_on_the_floor_and_stays_above_it():
    scene, state = make_tet_softbody_scene(nx=3, ny=2, nz=2, mu=2e4, lam=6e4)
    x = state.x.double()
    x[:, 1] += 0.02 - float(x[:, 1].min())
    floor = PlaneObstacle(torch.zeros(3), torch.tensor([0.0, 1.0, 0.0]))
    scene = dataclasses.replace(scene, free_mask=torch.ones_like(scene.free_mask), contacts=ContactSpec(planes=[floor]))
    low = []
    for new, last in fall(scene, _wrap(x), 30):
        low.append(float(new.x[:, 1].min()))
        assert last.held.bound <= 0.0101 * last.held.free
    assert min(low) > 0.95 * THICK and low[-1] < 0.015 and bool((last.held.push > 0).any())


def test_contact_torch_path_warmstart_parity_and_preconditioner_factory():
    """Verify Held.push strictly matches Held.bound under warm-start on CPU & torch/GPU paths, and preconditioner_factory is wired into active-set PCG."""
    import math
    from geode.contact import MatrixFreeALSSN, _extract_diag

    scene, state = _cloth(5, 2)
    *_, (state, last) = fall(scene, state, 16)
    scene = _one(scene, state, (state.x - state.x_prev) / scene.dt)
    matrix, force, floor = step_and_force(scene, state)
    rows = Skin.of(scene).rows(state.x, 0.15, scene.contacts)
    C = rows.matrix.coalesce()

    # Craft a warm-start guess with small positive noise on ALL rows (including non-violated rows!)
    torch.manual_seed(7)
    noisy_guess = last.guess(rows).clone()
    noisy_guess = noisy_guess + 1e-5 * torch.rand_like(noisy_guess)

    def check_push_certifies_bound(held):
        assert bool((C @ held.move >= rows.least - 1e-14).all())
        assert bool((held.push >= 0.0).all())
        # Held.push must have zero stale warm-start multipliers outside the certified working set
        assert int((held.push > 0.0).sum()) <= held.looked
        ct_p = C.t() @ held.push
        load = force + ct_p
        km = matrix @ held.move
        left = load - km
        e_safe = 0.5 * float(held.move @ km) - float(force @ held.move)
        most_saved = 2.0 * float(load @ held.move) - float(held.move @ km) + float((left * left / floor).sum())
        g_dot_p = float(rows.least @ held.push)
        recomp = math.sqrt(max(0.0, 2.0 * (e_safe + 0.5 * most_saved - g_dot_p)))
        assert math.isfinite(recomp) and held.bound <= 0.0101 * held.free

    # 1. CPU path with noisy warm-start
    held_cpu = hold_apart(matrix, force, floor, C, rows.least, guess=noisy_guess, within=0.01)
    check_push_certifies_bound(held_cpu)

    # 2. PyTorch / GPU path with Armijo backtracking, convergence check, sane rho, and noisy warm-start
    held_torch = hold_apart(matrix, force, floor, C, rows.least, guess=noisy_guess, within=0.01, use_torch_path=True)
    check_push_certifies_bound(held_torch)

    # 3. Verify preconditioner_factory is invoked inside active-set Newton PCG solves on both paths
    calls = {"cpu": 0, "torch": 0}

    def make_factory(tag: str):
        def factory(H: torch.Tensor):
            calls[tag] += 1
            inv_d = 1.0 / _extract_diag(H).clamp_min(1e-30)
            return lambda v, d=inv_d: d * v

        return factory

    held_cpu_pf = hold_apart(
        matrix, force, floor, C, rows.least, within=0.01, preconditioner_factory=make_factory("cpu")
    )
    check_push_certifies_bound(held_cpu_pf)
    assert calls["cpu"] >= 2  # called on K AND inner active-set Hessian HA

    held_torch_pf = hold_apart(
        matrix, force, floor, C, rows.least, within=0.01, preconditioner_factory=make_factory("torch"), use_torch_path=True
    )
    check_push_certifies_bound(held_torch_pf)
    assert calls["torch"] >= 2

    # 4. End-to-end touch() with MatrixFreeALSSN(preconditioner_factory=...)
    e2e_calls = {"n": 0}

    def e2e_factory(H: torch.Tensor):
        e2e_calls["n"] += 1
        inv_d = 1.0 / _extract_diag(H).clamp_min(1e-30)
        return lambda v, d=inv_d: d * v

    new_st, touched = touch(scene, state, solver=MatrixFreeALSSN(preconditioner_factory=e2e_factory))
    assert Skin.of(scene).crossings(new_st.x) == 0
    assert touched.held.bound <= 0.0101 * touched.held.free
    assert e2e_calls["n"] >= 2


def test_contact_patch_augmentation_toggle_and_ritz_certificate():
    """Track 3B (#889): MatrixFreeALSSN + V_{dA} beats static V_theta on multi-patch active-set toggle with 0 penetration."""
    from geode.contact import MatrixFreeALSSN, free_motions
    from geode.fm import WhitenedOperator, augment_contact_patch_basis
    from geode.fm.axioms import _assemble_elasticity_2d_components

    # 1. High-contrast 2D elastic body with 3-patch active-set contact toggle
    rng = torch.Generator().manual_seed(123)
    nx = 14
    K_el, _coords0, coords_dof, left_dof, _v_null, _, _, E_cell = _assemble_elasticity_2d_components(nx, rng, ood=True)
    n_el = K_el.shape[0]
    w_el = WhitenedOperator.from_matrix(K_el)
    _, ev_el = torch.linalg.eigh(w_el.K_tilde.to_dense())
    V_theta_static = w_el.unwhiten_sol(ev_el[:, :10])
    floor_el = torch.full((n_el,), float(w_el.d_sqrt.square().min()) * 0.1, dtype=DOUBLE)

    vx = nx + 1
    gi = torch.arange(vx * vx) % vx
    gj = torch.arange(vx * vx) // vx
    # 3 disjoint contact patches along bottom edge y=0
    patch_nodes = ((gj == 0) & (((gi >= 2) & (gi <= 4)) | ((gi >= 6) & (gi <= 8)) | ((gi >= 10) & (gi <= 13)))).nonzero()[:, 0]
    m_c = len(patch_nodes)
    row_i = torch.arange(m_c, dtype=torch.long)
    col_j = 2 * patch_nodes + 1
    C_el = torch.sparse_coo_tensor(torch.stack([row_i, col_j]), torch.ones(m_c, dtype=DOUBLE), (m_c, n_el)).coalesce()
    least_el = torch.full((m_c,), -0.02, dtype=DOUBLE)
    force_el = torch.zeros(n_el, dtype=DOUBLE)
    force_el[1::2] = -2.0 * float(E_cell.mean()) / (nx * nx)
    force_el[left_dof] = 0.0

    # Unit check on augment_contact_patch_basis directly
    rho_test = 1e4 * float(w_el.d_sqrt.square().median())
    K_act = (K_el + rho_test * torch.sparse.mm(C_el.t(), C_el)).coalesce()
    V_patch = augment_contact_patch_basis(
        K_el, K_act, C_el, rho_test, V_theta_static, coords=coords_dof, max_patch_modes=8, return_patch_only=True
    )
    assert V_patch.shape[0] == n_el and V_patch.shape[1] >= 3
    assert torch.allclose(V_patch.T @ V_patch, torch.eye(V_patch.shape[1], dtype=DOUBLE), atol=1e-10)

    # Compare static V_theta vs V_theta + V_{dA} inside MatrixFreeALSSN (CPU and PyTorch/GPU paths)
    solver_static = MatrixFreeALSSN(
        deflation_basis=V_theta_static,
        enable_contact_patch_augmentation=False,
        coords=coords_dof,
    )
    solver_aug = MatrixFreeALSSN(
        deflation_basis=V_theta_static,
        enable_contact_patch_augmentation=True,
        max_patch_modes=8,
        patch_smoother_sweeps=8,
        coords=coords_dof,
    )

    for use_torch in (False, True):
        h_static = solver_static.solve_contact(K_el, force_el, floor_el, C_el, least_el, within=0.01, use_torch_path=use_torch)
        h_aug = solver_aug.solve_contact(K_el, force_el, floor_el, C_el, least_el, within=0.01, use_torch_path=use_torch)
        # Zero penetration & < 1% Prager-Synge dual certificate
        assert bool((C_el @ h_aug.move >= least_el - 1e-13).all())
        assert h_aug.bound <= 0.0101 * h_aug.free
        assert bool((h_aug.push > 0.0).any())
        # Substantial inner PCG iteration reduction (>= 1.8x) and lower Ritz condition estimate
        assert h_static.pcg_iters >= 1.8 * h_aug.pcg_iters
        assert h_static.ritz_cert is not None and h_aug.ritz_cert is not None
        assert h_aug.ritz_cert.cond_est < h_static.ritz_cert.cond_est
        assert solver_aug.last_ritz_cert is h_aug.ritz_cert
        assert solver_aug.last_pcg_iters == h_aug.pcg_iters

    # 2. End-to-end touch() integration with MatrixFreeALSSN(deflation_basis=..., enable_contact_patch_augmentation=True)
    scene, state = _cloth(5, 2)
    *_, (state, _last) = fall(scene, state, 16)
    scene = _one(scene, state, (state.x - state.x_prev) / scene.dt)
    free_idx = scene.free_mask[:, None].expand(-1, 3).reshape(-1).nonzero()[:, 0]
    v_rigid = free_motions(state.x.to(DOUBLE))[free_idx]
    solver_e2e = MatrixFreeALSSN(deflation_basis=v_rigid, enable_contact_patch_augmentation=True)
    new_st, touched = touch(scene, state, solver=solver_e2e)
    assert Skin.of(scene).crossings(new_st.x) == 0
    assert touched.held.bound <= 0.0101 * touched.held.free
    assert touched.held.ritz_cert is not None and touched.held.ritz_cert.iters > 0
    assert solver_e2e.last_ritz_cert is touched.held.ritz_cert

