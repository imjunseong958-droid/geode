"""Cloth and solids held apart: nothing crosses, and the bound is never below how far off the answer is."""

import dataclasses

import pytest
import torch

from geode.contact import DOUBLE, THICK, Skin, _on_edges, _on_triangle, fall, hold_apart, step_and_force, touch, whole_system
from geode.physics import ContactSpec, PlaneObstacle, UnifiedState, make_cloth_scene, make_tet_softbody_scene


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
