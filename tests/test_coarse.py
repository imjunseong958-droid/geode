"""GEODE 0005: that its cells obey mechanics, its solvers agree, its gradients are true, and that it learns."""

from __future__ import annotations

import ast
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from geode.coarse.bench import bench_table, growth, run_bench, seconds_at
from geode.coarse.classical import block_stiffness, classical_energy, plain_part
from geode.coarse.elements import BoxMesh, Energy, isotropic, strain_pairs
from geode.coarse.gauge import Gauge, gauge_table, merge_reports, read_line
from geode.coarse.maker import CoarseConfig, CoarseMaker, load_maker, save_maker
from geode.coarse.measure import aspects, spread, statics
from geode.coarse.solve import CycleSteps, DenseSteps, Inertia, Nested, equilibrium, nudge, pull_back, solve_with
from geode.coarse.speed import run_speed, scaling, speed_table
from geode.coarse.train import TrainConfig, learn, run
from geode.coarse.truth import FAMILIES, Bodies, all_turns, gather_bodies, held_by_one_face, simulate, small_moves


@pytest.fixture(autouse=True)
def _seeded() -> None:
    torch.manual_seed(0)


@pytest.fixture(autouse=True)
def _nothing_a_t4_lacks(monkeypatch) -> None:
    """For a batch these go to MAGMA, without kernels for a T4 on Kaggle. A CPU does not mind; the tests must."""

    def refuse(*args, **kwargs):
        raise AssertionError("use geode.coarse.solve.solve_with")

    for name in ("cholesky_solve", "cholesky_inverse"):
        monkeypatch.setattr(torch, name, refuse)


def _any_energy(mesh: BoxMesh, count: int) -> Energy:
    at, v = (count, mesh.cells, mesh.corners), len(strain_pairs(mesh.dim))
    new = dict(dtype=torch.float64)
    return Energy(0.5 + torch.rand(at, **new), torch.rand(at, **new), torch.randn(at + (v, v), **new).triu(),
                  torch.rand(at + (3,), **new), 2 * torch.randn(at + (3, v), **new))  # fmt: skip


def _held(mesh: BoxMesh, count: int) -> torch.Tensor:
    nodes = held_by_one_face(mesh, count)
    return nodes[..., None].expand(nodes.shape + (mesh.dim,)).flatten(1)


@pytest.fixture(scope="module")
def flat_bodies() -> Bodies:
    return gather_bodies(5, FAMILIES["same"], 24, 2, 4, 4)[0]


@pytest.mark.parametrize("shape", [(3, 4), (2, 3, 2)])
def test_force_and_stiffness_are_the_slopes_of_the_energy(shape):
    mesh = BoxMesh(shape, 0.25)
    e = _any_energy(mesh, 2)
    u, v, h = 0.02 * torch.randn(2, mesh.dofs, dtype=torch.float64), torch.randn(2, mesh.dofs, dtype=torch.float64), 1e-6
    force, cells = mesh.force_and_stiffness(u, e)
    assert torch.allclose((mesh.energy(u + h * v, e) - mesh.energy(u - h * v, e)) / (2 * h), (force * v).sum(1), rtol=1e-6)
    change = (mesh.force_and_stiffness(u + h * v, e, False)[0] - mesh.force_and_stiffness(u - h * v, e, False)[0]) / (2 * h)
    assert torch.allclose(change, (mesh.assemble(cells) @ v[..., None])[..., 0], atol=1e-6 * float(change.abs().max()))
    assert torch.allclose(cells, cells.transpose(-1, -2), atol=1e-12)


@pytest.mark.parametrize("dim", [2, 3])
def test_a_body_moved_and_turned_whole_holds_no_energy(dim):
    mesh = BoxMesh((2,) * dim, 0.5)
    turn = torch.linalg.qr(torch.randn(dim, dim, dtype=torch.float64))[0]
    turn[:, 0] *= torch.sign(torch.linalg.det(turn))
    place = torch.stack(torch.meshgrid(*[torch.arange(3, dtype=torch.float64) / 2] * dim, indexing="ij"), -1).reshape(-1, dim)
    u = (place @ turn.T + 0.3 - place).reshape(1, -1)
    e = _any_energy(mesh, 1)
    assert abs(float(mesh.energy(u, e))) < 1e-12
    assert float(mesh.force_and_stiffness(u, e, False)[0].abs().max()) < 1e-11


@pytest.mark.parametrize("cells", [(16, 16), (8, 8, 8)])
def test_the_cycle_and_the_factorisation_find_the_same_shape(cells):
    mesh, dim = BoxMesh(cells, 1 / cells[0]), len(cells)
    young = torch.where(torch.rand((2,) + cells, dtype=torch.float64) > 0.5, 100.0, 1.0)
    e, free = isotropic(young, torch.full_like(young, 0.3)), _held(mesh, 2)
    load = 0.03 * mesh.side**dim * torch.ones(2, mesh.dofs, dtype=torch.float64)
    dense = equilibrium(mesh, e, load, free, DenseSteps(mesh, free), tol=1e-9)
    assert bool(dense.ok.all()) and float(dense.u.abs().max()) > 1e-3
    for dtype in (torch.float64, torch.float32):  # single precision finds the steps, never the answer
        cycle = equilibrium(mesh, e, load, free, CycleSteps(Nested(mesh, 4), free, dtype), tol=1e-9)
        assert bool(cycle.ok.all())
        assert torch.allclose(cycle.u, dense.u, atol=1e-7 * float(dense.u.abs().max()))


def test_bodies_settle_together_as_they_would_alone():
    mesh = BoxMesh((8, 8), 0.125)
    nested, young = Nested(mesh, 2), torch.ones(4, 8, 8, dtype=torch.float64)
    young[:, ::2] = torch.tensor([1.0, 3.0, 30.0, 300.0], dtype=torch.float64)[:, None, None]
    e, free = isotropic(young, torch.full_like(young, 0.3)), _held(mesh, 4)
    size = torch.tensor([1e-3, 0.02, 0.05, 0.1], dtype=torch.float64)  # the first is done soonest
    load = size[:, None] * mesh.shares().expand(4, -1)
    guess = 0.05 * load / mesh.shares()
    for inertia in (None, Inertia(mesh.mass.expand(4, mesh.cells, -1, -1), guess, 0.3)):
        for solver in (DenseSteps(mesh, free), CycleSteps(nested, free)):
            all_at_once = equilibrium(mesh, e, load, free, solver, inertia=inertia, tol=1e-9)
            assert bool(all_at_once.ok.all())
            for i in range(4):
                one = slice(i, i + 1)
                own = None if inertia is None else Inertia(inertia.cell_mass[one], guess[one], 0.3)
                alone = equilibrium(mesh, e.map(lambda t: t[one]), load[one], free[one], solver.only(one), inertia=own, tol=1e-9)
                assert torch.allclose(alone.u, all_at_once.u[one], atol=1e-7 * float(alone.u.abs().max()))


def test_a_nested_mesh_carries_motion_force_and_stiffness_alike():
    nested = Nested(BoxMesh((8, 4, 4), 0.125), 2)
    fine, coarse = nested.fine, nested.coarse
    u = torch.randn(2, coarse.dofs, dtype=torch.float64)
    _, cells = fine.force_and_stiffness(0.01 * torch.randn(2, fine.dofs, dtype=torch.float64), isotropic(1 + torch.rand(2, 8, 4, 4), torch.full((2, 8, 4, 4), 0.3)))
    through = nested.restrict((fine.assemble(cells) @ nested.prolong(u)[..., None])[..., 0])
    assert torch.allclose((coarse.assemble(nested.gather(cells)) @ u[..., None])[..., 0], through, atol=1e-10)
    assert torch.allclose(nested.unread(nested.read(nested.prolong(u))), u, atol=1e-10)


@pytest.mark.parametrize("dim", [2, 3])
def test_theory_is_exact_for_plain_and_for_layered_blocks(dim):
    nested = Nested(BoxMesh((4,) * dim, 0.25), 4)
    nu, shape = 0.3, (1,) + (4,) * dim
    along = lambda e: e * (1 - nu) / ((1 + nu) * (1 - 2 * nu))  # noqa: E731  stretched with its sides held
    plain = block_stiffness(torch.full(shape, 2.0, dtype=torch.float64), torch.full(shape, nu, dtype=torch.float64), nested)[0, 0]
    assert plain[0, 0] == pytest.approx(along(2.0)) and plain[-1, -1] == pytest.approx(2.0 / (2 * (1 + nu)))
    young = torch.ones(shape, dtype=torch.float64)
    young[:, ::2] = 50.0  # layers across the first axis: springs one after the other
    layered = block_stiffness(young, torch.full(shape, nu, dtype=torch.float64), nested)[0, 0]
    assert layered[0, 0] == pytest.approx(2 / (1 / along(1.0) + 1 / along(50.0)))
    assert layered[-1, -1] == pytest.approx(2 / (2.6 / 1.0 + 2.6 / 50.0))


def test_turning_a_body_turns_all_that_is_known_of_it(flat_bodies):
    solid, _ = simulate(torch.Generator().manual_seed(1), FAMILIES["same"], 2, 3, 2, 2)
    for bodies, block in ((flat_bodies[:3], 4), (solid, 2)):
        shape = tuple(bodies.young.shape[1:])
        nested = Nested(BoxMesh(shape, 1 / shape[0]), block)

        def errors(b: Bodies) -> torch.Tensor:
            load, mean, free = b.by_dof()
            found = equilibrium(nested.coarse, classical_energy(*b.by_cell(), b.dim), load, free, DenseSteps(nested.coarse, free), tol=1e-9)
            return (nested.read(nested.prolong(found.u)) - mean).norm(dim=1) / mean.norm(dim=1)

        was, turns = errors(bodies), all_turns(bodies.dim)
        assert len(turns) == {2: 8, 3: 48}[bodies.dim]
        for turn in turns[1 :: max(1, len(turns) // 8)]:
            seen = bodies.turned(*turn)
            again = block_stiffness(seen.young, seen.poisson, nested)
            assert torch.allclose(again, seen.by_cell()[0], rtol=1e-5, atol=1e-5 * float(again.max()))
            assert torch.allclose(errors(seen), was, rtol=1e-6)


def test_the_gradient_through_a_settled_shape_is_true(flat_bodies):
    bodies, maker = flat_bodies[:2], CoarseMaker(CoarseConfig.research(2, 4)).double()
    torch.nn.init.normal_(maker.out.weight, std=0.02)
    mesh = BoxMesh((4, 4), 0.25)
    load, _, free = bodies.by_dof()

    def settle(tol: float = 1e-12):
        energy = maker(*bodies.known())
        return energy, equilibrium(mesh, energy, load, free, DenseSteps(mesh, free), tol=tol)

    for dtype in (torch.float64, torch.float32):
        maker.zero_grad()
        energy, found = settle()
        assert bool((found.left < 1e-10).all())
        found.ok[:] = True
        pull_back(mesh, energy, found, free, 2 * found.u, dtype).backward()
        way = {n: torch.randn_like(p) for n, p in maker.named_parameters()}
        slope = sum(float((p.grad * way[n]).sum()) for n, p in maker.named_parameters())
        ends = []
        for h in (1e-5, -1e-5):
            with torch.no_grad():
                for n, p in maker.named_parameters():
                    p.add_(h * way[n])
                ends.append(float(settle()[1].u.square().sum()))
                for n, p in maker.named_parameters():
                    p.sub_(h * way[n])
        assert slope == pytest.approx((ends[0] - ends[1]) / 2e-5, rel=1e-4)


def test_the_gradient_does_not_hang_on_how_many_threads_there_are():
    mesh, threads = BoxMesh((4, 4, 4), 0.25), torch.get_num_threads()
    young, free = 1 + 9 * torch.rand(8, 4, 4, 4, dtype=torch.float64), _held(mesh, 8)
    load, found = 0.05 * mesh.shares().expand(8, -1), []
    try:
        for count in (1, 2):
            torch.set_num_threads(count)
            scale = torch.ones(8, dtype=torch.float64, requires_grad=True)
            energy = isotropic(young * scale[:, None, None, None], torch.full_like(young, 0.3))
            solved = equilibrium(mesh, energy, load, free, DenseSteps(mesh, free))
            pull_back(mesh, energy, solved, free, 2 * solved.u).backward()
            found.append(scale.grad)
    finally:
        torch.set_num_threads(threads)
    assert bool((found[0] < 0).all())  # stiffer moves less
    assert torch.allclose(found[0], found[1], rtol=1e-9)


def test_there_are_two_editions_and_only_size_sets_them_apart():
    small, large = asdict(CoarseConfig.research()), asdict(CoarseConfig.scaled())
    assert {small["edition"], large["edition"]} == {"research", "scaled"}
    assert {k for k in small if small[k] != large[k]} == {"edition", "width", "depth"}
    assert CoarseMaker(CoarseConfig.scaled()).num_parameters() > 10 * CoarseMaker(CoarseConfig.research()).num_parameters()
    assert TrainConfig.of("scaled").bodies > TrainConfig.of("research").bodies


@pytest.mark.parametrize("dim", [2, 3])
def test_whatever_it_is_taught_its_cells_are_stable_and_know_no_units(dim):
    shape, nested = (2,) + (4,) * dim, Nested(BoxMesh((4,) * dim, 0.25), 2)
    young = 10 ** (2 * torch.rand(shape, dtype=torch.float64))
    poisson = torch.full(shape, 0.3, dtype=torch.float64)
    maker = CoarseMaker(CoarseConfig.research(dim, 2))
    torch.nn.init.normal_(maker.out.weight, std=0.3)
    free = held_by_one_face(nested.coarse, 2)

    def made(scale: float) -> torch.Tensor:
        stiffness = block_stiffness(scale * young, poisson, nested)
        with torch.no_grad():
            energy = maker(scale * young, poisson, stiffness, plain_part(stiffness, dim), free)
        return nested.coarse.assemble(nested.coarse.force_and_stiffness(torch.zeros(2, nested.coarse.dofs, dtype=torch.float64), energy)[1])

    one = made(1.0)
    values = torch.linalg.eigvalsh(one)
    whole = dim * (dim + 1) // 2  # the ways to move and turn it whole, which cost nothing
    assert float(values[:, :whole].abs().max()) < 1e-9 * float(values.max())
    assert bool((values[:, whole] > 1e-6 * values[:, -1]).all())
    assert torch.allclose(made(1000.0), 1000 * one, rtol=1e-4, atol=1e-4 * float(values.max()))


def test_however_far_its_weights_run_off_its_bodies_still_settle(flat_bodies):
    maker, mesh = CoarseMaker(CoarseConfig.research(2, 4)), BoxMesh((4, 4), 0.25)
    torch.nn.init.normal_(maker.out.weight, std=1e6)
    with torch.no_grad():
        energy = maker(*flat_bodies.known())
    assert all(bool(torch.isfinite(t).all()) for t in energy.tensors())
    load, _, free = flat_bodies.by_dof()
    assert bool(equilibrium(mesh, energy, load, free, DenseSteps(mesh, free)).ok.all())


def test_untaught_it_says_what_theory_says_and_a_little_teaching_beats_theory():
    cfg, train = CoarseConfig.research(2, 4), TrainConfig(steps=80, batch=8, pushes=0)
    seen, unseen = (gather_bodies(seed, FAMILIES["same"], count, 2, 4, 6)[0] for seed, count in ((5, 24), (6, 40)))
    before = statics(CoarseMaker(cfg), unseen)
    assert before["geode"]["mean"] == pytest.approx(before["theory"]["mean"], rel=0.03)
    maker, history = learn(cfg, train, seen, say=lambda _: None)
    after = statics(maker, unseen)
    assert after["geode"]["settled"] == 40 and math.isfinite(history[-1]["error"])
    for of in ("median", "mean"):
        assert after["geode"][of] < 0.9 * after["theory"][of]


def test_two_processes_teach_one_maker(tmp_path):
    train = TrainConfig(bodies=8, cells=2, steps=3, batch=2, simulate_at_once=4, unseen=4, light=8)
    maker, notes, used = run(CoarseConfig.research(2, 2), train, tmp_path, world=2, data=tmp_path)
    assert notes["train"]["bodies"] == 8 and notes["history"][-1]["step"] == 3
    assert {"simulate", "teach", "all"} <= set(used["seconds"]) and {"read", "settle", "learn"} <= set(used["pieces"])
    assert all(0 < h["unseen"] < 2 for h in notes["history"]) and 0 < notes["unseen_theory"] < 2
    assert len(list(tmp_path.glob("bodies_*of2.pt"))) == len(list(tmp_path.glob("light_*of2.pt"))) == 2
    assert float(maker.out.weight.abs().max()) > 0


def test_a_maker_is_kept_and_brought_back_whole(tmp_path, flat_bodies):
    maker = CoarseMaker(CoarseConfig.research(2, 4)).eval()
    torch.nn.init.normal_(maker.out.weight, std=0.1)
    save_maker(maker, tmp_path / "m.kmdl", why="test")
    again, notes = load_maker(tmp_path / "m.kmdl")
    assert again.cfg == maker.cfg and notes == {"why": "test"}
    ask = flat_bodies.known()
    with torch.no_grad():
        assert all(torch.equal(a, b) for a, b in zip(maker(*ask).tensors(), again(*ask).tensors()))


def test_the_gauge_puts_each_reading_down_to_what_was_being_done():
    assert read_line("Unable to determine the device handle") is None
    with Gauge([]) as gauge:
        with gauge.phase("settle"):
            gauge.take("0, 90, 4000, 15360, 60.0, 70.0, 1500, 1600, 71")
            gauge.take("1, 5, 100, 15360, [N/A], 70.0, 300, 1600, 40")
        gauge.take("0, 0, 4100, 15360, 10.0, 70.0, 1300, 1600, 74")
    report = json.loads(json.dumps(gauge.report()))
    first = report["gpus"]["0"]
    assert (first["busy"], first["idle_share"], first["memory_peak"]) == (45, 50, 4100)
    assert first["phases"]["settle"]["busy"] == 90 and first["phases"]["other"]["idle_share"] == 100
    assert report["gpus"]["1"]["phases"]["settle"]["idle_share"] == 100
    table = gauge_table(merge_reports([report, {"seconds": {"settle": 7.0}, "pieces": {"read": 2.0}, "gpus": {}}]))
    assert "| 0 | settle | 7.0 | 90% | 0% | 86% | 94% | 71 °C | 4000 / 15360 |" in table
    assert table.endswith("Of which read 2.0 s.")
    assert "No GPU was read" in gauge_table({"seconds": {"all": 1.0}, "pieces": {}, "gpus": {}})


def test_the_gauge_reads_nvidia_smi_beside_the_work(tmp_path, monkeypatch):
    fake = tmp_path / "nvidia-smi"
    fake.write_text("#!/bin/sh\necho '0, 77, 2048, 15360, 35.0, 70.0, 1200, 1600, 60'\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _: None)
    with Gauge([0], every=0.02) as gauge, gauge.phase("learn"):
        time.sleep(0.5)
    use = gauge.report()["gpus"][0]["phases"]["learn"]
    assert use["readings"] > 3 and (use["busy"], use["power_share"]) == (77, 50)


def test_small_forces_move_a_simulated_body_as_equilibrium_says():
    """What is kept of a body under small forces is what the search for its shape finds, when the force is small."""
    rng = torch.Generator().manual_seed(4)
    bodies, fine = simulate(rng, FAMILIES["same"], 2, 2, 4, 3, pushes=2)
    c, at = fine.nested.coarse, fine.nested
    assert bodies.pushes.shape == bodies.moves.shape == bodies.moves_there.shape == (2,) + c.node_shape + (2, 2)
    light, _ = simulate(torch.Generator().manual_seed(4), FAMILIES["same"], 2, 2, 4, 3, pushes=2, only_small=True)
    assert torch.equal(light.young, bodies.young) and float(light.load.abs().max()) == 0
    push = 1e-4 * torch.randn(2, at.fine.dofs, dtype=torch.float64)
    steps = CycleSteps(at, fine.free, torch.float64)
    for start, u in ((torch.zeros_like(fine.u), torch.zeros_like(fine.u)), (fine.u, fine.u)):
        held = fine.load if start is fine.u else torch.zeros_like(fine.load)
        true = equilibrium(at.fine, fine.energy, held + 1e-3 * push, fine.free, steps, start=u, tol=1e-9, most=60).u - start
        said = small_moves(at, steps, fine.energy, u, 1e-3 * push[:, :, None])[:, :, 0]
        assert float((true - said).norm() / true.norm()) < 0.02


def test_the_way_back_through_small_forces_is_the_slope(flat_bodies):
    mesh, (load, _, free) = BoxMesh((4, 4), 0.25), flat_bodies.by_dof()
    energy = classical_energy(*flat_bodies.by_cell(), 2).map(lambda t: t.double())
    u = equilibrium(mesh, energy, load, free, DenseSteps(mesh, free)).u
    pushes, aim = torch.randn(len(flat_bodies), mesh.dofs, 3, dtype=torch.float64), torch.randn(len(flat_bodies), mesh.dofs, 3, dtype=torch.float64)

    def loss(scale: torch.Tensor):
        moved, good, back = nudge(mesh, energy.map(lambda t: t * scale), u, free, pushes)
        assert bool(good.all())
        return (moved * aim).sum(), back(aim)

    scale = torch.ones((), dtype=torch.float64, requires_grad=True)
    said = torch.autograd.grad(loss(scale)[1], scale)[0]
    seen = (loss(scale.detach() + 1e-5)[0] - loss(scale.detach() - 1e-5)[0]) / 2e-5
    assert float(said) == pytest.approx(float(seen), rel=1e-4)


def test_bodies_known_by_small_forces_alone_teach_too(flat_bodies):
    light, _ = gather_bodies(9, FAMILIES["same"], 8, 2, 4, 4, pushes=4, only_small=True)
    cfg, train = CoarseConfig.research(2, 4), TrainConfig(steps=2, batch=2, pushes=0)
    torch.manual_seed(0)
    without, _ = learn(cfg, train, flat_bodies, say=lambda _: None)
    torch.manual_seed(0)
    taught, history = learn(cfg, train, flat_bodies, say=lambda _: None, light=light)
    assert math.isfinite(history[-1]["error"]) and not torch.equal(without.out.weight, taught.out.weight)


def test_growth_tries_every_size_on_every_amount(flat_bodies):
    rows = growth(CoarseConfig.research(2, 4), TrainConfig(steps=2, batch=2), flat_bodies, flat_bodies[:4], [4, 8], [4, 8])
    assert [(r["width"], r["taught"]) for r in rows] == [(4, 4), (8, 4), (4, 8), (8, 8)]
    assert rows[1]["parameters"] > rows[0]["parameters"]


def test_what_is_off_is_seen_from_every_side():
    true, load = torch.randn(3, 5, 5, 5, 3, dtype=torch.float64), torch.randn(3, 5, 5, 5, 3, dtype=torch.float64)
    seen = aspects(1.1 * true, true, load)
    for name in ("whole", "worst point", "outer surface", "work done"):
        assert torch.allclose(seen[name], torch.full((3,), 0.1, dtype=torch.float64))
    waves = sum(seen[f"{name} waves"].square() for name in ("long", "middle", "short"))
    assert torch.allclose(waves, seen["whole"].square())
    shifted = aspects(true + 0.3, true, load)  # moved as a whole: as long a wave as there is
    assert torch.allclose(shifted["long waves"], shifted["whole"]) and float(shifted["short waves"].max()) < 1e-12


def test_the_range_of_a_median_narrows_with_more_bodies():
    few, many = (spread(torch.linspace(0, 1, n)) for n in (10, 1000))
    assert few["low"] < few["median"] < few["high"] and many["high"] - many["low"] < 0.3 * (few["high"] - few["low"])


def test_speed_is_compared_at_equal_error_with_the_best_of_the_others():
    ladder = [(1.0, 0.1), (100.0, 0.001), (5.0, 0.5)]  # the last is slower than the first and worse, so of no account
    assert seconds_at(ladder, [], 0.01) == pytest.approx(10.0) and seconds_at(ladder, [], 0.2) == pytest.approx(1.0)
    assert seconds_at(ladder, [(3.0, 0.009), (2.0, 0.02)], 0.01) == 3.0
    assert seconds_at(ladder[:1], [(2.0, 0.02)], 0.01) is None


@pytest.fixture(scope="module")
def report(flat_bodies) -> dict:
    """One small report of every kind, as the command line would write it."""
    maker = CoarseMaker(CoarseConfig.research(2, 4)).eval()
    some, fine = simulate(torch.Generator().manual_seed(3), FAMILIES["same"], 2, 2, 4, 3)
    speed = run_speed(maker, some, fine, TrainConfig(batch=2), seconds=0.01, most=4)
    line = [[0.5 * k, 50, 100, 30.0, "simulate" if k < 5 else "teach"] for k in range(10)]
    history = [{"step": k, "seconds": 1.0 * k, "error": 0.1 / k, "unseen": 0.2 / k, "settled": 1.0} for k in (1, 2, 3)]
    out = {"bench": run_bench(maker, 3, bodies=2, few=2), "speed": speed, "training": {"history": history, "unseen_theory": 0.2},
           "gpu_training": {"gpus": {"0": {"line": line}, "1": {"line": line}}}}  # fmt: skip
    return json.loads(json.dumps(out))


def test_the_whole_bench_runs_and_reads_as_a_table(report):
    bench = report["bench"]
    assert set(bench["statics"]) == set(FAMILIES)
    rows = bench["worth"]["rows"]
    assert {"geode", "theory/4", "theory/2", "fine, 1 step", "fine, 2 steps", "fine"} == set(rows)
    assert rows["fine"]["median"] < 1e-3 < rows["theory/2"]["median"] < rows["theory/4"]["median"]
    assert rows["fine"]["median"] <= rows["fine, 2 steps"]["median"] < rows["fine, 1 step"]["median"]
    for name in ("motion", "aim", "slopes"):
        assert 0 < bench[name]["theory"]["median"] < 1
    assert bench["slopes"]["theory"]["aligned"] > 0.9
    assert bench["turning"]["theory"]["worst"] < 1e-3  # theory does not care how a body is turned
    table = bench_table(bench)
    assert "| motion, whole path |" in table
    assert "times as long to solve" in table or "Nothing else tried" in table


def test_the_speed_bench_runs_and_reads_as_a_table(report):
    speed = report["speed"]
    assert [r["batch"] for r in speed["throughput"]["settle"]] == [1, 4]
    assert all(r["bodies_per_second"] > 0 for rows in speed["throughput"].values() for r in rows)
    assert all(w["p50"] <= w["p90"] <= w["p99"] for w in speed["latency"].values())
    assert speed["reading"]["flops_per_body"] > 1000 and 0 < speed["reading"]["share"]
    assert 0 < sum(k["share"] for k in speed["kernels"]) <= 100.001
    assert "GFLOP/s" in speed_table(speed)


def test_teaching_is_timed_on_one_process_and_on_two(tmp_path):
    rows = scaling(CoarseConfig.research(2, 2), TrainConfig(cells=2, batch=2), tmp_path, [1, 2])
    assert [r["gpus"] for r in rows] == [1, 2] and rows[0]["efficiency"] == 1.0
    assert rows[1]["efficiency"] == pytest.approx(rows[1]["bodies_per_second"] / (2 * rows[0]["bodies_per_second"]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("dim", [2, 3])
def test_the_whole_of_it_runs_on_a_gpu(dim):
    gpu, train = torch.device("cuda", 0), TrainConfig(bodies=4, cells=2, steps=3, batch=2)
    bodies, _ = gather_bodies(5, FAMILIES["same"], 4, dim, 4, 2, gpu, 4)
    maker, history = learn(CoarseConfig.research(dim), train, bodies, unseen=bodies, say=lambda _: None)
    assert history[-1]["settled"] > 0
    bench = run_bench(maker, 2, gpu, bodies=2, few=2)
    assert all(math.isfinite(row["geode"]["median"]) for row in bench["statics"].values())
    some, fine = simulate(torch.Generator(gpu).manual_seed(3), FAMILIES["same"], 2, dim, 4, 2)
    speed_table(run_speed(maker, some, fine, train))


def test_one_large_batch_is_solved_as_many_small_ones_are():
    a = torch.randn(10, 520, 520, dtype=torch.float64)
    a, b = a @ a.transpose(1, 2) + 520 * torch.eye(520, dtype=torch.float64), torch.randn(10, 520, 3, dtype=torch.float64)
    assert torch.allclose(a @ solve_with(torch.linalg.cholesky(a), b), b)


def test_the_notebook_runs_research_and_nothing_else():
    kept = list((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))
    assert [p.name for p in kept] == ["geode0005_research_kaggle.ipynb"]
    cells = ["".join(c["source"]) for c in json.loads(kept[0].read_text())["cells"] if c["cell_type"] == "code"]
    for cell in cells:
        ast.parse(cell)
    assert sum("stream('geode.coarse.school', '--edition', 'research'" in c for c in cells) == 1 and not any("scaled" in c.lower() for c in cells)


def test_the_charts_are_drawn_for_one_edition_and_for_both(report, tmp_path):
    pytest.importorskip("matplotlib").use("Agg")
    from geode.coarse.charts import accuracy, hardware

    grown = [{"parameters": p, "taught": t, "median": 0.1} for p in (1000, 10000) for t in (8, 16)]
    for k, reports in enumerate(({"Research": report}, {"Research": report, "Scaled": report})):
        accuracy(reports, tmp_path / f"a{k}.png", grown if k else None)
        hardware(reports, tmp_path / f"h{k}.png")
        assert (tmp_path / f"a{k}.png").stat().st_size > 10_000 and (tmp_path / f"h{k}.png").stat().st_size > 10_000
