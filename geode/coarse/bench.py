"""What GEODE 0005 is measured by, against theory and against the truth.

`theory` is classical homogenisation: each coarse cell gets the stiffness of its own block repeated for ever. The
rules are those asked of machine learning against numerical solvers: speed is only ever compared at equal error, and
against the best the other side can do, which here is theory on finer meshes and the fine mesh itself, stopped early.

- `statics`: the settled shape, on bodies like those taught and on five kinds that were not, with where the median lies.
- `worth`: error against time for every way to an answer, and how much sooner GEODE gets to its own.
- `motion`: the same bodies let go from rest, followed step by step.
- `slopes`: how a shape answers to a change of each force, the derivative that design goes by.
- `aim`: forces sought on the coarse mesh for a shape asked for, judged on the fine mesh.
- `turning`: whether a body turned gives the same answer turned.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Callable, Optional

import torch
from torch import Tensor

from geode.coarse.classical import block_stiffness, classical_energy, plain_part
from geode.coarse.elements import BoxMesh, Energy
from geode.coarse.gauge import Gauge
from geode.coarse.maker import COARSE_GENERATION, CoarseConfig, CoarseMaker
from geode.coarse.measure import DENSE_UP_TO, apart, clock, coarse_energies, settle, solve_dtype, spread, statics, steps_for
from geode.coarse.solve import CycleSteps, DenseSteps, Nested, equilibrium, factor_of
from geode.coarse.train import TrainConfig, learn
from geode.coarse.truth import FAMILIES, Bodies, FineBody, all_turns, gather_bodies, held_by_one_face, march, simulate


def _free(mesh: BoxMesh, count: int) -> Tensor:
    nodes = held_by_one_face(mesh, count)
    return nodes[..., None].expand(nodes.shape + (mesh.dim,)).flatten(1)


def _timed(work: Callable, device: torch.device, budget: float = 2.0) -> tuple[object, float]:
    """What `work` gives, and the middle of its times over as many runs as fit in `budget` seconds, five at most."""
    times, first = [], time.perf_counter()
    while len(times) < 5 and (not times or time.perf_counter() - first < budget):
        start = clock(device)
        out = work()
        times.append(clock(device) - start)
    return out, sorted(times)[len(times) // 2]


def seconds_at(ladder: list[tuple[float, float]], others: list[tuple[float, float]], error: float) -> Optional[float]:
    """The least time, of `(seconds, error)` pairs, in which `error` can be had. The `ladder` is one way on finer and finer
    meshes: any mesh between two of them could be taken, so a straight line on a log scale joins them. The `others` are
    taken as they are. None if nothing gets there."""
    there, best = [s for s, e in others if e <= error], []
    for seconds, e in sorted(ladder):
        if not best or e < best[-1][1]:
            best.append((seconds, max(e, 1e-3)))
    for k, (seconds, e) in enumerate(best):
        if e <= error:
            before, was = best[max(0, k - 1)]
            part = math.log(was / error) / math.log(was / e) if k else 1.0
            there.append(math.exp(math.log(before) + part * math.log(seconds / before)))
            break
    return min(there, default=None)


def worth(maker: CoarseMaker, bodies: Bodies, fine: FineBody) -> dict:
    """`theory/k` is theory with k fine cells to each of its own along every axis. `fine, n steps` starts the fine mesh at
    theory's coarse answer and leaves it after n of Newton's steps. Each is solved in the quicker of the ways there are.
    `solve` is one answer, `once` what a body costs before its first, both in seconds a body."""
    at, mesh, count = fine.nested, fine.nested.fine, len(bodies)
    device, mean = bodies.young.device, bodies.mean.flatten(1)
    young, poisson, inner = bodies.young.double(), bodies.poisson.double(), solve_dtype(device)
    rows: dict = {}

    def note(name: str, u: Tensor, ok: Tensor, cells: int, solve: float, once: float) -> None:
        error = apart(at.read(u), mean)
        rows[name] = spread(torch.where(ok, error, torch.ones_like(error))) | {"cells": cells, "solve": solve / count, "once": once / count}

    def coarse(name: str, on: Nested, energy: Energy, once: float) -> tuple[Tensor, float]:
        grid, free, load, tried = on.coarse, _free(on.coarse, count), on.restrict(fine.load), []
        ways = [DenseSteps(grid, free, inner)] if grid.dofs <= DENSE_UP_TO else []
        if all(n % 2 == 0 for n in grid.shape):
            ways.append(CycleSteps(Nested(grid, 2), free, inner))
        for way in ways or [steps_for(grid, free)]:
            tried.append(_timed(lambda: equilibrium(grid, energy, load, free, way, tol=1e-4), device))  # noqa: B023
        found, seconds = min(tried, key=lambda t: (-int(t[0].ok.sum()), t[1]))
        u = on.prolong(found.u)
        note(name, u, found.ok, grid.cells, seconds, once)
        return u, seconds

    def theory(on: Nested) -> tuple[Tensor, Tensor, Energy]:
        stiffness = block_stiffness(young, poisson, on)
        plain = plain_part(stiffness, bodies.dim)
        return stiffness, plain, classical_energy(stiffness, plain, bodies.dim)

    def read() -> Energy:
        with torch.no_grad():
            return maker(bodies.young, bodies.poisson, *theory(at)[:2])

    coarse("geode", at, *_timed(read, device))
    (_, _, energy), once = _timed(lambda: theory(at), device)
    start, began = coarse(f"theory/{at.block}", at, energy, once)
    ladder, size = [f"theory/{at.block}", "fine"], at.block // 2
    while size >= 2:
        on = Nested(mesh, size)
        (_, _, energy), more = _timed(lambda: theory(on), device)  # noqa: B023
        coarse(f"theory/{size}", on, energy, more)
        ladder.append(f"theory/{size}")
        size //= 2
    way = CycleSteps(at, fine.free, inner)
    for name, most in (("fine, 1 step", 1), ("fine, 2 steps", 2), ("fine", 50)):
        go = lambda: equilibrium(mesh, fine.energy, fine.load, fine.free, way, start=start, tol=1e-4, most=most)  # noqa: B023, E731
        found, seconds = _timed(go, device)
        note(name, found.u, found.ok | (most < 50), mesh.cells, began + seconds, once)
    out = {"rows": rows}
    for name, cost in (("sooner", lambda r: r["solve"]), ("sooner_with_once", lambda r: r["solve"] + r["once"])):
        pairs = {k: (cost(r), r["median"]) for k, r in rows.items()}
        own, error = pairs.pop("geode")
        there = seconds_at([pairs[k] for k in ladder], [pairs[k] for k in pairs if k not in ladder], error)
        out[name] = None if there is None else there / own
    return out


def motion(maker: CoarseMaker, bodies: Bodies, fine: FineBody, steps: int = 36, per_swing: int = 24) -> dict:
    """The bodies let go under half their force: the error over the whole path, and how long each path took to follow."""
    nested, count, device = fine.nested, len(bodies), bodies.young.device
    mesh, coarse, load = nested.fine, nested.coarse, 0.5 * fine.load
    mass = mesh.mass.expand(count, mesh.cells, -1, -1)
    # The slowest swing, near enough, from the shape the body settles in.
    _, rest = mesh.force_and_stiffness(torch.zeros_like(load), fine.energy)
    u = fine.u[:, mesh.cell_dofs][..., None]
    swing = 2 * math.pi * torch.sqrt((u * (mesh.spread(mass) @ u)).sum((1, 2)) / (u * (rest @ u)).sum((1, 2)))[:, 0]
    # One step for all needs bodies that swing alike: a stiffer body is the same as a slower clock.
    pace = (swing / swing.mean()).square()
    del rest, u
    dt = float(swing.mean()) / per_swing

    def follow(on: BoxMesh, energy: Energy, push: Tensor, free: Tensor, cell_mass: Tensor, solver, read) -> tuple[Tensor, float]:
        start = clock(device)
        path = [read(u) for u in march(on, energy, push, free, solver, cell_mass / pace[:, None, None, None], dt, steps)]
        return torch.stack(path, 1), clock(device) - start

    true, seconds = follow(mesh, fine.energy, load, fine.free, mass, CycleSteps(nested, fine.free, solve_dtype(device)), nested.read)
    out, small, free = {"truth": {"seconds": seconds}}, nested.gather(mass), _free(coarse, count)
    for name, energy in coarse_energies(maker, bodies).items():
        path, seconds = follow(coarse, energy, nested.restrict(load), free, small, steps_for(coarse, free), lambda u: nested.read(nested.prolong(u)))
        size = true.square().sum(2).mean(1).sqrt()  # of the motion over the whole path, so that passing through rest is no blow-up
        by_time = ((path - true).norm(dim=2) / size[:, None]).median(0).values
        out[name] = spread(apart(path, true)) | {"seconds": seconds, "by_time": [float(e) for e in by_time]}
    return out


def _pushes(mesh: BoxMesh) -> Tensor:
    """An even push along each axis, and one that turns over from side to side: `(dofs, kinds)`."""
    side = torch.linspace(-0.5, 0.5, mesh.node_shape[1], dtype=torch.float64, device=mesh.device)
    side = side.reshape((1, -1) + (1,) * (mesh.dim - 2)).expand(mesh.node_shape).reshape(-1)
    share, kinds = mesh.shares()[0], []
    for a in range(mesh.dim):
        for along in (torch.ones_like(side), side):
            push = torch.zeros(mesh.nodes, mesh.dim, dtype=torch.float64, device=mesh.device)
            push[:, a] = along
            kinds.append(push.reshape(-1) * share)
    return torch.stack(kinds, 1)


def slopes(maker: CoarseMaker, bodies: Bodies, fine: FineBody) -> dict:
    """The change of the settled shape with each kind of push, by one linear solve each, against the fine mesh's own.

    `aligned` is the cosine between the gradients both give for a pull back towards rest: at 1 a search goes the right way.
    """
    nested, count, device = fine.nested, len(bodies), bodies.young.device
    mesh, coarse, kinds = nested.fine, nested.coarse, _pushes(nested.fine)
    solver, dense = CycleSteps(nested, fine.free, solve_dtype(device)), DenseSteps(coarse, _free(coarse, count))
    start = clock(device)
    _, cells = mesh.force_and_stiffness(fine.u, fine.energy)
    true = torch.stack([nested.read(solver(cells, kinds[:, k].expand(count, -1) * fine.free, 1e-5)[0]) for k in range(kinds.shape[1])], 2)
    out, load = {"truth": {"seconds": clock(device) - start}}, nested.restrict(fine.load)
    pull = (true * bodies.mean.flatten(1)[:, :, None]).sum(1)
    see = nested.read(nested.prolong(torch.eye(coarse.dofs, dtype=torch.float64, device=device))).T
    for name, energy in coarse_energies(maker, bodies).items():
        u = equilibrium(coarse, energy, load, dense.free.bool(), dense, tol=1e-8).u
        start = clock(device)
        _, cells = coarse.force_and_stiffness(u, energy)
        moves = torch.cholesky_solve(nested.restrict(kinds.T).T[None] * dense.free[:, :, None], factor_of(dense.matrix(cells)))
        seconds, moves = clock(device) - start, see @ moves
        own = (moves * (u @ see.T)[:, :, None]).sum(1)
        aligned = (own * pull).sum(1) / (own.norm(dim=1) * pull.norm(dim=1))
        out[name] = spread(apart(moves, true)) | {"aligned": float(aligned.median()), "least_aligned": float(aligned.min()), "seconds": seconds}
    return out


def aim(maker: CoarseMaker, bodies: Bodies, fine: FineBody, rng: torch.Generator, reach: float = 0.12, rounds: int = 20) -> dict:
    """Shapes made by hidden forces are asked for; the forces found on the coarse mesh are then tried on the fine one."""
    nested, count, device = fine.nested, len(bodies), bodies.young.device
    mesh, coarse, dim = nested.fine, nested.coarse, bodies.dim
    kinds = _pushes(mesh)
    solver = CycleSteps(nested, fine.free, solve_dtype(device))
    hidden = torch.randn(count, kinds.shape[1], generator=rng, dtype=torch.float64, device=device)
    _, rest = mesh.force_and_stiffness(torch.zeros_like(fine.load), fine.energy)
    first, _ = solver(rest, (hidden @ kinds.T) * fine.free, 1e-3)
    unit = reach / first.reshape(count, -1, dim).square().sum(2).mean(1).sqrt()
    del rest

    def shape_of(force: Tensor) -> tuple[Tensor, Tensor]:
        push = (force * unit[:, None]) @ kinds.T
        half = equilibrium(mesh, fine.energy, 0.5 * push, fine.free, solver, tol=1e-2)
        found = equilibrium(mesh, fine.energy, push, fine.free, solver, start=half.u, tol=1e-5)
        return nested.read(found.u), found.ok

    asked, real = shape_of(hidden)
    small, free = nested.restrict(kinds.T).T, _free(coarse, count)
    dense, eye = DenseSteps(coarse, free), torch.eye(kinds.shape[1], dtype=torch.float64, device=device)
    see = nested.read(nested.prolong(torch.eye(coarse.dofs, dtype=torch.float64, device=device))).T
    out = {}
    for name, energy in coarse_energies(maker, bodies).items():
        force, u, start = torch.zeros_like(hidden), None, clock(device)
        best, stride, last = torch.full((count,), math.inf, dtype=torch.float64, device=device), torch.zeros_like(hidden), None
        for _ in range(rounds):
            found = equilibrium(coarse, energy, (force * unit[:, None]) @ small.T, free, dense, start=u, tol=1e-8)
            off = asked - found.u @ see.T
            error = torch.where(found.ok, off.norm(dim=1), torch.full_like(best, math.inf))
            better = error < best
            if last is not None:  # a step that did not help is halved and tried again
                stride = torch.where(better[:, None], stride, 0.5 * stride)
            _, cells = coarse.force_and_stiffness(found.u, energy)
            moves = torch.cholesky_solve(small[None] * unit[:, None, None] * free[:, :, None], factor_of(dense.matrix(cells)))
            seen = see @ moves
            normal = seen.transpose(1, 2) @ seen
            damp = 1e-9 * normal.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * eye
            newton = torch.cholesky_solve(seen.transpose(1, 2) @ off[:, :, None], factor_of(normal + damp))[:, :, 0]
            base = force if last is None else torch.where(better[:, None], force, last)
            stride = torch.where(better[:, None], newton, stride)
            last, best, u = base, torch.minimum(best, error), found.u
            force = base + stride
        seconds = clock(device) - start
        got, ok = shape_of(last)
        error = apart(got, asked)[real & ok]
        out[name] = spread(error) | {"seconds": seconds}
    return out


def turning(maker: CoarseMaker, bodies: Bodies, most: int = 8) -> dict:
    """How far the answer for a turned body is from the answer turned, over a spread of the ways to turn it."""
    turns, block = all_turns(bodies.dim)[1:], maker.cfg.block
    turns, own, off = turns[:: max(1, len(turns) // most)][:most], {}, {"theory": [], "geode": []}
    for name, energy in coarse_energies(maker, bodies).items():
        own[name] = replace(bodies, mean=settle(energy, bodies, block)[0])
    for turn in turns:
        seen = bodies.turned(*turn)
        for name, energy in coarse_energies(maker, seen).items():
            off[name].append(apart(settle(energy, seen, block)[0], own[name].turned(*turn).mean))
    return {name: spread(torch.cat(e)) for name, e in off.items()}


def run_bench(
    maker: CoarseMaker, cells: int, device: torch.device | str = "cpu", bodies: int = 64, few: int = 8, seed: int = 9_000_000,
    gauge: Optional[Gauge] = None, sets: Optional[dict[str, Bodies]] = None,
) -> dict:  # fmt: skip
    """The whole of it. `bodies` are settled for each family, `few` followed in time and aimed; `sets` may bring some."""
    cfg, device, gauge = maker.cfg, torch.device(device), gauge or Gauge([])
    out: dict = {"generation": COARSE_GENERATION, "config": cfg.to_dict(), "parameters": maker.num_parameters(), "cells": cells, "statics": {}}
    for k, (name, family) in enumerate(FAMILIES.items()):
        with gauge.phase("simulate"):
            if sets is not None and name in sets:
                made = sets[name].to(device)
            else:
                count = max(2, bodies // 8) if family.cells > 1 else bodies
                made, _ = gather_bodies(seed + k, family, count, cfg.dim, cfg.block, cells, device, batch=max(1, 16 // family.cells**cfg.dim))
        with gauge.phase("test"):
            out["statics"][name] = statics(maker, made)
            if name == "same":
                out["turning"] = turning(maker, made[slice(16)])
    with gauge.phase("simulate"):
        rng = torch.Generator(device).manual_seed(seed + 100)
        some, fine = simulate(rng, FAMILIES["same"], few, cfg.dim, cfg.block, cells)
    with gauge.phase("test"):
        for test in (worth, motion, slopes):
            out[test.__name__] = test(maker, some, fine)
        out["aim"] = aim(maker, some, fine, rng)
    return out


def growth(cfg: CoarseConfig, train: TrainConfig, bodies: Bodies, unseen: Bodies, widths: list[int], counts: list[int]) -> list[dict]:
    """Error on unseen bodies by size of maker and by how many bodies it learned from: what `scaled` is sized by."""
    rows = []
    for count in counts:
        for width in widths:
            maker, _ = learn(replace(cfg, width=width), replace(train, bodies=count), bodies[slice(count)], say=lambda _: None)
            rows.append({"width": width, "parameters": maker.num_parameters(), "taught": count} | statics(maker, unseen)["geode"])
    return rows


def bench_table(payload: dict) -> str:
    """The tables as Markdown."""

    def pct(x: float) -> str:
        return f"{100 * x:.1f}%"

    def ms(x: float) -> str:
        return f"{1000 * x:.3g}"

    cfg, same, w = payload["config"], payload["statics"]["same"], payload["worth"]
    lines = [f"### GEODE {payload['generation']} {cfg['edition'].capitalize()}, {cfg['dim']}D, {payload['parameters']:,} parameters", "",
             "| settled shapes | bodies | theory | GEODE | 95% sure | theory, mean | GEODE, mean | GEODE, 90% within | GEODE, worst |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
    for name, row in payload["statics"].items():
        t, g = row["theory"], row["geode"]
        lines.append(f"| {name} | {g['bodies']} | {pct(t['median'])} | **{pct(g['median'])}** | {pct(g['low'])} to {pct(g['high'])} "
                     f"| {pct(t['mean'])} | {pct(g['mean'])} | {pct(g['p90'])} | {pct(g['worst'])} |")  # fmt: skip
    lines += ["", "| what is off, on `same` | theory | GEODE |", "|---|---:|---:|"]
    lines += [f"| {k} | {pct(v)} | **{pct(same['geode']['aspects'][k])}** |" for k, v in same["theory"]["aspects"].items()]
    lines += ["", "| way to an answer | cells | error | one solve (ms a body) | once a body (ms) |", "|---|---:|---:|---:|---:|"]
    for name, row in sorted(w["rows"].items(), key=lambda r: r[1]["solve"]):
        shown = "**GEODE**" if name == "geode" else name
        lines.append(f"| {shown} | {row['cells']:,} | {pct(row['median'])} | {ms(row['solve'])} | {ms(row['once'])} |")
    lines.append("")
    if w["sooner"] is None:
        lines.append("Nothing else tried here comes to GEODE's error.")
    else:
        lines.append(f"At GEODE's own error the best of the others takes {w['sooner']:.1f} times as long to solve, "
                     f"{w['sooner_with_once']:.1f} times with what each body costs once.")  # fmt: skip
    lines += ["", "| test | theory | GEODE | GEODE (s) | fine mesh (s) |", "|---|---:|---:|---:|---:|"]
    for name, what in (("motion", "motion, whole path"), ("slopes", "derivative by the forces"), ("aim", "aim at a shape"), ("turning", "turned bodies")):
        t, g = payload[name]["theory"], payload[name]["geode"]
        took, fine = g.get("seconds"), payload[name].get("truth", {}).get("seconds")
        shown = [f"{x:.2f}" if x is not None else "" for x in (took, fine)]
        lines.append(f"| {what} | {pct(t['median'])} | **{pct(g['median'])}** | {shown[0]} | {shown[1]} |")
    s = payload["slopes"]
    lines.append(f"\nGradients point the right way to a cosine of {s['geode']['aligned']:.4f} (theory {s['theory']['aligned']:.4f}).")
    return "\n".join(lines)
