"""What a maker is worth, against the truth and against theory, on bodies it never saw.

    statics    how far off the settled shape is, on what was learned from and on five kinds of body that were not
    worth      how fine a mesh theory needs to come as close, and what each costs to solve
    motion     bodies let go and followed in time, by a maker that only ever saw them at rest
    aim        the force that gives an asked-for shape, found by the model's own derivatives and tried on the fine mesh

Every error is that of the mean motion round the coarse nodes, against the true one, body by body.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Optional

import torch
from torch import Tensor

from geode.coarse.classical import block_stiffness, classical_energy, plain_part
from geode.coarse.elements import BoxMesh, Energy
from geode.coarse.gauge import Gauge
from geode.coarse.maker import COARSE_GENERATION, CoarseConfig, CoarseMaker
from geode.coarse.solve import CycleSteps, DenseSteps, Nested, equilibrium, factor_of
from geode.coarse.train import TrainConfig, learn, solve_dtype
from geode.coarse.truth import FAMILIES, Bodies, FineBody, gather_bodies, held_by_one_face, march, simulate

DENSE_UP_TO = 3000  # dofs


def _steps(mesh: BoxMesh, free: Tensor):
    dtype = solve_dtype(mesh.device)
    return DenseSteps(mesh, free, dtype) if mesh.dofs <= DENSE_UP_TO else CycleSteps(Nested(mesh, 2), free, dtype)


def _free(mesh: BoxMesh, count: int) -> Tensor:
    nodes = held_by_one_face(mesh, count)
    return nodes[..., None].expand(nodes.shape + (mesh.dim,)).flatten(1)


def _spread(errors: Tensor) -> dict:
    return {"median": float(errors.median()), "mean": float(errors.mean()), "worst": float(errors.max()), "bodies": len(errors)}


def _apart(a: Tensor, b: Tensor) -> Tensor:
    return (a - b).norm(dim=1) / b.norm(dim=1)


def _clock(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def coarse_energies(maker: CoarseMaker, bodies: Bodies) -> dict[str, Energy]:
    with torch.no_grad():
        made = maker(bodies.young, bodies.poisson, *bodies.by_cell())
    return {"theory": classical_energy(*bodies.by_cell(), bodies.dim), "geode": made}


def statics(maker: CoarseMaker, bodies: Bodies) -> dict:
    shape = tuple(bodies.young.shape[1:])
    nested = Nested(BoxMesh(shape, 1.0 / shape[0], bodies.young.device), maker.cfg.block)
    load, mean, free = bodies.by_dof()
    out = {}
    for name, energy in coarse_energies(maker, bodies).items():
        found = equilibrium(nested.coarse, energy, load, free, _steps(nested.coarse, free), tol=1e-5)
        error = _apart(nested.read(nested.prolong(found.u)), mean)
        out[name] = _spread(torch.where(found.ok, error, torch.ones_like(error))) | {"settled": int(found.ok.sum())}
    return out


def worth(maker: CoarseMaker, bodies: Bodies, fine: FineBody) -> dict:
    """`theory/k` is theory with k fine cells to each of its own along every axis; seconds are for the whole batch."""
    at, mesh, count = fine.nested, fine.nested.fine, len(bodies)
    device, mean = bodies.young.device, bodies.mean.flatten(1)
    young, poisson = bodies.young.double(), bodies.poisson.double()
    out = {}

    def solve(name: str, nested: Nested, energy: Energy, made_in: float) -> None:
        free, load = _free(nested.coarse, count), nested.restrict(fine.load)
        start = _clock(device)
        found = equilibrium(nested.coarse, energy, load, free, _steps(nested.coarse, free), tol=1e-5)
        seconds = _clock(device) - start
        error = _apart(at.read(nested.prolong(found.u)), mean)
        out[name] = _spread(torch.where(found.ok, error, torch.ones_like(error)))
        out[name] |= {"cells": nested.coarse.cells, "solve_seconds": seconds, "once_seconds": made_in}

    start = _clock(device)
    stiffness = block_stiffness(young, poisson, at)
    plain = plain_part(stiffness, bodies.dim)
    theory = _clock(device) - start
    with torch.no_grad():
        made = maker(bodies.young, bodies.poisson, stiffness, plain)
    solve("geode", at, made, _clock(device) - start)
    solve(f"theory/{at.block}", at, classical_energy(stiffness, plain, bodies.dim), theory)
    size = at.block // 2
    while size >= 2:
        nested, start = Nested(mesh, size), _clock(device)
        stiffness = block_stiffness(young, poisson, nested)
        energy = classical_energy(stiffness, plain_part(stiffness, bodies.dim), bodies.dim)
        solve(f"theory/{size}", nested, energy, _clock(device) - start)
        size //= 2
    start = _clock(device)
    equilibrium(mesh, fine.energy, fine.load, fine.free, CycleSteps(at, fine.free, solve_dtype(device)), tol=1e-5)
    out["truth"] = {"median": 0.0, "cells": mesh.cells, "solve_seconds": _clock(device) - start, "once_seconds": 0.0, "bodies": count}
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
        start = _clock(device)
        path = [read(u) for u in march(on, energy, push, free, solver, cell_mass / pace[:, None, None, None], dt, steps)]
        return torch.stack(path, 1).flatten(1), _clock(device) - start

    true, seconds = follow(mesh, fine.energy, load, fine.free, mass, CycleSteps(nested, fine.free, solve_dtype(device)), nested.read)
    out, small, free = {"truth": {"seconds": seconds}}, nested.gather(mass), _free(coarse, count)
    for name, energy in coarse_energies(maker, bodies).items():
        path, seconds = follow(coarse, energy, nested.restrict(load), free, small, _steps(coarse, free), lambda u: nested.read(nested.prolong(u)))
        out[name] = _spread(_apart(path, true)) | {"seconds": seconds}
    return out


def aim(maker: CoarseMaker, bodies: Bodies, fine: FineBody, rng: torch.Generator, reach: float = 0.12, rounds: int = 20) -> dict:
    """Shapes made by hidden forces are asked for; the forces found on the coarse mesh are then tried on the fine one."""
    nested, count, device = fine.nested, len(bodies), bodies.young.device
    mesh, coarse, dim = nested.fine, nested.coarse, bodies.dim
    side = torch.linspace(-0.5, 0.5, mesh.node_shape[1], dtype=torch.float64, device=device)
    side = side.reshape((1, -1) + (1,) * (dim - 2)).expand(mesh.node_shape).reshape(-1)
    share = mesh.shares()
    kinds = []  # an even push along each axis, and one that turns over from side to side
    for a in range(dim):
        for along in (torch.ones_like(side), side):
            push = torch.zeros(mesh.nodes, dim, dtype=torch.float64, device=device)
            push[:, a] = along
            kinds.append(push.reshape(-1) * share[0])
    kinds = torch.stack(kinds, 1)  # (dofs, kinds)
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
        force, u, start = torch.zeros_like(hidden), None, _clock(device)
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
        seconds = _clock(device) - start
        got, ok = shape_of(last)
        error = _apart(got, asked)[real & ok]
        out[name] = _spread(error) | {"seconds": seconds}
    return out


def run_bench(
    maker: CoarseMaker, cells: int, device: torch.device | str = "cpu", bodies: int = 64, few: int = 8, seed: int = 9_000_000,
    gauge: Optional[Gauge] = None, sets: Optional[dict[str, Bodies]] = None,
) -> dict:  # fmt: skip
    """The whole table. `bodies` are settled for each family, `few` followed in time and aimed; `sets` may bring some."""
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
    with gauge.phase("simulate"):
        rng = torch.Generator(device).manual_seed(seed + 100)
        some, fine = simulate(rng, FAMILIES["same"], few, cfg.dim, cfg.block, cells)
    with gauge.phase("test"):
        out["worth"], out["motion"] = worth(maker, some, fine), motion(maker, some, fine)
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
    """The table as Markdown."""

    def pct(x: float) -> str:
        return f"{100 * x:.1f}%"

    cfg = payload["config"]
    lines = [f"### GEODE {payload['generation']} {cfg['edition'].capitalize()}, {cfg['dim']}D, {payload['parameters']:,} parameters", "",
             "| settled shapes | bodies | theory | GEODE | GEODE mean | GEODE worst |", "|---|---:|---:|---:|---:|---:|"]  # fmt: skip
    for name, row in payload["statics"].items():
        t, g = row["theory"], row["geode"]
        lines.append(f"| {name} | {g['bodies']} | {pct(t['median'])} | **{pct(g['median'])}** | {pct(g['mean'])} | {pct(g['worst'])} |")
    lines += ["", "| mesh | cells | error | solve (s) | once per body (s) |", "|---|---:|---:|---:|---:|"]
    for name, row in payload["worth"].items():
        lines.append(f"| {name} | {row['cells']:,} | {pct(row['median'])} | {row['solve_seconds']:.3f} | {row['once_seconds']:.3f} |")
    lines += ["", "| test | theory | GEODE | GEODE (s) |", "|---|---:|---:|---:|"]
    for name in ("motion", "aim"):
        t, g = payload[name]["theory"], payload[name]["geode"]
        lines.append(f"| {name} | {pct(t['median'])} | **{pct(g['median'])}** | {g['seconds']:.2f} |")
    lines.append(f"\nThe fine mesh took {payload['motion']['truth']['seconds']:.2f} s to follow the same motion.")
    return "\n".join(lines)
