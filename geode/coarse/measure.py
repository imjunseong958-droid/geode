"""How near a coarse answer is to the fine one, and how that is put in numbers.

The error of a body is the size of what its shape is off by, over the size of the true motion. Around it stand the
measures a single number hides: the worst point, the outer surface, the work the load does, and which waves are missed.
"""

from __future__ import annotations

import math
import time

import torch
from torch import Tensor

from geode.coarse.classical import classical_energy
from geode.coarse.elements import BoxMesh, Energy
from geode.coarse.maker import CoarseMaker
from geode.coarse.solve import CycleSteps, DenseSteps, Nested, equilibrium
from geode.coarse.truth import Bodies

DENSE_UP_TO = 3000  # dofs


def solve_dtype(device: torch.device | str) -> torch.dtype:
    """Factorisations are in single precision on a GPU, where double is many times slower; forces are always in double."""
    return torch.float32 if torch.device(device).type == "cuda" else torch.float64


def steps_for(mesh: BoxMesh, free: Tensor) -> DenseSteps | CycleSteps:
    dtype = solve_dtype(mesh.device)
    return DenseSteps(mesh, free, dtype) if mesh.dofs <= DENSE_UP_TO else CycleSteps(Nested(mesh, 2), free, dtype)


def clock(device: torch.device) -> float:
    """The time, once all that was asked of the GPU is done."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def apart(a: Tensor, b: Tensor) -> Tensor:
    """Body by body, how far `a` is from `b`, over the size of `b`."""
    return (a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1)


def spread(errors: Tensor) -> dict:
    """The errors of many bodies in a few numbers; `low` to `high` is where the median lies, 95 times in 100."""
    e = errors.detach().double().cpu()
    again = e[torch.randint(len(e), (1000, len(e)), generator=torch.Generator().manual_seed(0))].median(1).values
    return {"median": float(e.median()), "low": float(again.quantile(0.025)), "high": float(again.quantile(0.975)),
            "mean": float(e.mean()), "p90": float(e.quantile(0.9)), "worst": float(e.max()), "bodies": len(e)}  # fmt: skip


def aspects(found: Tensor, true: Tensor, load: Tensor) -> dict[str, Tensor]:
    """Body by body, what a motion `(body, *nodes, dim)` is off by, seen in several ways; the waves add up to the whole."""
    dim, off = true.shape[-1], found - true
    size = true.flatten(1).norm(dim=1)
    outer = torch.ones(true.shape[1:-1], dtype=torch.bool, device=true.device)
    outer[(slice(1, -1),) * dim] = False
    out = {
        "whole": apart(found, true),
        "worst point": off.norm(dim=-1).flatten(1).amax(1) / true.norm(dim=-1).flatten(1).amax(1),
        "outer surface": apart(found[:, outer], true[:, outer]),
        "work done": ((load * off).flatten(1).sum(1) / (load * true).flatten(1).sum(1)).abs(),
    }
    waves, pitch = off, torch.zeros(true.shape[1:-1], dtype=torch.float64, device=true.device)
    for a in range(dim):
        n = true.shape[1 + a]
        k = torch.arange(n, dtype=torch.float64, device=true.device)
        turn = torch.cos(math.pi * (k + 0.5) * k[:, None] / n) * math.sqrt(2 / n)  # an orthonormal cosine transform
        turn[0] /= math.sqrt(2)
        waves = torch.movedim(torch.tensordot(turn, waves, dims=([1], [1 + a])), 0, 1 + a)
        pitch = torch.maximum(pitch, (k / (n - 1)).reshape((-1,) + (1,) * (dim - 1 - a)))
    for name, low, high in (("long waves", -1.0, 1 / 3), ("middle waves", 1 / 3, 2 / 3), ("short waves", 2 / 3, 1.0)):
        band = (pitch > low + 1e-9) & (pitch <= high + 1e-9)
        out[name] = waves[:, band].flatten(1).norm(dim=1) / size
    return out


def coarse_energies(maker: CoarseMaker, bodies: Bodies) -> dict[str, Energy]:
    with torch.no_grad():
        made = maker(bodies.young, bodies.poisson, *bodies.by_cell())
    return {"theory": classical_energy(*bodies.by_cell(), bodies.dim), "geode": made}


def settle(energy: Energy, bodies: Bodies, block: int) -> tuple[Tensor, Tensor]:
    """The mean motion round each coarse node, `(body, *coarse nodes, dim)`, and which bodies settled."""
    shape = tuple(bodies.young.shape[1:])
    nested = Nested(BoxMesh(shape, 1.0 / shape[0], bodies.young.device), block)
    load, _, free = bodies.by_dof()
    found = equilibrium(nested.coarse, energy, load, free, steps_for(nested.coarse, free), tol=1e-5)
    return nested.read(nested.prolong(found.u)).reshape(bodies.mean.shape), found.ok


def judge(energy: Energy, bodies: Bodies, block: int) -> dict:
    """How well a coarse energy settles these bodies; one that does not settle counts as wholly wrong."""
    found, ok = settle(energy, bodies, block)
    seen = {k: torch.where(ok, v, torch.ones_like(v)) for k, v in aspects(found, bodies.mean, bodies.load).items()}
    return spread(seen["whole"]) | {
        "settled": int(ok.sum()),
        "aspects": {k: float(v.median()) for k, v in seen.items()},
        "errors": [round(float(e), 5) for e in seen["whole"].sort().values],
    }


def statics(maker: CoarseMaker, bodies: Bodies) -> dict:
    """Theory and GEODE on the same coarse mesh."""
    return {name: judge(energy, bodies, maker.cfg.block) for name, energy in coarse_energies(maker, bodies).items()}
