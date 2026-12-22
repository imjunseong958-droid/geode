"""Bodies to learn from, and what truly becomes of them: every answer is a fine simulation, none a formula.

A body is a box of fine cells of mixed material, held by one face and pushed by a smooth force. The fine mesh is solved
until its forces balance; what is kept is the mean motion round each coarse node.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, fields
from typing import Iterator, Optional

import torch
from torch import Tensor

from geode.coarse.classical import block_stiffness, plain_part
from geode.coarse.elements import BoxMesh, Energy, isotropic, strain_pairs
from geode.coarse.solve import CycleSteps, Inertia, Nested, equilibrium


MOST_STEPS = 14  # nine in ten bodies take fewer than ten


@dataclass(frozen=True)
class Family:
    """What a set of bodies is drawn from; ranges are drawn from evenly, body by body."""

    decades: tuple[float, float] = (0.5, 2.5)  # powers of ten between the softest and the stiffest material
    grain: tuple[float, float] = (0.25, 1.0)  # width of the pattern along each axis, in coarse cells
    fill: tuple[float, float] = (0.25, 0.75)  # how much of the body is the stiffer material
    poisson: tuple[float, float] = (0.1, 0.42)
    push: tuple[float, float] = (0.03, 0.2)  # how far the force would move the body if it were linear, in its lengths
    cells: int = 1  # times as many cells along each axis


#: What is learned from, and what is only ever tested on.
FAMILIES = {
    "same": Family(),
    "stiffer": Family(decades=(3.0, 3.5)),
    "harder": Family(push=(0.25, 0.35)),
    "finer": Family(grain=(0.12, 0.2)),
    "bigger": Family(cells=2),
    "plain": Family(decades=(0.0, 0.0)),
}


@dataclass
class Bodies:
    """A batch of bodies. Everything the coarse mesh needs, and what it should come to."""

    young: Tensor  # (body, *fine cells)
    poisson: Tensor
    stiffness: Tensor  # of each coarse cell in theory, (body, *coarse cells, strains, strains)
    plain: Tensor  # the part of it a plain material can have, (body, *coarse cells)
    load: Tensor  # (body, *coarse nodes, dim)
    mean: Tensor  # the true mean motion round each coarse node, alike
    free: Tensor  # (body, *coarse nodes)
    # Small forces, and the mean motion each gives rise to: at rest, and from the shape the load has settled the body in.
    # They need no search, only one more solve with a matrix that is there already, and teach far more than one shape does.
    pushes: Tensor  # (body, *coarse nodes, forces, dim)
    moves: Tensor  # alike
    moves_there: Tensor

    def __len__(self) -> int:
        return self.young.shape[0]

    def map(self, change) -> "Bodies":
        return Bodies(*(change(getattr(self, f.name)) for f in fields(self)))

    def __getitem__(self, at) -> "Bodies":
        return self.map(lambda t: t[at])

    def to(self, device: torch.device | str) -> "Bodies":
        return self.map(lambda t: t.to(device))

    @staticmethod
    def join(parts: list["Bodies"]) -> "Bodies":
        return Bodies(*(torch.cat([getattr(p, f.name) for p in parts]) for f in fields(Bodies)))

    @property
    def dim(self) -> int:
        return self.young.dim() - 1

    def by_cell(self) -> tuple[Tensor, Tensor]:
        return self.stiffness.flatten(1, self.dim), self.plain.flatten(1)

    def known(self) -> tuple[Tensor, ...]:
        """What the maker is given of them."""
        return self.young, self.poisson, *self.by_cell(), self.free

    def by_dof(self) -> tuple[Tensor, Tensor, Tensor]:
        """Load, mean motion and freedom."""
        free = self.free[..., None].expand(self.load.shape)
        return self.load.flatten(1), self.mean.flatten(1), free.flatten(1)

    def turned(self, axes: tuple[int, ...], flip: tuple[bool, ...]) -> "Bodies":
        """The same bodies seen after renaming the axes and mirroring some: physics cannot tell the difference."""
        dim, device = self.dim, self.young.device
        order = [0] + [1 + a for a in axes]
        flips = [1 + i for i, f in enumerate(flip) if f]
        sign = torch.tensor([-1.0 if f else 1.0 for f in flip], dtype=torch.float64, device=device)

        def scalar(t: Tensor) -> Tensor:
            t = t.permute(order + list(range(1 + dim, t.dim())))
            return t.flip(flips) if flips else t

        def vector(t: Tensor) -> Tensor:
            return scalar(t)[..., list(axes)] * sign.to(t.dtype)

        pairs = strain_pairs(dim)
        was = [pairs.index(tuple(sorted((axes[a], axes[b])))) for a, b in pairs]
        s = torch.stack([sign[a] * sign[b] for a, b in pairs])
        stiffness = scalar(self.stiffness)[..., was, :][..., was] * s[:, None] * s
        return Bodies(scalar(self.young), scalar(self.poisson), stiffness, scalar(self.plain), vector(self.load), vector(self.mean), scalar(self.free),
                      vector(self.pushes), vector(self.moves), vector(self.moves_there))  # fmt: skip


def all_turns(dim: int) -> list[tuple[tuple[int, ...], tuple[bool, ...]]]:
    """The 8 ways to lay a square on itself, or the 48 to lay a cube."""
    return [(p, f) for p in itertools.permutations(range(dim)) for f in itertools.product((False, True), repeat=dim)]


def _uniform(rng: torch.Generator, span: tuple[float, float], *shape: int) -> Tensor:
    return span[0] + (span[1] - span[0]) * torch.rand(shape, generator=rng, dtype=torch.float64, device=rng.device)


def draw_materials(rng: torch.Generator, family: Family, count: int, shape: tuple[int, ...], block: int) -> tuple[Tensor, Tensor]:
    """Two materials in a random pattern of random grain: `(young, poisson)`, each (body, *cells)."""
    dim, wide = len(shape), (1,) * len(shape)
    noise = torch.randn((count,) + shape, generator=rng, dtype=torch.float64, device=rng.device)
    damp = torch.zeros((count,) + shape, dtype=torch.float64, device=rng.device)
    for a, n in enumerate(shape):
        width = block * _uniform(rng, family.grain, count).reshape((-1,) + wide)
        wave = 2 * math.pi * torch.fft.fftfreq(n, dtype=torch.float64, device=rng.device)
        damp = damp + 0.5 * (width * wave.reshape((1,) * (a + 1) + (-1,) + (1,) * (dim - a - 1))) ** 2
    axes = tuple(range(1, dim + 1))
    pattern = torch.fft.ifftn(torch.fft.fftn(noise, dim=axes) * torch.exp(-damp), dim=axes).real
    rank = pattern.flatten(1).argsort(1).argsort(1).reshape(pattern.shape).double() / pattern[0].numel()
    stiff = rank >= 1 - _uniform(rng, family.fill, count).reshape((-1,) + wide)
    young = torch.where(stiff, 10 ** _uniform(rng, family.decades, count).reshape((-1,) + wide), 1.0)
    poisson = _uniform(rng, family.poisson, count, 2)
    if family.decades == (0.0, 0.0):
        poisson[:, 1] = poisson[:, 0]
    return young, torch.where(stiff, poisson[:, 1].reshape((-1,) + wide), poisson[:, 0].reshape((-1,) + wide))


def draw_force(rng: torch.Generator, count: int, mesh: BoxMesh) -> Tensor:
    """A smooth force on every part of the body, as (body, dofs)."""
    axes = [torch.linspace(0, 1, n, dtype=torch.float64, device=rng.device) for n in mesh.node_shape]
    place = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, mesh.dim)
    force = torch.randn(count, 1, mesh.dim, generator=rng, dtype=torch.float64, device=rng.device)
    for _ in range(3):
        wave = _uniform(rng, (-2 * math.pi, 2 * math.pi), count, mesh.dim, mesh.dim)
        phase = _uniform(rng, (0.0, 2 * math.pi), count, 1, mesh.dim)
        size = 0.8 * torch.randn(count, 1, mesh.dim, generator=rng, dtype=torch.float64, device=rng.device)
        force = force + size * torch.sin(torch.einsum("na,bai->bni", place, wave) + phase)
    return force.reshape(count, -1) * mesh.shares()


def held_by_one_face(mesh: BoxMesh, count: int) -> Tensor:
    """Which nodes may move: all but those where the first axis begins, (body, *nodes)."""
    first = torch.arange(mesh.node_shape[0], device=mesh.device).reshape((1, -1) + (1,) * (mesh.dim - 1))
    return (first > 0).expand((count,) + mesh.node_shape)


@dataclass
class FineBody:
    """Fine bodies as simulated, for tests that go on from where `Bodies` stops."""

    nested: Nested
    energy: Energy
    load: Tensor
    free: Tensor
    u: Tensor


def small_moves(nested: Nested, steps: CycleSteps, energy: Energy, u: Tensor, pushes: Tensor) -> Tensor:
    """How fine bodies in shape `u` move under small forces, both (body, dofs, forces), to a part in a thousand."""
    mesh, free = nested.fine, steps.free.double()[:, :, None]
    _, cells = mesh.force_and_stiffness(u, energy)
    asked = pushes * free
    found, over, size = torch.zeros_like(asked), asked, asked.norm(dim=1)
    for _ in range(5):  # single precision may not get there in one go
        found = found + steps(cells, over, 5e-4)[0]
        over = asked - mesh.scatter(cells @ found[:, mesh.cell_dofs]) * free
        if bool((over.norm(dim=1) <= 1e-3 * size).all()):
            break
    return found


def _seen(nested: Nested, change, v: Tensor) -> Tensor:
    """Many fine forces or motions, (body, dofs, forces), as `change` gives them to the coarse mesh: (body, *coarse nodes, forces, dim)."""
    fine, c = nested.fine, nested.coarse
    out = change(v.reshape(v.shape[0], fine.nodes, -1))
    return out.reshape((v.shape[0],) + c.node_shape + (fine.dim, -1)).transpose(-1, -2).float()


def simulate(
    rng: torch.Generator, family: Family, count: int, dim: int, block: int, cells: int, inner: Optional[torch.dtype] = None,
    pushes: int = 0, only_small: bool = False,
) -> tuple[Bodies, FineBody]:  # fmt: skip
    """Draw bodies and find their true shapes, to a part in a million of the force on them, and how `pushes` small forces
    move each. With `only_small` the search for the shape is left out, and with it nine tenths of the work: load and mean
    motion are then nought.

    Those not settled in `MOST_STEPS` are left out: in them some soft cell is crushed to a few hundredths of itself, where
    a mesh this fine is no truth either, and one of them would hold up its whole batch.
    """
    device = rng.device
    inner = inner or (torch.float32 if device.type == "cuda" else torch.float64)
    shape = (cells * family.cells * block,) * dim
    fine = BoxMesh(shape, 1.0 / shape[0], device)
    nested = Nested(fine, block)
    young, poisson = draw_materials(rng, family, count, shape, block)
    energy = isotropic(young, poisson)
    free_nodes = held_by_one_face(fine, count)
    free = free_nodes[..., None].expand(free_nodes.shape + (dim,)).reshape(count, -1)
    steps = CycleSteps(nested, free, inner)
    rest = torch.zeros((count, fine.dofs), dtype=torch.float64, device=device)
    load, u, good = rest, rest, torch.ones(count, dtype=torch.bool, device=device)
    if not only_small:
        load = draw_force(rng, count, fine)
        first, _ = steps(fine.force_and_stiffness(rest, energy)[1], load * free, 1e-3)
        size = first.reshape(count, -1, dim).square().sum(2).mean(1).sqrt()
        load = load * (_uniform(rng, family.push, count) / size)[:, None]
        half = equilibrium(fine, energy, 0.5 * load, free, steps, tol=1e-2, most=MOST_STEPS)
        full = equilibrium(fine, energy, load, free, steps, start=half.u, tol=1e-6, most=MOST_STEPS)
        u, good = torch.where(full.ok[:, None], full.u, rest), full.ok

    c = nested.coarse
    nodes = (count,) + c.node_shape
    stiffness = block_stiffness(young, poisson, nested)
    small = [torch.zeros(nodes + (pushes, dim), device=device)] * 3
    if pushes:
        push = draw_force(rng, count * pushes, fine).reshape(count, pushes, -1).transpose(1, 2)
        small[:2] = [_seen(nested, nested.restrict, push), _seen(nested, nested.read, small_moves(nested, steps, energy, rest, push))]
        small[2] = small[2][..., :0, :] if only_small else _seen(nested, nested.read, small_moves(nested, steps, energy, u, push))
    bodies = Bodies(
        young.float(), poisson.float(),
        stiffness.reshape((count,) + c.shape + stiffness.shape[-2:]),
        plain_part(stiffness, dim).reshape((count,) + c.shape),
        nested.restrict(load).reshape(nodes + (dim,)), nested.read(u).reshape(nodes + (dim,)), held_by_one_face(c, count), *small,
    )  # fmt: skip
    kept = FineBody(nested, energy.map(lambda t: t[good]), load[good], free[good], u[good])
    return bodies[good], kept


def gather_bodies(
    seed: int, family: Family, count: int, dim: int, block: int, cells: int, device: torch.device | str = "cpu", batch: int = 16,
    pushes: int = 0, only_small: bool = False,
) -> tuple[Bodies, float]:  # fmt: skip
    """`count` bodies, and what share of those drawn settled; the same seed gives the same ones."""
    rng = torch.Generator(device).manual_seed(seed)
    parts, have, drawn = [], 0, 0
    while have < count:
        parts.append(simulate(rng, family, batch, dim, block, cells, pushes=pushes, only_small=only_small)[0])
        have, drawn = have + len(parts[-1]), drawn + batch
        if drawn >= 20 * count + 100:
            raise RuntimeError(f"only {have} of {drawn} bodies settled")
    return Bodies.join(parts)[slice(count)], have / drawn


def save_bodies(bodies: Bodies, path: str) -> None:
    torch.save({f.name: getattr(bodies, f.name).cpu().clone() for f in fields(bodies)}, path)  # a slice would save its whole


def load_bodies(path: str) -> Bodies:
    return Bodies(**torch.load(path, weights_only=True))


def march(
    mesh: BoxMesh, energy: Energy, load: Tensor, free: Tensor, steps, cell_mass: Tensor, dt: float, count: int, tol: float = 1e-5
) -> Iterator[Tensor]:
    """The body let go from rest under a steady force: its motion after each of `count` implicit steps."""
    u = torch.zeros_like(load)
    speed = torch.zeros_like(load)
    for _ in range(count):
        guess = u + dt * speed
        found = equilibrium(mesh, energy, load, free, steps, start=guess, inertia=Inertia(cell_mass, guess, dt), tol=tol)
        speed = (found.u - u) / dt
        u = found.u
        yield u
