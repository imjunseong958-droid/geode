"""The shape a body takes: the lowest point of its energy, found by Newton's method on whole batches of bodies.

Two ways to solve for a Newton step share one loop: a dense factorisation, for coarse meshes, and conjugate gradients
under a two-level cycle, for fine ones. Either way the engine itself measures what force is left over.
"""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import Tensor

from geode.coarse.elements import BoxMesh, Energy


@dataclass
class Inertia:
    """What resists a change of motion over one implicit step: `1/(2 dt^2) (u - guess)^T M (u - guess)`."""

    cell_mass: Tensor  # (body, cell, corner, corner)
    guess: Tensor  # where the body would coast to, (body, dofs)
    dt: float


@dataclass
class Solved:
    u: Tensor
    left: Tensor  # the force left over, against the load, per body
    ok: Tensor
    steps: int
    inner: int = 0  # conjugate-gradient iterations over all steps


class Nested:
    """A coarse mesh whose every cell holds `block` fine cells along each axis."""

    def __init__(self, fine: BoxMesh, block: int):
        if any(n % block for n in fine.shape):
            raise ValueError(f"{fine.shape} cells do not divide into blocks of {block}")
        self.fine, self.block = fine, block
        self.coarse = BoxMesh(tuple(n // block for n in fine.shape), fine.side * block, fine.device)
        dim, places = fine.dim, list(itertools.product(range(block), repeat=fine.dim))
        corners = list(itertools.product((0, 1), repeat=dim))
        table = [[[math.prod((x + c) / block if big else 1 - (x + c) / block for x, c, big in zip(place, corner, to))
                   for to in corners] for corner in corners] for place in places]  # fmt: skip
        self.inside = torch.tensor(table, dtype=torch.float64, device=fine.device)  # (place, fine corner, coarse corner)
        self.axes = [self._line(n) for n in fine.shape]

    def _line(self, n: int) -> Tensor:
        """Coarse hat functions along one axis, at the fine nodes."""
        x = torch.arange(n + 1, dtype=torch.float64, device=self.fine.device)[:, None] / self.block
        return (1 - (x - torch.arange(n // self.block + 1, device=x.device)[None]).abs()).clamp_min(0)

    def _along(self, maps: list[Tensor], v: Tensor) -> Tensor:
        for a, m in enumerate(maps):
            v = torch.movedim(torch.tensordot(m.to(v.dtype), v, dims=([1], [a + 1])), 0, a + 1)
        return v

    def blocks(self, cells: Tensor) -> Tensor:
        """(body, *fine cells, ...) gathered as (body, coarse cell, place, ...)."""
        b, d, tail = self.block, self.fine.dim, cells.shape[1 + self.fine.dim :]
        cut = cells.reshape((cells.shape[0],) + tuple(x for n in self.coarse.shape for x in (n, b)) + tail)
        order = [0] + [1 + 2 * a for a in range(d)] + [2 + 2 * a for a in range(d)] + list(range(1 + 2 * d, cut.dim()))
        return cut.permute(order).reshape((cells.shape[0], self.coarse.cells, b**d) + tail)

    def prolong(self, u: Tensor) -> Tensor:
        """A coarse motion at the fine nodes, both (body, dofs)."""
        shape = (u.shape[0],) + self.coarse.node_shape + (-1,)
        return self._along(self.axes, u.reshape(shape)).reshape(u.shape[0], -1)

    def restrict(self, f: Tensor) -> Tensor:
        """The coarse load that does the same work as a fine one."""
        shape = (f.shape[0],) + self.fine.node_shape + (-1,)
        return self._along([m.T for m in self.axes], f.reshape(shape)).reshape(f.shape[0], -1)

    def readout_axes(self) -> list[Tensor]:
        out = []
        for m in self.axes:
            w = torch.ones(m.shape[0], 1, dtype=m.dtype, device=m.device)
            w[0] = w[-1] = 0.5
            out.append((w * m / (w * m).sum(0)).T)
        return out

    def read(self, u: Tensor) -> Tensor:
        """The mean motion round each coarse node: all of a fine motion that a coarse mesh can be asked to know."""
        shape = (u.shape[0],) + self.fine.node_shape + (-1,)
        return self._along(self.readout_axes(), u.reshape(shape)).reshape(u.shape[0], -1)

    def unread(self, mean: Tensor) -> Tensor:
        """The coarse motion whose own means are `mean`."""
        maps = [torch.linalg.inv(r @ m) for r, m in zip(self.readout_axes(), self.axes)]
        return self._along(maps, mean.reshape((mean.shape[0],) + self.coarse.node_shape + (-1,))).reshape(mean.shape[0], -1)

    def gather(self, fine_cell_matrices: Tensor) -> Tensor:
        """Every coarse cell's matrix out of its fine cells' ones, on dofs or on corners alike."""
        size = fine_cell_matrices.shape[-1]
        small = self.blocks(fine_cell_matrices.reshape((-1,) + self.fine.shape + (size, size)))
        into = self.inside.to(small.dtype)
        if size != self.fine.corners:
            into = torch.einsum("pab,ij->paibj", into, torch.eye(self.fine.dim, dtype=into.dtype, device=into.device))
            into = into.reshape(into.shape[0], size, size)
        return torch.einsum("pab,mcpaj->mcbj", into, small @ into)


def factor_of(a: Tensor, tries: int = 14) -> Tensor:
    """A factor of `a`, with as much of its diagonal added as makes it positive."""
    lift, mean = torch.zeros(a.shape[0], dtype=a.dtype, device=a.device), a.diagonal(dim1=1, dim2=2).mean(1)
    eye = torch.eye(a.shape[1], dtype=a.dtype, device=a.device)
    for _ in range(tries):
        factor, bad = torch.linalg.cholesky_ex(a + lift[:, None, None] * eye)
        if not bool((bad > 0).any()):
            return factor
        lift = torch.where(bad > 0, torch.maximum(10 * lift, 1e-4 * mean), lift)
    return factor


def solve_with(factor: Tensor, asked: Tensor) -> Tensor:
    """Solve with the matrix whose lower Cholesky factor is given, (body, dofs, forces) at a time.

    By two triangular solves, not `torch.cholesky_solve` or `cholesky_inverse`: for a batch those go to MAGMA, which the
    builds on Kaggle hold no kernels of for a T4 ("no kernel image is available"). Triangular ones go to cuBLAS, but for
    more than eight matrices of over 512, hence the slices.
    """
    if factor.shape[0] > 8 and factor.shape[-1] > 512:
        return torch.cat([solve_with(f, a) for f, a in zip(factor.split(8), asked.expand(factor.shape[0], -1, -1).split(8))])
    half = torch.linalg.solve_triangular(factor, asked, upper=False)
    return torch.linalg.solve_triangular(factor.transpose(-1, -2), half, upper=True)


class DenseSteps:
    """Newton steps by factorising the whole matrix."""

    def __init__(self, mesh: BoxMesh, free: Tensor, dtype: torch.dtype = torch.float64):
        self.mesh, self.free, self.dtype = mesh, free.double(), dtype

    def only(self, at: Tensor) -> "DenseSteps":
        """The same for some of the bodies."""
        some = copy.copy(self)
        some.free = self.free[at]
        return some

    def matrix(self, cells: Tensor) -> Tensor:
        keep = self.free.to(cells.dtype)
        return self.mesh.assemble(cells) * keep[:, :, None] * keep[:, None, :] + torch.diag_embed(1 - keep)

    def __call__(self, cells: Tensor, over: Tensor, tol: float) -> tuple[Tensor, int]:
        size = over.norm(dim=1, keepdim=True).clamp_min(1e-300)
        factor = factor_of(self.matrix(cells.to(self.dtype)))
        return solve_with(factor, (over / size).to(self.dtype)[:, :, None])[:, :, 0].to(over.dtype) * size, 0


class CycleSteps:
    """Newton steps by conjugate gradients under one symmetric cycle: smooth, correct on the coarse mesh, smooth."""

    def __init__(self, nested: Nested, free: Tensor, dtype: torch.dtype = torch.float64, degree: int = 3, most: int = 400):
        self.nested, self.dtype, self.degree, self.most = nested, dtype, degree, most
        self.free = free.to(dtype)
        d = nested.fine.dim
        coarse_free = free.reshape((-1,) + nested.fine.node_shape + (d,))[(slice(None),) + (slice(None, None, nested.block),) * d]
        self.coarse = DenseSteps(nested.coarse, coarse_free.reshape(free.shape[0], -1))

    def only(self, at: Tensor) -> "CycleSteps":
        some = copy.copy(self)
        some.free, some.coarse = self.free[at], self.coarse.only(at)
        return some

    def __call__(self, cells: Tensor, over: Tensor, tol: float) -> tuple[Tensor, int]:
        """`over` is one force a body, (body, dofs), or many at once, (body, dofs, forces)."""
        if over.dim() == 2:
            step, count = self(cells, over[:, :, None], tol)
            return step[:, :, 0], count
        mesh, d, dtype, many = self.nested.fine, self.nested.fine.dim, self.dtype, over.shape[2]
        cells, free = cells.to(dtype), self.free
        keep = free[:, mesh.cell_dofs]
        cells = cells * keep[..., :, None] * keep[..., None, :]
        size = over.norm(dim=1, keepdim=True).clamp_min(1e-300)
        b = (over / size).to(dtype)

        def apply(v: Tensor) -> Tensor:
            return mesh.scatter(cells @ v[:, mesh.cell_dofs])

        corner = cells.reshape(cells.shape[:2] + (mesh.corners, d, mesh.corners, d)).diagonal(dim1=2, dim2=4)  # (b, c, d, d, corner)
        diag = torch.zeros(b.shape[0], mesh.nodes, d, d, dtype=dtype, device=b.device)
        diag.index_add_(1, mesh.cell_nodes.reshape(-1), corner.permute(0, 1, 4, 2, 3).reshape(b.shape[0], -1, d, d))
        diag = diag + torch.diag_embed(1 - free.reshape(b.shape[0], -1, d))
        factor, bad = torch.linalg.cholesky_ex(diag)
        eye = torch.eye(d, dtype=dtype, device=b.device)
        size_of = diag.abs().sum((2, 3))[..., None, None]  # stands in where a node alone would rather move
        half = torch.linalg.solve_triangular(torch.where(bad[..., None, None] > 0, eye, factor), eye, upper=False)
        inverse = torch.where(bad[..., None, None] > 0, eye / size_of, half.transpose(-1, -2) @ half)

        def scale(v: Tensor) -> Tensor:
            return (inverse @ v.reshape(v.shape[0], -1, d, v.shape[2])).reshape(v.shape)

        def on_nodes(v: Tensor) -> Tensor:
            return v.reshape(v.shape[0], -1, d * many)

        v = (torch.sin(torch.arange(b.shape[1], dtype=dtype, device=b.device) * 1.7 + 0.3) * free)[:, :, None]
        top = torch.ones(b.shape[0], 1, 1, dtype=dtype, device=b.device)
        for _ in range(10):
            w = scale(apply(v))
            top = w.norm(dim=1, keepdim=True) / v.norm(dim=1, keepdim=True).clamp_min(1e-30)
            v = w / w.norm(dim=1, keepdim=True).clamp_min(1e-30)
        top = 1.15 * top
        mid, half = 0.55 * top, 0.45 * top  # smooth the upper nine tenths of the spectrum

        def smooth(r: Tensor) -> Tensor:
            step = scale(r) / mid
            z, rho = step, half / mid
            for _ in range(self.degree - 1):
                nxt = 1 / (2 * mid / half - rho)
                step = nxt * rho * step + 2 * nxt / half * scale(r - apply(z))
                z, rho = z + step, nxt
            return z

        factor = factor_of(self.coarse.matrix(self.nested.gather(cells)))
        coarse_free, free = self.coarse.free.to(dtype)[:, :, None], free[:, :, None]

        def cycle(r: Tensor) -> Tensor:
            z = smooth(r)
            low = self.nested.restrict(on_nodes(r - apply(z))).reshape(b.shape[0], -1, many)
            low = solve_with(factor, low * coarse_free) * coarse_free
            z = z + self.nested.prolong(on_nodes(low)).reshape(z.shape) * free
            return z + smooth(r - apply(z))

        x, r = torch.zeros_like(b), b
        z = cycle(r)
        p, rz = z, (r * z).sum(1, keepdim=True)
        live = torch.ones_like(rz, dtype=torch.bool)
        count = 0
        for count in range(1, self.most + 1):
            ap = apply(p)
            bend = (p * ap).sum(1, keepdim=True)
            down = bend > 0  # else the energy curves downward along p: stop there, with what is found so far
            x = torch.where(live & ~down & (x.abs().sum(1, keepdim=True) == 0), z, x)
            live = live & down
            a = torch.where(live, rz / bend, torch.zeros_like(rz))
            x, r = x + a * p, r - a * ap
            live = live & (r.norm(dim=1, keepdim=True) > tol)
            if not bool(live.any()):
                break
            z = cycle(r)
            new = (r * z).sum(1, keepdim=True)
            p, rz = torch.where(live, z + new / rz * p, p), torch.where(live, new, rz)
        return x.to(over.dtype) * size, count


def equilibrium(
    mesh: BoxMesh,
    energy: Energy,
    load: Tensor,
    free: Tensor,
    steps: DenseSteps | CycleSteps,
    start: Optional[Tensor] = None,
    inertia: Optional[Inertia] = None,
    tol: float = 1e-7,
    most: int = 50,
) -> Solved:
    """Where the energy less the work of `load` is lowest, with the dofs that are not `free` held still."""
    energy, keep = energy.detach(), free.to(load.dtype)
    u = torch.zeros_like(load) if start is None else start * keep
    mass = None if inertia is None else mesh.spread(inertia.cell_mass / inertia.dt**2)
    guess = None if inertia is None else inertia.guess

    def height(u: Tensor) -> Tensor:
        value = mesh.energy(u, energy) - (load * u).sum(1)
        if mass is not None:
            off = (u - guess)[:, mesh.cell_dofs]
            value = value + 0.5 * (off * (mass @ off[..., None])[..., 0]).sum((1, 2))
        return torch.where(torch.isfinite(value), value, torch.full_like(value, math.inf))

    def slope(u: Tensor, stiffness: bool) -> tuple[Tensor, Optional[Tensor]]:
        force, cells = mesh.force_and_stiffness(u, energy, stiffness)
        if mass is not None:
            off = (u - guess)[:, mesh.cell_dofs]
            force = force + mesh.scatter((mass @ off[..., None])[..., 0])
            cells = None if cells is None else cells + mass
        return (load - force) * keep, cells

    at = height(u)
    lost = ~torch.isfinite(at)
    if bool(lost.any()):  # a start with a cell turned inside out
        u = torch.where(lost[:, None], torch.zeros_like(u), u)
        at = height(u)
    size = (load * keep).norm(dim=1)
    if mass is not None:
        size = size + slope(torch.zeros_like(u), False)[0].norm(dim=1)
    size = size.clamp_min(1e-300)
    count = inner = 0
    stuck = torch.zeros_like(lost)
    # Bodies already settled leave the batch once they are half of it, so that a few slow ones do not hold up the rest.
    who, all_u, all_left = torch.arange(u.shape[0], device=u.device), u.clone(), torch.zeros_like(at)
    while True:
        over, cells = slope(u, True)
        left = over.norm(dim=1) / size
        live = (left > tol) & ~stuck
        going = int(live.sum())
        if count >= most or 2 * going <= len(who):
            all_u[who], all_left[who] = u, left
            if count >= most or going == 0:
                return Solved(all_u, all_left, all_left <= tol, count, inner)
            who, u, at, size, load, keep, stuck = (t[live] for t in (who, u, at, size, load, keep, stuck))
            energy, steps, over, cells, left = energy.map(lambda t: t[live]), steps.only(live), over[live], cells[live], left[live]
            mass, guess = (None, None) if mass is None else (mass[live], guess[live])
            live = torch.ones_like(stuck)
        # A step need be no better solved than the force left over is small.
        step, used = steps(cells, over, float(left[live].max().sqrt().clamp(1e-6, 0.1)))
        count, inner = count + 1, inner + used
        down = (step * over).sum(1)
        good = live & torch.isfinite(down) & (down > 0)
        # Under a weak load the energy is a small difference of large terms, and cannot tell gains below their rounding.
        blur = 2 * torch.finfo(at.dtype).eps * mesh.dim * mesh.weight * energy.mu.sum((1, 2))
        stuck = stuck | (live & ~good)
        a, done = torch.ones_like(at), ~good
        for _ in range(30):
            to = u + a[:, None] * torch.where(good[:, None], step, torch.zeros_like(step))
            new = height(to)
            took = ~done & (new <= at - 1e-4 * a * down + 1e-12 * at.abs() + blur)
            u, at, done = torch.where(took[:, None], to, u), torch.where(took, new, at), done | took
            if bool(done.all()):
                break
            a = torch.where(done, a, 0.5 * a)
        stuck = stuck | ~done


def _solver(matrix: Tensor, dtype: torch.dtype) -> tuple[Callable[[Tensor], Tensor], Tensor]:
    """A way to solve with a positive `matrix`, (body, dofs, forces) at a time, and for which bodies it is positive."""
    factor, bad = torch.linalg.cholesky_ex(matrix.to(dtype))

    def solve(asked: Tensor) -> Tensor:
        found = solve_with(factor, asked.to(dtype)).to(asked.dtype)
        for _ in range(0 if dtype == torch.float64 else 3):  # what single precision lost
            found = found + solve_with(factor, (asked - matrix @ found).to(dtype)).to(asked.dtype)
        return found

    return solve, bad == 0


def pull_back(
    mesh: BoxMesh, energy: Energy, solved: Solved, free: Tensor, loss_slope: Tensor, dtype: torch.dtype = torch.float64
) -> Tensor:
    """A number whose gradient in `energy` is that of a loss of the shape found, `loss_slope` the loss's in that shape.

    The shape is where forces balance, so a change of the energy moves it by one linear solve with the matrix Newton's
    method ended on; there is no need to go back through the iterations. Bodies that were not solved give nothing.
    """
    keep = free.to(loss_slope.dtype)
    _, cells = mesh.force_and_stiffness(solved.u, energy.detach())
    eye = torch.eye(mesh.dofs, dtype=loss_slope.dtype, device=loss_slope.device)
    # A shape settled at the bottom of its energy has a positive matrix; one balanced on a crest is no answer to learn from.
    solve, good = _solver(torch.where(solved.ok[:, None, None], DenseSteps(mesh, free).matrix(cells), eye), dtype)
    push = solve(-(loss_slope * keep)[:, :, None])[:, :, 0]
    fine = solved.ok & good & torch.isfinite(push).all(1)
    push = torch.where(fine[:, None], push, torch.zeros_like(push)).detach()
    u = solved.u.detach().requires_grad_(True)
    force = torch.autograd.grad(mesh.energy(u, energy).sum(), u, create_graph=True)[0]
    return (force * push).sum()


def nudge(
    mesh: BoxMesh, energy: Energy, u: Tensor, free: Tensor, pushes: Tensor, dtype: torch.dtype = torch.float64
) -> tuple[Tensor, Tensor, Callable[[Tensor], Tensor]]:
    """How bodies in shape `u` move under small forces, both (body, dofs, forces), for which bodies that can be said, and
    the way back: given a loss's slope in those motions, a number whose gradient in `energy` is that of the loss."""
    _, cells = mesh.force_and_stiffness(u, energy)
    keep = free.to(pushes.dtype)[:, :, None]
    solve, good = _solver(DenseSteps(mesh, free).matrix(cells.detach()), dtype)
    moves = solve(pushes * keep)
    good = good & torch.isfinite(moves).all(2).all(1)
    moves = torch.where(good[:, None, None], moves, torch.zeros_like(moves)).detach()

    def back(slope: Tensor) -> Tensor:
        push = solve(-slope * keep)
        push = torch.where(good[:, None, None], push, torch.zeros_like(push))
        return (cells * (push[:, mesh.cell_dofs] @ moves[:, mesh.cell_dofs].transpose(-1, -2)).detach()).sum()

    return moves, good, back
