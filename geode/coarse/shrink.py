"""The small system that stands for a large one, whatever the physics: see docs/geode0005_theory.md.

Cloth, solids, rods, rigid bodies, fluids, sound and light all come down, over one step, to `K u = f` with `K` symmetric
and positive: the second derivative of what the step makes least. Unknowns are gathered into groups, and the coarse
unknowns are `U = R u`, the groups' own means and turns. Then

    K_c = P^T K P,    P = the X that makes trace(X^T K X) least while R X = 1

is exact: `K_c U = P^T f` has the mean of the true answer for its answer. `P` fades with distance, so a few layers of
neighbours will do, and an error in `P` comes into `K_c` squared.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import Tensor

FLAT = 1e-6  # motions of a group smaller than this beside its largest are no motions of their own
LOOSE = 0.05  # two groups that drag each other along by less than this part are not joined
DONE = 1e-10  # what is left, against what there was, when a search has got as far as double precision goes


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum() if not a.is_sparse else (a * b).coalesce().values().sum()


def _root(block: Tensor) -> Tensor:
    size, way = torch.linalg.eigh(block)
    return (way * size.clamp_min(1e-12 * size[-1]).sqrt()) @ way.T


def _members(label: Tensor) -> list[Tensor]:
    order = torch.argsort(label, stable=True)
    return list(order.split(torch.bincount(label).tolist()))


def _blocks(matrix: Tensor, members: list[Tensor], change: Callable[[Tensor], Tensor] = lambda b: b) -> Tensor:
    """The blocks of sparse `matrix` on the diagonal, one for each of `members`, each put through `change`; sparse."""
    n = matrix.shape[0]
    label, place = torch.empty(n, dtype=torch.long, device=matrix.device), torch.empty(n, dtype=torch.long, device=matrix.device)
    for k, mine in enumerate(members):
        label[mine], place[mine] = k, torch.arange(len(mine), device=matrix.device)
    at, values = matrix.indices(), matrix.values()
    inside = label[at[0]] == label[at[1]]
    at, values = at[:, inside], values[inside]
    order = torch.argsort(label[at[0]], stable=True)
    count = torch.bincount(label[at[0]], minlength=len(members)).tolist()
    rows, columns, out = [], [], []
    for mine, here, value in zip(members, at[:, order].split(count, 1), values[order].split(count)):
        block = torch.zeros((len(mine),) * 2, dtype=matrix.dtype, device=matrix.device)
        block[place[here[0]], place[here[1]]] = value
        rows.append(mine.repeat_interleave(len(mine)))
        columns.append(mine.repeat(len(mine)))
        out.append(change(block).reshape(-1))
    return torch.sparse_coo_tensor(torch.stack([torch.cat(rows), torch.cat(columns)]), torch.cat(out), matrix.shape).coalesce()


def tied_groups(matrix: Tensor, node: Tensor, rounds: int = 2) -> Tensor:
    """The group of every unknown: those that drag each other along the most are put together, in pairs, `rounds` times.

    `node` tells which unknowns belong together from the start, as the directions of one point do. How tied two are is the
    largest part of the energy of moving either that moving the other can take back, from 0 to 1. What has to be found
    close by is hard to find just where two such are kept apart, and it does not matter what physics tied them.
    """
    matrix = matrix.coalesce()
    label = torch.unique(node, return_inverse=True)[1]
    for _ in range(rounds):
        members = _members(label)
        inverse = _blocks(matrix, members, lambda b: torch.linalg.inv(_root(b)))
        ties = (inverse @ matrix @ inverse).coalesce()
        at, values = label[ties.indices()], ties.values()
        above = at[0] < at[1]
        pairs, which = torch.unique(at[:, above], dim=1, return_inverse=True)
        order = torch.argsort(which, stable=True)
        count = torch.bincount(which, minlength=pairs.shape[1]).tolist()
        place = torch.empty_like(label)
        for mine in members:
            place[mine] = torch.arange(len(mine), device=label.device)
        strength = []
        for (a, b), here, value in zip(pairs.T.tolist(), place[ties.indices()][:, above][:, order].split(count, 1), values[above][order].split(count)):
            block = torch.zeros((len(members[a]), len(members[b])), dtype=matrix.dtype, device=matrix.device)
            block[here[0], here[1]] = value
            strength.append(float(torch.linalg.matrix_norm(block, 2)))
        into, taken = list(range(len(members))), set()
        for tie, a, b in sorted(((-s, a, b) for s, (a, b) in zip(strength, pairs.T.tolist()))):
            if -tie < LOOSE:
                break
            if a not in taken and b not in taken:
                taken |= {a, b}
                into[b] = a
        label = torch.unique(torch.tensor(into, device=label.device)[label], return_inverse=True)[1]
    return label


def group_motions(motions: Tensor, members: list[Tensor], weight: Tensor) -> Tensor:
    """Each group's own free motions, sparse (unknowns, coarse unknowns), made orthonormal in `weight`, sparse.

    `motions` (unknowns, kinds): how each unknown goes when everything shifts, turns or rises as one. A group too small to
    tell two of them apart keeps the ones it can.
    """
    at, to, values, count = [], [], [], 0
    for mine in members:
        root = _root(weight.index_select(0, mine).index_select(1, mine).to_dense())
        left, size, _ = torch.linalg.svd(root @ motions[mine], full_matrices=False)
        left = torch.linalg.solve(root, left[:, size > FLAT * size[0]])
        at.append(mine.repeat_interleave(left.shape[1]))
        to.append(count + torch.arange(left.shape[1], device=mine.device).repeat(len(mine)))
        values.append(left.reshape(-1))
        count += left.shape[1]
    return torch.sparse_coo_tensor(torch.stack([torch.cat(at), torch.cat(to)]), torch.cat(values), (len(motions), count)).coalesce()


@dataclass
class Shrunk:
    """A large system `matrix` and the small one, `small`, that stands for it."""

    matrix: Tensor  # K, sparse
    weight: Tensor  # W, the blocks of K on the diagonal, a node each, by which a group's mean is taken; sparse
    motions: Tensor  # B, sparse; the mean is R = B^T W, and R B = 1
    spread: Tensor  # P, sparse: how the large body goes when one coarse unknown does
    small: Tensor  # K_c = P^T K P
    near: Callable[[Tensor], Tensor]  # what stands for the inverse of K close by

    def mean(self, u: Tensor) -> Tensor:
        return self.motions.t() @ (self.weight @ u)

    def within(self, x: Tensor) -> Tensor:
        """`x` with every group's mean taken out."""
        return x - self.motions @ self.mean(x)

    def without(self, force: Tensor) -> Tensor:
        """`force` with what it does to the groups' means taken out: `within`, the other way round."""
        return force - self.weight @ (self.motions @ (self.motions.t() @ force))

    def answer(self, force: Tensor, layers: int = 0) -> tuple[Tensor, Tensor]:
        """`(coarse answer, fine answer)` to forces (unknowns, forces); the fine one is refined within groups `layers` times.

        The two parts do not work against each other, so what is left of the fine answer can be found apart, and close by.
        """
        coarse = torch.linalg.solve(self.small.to_dense() if self.small.is_sparse else self.small, self.spread.t() @ force)
        fine = self.spread @ coarse
        if layers:
            fine = fine + self._least(torch.zeros_like(force), force - self.matrix @ fine, layers)
        return coarse, fine

    def _least(self, x: Tensor, left: Tensor, layers: int) -> Tensor:
        """Conjugate gradients among motions without a mean; each step sees one layer of neighbours more."""
        left = self.without(left)
        step = near = self.within(self.near(left))
        size = first = _dot(left, near)
        for _ in range(layers):
            if float(size) <= DONE**2 * float(first):
                break
            push = self.matrix @ step
            far = size / _dot(step, push)
            x, left = x + far * step, self.without(left - far * push)  # or rounding lets the means in
            near = self.within(self.near(left))
            size, last = _dot(left, near), size
            step = near + (size / last) * step
        return x


def shrink(
    matrix: Tensor, motions: Tensor, node: Tensor, layers: int = 3, rounds: int = 2, group: Optional[Tensor] = None,
    near: Optional[Callable[[Tensor], Tensor]] = None,
) -> Shrunk:  # fmt: skip
    """The small system for `matrix`, sparse, symmetric and positive; `node` is the node of every unknown.

    Unknowns are put together by how tied they are, unless `group` says how. `near` is where there is something to learn:
    any symmetric positive map that keeps to neighbours will do, the answer is the same in the end, and the nearer it is to
    the inverse the fewer layers it takes. Left out, it is the inverse of each group by itself.
    """
    matrix = matrix.coalesce()
    at = matrix.indices()
    on = at[0] == at[1]
    if int(on.sum()) < len(node) or float(matrix.values()[on].min()) <= 0:
        raise ValueError("every unknown must cost something to move: the system is not positive")
    members = _members(torch.unique(tied_groups(matrix, node, rounds) if group is None else group, return_inverse=True)[1])
    weight = _blocks(matrix, _members(torch.unique(node, return_inverse=True)[1]))
    free = group_motions(motions, members, weight)
    if near is None:
        inverse = _blocks(matrix, members, torch.linalg.inv)
        near = lambda x: inverse @ x  # noqa: E731
    made = Shrunk(matrix, weight, free, free, free, near)
    made.spread = made._least(free, -(matrix @ free), layers).coalesce()
    small = (made.spread.t() @ (matrix @ made.spread)).to_dense()
    made.small = 0.5 * (small + small.T)
    return made


def softest(matrix: Tensor, motions: Tensor, node: Tensor, count: int = 1, rounds: int = 6, seed: int = 0) -> Tensor:
    """The `count` cheapest motions of the whole body, near enough, (unknowns, count), to go beside `motions`.

    The small system has to be right to within the cheapest motion's cost, or it misses what the body mostly does. Near
    buckling, or drifting almost freely, that cost is next to nothing; carried by the coarse unknowns, it is exact.
    """
    rng = torch.Generator().manual_seed(seed)
    ways = torch.randn(len(node), count, dtype=matrix.dtype, generator=rng).to(matrix.device)
    first = shrink(matrix, motions, node)
    for _ in range(rounds):  # the power method on the inverse, by the small system
        asked, found = first.weight @ ways, torch.zeros_like(ways)
        for _ in range(2):
            found = found + first.answer(asked - matrix @ found, 3)[1]
        ways = torch.linalg.qr(found)[0]
    return ways
