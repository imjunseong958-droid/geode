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
KEPT = 1e-6  # beside the largest, the square of a kept motion that some neighbours cannot tell from the others
DONE = 1e-10  # what is left, against what there was, when a search has got as far as double precision goes


def _dot(a: Tensor, b: Tensor) -> Tensor:
    """Column by column."""
    if not a.is_sparse:
        return (a * b).sum(0)
    both = (a * b).coalesce()
    return torch.zeros(a.shape[1], dtype=a.dtype, device=a.device).index_add_(0, both.indices()[1], both.values())


def _times(x: Tensor, scale: Tensor) -> Tensor:
    """`x` with each column taken so many times."""
    if not x.is_sparse:
        return x * scale
    x = x.coalesce()
    return torch.sparse_coo_tensor(x.indices(), x.values() * scale[x.indices()[1]], x.shape, is_coalesced=True)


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
    home: Tensor  # the group of every coarse unknown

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

    def _least(self, x: Tensor, left: Tensor, layers: int, together: bool = False) -> Tensor:
        """Conjugate gradients among motions without a mean; each step sees one layer of neighbours more.

        Forces are problems of their own, and each goes at its own pace. The columns of the spread go `together`: what comes
        out is then linear in the free motions, so a mix of them that costs nothing is still carried for nothing.
        """

        def pace(a: Tensor, b: Tensor) -> Tensor:
            each = _dot(a, b)
            return each.sum().expand(len(each)) if together else each

        left = self.without(left)
        step = near = self.within(self.near(left))
        size = first = pace(left, near)
        for _ in range(layers):
            going = size > DONE**2 * first
            if not bool(going.any()):
                break
            push = self.matrix @ step
            cost = pace(step, push)
            far = torch.where(going, size / torch.where(going, cost, torch.ones_like(cost)), torch.zeros_like(size))
            x, left = x + _times(step, far), self.without(left - _times(push, far))  # or rounding lets the means in
            near = self.within(self.near(left))
            size, last = pace(left, near), size
            step = near + _times(step, torch.where(going, size / torch.where(going, last, torch.ones_like(last)), torch.zeros_like(size)))
        return x

    def off(self, force: Tensor, fine: Tensor, rounds: int = 12) -> Tensor:
        """About how far `fine` is from the true answer in energy, `|u - fine|_K`, from what it leaves over; no truth needed.

        What is left over, `r`, says it exactly: `r^T K^-1 r`. The small system and `near` together stand in for `K^-1` in a few
        rounds of conjugate gradients, and what those have not found yet is put at the most it can be, by the smallest
        eigenvalue they have met. That one is met from above, so this is a sound estimate and not a proof.
        """
        left = force - self.matrix @ fine

        def stand_in(r: Tensor) -> Tensor:
            return self.spread @ torch.linalg.solve(self.small, self.spread.t() @ r) + self.within(self.near(self.without(r)))

        r = left.clone()
        z = stand_in(r)
        size, step, first = _dot(r, z), z, _dot(r, z)
        total, ratios, turns = torch.zeros_like(size), [], []
        for _ in range(rounds):
            push = self.matrix @ step
            far = size / _dot(step, push)
            r = r - _times(push, far)
            z = stand_in(r)
            size, last = _dot(r, z), size
            total = total + far * last
            ratios.append(far)
            turns.append(size / last)
            step = z + _times(step, size / last)
            if bool((size <= DONE * first).all()):
                break
        n, a, b = len(ratios), torch.stack(ratios), torch.stack(turns)
        lanczos = torch.zeros((a.shape[1], n, n), dtype=a.dtype, device=a.device)
        for k in range(n):
            lanczos[:, k, k] = 1 / a[k] + (b[k - 1] / a[k - 1] if k else 0)
            if k:
                lanczos[:, k, k - 1] = lanczos[:, k - 1, k] = b[k - 1].sqrt() / a[k - 1]
        lowest = torch.linalg.eigvalsh(lanczos)[:, 0]
        return (total + size / lowest).sqrt()


def held_inverse(block: Tensor, motions: Tensor) -> Tensor:
    """The inverse of `block` among the motions with no mean, those that do no work against `motions`; nothing for the rest."""
    left, size, _ = torch.linalg.svd(motions, full_matrices=True)
    free = left[:, int((size > FLAT * size[0]).sum()) :]
    return free @ torch.linalg.solve(free.T @ block @ free, free.T)


class _Within:
    """What a spread may be: it stays within `reach` groups, has no mean, and carries the kept motions as they are.

    Cut short and nothing more, a spread no longer moves as one when the body does, and a motion that costs nothing comes to
    cost a great deal. So with `kept` (coarse unknowns, motions) the motions as the coarse unknowns have them, orthonormal,
    `X kept = bent` is asked for, where `bent` is how much more those few motions bend when left to.
    """

    def __init__(self, made: "Shrunk", group: Tensor, kept: Tensor, reach: int):
        self.made, self.group, self.kept = made, group, kept
        count, at = int(group.max()) + 1, group[made.matrix.indices()]
        one = torch.ones(at.shape[1], dtype=made.matrix.dtype, device=group.device)
        near = torch.sparse_coo_tensor(at, one, (count, count)).coalesce()
        wide = near
        for _ in range(reach - 1):
            wide = (wide @ near).coalesce()
        rows = torch.sparse_coo_tensor(torch.stack([torch.arange(len(group), device=group.device), group]), torch.ones_like(group, dtype=one.dtype), (len(group), count))
        columns = torch.sparse_coo_tensor(torch.stack([made.home, torch.arange(len(made.home), device=group.device)]), torch.ones_like(made.home, dtype=one.dtype), (count, len(made.home)))
        self.at = (rows @ wide @ columns).coalesce().indices()
        self.key = self.at[0] * len(made.home) + self.at[1]
        pairs = (wide @ columns).coalesce().indices()  # a group, and a coarse unknown within its reach
        told = torch.zeros((count, kept.shape[1], kept.shape[1]), dtype=kept.dtype, device=kept.device)
        told.index_add_(0, pairs[0], kept[pairs[1], :, None] * kept[pairs[1], None])
        size, way = torch.linalg.eigh(told)
        size = torch.where(size > KEPT * size[:, -1:], 1 / size, torch.zeros_like(size))
        self.back = (way * size[:, None]) @ way.mT

    def sparse(self, values: Tensor) -> Tensor:
        return torch.sparse_coo_tensor(self.at, values, (len(self.group), len(self.made.home)), is_coalesced=True)

    def seen(self, x: Tensor) -> Tensor:
        """The values of sparse `x` within reach."""
        x = x.coalesce()
        key = x.indices()[0] * x.shape[1] + x.indices()[1]
        place = torch.searchsorted(key, self.key).clamp_max(len(key) - 1)
        return torch.where(key[place] == self.key, x.values()[place], torch.zeros_like(x.values()[place]))

    def laid(self, bent: Tensor) -> Tensor:
        """The least spread that has `bent` (unknowns, motions) for the kept motions."""
        return ((bent[:, None] @ self.back[self.group])[self.at[0], 0] * self.kept[self.at[1]]).sum(1)

    def __call__(self, x: Tensor, change: Callable[[Tensor], Tensor]) -> Tensor:
        """The values of sparse `x`, with what is not allowed taken out."""
        values = self.seen(change(x))
        return values - self.laid(self.sparse(values) @ self.kept)


def shrink(
    matrix: Tensor, motions: Tensor, node: Tensor, layers: int = 4, rounds: int = 2,
    group: Optional[Tensor] = None, near: Optional[Callable[[Tensor], Tensor]] = None, reach: Optional[int] = 2,
    cheap: Optional[Tensor] = None,
) -> Shrunk:  # fmt: skip
    """The small system for sparse `matrix`, found in `layers` steps and with no spread wider than `reach` groups.

    `motions` (unknowns, kinds) as for `group_motions`. `cheap` ones of the whole body (`softest`) cost no coarse unknowns:
    the spread is only made to carry them, as it is the `motions`, which takes a `reach`. `node` and `rounds` as for `tied_groups`, whose place a `group` given takes. `near` stands for the inverse close by, any
    symmetric positive map: the inverse of each group among its motions without a mean, unless something better is known.
    With no `reach` every step sees a group further.
    """
    matrix = matrix.coalesce()
    at = matrix.indices()
    on = at[0] == at[1]
    if int(on.sum()) < len(node) or float(matrix.values()[on].min()) <= 0:
        raise ValueError("every unknown must cost something to move: the system is not positive")
    weight = _blocks(matrix, _members(torch.unique(node, return_inverse=True)[1]))
    group = tied_groups(matrix, node, rounds) if group is None else torch.unique(group, return_inverse=True)[1]
    members = _members(group)
    free = group_motions(motions, members, weight)
    home = torch.zeros(free.shape[1], dtype=torch.long, device=node.device)
    home[free.indices()[1]] = group[free.indices()[0]]
    if near is None:
        push, turn = (weight @ free).coalesce(), iter(range(len(members)))

        def held(block: Tensor) -> Tensor:
            k = next(turn)
            return held_inverse(block, push.index_select(0, members[k]).index_select(1, (home == k).nonzero()[:, 0]).to_dense())

        inverse = _blocks(matrix, members, held)
        near = lambda x: inverse @ x  # noqa: E731
    made = Shrunk(matrix, weight, free, free, free, near, home)
    if layers and reach is None:
        made.spread = made._least(free, -(matrix @ free), layers, together=True).coalesce()
    elif layers:
        whole = motions if cheap is None else torch.cat([motions, cheap], 1)
        left, size, turn = torch.linalg.svd(made.mean(whole), full_matrices=False)
        true = size > FLAT * size[0]
        kept, mix = left[:, true], turn[true].T / size[true]
        bent = made.within(whole) @ mix  # as the motions themselves bend; then as they would if only their means were held
        bent = made._least(bent, -(matrix @ (free @ kept + bent)), 2 * layers)
        allowed = _Within(made, group, kept, reach)
        x = allowed.laid(bent)
        step = size = first = None
        for _ in range(layers):
            left = allowed(-(matrix @ (free + allowed.sparse(x))), made.without)
            new = allowed(near(allowed.sparse(left)), made.within)
            size, last = (left * new).sum(), size
            first = size if first is None else first
            if not float(size) > DONE**2 * float(first):
                break
            step = new if step is None else new + size / last * step
            x = x + size / (step * allowed.seen(matrix @ allowed.sparse(step))).sum() * step
        made.spread = (free + allowed.sparse(x)).coalesce()
    small = (made.spread.t() @ (matrix @ made.spread)).to_dense()
    made.small = 0.5 * (small + small.T)
    return made


def softest(matrix: Tensor, motions: Tensor, node: Tensor, count: int = 2, rounds: int = 6, seed: int = 0) -> Tensor:
    """The `count` cheapest motions of the whole body, near enough, (unknowns, count): what `shrink` takes for `cheap`.

    The small system has to be right to within the cheapest motion's cost, or it misses what the body mostly does. Near
    buckling, or drifting almost freely, that cost is next to nothing; carried by the spread, it is right. Two, since what
    bends one way as a rule bends the other as easily.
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


@dataclass
class Ladder:
    """A system shrunk over and over, each small one by the same rule: shrinking twice is shrinking once."""

    steps: list[Shrunk]

    def answer(self, force: Tensor, layers: int = 3) -> tuple[Tensor, Tensor]:
        """`(answer at the top, fine answer)` to forces (unknowns, forces)."""
        forces = [force]
        for step in self.steps:
            forces.append(step.spread.t() @ forces[-1])
        top = found = torch.linalg.solve(self.steps[-1].small, forces[-1])
        for step, asked in zip(reversed(self.steps), reversed(forces[:-1])):
            fine = step.spread @ found
            found = fine + step._least(torch.zeros_like(asked), asked - step.matrix @ fine, layers)
        return top, found

    def mean(self, u: Tensor) -> Tensor:
        for step in self.steps:
            u = step.mean(u)
        return u


def ladder(
    matrix: Tensor, motions: Tensor, node: Tensor, layers: int = 4, rounds: int = 2, most: int = 48, cheap: Optional[Tensor] = None
) -> Ladder:
    """Shrink until no more than `most` unknowns are left, or nothing more is to be put together."""
    steps: list[Shrunk] = []
    while len(node) > most or not steps:
        made = shrink(matrix, motions, node, layers, rounds, cheap=cheap)
        steps.append(made)
        if len(made.small) > 0.8 * len(node):
            break
        matrix, motions, node = made.small.to_sparse_coo(), made.mean(motions), made.home
        cheap = None if cheap is None else made.mean(cheap)
    return Ladder(steps)
