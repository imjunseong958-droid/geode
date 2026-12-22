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
DONE = 1e-10  # what is left, against what there was, when a search has got as far as double precision goes


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum() if not a.is_sparse else (a * b).coalesce().values().sum()


def _rows(scale: Tensor, x: Tensor) -> Tensor:
    """`diag(scale) x`, for `x` sparse or not."""
    if not x.is_sparse:
        return scale[:, None] * x
    x = x.coalesce()
    return torch.sparse_coo_tensor(x.indices(), x.values() * scale[x.indices()[0]], x.shape, is_coalesced=True)


def group_motions(motions: Tensor, group: Tensor, weight: Tensor) -> Tensor:
    """Each group's own free motions, sparse (unknowns, coarse unknowns), made orthonormal in `weight`.

    `motions` (unknowns, kinds): how each unknown goes when everything shifts, turns or rises as one. A group too small to
    tell two of them apart keeps the ones it can.
    """
    at, to, values, count = [], [], [], 0
    for g in torch.unique(group).tolist():
        mine = torch.nonzero(group == g)[:, 0]
        root = weight[mine].sqrt()
        left, size, _ = torch.linalg.svd(root[:, None] * motions[mine], full_matrices=False)
        left = left[:, size > FLAT * size[0]] / root[:, None]
        at.append(mine.repeat_interleave(left.shape[1]))
        to.append(count + torch.arange(left.shape[1], device=mine.device).repeat(len(mine)))
        values.append(left.reshape(-1))
        count += left.shape[1]
    return torch.sparse_coo_tensor(torch.stack([torch.cat(at), torch.cat(to)]), torch.cat(values), (len(group), count)).coalesce()


@dataclass
class Shrunk:
    """A large system `matrix` and the small one, `small`, that stands for it."""

    matrix: Tensor  # K, sparse
    weight: Tensor  # the diagonal of K, by which a group's mean is taken
    motions: Tensor  # B, sparse; the mean is R = B^T diag(weight), and R B = 1
    spread: Tensor  # P, sparse: how the large body goes when one coarse unknown does
    small: Tensor  # K_c = P^T K P
    near: Callable[[Tensor], Tensor]  # what stands for the inverse of K close by

    def mean(self, u: Tensor) -> Tensor:
        return self.motions.t() @ _rows(self.weight, u)

    def within(self, x: Tensor) -> Tensor:
        """`x` with every group's mean taken out."""
        return x - self.motions @ self.mean(x)

    def without(self, force: Tensor) -> Tensor:
        """`force` with what it does to the groups' means taken out: `within`, the other way round."""
        return force - _rows(self.weight, self.motions @ (self.motions.t() @ force))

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


def shrink(matrix: Tensor, motions: Tensor, group: Tensor, layers: int = 4, near: Optional[Callable[[Tensor], Tensor]] = None) -> Shrunk:
    """The small system for `matrix`, sparse, symmetric and positive, with `group` the group of every unknown.

    `near` is where there is something to learn: any symmetric positive map that keeps to neighbours will do, the answer
    is the same in the end, and the nearer it is to the inverse the fewer layers it takes. Left out, it is the diagonal.
    """
    matrix = matrix.coalesce()
    at = matrix.indices()
    on = at[0] == at[1]
    weight = torch.zeros(matrix.shape[0], dtype=matrix.dtype, device=matrix.device).index_put((at[0][on],), matrix.values()[on])
    if not bool((weight > 0).all()):
        raise ValueError("every unknown must cost something to move: the system is not positive")
    free = group_motions(motions, group, weight)
    made = Shrunk(matrix, weight, free, free, free, near or (lambda x: _rows(1 / weight, x)))
    made.spread = made._least(free, -(matrix @ free), layers).coalesce()
    small = (made.spread.t() @ (matrix @ made.spread)).to_dense()
    made.small = 0.5 * (small + small.T)
    return made
