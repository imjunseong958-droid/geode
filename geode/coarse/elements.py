"""Cells of a box mesh, in the plane or in space, and the energy a cell can carry.

Every cell is a square or cube with a node at each corner and one quadrature point per corner. The energy at a
point is a function of the deformation gradient `F` alone:

    psi(F) = mu/2 (|F|^2 - d - 2 ln J) + la/2 (ln J)^2      a neo-Hookean part, which never lets a cell turn inside out
           + 1/2 |U e|^2                                    any linear stiffness, `e` the Green strain of `F`
           + sum_k a_k (sqrt(1 + (w_k . e)^2) - 1)          what softens as it stretches, `a_k >= 0`

It depends on `F` through `F^T F`, so turning a body costs nothing; it and its slope are zero at rest, and there its
curvature is never negative. Forces and stiffness are its exact derivatives, so the stiffness matrix is symmetric.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


def strain_pairs(dim: int) -> list[tuple[int, int]]:
    """The order of the strain components: lengths first, then angles."""
    return [(0, 0), (1, 1), (0, 1)] if dim == 2 else [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def lame(young: Tensor, poisson: Tensor) -> tuple[Tensor, Tensor]:
    return young / (2 * (1 + poisson)), young * poisson / ((1 + poisson) * (1 - 2 * poisson))


@dataclass
class Energy:
    """The numbers of `psi`, for every (body, cell, quadrature point); one point may stand for all of a cell's."""

    mu: Tensor
    la: Tensor
    stiff: Optional[Tensor] = None  # U, (..., strains, strains)
    amp: Optional[Tensor] = None  # a_k, (..., ridges)
    ridge: Optional[Tensor] = None  # w_k, (..., ridges, strains)

    def tensors(self) -> list[Tensor]:
        return [t for t in (self.mu, self.la, self.stiff, self.amp, self.ridge) if t is not None]

    def map(self, change) -> "Energy":
        return Energy(*(None if t is None else change(t) for t in (self.mu, self.la, self.stiff, self.amp, self.ridge)))

    def detach(self) -> "Energy":
        return self.map(lambda t: t.detach())


class BoxMesh:
    """`shape` cells of side `side` along each axis. Nodes and cells are numbered with the last axis fastest."""

    def __init__(self, shape: tuple[int, ...], side: float, device: torch.device | str = "cpu"):
        self.shape, self.side, self.dim, self.device = tuple(shape), float(side), len(shape), torch.device(device)
        dim, corners = self.dim, list(itertools.product((0, 1), repeat=len(shape)))
        self.corners = len(corners)
        self.node_shape = tuple(n + 1 for n in shape)
        self.nodes, self.cells = math.prod(self.node_shape), math.prod(self.shape)
        self.dofs = dim * self.nodes
        number = torch.arange(self.nodes, device=self.device).reshape(self.node_shape)
        self.cell_nodes = torch.stack(
            [number[tuple(slice(c, c + n) for c, n in zip(corner, shape))].reshape(-1) for corner in corners], 1
        )
        self.cell_dofs = (dim * self.cell_nodes[:, :, None] + torch.arange(dim, device=self.device)).reshape(self.cells, -1)
        self._at = self.cell_dofs.reshape(-1)

        def shape_1d(corner: int, x: float) -> tuple[float, float]:
            return (x, 1.0) if corner else (1 - x, -1.0)

        gauss = (0.5 - 0.5 / math.sqrt(3), 0.5 + 0.5 / math.sqrt(3))
        slope, value = [], []
        for point in itertools.product(gauss, repeat=dim):
            for corner in corners:
                part = [shape_1d(c, x) for c, x in zip(corner, point)]
                value.append(math.prod(p[0] for p in part))
                slope.append([math.prod(p[1] if a == b else p[0] for b, p in enumerate(part)) / side for a in range(dim)])
        new = dict(dtype=torch.float64, device=self.device)
        self.slope = torch.tensor(slope, **new).reshape(-1, self.corners, dim)  # (point, corner, axis)
        value = torch.tensor(value, **new).reshape(-1, self.corners)
        self.weight = side**dim / self.corners
        self.mass = self.weight * value.T @ value  # of a cell of unit density, (corner, corner)
        eye = torch.eye(dim, **new)
        # d F_ij / d u_ak = 1[i = k] slope_aj
        self.lift = torch.einsum("ik,gaj->gijak", eye, self.slope).reshape(self.corners, dim * dim, -1)
        second = torch.zeros(len(strain_pairs(dim)), dim, dim, dim, dim, **new)
        for v, (a, b) in enumerate(strain_pairs(dim)):
            for i in range(dim):
                second[v, i, a, i, b] = 1.0
                second[v, i, b, i, a] = 1.0
        self.bend = second.reshape(-1, dim * dim, dim * dim)  # the second derivative of each strain in F

    def gradient_of(self, u: Tensor) -> Tensor:
        """`F` at every quadrature point of `u` (body, dofs), as (body, cell, point, dim * dim)."""
        eye = torch.eye(self.dim, dtype=u.dtype, device=u.device).reshape(-1)
        return torch.einsum("gfk,bck->bcgf", self.lift.to(u.dtype), u[:, self.cell_dofs]) + eye

    def _strain(self, f: Tensor) -> tuple[Tensor, Tensor]:
        slope = torch.einsum("vij,...j->...vi", self.bend.to(f.dtype), f)
        rest = torch.tensor([0.5 if a == b else 0.0 for a, b in strain_pairs(self.dim)], dtype=f.dtype, device=f.device)
        return 0.5 * torch.einsum("...vi,...i->...v", slope, f) - rest, slope

    def _volume(self, f: Tensor) -> tuple[Tensor, Tensor]:
        """`J`, and `J F^-T` flattened like `f`."""
        m = f.reshape(f.shape[:-1] + (self.dim, self.dim))
        if self.dim == 2:
            cof = torch.stack([m[..., 1, 1], -m[..., 1, 0], -m[..., 0, 1], m[..., 0, 0]], -1)
        else:
            rows = m.unbind(-2)
            cof = torch.stack([torch.linalg.cross(rows[1], rows[2]), torch.linalg.cross(rows[2], rows[0]),
                               torch.linalg.cross(rows[0], rows[1])], -2).reshape(f.shape)  # fmt: skip
        return (cof[..., : self.dim] * f[..., : self.dim]).sum(-1), cof

    def density(self, f: Tensor, e: Energy) -> Tensor:
        volume, _ = self._volume(f)
        log_j = torch.log(volume)  # nan once a cell has turned inside out, which the solver reads as "too far"
        psi = 0.5 * e.mu * ((f * f).sum(-1) - self.dim - 2 * log_j) + 0.5 * e.la * log_j * log_j
        if e.stiff is not None or e.amp is not None:
            strain, _ = self._strain(f)
            if e.stiff is not None:
                psi = psi + 0.5 * (e.stiff @ strain[..., None])[..., 0].square().sum(-1)
            if e.amp is not None:
                t = (e.ridge @ strain[..., None])[..., 0]
                psi = psi + (e.amp * (t * t / (1 + torch.sqrt(1 + t * t)))).sum(-1)
        return psi

    def energy(self, u: Tensor, e: Energy) -> Tensor:
        """The energy stored in each body."""
        return self.weight * self.density(self.gradient_of(u), e).sum((1, 2))

    def force_and_stiffness(self, u: Tensor, e: Energy, stiffness: bool = True) -> tuple[Tensor, Optional[Tensor]]:
        """The energy's slope (body, dofs) and each cell's stiffness matrix (body, cell, dofs of a cell, same)."""
        d, f = self.dim, self.gradient_of(u)
        volume, cof = self._volume(f)
        log_j, inv = torch.log(volume)[..., None], cof / volume[..., None]
        mu, la = e.mu[..., None], e.la[..., None]
        stress = mu * (f - inv) + la * log_j * inv
        tangent = None
        if stiffness:
            back = inv.reshape(inv.shape[:-1] + (d, d))
            swap = torch.einsum("...il,...kj->...ijkl", back, back).reshape(f.shape + (d * d,))
            eye = torch.eye(d * d, dtype=f.dtype, device=f.device)
            tangent = mu[..., None] * eye + la[..., None] * inv[..., :, None] * inv[..., None, :] + (mu - la * log_j)[..., None] * swap
        if e.stiff is not None or e.amp is not None:
            strain, slope = self._strain(f)
            pull, curve = torch.zeros_like(strain), None
            if e.stiff is not None:
                curve = e.stiff.transpose(-1, -2) @ e.stiff
                pull = (curve @ strain[..., None])[..., 0]
            if e.amp is not None:
                t = (e.ridge @ strain[..., None])[..., 0]
                root = torch.sqrt(1 + t * t)
                pull = pull + ((e.amp * t / root)[..., None, :] @ e.ridge)[..., 0, :]
                more = e.ridge.transpose(-1, -2) @ ((e.amp / root**3)[..., None] * e.ridge)
                curve = more if curve is None else curve + more
            stress = stress + (pull[..., None, :] @ slope)[..., 0, :]
            if stiffness:
                tangent = tangent + slope.transpose(-1, -2) @ (curve @ slope) + torch.einsum("...v,vij->...ij", pull, self.bend.to(f.dtype))
        # A few large products in place of one small one per cell and point.
        lift, size = self.lift.to(f.dtype), self.corners * d
        flat = self.weight * lift.reshape(-1, size)
        force = self.scatter((stress.reshape(-1, flat.shape[0]) @ flat).reshape(u.shape[0], self.cells, size))
        if not stiffness:
            return force, None
        half = torch.stack([tangent[:, :, g].reshape(-1, d * d) @ lift[g] for g in range(self.corners)], 0)
        half = half.reshape(self.corners, -1, d * d, size).permute(1, 3, 0, 2).reshape(-1, flat.shape[0])
        return force, (half @ flat).reshape(u.shape[0], self.cells, size, size)

    def scatter(self, cell_values: Tensor) -> Tensor:
        """Add up what each cell says of its dofs, (body, cell, dofs of a cell) and any one axis more."""
        body, tail = cell_values.shape[0], cell_values.shape[3:]
        out = torch.zeros((body, self.dofs) + tail, dtype=cell_values.dtype, device=cell_values.device)
        return out.index_add_(1, self._at, cell_values.reshape((body, -1) + tail))

    def assemble(self, cell_matrices: Tensor) -> Tensor:
        """The whole matrix, dense: for coarse meshes only."""
        at = (self.cell_dofs[:, :, None] * self.dofs + self.cell_dofs[:, None, :]).reshape(-1)
        out = torch.zeros(cell_matrices.shape[0], self.dofs**2, dtype=cell_matrices.dtype, device=cell_matrices.device)
        return out.index_add_(1, at, cell_matrices.reshape(cell_matrices.shape[0], -1)).reshape(-1, self.dofs, self.dofs)

    def shares(self) -> Tensor:
        """How much of the body each node stands for, (1, dofs)."""
        each = self.side**self.dim / self.corners
        return self.scatter(torch.full((1, self.cells, self.corners * self.dim), each, dtype=torch.float64, device=self.device))

    def spread(self, node_matrix: Tensor) -> Tensor:
        """A (corner, corner) matrix that acts alike on every axis, as a matrix of a cell's dofs."""
        eye = torch.eye(self.dim, dtype=node_matrix.dtype, device=node_matrix.device)
        k = self.corners * self.dim
        return torch.einsum("...ab,ij->...aibj", node_matrix, eye).reshape(node_matrix.shape[:-2] + (k, k))


def isotropic(young: Tensor, poisson: Tensor) -> Energy:
    """The energy of a plain neo-Hookean material given cell by cell, (body, *cells)."""
    mu, la = lame(young.flatten(1).double(), poisson.flatten(1).double())
    return Energy(mu[..., None], la[..., None])
