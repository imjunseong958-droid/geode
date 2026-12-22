"""What theory alone says a block of mixed material is worth: periodic homogenisation.

A block is repeated without end and stretched each way in turn; the energy it then holds is its stiffness. This is
exact for a pattern much finer than a cell, and it is where GEODE 0005 starts from and what it has to beat.
"""

from __future__ import annotations

import torch
from torch import Tensor

from geode.coarse.elements import BoxMesh, Energy, lame, strain_pairs
from geode.coarse.solve import Nested, solve_with

PLAIN = 0.98  # how much of what could be neo-Hookean in a cell is made so


def block_stiffness(young: Tensor, poisson: Tensor, nested: Nested, chunk: int = 256) -> Tensor:
    """The stiffness (body, coarse cell, strains, strains) of every block of fine cells."""
    block, dim, device = nested.block, nested.fine.dim, young.device
    mesh = BoxMesh((block,) * dim, 1.0 / block, device)
    mu, la = lame(nested.blocks(young.double()).flatten(0, 1), nested.blocks(poisson.double()).flatten(0, 1))
    one, none = torch.ones(1, mesh.cells, 1, dtype=torch.float64, device=device), torch.zeros(1, mesh.cells, 1, dtype=torch.float64, device=device)
    rest = torch.zeros(1, mesh.dofs, dtype=torch.float64, device=device)
    per_mu = mesh.force_and_stiffness(rest, Energy(one, none))[1][0, 0]
    per_la = mesh.force_and_stiffness(rest, Energy(none, one))[1][0, 0]

    place = torch.stack(torch.meshgrid(*[torch.arange(block + 1, device=device)] * dim, indexing="ij"), -1).reshape(-1, dim)
    wrapped = torch.zeros(mesh.nodes, dtype=torch.long, device=device)
    for a in range(dim):
        wrapped = wrapped * block + place[:, a] % block
    dofs = (dim * wrapped[mesh.cell_nodes][:, :, None] + torch.arange(dim, device=device)).reshape(mesh.cells, -1)
    size, pairs = dim * block**dim, strain_pairs(dim)
    x = place.double() / block
    pull = torch.zeros(mesh.nodes, dim, len(pairs), dtype=torch.float64, device=device)
    for v, (a, b) in enumerate(pairs):
        pull[:, a, v] += 0.5 * x[:, b]
        pull[:, b, v] += 0.5 * x[:, a]
    pull = pull.reshape(mesh.dofs, -1)[mesh.cell_dofs]  # (cell, dofs of a cell, strains)
    at = (dofs[:, :, None] * size + dofs[:, None, :]).reshape(-1)
    held = torch.arange(size, device=device) >= dim  # one node held, against drifting

    out = []
    for m, n in zip(mu.split(chunk), la.split(chunk)):
        cells = m[:, :, None, None] * per_mu + n[:, :, None, None] * per_la
        whole = torch.zeros(m.shape[0], size * size, dtype=torch.float64, device=device).index_add_(1, at, cells.reshape(m.shape[0], -1))
        whole = whole.reshape(-1, size, size)[:, held][:, :, held]
        force = cells @ pull
        load = torch.zeros(m.shape[0], size, len(pairs), dtype=torch.float64, device=device)
        load.index_add_(1, dofs.reshape(-1), force.reshape(m.shape[0], -1, len(pairs)))
        load = load[:, held]
        give = solve_with(torch.linalg.cholesky(whole), load)
        c = torch.einsum("cks,mckt->mst", pull, force) - load.transpose(1, 2) @ give
        out.append(0.5 * (c + c.transpose(1, 2)))
    return torch.cat(out).reshape(young.shape[0], nested.coarse.cells, len(pairs), len(pairs))


def _plain(dim: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    """`mu`, `la` and the stiffness of a plain material of unit Young's modulus."""
    mu, la = lame(*torch.tensor([[1.0], [0.3]], dtype=torch.float64, device=device))
    v = len(strain_pairs(dim))
    stiffness = torch.diag(torch.cat([2 * mu.expand(dim), mu.expand(v - dim)]))
    stiffness[:dim, :dim] += la
    return mu, la, stiffness


def plain_part(stiffness: Tensor, dim: int) -> Tensor:
    """How stiff a plain material can be and still fit inside each given stiffness."""
    inverse = torch.linalg.inv(torch.linalg.cholesky(_plain(dim, stiffness.device)[2]))
    return torch.linalg.eigvalsh(inverse @ stiffness @ inverse.T)[..., 0]


def split_stiffness(stiffness: Tensor, plain: Tensor, dim: int) -> tuple[Tensor, Tensor, Tensor]:
    """A stiffness as nearly all its plain part, `(mu, la)`, and a rest `U^T U` that is still positive."""
    mu, la, unit = _plain(dim, stiffness.device)
    eye = torch.eye(stiffness.shape[-1], dtype=stiffness.dtype, device=stiffness.device)
    floor = 1e-12 * stiffness.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * eye
    rest = stiffness - (PLAIN * plain)[..., None, None] * unit + floor
    return PLAIN * plain * mu, PLAIN * plain * la, torch.linalg.cholesky(rest).transpose(-1, -2)


def classical_energy(stiffness: Tensor, plain: Tensor, dim: int) -> Energy:
    """The energy of coarse cells of the given stiffness, with nothing learned."""
    mu, la, upper = split_stiffness(stiffness, plain, dim)
    return Energy(mu[..., None], la[..., None], upper[:, :, None])
