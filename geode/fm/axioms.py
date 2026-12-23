"""Procedural 8-Axiom Multiphysics Operator Suite (T, D, P, W, E, S, M, R + Coupled Chip P|D|E).

Generates dimensionless-ready SPD discrete operators on 2D/3D exterior complexes for
training, scaling-law evaluation, cross-axiom zero-shot transfer, and OOD stress testing
of `GEODE 0006` (`GeodeFM`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from geode.fm.hodge import DiscreteExteriorComplex, build_grid_complex_2d, build_grid_complex_3d
from geode.fm.whitening import WhitenedOperator, _sparse_diagonal
from geode.spec import (
    AXIOM_DIFFUSION,
    AXIOM_ELASTICITY,
    AXIOM_MAXWELL,
    AXIOM_POISSON,
    AXIOM_REACTION,
    AXIOM_STOKES,
    AXIOM_TRANSPORT,
    AXIOM_WAVE,
)


@dataclass
class AxiomProblem:
    """One multiphysics SPD linear system `K u = rhs` with exterior-calculus metadata."""

    axiom_mask: int
    name: str
    whitened: WhitenedOperator
    coords: Tensor  # (N, dim) float64
    cochain_grade: int  # 0..3
    free_mask: Tensor  # (N,) bool
    rhs: Tensor  # (N,) float64
    V_null: Optional[Tensor] = None  # optional deterministic near-nullspace columns (N, k)
    d0: Optional[Tensor] = None  # optional C^0 -> C^1 coboundary for Hiptmair-Xu Hodge precond


def _random_hetero_field(n: int, coords: Tensor, contrast: float, rng: torch.Generator, ood: bool) -> Tensor:
    """Generate piecewise/smooth heterogeneous positive material field with given contrast ratio."""
    c = coords.to(torch.float64)
    c_norm = (c - c.amin(0)) / (c.amax(0) - c.amin(0)).clamp_min(1e-12)
    field = torch.zeros(n, dtype=torch.float64, device=c.device)
    n_modes = 5 if ood else 3
    for _ in range(n_modes):
        freq = (torch.rand(c.shape[1], generator=rng, dtype=torch.float64) * (4.0 if ood else 2.5) + 0.5) * math.pi
        phase = float(torch.rand(1, generator=rng, dtype=torch.float64)) * 2.0 * math.pi
        w = float(torch.randn(1, generator=rng, dtype=torch.float64))
        field = field + w * torch.sin(c_norm @ freq + phase)
    # Sharp high-contrast channels/inclusions
    thresh = float(torch.rand(1, generator=rng, dtype=torch.float64)) * 0.6 - 0.3
    high = (field > thresh).to(torch.float64)
    if ood:
        # Multi-band / checkerboard-like inclusions with extreme contrast
        log_k = high * math.log(max(contrast, 2.0)) + 0.35 * field.clamp(-2.0, 2.0)
    else:
        log_k = high * math.log(max(contrast, 2.0))
    return torch.exp(log_k)


def _sparse_quad_form(D_op: Tensor, weights: Tensor) -> Tensor:
    """Assemble sparse SPD matrix `D_op^T diag(weights) D_op`."""
    Dc = D_op.coalesce()
    idx = Dc.indices()
    vals = Dc.values() * weights[idx[0]]
    WD = torch.sparse_coo_tensor(idx, vals, Dc.shape, dtype=Dc.dtype, device=Dc.device).coalesce()
    return torch.sparse.mm(Dc.t(), WD).coalesce()


def _add_sparse_diag(K: Tensor, diag: Tensor) -> Tensor:
    n = K.shape[0]
    arange = torch.arange(n, device=K.device)
    D_sp = torch.sparse_coo_tensor(torch.stack([arange, arange]), diag, (n, n), dtype=K.dtype, device=K.device)
    return (K + D_sp).coalesce()


def _boundary_mask_2d(nx: int, ny: int) -> Tensor:
    vx, vy = nx + 1, ny + 1
    gi, gj = torch.meshgrid(torch.arange(vx), torch.arange(vy), indexing="xy")
    gi, gj = gi.reshape(-1), gj.reshape(-1)
    return (gi == 0) | (gi == nx) | (gj == 0) | (gj == ny)


def _boundary_mask_3d(nx: int, ny: int, nz: int) -> Tensor:
    """Boundary mask matching `build_grid_complex_3d` vertex indexing `vid(i,j,k) = (k*vy + j)*vx + i`."""
    vx, vy, vz = nx + 1, ny + 1, nz + 1
    gi, gj, gk = torch.meshgrid(torch.arange(vx), torch.arange(vy), torch.arange(vz), indexing="ij")
    gi, gj, gk = gi.reshape(-1), gj.reshape(-1), gk.reshape(-1)
    order = (gk * vy + gj) * vx + gi
    b_ij = (gi == 0) | (gi == nx) | (gj == 0) | (gj == ny) | (gk == 0) | (gk == nz)
    bmask = torch.empty(vx * vy * vz, dtype=torch.bool)
    bmask[order] = b_ij
    return bmask


def _make_poisson(nx: int, rng: torch.Generator, ood: bool) -> AxiomProblem:
    cplx = build_grid_complex_2d(nx, nx, h=1.0 / nx)
    contrast = (10.0 ** (2.5 + 1.0 * float(torch.rand(1, generator=rng)))) if ood else (10.0 ** (1.0 + 1.5 * float(torch.rand(1, generator=rng))))
    sigma = _random_hetero_field(cplx.n1, cplx.coords1, contrast, rng, ood)
    K = _sparse_quad_form(cplx.d0, sigma)
    bmask = _boundary_mask_2d(nx, nx)
    pin = torch.where(bmask, 1e3 * float(sigma.mean()), 1e-3 * float(sigma.mean()))
    K = _add_sparse_diag(K, pin)
    rhs = torch.randn(cplx.n0, generator=rng, dtype=torch.float64)
    rhs[bmask] = 0.0
    V_null = torch.ones((cplx.n0, 1), dtype=torch.float64) / math.sqrt(cplx.n0)
    return AxiomProblem(
        axiom_mask=AXIOM_POISSON,
        name="P_Poisson",
        whitened=WhitenedOperator.from_matrix(K),
        coords=cplx.coords0,
        cochain_grade=0,
        free_mask=~bmask,
        rhs=rhs,
        V_null=V_null,
    )


def _make_poisson_3d(nx: int, rng: torch.Generator, ood: bool) -> AxiomProblem:
    """3D heterogeneous Poisson operator on a cubic DEC cell complex."""
    cplx = build_grid_complex_3d(nx, nx, nx, h=1.0 / nx)
    contrast = (10.0 ** (2.2 + 0.8 * float(torch.rand(1, generator=rng)))) if ood else (10.0 ** (1.0 + 1.2 * float(torch.rand(1, generator=rng))))
    sigma = _random_hetero_field(cplx.n1, cplx.coords1, contrast, rng, ood)
    K = _sparse_quad_form(cplx.d0, sigma)
    bmask = _boundary_mask_3d(nx, nx, nx)
    pin = torch.where(bmask, 1e3 * float(sigma.mean()), 1e-3 * float(sigma.mean()))
    K = _add_sparse_diag(K, pin)
    rhs = torch.randn(cplx.n0, generator=rng, dtype=torch.float64)
    rhs[bmask] = 0.0
    V_null = torch.ones((cplx.n0, 1), dtype=torch.float64) / math.sqrt(cplx.n0)
    return AxiomProblem(
        axiom_mask=AXIOM_POISSON,
        name="P_Poisson_3D",
        whitened=WhitenedOperator.from_matrix(K),
        coords=cplx.coords0,
        cochain_grade=0,
        free_mask=~bmask,
        rhs=rhs,
        V_null=V_null,
    )


def _make_diffusion(nx: int, rng: torch.Generator, ood: bool) -> AxiomProblem:
    cplx = build_grid_complex_2d(nx, nx, h=1.0 / nx)
    contrast = (10.0 ** (2.5 + 0.8 * float(torch.rand(1, generator=rng)))) if ood else (10.0 ** (1.0 + 1.2 * float(torch.rand(1, generator=rng))))
    kappa = _random_hetero_field(cplx.n1, cplx.coords1, contrast, rng, ood)
    dt = (0.05 if ood else 0.02) * float(1.0 + torch.rand(1, generator=rng))
    K = _sparse_quad_form(cplx.d0, kappa)
    mass = torch.full((cplx.n0,), (1.0 / (nx * nx)) / dt, dtype=torch.float64)
    bmask = _boundary_mask_2d(nx, nx)
    mass[bmask] += 5e2 * float(kappa.mean())
    K = _add_sparse_diag(K, mass)
    rhs = torch.randn(cplx.n0, generator=rng, dtype=torch.float64)
    return AxiomProblem(
        axiom_mask=AXIOM_DIFFUSION,
        name="D_Diffusion",
        whitened=WhitenedOperator.from_matrix(K),
        coords=cplx.coords0,
        cochain_grade=0,
        free_mask=~bmask,
        rhs=rhs,
        V_null=torch.ones((cplx.n0, 1), dtype=torch.float64) / math.sqrt(cplx.n0),
    )


def _make_diffusion_3d(nx: int, rng: torch.Generator, ood: bool) -> AxiomProblem:
    """3D transient heterogeneous diffusion operator on a cubic DEC cell complex."""
    cplx = build_grid_complex_3d(nx, nx, nx, h=1.0 / nx)
    contrast = (10.0 ** (2.2 + 0.8 * float(torch.rand(1, generator=rng)))) if ood else (10.0 ** (1.0 + 1.2 * float(torch.rand(1, generator=rng))))
    kappa = _random_hetero_field(cplx.n1, cplx.coords1, contrast, rng, ood)
    dt = (0.05 if ood else 0.02) * float(1.0 + torch.rand(1, generator=rng))
    K = _sparse_quad_form(cplx.d0, kappa)
    mass = torch.full((cplx.n0,), (1.0 / (nx * nx * nx)) / dt, dtype=torch.float64)
    bmask = _boundary_mask_3d(nx, nx, nx)
    mass[bmask] += 5e2 * float(kappa.mean())
    K = _add_sparse_diag(K, mass)
    rhs = torch.randn(cplx.n0, generator=rng, dtype=torch.float64)
    return AxiomProblem(
        axiom_mask=AXIOM_DIFFUSION,
        name="D_Diffusion_3D",
        whitened=WhitenedOperator.from_matrix(K),
        coords=cplx.coords0,
        cochain_grade=0,
        free_mask=~bmask,
        rhs=rhs,
        V_null=torch.ones((cplx.n0, 1), dtype=torch.float64) / math.sqrt(cplx.n0),
    )


def _assemble_elasticity_2d_components(nx: int, rng: torch.Generator, ood: bool):
    """Assemble 2D Q1 heterogeneous linear elasticity sparse matrix & metadata."""
    vx = nx + 1
    n0 = vx * vx
    ndof = 2 * n0
    h = 1.0 / nx
    gi, gj = torch.meshgrid(torch.arange(vx), torch.arange(vx), indexing="xy")
    coords0 = torch.stack([gi.reshape(-1), gj.reshape(-1)], dim=1).to(torch.float64) * h
    coords_dof = coords0.repeat_interleave(2, dim=0)

    ci, cj = torch.meshgrid(torch.arange(nx), torch.arange(nx), indexing="xy")
    ci, cj = ci.reshape(-1), cj.reshape(-1)
    cell_centers = torch.stack([ci + 0.5, cj + 0.5], dim=1).to(torch.float64) * h
    contrast = (10.0 ** (2.5 + 0.7 * float(torch.rand(1, generator=rng)))) if ood else (10.0 ** (1.0 + 1.2 * float(torch.rand(1, generator=rng))))
    E_cell = _random_hetero_field(nx * nx, cell_centers, contrast, rng, ood)
    nu = 0.44 if ood else (0.22 + 0.14 * float(torch.rand(1, generator=rng)))

    mu0 = 1.0 / (2.0 * (1.0 + nu))
    lam0 = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    C_mat = torch.tensor(
        [[lam0 + 2 * mu0, lam0, 0.0], [lam0, lam0 + 2 * mu0, 0.0], [0.0, 0.0, mu0]],
        dtype=torch.float64,
    )
    gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
    Ke_unit = torch.zeros((8, 8), dtype=torch.float64)
    for xi in gp:
        for eta in gp:
            dN_dxi = torch.tensor([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)], dtype=torch.float64) * (0.25 / (0.5 * h))
            dN_deta = torch.tensor([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)], dtype=torch.float64) * (0.25 / (0.5 * h))
            B = torch.zeros((3, 8), dtype=torch.float64)
            for a in range(4):
                B[0, 2 * a] = dN_dxi[a]
                B[1, 2 * a + 1] = dN_deta[a]
                B[2, 2 * a] = dN_deta[a]
                B[2, 2 * a + 1] = dN_dxi[a]
            Ke_unit += (0.25 * h * h) * (B.T @ C_mat @ B)

    n00 = cj * vx + ci
    n10 = cj * vx + (ci + 1)
    n11 = (cj + 1) * vx + (ci + 1)
    n01 = (cj + 1) * vx + ci
    cell_nodes = torch.stack([n00, n10, n11, n01], dim=1)  # (nc, 4)
    cell_dofs = torch.stack([2 * cell_nodes, 2 * cell_nodes + 1], dim=2).reshape(-1, 8)  # (nc, 8)

    Ke_all = E_cell[:, None, None] * Ke_unit[None, :, :]  # (nc, 8, 8)
    rr = cell_dofs[:, :, None].expand(-1, 8, 8).reshape(-1)
    cc = cell_dofs[:, None, :].expand(-1, 8, 8).reshape(-1)
    K = torch.sparse_coo_tensor(torch.stack([rr, cc]), Ke_all.reshape(-1), (ndof, ndof), dtype=torch.float64).coalesce()

    left = gi.reshape(-1) == 0
    left_dof = left.repeat_interleave(2)
    pin = torch.where(left_dof, 1e4 * float(E_cell.mean()), 1e-4 * float(E_cell.mean()))
    K = _add_sparse_diag(K, pin)

    cx = coords0 - coords0.mean(dim=0, keepdim=True)
    tx = torch.tensor([1.0, 0.0], dtype=torch.float64).repeat(n0)
    ty = torch.tensor([0.0, 1.0], dtype=torch.float64).repeat(n0)
    rot = torch.stack([-cx[:, 1], cx[:, 0]], dim=1).reshape(-1)
    V_null = torch.stack([tx, ty, rot], dim=1)
    return K, coords0, coords_dof, left_dof, V_null, cell_nodes, cell_dofs, E_cell


def _make_elasticity_2d(nx: int, rng: torch.Generator, ood: bool) -> AxiomProblem:
    """2D Q1 heterogeneous linear elasticity (2*n0 DOFs) with high contrast and near-incompressibility in OOD."""
    K, _coords0, coords_dof, left_dof, V_null, _cn, _cd, _ec = _assemble_elasticity_2d_components(nx, rng, ood)
    rhs = torch.randn(K.shape[0], generator=rng, dtype=torch.float64)
    rhs[left_dof] = 0.0
    return AxiomProblem(
        axiom_mask=AXIOM_ELASTICITY,
        name="E_Elasticity",
        whitened=WhitenedOperator.from_matrix(K),
        coords=coords_dof,
        cochain_grade=0,
        free_mask=~left_dof,
        rhs=rhs,
        V_null=V_null,
    )


def _make_coupled_chip_pde(nx: int, rng: torch.Generator, ood: bool) -> AxiomProblem:
    """Genuine coupled Electro-Thermal-Elastic (`P|D|E`, `0x0016`) 3-field block SPD system (4*n0 DOFs).

    DOFs:
        [0 .. n0)       Electrostatic potential `phi` (Poisson `P`)
        [n0 .. 2*n0)    Temperature field `T` (Diffusion `D`)
        [2*n0 .. 4*n0)  2D displacement `(u_x, u_y)` (Linear Elasticity `E`)

    Coupling energies (strictly convex sums of squares -> exact global symmetry & SPD):
        - Seebeck/Peltier electro-thermal edge flux coupling `P <-> D`:
              1/2 sum_e gamma_pd_e * ((d0 phi)_e + beta_pd * (d0 T)_e)^2
        - Thermo-elastic volumetric thermal-expansion coupling `D <-> E` on each Q1 cell:
              1/2 sum_c h^2 * gamma_de_c * (div(u)_c - alpha_th * T_bar_c)^2
    """
    cplx = build_grid_complex_2d(nx, nx, h=1.0 / nx)
    n0 = cplx.n0
    h = 1.0 / nx
    bmask = _boundary_mask_2d(nx, nx)

    # 1. Electrostatics block K_PP
    c_p = (10.0 ** (2.2 + 0.8 * float(torch.rand(1, generator=rng)))) if ood else (10.0 ** (1.0 + 1.2 * float(torch.rand(1, generator=rng))))
    sigma = _random_hetero_field(cplx.n1, cplx.coords1, c_p, rng, ood)
    K_PP = _sparse_quad_form(cplx.d0, sigma)
    pin_p = torch.where(bmask, 1e3 * float(sigma.mean()), 1e-3 * float(sigma.mean()))
    K_PP = _add_sparse_diag(K_PP, pin_p)

    # 2. Thermal diffusion block K_DD
    c_d = (10.0 ** (2.2 + 0.8 * float(torch.rand(1, generator=rng)))) if ood else (10.0 ** (1.0 + 1.2 * float(torch.rand(1, generator=rng))))
    kappa = _random_hetero_field(cplx.n1, cplx.coords1, c_d, rng, ood)
    dt = (0.05 if ood else 0.02) * float(1.0 + torch.rand(1, generator=rng))
    K_DD = _sparse_quad_form(cplx.d0, kappa)
    mass_d = torch.full((n0,), (1.0 / (nx * nx)) / dt, dtype=torch.float64)
    mass_d[bmask] += 5e2 * float(kappa.mean())
    K_DD = _add_sparse_diag(K_DD, mass_d)

    # 3. 2D Elasticity block K_EE (2*n0 DOFs)
    K_EE, coords0, coords_e, left_dof, V_null_e, cell_nodes, cell_dofs, E_cell = _assemble_elasticity_2d_components(
        nx, rng, ood
    )

    # 4. Electro-thermal Seebeck/Peltier coupling (P <-> D): SPD block contribution
    beta_pd = 0.45 if ood else 0.30
    gamma_pd = 0.25 * torch.sqrt((sigma * kappa).clamp_min(1e-12))
    C_PP = _sparse_quad_form(cplx.d0, gamma_pd)
    C_DD = _sparse_quad_form(cplx.d0, gamma_pd * (beta_pd * beta_pd))
    C_PD = _sparse_quad_form(cplx.d0, gamma_pd * beta_pd)

    K_PP_tot = (K_PP + C_PP).coalesce()
    K_DD_tot = (K_DD + C_DD).coalesce()

    # 5. Thermo-elastic volumetric coupling (D <-> E) on each Q1 cell: rank-1 PSD per cell (12x12)
    # w_c = [-alpha_th/4 (x4 for T), dN_dx[0], dN_dy[0], ..., dN_dx[3], dN_dy[3] (x8 for u)]
    alpha_th = 0.35 if ood else 0.20
    dN_dx = torch.tensor([-0.5 / h, 0.5 / h, 0.5 / h, -0.5 / h], dtype=torch.float64)
    dN_dy = torch.tensor([-0.5 / h, -0.5 / h, 0.5 / h, 0.5 / h], dtype=torch.float64)
    w_vec = torch.empty(12, dtype=torch.float64)
    w_vec[:4] = -0.25 * alpha_th
    for a in range(4):
        w_vec[4 + 2 * a] = dN_dx[a]
        w_vec[4 + 2 * a + 1] = dN_dy[a]
    Ke_de_unit = torch.outer(w_vec, w_vec) * (h * h)  # (12, 12) PSD
    gamma_de = 0.20 * E_cell  # (nc,)
    Ke_de_all = gamma_de[:, None, None] * Ke_de_unit[None, :, :]  # (nc, 12, 12)
    de_dofs = torch.cat([n0 + cell_nodes, 2 * n0 + cell_dofs], dim=1)  # (nc, 12)
    rr_de = de_dofs[:, :, None].expand(-1, 12, 12).reshape(-1)
    cc_de = de_dofs[:, None, :].expand(-1, 12, 12).reshape(-1)

    # Assemble global (4*n0, 4*n0) sparse SPD operator
    ndof = 4 * n0

    def _shift(M: Tensor, r_off: int, c_off: int) -> tuple[Tensor, Tensor, Tensor]:
        Mc = M.coalesce()
        idx = Mc.indices()
        return idx[0] + r_off, idx[1] + c_off, Mc.values()

    parts = [
        _shift(K_PP_tot, 0, 0),
        _shift(K_DD_tot, n0, n0),
        _shift(K_EE, 2 * n0, 2 * n0),
        _shift(C_PD, 0, n0),
        _shift(C_PD.t(), n0, 0),
        (rr_de, cc_de, Ke_de_all.reshape(-1)),
    ]
    rows = torch.cat([p[0] for p in parts])
    cols = torch.cat([p[1] for p in parts])
    vals = torch.cat([p[2] for p in parts])
    K = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (ndof, ndof), dtype=torch.float64).coalesce()
    K = (0.5 * (K + K.t())).coalesce()

    coords = torch.cat([coords0, coords0, coords_e], dim=0)
    free_mask = torch.cat([~bmask, ~bmask, ~left_dof], dim=0)
    rhs = torch.randn(ndof, generator=rng, dtype=torch.float64)
    rhs[~free_mask] = 0.0

    # Deterministic 5-column near-nullspace: constant phi, constant T, and 3 2D elastic rigid-body modes
    V_null = torch.zeros((ndof, 5), dtype=torch.float64)
    V_null[:n0, 0] = 1.0 / math.sqrt(n0)
    V_null[n0 : 2 * n0, 1] = 1.0 / math.sqrt(n0)
    V_null[2 * n0 :, 2:] = V_null_e
    return AxiomProblem(
        axiom_mask=AXIOM_POISSON | AXIOM_DIFFUSION | AXIOM_ELASTICITY,
        name="PDE_Chip_Coupled",
        whitened=WhitenedOperator.from_matrix(K),
        coords=coords,
        cochain_grade=0,
        free_mask=free_mask,
        rhs=rhs,
        V_null=V_null,
    )


def _make_maxwell(nx: int, rng: torch.Generator, ood: bool) -> AxiomProblem:
    """2D C^1 curl-curl Maxwell operator `d1^T star_2^{mu^-1} d1 + star_1^beta` with exact `d0`."""
    cplx = build_grid_complex_2d(nx, nx, h=1.0 / nx)
    fi, fj = torch.meshgrid(torch.arange(nx), torch.arange(nx), indexing="xy")
    fcoords = torch.stack([fi.reshape(-1) + 0.5, fj.reshape(-1) + 0.5], dim=1).to(torch.float64) / nx
    contrast = (10.0 ** (2.5 + 0.8 * float(torch.rand(1, generator=rng)))) if ood else (10.0 ** (0.8 + 1.0 * float(torch.rand(1, generator=rng))))
    mu_inv = _random_hetero_field(cplx.n2, fcoords, contrast, rng, ood)
    beta_scale = 1e-4 if ood else 1e-2  # Low frequency OOD amplifies ker(curl) = im(d0)!
    beta = beta_scale * _random_hetero_field(cplx.n1, cplx.coords1, 5.0 if ood else 2.0, rng, ood)

    K = _sparse_quad_form(cplx.d1, mu_inv)
    K = _add_sparse_diag(K, beta)
    rhs = torch.randn(cplx.n1, generator=rng, dtype=torch.float64)
    return AxiomProblem(
        axiom_mask=AXIOM_MAXWELL,
        name="M_Maxwell",
        whitened=WhitenedOperator.from_matrix(K),
        coords=cplx.coords1,
        cochain_grade=1,
        free_mask=torch.ones(cplx.n1, dtype=torch.bool),
        rhs=rhs,
        V_null=None,
        d0=cplx.d0,
    )


def _make_maxwell_3d(nx: int, rng: torch.Generator, ood: bool) -> AxiomProblem:
    """3D C^1 curl-curl Maxwell operator on a cubic DEC complex with exact `d0` for Hiptmair-Xu Hodge."""
    h = 1.0 / nx
    cplx = build_grid_complex_3d(nx, nx, nx, h=h)
    vx = nx + 1
    nxy, nyz, nzx = nx * nx * vx, vx * nx * nx, nx * vx * nx
    fcoords = torch.empty((cplx.n2, 3), dtype=torch.float64)

    # xy faces: fxy_id = (k * nx + j) * nx + i
    i, j, k = torch.meshgrid(torch.arange(nx), torch.arange(nx), torch.arange(vx), indexing="ij")
    i, j, k = i.reshape(-1), j.reshape(-1), k.reshape(-1)
    fcoords[(k * nx + j) * nx + i] = torch.stack([i.to(torch.float64) + 0.5, j.to(torch.float64) + 0.5, k.to(torch.float64)], dim=1) * h

    # yz faces: fyz_id = nxy + (k * nx + j) * vx + i
    i, j, k = torch.meshgrid(torch.arange(vx), torch.arange(nx), torch.arange(nx), indexing="ij")
    i, j, k = i.reshape(-1), j.reshape(-1), k.reshape(-1)
    fcoords[nxy + (k * nx + j) * vx + i] = torch.stack([i.to(torch.float64), j.to(torch.float64) + 0.5, k.to(torch.float64) + 0.5], dim=1) * h

    # zx faces: fzx_id = nxy + nyz + (k * vx + j) * nx + i
    i, j, k = torch.meshgrid(torch.arange(nx), torch.arange(vx), torch.arange(nx), indexing="ij")
    i, j, k = i.reshape(-1), j.reshape(-1), k.reshape(-1)
    fcoords[nxy + nyz + (k * vx + j) * nx + i] = torch.stack([i.to(torch.float64) + 0.5, j.to(torch.float64), k.to(torch.float64) + 0.5], dim=1) * h

    contrast = (10.0 ** (2.2 + 0.6 * float(torch.rand(1, generator=rng)))) if ood else (10.0 ** (0.8 + 0.9 * float(torch.rand(1, generator=rng))))
    mu_inv = _random_hetero_field(cplx.n2, fcoords, contrast, rng, ood)
    beta_scale = 1e-4 if ood else 1e-2
    beta = beta_scale * _random_hetero_field(cplx.n1, cplx.coords1, 5.0 if ood else 2.0, rng, ood)

    K = _sparse_quad_form(cplx.d1, mu_inv)
    K = _add_sparse_diag(K, beta)
    rhs = torch.randn(cplx.n1, generator=rng, dtype=torch.float64)
    return AxiomProblem(
        axiom_mask=AXIOM_MAXWELL,
        name="M_Maxwell_3D",
        whitened=WhitenedOperator.from_matrix(K),
        coords=cplx.coords1,
        cochain_grade=1,
        free_mask=torch.ones(cplx.n1, dtype=torch.bool),
        rhs=rhs,
        V_null=None,
        d0=cplx.d0,
    )


def _make_wave(nx: int, rng: torch.Generator, ood: bool) -> AxiomProblem:
    cplx = build_grid_complex_2d(nx, nx, h=1.0 / nx)
    c2 = _random_hetero_field(cplx.n1, cplx.coords1, 100.0 if ood else 10.0, rng, ood)
    dt2 = (0.15 if ood else 0.04) ** 2
    K = _sparse_quad_form(cplx.d0, c2)
    bmask = _boundary_mask_2d(nx, nx)
    mass = torch.full((cplx.n0,), (1.0 / (nx * nx)) / dt2, dtype=torch.float64)
    mass[bmask] += 1e3 * float(c2.mean())
    K = _add_sparse_diag(K, mass)
    rhs = torch.randn(cplx.n0, generator=rng, dtype=torch.float64)
    return AxiomProblem(
        axiom_mask=AXIOM_WAVE,
        name="W_Wave",
        whitened=WhitenedOperator.from_matrix(K),
        coords=cplx.coords0,
        cochain_grade=0,
        free_mask=~bmask,
        rhs=rhs,
    )


def _make_stokes_schur(nx: int, rng: torch.Generator, ood: bool) -> AxiomProblem:
    """Pressure Schur-complement / variable-viscosity Stokes SPD operator."""
    cplx = build_grid_complex_2d(nx, nx, h=1.0 / nx)
    inv_rho = _random_hetero_field(cplx.n1, cplx.coords1, 1000.0 if ood else 50.0, rng, ood)
    K = _sparse_quad_form(cplx.d0, inv_rho)
    # Pin one pressure reference gauge DOF + tiny compressibility regularization
    reg = torch.full((cplx.n0,), 1e-4 * float(inv_rho.mean()), dtype=torch.float64)
    reg[0] = 1e3 * float(inv_rho.mean())
    K = _add_sparse_diag(K, reg)
    rhs = torch.randn(cplx.n0, generator=rng, dtype=torch.float64)
    rhs = rhs - rhs.mean()
    free = torch.ones(cplx.n0, dtype=torch.bool)
    free[0] = False
    return AxiomProblem(
        axiom_mask=AXIOM_STOKES,
        name="S_Stokes",
        whitened=WhitenedOperator.from_matrix(K),
        coords=cplx.coords0,
        cochain_grade=0,
        free_mask=free,
        rhs=rhs,
        V_null=torch.ones((cplx.n0, 1), dtype=torch.float64) / math.sqrt(cplx.n0),
    )


def _make_transport(nx: int, rng: torch.Generator, ood: bool) -> AxiomProblem:
    """Sparse Brezis-Ekeland symmetrized advection-diffusion `A^T D^{-1} A` on an nx x nx periodic grid (O(N))."""
    n = nx * nx
    at = torch.arange(n).view(nx, nx)
    x = torch.arange(nx, dtype=torch.float64) * 2.0 * math.pi / nx
    gx, gy = torch.meshgrid(x, x, indexing="ij")
    stream = torch.zeros(nx, nx, dtype=torch.float64)
    for a in range(1, 3):
        for b in range(1, 3):
            amp = float(torch.rand(1, generator=rng, dtype=torch.float64) - 0.5)
            phase = float(torch.rand(1, generator=rng, dtype=torch.float64)) * 2.0 * math.pi
            stream = stream + (amp / (a * a + b * b)) * torch.cos(a * gx + b * gy + phase)
    right = torch.roll(stream, (-1, -1), (0, 1)) - torch.roll(stream, -1, 1)
    up = torch.roll(stream, -1, 0) - torch.roll(stream, (-1, -1), (0, 1))
    peak = max(1e-8, float(torch.maximum(right.abs().max(), up.abs().max())))
    cfl = 3.0 if ood else 1.5
    diff = 0.02 if ood else 0.08

    diag_idx = torch.arange(n, dtype=torch.long)
    rows_list = [diag_idx]
    cols_list = [diag_idx]
    vals_list = [torch.ones(n, dtype=torch.float64)]
    for flow, axis in ((right, 1), (up, 0)):
        src = at.reshape(-1)
        dst = torch.roll(at, -1, axis).reshape(-1)
        half = 0.5 * cfl / peak * flow.reshape(-1)
        diff_vec = torch.full((n,), diff, dtype=torch.float64)
        rows_list.extend([src, dst, src, dst])
        cols_list.extend([dst, src, src, dst])
        vals_list.extend([half - diff, -half - diff, diff_vec, diff_vec])

    A_sp = torch.sparse_coo_tensor(
        torch.stack([torch.cat(rows_list), torch.cat(cols_list)]),
        torch.cat(vals_list),
        (n, n),
        dtype=torch.float64,
    ).coalesce()
    d = _sparse_diagonal(A_sp).clamp_min(1e-8)
    K = _sparse_quad_form(A_sp, 1.0 / d)
    K = (0.5 * (K + K.t())).coalesce()

    coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1) / (2.0 * math.pi)
    rhs = torch.randn(n, generator=rng, dtype=torch.float64)
    return AxiomProblem(
        axiom_mask=AXIOM_TRANSPORT,
        name="T_Transport",
        whitened=WhitenedOperator.from_matrix(K),
        coords=coords,
        cochain_grade=0,
        free_mask=torch.ones(n, dtype=torch.bool),
        rhs=rhs,
        V_null=torch.ones((n, 1), dtype=torch.float64) / math.sqrt(n),
    )


def _make_reaction(nx: int, rng: torch.Generator, ood: bool) -> AxiomProblem:
    cplx = build_grid_complex_2d(nx, nx, h=1.0 / nx)
    diff = _random_hetero_field(cplx.n1, cplx.coords1, 50.0 if ood else 10.0, rng, ood)
    rate = _random_hetero_field(cplx.n0, cplx.coords0, 1e4 if ood else 2e2, rng, ood) * 0.1
    K = _sparse_quad_form(cplx.d0, diff)
    bmask = _boundary_mask_2d(nx, nx)
    rate[bmask] += 1e3 * float(diff.mean())
    K = _add_sparse_diag(K, rate)
    rhs = torch.randn(cplx.n0, generator=rng, dtype=torch.float64)
    return AxiomProblem(
        axiom_mask=AXIOM_REACTION,
        name="R_Reaction",
        whitened=WhitenedOperator.from_matrix(K),
        coords=cplx.coords0,
        cochain_grade=0,
        free_mask=~bmask,
        rhs=rhs,
    )


_BUILDERS_2D = {
    AXIOM_POISSON: _make_poisson,
    AXIOM_DIFFUSION: _make_diffusion,
    AXIOM_ELASTICITY: _make_elasticity_2d,
    AXIOM_MAXWELL: _make_maxwell,
    AXIOM_STOKES: _make_stokes_schur,
    AXIOM_WAVE: _make_wave,
    AXIOM_TRANSPORT: _make_transport,
    AXIOM_REACTION: _make_reaction,
    AXIOM_POISSON | AXIOM_DIFFUSION | AXIOM_ELASTICITY: _make_coupled_chip_pde,
}

_BUILDERS_3D = {
    AXIOM_POISSON: _make_poisson_3d,
    AXIOM_DIFFUSION: _make_diffusion_3d,
    AXIOM_MAXWELL: _make_maxwell_3d,
}

_BUILDERS = _BUILDERS_2D


def generate_axiom_problem(
    axiom_mask: int,
    grid_n: int = 12,
    seed: int = 0,
    ood: bool = False,
    dim: int = 2,
) -> AxiomProblem:
    """Generate one multiphysics SPD problem for any canonical single-axiom bit or coupled `P|D|E` (2D or 3D)."""
    rng = torch.Generator().manual_seed(int(seed))
    if dim == 3:
        if axiom_mask in _BUILDERS_3D:
            return _BUILDERS_3D[axiom_mask](grid_n, rng, ood)
        raise ValueError(f"Unsupported 3D axiom_mask 0x{axiom_mask:04X} (supported: Poisson, Diffusion, Maxwell)")
    if dim != 2:
        raise ValueError(f"Unsupported spatial dimension dim={dim}, expected 2 or 3")
    if axiom_mask in _BUILDERS_2D:
        return _BUILDERS_2D[axiom_mask](grid_n, rng, ood)
    raise ValueError(f"Unsupported axiom_mask 0x{axiom_mask:04X}")


def generate_multi_axiom_dataset(
    axioms: tuple[int, ...] = (AXIOM_POISSON, AXIOM_DIFFUSION, AXIOM_ELASTICITY, AXIOM_MAXWELL),
    per_axiom: int = 16,
    grid_n: int = 12,
    seed: int = 0,
    ood: bool = False,
    dim: int = 2,
) -> list[AxiomProblem]:
    """Generate a balanced multi-axiom dataset of SPD operators."""
    out: list[AxiomProblem] = []
    for a_idx, ax in enumerate(axioms):
        for k in range(per_axiom):
            out.append(generate_axiom_problem(ax, grid_n=grid_n, seed=seed + a_idx * 10000 + k, ood=ood, dim=dim))
    return out


def generate_smooth_probes(
    whitened: WhitenedOperator,
    num_probes: int = 8,
    smooth_iters: int = 6,
    omega: float = 0.5,
    rng: Optional[torch.Generator] = None,
) -> Tensor:
    """Generate smooth low-energy test vectors `(N, num_probes)` that expose slow Krylov modes."""
    Kt = whitened.K_tilde
    if Kt.is_sparse:
        Kt = Kt.coalesce()
        row_sum = torch.zeros(whitened.n, dtype=torch.float64, device=whitened.device)
        row_sum.index_add_(0, Kt.indices()[0], Kt.values().to(torch.float64).abs())
        lam_max = float(row_sum.max().clamp_min(1.0))
    else:
        lam_max = float(Kt.to(torch.float64).abs().sum(dim=1).max().clamp_min(1.0))
    omega_eff = min(float(omega), 1.33 / lam_max)
    if rng is not None and rng.device != whitened.device:
        z = torch.randn((whitened.n, num_probes), generator=rng, dtype=torch.float64, device=rng.device).to(whitened.device)
    else:
        z = torch.randn((whitened.n, num_probes), generator=rng, dtype=torch.float64, device=whitened.device)
    for _ in range(smooth_iters):
        z = z - omega_eff * whitened.apply_tilde(z).to(torch.float64)
    z = z / z.norm(dim=0, keepdim=True).clamp_min(1e-12)
    return z
