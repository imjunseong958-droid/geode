"""Discrete Exterior Calculus (DEC) cell complexes & Hiptmair-Xu Hodge auxiliary-space preconditioner.

Guarantees exact De Rham cohomology sequences on structured 2D and 3D complexes:
    C^0 --d_0--> C^1 --d_1--> C^2 (--d_2--> C^3),     d_1 d_0 == 0,   d_2 d_1 == 0.

For C^1 curl-curl Maxwell operators K = d_1^T star_2 d_1 + star_1^beta, the Hiptmair-Xu
auxiliary-space preconditioner projects gradient modes into C^0 via d_0:
    B_HX r = D^{-1} r + d_0 (d_0^T K d_0 + eps I)^{-1} d_0^T r,
eliminating the large ker(curl) = im(d_0) near-nullspace in O(1) iterations even at low frequency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from geode.fm.whitening import WhitenedOperator


@dataclass
class DiscreteExteriorComplex:
    """Discrete exterior complex storing sparse coboundaries `d0`, `d1`, optional `d2`, and coordinates."""

    dim: int
    n0: int
    n1: int
    n2: int
    n3: int
    d0: Tensor  # (n1, n0) sparse COO float64
    d1: Tensor  # (n2, n1) sparse COO float64
    d2: Optional[Tensor]  # (n3, n2) sparse COO float64 or None in 2D
    coords0: Tensor  # (n0, dim) float64
    coords1: Tensor  # (n1, dim) float64 (edge midpoints)

    def verify_de_rham_exactness(self) -> tuple[float, float]:
        """Return `(||d1 @ d0||_inf, ||d2 @ d1||_inf)`; both must be identically 0.0."""
        d10 = torch.sparse.mm(self.d1, self.d0).coalesce()
        err01 = float(d10.values().abs().max()) if d10._nnz() > 0 else 0.0
        err12 = 0.0
        if self.d2 is not None:
            d21 = torch.sparse.mm(self.d2, self.d1).coalesce()
            err12 = float(d21.values().abs().max()) if d21._nnz() > 0 else 0.0
        return err01, err12


def build_grid_complex_2d(nx: int, ny: int, h: float = 1.0, device: torch.device | str = "cpu") -> DiscreteExteriorComplex:
    """Build a 2D regular cell complex with `(nx+1)*(ny+1)` vertices, horizontal+vertical edges, and `nx*ny` faces."""
    dev = torch.device(device)
    vx, vy = nx + 1, ny + 1
    n0 = vx * vy
    n1_x = nx * vy  # horizontal edges: (i, j) -> (i+1, j)
    n1_y = vx * ny  # vertical edges:   (i, j) -> (i, j+1)
    n1 = n1_x + n1_y
    n2 = nx * ny

    def vid(i: Tensor, j: Tensor) -> Tensor:
        return j * vx + i

    # Vertex coordinates
    gi, gj = torch.meshgrid(torch.arange(vx, device=dev), torch.arange(vy, device=dev), indexing="xy")
    coords0 = torch.stack([gi.reshape(-1), gj.reshape(-1)], dim=1).to(torch.float64) * h

    # d0: C^0 -> C^1
    # Horizontal edges [0 .. n1_x)
    hx_i, hx_j = torch.meshgrid(torch.arange(nx, device=dev), torch.arange(vy, device=dev), indexing="xy")
    hx_i, hx_j = hx_i.reshape(-1), hx_j.reshape(-1)
    eh = torch.arange(n1_x, device=dev)
    h_u, h_v = vid(hx_i, hx_j), vid(hx_i + 1, hx_j)

    # Vertical edges [n1_x .. n1)
    vy_i, vy_j = torch.meshgrid(torch.arange(vx, device=dev), torch.arange(ny, device=dev), indexing="xy")
    vy_i, vy_j = vy_i.reshape(-1), vy_j.reshape(-1)
    ev = n1_x + torch.arange(n1_y, device=dev)
    v_u, v_v = vid(vy_i, vy_j), vid(vy_i, vy_j + 1)

    d0_rows = torch.cat([eh, eh, ev, ev])
    d0_cols = torch.cat([h_u, h_v, v_u, v_v])
    d0_vals = torch.cat(
        [
            torch.full((n1_x,), -1.0, dtype=torch.float64, device=dev),
            torch.full((n1_x,), 1.0, dtype=torch.float64, device=dev),
            torch.full((n1_y,), -1.0, dtype=torch.float64, device=dev),
            torch.full((n1_y,), 1.0, dtype=torch.float64, device=dev),
        ]
    )
    d0 = torch.sparse_coo_tensor(torch.stack([d0_rows, d0_cols]), d0_vals, (n1, n0), dtype=torch.float64, device=dev).coalesce()

    coords1_h = 0.5 * (coords0[h_u] + coords0[h_v])
    coords1_v = 0.5 * (coords0[v_u] + coords0[v_v])
    coords1 = torch.cat([coords1_h, coords1_v], dim=0)

    # d1: C^1 -> C^2 (counter-clockwise circulation around each cell (i, j): bottom + right - top - left)
    fi, fj = torch.meshgrid(torch.arange(nx, device=dev), torch.arange(ny, device=dev), indexing="xy")
    fi, fj = fi.reshape(-1), fj.reshape(-1)
    f_idx = torch.arange(n2, device=dev)
    e_bot = fj * nx + fi
    e_top = (fj + 1) * nx + fi
    e_left = n1_x + fj * vx + fi
    e_right = n1_x + fj * vx + (fi + 1)

    d1_rows = torch.cat([f_idx, f_idx, f_idx, f_idx])
    d1_cols = torch.cat([e_bot, e_right, e_top, e_left])
    d1_vals = torch.cat(
        [
            torch.full((n2,), 1.0, dtype=torch.float64, device=dev),
            torch.full((n2,), 1.0, dtype=torch.float64, device=dev),
            torch.full((n2,), -1.0, dtype=torch.float64, device=dev),
            torch.full((n2,), -1.0, dtype=torch.float64, device=dev),
        ]
    )
    d1 = torch.sparse_coo_tensor(torch.stack([d1_rows, d1_cols]), d1_vals, (n2, n1), dtype=torch.float64, device=dev).coalesce()

    return DiscreteExteriorComplex(
        dim=2, n0=n0, n1=n1, n2=n2, n3=0, d0=d0, d1=d1, d2=None, coords0=coords0, coords1=coords1
    )


def build_grid_complex_3d(
    nx: int, ny: int, nz: int, h: float = 1.0, device: torch.device | str = "cpu"
) -> DiscreteExteriorComplex:
    """Build a 3D regular cubic cell complex with exact `d1 d0 == 0` and `d2 d1 == 0`."""
    dev = torch.device(device)
    vx, vy, vz = nx + 1, ny + 1, nz + 1
    n0 = vx * vy * vz

    def vid(i: Tensor, j: Tensor, k: Tensor) -> Tensor:
        return (k * vy + j) * vx + i

    gi, gj, gk = torch.meshgrid(
        torch.arange(vx, device=dev), torch.arange(vy, device=dev), torch.arange(vz, device=dev), indexing="ij"
    )
    coords0 = torch.stack([gi.reshape(-1), gj.reshape(-1), gk.reshape(-1)], dim=1).to(torch.float64) * h
    # Re-index coords0 in vid order
    order0 = vid(gi.reshape(-1), gj.reshape(-1), gk.reshape(-1))
    coords0_ord = torch.empty_like(coords0)
    coords0_ord[order0] = coords0
    coords0 = coords0_ord

    # Edges: x-edges, y-edges, z-edges
    nx_e, ny_e, nz_e = nx * vy * vz, vx * ny * vz, vx * vy * nz
    off_y = nx_e
    off_z = nx_e + ny_e
    n1 = nx_e + ny_e + nz_e

    def ex_id(i, j, k):
        return (k * vy + j) * nx + i

    def ey_id(i, j, k):
        return off_y + (k * ny + j) * vx + i

    def ez_id(i, j, k):
        return off_z + (k * vy + j) * vx + i

    d0_r, d0_c, d0_v = [], [], []
    coords1 = torch.empty(n1, 3, dtype=torch.float64, device=dev)

    # x-edges
    ix, jx, kx = torch.meshgrid(
        torch.arange(nx, device=dev), torch.arange(vy, device=dev), torch.arange(vz, device=dev), indexing="ij"
    )
    ix, jx, kx = ix.reshape(-1), jx.reshape(-1), kx.reshape(-1)
    eid = ex_id(ix, jx, kx)
    u, v = vid(ix, jx, kx), vid(ix + 1, jx, kx)
    d0_r += [eid, eid]
    d0_c += [u, v]
    d0_v += [torch.full_like(eid, -1.0, dtype=torch.float64), torch.full_like(eid, 1.0, dtype=torch.float64)]
    coords1[eid] = 0.5 * (coords0[u] + coords0[v])

    # y-edges
    iy, jy, ky = torch.meshgrid(
        torch.arange(vx, device=dev), torch.arange(ny, device=dev), torch.arange(vz, device=dev), indexing="ij"
    )
    iy, jy, ky = iy.reshape(-1), jy.reshape(-1), ky.reshape(-1)
    eid = ey_id(iy, jy, ky)
    u, v = vid(iy, jy, ky), vid(iy, jy + 1, ky)
    d0_r += [eid, eid]
    d0_c += [u, v]
    d0_v += [torch.full_like(eid, -1.0, dtype=torch.float64), torch.full_like(eid, 1.0, dtype=torch.float64)]
    coords1[eid] = 0.5 * (coords0[u] + coords0[v])

    # z-edges
    iz, jz, kz = torch.meshgrid(
        torch.arange(vx, device=dev), torch.arange(vy, device=dev), torch.arange(nz, device=dev), indexing="ij"
    )
    iz, jz, kz = iz.reshape(-1), jz.reshape(-1), kz.reshape(-1)
    eid = ez_id(iz, jz, kz)
    u, v = vid(iz, jz, kz), vid(iz, jz, kz + 1)
    d0_r += [eid, eid]
    d0_c += [u, v]
    d0_v += [torch.full_like(eid, -1.0, dtype=torch.float64), torch.full_like(eid, 1.0, dtype=torch.float64)]
    coords1[eid] = 0.5 * (coords0[u] + coords0[v])

    d0 = torch.sparse_coo_tensor(
        torch.stack([torch.cat(d0_r), torch.cat(d0_c)]), torch.cat(d0_v), (n1, n0), dtype=torch.float64, device=dev
    ).coalesce()

    # Faces: xy-faces (normal +z), yz-faces (normal +x), zx-faces (normal +y)
    nxy, nyz, nzx = nx * ny * vz, vx * ny * nz, nx * vy * nz
    f_off_yz = nxy
    f_off_zx = nxy + nyz
    n2 = nxy + nyz + nzx

    def fxy_id(i, j, k):
        return (k * ny + j) * nx + i

    def fyz_id(i, j, k):
        return f_off_yz + (k * ny + j) * vx + i

    def fzx_id(i, j, k):
        return f_off_zx + (k * vy + j) * nx + i

    d1_r, d1_c, d1_v = [], [], []
    # xy-faces: +ex(i,j,k) + ey(i+1,j,k) - ex(i,j+1,k) - ey(i,j,k)
    i, j, k = torch.meshgrid(
        torch.arange(nx, device=dev), torch.arange(ny, device=dev), torch.arange(vz, device=dev), indexing="ij"
    )
    i, j, k = i.reshape(-1), j.reshape(-1), k.reshape(-1)
    fid = fxy_id(i, j, k)
    for e_col, sgn in ((ex_id(i, j, k), 1.0), (ey_id(i + 1, j, k), 1.0), (ex_id(i, j + 1, k), -1.0), (ey_id(i, j, k), -1.0)):
        d1_r.append(fid)
        d1_c.append(e_col)
        d1_v.append(torch.full_like(fid, sgn, dtype=torch.float64))

    # yz-faces: +ey(i,j,k) + ez(i,j+1,k) - ey(i,j,k+1) - ez(i,j,k)
    i, j, k = torch.meshgrid(
        torch.arange(vx, device=dev), torch.arange(ny, device=dev), torch.arange(nz, device=dev), indexing="ij"
    )
    i, j, k = i.reshape(-1), j.reshape(-1), k.reshape(-1)
    fid = fyz_id(i, j, k)
    for e_col, sgn in ((ey_id(i, j, k), 1.0), (ez_id(i, j + 1, k), 1.0), (ey_id(i, j, k + 1), -1.0), (ez_id(i, j, k), -1.0)):
        d1_r.append(fid)
        d1_c.append(e_col)
        d1_v.append(torch.full_like(fid, sgn, dtype=torch.float64))

    # zx-faces: +ez(i,j,k) + ex(i,j,k+1) - ez(i+1,j,k) - ex(i,j,k)
    i, j, k = torch.meshgrid(
        torch.arange(nx, device=dev), torch.arange(vy, device=dev), torch.arange(nz, device=dev), indexing="ij"
    )
    i, j, k = i.reshape(-1), j.reshape(-1), k.reshape(-1)
    fid = fzx_id(i, j, k)
    for e_col, sgn in ((ez_id(i, j, k), 1.0), (ex_id(i, j, k + 1), 1.0), (ez_id(i + 1, j, k), -1.0), (ex_id(i, j, k), -1.0)):
        d1_r.append(fid)
        d1_c.append(e_col)
        d1_v.append(torch.full_like(fid, sgn, dtype=torch.float64))

    d1 = torch.sparse_coo_tensor(
        torch.stack([torch.cat(d1_r), torch.cat(d1_c)]), torch.cat(d1_v), (n2, n1), dtype=torch.float64, device=dev
    ).coalesce()

    # Cells (3-cells): outward flux = +fyz(i+1)-fyz(i) + fzx(j+1)-fzx(j) + fxy(k+1)-fxy(k)
    n3 = nx * ny * nz
    ci, cj, ck = torch.meshgrid(
        torch.arange(nx, device=dev), torch.arange(ny, device=dev), torch.arange(nz, device=dev), indexing="ij"
    )
    ci, cj, ck = ci.reshape(-1), cj.reshape(-1), ck.reshape(-1)
    cid = (ck * ny + cj) * nx + ci
    d2_r, d2_c, d2_v = [], [], []
    for f_col, sgn in (
        (fyz_id(ci + 1, cj, ck), 1.0),
        (fyz_id(ci, cj, ck), -1.0),
        (fzx_id(ci, cj + 1, ck), 1.0),
        (fzx_id(ci, cj, ck), -1.0),
        (fxy_id(ci, cj, ck + 1), 1.0),
        (fxy_id(ci, cj, ck), -1.0),
    ):
        d2_r.append(cid)
        d2_c.append(f_col)
        d2_v.append(torch.full_like(cid, sgn, dtype=torch.float64))

    d2 = torch.sparse_coo_tensor(
        torch.stack([torch.cat(d2_r), torch.cat(d2_c)]), torch.cat(d2_v), (n3, n2), dtype=torch.float64, device=dev
    ).coalesce()

    return DiscreteExteriorComplex(
        dim=3, n0=n0, n1=n1, n2=n2, n3=n3, d0=d0, d1=d1, d2=d2, coords0=coords0, coords1=coords1
    )


class HiptmairXuPreconditioner:
    """Strictly SPD Hiptmair-Xu auxiliary-space Hodge preconditioner for C^1 curl-curl operators.

    In raw coordinates:     B_HX(r) = D^{-1} r + d_0 A_0^{-1} d_0^T r,   A_0 = d_0^T K d_0 + reg I.
    In whitened coordinates: B_tilde(r_tilde) = r_tilde + (D^{1/2} d_0) A_0^{-1} (D^{1/2} d_0)^T r_tilde.

    Uses sparse LU on CPU, dense Cholesky on GPU only when `n0 <= dense_threshold`, and strictly
    sparse Jacobi-PCG on GPU when `n0 > dense_threshold` (never densifying large `A_0`).
    """

    def __init__(
        self,
        whitened: WhitenedOperator,
        d0: Tensor,
        reg: float = 1e-10,
        dense_threshold: int = 1024,
        pcg_tol: float = 1e-10,
        pcg_max_iters: int = 400,
        force_iterative: bool = False,
    ):
        self.whitened = whitened
        self.d0 = d0.coalesce().to(device=whitened.device, dtype=torch.float64)
        self.d0_t = self.d0.t().coalesce()
        self.reg = float(reg)
        self.pcg_tol = float(pcg_tol)
        self.pcg_max_iters = int(pcg_max_iters)

        # Build auxiliary 0-form SPD system A_0 = d_0^T K_raw d_0 + reg I
        K_raw = whitened.K_raw
        if K_raw.is_sparse:
            Kd0 = torch.sparse.mm(K_raw.coalesce().to(torch.float64), self.d0)
            A0_sp = torch.sparse.mm(self.d0_t, Kd0).coalesce()
        else:
            A0_sp = (self.d0_t @ (K_raw.to(torch.float64) @ self.d0.to_dense())).to_sparse_coo().coalesce()

        self.n0 = int(self.d0.shape[1])
        self._lu = None
        self._chol: Optional[Tensor] = None
        self._a0_sp: Optional[Tensor] = None
        self._a0_inv_diag: Optional[Tensor] = None

        if not force_iterative and whitened.device.type == "cpu":
            import scipy.sparse as sp
            import scipy.sparse.linalg as spla

            idx = A0_sp.indices().cpu().numpy()
            val = A0_sp.values().cpu().numpy()
            A0_csc = sp.coo_matrix((val, (idx[0], idx[1])), shape=(self.n0, self.n0)).tocsc()
            scale = max(1.0, float(abs(A0_csc.diagonal()).mean()))
            A0_csc = A0_csc + sp.eye(self.n0, format="csc") * (self.reg * scale)
            self._lu = spla.splu(A0_csc)
        elif not force_iterative and self.n0 <= int(dense_threshold):
            A0_dense = A0_sp.to_dense()
            A0_dense = 0.5 * (A0_dense + A0_dense.T)
            scale = float(A0_dense.diagonal().abs().mean().clamp_min(1.0))
            A0_dense = A0_dense + (self.reg * scale) * torch.eye(self.n0, dtype=torch.float64, device=whitened.device)
            self._chol = torch.linalg.cholesky(A0_dense)
        else:
            # Strictly sparse GPU/large-N path: zero to_dense() allocation, Jacobi-preconditioned CG
            idx = A0_sp.indices()
            on = idx[0] == idx[1]
            diag = torch.zeros(self.n0, dtype=torch.float64, device=whitened.device)
            diag.index_add_(0, idx[0][on], A0_sp.values()[on])
            scale = float(diag.abs().mean().clamp_min(1.0))
            reg_val = self.reg * scale
            ar = torch.arange(self.n0, device=whitened.device)
            reg_sp = torch.sparse_coo_tensor(
                torch.stack([ar, ar]),
                torch.full((self.n0,), reg_val, dtype=torch.float64, device=whitened.device),
                (self.n0, self.n0),
                dtype=torch.float64,
                device=whitened.device,
            )
            A0_sym = (0.5 * (A0_sp + A0_sp.t()) + reg_sp).coalesce()
            self._a0_sp = A0_sym
            self._a0_inv_diag = 1.0 / (diag + reg_val).clamp_min(1e-30)

    def _solve_a0_pcg(self, rhs0: Tensor) -> Tensor:
        assert self._a0_sp is not None and self._a0_inv_diag is not None
        x = torch.zeros_like(rhs0)
        rhs_norm = float(rhs0.norm())
        if rhs_norm <= 1e-30:
            return x
        r = rhs0.clone()
        z = self._a0_inv_diag * r
        p = z.clone()
        rz = float(r @ z)
        if rz <= 1e-300:
            return x
        target = (self.pcg_tol * rhs_norm) ** 2
        max_it = max(self.pcg_max_iters, min(self.n0, 800))
        for _ in range(max_it):
            Ap = (self._a0_sp @ p.unsqueeze(-1)).squeeze(-1)
            pAp = float(p @ Ap)
            if pAp <= 1e-300:
                break
            alpha = rz / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            if float(r @ r) <= target:
                break
            z = self._a0_inv_diag * r
            rz_new = float(r @ z)
            if rz_new <= 1e-300:
                break
            p = z + (rz_new / rz) * p
            rz = rz_new
        return x

    def _solve_a0(self, rhs0: Tensor) -> Tensor:
        if self._lu is not None:
            return torch.from_numpy(self._lu.solve(rhs0.detach().cpu().numpy())).to(device=rhs0.device, dtype=rhs0.dtype)
        if self._chol is not None:
            y = torch.linalg.solve_triangular(self._chol, rhs0.unsqueeze(-1), upper=False)
            return torch.linalg.solve_triangular(self._chol.transpose(-1, -2), y, upper=True).squeeze(-1)
        return self._solve_a0_pcg(rhs0)

    def apply_whitened(self, r_tilde: Tensor) -> Tensor:
        """Apply strictly SPD Hodge-augmented smoother in whitened coordinates."""
        orig_dtype = r_tilde.dtype
        r64 = r_tilde.to(torch.float64)
        d_sqrt = self.whitened.d_sqrt.to(torch.float64)
        # B_tilde r = r + D^{1/2} d_0 A_0^{-1} d_0^T D^{1/2} r  (symmetric positive definite!)
        dr = d_sqrt * r64
        r0 = (self.d0_t @ dr.unsqueeze(-1)).squeeze(-1)
        u0 = self._solve_a0(r0)
        aux = d_sqrt * (self.d0 @ u0.unsqueeze(-1)).squeeze(-1)
        return (r64 + aux).to(orig_dtype)

    def __call__(self, r_tilde: Tensor) -> Tensor:
        return self.apply_whitened(r_tilde)
