"""Dimensionless operator whitening & O(3)/scale-invariant node feature extraction for GEODE 0006.

Maps any SPD discrete operator K to its unit-diagonal dimensionless form:
    K_tilde = D^{-1/2} K D^{-1/2},   diag(K_tilde) = I,   f_tilde = D^{-1/2} f,   u = D^{-1/2} u_tilde

Guarantees exact invariance to physical units and arbitrary global stiffness/conductivity scaling
spanning 10+ orders of magnitude.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from geode.spec import GEODE_FM_NODE_FEATURES


def _sparse_diagonal(K: Tensor) -> Tensor:
    """Extract the diagonal of a sparse COO or dense 2D tensor."""
    if not K.is_sparse:
        return K.diagonal()
    K = K.coalesce()
    idx = K.indices()
    on = idx[0] == idx[1]
    diag = torch.zeros(K.shape[0], dtype=K.dtype, device=K.device)
    diag.index_add_(0, idx[0][on], K.values()[on])
    return diag


@dataclass
class WhitenedOperator:
    """Dimensionless whitened SPD operator `K_tilde = D^{-1/2} K D^{-1/2}` (`diag(K_tilde) == 1`)."""

    K_raw: Tensor  # (N, N) sparse COO or dense SPD
    K_tilde: Tensor  # (N, N) sparse COO or dense SPD with unit diagonal
    d_sqrt: Tensor  # (N,) D^{1/2}
    d_inv_sqrt: Tensor  # (N,) D^{-1/2}

    @property
    def n(self) -> int:
        return int(self.d_sqrt.shape[0])

    @property
    def dtype(self) -> torch.dtype:
        return self.d_sqrt.dtype

    @property
    def device(self) -> torch.device:
        return self.d_sqrt.device

    @classmethod
    def from_matrix(cls, K: Tensor, eps: float = 1e-30) -> "WhitenedOperator":
        """Construct a unit-diagonal dimensionless operator from any SPD matrix `K`."""
        diag = _sparse_diagonal(K).clamp_min(eps)
        d_sqrt = diag.sqrt()
        d_inv_sqrt = 1.0 / d_sqrt
        if K.is_sparse:
            Kc = K.coalesce()
            idx = Kc.indices()
            vals = Kc.values() * d_inv_sqrt[idx[0]] * d_inv_sqrt[idx[1]]
            K_tilde = torch.sparse_coo_tensor(idx, vals, Kc.shape, dtype=Kc.dtype, device=Kc.device).coalesce()
        else:
            K_tilde = (K * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
            K_tilde = 0.5 * (K_tilde + K_tilde.T)
        return cls(K_raw=K, K_tilde=K_tilde, d_sqrt=d_sqrt, d_inv_sqrt=d_inv_sqrt)

    def apply_raw(self, x: Tensor) -> Tensor:
        """Apply `K_raw @ x` supporting 1D `(N,)` or 2D `(N, B)` vectors."""
        if x.ndim == 1:
            return (self.K_raw @ x.unsqueeze(-1)).squeeze(-1) if self.K_raw.is_sparse else (self.K_raw @ x)
        return self.K_raw @ x

    def apply_tilde(self, x: Tensor) -> Tensor:
        """Apply `K_tilde @ x` supporting 1D `(N,)` or 2D `(N, B)` vectors."""
        if x.ndim == 1:
            return (self.K_tilde @ x.unsqueeze(-1)).squeeze(-1) if self.K_tilde.is_sparse else (self.K_tilde @ x)
        return self.K_tilde @ x

    def whiten_rhs(self, f: Tensor) -> Tensor:
        return self.d_inv_sqrt * f if f.ndim == 1 else self.d_inv_sqrt[:, None] * f

    def unwhiten_sol(self, u_tilde: Tensor) -> Tensor:
        return self.d_inv_sqrt * u_tilde if u_tilde.ndim == 1 else self.d_inv_sqrt[:, None] * u_tilde

    def whiten_sol(self, u: Tensor) -> Tensor:
        return self.d_sqrt * u if u.ndim == 1 else self.d_sqrt[:, None] * u


def extract_dimensionless_node_features(
    whitened: WhitenedOperator,
    coords: Tensor,
    free_mask: Optional[Tensor] = None,
    cochain_grade: int = 0,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Extract strictly unit- & scale-invariant `(N, GEODE_FM_NODE_FEATURES=12)` node features.

    Channels:
        [0..3]  bbox-normalized coordinates in [-1, 1]^3 (zero-padded if coords dim < 3)
        [3]     clipped log10(D_ii / median(D)) / 8.0 in [-1, 1]
        [4]     log1p(sum_{j != i} |K_tilde_ij|) / 3.0 (off-diagonal coupling strength)
        [5]     log1p(deg_i) / 4.0 (normalized stencil degree)
        [6]     anisotropy proxy: (max_{j != i} |K_tilde_ij| / (mean_{j != i} |K_tilde_ij| + 1e-6) - 1) / 4
        [7]     free DOF indicator (1.0 free, 0.0 constrained)
        [8..12] one-hot cochain grade k in {0, 1, 2, 3}
    """
    n = whitened.n
    device = whitened.device
    coords_f = coords.to(device=device, dtype=torch.float64)
    if coords_f.ndim == 1:
        coords_f = coords_f[:, None]
    d_coord = coords_f.shape[1]
    c_min = coords_f.amin(dim=0, keepdim=True)
    c_max = coords_f.amax(dim=0, keepdim=True)
    span = (c_max - c_min).clamp_min(1e-12)
    c_norm = 2.0 * (coords_f - c_min) / span - 1.0
    if d_coord < 3:
        c_norm = torch.cat([c_norm, torch.zeros(n, 3 - d_coord, dtype=torch.float64, device=device)], dim=1)
    elif d_coord > 3:
        c_norm = c_norm[:, :3]

    # Scale-invariant log diagonal contrast: invariant under K -> alpha * K for any alpha > 0
    diag = (whitened.d_sqrt * whitened.d_sqrt).to(torch.float64)
    med = diag.median().clamp_min(1e-30)
    log_diag = (torch.log10((diag / med).clamp_min(1e-12)).clamp(-8.0, 8.0) / 8.0)

    # Off-diagonal stencil statistics from unit-diagonal K_tilde (exact alpha-invariance)
    off_sum = torch.zeros(n, dtype=torch.float64, device=device)
    off_max = torch.zeros(n, dtype=torch.float64, device=device)
    deg = torch.zeros(n, dtype=torch.float64, device=device)

    Kt = whitened.K_tilde
    if Kt.is_sparse:
        Kt = Kt.coalesce()
        idx = Kt.indices()
        off = idx[0] != idx[1]
        if bool(off.any()):
            r = idx[0][off]
            av = Kt.values()[off].to(torch.float64).abs()
            off_sum.index_add_(0, r, av)
            deg.index_add_(0, r, torch.ones_like(av))
            off_max.scatter_reduce_(0, r, av, reduce="amax", include_self=True)
    else:
        A = Kt.to(torch.float64).abs()
        A = A - torch.diag(A.diagonal())
        nz = A > 1e-12
        off_sum = A.sum(dim=1)
        deg = nz.to(torch.float64).sum(dim=1)
        off_max = A.amax(dim=1)

    off_strength = (torch.log1p(off_sum) / 3.0).clamp(0.0, 2.0)
    log_deg = (torch.log1p(deg) / 4.0).clamp(0.0, 2.0)
    off_mean = off_sum / deg.clamp_min(1.0)
    aniso = ((off_max / (off_mean + 1e-6) - 1.0).clamp(0.0, 8.0) / 4.0)

    free_f = (
        torch.ones(n, dtype=torch.float64, device=device)
        if free_mask is None
        else free_mask.to(device=device, dtype=torch.float64).reshape(n)
    )

    grade_oh = torch.zeros(n, 4, dtype=torch.float64, device=device)
    grade_oh[:, int(max(0, min(3, cochain_grade)))] = 1.0

    feats = torch.cat(
        [
            c_norm,
            log_diag[:, None],
            off_strength[:, None],
            log_deg[:, None],
            aniso[:, None],
            free_f[:, None],
            grade_oh,
        ],
        dim=1,
    )
    assert feats.shape == (n, GEODE_FM_NODE_FEATURES)
    return feats.to(dtype)
