"""Balanced Neumann-Neumann (BNN) SPD Smoothed Deflation & Grassmann-Drift Amortized Cache.

Given a whitened SPD operator `K_tilde`, learned global basis `V_theta` (from `GeodeFM`),
optional deterministic topological/rigid near-nullspace `V_null`, and any base SPD preconditioner
`M_loc^{-1}` (Jacobi, Hiptmair-Xu Hodge `B_HX`, 2-level MG, or Sheaf V-cycle):

    1. Smooth basis:   V_s = (I - omega K_tilde)^{nu_s} [V_null, V_theta],  omega = 2/3
    2. Orthonormalize: Q = qr_filter(V_s),  W = K_tilde Q,  E = Q^T W  (r x r FP64 Cholesky L_E)
    3. BNN SPD operator (Nabben & Vuik 2006; strictly SPD on R^N):
           P r = r - W E^{-1} Q^T r
           M_BNN^{-1} r = P^T M_loc^{-1} (P r) + Q E^{-1} Q^T r

All tiny `r x r` triangular solves use `torch.linalg.solve_triangular` (never `cholesky_solve`,
preventing CUDA Turing `sm_75` MAGMA failures on Kaggle T4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch
from torch import Tensor

from geode.fm.whitening import WhitenedOperator


def _solve_chol_safe(L: Tensor, rhs: Tensor) -> Tensor:
    """Solve `(L L^T) X = rhs` via cuBLAS-safe `solve_triangular` (zero MAGMA dependency)."""
    is_1d = rhs.ndim == 1
    b = rhs.unsqueeze(-1) if is_1d else rhs
    y = torch.linalg.solve_triangular(L, b, upper=False)
    x = torch.linalg.solve_triangular(L.transpose(-1, -2), y, upper=True)
    return x.squeeze(-1) if is_1d else x


def _safe_jacobi_omega(whitened: WhitenedOperator, requested_omega: float) -> float:
    """Clamp Jacobi damping `omega` via Gershgorin bound so `rho(I - omega K_tilde) < 1` for any SPD operator."""
    Kt = whitened.K_tilde
    if Kt.is_sparse:
        Kt = Kt.coalesce()
        row_sum = torch.zeros(whitened.n, dtype=torch.float64, device=whitened.device)
        row_sum.index_add_(0, Kt.indices()[0], Kt.values().to(torch.float64).abs())
        lam_max = float(row_sum.max().clamp_min(1.0))
    else:
        lam_max = float(Kt.to(torch.float64).abs().sum(dim=1).max().clamp_min(1.0))
    # Safe ceiling 1.33 / lam_max guarantees strict damping even for curl-curl Maxwell (lam_max ~ 4)
    return min(float(requested_omega), 1.33 / lam_max)


def _as_whitened(op: WhitenedOperator | Tensor) -> WhitenedOperator:
    """Wrap a raw sparse/dense SPD tensor as a `WhitenedOperator` (no-op if already whitened)."""
    if isinstance(op, WhitenedOperator):
        return op
    K = op.coalesce() if op.is_sparse else op
    return WhitenedOperator.from_matrix(K.to(torch.float64))


def _apply_linear(mat: Tensor, x: Tensor) -> Tensor:
    """Apply sparse or dense 2D matrix `mat` to 1D `(N,)` or 2D `(N, k)` tensor in float64."""
    x64 = x.to(device=mat.device, dtype=torch.float64)
    m64 = mat if mat.dtype == torch.float64 else mat.to(torch.float64)
    if x64.ndim == 1:
        if m64.is_sparse:
            return (m64 @ x64.unsqueeze(-1)).squeeze(-1)
        return m64 @ x64
    return m64 @ x64


def _orthonormalize_columns(
    blocks: Sequence[Optional[Tensor]],
    *,
    tol: float = 1e-10,
    n_rows: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Tensor:
    """Scale-invariant QR orthonormalization across a list of column blocks (CPU & GPU)."""
    cols: list[Tensor] = []
    dev = device
    rows = n_rows
    for blk in blocks:
        if blk is None or blk.numel() == 0:
            continue
        b = blk.to(dtype=torch.float64)
        if b.ndim == 1:
            b = b.unsqueeze(1)
        if dev is None:
            dev = b.device
        else:
            b = b.to(dev)
        if rows is None:
            rows = int(b.shape[0])
        norms = b.norm(dim=0, keepdim=True)
        keep = norms.squeeze(0) > tol
        if bool(keep.any()):
            cols.append(b[:, keep] / norms[:, keep])
    if not cols:
        r = 0 if rows is None else rows
        return torch.zeros((r, 0), dtype=torch.float64, device=dev or torch.device("cpu"))
    V = torch.cat(cols, dim=1)
    Q, R = torch.linalg.qr(V, mode="reduced")
    r_diag = R.diagonal().abs()
    r_max = float(r_diag.max()) if r_diag.numel() else 0.0
    good = r_diag > max(tol, 1e-10 * r_max)
    return Q[:, good]


def _batched_pcg_smooth(
    op: WhitenedOperator,
    rhs_raw: Tensor,
    *,
    v_basis_tilde: Optional[Tensor] = None,
    smoother_sweeps: int = 8,
    base_precond_raw: Optional[Callable[[Tensor], Tensor]] = None,
    tol: float = 1e-10,
) -> Tensor:
    """Matrix-free batched PCG / BNN-deflated harmonic extension `X ~= op^{-1} rhs_raw` (CPU & GPU).

    Solves all `k` columns of `rhs_raw` simultaneously with a single batched SpMM per sweep.
    """
    R_raw = rhs_raw.to(device=op.device, dtype=torch.float64)
    if R_raw.ndim == 1:
        R_raw = R_raw.unsqueeze(1)
    n, k = int(R_raw.shape[0]), int(R_raw.shape[1])
    if k == 0:
        return torch.zeros((n, 0), dtype=torch.float64, device=op.device)

    sweeps = max(0, int(smoother_sweeps))
    if base_precond_raw is not None and sweeps <= 1 and (v_basis_tilde is None or v_basis_tilde.numel() == 0):
        out = base_precond_raw(R_raw)
        return out.to(device=op.device, dtype=torch.float64)

    # Convert optional raw-space preconditioner to whitened coordinates: M_tilde^{-1} = D^{1/2} M_raw^{-1} D^{1/2}
    def apply_base_tilde(z_t: Tensor) -> Tensor:
        if base_precond_raw is None:
            return z_t
        scaled = op.whiten_sol(z_t)
        out_raw = base_precond_raw(scaled).to(device=op.device, dtype=torch.float64)
        return op.whiten_sol(out_raw)

    B = op.whiten_rhs(R_raw).to(torch.float64)
    bnn: Optional[BnnDeflatedOperator] = None
    if v_basis_tilde is not None and v_basis_tilde.numel() > 0:
        q_init = _orthonormalize_columns([v_basis_tilde], tol=1e-10, n_rows=n, device=op.device)
        if q_init.shape[1] > 0:
            basis = DeflationBasis.build(op, V_theta=q_init, smooth_steps=0)
            bnn = BnnDeflatedOperator(basis, base_precond=(apply_base_tilde if base_precond_raw is not None else None))

    if bnn is not None:
        X = bnn.basis.galerkin_solve(B).to(torch.float64)
        precond_t: Callable[[Tensor], Tensor] = bnn.apply_whitened
    else:
        X = torch.zeros_like(B)
        precond_t = apply_base_tilde

    if sweeps == 0:
        if bnn is None:
            X = precond_t(B)
        return op.unwhiten_sol(X)

    R = B - op.apply_tilde(X).to(torch.float64) if bnn is not None else B.clone()
    b_norm2 = (B * B).sum(dim=0).clamp_min(1e-300)
    Z = precond_t(R).to(torch.float64)
    P = Z.clone()
    rz = (R * Z).sum(dim=0)

    for _ in range(sweeps):
        r_norm2 = (R * R).sum(dim=0)
        active = (r_norm2 > (tol * tol) * b_norm2) & (rz > 1e-300)
        if not bool(active.any()):
            break
        AP = op.apply_tilde(P).to(torch.float64)
        pAp = (P * AP).sum(dim=0)
        valid = active & (pAp > 1e-300)
        if not bool(valid.any()):
            break
        alpha = torch.where(valid, rz / pAp.clamp_min(1e-300), torch.zeros_like(rz))
        X = X + P * alpha.unsqueeze(0)
        R = R - AP * alpha.unsqueeze(0)
        Z = precond_t(R).to(torch.float64)
        rz_new = (R * Z).sum(dim=0)
        keep = valid & (rz_new > 1e-300)
        beta = torch.where(keep, rz_new / rz.clamp_min(1e-300), torch.zeros_like(rz))
        P = torch.where(keep.unsqueeze(0), Z + P * beta.unsqueeze(0), torch.zeros_like(P))
        rz = torch.where(keep, rz_new, torch.zeros_like(rz))

    return op.unwhiten_sol(X)


@dataclass
class DeflationBasis:
    """Cached smoothed deflation basis `V_s` and its Galerkin Cholesky factor `L_E` for `K_tilde`."""

    V_s: Tensor  # (N, r_eff) orthonormalized smoothed basis (float64)
    KV_s: Tensor  # (N, r_eff) K_tilde @ V_s (float64)
    L_E: Tensor  # (r_eff, r_eff) lower Cholesky of E = V_s^T K_tilde V_s (float64)
    operator_tag: str = ""

    @property
    def rank(self) -> int:
        return int(self.V_s.shape[1])

    @classmethod
    def build(
        cls,
        whitened: WhitenedOperator,
        V_theta: Optional[Tensor] = None,
        V_null: Optional[Tensor] = None,
        smooth_steps: int = 1,
        smooth_omega: float = 2.0 / 3.0,
        col_tol: float = 1e-10,
        reg: float = 1e-12,
        operator_tag: str = "",
    ) -> "DeflationBasis":
        """Assemble smoothed orthonormal deflation basis `V_s` and FP64 Galerkin factor `L_E`."""
        cols = []
        if V_null is not None and V_null.numel() > 0:
            cols.append(V_null.to(device=whitened.device, dtype=torch.float64))
        if V_theta is not None and V_theta.numel() > 0:
            cols.append(V_theta.to(device=whitened.device, dtype=torch.float64))
        if not cols:
            raise ValueError("DeflationBasis.build requires non-empty V_theta or V_null")
        V = torch.cat(cols, dim=1)

        norms = V.norm(dim=0, keepdim=True)
        keep = norms.squeeze(0) > col_tol
        V = V[:, keep] / norms[:, keep]

        # Gershgorin-safe Jacobi smoothing: V_s = (I - omega_eff * K_tilde)^{smooth_steps} V
        omega_eff = _safe_jacobi_omega(whitened, smooth_omega)
        for _ in range(max(0, int(smooth_steps))):
            V = V - omega_eff * whitened.apply_tilde(V)

        Q, R = torch.linalg.qr(V, mode="reduced")
        r_diag = R.diagonal().abs()
        r_max = float(r_diag.max()) if r_diag.numel() else 0.0
        good = r_diag > max(col_tol, 1e-10 * r_max)
        Q = Q[:, good]
        if Q.shape[1] == 0:
            Q = torch.ones((whitened.n, 1), dtype=torch.float64, device=whitened.device) / math.sqrt(whitened.n)

        KV = whitened.apply_tilde(Q).to(torch.float64)
        E = Q.T @ KV
        E = 0.5 * (E + E.T)
        e_scale = float(E.diagonal().abs().mean().clamp_min(1.0))
        L_E = torch.linalg.cholesky(E + (reg * e_scale) * torch.eye(Q.shape[1], dtype=torch.float64, device=Q.device))
        return cls(V_s=Q, KV_s=KV, L_E=L_E, operator_tag=operator_tag)

    def galerkin_solve(self, r_tilde: Tensor) -> Tensor:
        """Exact Galerkin projection `V_s E^{-1} V_s^T r_tilde` (minimizes energy error in span(V_s))."""
        orig_dtype = r_tilde.dtype
        r64 = r_tilde.to(torch.float64)
        rhs_c = self.V_s.T @ r64
        alpha = _solve_chol_safe(self.L_E, rhs_c)
        return (self.V_s @ alpha).to(orig_dtype)

    def grassmann_drift(self, whitened_new: WhitenedOperator) -> float:
        """Compute O(N r) subspace operator drift `||(K_t - K_0) V_s||_F / ||K_0 V_s||_F` (0.0 on identical K)."""
        KV_new = whitened_new.apply_tilde(self.V_s).to(torch.float64)
        denom = float(self.KV_s.norm())
        if denom <= 1e-30:
            return 0.0
        return float((KV_new - self.KV_s).norm()) / denom

    def refresh_galerkin_only(self, whitened_new: WhitenedOperator, reg: float = 1e-12) -> "DeflationBasis":
        """Reuse existing `V_s` on an updated operator `K_t` by only re-factoring the tiny `r x r` `E`."""
        KV = whitened_new.apply_tilde(self.V_s).to(torch.float64)
        E = self.V_s.T @ KV
        E = 0.5 * (E + E.T)
        e_scale = float(E.diagonal().abs().mean().clamp_min(1.0))
        L_E = torch.linalg.cholesky(
            E + (reg * e_scale) * torch.eye(self.V_s.shape[1], dtype=torch.float64, device=self.V_s.device)
        )
        return DeflationBasis(V_s=self.V_s, KV_s=KV, L_E=L_E, operator_tag=self.operator_tag)

    def append_ritz_vector(
        self,
        whitened: WhitenedOperator,
        ritz_vec: Tensor,
        *,
        col_tol: float = 1e-10,
        reg: float = 1e-12,
    ) -> "DeflationBasis":
        """Rank-1 Cholesky/Schur extension appending `ritz_vec` (in whitened coordinates) in 1 matvec + O(r^2).

        Uses only `torch.linalg.solve_triangular` (cuBLAS/T4-safe, zero MAGMA calls).
        """
        u = ritz_vec.to(device=self.V_s.device, dtype=torch.float64).reshape(-1)
        u_norm = float(u.norm())
        if u_norm <= col_tol:
            return self
        # Twice-iterated classical Gram-Schmidt against orthonormal V_s
        q = u - self.V_s @ (self.V_s.T @ u)
        q = q - self.V_s @ (self.V_s.T @ q)
        q_norm = float(q.norm())
        if q_norm <= col_tol * u_norm:
            return self
        q = q / q_norm

        w = whitened.apply_tilde(q).to(torch.float64)
        g = self.V_s.T @ w  # (r,)
        e_scale = float((self.L_E.diagonal().square()).mean().clamp_min(1.0))
        gamma = float(q @ w) + reg * e_scale

        # Rank-1 Cholesky extension: L_E l = g, s^2 = gamma - ||l||^2
        l_vec = torch.linalg.solve_triangular(self.L_E, g.unsqueeze(1), upper=False).squeeze(1)
        schur = gamma - float(l_vec @ l_vec)
        if schur <= 1e-14 * max(gamma, e_scale):
            return self

        r = self.rank
        L_new = torch.zeros((r + 1, r + 1), dtype=torch.float64, device=self.L_E.device)
        L_new[:r, :r] = self.L_E
        L_new[r, :r] = l_vec
        L_new[r, r] = math.sqrt(schur)

        return DeflationBasis(
            V_s=torch.cat([self.V_s, q.unsqueeze(1)], dim=1),
            KV_s=torch.cat([self.KV_s, w.unsqueeze(1)], dim=1),
            L_E=L_new,
            operator_tag=self.operator_tag,
        )


class BnnDeflatedOperator:
    """Strictly SPD Balanced Neumann-Neumann (BNN) Deflation Preconditioner in whitened coordinates.

        M_BNN^{-1} r = P^T M_loc^{-1} (P r) + V_s E^{-1} V_s^T r,
        P r = r - K_tilde V_s E^{-1} V_s^T r,   P^T z = z - V_s E^{-1} (K_tilde V_s)^T z.

    Guaranteed symmetric positive definite for ANY SPD `M_loc^{-1}` (Jacobi, Hodge `B_HX`,
    2-level MG, or Sheaf V-cycle), so it drops directly into PCG, MINRES, and IFT adjoints.
    """

    def __init__(
        self,
        basis: DeflationBasis,
        base_precond: Optional[Callable[[Tensor], Tensor]] = None,
    ):
        self.basis = basis
        self.base_precond = base_precond

    def apply_whitened(self, r_tilde: Tensor) -> Tensor:
        orig_dtype = r_tilde.dtype
        r64 = r_tilde.to(torch.float64)
        V, KV, L_E = self.basis.V_s, self.basis.KV_s, self.basis.L_E

        c1 = _solve_chol_safe(L_E, V.T @ r64)
        p_r = r64 - KV @ c1
        z = p_r if self.base_precond is None else self.base_precond(p_r).to(torch.float64)
        c2 = _solve_chol_safe(L_E, KV.T @ z)
        out = z + V @ (c1 - c2)
        return out.to(orig_dtype)

    def __call__(self, r_tilde: Tensor) -> Tensor:
        return self.apply_whitened(r_tilde)


class AmortizedDeflationCache:
    """Amortizes `GeodeFM` forward passes across multiple RHS, timesteps, Newton steps, and IFT adjoints.

    Computes `V_theta` ONCE per geometry/material tag and refreshes only when the Grassmannian
    subspace drift `||K_t V_s - V_s (V_s^T K_t V_s)||_F / ||K_t V_s||_F > drift_tol` or when
    PCG iterations exceed `2x` the initial baseline.
    """

    def __init__(self, drift_tol: float = 0.25):
        self.drift_tol = float(drift_tol)
        self._cache: dict[str, tuple[DeflationBasis, int]] = {}
        self.fm_evals: int = 0
        self.cache_hits: int = 0

    def get_or_build(
        self,
        key: str,
        whitened: WhitenedOperator,
        build_v_theta: Callable[[], Tensor],
        V_null: Optional[Tensor] = None,
        smooth_steps: int = 1,
        smooth_omega: float = 2.0 / 3.0,
        last_iters: Optional[int] = None,
    ) -> DeflationBasis:
        entry = self._cache.get(key)
        if entry is not None:
            basis, base_iters = entry
            iter_stalled = (last_iters is not None) and (base_iters > 0) and (last_iters > 2 * base_iters + 4)
            if not iter_stalled and basis.V_s.shape[0] == whitened.n:
                drift = basis.grassmann_drift(whitened)
                if drift <= self.drift_tol:
                    self.cache_hits += 1
                    if drift > 1e-12:
                        basis = basis.refresh_galerkin_only(whitened)
                        self._cache[key] = (basis, base_iters)
                    return basis

        V_theta = build_v_theta()
        self.fm_evals += 1
        basis = DeflationBasis.build(
            whitened,
            V_theta=V_theta,
            V_null=V_null,
            smooth_steps=smooth_steps,
            smooth_omega=smooth_omega,
            operator_tag=key,
        )
        self._cache[key] = (basis, 0)
        return basis

    def record_iters(self, key: str, iters: int) -> None:
        entry = self._cache.get(key)
        if entry is not None and entry[1] == 0:
            self._cache[key] = (entry[0], max(1, int(iters)))


@dataclass
class LanczosRitzCertificate:
    """Zero-extra-matvec Lanczos-Sturm Ritz spectral certificate computed from PCG `(alphas, betas)`.

    From the symmetric tridiagonal Lanczos matrix `T_m` built directly from PCG scalars:
        (T_m)_{j,j}   = 1/alpha_j + beta_{j-1}/alpha_{j-1},
        (T_m)_{j,j+1} = -sqrt(beta_j) / alpha_j,
    Sturm sequence bisection extracts extremal Ritz eigenvalues `(theta_1, theta_m)`,
    condition estimate `cond_est = theta_m / theta_1`, and residual distance bound
    `dist(theta_1, sigma(M^{-1} K)) <= (sqrt(beta_{m-1}) / alpha_{m-1}) * |e_m^T y_1|`.
    """

    lambda_min_est: float
    lambda_max_est: float
    cond_est: float
    min_eig_residual_bound: float
    iters: int
    ritz_weights: Optional[Tensor] = None  # (m,) unit eigenvector y_1 of T_m for bottom Ritz mode


def _sturm_count(diag: list[float], off_sq: list[float], shift: float) -> int:
    """Count eigenvalues of symmetric tridiagonal matrix `(diag, sqrt(off_sq))` strictly below `shift`."""
    count = 0
    q = diag[0] - shift
    if q < 0.0:
        count += 1
    for j in range(1, len(diag)):
        denom = q if abs(q) > 1e-300 else (-1e-300 if q <= 0.0 else 1e-300)
        q = (diag[j] - shift) - off_sq[j - 1] / denom
        if q < 0.0:
            count += 1
    return count


def _sturm_bisect_kth(diag: list[float], off_sq: list[float], lo: float, hi: float, k_1idx: int, iters: int) -> float:
    """Locate the `k_1idx`-th smallest eigenvalue (1-indexed) via Sturm sequence bisection."""
    a, b = lo, hi
    for _ in range(iters):
        mid = 0.5 * (a + b)
        if mid == a or mid == b:
            break
        if _sturm_count(diag, off_sq, mid) >= k_1idx:
            b = mid
        else:
            a = mid
    return 0.5 * (a + b)


def _tridiag_min_eigvec(diag: list[float], off: list[float], eigval: float) -> list[float]:
    """Compute unit eigenvector for `eigval` of symmetric tridiagonal `T_m` in O(m) via shifted inverse iteration."""
    m = len(diag)
    if m == 1:
        return [1.0]
    scale = max(1.0, max(abs(x) for x in diag))
    # Small shift keeps the tridiagonal solve non-singular while concentrating on `eigval`
    shift = eigval - 1e-12 * scale
    y = [1.0 / math.sqrt(m)] * m

    def solve_shifted(rhs: list[float]) -> list[float]:
        c_prime = [0.0] * m
        d_prime = [0.0] * m
        piv = diag[0] - shift
        if abs(piv) < 1e-30 * scale:
            piv = 1e-30 * scale if piv >= 0.0 else -1e-30 * scale
        c_prime[0] = off[0] / piv
        d_prime[0] = rhs[0] / piv
        for i in range(1, m):
            a_i = off[i - 1]
            piv = (diag[i] - shift) - a_i * c_prime[i - 1]
            if abs(piv) < 1e-30 * scale:
                piv = 1e-30 * scale if piv >= 0.0 else -1e-30 * scale
            if i < m - 1:
                c_prime[i] = off[i] / piv
            d_prime[i] = (rhs[i] - a_i * d_prime[i - 1]) / piv
        x = [0.0] * m
        x[m - 1] = d_prime[m - 1]
        for i in range(m - 2, -1, -1):
            x[i] = d_prime[i] - c_prime[i] * x[i + 1]
        return x

    for _ in range(4):
        y = solve_shifted(y)
        nrm = math.sqrt(sum(v * v for v in y))
        if nrm <= 1e-300:
            break
        y = [v / nrm for v in y]

    # Verify Rayleigh residual; fall back to dense tiny eigh if near-degenerate
    res_sq = 0.0
    for i in range(m):
        ty = diag[i] * y[i]
        if i > 0:
            ty += off[i - 1] * y[i - 1]
        if i < m - 1:
            ty += off[i] * y[i + 1]
        diff = ty - eigval * y[i]
        res_sq += diff * diff
    if math.sqrt(res_sq) > 1e-5 * scale and m <= 512:
        T = torch.diag(torch.tensor(diag, dtype=torch.float64))
        off_t = torch.tensor(off, dtype=torch.float64)
        T = T + torch.diag(off_t, diagonal=1) + torch.diag(off_t, diagonal=-1)
        _, vecs = torch.linalg.eigh(T)
        return vecs[:, 0].tolist()
    return y


def lanczos_ritz_certificate(
    alphas: Sequence[float] | Tensor,
    betas: Sequence[float] | Tensor,
    *,
    last_beta: Optional[float] = None,
    bisect_iters: int = 64,
    compute_ritz_weights: bool = True,
) -> LanczosRitzCertificate:
    """Construct a zero-extra-matvec Lanczos-Sturm Ritz spectral certificate from PCG `(alphas, betas)`.

    Accepts `betas` of length `len(alphas)` (where `betas[-1]` is the final step's `beta_{m-1}` used
    for the residual bound) or `len(alphas) - 1` (with optional `last_beta`).
    """
    a_raw = alphas.detach().cpu().tolist() if torch.is_tensor(alphas) else [float(x) for x in alphas]
    b_raw = betas.detach().cpu().tolist() if torch.is_tensor(betas) else [float(x) for x in betas]

    # Filter leading valid positive CG steps
    valid_a: list[float] = []
    valid_b: list[float] = []
    for j, aj in enumerate(a_raw):
        if not math.isfinite(aj) or aj <= 1e-300:
            break
        valid_a.append(float(aj))
        if j < len(b_raw):
            bj = float(b_raw[j])
            valid_b.append(max(0.0, bj) if math.isfinite(bj) else 0.0)

    m = len(valid_a)
    if m == 0:
        return LanczosRitzCertificate(
            lambda_min_est=1.0,
            lambda_max_est=1.0,
            cond_est=1.0,
            min_eig_residual_bound=0.0,
            iters=0,
            ritz_weights=None,
        )

    diag: list[float] = [0.0] * m
    off: list[float] = [0.0] * max(0, m - 1)
    off_sq: list[float] = [0.0] * max(0, m - 1)
    diag[0] = 1.0 / valid_a[0]
    for j in range(1, m):
        b_prev = valid_b[j - 1] if (j - 1) < len(valid_b) else 0.0
        diag[j] = (1.0 / valid_a[j]) + (b_prev / valid_a[j - 1])
        e_prev = -math.sqrt(b_prev) / valid_a[j - 1]
        off[j - 1] = e_prev
        off_sq[j - 1] = e_prev * e_prev

    if last_beta is not None:
        beta_tail = max(0.0, float(last_beta))
    elif len(valid_b) >= m:
        beta_tail = valid_b[m - 1]
    else:
        beta_tail = 0.0
    tail_off = math.sqrt(beta_tail) / valid_a[m - 1]

    if m == 1:
        lam_min = max(diag[0], 1e-300)
        lam_max = lam_min
        weights = torch.tensor([1.0], dtype=torch.float64) if compute_ritz_weights else None
        return LanczosRitzCertificate(
            lambda_min_est=lam_min,
            lambda_max_est=lam_max,
            cond_est=1.0,
            min_eig_residual_bound=tail_off,
            iters=1,
            ritz_weights=weights,
        )

    # Gershgorin interval covering all eigenvalues of T_m
    lo = math.inf
    hi = -math.inf
    for j in range(m):
        rad = (abs(off[j - 1]) if j > 0 else 0.0) + (abs(off[j]) if j < m - 1 else 0.0)
        lo = min(lo, diag[j] - rad)
        hi = max(hi, diag[j] + rad)
    pad = 1e-12 * max(1.0, abs(hi), abs(lo))
    lo -= pad
    hi += pad

    lam_min = _sturm_bisect_kth(diag, off_sq, lo, hi, 1, bisect_iters)
    lam_max = _sturm_bisect_kth(diag, off_sq, lo, hi, m, bisect_iters)
    lam_min_pos = max(lam_min, 1e-300)
    lam_max_pos = max(lam_max, lam_min_pos)
    cond_est = lam_max_pos / lam_min_pos

    y1 = _tridiag_min_eigvec(diag, off, lam_min)
    res_bound = tail_off * abs(y1[-1])
    weights_t = torch.tensor(y1, dtype=torch.float64) if compute_ritz_weights else None

    return LanczosRitzCertificate(
        lambda_min_est=lam_min_pos,
        lambda_max_est=lam_max_pos,
        cond_est=cond_est,
        min_eig_residual_bound=res_bound,
        iters=m,
        ritz_weights=weights_t,
    )


@dataclass
class DiracSchurInfo:
    """Diagnostics from zero-shot Dirac-Schur cospan-pullback basis composition."""

    interface_rank_used: int
    singular_values: Tensor  # (k,) extracted top singular values of B
    rank_a: int
    rank_c: int
    mode: str  # "spd" or "skew"


def extract_interface_svd_matrix_free(
    b_coupling: Tensor | tuple[Callable[[Tensor], Tensor], Callable[[Tensor], Tensor]],
    rank: int,
    *,
    oversample: int = 8,
    power_iters: int = 2,
    seed: int = 0,
    tol: float = 1e-12,
    shape: Optional[tuple[int, int]] = None,
    device: Optional[torch.device] = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Matrix-free Randomized SVD of coupling operator `B: R^{n_A} -> R^{n_C}` (CPU & GPU).

    Returns `(U_I, S_I, W_I)` with `B ~= U_I diag(S_I) W_I^T`, where `U_I` is `(n_C, k)`,
    `S_I` is `(k,)`, and `W_I` is `(n_A, k)`. Never densifies `B`.
    """
    if torch.is_tensor(b_coupling):
        B_mat = b_coupling.coalesce() if b_coupling.is_sparse else b_coupling
        n_c, n_a = int(B_mat.shape[0]), int(B_mat.shape[1])
        dev = B_mat.device if device is None else device
        B_t = B_mat.t().coalesce() if B_mat.is_sparse else B_mat.T

        def apply_b(X: Tensor) -> Tensor:
            return _apply_linear(B_mat, X)

        def apply_bt(Y: Tensor) -> Tensor:
            return _apply_linear(B_t, Y)
    else:
        if shape is None:
            raise ValueError("shape=(n_c, n_a) is required when b_coupling is a (apply_b, apply_bt) callable pair")
        n_c, n_a = int(shape[0]), int(shape[1])
        dev = torch.device("cpu") if device is None else device
        apply_b, apply_bt = b_coupling

    k_req = min(max(0, int(rank)), n_c, n_a)
    if k_req == 0:
        return (
            torch.zeros((n_c, 0), dtype=torch.float64, device=dev),
            torch.zeros((0,), dtype=torch.float64, device=dev),
            torch.zeros((n_a, 0), dtype=torch.float64, device=dev),
        )

    p = min(k_req + max(0, int(oversample)), n_c, n_a)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    omega = torch.randn((n_a, p), generator=gen, dtype=torch.float64).to(dev)

    Y = apply_b(omega).to(device=dev, dtype=torch.float64)
    if float(Y.norm()) <= 1e-30:
        return (
            torch.zeros((n_c, 0), dtype=torch.float64, device=dev),
            torch.zeros((0,), dtype=torch.float64, device=dev),
            torch.zeros((n_a, 0), dtype=torch.float64, device=dev),
        )
    Q, _ = torch.linalg.qr(Y, mode="reduced")

    for _ in range(max(0, int(power_iters))):
        Z = apply_bt(Q).to(device=dev, dtype=torch.float64)
        Q_z, _ = torch.linalg.qr(Z, mode="reduced")
        Y = apply_b(Q_z).to(device=dev, dtype=torch.float64)
        Q, _ = torch.linalg.qr(Y, mode="reduced")

    # Small p x n_a projection C = Q^T B = (B^T Q)^T
    C = apply_bt(Q).to(device=dev, dtype=torch.float64).T
    U_hat, S, Vh = torch.linalg.svd(C, full_matrices=False)
    U = Q @ U_hat
    W = Vh.T

    if S.numel() == 0 or float(S[0]) <= 1e-30:
        return (
            torch.zeros((n_c, 0), dtype=torch.float64, device=dev),
            torch.zeros((0,), dtype=torch.float64, device=dev),
            torch.zeros((n_a, 0), dtype=torch.float64, device=dev),
        )
    keep = (S > tol * float(S[0])) & (S > 0.0)
    k_eff = min(k_req, int(keep.sum().item()))
    return U[:, :k_eff], S[:k_eff], W[:, :k_eff]


def compose_dirac_schur_basis(
    op_a: WhitenedOperator | Tensor,
    v_a: Optional[Tensor],
    op_c: WhitenedOperator | Tensor,
    v_c: Optional[Tensor],
    b_coupling: Tensor | tuple[Callable[[Tensor], Tensor], Callable[[Tensor], Tensor]],
    *,
    interface_rank: int = 12,
    smoother_sweeps: int = 8,
    oversample: int = 6,
    power_iters: int = 2,
    ortho_tol: float = 1e-10,
    seed: int = 0,
    mode: str = "spd",
    v_in_whitened_coords: Optional[bool] = None,
    coupled_whitened: Optional[WhitenedOperator] = None,
    smoother_a: Optional[Callable[[Tensor], Tensor]] = None,
    smoother_c: Optional[Callable[[Tensor], Tensor]] = None,
    return_info: bool = False,
) -> Tensor | tuple[Tensor, DiracSchurInfo]:
    """Zero-shot Dirac-Schur cospan-pullback basis composition for coupled SPD & Skew-Dirac systems.

    Given standalone subsystem operators `(A, C)`, their standalone deflation bases `(V_A, V_C)`
    (with zero coupled retraining), and coupling operator `B: R^{n_A} -> R^{n_C}`:
        1. Extract top-`interface_rank` singular triplets `(U_I, S_I, W_I)` of `B` via matrix-free rSVD.
        2. Build local harmonic extensions (cospan pullback):
               H_A = A_tilde^{-1} (B^T U_I),     H_C = C_tilde^{-1} (B W_I),
           using cheap batched BNN-deflated PCG (with `V_A`, `V_C`) or user smoothers.
        3. Block-orthonormalize:
               V_DS = blkdiag(orth([V_A, H_A]), orth([V_C, H_C])).
    If `coupled_whitened` is supplied, maps `V_DS` cleanly into `coupled_whitened` coordinates
    (`D_coupled^{1/2} V_DS_raw`) while preserving block-diagonal orthogonality.
    """
    if mode not in ("spd", "skew"):
        raise ValueError(f"Unsupported Dirac-Schur mode '{mode}', expected 'spd' or 'skew'")

    a_was_whitened = isinstance(op_a, WhitenedOperator)
    c_was_whitened = isinstance(op_c, WhitenedOperator)
    w_a = _as_whitened(op_a)
    w_c = _as_whitened(op_c)
    n_a, n_c = w_a.n, w_c.n
    dev = w_a.device

    if torch.is_tensor(b_coupling):
        B_mat = b_coupling.to(device=dev)
        B_mat = B_mat.coalesce() if B_mat.is_sparse else B_mat
        if tuple(B_mat.shape) != (n_c, n_a):
            raise ValueError(f"b_coupling must have shape ({n_c}, {n_a}), got {tuple(B_mat.shape)}")
        B_t = B_mat.t().coalesce() if B_mat.is_sparse else B_mat.T

        def apply_b(X: Tensor) -> Tensor:
            return _apply_linear(B_mat, X)

        def apply_bt(Y: Tensor) -> Tensor:
            return _apply_linear(B_t, Y)

        b_arg: Tensor | tuple[Callable[[Tensor], Tensor], Callable[[Tensor], Tensor]] = B_mat
    else:
        apply_b, apply_bt = b_coupling
        b_arg = b_coupling

    # Convert standalone bases into both raw and subsystem-whitened coordinates
    va_is_w = a_was_whitened if v_in_whitened_coords is None else bool(v_in_whitened_coords)
    vc_is_w = c_was_whitened if v_in_whitened_coords is None else bool(v_in_whitened_coords)

    if v_a is not None and v_a.numel() > 0:
        va_64 = v_a.to(device=dev, dtype=torch.float64)
        if va_64.ndim == 1:
            va_64 = va_64.unsqueeze(1)
        va_tilde = va_64 if va_is_w else w_a.whiten_sol(va_64)
        va_raw = w_a.unwhiten_sol(va_64) if va_is_w else va_64
    else:
        va_tilde, va_raw = None, None

    if v_c is not None and v_c.numel() > 0:
        vc_64 = v_c.to(device=dev, dtype=torch.float64)
        if vc_64.ndim == 1:
            vc_64 = vc_64.unsqueeze(1)
        vc_tilde = vc_64 if vc_is_w else w_c.whiten_sol(vc_64)
        vc_raw = w_c.unwhiten_sol(vc_64) if vc_is_w else vc_64
    else:
        vc_tilde, vc_raw = None, None

    # 1. Matrix-free interface SVD extraction
    U_I, S_I, W_I = extract_interface_svd_matrix_free(
        b_arg,
        rank=interface_rank,
        oversample=oversample,
        power_iters=power_iters,
        seed=seed,
        tol=ortho_tol,
        shape=(n_c, n_a),
        device=dev,
    )
    k_eff = int(S_I.numel())

    # 2. Local smoother harmonic extension (cospan pullback): A^{-1} B^T U_I and C^{-1} B W_I
    if k_eff > 0:
        rhs_a = apply_bt(U_I).to(device=dev, dtype=torch.float64)
        rhs_c = apply_b(W_I).to(device=dev, dtype=torch.float64)
        # Unit-normalize columns before batched smoother so wide singular-value spread never underflows
        rhs_a = rhs_a / rhs_a.norm(dim=0, keepdim=True).clamp_min(1e-30)
        rhs_c = rhs_c / rhs_c.norm(dim=0, keepdim=True).clamp_min(1e-30)
        H_a = _batched_pcg_smooth(
            w_a,
            rhs_a,
            v_basis_tilde=va_tilde,
            smoother_sweeps=smoother_sweeps,
            base_precond_raw=smoother_a,
        )
        H_c = _batched_pcg_smooth(
            w_c,
            rhs_c,
            v_basis_tilde=vc_tilde,
            smoother_sweeps=smoother_sweeps,
            base_precond_raw=smoother_c,
        )
    else:
        H_a, H_c = None, None

    # 3. Block-diagonal orthogonalization (in raw coords, or mapped into coupled_whitened coords)
    Q_a = _orthonormalize_columns([va_raw, H_a], tol=ortho_tol, n_rows=n_a, device=dev)
    Q_c = _orthonormalize_columns([vc_raw, H_c], tol=ortho_tol, n_rows=n_c, device=dev)

    if coupled_whitened is not None:
        d_sqrt = coupled_whitened.d_sqrt.to(device=dev, dtype=torch.float64)
        Q_a = _orthonormalize_columns([d_sqrt[:n_a, None] * Q_a], tol=ortho_tol, n_rows=n_a, device=dev)
        Q_c = _orthonormalize_columns([d_sqrt[n_a:, None] * Q_c], tol=ortho_tol, n_rows=n_c, device=dev)

    r_a, r_c = int(Q_a.shape[1]), int(Q_c.shape[1])
    V_ds = torch.zeros((n_a + n_c, r_a + r_c), dtype=torch.float64, device=dev)
    if r_a > 0:
        V_ds[:n_a, :r_a] = Q_a
    if r_c > 0:
        V_ds[n_a:, r_a:] = Q_c

    if return_info:
        return V_ds, DiracSchurInfo(
            interface_rank_used=k_eff,
            singular_values=S_I,
            rank_a=r_a,
            rank_c=r_c,
            mode=mode,
        )
    return V_ds


class SkewDiracDeflatedGmres:
    """Right-deflated GMRES solver for Skew-Dirac coupled operators `K = [[A, B^T], [-B, C]]`.

    Because `sym(K) = blkdiag(A, C) > 0`, the Galerkin matrix `E = V^T K V` is strictly
    nonsingular for every full-column-rank basis `V` and arbitrary coupling strength `||B||`.
    Factors `E` once via LU and runs left-projected right-preconditioned GMRES (`P_L K M^{-1}`)
    with exact unprojected residual recovery and 1 matvec per iteration.
    """

    def __init__(
        self,
        op_a: WhitenedOperator | Tensor,
        op_c: WhitenedOperator | Tensor,
        b_coupling: Tensor,
        basis: Optional[Tensor] = None,
        base_precond: Optional[Callable[[Tensor], Tensor]] = None,
    ):
        self.w_a = _as_whitened(op_a)
        self.w_c = _as_whitened(op_c)
        self.n_a = self.w_a.n
        self.n_c = self.w_c.n
        self.n = self.n_a + self.n_c
        self.device = self.w_a.device

        B_mat = b_coupling.to(device=self.device, dtype=torch.float64)
        self.B = B_mat.coalesce() if B_mat.is_sparse else B_mat
        if tuple(self.B.shape) != (self.n_c, self.n_a):
            raise ValueError(f"b_coupling must have shape ({self.n_c}, {self.n_a}), got {tuple(self.B.shape)}")
        self.BT = self.B.t().coalesce() if self.B.is_sparse else self.B.T

        if base_precond is None:
            inv_d = torch.cat(
                [self.w_a.d_inv_sqrt.square(), self.w_c.d_inv_sqrt.square()],
                dim=0,
            ).to(device=self.device, dtype=torch.float64)
            self.base_precond: Callable[[Tensor], Tensor] = lambda v, d=inv_d: d * v
        else:
            self.base_precond = base_precond

        self.V: Optional[Tensor] = None
        self.KV: Optional[Tensor] = None
        self._lu: Optional[Tensor] = None
        self._pivots: Optional[Tensor] = None
        if basis is not None and basis.numel() > 0:
            V_q = _orthonormalize_columns([basis], tol=1e-10, n_rows=self.n, device=self.device)
            if V_q.shape[1] > 0:
                KV = self.apply_k(V_q)
                E = V_q.T @ KV
                lu, pivots = torch.linalg.lu_factor(E)
                self.V = V_q
                self.KV = KV
                self._lu = lu
                self._pivots = pivots

    def apply_k(self, x: Tensor) -> Tensor:
        """Apply `[[A, B^T], [-B, C]]` to 1D `(N,)` or 2D `(N, k)` tensor."""
        x64 = x.to(device=self.device, dtype=torch.float64)
        if x64.ndim == 1:
            xa, xc = x64[: self.n_a], x64[self.n_a :]
            ya = self.w_a.apply_raw(xa) + _apply_linear(self.BT, xc)
            yc = -_apply_linear(self.B, xa) + self.w_c.apply_raw(xc)
            return torch.cat([ya, yc], dim=0)
        xa, xc = x64[: self.n_a, :], x64[self.n_a :, :]
        ya = self.w_a.apply_raw(xa) + _apply_linear(self.BT, xc)
        yc = -_apply_linear(self.B, xa) + self.w_c.apply_raw(xc)
        return torch.cat([ya, yc], dim=0)

    def _solve_e(self, rhs: Tensor) -> Tensor:
        assert self._lu is not None and self._pivots is not None
        is_1d = rhs.ndim == 1
        b = rhs.unsqueeze(-1) if is_1d else rhs
        sol = torch.linalg.lu_solve(self._lu, self._pivots, b)
        return sol.squeeze(-1) if is_1d else sol

    def _project_left(self, w: Tensor) -> Tensor:
        if self.V is None or self.KV is None:
            return w
        return w - self.KV @ self._solve_e(self.V.T @ w)

    def solve(
        self,
        rhs: Tensor,
        *,
        tol: float = 1e-8,
        max_iters: int = 500,
        restart: int = 60,
    ) -> "CertifiedSolveResult":
        """Solve `K_skew u = rhs` with restarted right-deflated GMRES to certified relative residual `<= tol`."""
        f = rhs.to(device=self.device, dtype=torch.float64).reshape(-1)
        f_norm = float(f.norm())
        if f_norm <= 1e-30:
            return CertifiedSolveResult(torch.zeros_like(f), 0, 0.0, True)

        if self.V is not None:
            x = self.V @ self._solve_e(self.V.T @ f)
        else:
            x = torch.zeros_like(f)

        r = f - self.apply_k(x)
        rel = float(r.norm()) / f_norm
        if rel <= tol:
            return CertifiedSolveResult(x, 0, rel, True)

        total_iters = 0
        m_max = max(1, min(int(restart), int(max_iters)))

        while total_iters < max_iters:
            m = min(m_max, max_iters - total_iters)
            beta = float(r.norm())
            if beta <= tol * f_norm:
                break

            Q = torch.zeros((self.n, m + 1), dtype=torch.float64, device=self.device)
            H = torch.zeros((m + 1, m), dtype=torch.float64, device=self.device)
            Q[:, 0] = r / beta

            cs = [0.0] * m
            sn = [0.0] * m
            g = torch.zeros(m + 1, dtype=torch.float64, device=self.device)
            g[0] = beta

            k_used = 0
            for j in range(m):
                z = self.base_precond(Q[:, j]).to(device=self.device, dtype=torch.float64)
                w = self._project_left(self.apply_k(z))
                total_iters += 1
                k_used = j + 1

                # Double Modified Gram-Schmidt for tight Krylov orthogonality
                for _ in range(2):
                    for i in range(j + 1):
                        hij = float(Q[:, i] @ w)
                        H[i, j] += hij
                        w = w - hij * Q[:, i]
                h_next = float(w.norm())
                H[j + 1, j] = h_next
                if h_next > 1e-30:
                    Q[:, j + 1] = w / h_next

                # Apply previous Givens rotations to column j of H
                for i in range(j):
                    temp = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                    H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                    H[i, j] = temp

                # New Givens rotation eliminating H[j + 1, j]
                h_jj = float(H[j, j])
                h_jp = float(H[j + 1, j])
                denom = math.hypot(h_jj, h_jp)
                if denom <= 1e-300:
                    cs[j], sn[j] = 1.0, 0.0
                else:
                    cs[j], sn[j] = h_jj / denom, h_jp / denom
                H[j, j] = cs[j] * h_jj + sn[j] * h_jp
                H[j + 1, j] = 0.0
                g_j = float(g[j])
                g[j] = cs[j] * g_j
                g[j + 1] = -sn[j] * g_j

                if abs(float(g[j + 1])) <= tol * f_norm or h_next <= 1e-30:
                    break

            y_hat = torch.linalg.solve_triangular(
                H[:k_used, :k_used],
                g[:k_used].unsqueeze(1),
                upper=True,
            ).squeeze(1)
            u_aux = self.base_precond(Q[:, :k_used] @ y_hat).to(device=self.device, dtype=torch.float64)
            if self.V is not None:
                corr = self.V @ self._solve_e(self.V.T @ self.apply_k(u_aux))
                x = x + u_aux - corr
            else:
                x = x + u_aux

            r = f - self.apply_k(x)
            rel = float(r.norm()) / f_norm
            if rel <= tol:
                return CertifiedSolveResult(x, total_iters, rel, True)

        rel = float((f - self.apply_k(x)).norm()) / f_norm
        return CertifiedSolveResult(x, total_iters, rel, rel <= tol)


def solve_skew_dirac_deflated_gmres(
    op_a: WhitenedOperator | Tensor,
    op_c: WhitenedOperator | Tensor,
    b_coupling: Tensor,
    rhs: Tensor,
    *,
    basis: Optional[Tensor] = None,
    base_precond: Optional[Callable[[Tensor], Tensor]] = None,
    tol: float = 1e-8,
    max_iters: int = 500,
    restart: int = 60,
) -> "CertifiedSolveResult":
    """Convenience wrapper solving Skew-Dirac `[[A, B^T], [-B, C]] u = rhs` via right-deflated GMRES."""
    solver = SkewDiracDeflatedGmres(op_a, op_c, b_coupling, basis=basis, base_precond=base_precond)
    return solver.solve(rhs, tol=tol, max_iters=max_iters, restart=restart)


def _extract_contact_patch_modes(
    c_active: Tensor,
    k_ref: WhitenedOperator,
    *,
    coords: Optional[Tensor] = None,
    max_patch_modes: int = 8,
    seed: int = 0,
) -> Tensor:
    """Build low-order active contact patch modes `Phi_A` (shape `(m_A, k_p)`).

    Combines:
      1. Exact connected-component patch indicators (discovered from the sparsity graph of
         `k_ref` on DOFs touched by `c_active`) + optional linear coordinate tilt modes per patch.
      2. Algebraic Delassus-smoothed left singular vectors of `C_A (I - omega K_tilde)^s`,
         automatically extracting smooth low-frequency patch modes even when `C_A C_A^T = I`.
    """
    C = c_active.coalesce() if c_active.is_sparse else c_active
    m_a, n_dof = int(C.shape[0]), int(C.shape[1])
    dev = C.device
    if m_a == 0 or max_patch_modes <= 0:
        return torch.zeros((m_a, 0), dtype=torch.float64, device=dev)

    cols: list[Tensor] = []

    # 1. Connected-component patch discovery via adjacency through C_A and K_ref (CPU union-find on active subset)
    if C.is_sparse:
        c_idx = C.indices().detach().cpu()
        c_rows = c_idx[0].tolist()
        c_cols = c_idx[1].tolist()
    else:
        nz = (C.abs() > 1e-15).nonzero(as_tuple=False).detach().cpu()
        c_rows = nz[:, 0].tolist()
        c_cols = nz[:, 1].tolist()

    dof_to_rows: dict[int, list[int]] = {}
    row_dofs: list[list[int]] = [[] for _ in range(m_a)]
    for r_i, c_j in zip(c_rows, c_cols):
        dof_to_rows.setdefault(c_j, []).append(r_i)
        row_dofs[r_i].append(c_j)

    parent = list(range(m_a))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Rows sharing a DOF belong to the same patch
    for rlist in dof_to_rows.values():
        r0 = rlist[0]
        for r_other in rlist[1:]:
            union(r0, r_other)

    # Rows whose touched DOFs are adjacent in K_ref (1-hop mesh edge) belong to the same patch
    if len(dof_to_rows) > 0 and k_ref.K_raw.is_sparse:
        K_sp = k_ref.K_raw.coalesce()
        k_idx = K_sp.indices().detach().cpu()
        active_set = set(dof_to_rows.keys())
        k_r = k_idx[0].tolist()
        k_c = k_idx[1].tolist()
        for u, v in zip(k_r, k_c):
            if u in active_set and v in active_set and u != v:
                union(dof_to_rows[u][0], dof_to_rows[v][0])
    elif len(dof_to_rows) > 0:
        active_list = sorted(dof_to_rows.keys())
        idx_t = torch.tensor(active_list, dtype=torch.long, device=k_ref.device)
        sub = k_ref.K_raw.index_select(0, idx_t).index_select(1, idx_t).abs()
        nz_k = (sub > 1e-15).nonzero(as_tuple=False).detach().cpu().tolist()
        for ii, jj in nz_k:
            if ii != jj:
                union(dof_to_rows[active_list[ii]][0], dof_to_rows[active_list[jj]][0])

    patches: dict[int, list[int]] = {}
    for r_i in range(m_a):
        patches.setdefault(find(r_i), []).append(r_i)
    # Sort largest patches first so budget prioritizes dominant contact zones
    sorted_patches = sorted(patches.values(), key=len, reverse=True)

    coords_row: Optional[Tensor] = None
    if coords is not None and coords.numel() > 0:
        c_cpu = coords.detach().to(device=dev, dtype=torch.float64)
        if c_cpu.shape[0] == n_dof:
            # Average DOF coordinates per contact row
            c_abs = torch.sparse_coo_tensor(
                C.indices(), C.values().abs().to(torch.float64), C.shape, device=dev, dtype=torch.float64
            ).coalesce() if C.is_sparse else C.abs().to(torch.float64)
            w_sum = _apply_linear(c_abs, torch.ones(n_dof, dtype=torch.float64, device=dev)).clamp_min(1e-30)
            coords_row = _apply_linear(c_abs, c_cpu) / w_sum[:, None]
        elif c_cpu.shape[0] == m_a:
            coords_row = c_cpu

    # Add per-patch constant mode (and linear tilts if coords provided)
    for r_idx in sorted_patches:
        if len(cols) >= max_patch_modes:
            break
        ind = torch.zeros(m_a, dtype=torch.float64, device=dev)
        idx_t = torch.tensor(r_idx, dtype=torch.long, device=dev)
        ind.index_fill_(0, idx_t, 1.0)
        cols.append(ind)
        if coords_row is not None and len(r_idx) >= 2:
            sub_c = coords_row.index_select(0, idx_t)
            centered = sub_c - sub_c.mean(dim=0, keepdim=True)
            for d_i in range(centered.shape[1]):
                if len(cols) >= max_patch_modes:
                    break
                if float(centered[:, d_i].norm()) > 1e-10:
                    tilt = torch.zeros(m_a, dtype=torch.float64, device=dev)
                    tilt.index_copy_(0, idx_t, centered[:, d_i])
                    cols.append(tilt)

    # 2. Fill remaining budget with Delassus-smoothed left singular vectors of C_A (I - omega K_tilde)^s
    rem = max_patch_modes - len(cols)
    if rem > 0 and m_a > len(cols):
        omega = _safe_jacobi_omega(k_ref, 2.0 / 3.0)
        smooth_steps = 4
        C_t = C.t().coalesce() if C.is_sparse else C.T

        def apply_s(X: Tensor) -> Tensor:
            Y = X.to(device=dev, dtype=torch.float64)
            for _ in range(smooth_steps):
                Y = Y - omega * k_ref.apply_tilde(Y).to(torch.float64)
            return Y

        def apply_b(X: Tensor) -> Tensor:
            return _apply_linear(C, apply_s(X))

        def apply_bt(Y: Tensor) -> Tensor:
            return apply_s(_apply_linear(C_t, Y))

        U_s, _, _ = extract_interface_svd_matrix_free(
            (apply_b, apply_bt),
            rank=rem,
            oversample=4,
            power_iters=1,
            seed=seed,
            shape=(m_a, n_dof),
            device=dev,
        )
        for j in range(U_s.shape[1]):
            cols.append(U_s[:, j])

    if not cols:
        return torch.ones((m_a, 1), dtype=torch.float64, device=dev) / math.sqrt(m_a)
    phi_raw = torch.stack(cols[:max_patch_modes], dim=1)
    return _orthonormalize_columns([phi_raw], tol=1e-10, n_rows=m_a, device=dev)


def augment_contact_patch_basis(
    k_base: Optional[WhitenedOperator | Tensor],
    k_active: WhitenedOperator | Tensor,
    c_active: Optional[Tensor],
    rho: float,
    v_theta: Optional[Tensor],
    *,
    local_precond: Optional[Callable[[Tensor], Tensor]] = None,
    patch_modes: Optional[Tensor] = None,
    coords: Optional[Tensor] = None,
    max_patch_modes: int = 8,
    smoother_sweeps: int = 6,
    ortho_tol: float = 1e-10,
    seed: int = 0,
    return_patch_only: bool = False,
) -> Tensor:
    """Algebraic zero-retraining contact-boundary augmentation `V_{dA}` (Track 3B / Open Problem #889).

    Given active-set Newton Hessian `K(A) = K_0 + rho C_A^T C_A` and static basis `V_theta`
    (in raw physical coordinates):
        V_{dA} = orth([ M_loc(A)^{-1} (K(A) - K_0) V_theta,  M_loc(A)^{-1} C_A^T Phi_A ])

    Eliminates coarse-grid contact locking and high-contrast partial-pinning modes across the
    active-set boundary `dA` at O(k N) cost. Returns `orth([V_theta, V_{dA}])` in raw physical
    coordinates (or `V_{dA}` alone when `return_patch_only=True`).
    """
    w_act = _as_whitened(k_active)
    w_base = _as_whitened(k_base) if k_base is not None else w_act
    n = w_act.n
    dev = w_act.device

    v_raw: Optional[Tensor] = None
    if v_theta is not None and v_theta.numel() > 0:
        v_raw = v_theta.to(device=dev, dtype=torch.float64)
        if v_raw.ndim == 1:
            v_raw = v_raw.unsqueeze(1)

    has_c = c_active is not None and c_active.numel() > 0 and int(c_active.shape[0]) > 0
    if not has_c or rho <= 0.0:
        if return_patch_only:
            return torch.zeros((n, 0), dtype=torch.float64, device=dev)
        return _orthonormalize_columns([v_raw], tol=ortho_tol, n_rows=n, device=dev)

    assert c_active is not None
    C = c_active.to(device=dev, dtype=torch.float64)
    C = C.coalesce() if C.is_sparse else C
    C_t = C.t().coalesce() if C.is_sparse else C.T

    rhs_blocks: list[Tensor] = []

    # Block 1: pinning-defect correction (K(A) - K_0) V_theta
    if v_raw is not None and v_raw.shape[1] > 0:
        if k_base is not None:
            defect = w_act.apply_raw(v_raw).to(torch.float64) - w_base.apply_raw(v_raw).to(torch.float64)
        else:
            defect = float(rho) * _apply_linear(C_t, _apply_linear(C, v_raw))
        d_norms = defect.norm(dim=0, keepdim=True)
        d_max = float(d_norms.max()) if d_norms.numel() else 0.0
        keep_d = d_norms.squeeze(0) > max(ortho_tol, 1e-10 * d_max)
        if bool(keep_d.any()):
            rhs_blocks.append(defect[:, keep_d] / d_norms[:, keep_d])

    # Block 2: active contact patch modes C_A^T Phi_A
    if patch_modes is not None and patch_modes.numel() > 0:
        phi = patch_modes.to(device=dev, dtype=torch.float64)
        if phi.ndim == 1:
            phi = phi.unsqueeze(1)
    else:
        phi = _extract_contact_patch_modes(C, w_base, coords=coords, max_patch_modes=max_patch_modes, seed=seed)

    if phi.shape[1] > 0:
        patch_rhs = _apply_linear(C_t, phi)
        p_norms = patch_rhs.norm(dim=0, keepdim=True)
        p_max = float(p_norms.max()) if p_norms.numel() else 0.0
        keep_p = p_norms.squeeze(0) > max(ortho_tol, 1e-10 * p_max)
        if bool(keep_p.any()):
            rhs_blocks.append(patch_rhs[:, keep_p] / p_norms[:, keep_p])

    if not rhs_blocks:
        if return_patch_only:
            return torch.zeros((n, 0), dtype=torch.float64, device=dev)
        return _orthonormalize_columns([v_raw], tol=ortho_tol, n_rows=n, device=dev)

    rhs_cat = torch.cat(rhs_blocks, dim=1)
    # Apply M_loc(A)^{-1} to [(K(A)-K_0)V_theta, C_A^T Phi_A]
    W_aug = _batched_pcg_smooth(
        w_act,
        rhs_cat,
        v_basis_tilde=None,
        smoother_sweeps=smoother_sweeps,
        base_precond_raw=local_precond,
    )
    V_patch = _orthonormalize_columns([W_aug], tol=ortho_tol, n_rows=n, device=dev)
    if return_patch_only:
        return V_patch
    return _orthonormalize_columns([v_raw, V_patch], tol=ortho_tol, n_rows=n, device=dev)


@dataclass
class CertifiedSolveResult:
    """Result of certified Deflated-PCG (or Skew-Dirac GMRES) in raw physical coordinates."""

    u: Tensor  # (N,) raw physical solution
    iters: int
    rel_residual: float  # exact ||K u - f||_2 / ||f||_2
    converged: bool
    ritz_cert: Optional[LanczosRitzCertificate] = None


def certified_deflated_pcg(
    whitened: WhitenedOperator,
    rhs_raw: Tensor,
    precond_whitened: Optional[Callable[[Tensor], Tensor]] = None,
    u0_raw: Optional[Tensor] = None,
    tol: float = 1e-6,
    max_iters: int = 1000,
) -> CertifiedSolveResult:
    """Solve `K u = f` to certified raw residual `<= tol` using PCG in whitened coordinates.

    Simultaneously builds a zero-extra-matvec `LanczosRitzCertificate` from PCG `(alphas, betas)`.
    """
    f_raw = rhs_raw.to(device=whitened.device, dtype=torch.float64)
    f_norm = float(f_raw.norm())
    if f_norm <= 1e-30:
        return CertifiedSolveResult(torch.zeros_like(f_raw), 0, 0.0, True, lanczos_ritz_certificate([], []))

    b = whitened.whiten_rhs(f_raw).to(torch.float64)
    x = torch.zeros_like(b) if u0_raw is None else whitened.whiten_sol(u0_raw.to(torch.float64))

    if isinstance(precond_whitened, BnnDeflatedOperator) and u0_raw is None:
        x = precond_whitened.basis.galerkin_solve(b).to(torch.float64)

    r = b - whitened.apply_tilde(x).to(torch.float64)
    z = r if precond_whitened is None else precond_whitened(r).to(torch.float64)
    p = z.clone()
    rz = float(r @ z)
    b_norm = max(1e-30, float(b.norm()))

    def raw_rel_res(x_cur: Tensor) -> float:
        u_cur = whitened.unwhiten_sol(x_cur)
        return float((whitened.apply_raw(u_cur) - f_raw).norm()) / f_norm

    rel = raw_rel_res(x)
    if rel <= tol:
        return CertifiedSolveResult(whitened.unwhiten_sol(x), 0, rel, True, lanczos_ritz_certificate([], []))

    alphas: list[float] = []
    betas: list[float] = []
    iters = 0
    for iters in range(1, max_iters + 1):
        Ap = whitened.apply_tilde(p).to(torch.float64)
        pAp = float(p @ Ap)
        if pAp <= 1e-300:
            break
        alpha = rz / pAp
        alphas.append(alpha)
        x = x + alpha * p
        r = r - alpha * Ap
        if float(r.norm()) <= 0.5 * tol * b_norm:
            rel = raw_rel_res(x)
            if rel <= tol:
                z_end = r if precond_whitened is None else precond_whitened(r).to(torch.float64)
                beta_end = max(0.0, float(r @ z_end)) / max(rz, 1e-300)
                cert = lanczos_ritz_certificate(alphas, betas, last_beta=beta_end)
                return CertifiedSolveResult(whitened.unwhiten_sol(x), iters, rel, True, cert)
        z = r if precond_whitened is None else precond_whitened(r).to(torch.float64)
        rz_new = float(r @ z)
        if rz_new <= 1e-300:
            betas.append(0.0)
            break
        beta = rz_new / rz
        betas.append(beta)
        p = z + beta * p
        rz = rz_new

    rel = raw_rel_res(x)
    cert = lanczos_ritz_certificate(alphas, betas)
    return CertifiedSolveResult(whitened.unwhiten_sol(x), iters, rel, rel <= tol, cert)


def deflation_training_loss(
    whitened: WhitenedOperator,
    V_theta: Tensor,
    probes: Tensor,
    smooth_steps: int = 1,
    smooth_omega: float = 2.0 / 3.0,
    unroll_steps: int = 2,
    reg: float = 1e-5,
) -> Tensor:
    """Differentiable self-supervised Galerkin + unrolled deflated-gradient loss for `GeodeFM`."""
    V = V_theta.to(torch.float64)
    V = V / V.norm(dim=0, keepdim=True).clamp_min(1e-6)
    omega_eff = _safe_jacobi_omega(whitened, smooth_omega)
    for _ in range(max(0, int(smooth_steps))):
        V = V - omega_eff * whitened.apply_tilde(V).to(torch.float64)

    KV = whitened.apply_tilde(V).to(torch.float64)
    E = V.T @ KV
    E = 0.5 * (E + E.T)
    r = E.shape[0]
    eye = torch.eye(r, dtype=torch.float64, device=V.device)
    e_scale = E.diagonal().abs().mean().clamp_min(1.0)
    L_E = torch.linalg.cholesky(E + (reg * e_scale) * eye)

    u_true = probes.to(device=V.device, dtype=torch.float64)
    b = whitened.apply_tilde(u_true).to(torch.float64)

    alpha0 = _solve_chol_safe(L_E, V.T @ b)
    u = V @ alpha0

    for _ in range(max(0, int(unroll_steps))):
        res = b - whitened.apply_tilde(u).to(torch.float64)
        u = u + omega_eff * res
        res2 = b - whitened.apply_tilde(u).to(torch.float64)
        u = u + V @ _solve_chol_safe(L_E, V.T @ res2)

    err = u - u_true
    err_e = (err * whitened.apply_tilde(err).to(torch.float64)).sum(dim=0).clamp_min(0.0)
    ref_e = (u_true * b).sum(dim=0).clamp_min(1e-12)
    return (err_e / ref_e).mean().to(V_theta.dtype)
