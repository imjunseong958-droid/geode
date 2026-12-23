"""Balanced Neumann-Neumann (BNN) SPD Smoothed Deflation & Grassmann-Drift Amortized Cache.

Given a whitened SPD operator `K_tilde`, learned global basis `V_theta` (from `GeodeFM`),
optional deterministic topological/rigid near-nullspace `V_null`, and any base SPD preconditioner
`M_loc^{-1}` (Jacobi, Hiptmair-Xu Hodge `B_HX`, 2-level MG, or `GEODE 0004` Sheaf V-cycle):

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
from typing import Callable, Optional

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
        V_theta: Tensor,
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


class BnnDeflatedOperator:
    """Strictly SPD Balanced Neumann-Neumann (BNN) Deflation Preconditioner in whitened coordinates.

        M_BNN^{-1} r = P^T M_loc^{-1} (P r) + V_s E^{-1} V_s^T r,
        P r = r - K_tilde V_s E^{-1} V_s^T r,   P^T z = z - V_s E^{-1} (K_tilde V_s)^T z.

    Guaranteed symmetric positive definite for ANY SPD `M_loc^{-1}` (Jacobi, Hodge `B_HX`,
    2-level MG, or `GEODE 0004` Sheaf V-cycle), so it drops directly into PCG, MINRES, and IFT adjoints.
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
class CertifiedSolveResult:
    """Result of certified Deflated-PCG in raw physical coordinates."""

    u: Tensor  # (N,) raw physical solution
    iters: int
    rel_residual: float  # exact ||K u - f||_2 / ||f||_2
    converged: bool


def certified_deflated_pcg(
    whitened: WhitenedOperator,
    rhs_raw: Tensor,
    precond_whitened: Optional[Callable[[Tensor], Tensor]] = None,
    u0_raw: Optional[Tensor] = None,
    tol: float = 1e-6,
    max_iters: int = 1000,
) -> CertifiedSolveResult:
    """Solve `K u = f` to certified raw residual `<= tol` using PCG in whitened coordinates."""
    f_raw = rhs_raw.to(device=whitened.device, dtype=torch.float64)
    f_norm = float(f_raw.norm())
    if f_norm <= 1e-30:
        return CertifiedSolveResult(torch.zeros_like(f_raw), 0, 0.0, True)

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
        return CertifiedSolveResult(whitened.unwhiten_sol(x), 0, rel, True)

    iters = 0
    for iters in range(1, max_iters + 1):
        Ap = whitened.apply_tilde(p).to(torch.float64)
        pAp = float(p @ Ap)
        if pAp <= 1e-300:
            break
        alpha = rz / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        if float(r.norm()) <= 0.5 * tol * b_norm:
            rel = raw_rel_res(x)
            if rel <= tol:
                return CertifiedSolveResult(whitened.unwhiten_sol(x), iters, rel, True)
        z = r if precond_whitened is None else precond_whitened(r).to(torch.float64)
        rz_new = float(r @ z)
        if rz_new <= 1e-300:
            break
        p = z + (rz_new / rz) * p
        rz = rz_new

    rel = raw_rel_res(x)
    return CertifiedSolveResult(whitened.unwhiten_sol(x), iters, rel, rel <= tol)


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
