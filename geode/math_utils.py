"""Exact O(3)-equivariant matrix square roots, SO(3)/SE(3) Lie maps, and geometry helpers.

Key mathematical properties:
    1. Cholesky factors L of an anisotropic SPD matrix D are NOT O(3)-equivariant
       because lower-triangular structure breaks rotational symmetry.
       Instead, the unique symmetric positive-definite square root D^{1/2} and
       inverse square root D^{-1/2} satisfy:
           (R D R^T)^{+-1/2} = R D^{+-1/2} R^T   for all R in O(3).
    2. By the Daleckii-Krein formula, the Frechet derivative of A^{+-1/2} has
       divided differences that cancel (lambda_i - lambda_j) identically, making
       both forward and backward passes C^inf smooth even at repeated eigenvalues
       (e.g., isotropic D = d * I).
    3. `sym_pinv_sqrt` extends this equivariantly to symmetric positive-semidefinite
       (rank-deficient) blocks such as 6-DOF coarse Gram matrices on collinear/singleton
       clusters and Grade-0 scalar stalks embedded in lane 0 of R^3 / R^6.
"""

from __future__ import annotations

import torch
from torch import Tensor


def skew(v: Tensor) -> Tensor:
    """Map 3-vectors (..., 3) to skew-symmetric matrices [v]_x (..., 3, 3)."""
    zero = torch.zeros_like(v[..., 0])
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    row0 = torch.stack([zero, -vz, vy], dim=-1)
    row1 = torch.stack([vz, zero, -vx], dim=-1)
    row2 = torch.stack([-vy, vx, zero], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def so3_exp(omega: Tensor) -> Tensor:
    """Exact Rodrigues exponential map exp([omega]_x) in SO(3) with small-angle Taylor series."""
    theta2 = (omega * omega).sum(dim=-1, keepdim=True)  # (..., 1)
    theta = torch.sqrt(theta2.clamp_min(1e-24))
    small = theta2 < 1e-8
    a = torch.where(
        small,
        1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0,
        torch.sin(theta) / theta,
    )
    b = torch.where(
        small,
        0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0,
        (1.0 - torch.cos(theta)) / theta2.clamp_min(1e-24),
    )
    K = skew(omega)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device).expand_as(K)
    return eye + a.unsqueeze(-1) * K + b.unsqueeze(-1) * (K @ K)


def so3_log(R: Tensor) -> Tensor:
    """Inverse Rodrigues map log(R) -> omega in R^3 for R in SO(3)."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(cos_theta)
    vee = torch.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        dim=-1,
    )
    small = theta < 1e-4
    scale = torch.where(
        small,
        0.5 + (theta * theta) / 12.0,
        theta / (2.0 * torch.sin(theta).clamp_min(1e-12)),
    )
    return vee * scale.unsqueeze(-1)


class _SymSqrtAndInvSqrt(torch.autograd.Function):
    """Exact C^inf differentiable (A^{1/2}, A^{-1/2}) for batched symmetric PD matrices.

    Uses Daleckii-Krein closed-form divided differences with zero eigenvalue-collision
    singularity:
        d(A^{1/2})  :  +1 / (s_i + s_j)
        d(A^{-1/2}) :  -1 / (s_i * s_j * (s_i + s_j))
    where s_i = sqrt(max(lambda_i, eps)).
    """

    @staticmethod
    def forward(ctx, A: Tensor, eps: float) -> tuple[Tensor, Tensor]:
        A_sym = 0.5 * (A + A.transpose(-1, -2))
        eigvals, Q = torch.linalg.eigh(A_sym)
        lam = eigvals.clamp_min(eps)
        s = torch.sqrt(lam)
        inv_s = 1.0 / s
        A_sqrt = (Q * s.unsqueeze(-2)) @ Q.transpose(-1, -2)
        A_inv_sqrt = (Q * inv_s.unsqueeze(-2)) @ Q.transpose(-1, -2)
        ctx.save_for_backward(Q, s, inv_s, eigvals)
        ctx.eps = eps
        return A_sqrt, A_inv_sqrt

    @staticmethod
    def backward(ctx, grad_sqrt: Tensor, grad_inv_sqrt: Tensor) -> tuple[Tensor, None]:
        Q, s, inv_s, eigvals = ctx.saved_tensors
        Qt = Q.transpose(-1, -2)
        s_sum = s.unsqueeze(-1) + s.unsqueeze(-2)  # (..., d, d)
        G_eig = torch.zeros_like(s_sum)
        if grad_sqrt is not None:
            gs = 0.5 * (grad_sqrt + grad_sqrt.transpose(-1, -2))
            G_eig = G_eig + (Qt @ gs @ Q) / s_sum
        if grad_inv_sqrt is not None:
            gi = 0.5 * (grad_inv_sqrt + grad_inv_sqrt.transpose(-1, -2))
            denom = s.unsqueeze(-1) * s.unsqueeze(-2) * s_sum
            G_eig = G_eig - (Qt @ gi @ Q) / denom
        # Respect clamp floor gradient on eigenvalues below eps
        active = (eigvals > ctx.eps).to(G_eig.dtype)
        diag_mask = torch.diag_embed(active)
        off_mask = 1.0 - torch.eye(s.shape[-1], dtype=G_eig.dtype, device=G_eig.device)
        G_eig = G_eig * (diag_mask + off_mask)
        grad_A = Q @ G_eig @ Qt
        return 0.5 * (grad_A + grad_A.transpose(-1, -2)), None


def sym_sqrt_and_inv_sqrt(A: Tensor, eps: float = 1e-8) -> tuple[Tensor, Tensor]:
    """Return exact O(3)-equivariant (A^{1/2}, A^{-1/2}) for batched SPD matrices (..., d, d)."""
    return _SymSqrtAndInvSqrt.apply(A, eps)


class _SymPinvSqrt(torch.autograd.Function):
    """Exact O(d)-equivariant symmetric pseudoinverse square root (A^{1/2}, A^{+1/2}, P_active).

    Cleanly handles rank-deficient PSD blocks (collinear/singleton 6-DOF rigid aggregates and
    Grade-0 scalar stalks embedded in lane 0) by zeroing eigenmodes below `rel_tol * lam_max`.
    """

    @staticmethod
    def forward(
        ctx, A: Tensor, rel_tol: float, abs_eps: float
    ) -> tuple[Tensor, Tensor, Tensor]:
        A_sym = 0.5 * (A + A.transpose(-1, -2))
        eigvals, Q = torch.linalg.eigh(A_sym)
        lam_max = eigvals[..., -1:].clamp_min(abs_eps)
        thresh = (rel_tol * lam_max).clamp_min(abs_eps)
        active = eigvals > thresh
        lam_safe = torch.where(active, eigvals.clamp_min(abs_eps), torch.ones_like(eigvals))
        s = torch.where(active, torch.sqrt(lam_safe), torch.zeros_like(eigvals))
        inv_s = torch.where(active, 1.0 / torch.sqrt(lam_safe), torch.zeros_like(eigvals))
        act_f = active.to(A.dtype)

        Qt = Q.transpose(-1, -2)
        A_sqrt = (Q * s.unsqueeze(-2)) @ Qt
        A_pinv_sqrt = (Q * inv_s.unsqueeze(-2)) @ Qt
        P_active = (Q * act_f.unsqueeze(-2)) @ Qt

        A_sqrt = 0.5 * (A_sqrt + A_sqrt.transpose(-1, -2))
        A_pinv_sqrt = 0.5 * (A_pinv_sqrt + A_pinv_sqrt.transpose(-1, -2))
        P_active = 0.5 * (P_active + P_active.transpose(-1, -2))

        ctx.save_for_backward(Q, s, inv_s, act_f)
        return A_sqrt, A_pinv_sqrt, P_active

    @staticmethod
    def backward(
        ctx, grad_sqrt: Tensor, grad_pinv: Tensor, _grad_proj: Tensor
    ) -> tuple[Tensor, None, None]:
        Q, s, inv_s, act_f = ctx.saved_tensors
        Qt = Q.transpose(-1, -2)
        pair_active = act_f.unsqueeze(-1) * act_f.unsqueeze(-2)
        s_sum = (s.unsqueeze(-1) + s.unsqueeze(-2)).clamp_min(1e-12)
        G_eig = torch.zeros_like(s_sum)
        if grad_sqrt is not None:
            gs = 0.5 * (grad_sqrt + grad_sqrt.transpose(-1, -2))
            G_eig = G_eig + pair_active * (Qt @ gs @ Q) / s_sum
        if grad_pinv is not None:
            gp = 0.5 * (grad_pinv + grad_pinv.transpose(-1, -2))
            denom = (s.unsqueeze(-1) * s.unsqueeze(-2) * s_sum).clamp_min(1e-18)
            G_eig = G_eig - pair_active * (Qt @ gp @ Q) / denom
        grad_A = Q @ G_eig @ Qt
        return 0.5 * (grad_A + grad_A.transpose(-1, -2)), None, None


def sym_pinv_sqrt(
    A: Tensor, rel_tol: float = 1e-4, abs_eps: float = 1e-10
) -> tuple[Tensor, Tensor, Tensor]:
    """Return exact O(d)-equivariant (A^{1/2}, A^{+1/2}, P_active) for batched PSD matrices."""
    return _SymPinvSqrt.apply(A, rel_tol, abs_eps)


def safe_unit(v: Tensor, eps: float | Tensor = 1e-8) -> tuple[Tensor, Tensor]:
    """Return (unit_vector, norm) safely handling zero vectors with smooth gradients."""
    norm2 = (v * v).sum(dim=-1, keepdim=True)
    norm = torch.sqrt(norm2 + eps * eps)
    return v / norm, norm


def robust_scale(x_norm: Tensor, eps: float = 1e-8) -> Tensor:
    """Degree-1 homogeneous robust global scale immune to 1% extreme contact spikes.

    Computes the median of active positive norms (falling back to mean if all tiny).
    Strictly satisfies robust_scale(c * x) == c * robust_scale(x) for c > 0.
    """
    flat = x_norm.reshape(-1)
    max_val = flat.max()
    if max_val <= eps:
        return max_val.new_tensor(1.0)
    active = flat[flat > max_val * 1e-7]
    if active.numel() == 0:
        return max_val.clamp_min(eps)
    return torch.median(active).clamp_min(eps)
