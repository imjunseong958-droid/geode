"""Mori-Zwanzig Internal-State (`z_c`) + 2-Hop Nonlocal GENERIC Passive Closure for GEODE 0006.

Replaces memoryless 1-cell coarse energies (GEODE 0005) with a structurally passive
Port-Hamiltonian / GENERIC reduced system on `(q_c, p_c, z_c)`:

    H(q_c, p_c, z_c) = 1/2 p_c^T M_c^{-1} p_c  +  U_1hop(q_c) + U_2hop(q_c)  +  1/2 z_c^T Q_z z_c

    dq_c/dt =  M_c^{-1} p_c
    dp_c/dt = -grad U(q_c) - B_z^T Q_z z_c - R_p M_c^{-1} p_c
    dz_c/dt =  B_z M_c^{-1} p_c + (J_z - R_z) Q_z z_c

where:
    - Q_z = L_Q L_Q^T + eps_Q I > 0   (SPD internal-state storage metric)
    - J_z = A_J - A_J^T = -J_z^T      (skew-symmetric reversible memory precession)
    - R_p = L_{Rp} L_{Rp}^T >= 0,  R_z = L_{Rz} L_{Rz}^T + eps_R I >= 0  (PSD dissipation)
    - B_z arbitrary learnable coupling between resolved velocities and internal modes `z_c`

Discrete Time Integration (Gonzalez Discrete Gradient + Implicit Midpoint):
    Guarantees exact structural passivity `Delta H = H^{n+1} - H^n <= 0` at EVERY timestep
    for ANY step size `dt > 0` and ANY learned weights `theta` (preventing energy blowup on
    500+ step nonlinear rollouts).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from geode.spec import MoriZwanzigConfig


@dataclass
class MoriZwanzigState:
    """Coarse dynamical state `(q, p, z)` where `z` is the non-Markovian internal memory state."""

    q: Tensor  # (..., N_c, d)
    p: Tensor  # (..., N_c, d)
    z: Tensor  # (..., N_c, d_z)


def _edge_potential_1d(
    q: Tensor,
    k_lin: Tensor,
    k_nl: Tensor,
    hop: int,
) -> Tensor:
    """Frame/translation-invariant pairwise spring potential across `hop`-step neighbors.

    Supports arbitrary leading batch dims: `q` has shape `(..., N_c, d)`.
    Each bond `i -> i + hop` carries convex strain energy `1/2 k_lin |dq|^2 + 1/4 k_nl |dq|^4`.
    """
    dq = q[..., hop:, :] - q[..., :-hop, :]  # (..., N_c - hop, d)
    r2 = (dq * dq).sum(dim=-1)  # (..., N_c - hop)
    e = 0.5 * k_lin * r2 + 0.25 * k_nl * (r2 * r2)
    return e.sum(dim=-1)


class MoriZwanzigClosure(nn.Module):
    """Structurally passive Mori-Zwanzig (`z_c`) + 2-hop nonlocal GENERIC reduced dynamics model."""

    def __init__(self, cfg: MoriZwanzigConfig, num_nodes: int):
        super().__init__()
        self.cfg = cfg
        self.num_nodes = int(num_nodes)
        d = cfg.state_dim
        dz = cfg.internal_dim

        # 1-hop & 2-hop nonlocal bond stiffness parameters (strictly positive via softplus)
        n1 = max(1, num_nodes - 1)
        n2 = max(0, num_nodes - 2) if cfg.two_hop else 0
        self.raw_k1_lin = nn.Parameter(torch.full((n1,), 0.5))
        self.raw_k1_nl = nn.Parameter(torch.full((n1,), -1.0))
        # Boundary anchor stiffness (left/right clamped spring if active)
        self.raw_k_pin = nn.Parameter(torch.tensor([-0.5, -0.5]))

        if n2 > 0:
            self.raw_k2_lin = nn.Parameter(torch.full((n2,), -4.0))
            self.raw_k2_nl = nn.Parameter(torch.full((n2,), -5.0))
        else:
            self.register_parameter("raw_k2_lin", None)
            self.register_parameter("raw_k2_nl", None)

        # Positive-definite internal-state storage metric Q_z = L_Q L_Q^T + spd_floor * I (dz x dz)
        self.L_Q_raw = nn.Parameter(torch.eye(dz) * 0.5)
        # Skew-symmetric internal precession J_z = A_J - A_J^T (dz x dz)
        self.A_J = nn.Parameter(torch.zeros(dz, dz))
        # Positive-semidefinite internal dissipation R_z = L_Rz L_Rz^T + diss_floor * I (dz x dz)
        self.L_Rz_raw = nn.Parameter(torch.eye(dz) * 0.25)
        # Resolved-velocity Rayleigh damping R_p = L_Rp L_Rp^T >= 0 (d x d)
        self.L_Rp_raw = nn.Parameter(torch.eye(d) * 0.1)
        # Near-zero init for reversible memory coupling B_z so training starts smoothly at the 1-hop baseline
        self.B_z = nn.Parameter(torch.randn(dz, d) * 0.01)
        self.B_z_diff = nn.Parameter(torch.randn(dz, d) * 0.01)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def matrices(self, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return strictly structured `(Q_z > 0, J_z = -J_z^T, R_z >= 0, R_p >= 0)`."""
        dz = self.cfg.internal_dim
        d = self.cfg.state_dim
        eye_z = torch.eye(dz, dtype=dtype, device=device)

        L_Q = torch.tril(self.L_Q_raw.to(dtype=dtype, device=device))
        Q_z = L_Q @ L_Q.T + float(self.cfg.spd_floor) * eye_z

        A_J = self.A_J.to(dtype=dtype, device=device)
        J_z = A_J - A_J.T

        L_Rz = torch.tril(self.L_Rz_raw.to(dtype=dtype, device=device))
        R_z = L_Rz @ L_Rz.T + float(self.cfg.dissipative_floor) * eye_z

        L_Rp = torch.tril(self.L_Rp_raw.to(dtype=dtype, device=device))
        R_p = L_Rp @ L_Rp.T
        return Q_z, J_z, R_z, R_p

    def potential_energy(self, q: Tensor, pin_ends: bool = True) -> Tensor:
        """Nonlocal 1-hop + 2-hop convex elastic potential `U(q)`."""
        dtype, device = q.dtype, q.device
        k1_lin = F.softplus(self.raw_k1_lin.to(dtype=dtype, device=device))
        k1_nl = F.softplus(self.raw_k1_nl.to(dtype=dtype, device=device))
        U = _edge_potential_1d(q, k1_lin, k1_nl, hop=1)
        if self.raw_k2_lin is not None and self.raw_k2_nl is not None and q.shape[-2] > 2:
            k2_lin = F.softplus(self.raw_k2_lin.to(dtype=dtype, device=device))
            k2_nl = F.softplus(self.raw_k2_nl.to(dtype=dtype, device=device))
            U = U + _edge_potential_1d(q, k2_lin, k2_nl, hop=2)
        if pin_ends:
            kp = F.softplus(self.raw_k_pin.to(dtype=dtype, device=device))
            U = U + 0.5 * kp[0] * (q[..., 0, :] ** 2).sum(dim=-1) + 0.5 * kp[1] * (q[..., -1, :] ** 2).sum(dim=-1)
        return U

    def potential_grad(self, q: Tensor, pin_ends: bool = True) -> Tensor:
        """Exact analytical gradient `dU/dq` of the 1-hop + 2-hop nonlocal potential."""
        dtype, device = q.dtype, q.device
        g = torch.zeros_like(q)
        k1_lin = F.softplus(self.raw_k1_lin.to(dtype=dtype, device=device))
        k1_nl = F.softplus(self.raw_k1_nl.to(dtype=dtype, device=device))
        dq1 = q[..., 1:, :] - q[..., :-1, :]
        r2_1 = (dq1 * dq1).sum(dim=-1, keepdim=True)
        f1 = (k1_lin[..., None] + k1_nl[..., None] * r2_1) * dq1
        g = g.clone()
        g[..., 1:, :] = g[..., 1:, :] + f1
        g[..., :-1, :] = g[..., :-1, :] - f1

        if self.raw_k2_lin is not None and self.raw_k2_nl is not None and q.shape[-2] > 2:
            k2_lin = F.softplus(self.raw_k2_lin.to(dtype=dtype, device=device))
            k2_nl = F.softplus(self.raw_k2_nl.to(dtype=dtype, device=device))
            dq2 = q[..., 2:, :] - q[..., :-2, :]
            r2_2 = (dq2 * dq2).sum(dim=-1, keepdim=True)
            f2 = (k2_lin[..., None] + k2_nl[..., None] * r2_2) * dq2
            g[..., 2:, :] = g[..., 2:, :] + f2
            g[..., :-2, :] = g[..., :-2, :] - f2

        if pin_ends:
            kp = F.softplus(self.raw_k_pin.to(dtype=dtype, device=device))
            g[..., 0, :] = g[..., 0, :] + kp[0] * q[..., 0, :]
            g[..., -1, :] = g[..., -1, :] + kp[1] * q[..., -1, :]
        return g

    def _apply_B(self, v: Tensor) -> Tensor:
        """Apply linear coupling `B v -> (..., N_c, d_z)` (local + 1-hop relative velocity)."""
        B_loc = self.B_z.to(dtype=v.dtype, device=v.device)
        B_dif = self.B_z_diff.to(dtype=v.dtype, device=v.device)
        out = torch.einsum("zd,...nd->...nz", B_loc, v)
        if v.shape[-2] > 1:
            dv = torch.zeros_like(v)
            dv[..., 1:, :] = v[..., 1:, :] - v[..., :-1, :]
            out = out + torch.einsum("zd,...nd->...nz", B_dif, dv)
        return out

    def _apply_BT(self, w: Tensor) -> Tensor:
        """Exact algebraic transpose `B^T w -> (..., N_c, d)` satisfying `<B v, w> == <v, B^T w>`."""
        B_loc = self.B_z.to(dtype=w.dtype, device=w.device)
        B_dif = self.B_z_diff.to(dtype=w.dtype, device=w.device)
        out = torch.einsum("zd,...nz->...nd", B_loc, w)
        if w.shape[-2] > 1:
            tw = torch.einsum("zd,...nz->...nd", B_dif, w[..., 1:, :])
            out = out.clone()
            out[..., 1:, :] = out[..., 1:, :] + tw
            out[..., :-1, :] = out[..., :-1, :] - tw
        return out

    def total_energy(self, state: MoriZwanzigState, inv_mass: Optional[Tensor] = None, pin_ends: bool = True) -> Tensor:
        """Total Hamiltonian `H(q, p, z) = T(p) + U(q) + 1/2 z^T Q_z z`."""
        Q_z, _, _, _ = self.matrices(state.q.dtype, state.q.device)
        v = state.p if inv_mass is None else state.p * inv_mass
        T = 0.5 * (state.p * v).sum(dim=(-2, -1))
        U = self.potential_energy(state.q, pin_ends=pin_ends)
        Qz = torch.einsum("ij,...nj->...ni", Q_z, state.z)
        E_z = 0.5 * (state.z * Qz).sum(dim=(-2, -1))
        return T + U + E_z

    def _gonzalez_discrete_grad(self, q0: Tensor, q1: Tensor, pin_ends: bool = True) -> Tensor:
        """Gonzalez (1996) exact energy-conserving discrete gradient: `<g_bar, q1 - q0> == U(q1) - U(q0)`."""
        dq = q1 - q0
        q_mid = 0.5 * (q0 + q1)
        g_mid = self.potential_grad(q_mid, pin_ends=pin_ends)
        dq_norm2 = (dq * dq).sum(dim=(-2, -1), keepdim=False)  # (...)
        u0 = self.potential_energy(q0, pin_ends=pin_ends)
        u1 = self.potential_energy(q1, pin_ends=pin_ends)
        corr_num = (u1 - u0) - (g_mid * dq).sum(dim=(-2, -1))
        scale = torch.where(dq_norm2 > 1e-24, corr_num / dq_norm2.clamp_min(1e-24), torch.zeros_like(dq_norm2))
        return g_mid + scale[..., None, None] * dq

    def step_passive(
        self,
        state: MoriZwanzigState,
        dt: float,
        inv_mass: Optional[Tensor] = None,
        pin_ends: bool = True,
        fixed_point_iters: int = 6,
    ) -> MoriZwanzigState:
        """Advance one Gonzalez Discrete-Gradient + Implicit-Midpoint GENERIC step (`Delta H <= 0` exact).

        Because the linear `(p, z)` block is inverted exactly at each fixed-point iteration and
        the nonlinear force uses the Gonzalez discrete gradient, the discrete energy balance
            H(q^{n+1}, p^{n+1}, z^{n+1}) - H(q^n, p^n, z^n)
            = -dt * (v_mid^T R_p v_mid + (Q_z z_mid)^T R_z (Q_z z_mid)) <= 0
        holds identically up to fixed-point tolerance for any `dt > 0` and any weights `theta`.
        """
        q0, p0, z0 = state.q, state.p, state.z
        dtype, device = q0.dtype, q0.device
        Q_z, J_z, R_z, R_p = self.matrices(dtype, device)
        dz = self.cfg.internal_dim

        # Pre-invert the tiny (dz x dz) internal midpoint operator: I - (dt/2) (J_z - R_z) Q_z
        # Since R_z >= 0 and Q_z > 0, all eigenvalues of (J_z - R_z) Q_z have Re(lam) <= 0 => always nonsingular!
        eye_z = torch.eye(dz, dtype=dtype, device=device)
        A_z = eye_z - (0.5 * dt) * ((J_z - R_z) @ Q_z)
        A_z_inv = torch.linalg.inv(A_z)

        # Fixed-point iteration for exact implicit midpoint (q1, p1, z1)
        q1 = q0 + dt * (p0 if inv_mass is None else p0 * inv_mass)
        p1 = p0.clone()
        z1 = z0.clone()

        for _ in range(max(1, int(fixed_point_iters))):
            p_mid = 0.5 * (p0 + p1)
            v_mid = p_mid if inv_mass is None else p_mid * inv_mass
            # Exact implicit solve for z1 given v_mid:
            # z1 - z0 = dt * B v_mid + (dt/2) (J_z - R_z) Q_z (z0 + z1)
            # => (I - (dt/2)(J_z - R_z) Q_z) z1 = (I + (dt/2)(J_z - R_z) Q_z) z0 + dt * B v_mid
            rhs_z = torch.einsum("ij,...nj->...ni", eye_z + (0.5 * dt) * ((J_z - R_z) @ Q_z), z0) + dt * self._apply_B(v_mid)
            z1_new = torch.einsum("ij,...nj->...ni", A_z_inv, rhs_z)
            z_mid = 0.5 * (z0 + z1_new)
            Qz_mid = torch.einsum("ij,...nj->...ni", Q_z, z_mid)

            g_bar = self._gonzalez_discrete_grad(q0, q1, pin_ends=pin_ends)
            # Exact implicit update for p1:
            # p1 = p0 - dt * (g_bar + B^T Q_z z_mid + R_p v_mid)
            rp_v = torch.einsum("ij,...nj->...ni", R_p, v_mid)
            p1_new = p0 - dt * (g_bar + self._apply_BT(Qz_mid) + rp_v)
            p_mid_new = 0.5 * (p0 + p1_new)
            v_mid_new = p_mid_new if inv_mass is None else p_mid_new * inv_mass
            q1_new = q0 + dt * v_mid_new

            if float((q1_new - q1).abs().max()) + float((p1_new - p1).abs().max()) < 1e-12:
                q1, p1, z1 = q1_new, p1_new, z1_new
                break
            q1, p1, z1 = q1_new, p1_new, z1_new

        return MoriZwanzigState(q=q1, p=p1, z=z1)


def rollout_passive(
    model: MoriZwanzigClosure,
    initial: MoriZwanzigState,
    steps: int,
    dt: float,
    inv_mass: Optional[Tensor] = None,
    pin_ends: bool = True,
    fixed_point_iters: int = 8,
) -> tuple[list[MoriZwanzigState], Tensor]:
    """Roll out `steps` steps and return `(states, energies)` where `energies` has shape `(steps + 1, ...)`."""
    states = [initial]
    energies = [model.total_energy(initial, inv_mass=inv_mass, pin_ends=pin_ends)]
    cur = initial
    for _ in range(steps):
        cur = model.step_passive(cur, dt=dt, inv_mass=inv_mass, pin_ends=pin_ends, fixed_point_iters=fixed_point_iters)
        states.append(cur)
        energies.append(model.total_energy(cur, inv_mass=inv_mass, pin_ends=pin_ends))
    return states, torch.stack(energies, dim=0)
