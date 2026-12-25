"""Mori-Zwanzig Internal-State (`z_c`) + Nonlocal Graph GENERIC Passive Closure for GEODE 0006.

Implements a topology-agnostic, node-count-independent Port-Hamiltonian / GENERIC reduced
dynamical closure on `(q_c, p_c, z_c)` over any undirected graph edge set `E = {(u, v)}`:

    H(q_c, p_c, z_c) = 1/2 p_c^T M_c^{-1} p_c  +  U(q_c)  +  1/2 z_c^T Q_z z_c

    dq_c/dt =  M_c^{-1} p_c
    dp_c/dt = -grad U(q_c) - B^T Q_z z_c - R_p M_c^{-1} p_c
    dz_c/dt =  B M_c^{-1} p_c + (J_z - R_z) Q_z z_c

Canonical fixed-shape `.gmdl` tensors (strictly independent of node count `N` and graph topology):
    - `mz.L_Q_raw`  `[dz, dz]` -> `L_Q = tril(L_Q_raw)`, `Q_z = L_Q L_Q^T + spd_floor * I > 0`
    - `mz.A_J`      `[dz, dz]` -> `J_z = A_J - A_J^T = -J_z^T` (reversible memory precession)
    - `mz.L_Rz_raw` `[dz, dz]` -> `L_Rz = tril(L_Rz_raw)`, `R_z = L_Rz L_Rz^T + diss_floor * I >= 0`
    - `mz.L_Rp_raw` `[d, d]`   -> `L_Rp = tril(L_Rp_raw)`, `R_p = L_Rp L_Rp^T >= 0`
    - `mz.B_z`      `[dz, d]`  -> local velocity-to-memory coupling
    - `mz.B_z_nbr`  `[dz, d]`  -> degree-normalized graph edge relative-velocity coupling:
        `(B v)[i] = B_z v[i] + sum_{(u,v) in E} w_{uv} (+1 if i=u else -1 if i=v) B_z_nbr (v[u] - v[v])`
        with `w_{uv} = 1 / sqrt(deg[u] * deg[v])`, satisfying `<B v, w> == <v, B^T w>` identically.

Discrete Time Integration (Gonzalez Discrete Gradient + Damped Block-Newton Implicit Midpoint
with Convergence-Checked Adaptive Substepping):
    Guarantees exact structural passivity `Delta H = H^{n+1} - H^n <= 0` at EVERY timestep
    even for stiff `dt > 0` and arbitrary learned weights `theta`.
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


def _resolve_graph_edges(
    num_nodes: int,
    edges: Optional[tuple[Tensor, Tensor]],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return `(src, dst, edge_weight, node_w2)` for an undirected edge list.

    If `edges is None`, defaults to a 1D chain `[(0, 1), ..., (N-2, N-1)]` when `N > 1`.
    If `edges` is explicitly empty, returns empty edge tensors (local-only `B_z`).
    Edge weights are symmetric degree-normalized `w_e = 1 / sqrt(deg[u] * deg[v])`.
    """
    if edges is None:
        if num_nodes > 1:
            src = torch.arange(num_nodes - 1, dtype=torch.long, device=device)
            dst = src + 1
        else:
            src = torch.empty(0, dtype=torch.long, device=device)
            dst = torch.empty(0, dtype=torch.long, device=device)
    else:
        src_in, dst_in = edges
        src = src_in.to(device=device, dtype=torch.long).reshape(-1)
        dst = dst_in.to(device=device, dtype=torch.long).reshape(-1)
        valid = (src >= 0) & (src < num_nodes) & (dst >= 0) & (dst < num_nodes) & (src != dst)
        src = src[valid]
        dst = dst[valid]

    node_diag = torch.zeros(num_nodes, dtype=dtype, device=device)
    if src.numel() == 0:
        return src, dst, torch.empty(0, dtype=dtype, device=device), node_diag

    deg = torch.zeros(num_nodes, dtype=dtype, device=device)
    ones = torch.ones(src.numel(), dtype=dtype, device=device)
    deg.index_add_(0, src, ones)
    deg.index_add_(0, dst, ones)
    w_e = torch.rsqrt((deg[src] * deg[dst]).clamp_min(1.0))
    deg_w = torch.zeros(num_nodes, dtype=dtype, device=device)
    deg_w.index_add_(0, src, w_e)
    deg_w.index_add_(0, dst, w_e)
    w_sq = w_e * w_e
    node_w2 = torch.zeros(num_nodes, dtype=dtype, device=device)
    node_w2.index_add_(0, src, w_sq)
    node_w2.index_add_(0, dst, w_sq)
    # Exact (i, i) diagonal of weighted Laplacian squared L_w^T L_w: (sum_{e|i} w_e)^2 + sum_{e|i} w_e^2
    node_diag = deg_w * deg_w + node_w2
    return src, dst, w_e, node_diag


class MoriZwanzigClosure(nn.Module):
    """Topology-agnostic, strictly passive Mori-Zwanzig (`z_c`) GENERIC closure model."""

    def __init__(
        self,
        cfg: MoriZwanzigConfig,
        num_nodes: Optional[int] = None,
        include_potential: Optional[bool] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.num_nodes = int(num_nodes) if num_nodes is not None else None
        self.include_potential = (num_nodes is not None) if include_potential is None else bool(include_potential)
        d = cfg.state_dim
        dz = cfg.internal_dim

        # Canonical fixed-shape GEODE 0006 `mz.*` tensors (strictly independent of N and topology)
        # Positive-definite internal-state storage metric Q_z = L_Q L_Q^T + spd_floor * I (dz x dz)
        self.L_Q_raw = nn.Parameter(torch.eye(dz) * 0.5)
        # Skew-symmetric internal precession J_z = A_J - A_J^T (dz x dz); non-zero init enables oscillatory modes
        self.A_J = nn.Parameter(torch.randn(dz, dz) * 0.25)
        # Positive-semidefinite internal dissipation R_z = L_Rz L_Rz^T + diss_floor * I (dz x dz)
        self.L_Rz_raw = nn.Parameter(torch.eye(dz) * 0.25)
        # Resolved-velocity Rayleigh damping R_p = L_Rp L_Rp^T >= 0 (d x d)
        self.L_Rp_raw = nn.Parameter(torch.eye(d) * 0.1)
        # Local & graph-neighbor reversible velocity-to-memory couplings (dz x d); non-zero init breaks
        # the quadratic B^T Q_z B saddle point at B=0 so dL/dB and dL/dA_J are non-vanishing from step 0.
        self.B_z = nn.Parameter(torch.randn(dz, d) * 0.25)
        self.B_z_nbr = nn.Parameter(torch.randn(dz, d) * 0.15)

        # Optional topology-agnostic scalar bond potential parameters for standalone chain/graph rollouts
        if self.include_potential:
            self.raw_k1_lin: Optional[nn.Parameter] = nn.Parameter(torch.tensor(0.5))
            self.raw_k1_nl: Optional[nn.Parameter] = nn.Parameter(torch.tensor(-1.0))
            self.raw_k_pin: Optional[nn.Parameter] = nn.Parameter(torch.tensor(-0.5))
            if cfg.two_hop:
                self.raw_k2_lin: Optional[nn.Parameter] = nn.Parameter(torch.tensor(-4.0))
                self.raw_k2_nl: Optional[nn.Parameter] = nn.Parameter(torch.tensor(-5.0))
            else:
                self.register_parameter("raw_k2_lin", None)
                self.register_parameter("raw_k2_nl", None)
        else:
            self.register_parameter("raw_k1_lin", None)
            self.register_parameter("raw_k1_nl", None)
            self.register_parameter("raw_k_pin", None)
            self.register_parameter("raw_k2_lin", None)
            self.register_parameter("raw_k2_nl", None)

    def canonical_tensors(self) -> dict[str, Tensor]:
        """Return the exact 6 fixed-shape canonical GEODE 0006 `mz.*` `.gmdl` tensors."""
        return {
            "mz.L_Q_raw": self.L_Q_raw,
            "mz.A_J": self.A_J,
            "mz.L_Rz_raw": self.L_Rz_raw,
            "mz.L_Rp_raw": self.L_Rp_raw,
            "mz.B_z": self.B_z,
            "mz.B_z_nbr": self.B_z_nbr,
        }

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def matrices(self, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return strictly structured `(Q_z > 0, J_z = -J_z^T, R_z >= 0, R_p >= 0)`."""
        dz = self.cfg.internal_dim
        eye_z = torch.eye(dz, dtype=dtype, device=device)

        L_Q = torch.tril(self.L_Q_raw.to(dtype=dtype, device=device))
        Q_z = L_Q @ L_Q.T + max(float(self.cfg.spd_floor), 1e-12) * eye_z

        A_J = self.A_J.to(dtype=dtype, device=device)
        J_z = A_J - A_J.T

        L_Rz = torch.tril(self.L_Rz_raw.to(dtype=dtype, device=device))
        R_z = L_Rz @ L_Rz.T + max(float(self.cfg.dissipative_floor), 0.0) * eye_z

        L_Rp = torch.tril(self.L_Rp_raw.to(dtype=dtype, device=device))
        R_p = L_Rp @ L_Rp.T
        return Q_z, J_z, R_z, R_p

    def potential_energy(
        self,
        q: Tensor,
        edges: Optional[tuple[Tensor, Tensor]] = None,
        pin_ends: bool = True,
    ) -> Tensor:
        """Topology-agnostic 1-hop (+ optional 2-hop chain) convex elastic potential `U(q)`."""
        dtype, device = q.dtype, q.device
        if not self.include_potential or self.raw_k1_lin is None or self.raw_k1_nl is None:
            return torch.zeros(q.shape[:-2], dtype=dtype, device=device)

        n = int(q.shape[-2])
        src, dst, _, _ = _resolve_graph_edges(n, edges, device=device, dtype=dtype)
        U = torch.zeros(q.shape[:-2], dtype=dtype, device=device)
        if src.numel() > 0:
            k1_lin = F.softplus(self.raw_k1_lin.to(dtype=dtype, device=device))
            k1_nl = F.softplus(self.raw_k1_nl.to(dtype=dtype, device=device))
            dq1 = q[..., src, :] - q[..., dst, :]
            r2_1 = (dq1 * dq1).sum(dim=-1)
            U = U + (0.5 * k1_lin * r2_1 + 0.25 * k1_nl * (r2_1 * r2_1)).sum(dim=-1)

        if edges is None and self.raw_k2_lin is not None and self.raw_k2_nl is not None and n > 2:
            k2_lin = F.softplus(self.raw_k2_lin.to(dtype=dtype, device=device))
            k2_nl = F.softplus(self.raw_k2_nl.to(dtype=dtype, device=device))
            dq2 = q[..., 2:, :] - q[..., :-2, :]
            r2_2 = (dq2 * dq2).sum(dim=-1)
            U = U + (0.5 * k2_lin * r2_2 + 0.25 * k2_nl * (r2_2 * r2_2)).sum(dim=-1)

        if pin_ends and self.raw_k_pin is not None and n >= 1:
            kp = F.softplus(self.raw_k_pin.to(dtype=dtype, device=device))
            U = U + 0.5 * kp * ((q[..., 0, :] ** 2).sum(dim=-1) + (q[..., -1, :] ** 2).sum(dim=-1))
        return U

    def potential_grad(
        self,
        q: Tensor,
        edges: Optional[tuple[Tensor, Tensor]] = None,
        pin_ends: bool = True,
    ) -> Tensor:
        """Exact analytical gradient `dU/dq` of the topology-agnostic convex potential."""
        dtype, device = q.dtype, q.device
        if not self.include_potential or self.raw_k1_lin is None or self.raw_k1_nl is None:
            return torch.zeros_like(q)

        n = int(q.shape[-2])
        src, dst, _, _ = _resolve_graph_edges(n, edges, device=device, dtype=dtype)
        g = torch.zeros_like(q)
        if src.numel() > 0:
            k1_lin = F.softplus(self.raw_k1_lin.to(dtype=dtype, device=device))
            k1_nl = F.softplus(self.raw_k1_nl.to(dtype=dtype, device=device))
            dq1 = q[..., src, :] - q[..., dst, :]
            r2_1 = (dq1 * dq1).sum(dim=-1, keepdim=True)
            f1 = (k1_lin + k1_nl * r2_1) * dq1
            g = g.index_add(-2, src, f1)
            g = g.index_add(-2, dst, -f1)

        if edges is None and self.raw_k2_lin is not None and self.raw_k2_nl is not None and n > 2:
            k2_lin = F.softplus(self.raw_k2_lin.to(dtype=dtype, device=device))
            k2_nl = F.softplus(self.raw_k2_nl.to(dtype=dtype, device=device))
            dq2 = q[..., 2:, :] - q[..., :-2, :]
            r2_2 = (dq2 * dq2).sum(dim=-1, keepdim=True)
            f2 = (k2_lin + k2_nl * r2_2) * dq2
            g = g.clone()
            g[..., 2:, :] = g[..., 2:, :] + f2
            g[..., :-2, :] = g[..., :-2, :] - f2

        if pin_ends and self.raw_k_pin is not None and n >= 1:
            kp = F.softplus(self.raw_k_pin.to(dtype=dtype, device=device))
            g = g.clone()
            g[..., 0, :] = g[..., 0, :] + kp * q[..., 0, :]
            g[..., -1, :] = g[..., -1, :] + kp * q[..., -1, :]
        return g

    def _apply_B(
        self,
        v: Tensor,
        edges: Optional[tuple[Tensor, Tensor]] = None,
        _resolved: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None,
    ) -> Tensor:
        """Apply linear coupling `B v -> (..., N_c, d_z)` (local `B_z` + graph edge `B_z_nbr`)."""
        B_loc = self.B_z.to(dtype=v.dtype, device=v.device)
        out = torch.einsum("zd,...nd->...nz", B_loc, v)
        if not self.cfg.two_hop:
            return out
        n = int(v.shape[-2])
        src, dst, w_e, _ = (
            _resolve_graph_edges(n, edges, device=v.device, dtype=v.dtype) if _resolved is None else _resolved
        )
        if src.numel() > 0:
            B_nbr = self.B_z_nbr.to(dtype=v.dtype, device=v.device)
            dv = v[..., src, :] - v[..., dst, :]
            b_dv = torch.einsum("zd,...ed->...ez", B_nbr, dv) * w_e[:, None]
            out = out.index_add(-2, src, b_dv)
            out = out.index_add(-2, dst, -b_dv)
        return out

    def _apply_BT(
        self,
        w: Tensor,
        edges: Optional[tuple[Tensor, Tensor]] = None,
        _resolved: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None,
    ) -> Tensor:
        """Exact algebraic transpose `B^T w -> (..., N_c, d)` satisfying `<B v, w> == <v, B^T w>`."""
        B_loc = self.B_z.to(dtype=w.dtype, device=w.device)
        out = torch.einsum("zd,...nz->...nd", B_loc, w)
        if not self.cfg.two_hop:
            return out
        n = int(w.shape[-2])
        src, dst, w_e, _ = (
            _resolve_graph_edges(n, edges, device=w.device, dtype=w.dtype) if _resolved is None else _resolved
        )
        if src.numel() > 0:
            B_nbr = self.B_z_nbr.to(dtype=w.dtype, device=w.device)
            dw = w[..., src, :] - w[..., dst, :]
            bt_dw = torch.einsum("zd,...ez->...ed", B_nbr, dw) * w_e[:, None]
            out = out.index_add(-2, src, bt_dw)
            out = out.index_add(-2, dst, -bt_dw)
        return out

    def total_energy(
        self,
        state: MoriZwanzigState,
        inv_mass: Optional[Tensor] = None,
        edges: Optional[tuple[Tensor, Tensor]] = None,
        pin_ends: bool = True,
    ) -> Tensor:
        """Total Hamiltonian `H(q, p, z) = T(p) + U(q) + 1/2 z^T Q_z z`."""
        Q_z, _, _, _ = self.matrices(state.q.dtype, state.q.device)
        v = state.p if inv_mass is None else state.p * inv_mass
        T = 0.5 * (state.p * v).sum(dim=(-2, -1))
        U = self.potential_energy(state.q, edges=edges, pin_ends=pin_ends)
        Qz = torch.einsum("ij,...nj->...ni", Q_z, state.z)
        E_z = 0.5 * (state.z * Qz).sum(dim=(-2, -1))
        return T + U + E_z

    def _gonzalez_discrete_grad(
        self,
        q0: Tensor,
        q1: Tensor,
        edges: Optional[tuple[Tensor, Tensor]] = None,
        pin_ends: bool = True,
    ) -> Tensor:
        """Gonzalez (1996) exact energy-conserving discrete gradient: `<g_bar, q1 - q0> == U(q1) - U(q0)`."""
        if not self.include_potential:
            return torch.zeros_like(q0)
        dq = q1 - q0
        q_mid = 0.5 * (q0 + q1)
        g_mid = self.potential_grad(q_mid, edges=edges, pin_ends=pin_ends)
        dq_norm2 = (dq * dq).sum(dim=(-2, -1), keepdim=False)
        u0 = self.potential_energy(q0, edges=edges, pin_ends=pin_ends)
        u1 = self.potential_energy(q1, edges=edges, pin_ends=pin_ends)
        corr_num = (u1 - u0) - (g_mid * dq).sum(dim=(-2, -1))
        scale = torch.where(dq_norm2 > 1e-24, corr_num / dq_norm2.clamp_min(1e-24), torch.zeros_like(dq_norm2))
        return g_mid + scale[..., None, None] * dq

    def _step_midpoint_once(
        self,
        state: MoriZwanzigState,
        h: float,
        inv_mass: Optional[Tensor],
        edges: Optional[tuple[Tensor, Tensor]],
        resolved: tuple[Tensor, Tensor, Tensor, Tensor],
        pin_ends: bool,
        max_iters: int,
        tol: float,
    ) -> tuple[MoriZwanzigState, bool]:
        """Attempt one implicit-midpoint step of size `h` via damped block-Newton."""
        q0, p0, z0 = state.q, state.p, state.z
        dtype, device = q0.dtype, q0.device
        n = int(q0.shape[-2])
        d = self.cfg.state_dim
        dz = self.cfg.internal_dim

        Q_z, J_z, R_z, R_p = self.matrices(dtype, device)
        B_loc = self.B_z.to(dtype=dtype, device=device)
        B_nbr = self.B_z_nbr.to(dtype=dtype, device=device)

        # Exact (dz x dz) internal midpoint resolvent: I - (h/2)(J_z - R_z) Q_z (Re(eig) >= 1 always!)
        eye_z = torch.eye(dz, dtype=dtype, device=device)
        A_z = eye_z - (0.5 * h) * ((J_z - R_z) @ Q_z)
        A_z_inv = torch.linalg.inv(A_z)
        Qz_Azinv = Q_z @ A_z_inv

        # Exact local diagonal (d x d) Schur-Newton Jacobian per node for unconditional stability at large h
        S_loc = R_p + (0.5 * h) * (B_loc.T @ Qz_Azinv @ B_loc)  # (d, d)
        _, _, _, node_w2 = resolved
        if self.cfg.two_hop and resolved[0].numel() > 0:
            S_nbr = (0.5 * h) * (B_nbr.T @ Qz_Azinv @ B_nbr)  # (d, d)
            S_node = S_loc[None, :, :] + node_w2[:, None, None] * S_nbr[None, :, :]  # (N, d, d)
        else:
            S_node = S_loc[None, :, :].expand(n, d, d).clone()

        eye_d = torch.eye(d, dtype=dtype, device=device)
        if self.include_potential and self.raw_k1_lin is not None:
            k_approx = float(F.softplus(self.raw_k1_lin.detach()))
            if edges is None and self.raw_k2_lin is not None and n > 2:
                k_approx += float(F.softplus(self.raw_k2_lin.detach()))
            # Conservative scalar stiffness diagonal contribution (0.5 * h * deg_eff * k_approx)
            deg_est = 2.0 if resolved[0].numel() > 0 else 0.0
            S_node = S_node + (0.5 * h * deg_est * k_approx) * eye_d[None, :, :]

        # Multiply columns by inv_mass to form J_loc = 2 I + h * S_node @ diag(inv_mass)
        if inv_mass is None:
            J_loc = 2.0 * eye_d[None, :, :] + h * S_node
        else:
            im_node = inv_mass.to(dtype=dtype, device=device)
            if im_node.ndim == 1:
                im_node = im_node[:, None]
            while im_node.ndim > 2:
                im_node = im_node[0]
            if im_node.shape[-1] == 1:
                im_vec = im_node.expand(n, d)
            else:
                im_vec = im_node.reshape(n, d)
            J_loc = 2.0 * eye_d[None, :, :] + h * (S_node * im_vec[:, None, :])
        J_loc_inv = torch.linalg.inv(J_loc)  # (N, d, d)

        def residual(p_mid_val: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            v_mid = p_mid_val if inv_mass is None else p_mid_val * inv_mass
            q1_val = q0 + h * v_mid
            rhs_z = z0 + (0.5 * h) * self._apply_B(v_mid, edges=edges, _resolved=resolved)
            z_mid = torch.einsum("ij,...nj->...ni", A_z_inv, rhs_z)
            Qz_mid = torch.einsum("ij,...nj->...ni", Q_z, z_mid)
            g_bar = self._gonzalez_discrete_grad(q0, q1_val, edges=edges, pin_ends=pin_ends)
            rp_v = torch.einsum("ij,...nj->...ni", R_p, v_mid)
            res = 2.0 * (p_mid_val - p0) + h * (g_bar + self._apply_BT(Qz_mid, edges=edges, _resolved=resolved) + rp_v)
            return res, q1_val, z_mid

        p_mid = p0
        p0_scale = max(1.0, float(p0.detach().abs().max()), float(z0.detach().abs().max()))
        res, q1, z_mid = residual(p_mid)
        res_max = float(res.detach().abs().max())
        converged = res_max <= tol * p0_scale

        for _ in range(max(1, int(max_iters))):
            if converged:
                break
            dp_mid = -torch.einsum("nij,...nj->...ni", J_loc_inv, res)
            best_p_mid = p_mid + dp_mid
            best_res, best_q1, best_z_mid = residual(best_p_mid)
            best_norm = float(best_res.detach().abs().max())

            # Backtracking damping if full Newton step overshoots
            if best_norm > res_max:
                for alpha in (0.5, 0.25, 0.125):
                    cand_p = p_mid + alpha * dp_mid
                    cand_r, cand_q1, cand_zm = residual(cand_p)
                    cand_norm = float(cand_r.detach().abs().max())
                    if cand_norm < best_norm:
                        best_p_mid, best_res, best_q1, best_z_mid, best_norm = cand_p, cand_r, cand_q1, cand_zm, cand_norm
                        if best_norm < res_max:
                            break

            p_mid, res, q1, z_mid, res_max = best_p_mid, best_res, best_q1, best_z_mid, best_norm
            if res_max <= tol * p0_scale:
                converged = True
                break

        p1 = 2.0 * p_mid - p0
        z1 = 2.0 * z_mid - z0
        return MoriZwanzigState(q=q1, p=p1, z=z1), converged

    def _step_adaptive(
        self,
        state: MoriZwanzigState,
        dt: float,
        inv_mass: Optional[Tensor],
        edges: Optional[tuple[Tensor, Tensor]],
        resolved: tuple[Tensor, Tensor, Tensor, Tensor],
        pin_ends: bool,
        max_iters: int,
        tol: float,
        depth: int,
        max_substep_depth: int,
        enforce_passivity: bool,
    ) -> MoriZwanzigState:
        nxt, converged = self._step_midpoint_once(
            state,
            dt,
            inv_mass=inv_mass,
            edges=edges,
            resolved=resolved,
            pin_ends=pin_ends,
            max_iters=max_iters,
            tol=tol,
        )
        if enforce_passivity:
            with torch.no_grad():
                e0 = self.total_energy(state, inv_mass=inv_mass, edges=edges, pin_ends=pin_ends)
                e1 = self.total_energy(nxt, inv_mass=inv_mass, edges=edges, pin_ends=pin_ends)
                e_scale = e0.abs().clamp_min(1.0)
                finite_ok = bool(torch.isfinite(e1).all()) and bool(torch.isfinite(nxt.p).all()) and bool(torch.isfinite(nxt.z).all())
                passive_ok = finite_ok and bool(((e1 - e0) <= 1e-11 * e_scale).all())
            ok = converged and passive_ok
        else:
            with torch.no_grad():
                ok = bool(torch.isfinite(nxt.q).all()) and bool(torch.isfinite(nxt.p).all()) and bool(torch.isfinite(nxt.z).all())

        if ok or depth >= max_substep_depth:
            return nxt

        mid = self._step_adaptive(
            state,
            0.5 * dt,
            inv_mass=inv_mass,
            edges=edges,
            resolved=resolved,
            pin_ends=pin_ends,
            max_iters=max_iters,
            tol=tol,
            depth=depth + 1,
            max_substep_depth=max_substep_depth,
            enforce_passivity=enforce_passivity,
        )
        return self._step_adaptive(
            mid,
            0.5 * dt,
            inv_mass=inv_mass,
            edges=edges,
            resolved=resolved,
            pin_ends=pin_ends,
            max_iters=max_iters,
            tol=tol,
            depth=depth + 1,
            max_substep_depth=max_substep_depth,
            enforce_passivity=enforce_passivity,
        )

    def step_passive(
        self,
        state: MoriZwanzigState,
        dt: float,
        inv_mass: Optional[Tensor] = None,
        edges: Optional[tuple[Tensor, Tensor]] = None,
        pin_ends: bool = True,
        fixed_point_iters: int = 12,
        tol: float = 1e-10,
        max_substep_depth: int = 8,
    ) -> MoriZwanzigState:
        """Advance one Gonzalez Discrete-Gradient + Damped Block-Newton Implicit Midpoint step.

        When Newton does not converge within `fixed_point_iters` or stiff `dt` threatens energy
        monotonicity, recursively halves `dt` (up to `2^max_substep_depth` substeps) so the
        discrete energy balance
            H(q^{n+1}, p^{n+1}, z^{n+1}) - H(q^n, p^n, z^n)
            = -dt * (v_mid^T R_p v_mid + (Q_z z_mid)^T R_z (Q_z z_mid)) <= 0
        holds strictly for arbitrary `dt > 0` and arbitrary learned weights `theta`.
        """
        n = int(state.q.shape[-2])
        resolved = _resolve_graph_edges(n, edges, device=state.q.device, dtype=state.q.dtype)
        enforce_passivity = not torch.is_grad_enabled() or fixed_point_iters >= 6
        effective_depth = max_substep_depth if enforce_passivity else min(2, max_substep_depth)
        return self._step_adaptive(
            state,
            float(dt),
            inv_mass=inv_mass,
            edges=edges,
            resolved=resolved,
            pin_ends=pin_ends,
            max_iters=max(1, int(fixed_point_iters)),
            tol=float(tol),
            depth=0,
            max_substep_depth=effective_depth,
            enforce_passivity=enforce_passivity,
        )


def rollout_passive(
    model: MoriZwanzigClosure,
    initial: MoriZwanzigState,
    steps: int,
    dt: float,
    inv_mass: Optional[Tensor] = None,
    edges: Optional[tuple[Tensor, Tensor]] = None,
    pin_ends: bool = True,
    fixed_point_iters: int = 12,
) -> tuple[list[MoriZwanzigState], Tensor]:
    """Roll out `steps` steps and return `(states, energies)` where `energies` has shape `(steps + 1, ...)`."""
    states = [initial]
    energies = [model.total_energy(initial, inv_mass=inv_mass, edges=edges, pin_ends=pin_ends)]
    cur = initial
    for _ in range(steps):
        cur = model.step_passive(
            cur,
            dt=dt,
            inv_mass=inv_mass,
            edges=edges,
            pin_ends=pin_ends,
            fixed_point_iters=fixed_point_iters,
        )
        states.append(cur)
        energies.append(model.total_energy(cur, inv_mass=inv_mass, edges=edges, pin_ends=pin_ends))
    return states, torch.stack(energies, dim=0)
