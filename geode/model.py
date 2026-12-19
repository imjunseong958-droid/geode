"""GEODE 2.0 (GEODE 4 Unified): Graded Hodge-Sheaf 6-DOF SA-AMG & GENERIC Flux Neural Operator.

Unifies Industrial Kerf's non-analytical 4D multiphysics (cloth, volumetric FEM, 1D Cosserat rods,
6-DOF rigid/fracture equilibrium, coupled PHS Dirac ports, iMPM, Grade-0 8^3 coarse fluid/thermal/
4D-acoustic bricks, Cross-Grade FSI & vibro-acoustics, and coarse-grained GENERIC SGS turbulence)
inside ONE ultra-compact (<= 64 KB FP16) structurally invariant .kmdl capsule:

    1. Track 1 — 6-DOF Rigid-Body Near-Nullspace SA-AMG:
       Coarse aggregates (l >= 1) carry dimensionless translation + scaled-rotation stalks
       B_i = [I_3, -(1/L_c)[p_i - p_c]_x] with independent translational/rotational SPD heads,
       eliminating (L/h)^2..(L/h)^4 locking on 3D beams, thin shells, and fracture towers.
    2. Track 2 — Parity-Graded O(3) / Cl_{3,0} Equivariance & True Cellular Sheaf Laplacian:
       Exact nullspace-preserving normalized Sheaf smoother S_l = P_act - D^{+1/2} delta^T K_tilde M delta D^{+1/2}
       with universal spectral contraction [0.10, 1.00] on ANY mixed-grade (1/3/6-DOF) Sheaf
       and exact parity separation under improper reflections det(R) = -1.
    3. Track 3 — Operator-Adapted Gamblet Smoothed Prolongation:
       Learned edge-adaptive symmetric smoothed prolongator P_tilde_l = S_{prol,l}(theta) R_l^T
       preserving exact global SPD (P_tilde_l P_{l+1} P_tilde_l^T >= 0) and O(|E|) sparsity
       across 10^6x material contrasts and active IPC contact boundaries.
    4. Track 4 — Operator-Fusion Conditioning:
       Edge isotropy ratio rho_{perp/par} in [0, 1] bridges isotropic DEC membranes, 1D axial
       cables, and scalar fluxes seamlessly inside P-LBFGS / PCG / IFT Adjoint solvers.
    5. Track 5 — Compute-Budget Slimming (`GeodeConfig.spd_core()`):
       Optional Head-2 momentum & GRU memory bypass for ultra-fast operator-only P-LBFGS/PCG.
    6. Track 6 — Grade-0 Scalar Fields, Cross-Grade FSI/Vibro-Acoustics & GENERIC SGS Flux Head:
       Exact Neumann zero-mean projection for closed fluid domains, Cross-Grade normal-flux
       restriction J_solid = e_0 n^T, and strictly momentum-conserving, discrete-time energy-
       passive (lambda_max(L_c) <= 2) conservative flux closure for 100x-1000x coarse fluids.

Model-Centric Evolution Policy:
    GEODE is the architectural source of truth. Never freeze or compromise this model's
    mathematics, stalk/edge representation, heads, or hyperparameters to stay compatible with
    legacy Industrial Kerf runtime code; when GEODE evolves alongside the physics engine,
    Industrial Kerf (`kerf-oracle`, `kerf-gpu`, `kerf-sim`) adapts forward to match the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from geode.math_utils import robust_scale, safe_unit
from geode.sheaf import (
    EDGE_BENDING,
    EDGE_CONTACT,
    EDGE_COUPLING,
    EDGE_ELASTIC,
    EDGE_FSI_COUPLE,
    EDGE_SCALAR_FLUX,
    FIBER_DEFORMABLE,
    FIBER_RIGID_ANG,
    FIBER_RIGID_LIN,
    FIBER_ROD_FRAME,
    FIBER_SCALAR_FIELD,
    AmgHierarchy,
    AmgLevel,
    SheafEdgeBatch,
    SheafGraph,
    prolongate_vec,
    restrict_vec,
    stalk_lane_mask,
)

# Exact parity-graded O(3)-invariant scalar feature dimensions for GEODE 2.0.
GEODE_NODE_SCALARS = 24
GEODE_EDGE_SCALARS = 14


@dataclass
class GeodeConfig:
    """Configuration for the scalable GEODE 2.0 family (Nano / SPD-Core / Core / Pro) + ablations."""

    hidden_node: int = 64  # Nano=32, SPD-Core=48, Core=64, Pro=96
    hidden_edge: int = 24  # Nano=16, SPD-Core=20, Core=24, Pro=32
    mem_dim: int = 8  # Nano=4, SPD-Core=0, Core=8, Pro=16 (pure O(3)-invariant scalar GRU memory)
    num_levels: int = 3  # Nano/SPD-Core/Core=3, Pro=4
    coarse_poly_order: int = 5  # Coarsest-level symmetric Horner SPD order (N <= 16)
    spd_floor: float = 0.05  # Strict minimum eigenvalue eps_min > 0 of P_theta
    edge_gain_max: float = 0.45  # Spectral stability bound keeping S_l in [0.10, 1.00]
    prol_gain_max: float = 0.35  # Spectral stability bound keeping S_{prol,l} in [0.30, 1.00]
    momentum_max_ratio: float = 0.75  # Guarantees <g, dq> <= -(1 - eta) <g, P_theta g> < 0

    # Paper & research ablation switches (all True for full GEODE 2.0 Core/Pro/Nano)
    use_multigrid: bool = True
    use_6dof_coarse: bool = True  # Track 1: 6-DOF rigid-body near-nullspace SA-AMG
    use_true_sheaf: bool = True  # Track 2: Exact nullspace-preserving Cellular Sheaf Laplacian
    use_smoothed_prolongation: bool = True  # Track 3: Gamblet learned smoothed prolongator
    use_phi_gating: bool = True
    use_anisotropic_edge: bool = True
    use_r_trunc_feedback: bool = True
    use_scalar_memory: bool = True
    use_momentum_head: bool = True
    use_rank_spd_basis: bool = True
    use_sgs_flux_head: bool = True  # Track 6: GENERIC conservative flux SGS closure head

    @classmethod
    def nano(cls) -> "GeodeConfig":
        return cls(hidden_node=32, hidden_edge=16, mem_dim=4, num_levels=3)

    @classmethod
    def spd_core(cls) -> "GeodeConfig":
        """Track 5 slim operator-only preset for ultra-fast Hybrid P-LBFGS / PCG / IFT Adjoint."""
        return cls(
            hidden_node=48,
            hidden_edge=20,
            mem_dim=0,
            num_levels=3,
            use_scalar_memory=False,
            use_momentum_head=False,
        )

    @classmethod
    def core(cls) -> "GeodeConfig":
        return cls(hidden_node=64, hidden_edge=24, mem_dim=8, num_levels=3)

    @classmethod
    def pro(cls) -> "GeodeConfig":
        return cls(hidden_node=96, hidden_edge=32, mem_dim=16, num_levels=4)


@dataclass
class GeodeStepState:
    """Per-iteration rolling optimization state carried across solver iterations."""

    prev_g_tilde: Optional[Tensor] = None  # (N, 3) whitened gradient at k-1
    prev_s1_tilde: Optional[Tensor] = None  # (N, 3) applied whitened step at k-1
    prev_s2_tilde: Optional[Tensor] = None  # (N, 3) applied whitened step at k-2
    prev_r_trunc_tilde: Optional[Tensor] = None  # (N, 3) whitened DAT/CCD rejected step at k-1
    prev_trunc_ratio: Optional[Tensor] = None  # (N,) fraction of step removed by DAT/CCD
    mem_levels: list[Optional[Tensor]] = field(default_factory=list)  # per-level scalar h_l


@dataclass
class _LevelOperatorCache:
    """Frozen linear operator coefficients at level l for exact global SPD application."""

    level: AmgLevel
    # Symmetric anisotropic smoothing filter S_l & Gamblet prolongation smoother S_{prol,l}
    edge_w_par: Tensor  # (E,)
    edge_w_perp: Tensor  # (E,)
    edge_w_prol: Tensor  # (E,)
    edge_k_norm: Tensor  # (E,) normalized edge stiffness k_tilde_e (true sheaf) or raw k_e (legacy)
    edge_norm_scale: Tensor  # (E,) dimensionless feature scale
    inv_sqrt_deg: Tensor  # (N_l,) legacy scalar d_i^{-1/2} (used only when use_true_sheaf=False)
    # Spectral-Split local SPD weights:
    c_diag0_pol: Tensor  # (N_l,) > 0 (polar / scalar / fine 3-DOF)
    c_diag0_rot: Tensor  # (N_l,) > 0 (rotational block on 6-DOF coarse levels)
    c_smooth0: Tensor  # (N_l,) >= 0
    c_rank: Tensor  # (N_l, 4) >= 0
    u_basis: Tensor  # (N_l, 4, d_l) unit vectors
    coarse_gain: Tensor  # learned positive scalar tensor gamma_{l+1} > 0
    # Head-2 momentum vector at level 0
    d_mom: Optional[Tensor] = None  # (N_l, 3)


def _fiber_parity_group(fiber_kind: Tensor) -> Tensor:
    """Map fiber_kind -> parity group: 0=scalar (Grade 0), 1=polar (Grade 1), 2=axial (Grade 2)."""
    out = torch.ones_like(fiber_kind)
    out = torch.where(fiber_kind == FIBER_SCALAR_FIELD, torch.zeros_like(out), out)
    is_ax = (fiber_kind == FIBER_RIGID_ANG) | (fiber_kind == FIBER_ROD_FRAME)
    out = torch.where(is_ax, torch.full_like(out, 2), out)
    return out


def _apply_j(J: Optional[Tensor], v: Tensor, idx: Tensor) -> Tensor:
    vi = v[idx]
    if J is None:
        return vi
    return torch.bmm(J, vi.unsqueeze(-1)).squeeze(-1)


def _apply_jt_scatter(
    J: Optional[Tensor], m_e: Tensor, idx: Tensor, num_nodes: int, dof_dim: int
) -> Tensor:
    contrib = m_e if J is None else torch.bmm(J.transpose(-1, -2), m_e.unsqueeze(-1)).squeeze(-1)
    out = torch.zeros((num_nodes, dof_dim), dtype=m_e.dtype, device=m_e.device)
    out.index_add_(0, idx, contrib)
    return out


def _compute_sheaf_edge_normalization(
    level: AmgLevel,
    use_true_sheaf: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute (edge_k_norm, edge_norm_scale, inv_sqrt_deg) for exact spectral bound lambda <= 2.

    When `use_true_sheaf=True`:
        K_{F,v} = sum_{e ni v} k_e J_{v<=e}^T J_{v<=e}
        B_v     = D_v^{+1/2} K_{F,v} D_v^{+1/2}
        rho_v   = lambda_max(B_v)
        k_tilde_e = k_e / max(rho_src, rho_dst, 1e-12)
    Guarantees BOTH:
      1. Exact universal spectral bound: 0 <= D^{+1/2} delta^T K_tilde delta D^{+1/2} <= 2 I
         on ANY mixed-grade (1/3/6-DOF) Sheaf graph with arbitrary 10^8x stiffness contrast.
      2. Exact physical nullspace preservation: u in ker(delta) => S(D^{1/2} u) = D^{1/2} u
         (exact rigid-body & constant-pressure mode preservation with eigenvalue 1.0!).
    """
    edges = level.edges
    N = level.num_nodes
    d = level.dof_dim
    if edges.num_edges == 0:
        empty = torch.empty(0, dtype=dtype, device=device)
        return empty, empty, torch.ones(N, dtype=dtype, device=device)

    w = edges.stiffness.clamp_min(1e-12)
    deg_s = torch.zeros(N, dtype=dtype, device=device)
    deg_s.index_add_(0, edges.src, w)
    deg_s.index_add_(0, edges.dst, w)
    inv_sqrt_deg = torch.where(deg_s > 1e-12, deg_s.clamp_min(1e-12).rsqrt(), torch.ones_like(deg_s))
    edge_norm_scale = w * inv_sqrt_deg[edges.src] * inv_sqrt_deg[edges.dst]

    if not use_true_sheaf or level.D_inv_sqrt is None:
        return w, edge_norm_scale, inv_sqrt_deg

    # Assemble exact physical Sheaf degree blocks K_{F,v} = sum k_e J_v^T J_v (N, d, d)
    K_deg = torch.zeros((N, d, d), dtype=dtype, device=device)
    if edges.J_src is not None:
        jtj_s = torch.bmm(edges.J_src.transpose(-1, -2), edges.J_src) * w[:, None, None]
        K_deg.index_add_(0, edges.src, jtj_s)
    else:
        eye_d = torch.eye(d, dtype=dtype, device=device)
        deg_src = torch.zeros(N, dtype=dtype, device=device)
        deg_src.index_add_(0, edges.src, w)
        K_deg = K_deg + deg_src[:, None, None] * eye_d

    if edges.J_dst is not None:
        jtj_d = torch.bmm(edges.J_dst.transpose(-1, -2), edges.J_dst) * w[:, None, None]
        K_deg.index_add_(0, edges.dst, jtj_d)
    else:
        eye_d = torch.eye(d, dtype=dtype, device=device)
        deg_dst = torch.zeros(N, dtype=dtype, device=device)
        deg_dst.index_add_(0, edges.dst, w)
        K_deg = K_deg + deg_dst[:, None, None] * eye_d

    D_inv = level.D_inv_sqrt
    B_v = torch.bmm(D_inv, torch.bmm(K_deg, D_inv))
    B_v = 0.5 * (B_v + B_v.transpose(-1, -2))
    rho = torch.linalg.eigvalsh(B_v)[..., -1].clamp_min(1e-12)  # exact spectral radius lambda_max(B_v)
    rho_edge = torch.maximum(rho[edges.src], rho[edges.dst]).clamp_min(1e-12)
    edge_k_norm = w / rho_edge
    return edge_k_norm, edge_norm_scale, inv_sqrt_deg


def _anisotropic_neighbor_summary(
    v: Tensor,
    level: AmgLevel,
    edge_k_norm: Tensor,
    inv_sqrt_deg: Tensor,
    use_anisotropic: bool,
    use_true_sheaf: bool,
) -> tuple[Tensor, Tensor]:
    """Compute 1-hop normalized axial (parallel) and transverse neighbor vector summaries."""
    edges = level.edges
    N = v.shape[0]
    d = level.dof_dim
    if edges.num_edges == 0:
        z = torch.zeros_like(v)
        return z, z

    if use_true_sheaf and level.D_inv_sqrt is not None:
        u_phys = torch.bmm(level.D_inv_sqrt, v.unsqueeze(-1)).squeeze(-1)
        vi = _apply_j(edges.J_src, u_phys, edges.src)
        vj = _apply_j(edges.J_dst, u_phys, edges.dst)
        diff = vj - vi
        w = edge_k_norm.unsqueeze(-1)
    else:
        v_sc = v * inv_sqrt_deg.unsqueeze(-1)
        vi = _apply_j(edges.J_src, v_sc, edges.src)
        vj = _apply_j(edges.J_dst, v_sc, edges.dst)
        diff = vj - vi
        w = edges.stiffness.clamp_min(1e-12).unsqueeze(-1)

    d_e = diff.shape[-1]
    e_hat = edges.edge_dir
    dir_norm = (e_hat * e_hat).sum(dim=-1)
    is_spatial = (
        (edges.edge_kind != EDGE_SCALAR_FLUX)
        & (edges.edge_kind != EDGE_FSI_COUPLE)
        & (dir_norm > 0.25)
    )

    if use_anisotropic and is_spatial.any():
        diff_par = torch.zeros_like(diff)
        diff_perp = torch.zeros_like(diff)
        # Spatial edges: split polar top-3 along edge_dir; keep axial bottom-3 (if d_e==6) transverse
        d_pol = diff[:, :3]
        proj_pol = (d_pol * e_hat).sum(dim=-1, keepdim=True) * e_hat
        sp_mask = is_spatial.unsqueeze(-1).to(v.dtype)
        diff_par[:, :3] = w * (sp_mask * proj_pol + (1.0 - sp_mask) * d_pol)
        diff_perp[:, :3] = w * (sp_mask * (d_pol - proj_pol))
        if d_e > 3:
            diff_par[:, 3:] = w * ((1.0 - sp_mask) * diff[:, 3:])
            diff_perp[:, 3:] = w * (sp_mask * diff[:, 3:])
    else:
        diff_par = w * diff
        diff_perp = torch.zeros_like(diff)

    raw_par = _apply_jt_scatter(edges.J_src, diff_par, edges.src, N, d) - _apply_jt_scatter(
        edges.J_dst, diff_par, edges.dst, N, d
    )
    raw_perp = _apply_jt_scatter(edges.J_src, diff_perp, edges.src, N, d) - _apply_jt_scatter(
        edges.J_dst, diff_perp, edges.dst, N, d
    )
    if use_true_sheaf and level.D_inv_sqrt is not None:
        out_par = torch.bmm(level.D_inv_sqrt, raw_par.unsqueeze(-1)).squeeze(-1)
        out_perp = torch.bmm(level.D_inv_sqrt, raw_perp.unsqueeze(-1)).squeeze(-1)
    else:
        out_par = raw_par * inv_sqrt_deg.unsqueeze(-1)
        out_perp = raw_perp * inv_sqrt_deg.unsqueeze(-1)
    return out_par, out_perp


def _apply_symmetric_sheaf_filter(
    v: Tensor,
    level: AmgLevel,
    w_par: Tensor,
    w_perp: Tensor,
    edge_k_norm: Tensor,
    inv_sqrt_deg: Tensor,
    use_anisotropic: bool,
    use_true_sheaf: bool,
) -> Tensor:
    """Apply exact symmetric normalized Cellular Sheaf smoother S_l = P_act - L_F.

    Because 0 <= w_par, w_perp <= w_max < 0.5 and 0 <= L_hat <= 2 P_act, S_l is strictly
    symmetric positive definite on the active subspace with eigenvalues in [1 - 2*w_max, 1.0]
    on ANY mixed-grade (1/3/6-DOF) Sheaf graph and preserves exact rigid-body / constant nullspaces!
    """
    edges = level.edges
    assert level.free_mask is not None
    mask = level.free_mask.unsqueeze(-1).to(v.dtype)
    v_free = v * mask
    if level.P_active is not None:
        v_free = torch.bmm(level.P_active, v_free.unsqueeze(-1)).squeeze(-1)
    if edges.num_edges == 0:
        return v_free

    N = v.shape[0]
    d = level.dof_dim

    if use_true_sheaf and level.D_inv_sqrt is not None:
        u_phys = torch.bmm(level.D_inv_sqrt, v_free.unsqueeze(-1)).squeeze(-1)
        b_v = _apply_j(edges.J_src, u_phys, edges.src) - _apply_j(edges.J_dst, u_phys, edges.dst)
        k_scale = edge_k_norm.unsqueeze(-1)
    else:
        inv_d = inv_sqrt_deg.unsqueeze(-1)
        v_sc = v_free * inv_d
        b_v = _apply_j(edges.J_src, v_sc, edges.src) - _apply_j(edges.J_dst, v_sc, edges.dst)
        k_scale = edges.stiffness.clamp_min(1e-12).unsqueeze(-1)

    d_e = b_v.shape[-1]
    e_hat = edges.edge_dir
    dir_norm = (e_hat * e_hat).sum(dim=-1)
    is_spatial = (
        (edges.edge_kind != EDGE_SCALAR_FLUX)
        & (edges.edge_kind != EDGE_FSI_COUPLE)
        & (dir_norm > 0.25)
    )

    if use_anisotropic and is_spatial.any():
        sp_m = is_spatial.unsqueeze(-1).to(v.dtype)
        wp = w_par.unsqueeze(-1)
        wt = w_perp.unsqueeze(-1)
        b_pol = b_v[:, :3]
        b_par = (b_pol * e_hat).sum(dim=-1, keepdim=True) * e_hat
        b_perp = b_pol - b_par
        mb_pol_aniso = wp * b_par + wt * b_perp
        mb_pol = sp_m * mb_pol_aniso + (1.0 - sp_m) * (wp * b_pol)
        if d_e > 3:
            # Rotational block of 6D coarse edge uses symmetric isotropic weight
            mb_rot = (sp_m * wt + (1.0 - sp_m) * wp) * b_v[:, 3:]
            mb = torch.cat([mb_pol, mb_rot], dim=-1)
        else:
            mb = mb_pol
    else:
        mb = w_par.unsqueeze(-1) * b_v

    w_mb = k_scale * mb
    lap_raw = _apply_jt_scatter(edges.J_src, w_mb, edges.src, N, d) - _apply_jt_scatter(
        edges.J_dst, w_mb, edges.dst, N, d
    )
    if use_true_sheaf and level.D_inv_sqrt is not None:
        lap = torch.bmm(level.D_inv_sqrt, lap_raw.unsqueeze(-1)).squeeze(-1)
    else:
        lap = lap_raw * inv_sqrt_deg.unsqueeze(-1)

    out = (v_free - lap) * mask
    if level.P_active is not None:
        out = torch.bmm(level.P_active, out.unsqueeze(-1)).squeeze(-1)
    return out


def _apply_local_spd(
    v: Tensor,
    c0_pol: Tensor,
    c0_rot: Tensor,
    c_rank: Tensor,
    u_basis: Tensor,
    free_mask: Tensor,
    P_active: Optional[Tensor],
    use_rank_spd: bool,
    rank_scale: float = 1.0,
) -> Tensor:
    """Apply node-local parity-graded rank-4 SPD metric on 3-DOF or 6-DOF stalks."""
    d = v.shape[-1]
    if d == 6:
        out = torch.cat(
            [c0_pol.unsqueeze(-1) * v[:, :3], c0_rot.unsqueeze(-1) * v[:, 3:]], dim=-1
        )
    else:
        out = c0_pol.unsqueeze(-1) * v
    if use_rank_spd and rank_scale > 0.0:
        dots = (u_basis * v.unsqueeze(-2)).sum(dim=-1)
        weighted = (rank_scale * c_rank * dots).unsqueeze(-1) * u_basis
        out = out + weighted.sum(dim=-2)
    out = out * free_mask.unsqueeze(-1).to(v.dtype)
    if P_active is not None:
        out = torch.bmm(P_active, out.unsqueeze(-1)).squeeze(-1)
    return out


class GeodeLinearOperator:
    """Frozen, exact global Symmetric Positive-Definite (SPD) Graded SA-AMG operator.

    At every level l:
        P_l(v) = eps * P_act v + (1 - eps) M_l v
               + Phi_l [ P_{diag,l}(Phi_l v)
                       + S_l ( P_{smooth,l}(S_l Phi_l v)
                             + gamma_{l+1} S_{prol,l} R_l^T P_{l+1}(R_l S_{prol,l} S_l Phi_l v) ) ]
    Strictly symmetric (<u, P v> == <v, P u>) and strictly positive definite (<v, P v> > 0 on
    active free subspace) for EVERY finite weight tensor theta!
    """

    def __init__(
        self,
        solver: "GeodeSolver",
        graph: SheafGraph,
        D_inv_sqrt: Tensor,
        R6_inv_sqrt: Optional[Tensor],
        caches: list[_LevelOperatorCache],
    ) -> None:
        self.solver = solver
        self.graph = graph
        self.D_inv_sqrt = D_inv_sqrt
        self.R6_inv_sqrt = R6_inv_sqrt
        self.caches = caches

    def apply_whitened(self, v_tilde: Tensor) -> Tensor:
        return self._apply_level(0, v_tilde)

    @staticmethod
    def _bmv(A: Tensor, x: Tensor) -> Tensor:
        return torch.bmm(A, x.unsqueeze(-1)).squeeze(-1)

    def _apply_level(self, lvl_idx: int, v: Tensor) -> Tensor:
        cache = self.caches[lvl_idx]
        cfg = self.solver.cfg
        lvl = cache.level
        free_mask = lvl.free_mask
        assert free_mask is not None
        mask = free_mask.unsqueeze(-1).to(v.dtype)
        v_free = v * mask
        if lvl.P_active is not None:
            v_free = self._bmv(lvl.P_active, v_free)

        use_phi = cfg.use_phi_gating and (lvl.M_tilde is not None) and (lvl.Phi_blocks is not None)
        if use_phi:
            assert lvl.M_tilde is not None and lvl.Phi_blocks is not None
            M_l = lvl.M_tilde
            Phi_l = lvl.Phi_blocks
            v_phi = self._bmv(Phi_l, v_free)
            base_out = cfg.spd_floor * v_free + (1.0 - cfg.spd_floor) * self._bmv(M_l, v_free)
            diag_phi = _apply_local_spd(
                v_phi,
                cache.c_diag0_pol,
                cache.c_diag0_rot,
                cache.c_rank,
                cache.u_basis,
                free_mask,
                lvl.P_active,
                cfg.use_rank_spd_basis,
                rank_scale=1.0,
            )
            diag_out = base_out + self._bmv(Phi_l, diag_phi)
        else:
            Phi_l = None
            v_phi = v_free
            diag_out = cfg.spd_floor * v_free + _apply_local_spd(
                v_free,
                cache.c_diag0_pol,
                cache.c_diag0_rot,
                cache.c_rank,
                cache.u_basis,
                free_mask,
                lvl.P_active,
                cfg.use_rank_spd_basis,
                rank_scale=1.0,
            )

        is_coarsest = lvl_idx == len(self.caches) - 1
        poly_logits = self.solver.coarse_poly_logits
        if (
            is_coarsest
            and cfg.use_multigrid
            and poly_logits is not None
            and poly_logits.numel() > 0
            and lvl.edges.num_edges > 0
        ):
            alphas = F.softplus(poly_logits)
            M = alphas.numel()
            us: list[Tensor] = []
            u_cur = v_phi
            for _ in range(M):
                u_cur = _apply_symmetric_sheaf_filter(
                    u_cur,
                    lvl,
                    cache.edge_w_par,
                    cache.edge_w_perp,
                    cache.edge_k_norm,
                    cache.inv_sqrt_deg,
                    cfg.use_anisotropic_edge,
                    cfg.use_true_sheaf,
                )
                us.append(u_cur)
            w_acc = torch.zeros_like(v_phi)
            for m in range(M - 1, -1, -1):
                y_m = alphas[m] * _apply_local_spd(
                    us[m],
                    cache.c_smooth0,
                    cache.c_smooth0,
                    cache.c_rank,
                    cache.u_basis,
                    free_mask,
                    lvl.P_active,
                    cfg.use_rank_spd_basis,
                    rank_scale=0.5,
                )
                w_acc = _apply_symmetric_sheaf_filter(
                    w_acc + y_m,
                    lvl,
                    cache.edge_w_par,
                    cache.edge_w_perp,
                    cache.edge_k_norm,
                    cache.inv_sqrt_deg,
                    cfg.use_anisotropic_edge,
                    cfg.use_true_sheaf,
                )
            smooth_raw = w_acc
        else:
            sv = _apply_symmetric_sheaf_filter(
                v_phi,
                lvl,
                cache.edge_w_par,
                cache.edge_w_perp,
                cache.edge_k_norm,
                cache.inv_sqrt_deg,
                cfg.use_anisotropic_edge,
                cfg.use_true_sheaf,
            )
            mid_and_coarse = _apply_local_spd(
                sv,
                cache.c_smooth0,
                cache.c_smooth0,
                cache.c_rank,
                cache.u_basis,
                free_mask,
                lvl.P_active,
                cfg.use_rank_spd_basis,
                rank_scale=0.5,
            )
            if cfg.use_multigrid and lvl_idx + 1 < len(self.caches):
                next_lvl = self.caches[lvl_idx + 1].level
                # Track 3: Gamblet learned smoothed prolongation P_tilde = S_prol R^T, R_tilde = R S_prol
                if cfg.use_smoothed_prolongation and lvl.edges.num_edges > 0:
                    sv_prol = _apply_symmetric_sheaf_filter(
                        sv,
                        lvl,
                        cache.edge_w_prol,
                        cache.edge_w_prol,
                        cache.edge_k_norm,
                        cache.inv_sqrt_deg,
                        False,
                        cfg.use_true_sheaf,
                    )
                    v_coarse = restrict_vec(sv_prol, next_lvl)
                    u_coarse = self._apply_level(lvl_idx + 1, v_coarse)
                    u_tent = prolongate_vec(u_coarse, next_lvl)
                    u_prol = _apply_symmetric_sheaf_filter(
                        u_tent,
                        lvl,
                        cache.edge_w_prol,
                        cache.edge_w_prol,
                        cache.edge_k_norm,
                        cache.inv_sqrt_deg,
                        False,
                        cfg.use_true_sheaf,
                    )
                else:
                    v_coarse = restrict_vec(sv, next_lvl)
                    u_coarse = self._apply_level(lvl_idx + 1, v_coarse)
                    u_prol = prolongate_vec(u_coarse, next_lvl)
                mid_and_coarse = mid_and_coarse + (cache.coarse_gain * u_prol) * mask
            smooth_raw = _apply_symmetric_sheaf_filter(
                mid_and_coarse,
                lvl,
                cache.edge_w_par,
                cache.edge_w_perp,
                cache.edge_k_norm,
                cache.inv_sqrt_deg,
                cfg.use_anisotropic_edge,
                cfg.use_true_sheaf,
            )

        smooth_out = self._bmv(Phi_l, smooth_raw) if (use_phi and Phi_l is not None) else smooth_raw
        out = (diag_out + smooth_out) * mask
        if lvl.P_active is not None:
            out = self._bmv(lvl.P_active, out)
        return out

    def _project_zero_mean(self, x: Tensor) -> Tensor:
        """Exact orthogonal projector onto zero-mean subspace for closed Grade-0 fluid domains."""
        zm = self.graph.nullspace_zero_mean
        if zm is None or not zm.any():
            return x
        active_zm = zm & self.graph.free_mask
        if not active_zm.any():
            return x
        out = x.clone()
        mean_val = out[active_zm, 0].mean()
        out[active_zm, 0] = out[active_zm, 0] - mean_val
        return out

    def apply_physical(self, r_phys: Tensor) -> Tensor:
        """Apply exact physical SPD preconditioner z = Pi_0 D^{-1/2} P_theta(D^{-1/2} Pi_0 r)."""
        r_proj = self._project_zero_mean(r_phys)
        r_tilde = self.graph.whiten_grad(r_proj, self.D_inv_sqrt, self.R6_inv_sqrt)
        z_tilde = self.apply_whitened(r_tilde)
        z_phys = self.graph.unwhiten_disp(z_tilde, self.D_inv_sqrt, self.R6_inv_sqrt)
        return self._project_zero_mean(z_phys)


class GeodeSolver(nn.Module):
    """GEODE 2.0 unified 4D multiphysics Graded Hodge-Sheaf SPD operator & GENERIC SGS closure."""

    def __init__(self, cfg: Optional[GeodeConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or GeodeConfig.core()
        hn = self.cfg.hidden_node
        he = self.cfg.hidden_edge
        dm = self.cfg.mem_dim if self.cfg.use_scalar_memory else 0

        # Symmetric, parity-graded O(3)-invariant EdgeMLP: outputs (w_par, w_perp, w_prol)
        self.edge_mlp = nn.Sequential(
            nn.Linear(GEODE_EDGE_SCALARS, he),
            nn.SiLU(),
            nn.Linear(he, he),
            nn.SiLU(),
            nn.Linear(he, 3),  # (w_par, w_perp, w_prol)
        )

        # Shared multiscale parity-graded O(3)-invariant NodeMLP (RG weight sharing across levels)
        node_in = GEODE_NODE_SCALARS + dm
        self.node_enc = nn.Sequential(
            nn.Linear(node_in, hn),
            nn.SiLU(),
            nn.Linear(hn, hn),
            nn.SiLU(),
        )
        # Head 1: Spectral-Split SPD parameters (c_diag0_pol, c_smooth0, 4 rank-1 weights, c_diag0_rot)
        self.spd_head = nn.Linear(hn, 7)

        # Head 2 (Optional — bypassed in GEODE-SPD): momentum & tangential contact slide scalars
        if self.cfg.use_momentum_head:
            self.mom_head: Optional[nn.Linear] = nn.Linear(hn, 3)
        else:
            self.mom_head = None

        # Head 3 (Track 6 — GENERIC Conservative Flux SGS closure for 100x-1000x coarse 3D fluids)
        # Takes 4 O(3)-invariant edge shear/strain scalars -> strictly positive flux diffusivity c_e >= 0
        if self.cfg.use_sgs_flux_head:
            self.sgs_flux_head: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(4, max(he // 2, 8)),
                nn.SiLU(),
                nn.Linear(max(he // 2, 8), 1),
            )
        else:
            self.sgs_flux_head = None

        n_coarse_gains = max(self.cfg.num_levels - 1, 1) if self.cfg.use_multigrid else 0
        if n_coarse_gains > 0:
            self.coarse_gain_logits: Optional[nn.Parameter] = nn.Parameter(
                torch.full((n_coarse_gains,), 0.30)
            )
        else:
            self.coarse_gain_logits = None

        n_poly = self.cfg.coarse_poly_order if self.cfg.use_multigrid else 0
        if n_poly > 0:
            self.coarse_poly_logits: Optional[nn.Parameter] = nn.Parameter(
                torch.full((n_poly,), 0.40)
            )
        else:
            self.coarse_poly_logits = None

        if dm > 0:
            self.mem_gate: Optional[nn.Linear] = nn.Linear(hn + dm, dm)
            self.mem_cand: Optional[nn.Linear] = nn.Linear(hn + dm, dm)
        else:
            self.mem_gate = None
            self.mem_cand = None

        self._init_near_spectral_jacobi()

    def _init_near_spectral_jacobi(self) -> None:
        """Initialize as a well-calibrated Phi-gated 6-DOF Gamblet SA-AMG V-cycle."""
        with torch.no_grad():
            nn.init.zeros_(self.edge_mlp[-1].weight)
            # w_par ~= 0.30, w_perp ~= 0.30, w_prol ~= 0.14 (gentle initial Gamblet smoothing)
            self.edge_mlp[-1].bias.copy_(torch.tensor([0.70, 0.70, -0.40]))
            nn.init.normal_(self.spd_head.weight, std=0.02)
            self.spd_head.bias.copy_(torch.tensor([-0.45, -0.35, -3.0, -3.0, -3.5, -3.0, -0.45]))
            if self.mom_head is not None:
                nn.init.zeros_(self.mom_head.weight)
                nn.init.zeros_(self.mom_head.bias)
            if self.sgs_flux_head is not None:
                nn.init.normal_(self.sgs_flux_head[-1].weight, std=0.02)
                nn.init.constant_(self.sgs_flux_head[-1].bias, -2.5)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def footprint_bytes_fp16(self) -> int:
        return self.num_parameters() * 2

    def _extract_level_edge_weights(
        self,
        level: AmgLevel,
        g_tilde: Tensor,
        s_rob: Tensor,
        lvl_frac: float,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute symmetric, parity-graded O(3)-invariant edge weights (w_par, w_perp, w_prol)."""
        edges = level.edges
        dtype = g_tilde.dtype
        device = g_tilde.device
        edge_k_norm, edge_norm_scale, inv_sqrt_deg = _compute_sheaf_edge_normalization(
            level, self.cfg.use_true_sheaf, dtype, device
        )
        if edges.num_edges == 0:
            z = torch.empty(0, dtype=dtype, device=device)
            return z, z, z, edge_k_norm, edge_norm_scale, inv_sqrt_deg

        gi = g_tilde[edges.src]
        gj = g_tilde[edges.dst]
        eps_u = 1e-10 * s_rob
        gi_hat, gi_n = safe_unit(gi, eps=eps_u)
        gj_hat, gj_n = safe_unit(gj, eps=eps_u)

        li = torch.log((gi_n.squeeze(-1) + 1e-12 * s_rob) / s_rob).clamp(-10.0, 10.0)
        lj = torch.log((gj_n.squeeze(-1) + 1e-12 * s_rob) / s_rob).clamp(-10.0, 10.0)

        # Strictly parity-safe cosine similarity under improper reflections det(R) = -1:
        #   - On 6-DOF levels: gi_pol.gj_pol + gi_ax.gj_ax is strictly O(3)-invariant!
        #   - On 3-DOF levels: only dot same-parity endpoints; cross-grade scalar-polar gets 0.
        assert level.fiber_kind is not None
        p_src = _fiber_parity_group(level.fiber_kind[edges.src])
        p_dst = _fiber_parity_group(level.fiber_kind[edges.dst])
        same_p = p_src == p_dst
        either_sc = (p_src == 0) | (p_dst == 0)
        raw_cos = (gi_hat * gj_hat).sum(dim=-1).clamp(-1.0, 1.0)
        if level.dof_dim == 6:
            cos_g = torch.where(either_sc & (~same_p), torch.zeros_like(raw_cos), raw_cos)
        else:
            cos_g = torch.where(
                same_p,
                raw_cos,
                torch.where(either_sc, torch.zeros_like(raw_cos), raw_cos.abs()),
            )

        # Strictly O(3)-invariant & endpoint-symmetric axis alignment
        ek = edges.edge_kind
        is_sc_flux = ek == EDGE_SCALAR_FLUX
        is_fsi = ek == EDGE_FSI_COUPLE
        diff_pol = gj[:, :3] - gi[:, :3]
        diff_pol_hat, _ = safe_unit(diff_pol, eps=eps_u)
        align_spatial = (diff_pol_hat * edges.edge_dir).sum(dim=-1).abs().clamp(0.0, 1.0)
        if is_fsi.any():
            # On Cross-Grade FSI edges, use |g_solid_hat . n_e| (symmetric under src<->dst!)
            src_is_sc = p_src == 0
            g_pol_end = torch.where(src_is_sc.unsqueeze(-1), gj[:, :3], gi[:, :3])
            g_pol_hat, _ = safe_unit(g_pol_end, eps=eps_u)
            align_fsi = (g_pol_hat * edges.edge_dir).sum(dim=-1).abs().clamp(0.0, 1.0)
            align_axis = torch.where(is_fsi, align_fsi, align_spatial)
        else:
            align_axis = align_spatial
        align_axis = torch.where(is_sc_flux, torch.zeros_like(align_axis), align_axis)

        iso_feat = (
            edges.iso_ratio.clamp(0.0, 1.0)
            if edges.iso_ratio is not None
            else torch.full_like(cos_g, 0.5)
        )

        edge_feats = torch.stack(
            [
                edge_norm_scale.clamp(0.0, 2.0),
                edges.strain.clamp(-5.0, 5.0),
                cos_g,
                align_axis,
                0.5 * (li + lj),
                (li - lj).abs(),
                torch.full_like(cos_g, lvl_frac),
                iso_feat,
                (ek == EDGE_ELASTIC).to(dtype),
                (ek == EDGE_BENDING).to(dtype),
                (ek == EDGE_CONTACT).to(dtype),
                (ek == EDGE_COUPLING).to(dtype),
                is_sc_flux.to(dtype),
                is_fsi.to(dtype),
            ],
            dim=-1,
        )

        raw = self.edge_mlp(edge_feats)
        gain = self.cfg.edge_gain_max
        w_par = gain * torch.sigmoid(raw[:, 0])
        w_perp = gain * torch.sigmoid(raw[:, 1])
        w_prol = (
            self.cfg.prol_gain_max * torch.sigmoid(raw[:, 2])
            if self.cfg.use_smoothed_prolongation
            else torch.zeros_like(w_par)
        )
        return w_par, w_perp, w_prol, edge_k_norm, edge_norm_scale, inv_sqrt_deg

    def _build_level_cache(
        self,
        lvl_idx: int,
        num_levels: int,
        level: AmgLevel,
        g_tilde: Tensor,
        s1_tilde: Tensor,
        s2_tilde: Tensor,
        y_tilde: Tensor,
        r_trunc_tilde: Tensor,
        trunc_ratio: Tensor,
        mem_prev: Optional[Tensor],
        s_rob: Tensor,
        iteration: int,
    ) -> tuple[_LevelOperatorCache, Optional[Tensor]]:
        """Compute parity-graded O(3)-invariant node features, SPD basis, and updated memory."""
        N = level.num_nodes
        d = level.dof_dim
        dtype = g_tilde.dtype
        device = g_tilde.device
        lvl_frac = float(lvl_idx) / float(max(num_levels - 1, 1))
        eps_s = 1e-12 * s_rob

        w_par, w_perp, w_prol, edge_k_norm, edge_norm_scale, inv_sqrt_deg = (
            self._extract_level_edge_weights(level, g_tilde, s_rob, lvl_frac)
        )
        g_nbr_par, g_nbr_perp = _anisotropic_neighbor_summary(
            g_tilde,
            level,
            edge_k_norm,
            inv_sqrt_deg,
            self.cfg.use_anisotropic_edge,
            self.cfg.use_true_sheaf,
        )

        has_trunc = (trunc_ratio > 1e-4).to(dtype)
        rt_in = (
            r_trunc_tilde * has_trunc.unsqueeze(-1)
            if self.cfg.use_r_trunc_feedback
            else torch.zeros_like(r_trunc_tilde)
        )
        tr_feat = (
            trunc_ratio.clamp(0.0, 1.0) * has_trunc
            if self.cfg.use_r_trunc_feedback
            else torch.zeros_like(trunc_ratio)
        )

        eps_u = 1e-10 * s_rob
        g_hat, g_n = safe_unit(g_tilde, eps=eps_u)
        s1_hat, s1_n = safe_unit(s1_tilde, eps=eps_u)
        s2_hat, s2_n = safe_unit(s2_tilde, eps=eps_u)
        y_hat, y_n = safe_unit(y_tilde, eps=eps_u)
        rt_hat, rt_n = safe_unit(rt_in, eps=eps_u)
        gp_hat, gp_n = safe_unit(g_nbr_par, eps=eps_u)
        gt_hat, gt_n = safe_unit(g_nbr_perp, eps=eps_u)

        g_denom = g_n.squeeze(-1) + 1e-4 * s_rob
        s1_denom = s1_n.squeeze(-1) + 1e-4 * s_rob

        log_g = torch.log((g_n.squeeze(-1) + eps_s) / s_rob).clamp(-10.0, 10.0)
        ratio_s1 = torch.log1p((s1_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_s2 = torch.log1p((s2_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_y = torch.log1p((y_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_rt = torch.log1p((rt_n.squeeze(-1) / s1_denom).clamp(0.0, 1e4)) * has_trunc
        ratio_gp = torch.log1p((gp_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_gt = torch.log1p((gt_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))

        # On 6-DOF levels, dot product splits into polar.polar + axial.axial (strictly O(3)-invariant!)
        cos_g_s1 = (g_hat * s1_hat).sum(dim=-1).clamp(-1.0, 1.0)
        cos_s1_y = (s1_hat * y_hat).sum(dim=-1).clamp(-1.0, 1.0)
        cos_g_y = (g_hat * y_hat).sum(dim=-1).clamp(-1.0, 1.0)
        cos_g_rt = (g_hat * rt_hat).sum(dim=-1).clamp(-1.0, 1.0) * has_trunc
        cos_s1_rt = (s1_hat * rt_hat).sum(dim=-1).clamp(-1.0, 1.0) * has_trunc
        cos_g_gp = (g_hat * gp_hat).sum(dim=-1).clamp(-1.0, 1.0)
        cos_g_gt = (g_hat * gt_hat).sum(dim=-1).clamp(-1.0, 1.0)

        sy = (s1_tilde * y_tilde).sum(dim=-1)
        ss = (s1_tilde * s1_tilde).sum(dim=-1) + (1e-5 * s_rob) ** 2
        rayleigh = torch.asinh((sy / ss).clamp(-1e4, 1e4))

        assert level.D_phys is not None and level.stiff_ratio is not None and level.fiber_kind is not None
        d_trace = torch.diagonal(level.D_phys, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-12)
        d_frob = torch.sqrt((level.D_phys * level.D_phys).sum(dim=(-1, -2)).clamp_min(1e-24))
        aniso = ((d_frob / d_trace) * (float(d) ** 0.5) - 1.0).clamp(0.0, 2.5)

        iter_decay = torch.full((N,), 1.0 / (1.0 + 0.5 * float(iteration)), dtype=dtype, device=device)
        lvl_feat = torch.full((N,), lvl_frac, dtype=dtype, device=device)
        fk = level.fiber_kind
        is_rigid_lin = (fk == FIBER_RIGID_LIN).to(dtype)
        is_rigid_ang = (fk == FIBER_RIGID_ANG).to(dtype)
        is_rod_frame = (fk == FIBER_ROD_FRAME).to(dtype)
        is_scalar_field = (fk == FIBER_SCALAR_FIELD).to(dtype)

        if d == 6:
            pol_n = torch.linalg.norm(g_tilde[:, :3], dim=-1)
            ax_n = torch.linalg.norm(g_tilde[:, 3:], dim=-1)
            rot_ratio = (ax_n / (pol_n + ax_n + eps_s)).clamp(0.0, 1.0)
        else:
            rot_ratio = torch.zeros(N, dtype=dtype, device=device)

        scalars = torch.stack(
            [
                log_g,
                ratio_s1,
                ratio_s2,
                ratio_y,
                ratio_rt,
                ratio_gp,
                ratio_gt,
                cos_g_s1,
                cos_s1_y,
                cos_g_y,
                cos_g_rt,
                cos_s1_rt,
                cos_g_gp,
                cos_g_gt,
                rayleigh,
                level.stiff_ratio.clamp(0.0, 1.0),
                aniso,
                tr_feat,
                iter_decay,
                lvl_feat,
                is_rigid_lin + 0.5 * is_rod_frame,
                is_rigid_ang,
                is_scalar_field,
                rot_ratio,
            ],
            dim=-1,
        )

        if self.cfg.use_scalar_memory and self.mem_gate is not None and self.mem_cand is not None:
            if mem_prev is None or mem_prev.shape[0] != N:
                h_prev = torch.zeros((N, self.cfg.mem_dim), dtype=dtype, device=device)
            else:
                h_prev = mem_prev
            enc = self.node_enc(torch.cat([scalars, h_prev], dim=-1))
            mh = torch.cat([enc, h_prev], dim=-1)
            z_gate = torch.sigmoid(self.mem_gate(mh))
            h_cand = torch.tanh(self.mem_cand(mh))
            h_new: Optional[Tensor] = (1.0 - z_gate) * h_prev + z_gate * h_cand
        else:
            enc = self.node_enc(scalars)
            h_new = None

        spd_raw = self.spd_head(enc)
        c_diag0_pol = F.softplus(spd_raw[:, 0]) + 1e-4
        c_smooth0 = F.softplus(spd_raw[:, 1])
        c_rank = F.softplus(spd_raw[:, 2:6])
        c_diag0_rot = F.softplus(spd_raw[:, 6]) + 1e-4
        c_rank = torch.stack(
            [c_rank[:, 0], c_rank[:, 1], c_rank[:, 2] * has_trunc, c_rank[:, 3]], dim=-1
        )

        u_basis = torch.stack([s1_hat, y_hat, rt_hat, gp_hat], dim=-2)  # (N, 4, d)

        d_mom = None
        if lvl_idx == 0 and self.cfg.use_momentum_head and self.mom_head is not None:
            mom_raw = self.mom_head(enc)
            b1 = 0.95 * torch.tanh(mom_raw[:, 0]).unsqueeze(-1)
            b2 = 0.50 * torch.tanh(mom_raw[:, 1]).unsqueeze(-1)
            b3 = 0.80 * torch.tanh(mom_raw[:, 2]).unsqueeze(-1)
            g_raw_norm = torch.linalg.norm(g_tilde, dim=-1, keepdim=True)
            active_scale = g_raw_norm / (g_raw_norm + 1e-8 * s_rob)
            rt_perp = rt_in - (rt_in * g_hat).sum(dim=-1, keepdim=True) * g_hat
            d_mom = active_scale * (b1 * s1_tilde + b2 * s2_tilde + b3 * rt_perp)

        if self.coarse_gain_logits is not None and lvl_idx < self.coarse_gain_logits.numel():
            c_gain_t = F.softplus(self.coarse_gain_logits[lvl_idx])
        else:
            c_gain_t = torch.zeros((), dtype=dtype, device=device)

        cache = _LevelOperatorCache(
            level=level,
            edge_w_par=w_par,
            edge_w_perp=w_perp,
            edge_w_prol=w_prol,
            edge_k_norm=edge_k_norm,
            edge_norm_scale=edge_norm_scale,
            inv_sqrt_deg=inv_sqrt_deg,
            c_diag0_pol=c_diag0_pol,
            c_diag0_rot=c_diag0_rot,
            c_smooth0=c_smooth0,
            c_rank=c_rank,
            u_basis=u_basis,
            coarse_gain=c_gain_t,
            d_mom=d_mom,
        )
        return cache, h_new

    def build_operator(
        self,
        graph: SheafGraph,
        hierarchy: AmgHierarchy,
        g_phys: Tensor,
        state: Optional[GeodeStepState] = None,
        iteration: int = 0,
    ) -> tuple[GeodeLinearOperator, GeodeStepState, Tensor]:
        """Build the exact global SPD Graded SA-AMG operator P_theta."""
        D_sqrt, D_inv_sqrt, R6_sqrt, R6_inv_sqrt = graph.whiten_blocks()
        g_tilde0 = graph.whiten_grad(g_phys, D_inv_sqrt, R6_inv_sqrt)
        s_rob = robust_scale(torch.linalg.norm(g_tilde0, dim=-1), eps=1e-12)

        N0 = graph.num_nodes
        zeros0 = torch.zeros_like(g_tilde0)
        if state is None:
            state = GeodeStepState()

        s1_0 = state.prev_s1_tilde if state.prev_s1_tilde is not None else zeros0
        s2_0 = state.prev_s2_tilde if state.prev_s2_tilde is not None else zeros0
        y_0 = (g_tilde0 - state.prev_g_tilde) if state.prev_g_tilde is not None else zeros0
        rt_0 = state.prev_r_trunc_tilde if state.prev_r_trunc_tilde is not None else zeros0
        tr_0 = (
            state.prev_trunc_ratio
            if state.prev_trunc_ratio is not None
            else torch.zeros(N0, dtype=g_tilde0.dtype, device=g_tilde0.device)
        )

        n_lvls = hierarchy.num_levels if self.cfg.use_multigrid else 1
        g_lvls = [g_tilde0]
        s1_lvls = [s1_0]
        s2_lvls = [s2_0]
        y_lvls = [y_0]
        rt_lvls = [rt_0]
        tr_lvls = [tr_0]

        for l_idx in range(1, n_lvls):
            lvl = hierarchy.levels[l_idx]
            g_lvls.append(restrict_vec(g_lvls[-1], lvl))
            s1_lvls.append(restrict_vec(s1_lvls[-1], lvl))
            s2_lvls.append(restrict_vec(s2_lvls[-1], lvl))
            y_lvls.append(restrict_vec(y_lvls[-1], lvl))
            rt_lvls.append(restrict_vec(rt_lvls[-1], lvl))
            assert lvl.fine_to_coarse is not None
            tr_c = torch.zeros(lvl.num_nodes, dtype=tr_0.dtype, device=tr_0.device)
            cnt = torch.zeros(lvl.num_nodes, dtype=tr_0.dtype, device=tr_0.device)
            tr_c.index_add_(0, lvl.fine_to_coarse, tr_lvls[-1])
            cnt.index_add_(0, lvl.fine_to_coarse, torch.ones_like(tr_lvls[-1]))
            tr_lvls.append(tr_c / cnt.clamp_min(1.0))

        caches: list[_LevelOperatorCache] = []
        new_mems: list[Optional[Tensor]] = []
        for l_idx in range(n_lvls):
            mem_prev = state.mem_levels[l_idx] if l_idx < len(state.mem_levels) else None
            cache_l, mem_new = self._build_level_cache(
                lvl_idx=l_idx,
                num_levels=n_lvls,
                level=hierarchy.levels[l_idx],
                g_tilde=g_lvls[l_idx],
                s1_tilde=s1_lvls[l_idx],
                s2_tilde=s2_lvls[l_idx],
                y_tilde=y_lvls[l_idx],
                r_trunc_tilde=rt_lvls[l_idx],
                trunc_ratio=tr_lvls[l_idx],
                mem_prev=mem_prev,
                s_rob=s_rob,
                iteration=iteration,
            )
            caches.append(cache_l)
            new_mems.append(mem_new)

        op = GeodeLinearOperator(self, graph, D_inv_sqrt, R6_inv_sqrt, caches)
        next_state = GeodeStepState(
            prev_g_tilde=g_tilde0,
            prev_s1_tilde=state.prev_s1_tilde,
            prev_s2_tilde=state.prev_s2_tilde,
            prev_r_trunc_tilde=state.prev_r_trunc_tilde,
            prev_trunc_ratio=state.prev_trunc_ratio,
            mem_levels=new_mems,
        )
        return op, next_state, g_tilde0

    def propose_step(
        self,
        graph: SheafGraph,
        hierarchy: AmgHierarchy,
        g_phys: Tensor,
        state: Optional[GeodeStepState] = None,
        iteration: int = 0,
        use_momentum: bool = True,
    ) -> tuple[Tensor, GeodeLinearOperator, GeodeStepState]:
        """Propose one strictly descending physical displacement dq (N, 3)."""
        g_eff = g_phys
        if graph.nullspace_zero_mean is not None and graph.nullspace_zero_mean.any():
            zm = graph.nullspace_zero_mean & graph.free_mask
            if zm.any():
                g_eff = g_phys.clone()
                g_eff[zm, 0] = g_eff[zm, 0] - g_eff[zm, 0].mean()

        op, next_state, g_tilde = self.build_operator(
            graph, hierarchy, g_eff, state=state, iteration=iteration
        )
        p_g = op.apply_whitened(g_tilde)
        d_spd = -p_g

        d_total = d_spd
        d_mom = op.caches[0].d_mom
        if use_momentum and d_mom is not None:
            g_pg = (g_tilde * p_g).sum()
            g_dm = (g_tilde * d_mom).sum()
            eta = self.cfg.momentum_max_ratio
            limit = eta * g_pg
            if g_dm > limit:
                scale = limit / g_dm.clamp_min(1e-18)
                d_mom = d_mom * scale
            d_total = d_spd + d_mom

        dq_phys = graph.unwhiten_disp(d_total, op.D_inv_sqrt, op.R6_inv_sqrt)
        dq_phys = op._project_zero_mean(dq_phys)
        return dq_phys, op, next_state

    def apply_sgs_flux(
        self,
        u_vel: Tensor,
        edges: SheafEdgeBatch,
        dt: float,
        voxel_size: float,
        bkm_limit: float = 0.8,
    ) -> tuple[Tensor, dict[str, float]]:
        """Track 6 — GENERIC Conservative Flux Subgrid Closure on coarse 3D fluid brick graphs.

        Guarantees structurally (for ALL finite neural weights):
            1. Exact linear momentum conservation: sum_i (u_new[i] - u_vel[i]) == 0 identically.
            2. Exact discrete-time kinetic energy passivity: ||u_new||^2 <= ||u_vel||^2
               enforced via Gershgorin flux normalization (sum_{e ni i} c_e <= 1 => lambda_max(L_c) <= 2).
            3. Exact O(3) equivariance: scalar flux conductivity multiplies edge difference (u_j - u_i).
            4. Beale-Kato-Majda (BKM) shear monitor flagging extreme vortex-stretching cores.
        """
        N = u_vel.shape[0]
        dtype = u_vel.dtype
        device = u_vel.device
        ke_before = 0.5 * float((u_vel * u_vel).sum().detach().item())
        if edges.num_edges == 0 or self.sgs_flux_head is None:
            return u_vel, {
                "ke_before": ke_before,
                "ke_after": ke_before,
                "momentum_drift": 0.0,
                "max_shear_dt": 0.0,
                "bkm_triggered": 0.0,
            }

        ui = u_vel[edges.src]
        uj = u_vel[edges.dst]
        du = uj - ui  # (E, 3)
        du_norm = torch.sqrt((du * du).sum(dim=-1) + 1e-12)
        u_scale = robust_scale(torch.linalg.norm(u_vel, dim=-1), eps=1e-6)
        h_e = edges.rest_len.clamp_min(max(voxel_size, 1e-5))
        shear_rate = du_norm / h_e
        shear_dt = shear_rate * dt

        # Strictly O(3)-invariant, endpoint-symmetric flux features
        du_hat, _ = safe_unit(du, eps=1e-12)
        div_align = (du_hat * edges.edge_dir).sum(dim=-1).abs().clamp(0.0, 1.0)
        shear_align = torch.sqrt((1.0 - div_align * div_align).clamp_min(0.0))
        log_du = torch.log((du_norm + 1e-8 * u_scale) / u_scale).clamp(-8.0, 8.0)
        feats = torch.stack(
            [
                log_du,
                torch.log1p(shear_dt.clamp(0.0, 1e3)),
                div_align,
                shear_align,
            ],
            dim=-1,
        )

        # Positive eddy diffusivity c_raw = softplus(...) * (dt * |du| / h) >= 0 (Smagorinsky scaling!)
        nu_coeff = F.softplus(self.sgs_flux_head(feats).squeeze(-1))
        c_raw = nu_coeff * shear_dt.clamp(0.0, 10.0)

        # Exact Gershgorin discrete-time passivity bound: sum_{e ni i} c_e <= 0.95 < 1 => ||u - L_c u|| <= ||u||
        deg_c = torch.zeros(N, dtype=dtype, device=device)
        deg_c.index_add_(0, edges.src, c_raw)
        deg_c.index_add_(0, edges.dst, c_raw)
        max_deg = torch.maximum(deg_c[edges.src], deg_c[edges.dst]).clamp_min(0.95)
        c_safe = c_raw * (0.95 / max_deg)

        # Antisymmetric face flux f_e = c_safe * (u_j - u_i): +f_e to src, -f_e to dst => sum delta = 0!
        flux = c_safe.unsqueeze(-1) * du
        delta = torch.zeros_like(u_vel)
        delta.index_add_(0, edges.src, flux)
        delta.index_add_(0, edges.dst, -flux)
        u_new = u_vel + delta

        ke_after = 0.5 * float((u_new * u_new).sum().detach().item())
        mom_drift = float(torch.linalg.norm(delta.sum(dim=0)).detach().item())
        max_shear_dt = float(shear_dt.max().detach().item())
        return u_new, {
            "ke_before": ke_before,
            "ke_after": ke_after,
            "momentum_drift": mom_drift,
            "max_shear_dt": max_shear_dt,
            "bkm_triggered": 1.0 if max_shear_dt > bkm_limit else 0.0,
        }

    @staticmethod
    def record_applied_step(
        graph: SheafGraph,
        next_state: GeodeStepState,
        dq_proposed: Tensor,
        dq_applied: Tensor,
    ) -> GeodeStepState:
        """Record actual post-DAT/CCD displacement and Primal-Dual truncation residual."""
        D_sqrt, _, R6_sqrt, _ = graph.whiten_blocks()
        s_applied = graph.whiten_disp(dq_applied, D_sqrt, R6_sqrt)
        r_trunc_phys = dq_proposed - dq_applied
        r_trunc_tilde = graph.whiten_disp(r_trunc_phys, D_sqrt, R6_sqrt)

        prop_n = torch.linalg.norm(dq_proposed, dim=-1)
        trunc_n = torch.linalg.norm(r_trunc_phys, dim=-1)
        trunc_ratio = (trunc_n / (prop_n + 1e-12)).clamp(0.0, 1.0)

        return GeodeStepState(
            prev_g_tilde=next_state.prev_g_tilde,
            prev_s1_tilde=s_applied,
            prev_s2_tilde=next_state.prev_s1_tilde,
            prev_r_trunc_tilde=r_trunc_tilde,
            prev_trunc_ratio=trunc_ratio,
            mem_levels=next_state.mem_levels,
        )
