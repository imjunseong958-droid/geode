"""GEODE 0002 — Gauge-Equivariant Anisotropic-Sheaf Galerkin Multiplicative Unified 4D Multiphysics Operator.

Unifies Industrial Kerf's entire non-analytical 4D multiphysics surface (cloth, 3D Tet FEM,
Kirchhoff-Love thin shells, 1D Cosserat rods, 6-DOF SE(3) rigid/Timoshenko fracture equilibrium,
two-way Dirac ports, implicit MPM elastoplasticity, 1000:1 variable-density multiphase CSF fluid,
monolithic added-mass saddle-point FSI, 4D vibro-acoustics, multi-step IFT adjoints, and coarse-
grained Metriplectic turbulence closure) inside ONE ultra-compact (<= 64 KB FP16) structurally
invariant `.kmdl` 0002 capsule:

    Tracks 1–10 (GEODE 2.0–3.0 foundations, fully preserved):
      1. 6-DOF Rigid-Body Near-Nullspace SA-AMG
      2. Parity-Graded O(3) / Cl_{3,0} True Cellular Sheaf Smoother
      3. Gamblet Learned Smoothed Prolongation (P_tilde = S_prol R^T)
      4. Operator-Fusion Conditioning (P-LBFGS / PCG / IFT Adjoint + Unrolled PCG)
      5. Compute-Budget Slimming (`GeodeConfig.spd_core()`, ~8.5 KB FP16)
      6. Grade-0 Scalar Fields, Neumann Zero-Mean Projection & Cross-Grade FSI
      7. Native Level-0 6-DOF SE(3) Gauge Bundle + 4-Channel Anisotropic EdgeMLP
      8. Adaptive Wilsonian RG Depth & Continuous RG Gain Head (O(N) scaling)
      9. Exact 2-Block SPD Schur-Complement Saddle-Point Operator (Preconditioned MINRES)
     10. Full Metriplectic / GENERIC (L, M, e_sgs) Wave-Packet SGS Closure + WKB alignment

    Tracks 11–15 (GEODE 0002 architectural leap):
     11. Anderson-Duffin Parallel-Sum Anisotropic Edge-Tensor Sheaf (`W_tilde = W_raw : C_bar^+`):
         Eliminates the 10^5x in-plane cloth/shell smoother collapse by capping edge stiffness
         against directional endpoint compliance and normalizing via Q_v = P_act - 0.5 M_tilde so
         0 <= A_hat_l(theta) <= 2 P_active holds unconditionally with full O(1) conditioning.
     12. True Galerkin Coarse Hierarchy + Exact SPD Symmetric Multiplicative V-Cycle +
         Exact Coarsest Cholesky Direct Solve:
         Replaces additive BPX + 4^L over-amplified coarse diagonals with the exact symmetric
         multiplicative V-cycle:
             B_l = (2 W_l - W_l A_hat_l W_l)
                 + gamma_l (I - W_l A_hat_l) P_tilde_l B_{l+1} P_tilde_l^T (I - A_hat_l W_l) > 0,
         and exact O(N_L^3) FP64 Cholesky solve at coarsest level L (N_L <= 12).
     13. Strictly Residual-Free Head-1 SPD Preconditioner `P_theta(G)` + Separate Stage-1 Momentum/GRU:
         Guarantees bit-exact identical preconditioner regardless of RHS (`g=0` Kerf cache,
         B7 IFT adjoint RHS, MINRES), while confining rolling optimization history & DAT r_trunc
         feedback to the dedicated Level-0 Stage-1 `mom_enc` / `mom_head` / GRU branch.
     14. Exact A-Norm Monotone Unrolled PCG Training + Active-Manifold Projected P-LBFGS.
     15. RG Fixed-Point Bounded Perturbation (`gamma_l = exp(0.25 tanh(raw))`,
         `scale = exp(0.35 tanh(raw))`), Tikhonov-Morozov Coarsest Regularization
         (`eps_L in [1e-7, 1.01e-5]`), Head-1/Stage-1 Gradient Decoupling, and Unbiased
         A-Symmetric Kantorovich + Lanczos-Kaporin Spectral Training (`0002`).

Model-Centric Evolution Policy:
    GEODE is the architectural source of truth. When GEODE evolves alongside the physics engine,
    Industrial Kerf (`kerf-geode`, `kerf-kmdl`, `kerf-sim`) adapts forward to match the model.
"""

from __future__ import annotations

import math
import types
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from geode.math_utils import robust_scale, safe_unit, so3_exp
from geode.sheaf import (
    EDGE_ACOUSTIC_FLUX,
    EDGE_BENDING,
    EDGE_CONTACT,
    EDGE_COUPLING,
    EDGE_ELASTIC,
    EDGE_FSI_COUPLE,
    EDGE_RADIATIVE_ANISO,
    EDGE_SCALAR_FLUX,
    EDGE_TIMOSHENKO_6DOF,
    FIBER_RIGID_6DOF,
    FIBER_RIGID_ANG,
    FIBER_RIGID_LIN,
    FIBER_ROD_FRAME,
    FIBER_SCALAR_FIELD,
    AmgHierarchy,
    AmgLevel,
    SheafEdgeBatch,
    SheafGaugeMap,
    SheafGraph,
    compute_anisotropic_sheaf_edge_tensors,
    prolongate_vec,
    restrict_vec,
)
from geode.spec import (
    GEODE_COARSEST_REG_FLOOR,
    GEODE_COARSEST_REG_SPAN,
    GEODE_EDGE_OUT_CHANNELS,
    GEODE_EDGE_SCALARS,
    GEODE_NODE_SCALARS,
    GEODE_RG_GAIN_DELTA_MAX,
    GEODE_RG_GAIN_HIDDEN,
    GEODE_RG_GAIN_SCALARS,
    GEODE_SCALE_DELTA_MAX,
    GEODE_SGS_CLUMPING_MAX,
    GEODE_SGS_OUT_CHANNELS,
    GEODE_SGS_SCALARS,
    GEODE_SPD_OUT_CHANNELS,
    GeodeConfig,
)

GEODE_MOM_SCALARS = 18
GEODE_MOM_OUT_CHANNELS = 3


def _is_directional_vector_edge(level: AmgLevel, edges: SheafEdgeBatch, dir_norm: Tensor) -> Tensor:
    """Exact O(3)-equivariant mask for edges with active 3D polar directional splitting (w_par, w_perp).

    Excludes Grade-0 scalar endpoints (lane 0 is an O(3)-invariant scalar, never rotated by R)
    as well as EDGE_SCALAR_FLUX, EDGE_ACOUSTIC_FLUX, and EDGE_FSI_COUPLE, while enabling full
    3x3 anisotropic Eddington splitting on Grade-1 polar vector EDGE_RADIATIVE_ANISO edges!
    """
    if level.fiber_kind is not None:
        is_scalar_end = (level.fiber_kind[edges.src] == FIBER_SCALAR_FIELD) | (
            level.fiber_kind[edges.dst] == FIBER_SCALAR_FIELD
        )
    else:
        is_scalar_end = torch.zeros(edges.num_edges, dtype=torch.bool, device=dir_norm.device)
    return (
        (~is_scalar_end)
        & (edges.edge_kind != EDGE_SCALAR_FLUX)
        & (edges.edge_kind != EDGE_ACOUSTIC_FLUX)
        & (edges.edge_kind != EDGE_FSI_COUPLE)
        & (dir_norm > 0.25)
    )


@dataclass
class GeodeStepState:
    """Per-iteration rolling optimization state carried across nonlinear solver iterations."""

    prev_g_tilde: Optional[Tensor] = None  # (N_0, d_0) whitened gradient at k-1
    prev_s1_tilde: Optional[Tensor] = None  # (N_0, d_0) applied whitened step at k-1
    prev_s2_tilde: Optional[Tensor] = None  # (N_0, d_0) applied whitened step at k-2
    prev_r_trunc_tilde: Optional[Tensor] = None  # (N_0, d_0) whitened DAT/CCD rejected step at k-1
    prev_trunc_ratio: Optional[Tensor] = None  # (N_0,) fraction of step removed by DAT/CCD
    mem_levels: list[Optional[Tensor]] = field(default_factory=list)  # Stage-1 Level-0 scalar GRU memory


@dataclass
class _LevelOpStatic:
    """Solver-weight-independent static features & bilinear contraction bases cached on `AmgLevel`.

    Precomputed ONCE per `AmgLevel` under `torch.no_grad()` so `build_operator()` runs ZERO `bmm`s
    and each V-cycle applies `S_0`, `W_l`, `A_hat_l`, and `S_{prol,l}` in 1–4 fused tensor ops
    (~11x fewer kernel launches than recomputing `P_active`, `D_inv_sqrt`, `J`, `W_sqrt_hat` per iter).
    """

    free_mask_f: Tensor  # (N_l, 1)
    inv_sqrt_deg: Tensor  # (N_l,)
    edge_feats_base: Optional[Tensor]  # (E, 17) static edge features (col 4 filled with lvl_frac)
    node_feats_base: Tensor  # (N_l, 15) static node features (cols 7, 8 filled with lvl_frac, rg_scale)
    edge_sp_mask: Optional[Tensor]  # (E, 1)
    has_aniso_spatial: bool
    P_act_free: Tensor  # (N_l, d, d) exact symmetric active free projector
    M_tilde_act: Tensor  # (N_l, d, d) P_act_free @ M_tilde @ P_act_free
    P_pol_proj: Tensor  # (N_l, d, d) polar block of P_act_free
    P_rot_proj: Optional[Tensor]  # (N_l, 6, 6) rotational block of P_act_free (d == 6)
    Phi_pol_block: Optional[Tensor]  # (N_l, d, d) polar Phi smoother basis
    Phi_rot_block: Optional[Tensor]  # (N_l, 6, 6) rotational Phi smoother basis (d == 6)
    src_2e: Optional[Tensor]  # (2E,) cat([src, dst])
    dst_2e: Optional[Tensor]  # (2E,) cat([dst, src])
    B_diag2e_par: Optional[Tensor]  # (2E, d, d)
    B_off2e_par: Optional[Tensor]  # (2E, d, d)
    B_diag2e_perp: Optional[Tensor]  # (2E, d, d)
    B_off2e_perp: Optional[Tensor]  # (2E, d, d)
    B_diag2e_rot: Optional[Tensor]  # (2E, d, d)
    B_off2e_rot: Optional[Tensor]  # (2E, d, d)
    B_diag2e_prol: Optional[Tensor]  # (2E, d, d)
    B_off2e_prol: Optional[Tensor]  # (2E, d, d)


@dataclass
class _LevelOperatorCache:
    """Frozen residual-free linear operator coefficients at level l for exact global SPD application."""

    level: AmgLevel
    edge_w_par: Tensor  # (E,) in (0, 1) for V-cycle or (0, edge_gain_max) for additive ablation
    edge_w_perp: Tensor  # (E,)
    edge_w_rot: Tensor  # (E,)
    edge_w_prol: Tensor  # (E,) in (0, prol_gain_max)
    inv_sqrt_deg: Tensor  # (N_l,) fallback scalar degree normalization for use_true_sheaf=False
    omega_pol: Tensor  # (N_l,) in [spd_floor, omega_max]
    omega_rot: Tensor  # (N_l,) in [spd_floor, omega_max]
    omega_mass: Tensor  # (N_l,) in [spd_floor, omega_max]
    scale_pol: Tensor  # (N_l,) in [exp(-0.35), exp(+0.35)] (Level-0 outer symmetric congruence S_0)
    scale_rot: Tensor  # (N_l,) in [exp(-0.35), exp(+0.35)]
    coarse_gain: Tensor  # learned positive scalar gamma_{l+1} > 0
    coarsest_chol: Optional[Tensor] = None  # (M_free, M_free) or (B, M_max, M_max) FP64 Cholesky factor
    coarsest_free_idx: Optional[Tensor] = None  # (N_free,) int64 free node indices on coarsest level
    coarsest_batch_slot: Optional[Tensor] = None  # (N_free,) flat slot b*N_f_max+local_i for Super-Graph Cholesky
    coarsest_batch_nf_max: int = 0
    # Precomputed static per-level masks (eliminates repeated per-iteration CUDA syncs & casts)
    free_mask_f: Optional[Tensor] = None  # (N_l, 1) float mask
    edge_sp_mask: Optional[Tensor] = None  # (E, 1) float spatial edge mask
    has_aniso_spatial: bool = False  # cached bool so _apply_surrogate_sheaf_op never calls .any().item()
    # Algebraically fused per-level operator blocks (built ONCE in build_operator, applied in 1-4 ops!)
    P_act_free: Optional[Tensor] = None  # (N_l, d, d)
    S0_mat: Optional[Tensor] = None  # (N_0, d_0, d_0) fused Level-0 outer congruence
    W_mat: Optional[Tensor] = None  # (N_l, d, d) fused symmetric smoother
    A_diag: Optional[Tensor] = None  # (N_l, d, d) fused diagonal of A_hat_l
    A_off_2e: Optional[Tensor] = None  # (2E, d, d) fused off-diagonal blocks of A_hat_l
    P_diag: Optional[Tensor] = None  # (N_l, d, d) fused diagonal of S_{prol,l}
    P_off_2e: Optional[Tensor] = None  # (2E, d, d) fused off-diagonal blocks of S_{prol,l}
    src_2e: Optional[Tensor] = None  # (2E,) int64
    dst_2e: Optional[Tensor] = None  # (2E,) int64


@torch.no_grad()
def _get_level_op_static(
    level: AmgLevel,
    use_anisotropic: bool,
    use_true_sheaf: bool,
    use_aniso_tensor_sheaf: bool = True,
) -> _LevelOpStatic:
    """Compute (once) and cache static level features & bilinear sheaf contraction bases on `level`."""
    assert (
        level.D_phys is not None
        and level.D_inv_sqrt is not None
        and level.P_active is not None
        and level.stiff_ratio is not None
        and level.fiber_kind is not None
        and level.free_mask is not None
    )
    if level.edge_W_sqrt_hat is None:
        compute_anisotropic_sheaf_edge_tensors(
            level,
            use_true_sheaf=use_true_sheaf,
            use_aniso_tensor_sheaf=use_aniso_tensor_sheaf,
        )

    dtype = level.D_phys.dtype
    device = level.D_phys.device
    key = (dtype, bool(use_anisotropic), bool(use_true_sheaf))
    can_cache = not level.D_phys.requires_grad
    if can_cache and level._cached_op_static is not None:
        hit = level._cached_op_static.get(key)
        if hit is not None:
            return hit

    N = level.num_nodes
    d = level.dof_dim
    edges = level.edges
    E = edges.num_edges

    free_mask_f = level.free_mask.unsqueeze(-1).to(dtype)
    P_act_free = level.P_active * free_mask_f.unsqueeze(-1)
    P_act_free = 0.5 * (P_act_free + P_act_free.transpose(-1, -2))

    if level.M_tilde is not None:
        M_act = torch.bmm(P_act_free, torch.bmm(level.M_tilde, P_act_free))
        M_tilde_act = 0.5 * (M_act + M_act.transpose(-1, -2))
    else:
        M_tilde_act = torch.zeros((N, d, d), dtype=dtype, device=device)

    if d == 3:
        P_pol_proj = P_act_free
        P_rot_proj: Optional[Tensor] = None
        if level.M_tilde is not None and level.Phi_blocks is not None:
            Phi_a = torch.bmm(P_act_free, torch.bmm(level.Phi_blocks, P_act_free))
            Phi_pol_block: Optional[Tensor] = 0.5 * (Phi_a + Phi_a.transpose(-1, -2))
        else:
            Phi_pol_block = None
        Phi_rot_block: Optional[Tensor] = None
    else:
        P_pol = P_act_free[:, :, :3]
        P_rot = P_act_free[:, :, 3:]
        pp = torch.bmm(P_pol, P_pol.transpose(-1, -2))
        pr = torch.bmm(P_rot, P_rot.transpose(-1, -2))
        P_pol_proj = 0.5 * (pp + pp.transpose(-1, -2))
        P_rot_proj = 0.5 * (pr + pr.transpose(-1, -2))
        if level.M_tilde is not None and level.Phi_blocks is not None:
            Phi_s = level.Phi_sqrt if level.Phi_sqrt is not None else level.Phi_blocks
            Q_phi = torch.bmm(P_act_free, Phi_s)
            Qp = Q_phi[:, :, :3]
            Qr = Q_phi[:, :, 3:]
            php = torch.bmm(Qp, Qp.transpose(-1, -2))
            phr = torch.bmm(Qr, Qr.transpose(-1, -2))
            Phi_pol_block = 0.5 * (php + php.transpose(-1, -2))
            Phi_rot_block = 0.5 * (phr + phr.transpose(-1, -2))
        else:
            Phi_pol_block = None
            Phi_rot_block = None

    # Shared D_act computed ONCE for both edge_feats and node_feats
    D_act = torch.bmm(level.P_active, torch.bmm(level.D_phys, level.P_active))
    D_pinv = torch.bmm(level.D_inv_sqrt, level.D_inv_sqrt)
    d_act = torch.diagonal(level.P_active, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1.0)
    d_trace = torch.diagonal(D_act, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-30)
    d_pinv_trace = torch.diagonal(D_pinv, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(0.0)
    d_frob = torch.sqrt((D_act * D_act).sum(dim=(-1, -2)).clamp_min(1e-60))
    aniso = ((d_frob / d_trace) * torch.sqrt(d_act) - 1.0).clamp(0.0, 2.5)
    cond_proxy = (d_trace * d_pinv_trace / (d_act * d_act)).clamp_min(1.0)
    log_cond_D = torch.log(cond_proxy).clamp(0.0, 14.0) / 14.0

    deg_cnt = torch.zeros(N, dtype=dtype, device=device)
    mean_k_norm_v = torch.zeros(N, dtype=dtype, device=device)
    mean_k_eff_v = torch.zeros(N, dtype=dtype, device=device)
    free_nbr_cnt = torch.zeros(N, dtype=dtype, device=device)
    if E > 0:
        assert level.edge_k_norm is not None and level.edge_k_eff_ratio is not None
        w_raw = edges.stiffness.clamp_min(1e-12)
        deg_s = torch.zeros(N, dtype=dtype, device=device)
        deg_s.index_add_(0, edges.src, w_raw)
        deg_s.index_add_(0, edges.dst, w_raw)
        inv_sqrt_deg = torch.where(deg_s > 1e-12, deg_s.clamp_min(1e-12).rsqrt(), torch.ones_like(deg_s))

        ones_e = torch.ones(E, dtype=dtype, device=device)
        deg_cnt.index_add_(0, edges.src, ones_e)
        deg_cnt.index_add_(0, edges.dst, ones_e)
        mean_k_norm_v.index_add_(0, edges.src, level.edge_k_norm)
        mean_k_norm_v.index_add_(0, edges.dst, level.edge_k_norm)
        mean_k_eff_v.index_add_(0, edges.src, level.edge_k_eff_ratio)
        mean_k_eff_v.index_add_(0, edges.dst, level.edge_k_eff_ratio)
        free_nbr_cnt.index_add_(0, edges.src, level.free_mask[edges.dst].to(dtype))
        free_nbr_cnt.index_add_(0, edges.dst, level.free_mask[edges.src].to(dtype))
        deg_safe = deg_cnt.clamp_min(1.0)
        mean_k_norm_v = (mean_k_norm_v / deg_safe).clamp(0.0, 2.0)
        mean_k_eff_v = (mean_k_eff_v / deg_safe).clamp(0.0, 1.0)
        free_nbr_frac = (free_nbr_cnt / deg_safe).clamp(0.0, 1.0)

        k_norm_f = level.edge_k_norm.clamp(0.0, 2.0)
        k_eff_f = level.edge_k_eff_ratio.clamp(0.0, 1.0)
        log_d_contrast = (
            torch.log(d_trace[edges.src] / d_trace[edges.dst]).abs().clamp(0.0, 14.0) / 14.0
        )
        ek = edges.edge_kind
        iso_feat = (
            edges.iso_ratio.clamp(0.0, 1.0)
            if edges.iso_ratio is not None
            else torch.full_like(k_norm_f, 0.5)
        )
        if edges.stiffness_rot is not None:
            l2 = edges.rest_len.clamp_min(1e-4).pow(2)
            rot_ratio_raw = (
                edges.stiffness_rot.clamp_min(0.0) / (edges.stiffness.clamp_min(1e-12) * l2)
            ).clamp(0.0, 1e3)
            rot_stiff_feat = torch.log1p(rot_ratio_raw) / 7.0
        else:
            rot_stiff_feat = torch.zeros_like(k_norm_f)
        aniso_feat = (
            edges.edge_aniso.clamp(0.0, 1.0)
            if edges.edge_aniso is not None
            else torch.zeros_like(k_norm_f)
        )
        edge_feats_base: Optional[Tensor] = torch.stack(
            [
                k_norm_f,
                k_eff_f,
                edges.strain.clamp(-5.0, 5.0),
                log_d_contrast,
                torch.zeros_like(k_norm_f),  # col 4: lvl_frac filled per level
                iso_feat,
                rot_stiff_feat,
                aniso_feat,
                (ek == EDGE_ELASTIC).to(dtype),
                (ek == EDGE_BENDING).to(dtype),
                (ek == EDGE_CONTACT).to(dtype),
                (ek == EDGE_COUPLING).to(dtype),
                (ek == EDGE_SCALAR_FLUX).to(dtype),
                (ek == EDGE_FSI_COUPLE).to(dtype),
                (ek == EDGE_TIMOSHENKO_6DOF).to(dtype),
                (ek == EDGE_RADIATIVE_ANISO).to(dtype),
                (ek == EDGE_ACOUSTIC_FLUX).to(dtype),
            ],
            dim=-1,
        )
    else:
        inv_sqrt_deg = torch.ones(N, dtype=dtype, device=device)
        free_nbr_frac = torch.ones(N, dtype=dtype, device=device)
        edge_feats_base = None

    log_deg_v = torch.log1p(deg_cnt).clamp(0.0, 6.0) / 3.0
    if level.D_sum is not None:
        D_sum_act = torch.bmm(level.P_active, torch.bmm(level.D_sum, level.P_active))
        tr_sum_v = torch.diagonal(D_sum_act, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-30)
        gal_amp_v = torch.log((tr_sum_v / d_trace).clamp(1.0, 1e6)) / 10.0
    else:
        gal_amp_v = torch.zeros(N, dtype=dtype, device=device)

    if d == 6:
        tr_rot = (D_act[:, 3, 3] + D_act[:, 4, 4] + D_act[:, 5, 5]).clamp_min(0.0)
        rot_energy_frac = (tr_rot / d_trace).clamp(0.0, 1.0)
    else:
        rot_energy_frac = torch.zeros(N, dtype=dtype, device=device)

    zeros_n = torch.zeros(N, dtype=dtype, device=device)
    fk = level.fiber_kind
    is_rigid_lin = (fk == FIBER_RIGID_LIN).to(dtype)
    is_rigid_ang = (fk == FIBER_RIGID_ANG).to(dtype)
    is_rod_frame = (fk == FIBER_ROD_FRAME).to(dtype)
    is_scalar_field = (fk == FIBER_SCALAR_FIELD).to(dtype)
    is_rigid_6dof = (fk == FIBER_RIGID_6DOF).to(dtype)

    node_feats_base = torch.stack(
        [
            level.stiff_ratio.clamp(0.0, 1.0),
            aniso,
            log_cond_D,
            mean_k_norm_v,
            mean_k_eff_v,
            log_deg_v,
            gal_amp_v,
            zeros_n,  # col 7: lvl_frac
            zeros_n,  # col 8: rg_scale_feat
            rot_energy_frac,
            is_rigid_lin + 0.5 * is_rod_frame,
            is_rigid_ang,
            is_scalar_field,
            is_rigid_6dof,
            free_nbr_frac,
        ],
        dim=-1,
    )

    # Spatial edge direction mask (pure scalar levels have 0 directional vector edges -> skip B_perp!)
    if E > 0 and use_anisotropic and (not level.is_all_scalar):
        e_hat_c = edges.edge_dir
        dir_norm_c = (e_hat_c * e_hat_c).sum(dim=-1)
        edge_sp_mask: Optional[Tensor] = _is_directional_vector_edge(
            level, edges, dir_norm_c
        ).unsqueeze(-1).to(dtype)
        has_aniso_spatial = True
    elif E > 0:
        edge_sp_mask = torch.zeros((E, 1), dtype=dtype, device=device)
        has_aniso_spatial = False
    else:
        edge_sp_mask = None
        has_aniso_spatial = False

    # Precompute bilinear sheaf contraction bases ONCE on AmgLevel for true-sheaf levels
    src_2e: Optional[Tensor] = None
    dst_2e: Optional[Tensor] = None
    B_diag2e_par: Optional[Tensor] = None
    B_off2e_par: Optional[Tensor] = None
    B_diag2e_perp: Optional[Tensor] = None
    B_off2e_perp: Optional[Tensor] = None
    B_diag2e_rot: Optional[Tensor] = None
    B_off2e_rot: Optional[Tensor] = None
    B_diag2e_prol: Optional[Tensor] = None
    B_off2e_prol: Optional[Tensor] = None

    if use_true_sheaf and E > 0 and level.edge_W_sqrt_hat is not None:
        src_2e = torch.cat([edges.src, edges.dst], dim=0)
        dst_2e = torch.cat([edges.dst, edges.src], dim=0)
        D_act_free = torch.bmm(level.D_inv_sqrt, P_act_free)
        use_j = (edges.J_src is not None) and (edges.J_dst is not None)
        if use_j:
            assert edges.J_src is not None and edges.J_dst is not None
            J_du = torch.bmm(edges.J_src, D_act_free[edges.src])
            J_dv = torch.bmm(edges.J_dst, D_act_free[edges.dst])
        else:
            J_du = D_act_free[edges.src]
            J_dv = D_act_free[edges.dst]
        G_u = torch.bmm(level.edge_W_sqrt_hat, J_du)
        G_v = torch.bmm(level.edge_W_sqrt_hat, J_dv)
        d_e = int(G_u.shape[1])

        def _pack_basis(uu: Tensor, vv: Tensor, uv: Tensor) -> tuple[Tensor, Tensor]:
            uu_s = 0.5 * (uu + uu.transpose(-1, -2))
            vv_s = 0.5 * (vv + vv.transpose(-1, -2))
            return torch.cat([uu_s, vv_s], dim=0), torch.cat([uv, uv.transpose(-1, -2)], dim=0)

        Gu_p = G_u if d_e == 3 else G_u[:, :3, :]
        Gv_p = G_v if d_e == 3 else G_v[:, :3, :]
        Gu_pt = Gu_p.transpose(-1, -2)
        Gv_pt = Gv_p.transpose(-1, -2)
        P_uu_all = torch.bmm(Gu_pt, Gu_p)
        P_vv_all = torch.bmm(Gv_pt, Gv_p)
        P_uv_all = -torch.bmm(Gu_pt, Gv_p)

        if has_aniso_spatial and edge_sp_mask is not None:
            eh = edges.edge_dir.unsqueeze(1)  # (E, 1, 3)
            gu_par = torch.bmm(eh, Gu_p)  # (E, 1, d)
            gv_par = torch.bmm(eh, Gv_p)  # (E, 1, d)
            P_uu_eh = torch.bmm(gu_par.transpose(-1, -2), gu_par)
            P_vv_eh = torch.bmm(gv_par.transpose(-1, -2), gv_par)
            P_uv_eh = -torch.bmm(gu_par.transpose(-1, -2), gv_par)
            sp3 = edge_sp_mask.unsqueeze(-1)  # (E, 1, 1)
            one_m_sp3 = 1.0 - sp3
            B_diag2e_par, B_off2e_par = _pack_basis(
                sp3 * P_uu_eh + one_m_sp3 * P_uu_all,
                sp3 * P_vv_eh + one_m_sp3 * P_vv_all,
                sp3 * P_uv_eh + one_m_sp3 * P_uv_all,
            )
            B_diag2e_perp, B_off2e_perp = _pack_basis(
                sp3 * (P_uu_all - P_uu_eh),
                sp3 * (P_vv_all - P_vv_eh),
                sp3 * (P_uv_all - P_uv_eh),
            )
        else:
            B_diag2e_par, B_off2e_par = _pack_basis(P_uu_all, P_vv_all, P_uv_all)

        if d_e > 3:
            Gu_r = G_u[:, 3:6, :]
            Gv_r = G_v[:, 3:6, :]
            Gu_rt = Gu_r.transpose(-1, -2)
            Gv_rt = Gv_r.transpose(-1, -2)
            R_uu = torch.bmm(Gu_rt, Gu_r)
            R_vv = torch.bmm(Gv_rt, Gv_r)
            R_uv = -torch.bmm(Gu_rt, Gv_r)
            B_diag2e_rot, B_off2e_rot = _pack_basis(R_uu, R_vv, R_uv)
            B_diag2e_prol, B_off2e_prol = _pack_basis(P_uu_all + R_uu, P_vv_all + R_vv, P_uv_all + R_uv)
        else:
            if has_aniso_spatial:
                B_diag2e_prol, B_off2e_prol = _pack_basis(P_uu_all, P_vv_all, P_uv_all)
            else:
                B_diag2e_prol, B_off2e_prol = B_diag2e_par, B_off2e_par

    static = _LevelOpStatic(
        free_mask_f=free_mask_f,
        inv_sqrt_deg=inv_sqrt_deg,
        edge_feats_base=edge_feats_base,
        node_feats_base=node_feats_base,
        edge_sp_mask=edge_sp_mask,
        has_aniso_spatial=has_aniso_spatial,
        P_act_free=P_act_free,
        M_tilde_act=M_tilde_act,
        P_pol_proj=P_pol_proj,
        P_rot_proj=P_rot_proj,
        Phi_pol_block=Phi_pol_block,
        Phi_rot_block=Phi_rot_block,
        src_2e=src_2e,
        dst_2e=dst_2e,
        B_diag2e_par=B_diag2e_par,
        B_off2e_par=B_off2e_par,
        B_diag2e_perp=B_diag2e_perp,
        B_off2e_perp=B_off2e_perp,
        B_diag2e_rot=B_diag2e_rot,
        B_off2e_rot=B_off2e_rot,
        B_diag2e_prol=B_diag2e_prol,
        B_off2e_prol=B_off2e_prol,
    )
    if can_cache:
        if level._cached_op_static is None:
            level._cached_op_static = {}
        level._cached_op_static[key] = static
    return static


def _bmv(A: Tensor, x: Tensor) -> Tensor:
    """Batched matrix-vector / matrix-multivector product supporting `(N, d, d) @ (N, d[, K])`."""
    if x.ndim == 3:
        return torch.bmm(A, x)
    return torch.bmm(A, x.unsqueeze(-1)).squeeze(-1)


def _apply_j(J: Optional[Tensor], v: Tensor, idx: Tensor) -> Tensor:
    vi = v[idx]
    if J is None:
        return vi
    return _bmv(J, vi)


def _apply_jt_scatter(
    J: Optional[Tensor], m_e: Tensor, idx: Tensor, num_nodes: int, dof_dim: int
) -> Tensor:
    contrib = m_e if J is None else _bmv(J.transpose(-1, -2), m_e)
    out_shape = (num_nodes, dof_dim, m_e.shape[2]) if m_e.ndim == 3 else (num_nodes, dof_dim)
    out = torch.zeros(out_shape, dtype=m_e.dtype, device=m_e.device)
    out.index_add_(0, idx, contrib)
    return out


def _cholesky_solve_safe(rhs: Tensor, L_chol: Tensor) -> Tensor:
    """Solve `(L L^T) X = rhs` via two triangular solves (`L Y = rhs`, `L^T X = Y`).

    On CUDA, PyTorch 2.9–2.11 dispatches batched `torch.cholesky_solve` (`B > 1`) to MAGMA by
    default, which fails with `CUDA error: no kernel image is available for execution on the
    device` on Turing (`sm_75`, Tesla T4) in CUDA 12.8+/13.0 builds and falls back to sequential
    loops for `nrhs > 1` under cuSOLVER. For `M <= 512` (our coarsest level always has `M <= 96`),
    `torch.linalg.solve_triangular` dispatches exclusively to cuBLAS (`trsm` / `trsmBatched`) for
    all batch sizes `B >= 1` and RHS counts `K >= 1`, matching PyTorch upstream's own replacement
    for batched `cholesky_solve` with full autograd support and zero MAGMA usage.
    """
    y = torch.linalg.solve_triangular(L_chol, rhs, upper=False)
    return torch.linalg.solve_triangular(L_chol.transpose(-1, -2), y, upper=True)


def _surrogate_sheaf_kernel(
    v: Tensor,
    mask_2d: Tensor,
    P_active: Optional[Tensor],
    M_tilde: Optional[Tensor],
    D_inv_sqrt: Optional[Tensor],
    edge_W_sqrt_hat: Optional[Tensor],
    src: Tensor,
    dst: Tensor,
    stiffness: Tensor,
    e_hat: Tensor,
    J_src: Optional[Tensor],
    J_dst: Optional[Tensor],
    w_par: Tensor,
    w_perp: Tensor,
    w_rot: Tensor,
    inv_sqrt_deg: Tensor,
    sp_m: Optional[Tensor],
    use_true_sheaf: bool,
    include_mass: bool,
    d: int,
) -> Tensor:
    """Pure-tensor eager inner kernel for `_apply_surrogate_sheaf_op`."""
    is_3d = v.ndim == 3
    mask = mask_2d.unsqueeze(-1) if is_3d else mask_2d
    v_act = v * mask
    if P_active is not None:
        v_act = _bmv(P_active, v_act)

    out = _bmv(M_tilde, v_act) if (include_mass and M_tilde is not None) else torch.zeros_like(v_act)
    N = v.shape[0]
    use_j = use_true_sheaf and (J_src is not None) and (J_dst is not None)

    def _apply_edge_metric(y: Tensor) -> Tensor:
        d_e = y.shape[1]
        wp = w_par.unsqueeze(-1).unsqueeze(-1) if is_3d else w_par.unsqueeze(-1)
        if sp_m is not None:
            wt = w_perp.unsqueeze(-1).unsqueeze(-1) if is_3d else w_perp.unsqueeze(-1)
            eh = e_hat.unsqueeze(-1) if is_3d else e_hat
            sp_v = sp_m.unsqueeze(-1) if is_3d else sp_m
            y_pol = y[:, :3]
            y_par = (y_pol * eh).sum(dim=1, keepdim=True) * eh
            y_perp = y_pol - y_par
            my_pol = sp_v * (wp * y_par + wt * y_perp) + (1.0 - sp_v) * (wp * y_pol)
        else:
            my_pol = wp * y[:, :3]
        if d_e > 3:
            wr = w_rot.unsqueeze(-1).unsqueeze(-1) if is_3d else w_rot.unsqueeze(-1)
            return torch.cat([my_pol, wr * y[:, 3:]], dim=1)
        return my_pol

    if use_true_sheaf and D_inv_sqrt is not None and edge_W_sqrt_hat is not None:
        u_phys = _bmv(D_inv_sqrt, v_act)
        b_v = (
            _apply_j(J_src, u_phys, src) - _apply_j(J_dst, u_phys, dst)
            if use_j
            else (u_phys[src] - u_phys[dst])
        )
        y_e = _bmv(edge_W_sqrt_hat, b_v)
        my_e = _apply_edge_metric(y_e)
        z_e = _bmv(edge_W_sqrt_hat, my_e)
        lap_raw = (
            _apply_jt_scatter(J_src, z_e, src, N, d) - _apply_jt_scatter(J_dst, z_e, dst, N, d)
            if use_j
            else (_apply_jt_scatter(None, z_e, src, N, d) - _apply_jt_scatter(None, z_e, dst, N, d))
        )
        lap = _bmv(D_inv_sqrt, lap_raw)
    else:
        inv_d = inv_sqrt_deg.unsqueeze(-1).unsqueeze(-1) if is_3d else inv_sqrt_deg.unsqueeze(-1)
        v_sc = v_act * inv_d
        b_v = v_sc[src] - v_sc[dst]
        my_e = _apply_edge_metric(b_v)
        k_s = 0.5 * stiffness.clamp_min(1e-12)
        w_mb = (k_s.unsqueeze(-1).unsqueeze(-1) if is_3d else k_s.unsqueeze(-1)) * my_e
        lap_raw = _apply_jt_scatter(None, w_mb, src, N, d) - _apply_jt_scatter(None, w_mb, dst, N, d)
        lap = lap_raw * inv_d

    res = (out + lap) * mask
    if P_active is not None:
        res = _bmv(P_active, res)
    return res


def _apply_W_kernel(
    x: Tensor,
    mask_2d: Tensor,
    P_active: Optional[Tensor],
    M_tilde: Optional[Tensor],
    Phi_blocks: Optional[Tensor],
    Phi_sqrt: Optional[Tensor],
    omega_pol: Tensor,
    omega_rot: Tensor,
    omega_mass: Tensor,
    use_phi: bool,
    d: int,
) -> Tensor:
    """Pure-tensor eager inner kernel for `GeodeLinearOperator._apply_W`."""
    is_3d = x.ndim == 3
    mask = mask_2d.unsqueeze(-1) if is_3d else mask_2d
    x_act = x * mask
    if P_active is not None:
        x_act = _bmv(P_active, x_act)

    w_pol = omega_pol.unsqueeze(-1).unsqueeze(-1) if is_3d else omega_pol.unsqueeze(-1)
    w_rot = omega_rot.unsqueeze(-1).unsqueeze(-1) if is_3d else omega_rot.unsqueeze(-1)
    w_mass = omega_mass.unsqueeze(-1).unsqueeze(-1) if is_3d else omega_mass.unsqueeze(-1)
    if not use_phi:
        if d == 6:
            out = torch.cat([w_pol * x_act[:, :3], w_rot * x_act[:, 3:]], dim=1)
        else:
            out = w_pol * x_act
        out = out * mask
        if P_active is not None:
            out = _bmv(P_active, out)
        return out

    assert M_tilde is not None and Phi_blocks is not None
    m_part = w_mass * _bmv(M_tilde, x_act)
    if d == 3:
        p_part = w_pol * _bmv(Phi_blocks, x_act)
    else:
        Phi_s = Phi_sqrt if Phi_sqrt is not None else Phi_blocks
        z = _bmv(Phi_s, x_act)
        z_sc = torch.cat([w_pol * z[:, :3], w_rot * z[:, 3:]], dim=1)
        p_part = _bmv(Phi_s, z_sc)
    out = (p_part + m_part) * mask
    if P_active is not None:
        out = _bmv(P_active, out)
    return out


_USE_COMPILED_KERNELS: bool = False
_COMPILED_BACKEND: Optional[str] = None
_COMPILED_ALLOW_CPU: bool = False
_COMPILED_SHEAF_KERNELS: dict[tuple[int, int, bool, bool, torch.dtype, torch.device], object] = {}
_COMPILED_W_KERNELS: dict[tuple[int, bool, torch.dtype, torch.device], object] = {}
_SCALAR_FLAG_CACHE: dict[tuple[torch.device, torch.dtype], tuple[Tensor, Tensor]] = {}


def _get_scalar_flags(device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Return cached 0D `(zero, one)` scalar tensors on `(device, dtype)` for branchless kernels."""
    key = (device, dtype)
    pair = _SCALAR_FLAG_CACHE.get(key)
    if pair is None:
        pair = (
            torch.zeros((), dtype=dtype, device=device),
            torch.ones((), dtype=dtype, device=device),
        )
        _SCALAR_FLAG_CACHE[key] = pair
    return pair


def _clone_fn_with_unique_code(fn, name: str):
    """Give a closure its own distinct `PyCodeObject` so `torch._dynamo` tracks per-signature
    cache limits independently instead of sharing one `recompile_limit` across all closures.
    """
    code = fn.__code__
    rep_kwargs = {"co_name": name}
    if hasattr(code, "co_qualname"):
        rep_kwargs["co_qualname"] = name
    new_code = code.replace(**rep_kwargs)
    return types.FunctionType(new_code, fn.__globals__, name, fn.__defaults__, fn.__closure__)


def _make_compiled_sheaf_true_kernel(d: int, d_e: int, has_j: bool, is_3d: bool, dtype_tag: str):
    """Build a branch-free true-sheaf kernel specialized to `(d, d_e, has_j, is_3d, dtype)`.

    Separating static structural axes into dedicated `PyCodeObject` closures, packing `(w_par,
    w_perp, w_rot)` into one `(3, E)` tensor (preventing Dynamo duplicate-tensor aliasing guards),
    and passing `mass_scale` / `aniso_scale` as 0D tensors guarantees zero `recompile_limit` hits.
    """
    dim_tag = "3d" if is_3d else "2d"
    if has_j:
        def _sheaf_j(
            v: Tensor,
            mask_2d: Tensor,
            P_active: Tensor,
            M_tilde: Tensor,
            D_inv_sqrt: Tensor,
            edge_W_sqrt_hat: Tensor,
            src: Tensor,
            dst: Tensor,
            e_hat: Tensor,
            J_src: Tensor,
            J_dst: Tensor,
            w_edge: Tensor,
            sp_m: Tensor,
            mass_scale: Tensor,
            aniso_scale: Tensor,
        ) -> Tensor:
            mask = mask_2d.unsqueeze(-1) if is_3d else mask_2d
            v_act = _bmv(P_active, v * mask)
            out = _bmv(M_tilde, v_act) * mass_scale
            u_phys = _bmv(D_inv_sqrt, v_act)
            b_v = _bmv(J_src, u_phys[src]) - _bmv(J_dst, u_phys[dst])
            y_e = _bmv(edge_W_sqrt_hat, b_v)

            wp = w_edge[0].unsqueeze(-1).unsqueeze(-1) if is_3d else w_edge[0].unsqueeze(-1)
            wt = w_edge[1].unsqueeze(-1).unsqueeze(-1) if is_3d else w_edge[1].unsqueeze(-1)
            eh = e_hat.unsqueeze(-1) if is_3d else e_hat
            sp_v = (sp_m.unsqueeze(-1) if is_3d else sp_m) * aniso_scale
            y_pol = y_e if d_e == 3 else y_e[:, :3]
            y_par = (y_pol * eh).sum(dim=1, keepdim=True) * eh
            y_perp = y_pol - y_par
            my_pol = sp_v * (wp * y_par + wt * y_perp) + (1.0 - sp_v) * (wp * y_pol)
            if d_e > 3:
                wr = w_edge[2].unsqueeze(-1).unsqueeze(-1) if is_3d else w_edge[2].unsqueeze(-1)
                my_e = torch.cat([my_pol, wr * y_e[:, 3:]], dim=1)
            else:
                my_e = my_pol

            z_e = _bmv(edge_W_sqrt_hat, my_e)
            c_src = _bmv(J_src.transpose(-1, -2), z_e)
            c_dst = _bmv(J_dst.transpose(-1, -2), z_e)
            out_shape = (v.shape[0], d, z_e.shape[2]) if is_3d else (v.shape[0], d)
            lap_raw = torch.zeros(out_shape, dtype=z_e.dtype, device=z_e.device)
            lap_raw = lap_raw.index_add(0, src, c_src).index_add(0, dst, -c_dst)
            lap = _bmv(D_inv_sqrt, lap_raw)
            return _bmv(P_active, (out + lap) * mask)

        return _clone_fn_with_unique_code(_sheaf_j, f"_sheaf_j_d{d}_de{d_e}_{dim_tag}_{dtype_tag}")

    def _sheaf_noj(
        v: Tensor,
        mask_2d: Tensor,
        P_active: Tensor,
        M_tilde: Tensor,
        D_inv_sqrt: Tensor,
        edge_W_sqrt_hat: Tensor,
        src: Tensor,
        dst: Tensor,
        e_hat: Tensor,
        w_edge: Tensor,
        sp_m: Tensor,
        mass_scale: Tensor,
        aniso_scale: Tensor,
    ) -> Tensor:
        mask = mask_2d.unsqueeze(-1) if is_3d else mask_2d
        v_act = _bmv(P_active, v * mask)
        out = _bmv(M_tilde, v_act) * mass_scale
        u_phys = _bmv(D_inv_sqrt, v_act)
        b_v = u_phys[src] - u_phys[dst]
        y_e = _bmv(edge_W_sqrt_hat, b_v)

        wp = w_edge[0].unsqueeze(-1).unsqueeze(-1) if is_3d else w_edge[0].unsqueeze(-1)
        wt = w_edge[1].unsqueeze(-1).unsqueeze(-1) if is_3d else w_edge[1].unsqueeze(-1)
        eh = e_hat.unsqueeze(-1) if is_3d else e_hat
        sp_v = (sp_m.unsqueeze(-1) if is_3d else sp_m) * aniso_scale
        y_pol = y_e if d_e == 3 else y_e[:, :3]
        y_par = (y_pol * eh).sum(dim=1, keepdim=True) * eh
        y_perp = y_pol - y_par
        my_pol = sp_v * (wp * y_par + wt * y_perp) + (1.0 - sp_v) * (wp * y_pol)
        if d_e > 3:
            wr = w_edge[2].unsqueeze(-1).unsqueeze(-1) if is_3d else w_edge[2].unsqueeze(-1)
            my_e = torch.cat([my_pol, wr * y_e[:, 3:]], dim=1)
        else:
            my_e = my_pol

        z_e = _bmv(edge_W_sqrt_hat, my_e)
        out_shape = (v.shape[0], d, z_e.shape[2]) if is_3d else (v.shape[0], d)
        lap_raw = torch.zeros(out_shape, dtype=z_e.dtype, device=z_e.device)
        lap_raw = lap_raw.index_add(0, src, z_e).index_add(0, dst, -z_e)
        lap = _bmv(D_inv_sqrt, lap_raw)
        return _bmv(P_active, (out + lap) * mask)

    return _clone_fn_with_unique_code(_sheaf_noj, f"_sheaf_noj_d{d}_de{d_e}_{dim_tag}_{dtype_tag}")


def _make_compiled_W_phi_kernel(d: int, is_3d: bool, dtype_tag: str):
    """Build a branch-free phi-gated smoother W kernel specialized to `(d, is_3d, dtype)`."""
    dim_tag = "3d" if is_3d else "2d"
    if d == 3:
        def _w3(
            x: Tensor,
            mask_2d: Tensor,
            P_active: Tensor,
            M_tilde: Tensor,
            Phi_blocks: Tensor,
            omega_pol: Tensor,
            omega_mass: Tensor,
        ) -> Tensor:
            mask = mask_2d.unsqueeze(-1) if is_3d else mask_2d
            x_act = _bmv(P_active, x * mask)
            w_pol = omega_pol.unsqueeze(-1).unsqueeze(-1) if is_3d else omega_pol.unsqueeze(-1)
            w_mass = omega_mass.unsqueeze(-1).unsqueeze(-1) if is_3d else omega_mass.unsqueeze(-1)
            out = (w_pol * _bmv(Phi_blocks, x_act) + w_mass * _bmv(M_tilde, x_act)) * mask
            return _bmv(P_active, out)

        return _clone_fn_with_unique_code(_w3, f"_w_d3_{dim_tag}_{dtype_tag}")

    def _w6(
        x: Tensor,
        mask_2d: Tensor,
        P_active: Tensor,
        M_tilde: Tensor,
        Phi_s: Tensor,
        omega_pol: Tensor,
        omega_rot: Tensor,
        omega_mass: Tensor,
    ) -> Tensor:
        mask = mask_2d.unsqueeze(-1) if is_3d else mask_2d
        x_act = _bmv(P_active, x * mask)
        w_pol = omega_pol.unsqueeze(-1).unsqueeze(-1) if is_3d else omega_pol.unsqueeze(-1)
        w_rot = omega_rot.unsqueeze(-1).unsqueeze(-1) if is_3d else omega_rot.unsqueeze(-1)
        w_mass = omega_mass.unsqueeze(-1).unsqueeze(-1) if is_3d else omega_mass.unsqueeze(-1)
        m_part = w_mass * _bmv(M_tilde, x_act)
        z = _bmv(Phi_s, x_act)
        z_sc = torch.cat([w_pol * z[:, :3], w_rot * z[:, 3:]], dim=1)
        p_part = _bmv(Phi_s, z_sc)
        return _bmv(P_active, (p_part + m_part) * mask)

    return _clone_fn_with_unique_code(_w6, f"_w_d{d}_{dim_tag}_{dtype_tag}")


def _get_compiled_sheaf_kernel(
    d: int, d_e: int, has_j: bool, is_3d: bool, dtype: torch.dtype, device: torch.device
):
    key = (d, d_e, has_j, is_3d, dtype, device)
    fn = _COMPILED_SHEAF_KERNELS.get(key)
    if fn is None:
        dtype_tag = str(dtype).split(".")[-1]
        dev_tag = str(device).replace(":", "_")
        raw = _make_compiled_sheaf_true_kernel(d, d_e, has_j, is_3d, f"{dtype_tag}_{dev_tag}")
        try:
            kwargs = {"dynamic": True}
            if _COMPILED_BACKEND is not None:
                kwargs["backend"] = _COMPILED_BACKEND
            fn = torch.compile(raw, **kwargs)
        except Exception:
            fn = raw
        _COMPILED_SHEAF_KERNELS[key] = fn
    return fn


def _get_compiled_W_kernel(d: int, is_3d: bool, dtype: torch.dtype, device: torch.device):
    key = (d, is_3d, dtype, device)
    fn = _COMPILED_W_KERNELS.get(key)
    if fn is None:
        dtype_tag = str(dtype).split(".")[-1]
        dev_tag = str(device).replace(":", "_")
        raw = _make_compiled_W_phi_kernel(d, is_3d, f"{dtype_tag}_{dev_tag}")
        try:
            kwargs = {"dynamic": True}
            if _COMPILED_BACKEND is not None:
                kwargs["backend"] = _COMPILED_BACKEND
            fn = torch.compile(raw, **kwargs)
        except Exception:
            fn = raw
        _COMPILED_W_KERNELS[key] = fn
    return fn


def set_compiled_kernels(
    enabled: bool = True,
    *,
    backend: Optional[str] = None,
    allow_cpu: bool = False,
) -> bool:
    """Enable or disable per-signature `torch.compile(dynamic=True)` on V-cycle sheaf/smoother kernels.

    Each static structural signature (`(d, d_e, has_j, is_3d, dtype)` for sheaf and `(d, is_3d, dtype)`
    for smoother `W`) compiles its own branch-free closure with a unique `PyCodeObject` so Dynamo
    never hits `recompile_limit`. Returns True if compiled kernels are active, False if eager.
    """
    global _USE_COMPILED_KERNELS, _COMPILED_BACKEND, _COMPILED_ALLOW_CPU
    if not enabled:
        _USE_COMPILED_KERNELS = False
        return False
    if not hasattr(torch, "compile"):
        _USE_COMPILED_KERNELS = False
        return False
    if backend != _COMPILED_BACKEND:
        _COMPILED_SHEAF_KERNELS.clear()
        _COMPILED_W_KERNELS.clear()
        _COMPILED_BACKEND = backend
    _COMPILED_ALLOW_CPU = bool(allow_cpu)
    _USE_COMPILED_KERNELS = True
    return True


def _apply_surrogate_sheaf_op(
    v: Tensor,
    level: AmgLevel,
    w_par: Tensor,
    w_perp: Tensor,
    w_rot: Tensor,
    inv_sqrt_deg: Tensor,
    use_anisotropic: bool,
    use_true_sheaf: bool,
    include_mass: bool = True,
    *,
    free_mask_f: Optional[Tensor] = None,
    edge_sp_mask: Optional[Tensor] = None,
    has_aniso_spatial: Optional[bool] = None,
) -> Tensor:
    """Apply exact symmetric normalized surrogate sheaf operator `A_hat_l(theta)` or `L_hat_l(theta)`.

    Supports both 2D `(N, d)` single-vector and 3D `(N, d, K)` Multi-RHS inputs natively.

    With Track 11 Anderson-Duffin edge tensors `W_sqrt_hat`:
        L_hat_l(theta) = D^{+1/2} delta^T W_hat^{1/2} M_e(theta) W_hat^{1/2} delta D^{+1/2}
        A_hat_l(theta) = M_tilde_l + L_hat_l(theta).
    Guarantees:
      1. Exact symmetry and positive semidefiniteness.
      2. Exact spectral bound `0 <= A_hat_l(theta) <= 2 P_active` for all `w_* in [0, 1]`.
      3. Exact `ker(L_hat_l) = D^{1/2} se(3)` rigid-body & constant scalar nullspaces.
      4. Exact O(3) equivariance including improper reflections `det(R) = -1`.
    """
    edges = level.edges
    assert level.free_mask is not None
    mask_2d = (
        free_mask_f
        if (free_mask_f is not None and free_mask_f.dtype == v.dtype)
        else level.free_mask.unsqueeze(-1).to(v.dtype)
    )
    if edges.num_edges == 0:
        mask = mask_2d.unsqueeze(-1) if v.ndim == 3 else mask_2d
        v_act = v * mask
        if level.P_active is not None:
            v_act = _bmv(level.P_active, v_act)
        if include_mass and level.M_tilde is not None:
            return _bmv(level.M_tilde, v_act)
        return torch.zeros_like(v_act)

    e_hat = edges.edge_dir
    if has_aniso_spatial is not None:
        do_aniso = use_anisotropic and has_aniso_spatial
        sp_m = edge_sp_mask if (do_aniso and edge_sp_mask is not None and edge_sp_mask.dtype == v.dtype) else None
    else:
        do_aniso = use_anisotropic
        sp_m = None

    if do_aniso and sp_m is None:
        dir_norm = (e_hat * e_hat).sum(dim=-1)
        is_spatial = _is_directional_vector_edge(level, edges, dir_norm)
        sp_m = is_spatial.unsqueeze(-1).to(v.dtype)

    if (
        _USE_COMPILED_KERNELS
        and (v.is_cuda or _COMPILED_ALLOW_CPU)
        and use_true_sheaf
        and level.P_active is not None
        and level.M_tilde is not None
        and level.D_inv_sqrt is not None
        and level.edge_W_sqrt_hat is not None
    ):
        has_j = (edges.J_src is not None) and (edges.J_dst is not None)
        is_3d = v.ndim == 3
        d_e = int(level.edge_W_sqrt_hat.shape[-1])
        sp_arg = (
            sp_m
            if sp_m is not None
            else (
                edge_sp_mask
                if (edge_sp_mask is not None and edge_sp_mask.dtype == v.dtype)
                else torch.zeros((edges.num_edges, 1), dtype=v.dtype, device=v.device)
            )
        )
        zero_s, one_s = _get_scalar_flags(v.device, v.dtype)
        mass_scale = one_s if include_mass else zero_s
        aniso_scale = one_s if do_aniso else zero_s
        w_edge = torch.stack([w_par, w_perp, w_rot], dim=0)
        v_c = v.contiguous()
        src_c = edges.src.contiguous()
        dst_c = edges.dst.contiguous()
        e_hat_c = e_hat.contiguous()
        sp_c = sp_arg.contiguous()
        fn = _get_compiled_sheaf_kernel(level.dof_dim, d_e, has_j, is_3d, v.dtype, v.device)
        if has_j:
            assert edges.J_src is not None and edges.J_dst is not None
            J_src_c = edges.J_src.contiguous()
            J_dst_c = (
                edges.J_dst.clone()
                if (edges.J_dst is edges.J_src or edges.J_dst.data_ptr() == edges.J_src.data_ptr())
                else edges.J_dst.contiguous()
            )
            return fn(
                v_c,
                mask_2d,
                level.P_active,
                level.M_tilde,
                level.D_inv_sqrt,
                level.edge_W_sqrt_hat,
                src_c,
                dst_c,
                e_hat_c,
                J_src_c,
                J_dst_c,
                w_edge,
                sp_c,
                mass_scale,
                aniso_scale,
            )
        return fn(
            v_c,
            mask_2d,
            level.P_active,
            level.M_tilde,
            level.D_inv_sqrt,
            level.edge_W_sqrt_hat,
            src_c,
            dst_c,
            e_hat_c,
            w_edge,
            sp_c,
            mass_scale,
            aniso_scale,
        )

    return _surrogate_sheaf_kernel(
        v,
        mask_2d,
        level.P_active,
        level.M_tilde,
        level.D_inv_sqrt,
        level.edge_W_sqrt_hat,
        edges.src,
        edges.dst,
        edges.stiffness,
        e_hat,
        edges.J_src,
        edges.J_dst,
        w_par,
        w_perp,
        w_rot,
        inv_sqrt_deg,
        sp_m if do_aniso else None,
        use_true_sheaf,
        include_mass,
        level.dof_dim,
    )


def _assemble_coarsest_chol(
    level: AmgLevel,
    free_idx: Tensor,
    w_par: Tensor,
    w_perp: Tensor,
    w_rot: Tensor,
    eps_L: Tensor,
    use_anisotropic: bool,
    use_true_sheaf: bool,
) -> Tensor:
    """Track 12 — Assemble exact dense coarsest matrix over FREE coarsest nodes `free_idx`
    (`A_hat_L(theta) + eps_L P_act + (I - P_act)`) and return its FP64 Cholesky factor `L_chol`.

    Assembling strictly over `free_idx` (while retaining exact `B_uu` / `B_vv` diagonal terms from
    free-to-pinned Dirichlet edges) ensures exact O(N_free^3) solves even on meshes with large
    clamped/open-top Dirichlet walls (e.g. Kirchhoff shells, Fluid Mazes, 3D Bars)!
    """
    N_L = level.num_nodes
    N_f = int(free_idx.numel())
    d_L = level.dof_dim
    edges = level.edges
    E = edges.num_edges
    assert level.D_inv_sqrt is not None and level.P_active is not None
    device = level.D_inv_sqrt.device
    dtype = torch.float64

    eye_d = torch.eye(d_L, dtype=dtype, device=device)
    P_act = level.P_active[free_idx].to(dtype)
    M_t = level.M_tilde[free_idx].to(dtype) if level.M_tilde is not None else torch.zeros_like(P_act)
    eps64 = eps_L.to(dtype)

    A_blocks = torch.zeros((N_f * N_f, d_L, d_L), dtype=dtype, device=device)
    diag_idx = torch.arange(N_f, device=device) * (N_f + 1)
    diag_init = M_t + eps64 * P_act + (eye_d.unsqueeze(0) - P_act)
    A_blocks = A_blocks.index_add(0, diag_idx, diag_init)

    if E > 0 and level.edge_W_sqrt_hat is not None:
        node_to_f = torch.full((N_L,), -1, dtype=torch.long, device=device)
        node_to_f[free_idx] = torch.arange(N_f, dtype=torch.long, device=device)
        fu = node_to_f[edges.src]
        fv = node_to_f[edges.dst]
        u_free = fu >= 0
        v_free = fv >= 0
        use_j = use_true_sheaf and (edges.J_src is not None) and (edges.J_dst is not None)
        W_sh = level.edge_W_sqrt_hat.to(dtype)
        d_e = W_sh.shape[-1]

        e_hat = edges.edge_dir.to(dtype)
        dir_norm = (e_hat * e_hat).sum(dim=-1)
        is_spatial = _is_directional_vector_edge(level, edges, dir_norm)
        wp = w_par.to(dtype)
        wt = w_perp.to(dtype)
        wr = w_rot.to(dtype)
        eye3 = torch.eye(3, dtype=dtype, device=device).unsqueeze(0)
        if use_anisotropic:
            ee_t = torch.bmm(e_hat.unsqueeze(-1), e_hat.unsqueeze(-2))
            M_pol_aniso = (wp - wt)[:, None, None] * ee_t + wt[:, None, None] * eye3
            M_pol = torch.where(is_spatial[:, None, None], M_pol_aniso, wp[:, None, None] * eye3)
        else:
            M_pol = wp[:, None, None] * eye3

        if d_e == 3:
            M_e = M_pol
        else:
            M_e = torch.zeros((E, d_e, d_e), dtype=dtype, device=device)
            M_e[:, :3, :3] = M_pol
            M_e[:, 3:6, 3:6] = wr[:, None, None] * eye3

        W_eff = torch.bmm(W_sh, torch.bmm(M_e, W_sh))
        D_inv = level.D_inv_sqrt.to(dtype)
        if use_j:
            assert edges.J_src is not None and edges.J_dst is not None
            J_wu = torch.bmm(edges.J_src.to(dtype), D_inv[edges.src])
            J_wv = torch.bmm(edges.J_dst.to(dtype), D_inv[edges.dst])
        else:
            J_wu = D_inv[edges.src]
            J_wv = D_inv[edges.dst]

        fu_s = fu.clamp_min(0)
        fv_s = fv.clamp_min(0)
        u_f = u_free.to(dtype)[:, None, None]
        v_f = v_free.to(dtype)[:, None, None]
        both_f = (u_free & v_free).to(dtype)[:, None, None]

        W_Jw_u = torch.bmm(W_eff, J_wu)
        W_Jw_v = torch.bmm(W_eff, J_wv)
        B_uu = torch.bmm(J_wu.transpose(-1, -2), W_Jw_u) * u_f
        B_vv = torch.bmm(J_wv.transpose(-1, -2), W_Jw_v) * v_f
        B_uv = -torch.bmm(J_wu.transpose(-1, -2), W_Jw_v) * both_f

        A_blocks = A_blocks.index_add(0, fu_s * N_f + fu_s, B_uu)
        A_blocks = A_blocks.index_add(0, fv_s * N_f + fv_s, B_vv)
        A_blocks = A_blocks.index_add(0, fu_s * N_f + fv_s, B_uv)
        A_blocks = A_blocks.index_add(0, fv_s * N_f + fu_s, B_uv.transpose(-1, -2))

    M_f = N_f * d_L
    A_mat = A_blocks.view(N_f, N_f, d_L, d_L).permute(0, 2, 1, 3).reshape(M_f, M_f)
    # Exact rank-1 constant-mode pinning for closed-Neumann scalar domains (nullspace_zero_mean):
    # pins ker(L_hat) = span(D^{1/2} 1) to eigenvalue 1.0 without altering ANY physical zero-mean mode!
    if level.nullspace_zero_mean is not None and level.fiber_kind is not None and level.D_sqrt is not None:
        zm_f = level.nullspace_zero_mean[free_idx] & (level.fiber_kind[free_idx] == FIBER_SCALAR_FIELD)
        if bool(zm_f.any().item()) and float(M_t[zm_f, 0, 0].abs().max().item()) < 1e-8:
            zm_nodes = free_idx[zm_f]
            zm_lanes = torch.nonzero(zm_f, as_tuple=False).squeeze(-1) * d_L
            v_vals = level.D_sqrt[zm_nodes, 0, 0].to(dtype)
            v_norm = torch.linalg.norm(v_vals)
            if float(v_norm.item()) > 1e-12:
                v_zm = torch.zeros((M_f, 1), dtype=dtype, device=device)
                v_zm[zm_lanes, 0] = v_vals / v_norm
                A_mat = A_mat + v_zm @ v_zm.T
    A_mat = 0.5 * (A_mat + A_mat.T)
    L_chol, info = torch.linalg.cholesky_ex(A_mat)
    if int(info.item()) != 0:
        eye_m = torch.eye(M_f, dtype=dtype, device=device)
        for jitter in (1e-6, 1e-4, 1e-2):
            L_chol, info = torch.linalg.cholesky_ex(A_mat + jitter * eye_m)
            if int(info.item()) == 0:
                break
        else:
            L_chol = torch.linalg.cholesky(A_mat + 1e-1 * eye_m)
    return L_chol


def _assemble_coarsest_chol_batched(
    level: AmgLevel,
    w_par: Tensor,
    w_perp: Tensor,
    w_rot: Tensor,
    eps_L: Tensor,
    use_anisotropic: bool,
    use_true_sheaf: bool,
) -> Optional[tuple[Tensor, Tensor, Tensor, int]]:
    """Vectorized batched FP64 coarsest Cholesky assembly across B disjoint sub-graphs in ONE pass.

    Returns `(L_chol_B, flat_free_idx, flat_slot_idx, N_f_max)` where `L_chol_B` has shape
    `(B, N_f_max * d_L, N_f_max * d_L)` and padded slots >= N_f_b carry exact identity `I_{d_L}`.
    Returns None if `N_f_max == 0` or `N_f_max * d_L > 96`.
    """
    assert (
        level.batch_node_counts is not None
        and level.batch_node_offsets is not None
        and level.batch_graph_id is not None
        and level.free_mask is not None
        and level.D_inv_sqrt is not None
        and level.P_active is not None
    )
    B = len(level.batch_node_counts)
    offsets = level.batch_node_offsets
    d_L = level.dof_dim
    N_L = level.num_nodes
    device = level.D_inv_sqrt.device
    dtype = torch.float64

    cached_bf = level._cached_batched_free
    if cached_bf is not None and cached_bf[0].device == device:
        flat_free_idx, flat_slot_idx, N_f_max, free_lists, any_zm = cached_bf
    else:
        free_lists = []
        n_f_list: list[int] = []
        for b in range(B):
            s, e = offsets[b], offsets[b + 1]
            fb = torch.nonzero(level.free_mask[s:e], as_tuple=False).squeeze(-1) + s
            free_lists.append(fb)
            n_f_list.append(int(fb.numel()))

        N_f_max = max(n_f_list) if n_f_list else 0
        if N_f_max == 0:
            return None
        flat_free_idx = torch.cat(free_lists, dim=0)
        slot_lists = [
            torch.arange(n_f, dtype=torch.long, device=device) + b * N_f_max
            for b, n_f in enumerate(n_f_list)
            if n_f > 0
        ]
        flat_slot_idx = torch.cat(slot_lists, dim=0)
        any_zm = bool(
            level.nullspace_zero_mean is not None
            and level.fiber_kind is not None
            and level.D_sqrt is not None
            and bool(
                (level.nullspace_zero_mean[flat_free_idx] & (level.fiber_kind[flat_free_idx] == FIBER_SCALAR_FIELD))
                .any()
                .item()
            )
        )
        level._cached_batched_free = (flat_free_idx, flat_slot_idx, N_f_max, free_lists, any_zm)

    M_max = N_f_max * d_L
    if N_f_max == 0 or M_max > 96:
        return None

    eye_d = torch.eye(d_L, dtype=dtype, device=device)
    A_blocks = torch.zeros((B * N_f_max * N_f_max, d_L, d_L), dtype=dtype, device=device)

    # Initialize ALL diagonal slots across B * N_f_max to identity I_{d_L}, then overwrite active free slots
    b_ids_all = torch.arange(B, dtype=torch.long, device=device).repeat_interleave(N_f_max)
    loc_all = torch.arange(N_f_max, dtype=torch.long, device=device).repeat(B)
    all_diag_flat = b_ids_all * (N_f_max * N_f_max) + loc_all * (N_f_max + 1)
    A_blocks[all_diag_flat] = eye_d

    P_act = level.P_active[flat_free_idx].to(dtype)
    M_t = level.M_tilde[flat_free_idx].to(dtype) if level.M_tilde is not None else torch.zeros_like(P_act)
    eps64 = eps_L.to(dtype)
    diag_active = M_t + eps64 * P_act + (eye_d.unsqueeze(0) - P_act)

    act_b = flat_slot_idx // N_f_max
    act_loc = flat_slot_idx % N_f_max
    act_diag_flat = act_b * (N_f_max * N_f_max) + act_loc * (N_f_max + 1)
    A_blocks = A_blocks.index_copy(0, act_diag_flat, diag_active)

    edges = level.edges
    E = edges.num_edges
    if E > 0 and level.edge_W_sqrt_hat is not None:
        node_to_loc = torch.full((N_L,), -1, dtype=torch.long, device=device)
        node_to_loc[flat_free_idx] = act_loc
        fu = node_to_loc[edges.src]
        fv = node_to_loc[edges.dst]
        u_free = fu >= 0
        v_free = fv >= 0
        g_e = level.batch_graph_id[edges.src]

        use_j = use_true_sheaf and (edges.J_src is not None) and (edges.J_dst is not None)
        W_sh = level.edge_W_sqrt_hat.to(dtype)
        d_e = W_sh.shape[-1]

        e_hat = edges.edge_dir.to(dtype)
        dir_norm = (e_hat * e_hat).sum(dim=-1)
        is_spatial = _is_directional_vector_edge(level, edges, dir_norm)
        wp = w_par.to(dtype)
        wt = w_perp.to(dtype)
        wr = w_rot.to(dtype)
        eye3 = torch.eye(3, dtype=dtype, device=device).unsqueeze(0)
        if use_anisotropic:
            ee_t = torch.bmm(e_hat.unsqueeze(-1), e_hat.unsqueeze(-2))
            M_pol_aniso = (wp - wt)[:, None, None] * ee_t + wt[:, None, None] * eye3
            M_pol = torch.where(is_spatial[:, None, None], M_pol_aniso, wp[:, None, None] * eye3)
        else:
            M_pol = wp[:, None, None] * eye3

        if d_e == 3:
            M_e = M_pol
        else:
            M_e = torch.zeros((E, d_e, d_e), dtype=dtype, device=device)
            M_e[:, :3, :3] = M_pol
            M_e[:, 3:6, 3:6] = wr[:, None, None] * eye3

        W_eff = torch.bmm(W_sh, torch.bmm(M_e, W_sh))
        D_inv = level.D_inv_sqrt.to(dtype)
        if use_j:
            assert edges.J_src is not None and edges.J_dst is not None
            J_wu = torch.bmm(edges.J_src.to(dtype), D_inv[edges.src])
            J_wv = torch.bmm(edges.J_dst.to(dtype), D_inv[edges.dst])
        else:
            J_wu = D_inv[edges.src]
            J_wv = D_inv[edges.dst]

        fu_s = fu.clamp_min(0)
        fv_s = fv.clamp_min(0)
        u_f = u_free.to(dtype)[:, None, None]
        v_f = v_free.to(dtype)[:, None, None]
        both_f = (u_free & v_free).to(dtype)[:, None, None]

        W_Jw_u = torch.bmm(W_eff, J_wu)
        W_Jw_v = torch.bmm(W_eff, J_wv)
        B_uu = torch.bmm(J_wu.transpose(-1, -2), W_Jw_u) * u_f
        B_vv = torch.bmm(J_wv.transpose(-1, -2), W_Jw_v) * v_f
        B_uv = -torch.bmm(J_wu.transpose(-1, -2), W_Jw_v) * both_f

        stride = N_f_max * N_f_max
        g_off = g_e * stride
        A_blocks = A_blocks.index_add(0, g_off + fu_s * N_f_max + fu_s, B_uu)
        A_blocks = A_blocks.index_add(0, g_off + fv_s * N_f_max + fv_s, B_vv)
        A_blocks = A_blocks.index_add(0, g_off + fu_s * N_f_max + fv_s, B_uv)
        A_blocks = A_blocks.index_add(0, g_off + fv_s * N_f_max + fu_s, B_uv.transpose(-1, -2))

    A_batch = A_blocks.view(B, N_f_max, N_f_max, d_L, d_L).permute(0, 1, 3, 2, 4).reshape(B, M_max, M_max)

    # Per-graph closed-Neumann rank-1 pinning if any sub-graph carries nullspace_zero_mean
    if any_zm:
        assert level.nullspace_zero_mean is not None and level.fiber_kind is not None and level.D_sqrt is not None
        A_list = list(A_batch.unbind(0))
        for b, fb in enumerate(free_lists):
            if fb.numel() == 0:
                continue
            zm_b = level.nullspace_zero_mean[fb] & (level.fiber_kind[fb] == FIBER_SCALAR_FIELD)
            if bool(zm_b.any().item()):
                M_tb = (
                    level.M_tilde[fb].to(dtype)
                    if level.M_tilde is not None
                    else torch.zeros((fb.numel(), d_L, d_L), dtype=dtype, device=device)
                )
                if float(M_tb[zm_b, 0, 0].abs().max().item()) < 1e-8:
                    zm_nodes = fb[zm_b]
                    zm_lanes = torch.nonzero(zm_b, as_tuple=False).squeeze(-1) * d_L
                    v_vals = level.D_sqrt[zm_nodes, 0, 0].to(dtype)
                    v_norm = torch.linalg.norm(v_vals)
                    if float(v_norm.item()) > 1e-12:
                        v_zm = torch.zeros((M_max, 1), dtype=dtype, device=device)
                        v_zm[zm_lanes, 0] = v_vals / v_norm
                        A_list[b] = A_list[b] + v_zm @ v_zm.T
        A_batch = torch.stack(A_list, dim=0)

    A_batch = 0.5 * (A_batch + A_batch.transpose(-1, -2))
    L_chol, info = torch.linalg.cholesky_ex(A_batch)
    if bool((info != 0).any().item()):
        eye_m = torch.eye(M_max, dtype=dtype, device=device).unsqueeze(0)
        for jitter in (1e-6, 1e-4, 1e-2):
            L_chol, info = torch.linalg.cholesky_ex(A_batch + jitter * eye_m)
            if not bool((info != 0).any().item()):
                break
        else:
            L_chol = torch.linalg.cholesky(A_batch + 1e-1 * eye_m)
    return L_chol, flat_free_idx, flat_slot_idx, N_f_max


class GeodeLinearOperator:
    """Frozen, strictly residual-free, exact global SPD Adaptive-RG Galerkin V-Cycle operator.

    Theorem (exact unconditional global SPD):
      At every level l = 0..L-1 with 0 <= A_hat_l <= 2 P_active and omega_min P_active <= W_l <= omega_max P_active
      (0 < omega_min <= omega_max < 1):
        B_l = (2 W_l - W_l A_hat_l W_l)
            + gamma_l (I - W_l A_hat_l) P_tilde_l B_{l+1} P_tilde_l^T (I - A_hat_l W_l)
      satisfies B_l = B_l^T >= 2 * omega_min * (1 - omega_max) P_active > 0 unconditionally
      for ALL finite neural weights theta, ANY hierarchy depth L, and ANY 1/3/6-DOF mixed sheaf!
    """

    def __init__(
        self,
        solver: "GeodeSolver",
        graph: SheafGraph,
        D_inv_sqrt: Tensor,
        R6_inv_sqrt: Optional[Tensor],
        caches: list[_LevelOperatorCache],
        gauge_map: Optional[SheafGaugeMap] = None,
    ) -> None:
        self.solver = solver
        self.graph = graph
        self.D_inv_sqrt = D_inv_sqrt
        self.R6_inv_sqrt = R6_inv_sqrt
        self.caches = caches
        self.gauge_map = gauge_map
        zm = graph.nullspace_zero_mean
        self._zm_gid: Optional[Tensor] = None
        self._zm_inv_cnt: Optional[Tensor] = None
        self._zm_num_graphs: int = 1
        if zm is not None:
            idx = torch.nonzero(zm & graph.free_mask, as_tuple=False).squeeze(-1)
            self._active_zm_idx: Optional[Tensor] = idx if idx.numel() > 0 else None
            lvl0 = caches[0].level
            if (
                self._active_zm_idx is not None
                and lvl0.batch_graph_id is not None
                and lvl0.batch_node_counts is not None
                and len(lvl0.batch_node_counts) > 1
            ):
                B = len(lvl0.batch_node_counts)
                ext_gid = (
                    lvl0.batch_graph_id[gauge_map.ext_to_gauge]
                    if (gauge_map is not None and not gauge_map.is_native_6dof)
                    else lvl0.batch_graph_id
                )
                zm_gid = ext_gid[self._active_zm_idx]
                cnt = torch.zeros(B, dtype=D_inv_sqrt.dtype, device=D_inv_sqrt.device)
                cnt.index_add_(0, zm_gid, torch.ones(zm_gid.numel(), dtype=D_inv_sqrt.dtype, device=D_inv_sqrt.device))
                self._zm_gid = zm_gid
                self._zm_inv_cnt = torch.where(cnt > 0.5, 1.0 / cnt.clamp_min(1.0), torch.zeros_like(cnt))
                self._zm_num_graphs = B
        else:
            self._active_zm_idx = None

    def apply_whitened(self, v_tilde: Tensor) -> Tensor:
        if (
            self.gauge_map is not None
            and (not self.gauge_map.is_native_6dof)
            and v_tilde.shape[1] == 3
            and v_tilde.shape[0] == self.gauge_map.num_ext_nodes
        ):
            return self.gauge_map.unpack(self._apply_root(self.gauge_map.pack(v_tilde)))
        return self._apply_root(v_tilde)

    @staticmethod
    def _bmv(A: Tensor, x: Tensor) -> Tensor:
        if x.ndim == 3:
            return torch.bmm(A, x)
        return torch.bmm(A, x.unsqueeze(-1)).squeeze(-1)

    @staticmethod
    def _free_mask(cache: _LevelOperatorCache, x: Tensor) -> Tensor:
        if cache.free_mask_f is not None and cache.free_mask_f.dtype == x.dtype:
            m = cache.free_mask_f
        else:
            assert cache.level.free_mask is not None
            m = cache.level.free_mask.unsqueeze(-1).to(x.dtype)
        return m.unsqueeze(-1) if x.ndim == 3 else m

    def _apply_W(self, cache: _LevelOperatorCache, x: Tensor) -> Tensor:
        """Apply exact symmetric commuting smoother W_l in [omega_min P_act, omega_max P_act]."""
        if cache.W_mat is not None and cache.W_mat.dtype == x.dtype:
            return self._bmv(cache.W_mat, x)
        lvl = cache.level
        cfg = self.solver.cfg
        mask_2d = (
            cache.free_mask_f
            if (cache.free_mask_f is not None and cache.free_mask_f.dtype == x.dtype)
            else lvl.free_mask.unsqueeze(-1).to(x.dtype)
        )
        use_phi = cfg.use_phi_gating and (lvl.M_tilde is not None) and (lvl.Phi_blocks is not None)
        if (
            _USE_COMPILED_KERNELS
            and (x.is_cuda or _COMPILED_ALLOW_CPU)
            and use_phi
            and lvl.P_active is not None
            and lvl.M_tilde is not None
            and lvl.Phi_blocks is not None
        ):
            fn = _get_compiled_W_kernel(lvl.dof_dim, x.ndim == 3, x.dtype, x.device)
            x_c = x.contiguous()
            if lvl.dof_dim == 3:
                return fn(
                    x_c,
                    mask_2d,
                    lvl.P_active,
                    lvl.M_tilde,
                    lvl.Phi_blocks,
                    cache.omega_pol,
                    cache.omega_mass,
                )
            Phi_s = lvl.Phi_sqrt if lvl.Phi_sqrt is not None else lvl.Phi_blocks
            return fn(
                x_c,
                mask_2d,
                lvl.P_active,
                lvl.M_tilde,
                Phi_s,
                cache.omega_pol,
                cache.omega_rot,
                cache.omega_mass,
            )
        return _apply_W_kernel(
            x,
            mask_2d,
            lvl.P_active,
            lvl.M_tilde,
            lvl.Phi_blocks,
            lvl.Phi_sqrt,
            cache.omega_pol,
            cache.omega_rot,
            cache.omega_mass,
            use_phi,
            lvl.dof_dim,
        )

    def _apply_S0(self, cache0: _LevelOperatorCache, x: Tensor) -> Tensor:
        """Apply Level-0 symmetric positive-definite outer congruence S_0 on range(P_active)."""
        if cache0.S0_mat is not None and cache0.S0_mat.dtype == x.dtype:
            return self._bmv(cache0.S0_mat, x)
        lvl0 = cache0.level
        is_3d = x.ndim == 3
        mask = self._free_mask(cache0, x)
        x_act = x * mask
        if lvl0.P_active is not None:
            x_act = self._bmv(lvl0.P_active, x_act)
        s_pol = cache0.scale_pol.unsqueeze(-1).unsqueeze(-1) if is_3d else cache0.scale_pol.unsqueeze(-1)
        if lvl0.dof_dim == 6:
            s_rot = cache0.scale_rot.unsqueeze(-1).unsqueeze(-1) if is_3d else cache0.scale_rot.unsqueeze(-1)
            out = torch.cat([s_pol * x_act[:, :3], s_rot * x_act[:, 3:]], dim=1)
        else:
            out = s_pol * x_act
        out = out * mask
        if lvl0.P_active is not None:
            out = self._bmv(lvl0.P_active, out)
        return out

    def _apply_A_hat(self, cache: _LevelOperatorCache, x: Tensor) -> Tensor:
        if cache.A_diag is not None and cache.A_diag.dtype == x.dtype:
            out = self._bmv(cache.A_diag, x)
            if cache.A_off_2e is not None and cache.src_2e is not None and cache.dst_2e is not None:
                out = out.index_add(0, cache.src_2e, self._bmv(cache.A_off_2e, x[cache.dst_2e]))
            return out
        cfg = self.solver.cfg
        return _apply_surrogate_sheaf_op(
            x,
            cache.level,
            cache.edge_w_par,
            cache.edge_w_perp,
            cache.edge_w_rot,
            cache.inv_sqrt_deg,
            cfg.use_anisotropic_edge,
            cfg.use_true_sheaf,
            include_mass=True,
            free_mask_f=cache.free_mask_f,
            edge_sp_mask=cache.edge_sp_mask,
            has_aniso_spatial=cache.has_aniso_spatial,
        )

    def _apply_prol_smoother(self, cache: _LevelOperatorCache, x: Tensor) -> Tensor:
        """Gamblet learned symmetric smoothed prolongator factor S_{prol,l} = P_act - L_hat(w_prol)."""
        if cache.P_diag is not None and cache.P_diag.dtype == x.dtype:
            out = self._bmv(cache.P_diag, x)
            if cache.P_off_2e is not None and cache.src_2e is not None and cache.dst_2e is not None:
                out = out.index_add(0, cache.src_2e, self._bmv(cache.P_off_2e, x[cache.dst_2e]))
            return out
        lvl = cache.level
        mask = self._free_mask(cache, x)
        x_act = x * mask
        if lvl.P_active is not None:
            x_act = self._bmv(lvl.P_active, x_act)
        if lvl.edges.num_edges == 0:
            return x_act
        lap = _apply_surrogate_sheaf_op(
            x_act,
            lvl,
            cache.edge_w_prol,
            cache.edge_w_prol,
            cache.edge_w_prol,
            cache.inv_sqrt_deg,
            use_anisotropic=False,
            use_true_sheaf=self.solver.cfg.use_true_sheaf,
            include_mass=False,
            free_mask_f=cache.free_mask_f,
            edge_sp_mask=cache.edge_sp_mask,
            has_aniso_spatial=False,
        )
        out = (x_act - lap) * mask
        if lvl.P_active is not None:
            out = self._bmv(lvl.P_active, out)
        return out

    def _apply_coarsest_poly(self, cache: _LevelOperatorCache, v_act: Tensor) -> Tensor:
        """Fallback SPD polynomial solver when coarsest Cholesky is disabled or N_L * d_L > 96."""
        cfg = self.solver.cfg
        lvl = cache.level
        poly_logits = self.solver.coarse_poly_logits
        if (
            poly_logits is None
            or poly_logits.numel() == 0
            or lvl.edges.num_edges == 0
        ):
            x1 = self._apply_W(cache, v_act)
            return x1 + self._apply_W(cache, v_act - self._apply_A_hat(cache, x1))

        # Exact symmetric SPD polynomial in S = P_act - 0.45 * A_hat (eigenvalues in [0.10, 1.0]):
        #   B_poly = W + sum_{m=1..M} alpha_m S^m W S^m > 0
        alphas = F.softplus(poly_logits)
        M = alphas.numel()
        def _apply_S(u: Tensor) -> Tensor:
            return u - 0.45 * self._apply_A_hat(cache, u)

        us: list[Tensor] = []
        u_cur = v_act
        for _ in range(M):
            u_cur = _apply_S(u_cur)
            us.append(u_cur)
        w_acc = torch.zeros_like(v_act)
        for m in range(M - 1, -1, -1):
            w_acc = _apply_S(w_acc + alphas[m] * self._apply_W(cache, us[m]))
        return self._apply_W(cache, v_act) + w_acc

    def _apply_coarsest_chol(self, cache: _LevelOperatorCache, v_act: Tensor, mask: Tensor) -> Tensor:
        assert cache.coarsest_chol is not None
        lvl = cache.level
        is_3d = v_act.ndim == 3
        K = v_act.shape[2] if is_3d else 1
        if cache.coarsest_chol.ndim == 3:
            assert cache.coarsest_free_idx is not None and cache.coarsest_batch_slot is not None
            B = cache.coarsest_chol.shape[0]
            N_f_max = cache.coarsest_batch_nf_max
            f_idx = cache.coarsest_free_idx
            slot_idx = cache.coarsest_batch_slot
            v_f = v_act[f_idx].to(torch.float64)
            if not is_3d:
                v_f = v_f.unsqueeze(-1)
            v_pad = torch.zeros((B * N_f_max, lvl.dof_dim, K), dtype=torch.float64, device=v_act.device)
            v_pad = v_pad.index_copy(0, slot_idx, v_f)
            sol_pad = _cholesky_solve_safe(
                v_pad.reshape(B, N_f_max * lvl.dof_dim, K), cache.coarsest_chol
            ).reshape(B * N_f_max, lvl.dof_dim, K)
            sol_f = sol_pad[slot_idx].to(v_act.dtype)
            if not is_3d:
                sol_f = sol_f.squeeze(-1)
            sol = torch.zeros_like(v_act)
            sol = sol.index_copy(0, f_idx, sol_f)
        elif cache.coarsest_free_idx is not None:
            f_idx = cache.coarsest_free_idx
            v64 = v_act[f_idx].to(torch.float64).reshape(-1, K)
            sol_f = _cholesky_solve_safe(v64, cache.coarsest_chol)
            sol_f = sol_f.reshape(-1, lvl.dof_dim, K) if is_3d else sol_f.reshape(-1, lvl.dof_dim)
            sol = torch.zeros_like(v_act)
            sol = sol.index_copy(0, f_idx, sol_f.to(v_act.dtype))
        else:
            v64 = v_act.to(torch.float64).reshape(-1, K)
            sol = _cholesky_solve_safe(v64, cache.coarsest_chol).reshape_as(v_act).to(v_act.dtype)
        out = sol * mask
        if lvl.P_active is not None:
            out = self._bmv(lvl.P_active, out)
        return out

    @staticmethod
    def _scale_coarse_gain(cg: Tensor, u: Tensor) -> Tensor:
        if cg.ndim == 1:
            return (cg.unsqueeze(-1).unsqueeze(-1) if u.ndim == 3 else cg.unsqueeze(-1)) * u
        return cg * u

    def _apply_vcycle_level(self, lvl_idx: int, v: Tensor) -> Tensor:
        """Exact SPD Symmetric Multiplicative V-Cycle on A_hat_l (Track 12)."""
        cache = self.caches[lvl_idx]
        cfg = self.solver.cfg
        lvl = cache.level
        use_fused = cache.P_act_free is not None and cache.P_act_free.dtype == v.dtype
        if use_fused:
            assert cache.P_act_free is not None
            v_act = self._bmv(cache.P_act_free, v)
        else:
            mask = self._free_mask(cache, v)
            v_act = v * mask
            if lvl.P_active is not None:
                v_act = self._bmv(lvl.P_active, v_act)

        is_coarsest = (lvl_idx == len(self.caches) - 1) or (not cfg.use_multigrid)
        if is_coarsest:
            if cache.coarsest_chol is not None:
                mask = self._free_mask(cache, v)
                return self._apply_coarsest_chol(cache, v_act, mask)
            if cfg.use_multigrid and lvl_idx > 0:
                return self._apply_coarsest_poly(cache, v_act)
            # 1-level smoother: (2 W - W A_hat W) v_act > 0
            x1 = self._apply_W(cache, v_act)
            r1 = v_act - self._apply_A_hat(cache, x1)
            out = x1 + self._apply_W(cache, r1)
            if not use_fused:
                mask = self._free_mask(cache, v)
                out = out * mask
                if lvl.P_active is not None:
                    out = self._bmv(lvl.P_active, out)
            return out

        # Pre-smooth: x1 = W_l v
        x1 = self._apply_W(cache, v_act)
        # Fine residual: r1 = v - A_hat_l x1
        r1 = v_act - self._apply_A_hat(cache, x1)

        # Coarse-grid correction: c_l = gamma_l P_tilde_l B_{l+1} P_tilde_l^T r1
        next_lvl = self.caches[lvl_idx + 1].level
        smoothed_p = cfg.use_smoothed_prolongation and lvl.edges.num_edges > 0
        if smoothed_p:
            r1_s = self._apply_prol_smoother(cache, r1)
            v_c = restrict_vec(r1_s, next_lvl)
            u_c = self._apply_vcycle_level(lvl_idx + 1, v_c)
            c_l = self._scale_coarse_gain(
                cache.coarse_gain, self._apply_prol_smoother(cache, prolongate_vec(u_c, next_lvl))
            )
        else:
            v_c = restrict_vec(r1, next_lvl)
            u_c = self._apply_vcycle_level(lvl_idx + 1, v_c)
            c_l = self._scale_coarse_gain(cache.coarse_gain, prolongate_vec(u_c, next_lvl))

        # Post-smooth: x_out = x1 + c_l + W_l (r1 - A_hat_l c_l)
        r2 = r1 - self._apply_A_hat(cache, c_l)
        out = x1 + c_l + self._apply_W(cache, r2)
        if use_fused:
            if not smoothed_p:
                assert cache.P_act_free is not None
                out = self._bmv(cache.P_act_free, out)
        else:
            mask = self._free_mask(cache, v)
            out = out * mask
            if lvl.P_active is not None:
                out = self._bmv(lvl.P_active, out)
        return out

    def _apply_additive_level(self, lvl_idx: int, v: Tensor) -> Tensor:
        """Track 12 ablation fallback: symmetric additive BPX multilevel preconditioner."""
        cache = self.caches[lvl_idx]
        cfg = self.solver.cfg
        lvl = cache.level
        mask = self._free_mask(cache, v)
        v_act = v * mask
        if lvl.P_active is not None:
            v_act = self._bmv(lvl.P_active, v_act)

        is_coarsest = (lvl_idx == len(self.caches) - 1) or (not cfg.use_multigrid)
        if is_coarsest:
            if cache.coarsest_chol is not None:
                return self._apply_coarsest_chol(cache, v_act, mask)
            return self._apply_coarsest_poly(cache, v_act)

        # Symmetric additive BPX: W_l + S_l (W_l + gamma P_tilde B_{l+1} P_tilde^T) S_l
        diag_part = self._apply_W(cache, v_act)
        sv = v_act - _apply_surrogate_sheaf_op(
            v_act,
            lvl,
            cache.edge_w_par,
            cache.edge_w_perp,
            cache.edge_w_rot,
            cache.inv_sqrt_deg,
            cfg.use_anisotropic_edge,
            cfg.use_true_sheaf,
            include_mass=False,
            free_mask_f=cache.free_mask_f,
            edge_sp_mask=cache.edge_sp_mask,
            has_aniso_spatial=cache.has_aniso_spatial,
        )
        mid = self._apply_W(cache, sv)
        next_lvl = self.caches[lvl_idx + 1].level
        if cfg.use_smoothed_prolongation and lvl.edges.num_edges > 0:
            v_c = restrict_vec(self._apply_prol_smoother(cache, sv), next_lvl)
            u_c = self._apply_additive_level(lvl_idx + 1, v_c)
            u_p = self._apply_prol_smoother(cache, prolongate_vec(u_c, next_lvl))
        else:
            v_c = restrict_vec(sv, next_lvl)
            u_c = self._apply_additive_level(lvl_idx + 1, v_c)
            u_p = prolongate_vec(u_c, next_lvl)
        mid = mid + self._scale_coarse_gain(cache.coarse_gain, u_p)
        smooth_part = mid - _apply_surrogate_sheaf_op(
            mid,
            lvl,
            cache.edge_w_par,
            cache.edge_w_perp,
            cache.edge_w_rot,
            cache.inv_sqrt_deg,
            cfg.use_anisotropic_edge,
            cfg.use_true_sheaf,
            include_mass=False,
            free_mask_f=cache.free_mask_f,
            edge_sp_mask=cache.edge_sp_mask,
            has_aniso_spatial=cache.has_aniso_spatial,
        )
        out = (diag_part + smooth_part) * mask
        if lvl.P_active is not None:
            out = self._bmv(lvl.P_active, out)
        return out

    def _apply_root(self, v: Tensor) -> Tensor:
        """Apply Level-0 symmetric congruence S_0 B_0 S_0."""
        cache0 = self.caches[0]
        v_s = self._apply_S0(cache0, v)
        if self.solver.cfg.use_multiplicative_vcycle:
            z_s = self._apply_vcycle_level(0, v_s)
        else:
            z_s = self._apply_additive_level(0, v_s)
        return self._apply_S0(cache0, z_s)

    def _project_zero_mean(self, x: Tensor) -> Tensor:
        """Exact orthogonal projector onto zero-mean subspace for closed Grade-0 fluid domains."""
        idx = self._active_zm_idx
        if idx is None:
            return x
        out = x.clone()
        vals = out[idx, 0]
        if self._zm_gid is not None and self._zm_inv_cnt is not None and self._zm_num_graphs > 1:
            sums = torch.zeros((self._zm_num_graphs,) + vals.shape[1:], dtype=vals.dtype, device=vals.device)
            sums.index_add_(0, self._zm_gid, vals)
            inv_c = self._zm_inv_cnt.to(vals.dtype)
            if vals.ndim > 1:
                inv_c = inv_c.unsqueeze(-1)
            means = sums * inv_c
            out[idx, 0] = vals - means[self._zm_gid]
        else:
            out[idx, 0] = vals - vals.mean(dim=0, keepdim=True)
        return out

    def whiten_grad(self, r_phys: Tensor) -> Tensor:
        """Map physical force `(N_ext, 3|6[, K])` -> operator whitened gauge space `D_g^{-1/2} E r`."""
        if self.gauge_map is not None and self.gauge_map.matches_external(r_phys):
            r_g = self.gauge_map.pack_force(r_phys)
            lvl0 = self.caches[0].level
            assert lvl0.D_inv_sqrt is not None
            return self._bmv(lvl0.D_inv_sqrt, r_g)
        return self.graph.whiten_grad(r_phys, self.D_inv_sqrt, self.R6_inv_sqrt)

    def unwhiten_disp(self, z_tilde: Tensor) -> Tensor:
        """Exact adjoint map from operator whitened gauge space -> physical displacement `E^T D_g^{-1/2} z`."""
        if self.gauge_map is not None and z_tilde.shape[1] == 6 and z_tilde.shape[0] == self.gauge_map.num_gauge_nodes:
            lvl0 = self.caches[0].level
            assert lvl0.D_inv_sqrt is not None
            z_g = self._bmv(lvl0.D_inv_sqrt, z_tilde)
            return self.gauge_map.unpack_disp(z_g)
        return self.graph.unwhiten_disp(z_tilde, self.D_inv_sqrt, self.R6_inv_sqrt)

    def apply_physical(self, r_phys: Tensor) -> Tensor:
        """Apply exact physical SPD preconditioner z = Pi_0 E^T D_g^{-1/2} P_theta(D_g^{-1/2} E Pi_0 r)."""
        r_proj = self._project_zero_mean(r_phys)
        r_tilde = self.whiten_grad(r_proj)
        z_tilde = self._apply_root(r_tilde)
        z_phys = self.unwhiten_disp(z_tilde)
        return self._project_zero_mean(z_phys)


class GeodeSaddlePointOperator:
    """Track 9 — Exact Elman–Silvester–Wathen / Port-Hamiltonian 2-Block SPD Saddle-Point Preconditioner.

    Shares ONE residual-free GEODE 0002 parameter set theta across primal (`P_A ≈ A^{-1}`) and dual
    Schur-complement (`P_S ≈ (C + B diag(A)^{-1} B^T)^{-1}`) SPD operators for Preconditioned MINRES.
    """

    def __init__(self, op_primal: GeodeLinearOperator, op_dual: GeodeLinearOperator) -> None:
        self.op_primal = op_primal
        self.op_dual = op_dual
        self.op_A = op_primal
        self.op_S = op_dual

    def apply_block_spd(self, r_primal: Tensor, r_dual: Tensor) -> tuple[Tensor, Tensor]:
        return self.op_primal.apply_physical(r_primal), self.op_dual.apply_physical(r_dual)

    def apply_physical(self, r_primal: Tensor, r_dual: Tensor) -> tuple[Tensor, Tensor]:
        return self.apply_block_spd(r_primal, r_dual)


class GeodeSolver(nn.Module):
    """GEODE 0002 unified 4D Gauge-Equivariant Anisotropic-Sheaf Galerkin V-Cycle Neural Operator."""

    def __init__(self, cfg: Optional[GeodeConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or GeodeConfig.core()
        hn = self.cfg.hidden_node
        he = self.cfg.hidden_edge
        dm = self.cfg.mem_dim if (self.cfg.use_scalar_memory and self.cfg.use_momentum_head) else 0

        # Track 11/13: Residual-free, symmetric, O(3)-invariant 4-channel EdgeMLP (15 -> he -> he -> 4)
        self.edge_mlp = nn.Sequential(
            nn.Linear(GEODE_EDGE_SCALARS, he),
            nn.SiLU(),
            nn.Linear(he, he),
            nn.SiLU(),
            nn.Linear(he, GEODE_EDGE_OUT_CHANNELS),
        )

        # Track 12/13: Residual-free multiscale Wilsonian RG NodeMLP (15 -> hn -> hn)
        self.node_enc = nn.Sequential(
            nn.Linear(GEODE_NODE_SCALARS, hn),
            nn.SiLU(),
            nn.Linear(hn, hn),
            nn.SiLU(),
        )
        # Head 1 (SPD V-Cycle): (omega_pol, omega_rot, omega_mass, scale_pol, scale_rot)
        self.spd_head = nn.Linear(hn, GEODE_SPD_OUT_CHANNELS)

        # Track 12: Learned coarsest-level Tikhonov regularization logit (for Neumann/free-floating safety)
        self.coarsest_reg_logit = nn.Parameter(torch.tensor([-4.5], dtype=torch.float32))

        # Track 8/12: Residual-free Continuous RG Coarse-Gain MLP (4 -> 8 -> 1, 49 params)
        if self.cfg.use_multigrid and self.cfg.use_continuous_rg_gain:
            self.rg_gain_mlp: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(GEODE_RG_GAIN_SCALARS, GEODE_RG_GAIN_HIDDEN),
                nn.SiLU(),
                nn.Linear(GEODE_RG_GAIN_HIDDEN, 1),
            )
            self.coarse_gain_logits: Optional[nn.Parameter] = None
        elif self.cfg.use_multigrid:
            self.rg_gain_mlp = None
            n_coarse_gains = max(self.cfg.max_levels - 1, self.cfg.num_levels - 1, 1)
            self.coarse_gain_logits = nn.Parameter(torch.zeros(n_coarse_gains))
        else:
            self.rg_gain_mlp = None
            self.coarse_gain_logits = None

        # Fallback polynomial coefficients (used only when coarsest direct solve is disabled or N_L * d_L > 96)
        n_poly = self.cfg.coarse_poly_order if self.cfg.use_multigrid else 0
        if n_poly > 0:
            self.coarse_poly_logits: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor([-0.4 - 0.6 * k for k in range(n_poly)], dtype=torch.float32)
            )
        else:
            self.coarse_poly_logits = None

        # Track 13: Separate Stage-1 Level-0 Nonlinear Momentum / DAT r_trunc / GRU Head
        # Bypassed completely in Head-1 SPD `build_operator()`, PCG, MINRES, P-LBFGS, and IFT!
        if self.cfg.use_momentum_head:
            hm = max(he, 16)
            self.mom_enc: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(GEODE_MOM_SCALARS + dm, hm),
                nn.SiLU(),
            )
            self.mom_head: Optional[nn.Linear] = nn.Linear(hm, GEODE_MOM_OUT_CHANNELS)
            if dm > 0:
                self.mem_gate: Optional[nn.Linear] = nn.Linear(hm + dm, dm)
                self.mem_cand: Optional[nn.Linear] = nn.Linear(hm + dm, dm)
            else:
                self.mem_gate = None
                self.mem_cand = None
        else:
            self.mom_enc = None
            self.mom_head = None
            self.mem_gate = None
            self.mem_cand = None

        # Track 10: Metriplectic / GENERIC (L, M, e_sgs) Wave-Packet SGS Closure Head (8 -> hs -> 3)
        if self.cfg.use_sgs_flux_head:
            hs = max(he // 2, 8)
            self.sgs_flux_head: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(GEODE_SGS_SCALARS, hs),
                nn.SiLU(),
                nn.Linear(hs, GEODE_SGS_OUT_CHANNELS),
            )
        else:
            self.sgs_flux_head = None

        self._init_near_optimal_vcycle()

    def _init_near_optimal_vcycle(self) -> None:
        """Initialize as a textbook optimal damped-Jacobi Gamblet Galerkin V-Cycle at step 0."""
        with torch.no_grad():
            nn.init.zeros_(self.edge_mlp[-1].weight)
            # sigmoid([1.8, 1.8, 1.5]) ~= [0.858, 0.858, 0.818] (close to exact A_hat_l!),
            # prol_gain_max * sigmoid(-0.5) ~= 0.132 (optimal Gamblet smoothing damping)
            self.edge_mlp[-1].bias.copy_(torch.tensor([1.8, 1.8, 1.5, -0.5]))

            nn.init.normal_(self.spd_head.weight, std=0.01)
            # omega_pol ~= 0.67, omega_rot ~= 0.66, omega_mass ~= 0.83,
            # scale_pol = scale_rot = exp(0.35 * tanh(0.0)) == 1.0 (exact Galerkin fixed point)
            self.spd_head.bias.copy_(torch.tensor([0.90, 0.85, 2.20, 0.0, 0.0]))

            if self.rg_gain_mlp is not None:
                nn.init.zeros_(self.rg_gain_mlp[-1].weight)
                # exp(0.25 * tanh(0.0)) == 1.00 (exact textbook Galerkin V-cycle coarse correction weight!)
                nn.init.zeros_(self.rg_gain_mlp[-1].bias)

            if self.mom_head is not None:
                nn.init.zeros_(self.mom_head.weight)
                nn.init.zeros_(self.mom_head.bias)

            if self.sgs_flux_head is not None:
                nn.init.normal_(self.sgs_flux_head[-1].weight, std=0.02)
                # (nu_diss, theta_rev, backscatter_gate, clumping_beta_raw) — Track 10 + Track 19
                self.sgs_flux_head[-1].bias.copy_(torch.tensor([-2.2, 0.0, -2.5, -1.5]))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def footprint_bytes_fp16(self) -> int:
        return self.num_parameters() * 2

    def _extract_level_edge_weights(
        self,
        level: AmgLevel,
        lvl_frac: float,
        static: Optional[_LevelOpStatic] = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute strictly residual-free, symmetric, O(3)-invariant edge weights `(w_par, w_perp, w_rot, w_prol)`."""
        edges = level.edges
        assert level.D_phys is not None and level.P_active is not None
        dtype = level.D_phys.dtype
        device = level.D_phys.device
        N = level.num_nodes

        if static is None:
            static = _get_level_op_static(
                level,
                use_anisotropic=self.cfg.use_anisotropic_edge,
                use_true_sheaf=self.cfg.use_true_sheaf,
                use_aniso_tensor_sheaf=self.cfg.use_aniso_tensor_sheaf,
            )

        if edges.num_edges == 0 or static.edge_feats_base is None:
            z = torch.empty(0, dtype=dtype, device=device)
            return z, z, z, z, static.inv_sqrt_deg

        if lvl_frac == 0.0:
            edge_feats = static.edge_feats_base
        else:
            edge_feats = static.edge_feats_base.clone()
            edge_feats[:, 4] = lvl_frac

        raw = self.edge_mlp(edge_feats)
        gain = 1.0 if self.cfg.use_multiplicative_vcycle else self.cfg.edge_gain_max
        w_par = gain * torch.sigmoid(raw[:, 0])
        w_perp = (
            gain * torch.sigmoid(raw[:, 1])
            if self.cfg.use_anisotropic_edge
            else w_par
        )
        w_rot = (
            gain * torch.sigmoid(raw[:, 2])
            if self.cfg.use_anisotropic_rot_weight
            else w_perp
        )
        w_prol = (
            self.cfg.prol_gain_max * torch.sigmoid(raw[:, 3])
            if self.cfg.use_smoothed_prolongation
            else torch.zeros_like(w_par)
        )
        return w_par, w_perp, w_rot, w_prol, static.inv_sqrt_deg

    def _compute_coarse_gain(
        self,
        lvl_idx: int,
        lvl_frac: float,
        level: AmgLevel,
        next_level: AmgLevel,
        mean_stiff: Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor:
        """Track 8/12 — Continuous scale-invariant RG coarse gain gamma_{l+1} > 0 (4 -> 8 -> 1)."""
        if self.rg_gain_mlp is not None:
            rg_cache_key = ("rg_in", id(next_level), lvl_frac, dtype)
            rg_cached = (
                level._cached_op_static.get(rg_cache_key)
                if (level._cached_op_static is not None and not level.D_phys.requires_grad)
                else None
            )
            if (
                level.batch_node_counts is not None
                and level.batch_graph_id is not None
                and next_level.batch_node_counts is not None
                and next_level.batch_graph_id is not None
            ):
                if rg_cached is not None:
                    rg_in_b = rg_cached
                else:
                    B = len(level.batch_node_counts)
                    ratio_log_b = torch.tensor(
                        [
                            math.log(max(float(nf) / float(max(nc, 1)), 1.0)) / 3.0
                            for nf, nc in zip(level.batch_node_counts, next_level.batch_node_counts)
                        ],
                        dtype=dtype,
                        device=device,
                    )
                    lvl_frac_b = torch.full((B,), lvl_frac, dtype=dtype, device=device)
                    assert level.stiff_ratio is not None
                    stiff_sum = torch.zeros(B, dtype=dtype, device=device)
                    stiff_sum.index_add_(0, level.batch_graph_id, level.stiff_ratio.to(dtype))
                    cnt_f = torch.tensor(level.batch_node_counts, dtype=dtype, device=device).clamp_min(1.0)
                    mean_stiff_b = (stiff_sum / cnt_f).clamp(0.0, 1.0)
                    if next_level.D_sum is not None and next_level.D_phys is not None and next_level.P_active is not None:
                        tr_sum_n = torch.diagonal(
                            torch.bmm(next_level.P_active, torch.bmm(next_level.D_sum, next_level.P_active)),
                            dim1=-2,
                            dim2=-1,
                        ).sum(dim=-1)
                        tr_gal_n = torch.diagonal(
                            torch.bmm(next_level.P_active, torch.bmm(next_level.D_phys, next_level.P_active)),
                            dim1=-2,
                            dim2=-1,
                        ).sum(dim=-1)
                        tr_sum_b = torch.zeros(B, dtype=tr_sum_n.dtype, device=device)
                        tr_gal_b = torch.zeros(B, dtype=tr_gal_n.dtype, device=device)
                        tr_sum_b.index_add_(0, next_level.batch_graph_id, tr_sum_n)
                        tr_gal_b.index_add_(0, next_level.batch_graph_id, tr_gal_n)
                        gal_amp_log_b = (
                            torch.log((tr_sum_b.clamp_min(1e-30) / tr_gal_b.clamp_min(1e-30)).clamp(1.0, 1e6)).to(dtype)
                            / 5.0
                        )
                    else:
                        gal_amp_log_b = torch.zeros(B, dtype=dtype, device=device)
                    rg_in_b = torch.stack([lvl_frac_b, ratio_log_b, mean_stiff_b, gal_amp_log_b], dim=-1)
                    if level._cached_op_static is not None and not level.D_phys.requires_grad:
                        level._cached_op_static[rg_cache_key] = rg_in_b
                gamma_b = torch.exp(GEODE_RG_GAIN_DELTA_MAX * torch.tanh(self.rg_gain_mlp(rg_in_b).squeeze(-1)))
                return gamma_b[level.batch_graph_id]

            if rg_cached is not None:
                rg_in = rg_cached
            else:
                ratio_log = math.log(max(float(level.num_nodes) / float(max(next_level.num_nodes, 1)), 1.0)) / 3.0
                if next_level.D_sum is not None and next_level.D_phys is not None and next_level.P_active is not None:
                    tr_sum = torch.diagonal(
                        torch.bmm(next_level.P_active, torch.bmm(next_level.D_sum, next_level.P_active)),
                        dim1=-2,
                        dim2=-1,
                    ).sum().clamp_min(1e-30)
                    tr_gal = torch.diagonal(
                        torch.bmm(next_level.P_active, torch.bmm(next_level.D_phys, next_level.P_active)),
                        dim1=-2,
                        dim2=-1,
                    ).sum().clamp_min(1e-30)
                    gal_amp_log = torch.log((tr_sum / tr_gal).clamp(1.0, 1e6)).to(dtype) / 5.0
                else:
                    gal_amp_log = torch.zeros((), dtype=dtype, device=device)

                rg_in = torch.stack(
                    [
                        torch.tensor(lvl_frac, dtype=dtype, device=device),
                        torch.tensor(ratio_log, dtype=dtype, device=device),
                        mean_stiff.to(dtype).clamp(0.0, 1.0),
                        gal_amp_log,
                    ]
                ).unsqueeze(0)
                if level._cached_op_static is not None and not level.D_phys.requires_grad:
                    level._cached_op_static[rg_cache_key] = rg_in
            return torch.exp(GEODE_RG_GAIN_DELTA_MAX * torch.tanh(self.rg_gain_mlp(rg_in).squeeze()))
        if self.coarse_gain_logits is not None and self.coarse_gain_logits.numel() > 0:
            idx = min(lvl_idx, self.coarse_gain_logits.numel() - 1)
            return torch.exp(GEODE_RG_GAIN_DELTA_MAX * torch.tanh(self.coarse_gain_logits[idx]))
        return torch.zeros((), dtype=dtype, device=device)

    def _build_level_cache(
        self,
        lvl_idx: int,
        num_levels: int,
        n_level0: int,
        level: AmgLevel,
        next_level: Optional[AmgLevel],
    ) -> _LevelOperatorCache:
        """Build strictly residual-free SPD operator cache for level l (Track 11/12/13)."""
        assert (
            level.D_phys is not None
            and level.D_inv_sqrt is not None
            and level.P_active is not None
            and level.stiff_ratio is not None
            and level.fiber_kind is not None
            and level.free_mask is not None
        )
        N = level.num_nodes
        d = level.dof_dim
        dtype = level.D_phys.dtype
        device = level.D_phys.device
        lvl_frac = float(lvl_idx) / float(max(num_levels - 1, 1))

        static = _get_level_op_static(
            level,
            use_anisotropic=self.cfg.use_anisotropic_edge,
            use_true_sheaf=self.cfg.use_true_sheaf,
            use_aniso_tensor_sheaf=self.cfg.use_aniso_tensor_sheaf,
        )
        w_par, w_perp, w_rot, w_prol, inv_sqrt_deg = self._extract_level_edge_weights(
            level, lvl_frac, static=static
        )

        # Fill level-position columns (7: lvl_frac, 8: rg_scale_feat) into cached static node features
        if (
            level.batch_node_counts is not None
            and level.batch_level0_counts is not None
            and level.batch_graph_id is not None
        ):
            rg_vals = torch.tensor(
                [
                    math.log(max(float(n0_b) / float(max(nl_b, 1)), 1.0)) / 10.0
                    for n0_b, nl_b in zip(level.batch_level0_counts, level.batch_node_counts)
                ],
                dtype=dtype,
                device=device,
            )
            rg_scale_feat = rg_vals[level.batch_graph_id]
            node_feats = static.node_feats_base.clone()
            node_feats[:, 7] = lvl_frac
            node_feats[:, 8] = rg_scale_feat
        else:
            rg_scale_val = math.log(max(float(n_level0) / float(max(N, 1)), 1.0)) / 10.0
            if lvl_frac == 0.0 and rg_scale_val == 0.0:
                node_feats = static.node_feats_base
            else:
                node_feats = static.node_feats_base.clone()
                node_feats[:, 7] = lvl_frac
                node_feats[:, 8] = rg_scale_val

        enc = self.node_enc(node_feats)
        spd_raw = self.spd_head(enc)

        omega_min = self.cfg.spd_floor
        omega_span = max(self.cfg.omega_max - omega_min, 0.05)
        omega_pol = omega_min + omega_span * torch.sigmoid(spd_raw[:, 0])
        omega_rot = omega_min + omega_span * torch.sigmoid(spd_raw[:, 1])
        omega_mass = omega_min + omega_span * torch.sigmoid(spd_raw[:, 2])
        scale_pol = torch.exp(GEODE_SCALE_DELTA_MAX * torch.tanh(spd_raw[:, 3]))
        scale_rot = torch.exp(GEODE_SCALE_DELTA_MAX * torch.tanh(spd_raw[:, 4]))

        if next_level is not None and self.cfg.use_multigrid:
            mean_stiff = level.stiff_ratio.mean()
            c_gain_t = self._compute_coarse_gain(
                lvl_idx, lvl_frac, level, next_level, mean_stiff, dtype, device
            )
        else:
            c_gain_t = torch.zeros((), dtype=dtype, device=device)

        # Track 12: Assemble exact coarsest Cholesky direct solver over FREE coarsest nodes
        coarsest_chol: Optional[Tensor] = None
        coarsest_free_idx: Optional[Tensor] = None
        coarsest_batch_slot: Optional[Tensor] = None
        coarsest_batch_nf_max: int = 0
        is_coarsest = (lvl_idx == num_levels - 1) and self.cfg.use_multigrid
        if is_coarsest and self.cfg.use_coarsest_direct_solve and self.cfg.use_true_sheaf:
            eps_L = GEODE_COARSEST_REG_FLOOR + GEODE_COARSEST_REG_SPAN * torch.sigmoid(
                self.coarsest_reg_logit[0]
            )
            if level.batch_node_counts is not None:
                batched_res = _assemble_coarsest_chol_batched(
                    level,
                    w_par,
                    w_perp,
                    w_rot,
                    eps_L,
                    use_anisotropic=self.cfg.use_anisotropic_edge,
                    use_true_sheaf=self.cfg.use_true_sheaf,
                )
                if batched_res is not None:
                    coarsest_chol, coarsest_free_idx, coarsest_batch_slot, coarsest_batch_nf_max = batched_res
            else:
                free_idx = level._cached_free_idx
                if free_idx is None:
                    free_idx = torch.nonzero(level.free_mask, as_tuple=False).squeeze(-1)
                    level._cached_free_idx = free_idx
                n_free = int(free_idx.numel())
                if 0 < n_free and (n_free * d <= 96):
                    coarsest_chol = _assemble_coarsest_chol(
                        level,
                        free_idx,
                        w_par,
                        w_perp,
                        w_rot,
                        eps_L,
                        use_anisotropic=self.cfg.use_anisotropic_edge,
                        use_true_sheaf=self.cfg.use_true_sheaf,
                    )
                    coarsest_free_idx = free_idx

        # Algebraically fuse S_0, W_l, A_hat_l, and S_{prol,l} from static bases (ZERO bmm()s!)
        S0_mat: Optional[Tensor] = None
        if lvl_idx == 0:
            if d == 3:
                S0_mat = scale_pol[:, None, None] * static.P_pol_proj
            else:
                assert static.P_rot_proj is not None
                S0_mat = scale_pol[:, None, None] * static.P_pol_proj + scale_rot[:, None, None] * static.P_rot_proj

        W_mat: Optional[Tensor] = None
        A_diag: Optional[Tensor] = None
        A_off_2e: Optional[Tensor] = None
        P_diag: Optional[Tensor] = None
        P_off_2e: Optional[Tensor] = None
        need_level_ops = (not is_coarsest) or (coarsest_chol is None)
        if need_level_ops:
            use_phi = (
                self.cfg.use_phi_gating
                and (static.Phi_pol_block is not None)
                and (level.M_tilde is not None)
            )
            if use_phi:
                assert static.Phi_pol_block is not None
                if d == 3:
                    W_mat = (
                        omega_pol[:, None, None] * static.Phi_pol_block
                        + omega_mass[:, None, None] * static.M_tilde_act
                    )
                else:
                    assert static.Phi_rot_block is not None
                    W_mat = (
                        omega_pol[:, None, None] * static.Phi_pol_block
                        + omega_rot[:, None, None] * static.Phi_rot_block
                        + omega_mass[:, None, None] * static.M_tilde_act
                    )
            else:
                if d == 3:
                    W_mat = omega_pol[:, None, None] * static.P_pol_proj
                else:
                    assert static.P_rot_proj is not None
                    W_mat = (
                        omega_pol[:, None, None] * static.P_pol_proj
                        + omega_rot[:, None, None] * static.P_rot_proj
                    )

            if self.cfg.use_true_sheaf:
                if static.B_diag2e_par is not None and static.B_off2e_par is not None and static.src_2e is not None:
                    wp_2e = torch.cat([w_par, w_par], dim=0)[:, None, None]
                    d_terms = wp_2e * static.B_diag2e_par
                    o_terms = wp_2e * static.B_off2e_par
                    if static.B_diag2e_perp is not None and static.B_off2e_perp is not None:
                        wt_2e = torch.cat([w_perp, w_perp], dim=0)[:, None, None]
                        d_terms = d_terms + wt_2e * static.B_diag2e_perp
                        o_terms = o_terms + wt_2e * static.B_off2e_perp
                    if static.B_diag2e_rot is not None and static.B_off2e_rot is not None:
                        wr_2e = torch.cat([w_rot, w_rot], dim=0)[:, None, None]
                        d_terms = d_terms + wr_2e * static.B_diag2e_rot
                        o_terms = o_terms + wr_2e * static.B_off2e_rot
                    A_diag = static.M_tilde_act.index_add(0, static.src_2e, d_terms)
                    A_off_2e = o_terms

                    if (
                        (not is_coarsest)
                        and self.cfg.use_smoothed_prolongation
                        and static.B_diag2e_prol is not None
                        and static.B_off2e_prol is not None
                    ):
                        wpr_2e = torch.cat([w_prol, w_prol], dim=0)[:, None, None]
                        P_diag = static.P_act_free.index_add(0, static.src_2e, -wpr_2e * static.B_diag2e_prol)
                        P_off_2e = -wpr_2e * static.B_off2e_prol
                else:
                    A_diag = static.M_tilde_act
                    if (not is_coarsest) and self.cfg.use_smoothed_prolongation:
                        P_diag = static.P_act_free

        return _LevelOperatorCache(
            level=level,
            edge_w_par=w_par,
            edge_w_perp=w_perp,
            edge_w_rot=w_rot,
            edge_w_prol=w_prol,
            inv_sqrt_deg=inv_sqrt_deg,
            omega_pol=omega_pol,
            omega_rot=omega_rot,
            omega_mass=omega_mass,
            scale_pol=scale_pol,
            scale_rot=scale_rot,
            coarse_gain=c_gain_t,
            coarsest_chol=coarsest_chol,
            coarsest_free_idx=coarsest_free_idx,
            coarsest_batch_slot=coarsest_batch_slot,
            coarsest_batch_nf_max=coarsest_batch_nf_max,
            free_mask_f=static.free_mask_f,
            edge_sp_mask=static.edge_sp_mask,
            has_aniso_spatial=static.has_aniso_spatial,
            P_act_free=static.P_act_free,
            S0_mat=S0_mat,
            W_mat=W_mat,
            A_diag=A_diag,
            A_off_2e=A_off_2e,
            P_diag=P_diag,
            P_off_2e=P_off_2e,
            src_2e=static.src_2e,
            dst_2e=static.dst_2e,
        )

    def build_operator(
        self,
        graph: SheafGraph,
        hierarchy: AmgHierarchy,
        g_phys: Optional[Tensor] = None,
        state: Optional[GeodeStepState] = None,
        iteration: int = 0,
    ) -> tuple[GeodeLinearOperator, GeodeStepState, Tensor]:
        """Build the strictly residual-free, exact global SPD Adaptive-RG Galerkin V-Cycle `P_theta(G)`.

        `g_phys` is optional: it is ONLY whitened into `g_tilde0` for caller convenience and
        NEVER enters `edge_mlp`, `node_enc`, `spd_head`, `rg_gain_mlp`, or `coarsest_chol`!
        """
        gauge_map = hierarchy.gauge_map
        lvl0 = hierarchy.levels[0]
        assert lvl0.D_inv_sqrt is not None
        N0 = lvl0.num_nodes
        d0 = lvl0.dof_dim
        dtype = lvl0.D_inv_sqrt.dtype
        device = lvl0.D_inv_sqrt.device

        if gauge_map is not None:
            D_inv_sqrt = lvl0.D_inv_sqrt
            R6_inv_sqrt: Optional[Tensor] = None
            if g_phys is None:
                g_tilde0 = torch.zeros((N0, d0), dtype=dtype, device=device)
            elif gauge_map.matches_external(g_phys):
                g_g = gauge_map.pack(g_phys)
                g_tilde0 = torch.bmm(lvl0.D_inv_sqrt, g_g.unsqueeze(-1)).squeeze(-1)
            else:
                g_tilde0 = torch.bmm(lvl0.D_inv_sqrt, g_phys.unsqueeze(-1)).squeeze(-1)
        else:
            _, D_inv_sqrt, _, R6_inv_sqrt = graph.whiten_blocks()
            if g_phys is None:
                g_tilde0 = torch.zeros((N0, d0), dtype=dtype, device=device)
            else:
                g_tilde0 = graph.whiten_grad(g_phys, D_inv_sqrt, R6_inv_sqrt)

        if state is None:
            state = GeodeStepState()
        zeros0 = torch.zeros_like(g_tilde0)

        def _fit_hist(t: Optional[Tensor]) -> Tensor:
            if t is None or t.shape != g_tilde0.shape:
                return zeros0
            return t

        n_lvls = hierarchy.num_levels if self.cfg.use_multigrid else 1
        caches: list[_LevelOperatorCache] = []
        for l_idx in range(n_lvls):
            next_lvl = hierarchy.levels[l_idx + 1] if (l_idx + 1 < n_lvls) else None
            caches.append(
                self._build_level_cache(
                    lvl_idx=l_idx,
                    num_levels=n_lvls,
                    n_level0=N0,
                    level=hierarchy.levels[l_idx],
                    next_level=next_lvl,
                )
            )

        op = GeodeLinearOperator(self, graph, D_inv_sqrt, R6_inv_sqrt, caches, gauge_map=gauge_map)
        next_state = GeodeStepState(
            prev_g_tilde=g_tilde0,
            prev_s1_tilde=_fit_hist(state.prev_s1_tilde),
            prev_s2_tilde=_fit_hist(state.prev_s2_tilde),
            prev_r_trunc_tilde=_fit_hist(state.prev_r_trunc_tilde),
            prev_trunc_ratio=(
                state.prev_trunc_ratio
                if (state.prev_trunc_ratio is not None and state.prev_trunc_ratio.shape[0] == N0)
                else torch.zeros(N0, dtype=dtype, device=device)
            ),
            mem_levels=list(state.mem_levels),
        )
        return op, next_state, g_tilde0

    def _compute_stage1_momentum(
        self,
        lvl0: AmgLevel,
        g_tilde: Tensor,
        p_g: Tensor,
        state: GeodeStepState,
        iteration: int,
    ) -> tuple[Tensor, Optional[Tensor]]:
        """Track 13 — Dedicated Stage-1 Level-0 momentum / DAT r_trunc / GRU head."""
        assert self.mom_enc is not None and self.mom_head is not None
        assert lvl0.stiff_ratio is not None and lvl0.fiber_kind is not None
        N0 = lvl0.num_nodes
        d0 = lvl0.dof_dim
        dtype = g_tilde.dtype
        device = g_tilde.device
        zeros0 = torch.zeros_like(g_tilde)

        def _fit(t: Optional[Tensor]) -> Tensor:
            return t if (t is not None and t.shape == g_tilde.shape) else zeros0

        s1 = _fit(state.prev_s1_tilde)
        s2 = _fit(state.prev_s2_tilde)
        y = (
            g_tilde - state.prev_g_tilde
            if (state.prev_g_tilde is not None and state.prev_g_tilde.shape == g_tilde.shape)
            else zeros0
        )
        rt = _fit(state.prev_r_trunc_tilde)
        tr = (
            state.prev_trunc_ratio
            if (state.prev_trunc_ratio is not None and state.prev_trunc_ratio.shape[0] == N0)
            else torch.zeros(N0, dtype=dtype, device=device)
        )

        g_norms = torch.linalg.norm(g_tilde, dim=-1)
        if (
            lvl0.batch_graph_id is not None
            and lvl0.batch_node_offsets is not None
            and lvl0.batch_node_counts is not None
            and len(lvl0.batch_node_counts) > 1
        ):
            offs = lvl0.batch_node_offsets
            s_rob_b = torch.stack(
                [robust_scale(g_norms[offs[b] : offs[b + 1]], eps=1e-12) for b in range(len(lvl0.batch_node_counts))]
            )
            s_rob = s_rob_b[lvl0.batch_graph_id]
            s_rob_u = s_rob.unsqueeze(-1)
        else:
            s_rob = robust_scale(g_norms, eps=1e-12)
            s_rob_u = s_rob
        eps_s = 1e-12 * s_rob
        eps_u = 1e-10 * s_rob_u

        has_trunc = (tr > 1e-4).to(dtype)
        rt_in = rt * has_trunc.unsqueeze(-1) if self.cfg.use_r_trunc_feedback else zeros0
        tr_feat = tr.clamp(0.0, 1.0) * has_trunc if self.cfg.use_r_trunc_feedback else torch.zeros_like(tr)

        g_hat, g_n = safe_unit(g_tilde, eps=eps_u)
        s1_hat, s1_n = safe_unit(s1, eps=eps_u)
        s2_hat, s2_n = safe_unit(s2, eps=eps_u)
        y_hat, y_n = safe_unit(y, eps=eps_u)
        rt_hat, rt_n = safe_unit(rt_in, eps=eps_u)
        pg_hat, pg_n = safe_unit(p_g, eps=eps_u)

        g_denom = g_n.squeeze(-1) + 1e-4 * s_rob
        s1_denom = s1_n.squeeze(-1) + 1e-4 * s_rob

        log_g = torch.log((g_n.squeeze(-1) + eps_s) / s_rob).clamp(-10.0, 10.0)
        ratio_s1 = torch.log1p((s1_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_s2 = torch.log1p((s2_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_y = torch.log1p((y_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_rt = torch.log1p((rt_n.squeeze(-1) / s1_denom).clamp(0.0, 1e4)) * has_trunc
        ratio_pg = torch.log1p((pg_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))

        cos_g_s1 = (g_hat * s1_hat).sum(dim=-1).clamp(-1.0, 1.0)
        cos_s1_y = (s1_hat * y_hat).sum(dim=-1).clamp(-1.0, 1.0)
        cos_g_y = (g_hat * y_hat).sum(dim=-1).clamp(-1.0, 1.0)
        cos_g_rt = (g_hat * rt_hat).sum(dim=-1).clamp(-1.0, 1.0) * has_trunc
        cos_s1_rt = (s1_hat * rt_hat).sum(dim=-1).clamp(-1.0, 1.0) * has_trunc
        cos_pg_s1 = (pg_hat * s1_hat).sum(dim=-1).clamp(-1.0, 1.0)

        sy = (s1 * y).sum(dim=-1)
        ss = (s1 * s1).sum(dim=-1) + (1e-5 * s_rob) ** 2
        rayleigh = torch.asinh((sy / ss).clamp(-1e4, 1e4))
        iter_decay = torch.full((N0,), 1.0 / (1.0 + 0.5 * float(iteration)), dtype=dtype, device=device)

        if d0 == 6:
            pol_n = torch.linalg.norm(g_tilde[:, :3], dim=-1)
            ax_n = torch.linalg.norm(g_tilde[:, 3:], dim=-1)
            rot_ratio = (ax_n / (pol_n + ax_n + eps_s)).clamp(0.0, 1.0)
        else:
            rot_ratio = torch.zeros(N0, dtype=dtype, device=device)

        fk = lvl0.fiber_kind
        kind_tag = (fk == FIBER_RIGID_6DOF).to(dtype) + 0.5 * (fk == FIBER_SCALAR_FIELD).to(dtype)

        # GEODE_MOM_SCALARS = 18 O(3)-invariant Stage-1 scalars
        mom_scalars = torch.stack(
            [
                log_g,
                ratio_s1,
                ratio_s2,
                ratio_y,
                ratio_rt,
                ratio_pg,
                cos_g_s1,
                cos_s1_y,
                cos_g_y,
                cos_g_rt,
                cos_s1_rt,
                cos_pg_s1,
                rayleigh,
                tr_feat,
                iter_decay,
                lvl0.stiff_ratio.clamp(0.0, 1.0),
                rot_ratio,
                kind_tag,
            ],
            dim=-1,
        )

        if self.cfg.use_scalar_memory and self.mem_gate is not None and self.mem_cand is not None:
            mem_prev = state.mem_levels[0] if len(state.mem_levels) > 0 else None
            if mem_prev is None or mem_prev.shape[0] != N0:
                h_prev = torch.zeros((N0, self.cfg.mem_dim), dtype=dtype, device=device)
            else:
                h_prev = mem_prev
            h_mom = self.mom_enc(torch.cat([mom_scalars, h_prev], dim=-1))
            mh = torch.cat([h_mom, h_prev], dim=-1)
            z_gate = torch.sigmoid(self.mem_gate(mh))
            h_cand = torch.tanh(self.mem_cand(mh))
            h_new: Optional[Tensor] = (1.0 - z_gate) * h_prev + z_gate * h_cand
        else:
            h_mom = self.mom_enc(mom_scalars)
            h_new = None

        mom_raw = self.mom_head(h_mom)
        b1 = 0.95 * torch.tanh(mom_raw[:, 0]).unsqueeze(-1)
        b2 = 0.50 * torch.tanh(mom_raw[:, 1]).unsqueeze(-1)
        b3 = 0.80 * torch.tanh(mom_raw[:, 2]).unsqueeze(-1)
        g_raw_norm = torch.linalg.norm(g_tilde, dim=-1, keepdim=True)
        active_scale = g_raw_norm / (g_raw_norm + 1e-8 * s_rob_u)
        rt_perp = rt_in - (rt_in * g_hat).sum(dim=-1, keepdim=True) * g_hat
        d_mom = active_scale * (b1 * s1 + b2 * s2 + b3 * rt_perp)
        return d_mom, h_new

    def build_saddle_point_operator(
        self,
        primal_graph: SheafGraph,
        primal_hier: AmgHierarchy,
        r_primal: Optional[Tensor],
        dual_graph: SheafGraph,
        dual_hier: AmgHierarchy,
        r_dual: Optional[Tensor],
        iteration: int = 0,
    ) -> GeodeSaddlePointOperator:
        """Track 9 — Build an exact 2-Block SPD Saddle-Point Preconditioner sharing ONE GEODE weight set."""
        op_a, _, _ = self.build_operator(primal_graph, primal_hier, r_primal, iteration=iteration)
        op_s, _, _ = self.build_operator(dual_graph, dual_hier, r_dual, iteration=iteration)
        return GeodeSaddlePointOperator(op_a, op_s)

    def propose_step(
        self,
        graph: SheafGraph,
        hierarchy: AmgHierarchy,
        g_phys: Tensor,
        state: Optional[GeodeStepState] = None,
        iteration: int = 0,
        use_momentum: bool = True,
        detach_spd_op: bool = False,
        cached_op: Optional[GeodeLinearOperator] = None,
    ) -> tuple[Tensor, GeodeLinearOperator, GeodeStepState]:
        """Propose one strictly descending physical displacement dq.

        When `detach_spd_op=True` (Track 15 Head-1/Stage-1 gradient decoupling during training),
        Head-1 `P_theta(G)` runs under `torch.no_grad()` so nonlinear rollout energy/residual
        losses train ONLY the Stage-1 momentum/GRU branch and never corrupt the SPD preconditioner.
        When `cached_op` is provided (residual-free Head-1 operator built on the same graph),
        reuses it directly without rebuilding MLPs or coarsest Cholesky.
        """
        prev_state = state if state is not None else GeodeStepState()
        if cached_op is not None:
            op = cached_op
            lvl0 = op.caches[0].level
            N0 = lvl0.num_nodes
            if detach_spd_op:
                with torch.no_grad():
                    g_eff = op._project_zero_mean(g_phys)
                    g_tilde = op.whiten_grad(g_eff)
                    p_g = op.apply_whitened(g_tilde)
            else:
                g_eff = op._project_zero_mean(g_phys)
                g_tilde = op.whiten_grad(g_eff)
                p_g = op.apply_whitened(g_tilde)
            zeros0 = torch.zeros_like(g_tilde)

            def _fit_hist(t: Optional[Tensor]) -> Tensor:
                if t is None or t.shape != g_tilde.shape:
                    return zeros0
                return t

            next_state = GeodeStepState(
                prev_g_tilde=g_tilde,
                prev_s1_tilde=_fit_hist(prev_state.prev_s1_tilde),
                prev_s2_tilde=_fit_hist(prev_state.prev_s2_tilde),
                prev_r_trunc_tilde=_fit_hist(prev_state.prev_r_trunc_tilde),
                prev_trunc_ratio=(
                    prev_state.prev_trunc_ratio
                    if (prev_state.prev_trunc_ratio is not None and prev_state.prev_trunc_ratio.shape[0] == N0)
                    else torch.zeros(N0, dtype=g_tilde.dtype, device=g_tilde.device)
                ),
                mem_levels=list(prev_state.mem_levels),
            )
        elif detach_spd_op:
            with torch.no_grad():
                op, next_state, _ = self.build_operator(
                    graph, hierarchy, None, state=prev_state, iteration=iteration
                )
                g_eff = op._project_zero_mean(g_phys)
                g_tilde = op.whiten_grad(g_eff)
                next_state.prev_g_tilde = g_tilde
                p_g = op.apply_whitened(g_tilde)
        else:
            op, next_state, _ = self.build_operator(
                graph, hierarchy, None, state=prev_state, iteration=iteration
            )
            g_eff = op._project_zero_mean(g_phys)
            g_tilde = op.whiten_grad(g_eff)
            next_state.prev_g_tilde = g_tilde
            p_g = op.apply_whitened(g_tilde)
        d_spd = -p_g

        d_total = d_spd
        if use_momentum and self.cfg.use_momentum_head and self.mom_enc is not None and self.mom_head is not None:
            lvl0_m = op.caches[0].level
            d_mom, h_new = self._compute_stage1_momentum(
                lvl0_m, g_tilde, p_g, prev_state, iteration
            )
            if h_new is not None:
                next_state.mem_levels = [h_new]
            eta = self.cfg.momentum_max_ratio
            if (
                lvl0_m.batch_graph_id is not None
                and lvl0_m.batch_node_counts is not None
                and len(lvl0_m.batch_node_counts) > 1
            ):
                gid_m = lvl0_m.batch_graph_id
                B_m = len(lvl0_m.batch_node_counts)
                g_pg_b = torch.zeros(B_m, dtype=g_tilde.dtype, device=g_tilde.device)
                g_dm_b = torch.zeros(B_m, dtype=g_tilde.dtype, device=g_tilde.device)
                pg_sq_b = torch.zeros(B_m, dtype=g_tilde.dtype, device=g_tilde.device)
                dm_sq_b = torch.zeros(B_m, dtype=g_tilde.dtype, device=g_tilde.device)
                g_pg_b.index_add_(0, gid_m, (g_tilde * p_g).sum(dim=-1))
                g_dm_b.index_add_(0, gid_m, (g_tilde * d_mom).sum(dim=-1))
                pg_sq_b.index_add_(0, gid_m, (p_g * p_g).sum(dim=-1))
                dm_sq_b.index_add_(0, gid_m, (d_mom * d_mom).sum(dim=-1))
                limit_desc_b = eta * g_pg_b
                scale_desc_b = torch.where(
                    g_dm_b > limit_desc_b,
                    limit_desc_b / g_dm_b.clamp_min(1e-18),
                    torch.ones_like(g_dm_b),
                )
                pg_norm_b = torch.sqrt(pg_sq_b.clamp_min(1e-30))
                dm_norm_b = torch.sqrt(dm_sq_b.clamp_min(1e-30))
                limit_norm_b = eta * pg_norm_b
                scale_norm_b = torch.where(
                    dm_norm_b > limit_norm_b,
                    limit_norm_b / dm_norm_b.clamp_min(1e-15),
                    torch.ones_like(dm_norm_b),
                )
                scale_b = torch.minimum(scale_desc_b, scale_norm_b)
                d_mom = d_mom * scale_b[gid_m].unsqueeze(-1)
            else:
                g_pg = (g_tilde * p_g).sum()
                g_dm = (g_tilde * d_mom).sum()
                limit_desc = eta * g_pg
                scale_desc = torch.where(
                    g_dm > limit_desc, limit_desc / g_dm.clamp_min(1e-18), g_dm.new_ones(())
                )
                pg_norm = torch.sqrt((p_g * p_g).sum().clamp_min(1e-30))
                dm_norm = torch.sqrt((d_mom * d_mom).sum().clamp_min(1e-30))
                limit_norm = eta * pg_norm
                scale_norm = torch.where(
                    dm_norm > limit_norm, limit_norm / dm_norm.clamp_min(1e-15), dm_norm.new_ones(())
                )
                scale = torch.minimum(scale_desc, scale_norm)
                d_mom = d_mom * scale
            d_total = d_spd + d_mom

        if op.gauge_map is not None and op.gauge_map.matches_external(g_phys):
            lvl0 = op.caches[0].level
            assert lvl0.D_inv_sqrt is not None
            dq_g = torch.bmm(lvl0.D_inv_sqrt, d_total.unsqueeze(-1)).squeeze(-1)
            dq_phys = op.gauge_map.unpack(dq_g)
        else:
            dq_phys = graph.unwhiten_disp(d_total, op.D_inv_sqrt, op.R6_inv_sqrt)
        dq_phys = op._project_zero_mean(dq_phys)
        return dq_phys, op, next_state

    @staticmethod
    def non_exponential_gamma_transmittance(sigma_t_ds: Tensor, clumping_beta: Tensor) -> Tensor:
        """Track 19 — Non-exponential generalized Gamma transmittance for turbulent clumped media:

            T_eff(tau; beta) = (1 + beta * tau)^(-1 / beta)   for beta > 0,
                             = exp(-tau)                      as beta -> 0+.

        Satisfies Jensen's inequality `exp(-tau) <= T_eff(tau; beta) <= 1`, strict positivity,
        and exact Beer-Lambert reduction in laminar regions (`clumping_beta == 0`).
        """
        tau = sigma_t_ds.clamp_min(0.0)
        beta = clumping_beta.clamp(0.0, GEODE_SGS_CLUMPING_MAX)
        is_clumped = beta > 1e-5
        beta_safe = torch.where(is_clumped, beta, torch.ones_like(beta))
        t_gamma = torch.exp(-torch.log1p(beta_safe * tau) / beta_safe)
        t_beer = torch.exp(-tau)
        return torch.where(is_clumped, t_gamma, t_beer)

    @staticmethod
    def ggl2_clumped_transmittance(sigma_t_ds: Tensor, clumping_beta: Tensor) -> Tensor:
        """Track 19 — Semigroup-invariant 2-point Generalized Gauss-Laguerre transmittance:

            lam_+ = 1 + beta + sqrt(beta * (1 + beta)),   lam_- = (1 + beta) / lam_+,
            w_-   = 0.5 + 0.5 * sqrt(beta / (1 + beta)),  w_+   = 1 - w_-,
            T_GGL2(tau; beta) = w_- * exp(-lam_- * tau) + w_+ * exp(-lam_+ * tau).

        Matches `industrial-kerf/crates/compute/kerf-sim/src/accel/transport/volumetric/sweep.rs`:
        invariant under arbitrary voxel/segment subdivision, matches moments 0..3 of
        Gamma(1/beta, 1/beta), obeys Jensen's inequality, and reduces exactly to Beer-Lambert at beta=0.
        """
        tau = sigma_t_ds.clamp_min(0.0)
        beta = clumping_beta.clamp(0.0, GEODE_SGS_CLUMPING_MAX)
        disc = torch.sqrt(beta * (1.0 + beta))
        lam_p = 1.0 + beta + disc
        lam_m = (1.0 + beta) / lam_p.clamp_min(1e-12)
        ratio = torch.sqrt(beta / (1.0 + beta).clamp_min(1e-12))
        w_m = 0.5 + 0.5 * ratio
        w_p = 0.5 - 0.5 * ratio
        return w_m * torch.exp(-lam_m * tau) + w_p * torch.exp(-lam_p * tau)

    @staticmethod
    def phi_cell_factor_3d_clumped(tau_h: Tensor, clumping_beta: Tensor) -> Tensor:
        """Track 19 — Exact 2-point GGL 3D cell-averaged clumped RC-DSA diffusivity factor:

            Phi_3D^clump(tau_h, beta) = (w_- / lam_-^2) Phi_3D(lam_- tau_h)
                                      + (w_+ / lam_+^2) Phi_3D(lam_+ tau_h)

        Matches `industrial-kerf/volumetric.rs::phi_cell_factor_3d_clumped`, reducing to
        Larsen-Vasques non-classical diffusivity `(1 + 4 beta) / (1 + beta)` as `tau_h -> 0`
        and eliminating thick-cell RC-DSA stalling for `tau_h >> 1`.
        """
        gl_mu = (
            0.069_431_844_202_973_71,
            0.330_009_478_207_571_87,
            0.669_990_521_792_428_1,
            0.930_568_155_797_026_3,
        )
        gl_w = (
            0.173_927_422_568_726_93,
            0.326_072_577_431_273_07,
            0.326_072_577_431_273_07,
            0.173_927_422_568_726_93,
        )

        def _phi3d(t_in: Tensor) -> Tensor:
            t = t_in.clamp_min(0.0)
            acc = torch.zeros_like(t)
            for mu, w in zip(gl_mu, gl_w):
                x = 0.5 * t / mu
                x_safe = x.clamp(min=1e-4, max=40.0)
                r = x_safe / torch.sinh(x_safe)
                phi_mid = r * r * torch.cosh(x_safe)
                phi_small = 1.0 + (x * x) / 6.0
                phi1d = torch.where(x <= 1e-4, phi_small, torch.where(x >= 40.0, torch.zeros_like(x), phi_mid))
                acc = acc + (w * mu * mu) * phi1d
            return (3.0 * acc).clamp(1e-12, 1.2)

        t0 = tau_h.clamp_min(0.0)
        beta = clumping_beta.clamp(0.0, GEODE_SGS_CLUMPING_MAX)
        disc = torch.sqrt(beta * (1.0 + beta))
        lam_p = 1.0 + beta + disc
        lam_m = (1.0 + beta) / lam_p.clamp_min(1e-12)
        ratio = torch.sqrt(beta / (1.0 + beta).clamp_min(1e-12))
        w_m = 0.5 + 0.5 * ratio
        w_p = 0.5 - 0.5 * ratio
        out = (w_m / (lam_m * lam_m)) * _phi3d(lam_m * t0) + (w_p / (lam_p * lam_p)) * _phi3d(lam_p * t0)
        return out.clamp(1e-12, 3.6)

    @staticmethod
    def redheffer_slab_2port(dtau: Tensor, albedo: Tensor) -> tuple[Tensor, Tensor]:
        """Exact symmetric 2-stream radiative slab scattering `(r, t)` across optical depth `dtau`.

        Matches `industrial-kerf/crates/compute/kerf-sim/src/accel/transport.rs::redheffer_slab_2port`.
        """
        t = dtau.clamp_min(0.0)
        one_m_w = 1.0 - albedo.clamp(0.0, 1.0)
        r_pure = t / (2.0 + t)
        t_pure = 1.0 - r_pure
        k = torch.sqrt(one_m_w.clamp_min(1e-14))
        r_inf = (1.0 - k) / (1.0 + k)
        e = torch.exp(-k * t)
        e2, r2 = e * e, r_inf * r_inf
        denom = (1.0 - r2 * e2).clamp_min(1e-15)
        r_abs = (r_inf * (1.0 - e2) / denom).clamp(0.0, 1.0)
        t_abs = ((1.0 - r2) * e / denom).clamp(0.0, 1.0)
        is_pure = one_m_w <= 1e-10
        r = torch.where(is_pure, r_pure, r_abs)
        tr = torch.where(is_pure, t_pure, t_abs)
        is_zero = t <= 1e-12
        return (
            torch.where(is_zero, torch.zeros_like(r), r),
            torch.where(is_zero, torch.ones_like(tr), tr),
        )

    @staticmethod
    def redheffer_star_merge_2port(
        r_a_l: Tensor,
        r_a_r: Tensor,
        t_a: Tensor,
        r_b_l: Tensor,
        r_b_r: Tensor,
        t_b: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Exact reciprocal 2-port Redheffer Star-Product `S_A ★ S_B` for `(r_L, r_R, t)` ports."""
        inv = 1.0 / (1.0 - r_a_r * r_b_l).clamp_min(1e-15)
        r_l = (r_a_l + (t_a * t_a) * r_b_l * inv).clamp(0.0, 1.0)
        r_r = (r_b_r + (t_b * t_b) * r_a_r * inv).clamp(0.0, 1.0)
        t = (t_a * t_b * inv).clamp(0.0, 1.0)
        return r_l, r_r, t

    @staticmethod
    def redheffer_to_cayley_admittance(r_l: Tensor, r_r: Tensor, t: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Exact Cayley transform `Y = (I - S)(I + S)^{-1}` lowering `(r_L, r_R, t)` to `(y_L, y_R, g_e)`."""
        delta = ((1.0 + r_l) * (1.0 + r_r) - t * t).clamp_min(1e-15)
        g_e = (2.0 * t) / delta
        y11 = ((1.0 - r_l) * (1.0 + r_r) + t * t) / delta
        y22 = ((1.0 - r_r) * (1.0 + r_l) + t * t) / delta
        return y11 - g_e, y22 - g_e, g_e

    @staticmethod
    def cayley_admittance_to_redheffer(y_l: Tensor, y_r: Tensor, g_e: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Exact inverse Cayley transform `S = (I - Y)(I + Y)^{-1}` lifting `(y_L, y_R, g_e)` to `(r_L, r_R, t)`."""
        y11 = y_l + g_e
        y22 = y_r + g_e
        delta = ((1.0 + y11) * (1.0 + y22) - g_e * g_e).clamp_min(1e-15)
        r_l = ((1.0 - y11) * (1.0 + y22) + g_e * g_e) / delta
        r_r = ((1.0 - y22) * (1.0 + y11) + g_e * g_e) / delta
        t = (2.0 * g_e) / delta
        return r_l, r_r, t

    def apply_metriplectic_sgs_with_clumping(
        self,
        u_vel: Tensor,
        edges: SheafEdgeBatch,
        dt: float,
        voxel_size: float,
        e_sgs: Optional[Tensor] = None,
        bkm_limit: float = 0.8,
        visc_decay: float = 0.25,
        cascade_fraction: float = 0.65,
        k_wave: Optional[Tensor] = None,
        *,
        compute_stats: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, float]]:
        """Track 10 + Track 19 — Full Metriplectic / GENERIC (L, M, e_sgs) Wave-Packet SGS Closure
        plus Non-Exponential Optical Clumping predictor `clumping_beta` in `[0, GEODE_SGS_CLUMPING_MAX]`.

        Guarantees structurally for ALL finite neural weights theta:
            1. Exact linear momentum conservation: sum_i (u_new[i] - u_vel[i]) == 0 identically.
            2. Exact discrete-time total energy passivity:
                 E_tot(u_new, e_new) = 0.5*||u_new||^2 + sum(e_new) <= 0.5*||u_vel||^2 + sum(e_old)
               AND when `e_sgs is None`, resolved KE alone satisfies ||u_new||^2 <= ||u_vel||^2.
            3. Exact improper-reflection O(3) equivariance (det(R) = -1) across L, M, backscatter,
               WKB `k_wave` alignment, and optical `clumping_beta`.
            4. Exact Beer-Lambert laminar limit: `e_sgs == 0` => `clumping_beta == 0` identically.
            5. Beale-Kato-Majda (BKM) shear monitor flagging extreme vortex-stretching cores.
        """
        N = u_vel.shape[0]
        dtype = u_vel.dtype
        device = u_vel.device
        track_reservoir = e_sgs is not None
        e_old = e_sgs.clamp_min(0.0) if e_sgs is not None else torch.zeros(N, dtype=dtype, device=device)

        if edges.num_edges == 0 or self.sgs_flux_head is None or dt <= 0.0:
            zero_beta = torch.zeros(N, dtype=dtype, device=device)
            if not compute_stats:
                return u_vel, e_old, zero_beta, {}
            ke_before, e_sgs_before = torch.stack(
                [0.5 * (u_vel * u_vel).sum().detach(), e_old.sum().detach()]
            ).tolist()
            e_tot_before = ke_before + e_sgs_before
            return u_vel, e_old, zero_beta, {
                "ke_before": ke_before,
                "ke_after": ke_before,
                "e_sgs_before": e_sgs_before,
                "e_sgs_after": e_sgs_before,
                "e_tot_before": e_tot_before,
                "e_tot_after": e_tot_before,
                "momentum_drift": 0.0,
                "rev_flux_norm": 0.0,
                "backscatter_ke": 0.0,
                "max_shear_dt": 0.0,
                "bkm_triggered": 0.0,
                "mean_clumping_beta": 0.0,
            }

        src = edges.src
        dst = edges.dst
        ui = u_vel[src]
        uj = u_vel[dst]
        du = uj - ui
        du_norm = torch.sqrt((du * du).sum(dim=-1) + 1e-12)
        u_scale = robust_scale(torch.linalg.norm(u_vel, dim=-1), eps=1e-6)
        u_sq_scale = (u_scale * u_scale).clamp_min(1e-12)
        h_e = edges.rest_len.clamp_min(max(voxel_size, 1e-5))
        shear_rate = du_norm / h_e
        shear_dt = shear_rate * dt

        du_hat, _ = safe_unit(du, eps=1e-12)
        div_align = (du_hat * edges.edge_dir).sum(dim=-1).abs().clamp(0.0, 1.0)
        shear_align = torch.sqrt((1.0 - div_align * div_align).clamp_min(0.0))
        log_du = torch.log((du_norm + 1e-8 * u_scale) / u_scale).clamp(-8.0, 8.0)

        ei = e_old[src]
        ej = e_old[dst]
        e_mean_norm = (0.5 * (ei + ej) / u_sq_scale).clamp(0.0, 1e3)
        e_diff_norm = ((ei - ej).abs() / (ei + ej + 1e-6 * u_sq_scale)).clamp(0.0, 1.0)

        if k_wave is not None:
            k_avg = 0.5 * (k_wave[src] + k_wave[dst])
            k_hat, k_n = safe_unit(k_avg, eps=1e-12)
            has_k = (k_n.squeeze(-1) > 1e-10).to(dtype)
            wkb_edge_align = (k_hat * edges.edge_dir).sum(dim=-1).abs().clamp(0.0, 1.0) * has_k
            wkb_du_align = (k_hat * du_hat).sum(dim=-1).abs().clamp(0.0, 1.0) * has_k
        else:
            wkb_edge_align = torch.zeros_like(log_du)
            wkb_du_align = torch.zeros_like(log_du)

        # GEODE_SGS_SCALARS = 8 O(3)-invariant edge scalars
        feats = torch.stack(
            [
                log_du,
                torch.log1p(shear_dt.clamp(0.0, 1e3)),
                div_align,
                shear_align,
                torch.log1p(e_mean_norm),
                e_diff_norm,
                wkb_edge_align,
                wkb_du_align,
            ],
            dim=-1,
        )
        raw = self.sgs_flux_head(feats)  # (E, 4)

        nu_diss = F.softplus(raw[:, 0])
        c_raw = nu_diss * shear_dt.clamp(0.0, 10.0)

        # Track 19: Non-exponential optical clumping parameter beta in [0, GEODE_SGS_CLUMPING_MAX].
        # Exact zero at e_sgs == 0 (laminar flow -> standard Beer-Lambert law).
        if raw.shape[-1] >= 4:
            turb_gate = e_mean_norm / (e_mean_norm + 0.05)
            beta_edge = GEODE_SGS_CLUMPING_MAX * torch.sigmoid(raw[:, 3]) * turb_gate
            beta_sum = torch.zeros(N, dtype=dtype, device=device)
            beta_deg = torch.zeros(N, dtype=dtype, device=device)
            ones_b = torch.ones(edges.num_edges, dtype=dtype, device=device)
            beta_sum.index_add_(0, src, beta_edge)
            beta_sum.index_add_(0, dst, beta_edge)
            beta_deg.index_add_(0, src, ones_b)
            beta_deg.index_add_(0, dst, ones_b)
            # Zero out nodes whose own subgrid energy is strictly zero
            node_turb_mask = (e_old > 0.0).to(dtype)
            clumping_beta = (beta_sum / beta_deg.clamp_min(1.0)) * node_turb_mask
        else:
            clumping_beta = torch.zeros(N, dtype=dtype, device=device)

        # Step A — Reversible Gyroscopic Vortex-Tilting Poisson Bracket L = -L^T
        rev_flux_norm_t = torch.zeros((), dtype=dtype, device=device)
        if self.cfg.use_metriplectic_sgs:
            theta_rev = (
                self.cfg.sgs_rev_max_angle
                * torch.tanh(raw[:, 1])
                * torch.tanh(shear_dt.clamp(0.0, 10.0))
            )
            axis_raw = torch.linalg.cross(du, edges.edge_dir, dim=-1)
            axis_hat, axis_n = safe_unit(axis_raw, eps=1e-8 * u_scale)
            sin_gate = (axis_n.squeeze(-1) / (du_norm + 1e-8 * u_scale)).clamp(0.0, 1.0)
            omega_e = (theta_rev * sin_gate).unsqueeze(-1) * axis_hat
            R_e = so3_exp(omega_e)
            du_rot = torch.bmm(R_e, du.unsqueeze(-1)).squeeze(-1)

            node_deg = torch.zeros(N, dtype=dtype, device=device)
            ones_e = torch.ones(edges.num_edges, dtype=dtype, device=device)
            node_deg.index_add_(0, src, ones_e)
            node_deg.index_add_(0, dst, ones_e)
            alpha_e = 1.0 / torch.maximum(node_deg[src], node_deg[dst]).clamp_min(1.0)

            flux_rev = (0.5 * alpha_e).unsqueeze(-1) * (du - du_rot)
            delta_rev = torch.zeros_like(u_vel)
            delta_rev.index_add_(0, src, flux_rev)
            delta_rev.index_add_(0, dst, -flux_rev)
            u_rev = u_vel + delta_rev
            if compute_stats:
                rev_flux_norm_t = torch.linalg.norm(delta_rev).detach()
        else:
            u_rev = u_vel

        # Step B — Dissipative Conservative Flux M >= 0 (Gershgorin bound sum c_e <= 0.90 < 1)
        du_rev = u_rev[dst] - u_rev[src]
        deg_c = torch.zeros(N, dtype=dtype, device=device)
        deg_c.index_add_(0, src, c_raw)
        deg_c.index_add_(0, dst, c_raw)
        max_deg = torch.maximum(deg_c[src], deg_c[dst]).clamp_min(0.90)
        c_safe = c_raw * (0.90 / max_deg)

        flux_diss = c_safe.unsqueeze(-1) * du_rev
        delta_diss = torch.zeros_like(u_vel)
        delta_diss.index_add_(0, src, flux_diss)
        delta_diss.index_add_(0, dst, -flux_diss)
        u_mid = u_rev + delta_diss

        # Update subgrid turbulent energy reservoir e_sgs >= 0 from resolved KE cascade (branchless!)
        ke_vel_t = 0.5 * (u_vel * u_vel).sum()
        ke_mid_t = 0.5 * (u_mid * u_mid).sum()
        ke_drop_t = (ke_vel_t - ke_mid_t).clamp_min(0.0)

        decay_factor = math.exp(-max(visc_decay, 0.0) * dt)
        e_decayed = e_old * decay_factor
        edge_diss_w = c_safe * (du_rev * du_rev).sum(dim=-1)
        node_diss_w = torch.zeros(N, dtype=dtype, device=device)
        node_diss_w.index_add_(0, src, 0.5 * edge_diss_w)
        node_diss_w.index_add_(0, dst, 0.5 * edge_diss_w)
        w_sum = node_diss_w.sum()
        has_diss = w_sum > 1e-18
        e_cascade_raw = (cascade_fraction * ke_drop_t) * (node_diss_w / w_sum.clamp_min(1e-18))
        e_cascade = torch.where(has_diss, e_cascade_raw, torch.zeros_like(e_old))
        e_mid = (e_decayed + e_cascade).clamp_min(0.0)

        # Step C — Energy-Budgeted Controlled Shear Backscatter (e_sgs -> u, 100% branchless!)
        bs_ke_t = torch.zeros((), dtype=dtype, device=device)
        if self.cfg.use_metriplectic_sgs and track_reservoir:
            e_mid_total = e_mid.sum()
            has_e_mid = e_mid_total > 1e-12
            bs_gate = 0.5 * torch.sigmoid(raw[:, 2])
            e_edge_amp = torch.sqrt((0.5 * (e_mid[src] + e_mid[dst]) / u_sq_scale).clamp_min(0.0)).clamp(0.0, 2.0)
            du_mid = u_mid[dst] - u_mid[src]
            du_par = (du_mid * edges.edge_dir).sum(dim=-1, keepdim=True) * edges.edge_dir
            du_perp = du_mid - du_par
            c_bs = (bs_gate * e_edge_amp * c_safe.clamp_max(0.25)).clamp(0.0, 0.25)
            flux_bs = -c_bs.unsqueeze(-1) * du_perp
            delta_bs = torch.zeros_like(u_vel)
            delta_bs.index_add_(0, src, flux_bs)
            delta_bs.index_add_(0, dst, -flux_bs)

            e_avail = 0.5 * e_mid_total
            a_q = 0.5 * (delta_bs * delta_bs).sum()
            b_q = (u_mid * delta_bs).sum()
            dk_full = a_q + b_q
            need_cap = (dk_full > e_avail) & (a_q > 1e-18)
            disc = (b_q * b_q + 4.0 * a_q * e_avail).clamp_min(0.0)
            s_cap = ((-b_q + torch.sqrt(disc)) / (2.0 * a_q.clamp_min(1e-18))).clamp(0.0, 1.0)
            s_bs = torch.where(need_cap, s_cap, torch.ones_like(a_q))
            s_bs = torch.where(has_e_mid, s_bs, torch.zeros_like(a_q))

            u_new = u_mid + s_bs * delta_bs
            dk_actual = (0.5 * (u_new * u_new).sum() - ke_mid_t).clamp_min(0.0)
            e_mid_sum = e_mid_total.clamp_min(1e-18)
            deduct_frac = torch.where(has_e_mid, (dk_actual / e_mid_sum).clamp(0.0, 1.0), torch.zeros_like(e_mid_sum))
            e_new = (e_mid * (1.0 - deduct_frac)).clamp_min(0.0)
            if compute_stats:
                bs_ke_t = torch.where(has_e_mid, dk_actual, torch.zeros_like(dk_actual)).detach()
        else:
            u_new = u_mid
            e_new = e_mid

        if not compute_stats:
            return u_new, e_new, clumping_beta, {}

        (
            ke_before,
            e_sgs_before,
            ke_after,
            e_sgs_after,
            mom_drift,
            rev_flux_norm,
            bs_ke_val,
            max_shear_dt,
            mean_clump,
        ) = torch.stack(
            [
                ke_vel_t.detach(),
                e_old.sum().detach(),
                0.5 * (u_new * u_new).sum().detach(),
                e_new.sum().detach(),
                torch.linalg.norm((u_new - u_vel).sum(dim=0)).detach(),
                rev_flux_norm_t,
                bs_ke_t,
                shear_dt.max().detach(),
                clumping_beta.mean().detach(),
            ]
        ).tolist()
        e_tot_before = ke_before + e_sgs_before
        e_tot_after = ke_after + e_sgs_after
        return u_new, e_new, clumping_beta, {
            "ke_before": ke_before,
            "ke_after": ke_after,
            "e_sgs_before": e_sgs_before,
            "e_sgs_after": e_sgs_after,
            "e_tot_before": e_tot_before,
            "e_tot_after": e_tot_after,
            "momentum_drift": mom_drift,
            "rev_flux_norm": rev_flux_norm,
            "backscatter_ke": bs_ke_val,
            "max_shear_dt": max_shear_dt,
            "bkm_triggered": 1.0 if max_shear_dt > bkm_limit else 0.0,
            "mean_clumping_beta": mean_clump,
        }

    def apply_metriplectic_sgs(
        self,
        u_vel: Tensor,
        edges: SheafEdgeBatch,
        dt: float,
        voxel_size: float,
        e_sgs: Optional[Tensor] = None,
        bkm_limit: float = 0.8,
        visc_decay: float = 0.25,
        cascade_fraction: float = 0.65,
        k_wave: Optional[Tensor] = None,
        *,
        compute_stats: bool = True,
    ) -> tuple[Tensor, Tensor, dict[str, float]]:
        """Track 10 — Metriplectic / GENERIC (L, M, e_sgs) Wave-Packet SGS Turbulence Closure."""
        u_new, e_new, _beta, stats = self.apply_metriplectic_sgs_with_clumping(
            u_vel,
            edges,
            dt=dt,
            voxel_size=voxel_size,
            e_sgs=e_sgs,
            bkm_limit=bkm_limit,
            visc_decay=visc_decay,
            cascade_fraction=cascade_fraction,
            k_wave=k_wave,
            compute_stats=compute_stats,
        )
        return u_new, e_new, stats

    def apply_sgs_flux(
        self,
        u_vel: Tensor,
        edges: SheafEdgeBatch,
        dt: float,
        voxel_size: float,
        bkm_limit: float = 0.8,
        k_wave: Optional[Tensor] = None,
    ) -> tuple[Tensor, dict[str, float]]:
        """Backward-compatible wrapper applying Metriplectic SGS without external e_sgs reservoir."""
        u_new, _e_new, stats = self.apply_metriplectic_sgs(
            u_vel, edges, dt=dt, voxel_size=voxel_size, e_sgs=None, bkm_limit=bkm_limit, k_wave=k_wave
        )
        return u_new, stats

    @staticmethod
    def record_applied_step(
        graph: SheafGraph,
        next_state: GeodeStepState,
        dq_proposed: Tensor,
        dq_applied: Tensor,
        hierarchy: Optional[AmgHierarchy] = None,
    ) -> GeodeStepState:
        """Record actual post-DAT/CCD displacement and Primal-Dual truncation residual."""
        if (
            hierarchy is not None
            and hierarchy.gauge_map is not None
            and hierarchy.gauge_map.matches_external(dq_proposed)
        ):
            gm = hierarchy.gauge_map
            lvl0 = hierarchy.levels[0]
            assert lvl0.D_sqrt is not None
            dq_prop_g = gm.pack_disp(dq_proposed)
            dq_app_g = gm.pack_disp(dq_applied)
            s_applied = torch.bmm(lvl0.D_sqrt, dq_app_g.unsqueeze(-1)).squeeze(-1)
            r_trunc_g = dq_prop_g - dq_app_g
            r_trunc_tilde = torch.bmm(lvl0.D_sqrt, r_trunc_g.unsqueeze(-1)).squeeze(-1)
            prop_n = torch.linalg.norm(dq_prop_g, dim=-1)
            trunc_n = torch.linalg.norm(r_trunc_g, dim=-1)
            trunc_ratio = (trunc_n / (prop_n + 1e-12)).clamp(0.0, 1.0)
        else:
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
