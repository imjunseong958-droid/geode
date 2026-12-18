"""GEODE v3: Phi-Gated Spectral-Split Polynomial SA-AMG Equivariant SPD Neural Optimizer.

Mathematical upgrades in v3:
    1. Exact Directional Stiffness-Mass Subspace Decomposition (Phi-Gating):
           M_l = D_l^{-1/2} D_{mass,l} D_l^{-1/2} in [0, I],   Phi_l = I - M_l in [0, I]
           P_l(v) = eps v + (1 - eps) M_l v
                  + Phi_l [ P_{diag,l}(Phi_l v)
                          + S_l ( P_{smooth,l}(S_l Phi_l v) + gamma_{l+1} R_l^T P_{l+1}(R_l S_l Phi_l v) ) ]
       - Uncoupled inertia-dominated axes (e.g. flat cloth normal, small-dt free motion)
         automatically receive exact unit inverse (M_l -> I) with ZERO coarse overshoot!
       - Stiff coupled axes (in-plane cloth, volumetric tet, rigid glue, fluid pressure)
         receive full multi-scale SA-AMG amplification!
    2. Coarsest-Level Adjoint Horner Polynomial SPD Solve (M = 5, only +5 scalar params):
           P_{coarse}(v) = ... + Phi_L ( sum_{m=1}^M alpha_m S_L^m P_{smooth,L}(S_L^m Phi_L v) )
       Propagates global low-frequency equilibrium across 16-block towers, 48x48 cloths,
       and fluid columns in ONE V-cycle while staying 100% strictly global SPD and O(3)-equivariant!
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
    AmgHierarchy,
    AmgLevel,
    SheafEdgeBatch,
    SheafGraph,
    prolongate_vec,
    restrict_vec,
)

# Exact scalar input feature dimensions for GEODE v3 NodeMLP and EdgeMLP.
GEODE_NODE_SCALARS = 22
GEODE_EDGE_SCALARS = 11


@dataclass
class GeodeConfig:
    """Configuration for the scalable GEODE v3 family (Nano / Core / Pro) + paper ablations."""

    hidden_node: int = 64  # Nano=32, Core=64, Pro=96
    hidden_edge: int = 24  # Nano=16, Core=24, Pro=32
    mem_dim: int = 8  # Nano=4, Core=8, Pro=16 (pure O(3)-invariant scalar GRU memory)
    num_levels: int = 3  # Nano/Core=3, Pro=4
    coarse_poly_order: int = 5  # Coarsest-level symmetric Neumann/Horner SPD order (N <= 16)
    spd_floor: float = 0.05  # Strict minimum eigenvalue eps_min > 0 of P_theta
    edge_gain_max: float = 0.45  # Spectral stability bound keeping S_l in [0.10, 1.00]
    momentum_max_ratio: float = 0.75  # Guarantees <g, dq> <= -(1 - eta) <g, P_theta g> < 0

    # Paper ablation switches (all True for full GEODE v3)
    use_multigrid: bool = True
    use_phi_gating: bool = True
    use_anisotropic_edge: bool = True
    use_r_trunc_feedback: bool = True
    use_scalar_memory: bool = True
    use_momentum_head: bool = True
    use_rank_spd_basis: bool = True

    @classmethod
    def nano(cls) -> "GeodeConfig":
        return cls(hidden_node=32, hidden_edge=16, mem_dim=4, num_levels=3)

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
    """Frozen linear operator coefficients at level l for exact SPD application."""

    level: AmgLevel
    # Symmetric anisotropic smoothing filter S_l parameters
    edge_w_par: Tensor  # (E,)
    edge_w_perp: Tensor  # (E,)
    edge_norm_scale: Tensor  # (E,)
    # Spectral-Split local SPD weights:
    #   P_diag[i]   = c_diag0 * I + sum_r c_rank[r] u_r u_r^T   (unfiltered high-freq)
    #   P_smooth[i] = c_smooth0 * I + 0.5 * sum_r c_rank[r] u_r u_r^T (mid-freq smoothed)
    c_diag0: Tensor  # (N_l,) > 0
    c_smooth0: Tensor  # (N_l,) >= 0
    c_rank: Tensor  # (N_l, 4) >= 0
    u_basis: Tensor  # (N_l, 4, 3) unit vectors
    coarse_gain: Tensor  # learned positive scalar tensor gamma_{l+1} > 0
    inv_sqrt_deg: Tensor  # (N_l,) d_i^{-1/2} for exact normalized Laplacian
    # Head-2 momentum vector at level 0
    d_mom: Optional[Tensor] = None  # (N_l, 3)


def _apply_j(J: Optional[Tensor], v: Tensor, idx: Tensor) -> Tensor:
    vi = v[idx]
    if J is None:
        return vi
    return torch.bmm(J, vi.unsqueeze(-1)).squeeze(-1)


def _apply_jt_scatter(
    J: Optional[Tensor], m_e: Tensor, idx: Tensor, num_nodes: int
) -> Tensor:
    contrib = m_e if J is None else torch.bmm(J.transpose(-1, -2), m_e.unsqueeze(-1)).squeeze(-1)
    out = torch.zeros((num_nodes, 3), dtype=m_e.dtype, device=m_e.device)
    out.index_add_(0, idx, contrib)
    return out


def _edge_degree_norm(
    edges: SheafEdgeBatch, num_nodes: int, dtype: torch.dtype, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Return (edge_norm_scale, inv_sqrt_deg) for the exact symmetric normalized Laplacian.

    Using (B_hat v)_e = sqrt(w_e) * (v_i / sqrt(d_i) - v_j / sqrt(d_j)) guarantees:
      1. Exact symmetry & universal spectral bound lambda(B_hat^T B_hat) in [0, 2] on ANY graph.
      2. Exact nullspace on physical constant modes v_i ~ sqrt(d_i) c (even at boundaries/contrasts!).
      3. Strict scale invariance under w_e -> lam * w_e.
    """
    if edges.num_edges == 0:
        return (
            torch.empty(0, dtype=dtype, device=device),
            torch.ones(num_nodes, dtype=dtype, device=device),
        )
    w = edges.stiffness.clamp_min(1e-12)
    deg = torch.zeros(num_nodes, dtype=dtype, device=device)
    deg.index_add_(0, edges.src, w)
    deg.index_add_(0, edges.dst, w)
    inv_sqrt_deg = torch.where(deg > 1e-12, deg.clamp_min(1e-12).rsqrt(), torch.ones_like(deg))
    edge_norm_scale = w * inv_sqrt_deg[edges.src] * inv_sqrt_deg[edges.dst]
    return edge_norm_scale, inv_sqrt_deg


def _anisotropic_neighbor_summary(
    v: Tensor,
    edges: SheafEdgeBatch,
    inv_sqrt_deg: Tensor,
    use_anisotropic: bool,
) -> tuple[Tensor, Tensor]:
    """Compute 1-hop normalized axial (parallel) and transverse neighbor vector summaries."""
    N = v.shape[0]
    if edges.num_edges == 0:
        z = torch.zeros_like(v)
        return z, z
    v_sc = v * inv_sqrt_deg.unsqueeze(-1)
    vi = _apply_j(edges.J_src, v_sc, edges.src)
    vj = _apply_j(edges.J_dst, v_sc, edges.dst)
    diff = vj - vi
    w = edges.stiffness.clamp_min(1e-12).unsqueeze(-1)

    if use_anisotropic:
        e_hat = edges.edge_dir
        proj = (diff * e_hat).sum(dim=-1, keepdim=True) * e_hat
        diff_par = w * proj
        diff_perp = w * (diff - proj)
    else:
        diff_par = w * diff
        diff_perp = torch.zeros_like(diff)

    out_par = (
        _apply_jt_scatter(edges.J_src, diff_par, edges.src, N)
        - _apply_jt_scatter(edges.J_dst, diff_par, edges.dst, N)
    ) * inv_sqrt_deg.unsqueeze(-1)
    out_perp = (
        _apply_jt_scatter(edges.J_src, diff_perp, edges.src, N)
        - _apply_jt_scatter(edges.J_dst, diff_perp, edges.dst, N)
    ) * inv_sqrt_deg.unsqueeze(-1)
    return out_par, out_perp


def _apply_symmetric_sheaf_filter(
    v: Tensor,
    edges: SheafEdgeBatch,
    w_par: Tensor,
    w_perp: Tensor,
    inv_sqrt_deg: Tensor,
    free_mask: Tensor,
    use_anisotropic: bool,
) -> Tensor:
    """Apply exact symmetric normalized Sheaf smoother S_l(v) = v - B_hat^T M_e B_hat v.

    Because 0 <= w_par, w_perp <= 0.45 and lambda(B_hat^T B_hat) in [0, 2], S_l is strictly
    symmetric positive definite with eigenvalues guaranteed in [0.10, 1.00] on ANY graph!
    """
    mask = free_mask.unsqueeze(-1).to(v.dtype)
    v_free = v * mask
    if edges.num_edges == 0:
        return v_free

    N = v.shape[0]
    inv_d = inv_sqrt_deg.unsqueeze(-1)
    v_sc = v_free * inv_d
    b_v = _apply_j(edges.J_src, v_sc, edges.src) - _apply_j(edges.J_dst, v_sc, edges.dst)
    if use_anisotropic:
        e_hat = edges.edge_dir
        b_par = (b_v * e_hat).sum(dim=-1, keepdim=True) * e_hat
        b_perp = b_v - b_par
        mb = w_par.unsqueeze(-1) * b_par + w_perp.unsqueeze(-1) * b_perp
    else:
        mb = w_par.unsqueeze(-1) * b_v

    w_mb = edges.stiffness.clamp_min(1e-12).unsqueeze(-1) * mb
    lap = (
        _apply_jt_scatter(edges.J_src, w_mb, edges.src, N)
        - _apply_jt_scatter(edges.J_dst, w_mb, edges.dst, N)
    ) * inv_d
    return (v_free - lap) * mask


def _apply_local_spd(
    v: Tensor,
    c0: Tensor,
    c_rank: Tensor,
    u_basis: Tensor,
    free_mask: Tensor,
    use_rank_spd: bool,
    rank_scale: float = 1.0,
) -> Tensor:
    """Apply node-local rank-4 SPD metric P_loc[i] v_i = c0[i] v_i + s * sum_r c_r (u_r . v_i) u_r."""
    out = c0.unsqueeze(-1) * v
    if use_rank_spd and rank_scale > 0.0:
        dots = (u_basis * v.unsqueeze(-2)).sum(dim=-1)
        weighted = (rank_scale * c_rank * dots).unsqueeze(-1) * u_basis
        out = out + weighted.sum(dim=-2)
    return out * free_mask.unsqueeze(-1).to(v.dtype)


class GeodeLinearOperator:
    """Frozen, exact global Symmetric Positive-Definite (SPD) Spectral-Split SA-AMG operator.

    At every level l:
        P_l(v) = eps * v
               + P_{diag,l}(v)
               + S_l( P_{smooth,l}(S_l v) + gamma_{l+1} R_l^T P_{l+1}(R_l S_l v) )
    Strictly symmetric (<u, P v> == <v, P u>) and strictly positive definite (<v, P v> > 0)
    for EVERY possible parameter tensor theta, with zero staircase cluster-boundary spikes!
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

        use_phi = cfg.use_phi_gating and (lvl.M_tilde is not None) and (lvl.Phi_blocks is not None)
        if use_phi:
            assert lvl.M_tilde is not None and lvl.Phi_blocks is not None
            M_l = lvl.M_tilde
            Phi_l = lvl.Phi_blocks
            v_phi = self._bmv(Phi_l, v_free)
            # Exact inertia inverse on mass-dominated subspace + strict eps floor:
            #   eps*I + (1 - eps)*M_l >= eps*I > 0 unconditionally!
            base_out = cfg.spd_floor * v_free + (1.0 - cfg.spd_floor) * self._bmv(M_l, v_free)
            diag_phi = _apply_local_spd(
                v_phi,
                cache.c_diag0,
                cache.c_rank,
                cache.u_basis,
                free_mask,
                cfg.use_rank_spd_basis,
                rank_scale=1.0,
            )
            diag_out = base_out + self._bmv(Phi_l, diag_phi)
        else:
            Phi_l = None
            v_phi = v_free
            diag_out = cfg.spd_floor * v_free + _apply_local_spd(
                v_free,
                cache.c_diag0,
                cache.c_rank,
                cache.u_basis,
                free_mask,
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
            # Exact Adjoint Horner Polynomial SPD Coarse Solve on the tiny coarsest level (N <= 16):
            #   sum_{m=1..M} alpha_m * S_L^m P_{smooth,L}(S_L^m v_phi)  (100% strictly symmetric PSD!)
            alphas = F.softplus(poly_logits)
            M = alphas.numel()
            us: list[Tensor] = []
            u_cur = v_phi
            for _ in range(M):
                u_cur = _apply_symmetric_sheaf_filter(
                    u_cur,
                    lvl.edges,
                    cache.edge_w_par,
                    cache.edge_w_perp,
                    cache.inv_sqrt_deg,
                    free_mask,
                    cfg.use_anisotropic_edge,
                )
                us.append(u_cur)
            w_acc = torch.zeros_like(v_phi)
            for m in range(M - 1, -1, -1):
                y_m = alphas[m] * _apply_local_spd(
                    us[m],
                    cache.c_smooth0,
                    cache.c_rank,
                    cache.u_basis,
                    free_mask,
                    cfg.use_rank_spd_basis,
                    rank_scale=0.5,
                )
                w_acc = _apply_symmetric_sheaf_filter(
                    w_acc + y_m,
                    lvl.edges,
                    cache.edge_w_par,
                    cache.edge_w_perp,
                    cache.inv_sqrt_deg,
                    free_mask,
                    cfg.use_anisotropic_edge,
                )
            smooth_raw = w_acc
        else:
            # Fine / intermediate level: symmetric pre-smooth -> mid SPD + coarse V-cycle -> post-smooth
            sv = _apply_symmetric_sheaf_filter(
                v_phi,
                lvl.edges,
                cache.edge_w_par,
                cache.edge_w_perp,
                cache.inv_sqrt_deg,
                free_mask,
                cfg.use_anisotropic_edge,
            )
            mid_and_coarse = _apply_local_spd(
                sv,
                cache.c_smooth0,
                cache.c_rank,
                cache.u_basis,
                free_mask,
                cfg.use_rank_spd_basis,
                rank_scale=0.5,
            )
            if cfg.use_multigrid and lvl_idx + 1 < len(self.caches):
                next_lvl = self.caches[lvl_idx + 1].level
                v_coarse = restrict_vec(sv, next_lvl)
                u_coarse = self._apply_level(lvl_idx + 1, v_coarse)
                mid_and_coarse = (
                    mid_and_coarse + (cache.coarse_gain * prolongate_vec(u_coarse, next_lvl)) * mask
                )
            smooth_raw = _apply_symmetric_sheaf_filter(
                mid_and_coarse,
                lvl.edges,
                cache.edge_w_par,
                cache.edge_w_perp,
                cache.inv_sqrt_deg,
                free_mask,
                cfg.use_anisotropic_edge,
            )

        smooth_out = self._bmv(Phi_l, smooth_raw) if (use_phi and Phi_l is not None) else smooth_raw
        return (diag_out + smooth_out) * mask

    def apply_physical(self, r_phys: Tensor) -> Tensor:
        """Apply exact physical SPD preconditioner z = D^{-1/2} P_theta(D^{-1/2} r)."""
        r_tilde = self.graph.whiten_grad(r_phys, self.D_inv_sqrt, self.R6_inv_sqrt)
        z_tilde = self.apply_whitened(r_tilde)
        return self.graph.unwhiten_disp(z_tilde, self.D_inv_sqrt, self.R6_inv_sqrt)


class GeodeSolver(nn.Module):
    """GEODE v3 unified multiphysics neural iterative optimizer & SPD preconditioner."""

    def __init__(self, cfg: Optional[GeodeConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or GeodeConfig.core()
        hn = self.cfg.hidden_node
        he = self.cfg.hidden_edge
        dm = self.cfg.mem_dim if self.cfg.use_scalar_memory else 0

        # Tiny symmetric EdgeMLP: strictly invariant to swapping edge endpoints (i <-> j).
        self.edge_mlp = nn.Sequential(
            nn.Linear(GEODE_EDGE_SCALARS, he),
            nn.SiLU(),
            nn.Linear(he, he),
            nn.SiLU(),
            nn.Linear(he, 2),  # (w_par, w_perp)
        )

        # Tiny O(3)-invariant scalar NodeMLP shared across ALL multigrid levels (RG sharing).
        node_in = GEODE_NODE_SCALARS + dm
        self.node_enc = nn.Sequential(
            nn.Linear(node_in, hn),
            nn.SiLU(),
            nn.Linear(hn, hn),
            nn.SiLU(),
        )
        # Head 1: Spectral-Split SPD parameters (c_diag0, c_smooth0, + 4 rank-1 weights).
        self.spd_head = nn.Linear(hn, 6)
        # Head 2: Per-node momentum & tangential contact slide scalars (beta_s1, beta_s2, beta_r_perp).
        self.mom_head = nn.Linear(hn, 3)

        # Learned positive per-level coarse V-cycle gains gamma_l = softplus(coarse_gain_logits[l]).
        n_coarse_gains = max(self.cfg.num_levels - 1, 1) if self.cfg.use_multigrid else 0
        if n_coarse_gains > 0:
            self.coarse_gain_logits: Optional[nn.Parameter] = nn.Parameter(
                torch.full((n_coarse_gains,), 0.30)  # softplus(0.30) ~= 0.85
            )
        else:
            self.coarse_gain_logits = None

        # Learned positive coarsest-level polynomial SPD weights alpha_m = softplus(coarse_poly_logits[m]).
        n_poly = self.cfg.coarse_poly_order if self.cfg.use_multigrid else 0
        if n_poly > 0:
            self.coarse_poly_logits: Optional[nn.Parameter] = nn.Parameter(
                torch.full((n_poly,), 0.40)  # softplus(0.40) ~= 0.91
            )
        else:
            self.coarse_poly_logits = None

        # Pure scalar GRU-style memory update (preserves exact O(3) equivariance).
        if dm > 0:
            self.mem_gate = nn.Linear(hn + dm, dm)
            self.mem_cand = nn.Linear(hn + dm, dm)
        else:
            self.mem_gate = None
            self.mem_cand = None

        self._init_near_spectral_jacobi()

    def _init_near_spectral_jacobi(self) -> None:
        """Initialize as a well-calibrated Phi-gated damped Jacobi + SA-AMG polynomial V-cycle."""
        with torch.no_grad():
            # Symmetric smoother S_l = I - B_hat^T M_e B_hat starts at w ~= 0.30 (optimal 2D/3D smoother)
            nn.init.zeros_(self.edge_mlp[-1].weight)
            nn.init.constant_(self.edge_mlp[-1].bias, 0.70)  # 0.45 * sigmoid(0.70) ~= 0.301
            # Spectral split on stiff subspace: c_diag0 ~= 0.49, c_smooth0 ~= 0.53, rank-1 small positive
            nn.init.normal_(self.spd_head.weight, std=0.02)
            self.spd_head.bias.copy_(torch.tensor([-0.45, -0.35, -3.0, -3.0, -3.5, -3.0]))
            # Momentum starts near zero for clean initial stability
            nn.init.zeros_(self.mom_head.weight)
            nn.init.zeros_(self.mom_head.bias)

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
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Compute symmetric, O(3)-invariant, scale-invariant edge weights (w_par, w_perp)."""
        edges = level.edges
        dtype = g_tilde.dtype
        device = g_tilde.device
        edge_norm_scale, inv_sqrt_deg = _edge_degree_norm(edges, level.num_nodes, dtype, device)
        if edges.num_edges == 0:
            z = torch.empty(0, dtype=dtype, device=device)
            return z, z, edge_norm_scale, inv_sqrt_deg

        gi = g_tilde[edges.src]
        gj = g_tilde[edges.dst]
        gi_hat, gi_n = safe_unit(gi, eps=1e-12)
        gj_hat, gj_n = safe_unit(gj, eps=1e-12)

        li = torch.log((gi_n.squeeze(-1) + 1e-12 * s_rob) / s_rob).clamp(-10.0, 10.0)
        lj = torch.log((gj_n.squeeze(-1) + 1e-12 * s_rob) / s_rob).clamp(-10.0, 10.0)

        cos_g = (gi_hat * gj_hat).sum(dim=-1).clamp(-1.0, 1.0)
        diff_g = gj - gi
        diff_g_hat, _ = safe_unit(diff_g, eps=1e-12)
        align_axis = (diff_g_hat * edges.edge_dir).sum(dim=-1).abs().clamp(0.0, 1.0)

        ek = edges.edge_kind
        is_elastic = (ek == 0).to(dtype)
        is_bend = (ek == 1).to(dtype)
        is_contact = (ek == 2).to(dtype)
        is_couple = (ek == 3).to(dtype)

        edge_feats = torch.stack(
            [
                edge_norm_scale.clamp(0.0, 2.0),
                edges.strain.clamp(-5.0, 5.0),
                cos_g,
                align_axis,
                0.5 * (li + lj),
                (li - lj).abs(),
                torch.full_like(cos_g, lvl_frac),
                is_elastic,
                is_bend,
                is_contact,
                is_couple,
            ],
            dim=-1,
        )

        raw = self.edge_mlp(edge_feats)
        gain = self.cfg.edge_gain_max
        # Positive w in (0, 0.45) guarantees S_l = I - B_hat^T M_e B_hat has spectrum in [0.10, 1.00]!
        w_par = gain * torch.sigmoid(raw[:, 0])
        w_perp = gain * torch.sigmoid(raw[:, 1])
        return w_par, w_perp, edge_norm_scale, inv_sqrt_deg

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
        """Compute O(3)-invariant node features, Spectral-Split SPD basis, and updated memory."""
        N = level.num_nodes
        dtype = g_tilde.dtype
        device = g_tilde.device
        lvl_frac = float(lvl_idx) / float(max(num_levels - 1, 1))
        eps_s = 1e-12 * s_rob

        w_par, w_perp, edge_norm_scale, inv_sqrt_deg = self._extract_level_edge_weights(
            level, g_tilde, s_rob, lvl_frac
        )
        g_nbr_par, g_nbr_perp = _anisotropic_neighbor_summary(
            g_tilde, level.edges, inv_sqrt_deg, self.cfg.use_anisotropic_edge
        )

        # Clean active-contact gating on r_trunc: strictly 0 when no DAT truncation occurred!
        has_trunc = (trunc_ratio > 1e-4).to(dtype)
        rt_in = (
            r_trunc_tilde * has_trunc.unsqueeze(-1)
            if self.cfg.use_r_trunc_feedback
            else torch.zeros_like(r_trunc_tilde)
        )
        tr_feat = trunc_ratio.clamp(0.0, 1.0) * has_trunc if self.cfg.use_r_trunc_feedback else torch.zeros_like(trunc_ratio)

        g_hat, g_n = safe_unit(g_tilde, eps=1e-12)
        s1_hat, s1_n = safe_unit(s1_tilde, eps=1e-12)
        s2_hat, s2_n = safe_unit(s2_tilde, eps=1e-12)
        y_hat, y_n = safe_unit(y_tilde, eps=1e-12)
        rt_hat, rt_n = safe_unit(rt_in, eps=1e-12)
        gp_hat, gp_n = safe_unit(g_nbr_par, eps=1e-12)
        gt_hat, gt_n = safe_unit(g_nbr_perp, eps=1e-12)

        g_denom = g_n.squeeze(-1) + 1e-4 * s_rob
        s1_denom = s1_n.squeeze(-1) + 1e-4 * s_rob

        log_g = torch.log((g_n.squeeze(-1) + eps_s) / s_rob).clamp(-10.0, 10.0)
        ratio_s1 = torch.log1p((s1_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_s2 = torch.log1p((s2_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_y = torch.log1p((y_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_rt = torch.log1p((rt_n.squeeze(-1) / s1_denom).clamp(0.0, 1e4)) * has_trunc
        ratio_gp = torch.log1p((gp_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_gt = torch.log1p((gt_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))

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
        d_trace = (level.D_phys[:, 0, 0] + level.D_phys[:, 1, 1] + level.D_phys[:, 2, 2]).clamp_min(1e-12)
        d_frob = torch.sqrt((level.D_phys * level.D_phys).sum(dim=(-1, -2)).clamp_min(1e-24))
        aniso = ((d_frob / d_trace) * 1.7320508 - 1.0).clamp(0.0, 2.0)

        iter_decay = torch.full((N,), 1.0 / (1.0 + 0.5 * float(iteration)), dtype=dtype, device=device)
        lvl_feat = torch.full((N,), lvl_frac, dtype=dtype, device=device)
        fk = level.fiber_kind
        is_rigid_lin = (fk == 1).to(dtype)
        is_rigid_ang = (fk == 2).to(dtype)
        is_rod_frame = (fk == 3).to(dtype)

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
        c_diag0 = F.softplus(spd_raw[:, 0]) + 1e-4
        c_smooth0 = F.softplus(spd_raw[:, 1])
        c_rank = F.softplus(spd_raw[:, 2:6])
        # Gate the r_trunc rank-1 channel strictly by active contact truncation
        c_rank = torch.stack(
            [c_rank[:, 0], c_rank[:, 1], c_rank[:, 2] * has_trunc, c_rank[:, 3]], dim=-1
        )

        u_basis = torch.stack([s1_hat, y_hat, rt_hat, gp_hat], dim=-2)  # (N, 4, 3)

        d_mom = None
        if lvl_idx == 0 and self.cfg.use_momentum_head:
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
            edge_norm_scale=edge_norm_scale,
            c_diag0=c_diag0,
            c_smooth0=c_smooth0,
            c_rank=c_rank,
            u_basis=u_basis,
            coarse_gain=c_gain_t,
            inv_sqrt_deg=inv_sqrt_deg,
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
        """Build the exact global SPD Spectral-Split SA-AMG operator P_theta."""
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
        op, next_state, g_tilde = self.build_operator(
            graph, hierarchy, g_phys, state=state, iteration=iteration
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
        return dq_phys, op, next_state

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
