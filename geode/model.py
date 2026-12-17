"""GEODE: Gauge-Equivariant Operator for Deformable & Rigid Equilibrium.

Mathematical architecture:
    1. Exact O(3) Equivariance via Weyl's First Fundamental Theorem (Tensor Basis):
       Node and edge MLPs consume ONLY O(3)-invariant, energy-scale-invariant scalars.
    2. Block Jacobi-Riemannian Metric Whitening (D^{-1/2}):
       Eliminates diagonal mass/stiffness conditioning and unifies all mechanical DOFs
       (cloth, tet FEM, Cosserat rods, SE(3) rigid bodies, Dirac coupling ports) into
       dimensionless sqrt(Joule) coordinates.
    3. Structurally Symmetric Positive-Definite (SPD) Multigrid Operator P_theta:
           P_l(v) = eps_min * v + S_l( P_{loc,l}( S_l(v) ) ) + R_l^T P_{l+1}( R_l v )
       where:
           - S_l = I - B_l^T M_e B_l is a symmetric anisotropic (axial vs transverse)
             edge-gated Sheaf filter (S_l = S_l^T),
           - P_{loc,l}[i] = c_0 I_3 + sum_{r=1}^4 c_r u_{i,r} u_{i,r}^T > 0 is a Weyl
             rank-4 anisotropic SPD local metric,
           - (R_l, R_l^T) are exact Galerkin whitened AMG adjoints.
       Theorem: For ANY parameters theta, P_theta = P_theta^T > 0 globally!
    4. Primal-Dual Contact Feedback:
       Feeds DAT/CCD truncation residual r_trunc = dq_proposed - dq_applied into the
       equivariant basis so blocked vertices slide tangentially on the next iteration.
    5. Dual-Head Mode:
       - Head 1 (P_theta > 0): standalone descent core AND exact PCG / IFT-Adjoint preconditioner.
       - Head 2 (d_mom): learned per-node momentum + tangential slide with closed-form
         descent projection guaranteeing <g, dq> <= -(1 - eta) <g, P_theta g> < 0.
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

# Exact scalar input feature dimensions for GEODE NodeMLP and EdgeMLP.
GEODE_NODE_SCALARS = 22
GEODE_EDGE_SCALARS = 11


@dataclass
class GeodeConfig:
    """Configuration for the scalable GEODE family (Nano / Core / Pro) + paper ablations."""

    hidden_node: int = 64  # Nano=32, Core=64, Pro=96
    hidden_edge: int = 24  # Nano=16, Core=24, Pro=32
    mem_dim: int = 8  # Nano=4, Core=8, Pro=16 (pure O(3)-invariant scalar GRU memory)
    num_levels: int = 3  # Nano/Core=3, Pro=4
    spd_floor: float = 0.05  # Strict minimum eigenvalue eps_min > 0 of P_theta
    edge_gain_max: float = 0.40  # Spectral stability bound on symmetric edge filter S_l
    momentum_max_ratio: float = 0.75  # Guarantees <g, dq> <= -(1 - eta) <g, P_theta g> < 0

    # Paper ablation switches (all True for full GEODE)
    use_multigrid: bool = True
    use_anisotropic_edge: bool = True
    use_r_trunc_feedback: bool = True
    use_scalar_memory: bool = True
    use_momentum_head: bool = True
    use_rank_spd_basis: bool = True  # False => isotropic scalar P_loc = c_0 * I_3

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
    # Symmetric edge filter parameters
    edge_w_par: Tensor  # (E,)
    edge_w_perp: Tensor  # (E,)
    edge_norm_scale: Tensor  # (E,) = 1 / sqrt(deg_i * deg_j)
    # Local rank-4 SPD metric parameters
    c0: Tensor  # (N_l,) > 0
    c_rank: Tensor  # (N_l, 4) >= 0
    u_basis: Tensor  # (N_l, 4, 3) unit vectors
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


def _edge_degree_norm(edges: SheafEdgeBatch, num_nodes: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    """Symmetric degree normalization 1 / sqrt(w_deg[i] * w_deg[j]) keeping S_l spectrally bounded."""
    if edges.num_edges == 0:
        return torch.empty(0, dtype=dtype, device=device)
    w = edges.stiffness.clamp_min(1e-12)
    deg = torch.zeros(num_nodes, dtype=dtype, device=device)
    deg.index_add_(0, edges.src, w)
    deg.index_add_(0, edges.dst, w)
    return w / torch.sqrt(deg[edges.src].clamp_min(1e-12) * deg[edges.dst].clamp_min(1e-12))


def _anisotropic_neighbor_summary(
    v: Tensor,
    edges: SheafEdgeBatch,
    edge_norm_scale: Tensor,
    use_anisotropic: bool,
) -> tuple[Tensor, Tensor]:
    """Compute 1-hop stiffness-weighted axial (parallel) and transverse neighbor vector summaries."""
    N = v.shape[0]
    if edges.num_edges == 0:
        z = torch.zeros_like(v)
        return z, z
    vi = _apply_j(edges.J_src, v, edges.src)
    vj = _apply_j(edges.J_dst, v, edges.dst)
    diff = vj - vi  # (E, 3)
    w = edge_norm_scale.unsqueeze(-1)  # (E, 1)

    if use_anisotropic:
        e_hat = edges.edge_dir  # (E, 3)
        proj = (diff * e_hat).sum(dim=-1, keepdim=True) * e_hat
        diff_par = w * proj
        diff_perp = w * (diff - proj)
    else:
        diff_par = w * diff
        diff_perp = torch.zeros_like(diff)

    out_par = _apply_jt_scatter(edges.J_src, diff_par, edges.src, N) - _apply_jt_scatter(
        edges.J_dst, diff_par, edges.dst, N
    )
    out_perp = _apply_jt_scatter(edges.J_src, diff_perp, edges.src, N) - _apply_jt_scatter(
        edges.J_dst, diff_perp, edges.dst, N
    )
    return out_par, out_perp


def _apply_symmetric_sheaf_filter(
    v: Tensor,
    edges: SheafEdgeBatch,
    w_par: Tensor,
    w_perp: Tensor,
    edge_norm_scale: Tensor,
    free_mask: Tensor,
    use_anisotropic: bool,
) -> Tensor:
    """Apply exact symmetric edge-gated Sheaf filter S_l(v) = v - B^T M_e B v.

    Mathematical guarantee:
        For any scalar edge weights (w_par, w_perp) invariant to endpoint swap (i <-> j),
        B_e v = J_i v_i - J_j v_j and M_e = w_par (e e^T) + w_perp (I - e e^T) = M_e^T,
        so <u, S_l v> = <u, v> - sum_e scale_e (B_e u)^T M_e (B_e v) = <v, S_l u>.
    """
    mask = free_mask.unsqueeze(-1).to(v.dtype)
    v_free = v * mask
    if edges.num_edges == 0:
        return v_free

    N = v.shape[0]
    b_v = _apply_j(edges.J_src, v_free, edges.src) - _apply_j(edges.J_dst, v_free, edges.dst)
    if use_anisotropic:
        e_hat = edges.edge_dir
        b_par = (b_v * e_hat).sum(dim=-1, keepdim=True) * e_hat
        b_perp = b_v - b_par
        mb = w_par.unsqueeze(-1) * b_par + w_perp.unsqueeze(-1) * b_perp
    else:
        mb = w_par.unsqueeze(-1) * b_v

    scaled_mb = edge_norm_scale.unsqueeze(-1) * mb
    lap = _apply_jt_scatter(edges.J_src, scaled_mb, edges.src, N) - _apply_jt_scatter(
        edges.J_dst, scaled_mb, edges.dst, N
    )
    return (v_free - lap) * mask


def _apply_local_spd(
    v: Tensor,
    c0: Tensor,
    c_rank: Tensor,
    u_basis: Tensor,
    free_mask: Tensor,
    use_rank_spd: bool,
) -> Tensor:
    """Apply node-local rank-4 SPD metric P_loc[i] v_i = c0[i] v_i + sum_r c_r (u_r . v_i) u_r."""
    out = c0.unsqueeze(-1) * v
    if use_rank_spd:
        # u_basis: (N, 4, 3), v: (N, 3) -> dots: (N, 4)
        dots = (u_basis * v.unsqueeze(-2)).sum(dim=-1)
        weighted = (c_rank * dots).unsqueeze(-1) * u_basis  # (N, 4, 3)
        out = out + weighted.sum(dim=-2)
    return out * free_mask.unsqueeze(-1).to(v.dtype)


class GeodeLinearOperator:
    """Frozen, exact global Symmetric Positive-Definite (SPD) operator P_theta.

    Can be applied directly to any physical residual r as a mathematically valid
    Conjugate Gradient preconditioner:
        z = D^{-1/2} P_theta( D^{-1/2} r )
    satisfying z^T r > 0 and <u, M^{-1} v> = <v, M^{-1} u> to machine precision.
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
        """Apply exact SPD operator P_theta in whitened coordinates."""
        return self._apply_level(0, v_tilde)

    def _apply_level(self, lvl_idx: int, v: Tensor) -> Tensor:
        cache = self.caches[lvl_idx]
        cfg = self.solver.cfg
        free_mask = cache.level.free_mask
        assert free_mask is not None
        mask = free_mask.unsqueeze(-1).to(v.dtype)
        v_free = v * mask

        # Symmetric fine smoothing sandwich: S_l @ P_loc @ S_l (guaranteed SPSD!)
        sv = _apply_symmetric_sheaf_filter(
            v_free,
            cache.level.edges,
            cache.edge_w_par,
            cache.edge_w_perp,
            cache.edge_norm_scale,
            free_mask,
            cfg.use_anisotropic_edge,
        )
        psv = _apply_local_spd(
            sv,
            cache.c0,
            cache.c_rank,
            cache.u_basis,
            free_mask,
            cfg.use_rank_spd_basis,
        )
        fine_out = _apply_symmetric_sheaf_filter(
            psv,
            cache.level.edges,
            cache.edge_w_par,
            cache.edge_w_perp,
            cache.edge_norm_scale,
            free_mask,
            cfg.use_anisotropic_edge,
        )

        out = cfg.spd_floor * v_free + fine_out

        # Galerkin coarse correction: + R^T P_{l+1}(R v) (guaranteed SPSD!)
        if cfg.use_multigrid and lvl_idx + 1 < len(self.caches):
            next_lvl = self.caches[lvl_idx + 1].level
            v_coarse = restrict_vec(v_free, next_lvl)
            u_coarse = self._apply_level(lvl_idx + 1, v_coarse)
            out = out + prolongate_vec(u_coarse, next_lvl) * mask

        return out * mask

    def apply_physical(self, r_phys: Tensor) -> Tensor:
        """Apply exact physical SPD preconditioner z = D^{-1/2} P_theta(D^{-1/2} r)."""
        r_tilde = self.graph.whiten_grad(r_phys, self.D_inv_sqrt, self.R6_inv_sqrt)
        z_tilde = self.apply_whitened(r_tilde)
        return self.graph.unwhiten_disp(z_tilde, self.D_inv_sqrt, self.R6_inv_sqrt)


class GeodeSolver(nn.Module):
    """GEODE unified multiphysics neural iterative optimizer & SPD preconditioner."""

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
        # Head 1: Local SPD metric parameters (c0 + 4 rank-1 weights).
        self.spd_head = nn.Linear(hn, 5)
        # Head 2: Per-node momentum & tangential contact slide scalars (beta_s1, beta_s2, beta_r_perp).
        self.mom_head = nn.Linear(hn, 3)

        # Pure scalar GRU-style memory update (preserves exact O(3) equivariance).
        if dm > 0:
            self.mem_gate = nn.Linear(hn + dm, dm)
            self.mem_cand = nn.Linear(hn + dm, dm)
        else:
            self.mem_gate = None
            self.mem_cand = None

        self._init_near_jacobi_identity()

    def _init_near_jacobi_identity(self) -> None:
        """Initialize near a stable damped Riemannian-Jacobi step (c0 ~= 0.65, small rank/mom)."""
        with torch.no_grad():
            # Edge filter starts gentle (near identity).
            nn.init.zeros_(self.edge_mlp[-1].weight)
            nn.init.constant_(self.edge_mlp[-1].bias, 0.15)
            # SPD head: c0 ~= 0.65, rank-1 weights small positive.
            nn.init.normal_(self.spd_head.weight, std=0.02)
            self.spd_head.bias.copy_(torch.tensor([0.2, -2.5, -2.5, -2.5, -2.5]))
            # Momentum head starts near zero so initial optimization is super stable.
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
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute symmetric, O(3)-invariant, scale-invariant edge weights (w_par, w_perp)."""
        edges = level.edges
        dtype = g_tilde.dtype
        device = g_tilde.device
        edge_norm_scale = _edge_degree_norm(edges, level.num_nodes, dtype, device)
        if edges.num_edges == 0:
            z = torch.empty(0, dtype=dtype, device=device)
            return z, z, edge_norm_scale

        gi = g_tilde[edges.src]
        gj = g_tilde[edges.dst]
        gi_hat, gi_n = safe_unit(gi, eps=1e-12)
        gj_hat, gj_n = safe_unit(gj, eps=1e-12)

        li = torch.log((gi_n.squeeze(-1) + 1e-12 * s_rob) / s_rob).clamp(-10.0, 10.0)
        lj = torch.log((gj_n.squeeze(-1) + 1e-12 * s_rob) / s_rob).clamp(-10.0, 10.0)

        # All features below are STRICTLY invariant under swapping src <-> dst AND under O(3)!
        cos_g = (gi_hat * gj_hat).sum(dim=-1).clamp(-1.0, 1.0)
        diff_g = gj - gi
        diff_g_hat, _ = safe_unit(diff_g, eps=1e-12)
        # |cos(diff_g, e_hat)| is invariant under e_hat -> -e_hat (swap src <-> dst).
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
        )  # (E, 11)

        raw = self.edge_mlp(edge_feats)
        gain = self.cfg.edge_gain_max
        w_par = gain * torch.tanh(raw[:, 0])
        w_perp = gain * torch.tanh(raw[:, 1])
        return w_par, w_perp, edge_norm_scale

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
        """Compute O(3)-invariant node features, SPD basis, edge weights, and updated memory."""
        N = level.num_nodes
        dtype = g_tilde.dtype
        device = g_tilde.device
        lvl_frac = float(lvl_idx) / float(max(num_levels - 1, 1))
        eps_s = 1e-12 * s_rob

        w_par, w_perp, edge_norm_scale = self._extract_level_edge_weights(
            level, g_tilde, s_rob, lvl_frac
        )
        g_nbr_par, g_nbr_perp = _anisotropic_neighbor_summary(
            g_tilde, level.edges, edge_norm_scale, self.cfg.use_anisotropic_edge
        )

        # Unit directions & norms in whitened space (all degree-1 homogeneous under E -> lam E).
        g_hat, g_n = safe_unit(g_tilde, eps=1e-12)
        s1_hat, s1_n = safe_unit(s1_tilde, eps=1e-12)
        s2_hat, s2_n = safe_unit(s2_tilde, eps=1e-12)
        y_hat, y_n = safe_unit(y_tilde, eps=1e-12)
        rt_in = r_trunc_tilde if self.cfg.use_r_trunc_feedback else torch.zeros_like(r_trunc_tilde)
        rt_hat, rt_n = safe_unit(rt_in, eps=1e-12)
        gp_hat, gp_n = safe_unit(g_nbr_par, eps=1e-12)
        gt_hat, gt_n = safe_unit(g_nbr_perp, eps=1e-12)

        g_denom = g_n.squeeze(-1) + 1e-4 * s_rob
        s1_denom = s1_n.squeeze(-1) + 1e-4 * s_rob

        # Strictly O(3)-invariant & energy-scale-invariant scalar features (22 dims).
        log_g = torch.log((g_n.squeeze(-1) + eps_s) / s_rob).clamp(-10.0, 10.0)
        ratio_s1 = torch.log1p((s1_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_s2 = torch.log1p((s2_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_y = torch.log1p((y_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_rt = torch.log1p((rt_n.squeeze(-1) / s1_denom).clamp(0.0, 1e4))
        ratio_gp = torch.log1p((gp_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))
        ratio_gt = torch.log1p((gt_n.squeeze(-1) / g_denom).clamp(0.0, 1e4))

        cos_g_s1 = (g_hat * s1_hat).sum(dim=-1).clamp(-1.0, 1.0)
        cos_s1_y = (s1_hat * y_hat).sum(dim=-1).clamp(-1.0, 1.0)
        cos_g_y = (g_hat * y_hat).sum(dim=-1).clamp(-1.0, 1.0)
        cos_g_rt = (g_hat * rt_hat).sum(dim=-1).clamp(-1.0, 1.0)
        cos_s1_rt = (s1_hat * rt_hat).sum(dim=-1).clamp(-1.0, 1.0)
        cos_g_gp = (g_hat * gp_hat).sum(dim=-1).clamp(-1.0, 1.0)
        cos_g_gt = (g_hat * gt_hat).sum(dim=-1).clamp(-1.0, 1.0)

        # Local Rayleigh / Barzilai-Borwein curvature estimate <s, y> / ||s||^2 (dimensionless!).
        sy = (s1_tilde * y_tilde).sum(dim=-1)
        ss = (s1_tilde * s1_tilde).sum(dim=-1) + (1e-5 * s_rob) ** 2
        rayleigh = torch.asinh((sy / ss).clamp(-1e4, 1e4))

        # Local metric anisotropy log(cond(D_i)) from D_phys eigenvalues.
        assert level.D_phys is not None and level.stiff_ratio is not None and level.fiber_kind is not None
        d_trace = (level.D_phys[:, 0, 0] + level.D_phys[:, 1, 1] + level.D_phys[:, 2, 2]).clamp_min(1e-12)
        d_frob = torch.sqrt((level.D_phys * level.D_phys).sum(dim=(-1, -2)).clamp_min(1e-24))
        # For isotropic matrix: d_frob / d_trace = 1/sqrt(3); for rank-1: 1.0.
        aniso = ((d_frob / d_trace) * 1.7320508 - 1.0).clamp(0.0, 2.0)

        iter_decay = torch.full((N,), 1.0 / (1.0 + 0.5 * float(iteration)), dtype=dtype, device=device)
        lvl_feat = torch.full((N,), lvl_frac, dtype=dtype, device=device)
        fk = level.fiber_kind
        is_rigid_lin = (fk == 1).to(dtype)
        is_rigid_ang = (fk == 2).to(dtype)
        is_rod_frame = (fk == 3).to(dtype)
        tr_feat = trunc_ratio.clamp(0.0, 1.0) if self.cfg.use_r_trunc_feedback else torch.zeros_like(trunc_ratio)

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
        )  # (N, 22)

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
        c0 = F.softplus(spd_raw[:, 0]) + 1e-4
        c_rank = F.softplus(spd_raw[:, 1:5])

        # Exact O(3)-equivariant Rank-4 SPD basis directions.
        u_basis = torch.stack([s1_hat, y_hat, rt_hat, gp_hat], dim=-2)  # (N, 4, 3)

        d_mom = None
        if lvl_idx == 0 and self.cfg.use_momentum_head:
            mom_raw = self.mom_head(enc)
            b1 = 0.95 * torch.tanh(mom_raw[:, 0]).unsqueeze(-1)
            b2 = 0.50 * torch.tanh(mom_raw[:, 1]).unsqueeze(-1)
            b3 = 0.80 * torch.tanh(mom_raw[:, 2]).unsqueeze(-1)
            # Project r_trunc to its component orthogonal to g_tilde for clean tangential sliding.
            # Gate by raw ||g_tilde|| (strictly 0 when g==0, degree-1 homogeneous with s_rob)
            # so exact zero fixed-point (g=0 => dq=0) AND exact energy-scale invariance both hold!
            g_raw_norm = torch.linalg.norm(g_tilde, dim=-1, keepdim=True)
            active_scale = g_raw_norm / (g_raw_norm + 1e-8 * s_rob)
            rt_perp = rt_in - (rt_in * g_hat).sum(dim=-1, keepdim=True) * g_hat
            d_mom = active_scale * (b1 * s1_tilde + b2 * s2_tilde + b3 * rt_perp)

        cache = _LevelOperatorCache(
            level=level,
            edge_w_par=w_par,
            edge_w_perp=w_perp,
            edge_norm_scale=edge_norm_scale,
            c0=c0,
            c_rank=c_rank,
            u_basis=u_basis,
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
        """Build the exact global SPD operator P_theta and updated state for one step.

        Returns:
            (linear_op, next_state_pre_step, g_tilde)
        """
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

        # Restrict history signals down the AMG hierarchy using exact Galerkin R_l.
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
            cnt.index_add_(
                0,
                lvl.fine_to_coarse,
                torch.ones_like(tr_lvls[-1]),
            )
            tr_lvls.append(tr_c / cnt.clamp_min(1.0))

        caches: list[_LevelOperatorCache] = []
        new_mems: list[Optional[Tensor]] = []
        for l_idx in range(n_lvls):
            mem_prev = (
                state.mem_levels[l_idx]
                if l_idx < len(state.mem_levels)
                else None
            )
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
        """Propose one strictly descending physical displacement dq (N, 3).

        Mathematical guarantees:
            1. Zero fixed point: g_phys == 0 => dq == 0 identically.
            2. Strict descent: <g_phys, dq> <= -(1 - eta) <g_tilde, P_theta g_tilde> < 0.
            3. Pinned invariance: dq[~free_mask] == 0 identically.
        """
        op, next_state, g_tilde = self.build_operator(
            graph, hierarchy, g_phys, state=state, iteration=iteration
        )
        # Head 1: exact SPD descent direction in whitened coordinates.
        p_g = op.apply_whitened(g_tilde)
        d_spd = -p_g

        # Head 2: bounded momentum + tangential slide with closed-form descent projection.
        d_total = d_spd
        d_mom = op.caches[0].d_mom
        if use_momentum and d_mom is not None:
            # Guarantee <g_tilde, d_total> <= -(1 - eta) * <g_tilde, p_g>.
            g_pg = (g_tilde * p_g).sum()
            g_dm = (g_tilde * d_mom).sum()
            eta = self.cfg.momentum_max_ratio
            limit = eta * g_pg
            if g_dm > limit:
                scale = limit / g_dm.clamp_min(1e-18)
                d_mom = d_mom * scale
            d_total = d_spd + d_mom

        # Unwhiten back to physical coordinates dq = D^{-1/2} d_total.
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
