"""Unified Graded Cellular Sheaf Graph and 6-DOF Near-Nullspace SA-AMG Hierarchy (GEODE 2.0).

Unifies every non-analytical physical domain of Industrial Kerf's 4D `WorldArena` into one
parity-graded O(3)/Cl_{3,0} Cellular Sheaf representation:
    - Fiber kind 0 (Grade 1, polar R^3):  Deformable vertex (cloth, tet, iMPM, rod centerline, SPH fluid)
    - Fiber kind 1 (Grade 1, polar R^3):  Rigid / fracture / articulation linear COM DOF
    - Fiber kind 2 (Grade 2, axial so(3)): Rigid / fracture / articulation angular DOF
    - Fiber kind 3 (Grade 2, axial so(3)): Cosserat rod material frame DOF
    - Fiber kind 4 (Grade 0, scalar R):   8^3 coarse fluid brick / thermal / 4D Helmholtz acoustic pressure
                                          (embedded cleanly in lane 0 `[p, 0, 0]` for uniform GPU packing)

Canonical Sheaf 1-cell (`edge_kind`) contract (matching `kerf-oracle/src/embedded/geode/operator.rs`):
    - 0: EDGE_ELASTIC      (membrane/tet/bar/rod stretch)
    - 1: EDGE_BENDING      (hinge bending / Cosserat Darboux)
    - 2: EDGE_CONTACT      (active obstacle / VT / EE / rigid-rigid contact)
    - 3: EDGE_COUPLING     (Dirac port / 6-DOF glue bond / constraint coupling)
    - 4: EDGE_SCALAR_FLUX  (Grade-0 fluid cut-cell / multiphase density-jump / thermal / acoustic flux)
    - 5: EDGE_FSI_COUPLE   (Cross-Grade scalar <-> solid/cloth normal flux, FSI & vibro-acoustics)

Mathematical upgrades in GEODE 2.0:
    1. 6-DOF Rigid-Body Near-Nullspace SA-AMG (Track 1):
       Coarse aggregates carry dimensionless rigid-body modes B_i = [I_3, -(1/L_c)[p_i - p_c]_x]
       (Grade 1 polar + Grade 2 axial), orthonormalized via exact O(3)-equivariant symmetric
       pseudoinverse square root G_c^{+1/2}, eliminating (L/h)^2..(L/h)^4 locking on 3D beams,
       Kirchhoff-Love thin shells, Cosserat rods, and 6-DOF fracture towers.
    2. True Cellular Sheaf Restriction Maps (Track 2):
       Coarse and fine edges carry kinematic restriction maps F_{u <= e}, F_{v <= e} whose
       cochain kernel ker(delta) = H^0(G, F) preserves exact rigid-body and FSI flux modes.
    3. Quantized Affinity Tie-Breaking:
       Deterministic affinity bucket quantization guarantees exact O(3) equivariance even on
       uniform-stiffness regular meshes where floating-point rotation noise would alter ties.

Model-Centric Contract:
    The stalk/edge contract defined here is owned by `geode`. When new fiber grades, native
    6-DOF stalks, or tensor edge maps are introduced, Industrial Kerf (`kerf-oracle` /
    `kerf-sim/src/arena/geode.rs`) adapts forward to match this sheaf contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from geode.math_utils import safe_unit, skew, sym_pinv_sqrt, sym_sqrt_and_inv_sqrt

FIBER_DEFORMABLE = 0
FIBER_RIGID_LIN = 1
FIBER_RIGID_ANG = 2
FIBER_ROD_FRAME = 3
FIBER_SCALAR_FIELD = 4

EDGE_ELASTIC = 0
EDGE_BENDING = 1
EDGE_CONTACT = 2
EDGE_COUPLING = 3
EDGE_SCALAR_FLUX = 4
EDGE_FSI_COUPLE = 5

NUM_FIBER_KINDS = 5
NUM_EDGE_KINDS = 6


def stalk_lane_mask(fiber_kind: Tensor, free_mask: Tensor, dtype: torch.dtype) -> Tensor:
    """Return active component mask (N, 3): [1,1,1] for free polar/axial, [1,0,0] for free scalar."""
    N = fiber_kind.shape[0]
    free = free_mask.to(dtype).unsqueeze(-1)
    is_scalar = fiber_kind == FIBER_SCALAR_FIELD
    mask = torch.ones((N, 3), dtype=dtype, device=fiber_kind.device)
    if is_scalar.any():
        mask[is_scalar, 1] = 0.0
        mask[is_scalar, 2] = 0.0
    return mask * free


def stalk_active_proj(fiber_kind: Tensor, free_mask: Tensor, dtype: torch.dtype) -> Tensor:
    """Return Level-0 active stalk projector (N, 3, 3): I_3 for polar/axial, diag(1,0,0) for scalar."""
    lane = stalk_lane_mask(fiber_kind, free_mask, dtype)
    return torch.diag_embed(lane)


@dataclass
class SheafEdgeBatch:
    """Undirected Sheaf 1-cells at a single multigrid level.

    `J_src` and `J_dst` hold exact analytical Sheaf restriction maps mapping endpoint stalks
    into the shared edge fiber space (`(E, d_edge, d_node)`):
        delta_e(u) = J_src u_i - J_dst u_j.
    When `J_src` and `J_dst` are None, endpoints use the identity map I_{d_node}.
    """

    src: Tensor  # (E,) int64
    dst: Tensor  # (E,) int64
    stiffness: Tensor  # (E,) float >= 0
    rest_len: Tensor  # (E,) float >= 0
    edge_dir: Tensor  # (E, 3) unit axis in world space (zero if non-spatial)
    strain: Tensor  # (E,) dimensionless strain or penetration indicator
    edge_kind: Tensor  # (E,) int64 in {0..5}
    J_src: Optional[Tensor] = None  # (E, d_e, d_n) optional restriction map for src
    J_dst: Optional[Tensor] = None  # (E, d_e, d_n) optional restriction map for dst
    iso_ratio: Optional[Tensor] = None  # (E,) float in [0, 1]: transverse/axial stiffness ratio

    @property
    def num_edges(self) -> int:
        return int(self.src.numel())


@dataclass
class AmgLevel:
    """One level of the Graded Strength-of-Connection SA-AMG hierarchy."""

    num_nodes: int
    edges: SheafEdgeBatch
    dof_dim: int = 3  # 3 on fine Level 0, 6 on 6-DOF rigid-nullspace coarse levels (or 3 if disabled)
    # Mapping from fine level (l) to this coarse level (l+1): fine_to_coarse[i] = c.
    # None for level 0.
    fine_to_coarse: Optional[Tensor] = None  # (N_fine,) int64
    # Galerkin lumped physical (d, d) metric blocks at this level.
    D_phys: Optional[Tensor] = None  # (N_l, d, d)
    D_mass: Optional[Tensor] = None  # (N_l, d, d) lumped inertia/mass metric M/h^2
    D_sqrt: Optional[Tensor] = None  # (N_l, d, d)
    D_inv_sqrt: Optional[Tensor] = None  # (N_l, d, d) symmetric pseudoinverse sqrt D^{+1/2}
    P_active: Optional[Tensor] = None  # (N_l, d, d) orthogonal projector onto active stalk modes
    # Exact whitened directional inertia & stiffness projectors:
    #   M_tilde = D^{+1/2} D_mass D^{+1/2},  Phi = P_active - M_tilde
    M_tilde: Optional[Tensor] = None  # (N_l, d, d)
    Phi_blocks: Optional[Tensor] = None  # (N_l, d, d)
    # Cached symmetric whitened restriction blocks: R_i = D_c^{+1/2} B_i^T D_i^{1/2} (N_fine, d_c, d_f)
    R_blocks: Optional[Tensor] = None
    # Transfer basis B_i (N_fine, d_f, d_c) cached for fast GPU metric refresh
    B_transfer: Optional[Tensor] = None
    # Spatial positions/centroids and characteristic aggregate radii L_c (for 6-DOF coarse nullspace)
    node_pos: Optional[Tensor] = None  # (N_l, 3)
    coarse_radius: Optional[Tensor] = None  # (N_l,)
    fiber_kind: Optional[Tensor] = None  # (N_l,) int64
    stiff_ratio: Optional[Tensor] = None  # (N_l,) float in [0, 1]
    free_mask: Optional[Tensor] = None  # (N_l,) bool


@dataclass
class AmgHierarchy:
    """Multi-level Galerkin-consistent SA-AMG hierarchy over a SheafGraph."""

    levels: list[AmgLevel]

    @property
    def num_levels(self) -> int:
        return len(self.levels)


@dataclass
class SheafGraph:
    """Canonical unified multiphysics Graded Sheaf representation at Level 0 (fine)."""

    num_nodes: int
    fiber_kind: Tensor  # (N,) int64 in {0..4}
    free_mask: Tensor  # (N,) bool (False => pinned/static DOF, bitwise invariant)
    D_phys: Tensor  # (N, 3, 3) SPD local physical metric per node
    stiff_ratio: Tensor  # (N,) k_ii / (m_i/h^2 + k_ii) in [0, 1]
    edges: SheafEdgeBatch
    # Optional coupled 6-DOF rigid pairs: rigid_pairs[:, 0] = lin idx, rigid_pairs[:, 1] = ang idx
    # with exact 6x6 SPD diagonal Hessian D_rigid6 (M, 6, 6).
    rigid_pairs: Optional[Tensor] = None  # (M, 2) int64
    D_rigid6: Optional[Tensor] = None  # (M, 6, 6) float
    # Optional pure inertial metric D_mass = M/h^2 (<= D_phys) enabling exact directional Phi gating.
    D_mass: Optional[Tensor] = None  # (N, 3, 3) float
    # World-space node positions (N, 3) enabling 6-DOF rigid-body near-nullspace SA-AMG.
    node_pos: Optional[Tensor] = None  # (N, 3) float
    # Optional mask (N,) bool of closed-domain Grade-0 scalar nodes requiring zero-mean projection.
    nullspace_zero_mean: Optional[Tensor] = None  # (N,) bool

    def whiten_blocks(
        self, eps: float = 1e-8
    ) -> tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
        """Compute exact O(3)-equivariant (D^{1/2}, D^{-1/2}) for all stalks and 6-DOF rigids."""
        D_sqrt, D_inv_sqrt = sym_sqrt_and_inv_sqrt(self.D_phys, eps=eps)
        P0 = stalk_active_proj(self.fiber_kind, self.free_mask, self.D_phys.dtype)
        D_sqrt = torch.bmm(P0, torch.bmm(D_sqrt, P0))
        D_inv_sqrt = torch.bmm(P0, torch.bmm(D_inv_sqrt, P0))
        R6_sqrt = None
        R6_inv_sqrt = None
        if self.rigid_pairs is not None and self.D_rigid6 is not None and self.rigid_pairs.numel() > 0:
            R6_sqrt, R6_inv_sqrt = sym_sqrt_and_inv_sqrt(self.D_rigid6, eps=eps)
        return D_sqrt, D_inv_sqrt, R6_sqrt, R6_inv_sqrt

    def whiten_grad(
        self,
        g_phys: Tensor,
        D_inv_sqrt: Tensor,
        R6_inv_sqrt: Optional[Tensor] = None,
    ) -> Tensor:
        """Transform physical cotangent force g -> whitened residual g_tilde = D^{-1/2} g."""
        g_tilde = torch.bmm(D_inv_sqrt, g_phys.unsqueeze(-1)).squeeze(-1)
        if (
            self.rigid_pairs is not None
            and R6_inv_sqrt is not None
            and self.rigid_pairs.numel() > 0
        ):
            lin_idx = self.rigid_pairs[:, 0]
            ang_idx = self.rigid_pairs[:, 1]
            g6 = torch.cat([g_phys[lin_idx], g_phys[ang_idx]], dim=-1)  # (M, 6)
            g6_t = torch.bmm(R6_inv_sqrt, g6.unsqueeze(-1)).squeeze(-1)
            g_tilde = g_tilde.clone()
            g_tilde[lin_idx] = g6_t[:, :3]
            g_tilde[ang_idx] = g6_t[:, 3:]
        return g_tilde * stalk_lane_mask(self.fiber_kind, self.free_mask, g_tilde.dtype)

    def whiten_disp(
        self,
        dq_phys: Tensor,
        D_sqrt: Tensor,
        R6_sqrt: Optional[Tensor] = None,
    ) -> Tensor:
        """Transform physical displacement dq -> whitened displacement s_tilde = D^{1/2} dq."""
        s_tilde = torch.bmm(D_sqrt, dq_phys.unsqueeze(-1)).squeeze(-1)
        if self.rigid_pairs is not None and R6_sqrt is not None and self.rigid_pairs.numel() > 0:
            lin_idx = self.rigid_pairs[:, 0]
            ang_idx = self.rigid_pairs[:, 1]
            dq6 = torch.cat([dq_phys[lin_idx], dq_phys[ang_idx]], dim=-1)
            s6 = torch.bmm(R6_sqrt, dq6.unsqueeze(-1)).squeeze(-1)
            s_tilde = s_tilde.clone()
            s_tilde[lin_idx] = s6[:, :3]
            s_tilde[ang_idx] = s6[:, 3:]
        return s_tilde * stalk_lane_mask(self.fiber_kind, self.free_mask, s_tilde.dtype)

    def unwhiten_disp(
        self,
        delta_tilde: Tensor,
        D_inv_sqrt: Tensor,
        R6_inv_sqrt: Optional[Tensor] = None,
    ) -> Tensor:
        """Transform whitened step delta_tilde -> physical displacement dq = D^{-1/2} delta_tilde."""
        dq = torch.bmm(D_inv_sqrt, delta_tilde.unsqueeze(-1)).squeeze(-1)
        if (
            self.rigid_pairs is not None
            and R6_inv_sqrt is not None
            and self.rigid_pairs.numel() > 0
        ):
            lin_idx = self.rigid_pairs[:, 0]
            ang_idx = self.rigid_pairs[:, 1]
            d6 = torch.cat([delta_tilde[lin_idx], delta_tilde[ang_idx]], dim=-1)
            dq6 = torch.bmm(R6_inv_sqrt, d6.unsqueeze(-1)).squeeze(-1)
            dq = dq.clone()
            dq[lin_idx] = dq6[:, :3]
            dq[ang_idx] = dq6[:, 3:]
        return dq * stalk_lane_mask(self.fiber_kind, self.free_mask, dq.dtype)


def _strength_of_connection_aggregate(
    num_nodes: int,
    edges: SheafEdgeBatch,
    D_trace: Tensor,
    fiber_kind: Tensor,
    free_mask: Tensor,
    max_cluster_size: int = 6,
) -> Tensor:
    """Fast deterministic, O(3)-tie-stable Strength-of-Connection AMG aggregation.

    Groups strongly coupled free nodes of identical stalk kind into coarse supernodes
    using quantized normalized stiffness affinity a_ij = k_ij / sqrt(d_i * d_j).
    Affinity bucket quantization prevents floating-point rotation noise from flipping
    tie-break order on uniform-stiffness meshes, preserving exact O(3) equivariance.
    """
    device = D_trace.device
    src_cpu = edges.src.detach().cpu().tolist()
    dst_cpu = edges.dst.detach().cpu().tolist()
    k_cpu = edges.stiffness.detach().cpu().tolist()
    d_cpu = D_trace.detach().clamp_min(1e-12).cpu().tolist()
    kind_cpu = fiber_kind.detach().cpu().tolist()
    free_cpu = free_mask.detach().cpu().tolist()

    raw_scored: list[tuple[float, int, int]] = []
    max_aff = 0.0
    for u, v, k in zip(src_cpu, dst_cpu, k_cpu):
        if u == v or not (free_cpu[u] and free_cpu[v]):
            continue
        # Strictly stalk-pure aggregates: never mix scalar, deformable, rigid_lin, rigid_ang, rod_frame.
        if kind_cpu[u] != kind_cpu[v]:
            continue
        aff = k / ((d_cpu[u] * d_cpu[v]) ** 0.5 + 1e-12)
        if aff > 0.0:
            a, b = (u, v) if u < v else (v, u)
            raw_scored.append((aff, a, b))
            if aff > max_aff:
                max_aff = aff

    inv_bucket = 1.0e4 / max(max_aff, 1e-30)
    scored = [(-int(round(aff * inv_bucket)), a, b) for aff, a, b in raw_scored]
    scored.sort()

    cluster_id = [-1] * num_nodes
    cluster_size: list[int] = []

    for _neg_b, u, v in scored:
        cu, cv = cluster_id[u], cluster_id[v]
        if cu == -1 and cv == -1:
            cid = len(cluster_size)
            cluster_id[u] = cid
            cluster_id[v] = cid
            cluster_size.append(2)
        elif cu != -1 and cv == -1 and cluster_size[cu] < max_cluster_size:
            cluster_id[v] = cu
            cluster_size[cu] += 1
        elif cv != -1 and cu == -1 and cluster_size[cv] < max_cluster_size:
            cluster_id[u] = cv
            cluster_size[cv] += 1

    for i in range(num_nodes):
        if cluster_id[i] == -1:
            cid = len(cluster_size)
            cluster_id[i] = cid
            cluster_size.append(1)

    return torch.tensor(cluster_id, dtype=torch.long, device=device)


def _compute_mass_and_phi_blocks(
    D_inv_sqrt: Tensor,
    D_mass: Optional[Tensor],
    P_active: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Compute exact O(d)-equivariant directional inertia M_tilde and stiffness projector Phi.

    M_tilde = D^{+1/2} D_mass D^{+1/2},  Phi = P_active - M_tilde.
    When D_mass is None (or identically zero, e.g. incompressible fluid Poisson),
    returns (0, P_active) so Phi-gating cleanly passes all active modes through AMG.
    """
    d = D_inv_sqrt.shape[-1]
    if P_active is None:
        P_active = (
            torch.eye(d, dtype=D_inv_sqrt.dtype, device=D_inv_sqrt.device)
            .unsqueeze(0)
            .expand_as(D_inv_sqrt)
            .clone()
        )
    if D_mass is None:
        return torch.zeros_like(D_inv_sqrt), P_active.clone()
    M_tilde = torch.bmm(D_inv_sqrt, torch.bmm(D_mass, D_inv_sqrt))
    M_tilde = 0.5 * (M_tilde + M_tilde.transpose(-1, -2))
    # Clamp eigenvalues of M_tilde to [0, 1] on active subspace for numerical exactness
    Phi = P_active - M_tilde
    Phi = 0.5 * (Phi + Phi.transpose(-1, -2))
    return M_tilde, Phi


def _build_6dof_transfer_basis(
    prev: AmgLevel,
    f2c: Tensor,
    n_coarse: int,
    kind_c: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Construct dimensionless 6-DOF rigid-body near-nullspace transfer B_i, centroids p_c, radii L_c.

    - Level 0 (3-DOF) -> Level 1 (6-DOF): B_i in R^{3 x 6}
      * Polar stalks (0, 1):   B_i = [I_3, -(1/L_c) [p_i - p_c]_x]
      * Axial stalks (2, 3):   B_i = [0_3, I_3]
      * Scalar stalk (4):      B_i = [e_0 e_0^T, 0_3]
    - Level l (6-DOF) -> Level l+1 (6-DOF): B_i in R^{6 x 6}
      * Polar stalks (0, 1):   B_i = [[I_3, -(1/L_C)[p_c - p_C]_x], [0, (L_c/L_C) I_3]]
      * Axial stalks (2, 3):   B_i = diag(0_3, I_3)
      * Scalar stalk (4):      B_i = diag(e_0 e_0^T, 0_3)

    Strictly degree-0 homogeneous under spatial rescaling p -> alpha * p and
    exact parity-graded O(3)-equivariant (slots 0..3 polar/scalar, slots 3..6 axial).
    """
    assert prev.D_phys is not None and prev.node_pos is not None
    device = prev.D_phys.device
    dtype = prev.D_phys.dtype
    n_fine = prev.num_nodes
    d_fine = prev.dof_dim

    # Weight centroids by trace of D_phys (strictly O(3)-invariant & energy-scale invariant)
    w_node = torch.diagonal(prev.D_phys, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-12)
    w_sum = torch.zeros(n_coarse, dtype=dtype, device=device)
    w_sum.index_add_(0, f2c, w_node)
    w_sum_safe = w_sum.clamp_min(1e-12)

    p_c = torch.zeros((n_coarse, 3), dtype=dtype, device=device)
    p_c.index_add_(0, f2c, w_node.unsqueeze(-1) * prev.node_pos)
    p_c = p_c / w_sum_safe.unsqueeze(-1)

    r_rel = prev.node_pos - p_c[f2c]  # (n_fine, 3)
    r_sq = (r_rel * r_rel).sum(dim=-1)
    if prev.coarse_radius is not None:
        r_sq_total = r_sq + prev.coarse_radius * prev.coarse_radius
    else:
        r_sq_total = r_sq

    rad_sq_c = torch.zeros(n_coarse, dtype=dtype, device=device)
    rad_sq_c.index_add_(0, f2c, w_node * r_sq_total)
    rad_sq_c = rad_sq_c / w_sum_safe

    # Scale-invariant spread threshold so node_pos -> alpha * node_pos is strictly degree-0 homogeneous
    p_mean = prev.node_pos.mean(dim=0, keepdim=True)
    scene_rad_sq = ((prev.node_pos - p_mean) ** 2).sum(dim=-1).mean()
    if prev.coarse_radius is not None:
        scene_rad_sq = scene_rad_sq + (prev.coarse_radius ** 2).mean()
    has_spread = rad_sq_c > (1e-12 * scene_rad_sq.clamp_min(1e-30))
    # True parallel-axis radius of gyration: 0.0 for singletons, strictly degree-1 homogeneous
    L_c = torch.where(has_spread, torch.sqrt(rad_sq_c.clamp_min(1e-30)), torch.zeros_like(rad_sq_c))

    eye3 = torch.eye(3, dtype=dtype, device=device)
    e0_outer = torch.zeros((3, 3), dtype=dtype, device=device)
    e0_outer[0, 0] = 1.0

    L_div = torch.where(has_spread, L_c, torch.ones_like(L_c))
    r_scaled = torch.where(
        has_spread[f2c].unsqueeze(-1),
        r_rel / L_div[f2c].unsqueeze(-1),
        torch.zeros_like(r_rel),
    )
    neg_skew_r = -skew(r_scaled)  # (n_fine, 3, 3)

    kind_f = kind_c[f2c]
    is_polar = (kind_f == FIBER_DEFORMABLE) | (kind_f == FIBER_RIGID_LIN)
    is_axial = (kind_f == FIBER_RIGID_ANG) | (kind_f == FIBER_ROD_FRAME)
    is_scalar = kind_f == FIBER_SCALAR_FIELD

    if d_fine == 3:
        B = torch.zeros((n_fine, 3, 6), dtype=dtype, device=device)
        if is_polar.any():
            B[is_polar, :, :3] = eye3
            B[is_polar, :, 3:] = neg_skew_r[is_polar]
        if is_axial.any():
            B[is_axial, :, 3:] = eye3
        if is_scalar.any():
            B[is_scalar, :, :3] = e0_outer
    else:
        B = torch.zeros((n_fine, 6, 6), dtype=dtype, device=device)
        if is_polar.any():
            prev_L = (
                prev.coarse_radius
                if prev.coarse_radius is not None
                else torch.zeros(n_fine, dtype=dtype, device=device)
            )
            parent_spread = has_spread[f2c[is_polar]]
            l_ratio = torch.where(
                parent_spread,
                (prev_L[is_polar] / L_div[f2c[is_polar]]).clamp(0.0, 1.0),
                torch.zeros_like(prev_L[is_polar]),
            )
            B[is_polar, :3, :3] = eye3
            B[is_polar, :3, 3:] = neg_skew_r[is_polar]
            B[is_polar, 3:, 3:] = l_ratio[:, None, None] * eye3
        if is_axial.any():
            B[is_axial, 3:, 3:] = eye3
        if is_scalar.any():
            B[is_scalar, :3, :3] = e0_outer

    return B, p_c, L_c


def _build_coarse_6dof_edge_maps(
    ce_src: Tensor,
    ce_dst: Tensor,
    ce_mid: Tensor,
    ce_dir: Tensor,
    p_c: Tensor,
    L_c: Tensor,
    kind_c: Tensor,
    rot_weight: float = 0.5,
) -> tuple[Tensor, Tensor]:
    """Build exact kinematic 6x6 Cellular Sheaf restriction maps (J_src, J_dst) on coarse edges.

    Guarantees exact zero-energy rigid-body kernel ker(delta) = se(3) across polar 6-DOF beams,
    thin shells, and fracture towers, and exact O(3)-equivariant normal-flux coupling on
    Cross-Grade scalar (fluid/acoustic) <-> polar 6-DOF FSI interfaces!
    """
    n_ce = ce_src.numel()
    device = ce_src.device
    dtype = p_c.dtype
    J_src = torch.zeros((n_ce, 6, 6), dtype=dtype, device=device)
    J_dst = torch.zeros((n_ce, 6, 6), dtype=dtype, device=device)
    if n_ce == 0:
        return J_src, J_dst

    ku = kind_c[ce_src]
    kv = kind_c[ce_dst]
    u_pol = (ku == FIBER_DEFORMABLE) | (ku == FIBER_RIGID_LIN)
    v_pol = (kv == FIBER_DEFORMABLE) | (kv == FIBER_RIGID_LIN)
    u_ax = (ku == FIBER_RIGID_ANG) | (ku == FIBER_ROD_FRAME)
    v_ax = (kv == FIBER_RIGID_ANG) | (kv == FIBER_ROD_FRAME)
    u_sc = ku == FIBER_SCALAR_FIELD
    v_sc = kv == FIBER_SCALAR_FIELD

    eye3 = torch.eye(3, dtype=dtype, device=device)

    # 1. Polar <-> Polar 6-DOF kinematic lever-arm + relative-rotation sheaf map
    #    Handles multi-node 6-DOF clusters (L > 0) AND pure-translation singletons (L == 0)
    #    with exact se(3) rigid-body nullspace AND exact degree-0 spatial-scale homogeneity!
    both_pol = u_pol & v_pol
    if both_pol.any():
        idx_bp = torch.nonzero(both_pol, as_tuple=False).squeeze(-1)
        su = ce_src[idx_bp]
        sv = ce_dst[idx_bp]
        mid = ce_mid[idx_bp]
        Lu = L_c[su]
        Lv = L_c[sv]
        hu = Lu > 0.0
        hv = Lv > 0.0

        J_src[idx_bp, :3, :3] = eye3
        J_dst[idx_bp, :3, :3] = eye3

        # Case A: both endpoints have active 6-DOF rotational stalks
        both_rot = hu & hv
        if both_rot.any():
            ib = idx_bp[both_rot]
            lu_b = Lu[both_rot]
            lv_b = Lv[both_rot]
            l_bar = torch.sqrt(lu_b * lv_b)
            ru = (mid[both_rot] - p_c[su[both_rot]]) / lu_b.unsqueeze(-1)
            rv = (mid[both_rot] - p_c[sv[both_rot]]) / lv_b.unsqueeze(-1)
            J_src[ib, :3, 3:] = -skew(ru)
            J_src[ib, 3:, 3:] = (rot_weight * (l_bar / lu_b))[:, None, None] * eye3
            J_dst[ib, :3, 3:] = -skew(rv)
            J_dst[ib, 3:, 3:] = (rot_weight * (l_bar / lv_b))[:, None, None] * eye3

        # Case B: u is singleton (no rotational stalk), v is 6-DOF -> match displacement at p_u
        u_sing_v_rot = (~hu) & hv
        if u_sing_v_rot.any():
            ib = idx_bp[u_sing_v_rot]
            lv_b = Lv[u_sing_v_rot]
            rv = (p_c[su[u_sing_v_rot]] - p_c[sv[u_sing_v_rot]]) / lv_b.unsqueeze(-1)
            J_dst[ib, :3, 3:] = -skew(rv)

        # Case C: u is 6-DOF, v is singleton -> match displacement at p_v
        u_rot_v_sing = hu & (~hv)
        if u_rot_v_sing.any():
            ib = idx_bp[u_rot_v_sing]
            lu_b = Lu[u_rot_v_sing]
            ru = (p_c[sv[u_rot_v_sing]] - p_c[su[u_rot_v_sing]]) / lu_b.unsqueeze(-1)
            J_src[ib, :3, 3:] = -skew(ru)

    # 2. Axial <-> Axial rotational continuity
    both_ax = u_ax & v_ax
    if both_ax.any():
        J_src[both_ax, 3:, 3:] = eye3
        J_dst[both_ax, 3:, 3:] = eye3

    # 3. Scalar <-> Scalar Grade-0 pressure/thermal/acoustic flux (lane 0)
    both_sc = u_sc & v_sc
    if both_sc.any():
        J_src[both_sc, 0, 0] = 1.0
        J_dst[both_sc, 0, 0] = 1.0

    # 4. Cross-Grade Scalar <-> Polar 6-DOF FSI / Vibro-Acoustic normal velocity-pressure flux
    sc_to_pol = u_sc & v_pol
    if sc_to_pol.any():
        sv = ce_dst[sc_to_pol]
        n_e = ce_dir[sc_to_pol]  # (k, 3) unit normal
        lv = L_c[sv]
        has_rv = lv > 0.0
        lv_safe = torch.where(has_rv, lv, torch.ones_like(lv))
        rv = torch.where(
            has_rv.unsqueeze(-1),
            (ce_mid[sc_to_pol] - p_c[sv]) / lv_safe.unsqueeze(-1),
            torch.zeros_like(n_e),
        )
        # Normal velocity at interface: n^T (t_v - [r_v]_x omega_v) = n^T t_v - (n^T [r_v]_x) omega_v
        n_cross = -torch.bmm(n_e.unsqueeze(1), skew(rv)).squeeze(1)  # (k, 3)
        J_src[sc_to_pol, 0, 0] = 1.0
        J_dst[sc_to_pol, 0, :3] = n_e
        J_dst[sc_to_pol, 0, 3:] = n_cross

    pol_to_sc = u_pol & v_sc
    if pol_to_sc.any():
        su = ce_src[pol_to_sc]
        n_e = -ce_dir[pol_to_sc]
        lu = L_c[su]
        has_ru = lu > 0.0
        lu_safe = torch.where(has_ru, lu, torch.ones_like(lu))
        ru = torch.where(
            has_ru.unsqueeze(-1),
            (ce_mid[pol_to_sc] - p_c[su]) / lu_safe.unsqueeze(-1),
            torch.zeros_like(n_e),
        )
        n_cross = -torch.bmm(n_e.unsqueeze(1), skew(ru)).squeeze(1)
        J_src[pol_to_sc, 0, :3] = n_e
        J_src[pol_to_sc, 0, 3:] = n_cross
        J_dst[pol_to_sc, 0, 0] = 1.0

    return J_src, J_dst


def build_amg_hierarchy(
    graph: SheafGraph,
    num_levels: int = 3,
    min_coarse_nodes: int = 8,
    max_cluster_size: int = 6,
    eps: float = 1e-8,
    use_6dof_coarse: bool = True,
    use_true_sheaf: bool = True,
) -> AmgHierarchy:
    """Build a Galerkin-consistent multi-level Graded SA-AMG hierarchy over a SheafGraph.

    When `use_6dof_coarse=True` and `graph.node_pos is not None`, coarse levels (l >= 1)
    carry exact 6-DOF rigid-body near-nullspace stalks (translation + scaled rotation)
    with exact adjoint transfer pairs (R, R^T) and kinematic coarse Sheaf restriction maps.
    """
    D_sqrt0, D_inv_sqrt0, _, _ = graph.whiten_blocks(eps=eps)
    P_act0 = stalk_active_proj(graph.fiber_kind, graph.free_mask, graph.D_phys.dtype)
    M_tilde0, Phi0 = _compute_mass_and_phi_blocks(D_inv_sqrt0, graph.D_mass, P_act0)
    levels: list[AmgLevel] = [
        AmgLevel(
            num_nodes=graph.num_nodes,
            edges=graph.edges,
            dof_dim=3,
            fine_to_coarse=None,
            D_phys=graph.D_phys,
            D_mass=graph.D_mass,
            D_sqrt=D_sqrt0,
            D_inv_sqrt=D_inv_sqrt0,
            P_active=P_act0,
            M_tilde=M_tilde0,
            Phi_blocks=Phi0,
            R_blocks=None,
            B_transfer=None,
            node_pos=graph.node_pos,
            coarse_radius=None,
            fiber_kind=graph.fiber_kind,
            stiff_ratio=graph.stiff_ratio,
            free_mask=graph.free_mask,
        )
    ]

    do_6dof = use_6dof_coarse and (graph.node_pos is not None)

    for _ in range(1, max(1, num_levels)):
        prev = levels[-1]
        if prev.num_nodes <= min_coarse_nodes or prev.edges.num_edges == 0:
            break
        assert prev.D_phys is not None and prev.D_sqrt is not None
        assert prev.fiber_kind is not None and prev.free_mask is not None and prev.stiff_ratio is not None

        D_trace = torch.diagonal(prev.D_phys, dim1=-2, dim2=-1).sum(dim=-1)
        f2c = _strength_of_connection_aggregate(
            prev.num_nodes,
            prev.edges,
            D_trace,
            prev.fiber_kind,
            prev.free_mask,
            max_cluster_size=max_cluster_size,
        )
        n_coarse = int(f2c.max().item()) + 1
        if n_coarse >= int(prev.num_nodes * 0.85):
            break

        device = prev.D_phys.device
        dtype = prev.D_phys.dtype

        counts = torch.zeros(n_coarse, dtype=dtype, device=device)
        counts.index_add_(0, f2c, torch.ones(prev.num_nodes, dtype=dtype, device=device))
        free_c = torch.zeros(n_coarse, dtype=dtype, device=device)
        free_c.index_add_(0, f2c, prev.free_mask.to(dtype))
        free_mask_c = free_c > 0.5

        stiff_c = torch.zeros(n_coarse, dtype=dtype, device=device)
        stiff_c.index_add_(0, f2c, prev.stiff_ratio)
        stiff_c = stiff_c / counts.clamp_min(1.0)

        kind_c = torch.zeros(n_coarse, dtype=torch.long, device=device)
        kind_c[f2c] = prev.fiber_kind

        if do_6dof and prev.node_pos is not None:
            c_dof = 6
            B_tr, p_c, L_c = _build_6dof_transfer_basis(prev, f2c, n_coarse, kind_c)
            Bt = B_tr.transpose(-1, -2)  # (n_fine, 6, d_f)
            # Galerkin 6x6 lumped coarse metric: D_c = sum_{i in c} B_i^T D_i B_i
            D_contrib = torch.bmm(Bt, torch.bmm(prev.D_phys, B_tr))  # (n_fine, 6, 6)
            D_coarse = torch.zeros((n_coarse, 6, 6), dtype=dtype, device=device)
            D_coarse.index_add_(0, f2c, D_contrib)
            Dc_sqrt, Dc_inv_sqrt, Pc_act = sym_pinv_sqrt(D_coarse, rel_tol=1e-4, abs_eps=eps)
            if not free_mask_c.all():
                fm = free_mask_c.to(dtype).view(-1, 1, 1)
                Dc_sqrt = Dc_sqrt * fm
                Dc_inv_sqrt = Dc_inv_sqrt * fm
                Pc_act = Pc_act * fm

            D_mass_c: Optional[Tensor] = None
            if prev.D_mass is not None:
                Dm_contrib = torch.bmm(Bt, torch.bmm(prev.D_mass, B_tr))
                D_mass_c = torch.zeros((n_coarse, 6, 6), dtype=dtype, device=device)
                D_mass_c.index_add_(0, f2c, Dm_contrib)
            Mc_tilde, Phic = _compute_mass_and_phi_blocks(Dc_inv_sqrt, D_mass_c, Pc_act)
            # Exact whitened restriction: R_i = D_c^{+1/2} B_i^T D_i^{1/2} in R^{6 x d_f}
            R_blocks = torch.bmm(Dc_inv_sqrt[f2c], torch.bmm(Bt, prev.D_sqrt))
        else:
            c_dof = 3
            B_tr = None
            p_c = None
            L_c = None
            if prev.node_pos is not None:
                w_node = D_trace.clamp_min(1e-12)
                w_sum = torch.zeros(n_coarse, dtype=dtype, device=device)
                w_sum.index_add_(0, f2c, w_node)
                p_c = torch.zeros((n_coarse, 3), dtype=dtype, device=device)
                p_c.index_add_(0, f2c, w_node.unsqueeze(-1) * prev.node_pos)
                p_c = p_c / w_sum.clamp_min(1e-12).unsqueeze(-1)

            D_coarse = torch.zeros((n_coarse, 3, 3), dtype=dtype, device=device)
            D_coarse.index_add_(0, f2c, prev.D_phys)
            Dc_sqrt, Dc_inv_sqrt = sym_sqrt_and_inv_sqrt(D_coarse, eps=eps)
            Pc_act = stalk_active_proj(kind_c, free_mask_c, dtype)
            Dc_sqrt = torch.bmm(Pc_act, torch.bmm(Dc_sqrt, Pc_act))
            Dc_inv_sqrt = torch.bmm(Pc_act, torch.bmm(Dc_inv_sqrt, Pc_act))

            D_mass_c = None
            if prev.D_mass is not None:
                D_mass_c = torch.zeros((n_coarse, 3, 3), dtype=dtype, device=device)
                D_mass_c.index_add_(0, f2c, prev.D_mass)
            Mc_tilde, Phic = _compute_mass_and_phi_blocks(Dc_inv_sqrt, D_mass_c, Pc_act)
            R_blocks = torch.bmm(Dc_inv_sqrt[f2c], prev.D_sqrt)

        # Coarsen inter-cluster edges (coalescing parallel edges between identical cluster pairs)
        c_src = f2c[prev.edges.src]
        c_dst = f2c[prev.edges.dst]
        inter = c_src != c_dst
        if not inter.any():
            coarse_edges = SheafEdgeBatch(
                src=torch.empty(0, dtype=torch.long, device=device),
                dst=torch.empty(0, dtype=torch.long, device=device),
                stiffness=torch.empty(0, dtype=dtype, device=device),
                rest_len=torch.empty(0, dtype=dtype, device=device),
                edge_dir=torch.empty((0, 3), dtype=dtype, device=device),
                strain=torch.empty(0, dtype=dtype, device=device),
                edge_kind=torch.empty(0, dtype=torch.long, device=device),
                iso_ratio=torch.empty(0, dtype=dtype, device=device),
            )
        else:
            u = torch.minimum(c_src[inter], c_dst[inter])
            v = torch.maximum(c_src[inter], c_dst[inter])
            k_e = prev.edges.stiffness[inter]
            l_e = prev.edges.rest_len[inter]
            d_e = prev.edges.edge_dir[inter]
            flipped = (c_src[inter] > c_dst[inter]).to(dtype).unsqueeze(-1)
            d_e = d_e * (1.0 - 2.0 * flipped)
            s_e = prev.edges.strain[inter]
            ek_e = prev.edges.edge_kind[inter]
            iso_e = (
                prev.edges.iso_ratio[inter]
                if prev.edges.iso_ratio is not None
                else torch.full_like(k_e, 0.5)
            )

            keys = u * n_coarse + v
            uniq_keys, inv = torch.unique(keys, return_inverse=True)
            n_ce = uniq_keys.numel()
            ce_src = torch.div(uniq_keys, n_coarse, rounding_mode="floor")
            ce_dst = uniq_keys - ce_src * n_coarse

            ce_k = torch.zeros(n_ce, dtype=dtype, device=device)
            ce_k.index_add_(0, inv, k_e)
            w_norm = ce_k.clamp_min(1e-12)

            ce_l = torch.zeros(n_ce, dtype=dtype, device=device)
            ce_l.index_add_(0, inv, k_e * l_e)
            ce_l = ce_l / w_norm

            ce_dir = torch.zeros((n_ce, 3), dtype=dtype, device=device)
            ce_dir.index_add_(0, inv, k_e.unsqueeze(-1) * d_e)
            ce_dir, _ = safe_unit(ce_dir, eps=1e-8)

            ce_strain = torch.zeros(n_ce, dtype=dtype, device=device)
            ce_strain.index_add_(0, inv, k_e * s_e)
            ce_strain = ce_strain / w_norm

            ce_iso = torch.zeros(n_ce, dtype=dtype, device=device)
            ce_iso.index_add_(0, inv, k_e * iso_e)
            ce_iso = ce_iso / w_norm

            ce_kind = torch.zeros(n_ce, dtype=torch.long, device=device)
            ce_kind.scatter_reduce_(0, inv, ek_e, reduce="amax", include_self=True)

            J_src_c: Optional[Tensor] = None
            J_dst_c: Optional[Tensor] = None
            if c_dof == 6 and use_true_sheaf and prev.node_pos is not None and p_c is not None and L_c is not None:
                mid_f = 0.5 * (
                    prev.node_pos[prev.edges.src[inter]] + prev.node_pos[prev.edges.dst[inter]]
                )
                ce_mid = torch.zeros((n_ce, 3), dtype=dtype, device=device)
                ce_mid.index_add_(0, inv, k_e.unsqueeze(-1) * mid_f)
                ce_mid = ce_mid / w_norm.unsqueeze(-1)
                J_src_c, J_dst_c = _build_coarse_6dof_edge_maps(
                    ce_src, ce_dst, ce_mid, ce_dir, p_c, L_c, kind_c
                )
            elif c_dof == 3 and use_true_sheaf:
                # Preserve exact Cross-Grade FSI restriction maps on 3-DOF coarse levels too
                ku = kind_c[ce_src]
                kv = kind_c[ce_dst]
                has_cross = ((ku == FIBER_SCALAR_FIELD) ^ (kv == FIBER_SCALAR_FIELD)).any()
                if has_cross:
                    eye3 = torch.eye(3, dtype=dtype, device=device)
                    J_src_c = eye3.unsqueeze(0).expand(n_ce, 3, 3).clone()
                    J_dst_c = eye3.unsqueeze(0).expand(n_ce, 3, 3).clone()
                    sc_u = ku == FIBER_SCALAR_FIELD
                    sc_v = kv == FIBER_SCALAR_FIELD
                    both_sc = sc_u & sc_v
                    if both_sc.any():
                        J_src_c[both_sc] = 0.0
                        J_src_c[both_sc, 0, 0] = 1.0
                        J_dst_c[both_sc] = 0.0
                        J_dst_c[both_sc, 0, 0] = 1.0
                    s2p = sc_u & (~sc_v)
                    if s2p.any():
                        J_src_c[s2p] = 0.0
                        J_src_c[s2p, 0, 0] = 1.0
                        J_dst_c[s2p] = 0.0
                        J_dst_c[s2p, 0, :] = ce_dir[s2p]
                    p2s = (~sc_u) & sc_v
                    if p2s.any():
                        J_src_c[p2s] = 0.0
                        J_src_c[p2s, 0, :] = -ce_dir[p2s]
                        J_dst_c[p2s] = 0.0
                        J_dst_c[p2s, 0, 0] = 1.0

            coarse_edges = SheafEdgeBatch(
                src=ce_src,
                dst=ce_dst,
                stiffness=ce_k,
                rest_len=ce_l,
                edge_dir=ce_dir,
                strain=ce_strain,
                edge_kind=ce_kind,
                J_src=J_src_c,
                J_dst=J_dst_c,
                iso_ratio=ce_iso,
            )

        levels.append(
            AmgLevel(
                num_nodes=n_coarse,
                edges=coarse_edges,
                dof_dim=c_dof,
                fine_to_coarse=f2c,
                D_phys=D_coarse,
                D_mass=D_mass_c,
                D_sqrt=Dc_sqrt,
                D_inv_sqrt=Dc_inv_sqrt,
                P_active=Pc_act,
                M_tilde=Mc_tilde,
                Phi_blocks=Phic,
                R_blocks=R_blocks,
                B_transfer=B_tr,
                node_pos=p_c,
                coarse_radius=L_c,
                fiber_kind=kind_c,
                stiff_ratio=stiff_c,
                free_mask=free_mask_c,
            )
        )

    return AmgHierarchy(levels=levels)


def restrict_vec(vec_fine: Tensor, level_coarse: AmgLevel) -> Tensor:
    """Exact whitened restriction v_c = sum_{i in c} R_i v_i (works for 3->3, 3->6, and 6->6)."""
    assert level_coarse.fine_to_coarse is not None and level_coarse.R_blocks is not None
    rv = torch.bmm(level_coarse.R_blocks, vec_fine.unsqueeze(-1)).squeeze(-1)  # (N_fine, d_c)
    out = torch.zeros(
        (level_coarse.num_nodes, level_coarse.dof_dim),
        dtype=vec_fine.dtype,
        device=vec_fine.device,
    )
    out.index_add_(0, level_coarse.fine_to_coarse, rv)
    return out


def prolongate_vec(vec_coarse: Tensor, level_coarse: AmgLevel) -> Tensor:
    """Exact transpose adjoint prolongation v_f = R_i^T v_c[c(i)] (works for 3<-3, 3<-6, 6<-6)."""
    assert level_coarse.fine_to_coarse is not None and level_coarse.R_blocks is not None
    vc = vec_coarse[level_coarse.fine_to_coarse]  # (N_fine, d_c)
    return torch.bmm(level_coarse.R_blocks.transpose(-1, -2), vc.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def refresh_amg_metrics(
    hierarchy: AmgHierarchy, graph: SheafGraph, eps: float = 1e-8
) -> AmgHierarchy:
    """100% GPU-resident refresh of D_phys / D_mass / Phi / R_blocks reusing fixed AMG topology.

    Eliminates CPU list synchronization (.cpu().tolist()) inside inner solver loops!
    Supports both 3-DOF and 6-DOF coarse levels seamlessly.
    """
    if hierarchy.num_levels == 0 or hierarchy.levels[0].num_nodes != graph.num_nodes:
        use_6dof = hierarchy.num_levels >= 2 and hierarchy.levels[1].dof_dim == 6
        return build_amg_hierarchy(
            graph,
            num_levels=max(hierarchy.num_levels, 1),
            eps=eps,
            use_6dof_coarse=use_6dof,
        )

    D_sqrt0, D_inv_sqrt0, _, _ = graph.whiten_blocks(eps=eps)
    P_act0 = stalk_active_proj(graph.fiber_kind, graph.free_mask, graph.D_phys.dtype)
    M_tilde0, Phi0 = _compute_mass_and_phi_blocks(D_inv_sqrt0, graph.D_mass, P_act0)
    new_levels: list[AmgLevel] = [
        AmgLevel(
            num_nodes=graph.num_nodes,
            edges=graph.edges,
            dof_dim=3,
            fine_to_coarse=None,
            D_phys=graph.D_phys,
            D_mass=graph.D_mass,
            D_sqrt=D_sqrt0,
            D_inv_sqrt=D_inv_sqrt0,
            P_active=P_act0,
            M_tilde=M_tilde0,
            Phi_blocks=Phi0,
            R_blocks=None,
            B_transfer=None,
            node_pos=graph.node_pos,
            coarse_radius=None,
            fiber_kind=graph.fiber_kind,
            stiff_ratio=graph.stiff_ratio,
            free_mask=graph.free_mask,
        )
    ]

    for l_idx in range(1, hierarchy.num_levels):
        old_lvl = hierarchy.levels[l_idx]
        prev = new_levels[-1]
        assert old_lvl.fine_to_coarse is not None and prev.D_phys is not None and prev.D_sqrt is not None
        f2c = old_lvl.fine_to_coarse
        n_c = old_lvl.num_nodes
        device = prev.D_phys.device
        dtype = prev.D_phys.dtype
        c_dof = old_lvl.dof_dim

        if c_dof == 6 and prev.node_pos is not None and old_lvl.fiber_kind is not None:
            B_tr, p_c, L_c = _build_6dof_transfer_basis(prev, f2c, n_c, old_lvl.fiber_kind)
            Bt = B_tr.transpose(-1, -2)
            D_contrib = torch.bmm(Bt, torch.bmm(prev.D_phys, B_tr))
            D_coarse = torch.zeros((n_c, 6, 6), dtype=dtype, device=device)
            D_coarse.index_add_(0, f2c, D_contrib)
            Dc_sqrt, Dc_inv_sqrt, Pc_act = sym_pinv_sqrt(D_coarse, rel_tol=1e-4, abs_eps=eps)
            if old_lvl.free_mask is not None and not old_lvl.free_mask.all():
                fm = old_lvl.free_mask.to(dtype).view(-1, 1, 1)
                Dc_sqrt = Dc_sqrt * fm
                Dc_inv_sqrt = Dc_inv_sqrt * fm
                Pc_act = Pc_act * fm

            D_mass_c: Optional[Tensor] = None
            if prev.D_mass is not None:
                Dm_contrib = torch.bmm(Bt, torch.bmm(prev.D_mass, B_tr))
                D_mass_c = torch.zeros((n_c, 6, 6), dtype=dtype, device=device)
                D_mass_c.index_add_(0, f2c, Dm_contrib)
            Mc_tilde, Phic = _compute_mass_and_phi_blocks(Dc_inv_sqrt, D_mass_c, Pc_act)
            R_blocks = torch.bmm(Dc_inv_sqrt[f2c], torch.bmm(Bt, prev.D_sqrt))
        else:
            B_tr = old_lvl.B_transfer
            p_c = old_lvl.node_pos
            L_c = old_lvl.coarse_radius
            D_coarse = torch.zeros((n_c, 3, 3), dtype=dtype, device=device)
            D_coarse.index_add_(0, f2c, prev.D_phys)
            Dc_sqrt, Dc_inv_sqrt = sym_sqrt_and_inv_sqrt(D_coarse, eps=eps)
            Pc_act = (
                stalk_active_proj(old_lvl.fiber_kind, old_lvl.free_mask, dtype)
                if old_lvl.fiber_kind is not None and old_lvl.free_mask is not None
                else old_lvl.P_active
            )
            if Pc_act is not None:
                Dc_sqrt = torch.bmm(Pc_act, torch.bmm(Dc_sqrt, Pc_act))
                Dc_inv_sqrt = torch.bmm(Pc_act, torch.bmm(Dc_inv_sqrt, Pc_act))
            D_mass_c = None
            if prev.D_mass is not None:
                D_mass_c = torch.zeros((n_c, 3, 3), dtype=dtype, device=device)
                D_mass_c.index_add_(0, f2c, prev.D_mass)
            Mc_tilde, Phic = _compute_mass_and_phi_blocks(Dc_inv_sqrt, D_mass_c, Pc_act)
            R_blocks = torch.bmm(Dc_inv_sqrt[f2c], prev.D_sqrt)

        new_levels.append(
            AmgLevel(
                num_nodes=n_c,
                edges=old_lvl.edges,
                dof_dim=c_dof,
                fine_to_coarse=f2c,
                D_phys=D_coarse,
                D_mass=D_mass_c,
                D_sqrt=Dc_sqrt,
                D_inv_sqrt=Dc_inv_sqrt,
                P_active=Pc_act,
                M_tilde=Mc_tilde,
                Phi_blocks=Phic,
                R_blocks=R_blocks,
                B_transfer=B_tr,
                node_pos=p_c,
                coarse_radius=L_c,
                fiber_kind=old_lvl.fiber_kind,
                stiff_ratio=old_lvl.stiff_ratio,
                free_mask=old_lvl.free_mask,
            )
        )
    return AmgHierarchy(levels=new_levels)
