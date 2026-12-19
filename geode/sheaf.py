"""Unified Graded Cellular Sheaf, Native 6-DOF SE(3) Gauge Bundle & Adaptive RG SA-AMG (GEODE 3.0).

Unifies every non-analytical physical domain of Industrial Kerf's 4D `WorldArena` into one
parity-graded O(3)/Cl_{3,0} Cellular Sheaf & Principal SE(3) Gauge Bundle representation:
    - Fiber kind 0 (Grade 1, polar R^3):          Deformable vertex (cloth, tet, iMPM, rod centerline, SPH)
    - Fiber kind 1 (Grade 1, polar R^3):          Rigid / fracture / articulation linear COM DOF (legacy split)
    - Fiber kind 2 (Grade 2, axial so(3)):        Rigid / fracture / articulation angular DOF (legacy split)
    - Fiber kind 3 (Grade 2, axial so(3)):        Cosserat rod material frame DOF
    - Fiber kind 4 (Grade 0, scalar R):           Coarse fluid brick / 1000:1 multiphase / thermal / 4D acoustics
                                                  (embedded cleanly in lane 0 `[p, 0, ...]` for uniform GPU packing)
    - Fiber kind 5 (Grade 1 + Grade 2, se(3)):    Native 6-DOF rigid/fracture/Cosserat gauge stalk `[dx, dtheta]`
                                                  eliminating lin/ang AMG tree splitting at Level 0!

Canonical Sheaf 1-cell (`edge_kind`) contract:
    - 0: EDGE_ELASTIC          (membrane / tet / bar / rod stretch / iMPM grid)
    - 1: EDGE_BENDING          (hinge bending / Kirchhoff shell / Cosserat Darboux)
    - 2: EDGE_CONTACT          (active obstacle / VT / EE / rigid-rigid contact)
    - 3: EDGE_COUPLING         (Dirac port / constraint coupling)
    - 4: EDGE_SCALAR_FLUX      (Grade-0 fluid cut-cell / 1000:1 multiphase rho^-1 / thermal / acoustic flux)
    - 5: EDGE_FSI_COUPLE       (Cross-Grade scalar <-> solid/rigid normal flux, FSI & vibro-acoustics)
    - 6: EDGE_TIMOSHENKO_6DOF  (Anisotropic 6-DOF SE(3) fracture/beam gauge bond with lever-arm transport)

Mathematical upgrades in GEODE 3.0:
    1. Native Level-0 6-DOF SE(3) Gauge Bundle Fusion (Track 7A):
       Automatically fuses coupled `(lin, ang)` rigid pairs into native `FIBER_RIGID_6DOF` stalks
       carrying exact 6x6 `D_rigid6` whitening, exact lever-arm SE(3) restriction maps
       `J_src = [[I_3, -[r_a]_x], [0, beta I_3]]`, and Steiner parallel-axis coarsening across
       all levels l = 0..L (preserving exact global SPD and ker(delta) = se(3) at Level 0!).
    2. Anisotropic Edge-Tensor Invariants & Energy-Aware Affinity (Track 7B):
       Supports `stiffness_rot` and `edge_aniso` invariants plus directional energy-norm affinity
       for 1000:1 variable-density multiphase interfaces and orthotropic/Timoshenko structures.
    3. Adaptive Wilsonian RG Depth & Parallel GPU-Friendly Aggregation (Track 8):
       Recursively coarsens up to `max_levels` (default 8) until `num_nodes <= min_coarse_nodes`,
       maintaining true O(N) mesh-independence from N = 10^2 to N = 10^6 with zero retraining,
       with deterministic O(3)-invariant quantized heavy-edge matching (both exact & parallel).

Model-Centric Contract:
    The stalk/edge contract defined here is owned by `geode`. When new fiber grades, native
    6-DOF stalks, or tensor edge maps are introduced, Industrial Kerf (`kerf-geode` /
    `kerf-sim/src/arena/geode.rs`) adapts forward to match this sheaf contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from geode.math_utils import safe_unit, skew, sym_pinv_sqrt, sym_sqrt_and_inv_sqrt

from geode.spec import (
    EDGE_BENDING,
    EDGE_CONTACT,
    EDGE_COUPLING,
    EDGE_ELASTIC,
    EDGE_FSI_COUPLE,
    EDGE_SCALAR_FLUX,
    EDGE_TIMOSHENKO_6DOF,
    FIBER_DEFORMABLE,
    FIBER_RIGID_6DOF,
    FIBER_RIGID_ANG,
    FIBER_RIGID_LIN,
    FIBER_ROD_FRAME,
    FIBER_SCALAR_FIELD,
    NUM_EDGE_KINDS,
    NUM_FIBER_KINDS,
)


def stalk_lane_mask(
    fiber_kind: Tensor,
    free_mask: Tensor,
    dtype: torch.dtype,
    dof_dim: int = 3,
    lane_free_mask: Optional[Tensor] = None,
) -> Tensor:
    """Return active component mask `(N, dof_dim)` respecting parity-graded stalk geometry.

    - `dof_dim == 3`: `[1,1,1]` for polar/axial, `[1,0,0]` for scalar.
    - `dof_dim == 6`: `[1,1,1,0,0,0]` for 3-DOF polar, `[0,0,0,1,1,1]` for 3-DOF axial,
                      `[1,0,0,0,0,0]` for Grade-0 scalar, `[1,1,1,1,1,1]` for native 6-DOF rigid.
    """
    N = fiber_kind.shape[0]
    device = fiber_kind.device
    if dof_dim == 3:
        mask = torch.ones((N, 3), dtype=dtype, device=device)
        is_scalar = fiber_kind == FIBER_SCALAR_FIELD
        if is_scalar.any():
            mask[is_scalar, 1] = 0.0
            mask[is_scalar, 2] = 0.0
    elif dof_dim == 6:
        mask = torch.zeros((N, 6), dtype=dtype, device=device)
        is_scalar = fiber_kind == FIBER_SCALAR_FIELD
        is_polar = (fiber_kind == FIBER_DEFORMABLE) | (fiber_kind == FIBER_RIGID_LIN)
        is_axial = (fiber_kind == FIBER_RIGID_ANG) | (fiber_kind == FIBER_ROD_FRAME)
        is_6dof = fiber_kind == FIBER_RIGID_6DOF
        if is_scalar.any():
            mask[is_scalar, 0] = 1.0
        if is_polar.any():
            mask[is_polar, :3] = 1.0
        if is_axial.any():
            mask[is_axial, 3:] = 1.0
        if is_6dof.any():
            mask[is_6dof, :] = 1.0
    else:
        raise ValueError(f"Unsupported stalk dof_dim={dof_dim}, expected 3 or 6")

    if lane_free_mask is not None:
        return mask * lane_free_mask.to(dtype)
    return mask * free_mask.to(dtype).unsqueeze(-1)


def stalk_active_proj(
    fiber_kind: Tensor,
    free_mask: Tensor,
    dtype: torch.dtype,
    dof_dim: int = 3,
    lane_free_mask: Optional[Tensor] = None,
) -> Tensor:
    """Return Level-0 active stalk projector `(N, dof_dim, dof_dim)`."""
    lane = stalk_lane_mask(fiber_kind, free_mask, dtype, dof_dim=dof_dim, lane_free_mask=lane_free_mask)
    return torch.diag_embed(lane)


@dataclass
class SheafEdgeBatch:
    """Undirected Sheaf 1-cells at a single multigrid level.

    `J_src` and `J_dst` hold exact analytical Sheaf / SE(3) gauge restriction maps mapping
    endpoint stalks into the shared edge fiber space (`(E, d_edge, d_node)`):
        delta_e(u) = J_src u_i - J_dst u_j.
    When `J_src` and `J_dst` are None, endpoints use the identity map I_{d_node}.
    """

    src: Tensor  # (E,) int64
    dst: Tensor  # (E,) int64
    stiffness: Tensor  # (E,) float >= 0 (primary axial/translational/scalar stiffness)
    rest_len: Tensor  # (E,) float >= 0
    edge_dir: Tensor  # (E, 3) unit axis in world space (zero if non-spatial)
    strain: Tensor  # (E,) dimensionless strain or penetration indicator
    edge_kind: Tensor  # (E,) int64 in {0..6}
    J_src: Optional[Tensor] = None  # (E, d_e, d_n) optional restriction map for src
    J_dst: Optional[Tensor] = None  # (E, d_e, d_n) optional restriction map for dst
    iso_ratio: Optional[Tensor] = None  # (E,) float in [0, 1]: transverse/axial stiffness ratio
    # GEODE 3.0 anisotropic edge-tensor invariants (Track 7B)
    stiffness_rot: Optional[Tensor] = None  # (E,) float >= 0: rotational/bending/torsion stiffness
    edge_aniso: Optional[Tensor] = None  # (E,) float in [0, 1]: transverse/shear anisotropy index
    edge_mid: Optional[Tensor] = None  # (E, 3) optional physical bond attachment point (for SE(3) lever arms)

    @property
    def num_edges(self) -> int:
        return int(self.src.numel())


@dataclass
class SheafGaugeMap:
    """Exact congruent pack/unpack embedding between split 3-DOF rigid graphs and Steiner-scaled 6-DOF gauge graphs.

    Uses Steiner gyration-radius scaling `E = diag(I_3, r_gyr^{-1} I_3)` on paired rigid stalks so:
      - Covectors (forces/torques) map via `pack_force(f) = E f` (all 6 entries have uniform Force units!),
      - Displacements map via `unpack_disp(dq_g) = E^T dq_g` (exact transpose adjoint!),
      - Primal displacements pack via `pack_disp(dq) = E^{-1} dq` (`(u, r_gyr * theta)`),
      - Any SPD operator `P_gauge` yields an exact SPD operator `E^T P_gauge E` on `(N_ext, 3)`
        that is 100% invariant under length-unit rescaling (mm <-> m <-> km)!
    """

    num_ext_nodes: int
    num_gauge_nodes: int
    # For each external node i in [0, num_ext_nodes): gauge node index and lane slice (0=lanes 0..3, 1=lanes 3..6)
    ext_to_gauge: Tensor  # (N_ext,) int64
    ext_is_upper_half: Tensor  # (N_ext,) bool (True => maps to lanes [3:6], False => lanes [0:3])
    ext_fiber_kind: Tensor  # (N_ext,) int64
    ext_free_mask: Tensor  # (N_ext,) bool
    ext_ang_scale: Optional[Tensor] = None  # (N_ext,) float > 0 (r_gyr on paired rigid angular nodes, else 1)

    def pack_force(self, f_ext: Tensor) -> Tensor:
        """Covector embedding `E f_ext`: `(N_ext, 3)` -> `(N_gauge, 6)` with uniform force units."""
        out = torch.zeros((self.num_gauge_nodes, 6), dtype=f_ext.dtype, device=f_ext.device)
        lo = ~self.ext_is_upper_half
        hi = self.ext_is_upper_half
        if lo.any():
            out[self.ext_to_gauge[lo], :3] = f_ext[lo]
        if hi.any():
            f_hi = f_ext[hi]
            if self.ext_ang_scale is not None:
                f_hi = f_hi / self.ext_ang_scale[hi].unsqueeze(-1).clamp_min(1e-8)
            out[self.ext_to_gauge[hi], 3:] = f_hi
        return out

    def pack_disp(self, dq_ext: Tensor) -> Tensor:
        """Primal displacement embedding `E^{-1} dq_ext`: `(N_ext, 3)` -> `(N_gauge, 6)` (`(u, r_gyr * theta)`)."""
        out = torch.zeros((self.num_gauge_nodes, 6), dtype=dq_ext.dtype, device=dq_ext.device)
        lo = ~self.ext_is_upper_half
        hi = self.ext_is_upper_half
        if lo.any():
            out[self.ext_to_gauge[lo], :3] = dq_ext[lo]
        if hi.any():
            d_hi = dq_ext[hi]
            if self.ext_ang_scale is not None:
                d_hi = d_hi * self.ext_ang_scale[hi].unsqueeze(-1)
            out[self.ext_to_gauge[hi], 3:] = d_hi
        return out

    def unpack_disp(self, dq_gauge: Tensor) -> Tensor:
        """Exact transpose adjoint `E^T dq_gauge`: `(N_gauge, 6)` -> `(N_ext, 3)`."""
        out = torch.zeros((self.num_ext_nodes, 3), dtype=dq_gauge.dtype, device=dq_gauge.device)
        lo = ~self.ext_is_upper_half
        hi = self.ext_is_upper_half
        if lo.any():
            out[lo] = dq_gauge[self.ext_to_gauge[lo], :3]
        if hi.any():
            d_hi = dq_gauge[self.ext_to_gauge[hi], 3:]
            if self.ext_ang_scale is not None:
                d_hi = d_hi / self.ext_ang_scale[hi].unsqueeze(-1).clamp_min(1e-8)
            out[hi] = d_hi
        return out * stalk_lane_mask(self.ext_fiber_kind, self.ext_free_mask, dq_gauge.dtype, dof_dim=3)

    def pack(self, v_ext: Tensor) -> Tensor:
        """Alias for `pack_force` (exact transpose pair with `unpack`)."""
        return self.pack_force(v_ext)

    def unpack(self, v_gauge: Tensor) -> Tensor:
        """Alias for `unpack_disp` (exact transpose pair with `pack`)."""
        return self.unpack_disp(v_gauge)


@dataclass
class AmgLevel:
    """One level of the Adaptive-RG Graded SE(3)-Gauge SA-AMG hierarchy."""

    num_nodes: int
    edges: SheafEdgeBatch
    dof_dim: int = 3  # 3 on pure deformable/scalar Level 0, 6 on native 6-DOF Level 0 & all coarse levels
    fine_to_coarse: Optional[Tensor] = None  # (N_fine,) int64
    D_phys: Optional[Tensor] = None  # (N_l, d, d)
    D_mass: Optional[Tensor] = None  # (N_l, d, d)
    D_sqrt: Optional[Tensor] = None  # (N_l, d, d)
    D_inv_sqrt: Optional[Tensor] = None  # (N_l, d, d)
    P_active: Optional[Tensor] = None  # (N_l, d, d)
    M_tilde: Optional[Tensor] = None  # (N_l, d, d)
    Phi_blocks: Optional[Tensor] = None  # (N_l, d, d)
    R_blocks: Optional[Tensor] = None  # (N_fine, d_c, d_f)
    B_transfer: Optional[Tensor] = None  # (N_fine, d_f, d_c)
    node_pos: Optional[Tensor] = None  # (N_l, 3)
    coarse_radius: Optional[Tensor] = None  # (N_l,)
    fiber_kind: Optional[Tensor] = None  # (N_l,) int64
    stiff_ratio: Optional[Tensor] = None  # (N_l,) float in [0, 1]
    free_mask: Optional[Tensor] = None  # (N_l,) bool
    lane_free_mask: Optional[Tensor] = None  # (N_l, d) optional per-lane free mask for partially pinned 6-DOF


@dataclass
class AmgHierarchy:
    """Multi-level Adaptive-RG Galerkin-consistent SA-AMG hierarchy over a SheafGraph."""

    levels: list[AmgLevel]
    gauge_map: Optional[SheafGaugeMap] = None  # Set when split rigid_pairs were fused into Level-0 6-DOF gauge

    @property
    def num_levels(self) -> int:
        return len(self.levels)


@dataclass
class SheafGraph:
    """Canonical unified multiphysics Graded Sheaf / SE(3) Gauge Bundle representation at Level 0."""

    num_nodes: int
    fiber_kind: Tensor  # (N,) int64 in {0..5}
    free_mask: Tensor  # (N,) bool (False => pinned/static DOF, bitwise invariant)
    D_phys: Tensor  # (N, d, d) SPD local physical metric per node (d = 3 or 6)
    stiff_ratio: Tensor  # (N,) k_ii / (m_i/h^2 + k_ii) in [0, 1]
    edges: SheafEdgeBatch
    # Optional coupled 6-DOF rigid pairs for split 3-DOF layout: [lin_idx, ang_idx]
    rigid_pairs: Optional[Tensor] = None  # (M, 2) int64
    D_rigid6: Optional[Tensor] = None  # (M, 6, 6) float
    D_mass: Optional[Tensor] = None  # (N, d, d) float
    node_pos: Optional[Tensor] = None  # (N, 3) float
    nullspace_zero_mean: Optional[Tensor] = None  # (N,) bool
    # GEODE 3.0 native 6-DOF & Steiner radius extensions
    node_radius: Optional[Tensor] = None  # (N,) float >= 0 intrinsic body gyration radius
    lane_free_mask: Optional[Tensor] = None  # (N, d) bool optional per-lane mask

    @property
    def dof_dim(self) -> int:
        return int(self.D_phys.shape[-1])

    def whiten_blocks(
        self, eps: float = 1e-8
    ) -> tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
        """Compute exact O(3)-equivariant (D^{1/2}, D^{-1/2}) for all stalks (3x3 or 6x6)."""
        d = self.dof_dim
        P0 = stalk_active_proj(
            self.fiber_kind,
            self.free_mask,
            self.D_phys.dtype,
            dof_dim=d,
            lane_free_mask=self.lane_free_mask,
        )
        if d == 6:
            D_masked = torch.bmm(P0, torch.bmm(self.D_phys, P0))
            D_sqrt, D_inv_sqrt, _ = sym_pinv_sqrt(D_masked, rel_tol=1e-6, abs_eps=eps)
            D_sqrt = torch.bmm(P0, torch.bmm(D_sqrt, P0))
            D_inv_sqrt = torch.bmm(P0, torch.bmm(D_inv_sqrt, P0))
            return D_sqrt, D_inv_sqrt, None, None

        D_sqrt, D_inv_sqrt = sym_sqrt_and_inv_sqrt(self.D_phys, eps=eps)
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
        d = self.dof_dim
        g_tilde = torch.bmm(D_inv_sqrt, g_phys.unsqueeze(-1)).squeeze(-1)
        if (
            d == 3
            and self.rigid_pairs is not None
            and R6_inv_sqrt is not None
            and self.rigid_pairs.numel() > 0
        ):
            lin_idx = self.rigid_pairs[:, 0]
            ang_idx = self.rigid_pairs[:, 1]
            g6 = torch.cat([g_phys[lin_idx], g_phys[ang_idx]], dim=-1)
            g6_t = torch.bmm(R6_inv_sqrt, g6.unsqueeze(-1)).squeeze(-1)
            g_tilde = g_tilde.clone()
            g_tilde[lin_idx] = g6_t[:, :3]
            g_tilde[ang_idx] = g6_t[:, 3:]
        return g_tilde * stalk_lane_mask(
            self.fiber_kind, self.free_mask, g_tilde.dtype, dof_dim=d, lane_free_mask=self.lane_free_mask
        )

    def whiten_disp(
        self,
        dq_phys: Tensor,
        D_sqrt: Tensor,
        R6_sqrt: Optional[Tensor] = None,
    ) -> Tensor:
        """Transform physical displacement dq -> whitened displacement s_tilde = D^{1/2} dq."""
        d = self.dof_dim
        s_tilde = torch.bmm(D_sqrt, dq_phys.unsqueeze(-1)).squeeze(-1)
        if (
            d == 3
            and self.rigid_pairs is not None
            and R6_sqrt is not None
            and self.rigid_pairs.numel() > 0
        ):
            lin_idx = self.rigid_pairs[:, 0]
            ang_idx = self.rigid_pairs[:, 1]
            dq6 = torch.cat([dq_phys[lin_idx], dq_phys[ang_idx]], dim=-1)
            s6 = torch.bmm(R6_sqrt, dq6.unsqueeze(-1)).squeeze(-1)
            s_tilde = s_tilde.clone()
            s_tilde[lin_idx] = s6[:, :3]
            s_tilde[ang_idx] = s6[:, 3:]
        return s_tilde * stalk_lane_mask(
            self.fiber_kind, self.free_mask, s_tilde.dtype, dof_dim=d, lane_free_mask=self.lane_free_mask
        )

    def unwhiten_disp(
        self,
        delta_tilde: Tensor,
        D_inv_sqrt: Tensor,
        R6_inv_sqrt: Optional[Tensor] = None,
    ) -> Tensor:
        """Transform whitened step delta_tilde -> physical displacement dq = D^{-1/2} delta_tilde."""
        d = self.dof_dim
        dq = torch.bmm(D_inv_sqrt, delta_tilde.unsqueeze(-1)).squeeze(-1)
        if (
            d == 3
            and self.rigid_pairs is not None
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
        return dq * stalk_lane_mask(
            self.fiber_kind, self.free_mask, dq.dtype, dof_dim=d, lane_free_mask=self.lane_free_mask
        )


def fuse_rigid_pairs_to_6dof_gauge(
    graph: SheafGraph,
    use_true_sheaf: bool = True,
) -> tuple[SheafGraph, Optional[SheafGaugeMap]]:
    """Track 7A — Transparently fuse split `(FIBER_RIGID_LIN, FIBER_RIGID_ANG)` pairs into native
    Level-0 `FIBER_RIGID_6DOF` SE(3) gauge stalks with exact 6x6 `D_rigid6` whitening and exact
    kinematic SE(3) parallel-transport edge restriction maps `(J_src, J_dst)`.

    - If `graph` already has `dof_dim == 6` or has no `rigid_pairs`, returns `(graph, None)` (zero cost!).
    - Otherwise builds an exact orthogonal `SheafGaugeMap` so `E^T P_gauge E` is bit-exact SPD on the
      caller's `(N_ext, 3)` layout while uniting translational & rotational DOFs into ONE AMG tree!
    """
    if (
        graph.dof_dim == 6
        or graph.rigid_pairs is None
        or graph.D_rigid6 is None
        or graph.rigid_pairs.numel() == 0
    ):
        return graph, None

    N_ext = graph.num_nodes
    M = int(graph.rigid_pairs.shape[0])
    dtype = graph.D_phys.dtype
    device = graph.D_phys.device

    lin_ids = graph.rigid_pairs[:, 0]
    ang_ids = graph.rigid_pairs[:, 1]

    is_paired_ang = torch.zeros(N_ext, dtype=torch.bool, device=device)
    is_paired_ang[ang_ids] = True
    is_paired_lin = torch.zeros(N_ext, dtype=torch.bool, device=device)
    is_paired_lin[lin_ids] = True

    # Build deterministic 1-to-1 gauge indices keeping non-angular nodes in order
    keep_mask = ~is_paired_ang
    N_g = int(keep_mask.sum().item())
    ext_to_gauge = torch.full((N_ext,), -1, dtype=torch.long, device=device)
    ext_to_gauge[keep_mask] = torch.arange(N_g, dtype=torch.long, device=device)
    ext_to_gauge[ang_ids] = ext_to_gauge[lin_ids]

    ext_is_upper = (
        (graph.fiber_kind == FIBER_RIGID_ANG) | (graph.fiber_kind == FIBER_ROD_FRAME)
    )

    # Assemble native 6-DOF stalk metadata
    fk_g = graph.fiber_kind[keep_mask].clone()
    g_rigid = ext_to_gauge[lin_ids]
    fk_g[g_rigid] = FIBER_RIGID_6DOF

    lane_free_g = torch.zeros((N_g, 6), dtype=torch.bool, device=device)
    lo_ext = ~ext_is_upper
    hi_ext = ext_is_upper
    if lo_ext.any():
        lane_free_g[ext_to_gauge[lo_ext], :3] = graph.free_mask[lo_ext].unsqueeze(-1)
    if hi_ext.any():
        lane_free_g[ext_to_gauge[hi_ext], 3:] = graph.free_mask[hi_ext].unsqueeze(-1)
    is_sc_g = fk_g == FIBER_SCALAR_FIELD
    if is_sc_g.any():
        lane_free_g[is_sc_g, 1:] = False
    free_mask_g = lane_free_g.any(dim=-1)

    D_phys_g = torch.zeros((N_g, 6, 6), dtype=dtype, device=device)
    non_rigid_lo = lo_ext & (~is_paired_lin)
    if non_rigid_lo.any():
        D_phys_g[ext_to_gauge[non_rigid_lo], :3, :3] = graph.D_phys[non_rigid_lo]
    unpaired_hi = hi_ext & (~is_paired_ang)
    if unpaired_hi.any():
        D_phys_g[ext_to_gauge[unpaired_hi], 3:, 3:] = graph.D_phys[unpaired_hi]
    D_phys_g[g_rigid] = graph.D_rigid6

    D_mass_g: Optional[Tensor] = None
    if graph.D_mass is not None:
        D_mass_g = torch.zeros((N_g, 6, 6), dtype=dtype, device=device)
        if lo_ext.any():
            D_mass_g[ext_to_gauge[lo_ext], :3, :3] = graph.D_mass[lo_ext]
        if hi_ext.any():
            D_mass_g[ext_to_gauge[hi_ext], 3:, 3:] = graph.D_mass[hi_ext]

    stiff_g = graph.stiff_ratio[keep_mask].clone()
    stiff_g[g_rigid] = 0.5 * (graph.stiff_ratio[lin_ids] + graph.stiff_ratio[ang_ids])

    pos_g = graph.node_pos[keep_mask].clone() if graph.node_pos is not None else None
    zm_g = graph.nullspace_zero_mean[keep_mask].clone() if graph.nullspace_zero_mean is not None else None

    # Intrinsic Steiner gyration radius r_gyr = sqrt(tr(I_world) / tr(M)) directly from D_mass (O(3)- & E-scale invariant!)
    rad_g = torch.zeros(N_g, dtype=dtype, device=device)
    if graph.node_radius is not None:
        rad_g = graph.node_radius[keep_mask].clone()
    elif D_mass_g is not None:
        tr_m_lin = (
            D_mass_g[g_rigid, 0, 0] + D_mass_g[g_rigid, 1, 1] + D_mass_g[g_rigid, 2, 2]
        ).clamp_min(1e-12)
        tr_m_ang = (
            D_mass_g[g_rigid, 3, 3] + D_mass_g[g_rigid, 4, 4] + D_mass_g[g_rigid, 5, 5]
        ).clamp_min(0.0)
        rad_g[g_rigid] = torch.sqrt((tr_m_ang / tr_m_lin).clamp_min(1e-10))
    else:
        tr_p_lin = (
            D_phys_g[g_rigid, 0, 0] + D_phys_g[g_rigid, 1, 1] + D_phys_g[g_rigid, 2, 2]
        ).clamp_min(1e-12)
        tr_p_ang = (
            D_phys_g[g_rigid, 3, 3] + D_phys_g[g_rigid, 4, 4] + D_phys_g[g_rigid, 5, 5]
        ).clamp_min(0.0)
        rad_g[g_rigid] = torch.sqrt((tr_p_ang / tr_p_lin).clamp_min(1e-10))

    # Apply exact Steiner congruence scaling E = diag(I_3, r_gyr^{-1} I_3) on all paired rigid stalks
    # so all 6 entries of D_phys_g / D_mass_g share uniform Force/Length units (100% unit-invariant!).
    r_rigid = rad_g[g_rigid].clamp_min(1e-6)
    inv_r = 1.0 / r_rigid
    s_vec = torch.ones((M, 6), dtype=dtype, device=device)
    s_vec[:, 3:] = inv_r.unsqueeze(-1)
    s_outer = s_vec.unsqueeze(-1) * s_vec.unsqueeze(-2)  # (M, 6, 6)
    D_phys_g[g_rigid] = D_phys_g[g_rigid] * s_outer
    if D_mass_g is not None:
        D_mass_g[g_rigid] = D_mass_g[g_rigid] * s_outer

    ext_ang_scale = torch.ones(N_ext, dtype=dtype, device=device)
    ext_ang_scale[ang_ids] = r_rigid
    gauge_map = SheafGaugeMap(
        num_ext_nodes=N_ext,
        num_gauge_nodes=N_g,
        ext_to_gauge=ext_to_gauge,
        ext_is_upper_half=ext_is_upper,
        ext_fiber_kind=graph.fiber_kind,
        ext_free_mask=graph.free_mask,
        ext_ang_scale=ext_ang_scale,
    )

    # Remap and coalesce edges into the fused 6-DOF gauge graph!
    edges = graph.edges
    if edges.num_edges == 0:
        edges_g = SheafEdgeBatch(
            src=edges.src,
            dst=edges.dst,
            stiffness=edges.stiffness,
            rest_len=edges.rest_len,
            edge_dir=edges.edge_dir,
            strain=edges.strain,
            edge_kind=edges.edge_kind,
            iso_ratio=edges.iso_ratio,
            stiffness_rot=edges.stiffness_rot,
            edge_aniso=edges.edge_aniso,
        )
    else:
        g_src_raw = ext_to_gauge[edges.src]
        g_dst_raw = ext_to_gauge[edges.dst]
        inter = g_src_raw != g_dst_raw
        if not inter.any():
            edges_g = SheafEdgeBatch(
                src=torch.empty(0, dtype=torch.long, device=device),
                dst=torch.empty(0, dtype=torch.long, device=device),
                stiffness=torch.empty(0, dtype=dtype, device=device),
                rest_len=torch.empty(0, dtype=dtype, device=device),
                edge_dir=torch.empty((0, 3), dtype=dtype, device=device),
                strain=torch.empty(0, dtype=dtype, device=device),
                edge_kind=torch.empty(0, dtype=torch.long, device=device),
                iso_ratio=torch.empty(0, dtype=dtype, device=device),
                stiffness_rot=torch.empty(0, dtype=dtype, device=device),
                edge_aniso=torch.empty(0, dtype=dtype, device=device),
            )
        else:
            src_i = edges.src[inter]
            dst_i = edges.dst[inter]
            gs = g_src_raw[inter]
            gd = g_dst_raw[inter]
            u = torch.minimum(gs, gd)
            v = torch.maximum(gs, gd)
            flipped = (gs > gd).to(dtype).unsqueeze(-1)
            d_e = edges.edge_dir[inter] * (1.0 - 2.0 * flipped)
            k_e = edges.stiffness[inter].clamp_min(1e-12)
            l_e = edges.rest_len[inter]
            s_e = edges.strain[inter]
            ek_e = edges.edge_kind[inter]
            iso_e = (
                edges.iso_ratio[inter]
                if edges.iso_ratio is not None
                else torch.full_like(k_e, 0.5)
            )
            aniso_e = (
                edges.edge_aniso[inter]
                if edges.edge_aniso is not None
                else torch.zeros_like(k_e)
            )
            # Distinguish pure angular-angular edges (which contribute to stiffness_rot on fused 6-DOF bonds!)
            both_ang_e = ext_is_upper[src_i] & ext_is_upper[dst_i]
            k_pos_e = torch.where(both_ang_e, torch.zeros_like(k_e), k_e)
            k_rot_e = torch.where(
                both_ang_e,
                k_e,
                edges.stiffness_rot[inter] if edges.stiffness_rot is not None else torch.zeros_like(k_e),
            )
            # Uniform [Force/Length] coalescing weight: divide rotational stiffness [Force*Length] by r_u * r_v!
            r_u_e = torch.where(rad_g[u] > 1e-8, rad_g[u], torch.ones_like(rad_g[u]))
            r_v_e = torch.where(rad_g[v] > 1e-8, rad_g[v], torch.ones_like(rad_g[v]))
            k_eff_e = torch.where(both_ang_e, k_e / (r_u_e * r_v_e), k_e).clamp_min(1e-12)

            keys = u * N_g + v
            uniq_keys, inv = torch.unique(keys, return_inverse=True)
            n_ge = int(uniq_keys.numel())
            ge_src = torch.div(uniq_keys, N_g, rounding_mode="floor")
            ge_dst = uniq_keys - ge_src * N_g

            ge_k_pos = torch.zeros(n_ge, dtype=dtype, device=device)
            ge_k_pos.index_add_(0, inv, k_pos_e)
            ge_k_rot = torch.zeros(n_ge, dtype=dtype, device=device)
            ge_k_rot.index_add_(0, inv, k_rot_e)

            # Primary edge stiffness in uniform [Force/Length] units
            r_ge_u = torch.where(rad_g[ge_src] > 1e-8, rad_g[ge_src], torch.ones_like(rad_g[ge_src]))
            r_ge_v = torch.where(rad_g[ge_dst] > 1e-8, rad_g[ge_dst], torch.ones_like(rad_g[ge_dst]))
            ge_k = torch.where(ge_k_pos > 1e-12, ge_k_pos, ge_k_rot / (r_ge_u * r_ge_v)).clamp_min(1e-12)
            w_tot = torch.zeros(n_ge, dtype=dtype, device=device)
            w_tot.index_add_(0, inv, k_eff_e)
            w_safe = w_tot.clamp_min(1e-12)
            w_pos_safe = ge_k_pos.clamp_min(1e-12)
            has_pos = ge_k_pos > 1e-12

            ge_l_pos = torch.zeros(n_ge, dtype=dtype, device=device)
            ge_l_pos.index_add_(0, inv, k_pos_e * l_e)
            ge_l_all = torch.zeros(n_ge, dtype=dtype, device=device)
            ge_l_all.index_add_(0, inv, k_eff_e * l_e)
            ge_l = torch.where(has_pos, ge_l_pos / w_pos_safe, ge_l_all / w_safe)

            ge_dir = torch.zeros((n_ge, 3), dtype=dtype, device=device)
            ge_dir.index_add_(0, inv, (torch.where(has_pos[inv], k_pos_e, k_eff_e)).unsqueeze(-1) * d_e)
            ge_dir, _ = safe_unit(ge_dir, eps=1e-8)

            ge_strain = torch.zeros(n_ge, dtype=dtype, device=device)
            ge_strain.index_add_(0, inv, k_eff_e * s_e)
            ge_strain = ge_strain / w_safe

            ge_iso = torch.zeros(n_ge, dtype=dtype, device=device)
            ge_iso.index_add_(0, inv, k_eff_e * iso_e)
            ge_iso = ge_iso / w_safe

            ge_aniso = torch.zeros(n_ge, dtype=dtype, device=device)
            ge_aniso.index_add_(0, inv, k_eff_e * aniso_e)
            ge_aniso = ge_aniso / w_safe

            ge_kind = torch.zeros(n_ge, dtype=torch.long, device=device)
            ge_kind.scatter_reduce_(0, inv, ek_e, reduce="amax", include_self=True)

            # Promote coupled 6-DOF <-> 6-DOF glue bonds with rotational stiffness to EDGE_TIMOSHENKO_6DOF
            ku = fk_g[ge_src]
            kv = fk_g[ge_dst]
            is_timo = (
                (ku == FIBER_RIGID_6DOF)
                & (kv == FIBER_RIGID_6DOF)
                & (ge_k_rot > 1e-12)
                & (ge_kind == EDGE_COUPLING)
            )
            ge_kind = torch.where(is_timo, torch.full_like(ge_kind, EDGE_TIMOSHENKO_6DOF), ge_kind)

            ge_mid: Optional[Tensor] = None
            if edges.edge_mid is not None:
                ge_mid = torch.zeros((n_ge, 3), dtype=dtype, device=device)
                ge_mid.index_add_(0, inv, k_eff_e.unsqueeze(-1) * edges.edge_mid[inter])
                ge_mid = ge_mid / w_safe.unsqueeze(-1)
            elif pos_g is not None:
                ge_mid = 0.5 * (pos_g[ge_src] + pos_g[ge_dst])

            J_src_g: Optional[Tensor] = None
            J_dst_g: Optional[Tensor] = None
            if use_true_sheaf and pos_g is not None:
                J_src_g, J_dst_g = build_level0_6dof_gauge_maps(
                    ge_src, ge_dst, ge_mid, ge_dir, ge_k, ge_k_rot, pos_g, rad_g, fk_g, ge_kind
                )

            edges_g = SheafEdgeBatch(
                src=ge_src,
                dst=ge_dst,
                stiffness=ge_k,
                rest_len=ge_l,
                edge_dir=ge_dir,
                strain=ge_strain,
                edge_kind=ge_kind,
                J_src=J_src_g,
                J_dst=J_dst_g,
                iso_ratio=ge_iso,
                stiffness_rot=ge_k_rot,
                edge_aniso=ge_aniso,
                edge_mid=ge_mid,
            )

    fused = SheafGraph(
        num_nodes=N_g,
        fiber_kind=fk_g,
        free_mask=free_mask_g,
        D_phys=D_phys_g,
        stiff_ratio=stiff_g,
        edges=edges_g,
        rigid_pairs=None,
        D_rigid6=None,
        D_mass=D_mass_g,
        node_pos=pos_g,
        nullspace_zero_mean=zm_g,
        node_radius=rad_g,
        lane_free_mask=lane_free_g,
    )
    return fused, gauge_map


def build_level0_6dof_gauge_maps(
    e_src: Tensor,
    e_dst: Tensor,
    e_mid: Optional[Tensor],
    e_dir: Tensor,
    k_pos: Tensor,
    k_rot: Tensor,
    node_pos: Tensor,
    node_rad: Tensor,
    fiber_kind: Tensor,
    edge_kind: Tensor,
) -> tuple[Tensor, Tensor]:
    """Build exact Level-0 6x6 SE(3) parallel-transport restriction maps `(J_src, J_dst)`.

    Guarantees:
      1. Exact ker(delta) = se(3) rigid-body nullspace on 6-DOF rigid bonds & Dirac ports!
      2. Exact O(3) parity equivariance (including improper reflections det(R) = -1)!
      3. Exact Cross-Grade FSI normal-flux coupling (`J_solid = e_0 [n^T, -n^T [r]_x]`)!
    """
    n_e = int(e_src.numel())
    device = e_src.device
    dtype = node_pos.dtype
    J_src = torch.zeros((n_e, 6, 6), dtype=dtype, device=device)
    J_dst = torch.zeros((n_e, 6, 6), dtype=dtype, device=device)
    if n_e == 0:
        return J_src, J_dst

    ku = fiber_kind[e_src]
    kv = fiber_kind[e_dst]
    u_6 = ku == FIBER_RIGID_6DOF
    v_6 = kv == FIBER_RIGID_6DOF
    u_pol = (ku == FIBER_DEFORMABLE) | (ku == FIBER_RIGID_LIN)
    v_pol = (kv == FIBER_DEFORMABLE) | (kv == FIBER_RIGID_LIN)
    u_ax = (ku == FIBER_RIGID_ANG) | (ku == FIBER_ROD_FRAME)
    v_ax = (kv == FIBER_RIGID_ANG) | (kv == FIBER_ROD_FRAME)
    u_sc = ku == FIBER_SCALAR_FIELD
    v_sc = kv == FIBER_SCALAR_FIELD

    eye3 = torch.eye(3, dtype=dtype, device=device)
    mid = e_mid if e_mid is not None else 0.5 * (node_pos[e_src] + node_pos[e_dst])
    r_safe = torch.where(node_rad > 1e-8, node_rad, torch.ones_like(node_rad))

    # Dimensionally consistent rotational transfer weight beta_e = sqrt(k_rot / k_pos) [Length]
    beta = torch.sqrt((k_rot / k_pos.clamp_min(1e-12)).clamp_min(0.0))

    # 1. Native 6-DOF <-> Native 6-DOF (Timoshenko/Cosserat glue bond or rigid-rigid contact)
    #    In Steiner-scaled coordinates (u, r_gyr * omega), EVERY block of J_src / J_dst is 100% dimensionless!
    both_6 = u_6 & v_6
    if both_6.any():
        ib = torch.nonzero(both_6, as_tuple=False).squeeze(-1)
        su, sv = e_src[ib], e_dst[ib]
        ra_hat = (mid[ib] - node_pos[su]) / r_safe[su].unsqueeze(-1)
        rb_hat = (mid[ib] - node_pos[sv]) / r_safe[sv].unsqueeze(-1)
        J_src[ib, :3, :3] = eye3
        J_dst[ib, :3, :3] = eye3
        J_src[ib, :3, 3:] = -skew(ra_hat)
        J_dst[ib, :3, 3:] = -skew(rb_hat)
        # Active rotational continuity for Timoshenko/glue bonds (contact edges have beta=0)
        b_scale = beta[ib]
        has_rot = b_scale > 1e-8
        if has_rot.any():
            ir = ib[has_rot]
            J_src[ir, 3:, 3:] = (b_scale[has_rot] / r_safe[e_src[ir]])[:, None, None] * eye3
            J_dst[ir, 3:, 3:] = (b_scale[has_rot] / r_safe[e_dst[ir]])[:, None, None] * eye3

    # 2. Native 6-DOF <-> 3-DOF Polar (Two-Way Dirac port or rigid-deformable contact)
    r6_to_pol = u_6 & v_pol
    if r6_to_pol.any():
        ib = torch.nonzero(r6_to_pol, as_tuple=False).squeeze(-1)
        ra_hat = (node_pos[e_dst[ib]] - node_pos[e_src[ib]]) / r_safe[e_src[ib]].unsqueeze(-1)
        J_src[ib, :3, :3] = eye3
        J_src[ib, :3, 3:] = -skew(ra_hat)
        J_dst[ib, :3, :3] = eye3

    pol_to_r6 = u_pol & v_6
    if pol_to_r6.any():
        ib = torch.nonzero(pol_to_r6, as_tuple=False).squeeze(-1)
        rb_hat = (node_pos[e_src[ib]] - node_pos[e_dst[ib]]) / r_safe[e_dst[ib]].unsqueeze(-1)
        J_src[ib, :3, :3] = eye3
        J_dst[ib, :3, :3] = eye3
        J_dst[ib, :3, 3:] = -skew(rb_hat)

    # 3. 3-DOF Polar <-> 3-DOF Polar (cloth, tet, rod centerline, SPH fluid)
    both_pol = u_pol & v_pol
    if both_pol.any():
        J_src[both_pol, :3, :3] = eye3
        J_dst[both_pol, :3, :3] = eye3

    # 4. Axial <-> Axial (Cosserat Darboux)
    both_ax = u_ax & v_ax
    if both_ax.any():
        J_src[both_ax, 3:, 3:] = eye3
        J_dst[both_ax, 3:, 3:] = eye3

    # 5. Scalar <-> Scalar (Grade-0 pressure/thermal/acoustic flux)
    both_sc = u_sc & v_sc
    if both_sc.any():
        J_src[both_sc, 0, 0] = 1.0
        J_dst[both_sc, 0, 0] = 1.0

    # 6. Cross-Grade Scalar <-> Polar / 6-DOF Rigid (FSI & vibro-acoustics)
    sc_to_sol = u_sc & (v_pol | v_6)
    if sc_to_sol.any():
        ib = torch.nonzero(sc_to_sol, as_tuple=False).squeeze(-1)
        n_e = e_dir[ib]
        J_src[ib, 0, 0] = 1.0
        J_dst[ib, 0, :3] = n_e
        is_v6 = v_6[ib]
        if is_v6.any():
            i6 = ib[is_v6]
            rv_hat = (mid[i6] - node_pos[e_dst[i6]]) / r_safe[e_dst[i6]].unsqueeze(-1)
            J_dst[i6, 0, 3:] = -torch.bmm(e_dir[i6].unsqueeze(1), skew(rv_hat)).squeeze(1)

    sol_to_sc = (u_pol | u_6) & v_sc
    if sol_to_sc.any():
        ib = torch.nonzero(sol_to_sc, as_tuple=False).squeeze(-1)
        n_e = -e_dir[ib]
        J_src[ib, 0, :3] = n_e
        J_dst[ib, 0, 0] = 1.0
        is_u6 = u_6[ib]
        if is_u6.any():
            i6 = ib[is_u6]
            ru_hat = (mid[i6] - node_pos[e_src[i6]]) / r_safe[e_src[i6]].unsqueeze(-1)
            J_src[i6, 0, 3:] = -torch.bmm((-e_dir[i6]).unsqueeze(1), skew(ru_hat)).squeeze(1)

    return J_src, J_dst


def _compute_edge_affinity(edges: SheafEdgeBatch, D_trace: Tensor) -> Tensor:
    """Energy-aware anisotropic edge affinity (strictly O(3)- and energy-scale-invariant)."""
    k_par = edges.stiffness.clamp_min(0.0)
    if edges.iso_ratio is not None:
        k_perp = k_par * edges.iso_ratio.clamp(0.0, 1.0)
    else:
        k_perp = 0.5 * k_par
    if edges.stiffness_rot is not None:
        k_rot = edges.stiffness_rot.clamp_min(0.0)
        # Scale rotational stiffness by inverse squared rest length for dimensional consistency
        inv_l2 = 1.0 / edges.rest_len.clamp_min(1e-3).pow(2)
        k_eff = torch.sqrt(k_par * k_par + k_perp * k_perp + (k_rot * inv_l2) ** 2 + 1e-24)
    else:
        k_eff = torch.sqrt(k_par * k_par + k_perp * k_perp + 1e-24)
    denom = torch.sqrt(D_trace[edges.src].clamp_min(1e-12) * D_trace[edges.dst].clamp_min(1e-12)) + 1e-12
    return k_eff / denom


def _hash_undirected_edges_20bit(u: Tensor, v: Tensor) -> Tensor:
    """Deterministic, O(3)-invariant 20-bit symmetric edge hash h(min(u, v), max(u, v)) in [0, 2^20-1].

    Breaks affinity ties uniformly across regular grids (preventing monotone directed-chain
    starvation while depending ONLY on integer topology indices -> exact O(3) & scale invariance).
    """
    a = torch.minimum(u, v)
    b = torch.maximum(u, v)
    x = (a * 2654435761 + b * 2246822519) ^ ((a + 1) * 3266489917)
    x = (x ^ (x >> 15)) * 668265263
    return (x ^ (x >> 13)) & 0xFFFFF


def _parallel_heavy_edge_aggregate(
    num_nodes: int,
    edges: SheafEdgeBatch,
    D_trace: Tensor,
    fiber_kind: Tensor,
    free_mask: Tensor,
    max_cluster_size: int = 6,
) -> Tensor:
    """Track 8 — 100% Tensor-Vectorized, GPU-Friendly, O(3)-Invariant Notay Double-Pairwise AMG.

    Uses Luby/Blelloch-Fineman parallel heavy-edge handshaking with deterministic symmetric
    undirected edge hashes (zero Python edge loops, zero `.cpu().tolist()` syncs on CUDA):
      - Stage A (3 handshaking rounds): matches strongly-coupled fine pairs (size 2).
      - Stage B (Notay double-pairwise round): merges neighboring pairs into compact isotropic
        aggregates (size <= max_cluster_size, ~4x coarsening per level on 2D/3D grids!).
      - Stage C (star attachment): attaches remaining unmatched singletons to their strongest
        matched neighbor cluster with available capacity (`size < max_cluster_size`).
    """
    device = D_trace.device
    if edges.num_edges == 0 or num_nodes <= 1:
        return torch.arange(num_nodes, dtype=torch.long, device=device)

    u = edges.src
    v = edges.dst
    valid = (
        (u != v)
        & free_mask[u]
        & free_mask[v]
        & (fiber_kind[u] == fiber_kind[v])
    )
    if not valid.any():
        return torch.arange(num_nodes, dtype=torch.long, device=device)

    aff = _compute_edge_affinity(edges, D_trace)
    valid = valid & (aff > 0.0)
    if not valid.any():
        return torch.arange(num_nodes, dtype=torch.long, device=device)

    u_v = u[valid]
    v_v = v[valid]
    aff_v = aff[valid]
    max_aff = aff_v.max().clamp_min(1e-30)
    buckets = torch.round(aff_v * (1.0e4 / max_aff)).to(torch.int64)
    h_edge = _hash_undirected_edges_20bit(u_v, v_v)
    # 34-bit symmetric edge priority (bucket DESC, symmetric hash DESC)
    edge_prio = (buckets << 20) | h_edge
    stride = num_nodes + 1

    node_ids = torch.arange(num_nodes, dtype=torch.long, device=device)
    root = torch.full((num_nodes,), -1, dtype=torch.long, device=device)

    def _handshake_round(
        eu: Tensor,
        ev: Tensor,
        eprio: Tensor,
        n_items: int,
        item_stride: int,
        matched_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        active = (~matched_mask[eu]) & (~matched_mask[ev]) & (eu != ev)
        if not active.any():
            z_bool = torch.zeros(n_items, dtype=torch.bool, device=device)
            return z_bool, torch.arange(n_items, dtype=torch.long, device=device)
        au = eu[active]
        av = ev[active]
        ap = eprio[active]
        src_all = torch.cat([au, av], dim=0)
        dst_all = torch.cat([av, au], dim=0)
        prio_all = torch.cat([ap, ap], dim=0)
        score = prio_all * item_stride + dst_all
        best_score = torch.full((n_items,), -1, dtype=torch.int64, device=device)
        best_score.scatter_reduce_(0, src_all, score, reduce="amax", include_self=True)
        has_nbr = best_score >= 0
        ids = torch.arange(n_items, dtype=torch.long, device=device)
        best_nbr = torch.where(has_nbr, best_score % item_stride, ids)
        is_mutual = has_nbr & (best_nbr[best_nbr] == ids) & (best_nbr != ids)
        return is_mutual, best_nbr

    # Stage A: 3 parallel handshaking rounds forming strongly-coupled pairs (size 2)
    for _ in range(3):
        is_mut, partner = _handshake_round(u_v, v_v, edge_prio, num_nodes, stride, root >= 0)
        if not is_mut.any():
            break
        pair_root = torch.minimum(node_ids, partner)
        root = torch.where(is_mut, pair_root, root)

    # Stage B (Notay Double-Pairwise): merge neighboring matched clusters when combined size <= max_cluster_size
    if max_cluster_size >= 4 and (root >= 0).any():
        cluster_sizes = torch.zeros(num_nodes, dtype=torch.long, device=device)
        matched_roots = root[root >= 0]
        cluster_sizes.index_add_(0, matched_roots, torch.ones_like(matched_roots))

        ru = root[u_v]
        rv = root[v_v]
        inter_pair = (
            (ru >= 0)
            & (rv >= 0)
            & (ru != rv)
            & ((cluster_sizes[ru.clamp_min(0)] + cluster_sizes[rv.clamp_min(0)]) <= max_cluster_size)
        )
        if inter_pair.any():
            pu = ru[inter_pair]
            pv = rv[inter_pair]
            pbkt = buckets[inter_pair]
            pprio = (pbkt << 20) | _hash_undirected_edges_20bit(pu, pv)
            no_matched = torch.zeros(num_nodes, dtype=torch.bool, device=device)
            is_mut2, partner2 = _handshake_round(pu, pv, pprio, num_nodes, stride, no_matched)
            if is_mut2.any():
                super_root = torch.where(is_mut2, torch.minimum(node_ids, partner2), node_ids)
                matched = root >= 0
                root = torch.where(matched, super_root[root.clamp_min(0)], root)

    # Stage C: Attach remaining unmatched singletons to their strongest MATCHED neighbor cluster with room
    unmatched_mask = root < 0
    if unmatched_mask.any() and (root >= 0).any():
        e1 = unmatched_mask[u_v] & (~unmatched_mask[v_v])
        e2 = unmatched_mask[v_v] & (~unmatched_mask[u_v])
        att_src = torch.cat([u_v[e1], v_v[e2]], dim=0)
        att_dst_root = torch.cat([root[v_v[e1]], root[u_v[e2]]], dim=0)
        att_prio = torch.cat([edge_prio[e1], edge_prio[e2]], dim=0)
        if att_src.numel() > 0:
            best_att = torch.full((num_nodes,), -1, dtype=torch.int64, device=device)
            best_att.scatter_reduce_(
                0, att_src, att_prio * stride + att_dst_root, reduce="amax", include_self=True
            )
            attach_nodes = torch.nonzero(best_att >= 0, as_tuple=False).squeeze(-1)
            if attach_nodes.numel() > 0:
                att_roots = best_att[attach_nodes] % stride
                root_sizes = torch.zeros(num_nodes, dtype=torch.long, device=device)
                matched_roots = root[root >= 0]
                root_sizes.index_add_(0, matched_roots, torch.ones_like(matched_roots))

                order = torch.argsort(att_roots * stride + attach_nodes)
                att_nodes_s = attach_nodes[order]
                att_roots_s = att_roots[order]

                n_att = att_roots_s.numel()
                is_new = torch.ones(n_att, dtype=torch.bool, device=device)
                if n_att > 1:
                    is_new[1:] = att_roots_s[1:] != att_roots_s[:-1]
                group_starts = torch.nonzero(is_new, as_tuple=False).squeeze(-1)
                group_id = torch.cumsum(is_new.to(torch.long), dim=0) - 1
                rank_in_group = (
                    torch.arange(n_att, dtype=torch.long, device=device) - group_starts[group_id]
                )
                room = (max_cluster_size - root_sizes[att_roots_s]).clamp_min(0)
                accept = rank_in_group < room
                if accept.any():
                    root[att_nodes_s[accept]] = att_roots_s[accept]

    root = torch.where(root >= 0, root, node_ids)
    _, cluster_id = torch.unique(root, sorted=True, return_inverse=True)
    return cluster_id


def _strength_of_connection_aggregate(
    num_nodes: int,
    edges: SheafEdgeBatch,
    D_trace: Tensor,
    fiber_kind: Tensor,
    free_mask: Tensor,
    max_cluster_size: int = 6,
    parallel: bool = False,
) -> Tensor:
    """Fast deterministic, O(3)-tie-stable Strength-of-Connection AMG aggregation.

    Groups strongly coupled free nodes of identical stalk kind into coarse supernodes
    using energy-aware quantized affinity buckets. Supports both exact greedy CPU matching
    and 100% GPU-vectorized parallel heavy-edge matching (`parallel=True`).
    """
    if parallel or (D_trace.is_cuda and num_nodes > 256):
        return _parallel_heavy_edge_aggregate(
            num_nodes, edges, D_trace, fiber_kind, free_mask, max_cluster_size=max_cluster_size
        )

    device = D_trace.device
    if edges.num_edges == 0 or num_nodes <= 1:
        return torch.arange(num_nodes, dtype=torch.long, device=device)

    aff_t = _compute_edge_affinity(edges, D_trace)
    src_cpu = edges.src.detach().cpu().tolist()
    dst_cpu = edges.dst.detach().cpu().tolist()
    aff_cpu = aff_t.detach().cpu().tolist()
    kind_cpu = fiber_kind.detach().cpu().tolist()
    free_cpu = free_mask.detach().cpu().tolist()

    raw_scored: list[tuple[float, int, int]] = []
    max_aff = 0.0
    for u, v, aff in zip(src_cpu, dst_cpu, aff_cpu):
        if u == v or not (free_cpu[u] and free_cpu[v]):
            continue
        if kind_cpu[u] != kind_cpu[v]:
            continue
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
    """Compute exact O(d)-equivariant directional inertia M_tilde and stiffness projector Phi."""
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
    Phi = P_active - M_tilde
    Phi = 0.5 * (Phi + Phi.transpose(-1, -2))
    return M_tilde, Phi


def _build_6dof_transfer_basis(
    prev: AmgLevel,
    f2c: Tensor,
    n_coarse: int,
    kind_c: Tensor,
    is_from_level0: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Construct exact Steiner-consistent 6-DOF rigid-body near-nullspace transfer B_i, p_c, L_c.

    - Level 0 (3-DOF) -> Level 1 (6-DOF): B_i in R^{3 x 6}
      * Polar stalks (0, 1):       B_i = [I_3, -(1/L_c) [p_i - p_c]_x]
      * Axial stalks (2, 3):       B_i = [0_3, I_3]
      * Scalar stalk (4):          B_i = [e_0 e_0^T, 0_3]
    - Level 0 (Native 6-DOF) -> Level 1 (6-DOF): B_i in R^{6 x 6}
      * Native 6-DOF rigid (5):    B_i = [[I_3, -(1/L_c)[p_i - p_c]_x], [0, (1/L_c) I_3]]
                                   (maps scaled coarse angle L_c * omega_c -> physical radian omega_i!)
      * Polar stalks (0, 1):       B_i = [[I_3, -(1/L_c)[p_i - p_c]_x], [0, 0]]
      * Axial stalks (2, 3):       B_i = diag(0_3, I_3)
      * Scalar stalk (4):          B_i = diag(e_0 e_0^T, 0_3)
    - Level l >= 1 (6-DOF) -> Level l+1 (6-DOF): B_i in R^{6 x 6}
      * Polar / 6-DOF (0, 1, 5):   B_i = [[I_3, -(1/L_C)[p_c - p_C]_x], [0, (L_c/L_C) I_3]]
      * Axial stalks (2, 3):       B_i = diag(0_3, I_3)
      * Scalar stalk (4):          B_i = diag(e_0 e_0^T, 0_3)
    """
    assert prev.D_phys is not None and prev.node_pos is not None
    device = prev.D_phys.device
    dtype = prev.D_phys.dtype
    n_fine = prev.num_nodes
    d_fine = prev.dof_dim

    # Weight centroids by translational (or active) trace of D_phys (strictly O(3)- & E-scale invariant!)
    if d_fine == 6:
        # Use translational trace on polar/6-DOF/scalar, angular trace on axial so centroids match mass COM!
        tr_top = (prev.D_phys[:, 0, 0] + prev.D_phys[:, 1, 1] + prev.D_phys[:, 2, 2]).clamp_min(0.0)
        tr_bot = (prev.D_phys[:, 3, 3] + prev.D_phys[:, 4, 4] + prev.D_phys[:, 5, 5]).clamp_min(0.0)
        w_node = torch.where(tr_top > 1e-12, tr_top, tr_bot).clamp_min(1e-12)
    else:
        w_node = torch.diagonal(prev.D_phys, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-12)

    w_sum = torch.zeros(n_coarse, dtype=dtype, device=device)
    w_sum.index_add_(0, f2c, w_node)
    w_sum_safe = w_sum.clamp_min(1e-12)

    p_c = torch.zeros((n_coarse, 3), dtype=dtype, device=device)
    p_c.index_add_(0, f2c, w_node.unsqueeze(-1) * prev.node_pos)
    p_c = p_c / w_sum_safe.unsqueeze(-1)

    r_rel = prev.node_pos - p_c[f2c]
    r_sq = (r_rel * r_rel).sum(dim=-1)
    if prev.coarse_radius is not None:
        r_sq_total = r_sq + prev.coarse_radius * prev.coarse_radius
    else:
        r_sq_total = r_sq

    rad_sq_c = torch.zeros(n_coarse, dtype=dtype, device=device)
    rad_sq_c.index_add_(0, f2c, w_node * r_sq_total)
    rad_sq_c = rad_sq_c / w_sum_safe

    p_mean = prev.node_pos.mean(dim=0, keepdim=True)
    scene_rad_sq = ((prev.node_pos - p_mean) ** 2).sum(dim=-1).mean()
    if prev.coarse_radius is not None:
        scene_rad_sq = scene_rad_sq + (prev.coarse_radius ** 2).mean()
    has_spread = rad_sq_c > (1e-12 * scene_rad_sq.clamp_min(1e-30))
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
    neg_skew_r = -skew(r_scaled)

    kind_f = kind_c[f2c]
    is_polar = (kind_f == FIBER_DEFORMABLE) | (kind_f == FIBER_RIGID_LIN)
    is_6dof = kind_f == FIBER_RIGID_6DOF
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
        # Unified dimensionless Steiner transfer for BOTH Level-0 Steiner-scaled 6-DOF (prev_L = r_gyr)
        # and coarse Level l >= 1 (prev_L = L_l), with prev_L = 0 on Level-0 pure polar stalks!
        is_kin6 = is_polar | is_6dof
        if is_kin6.any():
            prev_L = (
                prev.coarse_radius
                if prev.coarse_radius is not None
                else torch.zeros(n_fine, dtype=dtype, device=device)
            )
            parent_spread = has_spread[f2c[is_kin6]]
            l_ratio = torch.where(
                parent_spread,
                (prev_L[is_kin6] / L_div[f2c[is_kin6]]).clamp(0.0, 1.0),
                torch.zeros_like(prev_L[is_kin6]),
            )
            B[is_kin6, :3, :3] = eye3
            B[is_kin6, :3, 3:] = neg_skew_r[is_kin6]
            B[is_kin6, 3:, 3:] = l_ratio[:, None, None] * eye3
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
    """Build exact kinematic 6x6 Cellular Sheaf restriction maps `(J_src, J_dst)` on coarse edges.

    Handles polar deformable aggregates, native 6-DOF rigid aggregates (`FIBER_RIGID_6DOF`),
    axial stalks, Grade-0 scalar fields, and Cross-Grade FSI interfaces with exact ker(delta) = se(3).
    """
    n_ce = int(ce_src.numel())
    device = ce_src.device
    dtype = p_c.dtype
    J_src = torch.zeros((n_ce, 6, 6), dtype=dtype, device=device)
    J_dst = torch.zeros((n_ce, 6, 6), dtype=dtype, device=device)
    if n_ce == 0:
        return J_src, J_dst

    ku = kind_c[ce_src]
    kv = kind_c[ce_dst]
    u_pol = (ku == FIBER_DEFORMABLE) | (ku == FIBER_RIGID_LIN) | (ku == FIBER_RIGID_6DOF)
    v_pol = (kv == FIBER_DEFORMABLE) | (kv == FIBER_RIGID_LIN) | (kv == FIBER_RIGID_6DOF)
    u_ax = (ku == FIBER_RIGID_ANG) | (ku == FIBER_ROD_FRAME)
    v_ax = (kv == FIBER_RIGID_ANG) | (kv == FIBER_ROD_FRAME)
    u_sc = ku == FIBER_SCALAR_FIELD
    v_sc = kv == FIBER_SCALAR_FIELD

    eye3 = torch.eye(3, dtype=dtype, device=device)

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

        u_sing_v_rot = (~hu) & hv
        if u_sing_v_rot.any():
            ib = idx_bp[u_sing_v_rot]
            lv_b = Lv[u_sing_v_rot]
            rv = (p_c[su[u_sing_v_rot]] - p_c[sv[u_sing_v_rot]]) / lv_b.unsqueeze(-1)
            J_dst[ib, :3, 3:] = -skew(rv)

        u_rot_v_sing = hu & (~hv)
        if u_rot_v_sing.any():
            ib = idx_bp[u_rot_v_sing]
            lu_b = Lu[u_rot_v_sing]
            ru = (p_c[sv[u_rot_v_sing]] - p_c[su[u_rot_v_sing]]) / lu_b.unsqueeze(-1)
            J_src[ib, :3, 3:] = -skew(ru)

    both_ax = u_ax & v_ax
    if both_ax.any():
        J_src[both_ax, 3:, 3:] = eye3
        J_dst[both_ax, 3:, 3:] = eye3

    both_sc = u_sc & v_sc
    if both_sc.any():
        J_src[both_sc, 0, 0] = 1.0
        J_dst[both_sc, 0, 0] = 1.0

    sc_to_pol = u_sc & v_pol
    if sc_to_pol.any():
        sv = ce_dst[sc_to_pol]
        n_e = ce_dir[sc_to_pol]
        lv = L_c[sv]
        has_rv = lv > 0.0
        lv_safe = torch.where(has_rv, lv, torch.ones_like(lv))
        rv = torch.where(
            has_rv.unsqueeze(-1),
            (ce_mid[sc_to_pol] - p_c[sv]) / lv_safe.unsqueeze(-1),
            torch.zeros_like(n_e),
        )
        n_cross = -torch.bmm(n_e.unsqueeze(1), skew(rv)).squeeze(1)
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
    min_coarse_nodes: int = 12,
    max_cluster_size: int = 6,
    eps: float = 1e-8,
    use_6dof_coarse: bool = True,
    use_true_sheaf: bool = True,
    use_native_6dof_gauge: bool = True,
    adaptive_levels: bool = True,
    max_levels: int = 8,
    parallel_agg: bool = False,
) -> AmgHierarchy:
    """Build an Adaptive-RG multi-level Graded SE(3)-Gauge SA-AMG hierarchy over a SheafGraph.

    - Track 7A (`use_native_6dof_gauge=True`): automatically fuses coupled `(lin, ang)` rigid pairs
      into native Level-0 `FIBER_RIGID_6DOF` SE(3) gauge stalks carrying exact `D_rigid6` whitening
      and exact lever-arm `(J_src, J_dst)` restriction maps!
    - Track 8 (`adaptive_levels=True`): coarsens recursively up to `max_levels` until
      `num_nodes <= min_coarse_nodes`, giving true O(N) mesh-independence at N = 10^2..10^6.
    """
    if use_native_6dof_gauge:
        work_graph, gauge_map = fuse_rigid_pairs_to_6dof_gauge(graph, use_true_sheaf=use_true_sheaf)
    else:
        work_graph, gauge_map = graph, None

    d0 = work_graph.dof_dim
    D_sqrt0, D_inv_sqrt0, _, _ = work_graph.whiten_blocks(eps=eps)
    P_act0 = stalk_active_proj(
        work_graph.fiber_kind,
        work_graph.free_mask,
        work_graph.D_phys.dtype,
        dof_dim=d0,
        lane_free_mask=work_graph.lane_free_mask,
    )
    M_tilde0, Phi0 = _compute_mass_and_phi_blocks(D_inv_sqrt0, work_graph.D_mass, P_act0)
    levels: list[AmgLevel] = [
        AmgLevel(
            num_nodes=work_graph.num_nodes,
            edges=work_graph.edges,
            dof_dim=d0,
            fine_to_coarse=None,
            D_phys=work_graph.D_phys,
            D_mass=work_graph.D_mass,
            D_sqrt=D_sqrt0,
            D_inv_sqrt=D_inv_sqrt0,
            P_active=P_act0,
            M_tilde=M_tilde0,
            Phi_blocks=Phi0,
            R_blocks=None,
            B_transfer=None,
            node_pos=work_graph.node_pos,
            coarse_radius=work_graph.node_radius,
            fiber_kind=work_graph.fiber_kind,
            stiff_ratio=work_graph.stiff_ratio,
            free_mask=work_graph.free_mask,
            lane_free_mask=work_graph.lane_free_mask,
        )
    ]

    do_6dof = (use_6dof_coarse and (work_graph.node_pos is not None)) or (d0 == 6)
    target_levels = max(1, max_levels if adaptive_levels else num_levels)

    for lvl_step in range(1, target_levels):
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
            parallel=parallel_agg,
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
            B_tr, p_c, L_c = _build_6dof_transfer_basis(
                prev, f2c, n_coarse, kind_c, is_from_level0=(lvl_step == 1)
            )
            Bt = B_tr.transpose(-1, -2)
            # Mask fine D_phys by fine P_active so pinned lanes never leak into Galerkin coarse blocks
            D_f_act = (
                torch.bmm(prev.P_active, torch.bmm(prev.D_phys, prev.P_active))
                if prev.P_active is not None
                else prev.D_phys
            )
            D_contrib = torch.bmm(Bt, torch.bmm(D_f_act, B_tr))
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
                Dm_f_act = (
                    torch.bmm(prev.P_active, torch.bmm(prev.D_mass, prev.P_active))
                    if prev.P_active is not None
                    else prev.D_mass
                )
                Dm_contrib = torch.bmm(Bt, torch.bmm(Dm_f_act, B_tr))
                D_mass_c = torch.zeros((n_coarse, 6, 6), dtype=dtype, device=device)
                D_mass_c.index_add_(0, f2c, Dm_contrib)
            Mc_tilde, Phic = _compute_mass_and_phi_blocks(Dc_inv_sqrt, D_mass_c, Pc_act)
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
            Pc_act = stalk_active_proj(kind_c, free_mask_c, dtype, dof_dim=3)
            Dc_sqrt = torch.bmm(Pc_act, torch.bmm(Dc_sqrt, Pc_act))
            Dc_inv_sqrt = torch.bmm(Pc_act, torch.bmm(Dc_inv_sqrt, Pc_act))

            D_mass_c = None
            if prev.D_mass is not None:
                D_mass_c = torch.zeros((n_coarse, 3, 3), dtype=dtype, device=device)
                D_mass_c.index_add_(0, f2c, prev.D_mass)
            Mc_tilde, Phic = _compute_mass_and_phi_blocks(Dc_inv_sqrt, D_mass_c, Pc_act)
            R_blocks = torch.bmm(Dc_inv_sqrt[f2c], prev.D_sqrt)

        # Coarsen inter-cluster edges (coalescing parallel edges & preserving anisotropic invariants)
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
                stiffness_rot=torch.empty(0, dtype=dtype, device=device),
                edge_aniso=torch.empty(0, dtype=dtype, device=device),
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
            k_rot_e = (
                prev.edges.stiffness_rot[inter]
                if prev.edges.stiffness_rot is not None
                else torch.zeros_like(k_e)
            )
            aniso_e = (
                prev.edges.edge_aniso[inter]
                if prev.edges.edge_aniso is not None
                else torch.zeros_like(k_e)
            )

            keys = u * n_coarse + v
            uniq_keys, inv = torch.unique(keys, return_inverse=True)
            n_ce = int(uniq_keys.numel())
            ce_src = torch.div(uniq_keys, n_coarse, rounding_mode="floor")
            ce_dst = uniq_keys - ce_src * n_coarse

            ce_k = torch.zeros(n_ce, dtype=dtype, device=device)
            ce_k.index_add_(0, inv, k_e)
            w_norm = ce_k.clamp_min(1e-12)

            ce_k_rot = torch.zeros(n_ce, dtype=dtype, device=device)
            ce_k_rot.index_add_(0, inv, k_rot_e)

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

            ce_aniso = torch.zeros(n_ce, dtype=dtype, device=device)
            ce_aniso.index_add_(0, inv, k_e * aniso_e)
            ce_aniso = ce_aniso / w_norm

            ce_kind = torch.zeros(n_ce, dtype=torch.long, device=device)
            ce_kind.scatter_reduce_(0, inv, ek_e, reduce="amax", include_self=True)

            J_src_c: Optional[Tensor] = None
            J_dst_c: Optional[Tensor] = None
            ce_mid: Optional[Tensor] = None
            if (
                c_dof == 6
                and use_true_sheaf
                and prev.node_pos is not None
                and p_c is not None
                and L_c is not None
            ):
                mid_f = (
                    prev.edges.edge_mid[inter]
                    if prev.edges.edge_mid is not None
                    else 0.5 * (prev.node_pos[prev.edges.src[inter]] + prev.node_pos[prev.edges.dst[inter]])
                )
                ce_mid = torch.zeros((n_ce, 3), dtype=dtype, device=device)
                ce_mid.index_add_(0, inv, k_e.unsqueeze(-1) * mid_f)
                ce_mid = ce_mid / w_norm.unsqueeze(-1)
                J_src_c, J_dst_c = _build_coarse_6dof_edge_maps(
                    ce_src, ce_dst, ce_mid, ce_dir, p_c, L_c, kind_c
                )
            elif c_dof == 3 and use_true_sheaf:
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
                stiffness_rot=ce_k_rot,
                edge_aniso=ce_aniso,
                edge_mid=ce_mid,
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

    return AmgHierarchy(levels=levels, gauge_map=gauge_map)


def restrict_vec(vec_fine: Tensor, level_coarse: AmgLevel) -> Tensor:
    """Exact whitened restriction v_c = sum_{i in c} R_i v_i (works for 3->3, 3->6, and 6->6)."""
    assert level_coarse.fine_to_coarse is not None and level_coarse.R_blocks is not None
    rv = torch.bmm(level_coarse.R_blocks, vec_fine.unsqueeze(-1)).squeeze(-1)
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
    vc = vec_coarse[level_coarse.fine_to_coarse]
    return torch.bmm(level_coarse.R_blocks.transpose(-1, -2), vc.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def refresh_amg_metrics(
    hierarchy: AmgHierarchy, graph: SheafGraph, eps: float = 1e-8
) -> AmgHierarchy:
    """100% GPU-resident refresh of D_phys / D_mass / Phi / R_blocks reusing fixed AMG topology."""
    use_gauge = hierarchy.gauge_map is not None
    if use_gauge:
        work_graph, gauge_map = fuse_rigid_pairs_to_6dof_gauge(graph, use_true_sheaf=True)
    else:
        work_graph, gauge_map = graph, None

    if hierarchy.num_levels == 0 or hierarchy.levels[0].num_nodes != work_graph.num_nodes:
        use_6dof = (hierarchy.num_levels >= 2 and hierarchy.levels[1].dof_dim == 6) or work_graph.dof_dim == 6
        return build_amg_hierarchy(
            graph,
            num_levels=max(hierarchy.num_levels, 1),
            eps=eps,
            use_6dof_coarse=use_6dof,
            use_native_6dof_gauge=use_gauge,
            adaptive_levels=True,
        )

    d0 = work_graph.dof_dim
    D_sqrt0, D_inv_sqrt0, _, _ = work_graph.whiten_blocks(eps=eps)
    P_act0 = stalk_active_proj(
        work_graph.fiber_kind,
        work_graph.free_mask,
        work_graph.D_phys.dtype,
        dof_dim=d0,
        lane_free_mask=work_graph.lane_free_mask,
    )
    M_tilde0, Phi0 = _compute_mass_and_phi_blocks(D_inv_sqrt0, work_graph.D_mass, P_act0)
    new_levels: list[AmgLevel] = [
        AmgLevel(
            num_nodes=work_graph.num_nodes,
            edges=work_graph.edges,
            dof_dim=d0,
            fine_to_coarse=None,
            D_phys=work_graph.D_phys,
            D_mass=work_graph.D_mass,
            D_sqrt=D_sqrt0,
            D_inv_sqrt=D_inv_sqrt0,
            P_active=P_act0,
            M_tilde=M_tilde0,
            Phi_blocks=Phi0,
            R_blocks=None,
            B_transfer=None,
            node_pos=work_graph.node_pos,
            coarse_radius=work_graph.node_radius,
            fiber_kind=work_graph.fiber_kind,
            stiff_ratio=work_graph.stiff_ratio,
            free_mask=work_graph.free_mask,
            lane_free_mask=work_graph.lane_free_mask,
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
            B_tr, p_c, L_c = _build_6dof_transfer_basis(
                prev, f2c, n_c, old_lvl.fiber_kind, is_from_level0=(l_idx == 1)
            )
            Bt = B_tr.transpose(-1, -2)
            D_f_act = (
                torch.bmm(prev.P_active, torch.bmm(prev.D_phys, prev.P_active))
                if prev.P_active is not None
                else prev.D_phys
            )
            D_contrib = torch.bmm(Bt, torch.bmm(D_f_act, B_tr))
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
                Dm_f_act = (
                    torch.bmm(prev.P_active, torch.bmm(prev.D_mass, prev.P_active))
                    if prev.P_active is not None
                    else prev.D_mass
                )
                Dm_contrib = torch.bmm(Bt, torch.bmm(Dm_f_act, B_tr))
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
                stalk_active_proj(old_lvl.fiber_kind, old_lvl.free_mask, dtype, dof_dim=3)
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
    return AmgHierarchy(levels=new_levels, gauge_map=gauge_map)
