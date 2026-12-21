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

from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import Tensor

from geode.math_utils import (
    _safe_sym_eigh,
    anderson_duffin_parallel_sum,
    safe_unit,
    skew,
    sym_pinv_sqrt,
    sym_psd_spectral_radius_bound,
    sym_psd_sqrt,
    sym_sqrt_and_inv_sqrt,
)

from geode.spec import (
    EDGE_ACOUSTIC_FLUX,
    EDGE_BENDING,
    EDGE_CONTACT,
    EDGE_COUPLING,
    EDGE_ELASTIC,
    EDGE_FSI_COUPLE,
    EDGE_RADIATIVE_ANISO,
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

    100% branchless (zero CPU-GPU `.any()` syncs on CUDA):
    - `dof_dim == 3`: `[1,1,1]` for polar/axial, `[1,0,0]` for scalar.
    - `dof_dim == 6`: `[1,1,1,0,0,0]` for 3-DOF polar, `[0,0,0,1,1,1]` for 3-DOF axial,
                      `[1,0,0,0,0,0]` for Grade-0 scalar, `[1,1,1,1,1,1]` for native 6-DOF rigid.
    """
    if dof_dim == 3:
        non_scalar = (fiber_kind != FIBER_SCALAR_FIELD).to(dtype)
        ones = torch.ones_like(non_scalar)
        mask = torch.stack([ones, non_scalar, non_scalar], dim=-1)
    elif dof_dim == 6:
        is_polar = (fiber_kind == FIBER_DEFORMABLE) | (fiber_kind == FIBER_RIGID_LIN)
        is_axial = (fiber_kind == FIBER_RIGID_ANG) | (fiber_kind == FIBER_ROD_FRAME)
        is_6dof = fiber_kind == FIBER_RIGID_6DOF
        l0 = ((fiber_kind == FIBER_SCALAR_FIELD) | is_polar | is_6dof).to(dtype)
        l12 = (is_polar | is_6dof).to(dtype)
        l345 = (is_axial | is_6dof).to(dtype)
        mask = torch.stack([l0, l12, l12, l345, l345, l345], dim=-1)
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
    ext_ang_scale: Optional[Tensor] = None  # (N_ext,) float > 0 (r_gyr on rigid angular lanes, else 1)
    is_native_6dof: bool = False  # True when external layout is already (N, 6) physical [x, theta]
    ext_lane_free_mask: Optional[Tensor] = None  # (N_ext, 6) optional per-lane mask for native 6-DOF
    _lo_idx: Optional[Tensor] = field(default=None, init=False, repr=False)
    _hi_idx: Optional[Tensor] = field(default=None, init=False, repr=False)
    _lo_gauge: Optional[Tensor] = field(default=None, init=False, repr=False)
    _hi_gauge: Optional[Tensor] = field(default=None, init=False, repr=False)
    _hi_scale: Optional[Tensor] = field(default=None, init=False, repr=False)
    _hi_inv_scale: Optional[Tensor] = field(default=None, init=False, repr=False)
    _ext_lane_cache: dict[torch.dtype, Tensor] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.is_native_6dof:
            self._lo_idx = torch.nonzero(~self.ext_is_upper_half, as_tuple=False).squeeze(-1)
            self._hi_idx = torch.nonzero(self.ext_is_upper_half, as_tuple=False).squeeze(-1)
            self._lo_gauge = self.ext_to_gauge[self._lo_idx] if self._lo_idx.numel() > 0 else None
            self._hi_gauge = self.ext_to_gauge[self._hi_idx] if self._hi_idx.numel() > 0 else None
            if self.ext_ang_scale is not None and self._hi_idx.numel() > 0:
                s = self.ext_ang_scale[self._hi_idx].unsqueeze(-1)
                self._hi_scale = s
                self._hi_inv_scale = 1.0 / s.clamp_min(1e-8)

    def _get_ext_lane_mask(self, dtype: torch.dtype) -> Tensor:
        cached = self._ext_lane_cache.get(dtype)
        if cached is not None:
            return cached
        mask = stalk_lane_mask(
            self.ext_fiber_kind,
            self.ext_free_mask,
            dtype,
            dof_dim=6 if self.is_native_6dof else 3,
            lane_free_mask=self.ext_lane_free_mask if self.is_native_6dof else None,
        )
        self._ext_lane_cache[dtype] = mask
        return mask

    @property
    def ext_dof_dim(self) -> int:
        return 6 if self.is_native_6dof else 3

    def matches_external(self, t: Tensor) -> bool:
        return t.shape[0] == self.num_ext_nodes and t.shape[1] == self.ext_dof_dim

    def pack_force(self, f_ext: Tensor) -> Tensor:
        """Covector embedding `E f_ext`: `(N_ext, 3|6[, K])` -> `(N_gauge, 6[, K])` with uniform force units."""
        is_3d = f_ext.ndim == 3
        if self.is_native_6dof:
            if self.ext_ang_scale is None:
                return f_ext.clone()
            inv_s = 1.0 / self.ext_ang_scale.to(f_ext.dtype).unsqueeze(-1).clamp_min(1e-8)
            if is_3d:
                inv_s = inv_s.unsqueeze(-1)
            return torch.cat([f_ext[:, :3], f_ext[:, 3:] * inv_s], dim=1)
        out_shape = (self.num_gauge_nodes, 6, f_ext.shape[2]) if is_3d else (self.num_gauge_nodes, 6)
        out = torch.zeros(out_shape, dtype=f_ext.dtype, device=f_ext.device)
        if self._lo_idx is not None and self._lo_gauge is not None and self._lo_idx.numel() > 0:
            out[self._lo_gauge, :3] = f_ext[self._lo_idx]
        if self._hi_idx is not None and self._hi_gauge is not None and self._hi_idx.numel() > 0:
            f_hi = f_ext[self._hi_idx]
            if self._hi_inv_scale is not None:
                s = self._hi_inv_scale.to(f_ext.dtype)
                f_hi = f_hi * (s.unsqueeze(-1) if is_3d else s)
            out[self._hi_gauge, 3:] = f_hi
        return out

    def pack_disp(self, dq_ext: Tensor) -> Tensor:
        """Primal displacement embedding `E^{-1} dq_ext`: `(N_ext, 3|6[, K])` -> `(N_gauge, 6[, K])` (`(u, r_gyr * theta)`)."""
        is_3d = dq_ext.ndim == 3
        if self.is_native_6dof:
            if self.ext_ang_scale is None:
                return dq_ext.clone()
            s = self.ext_ang_scale.to(dq_ext.dtype).unsqueeze(-1)
            if is_3d:
                s = s.unsqueeze(-1)
            return torch.cat([dq_ext[:, :3], dq_ext[:, 3:] * s], dim=1)
        out_shape = (self.num_gauge_nodes, 6, dq_ext.shape[2]) if is_3d else (self.num_gauge_nodes, 6)
        out = torch.zeros(out_shape, dtype=dq_ext.dtype, device=dq_ext.device)
        if self._lo_idx is not None and self._lo_gauge is not None and self._lo_idx.numel() > 0:
            out[self._lo_gauge, :3] = dq_ext[self._lo_idx]
        if self._hi_idx is not None and self._hi_gauge is not None and self._hi_idx.numel() > 0:
            d_hi = dq_ext[self._hi_idx]
            if self._hi_scale is not None:
                s = self._hi_scale.to(dq_ext.dtype)
                d_hi = d_hi * (s.unsqueeze(-1) if is_3d else s)
            out[self._hi_gauge, 3:] = d_hi
        return out

    def unpack_disp(self, dq_gauge: Tensor) -> Tensor:
        """Exact transpose adjoint `E^T dq_gauge`: `(N_gauge, 6[, K])` -> `(N_ext, 3|6[, K])`."""
        is_3d = dq_gauge.ndim == 3
        ext_mask = self._get_ext_lane_mask(dq_gauge.dtype)
        if is_3d:
            ext_mask = ext_mask.unsqueeze(-1)
        if self.is_native_6dof:
            if self.ext_ang_scale is not None:
                inv_s = 1.0 / self.ext_ang_scale.to(dq_gauge.dtype).unsqueeze(-1).clamp_min(1e-8)
                if is_3d:
                    inv_s = inv_s.unsqueeze(-1)
                out = torch.cat([dq_gauge[:, :3], dq_gauge[:, 3:] * inv_s], dim=1)
            else:
                out = dq_gauge
            return out * ext_mask
        out_shape = (self.num_ext_nodes, 3, dq_gauge.shape[2]) if is_3d else (self.num_ext_nodes, 3)
        out = torch.zeros(out_shape, dtype=dq_gauge.dtype, device=dq_gauge.device)
        if self._lo_idx is not None and self._lo_gauge is not None and self._lo_idx.numel() > 0:
            out[self._lo_idx] = dq_gauge[self._lo_gauge, :3]
        if self._hi_idx is not None and self._hi_gauge is not None and self._hi_idx.numel() > 0:
            d_hi = dq_gauge[self._hi_gauge, 3:]
            if self._hi_inv_scale is not None:
                s = self._hi_inv_scale.to(dq_gauge.dtype)
                d_hi = d_hi * (s.unsqueeze(-1) if is_3d else s)
            out[self._hi_idx] = d_hi
        return out * ext_mask

    def pack(self, v_ext: Tensor) -> Tensor:
        """Alias for `pack_force` (exact transpose pair with `unpack`)."""
        return self.pack_force(v_ext)

    def unpack(self, v_gauge: Tensor) -> Tensor:
        """Alias for `unpack_disp` (exact transpose pair with `pack`)."""
        return self.unpack_disp(v_gauge)


@dataclass
class AmgLevel:
    """One level of the Adaptive-RG Galerkin Graded SE(3)-Gauge SA-AMG hierarchy."""

    num_nodes: int
    edges: SheafEdgeBatch
    dof_dim: int = 3  # 3 on pure deformable/scalar Level 0, 6 on native 6-DOF Level 0 & all coarse levels
    fine_to_coarse: Optional[Tensor] = None  # (N_fine,) int64
    D_phys: Optional[Tensor] = None  # (N_l, d, d)
    D_mass: Optional[Tensor] = None  # (N_l, d, d)
    D_ext: Optional[Tensor] = None  # (N_l, d, d) non-edge nodal grounding (pins, obstacles, rod shear)
    D_sum: Optional[Tensor] = None  # (N_l, d, d) summed fine diagonal B^T D_f B (for RG gal_amp_log)
    D_sqrt: Optional[Tensor] = None  # (N_l, d, d)
    D_inv_sqrt: Optional[Tensor] = None  # (N_l, d, d)
    P_active: Optional[Tensor] = None  # (N_l, d, d)
    M_tilde: Optional[Tensor] = None  # (N_l, d, d)
    Phi_blocks: Optional[Tensor] = None  # (N_l, d, d)
    Phi_sqrt: Optional[Tensor] = None  # (N_l, d, d) exact symmetric square root of Phi_blocks
    Phi_inv_safe: Optional[Tensor] = None  # (N_l, d, d) exact (max(Phi, 1e-8))^+ on range(P_active)
    Q_inv_sqrt: Optional[Tensor] = None  # (N_l, d, d) exact (P_active - 0.5 * M_tilde)^{+1/2}
    R_blocks: Optional[Tensor] = None  # (N_fine, d_c, d_f)
    B_transfer: Optional[Tensor] = None  # (N_fine, d_f, d_c)
    node_pos: Optional[Tensor] = None  # (N_l, 3)
    coarse_radius: Optional[Tensor] = None  # (N_l,)
    fiber_kind: Optional[Tensor] = None  # (N_l,) int64
    stiff_ratio: Optional[Tensor] = None  # (N_l,) float in [0, 1]
    free_mask: Optional[Tensor] = None  # (N_l,) bool
    lane_free_mask: Optional[Tensor] = None  # (N_l, d) optional per-lane free mask for partially pinned 6-DOF
    nullspace_zero_mean: Optional[Tensor] = None  # (N_l,) bool closed-Neumann zero-mean scalar mask
    # Track 11: Precomputed Anderson-Duffin anisotropic edge-tensor sheaf normalization
    edge_W_tilde: Optional[Tensor] = None  # (E, d_e, d_e) compliance-capped physical edge tensor
    edge_W_hat: Optional[Tensor] = None  # (E, d_e, d_e) rho-normalized physical edge tensor W_tilde / rho_e
    edge_W_sqrt_hat: Optional[Tensor] = None  # (E, d_e, d_e) normalized W_hat^{1/2} (guarantees A_hat <= 2 P_act)
    edge_k_eff_ratio: Optional[Tensor] = None  # (E,) dimensionless tr(W_tilde) / tr(W_raw) in [0, 1]
    edge_k_norm: Optional[Tensor] = None  # (E,) dimensionless normalized endpoint coupling strength
    # Cached eigensolver & topology artifacts (avoid redundant FP64 eigh / torch.unique on refresh)
    Phi_inv_sqrt_capped: Optional[Tensor] = None  # (N_l, d, d) exact (max(Phi, 1e-3))^{-1/2} on eig > 1e-3
    _coarse_edge_cache: Optional[tuple] = field(default=None, repr=False)
    _cached_free_idx: Optional[Tensor] = field(default=None, repr=False)
    _cached_batched_free: Optional[tuple[Tensor, Tensor, int, list[Tensor], bool]] = field(default=None, repr=False)
    _cached_op_static: Optional[dict] = field(default=None, repr=False)
    is_all_scalar: bool = False
    # Disjoint-Union Super-Graph batch metadata (None for single-graph hierarchies)
    batch_node_counts: Optional[tuple[int, ...]] = None
    batch_node_offsets: Optional[tuple[int, ...]] = None
    batch_graph_id: Optional[Tensor] = None  # (N_l,) int64 in {0..B-1}
    batch_level0_counts: Optional[tuple[int, ...]] = None


@dataclass
class AmgHierarchy:
    """Multi-level Adaptive-RG Galerkin-consistent SA-AMG hierarchy over a SheafGraph."""

    levels: list[AmgLevel]
    gauge_map: Optional[SheafGaugeMap] = None  # Set when split rigid_pairs were fused into Level-0 6-DOF gauge
    use_true_sheaf: bool = True
    use_aniso_tensor_sheaf: bool = True
    use_galerkin_coarse: bool = True
    _cached_batch_signature: Optional[tuple] = field(default=None, repr=False)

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
    D_ext: Optional[Tensor] = None  # (N, d, d) float non-edge nodal grounding stiffness
    node_pos: Optional[Tensor] = None  # (N, 3) float
    nullspace_zero_mean: Optional[Tensor] = None  # (N,) bool
    # GEODE 3.0 native 6-DOF & Steiner radius extensions
    node_radius: Optional[Tensor] = None  # (N,) float >= 0 intrinsic body gyration radius
    lane_free_mask: Optional[Tensor] = None  # (N, d) bool optional per-lane mask
    _whiten_cache: Optional[tuple[float, Tensor, Tensor, Optional[Tensor], Optional[Tensor]]] = field(
        default=None, init=False, repr=False
    )
    _lane_mask_cache: dict[torch.dtype, Tensor] = field(default_factory=dict, init=False, repr=False)

    @property
    def dof_dim(self) -> int:
        return int(self.D_phys.shape[-1])

    def _get_lane_mask(self, dtype: torch.dtype) -> Tensor:
        cached = self._lane_mask_cache.get(dtype)
        if cached is not None:
            return cached
        mask = stalk_lane_mask(
            self.fiber_kind,
            self.free_mask,
            dtype,
            dof_dim=self.dof_dim,
            lane_free_mask=self.lane_free_mask,
        )
        self._lane_mask_cache[dtype] = mask
        return mask

    def whiten_blocks(
        self, eps: float = 1e-8, *, diagonal_only: bool = False
    ) -> tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
        """Compute exact O(3)-equivariant (D^{1/2}, D^{-1/2}) for all stalks (3x3 or 6x6)."""
        can_cache = (not self.D_phys.requires_grad) and (
            self.D_rigid6 is None or not self.D_rigid6.requires_grad
        )
        if can_cache and self._whiten_cache is not None and self._whiten_cache[0] == eps:
            _, ds, dis, r6s, r6is = self._whiten_cache
            return ds, dis, r6s, r6is

        d = self.dof_dim
        P0 = stalk_active_proj(
            self.fiber_kind,
            self.free_mask,
            self.D_phys.dtype,
            dof_dim=d,
            lane_free_mask=self.lane_free_mask,
        )
        if diagonal_only and d == 3 and (self.rigid_pairs is None or self.rigid_pairs.numel() == 0):
            orig_dtype = self.D_phys.dtype
            diag = torch.diagonal(self.D_phys.to(torch.float64), dim1=-2, dim2=-1).clamp_min(eps)
            p_diag = torch.diagonal(P0.to(torch.float64), dim1=-2, dim2=-1)
            s = torch.sqrt(diag) * p_diag
            inv_s = (1.0 / torch.sqrt(diag)) * p_diag
            D_sqrt = torch.diag_embed(s).to(orig_dtype)
            D_inv_sqrt = torch.diag_embed(inv_s).to(orig_dtype)
            if can_cache:
                self._whiten_cache = (eps, D_sqrt, D_inv_sqrt, None, None)
            return D_sqrt, D_inv_sqrt, None, None

        if d == 6:
            D_masked = torch.bmm(P0, torch.bmm(self.D_phys, P0))
            D_sqrt, D_inv_sqrt, _ = sym_pinv_sqrt(D_masked, rel_tol=1e-6, abs_eps=eps)
            D_sqrt = torch.bmm(P0, torch.bmm(D_sqrt, P0))
            D_inv_sqrt = torch.bmm(P0, torch.bmm(D_inv_sqrt, P0))
            if can_cache:
                self._whiten_cache = (eps, D_sqrt, D_inv_sqrt, None, None)
            return D_sqrt, D_inv_sqrt, None, None

        D_sqrt, D_inv_sqrt = sym_sqrt_and_inv_sqrt(self.D_phys, eps=eps)
        D_sqrt = torch.bmm(P0, torch.bmm(D_sqrt, P0))
        D_inv_sqrt = torch.bmm(P0, torch.bmm(D_inv_sqrt, P0))
        R6_sqrt = None
        R6_inv_sqrt = None
        if self.rigid_pairs is not None and self.D_rigid6 is not None and self.rigid_pairs.numel() > 0:
            R6_sqrt, R6_inv_sqrt = sym_sqrt_and_inv_sqrt(self.D_rigid6, eps=eps)
        if can_cache:
            self._whiten_cache = (eps, D_sqrt, D_inv_sqrt, R6_sqrt, R6_inv_sqrt)
        return D_sqrt, D_inv_sqrt, R6_sqrt, R6_inv_sqrt

    def whiten_grad(
        self,
        g_phys: Tensor,
        D_inv_sqrt: Tensor,
        R6_inv_sqrt: Optional[Tensor] = None,
    ) -> Tensor:
        """Transform physical cotangent force g -> whitened residual g_tilde = D^{-1/2} g."""
        d = self.dof_dim
        is_3d = g_phys.ndim == 3
        g_tilde = torch.bmm(D_inv_sqrt, g_phys) if is_3d else torch.bmm(D_inv_sqrt, g_phys.unsqueeze(-1)).squeeze(-1)
        if (
            d == 3
            and self.rigid_pairs is not None
            and R6_inv_sqrt is not None
            and self.rigid_pairs.numel() > 0
        ):
            lin_idx = self.rigid_pairs[:, 0]
            ang_idx = self.rigid_pairs[:, 1]
            g6 = torch.cat([g_phys[lin_idx], g_phys[ang_idx]], dim=1)
            g6_t = torch.bmm(R6_inv_sqrt, g6) if is_3d else torch.bmm(R6_inv_sqrt, g6.unsqueeze(-1)).squeeze(-1)
            g_tilde = g_tilde.clone()
            g_tilde[lin_idx] = g6_t[:, :3]
            g_tilde[ang_idx] = g6_t[:, 3:]
        mask = self._get_lane_mask(g_tilde.dtype)
        return g_tilde * (mask.unsqueeze(-1) if is_3d else mask)

    def whiten_disp(
        self,
        dq_phys: Tensor,
        D_sqrt: Tensor,
        R6_sqrt: Optional[Tensor] = None,
    ) -> Tensor:
        """Transform physical displacement dq -> whitened displacement s_tilde = D^{1/2} dq."""
        d = self.dof_dim
        is_3d = dq_phys.ndim == 3
        s_tilde = torch.bmm(D_sqrt, dq_phys) if is_3d else torch.bmm(D_sqrt, dq_phys.unsqueeze(-1)).squeeze(-1)
        if (
            d == 3
            and self.rigid_pairs is not None
            and R6_sqrt is not None
            and self.rigid_pairs.numel() > 0
        ):
            lin_idx = self.rigid_pairs[:, 0]
            ang_idx = self.rigid_pairs[:, 1]
            dq6 = torch.cat([dq_phys[lin_idx], dq_phys[ang_idx]], dim=1)
            s6 = torch.bmm(R6_sqrt, dq6) if is_3d else torch.bmm(R6_sqrt, dq6.unsqueeze(-1)).squeeze(-1)
            s_tilde = s_tilde.clone()
            s_tilde[lin_idx] = s6[:, :3]
            s_tilde[ang_idx] = s6[:, 3:]
        mask = self._get_lane_mask(s_tilde.dtype)
        return s_tilde * (mask.unsqueeze(-1) if is_3d else mask)

    def unwhiten_disp(
        self,
        delta_tilde: Tensor,
        D_inv_sqrt: Tensor,
        R6_inv_sqrt: Optional[Tensor] = None,
    ) -> Tensor:
        """Transform whitened step delta_tilde -> physical displacement dq = D^{-1/2} delta_tilde."""
        d = self.dof_dim
        is_3d = delta_tilde.ndim == 3
        dq = torch.bmm(D_inv_sqrt, delta_tilde) if is_3d else torch.bmm(D_inv_sqrt, delta_tilde.unsqueeze(-1)).squeeze(-1)
        if (
            d == 3
            and self.rigid_pairs is not None
            and R6_inv_sqrt is not None
            and self.rigid_pairs.numel() > 0
        ):
            lin_idx = self.rigid_pairs[:, 0]
            ang_idx = self.rigid_pairs[:, 1]
            d6 = torch.cat([delta_tilde[lin_idx], delta_tilde[ang_idx]], dim=1)
            dq6 = torch.bmm(R6_inv_sqrt, d6) if is_3d else torch.bmm(R6_inv_sqrt, d6.unsqueeze(-1)).squeeze(-1)
            dq = dq.clone()
            dq[lin_idx] = dq6[:, :3]
            dq[ang_idx] = dq6[:, 3:]
        mask = self._get_lane_mask(dq.dtype)
        return dq * (mask.unsqueeze(-1) if is_3d else mask)


def fuse_rigid_pairs_to_6dof_gauge(
    graph: SheafGraph,
    use_true_sheaf: bool = True,
) -> tuple[SheafGraph, Optional[SheafGaugeMap]]:
    """Track 7A — Transparently normalize both split `(FIBER_RIGID_LIN, FIBER_RIGID_ANG)` pairs
    and native `dof_dim == 6` `FIBER_RIGID_6DOF` stalks into dimensionless Steiner-congruent
    SE(3) gauge space (`E = diag(I_3, r_gyr^{-1} I_3)`) with exact Level-0 `(J_src, J_dst)` maps.

    - Guarantees `E^T P_gauge E` is bit-exact SPD on the caller's physical `[f, tau]` layout and
      100% invariant under length-unit rescaling (mm <-> m <-> km), preserving `ker(delta) = se(3)`.
    """
    if graph.dof_dim == 6:
        is_r6 = graph.fiber_kind == FIBER_RIGID_6DOF
        if not bool(is_r6.any().item()):
            return graph, None
        N = graph.num_nodes
        dtype = graph.D_phys.dtype
        device = graph.D_phys.device
        rad_g = torch.zeros(N, dtype=dtype, device=device)
        if graph.node_radius is not None:
            rad_g = graph.node_radius.clone()
        else:
            tr_m_lin = (
                (graph.D_mass[is_r6, 0, 0] + graph.D_mass[is_r6, 1, 1] + graph.D_mass[is_r6, 2, 2])
                if graph.D_mass is not None
                else torch.zeros(int(is_r6.sum().item()), dtype=dtype, device=device)
            )
            tr_m_ang = (
                (graph.D_mass[is_r6, 3, 3] + graph.D_mass[is_r6, 4, 4] + graph.D_mass[is_r6, 5, 5])
                if graph.D_mass is not None
                else torch.zeros_like(tr_m_lin)
            )
            tr_p_lin = (
                graph.D_phys[is_r6, 0, 0] + graph.D_phys[is_r6, 1, 1] + graph.D_phys[is_r6, 2, 2]
            ).clamp_min(1e-12)
            tr_p_ang = (
                graph.D_phys[is_r6, 3, 3] + graph.D_phys[is_r6, 4, 4] + graph.D_phys[is_r6, 5, 5]
            ).clamp_min(0.0)
            use_m = (tr_m_lin > 1e-12) & (tr_m_ang > 1e-12)
            r_sq = torch.where(
                use_m,
                (tr_m_ang / tr_m_lin.clamp_min(1e-12)).clamp_min(1e-10),
                (tr_p_ang / tr_p_lin).clamp_min(1e-10),
            )
            rad_g[is_r6] = torch.sqrt(r_sq)

        r_clamped = rad_g[is_r6].clamp_min(1e-6)
        rad_g[is_r6] = r_clamped
        inv_r = 1.0 / r_clamped
        s_vec = torch.ones((int(is_r6.sum().item()), 6), dtype=dtype, device=device)
        s_vec[:, 3:] = inv_r.unsqueeze(-1)
        s_outer = s_vec.unsqueeze(-1) * s_vec.unsqueeze(-2)

        D_phys_g = graph.D_phys.clone()
        D_phys_g[is_r6] = D_phys_g[is_r6] * s_outer
        D_mass_g = graph.D_mass.clone() if graph.D_mass is not None else None
        if D_mass_g is not None:
            D_mass_g[is_r6] = D_mass_g[is_r6] * s_outer
        D_ext_g = graph.D_ext.clone() if graph.D_ext is not None else None
        if D_ext_g is not None:
            D_ext_g[is_r6] = D_ext_g[is_r6] * s_outer

        edges = graph.edges
        if (
            use_true_sheaf
            and graph.node_pos is not None
            and edges.num_edges > 0
            and (edges.J_src is None or edges.J_dst is None)
        ):
            k_rot = (
                edges.stiffness_rot
                if edges.stiffness_rot is not None
                else torch.zeros_like(edges.stiffness)
            )
            J_src_g, J_dst_g = build_level0_6dof_gauge_maps(
                edges.src,
                edges.dst,
                edges.edge_mid,
                edges.edge_dir,
                edges.stiffness,
                k_rot,
                graph.node_pos,
                rad_g,
                graph.fiber_kind,
                edges.edge_kind,
            )
            edges_g = SheafEdgeBatch(
                src=edges.src,
                dst=edges.dst,
                stiffness=edges.stiffness,
                rest_len=edges.rest_len,
                edge_dir=edges.edge_dir,
                strain=edges.strain,
                edge_kind=edges.edge_kind,
                J_src=J_src_g,
                J_dst=J_dst_g,
                iso_ratio=edges.iso_ratio,
                stiffness_rot=edges.stiffness_rot,
                edge_aniso=edges.edge_aniso,
                edge_mid=edges.edge_mid,
            )
        else:
            edges_g = edges

        ang_scale = torch.ones(N, dtype=dtype, device=device)
        ang_scale[is_r6] = r_clamped
        gauge_map = SheafGaugeMap(
            num_ext_nodes=N,
            num_gauge_nodes=N,
            ext_to_gauge=torch.arange(N, dtype=torch.long, device=device),
            ext_is_upper_half=torch.zeros(N, dtype=torch.bool, device=device),
            ext_fiber_kind=graph.fiber_kind,
            ext_free_mask=graph.free_mask,
            ext_ang_scale=ang_scale,
            is_native_6dof=True,
            ext_lane_free_mask=graph.lane_free_mask,
        )
        scaled = SheafGraph(
            num_nodes=N,
            fiber_kind=graph.fiber_kind,
            free_mask=graph.free_mask,
            D_phys=D_phys_g,
            stiff_ratio=graph.stiff_ratio,
            edges=edges_g,
            rigid_pairs=None,
            D_rigid6=None,
            D_mass=D_mass_g,
            D_ext=D_ext_g,
            node_pos=graph.node_pos,
            nullspace_zero_mean=graph.nullspace_zero_mean,
            node_radius=rad_g,
            lane_free_mask=graph.lane_free_mask,
        )
        return scaled, gauge_map

    if (
        graph.rigid_pairs is None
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

    D_ext_g: Optional[Tensor] = None
    if graph.D_ext is not None:
        D_ext_g = torch.zeros((N_g, 6, 6), dtype=dtype, device=device)
        if lo_ext.any():
            D_ext_g[ext_to_gauge[lo_ext], :3, :3] = graph.D_ext[lo_ext]
        if hi_ext.any():
            D_ext_g[ext_to_gauge[hi_ext], 3:, 3:] = graph.D_ext[hi_ext]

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
    # so all 6 entries of D_phys_g / D_mass_g / D_ext_g share uniform Force/Length units (100% unit-invariant!).
    r_rigid = rad_g[g_rigid].clamp_min(1e-6)
    inv_r = 1.0 / r_rigid
    s_vec = torch.ones((M, 6), dtype=dtype, device=device)
    s_vec[:, 3:] = inv_r.unsqueeze(-1)
    s_outer = s_vec.unsqueeze(-1) * s_vec.unsqueeze(-2)  # (M, 6, 6)
    D_phys_g[g_rigid] = D_phys_g[g_rigid] * s_outer
    if D_mass_g is not None:
        D_mass_g[g_rigid] = D_mass_g[g_rigid] * s_outer
    if D_ext_g is not None:
        D_ext_g[g_rigid] = D_ext_g[g_rigid] * s_outer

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
        D_ext=D_ext_g,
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


def _compute_edge_affinity(
    edges: SheafEdgeBatch,
    D_trace: Tensor,
    D_inv_sqrt: Optional[Tensor] = None,
    edge_W_tilde: Optional[Tensor] = None,
    use_true_sheaf: bool = True,
    fiber_kind: Optional[Tensor] = None,
    free_mask: Optional[Tensor] = None,
    strong_theta: float = 0.05,
) -> Tensor:
    """Energy-aware anisotropic edge affinity (strictly O(3)-, energy-, and length-scale-invariant).

    When Anderson-Duffin compliance-capped tensors `edge_W_tilde` are available (Track 11),
    computes the exact dimensionless geometric-mean endpoint coupling:
        aff(e) = sqrt( tr(D_u^+ J_u^T W_tilde J_u) * tr(D_v^+ J_v^T W_tilde J_v) ),
    which stays O(1) inside homogeneous/anisotropic domains while automatically dropping by
    O(1/sqrt(contrast)) across 10^5x stiffness or 1000:1 density discontinuities so AMG
    aggregates align cleanly along material boundaries, enforced by the Ruge-Stuben strong-
    connection threshold `aff(e) >= strong_theta * max(max_aff[u], max_aff[v])`.
    """
    if D_inv_sqrt is not None and edge_W_tilde is not None and edges.num_edges > 0:
        D_pinv = torch.bmm(D_inv_sqrt, D_inv_sqrt)
        use_j = use_true_sheaf and (edges.J_src is not None) and (edges.J_dst is not None)
        if use_j:
            assert edges.J_src is not None and edges.J_dst is not None
            K_u = torch.bmm(edges.J_src.transpose(-1, -2), torch.bmm(edge_W_tilde, edges.J_src))
            K_v = torch.bmm(edges.J_dst.transpose(-1, -2), torch.bmm(edge_W_tilde, edges.J_dst))
        else:
            K_u = edge_W_tilde
            K_v = edge_W_tilde
        tr_u = (D_pinv[edges.src] * K_u).sum(dim=(-2, -1)).clamp_min(0.0)
        tr_v = (D_pinv[edges.dst] * K_v).sum(dim=(-2, -1)).clamp_min(0.0)
        aff = torch.sqrt((tr_u * tr_v).clamp_min(0.0))
        # Exact O(3)- and scale-invariant trace-harmony factor 2*sqrt(tr_u*tr_v)/(tr_u+tr_v) in (0, 1]:
        # equals 1.0 inside homogeneous/anisotropic materials while separating 10^3..10^5 material
        # discontinuities cleanly even when one axis (e.g. out-of-plane cloth bending) is uniform.
        du_tr = D_trace[edges.src].clamp_min(1e-30)
        dv_tr = D_trace[edges.dst].clamp_min(1e-30)
        aff = aff * ((2.0 * torch.sqrt(du_tr * dv_tr)) / (du_tr + dv_tr))
    else:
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
        aff = k_eff / denom

    if strong_theta > 0.0 and edges.num_edges > 0:
        valid = edges.src != edges.dst
        if free_mask is not None:
            valid = valid & free_mask[edges.src] & free_mask[edges.dst]
        if fiber_kind is not None:
            valid = valid & (fiber_kind[edges.src] == fiber_kind[edges.dst])
        aff_val = torch.where(valid, aff, torch.zeros_like(aff))
        n_nodes = int(D_trace.shape[0])
        m_aff = torch.zeros(n_nodes, dtype=aff.dtype, device=aff.device)
        m_aff.scatter_reduce_(0, edges.src, aff_val, reduce="amax", include_self=True)
        m_aff.scatter_reduce_(0, edges.dst, aff_val, reduce="amax", include_self=True)
        thr = strong_theta * torch.maximum(m_aff[edges.src], m_aff[edges.dst])
        aff = torch.where(aff_val >= thr, aff_val, torch.zeros_like(aff_val))

    return aff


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
    D_inv_sqrt: Optional[Tensor] = None,
    edge_W_tilde: Optional[Tensor] = None,
    use_true_sheaf: bool = True,
) -> Tensor:
    """Track 8 — 100% Tensor-Vectorized, Sync-Free GPU, O(3)-Invariant Notay Double-Pairwise AMG.

    Uses Luby/Blelloch-Fineman parallel heavy-edge handshaking with deterministic symmetric
    undirected edge hashes and branchless sentinel-slot scatters (zero `.any()` / boolean-index
    CUDA pipeline stalls across Stages A–C):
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
    aff = _compute_edge_affinity(
        edges,
        D_trace,
        D_inv_sqrt=D_inv_sqrt,
        edge_W_tilde=edge_W_tilde,
        use_true_sheaf=use_true_sheaf,
        fiber_kind=fiber_kind,
        free_mask=free_mask,
    )
    valid = valid & (aff > 0.0)
    aff_v = torch.where(valid, aff, torch.zeros_like(aff))
    max_aff = aff_v.max().clamp_min(1e-30)
    buckets = torch.round(aff_v * (1.0e4 / max_aff)).to(torch.int64)
    h_edge = _hash_undirected_edges_20bit(u, v)
    # 34-bit symmetric edge priority (bucket DESC, symmetric hash DESC); -1 marks invalid edges
    neg_one = torch.full_like(buckets, -1)
    edge_prio = torch.where(valid, (buckets << 20) | h_edge, neg_one)
    stride = num_nodes + 1
    trash_idx = torch.full_like(u, num_nodes)

    node_ids = torch.arange(num_nodes, dtype=torch.long, device=device)
    root = torch.full((num_nodes,), -1, dtype=torch.long, device=device)

    def _handshake_round_syncfree(
        eu: Tensor,
        ev: Tensor,
        eprio: Tensor,
        matched_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        active = (eprio >= 0) & (~matched_mask[eu]) & (~matched_mask[ev]) & (eu != ev)
        src_u = torch.where(active, eu, trash_idx)
        src_v = torch.where(active, ev, trash_idx)
        score_u = torch.where(active, eprio * stride + ev, neg_one)
        score_v = torch.where(active, eprio * stride + eu, neg_one)
        best_score_pad = torch.full((num_nodes + 1,), -1, dtype=torch.int64, device=device)
        best_score_pad.scatter_reduce_(
            0,
            torch.cat([src_u, src_v], dim=0),
            torch.cat([score_u, score_v], dim=0),
            reduce="amax",
            include_self=True,
        )
        best_score = best_score_pad[:num_nodes]
        has_nbr = best_score >= 0
        best_nbr = torch.where(has_nbr, best_score % stride, node_ids)
        is_mutual = has_nbr & (best_nbr[best_nbr] == node_ids) & (best_nbr != node_ids)
        return is_mutual, best_nbr

    # Stage A: 3 branchless parallel handshaking rounds forming strongly-coupled pairs (size 2)
    for _ in range(3):
        is_mut, partner = _handshake_round_syncfree(u, v, edge_prio, root >= 0)
        pair_root = torch.minimum(node_ids, partner)
        root = torch.where(is_mut, pair_root, root)

    # Stage B (Notay Double-Pairwise): merge neighboring matched clusters when combined size <= max_cluster_size
    if max_cluster_size >= 4:
        matched_a = root >= 0
        cluster_sizes_pad = torch.zeros(num_nodes + 1, dtype=torch.long, device=device)
        cluster_sizes_pad.index_add_(
            0,
            torch.where(matched_a, root, torch.full_like(root, num_nodes)),
            matched_a.to(torch.long),
        )
        cluster_sizes = cluster_sizes_pad[:num_nodes]

        ru = root[u]
        rv = root[v]
        ru_c = ru.clamp_min(0)
        rv_c = rv.clamp_min(0)
        inter_pair = (
            valid
            & (ru >= 0)
            & (rv >= 0)
            & (ru != rv)
            & ((cluster_sizes[ru_c] + cluster_sizes[rv_c]) <= max_cluster_size)
        )
        pprio = torch.where(
            inter_pair,
            (buckets << 20) | _hash_undirected_edges_20bit(ru_c, rv_c),
            neg_one,
        )
        no_matched = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        is_mut2, partner2 = _handshake_round_syncfree(ru_c, rv_c, pprio, no_matched)
        super_root = torch.where(is_mut2, torch.minimum(node_ids, partner2), node_ids)
        root = torch.where(matched_a, super_root[root.clamp_min(0)], root)

    # Stage C: Branchless star attachment of unmatched singletons to strongest matched cluster with room
    unmatched_mask = root < 0
    e1 = valid & unmatched_mask[u] & (~unmatched_mask[v])
    e2 = valid & unmatched_mask[v] & (~unmatched_mask[u])
    att_src1 = torch.where(e1, u, trash_idx)
    att_src2 = torch.where(e2, v, trash_idx)
    att_sc1 = torch.where(e1, edge_prio * stride + root[v].clamp_min(0), neg_one)
    att_sc2 = torch.where(e2, edge_prio * stride + root[u].clamp_min(0), neg_one)
    best_att_pad = torch.full((num_nodes + 1,), -1, dtype=torch.int64, device=device)
    best_att_pad.scatter_reduce_(
        0,
        torch.cat([att_src1, att_src2], dim=0),
        torch.cat([att_sc1, att_sc2], dim=0),
        reduce="amax",
        include_self=True,
    )
    best_att = best_att_pad[:num_nodes]
    has_att = best_att >= 0

    matched_b = root >= 0
    root_sizes_pad = torch.zeros(num_nodes + 1, dtype=torch.long, device=device)
    root_sizes_pad.index_add_(
        0,
        torch.where(matched_b, root, torch.full_like(root, num_nodes)),
        matched_b.to(torch.long),
    )
    root_sizes = root_sizes_pad[:num_nodes]

    # Sort all nodes by (target_root, node_id) with non-attaching nodes pushed to sentinel key `num_nodes`
    att_root_all = torch.where(has_att, best_att % stride, torch.full_like(node_ids, num_nodes))
    sort_keys = att_root_all * stride + node_ids
    order = torch.argsort(sort_keys)
    att_nodes_s = node_ids[order]
    att_roots_s = att_root_all[order]
    has_att_s = has_att[order]

    is_new = torch.ones(num_nodes, dtype=torch.bool, device=device)
    if num_nodes > 1:
        is_new[1:] = att_roots_s[1:] != att_roots_s[:-1]
    pos_arange = torch.arange(num_nodes, dtype=torch.long, device=device)
    group_start_val = torch.where(is_new, pos_arange, torch.zeros_like(pos_arange))
    group_starts_running, _ = torch.cummax(group_start_val, dim=0)
    rank_in_group = pos_arange - group_starts_running
    safe_roots_s = att_roots_s.clamp_max(num_nodes - 1)
    room = (max_cluster_size - root_sizes[safe_roots_s]).clamp_min(0)
    accept_s = has_att_s & (rank_in_group < room)

    new_root = root.clone()
    cand_root_at_node = torch.where(accept_s, att_roots_s, root[att_nodes_s])
    new_root.scatter_(0, att_nodes_s, cand_root_at_node)
    root = torch.where(new_root >= 0, new_root, node_ids)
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
    D_inv_sqrt: Optional[Tensor] = None,
    edge_W_tilde: Optional[Tensor] = None,
    use_true_sheaf: bool = True,
) -> Tensor:
    """Fast deterministic, O(3)-tie-stable Strength-of-Connection AMG aggregation.

    Groups strongly coupled free nodes of identical stalk kind into coarse supernodes
    using energy-aware quantized affinity buckets. Supports both exact greedy CPU matching
    and 100% GPU-vectorized parallel heavy-edge matching (`parallel=True`).
    """
    if parallel or (D_trace.is_cuda and num_nodes > 16):
        return _parallel_heavy_edge_aggregate(
            num_nodes,
            edges,
            D_trace,
            fiber_kind,
            free_mask,
            max_cluster_size=max_cluster_size,
            D_inv_sqrt=D_inv_sqrt,
            edge_W_tilde=edge_W_tilde,
            use_true_sheaf=use_true_sheaf,
        )

    device = D_trace.device
    if edges.num_edges == 0 or num_nodes <= 1:
        return torch.arange(num_nodes, dtype=torch.long, device=device)

    aff_t = _compute_edge_affinity(
        edges,
        D_trace,
        D_inv_sqrt=D_inv_sqrt,
        edge_W_tilde=edge_W_tilde,
        use_true_sheaf=use_true_sheaf,
        fiber_kind=fiber_kind,
        free_mask=free_mask,
    )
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


def _combine_nodal_metric(
    D_mass: Optional[Tensor], D_ext: Optional[Tensor]
) -> Optional[Tensor]:
    """Combine inertial mass D_mass and non-edge nodal grounding D_ext (pins/obstacles/rod shear)."""
    if D_mass is None:
        return D_ext
    if D_ext is None:
        return D_mass
    return D_mass + D_ext


def _compute_mass_and_phi_blocks(
    D_inv_sqrt: Tensor,
    D_mass: Optional[Tensor],
    P_active: Optional[Tensor] = None,
    *,
    diagonal_only: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute exact O(d)-equivariant commuting `(M_tilde, Phi, Phi_sqrt, Phi_inv_safe, Q_inv_sqrt, Phi_inv_sqrt_capped)`.

    Uses the spectral-gap shift `S = P_active + M_tilde` (inactive eigenvalues = 0,
    active eigenvalues in `[1, 2]`) so all six operators commute identically on `range(P_active)`:
        0 <= M_tilde <= P_active,   Phi = P_active - M_tilde >= 0,
        Phi_sqrt^2 = Phi,           Phi_inv_safe = (max(Phi, 1e-8))^+ on range(P_active),
        Q_inv_sqrt = (P_active - 0.5 * M_tilde)^{+1/2},
        Phi_inv_sqrt_capped = (Phi > 1e-3) ? Phi^{-1/2} : 0 (reused in edge tensor normalization).
    """
    d = D_inv_sqrt.shape[-1]
    orig_dtype = D_inv_sqrt.dtype
    if P_active is None:
        P_active = (
            torch.eye(d, dtype=orig_dtype, device=D_inv_sqrt.device)
            .unsqueeze(0)
            .expand_as(D_inv_sqrt)
            .clone()
        )
    if D_mass is None:
        z = torch.zeros_like(D_inv_sqrt)
        p = P_active.clone()
        return z, p, p.clone(), p.clone(), p.clone(), p.clone()

    if diagonal_only:
        d_inv = torch.diagonal(D_inv_sqrt.to(torch.float64), dim1=-2, dim2=-1)
        d_m = torch.diagonal(D_mass.to(torch.float64), dim1=-2, dim2=-1)
        p_d = torch.diagonal(P_active.to(torch.float64), dim1=-2, dim2=-1)
        is_act = p_d > 0.5
        mu = torch.where(is_act, (d_inv * d_m * d_inv).clamp(0.0, 1.0), torch.zeros_like(d_inv))
        phi_ev = torch.where(is_act, (1.0 - mu).clamp_min(0.0), torch.zeros_like(mu))
        phi_sqrt_ev = torch.sqrt(phi_ev)
        phi_inv_ev = torch.where(
            is_act & (phi_ev > 1e-8), 1.0 / phi_ev.clamp_min(1e-8), torch.zeros_like(mu)
        )
        q_inv_sqrt_ev = torch.where(
            is_act, 1.0 / torch.sqrt((1.0 - 0.5 * mu).clamp_min(0.25)), torch.zeros_like(mu)
        )
        phi_is_cap_ev = torch.where(
            is_act & (phi_ev > 1e-3),
            1.0 / torch.sqrt(phi_ev.clamp_min(1e-3)),
            torch.zeros_like(mu),
        )
        return (
            torch.diag_embed(mu).to(orig_dtype),
            torch.diag_embed(phi_ev).to(orig_dtype),
            torch.diag_embed(phi_sqrt_ev).to(orig_dtype),
            torch.diag_embed(phi_inv_ev).to(orig_dtype),
            torch.diag_embed(q_inv_sqrt_ev).to(orig_dtype),
            torch.diag_embed(phi_is_cap_ev).to(orig_dtype),
        )

    M_raw = torch.bmm(D_inv_sqrt, torch.bmm(D_mass, D_inv_sqrt))
    M_raw = torch.bmm(P_active, torch.bmm(M_raw, P_active))
    M_raw = 0.5 * (M_raw + M_raw.transpose(-1, -2))

    # Spectral shift P_active + M_raw separates inactive (0) from active ([1, 2]) with gap >= 1
    S = P_active.to(torch.float64) + M_raw.to(torch.float64)
    eig, Q = _safe_sym_eigh(S)
    Qt = Q.transpose(-1, -2)
    is_act = eig > 0.5
    mu = torch.where(is_act, (eig - 1.0).clamp(0.0, 1.0), torch.zeros_like(eig))
    phi_ev = torch.where(is_act, (1.0 - mu).clamp_min(0.0), torch.zeros_like(eig))
    phi_sqrt_ev = torch.sqrt(phi_ev)
    phi_inv_ev = torch.where(
        is_act & (phi_ev > 1e-8), 1.0 / phi_ev.clamp_min(1e-8), torch.zeros_like(eig)
    )
    q_inv_sqrt_ev = torch.where(
        is_act, 1.0 / torch.sqrt((1.0 - 0.5 * mu).clamp_min(0.25)), torch.zeros_like(eig)
    )
    phi_is_cap_ev = torch.where(
        is_act & (phi_ev > 1e-3),
        1.0 / torch.sqrt(phi_ev.clamp_min(1e-3)),
        torch.zeros_like(eig),
    )

    def _reconstruct(ev: Tensor) -> Tensor:
        mat = (Q * ev.unsqueeze(-2)) @ Qt
        return (0.5 * (mat + mat.transpose(-1, -2))).to(orig_dtype)

    return (
        _reconstruct(mu),
        _reconstruct(phi_ev),
        _reconstruct(phi_sqrt_ev),
        _reconstruct(phi_inv_ev),
        _reconstruct(q_inv_sqrt_ev),
        _reconstruct(phi_is_cap_ev),
    )


@torch.no_grad()
def compute_anisotropic_sheaf_edge_tensors(
    level: AmgLevel,
    use_true_sheaf: bool = True,
    use_aniso_tensor_sheaf: bool = True,
    precomputed_W_tilde: Optional[Tensor] = None,
) -> None:
    """Track 11 — Precompute Anderson-Duffin anisotropic edge-tensor sheaf normalization on `level`.

    Level 0 uses degree-weighted stiffness-only endpoint compliance:
        C_node[v] = deg(v) * D_v^{+1/2} Phi_v^+ D_v^{+1/2},
    so mass-dominated or contact-barrier directions (where Phi_v -> 0) never receive spurious
    edge stiffness, while 10^5x anisotropic cloth/shell membrane & bending directions BOTH
    normalize cleanly to O(1).

    Coarse levels (l >= 1) receive exact Galerkin-projected edge tensors `precomputed_W_tilde`
    (with Steiner second-moment interface bending tensors) and only damp spectral overshoots
    `rho_e > 1` so `A_hat_{l+1} ~= P_l^T A_hat_l P_l` with zero per-level V-cycle drift while
    unconditionally guaranteeing `0 <= A_hat_l(theta) <= 2 P_active`!
    """
    assert level.D_phys is not None and level.D_inv_sqrt is not None and level.P_active is not None
    edges = level.edges
    E = edges.num_edges
    d = level.dof_dim
    dtype = level.D_phys.dtype
    device = level.D_phys.device
    use_j = use_true_sheaf and (edges.J_src is not None) and (edges.J_dst is not None)
    d_e = int(edges.J_src.shape[1]) if use_j and edges.J_src is not None else d

    if E == 0:
        level.edge_W_tilde = torch.empty((0, d_e, d_e), dtype=dtype, device=device)
        level.edge_W_hat = torch.empty((0, d_e, d_e), dtype=dtype, device=device)
        level.edge_W_sqrt_hat = torch.empty((0, d_e, d_e), dtype=dtype, device=device)
        level.edge_k_eff_ratio = torch.empty(0, dtype=dtype, device=device)
        level.edge_k_norm = torch.empty(0, dtype=dtype, device=device)
        return

    k_e = edges.stiffness.clamp_min(0.0)
    iso = (
        edges.iso_ratio.clamp(0.0, 1.0)
        if edges.iso_ratio is not None
        else torch.full_like(k_e, 0.5)
    )
    e_dir = edges.edge_dir
    e_norm_sq = (e_dir * e_dir).sum(dim=-1)
    if level.fiber_kind is not None:
        is_scalar_end = (level.fiber_kind[edges.src] == FIBER_SCALAR_FIELD) | (
            level.fiber_kind[edges.dst] == FIBER_SCALAR_FIELD
        )
    else:
        is_scalar_end = torch.zeros(E, dtype=torch.bool, device=device)
    has_dir = (
        (e_norm_sq > 1e-10)
        & (~is_scalar_end)
        & (edges.edge_kind != EDGE_SCALAR_FLUX)
        & (edges.edge_kind != EDGE_ACOUSTIC_FLUX)
        & (edges.edge_kind != EDGE_FSI_COUPLE)
    )
    e_hat = torch.where(
        has_dir.unsqueeze(-1),
        e_dir / torch.sqrt(e_norm_sq.clamp_min(1e-12)).unsqueeze(-1),
        torch.zeros_like(e_dir),
    )
    ee_t = torch.bmm(e_hat.unsqueeze(-1), e_hat.unsqueeze(-2))
    eye3 = torch.eye(3, dtype=dtype, device=device).unsqueeze(0)

    W_pol = torch.where(
        has_dir[:, None, None],
        k_e[:, None, None] * ((1.0 - iso)[:, None, None] * ee_t + iso[:, None, None] * eye3),
        k_e[:, None, None] * eye3,
    )
    is_iso_eye = (~has_dir) | (iso >= 0.999)
    if d_e == 3:
        W_raw = W_pol
    else:
        W_raw = torch.zeros((E, d_e, d_e), dtype=dtype, device=device)
        W_raw[:, :3, :3] = W_pol
        W_raw[:, 3:6, 3:6] = k_e[:, None, None] * eye3

    D_pinv = torch.bmm(level.D_inv_sqrt, level.D_inv_sqrt)
    is_galerkin_precomputed = precomputed_W_tilde is not None and precomputed_W_tilde.shape == (E, d_e, d_e)
    if is_galerkin_precomputed:
        assert precomputed_W_tilde is not None
        W_tilde = 0.5 * (precomputed_W_tilde + precomputed_W_tilde.transpose(-1, -2))
    elif use_aniso_tensor_sheaf:
        deg_cnt = torch.zeros(level.num_nodes, dtype=dtype, device=device)
        ones_e = torch.ones(E, dtype=dtype, device=device)
        deg_cnt.index_add_(0, edges.src, ones_e)
        deg_cnt.index_add_(0, edges.dst, ones_e)
        deg_safe = deg_cnt.clamp_min(1.0)

        # Degree-weighted stiffness-only compliance: deg(v) * D_v^{+1/2} Phi_v^+ D_v^{+1/2}
        if level.Phi_inv_safe is not None:
            C_node = deg_safe[:, None, None] * torch.bmm(
                level.D_inv_sqrt, torch.bmm(level.Phi_inv_safe, level.D_inv_sqrt)
            )
        else:
            C_node = deg_safe[:, None, None] * D_pinv

        C_u = C_node[edges.src]
        C_v = C_node[edges.dst]
        if use_j:
            assert edges.J_src is not None and edges.J_dst is not None
            C_u = torch.bmm(edges.J_src, torch.bmm(C_u, edges.J_src.transpose(-1, -2)))
            C_v = torch.bmm(edges.J_dst, torch.bmm(C_v, edges.J_dst.transpose(-1, -2)))
        C_bar = 0.5 * (C_u + C_v)
        C_bar = 0.5 * (C_bar + C_bar.transpose(-1, -2))
        W_tilde = anderson_duffin_parallel_sum(
            W_raw,
            C_bar,
            rel_tol=1e-12,
            is_A_scalar_eye=is_iso_eye,
            A_scalar=k_e,
            all_A_scalar_eye=True if level.is_all_scalar else None,
            diagonal_only=level.is_all_scalar,
        )
    else:
        # Track 11 ablation: legacy isotropic scalar edge stiffness (exhibits 10^5x cloth collapse)
        eye_de = torch.eye(d_e, dtype=dtype, device=device).unsqueeze(0)
        W_tilde = k_e[:, None, None] * eye_de

    if use_j:
        assert edges.J_src is not None and edges.J_dst is not None
        K_u = torch.bmm(edges.J_src.transpose(-1, -2), torch.bmm(W_tilde, edges.J_src))
        K_v = torch.bmm(edges.J_dst.transpose(-1, -2), torch.bmm(W_tilde, edges.J_dst))
    else:
        K_u = W_tilde
        K_v = W_tilde

    K_deg = torch.zeros((level.num_nodes, d, d), dtype=dtype, device=device)
    K_deg.index_add_(0, edges.src, K_u)
    K_deg.index_add_(0, edges.dst, K_v)

    Q_inv_sqrt = level.Q_inv_sqrt if level.Q_inv_sqrt is not None else level.P_active
    DKD = torch.bmm(level.D_inv_sqrt, torch.bmm(K_deg, level.D_inv_sqrt))
    G_q = torch.bmm(Q_inv_sqrt, torch.bmm(DKD, Q_inv_sqrt))
    G_q = 0.5 * (G_q + G_q.transpose(-1, -2))
    if level.is_all_scalar:
        pad = 1.0 + (1e-12 if dtype == torch.float64 else 1e-5)
        rho_v = G_q[:, 0, 0].clamp_min(0.0) * pad
    else:
        rho_v = sym_psd_spectral_radius_bound(G_q, squarings=5)

    if is_galerkin_precomputed:
        # Exact Galerkin coarse edge tensors already carry the exact physical scale from the
        # fine level's W_hat; only damp overshoots rho_e > 1 so A_hat_c <= 2 P_act without
        # artificially inflating mass-dominated or boundary-adjacent coarse edges!
        rho_e = torch.maximum(rho_v[edges.src], rho_v[edges.dst]).clamp_min(1.0)
        inv_rho = 1.0 / rho_e
    else:
        # At Level 0, also enforce DKD <= Phi on active stiffness modes (so mass-dominated
        # nodes with Phi << 1 are never inflated above their physical stiffness fraction Phi).
        if level.Phi_inv_safe is not None and level.M_tilde is not None:
            # Cap Phi_inv at 1e3 (Phi >= 1e-3) so pure inertial zero-stiffness modes don't distort rho_v
            if level.Phi_inv_sqrt_capped is not None:
                Phi_is_mat = level.Phi_inv_sqrt_capped
            else:
                phi_eig, phi_Q = _safe_sym_eigh(level.Phi_blocks.to(torch.float64), diagonal_only=level.is_all_scalar)
                act_p = phi_eig > 1e-3
                phi_is = torch.where(act_p, 1.0 / torch.sqrt(phi_eig.clamp_min(1e-3)), torch.zeros_like(phi_eig))
                Phi_is_mat = ((phi_Q * phi_is.unsqueeze(-2)) @ phi_Q.transpose(-1, -2)).to(dtype)
            G_phi = torch.bmm(Phi_is_mat, torch.bmm(DKD, Phi_is_mat))
            G_phi = 0.5 * (G_phi + G_phi.transpose(-1, -2))
            if level.is_all_scalar:
                pad = 1.0 + (1e-12 if dtype == torch.float64 else 1e-5)
                rho_phi = G_phi[:, 0, 0].clamp_min(0.0) * pad
            else:
                rho_phi = sym_psd_spectral_radius_bound(G_phi, squarings=5)
            rho_v = torch.maximum(rho_v, rho_phi)
        rho_e = torch.maximum(rho_v[edges.src], rho_v[edges.dst])
        active_e = rho_e > 0.0
        inv_rho = torch.where(active_e, 1.0 / rho_e.clamp_min(1e-30), torch.zeros_like(rho_e))

    W_hat = W_tilde * inv_rho[:, None, None]
    W_sqrt_hat = sym_psd_sqrt(W_hat, rel_tol=1e-12, diagonal_only=level.is_all_scalar)

    tr_raw = torch.diagonal(W_raw, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-30)
    tr_tilde = torch.diagonal(W_tilde, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(0.0)
    k_eff_ratio = (tr_tilde / tr_raw).clamp(0.0, 1.0)

    # Exact dimensionless normalized endpoint coupling strength
    tr_u = (D_pinv[edges.src] * K_u).sum(dim=(-2, -1)).clamp_min(0.0)
    tr_v = (D_pinv[edges.dst] * K_v).sum(dim=(-2, -1)).clamp_min(0.0)
    d_act_u = torch.diagonal(level.P_active[edges.src], dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1.0)
    d_act_v = torch.diagonal(level.P_active[edges.dst], dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1.0)
    k_norm = 0.5 * (tr_u / d_act_u + tr_v / d_act_v) * inv_rho

    level.edge_W_tilde = W_tilde
    level.edge_W_hat = W_hat
    level.edge_W_sqrt_hat = W_sqrt_hat
    level.edge_k_eff_ratio = k_eff_ratio
    level.edge_k_norm = k_norm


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

    # Compute centroids & relative lever arms in FP64 so flat/stiff shells (10^7 membrane vs 10^1 bending)
    # never suffer FP32 out-of-plane r_rel roundoff (~1e-7) leaking into 10^7x membrane stiffness!
    pos64 = prev.node_pos.to(torch.float64)
    pos_origin = pos64.mean(dim=0, keepdim=True)
    pos_rel0 = pos64 - pos_origin
    w64 = w_node.to(torch.float64)

    w_sum = torch.zeros(n_coarse, dtype=torch.float64, device=device)
    w_sum.index_add_(0, f2c, w64)
    w_sum_safe = w_sum.clamp_min(1e-30)

    p_c_rel = torch.zeros((n_coarse, 3), dtype=torch.float64, device=device)
    p_c_rel.index_add_(0, f2c, w64.unsqueeze(-1) * pos_rel0)
    p_c_rel = p_c_rel / w_sum_safe.unsqueeze(-1)
    p_c64 = p_c_rel + pos_origin

    r_rel64 = pos_rel0 - p_c_rel[f2c]
    r_sq64 = (r_rel64 * r_rel64).sum(dim=-1)
    if prev.coarse_radius is not None:
        cr64 = prev.coarse_radius.to(torch.float64)
        r_sq_total = r_sq64 + cr64 * cr64
    else:
        r_sq_total = r_sq64

    # Compute geometric RMS gyration radius L_c around p_c (strictly O(3)-, E-scale-, and L-scale-equivariant)
    # so 10^5x intra-cluster stiffness contrast NEVER collapses L_c and blows up lever arms (mid - p_c) / L_c!
    ones64 = torch.ones(n_fine, dtype=torch.float64, device=device)
    cnt64 = torch.zeros(n_coarse, dtype=torch.float64, device=device)
    cnt64.index_add_(0, f2c, ones64)
    rad_sq_c = torch.zeros(n_coarse, dtype=torch.float64, device=device)
    rad_sq_c.index_add_(0, f2c, r_sq_total)
    rad_sq_c = rad_sq_c / cnt64.clamp_min(1.0)

    scene_rad_sq = (pos_rel0 * pos_rel0).sum(dim=-1).mean()
    if prev.coarse_radius is not None:
        scene_rad_sq = scene_rad_sq + (prev.coarse_radius.to(torch.float64) ** 2).mean()
    has_spread = rad_sq_c > (1e-12 * scene_rad_sq.clamp_min(1e-30))
    L_c64 = torch.where(has_spread, torch.sqrt(rad_sq_c.clamp_min(1e-30)), torch.zeros_like(rad_sq_c))

    L_div64 = torch.where(has_spread, L_c64, torch.ones_like(L_c64))
    r_scaled = torch.where(
        has_spread[f2c].unsqueeze(-1),
        r_rel64 / L_div64[f2c].unsqueeze(-1),
        torch.zeros_like(r_rel64),
    ).to(dtype)
    p_c = p_c64.to(dtype)
    L_c = L_c64.to(dtype)
    L_div = L_div64.to(dtype)

    eye3 = torch.eye(3, dtype=dtype, device=device)
    e0_outer = torch.zeros((3, 3), dtype=dtype, device=device)
    e0_outer[0, 0] = 1.0
    neg_skew_r = -skew(r_scaled)

    kind_f = kind_c[f2c]
    is_polar = (kind_f == FIBER_DEFORMABLE) | (kind_f == FIBER_RIGID_LIN)
    is_6dof = kind_f == FIBER_RIGID_6DOF
    is_axial = (kind_f == FIBER_RIGID_ANG) | (kind_f == FIBER_ROD_FRAME)
    is_scalar = kind_f == FIBER_SCALAR_FIELD

    eye3_b = eye3.unsqueeze(0)
    e0_b = e0_outer.unsqueeze(0)
    z3_b = torch.zeros((n_fine, 3, 3), dtype=dtype, device=device)

    if d_fine == 3:
        left = torch.where(
            is_polar[:, None, None],
            eye3_b,
            torch.where(is_scalar[:, None, None], e0_b, z3_b),
        )
        right = torch.where(
            is_polar[:, None, None],
            neg_skew_r,
            torch.where(is_axial[:, None, None], eye3_b, z3_b),
        )
        B = torch.cat([left, right], dim=-1)
    else:
        # Unified dimensionless Steiner transfer for BOTH Level-0 Steiner-scaled 6-DOF (prev_L = r_gyr)
        # and coarse Level l >= 1 (prev_L = L_l), with prev_L = 0 on Level-0 pure polar stalks!
        is_kin6 = is_polar | is_6dof
        prev_L = (
            prev.coarse_radius
            if prev.coarse_radius is not None
            else torch.zeros(n_fine, dtype=dtype, device=device)
        )
        parent_spread = has_spread[f2c]
        l_ratio = torch.where(
            parent_spread,
            prev_L / L_div[f2c],
            torch.zeros_like(prev_L),
        )
        b00 = torch.where(
            is_kin6[:, None, None],
            eye3_b,
            torch.where(is_scalar[:, None, None], e0_b, z3_b),
        )
        b01 = torch.where(is_kin6[:, None, None], neg_skew_r, z3_b)
        b11 = torch.where(
            is_kin6[:, None, None],
            l_ratio[:, None, None] * eye3_b,
            torch.where(is_axial[:, None, None], eye3_b, z3_b),
        )
        B = torch.cat(
            [torch.cat([b00, b01], dim=-1), torch.cat([z3_b, b11], dim=-1)],
            dim=-2,
        )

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
    P_active_c: Optional[Tensor] = None,
    free_mask_c: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Build exact kinematic 6x6 Cellular Sheaf restriction maps `(J_src, J_dst)` on coarse edges.

    Handles polar deformable aggregates, native 6-DOF rigid aggregates (`FIBER_RIGID_6DOF`),
    axial stalks, Grade-0 scalar fields, and Cross-Grade FSI interfaces with exact ker(delta) = se(3).
    For collinear rank-5 clusters (active rotational projector `P_rot = I - a a^T`) adjacent to full
    rank-6 clusters, projects the edge evaluation point onto the collinear axis `a` and restricts
    rotational matching to `P_rot`, simultaneously preserving exact `se(3)` rigid-body nullspace AND
    full transverse bending stiffness without dropping active rotational DOFs!
    """
    n_ce = int(ce_src.numel())
    device = ce_src.device
    dtype = p_c.dtype
    if n_ce == 0:
        z = torch.zeros((0, 6, 6), dtype=dtype, device=device)
        return z, z.clone()

    ku = kind_c[ce_src]
    kv = kind_c[ce_dst]
    u_pol = (ku == FIBER_DEFORMABLE) | (ku == FIBER_RIGID_LIN) | (ku == FIBER_RIGID_6DOF)
    v_pol = (kv == FIBER_DEFORMABLE) | (kv == FIBER_RIGID_LIN) | (kv == FIBER_RIGID_6DOF)
    u_ax = (ku == FIBER_RIGID_ANG) | (ku == FIBER_ROD_FRAME)
    v_ax = (kv == FIBER_RIGID_ANG) | (kv == FIBER_ROD_FRAME)
    u_sc = ku == FIBER_SCALAR_FIELD
    v_sc = kv == FIBER_SCALAR_FIELD

    eye3 = torch.eye(3, dtype=dtype, device=device)
    eye3_b = eye3.unsqueeze(0)
    e0_outer = torch.zeros((3, 3), dtype=dtype, device=device)
    e0_outer[0, 0] = 1.0
    e0_b = e0_outer.unsqueeze(0)
    z3_b = torch.zeros((n_ce, 3, 3), dtype=dtype, device=device)

    if P_active_c is not None and P_active_c.shape[-1] == 6:
        P_rot_all = P_active_c[:, 3:6, 3:6]
        rot_rank = torch.diagonal(P_rot_all, dim1=-2, dim2=-1).sum(dim=-1)
        is_free = free_mask_c if free_mask_c is not None else torch.ones_like(L_c, dtype=torch.bool)
        is_collinear = is_free & (L_c > 0.0) & (rot_rank > 1.5) & (rot_rank < 2.5)
        is_full6 = (~is_free) | (rot_rank >= 2.5)
    else:
        P_rot_all = eye3_b.expand(p_c.shape[0], 3, 3)
        is_collinear = torch.zeros_like(L_c, dtype=torch.bool)
        is_full6 = torch.ones_like(L_c, dtype=torch.bool)

    both_pol = u_pol & v_pol
    both_ax = u_ax & v_ax
    both_sc = u_sc & v_sc
    sc_to_pol = u_sc & v_pol
    pol_to_sc = u_pol & v_sc

    pu = p_c[ce_src]
    pv = p_c[ce_dst]
    Lu = L_c[ce_src]
    Lv = L_c[ce_dst]
    hu = Lu > 0.0
    hv = Lv > 0.0
    lu_safe = torch.where(hu, Lu, torch.ones_like(Lu))
    lv_safe = torch.where(hv, Lv, torch.ones_like(Lv))

    both_rot = both_pol & hu & hv
    u_sing_v_rot = both_pol & (~hu) & hv
    u_rot_v_sing = both_pol & hu & (~hv)

    l_bar = torch.sqrt((Lu * Lv).clamp_min(0.0))
    c_u_only = is_collinear[ce_src] & is_full6[ce_dst]
    c_v_only = is_full6[ce_src] & is_collinear[ce_dst]
    Pu = P_rot_all[ce_src]
    Pv = P_rot_all[ce_dst]
    q_u = pu + torch.bmm(eye3_b - Pu, (ce_mid - pu).unsqueeze(-1)).squeeze(-1)
    q_v = pv + torch.bmm(eye3_b - Pv, (ce_mid - pv).unsqueeze(-1)).squeeze(-1)
    q_pt = torch.where(
        c_v_only[:, None], q_v, torch.where(c_u_only[:, None], q_u, ce_mid)
    )
    P_rot_e = torch.where(
        c_v_only[:, None, None], Pv, torch.where(c_u_only[:, None, None], Pu, eye3_b)
    )

    ru_br = (q_pt - pu) / lu_safe.unsqueeze(-1)
    rv_br = (q_pt - pv) / lv_safe.unsqueeze(-1)
    ru_rs = (pv - pu) / lu_safe.unsqueeze(-1)
    rv_sr = (pu - pv) / lv_safe.unsqueeze(-1)

    ru_sc = torch.where(
        hu.unsqueeze(-1), (ce_mid - pu) / lu_safe.unsqueeze(-1), torch.zeros_like(ce_mid)
    )
    rv_sc = torch.where(
        hv.unsqueeze(-1), (ce_mid - pv) / lv_safe.unsqueeze(-1), torch.zeros_like(ce_mid)
    )

    # Row-0 outer blocks for cross-grade scalar <-> polar FSI interfaces
    n_pos = ce_dir
    n_neg = -ce_dir
    n_pos_mat = z3_b.clone()
    n_pos_mat[:, 0, :] = n_pos
    n_neg_mat = z3_b.clone()
    n_neg_mat[:, 0, :] = n_neg

    nc_dst_mat = z3_b.clone()
    nc_dst_mat[:, 0, :] = -torch.bmm(n_pos.unsqueeze(1), skew(rv_sc)).squeeze(1)
    nc_src_mat = z3_b.clone()
    nc_src_mat[:, 0, :] = -torch.bmm(n_neg.unsqueeze(1), skew(ru_sc)).squeeze(1)

    js_00 = torch.where(
        both_pol[:, None, None],
        eye3_b,
        torch.where(
            (both_sc | sc_to_pol)[:, None, None],
            e0_b,
            torch.where(pol_to_sc[:, None, None], n_neg_mat, z3_b),
        ),
    )
    js_01 = torch.where(
        both_rot[:, None, None],
        -skew(ru_br),
        torch.where(
            u_rot_v_sing[:, None, None],
            -skew(ru_rs),
            torch.where(pol_to_sc[:, None, None], nc_src_mat, z3_b),
        ),
    )
    js_11 = torch.where(
        both_rot[:, None, None],
        (rot_weight * (l_bar / lu_safe))[:, None, None] * P_rot_e,
        torch.where(both_ax[:, None, None], eye3_b, z3_b),
    )
    J_src = torch.cat(
        [torch.cat([js_00, js_01], dim=-1), torch.cat([z3_b, js_11], dim=-1)],
        dim=-2,
    )

    jd_00 = torch.where(
        both_pol[:, None, None],
        eye3_b,
        torch.where(
            (both_sc | pol_to_sc)[:, None, None],
            e0_b,
            torch.where(sc_to_pol[:, None, None], n_pos_mat, z3_b),
        ),
    )
    jd_01 = torch.where(
        both_rot[:, None, None],
        -skew(rv_br),
        torch.where(
            u_sing_v_rot[:, None, None],
            -skew(rv_sr),
            torch.where(sc_to_pol[:, None, None], nc_dst_mat, z3_b),
        ),
    )
    jd_11 = torch.where(
        both_rot[:, None, None],
        (rot_weight * (l_bar / lv_safe))[:, None, None] * P_rot_e,
        torch.where(both_ax[:, None, None], eye3_b, z3_b),
    )
    J_dst = torch.cat(
        [torch.cat([jd_00, jd_01], dim=-1), torch.cat([z3_b, jd_11], dim=-1)],
        dim=-2,
    )

    return J_src, J_dst


def _coarsen_level_with_f2c(
    prev: AmgLevel,
    f2c: Tensor,
    n_coarse: int,
    c_dof: int,
    is_from_level0: bool,
    eps: float = 1e-8,
    use_true_sheaf: bool = True,
    use_aniso_tensor_sheaf: bool = True,
    use_galerkin_coarse: bool = True,
    reuse_edge_cache: Optional[tuple] = None,
) -> AmgLevel:
    """Coarsen one `AmgLevel` given fixed aggregation `f2c` (shared by `build` and `refresh`).

    Track 12 — True Galerkin Coarse Diagonal + Continuum Length-Ratio Coarsening:
      1. Coarse edge rest length is updated to the true coarse center-to-center distance
         `ce_l = ||p_c[dst] - p_c[src]||` on spatial non-interface edges, and coarse edge
         stiffnesses are scaled by `len_ratio = clamp(fine_avg_l / ce_l, 0.1, 1.0)`
         (recovering exact continuum 1D/2D/3D finite-volume stiffness across all RG scales).
      2. When `use_galerkin_coarse=True`, cancels internal cluster edges by assembling the true
         Galerkin coarse diagonal `D_c^gal = P_act (D_mass_c + D_ext_c + K_deg_c^inter + 1e-4 D_sum) P_act`
         using the fine level's Anderson-Duffin capped tensors `prev.edge_W_tilde` projected via `B_i`.
         This eliminates the 4^L coarse amplification collapse while keeping exact active rank `P_act`.
    """
    assert prev.D_phys is not None and prev.D_sqrt is not None
    assert prev.fiber_kind is not None and prev.free_mask is not None and prev.stiff_ratio is not None
    device = prev.D_phys.device
    dtype = prev.D_phys.dtype
    abs_pinv_eps = min(eps, 1e-24)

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

    D_trace = torch.diagonal(prev.D_phys, dim1=-2, dim2=-1).sum(dim=-1)
    D_f_act = (
        torch.bmm(prev.P_active, torch.bmm(prev.D_phys, prev.P_active))
        if prev.P_active is not None
        else prev.D_phys
    )

    D_sum_sqrt: Optional[Tensor] = None
    D_sum_inv_sqrt: Optional[Tensor] = None
    if c_dof == 6 and prev.node_pos is not None:
        B_tr: Optional[Tensor]
        B_tr, p_c, L_c = _build_6dof_transfer_basis(
            prev, f2c, n_coarse, kind_c, is_from_level0=is_from_level0
        )
        Bt = B_tr.transpose(-1, -2)
        # Compute exact kinematic active subspace from dimensionless Gram G_kin = sum B_i^T P_act_f[i] B_i
        # in FP64 so 10^9x membrane-to-bending anisotropy NEVER annihilates soft out-of-plane DOFs!
        B64 = B_tr.to(torch.float64)
        Bt64 = B64.transpose(-1, -2)
        P_f64 = (
            prev.P_active.to(torch.float64)
            if prev.P_active is not None
            else torch.eye(prev.dof_dim, dtype=torch.float64, device=device)
            .unsqueeze(0)
            .expand(prev.num_nodes, -1, -1)
        )
        G_kin = torch.zeros((n_coarse, 6, 6), dtype=torch.float64, device=device)
        G_kin.index_add_(0, f2c, torch.bmm(Bt64, torch.bmm(P_f64, B64)))
        _, _, Pc_act64 = sym_pinv_sqrt(G_kin, rel_tol=1e-6, abs_eps=1e-12)
        Pc_act = Pc_act64.to(dtype) * free_mask_c.to(dtype).view(-1, 1, 1)

        D_sum64 = torch.zeros((n_coarse, 6, 6), dtype=torch.float64, device=device)
        D_sum64.index_add_(0, f2c, torch.bmm(Bt64, torch.bmm(D_f_act.to(torch.float64), B64)))
        Pc64_m = Pc_act.to(torch.float64)
        D_sum64 = torch.bmm(Pc64_m, torch.bmm(D_sum64, Pc64_m))
        D_sum64 = 0.5 * (D_sum64 + D_sum64.transpose(-1, -2))
        D_sum = D_sum64.to(dtype)
        if not use_galerkin_coarse:
            D_sum_sqrt64, D_sum_inv_sqrt64, _ = sym_pinv_sqrt(
                D_sum64, rel_tol=1e-12, abs_eps=min(abs_pinv_eps, 1e-30)
            )
            D_sum_sqrt = torch.bmm(Pc64_m, torch.bmm(D_sum_sqrt64, Pc64_m)).to(dtype)
            D_sum_inv_sqrt = torch.bmm(Pc64_m, torch.bmm(D_sum_inv_sqrt64, Pc64_m)).to(dtype)

        D_mass_c: Optional[Tensor] = None
        if prev.D_mass is not None:
            Dm_f_act = (
                torch.bmm(prev.P_active, torch.bmm(prev.D_mass, prev.P_active))
                if prev.P_active is not None
                else prev.D_mass
            )
            D_mass_c64 = torch.zeros((n_coarse, 6, 6), dtype=torch.float64, device=device)
            D_mass_c64.index_add_(0, f2c, torch.bmm(Bt64, torch.bmm(Dm_f_act.to(torch.float64), B64)))
            D_mass_c = D_mass_c64.to(dtype)

        D_ext_c: Optional[Tensor] = None
        if prev.D_ext is not None:
            De_f_act = (
                torch.bmm(prev.P_active, torch.bmm(prev.D_ext, prev.P_active))
                if prev.P_active is not None
                else prev.D_ext
            )
            D_ext_c64 = torch.zeros((n_coarse, 6, 6), dtype=torch.float64, device=device)
            D_ext_c64.index_add_(0, f2c, torch.bmm(Bt64, torch.bmm(De_f_act.to(torch.float64), B64)))
            D_ext_c = D_ext_c64.to(dtype)
    else:
        c_dof = 3
        B_tr = None
        Bt = None
        B64 = None
        Bt64 = None
        p_c = None
        L_c = None
        if prev.node_pos is not None:
            w_node = D_trace.clamp_min(1e-12)
            w_sum = torch.zeros(n_coarse, dtype=dtype, device=device)
            w_sum.index_add_(0, f2c, w_node)
            p_c = torch.zeros((n_coarse, 3), dtype=dtype, device=device)
            p_c.index_add_(0, f2c, w_node.unsqueeze(-1) * prev.node_pos)
            p_c = p_c / w_sum.clamp_min(1e-12).unsqueeze(-1)

        D_sum = torch.zeros((n_coarse, 3, 3), dtype=dtype, device=device)
        D_sum.index_add_(0, f2c, prev.D_phys)
        D_sum64 = D_sum.to(torch.float64)
        Pc_act = stalk_active_proj(kind_c, free_mask_c, dtype, dof_dim=3)
        Pc64_m = Pc_act.to(torch.float64)
        if not use_galerkin_coarse:
            D_sum_sqrt_raw, D_sum_inv_sqrt_raw = sym_sqrt_and_inv_sqrt(D_sum, eps=eps)
            D_sum_sqrt = torch.bmm(Pc_act, torch.bmm(D_sum_sqrt_raw, Pc_act))
            D_sum_inv_sqrt = torch.bmm(Pc_act, torch.bmm(D_sum_inv_sqrt_raw, Pc_act))

        D_mass_c = None
        if prev.D_mass is not None:
            D_mass_c = torch.zeros((n_coarse, 3, 3), dtype=dtype, device=device)
            D_mass_c.index_add_(0, f2c, prev.D_mass)

        D_ext_c = None
        if prev.D_ext is not None:
            D_ext_c = torch.zeros((n_coarse, 3, 3), dtype=dtype, device=device)
            D_ext_c.index_add_(0, f2c, prev.D_ext)

    # Coarsen inter-cluster edges with exact Galerkin edge-tensor projection.
    # Reuse cached (inter_idx, intra_idx, inv, ce_src, ce_dst, flipped_sign) on refresh_amg_metrics
    # when fine edge topology tensor identity is unchanged (zero torch.unique / nonzero syncs!).
    if (
        reuse_edge_cache is not None
        and reuse_edge_cache[0] is prev.edges.src
        and reuse_edge_cache[1] is prev.edges.dst
    ):
        (
            _,
            _,
            inter_idx,
            intra_idx,
            flipped_sign,
            inv,
            ce_src,
            ce_dst,
            n_ce,
        ) = reuse_edge_cache
        edge_cache = reuse_edge_cache
    else:
        c_src_all = f2c[prev.edges.src]
        c_dst_all = f2c[prev.edges.dst]
        inter_mask = c_src_all != c_dst_all
        inter_idx = torch.nonzero(inter_mask, as_tuple=False).squeeze(-1)
        intra_idx = torch.nonzero(~inter_mask, as_tuple=False).squeeze(-1)
        if inter_idx.numel() > 0:
            c_src_i = c_src_all[inter_idx]
            c_dst_i = c_dst_all[inter_idx]
            u = torch.minimum(c_src_i, c_dst_i)
            v = torch.maximum(c_src_i, c_dst_i)
            flipped_sign = (1.0 - 2.0 * (c_src_i > c_dst_i).to(dtype)).unsqueeze(-1)
            keys = u * n_coarse + v
            uniq_keys, inv = torch.unique(keys, return_inverse=True)
            n_ce = int(uniq_keys.numel())
            ce_src = torch.div(uniq_keys, n_coarse, rounding_mode="floor")
            ce_dst = uniq_keys - ce_src * n_coarse
        else:
            flipped_sign = None
            inv = None
            ce_src = None
            ce_dst = None
            n_ce = 0
        edge_cache = (
            prev.edges.src,
            prev.edges.dst,
            inter_idx,
            intra_idx,
            flipped_sign,
            inv,
            ce_src,
            ce_dst,
            n_ce,
        )

    K_deg_c_inter64 = torch.zeros((n_coarse, c_dof, c_dof), dtype=torch.float64, device=device)
    precomputed_W_gal: Optional[Tensor] = None
    W_gal_src_all = prev.edge_W_hat if prev.edge_W_hat is not None else prev.edge_W_tilde
    prev_use_j_all = (
        use_true_sheaf
        and (prev.edges.J_src is not None)
        and (prev.edges.J_dst is not None)
    )

    # Exact intra-cluster Galerkin self-energy D_intra[c] = sum_{e=(u,v): c(u)=c(v)=c}
    # (J_u B_u - J_v B_v)^T W_e (J_u B_u - J_v B_v).
    # Identically zero on SE(3)-invariant bars/Timoshenko beams (ker(delta) = se(3)), and exact
    # coarse rotational energy on isotropic DEC/FEM meshes (eliminating k=1e5 rotational overshoot!).
    if (
        use_galerkin_coarse
        and c_dof == 6
        and B64 is not None
        and W_gal_src_all is not None
        and intra_idx.numel() > 0
    ):
        u_in = prev.edges.src[intra_idx]
        v_in = prev.edges.dst[intra_idx]
        c_in = f2c[u_in]
        W_in64 = W_gal_src_all[intra_idx].to(torch.float64)
        if prev_use_j_all:
            assert prev.edges.J_src is not None and prev.edges.J_dst is not None
            G_in = torch.bmm(prev.edges.J_src[intra_idx].to(torch.float64), B64[u_in]) - torch.bmm(
                prev.edges.J_dst[intra_idx].to(torch.float64), B64[v_in]
            )
        else:
            G_in = B64[u_in] - B64[v_in]
        K_intra64 = torch.bmm(G_in.transpose(-1, -2), torch.bmm(W_in64, G_in))
        K_intra64 = 0.5 * (K_intra64 + K_intra64.transpose(-1, -2))
        D_intra64 = torch.zeros((n_coarse, 6, 6), dtype=torch.float64, device=device)
        D_intra64.index_add_(0, c_in, K_intra64)
        D_intra64 = torch.bmm(Pc64_m, torch.bmm(D_intra64, Pc64_m))
        D_intra64 = 0.5 * (D_intra64 + D_intra64.transpose(-1, -2))
        if (D_mass_c is not None) or (D_ext_c is not None) or bool((D_intra64.abs() > 1e-18).any().item()):
            if D_ext_c is None:
                D_ext_c = D_intra64.to(dtype)
            else:
                D_ext_c = (D_ext_c.to(torch.float64) + D_intra64).to(dtype)

    if n_ce == 0:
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
        assert flipped_sign is not None and inv is not None and ce_src is not None and ce_dst is not None
        k_e = prev.edges.stiffness[inter_idx]
        l_e = prev.edges.rest_len[inter_idx]
        d_e = prev.edges.edge_dir[inter_idx] * flipped_sign
        s_e = prev.edges.strain[inter_idx]
        ek_e = prev.edges.edge_kind[inter_idx]
        iso_e = (
            prev.edges.iso_ratio[inter_idx]
            if prev.edges.iso_ratio is not None
            else torch.full_like(k_e, 0.5)
        )
        k_rot_e = (
            prev.edges.stiffness_rot[inter_idx]
            if prev.edges.stiffness_rot is not None
            else torch.zeros_like(k_e)
        )
        aniso_e = (
            prev.edges.edge_aniso[inter_idx]
            if prev.edges.edge_aniso is not None
            else torch.zeros_like(k_e)
        )

        ce_k_raw = torch.zeros(n_ce, dtype=dtype, device=device)
        ce_k_raw.index_add_(0, inv, k_e)
        w_norm = ce_k_raw.clamp_min(1e-12)

        ce_k_rot_raw = torch.zeros(n_ce, dtype=dtype, device=device)
        ce_k_rot_raw.index_add_(0, inv, k_rot_e)

        fine_avg_l = torch.zeros(n_ce, dtype=dtype, device=device)
        fine_avg_l.index_add_(0, inv, k_e * l_e)
        fine_avg_l = fine_avg_l / w_norm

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

        if p_c is not None:
            dist_c = torch.linalg.norm(p_c[ce_dst] - p_c[ce_src], dim=-1)
            is_spatial = (
                (dist_c > 1e-6 * fine_avg_l.clamp_min(1e-8))
                & (ce_kind != EDGE_FSI_COUPLE)
                & (ce_kind != EDGE_CONTACT)
            )
            ce_l = torch.where(is_spatial, dist_c, fine_avg_l)
        else:
            ce_l = fine_avg_l

        ce_k = ce_k_raw
        ce_k_rot = ce_k_rot_raw

        # Accumulate inter-cluster Galerkin diagonal when legacy non-anisotropic sheaf is selected
        # (when use_aniso_tensor_sheaf=True, K_deg_c_inter64 is overwritten directly from W_gal_c64 below).
        W_gal_src = W_gal_src_all
        u_f = prev.edges.src[inter_idx]
        v_f = prev.edges.dst[inter_idx]
        prev_use_j = prev_use_j_all
        if use_galerkin_coarse and (not use_aniso_tensor_sheaf) and W_gal_src is not None:
            W_i64 = W_gal_src[inter_idx].to(torch.float64)
            if prev_use_j:
                assert prev.edges.J_src is not None and prev.edges.J_dst is not None
                J_uf64 = prev.edges.J_src[inter_idx].to(torch.float64)
                J_vf64 = prev.edges.J_dst[inter_idx].to(torch.float64)
                K_u_f = torch.bmm(J_uf64.transpose(-1, -2), torch.bmm(W_i64, J_uf64))
                K_v_f = torch.bmm(J_vf64.transpose(-1, -2), torch.bmm(W_i64, J_vf64))
            else:
                K_u_f = W_i64
                K_v_f = W_i64
            if B64 is not None and Bt64 is not None:
                K_u_c = torch.bmm(Bt64[u_f], torch.bmm(K_u_f, B64[u_f]))
                K_v_c = torch.bmm(Bt64[v_f], torch.bmm(K_v_f, B64[v_f]))
            else:
                K_u_c = K_u_f
                K_v_c = K_v_f
            K_deg_c_inter64.index_add_(0, f2c[u_f], K_u_c)
            K_deg_c_inter64.index_add_(0, f2c[v_f], K_v_c)

        J_src_c: Optional[Tensor] = None
        J_dst_c: Optional[Tensor] = None
        ce_mid: Optional[Tensor] = None
        mid64: Optional[Tensor] = None
        ce_mid64: Optional[Tensor] = None
        if (
            c_dof == 6
            and use_true_sheaf
            and prev.node_pos is not None
            and p_c is not None
            and L_c is not None
        ):
            mid_f = (
                prev.edges.edge_mid[inter_idx]
                if prev.edges.edge_mid is not None
                else 0.5 * (prev.node_pos[u_f] + prev.node_pos[v_f])
            )
            mid64 = mid_f.to(torch.float64)
            m_org = mid64.mean(dim=0, keepdim=True)
            # Weight interface centroid by fine W_hat trace when available (exact Steiner centroid!)
            if W_gal_src is not None:
                w_mid64 = (
                    torch.diagonal(W_gal_src[inter_idx][:, :3, :3].to(torch.float64), dim1=-2, dim2=-1)
                    .sum(dim=-1)
                    .clamp_min(1e-30)
                )
            else:
                w_mid64 = k_e.to(torch.float64).clamp_min(1e-30)
            w64_e = torch.zeros(n_ce, dtype=torch.float64, device=device)
            w64_e.index_add_(0, inv, w_mid64)
            ce_mid_rel = torch.zeros((n_ce, 3), dtype=torch.float64, device=device)
            ce_mid_rel.index_add_(0, inv, w_mid64.unsqueeze(-1) * (mid64 - m_org))
            ce_mid64 = ce_mid_rel / w64_e.clamp_min(1e-30).unsqueeze(-1) + m_org
            ce_mid = ce_mid64.to(dtype)
            J_src_c, J_dst_c = _build_coarse_6dof_edge_maps(
                ce_src,
                ce_dst,
                ce_mid,
                ce_dir,
                p_c,
                L_c,
                kind_c,
                P_active_c=Pc_act,
                free_mask_c=free_mask_c,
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

        # Track 12: Assemble exact Galerkin coarse edge tensors (translational sum + inherited
        # rotational stiffness + Steiner second-moment interface bending tensor) from prev.edge_W_hat,
        # and set K_deg_c_inter64 to the EXACT block diagonal of the coarse sheaf operator
        # sum_E J_c^T W_gal_c J_c so G_q == Phi_c <= P_active (inv_rho == 1.000 on all 6 DOFs)!
        if use_galerkin_coarse and use_aniso_tensor_sheaf and W_gal_src is not None:
            W_i64 = W_gal_src[inter_idx].to(torch.float64)
            d_e_f = int(W_i64.shape[-1])
            W_gal_c64 = torch.zeros((n_ce, c_dof, c_dof), dtype=torch.float64, device=device)
            if c_dof == 3:
                W_gal_c64.index_add_(0, inv, W_i64[:, :3, :3])
            else:
                ku_f = prev.fiber_kind[u_f]
                kv_f = prev.fiber_kind[v_f]
                both_ax_i = (
                    ((ku_f == FIBER_RIGID_ANG) | (ku_f == FIBER_ROD_FRAME))
                    & ((kv_f == FIBER_RIGID_ANG) | (kv_f == FIBER_ROD_FRAME))
                )
                non_ax_i = ~both_ax_i
                non_ax_f = non_ax_i.to(torch.float64)[:, None, None]
                both_ax_f = both_ax_i.to(torch.float64)[:, None, None]
                W_gal_c64[:, :3, :3].index_add_(0, inv, non_ax_f * W_i64[:, :3, :3])
                W_ax_src = W_i64 if d_e_f == 3 else W_i64[:, 3:6, 3:6]
                W_gal_c64[:, 3:6, 3:6].index_add_(0, inv, both_ax_f * W_ax_src)
                if J_src_c is not None and J_dst_c is not None and L_c is not None:
                    J_ur_c = J_src_c[:, 3:6, 3:6].to(torch.float64)
                    J_vr_c = J_dst_c[:, 3:6, 3:6].to(torch.float64)
                    tr_ur = torch.diagonal(J_ur_c, dim1=-2, dim2=-1).sum(dim=-1)
                    tr_vr = torch.diagonal(J_vr_c, dim1=-2, dim2=-1).sum(dim=-1)
                    s_uc_ce = torch.where(
                        tr_ur > 1e-12,
                        (J_ur_c * J_ur_c).sum(dim=(-1, -2)) / tr_ur.clamp_min(1e-12),
                        torch.zeros_like(tr_ur),
                    )
                    s_vc_ce = torch.where(
                        tr_vr > 1e-12,
                        (J_vr_c * J_vr_c).sum(dim=(-1, -2)) / tr_vr.clamp_min(1e-12),
                        torch.zeros_like(tr_vr),
                    )
                    s_uc_all = s_uc_ce[inv]
                    s_vc_all = s_vc_ce[inv]
                    pol_rot = non_ax_i & (s_uc_all > 1e-8) & (s_vc_all > 1e-8)
                    pol_rot_f = pol_rot.to(torch.float64)
                    s_uc_safe = torch.where(pol_rot, s_uc_all, torch.ones_like(s_uc_all))
                    s_vc_safe = torch.where(pol_rot, s_vc_all, torch.ones_like(s_vc_all))
                    if d_e_f == 6 and B64 is not None:
                        if prev_use_j:
                            assert prev.edges.J_src is not None and prev.edges.J_dst is not None
                            J_uf_r = prev.edges.J_src[inter_idx][:, 3:6, 3:6].to(torch.float64)
                            J_vf_r = prev.edges.J_dst[inter_idx][:, 3:6, 3:6].to(torch.float64)
                            tr_uf = torch.diagonal(J_uf_r, dim1=-2, dim2=-1).sum(dim=-1)
                            tr_vf = torch.diagonal(J_vf_r, dim1=-2, dim2=-1).sum(dim=-1)
                            ju_sc = torch.where(
                                tr_uf > 1e-12,
                                (J_uf_r * J_uf_r).sum(dim=(-1, -2)) / tr_uf.clamp_min(1e-12),
                                torch.zeros_like(tr_uf),
                            )
                            jv_sc = torch.where(
                                tr_vf > 1e-12,
                                (J_vf_r * J_vf_r).sum(dim=(-1, -2)) / tr_vf.clamp_min(1e-12),
                                torch.zeros_like(tr_vf),
                            )
                            s_uf = (ju_sc * B64[u_f, 3, 3]).abs()
                            s_vf = (jv_sc * B64[v_f, 3, 3]).abs()
                        else:
                            s_uf = B64[u_f, 3, 3].abs()
                            s_vf = B64[v_f, 3, 3].abs()
                        rot_sc = (0.5 * ((s_uf / s_uc_safe) ** 2 + (s_vf / s_vc_safe) ** 2)).clamp(0.0, 4.0) * pol_rot_f
                        W_gal_c64[:, 3:6, 3:6].index_add_(
                            0, inv, rot_sc[:, None, None] * W_i64[:, 3:6, 3:6]
                        )
                    if mid64 is not None and ce_mid64 is not None:
                        l_eff = (
                            L_c[ce_src[inv]].to(torch.float64) * s_uc_safe
                        ).clamp_min(1e-12)
                        dr_e = (mid64 - ce_mid64[inv]) / l_eff.unsqueeze(-1)
                        S_dr = skew(dr_e)
                        W_st = torch.bmm(
                            S_dr.transpose(-1, -2),
                            torch.bmm(W_i64[:, :3, :3], S_dr),
                        ) * pol_rot_f[:, None, None]
                        W_gal_c64[:, 3:6, 3:6].index_add_(0, inv, W_st)
            W_gal_c64 = 0.5 * (W_gal_c64 + W_gal_c64.transpose(-1, -2))
            precomputed_W_gal = W_gal_c64.to(dtype)

            # Exact coarse sheaf diagonal sum_E J_c^T W_gal_c J_c (matches A_c identically on all 6 DOFs!)
            K_deg_c_inter64.zero_()
            if J_src_c is not None and J_dst_c is not None:
                J_sc64 = J_src_c.to(torch.float64)
                J_dc64 = J_dst_c.to(torch.float64)
                K_u_s = torch.bmm(J_sc64.transpose(-1, -2), torch.bmm(W_gal_c64, J_sc64))
                K_v_s = torch.bmm(J_dc64.transpose(-1, -2), torch.bmm(W_gal_c64, J_dc64))
            else:
                K_u_s = W_gal_c64
                K_v_s = W_gal_c64
            K_deg_c_inter64.index_add_(0, ce_src, K_u_s)
            K_deg_c_inter64.index_add_(0, ce_dst, K_v_s)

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

    # Assemble coarse physical metric D_coarse (True Galerkin D_c^gal vs legacy D_sum ablation)
    diag_scalar = prev.is_all_scalar and (c_dof == 3)
    if use_galerkin_coarse:
        D_gal64 = K_deg_c_inter64 + 1e-8 * D_sum64
        if D_mass_c is not None:
            D_gal64 = D_gal64 + D_mass_c.to(torch.float64)
        if D_ext_c is not None:
            D_gal64 = D_gal64 + D_ext_c.to(torch.float64)
        D_gal64 = torch.bmm(Pc64_m, torch.bmm(D_gal64, Pc64_m))
        D_gal64 = 0.5 * (D_gal64 + D_gal64.transpose(-1, -2))
        D_coarse = D_gal64.to(dtype)
        if diag_scalar:
            diag = torch.diagonal(D_gal64, dim1=-2, dim2=-1)
            abs_thr = min(abs_pinv_eps, 1e-30)
            lam_max = diag.amax(dim=-1, keepdim=True).clamp_min(abs_thr)
            act = diag > (1e-12 * lam_max).clamp_min(abs_thr)
            safe = torch.where(act, diag.clamp_min(abs_thr), torch.ones_like(diag))
            p_d = torch.diagonal(Pc64_m, dim1=-2, dim2=-1)
            Dc_sqrt = torch.diag_embed(torch.where(act, torch.sqrt(safe), torch.zeros_like(diag)) * p_d).to(dtype)
            Dc_inv_sqrt = torch.diag_embed(torch.where(act, 1.0 / torch.sqrt(safe), torch.zeros_like(diag)) * p_d).to(dtype)
        else:
            Dc_sqrt64, Dc_inv_sqrt64, _ = sym_pinv_sqrt(
                D_gal64, rel_tol=1e-12, abs_eps=min(abs_pinv_eps, 1e-30)
            )
            Dc_sqrt = torch.bmm(Pc64_m, torch.bmm(Dc_sqrt64, Pc64_m)).to(dtype)
            Dc_inv_sqrt = torch.bmm(Pc64_m, torch.bmm(Dc_inv_sqrt64, Pc64_m)).to(dtype)
    else:
        assert D_sum_sqrt is not None and D_sum_inv_sqrt is not None
        D_coarse = D_sum
        Dc_sqrt = D_sum_sqrt
        Dc_inv_sqrt = D_sum_inv_sqrt

    Mc_tilde, Phic, Phic_sqrt, Phic_inv_safe, Qc_inv_sqrt, Phic_is_cap = _compute_mass_and_phi_blocks(
        Dc_inv_sqrt, _combine_nodal_metric(D_mass_c, D_ext_c), Pc_act, diagonal_only=diag_scalar
    )
    if use_galerkin_coarse:
        tr_m = torch.diagonal(Mc_tilde, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(0.0)
        tr_p = torch.diagonal(Pc_act, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-8)
        stiff_c = (1.0 - tr_m / tr_p).clamp(0.0, 1.0)

    if B_tr is not None and Bt is not None:
        R_blocks = torch.bmm(Dc_inv_sqrt[f2c], torch.bmm(Bt, prev.D_sqrt))
    else:
        R_blocks = torch.bmm(Dc_inv_sqrt[f2c], prev.D_sqrt)

    zm_c: Optional[Tensor] = None
    if prev.nullspace_zero_mean is not None:
        zm_cnt = torch.zeros(n_coarse, dtype=dtype, device=device)
        zm_cnt.index_add_(0, f2c, prev.nullspace_zero_mean.to(dtype))
        zm_c = (zm_cnt >= counts - 0.5) & (counts > 0.5)

    lvl = AmgLevel(
        num_nodes=n_coarse,
        edges=coarse_edges,
        dof_dim=c_dof,
        fine_to_coarse=f2c,
        D_phys=D_coarse,
        D_mass=D_mass_c,
        D_ext=D_ext_c,
        D_sum=D_sum,
        D_sqrt=Dc_sqrt,
        D_inv_sqrt=Dc_inv_sqrt,
        P_active=Pc_act,
        M_tilde=Mc_tilde,
        Phi_blocks=Phic,
        Phi_sqrt=Phic_sqrt,
        Phi_inv_safe=Phic_inv_safe,
        Q_inv_sqrt=Qc_inv_sqrt,
        R_blocks=R_blocks,
        B_transfer=B_tr,
        node_pos=p_c,
        coarse_radius=L_c,
        fiber_kind=kind_c,
        stiff_ratio=stiff_c,
        free_mask=free_mask_c,
        nullspace_zero_mean=zm_c,
        Phi_inv_sqrt_capped=Phic_is_cap,
        _coarse_edge_cache=edge_cache,
        is_all_scalar=diag_scalar,
    )
    compute_anisotropic_sheaf_edge_tensors(
        lvl,
        use_true_sheaf=use_true_sheaf,
        use_aniso_tensor_sheaf=use_aniso_tensor_sheaf,
        precomputed_W_tilde=precomputed_W_gal,
    )
    return lvl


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
    use_aniso_tensor_sheaf: bool = True,
    use_galerkin_coarse: bool = True,
) -> AmgHierarchy:
    """Build an Adaptive-RG Galerkin multi-level Graded SE(3)-Gauge SA-AMG hierarchy.

    - Track 7A (`use_native_6dof_gauge=True`): fuses coupled `(lin, ang)` rigid pairs into native
      Level-0 `FIBER_RIGID_6DOF` SE(3) gauge stalks carrying exact `D_rigid6` whitening and exact
      lever-arm `(J_src, J_dst)` restriction maps.
    - Track 8 (`adaptive_levels=True`): coarsens recursively up to `max_levels` until
      `num_nodes <= min_coarse_nodes`, maintaining O(N) mesh-independence from N = 10^2 to 10^6+.
    - Track 11 (`use_aniso_tensor_sheaf=True`): precomputes Anderson-Duffin compliance-capped
      anisotropic edge tensors `W_tilde` and `W_hat^{1/2}` (eliminating 10^5x cloth collapse and
      aligning AMG aggregates along material/density discontinuities).
    - Track 12 (`use_galerkin_coarse=True`): computes True Galerkin coarse diagonal `D_c^gal` and
      continuum length-ratio stiffness coarsening across all RG levels.
    """
    if use_native_6dof_gauge:
        work_graph, gauge_map = fuse_rigid_pairs_to_6dof_gauge(graph, use_true_sheaf=use_true_sheaf)
    else:
        work_graph, gauge_map = graph, None

    d0 = work_graph.dof_dim
    # Evaluate graph-level scalar/anisotropy flags ONCE via a single packed sync so pure scalar
    # domains bypass 3x3 eigensolvers & Schatten loops right from Level 0!
    dev0 = work_graph.D_phys.device
    zero_i = torch.zeros((), dtype=torch.long, device=dev0)
    e0 = work_graph.edges
    if e0.num_edges > 0:
        is_sc0 = (work_graph.fiber_kind[e0.src] == FIBER_SCALAR_FIELD) | (
            work_graph.fiber_kind[e0.dst] == FIBER_SCALAR_FIELD
        )
        sp0 = (
            (~is_sc0)
            & (e0.edge_kind != EDGE_SCALAR_FLUX)
            & (e0.edge_kind != EDGE_ACOUSTIC_FLUX)
            & (e0.edge_kind != EDGE_FSI_COUPLE)
        )
        has_aniso_edges_t = (
            sp0.any() if e0.iso_ratio is None else (sp0 & (e0.iso_ratio < 0.95)).any()
        ).to(torch.long)
    else:
        has_aniso_edges_t = zero_i

    has_rot_stalk_t = (
        (work_graph.fiber_kind == FIBER_RIGID_6DOF)
        | (work_graph.fiber_kind == FIBER_RIGID_ANG)
        | (work_graph.fiber_kind == FIBER_ROD_FRAME)
    ).any().to(torch.long)
    all_scalar_t = (work_graph.fiber_kind == FIBER_SCALAR_FIELD).all().to(torch.long)
    n_free0_t = work_graph.free_mask.sum().to(torch.long)
    has_d_ext_t = (
        (work_graph.D_ext > 0).any().to(torch.long)
        if work_graph.D_ext is not None
        else zero_i
    )
    if d0 == 3:
        free_ns = work_graph.free_mask & (work_graph.fiber_kind != FIBER_SCALAR_FIELD)
        D_all = work_graph.D_phys
        tr3 = (D_all[:, 0, 0] + D_all[:, 1, 1] + D_all[:, 2, 2]) / 3.0
        frob2 = (D_all * D_all).sum(dim=(-2, -1))
        dev2 = (frob2 - 3.0 * tr3 * tr3).clamp_min(0.0)
        has_aniso_diag_t = (free_ns & (frob2 > 1e-24) & (dev2 > 0.01 * frob2)).any().to(torch.long)
    else:
        has_aniso_diag_t = zero_i

    (
        has_aniso_edges_i,
        has_rot_stalk_i,
        all_scalar_i,
        n_free0,
        has_d_ext_i,
        has_aniso_diag_i,
    ) = torch.stack(
        [
            has_aniso_edges_t,
            has_rot_stalk_t,
            all_scalar_t,
            n_free0_t,
            has_d_ext_t,
            has_aniso_diag_t,
        ]
    ).tolist()
    all_scalar = bool(all_scalar_i) and (d0 == 3)

    D_sqrt0, D_inv_sqrt0, _, _ = work_graph.whiten_blocks(eps=eps, diagonal_only=all_scalar)
    P_act0 = stalk_active_proj(
        work_graph.fiber_kind,
        work_graph.free_mask,
        work_graph.D_phys.dtype,
        dof_dim=d0,
        lane_free_mask=work_graph.lane_free_mask,
    )
    M_tilde0, Phi0, Phi_sqrt0, Phi_inv0, Q_inv_sqrt0, Phi_is_cap0 = _compute_mass_and_phi_blocks(
        D_inv_sqrt0,
        _combine_nodal_metric(work_graph.D_mass, work_graph.D_ext),
        P_act0,
        diagonal_only=all_scalar,
    )
    lvl0 = AmgLevel(
        num_nodes=work_graph.num_nodes,
        edges=work_graph.edges,
        dof_dim=d0,
        fine_to_coarse=None,
        D_phys=work_graph.D_phys,
        D_mass=work_graph.D_mass,
        D_ext=work_graph.D_ext,
        D_sum=work_graph.D_phys,
        D_sqrt=D_sqrt0,
        D_inv_sqrt=D_inv_sqrt0,
        P_active=P_act0,
        M_tilde=M_tilde0,
        Phi_blocks=Phi0,
        Phi_sqrt=Phi_sqrt0,
        Phi_inv_safe=Phi_inv0,
        Q_inv_sqrt=Q_inv_sqrt0,
        R_blocks=None,
        B_transfer=None,
        node_pos=work_graph.node_pos,
        coarse_radius=work_graph.node_radius,
        fiber_kind=work_graph.fiber_kind,
        stiff_ratio=work_graph.stiff_ratio,
        free_mask=work_graph.free_mask,
        lane_free_mask=work_graph.lane_free_mask,
        nullspace_zero_mean=work_graph.nullspace_zero_mean,
        Phi_inv_sqrt_capped=Phi_is_cap0,
        is_all_scalar=all_scalar,
    )
    compute_anisotropic_sheaf_edge_tensors(
        lvl0,
        use_true_sheaf=use_true_sheaf,
        use_aniso_tensor_sheaf=use_aniso_tensor_sheaf,
    )
    levels: list[AmgLevel] = [lvl0]

    # Near-Nullspace Fiber Selection: pure isotropic 3-DOF Laplacians (iso_ratio >= 0.95, e.g.
    # scalar Poisson fluid and linearized DEC cotangent cloth) have 3-DOF R^3 constant translation
    # near-nullspace (NOT 6-DOF SE(3) rigid rotations). Only lift 3-DOF -> 6-DOF coarse stalks when
    # anisotropic elastic edges (iso_ratio < 0.95) or rotational/rigid stalks exist.
    needs_6dof_coarse = (not all_scalar) and (
        bool(has_aniso_edges_i)
        or bool(has_aniso_diag_i)
        or bool(has_rot_stalk_i)
        or bool(has_d_ext_i)
        or (n_free0 > 200)
    )
    do_6dof = (use_6dof_coarse and (work_graph.node_pos is not None) and needs_6dof_coarse) or (d0 == 6)
    target_levels = max(1, max_levels if adaptive_levels else num_levels)

    n_free_prev = int(n_free0)
    for lvl_step in range(1, target_levels):
        prev = levels[-1]
        assert prev.D_phys is not None and prev.D_sqrt is not None
        assert prev.fiber_kind is not None and prev.free_mask is not None and prev.stiff_ratio is not None
        if n_free_prev <= min_coarse_nodes or prev.edges.num_edges == 0:
            break

        D_trace = torch.diagonal(prev.D_phys, dim1=-2, dim2=-1).sum(dim=-1)
        f2c = _strength_of_connection_aggregate(
            prev.num_nodes,
            prev.edges,
            D_trace,
            prev.fiber_kind,
            prev.free_mask,
            max_cluster_size=max_cluster_size,
            parallel=parallel_agg,
            D_inv_sqrt=prev.D_inv_sqrt if use_aniso_tensor_sheaf else None,
            edge_W_tilde=prev.edge_W_tilde if use_aniso_tensor_sheaf else None,
            use_true_sheaf=use_true_sheaf,
        )
        n_coarse = int(f2c.max().item()) + 1
        free_c_chk = torch.zeros(n_coarse, dtype=torch.float32, device=prev.D_phys.device)
        free_c_chk.index_add_(0, f2c, prev.free_mask.to(torch.float32))
        n_free_coarse = int((free_c_chk > 0.5).sum().item())
        if n_free_coarse >= max(int(n_free_prev * 0.85), 1) and n_free_coarse == n_free_prev:
            break
        if n_free_coarse >= int(n_free_prev * 0.90) and n_free_prev > min_coarse_nodes:
            break

        c_dof = 6 if (do_6dof and prev.node_pos is not None) else 3
        lvl_next = _coarsen_level_with_f2c(
            prev=prev,
            f2c=f2c,
            n_coarse=n_coarse,
            c_dof=c_dof,
            is_from_level0=(lvl_step == 1),
            eps=eps,
            use_true_sheaf=use_true_sheaf,
            use_aniso_tensor_sheaf=use_aniso_tensor_sheaf,
            use_galerkin_coarse=use_galerkin_coarse,
        )
        levels.append(lvl_next)
        n_free_prev = n_free_coarse

    return AmgHierarchy(
        levels=levels,
        gauge_map=gauge_map,
        use_true_sheaf=use_true_sheaf,
        use_aniso_tensor_sheaf=use_aniso_tensor_sheaf,
        use_galerkin_coarse=use_galerkin_coarse,
    )


def restrict_vec(vec_fine: Tensor, level_coarse: AmgLevel) -> Tensor:
    """Exact whitened restriction v_c = sum_{i in c} R_i v_i (works for 3->3, 3->6, 6->6, and 3D Multi-RHS)."""
    assert level_coarse.fine_to_coarse is not None and level_coarse.R_blocks is not None
    if vec_fine.ndim == 3:
        rv = torch.bmm(level_coarse.R_blocks, vec_fine)
        out = torch.zeros(
            (level_coarse.num_nodes, level_coarse.dof_dim, vec_fine.shape[2]),
            dtype=vec_fine.dtype,
            device=vec_fine.device,
        )
    else:
        rv = torch.bmm(level_coarse.R_blocks, vec_fine.unsqueeze(-1)).squeeze(-1)
        out = torch.zeros(
            (level_coarse.num_nodes, level_coarse.dof_dim),
            dtype=vec_fine.dtype,
            device=vec_fine.device,
        )
    out.index_add_(0, level_coarse.fine_to_coarse, rv)
    return out


def prolongate_vec(vec_coarse: Tensor, level_coarse: AmgLevel) -> Tensor:
    """Exact transpose adjoint prolongation v_f = R_i^T v_c[c(i)] (works for 3<-3, 3<-6, 6<-6, and 3D Multi-RHS)."""
    assert level_coarse.fine_to_coarse is not None and level_coarse.R_blocks is not None
    vc = vec_coarse[level_coarse.fine_to_coarse]
    if vc.ndim == 3:
        return torch.bmm(level_coarse.R_blocks.transpose(-1, -2), vc)
    return torch.bmm(level_coarse.R_blocks.transpose(-1, -2), vc.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def refresh_amg_metrics(
    hierarchy: AmgHierarchy, graph: SheafGraph, eps: float = 1e-8
) -> AmgHierarchy:
    """100% GPU-resident refresh of D_phys / D_mass / D_ext / Phi / R_blocks / edge tensors reusing fixed AMG topology."""
    use_gauge = hierarchy.gauge_map is not None
    use_true_sheaf = hierarchy.use_true_sheaf
    use_aniso = hierarchy.use_aniso_tensor_sheaf
    use_galerkin = hierarchy.use_galerkin_coarse
    if use_gauge:
        work_graph, gauge_map = fuse_rigid_pairs_to_6dof_gauge(graph, use_true_sheaf=use_true_sheaf)
    else:
        work_graph, gauge_map = graph, None

    if hierarchy.num_levels == 0 or hierarchy.levels[0].num_nodes != work_graph.num_nodes:
        use_6dof = (hierarchy.num_levels >= 2 and hierarchy.levels[1].dof_dim == 6) or work_graph.dof_dim == 6
        return build_amg_hierarchy(
            graph,
            num_levels=max(hierarchy.num_levels, 1),
            eps=eps,
            use_6dof_coarse=use_6dof,
            use_true_sheaf=use_true_sheaf,
            use_native_6dof_gauge=use_gauge,
            adaptive_levels=True,
            use_aniso_tensor_sheaf=use_aniso,
            use_galerkin_coarse=use_galerkin,
        )

    d0 = work_graph.dof_dim
    all_scalar0 = hierarchy.levels[0].is_all_scalar and (d0 == 3)
    D_sqrt0, D_inv_sqrt0, _, _ = work_graph.whiten_blocks(eps=eps, diagonal_only=all_scalar0)
    P_act0 = stalk_active_proj(
        work_graph.fiber_kind,
        work_graph.free_mask,
        work_graph.D_phys.dtype,
        dof_dim=d0,
        lane_free_mask=work_graph.lane_free_mask,
    )
    M_tilde0, Phi0, Phi_sqrt0, Phi_inv0, Q_inv_sqrt0, Phi_is_cap0 = _compute_mass_and_phi_blocks(
        D_inv_sqrt0,
        _combine_nodal_metric(work_graph.D_mass, work_graph.D_ext),
        P_act0,
        diagonal_only=all_scalar0,
    )
    old_lvl0 = hierarchy.levels[0]
    lvl0 = AmgLevel(
        num_nodes=work_graph.num_nodes,
        edges=work_graph.edges,
        dof_dim=d0,
        fine_to_coarse=None,
        D_phys=work_graph.D_phys,
        D_mass=work_graph.D_mass,
        D_ext=work_graph.D_ext,
        D_sum=work_graph.D_phys,
        D_sqrt=D_sqrt0,
        D_inv_sqrt=D_inv_sqrt0,
        P_active=P_act0,
        M_tilde=M_tilde0,
        Phi_blocks=Phi0,
        Phi_sqrt=Phi_sqrt0,
        Phi_inv_safe=Phi_inv0,
        Q_inv_sqrt=Q_inv_sqrt0,
        R_blocks=None,
        B_transfer=None,
        node_pos=work_graph.node_pos,
        coarse_radius=work_graph.node_radius,
        fiber_kind=work_graph.fiber_kind,
        stiff_ratio=work_graph.stiff_ratio,
        free_mask=work_graph.free_mask,
        lane_free_mask=work_graph.lane_free_mask,
        nullspace_zero_mean=work_graph.nullspace_zero_mean,
        Phi_inv_sqrt_capped=Phi_is_cap0,
        is_all_scalar=all_scalar0,
        batch_node_counts=old_lvl0.batch_node_counts,
        batch_node_offsets=old_lvl0.batch_node_offsets,
        batch_graph_id=old_lvl0.batch_graph_id,
        batch_level0_counts=old_lvl0.batch_level0_counts,
    )
    compute_anisotropic_sheaf_edge_tensors(
        lvl0,
        use_true_sheaf=use_true_sheaf,
        use_aniso_tensor_sheaf=use_aniso,
    )
    new_levels: list[AmgLevel] = [lvl0]

    for l_idx in range(1, hierarchy.num_levels):
        old_lvl = hierarchy.levels[l_idx]
        prev = new_levels[-1]
        assert old_lvl.fine_to_coarse is not None
        lvl_next = _coarsen_level_with_f2c(
            prev=prev,
            f2c=old_lvl.fine_to_coarse,
            n_coarse=old_lvl.num_nodes,
            c_dof=old_lvl.dof_dim,
            is_from_level0=(l_idx == 1),
            eps=eps,
            use_true_sheaf=use_true_sheaf,
            use_aniso_tensor_sheaf=use_aniso,
            use_galerkin_coarse=use_galerkin,
            reuse_edge_cache=None if old_lvl.batch_node_counts is not None else old_lvl._coarse_edge_cache,
        )
        if old_lvl.batch_node_counts is not None:
            lvl_next.batch_node_counts = old_lvl.batch_node_counts
            lvl_next.batch_node_offsets = old_lvl.batch_node_offsets
            lvl_next.batch_graph_id = old_lvl.batch_graph_id
            lvl_next.batch_level0_counts = old_lvl.batch_level0_counts
        new_levels.append(lvl_next)

    return AmgHierarchy(
        levels=new_levels,
        gauge_map=gauge_map,
        use_true_sheaf=use_true_sheaf,
        use_aniso_tensor_sheaf=use_aniso,
        use_galerkin_coarse=use_galerkin,
    )


def hierarchy_batch_signature(hier: AmgHierarchy) -> tuple:
    """Return structural compatibility key for Disjoint-Union Super-Graph batching."""
    cached = hier._cached_batch_signature
    if cached is not None:
        return cached
    gm = hier.gauge_map
    gm_sig = ("none",) if gm is None else ("gauge", bool(gm.is_native_6dof))
    lvl_sig = tuple(
        (
            lv.dof_dim,
            lv.edges.J_src.shape[1] if (lv.edges.J_src is not None and lv.edges.num_edges > 0) else lv.dof_dim,
        )
        for lv in hier.levels
    )
    coarsest = hier.levels[-1]
    if coarsest._cached_free_idx is not None:
        n_free_c = int(coarsest._cached_free_idx.numel())
    elif coarsest.free_mask is not None:
        n_free_c = int(coarsest.free_mask.sum().item())
    else:
        n_free_c = coarsest.num_nodes
    coarsest_chol_ok = (n_free_c > 0) and (n_free_c * coarsest.dof_dim <= 96)
    sig = (
        hier.num_levels,
        gm_sig,
        hier.use_true_sheaf,
        hier.use_aniso_tensor_sheaf,
        hier.use_galerkin_coarse,
        lvl_sig,
        coarsest_chol_ok,
    )
    hier._cached_batch_signature = sig
    return sig


def _merge_edge_batches(
    edge_batches: list[SheafEdgeBatch],
    node_offsets: list[int],
    dof_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> SheafEdgeBatch:
    """Concatenate B disjoint SheafEdgeBatches with shifted node indices."""
    non_empty = [(b, eb) for b, eb in enumerate(edge_batches) if eb.num_edges > 0]
    if not non_empty:
        empty_i = torch.empty(0, dtype=torch.long, device=device)
        empty_f = torch.empty(0, dtype=dtype, device=device)
        return SheafEdgeBatch(
            src=empty_i,
            dst=empty_i,
            stiffness=empty_f,
            rest_len=empty_f,
            edge_dir=torch.empty((0, 3), dtype=dtype, device=device),
            strain=empty_f,
            edge_kind=empty_i,
        )

    src = torch.cat([eb.src + node_offsets[b] for b, eb in non_empty], dim=0)
    dst = torch.cat([eb.dst + node_offsets[b] for b, eb in non_empty], dim=0)
    stiffness = torch.cat([eb.stiffness for _, eb in non_empty], dim=0)
    rest_len = torch.cat([eb.rest_len for _, eb in non_empty], dim=0)
    edge_dir = torch.cat([eb.edge_dir for _, eb in non_empty], dim=0)
    strain = torch.cat([eb.strain for _, eb in non_empty], dim=0)
    edge_kind = torch.cat([eb.edge_kind for _, eb in non_empty], dim=0)

    has_j = any(eb.J_src is not None and eb.J_dst is not None for _, eb in non_empty)
    if has_j:
        eye_d = torch.eye(dof_dim, dtype=dtype, device=device).unsqueeze(0)
        J_src = torch.cat(
            [
                eb.J_src if eb.J_src is not None else eye_d.expand(eb.num_edges, dof_dim, dof_dim)
                for _, eb in non_empty
            ],
            dim=0,
        )
        J_dst = torch.cat(
            [
                eb.J_dst if eb.J_dst is not None else eye_d.expand(eb.num_edges, dof_dim, dof_dim)
                for _, eb in non_empty
            ],
            dim=0,
        )
    else:
        J_src = None
        J_dst = None

    has_iso = any(eb.iso_ratio is not None for _, eb in non_empty)
    iso_ratio = (
        torch.cat(
            [
                eb.iso_ratio
                if eb.iso_ratio is not None
                else torch.full((eb.num_edges,), 0.5, dtype=dtype, device=device)
                for _, eb in non_empty
            ],
            dim=0,
        )
        if has_iso
        else None
    )
    has_rot = any(eb.stiffness_rot is not None for _, eb in non_empty)
    stiffness_rot = (
        torch.cat(
            [
                eb.stiffness_rot
                if eb.stiffness_rot is not None
                else torch.zeros(eb.num_edges, dtype=dtype, device=device)
                for _, eb in non_empty
            ],
            dim=0,
        )
        if has_rot
        else None
    )
    has_aniso = any(eb.edge_aniso is not None for _, eb in non_empty)
    edge_aniso = (
        torch.cat(
            [
                eb.edge_aniso
                if eb.edge_aniso is not None
                else torch.zeros(eb.num_edges, dtype=dtype, device=device)
                for _, eb in non_empty
            ],
            dim=0,
        )
        if has_aniso
        else None
    )
    has_mid = any(eb.edge_mid is not None for _, eb in non_empty)
    edge_mid = (
        torch.cat(
            [
                eb.edge_mid
                if eb.edge_mid is not None
                else torch.zeros((eb.num_edges, 3), dtype=dtype, device=device)
                for _, eb in non_empty
            ],
            dim=0,
        )
        if has_mid
        else None
    )
    return SheafEdgeBatch(
        src=src,
        dst=dst,
        stiffness=stiffness,
        rest_len=rest_len,
        edge_dir=edge_dir,
        strain=strain,
        edge_kind=edge_kind,
        J_src=J_src,
        J_dst=J_dst,
        iso_ratio=iso_ratio,
        stiffness_rot=stiffness_rot,
        edge_aniso=edge_aniso,
        edge_mid=edge_mid,
    )


def _cat_opt_node_tensor(
    items: list[Optional[Tensor]],
    counts: list[int],
    tail_shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[Tensor]:
    if not any(t is not None for t in items):
        return None
    parts = [
        t if t is not None else torch.zeros((n, *tail_shape), dtype=dtype, device=device)
        for t, n in zip(items, counts)
    ]
    return torch.cat(parts, dim=0)


@torch.no_grad()
def merge_sheaf_graphs(graphs: list[SheafGraph]) -> SheafGraph:
    """Merge B `SheafGraph` objects into one block-diagonal Disjoint-Union `SheafGraph`."""
    if len(graphs) == 0:
        raise ValueError("merge_sheaf_graphs requires at least one graph")
    if len(graphs) == 1:
        return graphs[0]
    dtype = graphs[0].D_phys.dtype
    device = graphs[0].D_phys.device
    g_counts = [g.num_nodes for g in graphs]
    g_offsets = [0]
    for n in g_counts:
        g_offsets.append(g_offsets[-1] + n)
    g_dof = graphs[0].dof_dim
    super_edges0 = _merge_edge_batches([g.edges for g in graphs], g_offsets, g_dof, dtype, device)
    has_g_lfm = any(g.lane_free_mask is not None for g in graphs)
    super_g_lfm = (
        torch.cat(
            [
                g.lane_free_mask
                if g.lane_free_mask is not None
                else g.free_mask.unsqueeze(-1).expand(g.num_nodes, g_dof)
                for g in graphs
            ],
            dim=0,
        )
        if has_g_lfm
        else None
    )
    rp_parts = [
        g.rigid_pairs + g_offsets[b]
        for b, g in enumerate(graphs)
        if g.rigid_pairs is not None and g.D_rigid6 is not None and g.rigid_pairs.numel() > 0
    ]
    r6_parts = [
        g.D_rigid6
        for g in graphs
        if g.rigid_pairs is not None and g.D_rigid6 is not None and g.rigid_pairs.numel() > 0
    ]
    super_rigid_pairs = torch.cat(rp_parts, dim=0) if rp_parts else None
    super_D_rigid6 = torch.cat(r6_parts, dim=0) if r6_parts else None
    return SheafGraph(
        num_nodes=g_offsets[-1],
        fiber_kind=torch.cat([g.fiber_kind for g in graphs], dim=0),
        free_mask=torch.cat([g.free_mask for g in graphs], dim=0),
        D_phys=torch.cat([g.D_phys for g in graphs], dim=0),
        stiff_ratio=torch.cat([g.stiff_ratio for g in graphs], dim=0),
        edges=super_edges0,
        rigid_pairs=super_rigid_pairs,
        D_rigid6=super_D_rigid6,
        D_mass=_cat_opt_node_tensor([g.D_mass for g in graphs], g_counts, (g_dof, g_dof), dtype, device),
        D_ext=_cat_opt_node_tensor([g.D_ext for g in graphs], g_counts, (g_dof, g_dof), dtype, device),
        node_pos=_cat_opt_node_tensor([g.node_pos for g in graphs], g_counts, (3,), dtype, device),
        nullspace_zero_mean=_cat_opt_node_tensor(
            [g.nullspace_zero_mean for g in graphs], g_counts, (), torch.bool, device
        ),
        node_radius=_cat_opt_node_tensor([g.node_radius for g in graphs], g_counts, (), dtype, device),
        lane_free_mask=super_g_lfm,
    )


@torch.no_grad()
def merge_amg_hierarchies(
    graphs: list[SheafGraph],
    hierarchies: list[AmgHierarchy],
) -> tuple[SheafGraph, AmgHierarchy]:
    """Merge B structurally compatible `(SheafGraph, AmgHierarchy)` pairs into a single
    block-diagonal Disjoint-Union Super-Graph so `build_operator()` and `apply_whitened()` execute
    all B graphs simultaneously with zero cross-graph coupling and exact mathematical equivalence.
    """
    B = len(hierarchies)
    if B == 0:
        raise ValueError("merge_amg_hierarchies requires at least one hierarchy")
    if B == 1:
        return graphs[0], hierarchies[0]

    h0 = hierarchies[0]
    n_lvls = h0.num_levels
    dtype = graphs[0].D_phys.dtype
    device = graphs[0].D_phys.device

    super_graph = merge_sheaf_graphs(graphs)
    super_rigid_pairs = super_graph.rigid_pairs
    super_D_rigid6 = super_graph.D_rigid6

    # Merge SheafGaugeMap if present
    merged_gm: Optional[SheafGaugeMap] = None
    if h0.gauge_map is not None:
        gms = [h.gauge_map for h in hierarchies]
        assert all(gm is not None for gm in gms)
        gm_list: list[SheafGaugeMap] = [gm for gm in gms if gm is not None]
        gauge_offsets = [0]
        for gm in gm_list:
            gauge_offsets.append(gauge_offsets[-1] + gm.num_gauge_nodes)
        has_ang_scale = any(gm.ext_ang_scale is not None for gm in gm_list)
        ext_ang_scale = (
            torch.cat(
                [
                    gm.ext_ang_scale
                    if gm.ext_ang_scale is not None
                    else torch.ones(gm.num_ext_nodes, dtype=dtype, device=device)
                    for gm in gm_list
                ],
                dim=0,
            )
            if has_ang_scale
            else None
        )
        has_gm_lfm = any(gm.ext_lane_free_mask is not None for gm in gm_list)
        ext_lfm = (
            torch.cat(
                [
                    gm.ext_lane_free_mask
                    if gm.ext_lane_free_mask is not None
                    else gm.ext_free_mask.unsqueeze(-1).expand(gm.num_ext_nodes, 6)
                    for gm in gm_list
                ],
                dim=0,
            )
            if has_gm_lfm
            else None
        )
        merged_gm = SheafGaugeMap(
            num_ext_nodes=sum(gm.num_ext_nodes for gm in gm_list),
            num_gauge_nodes=gauge_offsets[-1],
            ext_to_gauge=torch.cat(
                [gm.ext_to_gauge + gauge_offsets[b] for b, gm in enumerate(gm_list)], dim=0
            ),
            ext_is_upper_half=torch.cat([gm.ext_is_upper_half for gm in gm_list], dim=0),
            ext_fiber_kind=torch.cat([gm.ext_fiber_kind for gm in gm_list], dim=0),
            ext_free_mask=torch.cat([gm.ext_free_mask for gm in gm_list], dim=0),
            ext_ang_scale=ext_ang_scale,
            is_native_6dof=h0.gauge_map.is_native_6dof,
            ext_lane_free_mask=ext_lfm,
        )

    # Merge each AMG level l = 0..L-1
    lvl0_counts = tuple(h.levels[0].num_nodes for h in hierarchies)
    merged_levels: list[AmgLevel] = []
    for l_idx in range(n_lvls):
        lvls = [h.levels[l_idx] for h in hierarchies]
        d_l = lvls[0].dof_dim
        counts = [lv.num_nodes for lv in lvls]
        offsets = [0]
        for n in counts:
            offsets.append(offsets[-1] + n)
        graph_id = torch.repeat_interleave(
            torch.arange(B, dtype=torch.long, device=device),
            torch.tensor(counts, dtype=torch.long, device=device),
        )

        # Ensure Track 11 edge tensors are ready on all non-empty sub-levels
        for lv in lvls:
            if lv.edges.num_edges > 0 and lv.edge_W_sqrt_hat is None:
                compute_anisotropic_sheaf_edge_tensors(
                    lv,
                    use_true_sheaf=h0.use_true_sheaf,
                    use_aniso_tensor_sheaf=h0.use_aniso_tensor_sheaf,
                )

        merged_edges = _merge_edge_batches([lv.edges for lv in lvls], offsets, d_l, dtype, device)
        non_empty_lvls = [lv for lv in lvls if lv.edges.num_edges > 0]
        if non_empty_lvls and all(lv.edge_W_sqrt_hat is not None for lv in non_empty_lvls):
            e_W_tilde = (
                torch.cat([lv.edge_W_tilde for lv in non_empty_lvls if lv.edge_W_tilde is not None], dim=0)
                if all(lv.edge_W_tilde is not None for lv in non_empty_lvls)
                else None
            )
            e_W_hat = (
                torch.cat([lv.edge_W_hat for lv in non_empty_lvls if lv.edge_W_hat is not None], dim=0)
                if all(lv.edge_W_hat is not None for lv in non_empty_lvls)
                else None
            )
            e_W_sqrt_hat = torch.cat(
                [lv.edge_W_sqrt_hat for lv in non_empty_lvls if lv.edge_W_sqrt_hat is not None], dim=0
            )
            e_k_eff = torch.cat(
                [lv.edge_k_eff_ratio for lv in non_empty_lvls if lv.edge_k_eff_ratio is not None], dim=0
            )
            e_k_norm = torch.cat(
                [lv.edge_k_norm for lv in non_empty_lvls if lv.edge_k_norm is not None], dim=0
            )
        else:
            e_W_tilde = None
            e_W_hat = None
            e_W_sqrt_hat = None
            e_k_eff = None
            e_k_norm = None

        f2c: Optional[Tensor] = None
        R_blocks: Optional[Tensor] = None
        B_transfer: Optional[Tensor] = None
        if l_idx > 0:
            f2c = torch.cat(
                [lv.fine_to_coarse + offsets[b] for b, lv in enumerate(lvls) if lv.fine_to_coarse is not None],
                dim=0,
            )
            if all(lv.R_blocks is not None for lv in lvls):
                R_blocks = torch.cat([lv.R_blocks for lv in lvls if lv.R_blocks is not None], dim=0)
            if all(lv.B_transfer is not None for lv in lvls):
                B_transfer = torch.cat([lv.B_transfer for lv in lvls if lv.B_transfer is not None], dim=0)

        has_lfm = any(lv.lane_free_mask is not None for lv in lvls)
        lfm = (
            torch.cat(
                [
                    lv.lane_free_mask
                    if lv.lane_free_mask is not None
                    else lv.free_mask.unsqueeze(-1).expand(lv.num_nodes, d_l)
                    for lv in lvls
                ],
                dim=0,
            )
            if has_lfm
            else None
        )

        merged_levels.append(
            AmgLevel(
                num_nodes=offsets[-1],
                edges=merged_edges,
                dof_dim=d_l,
                fine_to_coarse=f2c,
                D_phys=_cat_opt_node_tensor([lv.D_phys for lv in lvls], counts, (d_l, d_l), dtype, device),
                D_mass=_cat_opt_node_tensor([lv.D_mass for lv in lvls], counts, (d_l, d_l), dtype, device),
                D_ext=_cat_opt_node_tensor([lv.D_ext for lv in lvls], counts, (d_l, d_l), dtype, device),
                D_sum=_cat_opt_node_tensor([lv.D_sum for lv in lvls], counts, (d_l, d_l), dtype, device),
                D_sqrt=_cat_opt_node_tensor([lv.D_sqrt for lv in lvls], counts, (d_l, d_l), dtype, device),
                D_inv_sqrt=_cat_opt_node_tensor(
                    [lv.D_inv_sqrt for lv in lvls], counts, (d_l, d_l), dtype, device
                ),
                P_active=_cat_opt_node_tensor([lv.P_active for lv in lvls], counts, (d_l, d_l), dtype, device),
                M_tilde=_cat_opt_node_tensor([lv.M_tilde for lv in lvls], counts, (d_l, d_l), dtype, device),
                Phi_blocks=_cat_opt_node_tensor(
                    [lv.Phi_blocks for lv in lvls], counts, (d_l, d_l), dtype, device
                ),
                Phi_sqrt=_cat_opt_node_tensor([lv.Phi_sqrt for lv in lvls], counts, (d_l, d_l), dtype, device),
                Phi_inv_safe=_cat_opt_node_tensor(
                    [lv.Phi_inv_safe for lv in lvls], counts, (d_l, d_l), dtype, device
                ),
                Q_inv_sqrt=_cat_opt_node_tensor(
                    [lv.Q_inv_sqrt for lv in lvls], counts, (d_l, d_l), dtype, device
                ),
                R_blocks=R_blocks,
                B_transfer=B_transfer,
                node_pos=_cat_opt_node_tensor([lv.node_pos for lv in lvls], counts, (3,), dtype, device),
                coarse_radius=_cat_opt_node_tensor(
                    [lv.coarse_radius for lv in lvls], counts, (), dtype, device
                ),
                fiber_kind=_cat_opt_node_tensor(
                    [lv.fiber_kind for lv in lvls], counts, (), torch.long, device
                ),
                stiff_ratio=_cat_opt_node_tensor([lv.stiff_ratio for lv in lvls], counts, (), dtype, device),
                free_mask=_cat_opt_node_tensor([lv.free_mask for lv in lvls], counts, (), torch.bool, device),
                lane_free_mask=lfm,
                nullspace_zero_mean=_cat_opt_node_tensor(
                    [lv.nullspace_zero_mean for lv in lvls], counts, (), torch.bool, device
                ),
                edge_W_tilde=e_W_tilde,
                edge_W_hat=e_W_hat,
                edge_W_sqrt_hat=e_W_sqrt_hat,
                edge_k_eff_ratio=e_k_eff,
                edge_k_norm=e_k_norm,
                Phi_inv_sqrt_capped=_cat_opt_node_tensor(
                    [lv.Phi_inv_sqrt_capped for lv in lvls], counts, (d_l, d_l), dtype, device
                ),
                is_all_scalar=all(lv.is_all_scalar for lv in lvls),
                batch_node_counts=tuple(counts),
                batch_node_offsets=tuple(offsets),
                batch_graph_id=graph_id,
                batch_level0_counts=lvl0_counts,
            )
        )

    # Pre-populate Level-0 whiten cache on super_graph when gauge_map is None (zero redundant 3x3 eigh!)
    if merged_gm is None and merged_levels[0].D_sqrt is not None and merged_levels[0].D_inv_sqrt is not None:
        r6_sqrt: Optional[Tensor] = None
        r6_inv_sqrt: Optional[Tensor] = None
        if super_rigid_pairs is not None and super_D_rigid6 is not None and super_rigid_pairs.numel() > 0:
            r6_sqrt, r6_inv_sqrt = sym_sqrt_and_inv_sqrt(super_D_rigid6, eps=1e-8)
        super_graph._whiten_cache = (
            1e-8,
            merged_levels[0].D_sqrt,
            merged_levels[0].D_inv_sqrt,
            r6_sqrt,
            r6_inv_sqrt,
        )

    super_hier = AmgHierarchy(
        levels=merged_levels,
        gauge_map=merged_gm,
        use_true_sheaf=h0.use_true_sheaf,
        use_aniso_tensor_sheaf=h0.use_aniso_tensor_sheaf,
        use_galerkin_coarse=h0.use_galerkin_coarse,
    )
    return super_graph, super_hier
