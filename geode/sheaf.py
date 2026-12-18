"""Unified Cellular Sheaf graph and Strength-of-Connection AMG hierarchy.

Every physical entity in GEODE decomposes into 3D vector fibers (R^3):
    - Fiber kind 0: Deformable node (cloth vertex, tet vertex, MPM node, rod centerline)
    - Fiber kind 1: Rigid-body translational fiber (coupled to kind 2 via 6x6 whitening)
    - Fiber kind 2: Rigid-body rotational fiber in so(3) ~= R^3
    - Fiber kind 3: Cosserat rod material frame fiber in so(3) ~= R^3

Every physical interaction (elastic edge, bending hinge, tet element, rod stretch/Darboux,
fracture glue bond, rigid-rigid contact, rigid-cloth Dirac port) is a Sheaf 1-cell e=(i, j)
equipped with exact analytical 3x3 restriction maps (J_i, J_j) mapping each endpoint fiber
into the shared 3D edge space:
    delta_e(u) = J_i u_i - J_j u_j in R^3.

When a rigid body has a coupled 6x6 diagonal Hessian D_A, we apply exact 6x6 symmetric
inverse square-root whitening D_A^{-1/2} before splitting into the two 3-fibers, preserving
exact SO(3) equivariance while eliminating single-body translation-rotation conditioning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from geode.math_utils import safe_unit, sym_sqrt_and_inv_sqrt

FIBER_DEFORMABLE = 0
FIBER_RIGID_LIN = 1
FIBER_RIGID_ANG = 2
FIBER_ROD_FRAME = 3

EDGE_ELASTIC = 0
EDGE_BENDING = 1
EDGE_CONTACT = 2
EDGE_COUPLING = 3


@dataclass
class SheafEdgeBatch:
    """Undirected Sheaf 1-cells at a single multigrid level.

    All tensors are aligned on the edge dimension E.
    For simple mesh edges (J_i == J_j == I_3), `is_identity_j` can be True for a fast path;
    for general rigid contacts / Dirac ports / Cosserat frames, `J_i` and `J_j` hold exact
    3x3 restriction maps (e.g., -[r]_x for angular fibers).
    """

    src: Tensor  # (E,) int64
    dst: Tensor  # (E,) int64
    stiffness: Tensor  # (E,) float >= 0
    rest_len: Tensor  # (E,) float >= 0
    edge_dir: Tensor  # (E, 3) unit axis in world space (zero if non-spatial)
    strain: Tensor  # (E,) dimensionless strain or penetration indicator
    edge_kind: Tensor  # (E,) int64 in {0,1,2,3}
    J_src: Optional[Tensor] = None  # (E, 3, 3) optional restriction map for src
    J_dst: Optional[Tensor] = None  # (E, 3, 3) optional restriction map for dst

    @property
    def num_edges(self) -> int:
        return int(self.src.numel())


@dataclass
class AmgLevel:
    """One level of the Strength-of-Connection Algebraic Multigrid hierarchy."""

    num_nodes: int
    edges: SheafEdgeBatch
    # Mapping from fine level (l) to this coarse level (l+1): fine_to_coarse[i] = c.
    # None for level 0.
    fine_to_coarse: Optional[Tensor] = None  # (N_fine,) int64
    # Galerkin lumped physical 3x3 metric blocks at this level.
    D_phys: Optional[Tensor] = None  # (N_l, 3, 3)
    D_mass: Optional[Tensor] = None  # (N_l, 3, 3) lumped inertia/mass metric M/h^2
    D_sqrt: Optional[Tensor] = None  # (N_l, 3, 3)
    D_inv_sqrt: Optional[Tensor] = None  # (N_l, 3, 3)
    # Exact whitened directional inertia & stiffness projectors:
    #   M_tilde = D^{-1/2} D_mass D^{-1/2} in [0, I],  Phi = I - M_tilde in [0, I]
    M_tilde: Optional[Tensor] = None  # (N_l, 3, 3)
    Phi_blocks: Optional[Tensor] = None  # (N_l, 3, 3)
    # Cached symmetric whitened restriction blocks: R_i = D_c^{-1/2} D_i^{1/2} (N_fine, 3, 3)
    R_blocks: Optional[Tensor] = None
    fiber_kind: Optional[Tensor] = None  # (N_l,) int64
    stiff_ratio: Optional[Tensor] = None  # (N_l,) float in [0, 1]
    free_mask: Optional[Tensor] = None  # (N_l,) bool


@dataclass
class AmgHierarchy:
    """Multi-level Galerkin-consistent AMG hierarchy over a SheafGraph."""

    levels: list[AmgLevel]

    @property
    def num_levels(self) -> int:
        return len(self.levels)


@dataclass
class SheafGraph:
    """Canonical unified multiphysics Sheaf representation at Level 0 (fine)."""

    num_nodes: int
    fiber_kind: Tensor  # (N,) int64
    free_mask: Tensor  # (N,) bool (False => pinned/static DOF, bitwise invariant)
    D_phys: Tensor  # (N, 3, 3) SPD local physical metric per 3-fiber
    stiff_ratio: Tensor  # (N,) k_ii / (m_i/h^2 + k_ii) in [0, 1]
    edges: SheafEdgeBatch
    # Optional coupled 6-DOF rigid pairs: rigid_pairs[:, 0] = lin idx, rigid_pairs[:, 1] = ang idx
    # with exact 6x6 SPD diagonal Hessian D_rigid6 (M, 6, 6).
    rigid_pairs: Optional[Tensor] = None  # (M, 2) int64
    D_rigid6: Optional[Tensor] = None  # (M, 6, 6) float
    # Optional pure inertial metric D_mass = M/h^2 (<= D_phys) enabling exact directional Phi gating.
    D_mass: Optional[Tensor] = None  # (N, 3, 3) float

    def whiten_blocks(
        self, eps: float = 1e-8
    ) -> tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
        """Compute exact O(3)-equivariant (D^{1/2}, D^{-1/2}) for all 3-fibers and 6-DOF rigids."""
        D_sqrt, D_inv_sqrt = sym_sqrt_and_inv_sqrt(self.D_phys, eps=eps)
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
        return g_tilde * self.free_mask.unsqueeze(-1).to(g_tilde.dtype)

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
        return s_tilde * self.free_mask.unsqueeze(-1).to(s_tilde.dtype)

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
        return dq * self.free_mask.unsqueeze(-1).to(dq.dtype)


def _strength_of_connection_aggregate(
    num_nodes: int,
    edges: SheafEdgeBatch,
    D_trace: Tensor,
    fiber_kind: Tensor,
    free_mask: Tensor,
    max_cluster_size: int = 6,
) -> Tensor:
    """Fast deterministic Strength-of-Connection AMG aggregation.

    Groups strongly coupled free nodes of matching fiber parity into coarse supernodes
    using normalized stiffness affinity a_ij = k_ij / sqrt(d_i * d_j).
    Pinned nodes remain isolated so boundary conditions stay exact.
    """
    device = D_trace.device
    src_cpu = edges.src.detach().cpu().tolist()
    dst_cpu = edges.dst.detach().cpu().tolist()
    k_cpu = edges.stiffness.detach().cpu().tolist()
    d_cpu = D_trace.detach().clamp_min(1e-12).cpu().tolist()
    kind_cpu = fiber_kind.detach().cpu().tolist()
    free_cpu = free_mask.detach().cpu().tolist()

    # Score candidate same-parity free edges by algebraic strength of connection.
    scored = []
    for e_idx, (u, v, k) in enumerate(zip(src_cpu, dst_cpu, k_cpu)):
        if u == v or not (free_cpu[u] and free_cpu[v]):
            continue
        # Only aggregate same parity (polar with polar, axial with axial) so O(3) parity stays exact.
        u_axial = kind_cpu[u] in (FIBER_RIGID_ANG, FIBER_ROD_FRAME)
        v_axial = kind_cpu[v] in (FIBER_RIGID_ANG, FIBER_ROD_FRAME)
        if u_axial != v_axial:
            continue
        aff = k / ((d_cpu[u] * d_cpu[v]) ** 0.5 + 1e-12)
        if aff > 0.0:
            scored.append((aff, u, v))
    scored.sort(key=lambda t: t[0], reverse=True)

    # Greedy heavy-edge two-pass seed + absorption aggregation.
    cluster_id = [-1] * num_nodes
    cluster_size: list[int] = []

    # Pass 1: form seed pairs along strongest connections.
    for _aff, u, v in scored:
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

    # Pass 2: assign any remaining unclustered nodes to their own singleton cluster.
    for i in range(num_nodes):
        if cluster_id[i] == -1:
            cid = len(cluster_size)
            cluster_id[i] = cid
            cluster_size.append(1)

    return torch.tensor(cluster_id, dtype=torch.long, device=device)


def _compute_mass_and_phi_blocks(
    D_inv_sqrt: Tensor, D_mass: Optional[Tensor]
) -> tuple[Tensor, Tensor]:
    """Compute exact O(3)-equivariant directional inertia M_tilde and stiffness projector Phi.

    M_tilde = D^{-1/2} D_mass D^{-1/2} in [0, I_3],  Phi = I_3 - M_tilde in [0, I_3].
    When D_mass is None (legacy call), returns (0, I_3) so behavior falls back cleanly.
    """
    eye3 = torch.eye(3, dtype=D_inv_sqrt.dtype, device=D_inv_sqrt.device).unsqueeze(0).expand_as(D_inv_sqrt)
    if D_mass is None:
        return torch.zeros_like(D_inv_sqrt), eye3.clone()
    M_tilde = torch.bmm(D_inv_sqrt, torch.bmm(D_mass, D_inv_sqrt))
    M_tilde = 0.5 * (M_tilde + M_tilde.transpose(-1, -2))
    Phi = eye3 - M_tilde
    return M_tilde, Phi


def build_amg_hierarchy(
    graph: SheafGraph,
    num_levels: int = 3,
    min_coarse_nodes: int = 8,
    max_cluster_size: int = 6,
    eps: float = 1e-8,
) -> AmgHierarchy:
    """Build a Galerkin-consistent multi-level AMG hierarchy over a SheafGraph.

    At each coarse level l+1:
        D_phys^{(l+1)}[c] = sum_{i in c} D_phys^{(l)}[i]
        D_mass^{(l+1)}[c] = sum_{i in c} D_mass^{(l)}[i]
        R_i               = (D_phys^{(l+1)}[c])^{-1/2} (D_phys^{(l)}[i])^{1/2}
    so that in whitened coordinates (R, R^T) is an EXACT adjoint pair and physical constant
    displacements prolongate identically: D_i^{-1/2} R_i^T = D_c^{-1/2}.
    """
    D_sqrt0, D_inv_sqrt0, _, _ = graph.whiten_blocks(eps=eps)
    M_tilde0, Phi0 = _compute_mass_and_phi_blocks(D_inv_sqrt0, graph.D_mass)
    levels: list[AmgLevel] = [
        AmgLevel(
            num_nodes=graph.num_nodes,
            edges=graph.edges,
            fine_to_coarse=None,
            D_phys=graph.D_phys,
            D_mass=graph.D_mass,
            D_sqrt=D_sqrt0,
            D_inv_sqrt=D_inv_sqrt0,
            M_tilde=M_tilde0,
            Phi_blocks=Phi0,
            R_blocks=None,
            fiber_kind=graph.fiber_kind,
            stiff_ratio=graph.stiff_ratio,
            free_mask=graph.free_mask,
        )
    ]

    for _ in range(1, max(1, num_levels)):
        prev = levels[-1]
        if prev.num_nodes <= min_coarse_nodes or prev.edges.num_edges == 0:
            break
        assert prev.D_phys is not None and prev.D_sqrt is not None
        assert prev.fiber_kind is not None and prev.free_mask is not None and prev.stiff_ratio is not None

        D_trace = prev.D_phys[:, 0, 0] + prev.D_phys[:, 1, 1] + prev.D_phys[:, 2, 2]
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

        # Galerkin lumped coarse 3x3 metric blocks: D_c = sum_{i in c} D_i.
        D_coarse = torch.zeros((n_coarse, 3, 3), dtype=dtype, device=device)
        D_coarse.index_add_(0, f2c, prev.D_phys)
        Dc_sqrt, Dc_inv_sqrt = sym_sqrt_and_inv_sqrt(D_coarse, eps=eps)

        D_mass_c: Optional[Tensor] = None
        if prev.D_mass is not None:
            D_mass_c = torch.zeros((n_coarse, 3, 3), dtype=dtype, device=device)
            D_mass_c.index_add_(0, f2c, prev.D_mass)
        Mc_tilde, Phic = _compute_mass_and_phi_blocks(Dc_inv_sqrt, D_mass_c)

        # Exact whitened restriction blocks R_i = D_c^{-1/2} @ D_i^{1/2}.
        R_blocks = torch.bmm(Dc_inv_sqrt[f2c], prev.D_sqrt)

        # Coarse metadata: free_mask (any free child), stiff_ratio (metric-weighted average), fiber_kind.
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

        # Coarsen inter-cluster edges (coalescing parallel edges between identical cluster pairs).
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
            )
        else:
            u = torch.minimum(c_src[inter], c_dst[inter])
            v = torch.maximum(c_src[inter], c_dst[inter])
            k_e = prev.edges.stiffness[inter]
            l_e = prev.edges.rest_len[inter]
            d_e = prev.edges.edge_dir[inter]
            # Flip direction if endpoints were swapped so vector sum stays consistent.
            flipped = (c_src[inter] > c_dst[inter]).to(dtype).unsqueeze(-1)
            d_e = d_e * (1.0 - 2.0 * flipped)
            s_e = prev.edges.strain[inter]
            ek_e = prev.edges.edge_kind[inter]

            # Coalesce duplicate undirected coarse edges by summing stiffness & stiffness-weighted attrs.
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

            ce_kind = torch.zeros(n_ce, dtype=torch.long, device=device)
            ce_kind[inv] = ek_e

            coarse_edges = SheafEdgeBatch(
                src=ce_src,
                dst=ce_dst,
                stiffness=ce_k,
                rest_len=ce_l,
                edge_dir=ce_dir,
                strain=ce_strain,
                edge_kind=ce_kind,
            )

        levels.append(
            AmgLevel(
                num_nodes=n_coarse,
                edges=coarse_edges,
                fine_to_coarse=f2c,
                D_phys=D_coarse,
                D_mass=D_mass_c,
                D_sqrt=Dc_sqrt,
                D_inv_sqrt=Dc_inv_sqrt,
                M_tilde=Mc_tilde,
                Phi_blocks=Phic,
                R_blocks=R_blocks,
                fiber_kind=kind_c,
                stiff_ratio=stiff_c,
                free_mask=free_mask_c,
            )
        )

    return AmgHierarchy(levels=levels)


def restrict_vec(vec_fine: Tensor, level_coarse: AmgLevel) -> Tensor:
    """Exact whitened restriction v_c = sum_{i in c} R_i v_i."""
    assert level_coarse.fine_to_coarse is not None and level_coarse.R_blocks is not None
    rv = torch.bmm(level_coarse.R_blocks, vec_fine.unsqueeze(-1)).squeeze(-1)
    out = torch.zeros(
        (level_coarse.num_nodes, 3), dtype=vec_fine.dtype, device=vec_fine.device
    )
    out.index_add_(0, level_coarse.fine_to_coarse, rv)
    return out


def prolongate_vec(vec_coarse: Tensor, level_coarse: AmgLevel) -> Tensor:
    """Exact transpose adjoint prolongation v_f = R_i^T v_c[c(i)]."""
    assert level_coarse.fine_to_coarse is not None and level_coarse.R_blocks is not None
    vc = vec_coarse[level_coarse.fine_to_coarse]  # (N_fine, 3)
    return torch.bmm(level_coarse.R_blocks.transpose(-1, -2), vc.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def refresh_amg_metrics(
    hierarchy: AmgHierarchy, graph: SheafGraph, eps: float = 1e-8
) -> AmgHierarchy:
    """100% GPU-resident refresh of D_phys / D_mass / Phi / R_blocks reusing fixed AMG topology.

    Eliminates CPU list synchronization (.cpu().tolist()) inside inner solver loops!
    Falls back to a full rebuild only if node count changed.
    """
    if hierarchy.num_levels == 0 or hierarchy.levels[0].num_nodes != graph.num_nodes:
        return build_amg_hierarchy(graph, num_levels=max(hierarchy.num_levels, 1), eps=eps)

    D_sqrt0, D_inv_sqrt0, _, _ = graph.whiten_blocks(eps=eps)
    M_tilde0, Phi0 = _compute_mass_and_phi_blocks(D_inv_sqrt0, graph.D_mass)
    new_levels: list[AmgLevel] = [
        AmgLevel(
            num_nodes=graph.num_nodes,
            edges=graph.edges,
            fine_to_coarse=None,
            D_phys=graph.D_phys,
            D_mass=graph.D_mass,
            D_sqrt=D_sqrt0,
            D_inv_sqrt=D_inv_sqrt0,
            M_tilde=M_tilde0,
            Phi_blocks=Phi0,
            R_blocks=None,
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
        D_coarse = torch.zeros((n_c, 3, 3), dtype=prev.D_phys.dtype, device=prev.D_phys.device)
        D_coarse.index_add_(0, f2c, prev.D_phys)
        Dc_sqrt, Dc_inv_sqrt = sym_sqrt_and_inv_sqrt(D_coarse, eps=eps)
        D_mass_c: Optional[Tensor] = None
        if prev.D_mass is not None:
            D_mass_c = torch.zeros((n_c, 3, 3), dtype=prev.D_phys.dtype, device=prev.D_phys.device)
            D_mass_c.index_add_(0, f2c, prev.D_mass)
        Mc_tilde, Phic = _compute_mass_and_phi_blocks(Dc_inv_sqrt, D_mass_c)
        R_blocks = torch.bmm(Dc_inv_sqrt[f2c], prev.D_sqrt)
        new_levels.append(
            AmgLevel(
                num_nodes=n_c,
                edges=old_lvl.edges,
                fine_to_coarse=f2c,
                D_phys=D_coarse,
                D_mass=D_mass_c,
                D_sqrt=Dc_sqrt,
                D_inv_sqrt=Dc_inv_sqrt,
                M_tilde=Mc_tilde,
                Phi_blocks=Phic,
                R_blocks=R_blocks,
                fiber_kind=old_lvl.fiber_kind,
                stiff_ratio=old_lvl.stiff_ratio,
                free_mask=old_lvl.free_mask,
            )
        )
    return AmgHierarchy(levels=new_levels)

