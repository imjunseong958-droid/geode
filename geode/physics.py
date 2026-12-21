"""Unified Differentiable Sheaf Multiphysics Testbed for GEODE Research.

Implements exact, SO(3)-invariant variational incremental potentials E(q) across ALL
mechanical domains in one unified 3-Fiber representation:
    1. Nonlinear Cloth: 2D Stable Neo-Hookean triangles + nonlinear dihedral/edge bending
    2. Volumetric Soft Body: 3D Stable Neo-Hookean tetrahedral FEM (inversion-safe!)
    3. 1D Cosserat Elastic Rod: stretch/shear + Darboux bend/twist on SO(3)
    4. SE(3) Rigid Bodies + 6-DOF Structural Glue Bonds + Two-Way Rigid<->Cloth Dirac Ports
    5. Smooth Cubic / IPC Contact Barriers + Mollified Coulomb Friction
    6. Interleaved Planar-DAT Penetration-Free Projection returning exact primal-dual r_trunc

Every energy is natively differentiable in PyTorch (for both self-supervised solver training
and inverse-design / IFT adjoint verification).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from geode.math_utils import safe_unit, skew, so3_exp, so3_log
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
    FIBER_DEFORMABLE,
    FIBER_RIGID_6DOF,
    FIBER_RIGID_ANG,
    FIBER_RIGID_LIN,
    FIBER_ROD_FRAME,
    FIBER_SCALAR_FIELD,
    SheafEdgeBatch,
    SheafGraph,
    stalk_lane_mask,
)


@dataclass
class SphereObstacle:
    center: Tensor  # (3,)
    radius: float


@dataclass
class PlaneObstacle:
    point: Tensor  # (3,)
    normal: Tensor  # (3,) unit normal


@dataclass
class ContactSpec:
    planes: list[PlaneObstacle] = field(default_factory=list)
    spheres: list[SphereObstacle] = field(default_factory=list)
    # Vertex-Triangle self/inter-layer proximity candidate pairs (V_idx, tri_i0, tri_i1, tri_i2)
    vt_pairs: Optional[Tensor] = None  # (P, 4) int64
    d_hat: float = 0.025
    kappa: float = 2.0e3
    friction_mu: float = 0.25
    friction_eps_v: float = 1e-3
    use_ipc_log_barrier: bool = False  # False => C^2 cubic (NeDO-style, finite under penetration for training)


@dataclass
class UnifiedState:
    """Mutable configuration state on the unified manifold M = R^{3*N_lin} x SO(3)^{N_ang}."""

    # World positions for linear fibers (cloth/tet/rod-pts/rigid-COM); zero placeholder for angular fibers.
    x: Tensor  # (N, 3)
    # Previous-tick positions (for friction tangential slip & velocity update).
    x_prev: Tensor  # (N, 3)
    # World orientations for ALL nodes (identity for pure linear fibers, active R in SO(3) for angular fibers).
    R: Tensor  # (N, 3, 3)
    R_prev: Tensor  # (N, 3, 3)

    def clone(self) -> "UnifiedState":
        return UnifiedState(
            x=self.x.clone(),
            x_prev=self.x_prev.clone(),
            R=self.R.clone(),
            R_prev=self.R_prev.clone(),
        )

    def detach(self) -> "UnifiedState":
        return UnifiedState(
            x=self.x.detach(),
            x_prev=self.x_prev.detach(),
            R=self.R.detach(),
            R_prev=self.R_prev.detach(),
        )


@dataclass
class UnifiedScene:
    """Complete physical specification for one implicit variational time step."""

    num_nodes: int
    fiber_kind: Tensor  # (N,) int64
    free_mask: Tensor  # (N,) bool
    mass: Tensor  # (N,) linear mass for linear fibers (0 for angular fibers)
    inertia_body: Tensor  # (N, 3) principal body inertia for angular fibers (0 for linear)
    x_tilde: Tensor  # (N, 3) inertial prediction for linear fibers
    R_tilde: Tensor  # (N, 3, 3) inertial predicted orientations for angular fibers
    dt: float
    gravity: Tensor  # (3,)

    # Optional coupled rigid body pairs: [lin_idx, ang_idx] (M, 2)
    rigid_pairs: Optional[Tensor] = None
    rigid_radius: Optional[Tensor] = None  # (M,) bounding sphere radius for rigid-ground/sphere contact

    # 1. Nonlinear 2D Cloth Triangles (Stable Neo-Hookean) + Edge Springs + Dihedral/Laplacian Bending
    triangles: Optional[Tensor] = None  # (T, 3) int64
    tri_Dm_inv: Optional[Tensor] = None  # (T, 2, 2) inverse rest-frame 2x2
    tri_area: Optional[Tensor] = None  # (T,) rest area
    tri_mu: Optional[Tensor] = None  # (T,) Lame mu (shear)
    tri_lam: Optional[Tensor] = None  # (T,) Lame lambda (stretch)
    # Hinge bending quadruples (i0, i1, i2, i3) sharing edge (i0, i1) with wings (i2, i3)
    bend_quads: Optional[Tensor] = None  # (B, 4) int64
    bend_rest_angle: Optional[Tensor] = None  # (B,)
    bend_stiffness: Optional[Tensor] = None  # (B,)

    # 2. Volumetric 3D Tetrahedra (Stable Neo-Hookean)
    tets: Optional[Tensor] = None  # (K, 4) int64
    tet_Dm_inv: Optional[Tensor] = None  # (K, 3, 3)
    tet_vol: Optional[Tensor] = None  # (K,)
    tet_mu: Optional[Tensor] = None  # (K,)
    tet_lam: Optional[Tensor] = None  # (K,)

    # 3. 1D Cosserat Rods: segments (p0, p1, frame_node) + Darboux pairs (frame_a, frame_b)
    rod_segs: Optional[Tensor] = None  # (S, 3) int64: [p0, p1, frame_idx]
    rod_rest_len: Optional[Tensor] = None  # (S,)
    rod_k_stretch: Optional[Tensor] = None  # (S,)
    rod_darboux_pairs: Optional[Tensor] = None  # (D_r, 2) int64: [frame_a, frame_b]
    rod_darboux_rest: Optional[Tensor] = None  # (D_r, 3) rest Darboux vector
    rod_k_bend_twist: Optional[Tensor] = None  # (D_r, 3) [kb1, kb2, kt]

    # 4. 6-DOF Rigid Glue Bonds: (lin_a, ang_a, lin_b, ang_b) with local attachment offsets & rest rel rot
    glue_bonds: Optional[Tensor] = None  # (G, 4) int64
    glue_r_local_a: Optional[Tensor] = None  # (G, 3)
    glue_r_local_b: Optional[Tensor] = None  # (G, 3)
    glue_R_rel0: Optional[Tensor] = None  # (G, 3, 3)
    glue_k_pos: Optional[Tensor] = None  # (G,)
    glue_k_rot: Optional[Tensor] = None  # (G,)

    # 5. Two-Way Rigid <-> Deformable Dirac Coupling Ports: (lin_a, ang_a, node_b)
    dirac_ports: Optional[Tensor] = None  # (P_d, 3) int64
    dirac_r_local_a: Optional[Tensor] = None  # (P_d, 3)
    dirac_k: Optional[Tensor] = None  # (P_d,)

    # 6. Soft anchor pins: (node_idx) -> target_pos, stiffness
    pin_idx: Optional[Tensor] = None  # (Np,)
    pin_target: Optional[Tensor] = None  # (Np, 3)
    pin_k: Optional[Tensor] = None  # (Np,)

    # 7. Contact & friction
    contacts: ContactSpec = field(default_factory=ContactSpec)

    # 8. Variational Implicit Near-Incompressible Fluid (SPH/PBF-style bulk density + shear viscosity)
    fluid_nodes: Optional[Tensor] = None  # (N_f,) int64 indices of fluid particles
    fluid_h: float = 0.14  # C^2 Poly6 kernel support radius
    fluid_rho0: float = 1.0  # target rest kernel density sum
    fluid_kappa: float = 4.0e3  # bulk incompressibility modulus
    fluid_visc: float = 0.08  # implicit shear viscosity coefficient
    fluid_rigid_coupling: bool = False  # enable two-way fluid <-> dynamic rigid sphere buoyancy/splash

    # 9. Grade-0 Scalar Fields (8^3 Coarse-Brick Fluid Poisson, Thermal, 4D Helmholtz Acoustics)
    #    + Cross-Grade FSI / Vibro-Acoustic normal-flux coupling (J_solid = e_0 n_e^T)
    scalar_nodes: Optional[Tensor] = None  # (Ns,) int64 indices with FIBER_SCALAR_FIELD
    scalar_pos: Optional[Tensor] = None  # (Ns, 3) world-space brick centers (for 6-DOF/AMG centroids)
    scalar_edges: Optional[Tensor] = None  # (Es, 2) int64 neighbor brick pairs
    scalar_edge_cond: Optional[Tensor] = None  # (Es,) float conductance (rho^{-1} A / h, kappa, c^2)
    scalar_edge_len: Optional[Tensor] = None  # (Es,) float spacing h_e
    scalar_diag_mass: Optional[Tensor] = None  # (Ns,) float Helmholtz/thermal/absorption mass (0 => pure Poisson)
    scalar_rhs: Optional[Tensor] = None  # (Ns,) float divergence / radiative / acoustic source RHS
    scalar_zero_mean: bool = False  # True for closed Neumann fluid domain (constant pressure nullspace)
    scalar_edge_kind: Optional[Tensor] = None  # (Es,) optional edge_kind override (EDGE_RADIATIVE_ANISO / EDGE_ACOUSTIC_FLUX)
    scalar_edge_aniso: Optional[Tensor] = None  # (Es,) optional O(3)-invariant Eddington/aperture anisotropy in [0, 1]
    scalar_edge_iso: Optional[Tensor] = None  # (Es,) optional O(3)-invariant isotropy ratio in [0, 1]
    fsi_links: Optional[Tensor] = None  # (Ef, 2) int64 [scalar_node, solid_node]
    fsi_normals: Optional[Tensor] = None  # (Ef, 3) float unit normal n_e
    fsi_k: Optional[Tensor] = None  # (Ef,) float normal-flux coupling stiffness
    fsi_solid_ref: Optional[Tensor] = None  # (Ef, 3) rest position of solid endpoint

    # Precomputed static mesh edges for fast SheafGraph assembly
    base_edges_src: Optional[Tensor] = None
    base_edges_dst: Optional[Tensor] = None
    base_edges_rest_len: Optional[Tensor] = None
    base_edges_k: Optional[Tensor] = None
    base_edges_kind: Optional[Tensor] = None
    base_edges_iso: Optional[Tensor] = None
    _node_idx_cache: Optional[tuple] = field(default=None, repr=False, compare=False)
    _cached_edge_topo: Optional[tuple] = field(default=None, repr=False, compare=False)

    def _get_node_index_cache(self) -> tuple:
        cache = self._node_idx_cache
        fm_ver = self.free_mask._version
        fk_ver = self.fiber_kind._version
        if (
            cache is not None
            and cache[0] is self.free_mask
            and cache[1] is self.fiber_kind
            and cache[10] == fm_ver
            and cache[11] == fk_ver
        ):
            return cache
        is_ang = (self.fiber_kind == FIBER_RIGID_ANG) | (self.fiber_kind == FIBER_ROD_FRAME)
        is_scalar = self.fiber_kind == FIBER_SCALAR_FIELD
        free_lin = self.free_mask & (~is_ang) & (~is_scalar)
        free_ang = self.free_mask & is_ang
        free_lin_idx = torch.nonzero(free_lin, as_tuple=False).squeeze(-1)
        free_ang_idx = torch.nonzero(free_ang, as_tuple=False).squeeze(-1)
        lin_ids = torch.nonzero((~is_ang) & (~is_scalar), as_tuple=False).squeeze(-1)
        ang_ids = torch.nonzero(is_ang, as_tuple=False).squeeze(-1)
        cache = (
            self.free_mask,
            self.fiber_kind,
            is_ang,
            is_scalar,
            free_lin,
            free_lin_idx,
            free_ang_idx,
            lin_ids,
            ang_ids,
            {},
            fm_ver,
            fk_ver,
        )
        self._node_idx_cache = cache
        return cache

    def lane_mask(self, dtype: torch.dtype) -> Tensor:
        cache = self._get_node_index_cache()
        lm_dict: dict[torch.dtype, Tensor] = cache[9]
        lm = lm_dict.get(dtype)
        if lm is None:
            lm = stalk_lane_mask(self.fiber_kind, self.free_mask, dtype)
            lm_dict[dtype] = lm
        return lm

    def is_pure_scalar_quadratic(self) -> bool:
        """True iff this scene's energy is purely the quadratic Grade-0 scalar PDE (zero nonlinear terms)."""
        if self.scalar_nodes is None or self.scalar_nodes.numel() == 0:
            return False
        if (
            (self.triangles is not None and self.triangles.numel() > 0)
            or (self.bend_quads is not None and self.bend_quads.numel() > 0)
            or (self.tets is not None and self.tets.numel() > 0)
            or (self.rod_segs is not None and self.rod_segs.numel() > 0)
            or (self.rod_darboux_pairs is not None and self.rod_darboux_pairs.numel() > 0)
            or (self.glue_bonds is not None and self.glue_bonds.numel() > 0)
            or (self.dirac_ports is not None and self.dirac_ports.numel() > 0)
            or (self.pin_idx is not None and self.pin_idx.numel() > 0)
            or (self.fluid_nodes is not None and self.fluid_nodes.numel() > 0)
            or (self.fsi_links is not None and self.fsi_links.numel() > 0)
            or (self.rigid_pairs is not None and self.rigid_pairs.shape[0] > 1)
            or bool(self.contacts.planes)
            or bool(self.contacts.spheres)
            or (self.contacts.vt_pairs is not None and self.contacts.vt_pairs.numel() > 0)
        ):
            return False
        cache = self._get_node_index_cache()
        return cache[5].numel() == 0 and cache[6].numel() == 0

    def retract(self, state: UnifiedState, dq: Tensor) -> UnifiedState:
        """Exact manifold retraction: x' = x + dq_lin, p' = p + dq_scalar[:,0], R' = exp([dq_ang]_x) R."""
        cache = self._get_node_index_cache()
        lane_mask = self.lane_mask(dq.dtype)
        dq_free = dq * lane_mask
        if cache[8].numel() == 0:
            return UnifiedState(
                x=state.x + dq_free,
                x_prev=state.x_prev,
                R=state.R,
                R_prev=state.R_prev,
            )

        is_ang = cache[2]
        lin_mask = (~is_ang).unsqueeze(-1).to(dq.dtype)
        ang_mask = is_ang.unsqueeze(-1).to(dq.dtype)

        x_new = state.x + dq_free * lin_mask
        d_omega = dq_free * ang_mask
        R_delta = so3_exp(d_omega)
        R_new = torch.bmm(R_delta, state.R)
        return UnifiedState(
            x=x_new,
            x_prev=state.x_prev,
            R=R_new,
            R_prev=state.R_prev,
        )

    def energy(self, state: UnifiedState, dq_tangent: Optional[Tensor] = None) -> Tensor:
        """Evaluate exact total variational incremental potential E(state (+) dq_tangent).

        Passing `dq_tangent = zeros(N, 3, requires_grad=True)` yields the exact tangent-space
        Riemannian gradient g_i = dE / d(dq_i) directly via torch.autograd.grad, including
        exact SO(3) left-trivialized torques for rigid bodies and Cosserat frames!
        """
        st = self.retract(state, dq_tangent) if dq_tangent is not None else state
        dtype = st.x.dtype
        device = st.x.device
        inv_h2 = 1.0 / (self.dt * self.dt)
        total = torch.zeros((), dtype=dtype, device=device)

        cache = self._get_node_index_cache()
        free_lin = cache[4]
        free_lin_idx = cache[5]
        free_ang_idx = cache[6]

        # 0a. Linear inertial incremental potential: 0.5 / h^2 * sum m_i ||x_i - x_tilde_i||^2
        if free_lin_idx.numel() > 0:
            diff = st.x[free_lin_idx] - self.x_tilde[free_lin_idx]
            total = total + 0.5 * inv_h2 * (self.mass[free_lin_idx] * (diff * diff).sum(dim=-1)).sum()

        # 0b. Rotational inertial incremental potential on SO(3):
        #     0.5 / h^2 * sum theta_body^T I_body theta_body, theta_body = log(R_tilde^T R)
        if free_ang_idx.numel() > 0:
            R_rel = torch.bmm(self.R_tilde[free_ang_idx].transpose(-1, -2), st.R[free_ang_idx])
            theta_body = so3_log(R_rel)
            I_b = self.inertia_body[free_ang_idx]
            total = total + 0.5 * inv_h2 * (I_b * theta_body * theta_body).sum()

        # 1a. Nonlinear 2D Cloth Membrane (Stable Neo-Hookean, Smith et al. 2018 / NeDO)
        if self.triangles is not None and self.triangles.numel() > 0:
            assert self.tri_Dm_inv is not None and self.tri_area is not None
            assert self.tri_mu is not None and self.tri_lam is not None
            x0 = st.x[self.triangles[:, 0]]
            x1 = st.x[self.triangles[:, 1]]
            x2 = st.x[self.triangles[:, 2]]
            Ds = torch.stack([x1 - x0, x2 - x0], dim=-1)  # (T, 3, 2)
            F_mat = torch.bmm(Ds, self.tri_Dm_inv)  # (T, 3, 2)
            # Right Cauchy-Green invariants: I2 = ||F||_F^2, area ratio J = ||f0 x f1||
            f0, f1 = F_mat[:, :, 0], F_mat[:, :, 1]
            I2 = (F_mat * F_mat).sum(dim=(-1, -2))
            cross_f = torch.linalg.cross(f0, f1, dim=-1)
            J = torch.sqrt((cross_f * cross_f).sum(dim=-1) + 1e-12)
            mu = self.tri_mu
            lam = self.tri_lam
            # Cancellation-free Stable Neo-Hookean (exact algebraic identity to alpha=1+mu/lam form,
            # avoiding catastrophic FP32 subtraction of 0.5*lam*(1-alpha)^2 at high stiffness_contrast):
            psi = 0.5 * mu * (I2 - 2.0 * J) + 0.5 * lam * (J - 1.0) ** 2
            total = total + (self.tri_area * psi).sum()

        # 1b. Nonlinear Discrete Hinge Bending (SO(3)-invariant dihedral angle energy)
        if self.bend_quads is not None and self.bend_quads.numel() > 0:
            assert self.bend_rest_angle is not None and self.bend_stiffness is not None
            p0 = st.x[self.bend_quads[:, 0]]
            p1 = st.x[self.bend_quads[:, 1]]
            p2 = st.x[self.bend_quads[:, 2]]
            p3 = st.x[self.bend_quads[:, 3]]
            e = p1 - p0
            e_hat, e_len = safe_unit(e, eps=1e-8)
            n1_raw = torch.linalg.cross(p2 - p0, e, dim=-1)
            n2_raw = torch.linalg.cross(e, p3 - p0, dim=-1)
            n1, _ = safe_unit(n1_raw, eps=1e-8)
            n2, _ = safe_unit(n2_raw, eps=1e-8)
            cos_th = (n1 * n2).sum(dim=-1)
            sin_th = (torch.linalg.cross(n1, n2, dim=-1) * e_hat).sum(dim=-1)
            # Smooth small-to-large angle residual 1 - cos(theta - theta0) + 0.5*(sin diff)^2
            c0 = torch.cos(self.bend_rest_angle)
            s0 = torch.sin(self.bend_rest_angle)
            cos_diff = cos_th * c0 + sin_th * s0
            psi_b = (1.0 - cos_diff) * e_len.squeeze(-1)
            total = total + (self.bend_stiffness * psi_b).sum()

        # 2. Volumetric 3D Tetrahedral FEM (Stable Neo-Hookean, inversion-safe!)
        if self.tets is not None and self.tets.numel() > 0:
            assert self.tet_Dm_inv is not None and self.tet_vol is not None
            assert self.tet_mu is not None and self.tet_lam is not None
            x0 = st.x[self.tets[:, 0]]
            x1 = st.x[self.tets[:, 1]]
            x2 = st.x[self.tets[:, 2]]
            x3 = st.x[self.tets[:, 3]]
            Ds = torch.stack([x1 - x0, x2 - x0, x3 - x0], dim=-1)  # (K, 3, 3)
            F3 = torch.bmm(Ds, self.tet_Dm_inv)
            I2 = (F3 * F3).sum(dim=(-1, -2))
            J = torch.linalg.det(F3)
            mu = self.tet_mu
            lam = self.tet_lam
            psi = 0.5 * mu * (I2 - 2.0 * J - 1.0) + 0.5 * lam * (J - 1.0) ** 2
            total = total + (self.tet_vol * psi).sum()

        # 3. 1D Cosserat Elastic Rod (Stretch/Shear + Darboux Bend/Twist)
        if self.rod_segs is not None and self.rod_segs.numel() > 0:
            assert self.rod_rest_len is not None and self.rod_k_stretch is not None
            p0 = st.x[self.rod_segs[:, 0]]
            p1 = st.x[self.rod_segs[:, 1]]
            d3 = st.R[self.rod_segs[:, 2], :, 2]  # material tangent director d3
            l0 = self.rod_rest_len.unsqueeze(-1)
            c_ss = (p1 - p0) / l0 - d3
            total = total + 0.5 * (self.rod_k_stretch * self.rod_rest_len * (c_ss * c_ss).sum(dim=-1)).sum()

        if self.rod_darboux_pairs is not None and self.rod_darboux_pairs.numel() > 0:
            assert self.rod_darboux_rest is not None and self.rod_k_bend_twist is not None
            Ra = st.R[self.rod_darboux_pairs[:, 0]]
            Rb = st.R[self.rod_darboux_pairs[:, 1]]
            omega = so3_log(torch.bmm(Ra.transpose(-1, -2), Rb)) - self.rod_darboux_rest
            total = total + 0.5 * (self.rod_k_bend_twist * omega * omega).sum()

        # 4. 6-DOF Rigid Glue Bonds (Fracture / Structural Equilibrium)
        if self.glue_bonds is not None and self.glue_bonds.numel() > 0:
            assert (
                self.glue_r_local_a is not None
                and self.glue_r_local_b is not None
                and self.glue_R_rel0 is not None
                and self.glue_k_pos is not None
                and self.glue_k_rot is not None
            )
            pa = st.x[self.glue_bonds[:, 0]]
            Ra = st.R[self.glue_bonds[:, 1]]
            pb = st.x[self.glue_bonds[:, 2]]
            Rb = st.R[self.glue_bonds[:, 3]]
            xa = pa + torch.bmm(Ra, self.glue_r_local_a.unsqueeze(-1)).squeeze(-1)
            xb = pb + torch.bmm(Rb, self.glue_r_local_b.unsqueeze(-1)).squeeze(-1)
            dp = xa - xb
            e_pos = 0.5 * (self.glue_k_pos * (dp * dp).sum(dim=-1)).sum()
            # Rotational weld error: log(R_rel0^T Ra^T Rb)
            R_err = torch.bmm(
                self.glue_R_rel0.transpose(-1, -2),
                torch.bmm(Ra.transpose(-1, -2), Rb),
            )
            w_err = so3_log(R_err)
            e_rot = 0.5 * (self.glue_k_rot * (w_err * w_err).sum(dim=-1)).sum()
            total = total + e_pos + e_rot

        # 5. Two-Way Rigid <-> Deformable Dirac Coupling Ports
        if self.dirac_ports is not None and self.dirac_ports.numel() > 0:
            assert self.dirac_r_local_a is not None and self.dirac_k is not None
            pa = st.x[self.dirac_ports[:, 0]]
            Ra = st.R[self.dirac_ports[:, 1]]
            pb = st.x[self.dirac_ports[:, 2]]
            xa = pa + torch.bmm(Ra, self.dirac_r_local_a.unsqueeze(-1)).squeeze(-1)
            dp = xa - pb
            total = total + 0.5 * (self.dirac_k * (dp * dp).sum(dim=-1)).sum()

        # 6. Soft Pins
        if self.pin_idx is not None and self.pin_idx.numel() > 0:
            assert self.pin_target is not None and self.pin_k is not None
            dp = st.x[self.pin_idx] - self.pin_target
            total = total + 0.5 * (self.pin_k * (dp * dp).sum(dim=-1)).sum()

        # 7. Smooth Contact Barriers + Mollified Coulomb Friction
        total = total + self._contact_and_friction_energy(st, free_lin_idx)

        # 8. Variational Implicit Fluid (Near-Incompressible Bulk Density + Shear Viscosity + Buoyancy)
        if self.fluid_nodes is not None and self.fluid_nodes.numel() > 0:
            total = total + self._fluid_energy(st)

        # 9. Grade-0 Scalar Field (Coarse-Brick Fluid Poisson / Thermal / 4D Helmholtz Acoustics)
        #    + Cross-Grade FSI / Vibro-Acoustic normal-flux coupling
        if self.scalar_nodes is not None and self.scalar_nodes.numel() > 0:
            total = total + self._scalar_field_and_fsi_energy(st)
        return total

    def _barrier(self, d: Tensor) -> Tensor:
        """C^2 cubic repulsion (finite under penetration for training) or IPC log-barrier."""
        d_hat = self.contacts.d_hat
        kappa = self.contacts.kappa
        if self.contacts.use_ipc_log_barrier:
            active = d < d_hat
            d_safe = d.clamp_min(1e-7)
            gap = d_safe - d_hat
            b = -gap * gap * torch.log(d_safe / d_hat)
            return torch.where(active, kappa * b, torch.zeros_like(d))
        # NeDO-style C^2 cubic contact energy: kappa * max(d_hat - d, 0)^3 / d_hat
        pen = F.relu(d_hat - d)
        return (kappa / max(d_hat, 1e-6)) * (pen * pen * pen)

    def _mollified_friction(self, dp_tan: Tensor, fn: Tensor) -> Tensor:
        """IPC-style C^1 mollified Coulomb friction potential (Li et al. 2020)."""
        if self.contacts.friction_mu <= 0.0:
            return torch.zeros((), dtype=dp_tan.dtype, device=dp_tan.device)
        eps_u = self.contacts.friction_eps_v * self.dt
        u_norm = torch.sqrt((dp_tan * dp_tan).sum(dim=-1) + 1e-24)
        # f0(u) = -u^3 / (3 eps^2) + u^2 / eps for u < eps, else u - eps/3
        f0 = torch.where(
            u_norm < eps_u,
            -(u_norm**3) / (3.0 * eps_u * eps_u) + (u_norm * u_norm) / eps_u,
            u_norm - eps_u / 3.0,
        )
        return (self.contacts.friction_mu * fn.detach() * f0).sum()

    def _contact_and_friction_energy(self, st: UnifiedState, free_lin: Tensor) -> Tensor:
        dtype = st.x.dtype
        device = st.x.device
        e_c = torch.zeros((), dtype=dtype, device=device)
        has_planes_or_spheres = bool(self.contacts.planes) or bool(self.contacts.spheres)
        has_rigid_pairs = (
            self.rigid_pairs is not None
            and self.rigid_radius is not None
            and self.rigid_pairs.shape[0] > 1
        )
        has_vt = self.contacts.vt_pairs is not None and self.contacts.vt_pairs.numel() > 0
        if not (has_planes_or_spheres or has_rigid_pairs or has_vt):
            return e_c

        if free_lin.dtype == torch.bool:
            free_idx = torch.nonzero(free_lin, as_tuple=False).squeeze(-1)
        else:
            free_idx = free_lin
        if free_idx.numel() == 0:
            return e_c

        # Per-node contact radius (0 for cloth/tet points, rigid_radius for rigid bodies).
        if has_planes_or_spheres:
            radii = torch.zeros(self.num_nodes, dtype=dtype, device=device)
            if self.rigid_pairs is not None and self.rigid_radius is not None and self.rigid_pairs.numel() > 0:
                radii[self.rigid_pairs[:, 0]] = self.rigid_radius

            x_free = st.x[free_idx]
            x_prev_free = st.x_prev[free_idx]
            r_free = radii[free_idx]
            dx_free = x_free - x_prev_free

        # Static planes
        for pl in self.contacts.planes:
            d = ((x_free - pl.point) * pl.normal).sum(dim=-1) - r_free
            e_c = e_c + self._barrier(d).sum()
            if self.contacts.friction_mu > 0.0:
                pen = F.relu(self.contacts.d_hat - d)
                fn = 3.0 * (self.contacts.kappa / max(self.contacts.d_hat, 1e-6)) * (pen * pen)
                dx_n = (dx_free * pl.normal).sum(dim=-1, keepdim=True) * pl.normal
                e_c = e_c + self._mollified_friction(dx_free - dx_n, fn)

        # Static spheres
        for sph in self.contacts.spheres:
            diff = x_free - sph.center
            n_hat, dist_c = safe_unit(diff, eps=1e-8)
            d = dist_c.squeeze(-1) - (sph.radius + r_free)
            e_c = e_c + self._barrier(d).sum()
            if self.contacts.friction_mu > 0.0:
                pen = F.relu(self.contacts.d_hat - d)
                fn = 3.0 * (self.contacts.kappa / max(self.contacts.d_hat, 1e-6)) * (pen * pen)
                dx_n = (dx_free * n_hat).sum(dim=-1, keepdim=True) * n_hat
                e_c = e_c + self._mollified_friction(dx_free - dx_n, fn)

        # Rigid-Rigid sphere contact pairs (handles rigid stacking & collisions natively!)
        if self.rigid_pairs is not None and self.rigid_radius is not None and self.rigid_pairs.shape[0] > 1:
            lin_ids = self.rigid_pairs[:, 0]
            M = lin_ids.shape[0]
            # Vectorized upper triangle pairs
            ii, jj = torch.triu_indices(M, M, offset=1, device=device)
            pa = st.x[lin_ids[ii]]
            pb = st.x[lin_ids[jj]]
            diff = pa - pb
            _, dist = safe_unit(diff, eps=1e-8)
            d = dist.squeeze(-1) - (self.rigid_radius[ii] + self.rigid_radius[jj])
            e_c = e_c + self._barrier(d).sum()

        # Vertex-Triangle self/multi-layer contact pairs
        if self.contacts.vt_pairs is not None and self.contacts.vt_pairs.numel() > 0:
            vp = st.x[self.contacts.vt_pairs[:, 0]]
            ta = st.x[self.contacts.vt_pairs[:, 1]]
            tb = st.x[self.contacts.vt_pairs[:, 2]]
            tc = st.x[self.contacts.vt_pairs[:, 3]]
            # Barycentric centroid projection + triangle plane normal distance (smooth & fast for PyTorch)
            ab = tb - ta
            ac = tc - ta
            n_tri, _ = safe_unit(torch.linalg.cross(ab, ac, dim=-1), eps=1e-8)
            # Closest point on triangle plane clamped to triangle disk (smooth proxy for batching)
            centroid = (ta + tb + tc) / 3.0
            diff = vp - centroid
            dist_n = (diff * n_tri).sum(dim=-1).abs()
            rad_tri = torch.linalg.norm(ta - centroid, dim=-1).clamp_min(1e-4)
            in_plane = torch.linalg.norm(diff - (diff * n_tri).sum(dim=-1, keepdim=True) * n_tri, dim=-1)
            # Smooth distance to triangle patch: sqrt(dist_n^2 + relu(in_plane - rad)^2)
            excess = F.relu(in_plane - rad_tri)
            d_vt = torch.sqrt(dist_n * dist_n + excess * excess + 1e-12)
            e_c = e_c + self._barrier(d_vt).sum()

        return e_c

    def _fluid_energy(self, st: UnifiedState) -> Tensor:
        """Variational implicit near-incompressible fluid (Poly6 bulk + shear viscosity + rigid buoyancy)."""
        assert self.fluid_nodes is not None
        fnodes = self.fluid_nodes
        xf = st.x[fnodes]  # (Nf, 3)
        h2 = max(self.fluid_h * self.fluid_h, 1e-8)

        diff = xf.unsqueeze(1) - xf.unsqueeze(0)  # (Nf, Nf, 3)
        r2 = (diff * diff).sum(dim=-1)  # (Nf, Nf)
        q = F.relu(1.0 - r2 / h2)
        W = q * q * q  # C^2 Poly6 kernel (smooth at r=0 and r=h!)
        rho = W.sum(dim=-1)  # includes self contribution W(0)=1
        comp = F.relu(rho / max(self.fluid_rho0, 1e-6) - 1.0)
        e_f = 0.5 * self.fluid_kappa * (comp * comp).sum()

        # Implicit backward-Euler shear viscosity (exact SPD quadratic energy with fixed x_prev weights)
        if self.fluid_visc > 0.0:
            xf_p = st.x_prev[fnodes]
            diff_p = xf_p.unsqueeze(1) - xf_p.unsqueeze(0)
            r2_p = (diff_p * diff_p).sum(dim=-1)
            q_p = F.relu(1.0 - r2_p / h2)
            w_p = (q_p * q_p * q_p).detach()
            dx = xf - xf_p
            ddx = dx.unsqueeze(1) - dx.unsqueeze(0)
            # Factor 0.25 because each unordered pair (i,j) appears twice in (Nf, Nf)
            e_f = e_f + 0.25 * (self.fluid_visc / self.dt) * (w_p * (ddx * ddx).sum(dim=-1)).sum()

        # Two-way fluid <-> dynamic rigid sphere buoyancy/splash barrier (Newton's 3rd law exact!)
        if (
            self.fluid_rigid_coupling
            and self.rigid_pairs is not None
            and self.rigid_radius is not None
            and self.rigid_pairs.numel() > 0
        ):
            xr = st.x[self.rigid_pairs[:, 0]]  # (M, 3)
            diff_fr = xf.unsqueeze(1) - xr.unsqueeze(0)  # (Nf, M, 3)
            dist_fr = torch.sqrt((diff_fr * diff_fr).sum(dim=-1) + 1e-12)
            d_fr = dist_fr - self.rigid_radius.unsqueeze(0)
            e_f = e_f + self._barrier(d_fr).sum()

        return e_f

    def _scalar_field_and_fsi_energy(self, st: UnifiedState) -> Tensor:
        """Exact quadratic energy for Grade-0 scalar PDEs (Fluid/Thermal/Acoustics) + Cross-Grade FSI."""
        assert self.scalar_nodes is not None
        dtype = st.x.dtype
        device = st.x.device
        e_s = torch.zeros((), dtype=dtype, device=device)
        p_all = st.x[:, 0]  # Grade-0 scalar field embedded in lane 0

        if self.scalar_diag_mass is not None and self.scalar_diag_mass.numel() > 0:
            ps = p_all[self.scalar_nodes]
            e_s = e_s + 0.5 * (self.scalar_diag_mass * ps * ps).sum()

        if self.scalar_rhs is not None and self.scalar_rhs.numel() > 0:
            ps = p_all[self.scalar_nodes]
            e_s = e_s - (self.scalar_rhs * ps).sum()

        if self.scalar_edges is not None and self.scalar_edges.numel() > 0:
            assert self.scalar_edge_cond is not None
            dp = p_all[self.scalar_edges[:, 0]] - p_all[self.scalar_edges[:, 1]]
            e_s = e_s + 0.5 * (self.scalar_edge_cond * dp * dp).sum()

        if self.fsi_links is not None and self.fsi_links.numel() > 0:
            assert self.fsi_normals is not None and self.fsi_k is not None
            ps = p_all[self.fsi_links[:, 0]]
            xs = st.x[self.fsi_links[:, 1]]
            xref = (
                self.fsi_solid_ref
                if self.fsi_solid_ref is not None
                else st.x_prev[self.fsi_links[:, 1]].detach()
            )
            u_n = ((xs - xref) * self.fsi_normals).sum(dim=-1)
            jump = ps - u_n
            e_s = e_s + 0.5 * (self.fsi_k * jump * jump).sum()

        return e_s

    def _scalar_energy_and_grad(self, state: UnifiedState) -> tuple[Tensor, Tensor]:
        """Exact analytical energy & Riemannian gradient for purely quadratic Grade-0 scalar scenes."""
        assert self.scalar_nodes is not None
        dtype = state.x.dtype
        device = state.x.device
        N = self.num_nodes
        p_all = state.x[:, 0]
        e_s = torch.zeros((), dtype=dtype, device=device)
        g0 = torch.zeros(N, dtype=dtype, device=device)

        if self.scalar_diag_mass is not None and self.scalar_diag_mass.numel() > 0:
            ps = p_all[self.scalar_nodes]
            mp = self.scalar_diag_mass * ps
            e_s = e_s + 0.5 * (mp * ps).sum()
            g0 = g0.index_add(0, self.scalar_nodes, mp)

        if self.scalar_rhs is not None and self.scalar_rhs.numel() > 0:
            ps = p_all[self.scalar_nodes]
            e_s = e_s - (self.scalar_rhs * ps).sum()
            g0 = g0.index_add(0, self.scalar_nodes, -self.scalar_rhs)

        if self.scalar_edges is not None and self.scalar_edges.numel() > 0:
            assert self.scalar_edge_cond is not None
            su = self.scalar_edges[:, 0]
            sv = self.scalar_edges[:, 1]
            dp = p_all[su] - p_all[sv]
            flux = self.scalar_edge_cond * dp
            e_s = e_s + 0.5 * (flux * dp).sum()
            g0 = g0.index_add(0, su, flux).index_add(0, sv, -flux)

        lane = self.lane_mask(dtype)
        z = torch.zeros_like(g0)
        g = torch.stack([g0, z, z], dim=-1) * lane
        return e_s, g

    def _scalar_hvp(self, v: Tensor, lane: Tensor) -> Tensor:
        """Exact analytical sparse HVP for purely quadratic Grade-0 scalar scenes (2D or 3D Multi-RHS)."""
        assert self.scalar_nodes is not None
        is_3d = v.ndim == 3
        v_free = v * (lane.unsqueeze(-1) if is_3d else lane)
        p = v_free[:, 0]
        out0 = torch.zeros_like(p)
        if self.scalar_diag_mass is not None and self.scalar_diag_mass.numel() > 0:
            m = self.scalar_diag_mass.to(p.dtype)
            if is_3d:
                m = m.unsqueeze(-1)
            out0 = out0.index_add(0, self.scalar_nodes, m * p[self.scalar_nodes])
        if self.scalar_edges is not None and self.scalar_edges.numel() > 0:
            assert self.scalar_edge_cond is not None
            su = self.scalar_edges[:, 0]
            sv = self.scalar_edges[:, 1]
            c = self.scalar_edge_cond.to(p.dtype)
            if is_3d:
                c = c.unsqueeze(-1)
            flux = c * (p[su] - p[sv])
            out0 = out0.index_add(0, su, flux).index_add(0, sv, -flux)
        z = torch.zeros_like(out0)
        out = torch.stack([out0, z, z], dim=1)
        return out * (lane.unsqueeze(-1) if is_3d else lane)

    def energy_and_grad(
        self, state: UnifiedState, create_graph: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Return (E, g_phys) where g_phys is exact Riemannian tangent gradient (N, 3)."""
        if self.is_pure_scalar_quadratic():
            return self._scalar_energy_and_grad(state)
        dq = torch.zeros_like(state.x, requires_grad=True)
        E = self.energy(state, dq_tangent=dq)
        need_retain = create_graph or state.x.requires_grad or state.R.requires_grad
        (g,) = torch.autograd.grad(E, dq, create_graph=create_graph, retain_graph=need_retain)
        g = g * self.lane_mask(g.dtype)
        return E, g

    def hessian_vec(self, state: UnifiedState, v: Tensor) -> Tensor:
        """Exact matrix-free Riemannian Hessian-vector product H(q) v via forward-over-reverse AD."""
        if self.is_pure_scalar_quadratic():
            return self._scalar_hvp(v, self.lane_mask(v.dtype))
        dq = torch.zeros_like(state.x, requires_grad=True)
        E = self.energy(state, dq_tangent=dq)
        (g,) = torch.autograd.grad(E, dq, create_graph=True)
        lane = self.lane_mask(v.dtype)
        v_free = v * lane
        gv = (g * v_free).sum()
        (hv,) = torch.autograd.grad(gv, dq, retain_graph=False)
        return hv * lane

    def build_cached_hvp(self, state: UnifiedState) -> Callable[[Tensor], Tensor]:
        """Build the autograd energy graph ONCE at `state` and return a fast callable `v -> H(q) v`.

        Eliminates rebuilding `energy()` + `create_graph=True` on every Krylov iteration
        (2.3-2.5x speedup in Linear PCG, Newton-PCG, MINRES, IFT adjoint, and unrolled PCG).
        Supports both 2D `(N, 3)` and batched 3D `(N, 3, K)` multi-RHS inputs.
        """
        if self.is_pure_scalar_quadratic():
            lane = self.lane_mask(state.x.dtype)

            def _scalar_cached_hvp(v: Tensor) -> Tensor:
                ln = lane if v.dtype == lane.dtype else self.lane_mask(v.dtype)
                return self._scalar_hvp(v, ln)

            return _scalar_cached_hvp

        with torch.enable_grad():
            dq = torch.zeros_like(state.x, requires_grad=True)
            E = self.energy(state, dq_tangent=dq)
            (g,) = torch.autograd.grad(E, dq, create_graph=True)
        lane = self.lane_mask(state.x.dtype)

        def _hvp(v: Tensor) -> Tensor:
            with torch.enable_grad():
                if v.ndim == 3:
                    K = v.shape[-1]
                    v_free = v * lane.unsqueeze(-1)
                    # Sum over (N, 3) -> (K,) scalar outputs; compute all K HVPs in one batched call
                    gvs = (g.unsqueeze(-1) * v_free).sum(dim=(0, 1))
                    eye_k = torch.eye(K, dtype=gvs.dtype, device=gvs.device)
                    (hvs,) = torch.autograd.grad(
                        gvs,
                        dq,
                        grad_outputs=eye_k,
                        retain_graph=True,
                        create_graph=v.requires_grad,
                        is_grads_batched=True,
                    )
                    # hvs has shape (K, N, 3) -> permute to (N, 3, K)
                    return hvs.permute(1, 2, 0) * lane.unsqueeze(-1)
                v_free = v * lane
                gv = (g * v_free).sum()
                (hv,) = torch.autograd.grad(
                    gv, dq, retain_graph=True, create_graph=v.requires_grad
                )
                return hv * lane

        return _hvp

    @torch.no_grad()
    def build_sheaf_graph(self, state: UnifiedState) -> SheafGraph:
        """Assemble the exact O(3)-equivariant local SPD metric D_phys and Sheaf edges."""
        N = self.num_nodes
        dtype = state.x.dtype
        device = state.x.device
        inv_h2 = 1.0 / (self.dt * self.dt)
        eye3 = torch.eye(3, dtype=dtype, device=device)

        # 1. Assemble diagonal 3x3 SPD metric D_phys = M/h^2 + K_diag
        D_mass = torch.zeros((N, 3, 3), dtype=dtype, device=device)
        idx_cache = self._get_node_index_cache()
        is_ang = idx_cache[2]
        is_scalar = idx_cache[3]
        lin_ids = idx_cache[7]
        ang_ids = idx_cache[8]

        if lin_ids.numel() > 0:
            m_l = (self.mass[lin_ids] * inv_h2).clamp_min(1e-6)
            D_mass[lin_ids] = m_l[:, None, None] * eye3
        if ang_ids.numel() > 0:
            # World inertia tensor I_world = R diag(I_body) R^T (exact O(3)-equivariant!)
            Ra = state.R[ang_ids]
            Ib = (self.inertia_body[ang_ids] * inv_h2).clamp_min(1e-6)
            I_w = torch.bmm(Ra * Ib.unsqueeze(-2), Ra.transpose(-1, -2))
            D_mass[ang_ids] = I_w

        D_stiff = torch.zeros((N, 3, 3), dtype=dtype, device=device)
        D_ext = torch.zeros((N, 3, 3), dtype=dtype, device=device)

        # Edge stiffness contributions to D_stiff (anisotropic along edge direction e_hat e_hat^T!)
        src_list: list[Tensor] = []
        dst_list: list[Tensor] = []
        k_list: list[Tensor] = []
        l_list: list[Tensor] = []
        dir_list: list[Tensor] = []
        strain_list: list[Tensor] = []
        kind_list: list[Tensor] = []
        iso_list: list[Tensor] = []
        k_rot_list: list[Tensor] = []
        aniso_list: list[Tensor] = []
        mid_list: list[Optional[Tensor]] = []
        j_src_list: list[Optional[Tensor]] = []
        j_dst_list: list[Optional[Tensor]] = []

        # Exact O(3)-equivariant anisotropic 3x3 diagonal Hessian for 2D Stable Neo-Hookean triangles!
        # In-plane:  A * (mu * ||b_i||^2 * P_tan + lam * (g_i g_i^T)), where g_i = F @ b_i
        # Normal:    A * max(lam * (J - 1), 0) * ||b_i||^2 * (n n^T)  (0 at rest, exact stress-stiffness under tension!)
        if self.triangles is not None and self.triangles.numel() > 0:
            assert (
                self.tri_Dm_inv is not None
                and self.tri_area is not None
                and self.tri_mu is not None
                and self.tri_lam is not None
            )
            x0 = state.x[self.triangles[:, 0]]
            x1 = state.x[self.triangles[:, 1]]
            x2 = state.x[self.triangles[:, 2]]
            Ds = torch.stack([x1 - x0, x2 - x0], dim=-1)  # (T, 3, 2)
            F_mat = torch.bmm(Ds, self.tri_Dm_inv)  # (T, 3, 2)
            f0, f1 = F_mat[:, :, 0], F_mat[:, :, 1]
            cross_f = torch.linalg.cross(f0, f1, dim=-1)
            n_tri, J_col = safe_unit(cross_f, eps=1e-8)  # (T, 3), (T, 1)
            J_tri = J_col.squeeze(-1)
            nn_t = torch.bmm(n_tri.unsqueeze(-1), n_tri.unsqueeze(-2))  # (T, 3, 3)
            P_tan = eye3.unsqueeze(0) - nn_t  # rank-2 tangent projector (exact O(3)-equivariant!)
            # Geometric stress stiffness in normal direction: mu + lam*(J - alpha) = lam*(J - 1)
            # Plus smooth safeguard ONLY for collapsed/degenerate triangles (J < 0.5) to avoid training spikes!
            collapse_w = F.relu(1.0 - J_tri / 0.5)
            k_norm_mat = F.relu(self.tri_lam * (J_tri - 1.0)) + 0.05 * self.tri_mu * collapse_w

            # Shape function gradients in 2D ref frame: b1 = row0(Dm_inv), b2 = row1(Dm_inv), b0 = -(b1 + b2)
            b1 = self.tri_Dm_inv[:, 0, :]  # (T, 2)
            b2 = self.tri_Dm_inv[:, 1, :]  # (T, 2)
            b0 = -(b1 + b2)
            for local_i, bi in enumerate((b0, b1, b2)):
                bi_sq = (bi * bi).sum(dim=-1)  # (T,)
                # Tangent vector g_i = F @ b_i in R^3 (exact Jacobian of J w.r.t. x_i up to cofactor)
                g_i = torch.bmm(F_mat, bi.unsqueeze(-1)).squeeze(-1)  # (T, 3)
                gg_t = torch.bmm(g_i.unsqueeze(-1), g_i.unsqueeze(-2))
                # Exact SPD tangent + tension normal 3x3 block:
                K_tri = self.tri_area[:, None, None] * (
                    (self.tri_mu * bi_sq)[:, None, None] * P_tan
                    + self.tri_lam[:, None, None] * gg_t
                    + (k_norm_mat * bi_sq)[:, None, None] * nn_t
                )
                D_stiff.index_add_(0, self.triangles[:, local_i], K_tri)

        # Discrete hinge bending diagonal normal Hessian (anisotropic along hinge triangle normals!)
        if self.bend_quads is not None and self.bend_quads.numel() > 0:
            assert self.bend_stiffness is not None
            p0 = state.x[self.bend_quads[:, 0]]
            p1 = state.x[self.bend_quads[:, 1]]
            p2 = state.x[self.bend_quads[:, 2]]
            p3 = state.x[self.bend_quads[:, 3]]
            e = p1 - p0
            _, e_len = safe_unit(e, eps=1e-8)
            n1, a1 = safe_unit(torch.linalg.cross(p2 - p0, e, dim=-1), eps=1e-8)
            n2, a2 = safe_unit(torch.linalg.cross(e, p3 - p0, dim=-1), eps=1e-8)
            h1 = (a1.squeeze(-1) / e_len.squeeze(-1).clamp_min(1e-4)).clamp_min(1e-3)
            h2 = (a2.squeeze(-1) / e_len.squeeze(-1).clamp_min(1e-4)).clamp_min(1e-3)
            kb = self.bend_stiffness * e_len.squeeze(-1)
            K_b2 = (kb / (h1 * h1))[:, None, None] * torch.bmm(n1.unsqueeze(-1), n1.unsqueeze(-2))
            K_b3 = (kb / (h2 * h2))[:, None, None] * torch.bmm(n2.unsqueeze(-1), n2.unsqueeze(-2))
            K_b01 = 0.5 * (K_b2 + K_b3)
            D_stiff.index_add_(0, self.bend_quads[:, 2], K_b2)
            D_stiff.index_add_(0, self.bend_quads[:, 3], K_b3)
            D_stiff.index_add_(0, self.bend_quads[:, 0], K_b01)
            D_stiff.index_add_(0, self.bend_quads[:, 1], K_b01)

        # Exact analytical FEM diagonal Hessian scale for 3D tets: V * (mu + lam) * ||grad N_i||^2
        if self.tets is not None and self.tets.numel() > 0:
            assert (
                self.tet_Dm_inv is not None
                and self.tet_vol is not None
                and self.tet_mu is not None
                and self.tet_lam is not None
            )
            b1 = self.tet_Dm_inv[:, 0, :]  # (K, 3)
            b2 = self.tet_Dm_inv[:, 1, :]  # (K, 3)
            b3 = self.tet_Dm_inv[:, 2, :]  # (K, 3)
            b0 = -(b1 + b2 + b3)
            k_mat = self.tet_vol * (self.tet_mu + self.tet_lam)
            for local_i, bi in enumerate((b0, b1, b2, b3)):
                k_node = k_mat * (bi * bi).sum(dim=-1)
                D_stiff.index_add_(0, self.tets[:, local_i], k_node[:, None, None] * eye3)

        if self.base_edges_src is not None and self.base_edges_src.numel() > 0:
            assert (
                self.base_edges_dst is not None
                and self.base_edges_rest_len is not None
                and self.base_edges_k is not None
                and self.base_edges_kind is not None
            )
            diff = state.x[self.base_edges_dst] - state.x[self.base_edges_src]
            e_hat, cur_len = safe_unit(diff, eps=1e-8)
            strain = (cur_len.squeeze(-1) - self.base_edges_rest_len) / self.base_edges_rest_len.clamp_min(1e-6)
            ke = self.base_edges_k
            # Only add edge spring stiffness to D_stiff if not already covered by exact FEM triangles/tets
            if (self.triangles is None or self.triangles.numel() == 0) and (
                self.tets is None or self.tets.numel() == 0
            ):
                K_e = ke[:, None, None] * (
                    0.75 * torch.bmm(e_hat.unsqueeze(-1), e_hat.unsqueeze(-2)) + 0.25 * eye3
                )
                D_stiff.index_add_(0, self.base_edges_src, K_e)
                D_stiff.index_add_(0, self.base_edges_dst, K_e)

            src_list.append(self.base_edges_src)
            dst_list.append(self.base_edges_dst)
            k_list.append(ke)
            l_list.append(self.base_edges_rest_len)
            dir_list.append(e_hat)
            strain_list.append(strain)
            kind_list.append(self.base_edges_kind)
            default_iso = (
                0.5
                if (self.tets is not None and self.tets.numel() > 0)
                else (
                    1.0
                    if (self.triangles is not None and self.triangles.numel() > 0)
                    else 0.05
                )
            )
            iso_val = (
                self.base_edges_iso
                if self.base_edges_iso is not None
                else torch.full_like(ke, default_iso)
            )
            iso_list.append(iso_val)
            k_rot_list.append(torch.zeros_like(ke))
            aniso_list.append((1.0 - iso_val).clamp(0.0, 1.0))
            mid_list.append(None)
            j_src_list.append(None)
            j_dst_list.append(None)

        # Rod stretch/shear & Darboux stiffness
        if self.rod_segs is not None and self.rod_segs.numel() > 0:
            assert self.rod_rest_len is not None and self.rod_k_stretch is not None
            k_s = self.rod_k_stretch / self.rod_rest_len.clamp_min(1e-6)
            K_lin = k_s[:, None, None] * eye3
            D_stiff.index_add_(0, self.rod_segs[:, 0], K_lin)
            D_stiff.index_add_(0, self.rod_segs[:, 1], K_lin)
            K_rod_frame = (self.rod_k_stretch * self.rod_rest_len)[:, None, None] * eye3
            D_stiff.index_add_(0, self.rod_segs[:, 2], K_rod_frame)
            D_ext.index_add_(0, self.rod_segs[:, 2], K_rod_frame)

        if self.rod_darboux_pairs is not None and self.rod_darboux_pairs.numel() > 0:
            assert self.rod_k_bend_twist is not None
            k_avg = self.rod_k_bend_twist.mean(dim=-1)
            k_max = self.rod_k_bend_twist.max(dim=-1).values.clamp_min(1e-12)
            k_min = self.rod_k_bend_twist.min(dim=-1).values.clamp_min(0.0)
            K_d = k_avg[:, None, None] * eye3
            D_stiff.index_add_(0, self.rod_darboux_pairs[:, 0], K_d)
            D_stiff.index_add_(0, self.rod_darboux_pairs[:, 1], K_d)
            src_list.append(self.rod_darboux_pairs[:, 0])
            dst_list.append(self.rod_darboux_pairs[:, 1])
            k_list.append(k_avg)
            l_list.append(torch.ones_like(k_avg))
            dir_list.append(torch.zeros((k_avg.shape[0], 3), dtype=dtype, device=device))
            strain_list.append(torch.zeros_like(k_avg))
            kind_list.append(torch.full_like(self.rod_darboux_pairs[:, 0], EDGE_BENDING))
            iso_list.append(torch.full_like(k_avg, 0.5))
            k_rot_list.append(k_avg)
            aniso_list.append((1.0 - k_min / k_max).clamp(0.0, 1.0))
            mid_list.append(None)
            j_src_list.append(None)
            j_dst_list.append(None)

        # 6x6 Rigid diagonal blocks + Glue bonds + Dirac coupling ports
        D_rigid6 = None
        if self.rigid_pairs is not None and self.rigid_pairs.numel() > 0:
            M = self.rigid_pairs.shape[0]
            D_rigid6 = torch.zeros((M, 6, 6), dtype=dtype, device=device)
            D_rigid6[:, :3, :3] = D_mass[self.rigid_pairs[:, 0]]
            D_rigid6[:, 3:, 3:] = D_mass[self.rigid_pairs[:, 1]]
            # Lookup map from linear node idx -> rigid index
            lin_to_rigid = torch.full((N,), -1, dtype=torch.long, device=device)
            lin_to_rigid[self.rigid_pairs[:, 0]] = torch.arange(M, device=device)
        else:
            lin_to_rigid = None

        if self.glue_bonds is not None and self.glue_bonds.numel() > 0:
            assert (
                self.glue_r_local_a is not None
                and self.glue_r_local_b is not None
                and self.glue_k_pos is not None
                and self.glue_k_rot is not None
            )
            Ra = state.R[self.glue_bonds[:, 1]]
            Rb = state.R[self.glue_bonds[:, 3]]
            ra_w = torch.bmm(Ra, self.glue_r_local_a.unsqueeze(-1)).squeeze(-1)
            rb_w = torch.bmm(Rb, self.glue_r_local_b.unsqueeze(-1)).squeeze(-1)
            kp = self.glue_k_pos
            kr = self.glue_k_rot
            # Linear + angular Hessian contributions (exact lever arm [r]_x^T [r]_x)
            Sa = skew(ra_w)
            Sb = skew(rb_w)
            K_p = kp[:, None, None] * eye3
            D_stiff.index_add_(0, self.glue_bonds[:, 0], K_p)
            D_stiff.index_add_(0, self.glue_bonds[:, 2], K_p)
            D_stiff.index_add_(0, self.glue_bonds[:, 1], kp[:, None, None] * torch.bmm(Sa.transpose(-1, -2), Sa) + kr[:, None, None] * eye3)
            D_stiff.index_add_(0, self.glue_bonds[:, 3], kp[:, None, None] * torch.bmm(Sb.transpose(-1, -2), Sb) + kr[:, None, None] * eye3)

            if D_rigid6 is not None and lin_to_rigid is not None:
                for col_l, r_w in [(0, ra_w), (2, rb_w)]:
                    ridx = lin_to_rigid[self.glue_bonds[:, col_l]]
                    valid = ridx >= 0
                    if valid.any():
                        rv = ridx[valid]
                        S = skew(r_w[valid])
                        kv = kp[valid][:, None, None]
                        krv = kr[valid][:, None, None]
                        D_rigid6.index_add_(0, rv, torch.cat([
                            torch.cat([kv * eye3, -kv * S], dim=-1),
                            torch.cat([kv * S, kv * torch.bmm(S.transpose(-1, -2), S) + krv * eye3], dim=-1),
                        ], dim=-2))

            # Add translational and rotational sheaf edges between bonded bodies
            xa_g = state.x[self.glue_bonds[:, 0]] + ra_w
            xb_g = state.x[self.glue_bonds[:, 2]] + rb_w
            mid_g = 0.5 * (xa_g + xb_g)
            r2_eff = 0.5 * ((ra_w * ra_w).sum(dim=-1) + (rb_w * rb_w).sum(dim=-1)).clamp_min(1e-8)
            aniso_g = ((kp * r2_eff - kr).abs() / (kp * r2_eff + kr).clamp_min(1e-12)).clamp(0.0, 1.0)
            diff_ab = state.x[self.glue_bonds[:, 2]] - state.x[self.glue_bonds[:, 0]]
            e_hat, cur_l = safe_unit(diff_ab, eps=1e-8)
            src_list.append(self.glue_bonds[:, 0])
            dst_list.append(self.glue_bonds[:, 2])
            k_list.append(kp)
            l_list.append(cur_l.squeeze(-1).clamp_min(1e-4))
            dir_list.append(e_hat)
            strain_list.append(torch.zeros_like(kp))
            kind_list.append(torch.full_like(self.glue_bonds[:, 0], EDGE_COUPLING))
            iso_list.append(torch.full_like(kp, 1.0))
            k_rot_list.append(torch.zeros_like(kp))
            aniso_list.append(aniso_g)
            mid_list.append(mid_g)
            j_src_list.append(None)
            j_dst_list.append(None)

            src_list.append(self.glue_bonds[:, 1])
            dst_list.append(self.glue_bonds[:, 3])
            k_list.append(kr)
            l_list.append(torch.ones_like(kr))
            dir_list.append(torch.zeros_like(e_hat))
            strain_list.append(torch.zeros_like(kr))
            kind_list.append(torch.full_like(self.glue_bonds[:, 1], EDGE_COUPLING))
            iso_list.append(torch.full_like(kr, 1.0))
            k_rot_list.append(kr)
            aniso_list.append(aniso_g)
            mid_list.append(mid_g)
            j_src_list.append(None)
            j_dst_list.append(None)

        if self.dirac_ports is not None and self.dirac_ports.numel() > 0:
            assert self.dirac_r_local_a is not None and self.dirac_k is not None
            Ra = state.R[self.dirac_ports[:, 1]]
            ra_w = torch.bmm(Ra, self.dirac_r_local_a.unsqueeze(-1)).squeeze(-1)
            Sa = skew(ra_w)
            kp = self.dirac_k
            K_p = kp[:, None, None] * eye3
            D_stiff.index_add_(0, self.dirac_ports[:, 0], K_p)
            D_stiff.index_add_(0, self.dirac_ports[:, 2], K_p)
            D_stiff.index_add_(0, self.dirac_ports[:, 1], kp[:, None, None] * torch.bmm(Sa.transpose(-1, -2), Sa))
            if D_rigid6 is not None and lin_to_rigid is not None:
                ridx = lin_to_rigid[self.dirac_ports[:, 0]]
                valid = ridx >= 0
                if valid.any():
                    rv = ridx[valid]
                    S = skew(ra_w[valid])
                    kv = kp[valid][:, None, None]
                    D_rigid6.index_add_(0, rv, torch.cat([
                        torch.cat([kv * eye3, -kv * S], dim=-1),
                        torch.cat([kv * S, kv * torch.bmm(S.transpose(-1, -2), S)], dim=-1),
                    ], dim=-2))
            diff_ab = state.x[self.dirac_ports[:, 2]] - state.x[self.dirac_ports[:, 0]]
            e_hat, cur_l = safe_unit(diff_ab, eps=1e-8)
            src_list.append(self.dirac_ports[:, 0])
            dst_list.append(self.dirac_ports[:, 2])
            k_list.append(kp)
            l_list.append(cur_l.squeeze(-1).clamp_min(1e-4))
            dir_list.append(e_hat)
            strain_list.append(torch.zeros_like(kp))
            kind_list.append(torch.full_like(self.dirac_ports[:, 0], EDGE_COUPLING))
            iso_list.append(torch.full_like(kp, 1.0))
            k_rot_list.append(torch.zeros_like(kp))
            aniso_list.append(torch.zeros_like(kp))
            mid_list.append(None)
            j_src_list.append(None)
            j_dst_list.append(None)

        # Soft pins add isotropic stiffness to diagonal metric and external nodal grounding D_ext
        if self.pin_idx is not None and self.pin_idx.numel() > 0:
            assert self.pin_k is not None
            K_pin = self.pin_k[:, None, None] * eye3
            D_stiff.index_add_(0, self.pin_idx, K_pin)
            D_ext.index_add_(0, self.pin_idx, K_pin)

        # Active contact normal stiffness Hessian contribution (anisotropic along contact normal n n^T!)
        n_before_dyn = len(src_list)
        radii = torch.zeros(N, dtype=dtype, device=device)
        if self.rigid_pairs is not None and self.rigid_radius is not None and self.rigid_pairs.numel() > 0:
            radii[self.rigid_pairs[:, 0]] = self.rigid_radius
        k_c_scale = 6.0 * self.contacts.kappa / max(self.contacts.d_hat, 1e-6)
        eps_u = max(self.contacts.friction_eps_v * self.dt, 1e-6)
        for pl in self.contacts.planes:
            d = ((state.x - pl.point) * pl.normal).sum(dim=-1) - radii
            pen = F.relu(self.contacts.d_hat - d) * ((~is_ang) & (~is_scalar)).to(dtype)
            active = pen > 0.0
            if active.any():
                pen_a = pen[active]
                k_n = k_c_scale * pen_a
                nn_t = torch.outer(pl.normal, pl.normal).unsqueeze(0)
                K_c = k_n[:, None, None] * nn_t
                if self.contacts.friction_mu > 0.0:
                    fn = 3.0 * (self.contacts.kappa / max(self.contacts.d_hat, 1e-6)) * (pen_a * pen_a)
                    dx_a = state.x[active] - state.x_prev[active]
                    dx_t = dx_a - (dx_a * pl.normal).sum(dim=-1, keepdim=True) * pl.normal
                    u_n = torch.linalg.norm(dx_t, dim=-1).clamp_min(eps_u)
                    k_t = self.contacts.friction_mu * fn / u_n
                    K_c = K_c + k_t[:, None, None] * (eye3.unsqueeze(0) - nn_t)
                D_stiff[active] = D_stiff[active] + K_c
                D_ext[active] = D_ext[active] + K_c
                if D_rigid6 is not None and lin_to_rigid is not None:
                    ridx = lin_to_rigid[active]
                    rv_mask = ridx >= 0
                    if rv_mask.any():
                        D_rigid6[ridx[rv_mask], :3, :3] += K_c[rv_mask]

        for sph in self.contacts.spheres:
            diff = state.x - sph.center
            n_hat, dist_c = safe_unit(diff, eps=1e-8)
            d = dist_c.squeeze(-1) - (sph.radius + radii)
            pen = F.relu(self.contacts.d_hat - d) * ((~is_ang) & (~is_scalar)).to(dtype)
            active = pen > 0.0
            if active.any():
                pen_a = pen[active]
                k_n = k_c_scale * pen_a
                nh = n_hat[active]
                nn_t = torch.bmm(nh.unsqueeze(-1), nh.unsqueeze(-2))
                K_c = k_n[:, None, None] * nn_t
                if self.contacts.friction_mu > 0.0:
                    fn = 3.0 * (self.contacts.kappa / max(self.contacts.d_hat, 1e-6)) * (pen_a * pen_a)
                    dx_a = state.x[active] - state.x_prev[active]
                    dx_t = dx_a - (dx_a * nh).sum(dim=-1, keepdim=True) * nh
                    u_n = torch.linalg.norm(dx_t, dim=-1).clamp_min(eps_u)
                    k_t = self.contacts.friction_mu * fn / u_n
                    K_c = K_c + k_t[:, None, None] * (eye3.unsqueeze(0) - nn_t)
                D_stiff[active] = D_stiff[active] + K_c
                D_ext[active] = D_ext[active] + K_c

        # Vertex-Triangle active multi-layer/self contact normal Hessian & contact edges
        if self.contacts.vt_pairs is not None and self.contacts.vt_pairs.numel() > 0:
            vt = self.contacts.vt_pairs
            vp = state.x[vt[:, 0]]
            ta = state.x[vt[:, 1]]
            tb = state.x[vt[:, 2]]
            tc = state.x[vt[:, 3]]
            n_tri, _ = safe_unit(torch.linalg.cross(tb - ta, tc - ta, dim=-1), eps=1e-8)
            centroid = (ta + tb + tc) / 3.0
            diff = vp - centroid
            dist_n = (diff * n_tri).sum(dim=-1).abs()
            rad_tri = torch.linalg.norm(ta - centroid, dim=-1).clamp_min(1e-4)
            in_plane = torch.linalg.norm(diff - (diff * n_tri).sum(dim=-1, keepdim=True) * n_tri, dim=-1)
            excess = F.relu(in_plane - rad_tri)
            d_vt = torch.sqrt(dist_n * dist_n + excess * excess + 1e-12)
            pen = F.relu(self.contacts.d_hat - d_vt)
            active = pen > 0.0
            if active.any():
                k_n = (k_c_scale * pen[active]).clamp_min(1.0)
                nh = n_tri[active]
                nn_t = k_n[:, None, None] * torch.bmm(nh.unsqueeze(-1), nh.unsqueeze(-2))
                D_stiff.index_add_(0, vt[active, 0], nn_t)
                nn_tri_share = (1.0 / 9.0) * nn_t
                D_stiff.index_add_(0, vt[active, 1], nn_tri_share)
                D_stiff.index_add_(0, vt[active, 2], nn_tri_share)
                D_stiff.index_add_(0, vt[active, 3], nn_tri_share)
                # Add contact coupling edge between colliding upper vertex and lower triangle anchor
                ua = vt[active, 0]
                ub = vt[active, 1]
                src_list.append(ua)
                dst_list.append(ub)
                k_list.append(k_n)
                l_list.append(d_vt[active].clamp_min(1e-4))
                dir_list.append(nh)
                strain_list.append(-pen[active] / self.contacts.d_hat)
                kind_list.append(torch.full_like(ua, EDGE_CONTACT))
                iso_list.append(torch.full_like(k_n, 0.05))
                k_rot_list.append(torch.zeros_like(k_n))
                aniso_list.append(torch.full_like(k_n, 0.95))
                mid_list.append(None)
                j_src_list.append(None)
                j_dst_list.append(None)

        # Rigid-rigid active contact edges (critical so AMG coarsens rigid stacks top-to-bottom!)
        if self.rigid_pairs is not None and self.rigid_radius is not None and self.rigid_pairs.shape[0] > 1:
            lin_ids = self.rigid_pairs[:, 0]
            M = lin_ids.shape[0]
            ii, jj = torch.triu_indices(M, M, offset=1, device=device)
            diff = state.x[lin_ids[ii]] - state.x[lin_ids[jj]]
            n_hat, dist = safe_unit(diff, eps=1e-8)
            r_sum = self.rigid_radius[ii] + self.rigid_radius[jj]
            d = dist.squeeze(-1) - r_sum
            pen = F.relu(self.contacts.d_hat - d)
            active = pen > 0.0
            if active.any():
                k_n = (k_c_scale * pen[active]).clamp_min(1.0)
                nh = n_hat[active]
                nn_t = k_n[:, None, None] * torch.bmm(nh.unsqueeze(-1), nh.unsqueeze(-2))
                ua = lin_ids[ii[active]]
                ub = lin_ids[jj[active]]
                D_stiff.index_add_(0, ua, nn_t)
                D_stiff.index_add_(0, ub, nn_t)
                if D_rigid6 is not None:
                    D_rigid6[:, :3, :3].index_add_(0, ii[active], nn_t)
                    D_rigid6[:, :3, :3].index_add_(0, jj[active], nn_t)
                mid_c = 0.5 * (
                    (state.x[ua] - self.rigid_radius[ii[active]].unsqueeze(-1) * nh)
                    + (state.x[ub] + self.rigid_radius[jj[active]].unsqueeze(-1) * nh)
                )
                src_list.append(ua)
                dst_list.append(ub)
                k_list.append(k_n)
                l_list.append(r_sum[active])
                dir_list.append(nh)
                strain_list.append(-pen[active] / self.contacts.d_hat)
                kind_list.append(torch.full_like(ua, EDGE_CONTACT))
                iso_list.append(torch.full_like(k_n, 0.05))
                k_rot_list.append(torch.zeros_like(k_n))
                aniso_list.append(torch.full_like(k_n, 0.95))
                mid_list.append(mid_c)
                j_src_list.append(None)
                j_dst_list.append(None)

        # 8. Variational Implicit Fluid: Gauss-Newton density-gradient Hessian + viscosity + fluid-rigid edges
        if self.fluid_nodes is not None and self.fluid_nodes.numel() > 0:
            fnodes = self.fluid_nodes
            Nf = fnodes.shape[0]
            xf = state.x[fnodes]
            h2 = max(self.fluid_h * self.fluid_h, 1e-8)
            inv_rho0 = 1.0 / max(self.fluid_rho0, 1e-6)

            diff_f = xf.unsqueeze(1) - xf.unsqueeze(0)  # (Nf, Nf, 3)
            r2_f = (diff_f * diff_f).sum(dim=-1)
            q_f = F.relu(1.0 - r2_f / h2)
            W_f = q_f * q_f * q_f
            rho_f = W_f.sum(dim=-1)
            comp_mask = (rho_f > self.fluid_rho0).to(dtype)

            # Exact gradient g_ij = d(rho_i/rho0)/dx_i = -(6 / (rho0 * h^2)) * q^2 * (x_i - x_j)
            g_pair = (-6.0 * inv_rho0 / h2) * (q_f * q_f).unsqueeze(-1) * diff_f  # (Nf, Nf, 3)
            g_self = g_pair.sum(dim=1)  # (Nf, 3)
            # Diagonal Gauss-Newton block per particle i: kappa * [1_{rho_i>rho0} g_i g_i^T + sum_j 1_{rho_j>rho0} g_ji g_ji^T]
            K_self = (self.fluid_kappa * comp_mask)[:, None, None] * torch.bmm(
                g_self.unsqueeze(-1), g_self.unsqueeze(-2)
            )
            # Pair contribution from compressed neighbors j + positive Poly6 radial curvature floor
            g_flat = g_pair * comp_mask.unsqueeze(0).unsqueeze(-1)  # (Nf, Nf, 3)
            K_nbr = self.fluid_kappa * torch.einsum("ija,ijb->iab", g_flat, g_pair)
            comp_val = F.relu(rho_f * inv_rho0 - 1.0)
            # Radial second derivative of q^3 contributes positive stiffness 24/h^4 * q * r^2 when compressed
            k_curv = (
                self.fluid_kappa
                * (24.0 * inv_rho0 / (h2 * h2))
                * ((comp_val.unsqueeze(1) + comp_val.unsqueeze(0)) * q_f * r2_f).sum(dim=-1)
            )
            K_fluid = K_self + K_nbr + k_curv[:, None, None] * eye3

            if self.fluid_visc > 0.0:
                xf_p = state.x_prev[fnodes]
                diff_p = xf_p.unsqueeze(1) - xf_p.unsqueeze(0)
                q_p = F.relu(1.0 - (diff_p * diff_p).sum(dim=-1) / h2)
                w_p = q_p * q_p * q_p
                # Remove self diagonal
                w_sum = (w_p.sum(dim=-1) - 1.0).clamp_min(0.0)
                K_fluid = K_fluid + ((self.fluid_visc / self.dt) * w_sum)[:, None, None] * eye3
            else:
                w_p = W_f

            D_stiff.index_add_(0, fnodes, K_fluid)

            # Build fluid Sheaf edges for upper-triangle pairs within support radius h (enables SA-AMG pressure wave propagation!)
            ii_f, jj_f = torch.triu_indices(Nf, Nf, offset=1, device=device)
            active_f = (q_f[ii_f, jj_f] > 1e-4) | (w_p[ii_f, jj_f] > 1e-4)
            if active_f.any():
                i_a = ii_f[active_f]
                j_a = jj_f[active_f]
                gp_sq = (g_pair[i_a, j_a] * g_pair[i_a, j_a]).sum(dim=-1)
                k_bulk_e = self.fluid_kappa * gp_sq * torch.maximum(comp_mask[i_a], comp_mask[j_a])
                k_visc_e = (self.fluid_visc / self.dt) * w_p[i_a, j_a]
                k_fe = (k_bulk_e + k_visc_e).clamp_min(1e-2)
                d_vec = xf[j_a] - xf[i_a]
                e_hat_f, dist_f = safe_unit(d_vec, eps=1e-8)
                src_list.append(fnodes[i_a])
                dst_list.append(fnodes[j_a])
                k_list.append(k_fe)
                l_list.append(torch.full_like(k_fe, self.fluid_h * 0.65))
                dir_list.append(e_hat_f)
                strain_list.append((dist_f.squeeze(-1) / max(self.fluid_h, 1e-4) - 1.0).clamp(-1.0, 1.0))
                kind_list.append(torch.full_like(fnodes[i_a], EDGE_ELASTIC))
                iso_list.append(torch.full_like(k_fe, 1.0))
                k_rot_list.append(torch.zeros_like(k_fe))
                aniso_list.append(torch.zeros_like(k_fe))
                mid_list.append(None)
                j_src_list.append(None)
                j_dst_list.append(None)

            # Fluid <-> dynamic rigid sphere buoyancy contact Hessian & coupling edges
            if (
                self.fluid_rigid_coupling
                and self.rigid_pairs is not None
                and self.rigid_radius is not None
                and self.rigid_pairs.numel() > 0
            ):
                xr = state.x[self.rigid_pairs[:, 0]]
                diff_fr = xf.unsqueeze(1) - xr.unsqueeze(0)  # (Nf, M, 3)
                n_fr, dist_fr = safe_unit(diff_fr, eps=1e-8)
                d_fr = dist_fr.squeeze(-1) - self.rigid_radius.unsqueeze(0)
                pen_fr = F.relu(self.contacts.d_hat - d_fr)
                act_fr = pen_fr > 0.0
                if act_fr.any():
                    fi, ri = act_fr.nonzero(as_tuple=True)
                    k_n = (k_c_scale * pen_fr[fi, ri]).clamp_min(1.0)
                    nh = n_fr[fi, ri]
                    nn_t = k_n[:, None, None] * torch.bmm(nh.unsqueeze(-1), nh.unsqueeze(-2))
                    ua = fnodes[fi]
                    ub = self.rigid_pairs[ri, 0]
                    D_stiff.index_add_(0, ua, nn_t)
                    D_stiff.index_add_(0, ub, nn_t)
                    if D_rigid6 is not None:
                        D_rigid6[:, :3, :3].index_add_(0, ri, nn_t)
                    src_list.append(ua)
                    dst_list.append(ub)
                    k_list.append(k_n)
                    l_list.append(self.rigid_radius[ri])
                    dir_list.append(nh)
                    strain_list.append(-pen_fr[fi, ri] / self.contacts.d_hat)
                    kind_list.append(torch.full_like(ua, EDGE_COUPLING))
                    iso_list.append(torch.full_like(k_n, 0.05))
                    k_rot_list.append(torch.zeros_like(k_n))
                    aniso_list.append(torch.full_like(k_n, 0.95))
                    mid_list.append(None)
                    j_src_list.append(None)
                    j_dst_list.append(None)

        has_dynamic_edges = len(src_list) > n_before_dyn

        # 9. Grade-0 Scalar Field (Coarse-Brick Fluid Poisson / Thermal / 4D Helmholtz Acoustics)
        #    + Cross-Grade FSI / Vibro-Acoustic normal-flux restriction maps (J_solid = e_0 n^T)
        if self.scalar_nodes is not None and self.scalar_nodes.numel() > 0:
            e0_outer = torch.zeros((3, 3), dtype=dtype, device=device)
            e0_outer[0, 0] = 1.0
            if self.scalar_diag_mass is not None and self.scalar_diag_mass.numel() > 0:
                D_mass.index_add_(0, self.scalar_nodes, self.scalar_diag_mass[:, None, None] * e0_outer)

            if self.scalar_edges is not None and self.scalar_edges.numel() > 0:
                assert self.scalar_edge_cond is not None
                su = self.scalar_edges[:, 0]
                sv = self.scalar_edges[:, 1]
                ce = self.scalar_edge_cond
                D_stiff.index_add_(0, su, ce[:, None, None] * e0_outer)
                D_stiff.index_add_(0, sv, ce[:, None, None] * e0_outer)
                n_se = su.numel()
                len_se = (
                    self.scalar_edge_len
                    if self.scalar_edge_len is not None
                    else torch.ones_like(ce)
                )
                kind_se = (
                    self.scalar_edge_kind
                    if self.scalar_edge_kind is not None
                    else torch.full_like(su, EDGE_SCALAR_FLUX)
                )
                iso_se = (
                    self.scalar_edge_iso
                    if self.scalar_edge_iso is not None
                    else torch.full_like(ce, 1.0)
                )
                aniso_se = (
                    self.scalar_edge_aniso
                    if self.scalar_edge_aniso is not None
                    else torch.zeros_like(ce)
                )
                j_sc = e0_outer.unsqueeze(0).expand(n_se, 3, 3).clone()
                src_list.append(su)
                dst_list.append(sv)
                k_list.append(ce)
                l_list.append(len_se)
                dir_list.append(torch.zeros((n_se, 3), dtype=dtype, device=device))
                strain_list.append(torch.zeros_like(ce))
                kind_list.append(kind_se)
                iso_list.append(iso_se)
                k_rot_list.append(torch.zeros_like(ce))
                aniso_list.append(aniso_se)
                mid_list.append(None)
                j_src_list.append(j_sc)
                j_dst_list.append(j_sc)

            if self.fsi_links is not None and self.fsi_links.numel() > 0:
                assert self.fsi_normals is not None and self.fsi_k is not None
                s_idx = self.fsi_links[:, 0]
                v_idx = self.fsi_links[:, 1]
                n_fsi = self.fsi_normals
                kf = self.fsi_k
                nf = s_idx.numel()
                D_stiff.index_add_(0, s_idx, kf[:, None, None] * e0_outer)
                nn_t = kf[:, None, None] * torch.bmm(n_fsi.unsqueeze(-1), n_fsi.unsqueeze(-2))
                D_stiff.index_add_(0, v_idx, nn_t)
                # Exact O(3)-equivariant Cross-Grade restriction maps:
                #   J_src = e_0 e_0^T (scalar pressure in lane 0)
                #   J_dst = e_0 n_e^T (solid normal displacement n_e . u_v into lane 0)
                j_fsi_src = e0_outer.unsqueeze(0).expand(nf, 3, 3).clone()
                j_fsi_dst = torch.zeros((nf, 3, 3), dtype=dtype, device=device)
                j_fsi_dst[:, 0, :] = n_fsi
                src_list.append(s_idx)
                dst_list.append(v_idx)
                k_list.append(kf)
                l_list.append(torch.ones_like(kf))
                dir_list.append(n_fsi)
                strain_list.append(torch.zeros_like(kf))
                kind_list.append(torch.full_like(s_idx, EDGE_FSI_COUPLE))
                iso_list.append(torch.full_like(kf, 0.5))
                k_rot_list.append(torch.zeros_like(kf))
                aniso_list.append(torch.full_like(kf, 0.5))
                mid_list.append(None)
                j_src_list.append(j_fsi_src)
                j_dst_list.append(j_fsi_dst)

            # Unused lanes [1, 2] on Grade-0 scalar nodes receive unit diagonal (masked by stalk_active_proj)
            D_stiff[self.scalar_nodes, 1, 1] = 1.0
            D_stiff[self.scalar_nodes, 2, 2] = 1.0

        D_phys = D_mass + D_stiff
        # Ensure pinned nodes have identity metric (never singular) and matching D_mass.
        pinned_3 = (~self.free_mask)[:, None, None]
        eye3_b = eye3.unsqueeze(0)
        D_phys = torch.where(pinned_3, eye3_b, D_phys)
        D_mass = torch.where(pinned_3, eye3_b, D_mass)
        D_ext = torch.where(pinned_3, torch.zeros_like(eye3_b), D_ext)

        # Build world-space node positions for 6-DOF rigid-body near-nullspace SA-AMG
        node_pos = state.x.clone()
        if self.rigid_pairs is not None and self.rigid_pairs.numel() > 0:
            node_pos[self.rigid_pairs[:, 1]] = state.x[self.rigid_pairs[:, 0]]
        if self.rod_segs is not None and self.rod_segs.numel() > 0:
            node_pos[self.rod_segs[:, 2]] = 0.5 * (
                state.x[self.rod_segs[:, 0]] + state.x[self.rod_segs[:, 1]]
            )
        if self.scalar_nodes is not None and self.scalar_pos is not None:
            node_pos[self.scalar_nodes] = self.scalar_pos

        tr_m = (D_mass[:, 0, 0] + D_mass[:, 1, 1] + D_mass[:, 2, 2]).clamp_min(0.0)
        tr_k = (D_stiff[:, 0, 0] + D_stiff[:, 1, 1] + D_stiff[:, 2, 2]).clamp_min(0.0)
        tr_m = torch.where(is_scalar, D_mass[:, 0, 0].clamp_min(0.0), tr_m)
        tr_k = torch.where(is_scalar, D_stiff[:, 0, 0].clamp_min(0.0), tr_k)
        stiff_ratio = tr_k / (tr_m + tr_k).clamp_min(1e-12)

        if src_list:
            any_j = any(j is not None for j in j_src_list) or any(j is not None for j in j_dst_list)
            J_src_all: Optional[Tensor] = None
            J_dst_all: Optional[Tensor] = None
            if any_j:
                js_cat = []
                jd_cat = []
                for s_blk, js_blk, jd_blk in zip(src_list, j_src_list, j_dst_list):
                    ne = s_blk.numel()
                    js_cat.append(
                        js_blk if js_blk is not None else eye3.unsqueeze(0).expand(ne, 3, 3)
                    )
                    jd_cat.append(
                        jd_blk if jd_blk is not None else eye3.unsqueeze(0).expand(ne, 3, 3)
                    )
                J_src_all = js_cat[0] if len(js_cat) == 1 else torch.cat(js_cat, dim=0)
                J_dst_all = jd_cat[0] if len(jd_cat) == 1 else torch.cat(jd_cat, dim=0)

            any_mid = any(m is not None for m in mid_list)
            edge_mid_all: Optional[Tensor] = None
            if any_mid:
                mid_cat = []
                for s_blk, d_blk, m_blk in zip(src_list, dst_list, mid_list):
                    mid_cat.append(
                        m_blk if m_blk is not None else 0.5 * (node_pos[s_blk] + node_pos[d_blk])
                    )
                edge_mid_all = mid_cat[0] if len(mid_cat) == 1 else torch.cat(mid_cat, dim=0)

            if not has_dynamic_edges:
                topo_key = (
                    self.base_edges_src,
                    self.base_edges_dst,
                    self.rod_darboux_pairs,
                    self.glue_bonds,
                    self.dirac_ports,
                    self.scalar_edges,
                    self.fsi_links,
                )
                cached_t = self._cached_edge_topo
                if cached_t is not None and all(a is b for a, b in zip(cached_t[0], topo_key)):
                    src_all, dst_all = cached_t[1], cached_t[2]
                else:
                    src_all = src_list[0] if len(src_list) == 1 else torch.cat(src_list, dim=0)
                    dst_all = dst_list[0] if len(dst_list) == 1 else torch.cat(dst_list, dim=0)
                    self._cached_edge_topo = (topo_key, src_all, dst_all)
            else:
                src_all = src_list[0] if len(src_list) == 1 else torch.cat(src_list, dim=0)
                dst_all = dst_list[0] if len(dst_list) == 1 else torch.cat(dst_list, dim=0)

            edges = SheafEdgeBatch(
                src=src_all,
                dst=dst_all,
                stiffness=k_list[0] if len(k_list) == 1 else torch.cat(k_list, dim=0),
                rest_len=l_list[0] if len(l_list) == 1 else torch.cat(l_list, dim=0),
                edge_dir=dir_list[0] if len(dir_list) == 1 else torch.cat(dir_list, dim=0),
                strain=strain_list[0] if len(strain_list) == 1 else torch.cat(strain_list, dim=0),
                edge_kind=kind_list[0] if len(kind_list) == 1 else torch.cat(kind_list, dim=0),
                J_src=J_src_all,
                J_dst=J_dst_all,
                iso_ratio=iso_list[0] if len(iso_list) == 1 else torch.cat(iso_list, dim=0),
                stiffness_rot=k_rot_list[0] if len(k_rot_list) == 1 else torch.cat(k_rot_list, dim=0),
                edge_aniso=aniso_list[0] if len(aniso_list) == 1 else torch.cat(aniso_list, dim=0),
                edge_mid=edge_mid_all,
            )
        else:
            edges = SheafEdgeBatch(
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
                edge_mid=None,
            )

        null_zm: Optional[Tensor] = None
        if self.scalar_zero_mean and self.scalar_nodes is not None and self.scalar_nodes.numel() > 0:
            null_zm = torch.zeros(N, dtype=torch.bool, device=device)
            null_zm[self.scalar_nodes] = True

        return SheafGraph(
            num_nodes=N,
            fiber_kind=self.fiber_kind,
            free_mask=self.free_mask,
            D_phys=D_phys,
            stiff_ratio=stiff_ratio,
            edges=edges,
            rigid_pairs=self.rigid_pairs,
            D_rigid6=D_rigid6,
            D_mass=D_mass,
            D_ext=D_ext,
            node_pos=node_pos,
            nullspace_zero_mean=null_zm,
        )

    def planar_dat_filter(
        self,
        state: UnifiedState,
        dq: Tensor,
        gap_retention: float = 0.15,
        *,
        compute_count: bool = True,
    ) -> tuple[Tensor, int]:
        """Differentiable Planar-DAT half-space projection enforcing zero penetration.

        Returns (dq_filtered, active_projections). Preserves tangential motion while truncating
        normal penetration, allowing GEODE to observe r_trunc = dq - dq_filtered!
        """
        cache = self._get_node_index_cache()
        lin_mask = cache[4].to(dq.dtype)
        radii = torch.zeros(self.num_nodes, dtype=dq.dtype, device=dq.device)
        if self.rigid_pairs is not None and self.rigid_radius is not None and self.rigid_pairs.numel() > 0:
            radii[self.rigid_pairs[:, 0]] = self.rigid_radius

        dq_out = dq.clone()
        proj_count = 0

        # 1. Plane half-space projection: n . (x + dq - p) >= r + gap_ret * max(d0, 0)
        for pl in self.contacts.planes:
            d0 = ((state.x - pl.point) * pl.normal).sum(dim=-1) - radii
            min_d = gap_retention * F.relu(d0)
            d1 = d0 + (dq_out * pl.normal).sum(dim=-1)
            viol = F.relu(min_d - d1) * lin_mask
            if compute_count:
                proj_count += int((viol > 1e-9).sum().item())
            dq_out = dq_out + viol.unsqueeze(-1) * pl.normal

        # 2. Sphere tangent-plane projection
        for sph in self.contacts.spheres:
            diff = state.x - sph.center
            n_hat, dist_c = safe_unit(diff, eps=1e-8)
            d0 = dist_c.squeeze(-1) - (sph.radius + radii)
            min_d = gap_retention * F.relu(d0)
            d1 = d0 + (dq_out * n_hat).sum(dim=-1)
            viol = F.relu(min_d - d1) * lin_mask
            if compute_count:
                proj_count += int((viol > 1e-9).sum().item())
            dq_out = dq_out + viol.unsqueeze(-1) * n_hat

        # 3. Rigid-Rigid pairwise mass-weighted separating half-space projection (2 Gauss-Seidel passes)
        if self.rigid_pairs is not None and self.rigid_radius is not None and self.rigid_pairs.shape[0] > 1:
            lin_ids = self.rigid_pairs[:, 0]
            M = lin_ids.shape[0]
            ii, jj = torch.triu_indices(M, M, offset=1, device=dq.device)
            la = lin_ids[ii]
            lb = lin_ids[jj]
            wa_all = (1.0 / self.mass[la].clamp_min(1e-6)) * self.free_mask[la].to(dq.dtype)
            wb_all = (1.0 / self.mass[lb].clamp_min(1e-6)) * self.free_mask[lb].to(dq.dtype)
            wsum_all = (wa_all + wb_all).clamp_min(1e-12)
            for _ in range(2):
                pa = state.x[la]
                pb = state.x[lb]
                n_hat, dist = safe_unit(pa - pb, eps=1e-8)
                d0 = dist.squeeze(-1) - (self.rigid_radius[ii] + self.rigid_radius[jj])
                rel_dq = dq_out[la] - dq_out[lb]
                d1 = d0 + (rel_dq * n_hat).sum(dim=-1)
                min_d = gap_retention * F.relu(d0)
                viol = F.relu(min_d - d1)
                active = viol > 1e-9
                if compute_count:
                    if active.any():
                        proj_count += int(active.sum().item())
                        wa = wa_all[active]
                        wb = wb_all[active]
                        corr = (viol[active] / wsum_all[active]).unsqueeze(-1) * n_hat[active]
                        delta_buf = torch.zeros_like(dq_out)
                        delta_buf.index_add_(0, la[active], wa.unsqueeze(-1) * corr)
                        delta_buf.index_add_(0, lb[active], -wb.unsqueeze(-1) * corr)
                        dq_out = dq_out + delta_buf
                else:
                    v_act = torch.where(active, viol, torch.zeros_like(viol))
                    corr = (v_act / wsum_all).unsqueeze(-1) * n_hat
                    delta_buf = torch.zeros_like(dq_out)
                    delta_buf.index_add_(0, la, wa_all.unsqueeze(-1) * corr)
                    delta_buf.index_add_(0, lb, -wb_all.unsqueeze(-1) * corr)
                    dq_out = dq_out + delta_buf

        # 4. Fluid <-> Dynamic Rigid Sphere separation (mass-weighted two-way buoyancy DAT!)
        if (
            self.fluid_rigid_coupling
            and self.fluid_nodes is not None
            and self.fluid_nodes.numel() > 0
            and self.rigid_pairs is not None
            and self.rigid_radius is not None
            and self.rigid_pairs.numel() > 0
        ):
            fnodes = self.fluid_nodes
            rlin = self.rigid_pairs[:, 0]
            pf = state.x[fnodes]  # (Nf, 3)
            pr = state.x[rlin]  # (M, 3)
            n_fr, dist_fr = safe_unit(pf.unsqueeze(1) - pr.unsqueeze(0), eps=1e-8)
            d0 = dist_fr.squeeze(-1) - self.rigid_radius.unsqueeze(0)
            rel_dq = dq_out[fnodes].unsqueeze(1) - dq_out[rlin].unsqueeze(0)
            d1 = d0 + (rel_dq * n_fr).sum(dim=-1)
            min_d = gap_retention * F.relu(d0)
            viol = F.relu(min_d - d1)
            act = viol > 1e-9
            if compute_count:
                if act.any():
                    fi, ri = act.nonzero(as_tuple=True)
                    proj_count += int(fi.numel())
                    wf = (1.0 / self.mass[fnodes[fi]].clamp_min(1e-6)) * self.free_mask[fnodes[fi]].to(dq.dtype)
                    wr = (1.0 / self.mass[rlin[ri]].clamp_min(1e-6)) * self.free_mask[rlin[ri]].to(dq.dtype)
                    wsum = (wf + wr).clamp_min(1e-12)
                    corr = (viol[fi, ri] / wsum).unsqueeze(-1) * n_fr[fi, ri]
                    delta_buf = torch.zeros_like(dq_out)
                    delta_buf.index_add_(0, fnodes[fi], wf.unsqueeze(-1) * corr)
                    delta_buf.index_add_(0, rlin[ri], -wr.unsqueeze(-1) * corr)
                    dq_out = dq_out + delta_buf
            else:
                v_act = torch.where(act, viol, torch.zeros_like(viol))
                wf = ((1.0 / self.mass[fnodes].clamp_min(1e-6)) * self.free_mask[fnodes].to(dq.dtype)).unsqueeze(1)
                wr = ((1.0 / self.mass[rlin].clamp_min(1e-6)) * self.free_mask[rlin].to(dq.dtype)).unsqueeze(0)
                wsum = (wf + wr).clamp_min(1e-12)
                corr = (v_act / wsum).unsqueeze(-1) * n_fr  # (Nf, M, 3)
                delta_buf = torch.zeros_like(dq_out)
                delta_buf.index_add_(0, fnodes, (wf.unsqueeze(-1) * corr).sum(dim=1))
                delta_buf.index_add_(0, rlin, -(wr.unsqueeze(-1) * corr).sum(dim=0))
                dq_out = dq_out + delta_buf

        return dq_out * self.lane_mask(dq.dtype), proj_count

    @torch.no_grad()
    def count_penetrations(self, state: UnifiedState, tol: float = 1e-4) -> int:
        """Count strict geometric penetrations against planes, spheres, rigid pairs, and fluid-rigid."""
        is_ang = (self.fiber_kind == FIBER_RIGID_ANG) | (self.fiber_kind == FIBER_ROD_FRAME)
        is_scalar = self.fiber_kind == FIBER_SCALAR_FIELD
        free_lin = self.free_mask & (~is_ang) & (~is_scalar)
        radii = torch.zeros(self.num_nodes, dtype=state.x.dtype, device=state.x.device)
        if self.rigid_pairs is not None and self.rigid_radius is not None and self.rigid_pairs.numel() > 0:
            radii[self.rigid_pairs[:, 0]] = self.rigid_radius
        pens = 0
        for pl in self.contacts.planes:
            d = ((state.x[free_lin] - pl.point) * pl.normal).sum(dim=-1) - radii[free_lin]
            pens += int((d < -tol).sum().item())
        for sph in self.contacts.spheres:
            d = torch.linalg.norm(state.x[free_lin] - sph.center, dim=-1) - (sph.radius + radii[free_lin])
            pens += int((d < -tol).sum().item())
        if self.rigid_pairs is not None and self.rigid_radius is not None and self.rigid_pairs.shape[0] > 1:
            lin_ids = self.rigid_pairs[:, 0]
            M = lin_ids.shape[0]
            ii, jj = torch.triu_indices(M, M, offset=1, device=state.x.device)
            dist = torch.linalg.norm(state.x[lin_ids[ii]] - state.x[lin_ids[jj]], dim=-1)
            d = dist - (self.rigid_radius[ii] + self.rigid_radius[jj])
            pens += int((d < -tol).sum().item())
        if (
            self.fluid_rigid_coupling
            and self.fluid_nodes is not None
            and self.fluid_nodes.numel() > 0
            and self.rigid_pairs is not None
            and self.rigid_radius is not None
            and self.rigid_pairs.numel() > 0
        ):
            pf = state.x[self.fluid_nodes]
            pr = state.x[self.rigid_pairs[:, 0]]
            dist = torch.linalg.norm(pf.unsqueeze(1) - pr.unsqueeze(0), dim=-1)
            d = dist - self.rigid_radius.unsqueeze(0)
            pens += int((d < -tol).sum().item())
        return pens


# =============================================================================
# Procedural Commercial-Grade Multiphysics Scene Generators (Zero External Data!)
# =============================================================================

def _compute_tri_rest_frames(pos: Tensor, tris: Tensor) -> tuple[Tensor, Tensor]:
    """Compute rest 2x2 inverse Dm_inv and rest area for each 3D triangle."""
    p0 = pos[tris[:, 0]]
    p1 = pos[tris[:, 1]]
    p2 = pos[tris[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    u, e1_len = safe_unit(e1, eps=1e-8)
    n, area2 = safe_unit(torch.linalg.cross(e1, e2, dim=-1), eps=1e-8)
    v = torch.linalg.cross(n, u, dim=-1)
    # 2D coordinates in tangent plane: d1 = (e1_len, 0), d2 = (e2.u, e2.v)
    a = e1_len.squeeze(-1).clamp_min(1e-6)
    b = (e2 * u).sum(dim=-1)
    c = (e2 * v).sum(dim=-1).clamp_min(1e-6)
    # Dm = [[a, b], [0, c]] => Dm_inv = [[1/a, -b/(a*c)], [0, 1/c]]
    z = torch.zeros_like(a)
    Dm_inv = torch.stack(
        [
            torch.stack([1.0 / a, -b / (a * c)], dim=-1),
            torch.stack([z, 1.0 / c], dim=-1),
        ],
        dim=-2,
    )
    return Dm_inv, 0.5 * area2.squeeze(-1)


def _extract_mesh_edges_and_hinges(
    tris: Tensor, pos: Tensor, tri_list: Optional[list[list[int]]] = None
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Extract unique undirected edges (src, dst, rest_len) and interior hinge quads (B, 4)."""
    t_cpu = tri_list if tri_list is not None else tris.detach().cpu().tolist()
    edge_tris: dict[tuple[int, int], list[int]] = {}
    for a, b, c in t_cpu:
        for u, v, opp in [(a, b, c), (b, c, a), (c, a, b)]:
            key = (u, v) if u < v else (v, u)
            edge_tris.setdefault(key, []).append(opp)

    src, dst, quads = [], [], []
    for (u, v), opps in edge_tris.items():
        src.append(u)
        dst.append(v)
        if len(opps) == 2:
            quads.append([u, v, opps[0], opps[1]])

    device = pos.device
    src_t = torch.tensor(src, dtype=torch.long, device=device)
    dst_t = torch.tensor(dst, dtype=torch.long, device=device)
    rest_len = torch.linalg.norm(pos[dst_t] - pos[src_t], dim=-1).clamp_min(1e-6)
    quads_t = (
        torch.tensor(quads, dtype=torch.long, device=device)
        if quads
        else torch.empty((0, 4), dtype=torch.long, device=device)
    )
    return src_t, dst_t, rest_len, quads_t


def make_cloth_scene(
    grid_n: int = 8,
    layers: int = 1,
    stiffness_mu: float = 80.0,
    stiffness_lam: float = 200.0,
    bending_k: float = 0.02,
    stiffness_contrast: float = 1.0,
    mass_contrast: float = 1.0,
    dt: float = 1.0 / 60.0,
    pin_corners: bool = True,
    with_sphere: bool = True,
    flattened_init: bool = False,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Create a 1- or multi-layer nonlinear Stable Neo-Hookean cloth scene."""
    span = 1.0
    step = span / grid_n
    verts_per = (grid_n + 1) * (grid_n + 1)
    pos_list, tri_list = [], []
    for layer in range(layers):
        y0 = 0.55 + 0.045 * layer
        base = layer * verts_per
        for iz in range(grid_n + 1):
            for ix in range(grid_n + 1):
                pos_list.append([ix * step - 0.5 * span, y0, iz * step - 0.5 * span])
        stride = grid_n + 1
        for iz in range(grid_n):
            for ix in range(grid_n):
                a = base + iz * stride + ix
                b, c, d = a + 1, a + stride, a + stride + 1
                tri_list.append([a, b, c])
                tri_list.append([b, d, c])

    rest_pos = torch.tensor(pos_list, dtype=dtype, device=device)
    tris = torch.tensor(tri_list, dtype=torch.long, device=device)
    N = rest_pos.shape[0]
    Dm_inv, area = _compute_tri_rest_frames(rest_pos, tris)
    src, dst, rest_len, quads = _extract_mesh_edges_and_hinges(tris, rest_pos, tri_list=tri_list)

    # Spatially varying stiffness contrast (left half vs right half)
    tri_cx = rest_pos[tris[:, 0], 0]
    stiff_mult = torch.where(tri_cx > 0.0, stiffness_contrast, 1.0).to(dtype)
    tri_mu = torch.full((tris.shape[0],), stiffness_mu, dtype=dtype, device=device) * stiff_mult
    tri_lam = torch.full((tris.shape[0],), stiffness_lam, dtype=dtype, device=device) * stiff_mult

    # Spatially varying mass contrast
    mass = torch.full((N,), 0.5 * (span * span) / N, dtype=dtype, device=device)
    if mass_contrast != 1.0:
        mass = torch.where(rest_pos[:, 0] > 0.0, mass * mass_contrast, mass)

    free_mask = torch.ones(N, dtype=torch.bool, device=device)
    if pin_corners:
        free_mask[0] = False
        free_mask[grid_n] = False

    gravity = torch.tensor([0.0, -9.81, 0.0], dtype=dtype, device=device)
    x0 = rest_pos.clone()
    if flattened_init:
        # Collapse all vertices onto a single plane y=0.55 with slight noise (extreme deformation test!)
        x0[:, 1] = 0.55
        x0[:, 0] = x0[:, 0] * 0.25
    x_tilde = x0 + (dt * dt) * gravity * free_mask.unsqueeze(-1).to(dtype)

    # Edge effective stiffness estimate for AMG & metric
    e_cx = 0.5 * (rest_pos[src, 0] + rest_pos[dst, 0])
    e_mult = torch.where(e_cx > 0.0, stiffness_contrast, 1.0).to(dtype)
    edge_k = (stiffness_mu + stiffness_lam) * e_mult

    # Multi-layer VT proximity pairs (upper layer vertices vs nearest lower layer triangle)
    vt_pairs = None
    if layers >= 2:
        pairs = []
        stride = grid_n + 1
        for iz in range(grid_n):
            for ix in range(grid_n):
                v_up = verts_per + iz * stride + ix
                a = iz * stride + ix
                b, c = a + 1, a + stride
                pairs.append([v_up, a, b, c])
        vt_pairs = torch.tensor(pairs, dtype=torch.long, device=device)

    planes = [
        PlaneObstacle(
            point=torch.tensor([0.0, 0.0, 0.0], dtype=dtype, device=device),
            normal=torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=device),
        )
    ]
    spheres = (
        [
            SphereObstacle(
                center=torch.tensor([0.0, 0.28, 0.0], dtype=dtype, device=device),
                radius=0.22,
            )
        ]
        if with_sphere
        else []
    )

    eye_R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()
    scene = UnifiedScene(
        num_nodes=N,
        fiber_kind=torch.full((N,), FIBER_DEFORMABLE, dtype=torch.long, device=device),
        free_mask=free_mask,
        mass=mass,
        inertia_body=torch.zeros((N, 3), dtype=dtype, device=device),
        x_tilde=x_tilde,
        R_tilde=eye_R.clone(),
        dt=dt,
        gravity=gravity,
        triangles=tris,
        tri_Dm_inv=Dm_inv,
        tri_area=area,
        tri_mu=tri_mu,
        tri_lam=tri_lam,
        bend_quads=quads if quads.numel() > 0 else None,
        bend_rest_angle=torch.zeros(quads.shape[0], dtype=dtype, device=device) if quads.numel() > 0 else None,
        bend_stiffness=torch.full((quads.shape[0],), bending_k, dtype=dtype, device=device) if quads.numel() > 0 else None,
        contacts=ContactSpec(planes=planes, spheres=spheres, vt_pairs=vt_pairs, d_hat=0.03, kappa=1.5e3),
        base_edges_src=src,
        base_edges_dst=dst,
        base_edges_rest_len=rest_len,
        base_edges_k=edge_k,
        base_edges_kind=torch.full_like(src, EDGE_ELASTIC),
    )
    state = UnifiedState(x=x0, x_prev=x0.clone(), R=eye_R, R_prev=eye_R.clone())
    return scene, state


def _compute_tet_edge_stiffness_and_iso(
    num_nodes: int,
    tets: Tensor,
    tet_Dm_inv: Tensor,
    tet_vol: Tensor,
    tet_mu: Tensor,
    tet_lam: Tensor,
    src: Tensor,
    dst: Tensor,
) -> tuple[Tensor, Tensor]:
    """Assemble exact O(3)-invariant FEM off-diagonal edge coupling `(k_e, iso_e)` from incident tets.

    For each tetrahedron T with volume V_T and linear shape gradients b_i = grad N_i:
        K_ij^T = V_T * (mu_T (b_i . b_j) I_3 + lam_T b_i b_j^T + mu_T b_j b_i^T).
    Summing w_T = V_T * |b_i . b_j| over incident tets gives exact material-jump alignment
    across stiff cores and yielded near-incompressible shear bands (mu_T << lam_T => iso_e -> 0.02)
    with exact physical stiffness dimension [mu * L].
    """
    e_key = torch.minimum(src, dst) * num_nodes + torch.maximum(src, dst)
    order = torch.argsort(e_key)
    e_key_s = e_key[order]
    b1 = tet_Dm_inv[:, 0, :]
    b2 = tet_Dm_inv[:, 1, :]
    b3 = tet_Dm_inv[:, 2, :]
    b0 = -(b1 + b2 + b3)
    bs = (b0, b1, b2, b3)

    dtype = tet_mu.dtype
    device = tet_mu.device
    E = src.numel()
    k_acc = torch.zeros(E, dtype=dtype, device=device)
    mu_acc = torch.zeros(E, dtype=dtype, device=device)
    lam_acc = torch.zeros(E, dtype=dtype, device=device)
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        ti = tets[:, i]
        tj = tets[:, j]
        tk = torch.minimum(ti, tj) * num_nodes + torch.maximum(ti, tj)
        pos = order[torch.searchsorted(e_key_s, tk)]
        w_tet = tet_vol * (bs[i] * bs[j]).sum(dim=-1).abs()
        k_acc.index_add_(0, pos, w_tet * (tet_mu + tet_lam))
        mu_acc.index_add_(0, pos, w_tet * tet_mu)
        lam_acc.index_add_(0, pos, w_tet * tet_lam)

    edge_k = k_acc.clamp_min(1e-6)
    edge_iso = (mu_acc / (mu_acc + lam_acc).clamp_min(1e-12)).clamp(0.02, 0.95)
    return edge_k, edge_iso


def make_tet_softbody_scene(
    nx: int = 5,
    ny: int = 2,
    nz: int = 2,
    mu: float = 500.0,
    lam: float = 1500.0,
    stiffness_contrast: float = 1.0,
    mass_contrast: float = 1.0,
    dt: float = 1.0 / 60.0,
    flattened_init: bool = False,
    randomized_init: bool = False,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Create a 3D volumetric tetrahedral cantilever beam / soft body (Stable Neo-Hookean)."""
    lx, ly, lz = 1.0, 0.3, 0.3
    coords = []
    for iz in range(nz + 1):
        for iy in range(ny + 1):
            for ix in range(nx + 1):
                coords.append([ix * lx / nx, 0.4 + iy * ly / ny, iz * lz / nz - 0.5 * lz])
    rest_pos = torch.tensor(coords, dtype=dtype, device=device)
    N = rest_pos.shape[0]

    def vid(ix: int, iy: int, iz: int) -> int:
        return ix + (nx + 1) * (iy + (ny + 1) * iz)

    # Split each hex cell into 5 orientation-consistent tets
    tets_list = []
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                v000 = vid(ix, iy, iz)
                v100 = vid(ix + 1, iy, iz)
                v010 = vid(ix, iy + 1, iz)
                v110 = vid(ix + 1, iy + 1, iz)
                v001 = vid(ix, iy, iz + 1)
                v101 = vid(ix + 1, iy, iz + 1)
                v011 = vid(ix, iy + 1, iz + 1)
                v111 = vid(ix + 1, iy + 1, iz + 1)
                if (ix + iy + iz) % 2 == 0:
                    tets_list.extend([
                        [v000, v100, v110, v101],
                        [v000, v110, v010, v011],
                        [v000, v011, v001, v101],
                        [v110, v111, v011, v101],
                        [v000, v110, v011, v101],
                    ])
                else:
                    tets_list.extend([
                        [v100, v110, v010, v111],
                        [v000, v100, v010, v001],
                        [v100, v101, v111, v001],
                        [v010, v011, v111, v001],
                        [v100, v010, v111, v001],
                    ])

    tets = torch.tensor(tets_list, dtype=torch.long, device=device)
    p0, p1, p2, p3 = rest_pos[tets[:, 0]], rest_pos[tets[:, 1]], rest_pos[tets[:, 2]], rest_pos[tets[:, 3]]
    Dm = torch.stack([p1 - p0, p2 - p0, p3 - p0], dim=-1)  # (K, 3, 3)
    det_Dm = torch.linalg.det(Dm)
    # Flip any negatively oriented tet so det(Dm) > 0 everywhere
    neg = det_Dm < 0.0
    if neg.any():
        tets[neg, 2], tets[neg, 3] = tets[neg, 3].clone(), tets[neg, 2].clone()
        p0, p1, p2, p3 = rest_pos[tets[:, 0]], rest_pos[tets[:, 1]], rest_pos[tets[:, 2]], rest_pos[tets[:, 3]]
        Dm = torch.stack([p1 - p0, p2 - p0, p3 - p0], dim=-1)
        det_Dm = torch.linalg.det(Dm)
    Dm_inv = torch.linalg.inv(Dm)
    tet_vol = (det_Dm / 6.0).abs()

    tet_cx = rest_pos[tets[:, 0], 0]
    s_mult = torch.where(tet_cx > 0.5 * lx, stiffness_contrast, 1.0).to(dtype)
    tet_mu = torch.full((tets.shape[0],), mu, dtype=dtype, device=device) * s_mult
    tet_lam = torch.full((tets.shape[0],), lam, dtype=dtype, device=device) * s_mult

    # Lumped nodal masses with optional mass contrast
    mass = torch.zeros(N, dtype=dtype, device=device)
    for k in range(4):
        mass.index_add_(0, tets[:, k], 250.0 * tet_vol)
    if mass_contrast != 1.0:
        mass = torch.where(rest_pos[:, 0] > 0.5 * lx, mass * mass_contrast, mass)

    # Extract unique tet edges from CPU tets_list (orientation swaps preserve undirected edges)
    edge_set = set()
    for a, b, c, d in tets_list:
        for u, v in [(a, b), (a, c), (a, d), (b, c), (b, d), (c, d)]:
            edge_set.add((u, v) if u < v else (v, u))
    edge_list = sorted(edge_set)
    src = torch.tensor([e[0] for e in edge_list], dtype=torch.long, device=device)
    dst = torch.tensor([e[1] for e in edge_list], dtype=torch.long, device=device)
    rest_len = torch.linalg.norm(rest_pos[dst] - rest_pos[src], dim=-1).clamp_min(1e-6)
    edge_k, edge_iso = _compute_tet_edge_stiffness_and_iso(
        N, tets, Dm_inv, tet_vol, tet_mu, tet_lam, src, dst
    )

    free_mask = rest_pos[:, 0] > 1e-4  # Cantilever clamped at x = 0
    x0 = rest_pos.clone()
    if flattened_init:
        x0[:, 1] = 0.55
    elif randomized_init:
        g = torch.Generator().manual_seed(seed)
        noise = torch.randn(x0.shape, generator=g, dtype=dtype).to(device)
        x0 = x0 + 0.18 * noise * free_mask.unsqueeze(-1).to(dtype)

    gravity = torch.tensor([0.0, -9.81, 0.0], dtype=dtype, device=device)
    x_tilde = x0 + (dt * dt) * gravity * free_mask.unsqueeze(-1).to(dtype)
    eye_R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()

    scene = UnifiedScene(
        num_nodes=N,
        fiber_kind=torch.full((N,), FIBER_DEFORMABLE, dtype=torch.long, device=device),
        free_mask=free_mask,
        mass=mass,
        inertia_body=torch.zeros((N, 3), dtype=dtype, device=device),
        x_tilde=x_tilde,
        R_tilde=eye_R.clone(),
        dt=dt,
        gravity=gravity,
        tets=tets,
        tet_Dm_inv=Dm_inv,
        tet_vol=tet_vol,
        tet_mu=tet_mu,
        tet_lam=tet_lam,
        contacts=ContactSpec(
            planes=[
                PlaneObstacle(
                    point=torch.tensor([0.0, 0.0, 0.0], dtype=dtype, device=device),
                    normal=torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=device),
                )
            ],
            d_hat=0.025,
            kappa=2.0e3,
        ),
        base_edges_src=src,
        base_edges_dst=dst,
        base_edges_rest_len=rest_len,
        base_edges_k=edge_k,
        base_edges_kind=torch.full_like(src, EDGE_ELASTIC),
        base_edges_iso=edge_iso,
    )
    state = UnifiedState(x=x0, x_prev=x0.clone(), R=eye_R, R_prev=eye_R.clone())
    return scene, state


def make_cosserat_rod_scene(
    num_pts: int = 12,
    length: float = 1.2,
    k_stretch: float = 400.0,
    k_bend: float = 1.5,
    k_twist: float = 0.8,
    dt: float = 1.0 / 60.0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Create a 1D Cosserat elastic rod on J^1([0,L], SE(3)) (N points + N-1 SO(3) frames)."""
    S = num_pts - 1
    N = num_pts + S
    seg_l = length / S
    x0 = torch.zeros((N, 3), dtype=dtype, device=device)
    for i in range(num_pts):
        x0[i, 0] = i * seg_l
        x0[i, 1] = 0.8
    # Material frames have d3 aligned with +X initially: R maps +Z -> +X => rotate +90 deg around Y
    R_init = so3_exp(torch.tensor([0.0, 1.57079632679, 0.0], dtype=dtype, device=device))
    R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()
    R[num_pts:] = R_init

    fiber_kind = torch.full((N,), FIBER_DEFORMABLE, dtype=torch.long, device=device)
    fiber_kind[num_pts:] = FIBER_ROD_FRAME
    free_mask = torch.ones(N, dtype=torch.bool, device=device)
    free_mask[0] = False  # Clamp root point
    free_mask[num_pts] = False  # Clamp root frame orientation

    mass = torch.zeros(N, dtype=dtype, device=device)
    mass[:num_pts] = 0.08 * seg_l
    inertia = torch.zeros((N, 3), dtype=dtype, device=device)
    inertia[num_pts:] = torch.tensor([1e-4, 1e-4, 2e-4], dtype=dtype, device=device)

    gravity = torch.tensor([0.0, -9.81, 0.0], dtype=dtype, device=device)
    x_tilde = x0.clone()
    lin_free = free_mask.clone()
    lin_free[num_pts:] = False
    x_tilde[lin_free] = x0[lin_free] + (dt * dt) * gravity

    rod_segs = torch.tensor([[i, i + 1, num_pts + i] for i in range(S)], dtype=torch.long, device=device)
    darboux = torch.tensor([[num_pts + i, num_pts + i + 1] for i in range(S - 1)], dtype=torch.long, device=device)
    src = torch.arange(0, S, dtype=torch.long, device=device)
    dst = torch.arange(1, num_pts, dtype=torch.long, device=device)

    scene = UnifiedScene(
        num_nodes=N,
        fiber_kind=fiber_kind,
        free_mask=free_mask,
        mass=mass,
        inertia_body=inertia,
        x_tilde=x_tilde,
        R_tilde=R.clone(),
        dt=dt,
        gravity=gravity,
        rod_segs=rod_segs,
        rod_rest_len=torch.full((S,), seg_l, dtype=dtype, device=device),
        rod_k_stretch=torch.full((S,), k_stretch, dtype=dtype, device=device),
        rod_darboux_pairs=darboux,
        rod_darboux_rest=torch.zeros((S - 1, 3), dtype=dtype, device=device),
        rod_k_bend_twist=torch.tensor([[k_bend, k_bend, k_twist]] * (S - 1), dtype=dtype, device=device),
        contacts=ContactSpec(
            planes=[
                PlaneObstacle(
                    point=torch.tensor([0.0, 0.0, 0.0], dtype=dtype, device=device),
                    normal=torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=device),
                )
            ],
            d_hat=0.02,
            kappa=1.0e3,
        ),
        base_edges_src=src,
        base_edges_dst=dst,
        base_edges_rest_len=torch.full((S,), seg_l, dtype=dtype, device=device),
        base_edges_k=torch.full((S,), k_stretch / seg_l, dtype=dtype, device=device),
        base_edges_kind=torch.full((S,), EDGE_ELASTIC, dtype=torch.long, device=device),
    )
    state = UnifiedState(x=x0, x_prev=x0.clone(), R=R, R_prev=R.clone())
    return scene, state


def make_rigid_stack_and_fracture_scene(
    num_blocks: int = 6,
    glued: bool = True,
    mass_ratio: float = 10.0,
    glue_k: float = 5.0e4,
    dt: float = 1.0 / 60.0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Create a vertical SE(3) rigid tower with optional 6-DOF fracture glue bonds & mass contrast."""
    M = num_blocks
    N = 2 * M  # [0..M) linear COM fibers, [M..2M) angular SO(3) fibers
    rad = 0.15
    x0 = torch.zeros((N, 3), dtype=dtype, device=device)
    for i in range(M):
        x0[i, 1] = rad + i * (2.0 * rad + 0.002)
        # Slight alternating offset to excite real torque/bending equilibrium!
        x0[i, 0] = 0.02 * (1.0 if i % 2 == 1 else -1.0)

    R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()
    fiber_kind = torch.cat(
        [
            torch.full((M,), FIBER_RIGID_LIN, dtype=torch.long, device=device),
            torch.full((M,), FIBER_RIGID_ANG, dtype=torch.long, device=device),
        ]
    )
    free_mask = torch.ones(N, dtype=torch.bool, device=device)

    mass = torch.zeros(N, dtype=dtype, device=device)
    inertia = torch.zeros((N, 3), dtype=dtype, device=device)
    for i in range(M):
        # Heavy top block vs lighter lower blocks tests extreme dual-solver mass ratio!
        m_i = 1.0 * (mass_ratio if i == M - 1 else 1.0)
        mass[i] = m_i
        # Anisotropic inertia tensor (rectangular concrete slab)
        inertia[M + i] = torch.tensor([0.35 * m_i * rad * rad, 0.2 * m_i * rad * rad, 0.6 * m_i * rad * rad], dtype=dtype, device=device)

    gravity = torch.tensor([0.0, -9.81, 0.0], dtype=dtype, device=device)
    x_tilde = x0.clone()
    x_tilde[:M] = x0[:M] + (dt * dt) * gravity
    rigid_pairs = torch.stack(
        [torch.arange(M, device=device), torch.arange(M, 2 * M, device=device)], dim=-1
    )

    glue_bonds = glue_ra = glue_rb = glue_R0 = glue_kp = glue_kr = None
    if glued and M > 1:
        bonds, ra_l, rb_l = [], [], []
        for i in range(M - 1):
            bonds.append([i, M + i, i + 1, M + i + 1])
            mid = 0.5 * (x0[i] + x0[i + 1])
            ra_l.append((mid - x0[i]).tolist())
            rb_l.append((mid - x0[i + 1]).tolist())
        glue_bonds = torch.tensor(bonds, dtype=torch.long, device=device)
        glue_ra = torch.tensor(ra_l, dtype=dtype, device=device)
        glue_rb = torch.tensor(rb_l, dtype=dtype, device=device)
        glue_R0 = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(M - 1, 3, 3).clone()
        glue_kp = torch.full((M - 1,), glue_k, dtype=dtype, device=device)
        glue_kr = torch.full((M - 1,), glue_k * 0.25, dtype=dtype, device=device)

    scene = UnifiedScene(
        num_nodes=N,
        fiber_kind=fiber_kind,
        free_mask=free_mask,
        mass=mass,
        inertia_body=inertia,
        x_tilde=x_tilde,
        R_tilde=R.clone(),
        dt=dt,
        gravity=gravity,
        rigid_pairs=rigid_pairs,
        rigid_radius=torch.full((M,), rad, dtype=dtype, device=device),
        glue_bonds=glue_bonds,
        glue_r_local_a=glue_ra,
        glue_r_local_b=glue_rb,
        glue_R_rel0=glue_R0,
        glue_k_pos=glue_kp,
        glue_k_rot=glue_kr,
        contacts=ContactSpec(
            planes=[
                PlaneObstacle(
                    point=torch.tensor([0.0, 0.0, 0.0], dtype=dtype, device=device),
                    normal=torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=device),
                )
            ],
            d_hat=0.025,
            kappa=5.0e3,
            friction_mu=0.4,
        ),
    )
    state = UnifiedState(x=x0, x_prev=x0.clone(), R=R, R_prev=R.clone())
    return scene, state


def make_static_fracture_cantilever_scene(
    num_shards: int = 16,
    side: float = 0.2,
    youngs_modulus: float = 1.0e7,
    dt: float = 1.0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Create a quasi-static 6-DOF cantilevered Timoshenko fracture beam (matching Kerf C-4).

    Clamps root shard `0` (both linear & angular DOFs) and sets realistic slender bending
    stiffness `k_rot = E * I_bend / side << k_pos = E * A / side` with `m / dt^2 << k_pos`,
    exposing true O(M^-4) structural bending conditioning during training.
    """
    M = max(num_shards, 4)
    N = 2 * M
    rad = 0.5 * side
    area = side * side
    r_eff = math.sqrt(area / math.pi)
    i_bend = 0.25 * area * r_eff * r_eff
    k_pos = youngs_modulus * area / side
    k_rot = youngs_modulus * i_bend / side

    x0 = torch.zeros((N, 3), dtype=dtype, device=device)
    for i in range(M):
        x0[i, 0] = i * side
        x0[i, 1] = 2.0

    R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()
    fiber_kind = torch.cat(
        [
            torch.full((M,), FIBER_RIGID_LIN, dtype=torch.long, device=device),
            torch.full((M,), FIBER_RIGID_ANG, dtype=torch.long, device=device),
        ]
    )
    free_mask = torch.ones(N, dtype=torch.bool, device=device)
    free_mask[0] = False
    free_mask[M] = False

    # Small inertial term (m / dt^2 << k_pos) keeps quasi-static stiff_ratio > 0.9999
    # while applying clean downward gravity load via x_tilde.
    m_shard = 1.0
    mass = torch.zeros(N, dtype=dtype, device=device)
    mass[:M] = m_shard
    inertia = torch.zeros((N, 3), dtype=dtype, device=device)
    inertia[M:] = m_shard * (side * side / 6.0)

    gravity = torch.tensor([0.0, -9.81, 0.0], dtype=dtype, device=device)
    x_tilde = x0.clone()
    lin_free = free_mask.clone()
    lin_free[M:] = False
    x_tilde[lin_free] = x0[lin_free] + (dt * dt) * gravity

    rigid_pairs = torch.stack(
        [torch.arange(M, device=device), torch.arange(M, 2 * M, device=device)], dim=-1
    )

    bonds, ra_l, rb_l = [], [], []
    for i in range(M - 1):
        bonds.append([i, M + i, i + 1, M + i + 1])
        ra_l.append([rad, 0.0, 0.0])
        rb_l.append([-rad, 0.0, 0.0])

    scene = UnifiedScene(
        num_nodes=N,
        fiber_kind=fiber_kind,
        free_mask=free_mask,
        mass=mass,
        inertia_body=inertia,
        x_tilde=x_tilde,
        R_tilde=R.clone(),
        dt=dt,
        gravity=gravity,
        rigid_pairs=rigid_pairs,
        rigid_radius=torch.full((M,), rad, dtype=dtype, device=device),
        glue_bonds=torch.tensor(bonds, dtype=torch.long, device=device),
        glue_r_local_a=torch.tensor(ra_l, dtype=dtype, device=device),
        glue_r_local_b=torch.tensor(rb_l, dtype=dtype, device=device),
        glue_R_rel0=torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(M - 1, 3, 3).clone(),
        glue_k_pos=torch.full((M - 1,), k_pos, dtype=dtype, device=device),
        glue_k_rot=torch.full((M - 1,), k_rot, dtype=dtype, device=device),
        contacts=ContactSpec(),
    )
    state = UnifiedState(x=x0, x_prev=x0.clone(), R=R, R_prev=R.clone())
    return scene, state


def make_coupled_multiphysics_scene(
    cloth_n: int = 6,
    rigid_mass: float = 25.0,
    port_k: float = 2.0e3,
    dt: float = 1.0 / 60.0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Unified Sheaf Torture Test: Heavy SE(3) rigid body coupled via Dirac ports to a light silk cloth."""
    cloth_scene, cloth_state = make_cloth_scene(
        grid_n=cloth_n,
        layers=1,
        stiffness_mu=120.0,
        stiffness_lam=300.0,
        bending_k=0.02,
        dt=dt,
        pin_corners=True,
        with_sphere=False,
        device=device,
        dtype=dtype,
    )
    Nc = cloth_scene.num_nodes
    # Pin all 4 corners of the silk hammock so it supports the heavy rigid body!
    stride = cloth_n + 1
    cloth_scene.free_mask[0] = False
    cloth_scene.free_mask[cloth_n] = False
    cloth_scene.free_mask[cloth_n * stride] = False
    cloth_scene.free_mask[cloth_n * stride + cloth_n] = False

    # Append 1 heavy SE(3) rigid body (2 fibers: lin=Nc, ang=Nc+1) hovering over the cloth center
    N = Nc + 2
    rad = 0.14
    x_rigid = torch.tensor([[0.05, 0.55 + rad + 0.01, 0.0], [0.0, 0.0, 0.0]], dtype=dtype, device=device)
    x0 = torch.cat([cloth_state.x, x_rigid], dim=0)
    R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()
    fiber_kind = torch.cat(
        [
            cloth_scene.fiber_kind,
            torch.tensor([FIBER_RIGID_LIN, FIBER_RIGID_ANG], dtype=torch.long, device=device),
        ]
    )
    free_mask = torch.cat([cloth_scene.free_mask, torch.tensor([True, True], device=device)])
    mass = torch.cat([cloth_scene.mass, torch.tensor([rigid_mass, 0.0], dtype=dtype, device=device)])
    inertia = torch.cat(
        [
            cloth_scene.inertia_body,
            torch.tensor([[0.0, 0.0, 0.0], [0.4 * rigid_mass * rad * rad] * 3], dtype=dtype, device=device),
        ],
        dim=0,
    )
    gravity = cloth_scene.gravity
    x_tilde = x0.clone()
    lin_free = free_mask.clone()
    lin_free[Nc + 1] = False
    x_tilde[lin_free] = x0[lin_free] + (dt * dt) * gravity

    # Connect 4 central cloth vertices to the heavy rigid body via Dirac coupling ports
    mid = cloth_n // 2
    attached_verts = [
        mid * stride + mid,
        mid * stride + (mid - 1),
        (mid - 1) * stride + mid,
        (mid - 1) * stride + (mid - 1),
    ]
    ports = torch.tensor([[Nc, Nc + 1, v] for v in attached_verts], dtype=torch.long, device=device)
    r_local = torch.stack([x0[v] - x0[Nc] for v in attached_verts], dim=0)
    k_ports = torch.full((len(attached_verts),), port_k, dtype=dtype, device=device)

    scene = UnifiedScene(
        num_nodes=N,
        fiber_kind=fiber_kind,
        free_mask=free_mask,
        mass=mass,
        inertia_body=inertia,
        x_tilde=x_tilde,
        R_tilde=R.clone(),
        dt=dt,
        gravity=gravity,
        rigid_pairs=torch.tensor([[Nc, Nc + 1]], dtype=torch.long, device=device),
        rigid_radius=torch.tensor([rad], dtype=dtype, device=device),
        triangles=cloth_scene.triangles,
        tri_Dm_inv=cloth_scene.tri_Dm_inv,
        tri_area=cloth_scene.tri_area,
        tri_mu=cloth_scene.tri_mu,
        tri_lam=cloth_scene.tri_lam,
        bend_quads=cloth_scene.bend_quads,
        bend_rest_angle=cloth_scene.bend_rest_angle,
        bend_stiffness=cloth_scene.bend_stiffness,
        dirac_ports=ports,
        dirac_r_local_a=r_local,
        dirac_k=k_ports,
        contacts=cloth_scene.contacts,
        base_edges_src=cloth_scene.base_edges_src,
        base_edges_dst=cloth_scene.base_edges_dst,
        base_edges_rest_len=cloth_scene.base_edges_rest_len,
        base_edges_k=cloth_scene.base_edges_k,
        base_edges_kind=cloth_scene.base_edges_kind,
    )
    state = UnifiedState(x=x0, x_prev=x0.clone(), R=R, R_prev=R.clone())
    return scene, state


def make_fluid_buoyancy_scene(
    nx: int = 4,
    ny: int = 4,
    nz: int = 4,
    fluid_kappa: float = 8.0e3,
    fluid_visc: float = 0.06,
    rigid_mass: float = 2.0,
    with_rigid_ball: bool = True,
    dt: float = 1.0 / 60.0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Unified Variational Implicit Fluid (Near-Incompressible Liquid + Shear Viscosity + Rigid Buoyancy).

    Tests global hydrostatic pressure-wave propagation across a tank of stiff liquid particles
    coupled bidirectionally to a plunging dynamic SE(3) rigid sphere (0 initial penetrations).
    """
    sp = 0.08
    h_sph = 1.9 * sp
    pts = []
    cx = 0.5 * (nx - 1) * sp
    cz = 0.5 * (nz - 1) * sp
    for iy in range(ny):
        for iz in range(nz):
            for ix in range(nx):
                # Slight deterministic jitter avoids degenerate symmetry while staying penetration-free
                jx = 0.004 * (((ix * 7 + iy * 13 + iz * 19) % 5) - 2)
                jz = 0.004 * (((ix * 11 + iy * 3 + iz * 17) % 5) - 2)
                pts.append([ix * sp - cx + jx, 0.04 + iy * sp, iz * sp - cz + jz])

    xf = torch.tensor(pts, dtype=dtype, device=device)
    Nf = xf.shape[0]
    fluid_nodes = torch.arange(Nf, dtype=torch.long, device=device)

    # Calibrate rest density to physical interior liquid density (surface particles stay free-surface!)
    diff0 = xf.unsqueeze(1) - xf.unsqueeze(0)
    q0 = F.relu(1.0 - (diff0 * diff0).sum(dim=-1) / (h_sph * h_sph))
    rho_init = (q0 * q0 * q0).sum(dim=-1)
    rho0 = float(torch.quantile(rho_init, 0.92).item()) * 0.96

    if with_rigid_ball:
        rad = 0.11
        y_top = float(xf[:, 1].max().item())
        # Place rigid sphere 8 mm above liquid column top (0 initial penetration, active barrier d < d_hat!)
        x_rig = torch.tensor([[0.0, y_top + rad + 0.008, 0.0], [0.0, 0.0, 0.0]], dtype=dtype, device=device)
        x0 = torch.cat([xf, x_rig], dim=0)
        N = Nf + 2
        fiber_kind = torch.cat(
            [
                torch.full((Nf,), FIBER_DEFORMABLE, dtype=torch.long, device=device),
                torch.tensor([FIBER_RIGID_LIN, FIBER_RIGID_ANG], dtype=torch.long, device=device),
            ]
        )
        mass = torch.cat(
            [
                torch.full((Nf,), 0.45, dtype=dtype, device=device),
                torch.tensor([rigid_mass, 0.0], dtype=dtype, device=device),
            ]
        )
        inertia = torch.zeros((N, 3), dtype=dtype, device=device)
        inertia[Nf + 1] = 0.4 * rigid_mass * rad * rad
        rigid_pairs: Optional[Tensor] = torch.tensor([[Nf, Nf + 1]], dtype=torch.long, device=device)
        rigid_radius: Optional[Tensor] = torch.tensor([rad], dtype=dtype, device=device)
    else:
        x0 = xf
        N = Nf
        fiber_kind = torch.full((Nf,), FIBER_DEFORMABLE, dtype=torch.long, device=device)
        mass = torch.full((Nf,), 0.45, dtype=dtype, device=device)
        inertia = torch.zeros((N, 3), dtype=dtype, device=device)
        rigid_pairs = None
        rigid_radius = None

    free_mask = torch.ones(N, dtype=torch.bool, device=device)
    gravity = torch.tensor([0.0, -9.81, 0.0], dtype=dtype, device=device)
    x_tilde = x0.clone()
    is_ang = fiber_kind == FIBER_RIGID_ANG
    lin_free = free_mask & (~is_ang)
    # Give dam-break / slosh velocity to fluid + downward plunge to rigid ball
    vel = torch.zeros_like(x0)
    vel[:Nf, 0] = 0.6
    vel[:Nf, 1] = -0.8
    if with_rigid_ball:
        vel[Nf, 1] = -2.2
    x_tilde[lin_free] = x0[lin_free] + dt * vel[lin_free] + (dt * dt) * gravity

    # Open-top rigid tank (floor + 4 walls containing the liquid)
    half_w = max(cx, cz) + 0.14
    planes = [
        PlaneObstacle(
            point=torch.tensor([0.0, 0.0, 0.0], dtype=dtype, device=device),
            normal=torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=device),
        ),
        PlaneObstacle(
            point=torch.tensor([-half_w, 0.0, 0.0], dtype=dtype, device=device),
            normal=torch.tensor([1.0, 0.0, 0.0], dtype=dtype, device=device),
        ),
        PlaneObstacle(
            point=torch.tensor([half_w, 0.0, 0.0], dtype=dtype, device=device),
            normal=torch.tensor([-1.0, 0.0, 0.0], dtype=dtype, device=device),
        ),
        PlaneObstacle(
            point=torch.tensor([0.0, 0.0, -half_w], dtype=dtype, device=device),
            normal=torch.tensor([0.0, 0.0, 1.0], dtype=dtype, device=device),
        ),
        PlaneObstacle(
            point=torch.tensor([0.0, 0.0, half_w], dtype=dtype, device=device),
            normal=torch.tensor([0.0, 0.0, -1.0], dtype=dtype, device=device),
        ),
    ]

    R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()
    scene = UnifiedScene(
        num_nodes=N,
        fiber_kind=fiber_kind,
        free_mask=free_mask,
        mass=mass,
        inertia_body=inertia,
        x_tilde=x_tilde,
        R_tilde=R.clone(),
        dt=dt,
        gravity=gravity,
        rigid_pairs=rigid_pairs,
        rigid_radius=rigid_radius,
        contacts=ContactSpec(planes=planes, d_hat=0.03, kappa=3.0e3, friction_mu=0.05),
        fluid_nodes=fluid_nodes,
        fluid_h=h_sph,
        fluid_rho0=rho0,
        fluid_kappa=fluid_kappa,
        fluid_visc=fluid_visc,
        fluid_rigid_coupling=with_rigid_ball,
    )
    state = UnifiedState(x=x0, x_prev=x0.clone(), R=R, R_prev=R.clone())
    return scene, state


def make_3d_bending_bar_scene(
    nx: int = 16,
    ny: int = 4,
    nz: int = 4,
    mu: float = 5.0e4,
    lam: float = 1.5e5,
    dt: float = 1.0 / 60.0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Track 1 Acceptance Benchmark: High-aspect 4x4x16 3D nonlinear cantilever bar (k=5e5).

    Exposes rotational near-nullspace locking ((L/h)^2..(L/h)^4) where 3-DOF constant AMG
    stalls (~170 PCG iters vs Jacobi 205) while 6-DOF rigid-nullspace SA-AMG collapses iters!
    """
    scene, state = make_tet_softbody_scene(
        nx=nx,
        ny=ny,
        nz=nz,
        mu=mu,
        lam=lam,
        stiffness_contrast=1.0,
        mass_contrast=1.0,
        dt=dt,
        device=device,
        dtype=dtype,
    )
    # Apply transverse tip load so bending rotational modes dominate the step!
    tip_mask = scene.free_mask & (state.x[:, 0] > 0.75)
    if tip_mask.any():
        scene.x_tilde = scene.x_tilde.clone()
        scene.x_tilde[tip_mask, 1] -= 0.08
    return scene, state


def make_kirchhoff_bending_shell_scene(
    grid_n: int = 16,
    stiffness_mu: float = 2.0e3,
    stiffness_lam: float = 6.0e3,
    bending_k: float = 8.0,
    stiffness_contrast: float = 1.0,
    dt: float = 1.0 / 60.0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Track 1 + Track 4 Benchmark: Stiff cantilevered Kirchhoff-Love bending shell (O((L/h)^4))."""
    scene, state = make_cloth_scene(
        grid_n=grid_n,
        layers=1,
        stiffness_mu=stiffness_mu,
        stiffness_lam=stiffness_lam,
        bending_k=bending_k,
        stiffness_contrast=stiffness_contrast,
        dt=dt,
        pin_corners=False,
        with_sphere=False,
        device=device,
        dtype=dtype,
    )
    # Clamp entire left edge (ix == 0) like a stiff cantilevered plate
    stride = grid_n + 1
    for iz in range(grid_n + 1):
        scene.free_mask[iz * stride] = False
        scene.free_mask[iz * stride + 1] = False
    scene.x_tilde = state.x + (dt * dt) * scene.gravity * scene.free_mask.unsqueeze(-1).to(dtype)
    return scene, state


def make_coarse_brick_fluid_fsi_scene(
    nx: int = 6,
    ny: int = 6,
    nz: int = 6,
    density_contrast: float = 1000.0,
    with_rubble: bool = True,
    with_fsi_solid: bool = True,
    open_top: bool = True,
    fsi_k: float = 5.0e2,
    dt: float = 1.0 / 60.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Track 6 Benchmark: 8^3 Coarse-Brick 3D Fluid Poisson (Rubble Cut-Cells + 1000:1 Multiphase)
    coupled bidirectionally via Cross-Grade FSI (J_solid = e_0 n^T) to an elastic solid plate!

    Represents a 48^3..512^3 sparse fluid domain compressed 512x onto its coarse 8^3 brick graph
    where classical GMG stalls on maze-like obstacles, 1000:1 liquid/air density jumps, and
    strong fluid-structure added-mass coupling.
    """
    g_rng = torch.Generator().manual_seed(seed)
    dx = 0.20  # 1 coarse brick = 8 fine voxels * 0.025 m
    # Build rubble solid-mask maze inside interior bricks (leaving connected channels)
    is_solid_brick = [[[False for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
    if with_rubble and nx >= 4 and ny >= 4 and nz >= 4:
        for ix in range(1, nx - 1):
            for iy in range(1, ny - 1):
                for iz in range(1, nz - 1):
                    # Baffle walls with staggered openings create high-tortuosity pressure paths
                    if (ix == nx // 2 and iy < ny - 2 and iz != nz // 2) or (
                        iz == nz // 2 and iy > 1 and ix != 1 and ix != nx - 2
                    ):
                        is_solid_brick[ix][iy][iz] = True

    coord_to_idx: dict[tuple[int, int, int], int] = {}
    brick_pos: list[list[float]] = []
    brick_rho: list[float] = []
    brick_top_dirichlet: list[bool] = []
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                if is_solid_brick[ix][iy][iz]:
                    continue
                idx = len(brick_pos)
                coord_to_idx[(ix, iy, iz)] = idx
                brick_pos.append(
                    [(ix - 0.5 * (nx - 1)) * dx, (iy + 0.5) * dx, (iz - 0.5 * (nz - 1)) * dx]
                )
                # Bottom half = heavy liquid (rho = density_contrast), top half = light air (rho = 1)
                brick_rho.append(density_contrast if iy < ny // 2 else 1.0)
                brick_top_dirichlet.append(open_top and (iy == ny - 1))

    Ns = len(brick_pos)
    edge_pairs: list[list[int]] = []
    edge_cond: list[float] = []
    edge_len: list[float] = []
    for (ix, iy, iz), u in coord_to_idx.items():
        for dix, diy, diz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            nb = (ix + dix, iy + diy, iz + diz)
            if nb in coord_to_idx:
                v = coord_to_idx[nb]
                # Harmonic face-averaged inverse density (1 / rho_face) * (cut-cell area / h)
                rho_face = 0.5 * (brick_rho[u] + brick_rho[v])
                # Partial cut-cell occlusion near rubble creates realistic 10x face-area contrast
                near_wall = (
                    (ix + 1 < nx and is_solid_brick[ix + 1][iy][iz])
                    or (iy + 1 < ny and is_solid_brick[ix][iy + 1][iz])
                )
                area_frac = 0.25 if near_wall else 1.0
                cond = (density_contrast / rho_face) * area_frac / dx
                edge_pairs.append([u, v])
                edge_cond.append(cond)
                edge_len.append(dx)

    # Coherent hydrostatic/jet divergence + local vortex noise (zero-sum when closed Neumann!)
    pos_t = torch.tensor(brick_pos, dtype=dtype, device=device)
    y_c = pos_t[:, 1] - pos_t[:, 1].mean()
    y_norm = y_c / y_c.abs().max().clamp_min(1e-6)
    x_c = pos_t[:, 0] - pos_t[:, 0].mean()
    x_norm = x_c / x_c.abs().max().clamp_min(1e-6)
    smooth_div = y_norm + 0.5 * torch.sin(math.pi * x_norm)
    noise_div = torch.randn(Ns, generator=g_rng, dtype=dtype).to(device)
    rhs_raw = 0.70 * smooth_div + 0.30 * noise_div
    if not open_top:
        rhs_raw = rhs_raw - rhs_raw.mean()

    # Optional coupled FSI elastic plate (2x2 or 3x3 cloth patch) submerged at mid-height
    fsi_links_list: list[list[int]] = []
    fsi_normals_list: list[list[float]] = []
    fsi_k_list: list[float] = []

    if with_fsi_solid:
        plate_n = 3
        plate_scene, plate_state = make_cloth_scene(
            grid_n=plate_n,
            layers=1,
            stiffness_mu=400.0,
            stiffness_lam=1200.0,
            bending_k=0.5,
            dt=dt,
            pin_corners=True,
            with_sphere=False,
            device=device,
            dtype=dtype,
        )
        # Shift plate to sit at y = (ny // 2) * dx inside the fluid tank and recompute exact rest frames!
        y_mid = (ny // 2) * dx
        plate_x = plate_state.x.clone()
        plate_x[:, 0] *= 0.6 * (nx * dx)
        plate_x[:, 2] *= 0.6 * (nz * dx)
        plate_x[:, 1] = y_mid
        assert plate_scene.triangles is not None
        assert plate_scene.base_edges_src is not None and plate_scene.base_edges_dst is not None
        plate_Dm_inv, plate_area = _compute_tri_rest_frames(plate_x, plate_scene.triangles)
        plate_rest_len = torch.linalg.norm(
            plate_x[plate_scene.base_edges_dst] - plate_x[plate_scene.base_edges_src], dim=-1
        ).clamp_min(1e-6)
        Np = plate_scene.num_nodes
        N = Ns + Np

        scalar_nodes = torch.arange(Ns, dtype=torch.long, device=device)
        scalar_pos = torch.tensor(brick_pos, dtype=dtype, device=device)
        x0 = torch.zeros((N, 3), dtype=dtype, device=device)
        x0[Ns:] = plate_x
        R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()
        fiber_kind = torch.cat(
            [
                torch.full((Ns,), FIBER_SCALAR_FIELD, dtype=torch.long, device=device),
                plate_scene.fiber_kind,
            ]
        )
        free_scalar = torch.tensor([not d for d in brick_top_dirichlet], dtype=torch.bool, device=device)
        free_mask = torch.cat([free_scalar, plate_scene.free_mask])
        mass = torch.cat([torch.zeros(Ns, dtype=dtype, device=device), plate_scene.mass])
        inertia = torch.zeros((N, 3), dtype=dtype, device=device)
        gravity = torch.tensor([0.0, -9.81, 0.0], dtype=dtype, device=device)
        x_tilde = x0.clone()
        x_tilde[Ns:] = plate_x + (dt * dt) * gravity * plate_scene.free_mask.unsqueeze(-1).to(dtype)

        # Couple every free plate vertex to its nearest fluid brick with upward normal n_e = (0, 1, 0)
        dists_mat = torch.cdist(plate_x, scalar_pos)
        nearest_b = torch.argmin(dists_mat, dim=-1)
        valid_pv = plate_scene.free_mask & free_scalar[nearest_b]
        pv_idx = torch.nonzero(valid_pv, as_tuple=False).squeeze(-1)

        tris = plate_scene.triangles + Ns if plate_scene.triangles is not None else None
        bend_quads = plate_scene.bend_quads + Ns if plate_scene.bend_quads is not None else None
        b_src = plate_scene.base_edges_src + Ns if plate_scene.base_edges_src is not None else None
        b_dst = plate_scene.base_edges_dst + Ns if plate_scene.base_edges_dst is not None else None
        if pv_idx.numel() > 0:
            n_fsi = int(pv_idx.numel())
            fsi_links: Optional[Tensor] = torch.stack([nearest_b[pv_idx], pv_idx + Ns], dim=-1)
            fsi_normals: Optional[Tensor] = (
                torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=device)
                .unsqueeze(0)
                .expand(n_fsi, 3)
                .clone()
            )
            fsi_k_t: Optional[Tensor] = torch.full((n_fsi,), fsi_k, dtype=dtype, device=device)
        else:
            fsi_links = None
            fsi_normals = None
            fsi_k_t = None
        fsi_ref = x0[fsi_links[:, 1]].clone() if fsi_links is not None else None

        scene = UnifiedScene(
            num_nodes=N,
            fiber_kind=fiber_kind,
            free_mask=free_mask,
            mass=mass,
            inertia_body=inertia,
            x_tilde=x_tilde,
            R_tilde=R.clone(),
            dt=dt,
            gravity=gravity,
            triangles=tris,
            tri_Dm_inv=plate_Dm_inv,
            tri_area=plate_area,
            tri_mu=plate_scene.tri_mu,
            tri_lam=plate_scene.tri_lam,
            bend_quads=bend_quads,
            bend_rest_angle=plate_scene.bend_rest_angle,
            bend_stiffness=plate_scene.bend_stiffness,
            scalar_nodes=scalar_nodes,
            scalar_pos=scalar_pos,
            scalar_edges=torch.tensor(edge_pairs, dtype=torch.long, device=device),
            scalar_edge_cond=torch.tensor(edge_cond, dtype=dtype, device=device),
            scalar_edge_len=torch.tensor(edge_len, dtype=dtype, device=device),
            scalar_diag_mass=None,
            scalar_rhs=rhs_raw,
            scalar_zero_mean=(not open_top) and (fsi_links is None),
            fsi_links=fsi_links,
            fsi_normals=fsi_normals,
            fsi_k=fsi_k_t,
            fsi_solid_ref=fsi_ref,
            base_edges_src=b_src,
            base_edges_dst=b_dst,
            base_edges_rest_len=plate_rest_len,
            base_edges_k=plate_scene.base_edges_k,
            base_edges_kind=plate_scene.base_edges_kind,
        )
        state = UnifiedState(x=x0, x_prev=x0.clone(), R=R, R_prev=R.clone())
        return scene, state

    # Pure Grade-0 coarse-brick fluid Poisson (no FSI solid)
    N = Ns
    scalar_nodes = torch.arange(Ns, dtype=torch.long, device=device)
    scalar_pos = torch.tensor(brick_pos, dtype=dtype, device=device)
    x0 = torch.zeros((N, 3), dtype=dtype, device=device)
    R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()
    free_mask = torch.tensor([not d for d in brick_top_dirichlet], dtype=torch.bool, device=device)
    scene = UnifiedScene(
        num_nodes=N,
        fiber_kind=torch.full((N,), FIBER_SCALAR_FIELD, dtype=torch.long, device=device),
        free_mask=free_mask,
        mass=torch.zeros(N, dtype=dtype, device=device),
        inertia_body=torch.zeros((N, 3), dtype=dtype, device=device),
        x_tilde=x0.clone(),
        R_tilde=R.clone(),
        dt=dt,
        gravity=torch.zeros(3, dtype=dtype, device=device),
        scalar_nodes=scalar_nodes,
        scalar_pos=scalar_pos,
        scalar_edges=torch.tensor(edge_pairs, dtype=torch.long, device=device),
        scalar_edge_cond=torch.tensor(edge_cond, dtype=dtype, device=device),
        scalar_edge_len=torch.tensor(edge_len, dtype=dtype, device=device),
        scalar_diag_mass=None,
        scalar_rhs=rhs_raw,
        scalar_zero_mean=not open_top,
    )
    state = UnifiedState(x=x0, x_prev=x0.clone(), R=R, R_prev=R.clone())
    return scene, state


def make_vibro_acoustic_scene(
    nx: int = 5,
    ny: int = 5,
    nz: int = 5,
    acoustic_mass: float = 25.0,
    coupling_k: float = 4.0e2,
    dt: float = 1.0 / 60.0,
    seed: int = 7,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Track 6 Benchmark: 4D Coupled Vibrating Elastic Wall <-> Helmholtz Acoustic Cavity.

    Uses the exact same Cross-Grade normal-flux Sheaf restriction map J_solid = e_0 n^T as FSI,
    with nonzero acoustic wave mass diagonal M_ac > 0 so Phi-gating activates smoothly on Grade-0!
    """
    scene, state = make_coarse_brick_fluid_fsi_scene(
        nx=nx,
        ny=ny,
        nz=nz,
        density_contrast=10.0,  # Acoustic impedance contrast (air vs porous absorber wall)
        with_rubble=False,
        with_fsi_solid=True,
        open_top=True,
        fsi_k=coupling_k,
        dt=dt,
        seed=seed,
        device=device,
        dtype=dtype,
    )
    assert scene.scalar_nodes is not None
    scene.scalar_diag_mass = torch.full(
        (scene.scalar_nodes.numel(),), acoustic_mass, dtype=dtype, device=device
    )
    return scene, state


_FLUID_VEL_TOPO_CACHE: dict[
    tuple[int, int, int, float, str, torch.dtype], tuple[Tensor, SheafEdgeBatch]
] = {}


def make_coarse_fluid_velocity_graph(
    nx: int = 6,
    ny: int = 6,
    nz: int = 6,
    voxel_size: float = 0.20,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, SheafEdgeBatch, Tensor]:
    """Build a 3D Taylor-Green + multiscale vortex velocity field on a coarse 8^3 brick graph.

    Returns (u_coarse, brick_edges, u_filtered_target) where `u_filtered_target` is the exact
    momentum-conserving Smagorinsky/Kolmogorov dissipated target for self-supervised Head-3
    GENERIC SGS training (zero external datasets!).
    """
    dev = torch.device(device)
    g_rng = torch.Generator().manual_seed(seed)
    N = nx * ny * nz
    cache_key = (nx, ny, nz, float(voxel_size), str(dev), dtype)
    cached = _FLUID_VEL_TOPO_CACHE.get(cache_key)
    if cached is not None:
        pos, edges = cached
        src_t = edges.src
        dst_t = edges.dst
    else:
        coords = []
        for iz in range(nz):
            for iy in range(ny):
                for ix in range(nx):
                    coords.append([ix * voxel_size, iy * voxel_size, iz * voxel_size])
        pos = torch.tensor(coords, dtype=dtype, device=dev)

        src_l, dst_l, dir_l = [], [], []
        def cid(ix: int, iy: int, iz: int) -> int:
            return ix + nx * (iy + ny * iz)

        for iz in range(nz):
            for iy in range(ny):
                for ix in range(nx):
                    u = cid(ix, iy, iz)
                    if ix + 1 < nx:
                        src_l.append(u); dst_l.append(cid(ix + 1, iy, iz)); dir_l.append([1.0, 0.0, 0.0])
                    if iy + 1 < ny:
                        src_l.append(u); dst_l.append(cid(ix, iy + 1, iz)); dir_l.append([0.0, 1.0, 0.0])
                    if iz + 1 < nz:
                        src_l.append(u); dst_l.append(cid(ix, iy, iz + 1)); dir_l.append([0.0, 0.0, 1.0])

        E = len(src_l)
        src_t = torch.tensor(src_l, dtype=torch.long, device=dev)
        dst_t = torch.tensor(dst_l, dtype=torch.long, device=dev)
        edges = SheafEdgeBatch(
            src=src_t,
            dst=dst_t,
            stiffness=torch.ones(E, dtype=dtype, device=dev),
            rest_len=torch.full((E,), voxel_size, dtype=dtype, device=dev),
            edge_dir=torch.tensor(dir_l, dtype=dtype, device=dev),
            strain=torch.zeros(E, dtype=dtype, device=dev),
            edge_kind=torch.full((E,), EDGE_SCALAR_FLUX, dtype=torch.long, device=dev),
            iso_ratio=torch.ones(E, dtype=dtype, device=dev),
        )
        if len(_FLUID_VEL_TOPO_CACHE) < 32:
            _FLUID_VEL_TOPO_CACHE[cache_key] = (pos, edges)

    # Multiscale 3D Taylor-Green vortex + high-frequency shear perturbations
    kx = 2.0 * math.pi / max(nx * voxel_size, 1e-4)
    ky = 2.0 * math.pi / max(ny * voxel_size, 1e-4)
    kz = 2.0 * math.pi / max(nz * voxel_size, 1e-4)
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    amp = 1.5 + float(torch.rand((), generator=g_rng).item()) * 1.5
    ux = amp * torch.sin(kx * x) * torch.cos(ky * y) * torch.cos(kz * z)
    uy = -amp * torch.cos(kx * x) * torch.sin(ky * y) * torch.cos(kz * z)
    uz = 0.4 * amp * torch.sin(2.0 * kx * x) * torch.sin(2.0 * kz * z)
    noise = 0.35 * amp * torch.randn((N, 3), generator=g_rng, dtype=dtype).to(dev)
    u0 = torch.stack([ux, uy, uz], dim=-1) + noise
    u0 = u0 - u0.mean(dim=0, keepdim=True)  # zero net momentum

    # Analytical Smagorinsky (C_s = 0.17) conservative reference flux target (dt = 1/60)
    dt_ref = 1.0 / 60.0
    du = u0[dst_t] - u0[src_t]
    du_n = torch.linalg.norm(du, dim=-1)
    cs2 = 0.17 * 0.17
    c_smag = (cs2 * (du_n / voxel_size) * dt_ref).clamp(0.0, 0.12)
    deg = torch.zeros(N, dtype=dtype, device=dev)
    deg.index_add_(0, src_t, c_smag)
    deg.index_add_(0, dst_t, c_smag)
    c_smag = c_smag * (0.90 / torch.maximum(deg[src_t], deg[dst_t]).clamp_min(0.90))
    flux = c_smag.unsqueeze(-1) * du
    delta = torch.zeros_like(u0)
    delta.index_add_(0, src_t, flux)
    delta.index_add_(0, dst_t, -flux)
    u_target = u0 + delta
    return u0, edges, u_target


@dataclass
class SaddlePointProblem:
    """Track 9 — Symmetric Indefinite Monolithic FSI / Mixed-FEM Saddle-Point System.

    Represents:
        [ A    B^T ] [ u ]   [ f ]
        [ B   -C   ] [ p ] = [ g ]
    where:
      - A > 0 is the solid elastic stiffness + inertia Hessian (`primal_scene`),
      - C >= 0 is the fluid pressure Poisson Laplacian (stored via `c_edges`, `c_cond`, `c_diag_base`),
      - B is the exact normal-flux interface operator (`fsi_links`, `fsi_normals`, `fsi_weights`),
      - `dual_scene` / `dual_graph` encodes the exact Elman–Silvester–Wathen Schur complement
        approximation S_hat = C + diag(B D_A^{-1} B^T) > 0 for GEODE 3.0's shared-weight
        2-block SPD preconditioner `GeodeSaddlePointOperator = diag(P_A, P_S)`.
    """

    primal_scene: UnifiedScene
    primal_state: UnifiedState
    primal_graph: SheafGraph
    dual_scene: UnifiedScene
    dual_state: UnifiedState
    dual_graph: SheafGraph
    fsi_links: Tensor  # (Ef, 2) [scalar_idx, solid_idx]
    fsi_normals: Tensor  # (Ef, 3) unit interface normals
    fsi_weights: Tensor  # (Ef,) coupling scale
    c_edges: Tensor  # (Ec, 2) fluid Poisson edges
    c_cond: Tensor  # (Ec,) fluid edge conductances
    c_diag_base: Tensor  # (Np,) base fluid diagonal mass (0 for pure incompressible Poisson)
    added_mass_diag: Tensor  # (Np,) exact diagonal of B D_A^{-1} B^T
    f_rhs: Tensor  # (Nu, 3) primal RHS
    g_rhs: Tensor  # (Np, 3) dual RHS (lane 0 active)
    density_ratio: float = 100.0
    tikhonov: float = 1e-6

    def lane_u(self) -> Tensor:
        return self.primal_scene.lane_mask(self.primal_state.x.dtype)

    def lane_p(self) -> Tensor:
        return self.dual_scene.lane_mask(self.dual_state.x.dtype)

    def apply_A(self, u: Tensor) -> Tensor:
        lu = self.lane_u()
        u_f = u * lu
        return self.primal_scene.hessian_vec(self.primal_state, u_f) + self.tikhonov * u_f

    def make_cached_apply_A(self) -> Callable[[Tensor], Tensor]:
        """Return a fast cached `u -> A u` closure reusing ONE autograd energy graph."""
        hvp_a = self.primal_scene.build_cached_hvp(self.primal_state)
        lu = self.lane_u()
        tik = self.tikhonov

        def _apply_a(u: Tensor) -> Tensor:
            u_f = u * (lu.unsqueeze(-1) if u.ndim == 3 else lu)
            return hvp_a(u_f) + tik * u_f

        return _apply_a

    def apply_B(self, u: Tensor) -> Tensor:
        lu = self.lane_u()
        lp = self.lane_p()
        u_f = u * lu
        out = torch.zeros_like(self.g_rhs)
        if self.fsi_links.numel() > 0:
            s_idx = self.fsi_links[:, 0]
            v_idx = self.fsi_links[:, 1]
            flux = (u_f[v_idx] * self.fsi_normals).sum(dim=-1) * self.fsi_weights
            out[:, 0].index_add_(0, s_idx, flux)
        return out * lp

    def apply_Bt(self, p: Tensor) -> Tensor:
        lu = self.lane_u()
        lp = self.lane_p()
        p_f = p * lp
        out = torch.zeros_like(self.f_rhs)
        if self.fsi_links.numel() > 0:
            s_idx = self.fsi_links[:, 0]
            v_idx = self.fsi_links[:, 1]
            force = (p_f[s_idx, 0] * self.fsi_weights).unsqueeze(-1) * self.fsi_normals
            out.index_add_(0, v_idx, force)
        return out * lu

    def apply_C(self, p: Tensor) -> Tensor:
        lp = self.lane_p()
        p_f = p * lp
        p0 = p_f[:, 0]
        out0 = self.c_diag_base * p0 + self.tikhonov * p0
        if self.c_edges.numel() > 0:
            eu = self.c_edges[:, 0]
            ev = self.c_edges[:, 1]
            diff = self.c_cond * (p0[eu] - p0[ev])
            out0 = out0.clone()
            out0.index_add_(0, eu, diff)
            out0.index_add_(0, ev, -diff)
        out = torch.zeros_like(p_f)
        out[:, 0] = out0
        return out * lp

    def apply_S_hat(self, p: Tensor) -> Tensor:
        """Exact SIMPLE / Elman-Silvester-Wathen Schur approximation S_hat = C + diag(B D_A^{-1} B^T)."""
        lp = self.lane_p()
        p_f = p * lp
        out = self.apply_C(p_f)
        out[:, 0] = out[:, 0] + self.added_mass_diag * p_f[:, 0]
        return out * lp

    def matvec(self, u: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
        """Exact symmetric indefinite saddle-point matvec (A u + B^T p, B u - C p)."""
        ku = self.apply_A(u) + self.apply_Bt(p)
        kp = self.apply_B(u) - self.apply_C(p)
        return ku, kp

    def make_cached_matvec(self) -> Callable[[Tensor, Tensor], tuple[Tensor, Tensor]]:
        """Return a fast cached saddle-point matvec reusing ONE autograd graph for A."""
        apply_a = self.make_cached_apply_A()

        def _matvec(u: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
            ku = apply_a(u) + self.apply_Bt(p)
            kp = self.apply_B(u) - self.apply_C(p)
            return ku, kp

        return _matvec


def make_monolithic_fsi_saddle_scene(
    nx: int = 4,
    ny: int = 4,
    nz: int = 4,
    plate_n: int = 3,
    rho_fluid: float = 100.0,
    rho_solid: float = 1.0,
    density_contrast: float = 100.0,
    with_rubble: bool = True,
    dt: float = 1.0 / 60.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SaddlePointProblem:
    """Track 9 Benchmark: Monolithic Added-Mass FSI Saddle-Point System (rho_f / rho_s up to 1000x).

    Builds an elastic submerged plate (`A > 0`) coupled to a 3D multiphase/rubble coarse-brick
    fluid domain (`C >= 0`) via exact normal-flux constraints `B`. Partitioned FSI diverges
    when `rho_fluid / rho_solid >= 1`, whereas GEODE 3.0's shared-weight 2-block SPD Schur
    preconditioner `diag(P_A, P_S)` accelerates Preconditioned MINRES dramatically!
    """
    # 1. Fluid dual domain (Grade-0 coarse-brick Poisson with open top Dirichlet)
    fluid_scene, fluid_state = make_coarse_brick_fluid_fsi_scene(
        nx=nx,
        ny=ny,
        nz=nz,
        density_contrast=density_contrast,
        with_rubble=with_rubble,
        with_fsi_solid=False,
        open_top=True,
        dt=dt,
        seed=seed,
        device=device,
        dtype=dtype,
    )
    assert fluid_scene.scalar_pos is not None
    assert fluid_scene.scalar_edges is not None
    assert fluid_scene.scalar_edge_cond is not None
    assert fluid_scene.scalar_rhs is not None
    Np = fluid_scene.num_nodes
    dx = 0.20

    # 2. Submerged light elastic solid plate (primal block A)
    solid_scene, solid_state = make_cloth_scene(
        grid_n=plate_n,
        layers=1,
        stiffness_mu=250.0,
        stiffness_lam=750.0,
        bending_k=0.35,
        dt=dt,
        pin_corners=True,
        with_sphere=False,
        device=device,
        dtype=dtype,
    )
    solid_scene.mass = solid_scene.mass * max(rho_solid, 1e-3)
    y_mid = (ny // 2) * dx
    plate_x = solid_state.x.clone()
    plate_x[:, 0] *= 0.65 * (nx * dx)
    plate_x[:, 2] *= 0.65 * (nz * dx)
    plate_x[:, 1] = y_mid
    assert solid_scene.triangles is not None
    assert solid_scene.base_edges_src is not None and solid_scene.base_edges_dst is not None
    plate_Dm_inv, plate_area = _compute_tri_rest_frames(plate_x, solid_scene.triangles)
    solid_scene.tri_Dm_inv = plate_Dm_inv
    solid_scene.tri_area = plate_area
    solid_scene.base_edges_rest_len = torch.linalg.norm(
        plate_x[solid_scene.base_edges_dst] - plate_x[solid_scene.base_edges_src], dim=-1
    ).clamp_min(1e-6)
    solid_state.x = plate_x
    solid_state.x_prev = plate_x.clone()
    solid_scene.x_tilde = plate_x + (dt * dt) * solid_scene.gravity * solid_scene.free_mask.unsqueeze(-1).to(dtype)

    primal_graph = solid_scene.build_sheaf_graph(solid_state)
    _, g_solid = solid_scene.energy_and_grad(solid_state)
    lane_u = stalk_lane_mask(solid_scene.fiber_kind, solid_scene.free_mask, dtype)
    f_rhs = -g_solid.detach() * lane_u

    # 3. Interface normal-flux operator B calibrated to physical added-mass ratio rho_fluid / rho_solid
    ratio = max(rho_fluid / max(rho_solid, 1e-6), 1e-3)
    # Estimate diagonal scales of A and C for physically realistic added-mass coupling strength
    c_diag_est = torch.zeros(Np, dtype=dtype, device=device)
    c_diag_est.index_add_(0, fluid_scene.scalar_edges[:, 0], fluid_scene.scalar_edge_cond)
    c_diag_est.index_add_(0, fluid_scene.scalar_edges[:, 1], fluid_scene.scalar_edge_cond)
    c_scale_t = c_diag_est[fluid_scene.free_mask].mean().clamp_min(1.0)
    d_a_inv = torch.linalg.inv(
        primal_graph.D_phys + 1e-6 * torch.eye(3, dtype=dtype, device=device).unsqueeze(0)
    )

    dists_mat = torch.cdist(plate_x, fluid_scene.scalar_pos)
    dists_mat = torch.where(
        fluid_scene.free_mask.unsqueeze(0), dists_mat, torch.full_like(dists_mat, 1e9)
    )
    nearest_b = torch.argmin(dists_mat, dim=-1)
    valid_pv = solid_scene.free_mask & fluid_scene.free_mask[nearest_b]
    pv_idx = torch.nonzero(valid_pv, as_tuple=False).squeeze(-1)

    added_mass = torch.zeros(Np, dtype=dtype, device=device)
    if pv_idx.numel() > 0:
        nb_idx = nearest_b[pv_idx]
        # Diagonal solid normal compliance n^T D_A^{-1} n for n = (0, 1, 0)
        n_comp = d_a_inv[pv_idx, 1, 1].clamp_min(1e-12)
        # Choose w_k so w_k^2 * (n^T D_A^{-1} n) == ratio * c_scale (true added-mass scaling!)
        fsi_weights = torch.sqrt((ratio * c_scale_t) / n_comp)
        fsi_links = torch.stack([nb_idx, pv_idx], dim=-1)
        n_fsi = int(pv_idx.numel())
        fsi_normals = (
            torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=device)
            .unsqueeze(0)
            .expand(n_fsi, 3)
            .clone()
        )
        added_mass.index_add_(0, nb_idx, fsi_weights * fsi_weights * n_comp)
    else:
        fsi_links = torch.empty((0, 2), dtype=torch.long, device=device)
        fsi_normals = torch.empty((0, 3), dtype=dtype, device=device)
        fsi_weights = torch.empty(0, dtype=dtype, device=device)

    # Embed exact SIMPLE Schur added-mass diagonal into dual_scene so dual_graph models S_hat = C + diag(B D_A^{-1} B^T)
    c_diag_base = torch.zeros(Np, dtype=dtype, device=device)
    fluid_scene.scalar_diag_mass = added_mass.clone()
    dual_graph = fluid_scene.build_sheaf_graph(fluid_state)

    lane_p = fluid_scene.lane_mask(dtype)
    g_rhs = torch.zeros((Np, 3), dtype=dtype, device=device)
    g_rhs[:, 0] = fluid_scene.scalar_rhs
    g_rhs = g_rhs * lane_p

    return SaddlePointProblem(
        primal_scene=solid_scene,
        primal_state=solid_state,
        primal_graph=primal_graph,
        dual_scene=fluid_scene,
        dual_state=fluid_state,
        dual_graph=dual_graph,
        fsi_links=fsi_links,
        fsi_normals=fsi_normals,
        fsi_weights=fsi_weights,
        c_edges=fluid_scene.scalar_edges,
        c_cond=fluid_scene.scalar_edge_cond,
        c_diag_base=c_diag_base,
        added_mass_diag=added_mass,
        f_rhs=f_rhs,
        g_rhs=g_rhs,
        density_ratio=ratio,
    )


def make_multiphase_variable_density_scene(
    nx: int = 6,
    ny: int = 6,
    nz: int = 6,
    rho_heavy: float = 1000.0,
    rho_light: float = 1.0,
    surface_tension: float = 0.072,
    open_top: bool = False,
    dt: float = 1.0 / 60.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Phase B Benchmark: 3D Curved Variable-Density Multiphase Poisson (1000:1 Liquid-Gas + CSF).

    Mirrors `kerf-sim/src/fluid/multiphase.rs`: a curved 3D heavy liquid droplet + bottom pool
    immersed in light gas with sharp harmonic face-averaged inverse density conductance and
    Balanced-Force Continuum Surface Force (CSF) capillary pressure divergence along the interface.
    """
    g_rng = torch.Generator().manual_seed(seed)
    dx = 0.12
    N = nx * ny * nz
    coords: list[list[float]] = []
    alpha_list: list[float] = []  # VOF volume fraction in [0, 1]
    dirichlet_list: list[bool] = []

    cx = 0.5 * (nx - 1) * dx
    cy = 0.58 * (ny - 1) * dx
    cz = 0.5 * (nz - 1) * dx
    drop_r = 0.28 * min(nx, ny, nz) * dx
    pool_y = 0.28 * (ny - 1) * dx

    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                x = ix * dx
                y = iy * dx
                z = iz * dx
                coords.append([x - cx, y, z - cz])
                # Curved ellipsoidal liquid droplet + wavy bottom liquid pool
                r_drop = math.sqrt(((x - cx) / 1.15) ** 2 + (y - cy) ** 2 + ((z - cz) / 0.90) ** 2)
                phi_drop = drop_r - r_drop
                wave = 0.35 * dx * math.sin(2.0 * math.pi * ix / max(nx - 1, 1))
                phi_pool = (pool_y + wave) - y
                phi = max(phi_drop, phi_pool)
                # Sharp VOF transition over ~0.35 * dx
                alpha = 1.0 / (1.0 + math.exp(-phi / (0.18 * dx)))
                alpha_list.append(alpha)
                dirichlet_list.append(open_top and (iy == ny - 1))

    def cid(ix: int, iy: int, iz: int) -> int:
        return ix + nx * (iy + ny * iz)

    rho = [rho_light + a * (rho_heavy - rho_light) for a in alpha_list]
    edge_pairs: list[list[int]] = []
    edge_cond: list[float] = []
    edge_len: list[float] = []
    rhs_list: list[float] = [0.0] * N

    # Curvature proxy for Balanced-Force CSF: kappa ~= 2 / drop_r on curved interface
    kappa_csf = 2.0 / max(drop_r, 1e-3)
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                u = cid(ix, iy, iz)
                for dix, diy, diz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    jx, jy, jz = ix + dix, iy + diy, iz + diz
                    if jx < nx and jy < ny and jz < nz:
                        v = cid(jx, jy, jz)
                        rho_face = 0.5 * (rho[u] + rho[v])
                        # Variable-density conductance (rho_heavy / rho_face) / dx spans 1..1000x across curved drop!
                        cond = (rho_heavy / max(rho_face, 1e-6)) / dx
                        edge_pairs.append([u, v])
                        edge_cond.append(cond)
                        edge_len.append(dx)
                        # Balanced-Force CSF capillary flux jump across interface edges
                        d_alpha = alpha_list[v] - alpha_list[u]
                        if abs(d_alpha) > 1e-3:
                            csf_flux = (surface_tension * kappa_csf * d_alpha * (rho_heavy / rho_face)) / dx
                            rhs_list[u] -= csf_flux
                            rhs_list[v] += csf_flux

    # Add hydrostatic + smooth velocity divergence perturbation
    rhs = torch.tensor(rhs_list, dtype=dtype, device=device)
    pos_t = torch.tensor(coords, dtype=dtype, device=device)
    y_norm = (pos_t[:, 1] - pos_t[:, 1].mean()) / pos_t[:, 1].std().clamp_min(1e-4)
    noise = torch.randn(N, generator=g_rng, dtype=dtype).to(device)
    rhs = rhs + 2.5 * y_norm + 0.5 * noise
    if not open_top:
        rhs = rhs - rhs.mean()

    scalar_nodes = torch.arange(N, dtype=torch.long, device=device)
    x0 = torch.zeros((N, 3), dtype=dtype, device=device)
    R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()
    free_mask = torch.tensor([not d for d in dirichlet_list], dtype=torch.bool, device=device)

    scene = UnifiedScene(
        num_nodes=N,
        fiber_kind=torch.full((N,), FIBER_SCALAR_FIELD, dtype=torch.long, device=device),
        free_mask=free_mask,
        mass=torch.zeros(N, dtype=dtype, device=device),
        inertia_body=torch.zeros((N, 3), dtype=dtype, device=device),
        x_tilde=x0.clone(),
        R_tilde=R.clone(),
        dt=dt,
        gravity=torch.zeros(3, dtype=dtype, device=device),
        scalar_nodes=scalar_nodes,
        scalar_pos=pos_t,
        scalar_edges=torch.tensor(edge_pairs, dtype=torch.long, device=device),
        scalar_edge_cond=torch.tensor(edge_cond, dtype=dtype, device=device),
        scalar_edge_len=torch.tensor(edge_len, dtype=dtype, device=device),
        scalar_diag_mass=None,
        scalar_rhs=rhs,
        scalar_zero_mean=not open_top,
    )
    state = UnifiedState(x=x0, x_prev=x0.clone(), R=R, R_prev=R.clone())
    return scene, state


def make_mpm_elastoplastic_grid_scene(
    nx: int = 5,
    ny: int = 4,
    nz: int = 4,
    contrast: float = 1.0e4,
    mu_base: float = 350.0,
    dt: float = 1.0 / 60.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Phase B Benchmark: Implicit MPM/FLIP Elasto-Plastic Grid Solve (J2/Drucker-Prager Softening).

    Mirrors `kerf-sim/src/mpm/implicit_flip.rs`: solves `(M + dt^2 K_ep) dv = rhs` on a 3D grid
    combining a stiff elastic core (`contrast * mu_base`), softened near-incompressible yielded
    shear bands (`mu_yield << lam_bulk`, Poisson ratio nu -> 0.495), bottom boundary pins, and
    oblique impact momentum.
    """
    scene, state = make_tet_softbody_scene(
        nx=nx,
        ny=ny,
        nz=nz,
        mu=mu_base,
        lam=mu_base * 6.0,
        stiffness_contrast=1.0,
        mass_contrast=1.0,
        dt=dt,
        seed=seed,
        device=device,
        dtype=dtype,
    )
    assert scene.tets is not None and scene.tet_mu is not None and scene.tet_lam is not None
    assert scene.base_edges_src is not None and scene.base_edges_dst is not None

    # Compute tet centroids to partition stiff elastic core vs yielded Drucker-Prager shear bands
    t_center = 0.25 * (
        state.x[scene.tets[:, 0]]
        + state.x[scene.tets[:, 1]]
        + state.x[scene.tets[:, 2]]
        + state.x[scene.tets[:, 3]]
    )
    c_mid = state.x.mean(dim=0)
    d_core = torch.linalg.norm(t_center - c_mid.unsqueeze(0), dim=-1)
    core_rad = 0.28 * float(torch.linalg.norm(state.x.max(dim=0).values - state.x.min(dim=0).values).item())

    is_core = d_core < core_rad
    # Shear band diagonal plane |(x - cx) - 1.5*(y - cy)| < band_w -> J2 softened shear, high bulk!
    band_dist = ((t_center[:, 0] - c_mid[0]) - 1.5 * (t_center[:, 1] - c_mid[1])).abs()
    is_yielded = (~is_core) & (band_dist < 0.14)

    mu_t = torch.full_like(scene.tet_mu, mu_base)
    lam_t = torch.full_like(scene.tet_lam, mu_base * 5.0)
    # Stiff compacted elastic core
    mu_t = torch.where(is_core, mu_t * contrast, mu_t)
    lam_t = torch.where(is_core, lam_t * contrast, lam_t)
    # Yielded Drucker-Prager / J2 plastic shear band: soft shear (0.05*mu) + high near-incompressible bulk (40*mu)
    mu_t = torch.where(is_yielded, torch.full_like(mu_t, 0.05 * mu_base), mu_t)
    lam_t = torch.where(is_yielded, torch.full_like(lam_t, 40.0 * mu_base), lam_t)

    scene.tet_mu = mu_t
    scene.tet_lam = lam_t

    # Re-assemble exact FEM off-diagonal edge stiffness & bulk/shear isotropy from incident tets
    # so AMG aggregates and anisotropic edge tensors accurately resolve BOTH the stiff elastic core
    # AND the yielded near-incompressible Drucker-Prager / J2 shear band (mu_t << lam_t).
    assert scene.tet_Dm_inv is not None and scene.tet_vol is not None
    scene.base_edges_k, scene.base_edges_iso = _compute_tet_edge_stiffness_and_iso(
        scene.num_nodes,
        scene.tets,
        scene.tet_Dm_inv,
        scene.tet_vol,
        mu_t,
        lam_t,
        scene.base_edges_src,
        scene.base_edges_dst,
    )

    # Pin bottom slab (y == min_y) like an MPM sticky floor and apply oblique shear impact impulse
    y_min = float(state.x[:, 1].min().item())
    scene.free_mask = state.x[:, 1] > (y_min + 1e-4)
    free_f = scene.free_mask.unsqueeze(-1).to(dtype)
    vel_imp = torch.zeros_like(state.x)
    vel_imp[:, 0] = 1.8 * ((state.x[:, 1] - y_min) / max(float(state.x[:, 1].max().item()) - y_min, 1e-4))
    vel_imp[:, 1] = -1.2
    scene.x_tilde = state.x + free_f * (dt * vel_imp + (dt * dt) * scene.gravity)
    return scene, state


def make_metriplectic_fluid_graph(
    nx: int = 6,
    ny: int = 6,
    nz: int = 6,
    voxel_size: float = 0.20,
    dt: float = 1.0 / 60.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, SheafEdgeBatch, Tensor, Tensor, Tensor]:
    """Track 10 Benchmark: 3D Coarse-Brick Metriplectic Turbulence Target (L, M, e_sgs).

    Returns `(u0, edges, e_sgs0, u_target, e_sgs_target)` combining:
      1. Exact reversible gyroscopic vortex-tilting flux (`L = -L^T`, energy-preserving),
      2. Irreversible Smagorinsky forward cascade (`M >= 0`, feeding `e_sgs`), and
      3. Energy-budgeted shear backscatter (`e_sgs -> u`, guaranteeing `E_tot_target <= E_tot_0`).
    """
    u0, edges, _ = make_coarse_fluid_velocity_graph(
        nx=nx, ny=ny, nz=nz, voxel_size=voxel_size, seed=seed, device=device, dtype=dtype
    )
    N = u0.shape[0]
    src = edges.src
    dst = edges.dst
    du = u0[dst] - u0[src]
    du_n = torch.linalg.norm(du, dim=-1)
    u_rms = torch.sqrt((u0 * u0).sum(dim=-1).mean() + 1e-8)

    # Initialize positive unresolved subgrid turbulent kinetic energy reservoir e_sgs0 >= 0
    node_shear_sq = torch.zeros(N, dtype=dtype, device=device)
    node_deg = torch.zeros(N, dtype=dtype, device=device)
    ones_e = torch.ones(edges.num_edges, dtype=dtype, device=device)
    node_shear_sq.index_add_(0, src, 0.5 * (du * du).sum(dim=-1))
    node_shear_sq.index_add_(0, dst, 0.5 * (du * du).sum(dim=-1))
    node_deg.index_add_(0, src, ones_e)
    node_deg.index_add_(0, dst, ones_e)
    e_sgs0 = (0.04 * node_shear_sq / node_deg.clamp_min(1.0)).clamp_min(1e-6)

    # 1. Reference reversible gyroscopic vortex-tilting flux (exact O(3)-equivariant & momentum-conserving)
    shear_dt = (du_n / max(voxel_size, 1e-5)) * dt
    theta_ref = 0.09 * torch.tanh(shear_dt)
    axis_raw = torch.linalg.cross(du, edges.edge_dir, dim=-1)
    axis_hat, axis_n = safe_unit(axis_raw, eps=1e-8 * u_rms)
    sin_gate = (axis_n.squeeze(-1) / (du_n + 1e-8 * u_rms)).clamp(0.0, 1.0)
    R_e = so3_exp((theta_ref * sin_gate).unsqueeze(-1) * axis_hat)
    du_rot = torch.bmm(R_e, du.unsqueeze(-1)).squeeze(-1)
    alpha_e = 1.0 / torch.maximum(node_deg[src], node_deg[dst]).clamp_min(1.0)
    flux_rev = (0.5 * alpha_e).unsqueeze(-1) * (du - du_rot)
    delta_rev = torch.zeros_like(u0)
    delta_rev.index_add_(0, src, flux_rev)
    delta_rev.index_add_(0, dst, -flux_rev)
    u_rev = u0 + delta_rev

    # 2. Reference Smagorinsky forward cascade into e_sgs
    du_rev = u_rev[dst] - u_rev[src]
    du_rev_n = torch.linalg.norm(du_rev, dim=-1)
    c_smag = ((0.17 * 0.17) * (du_rev_n / max(voxel_size, 1e-5)) * dt).clamp(0.0, 0.14)
    deg_c = torch.zeros(N, dtype=dtype, device=device)
    deg_c.index_add_(0, src, c_smag)
    deg_c.index_add_(0, dst, c_smag)
    c_safe = c_smag * (0.90 / torch.maximum(deg_c[src], deg_c[dst]).clamp_min(0.90))
    flux_diss = c_safe.unsqueeze(-1) * du_rev
    delta_diss = torch.zeros_like(u0)
    delta_diss.index_add_(0, src, flux_diss)
    delta_diss.index_add_(0, dst, -flux_diss)
    u_mid = u_rev + delta_diss

    ke0 = 0.5 * (u0 * u0).sum()
    ke_mid = 0.5 * (u_mid * u_mid).sum()
    ke_drop = (ke0 - ke_mid).clamp_min(0.0)
    e_decayed = e_sgs0 * math.exp(-0.05 * dt)
    ew = c_safe * (du_rev * du_rev).sum(dim=-1)
    nw = torch.zeros(N, dtype=dtype, device=device)
    nw.index_add_(0, src, 0.5 * ew)
    nw.index_add_(0, dst, 0.5 * ew)
    wsum = nw.sum().clamp_min(1e-18)
    e_mid = (e_decayed + (0.85 * ke_drop) * (nw / wsum)).clamp_min(0.0)

    # 3. Reference controlled transverse shear backscatter (budgeted strictly by 0.5 * sum(e_mid))
    du_mid = u_mid[dst] - u_mid[src]
    du_par = (du_mid * edges.edge_dir).sum(dim=-1, keepdim=True) * edges.edge_dir
    du_perp = du_mid - du_par
    e_amp = torch.sqrt((0.5 * (e_mid[src] + e_mid[dst]) / (u_rms * u_rms).clamp_min(1e-12)).clamp_min(0.0)).clamp(0.0, 2.0)
    c_bs = (0.18 * e_amp * c_safe.clamp_max(0.25)).clamp(0.0, 0.20)
    flux_bs = -c_bs.unsqueeze(-1) * du_perp
    delta_bs = torch.zeros_like(u0)
    delta_bs.index_add_(0, src, flux_bs)
    delta_bs.index_add_(0, dst, -flux_bs)

    e_avail = 0.5 * e_mid.sum()
    a_q = 0.5 * (delta_bs * delta_bs).sum()
    b_q = (u_mid * delta_bs).sum()
    if float((a_q + b_q).item()) > float(e_avail.item()) and float(a_q.item()) > 1e-18:
        disc = (b_q * b_q + 4.0 * a_q * e_avail).clamp_min(0.0)
        s_bs = ((-b_q + torch.sqrt(disc)) / (2.0 * a_q.clamp_min(1e-18))).clamp(0.0, 1.0)
    else:
        s_bs = u0.new_tensor(1.0)
    u_target = u_mid + s_bs * delta_bs
    dk_actual = (0.5 * (u_target * u_target).sum() - ke_mid).clamp_min(0.0)
    deduct = (dk_actual / e_mid.sum().clamp_min(1e-18)).clamp(0.0, 1.0)
    e_sgs_target = (e_mid * (1.0 - deduct)).clamp_min(0.0)
    return u0, edges, e_sgs0, u_target, e_sgs_target


def make_metriplectic_clumping_fluid_graph(
    nx: int = 5,
    ny: int = 5,
    nz: int = 5,
    voxel_size: float = 0.20,
    dt: float = 1.0 / 60.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, SheafEdgeBatch, Tensor, Tensor, Tensor, Tensor]:
    """Track 19 Benchmark: Metriplectic (L, M, e_sgs) + Non-Exponential Gamma Optical Clumping target.

    Extends `make_metriplectic_fluid_graph` with a physically grounded subgrid density clumping
    reference `beta_target = Var(rho) / mean(rho)^2` calibrated from turbulent intensity
    `e_sgs / u_scale^2` and shear intermittency (strictly 0 when `e_sgs == 0`, capped below 2.0).
    """
    u0, edges, e_sgs0, u_target, e_sgs_target = make_metriplectic_fluid_graph(
        nx=nx, ny=ny, nz=nz, voxel_size=voxel_size, dt=dt, seed=seed, device=device, dtype=dtype
    )
    N = u0.shape[0]
    src, dst = edges.src, edges.dst
    du = u0[dst] - u0[src]
    du_n = torch.linalg.norm(du, dim=-1)
    u_rms = torch.sqrt((u0 * u0).sum(dim=-1).mean().clamp_min(1e-8))
    u_sq = (u_rms * u_rms).clamp_min(1e-8)

    # Local turbulent intensity r_e = e_mean / u_rms^2 + shear intermittency -> Gamma clumping beta
    e_mean = 0.5 * (e_sgs0[src] + e_sgs0[dst]) / u_sq
    du_hat, _ = safe_unit(du, eps=1e-12)
    div_al = (du_hat * edges.edge_dir).sum(dim=-1).abs().clamp(0.0, 1.0)
    shear_al = torch.sqrt((1.0 - div_al * div_al).clamp_min(0.0))
    # Subgrid density variance grows with turbulent energy reservoir and transverse shear filaments
    beta_edge_ref = (1.6 * (e_mean / (e_mean + 0.05)) * (0.45 + 0.55 * shear_al)).clamp(0.0, 1.95)
    beta_sum = torch.zeros(N, dtype=dtype, device=u0.device)
    deg = torch.zeros(N, dtype=dtype, device=u0.device)
    ones_e = torch.ones(edges.num_edges, dtype=dtype, device=u0.device)
    beta_sum.index_add_(0, src, beta_edge_ref)
    beta_sum.index_add_(0, dst, beta_edge_ref)
    deg.index_add_(0, src, ones_e)
    deg.index_add_(0, dst, ones_e)
    beta_target = (beta_sum / deg.clamp_min(1.0)) * (e_sgs0 > 0.0).to(dtype)
    return u0, edges, e_sgs0, u_target, e_sgs_target, beta_target


def _phi_cell_3d_scalar(tau_h: float) -> float:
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
    t = max(0.0, float(tau_h))
    if t <= 1e-4:
        return 1.0
    acc = 0.0
    for mu, w in zip(gl_mu, gl_w):
        x = 0.5 * t / mu
        if x <= 1e-4:
            phi1d = 1.0 + (x * x) / 6.0
        elif x >= 40.0:
            phi1d = 0.0
        else:
            r = x / math.sinh(x)
            phi1d = r * r * math.cosh(x)
        acc += w * (mu * mu) * phi1d
    return max(1e-12, min(1.2, 3.0 * acc))


def _phi_cell_3d_clumped_scalar(tau_h: float, beta: float) -> float:
    b = max(0.0, min(2.0, float(beta)))
    if b <= 1e-6:
        return _phi_cell_3d_scalar(tau_h)
    disc = math.sqrt(b * (1.0 + b))
    lam_p = 1.0 + b + disc
    lam_m = (1.0 + b) / lam_p
    r = math.sqrt(b / (1.0 + b))
    w_m = 0.5 + 0.5 * r
    w_p = 0.5 - 0.5 * r
    val = (w_m / (lam_m * lam_m)) * _phi_cell_3d_scalar(lam_m * tau_h) + (
        w_p / (lam_p * lam_p)
    ) * _phi_cell_3d_scalar(lam_p * tau_h)
    return max(1e-12, min(3.6, val))


def make_radiative_vef_cloud_scene(
    nx: int = 6,
    ny: int = 6,
    nz: int = 6,
    optical_contrast: float = 1.0e5,
    albedo: float = 0.985,
    eddington_chi: float = 0.78,
    absorption_regime: float = 1.0,
    clumping_beta: float = 0.0,
    use_phi_cell: bool = True,
    dt: float = 1.0 / 60.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Track 16, 19 & 20 Benchmark: 3D Heterogeneous Cloud-Vacuum Clumped Radiative VEF / RC-DSA.

    Models `(-div(D_VEF * Phi_3D^clump(tau_h, beta) grad) + sigma_a) J = Q` with:
      - `10^4..10^6x` cloud-to-vacuum extinction contrast,
      - Anisotropic M1 Eddington tensor `E = ((1 - chi)/2) I + ((3*chi - 1)/2) f_hat f_hat^T`,
      - Exact 2-point GGL clumped & thick-cell moment-consistent factor `Phi_3D^clump(tau_h, beta)`,
      - Exact 3D Marshak vacuum boundary conductance (`alpha_3 = 0.5`),
      - Reaction-diffusion ratio spanning pure scattering (`varpi -> 1`) to strong absorption.
    Uses `EDGE_RADIATIVE_ANISO` with O(3)-invariant Eddington alignment features.
    """
    g_rng = torch.Generator().manual_seed(seed)
    h = 1.0 / float(max(nx, ny, nz))
    cell_vol = h * h * h
    N = nx * ny * nz
    alpha_3d = 0.5
    chi = max(1.0 / 3.0, min(0.96, float(eddington_chi)))
    beta_cloud = max(0.0, min(2.0, float(clumping_beta)))

    # Random unit beam axis f_hat (exact O(3)-invariant when rotated with geometry)
    f_raw = torch.randn(3, generator=g_rng, dtype=torch.float64)
    f_hat = f_raw / f_raw.norm().clamp_min(1e-8)
    lam_par = chi
    lam_perp = 0.5 * (1.0 - chi)
    iso_ratio_val = lam_perp / max(lam_par, 1e-6)

    def cid(ix: int, iy: int, iz: int) -> int:
        return ix + nx * (iy + ny * iz)

    coords: list[list[float]] = []
    sigma_t_list: list[float] = []
    sigma_a_list: list[float] = []
    beta_list: list[float] = []
    rhs_list: list[float] = []

    st_cloud = 60.0
    st_vac = st_cloud / max(optical_contrast, 10.0)
    void_floor = 1.0 / (max(nx, ny, nz) * h)

    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                x = (ix + 0.5) * h - 0.5
                y = (iy + 0.5) * h - 0.5
                z = (iz + 0.5) * h - 0.5
                coords.append([x, y, z])
                r = math.sqrt((x / 0.34) ** 2 + ((y - 0.04) / 0.28) ** 2 + (z / 0.32) ** 2)
                if r < 1.0:
                    st = st_cloud * (0.35 + 0.65 * (1.0 - r * r))
                    w_loc = min(0.9999, max(0.05, albedo))
                    b_loc = beta_cloud * (0.5 + 0.5 * r)
                else:
                    st = st_vac
                    w_loc = 0.5
                    b_loc = 0.0
                sa = st * (1.0 - w_loc) * max(absorption_regime, 1e-4)
                sigma_t_list.append(st)
                sigma_a_list.append(sa)
                beta_list.append(b_loc)
                # Hot glowing core + top-lit cloud boundary source
                rf = math.sqrt(x * x + (y + 0.14) ** 2 + z * z)
                q = (12.0 if rf < 0.14 else 0.0) + (2.5 if (r < 1.0 and y > 0.06) else 0.05)
                rhs_list.append(q * cell_vol)

    # Precompute per-axis Eddington directional projection e_a^T E e_a (strictly O(3)-invariant!)
    axes = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    axis_e_proj = [
        lam_perp + (lam_par - lam_perp) * float(f_hat[a].item() ** 2) for a in range(3)
    ]
    axis_aniso = [
        (axis_e_proj[a] - lam_perp) / max(lam_par - lam_perp, 1e-6) for a in range(3)
    ]

    phi_cell = [
        _phi_cell_3d_clumped_scalar(sigma_t_list[u] * h, beta_list[u]) if use_phi_cell else 1.0
        for u in range(N)
    ]
    diag_mass = [sa * cell_vol for sa in sigma_a_list]
    edge_pairs: list[list[int]] = []
    edge_cond: list[float] = []
    edge_len: list[float] = []
    edge_iso: list[float] = []
    edge_aniso: list[float] = []

    def bnd_cond(d_val: float) -> float:
        if d_val <= 1e-18:
            return 0.0
        return alpha_3d * h * h / (1.0 + alpha_3d * h / (2.0 * d_val))

    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                u = cid(ix, iy, iz)
                st0 = max(sigma_t_list[u], void_floor)
                c_xyz = (ix, iy, iz)
                dims = (nx, ny, nz)
                for a, (dx_s, dy_s, dz_s) in enumerate(axes):
                    d0 = axis_e_proj[a] * phi_cell[u] / st0
                    if c_xyz[a] == 0:
                        diag_mass[u] += bnd_cond(d0)
                    if c_xyz[a] + 1 < dims[a]:
                        v = cid(ix + dx_s, iy + dy_s, iz + dz_s)
                        st1 = max(sigma_t_list[v], void_floor)
                        d1 = axis_e_proj[a] * phi_cell[v] / st1
                        w = (2.0 * d0 * d1 / max(d0 + d1, 1e-18)) * h
                        edge_pairs.append([u, v])
                        edge_cond.append(w)
                        edge_len.append(h)
                        edge_iso.append(iso_ratio_val)
                        edge_aniso.append(axis_aniso[a])
                    else:
                        diag_mass[u] += bnd_cond(d0)

    scalar_nodes = torch.arange(N, dtype=torch.long, device=device)
    x0 = torch.zeros((N, 3), dtype=dtype, device=device)
    R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()
    pos_t = torch.tensor(coords, dtype=dtype, device=device)
    noise = 0.15 * torch.randn(N, generator=g_rng, dtype=dtype).to(device) * cell_vol
    rhs_t = torch.tensor(rhs_list, dtype=dtype, device=device) + noise.abs()

    scene = UnifiedScene(
        num_nodes=N,
        fiber_kind=torch.full((N,), FIBER_SCALAR_FIELD, dtype=torch.long, device=device),
        free_mask=torch.ones(N, dtype=torch.bool, device=device),
        mass=torch.zeros(N, dtype=dtype, device=device),
        inertia_body=torch.zeros((N, 3), dtype=dtype, device=device),
        x_tilde=x0.clone(),
        R_tilde=R.clone(),
        dt=dt,
        gravity=torch.zeros(3, dtype=dtype, device=device),
        scalar_nodes=scalar_nodes,
        scalar_pos=pos_t,
        scalar_edges=torch.tensor(edge_pairs, dtype=torch.long, device=device),
        scalar_edge_cond=torch.tensor(edge_cond, dtype=dtype, device=device),
        scalar_edge_len=torch.tensor(edge_len, dtype=dtype, device=device),
        scalar_diag_mass=torch.tensor(diag_mass, dtype=dtype, device=device),
        scalar_rhs=rhs_t,
        scalar_zero_mean=False,
        scalar_edge_kind=torch.full((len(edge_pairs),), EDGE_RADIATIVE_ANISO, dtype=torch.long, device=device),
        scalar_edge_iso=torch.tensor(edge_iso, dtype=dtype, device=device),
        scalar_edge_aniso=torch.tensor(edge_aniso, dtype=dtype, device=device),
    )
    state = UnifiedState(x=x0, x_prev=x0.clone(), R=R, R_prev=R.clone())
    return scene, state


def make_mesh_sss_scene(
    nu: int = 16,
    nv: int = 10,
    mfp_base: float = 0.14,
    mfp_contrast: float = 10.0,
    aspect_stretch: float = 3.0,
    dt: float = 1.0 / 60.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Track 20 Benchmark: 3D Curved High-Aspect-Ratio Mesh Screened-Poisson Subsurface Scattering.

    Mirrors `kerf-sim/src/accel/transport/sss.rs::build_mesh_screened_poisson`:
      `(M + L_cot(ell^2)) J = M E_in`
    with non-negative clamped cotangent weights, spatially heterogeneous mean-free-path contrast,
    and `EDGE_RADIATIVE_ANISO` edge metadata.
    """
    g_rng = torch.Generator().manual_seed(seed)
    N = nu * nv

    def vid(u: int, v: int) -> int:
        return (u % nu) * nv + (v % nv)

    v_list: list[list[float]] = []
    mfp_list: list[float] = []
    e_in_list: list[float] = []
    for u in range(nu):
        phi = u * (2.0 * math.pi / nu)
        for v in range(nv):
            th = v * (2.0 * math.pi / nv)
            rr = 0.8 + 0.24 * math.cos(th)
            x = rr * math.cos(phi) * aspect_stretch
            y = 0.24 * math.sin(th)
            z = rr * math.sin(phi)
            v_list.append([x, y, z])
            scale = math.sqrt(max(mfp_contrast, 1.0)) if abs(phi - 1.4) < 0.85 else (1.0 / math.sqrt(max(mfp_contrast, 1.0)))
            mfp_list.append(mfp_base * scale)
            ldot = max(0.0, 0.55 * math.cos(th) * math.cos(phi) + 0.75 * math.sin(th) + 0.35 * math.cos(th) * math.sin(phi))
            e_in_list.append(0.1 + 3.0 * ldot)

    area = [0.0] * N
    edge_geo: dict[tuple[int, int], float] = {}
    for u in range(nu):
        for v in range(nv):
            a, b, c, d = vid(u, v), vid(u + 1, v), vid(u + 1, v + 1), vid(u, v + 1)
            for ia, ib, ic in ((a, b, c), (a, c, d)):
                pa, pb, pc = v_list[ia], v_list[ib], v_list[ic]
                ab = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
                ac = (pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2])
                cx_ = ab[1] * ac[2] - ab[2] * ac[1]
                cy_ = ab[2] * ac[0] - ab[0] * ac[2]
                cz_ = ab[0] * ac[1] - ab[1] * ac[0]
                t_area = 0.5 * math.sqrt(cx_ * cx_ + cy_ * cy_ + cz_ * cz_)
                if t_area <= 1e-12:
                    continue
                for idx_v in (ia, ib, ic):
                    area[idx_v] += t_area / 3.0
                for eu, ev, opp in ((ia, ib, ic), (ib, ic, ia), (ic, ia, ib)):
                    po = v_list[opp]
                    e1 = (v_list[eu][0] - po[0], v_list[eu][1] - po[1], v_list[eu][2] - po[2])
                    e2 = (v_list[ev][0] - po[0], v_list[ev][1] - po[1], v_list[ev][2] - po[2])
                    dot12 = e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2]
                    crx = e1[1] * e2[2] - e1[2] * e2[1]
                    cry = e1[2] * e2[0] - e1[0] * e2[2]
                    crz = e1[0] * e2[1] - e1[1] * e2[0]
                    sin_t = max(math.sqrt(crx * crx + cry * cry + crz * crz), 1e-12)
                    cot = max(0.05, dot12 / sin_t)
                    key = (eu, ev) if eu < ev else (ev, eu)
                    edge_geo[key] = edge_geo.get(key, 0.0) + 0.5 * cot

    edge_pairs: list[list[int]] = []
    edge_cond: list[float] = []
    edge_len: list[float] = []
    edge_iso: list[float] = []
    edge_aniso: list[float] = []
    for (eu, ev), gw in edge_geo.items():
        d0 = mfp_list[eu] ** 2
        d1 = mfp_list[ev] ** 2
        w = (2.0 * d0 * d1 / max(d0 + d1, 1e-18)) * gw
        dv = (v_list[ev][0] - v_list[eu][0], v_list[ev][1] - v_list[eu][1], v_list[ev][2] - v_list[eu][2])
        elen = max(math.sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]), 1e-5)
        edge_pairs.append([eu, ev])
        edge_cond.append(w)
        edge_len.append(elen)
        edge_iso.append(1.0 / max(aspect_stretch, 1.0))
        edge_aniso.append(min(1.0, abs(d0 - d1) / max(d0 + d1, 1e-12)))

    diag_mass = [max(a, 1e-6) for a in area]
    rhs_list = [diag_mass[i] * e_in_list[i] for i in range(N)]
    noise = 0.1 * torch.randn(N, generator=g_rng, dtype=dtype).to(device) * float(sum(diag_mass) / N)

    scalar_nodes = torch.arange(N, dtype=torch.long, device=device)
    x0 = torch.zeros((N, 3), dtype=dtype, device=device)
    R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()
    pos_t = torch.tensor(v_list, dtype=dtype, device=device)

    scene = UnifiedScene(
        num_nodes=N,
        fiber_kind=torch.full((N,), FIBER_SCALAR_FIELD, dtype=torch.long, device=device),
        free_mask=torch.ones(N, dtype=torch.bool, device=device),
        mass=torch.zeros(N, dtype=dtype, device=device),
        inertia_body=torch.zeros((N, 3), dtype=dtype, device=device),
        x_tilde=x0.clone(),
        R_tilde=R.clone(),
        dt=dt,
        gravity=torch.zeros(3, dtype=dtype, device=device),
        scalar_nodes=scalar_nodes,
        scalar_pos=pos_t,
        scalar_edges=torch.tensor(edge_pairs, dtype=torch.long, device=device),
        scalar_edge_cond=torch.tensor(edge_cond, dtype=dtype, device=device),
        scalar_edge_len=torch.tensor(edge_len, dtype=dtype, device=device),
        scalar_diag_mass=torch.tensor(diag_mass, dtype=dtype, device=device),
        scalar_rhs=torch.tensor(rhs_list, dtype=dtype, device=device) + noise.abs(),
        scalar_zero_mean=False,
        scalar_edge_kind=torch.full((len(edge_pairs),), EDGE_RADIATIVE_ANISO, dtype=torch.long, device=device),
        scalar_edge_iso=torch.tensor(edge_iso, dtype=dtype, device=device),
        scalar_edge_aniso=torch.tensor(edge_aniso, dtype=dtype, device=device),
    )
    state = UnifiedState(x=x0, x_prev=x0.clone(), R=R, R_prev=R.clone())
    return scene, state


def make_rhd_p1_vef_saddle_scene(
    nx: int = 4,
    ny: int = 4,
    nz: int = 4,
    optical_contrast: float = 1.0e3,
    albedo: float = 0.99,
    dt: float = 1.0 / 60.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SaddlePointProblem:
    """Track 18 Benchmark: 2-Block P1 / Variable Eddington Factor (F, J) Radiation Saddle-Point System.

    Constructs the exact symmetric indefinite mixed radiative transfer system:
        [ A_F   B^T ] [ F ]   [ 0 ]
        [ B    -C_J ] [ J ] = [ Q ]
    where:
      - Primal `F` (Grade-1 polar R^3, `FIBER_DEFORMABLE`) carries optical resistance `sigma_t^{tr}`
        plus slight H(div)-consistent flux smoothing,
      - Dual `J` (Grade-0 scalar R, `FIBER_SCALAR_FIELD`) carries absorption `sigma_a` + Marshak
        boundary and exact Schur complement `S_hat = C_J + diag(B D_F^{-1} B^T)` with `EDGE_RADIATIVE_ANISO`,
      - Interface `B` couples Grade-1 flux `F` to Grade-0 fluence `J` across cell faces!
    """
    # Dual fluence block (Grade-0)
    dual_scene, dual_state = make_radiative_vef_cloud_scene(
        nx=nx,
        ny=ny,
        nz=nz,
        optical_contrast=optical_contrast,
        albedo=albedo,
        eddington_chi=0.65,
        dt=dt,
        seed=seed,
        device=device,
        dtype=dtype,
    )
    assert dual_scene.scalar_pos is not None
    assert dual_scene.scalar_edges is not None
    assert dual_scene.scalar_edge_cond is not None
    assert dual_scene.scalar_diag_mass is not None
    assert dual_scene.scalar_rhs is not None
    Np = dual_scene.num_nodes

    # Primal radiative flux block (Grade-1 polar vector F in R^3 on a light 3D tet mesh sharing cell centers)
    primal_scene, primal_state = make_tet_softbody_scene(
        nx=max(nx - 1, 2),
        ny=max(ny - 1, 2),
        nz=max(nz - 1, 2),
        mu=12.0,
        lam=24.0,
        stiffness_contrast=min(optical_contrast, 1.0e3),
        dt=dt,
        device=device,
        dtype=dtype,
    )
    # Rescale primal positions to sit inside [-0.45, 0.45]^3 matching dual cloud bounds
    px = primal_state.x.clone()
    px = px - px.mean(dim=0, keepdim=True)
    span = px.abs().max().clamp_min(1e-4)
    px = px * (0.42 / span)
    primal_state.x = px
    primal_state.x_prev = px.clone()
    primal_scene.x_tilde = px.clone()
    primal_graph = primal_scene.build_sheaf_graph(primal_state)
    # Tag primal flux graph edges as EDGE_RADIATIVE_ANISO to exercise Grade-1 polar VEF anisotropy!
    if primal_graph.edges.num_edges > 0:
        primal_graph.edges.edge_kind = torch.full_like(primal_graph.edges.edge_kind, EDGE_RADIATIVE_ANISO)

    # Couple each free flux node to nearest fluence cell along unit radial/axis flux direction
    dists = torch.cdist(px, dual_scene.scalar_pos)
    nearest_j = torch.argmin(dists, dim=-1)
    valid = primal_scene.free_mask & dual_scene.free_mask[nearest_j]
    u_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    d_a_inv = torch.linalg.inv(
        primal_graph.D_phys + 1e-6 * torch.eye(3, dtype=dtype, device=device).unsqueeze(0)
    )
    c_diag_base = dual_scene.scalar_diag_mass.clone()
    c_scale = c_diag_base.mean().clamp_min(1e-3)
    added_mass = torch.zeros(Np, dtype=dtype, device=device)

    if u_idx.numel() > 0:
        j_idx = nearest_j[u_idx]
        n_vec, _ = safe_unit(px[u_idx] + 1e-3, eps=1e-6)
        # Normal compliance n^T D_F^{-1} n
        n_comp = torch.einsum("ni,nij,nj->n", n_vec, d_a_inv[u_idx], n_vec).clamp_min(1e-12)
        b_weights = torch.sqrt((12.0 * c_scale) / n_comp)
        fsi_links = torch.stack([j_idx, u_idx], dim=-1)
        fsi_normals = n_vec
        added_mass.index_add_(0, j_idx, b_weights * b_weights * n_comp)
    else:
        fsi_links = torch.empty((0, 2), dtype=torch.long, device=device)
        fsi_normals = torch.empty((0, 3), dtype=dtype, device=device)
        b_weights = torch.empty(0, dtype=dtype, device=device)

    dual_scene.scalar_diag_mass = c_diag_base + added_mass
    dual_graph = dual_scene.build_sheaf_graph(dual_state)

    lane_u = primal_scene.lane_mask(dtype)
    lane_p = dual_scene.lane_mask(dtype)
    _, g_primal = primal_scene.energy_and_grad(primal_state)
    f_rhs = (-g_primal.detach()) * lane_u
    g_rhs = torch.zeros((Np, 3), dtype=dtype, device=device)
    g_rhs[:, 0] = dual_scene.scalar_rhs
    g_rhs = g_rhs * lane_p

    return SaddlePointProblem(
        primal_scene=primal_scene,
        primal_state=primal_state,
        primal_graph=primal_graph,
        dual_scene=dual_scene,
        dual_state=dual_state,
        dual_graph=dual_graph,
        fsi_links=fsi_links,
        fsi_normals=fsi_normals,
        fsi_weights=b_weights,
        c_edges=dual_scene.scalar_edges,
        c_cond=dual_scene.scalar_edge_cond,
        c_diag_base=c_diag_base,
        added_mass_diag=added_mass,
        f_rhs=f_rhs,
        g_rhs=g_rhs,
        density_ratio=float(optical_contrast),
    )


def make_surface_radiosity_dsa_scene(
    grid_n: int = 5,
    albedo_lit: float = 0.85,
    albedo_dark: float = 0.72,
    dt: float = 1.0 / 60.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """RC-GEODE Duality Benchmark: Sparse Normal-Sided Surface Radiosity Infinite-Bounce DSA Graph.

    Mirrors `industrial-kerf/crates/engine/kerf-world/src/transport/rc_gi.rs::apply_geode_infinite_bounce_dsa`:
    builds two adjacent architectural rooms separated by a zero-thickness thin wall at `x = 0`
    (sunlit room `x < 0` + dark sealed room `x > 0`), allocating normal-sided probes on floor,
    ceiling, and opposite walls with:
      1. Same-side tangent neighbor edges (`base_w = 0.35`, never crossing `x = 0`),
      2. Non-local facing opposite-wall visibility edges (`base_w = min(0.25, 0.25 * cu * cv)`
         strictly restricted to line-of-sight pairs within the same room),
      3. Strictly SPD M-matrix `((1 - r_i) + L_vis) dE = r_i dE_last` (`EDGE_SCALAR_FLUX`).
    """
    g_rng = torch.Generator().manual_seed(seed)
    gn = max(3, int(grid_n))
    h = 2.0 / float(gn)

    # Probe tuple: (pos, normal, room_id, face_id, u_idx, v_idx, r_eff, e_src)
    probes: list[tuple[tuple[float, float, float], tuple[float, float, float], int, int, int, int, float, float]] = []
    grid_lookup: dict[tuple[int, int, int, int], int] = {}

    def _add_face(room_id: int, face_id: int, x_off: float, nrm: tuple[float, float, float], r_base: float, e_base: float):
        jitters = torch.rand(gn * gn, generator=g_rng).tolist()
        j_idx = 0
        for iu in range(gn):
            for iv in range(gn):
                u_c = (iu + 0.5) * h
                v_c = (iv + 0.5) * h
                if face_id == 0:  # floor (y = 0.1, n = +Y)
                    pos = (x_off + u_c, 0.1, v_c - 1.0)
                elif face_id == 1:  # ceiling (y = 1.9, n = -Y)
                    pos = (x_off + u_c, 1.9, v_c - 1.0)
                elif face_id == 2:  # partition side face (x = x_off + 1.9 or +0.1)
                    px = -0.1 if room_id == 0 else 0.1
                    pos = (px, u_c, v_c - 1.0)
                else:  # outer side wall
                    px = -1.9 if room_id == 0 else 1.9
                    pos = (px, u_c, v_c - 1.0)
                jitter = jitters[j_idx]
                j_idx += 1
                r_loc = max(0.15, min(0.92, r_base * (0.88 + 0.18 * jitter)))
                e_loc = e_base * (0.4 + 0.6 * (iu / max(gn - 1, 1))) if e_base > 0.0 else 0.0
                idx = len(probes)
                probes.append((pos, nrm, room_id, face_id, iu, iv, r_loc, e_loc))
                grid_lookup[(room_id, face_id, iu, iv)] = idx

    # Room 0 (sunlit, x in [-2, 0]): floor, ceiling, partition(-X), outer(+X)
    _add_face(0, 0, -2.0, (0.0, 1.0, 0.0), albedo_lit, 3.0)
    _add_face(0, 1, -2.0, (0.0, -1.0, 0.0), albedo_lit * 0.92, 0.6)
    _add_face(0, 2, -2.0, (-1.0, 0.0, 0.0), albedo_lit, 2.2)
    _add_face(0, 3, -2.0, (1.0, 0.0, 0.0), albedo_lit * 0.95, 0.9)
    # Room 1 (dark sealed, x in [0, 2]): zero direct energy (zero thin-wall crossing edges!)
    _add_face(1, 0, 0.0, (0.0, 1.0, 0.0), albedo_dark, 0.0)
    _add_face(1, 2, 0.0, (1.0, 0.0, 0.0), albedo_dark, 0.0)

    N = len(probes)
    coords = [list(p[0]) for p in probes]
    diag_mass = [max(1.0 - p[6], 0.08) for p in probes]
    rhs_list = [p[6] * p[7] for p in probes]

    edge_set: set[tuple[int, int]] = set()
    edge_pairs: list[list[int]] = []
    edge_cond: list[float] = []
    edge_len: list[float] = []
    edge_iso: list[float] = []
    edge_aniso: list[float] = []

    def _push_edge(u: int, v: int, base_w: float, is_nonlocal: bool) -> None:
        a, b = (u, v) if u < v else (v, u)
        if a == b or (a, b) in edge_set:
            return
        w = base_w * min(probes[a][6], probes[b][6])
        if w <= 1e-6:
            return
        edge_set.add((a, b))
        pa, pb = probes[a][0], probes[b][0]
        dist = max(math.sqrt((pb[0] - pa[0]) ** 2 + (pb[1] - pa[1]) ** 2 + (pb[2] - pa[2]) ** 2), 1e-4)
        edge_pairs.append([a, b])
        edge_cond.append(w)
        edge_len.append(dist)
        edge_iso.append(1.0)
        edge_aniso.append(0.8 if is_nonlocal else 0.1)

    # 1. Same-side tangent neighbor edges (strictly within the same room and face)
    for u, (_, _, rid, fid, iu, iv, _, _) in enumerate(probes):
        for du, dv in ((1, 0), (0, 1)):
            v = grid_lookup.get((rid, fid, iu + du, iv + dv))
            if v is not None:
                _push_edge(u, v, 0.35, False)

    # 2. Non-local facing opposite-wall visibility edges (strictly same room -> zero thin-wall leak)
    for rid in (0, 1):
        room_nodes = [i for i, p in enumerate(probes) if p[2] == rid]
        stride = max(1, len(room_nodes) // 24)
        sampled = room_nodes[::stride]
        for ia, u in enumerate(sampled):
            pu, nu, _, fu = probes[u][0], probes[u][1], probes[u][2], probes[u][3]
            for v in sampled[ia + 1 :]:
                if probes[v][3] == fu:
                    continue
                pv, nv = probes[v][0], probes[v][1]
                dx_v, dy_v, dz_v = pv[0] - pu[0], pv[1] - pu[1], pv[2] - pu[2]
                dist = math.sqrt(dx_v * dx_v + dy_v * dy_v + dz_v * dz_v)
                if dist <= 1e-5:
                    continue
                duv = (dx_v / dist, dy_v / dist, dz_v / dist)
                cu = nu[0] * duv[0] + nu[1] * duv[1] + nu[2] * duv[2]
                cv = -(nv[0] * duv[0] + nv[1] * duv[1] + nv[2] * duv[2])
                if cu > 0.1 and cv > 0.1:
                    _push_edge(u, v, min(0.25, 0.25 * cu * cv), True)

    scalar_nodes = torch.arange(N, dtype=torch.long, device=device)
    x0 = torch.zeros((N, 3), dtype=dtype, device=device)
    R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()
    pos_t = torch.tensor(coords, dtype=dtype, device=device)

    scene = UnifiedScene(
        num_nodes=N,
        fiber_kind=torch.full((N,), FIBER_SCALAR_FIELD, dtype=torch.long, device=device),
        free_mask=torch.ones(N, dtype=torch.bool, device=device),
        mass=torch.zeros(N, dtype=dtype, device=device),
        inertia_body=torch.zeros((N, 3), dtype=dtype, device=device),
        x_tilde=x0.clone(),
        R_tilde=R.clone(),
        dt=dt,
        gravity=torch.zeros(3, dtype=dtype, device=device),
        scalar_nodes=scalar_nodes,
        scalar_pos=pos_t,
        scalar_edges=torch.tensor(edge_pairs, dtype=torch.long, device=device),
        scalar_edge_cond=torch.tensor(edge_cond, dtype=dtype, device=device),
        scalar_edge_len=torch.tensor(edge_len, dtype=dtype, device=device),
        scalar_diag_mass=torch.tensor(diag_mass, dtype=dtype, device=device),
        scalar_rhs=torch.tensor(rhs_list, dtype=dtype, device=device),
        scalar_zero_mean=False,
        scalar_edge_kind=torch.full((len(edge_pairs),), EDGE_SCALAR_FLUX, dtype=torch.long, device=device),
        scalar_edge_iso=torch.tensor(edge_iso, dtype=dtype, device=device),
        scalar_edge_aniso=torch.tensor(edge_aniso, dtype=dtype, device=device),
    )
    state = UnifiedState(x=x0, x_prev=x0.clone(), R=R, R_prev=R.clone())
    return scene, state


def make_multiroom_acoustic_diffusion_scene(
    nx: int = 8,
    ny: int = 5,
    nz: int = 5,
    wall_transmission: float = 1.0e-3,
    air_absorption: float = 0.015,
    wall_absorption: float = 0.12,
    room_b_wall_absorption: Optional[float] = None,
    laplace_pole_s: float = 0.0,
    dt: float = 1.0 / 60.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """Track 23 Benchmark: 3D Coupled Multi-Room Acoustic Diffusion & Real-Laplace Decay PDE (`EDGE_ACOUSTIC_FLUX`).

    Solves stationary (`laplace_pole_s == 0`) or real-axis Laplace-shifted (`laplace_pole_s > 0`)
    coupled-room acoustic energy density diffusion:
        `(-div(D_ac grad) + m_air * c + s) w_hat(x; s) = Q_ac(x)`
    with acoustic diffusivity `D_ac = (1/3) c * ell_mfp` (c = 343 m/s), narrow doorway aperture
    connecting two rooms with independent Eyring/Sabine wall absorptions (`wall_absorption` in
    Room A vs `room_b_wall_absorption` in Room B for double-slope reverberant hall decay).
    """
    g_rng = torch.Generator().manual_seed(seed)
    c_sound = 343.0
    h = 0.8  # 0.8 m room-acoustic grid spacing
    cell_vol = h * h * h
    N = nx * ny * nz
    wall_x = nx // 2
    door_y = range(0, max(2, ny // 2))
    door_z = nz // 2

    def cid(ix: int, iy: int, iz: int) -> int:
        return ix + nx * (iy + ny * iz)

    # Mean free path in each room (smaller in room B for multi-scale contrast)
    d_room_a = (c_sound * 2.4) / 3.0
    d_room_b = (c_sound * 1.1) / 3.0
    alpha_a = max(0.01, min(0.95, float(wall_absorption)))
    alpha_b = max(0.01, min(0.95, float(wall_absorption if room_b_wall_absorption is None else room_b_wall_absorption)))
    h_imp_a = c_sound * alpha_a / max(4.0 - 2.0 * alpha_a, 0.5)
    h_imp_b = c_sound * alpha_b / max(4.0 - 2.0 * alpha_b, 0.5)
    s_pole = max(0.0, float(laplace_pole_s))

    coords: list[list[float]] = []
    diag_mass = [0.0] * N
    rhs_list = [0.0] * N
    edge_pairs: list[list[int]] = []
    edge_cond: list[float] = []
    edge_len: list[float] = []
    edge_iso: list[float] = []
    edge_aniso: list[float] = []

    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                u = cid(ix, iy, iz)
                coords.append([(ix + 0.5) * h, (iy + 0.5) * h, (iz + 0.5) * h])
                # Volumetric air absorption + real-axis Laplace pole shift s (1/s)
                diag_mass[u] = (c_sound * max(air_absorption, 1e-5) + s_pole) * cell_vol
                # Sound source localized in room A
                if ix == 1 and iy == ny // 2 and iz == nz // 2:
                    rhs_list[u] = 250.0 * cell_vol
                else:
                    rhs_list[u] = 0.05 * cell_vol

    axes = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    dims = (nx, ny, nz)
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                u = cid(ix, iy, iz)
                d0 = d_room_a if ix < wall_x else d_room_b
                h_imp = h_imp_a if ix < wall_x else h_imp_b
                c_xyz = (ix, iy, iz)
                for a, (dx_s, dy_s, dz_s) in enumerate(axes):
                    if c_xyz[a] == 0:
                        diag_mass[u] += h_imp * h * h
                    if c_xyz[a] + 1 < dims[a]:
                        jx, jy, jz = ix + dx_s, iy + dy_s, iz + dz_s
                        v = cid(jx, jy, jz)
                        d1 = d_room_a if jx < wall_x else d_room_b
                        is_partition = (a == 0) and (ix + 1 == wall_x)
                        is_door = is_partition and (iy in door_y) and (abs(iz - door_z) <= 0)
                        if is_partition and not is_door:
                            trans = max(wall_transmission, 1e-6)
                            aniso_tag = 1.0
                        else:
                            trans = 1.0
                            aniso_tag = 0.5 if is_door else 0.0
                        w = (2.0 * d0 * d1 / max(d0 + d1, 1e-12)) * trans * h
                        edge_pairs.append([u, v])
                        edge_cond.append(w)
                        edge_len.append(h)
                        edge_iso.append(trans)
                        edge_aniso.append(aniso_tag)
                    else:
                        diag_mass[u] += h_imp * h * h

    scalar_nodes = torch.arange(N, dtype=torch.long, device=device)
    x0 = torch.zeros((N, 3), dtype=dtype, device=device)
    R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()
    pos_t = torch.tensor(coords, dtype=dtype, device=device)
    noise = 0.5 * torch.randn(N, generator=g_rng, dtype=dtype).to(device).abs() * cell_vol

    scene = UnifiedScene(
        num_nodes=N,
        fiber_kind=torch.full((N,), FIBER_SCALAR_FIELD, dtype=torch.long, device=device),
        free_mask=torch.ones(N, dtype=torch.bool, device=device),
        mass=torch.zeros(N, dtype=dtype, device=device),
        inertia_body=torch.zeros((N, 3), dtype=dtype, device=device),
        x_tilde=x0.clone(),
        R_tilde=R.clone(),
        dt=dt,
        gravity=torch.zeros(3, dtype=dtype, device=device),
        scalar_nodes=scalar_nodes,
        scalar_pos=pos_t,
        scalar_edges=torch.tensor(edge_pairs, dtype=torch.long, device=device),
        scalar_edge_cond=torch.tensor(edge_cond, dtype=dtype, device=device),
        scalar_edge_len=torch.tensor(edge_len, dtype=dtype, device=device),
        scalar_diag_mass=torch.tensor(diag_mass, dtype=dtype, device=device),
        scalar_rhs=torch.tensor(rhs_list, dtype=dtype, device=device) + noise,
        scalar_zero_mean=False,
        scalar_edge_kind=torch.full((len(edge_pairs),), EDGE_ACOUSTIC_FLUX, dtype=torch.long, device=device),
        scalar_edge_iso=torch.tensor(edge_iso, dtype=dtype, device=device),
        scalar_edge_aniso=torch.tensor(edge_aniso, dtype=dtype, device=device),
    )
    state = UnifiedState(x=x0, x_prev=x0.clone(), R=R, R_prev=R.clone())
    return scene, state


def make_cayley_dirac_hybrid_port_scene(
    nx: int = 8,
    ny: int = 5,
    nz: int = 5,
    void_sigma_t: float = 0.005,
    cloud_sigma_t: float = 45.0,
    cloud_albedo: float = 0.96,
    clumping_beta: float = 1.0,
    portal_trans: float = 0.88,
    portal_refl: float = 0.06,
    wall_refl: float = 0.25,
    dt: float = 1.0 / 60.0,
    seed: int = 0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[UnifiedScene, UnifiedState]:
    """B20 Benchmark: 3D Cayley-Dirac Hybrid Knudsen-Regime Port Transport (`EDGE_RADIATIVE_ANISO`).

    Constructs a heterogeneous 3D radiative transport domain directly via the exact algebraic
    isomorphism `Redheffer Star-Product S_A ★ S_B -> Cayley-Dirac Admittance Y = (I - S)(I + S)^{-1}`:
      - Left chamber (`ix < nx // 2`): High-Knudsen free-streaming void (`void_sigma_t`, zero spurious absorption)
      - Right chamber (`ix >= nx // 2`): Low-Knudsen optically thick clumped cloud (`cloud_sigma_t`, `clumping_beta`)
      - Interface (`ix = nx // 2 - 1 <-> nx // 2`): Thin opaque partition wall (`t_b = 0` -> exact zero light leak!)
        with an optional semi-transparent portal aperture (`portal_trans > 0`).
    Matches `industrial-kerf/crates/compute/kerf-sim/src/accel/transport.rs::build_grid_cayley_dirac_3d`.
    """
    from geode.model import GeodeSolver

    g_rng = torch.Generator().manual_seed(seed)
    h = 0.25
    tau_floor = 1e-2
    y_vac = 1.5
    port_area = (h * h) / 3.0
    N = nx * ny * nz
    wall_x = max(1, nx // 2)
    portal_y = range(max(0, ny // 2 - 1), min(ny, ny // 2 + 1))
    portal_z = range(max(0, nz // 2 - 1), min(nz, nz // 2 + 1))

    def cid(ix: int, iy: int, iz: int) -> int:
        return ix + nx * (iy + ny * iz)

    sigma_t = [0.0] * N
    albedo = [0.995] * N
    beta_v = [0.0] * N
    coords: list[list[float]] = []
    rhs_list = [0.0] * N
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                u = cid(ix, iy, iz)
                coords.append([(ix + 0.5) * h, (iy + 0.5) * h, (iz + 0.5) * h])
                if ix < wall_x:
                    sigma_t[u] = max(0.0, float(void_sigma_t))
                    albedo[u] = 0.995
                    beta_v[u] = 0.0
                else:
                    sigma_t[u] = max(1e-4, float(cloud_sigma_t))
                    albedo[u] = max(0.0, min(1.0, float(cloud_albedo)))
                    beta_v[u] = max(0.0, min(2.0, float(clumping_beta)))
                if ix == max(0, wall_x - 2) and iy == ny // 2 and iz == nz // 2:
                    rhs_list[u] = 15.0 * (h**3)
                else:
                    rhs_list[u] = 0.05 * (h**3)

    st_t = torch.tensor(sigma_t, dtype=torch.float64)
    al_t = torch.tensor(albedo, dtype=torch.float64)
    be_t = torch.tensor(beta_v, dtype=torch.float64)
    tau_raw = st_t * h
    tau_eff = tau_raw.clamp_min(tau_floor)
    w_eff = (1.0 - tau_raw * (1.0 - al_t) / tau_eff).clamp(0.0, 1.0)
    disc = torch.sqrt(be_t * (1.0 + be_t))
    lam_p = 1.0 + be_t + disc
    lam_m = (1.0 + be_t) / lam_p.clamp_min(1e-12)
    r_w = torch.sqrt(be_t / (1.0 + be_t).clamp_min(1e-12))
    wm, wp = 0.5 + 0.5 * r_w, 0.5 - 0.5 * r_w
    rm, tm = GeodeSolver.redheffer_slab_2port(0.5 * lam_m * tau_eff, w_eff)
    rp, tp = GeodeSolver.redheffer_slab_2port(0.5 * lam_p * tau_eff, w_eff)
    r0, t0 = GeodeSolver.redheffer_slab_2port(0.5 * tau_eff, w_eff)
    is_clump = be_t > 1e-6
    half_r = torch.where(is_clump, wm * rm + wp * rp, r0).tolist()
    half_t = torch.where(is_clump, wm * tm + wp * tp, t0).tolist()

    def _star(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
        inv = 1.0 / max(1.0 - a[1] * b[0], 1e-15)
        return (
            max(0.0, min(1.0, a[0] + a[2] * a[2] * b[0] * inv)),
            max(0.0, min(1.0, b[1] + b[2] * b[2] * a[1] * inv)),
            max(0.0, min(1.0, a[2] * b[2] * inv)),
        )

    def _s_to_y(rl: float, rr: float, tr: float) -> tuple[float, float, float]:
        delta = max((1.0 + rl) * (1.0 + rr) - tr * tr, 1e-15)
        ge = (2.0 * tr) / delta
        y11 = ((1.0 - rl) * (1.0 + rr) + tr * tr) / delta
        y22 = ((1.0 - rr) * (1.0 + rl) + tr * tr) / delta
        return max(0.0, y11 - ge), max(0.0, y22 - ge), max(0.0, ge)

    diag_mass = [0.0] * N
    edge_pairs: list[list[int]] = []
    edge_cond: list[float] = []
    edge_len: list[float] = []
    edge_iso: list[float] = []
    edge_aniso: list[float] = []

    def _add_bnd(u: int) -> None:
        yl, yr, ge = _s_to_y(half_r[u], half_r[u], half_t[u])
        inv = 1.0 / max(ge + yr + y_vac, 1e-18)
        diag_mass[u] += port_area * (yl + ge * (yr + y_vac) * inv)

    axes = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    dims = (nx, ny, nz)
    p_r = max(0.0, min(1.0, float(portal_refl)))
    p_t = max(0.0, min(1.0 - p_r, float(portal_trans)))
    w_r = max(0.0, min(1.0, float(wall_refl)))
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                u = cid(ix, iy, iz)
                su = (half_r[u], half_r[u], half_t[u])
                c_xyz = (ix, iy, iz)
                for a, (dx_s, dy_s, dz_s) in enumerate(axes):
                    if c_xyz[a] == 0:
                        _add_bnd(u)
                    if c_xyz[a] + 1 < dims[a]:
                        v = cid(ix + dx_s, iy + dy_s, iz + dz_s)
                        sv = (half_r[v], half_r[v], half_t[v])
                        is_wall = (a == 0) and (ix + 1 == wall_x)
                        is_portal = is_wall and (iy in portal_y) and (iz in portal_z)
                        if is_wall:
                            sb = (p_r, p_r, p_t) if is_portal else (w_r, w_r, 0.0)
                            suv = _star(_star(su, sb), sv)
                        else:
                            suv = _star(su, sv)
                        yl, yr, ge = _s_to_y(*suv)
                        diag_mass[u] += port_area * yl
                        diag_mass[v] += port_area * yr
                        w = port_area * ge
                        if w > 1e-18:
                            edge_pairs.append([u, v])
                            edge_cond.append(w)
                            edge_len.append(h)
                            edge_iso.append(max(0.05, min(1.0, suv[2] if is_portal else 1.0)))
                            edge_aniso.append(0.85 if is_portal else (0.35 if (ix < wall_x) else 0.05))
                    else:
                        _add_bnd(u)

    scalar_nodes = torch.arange(N, dtype=torch.long, device=device)
    x0 = torch.zeros((N, 3), dtype=dtype, device=device)
    R = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(N, 3, 3).clone()
    pos_t = torch.tensor(coords, dtype=dtype, device=device)
    noise = 0.05 * torch.randn(N, generator=g_rng, dtype=dtype).to(device).abs() * (h**3)

    scene = UnifiedScene(
        num_nodes=N,
        fiber_kind=torch.full((N,), FIBER_SCALAR_FIELD, dtype=torch.long, device=device),
        free_mask=torch.ones(N, dtype=torch.bool, device=device),
        mass=torch.zeros(N, dtype=dtype, device=device),
        inertia_body=torch.zeros((N, 3), dtype=dtype, device=device),
        x_tilde=x0.clone(),
        R_tilde=R.clone(),
        dt=dt,
        gravity=torch.zeros(3, dtype=dtype, device=device),
        scalar_nodes=scalar_nodes,
        scalar_pos=pos_t,
        scalar_edges=torch.tensor(edge_pairs, dtype=torch.long, device=device),
        scalar_edge_cond=torch.tensor(edge_cond, dtype=dtype, device=device),
        scalar_edge_len=torch.tensor(edge_len, dtype=dtype, device=device),
        scalar_diag_mass=torch.tensor(diag_mass, dtype=dtype, device=device),
        scalar_rhs=torch.tensor(rhs_list, dtype=dtype, device=device) + noise,
        scalar_zero_mean=False,
        scalar_edge_kind=torch.full((len(edge_pairs),), EDGE_RADIATIVE_ANISO, dtype=torch.long, device=device),
        scalar_edge_iso=torch.tensor(edge_iso, dtype=dtype, device=device),
        scalar_edge_aniso=torch.tensor(edge_aniso, dtype=dtype, device=device),
    )
    state = UnifiedState(x=x0, x_prev=x0.clone(), R=R, R_prev=R.clone())
    return scene, state


def _cross3(a: Tensor, b: Tensor) -> Tensor:
    """Explicit 3D cross product (avoids PyTorch vmap fallback on aten::linalg_cross)."""
    return torch.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        dim=-1,
    )


def _det3(F3: Tensor) -> Tensor:
    """Explicit 3x3 determinant (avoids PyTorch vmap fallback on aten::linalg_det)."""
    return (
        F3[..., 0, 0] * (F3[..., 1, 1] * F3[..., 2, 2] - F3[..., 1, 2] * F3[..., 2, 1])
        - F3[..., 0, 1] * (F3[..., 1, 0] * F3[..., 2, 2] - F3[..., 1, 2] * F3[..., 2, 0])
        + F3[..., 0, 2] * (F3[..., 1, 0] * F3[..., 2, 1] - F3[..., 1, 1] * F3[..., 2, 0])
    )


def _mollified_friction_elem(dp_tan: Tensor, fn_det: Tensor, mu: Tensor, eps_u: Tensor) -> Tensor:
    """Vectorized C^1 mollified Coulomb friction energy per contact row (Li et al. 2020)."""
    eps_safe = eps_u.clamp_min(1e-12)
    u_norm = torch.sqrt((dp_tan * dp_tan).sum(dim=-1) + 1e-24)
    f0 = torch.where(
        u_norm < eps_safe,
        -(u_norm * u_norm * u_norm) / (3.0 * eps_safe * eps_safe) + (u_norm * u_norm) / eps_safe,
        u_norm - eps_safe / 3.0,
    )
    return mu * fn_det * f0


@dataclass
class MergedSceneBatch:
    """Disjoint-union physics batch packing B UnifiedScenes into ONE vectorized GPU evaluation.

    Concatenates all bulk tensor elements (inertia rescaled by 1/dt^2, 2D triangles, bending quads,
    3D tets, Cosserat rods, 6-DOF glue bonds, Dirac ports, soft pins, Grade-0 scalar fields,
    cross-grade FSI links, and cubic plane/sphere/rigid-rigid/VT contacts) into one fused batch.
    Enables:
      1. ONE-SHOT Element-by-Element (EBE) exact block-diagonal Hessian assembly + cuBLAS `bmm`
         HVP (or 5-op analytical sparse HVP when all scalar), replacing 13-25 reverse-over-reverse
         AD passes with ~15-op `bmm` matvecs.
      2. ONE fused batched GPU energy + gradient + Planar-DAT step for batched Stage-1 rollouts.
    """

    merged_scene: UnifiedScene
    merged_state: UnifiedState
    scenes: list[UnifiedScene]
    ext_offsets: list[int]
    node_gid: Tensor  # (N_tot,) int64 graph ID in 0..B-1
    node_local_idx: Tensor  # (N_tot,) int64 local node index in 0..N_b-1
    max_nodes: int
    num_graphs: int
    all_pure_scalar: bool
    contact_slices: list[tuple[int, int, int, UnifiedScene]]  # all contact scenes (for Planar-DAT)
    extra_contact_slices: list[tuple[int, int, int, UnifiedScene]]  # IPC-barrier scenes only
    fluid_slices: list[tuple[int, int, int, UnifiedScene]]  # (b, s, e, scene)
    # Vectorized C^2 cubic contact tables (zero per-scene Python loops!)
    plane_node_idx: Optional[Tensor] = None
    plane_point: Optional[Tensor] = None
    plane_normal: Optional[Tensor] = None
    plane_radius: Optional[Tensor] = None
    plane_d_hat: Optional[Tensor] = None
    plane_kappa: Optional[Tensor] = None
    plane_mu: Optional[Tensor] = None
    plane_eps_u: Optional[Tensor] = None
    plane_has_fric: bool = False
    sphere_node_idx: Optional[Tensor] = None
    sphere_center: Optional[Tensor] = None
    sphere_radius: Optional[Tensor] = None
    sphere_d_hat: Optional[Tensor] = None
    sphere_kappa: Optional[Tensor] = None
    sphere_mu: Optional[Tensor] = None
    sphere_eps_u: Optional[Tensor] = None
    sphere_has_fric: bool = False
    rr_idx: Optional[Tensor] = None
    rr_rsum: Optional[Tensor] = None
    rr_d_hat: Optional[Tensor] = None
    rr_kappa: Optional[Tensor] = None
    vt_idx: Optional[Tensor] = None
    vt_d_hat: Optional[Tensor] = None
    vt_kappa: Optional[Tensor] = None

    def retract(self, state: UnifiedState, dq: Tensor) -> UnifiedState:
        return self.merged_scene.retract(state, dq)

    def energy_per_graph(
        self, state: UnifiedState, dq_tangent: Optional[Tensor] = None
    ) -> Tensor:
        """Evaluate exact per-scene energies `(B,)` in ONE batched forward pass (fully differentiable)."""
        st = self.merged_scene.retract(state, dq_tangent) if dq_tangent is not None else state
        sc = self.merged_scene
        dtype = st.x.dtype
        device = st.x.device
        B = self.num_graphs
        gid = self.node_gid
        E_b = torch.zeros(B, dtype=dtype, device=device)

        cache = sc._get_node_index_cache()
        free_lin_idx = cache[5]
        free_ang_idx = cache[6]

        # 0a. Linear inertia (dt_merged = 1.0, mass already scaled by 1/dt_b^2)
        if free_lin_idx.numel() > 0:
            diff = st.x[free_lin_idx] - sc.x_tilde[free_lin_idx]
            e_n = 0.5 * sc.mass[free_lin_idx] * (diff * diff).sum(dim=-1)
            E_b = E_b.index_add(0, gid[free_lin_idx], e_n)

        # 0b. Rotational inertia on SO(3)
        if free_ang_idx.numel() > 0:
            R_rel = torch.bmm(sc.R_tilde[free_ang_idx].transpose(-1, -2), st.R[free_ang_idx])
            theta_body = so3_log(R_rel)
            e_a = 0.5 * (sc.inertia_body[free_ang_idx] * theta_body * theta_body).sum(dim=-1)
            E_b = E_b.index_add(0, gid[free_ang_idx], e_a)

        # 1a. 2D Stable Neo-Hookean triangles
        if sc.triangles is not None and sc.triangles.numel() > 0:
            assert sc.tri_Dm_inv is not None and sc.tri_area is not None
            assert sc.tri_mu is not None and sc.tri_lam is not None
            x0 = st.x[sc.triangles[:, 0]]
            x1 = st.x[sc.triangles[:, 1]]
            x2 = st.x[sc.triangles[:, 2]]
            Ds = torch.stack([x1 - x0, x2 - x0], dim=-1)
            F_mat = torch.bmm(Ds, sc.tri_Dm_inv)
            I2 = (F_mat * F_mat).sum(dim=(-1, -2))
            cross_f = _cross3(F_mat[:, :, 0], F_mat[:, :, 1])
            J = torch.sqrt((cross_f * cross_f).sum(dim=-1) + 1e-12)
            psi = 0.5 * sc.tri_mu * (I2 - 2.0 * J) + 0.5 * sc.tri_lam * (J - 1.0) ** 2
            E_b = E_b.index_add(0, gid[sc.triangles[:, 0]], sc.tri_area * psi)

        # 1b. Discrete hinge bending
        if sc.bend_quads is not None and sc.bend_quads.numel() > 0:
            assert sc.bend_rest_angle is not None and sc.bend_stiffness is not None
            p0 = st.x[sc.bend_quads[:, 0]]
            p1 = st.x[sc.bend_quads[:, 1]]
            p2 = st.x[sc.bend_quads[:, 2]]
            p3 = st.x[sc.bend_quads[:, 3]]
            e = p1 - p0
            e_hat, e_len = safe_unit(e, eps=1e-8)
            n1, _ = safe_unit(_cross3(p2 - p0, e), eps=1e-8)
            n2, _ = safe_unit(_cross3(e, p3 - p0), eps=1e-8)
            cos_th = (n1 * n2).sum(dim=-1)
            sin_th = (_cross3(n1, n2) * e_hat).sum(dim=-1)
            cos_diff = cos_th * torch.cos(sc.bend_rest_angle) + sin_th * torch.sin(sc.bend_rest_angle)
            psi_b = (1.0 - cos_diff) * e_len.squeeze(-1)
            E_b = E_b.index_add(0, gid[sc.bend_quads[:, 0]], sc.bend_stiffness * psi_b)

        # 2. 3D Tetrahedral FEM
        if sc.tets is not None and sc.tets.numel() > 0:
            assert sc.tet_Dm_inv is not None and sc.tet_vol is not None
            assert sc.tet_mu is not None and sc.tet_lam is not None
            x0 = st.x[sc.tets[:, 0]]
            x1 = st.x[sc.tets[:, 1]]
            x2 = st.x[sc.tets[:, 2]]
            x3 = st.x[sc.tets[:, 3]]
            Ds = torch.stack([x1 - x0, x2 - x0, x3 - x0], dim=-1)
            F3 = torch.bmm(Ds, sc.tet_Dm_inv)
            I2 = (F3 * F3).sum(dim=(-1, -2))
            J = _det3(F3)
            psi = 0.5 * sc.tet_mu * (I2 - 2.0 * J - 1.0) + 0.5 * sc.tet_lam * (J - 1.0) ** 2
            E_b = E_b.index_add(0, gid[sc.tets[:, 0]], sc.tet_vol * psi)

        # 3. 1D Cosserat rods
        if sc.rod_segs is not None and sc.rod_segs.numel() > 0:
            assert sc.rod_rest_len is not None and sc.rod_k_stretch is not None
            p0 = st.x[sc.rod_segs[:, 0]]
            p1 = st.x[sc.rod_segs[:, 1]]
            d3 = st.R[sc.rod_segs[:, 2], :, 2]
            c_ss = (p1 - p0) / sc.rod_rest_len.unsqueeze(-1) - d3
            e_r = 0.5 * sc.rod_k_stretch * sc.rod_rest_len * (c_ss * c_ss).sum(dim=-1)
            E_b = E_b.index_add(0, gid[sc.rod_segs[:, 0]], e_r)

        if sc.rod_darboux_pairs is not None and sc.rod_darboux_pairs.numel() > 0:
            assert sc.rod_darboux_rest is not None and sc.rod_k_bend_twist is not None
            Ra = st.R[sc.rod_darboux_pairs[:, 0]]
            Rb = st.R[sc.rod_darboux_pairs[:, 1]]
            omega = so3_log(torch.bmm(Ra.transpose(-1, -2), Rb)) - sc.rod_darboux_rest
            e_d = 0.5 * (sc.rod_k_bend_twist * omega * omega).sum(dim=-1)
            E_b = E_b.index_add(0, gid[sc.rod_darboux_pairs[:, 0]], e_d)

        # 4. 6-DOF Rigid Glue Bonds
        if sc.glue_bonds is not None and sc.glue_bonds.numel() > 0:
            assert (
                sc.glue_r_local_a is not None
                and sc.glue_r_local_b is not None
                and sc.glue_R_rel0 is not None
                and sc.glue_k_pos is not None
                and sc.glue_k_rot is not None
            )
            pa = st.x[sc.glue_bonds[:, 0]]
            Ra = st.R[sc.glue_bonds[:, 1]]
            pb = st.x[sc.glue_bonds[:, 2]]
            Rb = st.R[sc.glue_bonds[:, 3]]
            dp = (pa + torch.bmm(Ra, sc.glue_r_local_a.unsqueeze(-1)).squeeze(-1)) - (
                pb + torch.bmm(Rb, sc.glue_r_local_b.unsqueeze(-1)).squeeze(-1)
            )
            R_err = torch.bmm(
                sc.glue_R_rel0.transpose(-1, -2),
                torch.bmm(Ra.transpose(-1, -2), Rb),
            )
            w_err = so3_log(R_err)
            e_g = 0.5 * sc.glue_k_pos * (dp * dp).sum(dim=-1) + 0.5 * sc.glue_k_rot * (w_err * w_err).sum(dim=-1)
            E_b = E_b.index_add(0, gid[sc.glue_bonds[:, 0]], e_g)

        # 5. Dirac Coupling Ports
        if sc.dirac_ports is not None and sc.dirac_ports.numel() > 0:
            assert sc.dirac_r_local_a is not None and sc.dirac_k is not None
            pa = st.x[sc.dirac_ports[:, 0]]
            Ra = st.R[sc.dirac_ports[:, 1]]
            pb = st.x[sc.dirac_ports[:, 2]]
            dp = pa + torch.bmm(Ra, sc.dirac_r_local_a.unsqueeze(-1)).squeeze(-1) - pb
            e_p = 0.5 * sc.dirac_k * (dp * dp).sum(dim=-1)
            E_b = E_b.index_add(0, gid[sc.dirac_ports[:, 0]], e_p)

        # 6. Soft Pins
        if sc.pin_idx is not None and sc.pin_idx.numel() > 0:
            assert sc.pin_target is not None and sc.pin_k is not None
            dp = st.x[sc.pin_idx] - sc.pin_target
            E_b = E_b.index_add(0, gid[sc.pin_idx], 0.5 * sc.pin_k * (dp * dp).sum(dim=-1))

        # 7a. Vectorized Static Plane Contacts + Friction (ONE batched pass across all B scenes!)
        if self.plane_node_idx is not None and self.plane_node_idx.numel() > 0:
            assert (
                self.plane_point is not None
                and self.plane_normal is not None
                and self.plane_radius is not None
                and self.plane_d_hat is not None
                and self.plane_kappa is not None
            )
            xp = st.x[self.plane_node_idx]
            d = ((xp - self.plane_point) * self.plane_normal).sum(dim=-1) - self.plane_radius
            pen = F.relu(self.plane_d_hat - d)
            k_dh = self.plane_kappa / self.plane_d_hat.clamp_min(1e-6)
            e_pl = k_dh * (pen * pen * pen)
            if self.plane_has_fric:
                assert self.plane_mu is not None and self.plane_eps_u is not None
                fn = 3.0 * k_dh * (pen * pen)
                dx = xp - st.x_prev[self.plane_node_idx]
                dx_n = (dx * self.plane_normal).sum(dim=-1, keepdim=True) * self.plane_normal
                e_pl = e_pl + _mollified_friction_elem(dx - dx_n, fn.detach(), self.plane_mu, self.plane_eps_u)
            E_b = E_b.index_add(0, gid[self.plane_node_idx], e_pl)

        # 7b. Vectorized Static Sphere Contacts + Friction
        if self.sphere_node_idx is not None and self.sphere_node_idx.numel() > 0:
            assert (
                self.sphere_center is not None
                and self.sphere_radius is not None
                and self.sphere_d_hat is not None
                and self.sphere_kappa is not None
            )
            xs = st.x[self.sphere_node_idx]
            n_hat, dist_c = safe_unit(xs - self.sphere_center, eps=1e-8)
            d = dist_c.squeeze(-1) - self.sphere_radius
            pen = F.relu(self.sphere_d_hat - d)
            k_dh = self.sphere_kappa / self.sphere_d_hat.clamp_min(1e-6)
            e_sp = k_dh * (pen * pen * pen)
            if self.sphere_has_fric:
                assert self.sphere_mu is not None and self.sphere_eps_u is not None
                fn = 3.0 * k_dh * (pen * pen)
                dx = xs - st.x_prev[self.sphere_node_idx]
                dx_n = (dx * n_hat).sum(dim=-1, keepdim=True) * n_hat
                e_sp = e_sp + _mollified_friction_elem(dx - dx_n, fn.detach(), self.sphere_mu, self.sphere_eps_u)
            E_b = E_b.index_add(0, gid[self.sphere_node_idx], e_sp)

        # 7c. Vectorized Rigid-Rigid Sphere Contact Pairs
        if self.rr_idx is not None and self.rr_idx.numel() > 0:
            assert self.rr_rsum is not None and self.rr_d_hat is not None and self.rr_kappa is not None
            _, dist = safe_unit(st.x[self.rr_idx[:, 0]] - st.x[self.rr_idx[:, 1]], eps=1e-8)
            d = dist.squeeze(-1) - self.rr_rsum
            pen = F.relu(self.rr_d_hat - d)
            e_rr = (self.rr_kappa / self.rr_d_hat.clamp_min(1e-6)) * (pen * pen * pen)
            E_b = E_b.index_add(0, gid[self.rr_idx[:, 0]], e_rr)

        # 7d. Vectorized Vertex-Triangle Multi-Layer Contact Pairs
        if self.vt_idx is not None and self.vt_idx.numel() > 0:
            assert self.vt_d_hat is not None and self.vt_kappa is not None
            vp = st.x[self.vt_idx[:, 0]]
            ta = st.x[self.vt_idx[:, 1]]
            tb = st.x[self.vt_idx[:, 2]]
            tc = st.x[self.vt_idx[:, 3]]
            n_tri, _ = safe_unit(_cross3(tb - ta, tc - ta), eps=1e-8)
            centroid = (ta + tb + tc) / 3.0
            diff = vp - centroid
            dist_n = (diff * n_tri).sum(dim=-1).abs()
            rad_tri = torch.linalg.norm(ta - centroid, dim=-1).clamp_min(1e-4)
            in_plane = torch.linalg.norm(diff - (diff * n_tri).sum(dim=-1, keepdim=True) * n_tri, dim=-1)
            excess = F.relu(in_plane - rad_tri)
            d_vt = torch.sqrt(dist_n * dist_n + excess * excess + 1e-12)
            pen = F.relu(self.vt_d_hat - d_vt)
            e_vt = (self.vt_kappa / self.vt_d_hat.clamp_min(1e-6)) * (pen * pen * pen)
            E_b = E_b.index_add(0, gid[self.vt_idx[:, 0]], e_vt)

        # 9. Grade-0 Scalar Field + FSI Links
        if sc.scalar_nodes is not None and sc.scalar_nodes.numel() > 0:
            p_all = st.x[:, 0]
            if sc.scalar_diag_mass is not None and sc.scalar_diag_mass.numel() > 0:
                ps = p_all[sc.scalar_nodes]
                E_b = E_b.index_add(0, gid[sc.scalar_nodes], 0.5 * sc.scalar_diag_mass * ps * ps)
            if sc.scalar_rhs is not None and sc.scalar_rhs.numel() > 0:
                ps = p_all[sc.scalar_nodes]
                E_b = E_b.index_add(0, gid[sc.scalar_nodes], -(sc.scalar_rhs * ps))
            if sc.scalar_edges is not None and sc.scalar_edges.numel() > 0:
                assert sc.scalar_edge_cond is not None
                dp = p_all[sc.scalar_edges[:, 0]] - p_all[sc.scalar_edges[:, 1]]
                E_b = E_b.index_add(0, gid[sc.scalar_edges[:, 0]], 0.5 * sc.scalar_edge_cond * dp * dp)
            if sc.fsi_links is not None and sc.fsi_links.numel() > 0:
                assert sc.fsi_normals is not None and sc.fsi_k is not None
                ps = p_all[sc.fsi_links[:, 0]]
                xs = st.x[sc.fsi_links[:, 1]]
                xref = (
                    sc.fsi_solid_ref
                    if sc.fsi_solid_ref is not None
                    else st.x_prev[sc.fsi_links[:, 1]].detach()
                )
                jump = ps - ((xs - xref) * sc.fsi_normals).sum(dim=-1)
                E_b = E_b.index_add(0, gid[sc.fsi_links[:, 0]], 0.5 * sc.fsi_k * jump * jump)

        # 7e & 8. Per-scene IPC-barrier contact slices / SPH fluid slices (rare; empty on standard batches)
        if self.extra_contact_slices or self.fluid_slices:
            extra_vals: list[Tensor] = []
            extra_idx: list[int] = []
            for b, s, e, sc_b in self.extra_contact_slices:
                st_b = UnifiedState(
                    x=st.x[s:e], x_prev=st.x_prev[s:e], R=st.R[s:e], R_prev=st.R_prev[s:e]
                )
                extra_vals.append(sc_b._contact_and_friction_energy(st_b, sc_b._get_node_index_cache()[5]))
                extra_idx.append(b)
            for b, s, e, sc_b in self.fluid_slices:
                st_b = UnifiedState(
                    x=st.x[s:e], x_prev=st.x_prev[s:e], R=st.R[s:e], R_prev=st.R_prev[s:e]
                )
                extra_vals.append(sc_b._fluid_energy(st_b))
                extra_idx.append(b)
            if extra_vals:
                idx_t = torch.tensor(extra_idx, dtype=torch.long, device=device)
                E_b = E_b.index_add(0, idx_t, torch.stack(extra_vals))

        return E_b

    def energy_and_grad_per_graph(
        self, state: UnifiedState, create_graph: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Return `(E_b (B,), g_all (N_tot, 3))` in ONE batched pass (analytical when all pure scalar)."""
        if self.all_pure_scalar:
            sc = self.merged_scene
            assert sc.scalar_nodes is not None
            dtype = state.x.dtype
            device = state.x.device
            p_all = state.x[:, 0]
            gid = self.node_gid
            E_b = torch.zeros(self.num_graphs, dtype=dtype, device=device)
            g0 = torch.zeros(sc.num_nodes, dtype=dtype, device=device)
            if sc.scalar_diag_mass is not None and sc.scalar_diag_mass.numel() > 0:
                ps = p_all[sc.scalar_nodes]
                mp = sc.scalar_diag_mass * ps
                E_b = E_b.index_add(0, gid[sc.scalar_nodes], 0.5 * mp * ps)
                g0 = g0.index_add(0, sc.scalar_nodes, mp)
            if sc.scalar_rhs is not None and sc.scalar_rhs.numel() > 0:
                ps = p_all[sc.scalar_nodes]
                E_b = E_b.index_add(0, gid[sc.scalar_nodes], -(sc.scalar_rhs * ps))
                g0 = g0.index_add(0, sc.scalar_nodes, -sc.scalar_rhs)
            if sc.scalar_edges is not None and sc.scalar_edges.numel() > 0:
                assert sc.scalar_edge_cond is not None
                su = sc.scalar_edges[:, 0]
                sv = sc.scalar_edges[:, 1]
                dp = p_all[su] - p_all[sv]
                flux = sc.scalar_edge_cond * dp
                E_b = E_b.index_add(0, gid[su], 0.5 * flux * dp)
                g0 = g0.index_add(0, su, flux).index_add(0, sv, -flux)
            z = torch.zeros_like(g0)
            g = torch.stack([g0, z, z], dim=-1) * sc.lane_mask(dtype)
            return E_b, g

        dq = torch.zeros_like(state.x, requires_grad=True)
        E_b = self.energy_per_graph(state, dq_tangent=dq)
        E_sum = E_b.sum()
        need_retain = create_graph or state.x.requires_grad or state.R.requires_grad
        (g,) = torch.autograd.grad(E_sum, dq, create_graph=create_graph, retain_graph=need_retain)
        g = g * self.merged_scene.lane_mask(g.dtype)
        return E_b, g

    def assemble_ebe_grad_and_block_hessian(self, state: UnifiedState) -> tuple[Tensor, Tensor]:
        """One-shot Element-by-Element (EBE) exact Riemannian gradient `(N_tot, 3)` and block-diagonal
        Hessian `(B, 3*N_max, 3*N_max)` across all B scenes with ZERO `index_select` inside AD
        (eliminating PyTorch `vmap` fallback loops) so every subsequent HVP is ONE cuBLAS `bmm`.
        """
        st = state.detach()
        sc = self.merged_scene
        dtype = st.x.dtype
        device = st.x.device
        B = self.num_graphs
        N_tot = sc.num_nodes
        N_max = self.max_nodes
        D_max = 3 * N_max
        gid = self.node_gid
        loc = self.node_local_idx
        c3 = torch.arange(3, dtype=torch.long, device=device)

        g_all = torch.zeros((N_tot, 3), dtype=dtype, device=device)
        H_blocks = torch.zeros((B, D_max, D_max), dtype=dtype, device=device)
        H_flat = H_blocks.view(-1)
        D2 = D_max * D_max

        def _scatter_elem(node_ids: Tensor, g_loc: Tensor, H_loc: Tensor) -> None:
            E, k = node_ids.shape
            g_all.index_add_(0, node_ids.reshape(-1), g_loc.reshape(-1, 3))
            b_idx = gid[node_ids[:, 0]]
            dofs = (loc[node_ids].unsqueeze(-1) * 3 + c3).reshape(E, 3 * k)
            flat = (b_idx[:, None, None] * D2 + dofs[:, :, None] * D_max + dofs[:, None, :]).reshape(-1)
            H_flat.index_add_(0, flat, H_loc.reshape(-1))

        def _scatter_diag_iso(node_ids_1d: Tensor, g_vec: Tensor, k_scalar: Tensor) -> None:
            g_all.index_add_(0, node_ids_1d, g_vec)
            b_idx = gid[node_ids_1d]
            dofs = loc[node_ids_1d].unsqueeze(-1) * 3 + c3
            flat = (b_idx.unsqueeze(-1) * D2 + dofs * (D_max + 1)).reshape(-1)
            vals = k_scalar.unsqueeze(-1).expand(-1, 3).reshape(-1)
            H_flat.index_add_(0, flat, vals)

        def _ebe_ad(node_ids: Tensor, energy_fn) -> None:
            E, k = node_ids.shape
            D = 3 * k
            with torch.enable_grad():
                dq = torch.zeros((E, k, 3), dtype=dtype, device=device, requires_grad=True)
                e_val = energy_fn(dq).sum()
                (g_loc,) = torch.autograd.grad(e_val, dq, create_graph=True)
                eye = torch.eye(D, dtype=dtype, device=device).view(D, 1, k, 3).expand(D, E, k, 3)
                (H_cols,) = torch.autograd.grad(
                    g_loc, dq, grad_outputs=eye, retain_graph=False, is_grads_batched=True
                )
            H_loc = H_cols.reshape(D, E, D).permute(1, 2, 0).detach()
            _scatter_elem(node_ids, g_loc.detach(), H_loc)

        cache = sc._get_node_index_cache()
        free_lin_idx = cache[5]
        free_ang_idx = cache[6]

        # 0a. Linear inertia (exact closed-form, zero AD)
        if free_lin_idx.numel() > 0:
            m_l = sc.mass[free_lin_idx]
            _scatter_diag_iso(free_lin_idx, m_l.unsqueeze(-1) * (st.x[free_lin_idx] - sc.x_tilde[free_lin_idx]), m_l)

        # 0b. Rotational inertia on SO(3) (k=1, W=3; left-trivialized R' = exp([dq]_x) R)
        if free_ang_idx.numel() > 0:
            R_tilde_t = sc.R_tilde[free_ang_idx].transpose(-1, -2)
            R_cur0 = st.R[free_ang_idx]
            Ib = sc.inertia_body[free_ang_idx]

            def _ang_e(dq: Tensor) -> Tensor:
                th = so3_log(torch.bmm(R_tilde_t, torch.bmm(so3_exp(dq[:, 0]), R_cur0)))
                return 0.5 * (Ib * th * th).sum(dim=-1)

            _ebe_ad(free_ang_idx.unsqueeze(-1), _ang_e)

        # 1a. 2D Stable Neo-Hookean triangles (k=3, W=9)
        if sc.triangles is not None and sc.triangles.numel() > 0:
            assert sc.tri_Dm_inv is not None and sc.tri_area is not None
            assert sc.tri_mu is not None and sc.tri_lam is not None
            x_tri = st.x[sc.triangles]
            Dm_inv, area, mu, lam = sc.tri_Dm_inv, sc.tri_area, sc.tri_mu, sc.tri_lam

            def _tri_e(dq: Tensor) -> Tensor:
                p = x_tri + dq
                Ds = torch.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], dim=-1)
                Fm = torch.bmm(Ds, Dm_inv)
                I2 = (Fm * Fm).sum(dim=(-1, -2))
                cf = _cross3(Fm[:, :, 0], Fm[:, :, 1])
                J = torch.sqrt((cf * cf).sum(dim=-1) + 1e-12)
                return area * (0.5 * mu * (I2 - 2.0 * J) + 0.5 * lam * (J - 1.0) ** 2)

            _ebe_ad(sc.triangles, _tri_e)

        # 1b. Discrete hinge bending (k=4, W=12)
        if sc.bend_quads is not None and sc.bend_quads.numel() > 0:
            assert sc.bend_rest_angle is not None and sc.bend_stiffness is not None
            x_bq = st.x[sc.bend_quads]
            c0 = torch.cos(sc.bend_rest_angle)
            s0 = torch.sin(sc.bend_rest_angle)
            kb = sc.bend_stiffness

            def _bq_e(dq: Tensor) -> Tensor:
                p = x_bq + dq
                e = p[:, 1] - p[:, 0]
                e_hat, e_len = safe_unit(e, eps=1e-8)
                n1, _ = safe_unit(_cross3(p[:, 2] - p[:, 0], e), eps=1e-8)
                n2, _ = safe_unit(_cross3(e, p[:, 3] - p[:, 0]), eps=1e-8)
                cos_th = (n1 * n2).sum(dim=-1)
                sin_th = (_cross3(n1, n2) * e_hat).sum(dim=-1)
                return kb * (1.0 - (cos_th * c0 + sin_th * s0)) * e_len.squeeze(-1)

            _ebe_ad(sc.bend_quads, _bq_e)

        # 2. 3D Tetrahedral FEM (k=4, W=12)
        if sc.tets is not None and sc.tets.numel() > 0:
            assert sc.tet_Dm_inv is not None and sc.tet_vol is not None
            assert sc.tet_mu is not None and sc.tet_lam is not None
            x_tet = st.x[sc.tets]
            Dm_inv, vol, mu, lam = sc.tet_Dm_inv, sc.tet_vol, sc.tet_mu, sc.tet_lam

            def _tet_e(dq: Tensor) -> Tensor:
                p = x_tet + dq
                Ds = torch.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]], dim=-1)
                F3 = torch.bmm(Ds, Dm_inv)
                I2 = (F3 * F3).sum(dim=(-1, -2))
                J = _det3(F3)
                return vol * (0.5 * mu * (I2 - 2.0 * J - 1.0) + 0.5 * lam * (J - 1.0) ** 2)

            _ebe_ad(sc.tets, _tet_e)

        # 3a. 1D Cosserat rod segments (k=3, W=9)
        if sc.rod_segs is not None and sc.rod_segs.numel() > 0:
            assert sc.rod_rest_len is not None and sc.rod_k_stretch is not None
            p0_0 = st.x[sc.rod_segs[:, 0]]
            p1_0 = st.x[sc.rod_segs[:, 1]]
            R_0 = st.R[sc.rod_segs[:, 2]]
            l0 = sc.rod_rest_len
            ks = sc.rod_k_stretch

            def _rs_e(dq: Tensor) -> Tensor:
                d3 = torch.bmm(so3_exp(dq[:, 2]), R_0)[:, :, 2]
                c_ss = ((p1_0 + dq[:, 1]) - (p0_0 + dq[:, 0])) / l0.unsqueeze(-1) - d3
                return 0.5 * ks * l0 * (c_ss * c_ss).sum(dim=-1)

            _ebe_ad(sc.rod_segs, _rs_e)

        # 3b. 1D Cosserat rod Darboux pairs (k=2, W=6)
        if sc.rod_darboux_pairs is not None and sc.rod_darboux_pairs.numel() > 0:
            assert sc.rod_darboux_rest is not None and sc.rod_k_bend_twist is not None
            Ra_0 = st.R[sc.rod_darboux_pairs[:, 0]]
            Rb_0 = st.R[sc.rod_darboux_pairs[:, 1]]
            rest_d = sc.rod_darboux_rest
            k_bt = sc.rod_k_bend_twist

            def _rd_e(dq: Tensor) -> Tensor:
                Ra = torch.bmm(so3_exp(dq[:, 0]), Ra_0)
                Rb = torch.bmm(so3_exp(dq[:, 1]), Rb_0)
                om = so3_log(torch.bmm(Ra.transpose(-1, -2), Rb)) - rest_d
                return 0.5 * (k_bt * om * om).sum(dim=-1)

            _ebe_ad(sc.rod_darboux_pairs, _rd_e)

        # 4. 6-DOF Rigid Glue Bonds (k=4, W=12)
        if sc.glue_bonds is not None and sc.glue_bonds.numel() > 0:
            assert (
                sc.glue_r_local_a is not None
                and sc.glue_r_local_b is not None
                and sc.glue_R_rel0 is not None
                and sc.glue_k_pos is not None
                and sc.glue_k_rot is not None
            )
            pa0 = st.x[sc.glue_bonds[:, 0]]
            Ra0 = st.R[sc.glue_bonds[:, 1]]
            pb0 = st.x[sc.glue_bonds[:, 2]]
            Rb0 = st.R[sc.glue_bonds[:, 3]]
            rla = sc.glue_r_local_a.unsqueeze(-1)
            rlb = sc.glue_r_local_b.unsqueeze(-1)
            Rrel0_t = sc.glue_R_rel0.transpose(-1, -2)
            kp, kr = sc.glue_k_pos, sc.glue_k_rot

            def _glue_e(dq: Tensor) -> Tensor:
                Ra = torch.bmm(so3_exp(dq[:, 1]), Ra0)
                Rb = torch.bmm(so3_exp(dq[:, 3]), Rb0)
                dp = (pa0 + dq[:, 0] + torch.bmm(Ra, rla).squeeze(-1)) - (
                    pb0 + dq[:, 2] + torch.bmm(Rb, rlb).squeeze(-1)
                )
                w = so3_log(torch.bmm(Rrel0_t, torch.bmm(Ra.transpose(-1, -2), Rb)))
                return 0.5 * kp * (dp * dp).sum(dim=-1) + 0.5 * kr * (w * w).sum(dim=-1)

            _ebe_ad(sc.glue_bonds, _glue_e)

        # 5. Dirac Coupling Ports (k=3, W=9)
        if sc.dirac_ports is not None and sc.dirac_ports.numel() > 0:
            assert sc.dirac_r_local_a is not None and sc.dirac_k is not None
            pa0 = st.x[sc.dirac_ports[:, 0]]
            Ra0 = st.R[sc.dirac_ports[:, 1]]
            pb0 = st.x[sc.dirac_ports[:, 2]]
            rla = sc.dirac_r_local_a.unsqueeze(-1)
            kd = sc.dirac_k

            def _dirac_e(dq: Tensor) -> Tensor:
                Ra = torch.bmm(so3_exp(dq[:, 1]), Ra0)
                dp = (pa0 + dq[:, 0]) + torch.bmm(Ra, rla).squeeze(-1) - (pb0 + dq[:, 2])
                return 0.5 * kd * (dp * dp).sum(dim=-1)

            _ebe_ad(sc.dirac_ports, _dirac_e)

        # 6. Soft Pins (exact closed-form, zero AD)
        if sc.pin_idx is not None and sc.pin_idx.numel() > 0:
            assert sc.pin_target is not None and sc.pin_k is not None
            _scatter_diag_iso(sc.pin_idx, sc.pin_k.unsqueeze(-1) * (st.x[sc.pin_idx] - sc.pin_target), sc.pin_k)

        # 7a. Vectorized Plane Contacts + Friction (k=1, W=3)
        if self.plane_node_idx is not None and self.plane_node_idx.numel() > 0:
            assert (
                self.plane_point is not None
                and self.plane_normal is not None
                and self.plane_radius is not None
                and self.plane_d_hat is not None
                and self.plane_kappa is not None
            )
            xp0 = st.x[self.plane_node_idx]
            xp_prev = st.x_prev[self.plane_node_idx]
            pt, nm, rad = self.plane_point, self.plane_normal, self.plane_radius
            dh, kap = self.plane_d_hat, self.plane_kappa
            k_dh = kap / dh.clamp_min(1e-6)
            has_f = self.plane_has_fric
            pmu, peps = self.plane_mu, self.plane_eps_u
            if has_f:
                d0 = ((xp0 - pt) * nm).sum(dim=-1) - rad
                pen0 = F.relu(dh - d0)
                fn_det_pl = (3.0 * k_dh * (pen0 * pen0)).detach()
            else:
                fn_det_pl = None

            def _pl_e(dq: Tensor) -> Tensor:
                xp = xp0 + dq[:, 0]
                d = ((xp - pt) * nm).sum(dim=-1) - rad
                pen = F.relu(dh - d)
                e_pl = k_dh * (pen * pen * pen)
                if has_f:
                    assert fn_det_pl is not None and pmu is not None and peps is not None
                    dx = xp - xp_prev
                    dx_n = (dx * nm).sum(dim=-1, keepdim=True) * nm
                    e_pl = e_pl + _mollified_friction_elem(dx - dx_n, fn_det_pl, pmu, peps)
                return e_pl

            _ebe_ad(self.plane_node_idx.unsqueeze(-1), _pl_e)

        # 7b. Vectorized Sphere Contacts + Friction (k=1, W=3)
        if self.sphere_node_idx is not None and self.sphere_node_idx.numel() > 0:
            assert (
                self.sphere_center is not None
                and self.sphere_radius is not None
                and self.sphere_d_hat is not None
                and self.sphere_kappa is not None
            )
            xs0 = st.x[self.sphere_node_idx]
            xs_prev = st.x_prev[self.sphere_node_idx]
            ctr, rad = self.sphere_center, self.sphere_radius
            dh, kap = self.sphere_d_hat, self.sphere_kappa
            k_dh = kap / dh.clamp_min(1e-6)
            has_f = self.sphere_has_fric
            smu, seps = self.sphere_mu, self.sphere_eps_u
            if has_f:
                _, dist0 = safe_unit(xs0 - ctr, eps=1e-8)
                pen0 = F.relu(dh - (dist0.squeeze(-1) - rad))
                fn_det_sp = (3.0 * k_dh * (pen0 * pen0)).detach()
            else:
                fn_det_sp = None

            def _sp_e(dq: Tensor) -> Tensor:
                xs = xs0 + dq[:, 0]
                n_hat, dist_c = safe_unit(xs - ctr, eps=1e-8)
                d = dist_c.squeeze(-1) - rad
                pen = F.relu(dh - d)
                e_sp = k_dh * (pen * pen * pen)
                if has_f:
                    assert fn_det_sp is not None and smu is not None and seps is not None
                    dx = xs - xs_prev
                    dx_n = (dx * n_hat).sum(dim=-1, keepdim=True) * n_hat
                    e_sp = e_sp + _mollified_friction_elem(dx - dx_n, fn_det_sp, smu, seps)
                return e_sp

            _ebe_ad(self.sphere_node_idx.unsqueeze(-1), _sp_e)

        # 7c. Vectorized Rigid-Rigid Sphere Contact Pairs (k=2, W=6)
        if self.rr_idx is not None and self.rr_idx.numel() > 0:
            assert self.rr_rsum is not None and self.rr_d_hat is not None and self.rr_kappa is not None
            x_rr = st.x[self.rr_idx]
            rsum, dh, kap = self.rr_rsum, self.rr_d_hat, self.rr_kappa
            k_dh = kap / dh.clamp_min(1e-6)

            def _rr_e(dq: Tensor) -> Tensor:
                p = x_rr + dq
                _, dist = safe_unit(p[:, 0] - p[:, 1], eps=1e-8)
                pen = F.relu(dh - (dist.squeeze(-1) - rsum))
                return k_dh * (pen * pen * pen)

            _ebe_ad(self.rr_idx, _rr_e)

        # 7d. Vectorized Vertex-Triangle Multi-Layer Contact Pairs (k=4, W=12)
        if self.vt_idx is not None and self.vt_idx.numel() > 0:
            assert self.vt_d_hat is not None and self.vt_kappa is not None
            x_vt = st.x[self.vt_idx]
            dh, kap = self.vt_d_hat, self.vt_kappa
            k_dh = kap / dh.clamp_min(1e-6)

            def _vt_e(dq: Tensor) -> Tensor:
                p = x_vt + dq
                vp, ta, tb, tc = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
                n_tri, _ = safe_unit(_cross3(tb - ta, tc - ta), eps=1e-8)
                centroid = (ta + tb + tc) / 3.0
                diff = vp - centroid
                dist_n = (diff * n_tri).sum(dim=-1).abs()
                rad_tri = torch.linalg.norm(ta - centroid, dim=-1).clamp_min(1e-4)
                in_plane = torch.linalg.norm(diff - (diff * n_tri).sum(dim=-1, keepdim=True) * n_tri, dim=-1)
                excess = F.relu(in_plane - rad_tri)
                d_vt = torch.sqrt(dist_n * dist_n + excess * excess + 1e-12)
                pen = F.relu(dh - d_vt)
                return k_dh * (pen * pen * pen)

            _ebe_ad(self.vt_idx, _vt_e)

        # 9. Grade-0 Scalar Field + Cross-Grade FSI Links (exact closed-form, zero AD!)
        if sc.scalar_nodes is not None and sc.scalar_nodes.numel() > 0:
            p_all = st.x[:, 0]
            if sc.scalar_diag_mass is not None and sc.scalar_diag_mass.numel() > 0:
                sn = sc.scalar_nodes
                mp = sc.scalar_diag_mass * p_all[sn]
                g_all[:, 0].index_add_(0, sn, mp)
                d0 = loc[sn] * 3
                H_flat.index_add_(0, gid[sn] * D2 + d0 * (D_max + 1), sc.scalar_diag_mass)
            if sc.scalar_rhs is not None and sc.scalar_rhs.numel() > 0:
                g_all[:, 0].index_add_(0, sc.scalar_nodes, -sc.scalar_rhs)
            if sc.scalar_edges is not None and sc.scalar_edges.numel() > 0:
                assert sc.scalar_edge_cond is not None
                su, sv = sc.scalar_edges[:, 0], sc.scalar_edges[:, 1]
                ce = sc.scalar_edge_cond
                flux = ce * (p_all[su] - p_all[sv])
                g_all[:, 0].index_add_(0, su, flux)
                g_all[:, 0].index_add_(0, sv, -flux)
                be = gid[su] * D2
                du, dv = loc[su] * 3, loc[sv] * 3
                H_flat.index_add_(0, be + du * (D_max + 1), ce)
                H_flat.index_add_(0, be + dv * (D_max + 1), ce)
                H_flat.index_add_(0, be + du * D_max + dv, -ce)
                H_flat.index_add_(0, be + dv * D_max + du, -ce)
            if sc.fsi_links is not None and sc.fsi_links.numel() > 0:
                assert sc.fsi_normals is not None and sc.fsi_k is not None
                fl_p, fl_s = sc.fsi_links[:, 0], sc.fsi_links[:, 1]
                nm = sc.fsi_normals
                fk = sc.fsi_k
                xref = sc.fsi_solid_ref if sc.fsi_solid_ref is not None else st.x_prev[fl_s].detach()
                jump = p_all[fl_p] - ((st.x[fl_s] - xref) * nm).sum(dim=-1)
                g_p = torch.zeros((fl_p.shape[0], 3), dtype=dtype, device=device)
                g_p[:, 0] = fk * jump
                g_s = -(fk * jump).unsqueeze(-1) * nm
                a6 = torch.cat(
                    [
                        torch.ones((fl_p.shape[0], 1), dtype=dtype, device=device),
                        torch.zeros((fl_p.shape[0], 2), dtype=dtype, device=device),
                        -nm,
                    ],
                    dim=-1,
                )
                H_fsi = fk[:, None, None] * torch.bmm(a6.unsqueeze(-1), a6.unsqueeze(-2))
                _scatter_elem(sc.fsi_links, torch.stack([g_p, g_s], dim=1), H_fsi)

        # Exact active lane mask projection + symmetrization
        lane = sc.lane_mask(dtype)
        g_all = g_all * lane
        lane_pad = torch.zeros((B * N_max, 3), dtype=dtype, device=device)
        flat_node_idx = gid * N_max + loc
        lane_pad[flat_node_idx] = lane
        lane_d = lane_pad.view(B, D_max)
        H_blocks = H_blocks * lane_d.unsqueeze(-1) * lane_d.unsqueeze(-2)
        H_blocks = 0.5 * (H_blocks + H_blocks.transpose(-1, -2))
        return g_all, H_blocks

    def build_batched_hvp_and_grad(self, state: UnifiedState) -> tuple[Tensor, Callable[[Tensor], Tensor]]:
        """Build ONE fused Super-Scene HVP + detached gradient `(g_all, hvp_phys)` across all B scenes."""
        sc = self.merged_scene
        lane = sc.lane_mask(state.x.dtype)
        if self.all_pure_scalar:
            with torch.no_grad():
                _, g_all = sc._scalar_energy_and_grad(state.detach())

            def _hvp_sc(v_phys: Tensor) -> Tensor:
                ln = lane if v_phys.dtype == lane.dtype else sc.lane_mask(v_phys.dtype)
                return sc._scalar_hvp(v_phys, ln)

            return g_all.detach(), _hvp_sc

        max_ebe_d = 1350 if state.x.is_cuda else 360
        ebe_elems = self.num_graphs * (3 * self.max_nodes) * (3 * self.max_nodes)
        max_ebe_elems = 160_000_000 if state.x.is_cuda else 4_000_000
        if (
            (not self.extra_contact_slices)
            and (not self.fluid_slices)
            and (3 * self.max_nodes <= max_ebe_d)
            and (ebe_elems <= max_ebe_elems)
        ):
            g_all, H_blocks = self.assemble_ebe_grad_and_block_hessian(state)
            B = self.num_graphs
            N_max = self.max_nodes
            D_max = 3 * N_max
            flat_idx = self.node_gid * N_max + self.node_local_idx

            def _hvp_bmm(v_phys: Tensor) -> Tensor:
                H_use = H_blocks if H_blocks.dtype == v_phys.dtype else H_blocks.to(v_phys.dtype)
                if v_phys.ndim == 3:
                    K = v_phys.shape[-1]
                    v_pad = torch.zeros((B * N_max, 3, K), dtype=v_phys.dtype, device=v_phys.device)
                    v_pad[flat_idx] = v_phys
                    hv_pad = torch.bmm(H_use, v_pad.view(B, D_max, K)).view(B * N_max, 3, K)
                    return hv_pad[flat_idx]
                v_pad = torch.zeros((B * N_max, 3), dtype=v_phys.dtype, device=v_phys.device)
                v_pad[flat_idx] = v_phys
                hv_pad = torch.bmm(H_use, v_pad.view(B, D_max, 1)).view(B * N_max, 3)
                return hv_pad[flat_idx]

            return g_all.detach(), _hvp_bmm

        st_det = state.detach()
        with torch.enable_grad():
            dq = torch.zeros_like(st_det.x, requires_grad=True)
            E_tot = self.energy_per_graph(st_det, dq_tangent=dq).sum()
            (g_all,) = torch.autograd.grad(E_tot, dq, create_graph=True)
            g_all = g_all * lane

        def _hvp_ad(v_phys: Tensor) -> Tensor:
            with torch.enable_grad():
                if v_phys.ndim == 3:
                    vb = v_phys.permute(2, 0, 1).contiguous()
                    (hvb,) = torch.autograd.grad(
                        g_all,
                        dq,
                        grad_outputs=vb,
                        retain_graph=True,
                        is_grads_batched=True,
                    )
                    return (hvb.permute(1, 2, 0) * lane.unsqueeze(-1)).detach()
                (hv,) = torch.autograd.grad((g_all * v_phys).sum(), dq, retain_graph=True)
                return (hv * lane).detach()

        return g_all.detach(), _hvp_ad

    def planar_dat_filter(self, state: UnifiedState, dq: Tensor) -> Tensor:
        """Apply exact Planar-DAT filtering only to sub-scenes with active contacts or fluid-rigid coupling."""
        if not self.contact_slices and not self.fluid_slices:
            return dq * self.merged_scene.lane_mask(dq.dtype)
        active_map: dict[int, tuple[int, int, UnifiedScene]] = {}
        for b, s, e, sc_b in self.contact_slices:
            active_map[b] = (s, e, sc_b)
        for b, s, e, sc_b in self.fluid_slices:
            active_map[b] = (s, e, sc_b)
        parts: list[Tensor] = []
        lane = self.merged_scene.lane_mask(dq.dtype)
        for b in range(self.num_graphs):
            s, e = self.ext_offsets[b], self.ext_offsets[b + 1]
            if b in active_map:
                _, _, sc_b = active_map[b]
                st_b = UnifiedState(
                    x=state.x[s:e], x_prev=state.x_prev[s:e], R=state.R[s:e], R_prev=state.R_prev[s:e]
                )
                dq_b, _ = sc_b.planar_dat_filter(st_b, dq[s:e], compute_count=False)
                parts.append(dq_b)
            else:
                parts.append(dq[s:e] * lane[s:e])
        return torch.cat(parts, dim=0)


def merge_scenes_batch(
    scenes: list[UnifiedScene],
    states: list[UnifiedState],
) -> MergedSceneBatch:
    """Pack B `UnifiedScene` + `UnifiedState` objects into ONE Disjoint-Union `MergedSceneBatch`."""
    B = len(scenes)
    assert B >= 1 and len(states) == B
    device = states[0].x.device
    dtype = states[0].x.dtype

    ext_offsets = [0]
    gid_parts: list[Tensor] = []
    loc_parts: list[Tensor] = []
    max_nodes = 0
    for b, st in enumerate(states):
        nb = int(st.x.shape[0])
        if nb > max_nodes:
            max_nodes = nb
        ext_offsets.append(ext_offsets[-1] + nb)
        gid_parts.append(torch.full((nb,), b, dtype=torch.long, device=device))
        loc_parts.append(torch.arange(nb, dtype=torch.long, device=device))
    node_gid = gid_parts[0] if B == 1 else torch.cat(gid_parts, dim=0)
    node_local_idx = loc_parts[0] if B == 1 else torch.cat(loc_parts, dim=0)
    N_tot = ext_offsets[-1]

    all_pure_scalar = all(sc.is_pure_scalar_quadratic() for sc in scenes)

    def _cat_shifted(attr: str, cols_to_shift: tuple[int, ...]) -> Optional[Tensor]:
        parts: list[Tensor] = []
        for b, sc in enumerate(scenes):
            t = getattr(sc, attr)
            if t is not None and t.numel() > 0:
                off = ext_offsets[b]
                if off == 0:
                    parts.append(t)
                elif t.ndim == 1:
                    parts.append(t + off)
                else:
                    tc = t.clone()
                    for c in cols_to_shift:
                        tc[:, c] = tc[:, c] + off
                    parts.append(tc)
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def _cat_attr(attr: str, guard_attr: Optional[str] = None) -> Optional[Tensor]:
        parts: list[Tensor] = []
        for sc in scenes:
            if guard_attr is not None:
                g = getattr(sc, guard_attr)
                if g is None or g.numel() == 0:
                    continue
            t = getattr(sc, attr)
            if t is not None and t.numel() > 0:
                parts.append(t)
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    # Rescale inertia by 1/dt_b^2 so dt_merged = 1.0 matches each scene's exact dt_b bit-identically!
    mass_all = torch.cat([sc.mass / (sc.dt * sc.dt) for sc in scenes], dim=0)
    inertia_all = torch.cat([sc.inertia_body / (sc.dt * sc.dt) for sc in scenes], dim=0)

    sc_nodes_parts: list[Tensor] = []
    sc_mass_parts: list[Tensor] = []
    sc_rhs_parts: list[Tensor] = []
    any_sc_mass = any(sc.scalar_diag_mass is not None and sc.scalar_diag_mass.numel() > 0 for sc in scenes)
    any_sc_rhs = any(sc.scalar_rhs is not None and sc.scalar_rhs.numel() > 0 for sc in scenes)
    for b, sc in enumerate(scenes):
        if sc.scalar_nodes is not None and sc.scalar_nodes.numel() > 0:
            ns = int(sc.scalar_nodes.numel())
            sc_nodes_parts.append(sc.scalar_nodes + ext_offsets[b])
            if any_sc_mass:
                sc_mass_parts.append(
                    sc.scalar_diag_mass
                    if (sc.scalar_diag_mass is not None and sc.scalar_diag_mass.numel() > 0)
                    else torch.zeros(ns, dtype=dtype, device=device)
                )
            if any_sc_rhs:
                sc_rhs_parts.append(
                    sc.scalar_rhs
                    if (sc.scalar_rhs is not None and sc.scalar_rhs.numel() > 0)
                    else torch.zeros(ns, dtype=dtype, device=device)
                )

    scalar_nodes = (
        (sc_nodes_parts[0] if len(sc_nodes_parts) == 1 else torch.cat(sc_nodes_parts, dim=0))
        if sc_nodes_parts
        else None
    )
    scalar_diag_mass = (
        (sc_mass_parts[0] if len(sc_mass_parts) == 1 else torch.cat(sc_mass_parts, dim=0))
        if sc_mass_parts
        else None
    )
    scalar_rhs = (
        (sc_rhs_parts[0] if len(sc_rhs_parts) == 1 else torch.cat(sc_rhs_parts, dim=0))
        if sc_rhs_parts
        else None
    )

    fsi_ref_parts: list[Tensor] = []
    for sc, st in zip(scenes, states):
        if sc.fsi_links is not None and sc.fsi_links.numel() > 0:
            fsi_ref_parts.append(
                sc.fsi_solid_ref
                if sc.fsi_solid_ref is not None
                else st.x_prev[sc.fsi_links[:, 1]].detach()
            )
    fsi_solid_ref = (
        (fsi_ref_parts[0] if len(fsi_ref_parts) == 1 else torch.cat(fsi_ref_parts, dim=0))
        if fsi_ref_parts
        else None
    )

    contact_slices: list[tuple[int, int, int, UnifiedScene]] = []
    extra_contact_slices: list[tuple[int, int, int, UnifiedScene]] = []
    fluid_slices: list[tuple[int, int, int, UnifiedScene]] = []

    pl_idx_p: list[Tensor] = []
    pl_pt_p: list[Tensor] = []
    pl_nm_p: list[Tensor] = []
    pl_rad_p: list[Tensor] = []
    pl_dh_p: list[Tensor] = []
    pl_kap_p: list[Tensor] = []
    pl_mu_p: list[Tensor] = []
    pl_eps_p: list[Tensor] = []
    pl_has_fric = False

    sp_idx_p: list[Tensor] = []
    sp_ctr_p: list[Tensor] = []
    sp_rad_p: list[Tensor] = []
    sp_dh_p: list[Tensor] = []
    sp_kap_p: list[Tensor] = []
    sp_mu_p: list[Tensor] = []
    sp_eps_p: list[Tensor] = []
    sp_has_fric = False

    rr_idx_p: list[Tensor] = []
    rr_rsum_p: list[Tensor] = []
    rr_dh_p: list[Tensor] = []
    rr_kap_p: list[Tensor] = []

    vt_idx_p: list[Tensor] = []
    vt_dh_p: list[Tensor] = []
    vt_kap_p: list[Tensor] = []

    for b, sc in enumerate(scenes):
        s, e = ext_offsets[b], ext_offsets[b + 1]
        has_pl = bool(sc.contacts.planes)
        has_sp = bool(sc.contacts.spheres)
        has_rr = sc.rigid_pairs is not None and sc.rigid_radius is not None and sc.rigid_pairs.shape[0] > 1
        has_vt = sc.contacts.vt_pairs is not None and sc.contacts.vt_pairs.numel() > 0
        has_c = has_pl or has_sp or has_rr or has_vt
        if has_c:
            contact_slices.append((b, s, e, sc))
            if sc.contacts.use_ipc_log_barrier:
                extra_contact_slices.append((b, s, e, sc))
            else:
                free_idx_b = sc._get_node_index_cache()[5]
                nf = int(free_idx_b.numel())
                if nf > 0:
                    dh_v = float(sc.contacts.d_hat)
                    kap_v = float(sc.contacts.kappa)
                    mu_v = float(sc.contacts.friction_mu)
                    eps_v = float(sc.contacts.friction_eps_v * sc.dt)
                    if has_pl or has_sp:
                        radii_b = torch.zeros(sc.num_nodes, dtype=dtype, device=device)
                        if (
                            sc.rigid_pairs is not None
                            and sc.rigid_radius is not None
                            and sc.rigid_pairs.numel() > 0
                        ):
                            radii_b[sc.rigid_pairs[:, 0]] = sc.rigid_radius
                        r_free_b = radii_b[free_idx_b]
                        g_free = free_idx_b + s
                    if has_pl:
                        if mu_v > 0.0:
                            pl_has_fric = True
                        for pl in sc.contacts.planes:
                            pl_idx_p.append(g_free)
                            pl_pt_p.append(pl.point.to(dtype=dtype, device=device).unsqueeze(0).expand(nf, 3))
                            pl_nm_p.append(pl.normal.to(dtype=dtype, device=device).unsqueeze(0).expand(nf, 3))
                            pl_rad_p.append(r_free_b)
                            pl_dh_p.append(torch.full((nf,), dh_v, dtype=dtype, device=device))
                            pl_kap_p.append(torch.full((nf,), kap_v, dtype=dtype, device=device))
                            pl_mu_p.append(torch.full((nf,), mu_v, dtype=dtype, device=device))
                            pl_eps_p.append(torch.full((nf,), eps_v, dtype=dtype, device=device))
                    if has_sp:
                        if mu_v > 0.0:
                            sp_has_fric = True
                        for sph in sc.contacts.spheres:
                            sp_idx_p.append(g_free)
                            sp_ctr_p.append(sph.center.to(dtype=dtype, device=device).unsqueeze(0).expand(nf, 3))
                            sp_rad_p.append(r_free_b + float(sph.radius))
                            sp_dh_p.append(torch.full((nf,), dh_v, dtype=dtype, device=device))
                            sp_kap_p.append(torch.full((nf,), kap_v, dtype=dtype, device=device))
                            sp_mu_p.append(torch.full((nf,), mu_v, dtype=dtype, device=device))
                            sp_eps_p.append(torch.full((nf,), eps_v, dtype=dtype, device=device))
                    if has_rr:
                        assert sc.rigid_pairs is not None and sc.rigid_radius is not None
                        lin_ids = sc.rigid_pairs[:, 0]
                        M = lin_ids.shape[0]
                        ii, jj = torch.triu_indices(M, M, offset=1, device=device)
                        nrr = int(ii.numel())
                        rr_idx_p.append(torch.stack([lin_ids[ii] + s, lin_ids[jj] + s], dim=-1))
                        rr_rsum_p.append(sc.rigid_radius[ii] + sc.rigid_radius[jj])
                        rr_dh_p.append(torch.full((nrr,), dh_v, dtype=dtype, device=device))
                        rr_kap_p.append(torch.full((nrr,), kap_v, dtype=dtype, device=device))
                    if has_vt:
                        assert sc.contacts.vt_pairs is not None
                        nvt = int(sc.contacts.vt_pairs.shape[0])
                        vt_idx_p.append(sc.contacts.vt_pairs + s)
                        vt_dh_p.append(torch.full((nvt,), dh_v, dtype=dtype, device=device))
                        vt_kap_p.append(torch.full((nvt,), kap_v, dtype=dtype, device=device))
        if sc.fluid_nodes is not None and sc.fluid_nodes.numel() > 0:
            fluid_slices.append((b, s, e, sc))

    def _cat_list(lst: list[Tensor]) -> Optional[Tensor]:
        if not lst:
            return None
        return lst[0] if len(lst) == 1 else torch.cat(lst, dim=0)

    merged_scene = UnifiedScene(
        num_nodes=N_tot,
        fiber_kind=torch.cat([sc.fiber_kind for sc in scenes], dim=0),
        free_mask=torch.cat([sc.free_mask for sc in scenes], dim=0),
        mass=mass_all,
        inertia_body=inertia_all,
        x_tilde=torch.cat([sc.x_tilde for sc in scenes], dim=0),
        R_tilde=torch.cat([sc.R_tilde for sc in scenes], dim=0),
        dt=1.0,
        gravity=torch.zeros(3, dtype=dtype, device=device),
        triangles=_cat_shifted("triangles", (0, 1, 2)),
        tri_Dm_inv=_cat_attr("tri_Dm_inv", "triangles"),
        tri_area=_cat_attr("tri_area", "triangles"),
        tri_mu=_cat_attr("tri_mu", "triangles"),
        tri_lam=_cat_attr("tri_lam", "triangles"),
        bend_quads=_cat_shifted("bend_quads", (0, 1, 2, 3)),
        bend_rest_angle=_cat_attr("bend_rest_angle", "bend_quads"),
        bend_stiffness=_cat_attr("bend_stiffness", "bend_quads"),
        tets=_cat_shifted("tets", (0, 1, 2, 3)),
        tet_Dm_inv=_cat_attr("tet_Dm_inv", "tets"),
        tet_vol=_cat_attr("tet_vol", "tets"),
        tet_mu=_cat_attr("tet_mu", "tets"),
        tet_lam=_cat_attr("tet_lam", "tets"),
        rod_segs=_cat_shifted("rod_segs", (0, 1, 2)),
        rod_rest_len=_cat_attr("rod_rest_len", "rod_segs"),
        rod_k_stretch=_cat_attr("rod_k_stretch", "rod_segs"),
        rod_darboux_pairs=_cat_shifted("rod_darboux_pairs", (0, 1)),
        rod_darboux_rest=_cat_attr("rod_darboux_rest", "rod_darboux_pairs"),
        rod_k_bend_twist=_cat_attr("rod_k_bend_twist", "rod_darboux_pairs"),
        glue_bonds=_cat_shifted("glue_bonds", (0, 1, 2, 3)),
        glue_r_local_a=_cat_attr("glue_r_local_a", "glue_bonds"),
        glue_r_local_b=_cat_attr("glue_r_local_b", "glue_bonds"),
        glue_R_rel0=_cat_attr("glue_R_rel0", "glue_bonds"),
        glue_k_pos=_cat_attr("glue_k_pos", "glue_bonds"),
        glue_k_rot=_cat_attr("glue_k_rot", "glue_bonds"),
        dirac_ports=_cat_shifted("dirac_ports", (0, 1, 2)),
        dirac_r_local_a=_cat_attr("dirac_r_local_a", "dirac_ports"),
        dirac_k=_cat_attr("dirac_k", "dirac_ports"),
        pin_idx=_cat_shifted("pin_idx", (0,)),
        pin_target=_cat_attr("pin_target", "pin_idx"),
        pin_k=_cat_attr("pin_k", "pin_idx"),
        scalar_nodes=scalar_nodes,
        scalar_diag_mass=scalar_diag_mass,
        scalar_rhs=scalar_rhs,
        scalar_edges=_cat_shifted("scalar_edges", (0, 1)),
        scalar_edge_cond=_cat_attr("scalar_edge_cond", "scalar_edges"),
        fsi_links=_cat_shifted("fsi_links", (0, 1)),
        fsi_normals=_cat_attr("fsi_normals", "fsi_links"),
        fsi_k=_cat_attr("fsi_k", "fsi_links"),
        fsi_solid_ref=fsi_solid_ref,
    )
    merged_state = UnifiedState(
        x=torch.cat([st.x for st in states], dim=0),
        x_prev=torch.cat([st.x_prev for st in states], dim=0),
        R=torch.cat([st.R for st in states], dim=0),
        R_prev=torch.cat([st.R_prev for st in states], dim=0),
    )
    return MergedSceneBatch(
        merged_scene=merged_scene,
        merged_state=merged_state,
        scenes=scenes,
        ext_offsets=ext_offsets,
        node_gid=node_gid,
        node_local_idx=node_local_idx,
        max_nodes=max_nodes,
        num_graphs=B,
        all_pure_scalar=all_pure_scalar,
        contact_slices=contact_slices,
        extra_contact_slices=extra_contact_slices,
        fluid_slices=fluid_slices,
        plane_node_idx=_cat_list(pl_idx_p),
        plane_point=_cat_list(pl_pt_p),
        plane_normal=_cat_list(pl_nm_p),
        plane_radius=_cat_list(pl_rad_p),
        plane_d_hat=_cat_list(pl_dh_p),
        plane_kappa=_cat_list(pl_kap_p),
        plane_mu=_cat_list(pl_mu_p),
        plane_eps_u=_cat_list(pl_eps_p),
        plane_has_fric=pl_has_fric,
        sphere_node_idx=_cat_list(sp_idx_p),
        sphere_center=_cat_list(sp_ctr_p),
        sphere_radius=_cat_list(sp_rad_p),
        sphere_d_hat=_cat_list(sp_dh_p),
        sphere_kappa=_cat_list(sp_kap_p),
        sphere_mu=_cat_list(sp_mu_p),
        sphere_eps_u=_cat_list(sp_eps_p),
        sphere_has_fric=sp_has_fric,
        rr_idx=_cat_list(rr_idx_p),
        rr_rsum=_cat_list(rr_rsum_p),
        rr_d_hat=_cat_list(rr_dh_p),
        rr_kappa=_cat_list(rr_kap_p),
        vt_idx=_cat_list(vt_idx_p),
        vt_d_hat=_cat_list(vt_dh_p),
        vt_kappa=_cat_list(vt_kap_p),
    )


