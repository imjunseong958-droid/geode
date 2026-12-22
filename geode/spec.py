"""Pure-Python (zero-torch) GEODE 0004 architectural specification — Single Source of Truth.

Versioning policy: GEODE uses 4-digit zero-padded sequential revisions (`0001`, `0002`, `0003`, `0004`, ...),
incremented by `+1` on every model/architecture update and mirrored to Industrial Kerf via
`python3 -m geode.export_rust_mirror`.

Both the PyTorch implementation (`geode.model`, `geode.sheaf`, `geode.kmdl`) and the
Industrial Kerf Rust/WGSL mirror code generator (`geode.export_rust_mirror`) read all
dimensions, stalk/edge enums, `GeodeConfig` fields, presets, and GPU weight-slab slot
tables from this file so Python, Rust CPU, and WGSL GPU never drift apart.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

GEODE_MODEL_FAMILY = "geode"
GEODE_MODEL_GENERATION = 4  # Bump by +1 on every GEODE update (0001 -> 0002 -> 0003 -> ...)
GEODE_MODEL_VERSION = f"{GEODE_MODEL_GENERATION:04d}"
GEODE_NONCOMMERCIAL_LICENSE = "PolyForm-Noncommercial-1.0.0"

# Track 15 (GEODE 0002): RG fixed-point bounded perturbation & Tikhonov-Morozov coarsest regularization
# Track 19 (GEODE 0003): Metriplectic non-exponential Gamma optical clumping ceiling beta_max
# Single source of truth mirrored to Industrial Kerf (`schema.rs`).
GEODE_RG_GAIN_DELTA_MAX = 0.25  # gamma_l = exp(delta * tanh(raw)) in [0.7788, 1.2840], exact 1.0 at raw=0
GEODE_SCALE_DELTA_MAX = 0.35  # scale = exp(delta * tanh(raw)) in [0.7047, 1.4191], exact 1.0 at raw=0
GEODE_COARSEST_REG_FLOOR = 1.0e-7  # eps_L = floor + span * sigmoid(logit) in [1e-7, 1.01e-5]
GEODE_COARSEST_REG_SPAN = 1.0e-5
GEODE_SGS_CLUMPING_MAX = 2.0  # beta_clump in [0, 2.0], exact 0.0 when e_sgs == 0 (Beer-Lambert limit)

# Exact parity-graded O(3)-invariant scalar feature dimensions for GEODE 0004.
# Head-1 SPD Preconditioner (`node_enc`, `edge_mlp`, `rg_gain_mlp`) is strictly residual-free (Track 13)!
GEODE_NODE_SCALARS = 15
GEODE_EDGE_SCALARS = 17  # 8 geometric/spectral invariants + 9 canonical edge kinds (incl. Radiative Aniso & Acoustic Flux)
GEODE_MOM_SCALARS = 18  # Stage-1 nonlinear step / momentum / DAT r_trunc head (Level 0 only)
GEODE_RG_GAIN_SCALARS = 4
GEODE_SGS_SCALARS = 8  # Track 10 + optional ZeroModel WKB wavevector anisotropy alignment

# Output head widths for GEODE 0004 (single active revision).
GEODE_EDGE_OUT_CHANNELS = 4  # (w_par, w_perp, w_rot, w_prol)
GEODE_SPD_OUT_CHANNELS = 5  # (omega_pol, omega_rot, omega_mass, scale_pol, scale_rot)
GEODE_MOM_OUT_CHANNELS = 3  # (b1, b2, b3)
GEODE_SGS_OUT_CHANNELS = 4  # (nu_diss, theta_rev, backscatter_gate, clumping_beta_raw) — Track 19
GEODE_RG_GAIN_HIDDEN = 8
GEODE_HYPER_LEN = 32  # Fixed packed hyperparameter vector length in .kmdl (GEODE 0004)

# Canonical physical stalk kinds (0-cells).
FIBER_DEFORMABLE = 0
FIBER_RIGID_LIN = 1
FIBER_RIGID_ANG = 2
FIBER_ROD_FRAME = 3
FIBER_SCALAR_FIELD = 4
FIBER_RIGID_6DOF = 5
NUM_FIBER_KINDS = 6

# Canonical sheaf 1-cell kinds (edges).
EDGE_ELASTIC = 0
EDGE_BENDING = 1
EDGE_CONTACT = 2
EDGE_COUPLING = 3
EDGE_SCALAR_FLUX = 4
EDGE_FSI_COUPLE = 5
EDGE_TIMOSHENKO_6DOF = 6
EDGE_RADIATIVE_ANISO = 7  # Track 16: Anisotropic VEF / Eddington-tensor radiative diffusion & SSS
EDGE_ACOUSTIC_FLUX = 8    # Track 23: Multi-room 4D acoustic diffusion & impedance boundary flux
NUM_EDGE_KINDS = 9

# Ordered GPU weight-offset table (`offsets_buf` slots in `geode_mlp.wgsl`).
# Each tuple is `(rust_const_name, tensor_name_in_kmdl, optional)`.
GPU_TENSOR_SLOTS: tuple[tuple[str, str, bool], ...] = (
    ("OFF_EDGE_W0", "edge_mlp.0.weight", False),
    ("OFF_EDGE_B0", "edge_mlp.0.bias", False),
    ("OFF_EDGE_W1", "edge_mlp.2.weight", False),
    ("OFF_EDGE_B1", "edge_mlp.2.bias", False),
    ("OFF_EDGE_W2", "edge_mlp.4.weight", False),
    ("OFF_EDGE_B2", "edge_mlp.4.bias", False),
    ("OFF_NODE_W0", "node_enc.0.weight", False),
    ("OFF_NODE_B0", "node_enc.0.bias", False),
    ("OFF_NODE_W1", "node_enc.2.weight", False),
    ("OFF_NODE_B1", "node_enc.2.bias", False),
    ("OFF_SPD_W", "spd_head.weight", False),
    ("OFF_SPD_B", "spd_head.bias", False),
    ("OFF_MOM_ENC_W", "mom_enc.0.weight", True),
    ("OFF_MOM_ENC_B", "mom_enc.0.bias", True),
    ("OFF_MOM_W", "mom_head.weight", True),
    ("OFF_MOM_B", "mom_head.bias", True),
    ("OFF_MEM_GATE_W", "mem_gate.weight", True),
    ("OFF_MEM_GATE_B", "mem_gate.bias", True),
    ("OFF_MEM_CAND_W", "mem_cand.weight", True),
    ("OFF_MEM_CAND_B", "mem_cand.bias", True),
    ("OFF_SGS_W0", "sgs_flux_head.0.weight", True),
    ("OFF_SGS_B0", "sgs_flux_head.0.bias", True),
    ("OFF_SGS_W1", "sgs_flux_head.2.weight", True),
    ("OFF_SGS_B1", "sgs_flux_head.2.bias", True),
)


@dataclass
class GeodeConfig:
    """Configuration for the scalable GEODE 0002 family (Nano / SPD-Core / Core / Pro) + ablations."""

    hidden_node: int = 64  # Nano=32, SPD-Core=48, Core=64, Pro=96
    hidden_edge: int = 24  # Nano=16, SPD-Core=20, Core=24, Pro=32
    mem_dim: int = 8  # Nano=4, SPD-Core=0, Core=8, Pro=16 (Stage-1 Level-0 scalar GRU memory)
    num_levels: int = 3  # Fixed fallback depth when adaptive_levels=False
    max_levels: int = 8  # Track 8: Adaptive RG maximum hierarchy depth (covers N up to 10^6+)
    min_coarse_nodes: int = 12  # Track 8: Adaptive coarsening stop threshold
    coarse_poly_order: int = 5  # Fallback coarsest polynomial order when exact direct solve is disabled
    spd_floor: float = 0.05  # Strict minimum eigenvalue eps_min > 0 of smoother / operator
    edge_gain_max: float = 0.45  # Spectral bound for legacy additive smoother S_l in [0.10, 1.00]
    prol_gain_max: float = 0.35  # Spectral bound for Gamblet smoother S_{prol,l} in [0.30, 1.00]
    momentum_max_ratio: float = 0.75  # Guarantees <g, dq> <= -(1 - eta) <g, P_theta g> < 0
    sgs_rev_max_angle: float = 0.35  # Track 10: Max reversible gyroscopic rotation angle (rad)
    omega_max: float = 0.92  # Track 12: Strict damped-Jacobi smoother ceiling < 1.0 (guarantees 2W - W A W > 0)

    # Research & paper ablation switches (Tracks 1–15 in GEODE 0002)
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
    use_sgs_flux_head: bool = True  # Track 6/10: Metriplectic conservative-flux SGS closure head
    # Tracks 7–10 switches
    use_native_6dof_gauge: bool = True  # Track 7A: Level-0 native 6-DOF SE(3) gauge bundle fusion
    use_anisotropic_rot_weight: bool = True  # Track 7B: Independent rotational smoother weight w_rot
    adaptive_levels: bool = True  # Track 8: Recursive Wilsonian RG depth up to max_levels
    use_continuous_rg_gain: bool = True  # Track 8: Continuous RG gain MLP (4 -> 8 -> 1)
    use_metriplectic_sgs: bool = True  # Track 10: Reversible Poisson bracket L + e_sgs backscatter
    # Tracks 11–15 switches (GEODE 0002)
    use_aniso_tensor_sheaf: bool = True  # Track 11: Anderson-Duffin parallel-sum anisotropic edge-tensor sheaf
    use_galerkin_coarse: bool = True  # Track 12: True Galerkin coarse diagonal D_c^gal + continuum length-ratio
    use_multiplicative_vcycle: bool = True  # Track 12: Exact SPD Symmetric Multiplicative V-Cycle on A_hat_l
    use_coarsest_direct_solve: bool = True  # Track 12: Exact O(N_L^3) coarsest Cholesky direct solve
    use_residual_free_spd: bool = True  # Track 13: Strictly residual-free Head-1 SPD preconditioner P_theta(G)

    @classmethod
    def nano(cls) -> "GeodeConfig":
        return cls(hidden_node=32, hidden_edge=16, mem_dim=4, num_levels=3, max_levels=8)

    @classmethod
    def spd_core(cls) -> "GeodeConfig":
        """Track 5/13 slim residual-free operator preset for P-LBFGS / PCG / MINRES / IFT."""
        return cls(
            hidden_node=48,
            hidden_edge=20,
            mem_dim=0,
            num_levels=3,
            max_levels=8,
            use_scalar_memory=False,
            use_momentum_head=False,
        )

    @classmethod
    def core(cls) -> "GeodeConfig":
        return cls(hidden_node=64, hidden_edge=24, mem_dim=8, num_levels=3, max_levels=8)

    @classmethod
    def pro(cls) -> "GeodeConfig":
        return cls(hidden_node=96, hidden_edge=32, mem_dim=16, num_levels=4, max_levels=8)

    def to_manifest_dict(self) -> dict[str, Any]:
        """Serialize full typed config for `.kmdl` JSON `manifest.config`."""
        data = asdict(self)
        data["generation"] = GEODE_MODEL_GENERATION
        data["node_scalars"] = GEODE_NODE_SCALARS
        data["edge_scalars"] = GEODE_EDGE_SCALARS
        data["mom_scalars"] = GEODE_MOM_SCALARS
        data["rg_gain_scalars"] = GEODE_RG_GAIN_SCALARS
        data["sgs_scalars"] = GEODE_SGS_SCALARS
        return data
