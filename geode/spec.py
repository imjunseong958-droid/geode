"""Pure-Python (zero-torch) GEODE 0006 architectural specification — Single Source of Truth.

Versioning policy: GEODE uses 4-digit zero-padded sequential revisions; GEODE `0006` is the active
5+2 revision, mirrored to Industrial Kerf via `python3 -m geode.export_rust_mirror`.

Both the PyTorch implementation (`geode.model`, `geode.fm`, `geode.closure`, `geode.kmdl`) and the
Industrial Kerf Rust/WGSL mirror code generator (`geode.export_rust_mirror`) read all dimensions,
8-axiom bitmasks, stalk/edge enums, `GeodeConfig`, `GeodeFMConfig`, `MoriZwanzigConfig`, presets,
and GPU weight-slab slot tables from this file so Python, Rust CPU, and WGSL GPU never drift apart.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

GEODE_MODEL_FAMILY = "geode"
GEODE_MODEL_GENERATION = 6  # GEODE 0006: 5+2 Operator-Space Foundation + Sheaf V-Cycle + MZ Closure
GEODE_MODEL_VERSION = f"{GEODE_MODEL_GENERATION:04d}"
GEODE_NONCOMMERCIAL_LICENSE = "PolyForm-Noncommercial-1.0.0"

# Canonical 8-Axiom u16 bitmask (shared identically with `kerf-sim` & `kerf-geode`).
# Coupled Dirac-port systems combine axioms via bitwise OR (e.g. Chip P|D|E = 0x0016).
AXIOM_TRANSPORT = 0x0001   # T: Advection / hyperbolic transport
AXIOM_DIFFUSION = 0x0002   # D: Transient heat / diffusion
AXIOM_POISSON = 0x0004     # P: Electrostatics / steady elliptic / pressure
AXIOM_WAVE = 0x0008        # W: Acoustic / elastic / EM wave implicit step
AXIOM_ELASTICITY = 0x0010  # E: Heterogeneous linear/tangent solid elasticity
AXIOM_STOKES = 0x0020      # S: Incompressible Stokes / FSI Schur saddle-point
AXIOM_MAXWELL = 0x0040     # M: C^1 curl-curl Maxwell (Hiptmair-Xu Hodge aux)
AXIOM_REACTION = 0x0080    # R: Stiff reaction-diffusion / screened dissipation
GEODE_AXIOM_COUNT = 8
GEODE_AXIOM_NAMES: tuple[str, ...] = ("T", "D", "P", "W", "E", "S", "M", "R")
GEODE_AXIOM_BITS: tuple[int, ...] = (
    AXIOM_TRANSPORT,
    AXIOM_DIFFUSION,
    AXIOM_POISSON,
    AXIOM_WAVE,
    AXIOM_ELASTICITY,
    AXIOM_STOKES,
    AXIOM_MAXWELL,
    AXIOM_REACTION,
)

# GEODE 0006 Foundation Model (Transolver-3 Physics-Token Smoothed Deflation) canonical 12-channel node features:
# [x_norm(3), log10_diag_contrast(1), offdiag_strength(1), log_deg(1), aniso_proxy(1), free_mask(1), grade_onehot(4)]
GEODE_FM_NODE_FEATURES = 12
GEODE_MZ_TENSOR_NAMES: tuple[str, ...] = (
    "mz.L_Q_raw",
    "mz.A_J",
    "mz.L_Rz_raw",
    "mz.L_Rp_raw",
    "mz.B_z",
    "mz.B_z_nbr",
)

# RG fixed-point bounded perturbation, Tikhonov-Morozov coarsest regularization, & optical clumping ceiling.
# Single source of truth mirrored to Industrial Kerf (`schema.rs`).
GEODE_RG_GAIN_DELTA_MAX = 0.25  # gamma_l = exp(delta * tanh(raw)) in [0.7788, 1.2840], exact 1.0 at raw=0
GEODE_SCALE_DELTA_MAX = 0.35  # scale = exp(delta * tanh(raw)) in [0.7047, 1.4191], exact 1.0 at raw=0
GEODE_COARSEST_REG_FLOOR = 1.0e-7  # eps_L = floor + span * sigmoid(logit) in [1e-7, 1.01e-5]
GEODE_COARSEST_REG_SPAN = 1.0e-5
GEODE_SGS_CLUMPING_MAX = 2.0  # beta_clump in [0, 2.0], exact 0.0 when e_sgs == 0 (Beer-Lambert limit)

# Exact parity-graded O(3)-invariant scalar feature dimensions for the residual-free Sheaf V-cycle.
GEODE_NODE_SCALARS = 15
GEODE_EDGE_SCALARS = 17  # 8 geometric/spectral invariants + 9 canonical edge kinds
GEODE_RG_GAIN_SCALARS = 4
GEODE_SGS_SCALARS = 8  # Metriplectic SGS + optional ZeroModel WKB wavevector alignment

# Output head widths for the Sheaf V-cycle & Metriplectic SGS heads.
GEODE_EDGE_OUT_CHANNELS = 4  # (w_par, w_perp, w_rot, w_prol)
GEODE_SPD_OUT_CHANNELS = 5  # (omega_pol, omega_rot, omega_mass, scale_pol, scale_rot)
GEODE_SGS_OUT_CHANNELS = 4  # (nu_diss, theta_rev, backscatter_gate, clumping_beta_raw)
GEODE_RG_GAIN_HIDDEN = 8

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
EDGE_RADIATIVE_ANISO = 7  # Anisotropic VEF / Eddington-tensor radiative diffusion & SSS
EDGE_ACOUSTIC_FLUX = 8    # Multi-room 4D acoustic diffusion & impedance boundary flux
NUM_EDGE_KINDS = 9

# Ordered GPU weight-offset table (`offsets_buf` slots in `geode_mlp.wgsl`).
# Stage-1 momentum/GRU slots are removed in GEODE 0006; only residual-free Sheaf + SGS slots remain.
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
    ("OFF_SGS_W0", "sgs_flux_head.0.weight", True),
    ("OFF_SGS_B0", "sgs_flux_head.0.bias", True),
    ("OFF_SGS_W1", "sgs_flux_head.2.weight", True),
    ("OFF_SGS_B1", "sgs_flux_head.2.bias", True),
)


@dataclass
class GeodeFMConfig:
    """Configuration for the GEODE 0006 Transolver-3 Physics-Token Smoothed Deflation encoder (`fm.*`)."""

    in_features: int = GEODE_FM_NODE_FEATURES
    d_model: int = 64
    num_layers: int = 3
    num_heads: int = 4
    num_tokens: int = 32
    rank: int = 12
    smooth_steps: int = 1
    smooth_omega: float = 0.6666667
    tile_size: int = 4096
    grassmann_drift_tol: float = 0.15
    use_hodge_aux: bool = True
    use_warm_start: bool = False

    @classmethod
    def small(cls) -> "GeodeFMConfig":
        return cls(d_model=32, num_layers=2, num_heads=4, num_tokens=16, rank=8)

    @classmethod
    def medium(cls) -> "GeodeFMConfig":
        return cls(d_model=64, num_layers=3, num_heads=4, num_tokens=32, rank=12)

    @classmethod
    def large(cls) -> "GeodeFMConfig":
        return cls(d_model=96, num_layers=4, num_heads=4, num_tokens=48, rank=16)

    def to_manifest_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MoriZwanzigConfig:
    """Configuration for the GEODE 0006 Mori-Zwanzig internal-state (`z_c`) 2-hop GENERIC closure (`mz.*`)."""

    state_dim: int = 1
    internal_dim: int = 4
    hidden_dim: int = 16
    two_hop: bool = True
    spd_floor: float = 1.0e-4
    dissipative_floor: float = 1.0e-5

    @classmethod
    def default_closure(cls) -> "MoriZwanzigConfig":
        return cls()

    def to_manifest_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SymplecticReservoirSgsConfig:
    """Configuration for Track 3C (#891) Stochastic GENERIC Symplectic Reservoir SGS closure."""

    gamma_helical: float = 0.25
    gamma_curl: float = 0.15
    gamma_precession: float = 0.10
    reservoir_stiffness: float = 1.0
    reservoir_damping: float = 0.20
    eddy_viscosity: float = 0.02
    cascade_fraction: float = 1.0
    bath_decay: float = 0.0
    t_sgs_scale: float = 0.25
    t_omega_gain: float = 0.50
    t_sgs_floor: float = 0.0
    cg_max_iters: int = 80
    cg_tol: float = 1.0e-13
    use_parseval_zero_mean: bool = True
    field_mode: str = "velocity"  # "velocity" (u, r_omega, e_sgs) or "vorticity" (omega, r_omega, e_sgs)

    @classmethod
    def default_reservoir(cls) -> "SymplecticReservoirSgsConfig":
        return cls()

    def to_manifest_dict(self) -> dict[str, Any]:
        return asdict(self)


# Legacy Python-only Stage-1 fields excluded from the canonical GEODE 0006 `.kmdl` & Rust mirror schema.
_LEGACY_PYTHON_ONLY_FIELDS: frozenset[str] = frozenset(
    {"mem_dim", "momentum_max_ratio", "use_r_trunc_feedback", "use_scalar_memory", "use_momentum_head"}
)


@dataclass
class GeodeConfig:
    """Configuration for the unified GEODE 0006 family (Sheaf V-cycle + optional `fm_config` & `mz_config`)."""

    hidden_node: int = 64  # Nano=32, SPD-Core=48, Core=64, Pro=96
    hidden_edge: int = 24  # Nano=16, SPD-Core=20, Core=24, Pro=32
    num_levels: int = 3  # Fixed fallback depth when adaptive_levels=False
    max_levels: int = 8  # Adaptive RG maximum hierarchy depth (covers N up to 10^6+)
    min_coarse_nodes: int = 12  # Adaptive coarsening stop threshold
    coarse_poly_order: int = 5  # Fallback coarsest polynomial order when exact direct solve is disabled
    spd_floor: float = 0.05  # Strict minimum eigenvalue eps_min > 0 of smoother / operator
    edge_gain_max: float = 0.45  # Spectral bound for additive smoother S_l
    prol_gain_max: float = 0.35  # Spectral bound for Gamblet smoother S_{prol,l}
    sgs_rev_max_angle: float = 0.35  # Max reversible gyroscopic rotation angle (rad)
    omega_max: float = 0.92  # Strict damped-Jacobi smoother ceiling < 1.0 (guarantees 2W - W A W > 0)

    # Residual-free Sheaf V-cycle & Metriplectic SGS switches
    use_multigrid: bool = True
    use_6dof_coarse: bool = True
    use_true_sheaf: bool = True
    use_smoothed_prolongation: bool = True
    use_phi_gating: bool = True
    use_anisotropic_edge: bool = True
    use_rank_spd_basis: bool = True
    use_sgs_flux_head: bool = True
    use_native_6dof_gauge: bool = True
    use_anisotropic_rot_weight: bool = True
    adaptive_levels: bool = True
    use_continuous_rg_gain: bool = True
    use_metriplectic_sgs: bool = True
    use_aniso_tensor_sheaf: bool = True
    use_galerkin_coarse: bool = True
    use_multiplicative_vcycle: bool = True
    use_coarsest_direct_solve: bool = True
    use_residual_free_spd: bool = True

    # GEODE 0006 Foundation Deflation (`fm.*`) & Mori-Zwanzig passive closure (`mz.*`) sub-configs
    fm_config: Optional[GeodeFMConfig] = None
    mz_config: Optional[MoriZwanzigConfig] = None

    # Python-only legacy compatibility attributes (not serialized into 0006 `.kmdl` or Rust `schema.rs`)
    mem_dim: int = 0
    momentum_max_ratio: float = 0.75
    use_r_trunc_feedback: bool = False
    use_scalar_memory: bool = False
    use_momentum_head: bool = False

    @classmethod
    def nano(cls) -> "GeodeConfig":
        return cls(hidden_node=32, hidden_edge=16, num_levels=3, max_levels=8)

    @classmethod
    def spd_core(cls) -> "GeodeConfig":
        """Slim residual-free Sheaf V-cycle preset for PCG / MINRES / P-LBFGS / IFT."""
        return cls(hidden_node=48, hidden_edge=20, num_levels=3, max_levels=8)

    @classmethod
    def core(cls) -> "GeodeConfig":
        return cls(hidden_node=64, hidden_edge=24, num_levels=3, max_levels=8)

    @classmethod
    def pro(cls) -> "GeodeConfig":
        return cls(hidden_node=96, hidden_edge=32, num_levels=4, max_levels=8)

    @classmethod
    def fm_small(cls) -> "GeodeConfig":
        return cls(
            hidden_node=32,
            hidden_edge=16,
            num_levels=3,
            max_levels=8,
            fm_config=GeodeFMConfig.small(),
            mz_config=MoriZwanzigConfig.default_closure(),
        )

    @classmethod
    def fm_medium(cls) -> "GeodeConfig":
        return cls(
            hidden_node=64,
            hidden_edge=24,
            num_levels=3,
            max_levels=8,
            fm_config=GeodeFMConfig.medium(),
            mz_config=MoriZwanzigConfig.default_closure(),
        )

    @classmethod
    def fm_large(cls) -> "GeodeConfig":
        return cls(
            hidden_node=96,
            hidden_edge=32,
            num_levels=4,
            max_levels=8,
            fm_config=GeodeFMConfig.large(),
            mz_config=MoriZwanzigConfig.default_closure(),
        )

    def to_manifest_dict(self) -> dict[str, Any]:
        """Serialize canonical GEODE 0006 typed config for `.kmdl` JSON `manifest.config`."""
        raw = asdict(self)
        data = {k: v for k, v in raw.items() if k not in _LEGACY_PYTHON_ONLY_FIELDS}
        data["generation"] = GEODE_MODEL_GENERATION
        data["node_scalars"] = GEODE_NODE_SCALARS
        data["edge_scalars"] = GEODE_EDGE_SCALARS
        data["rg_gain_scalars"] = GEODE_RG_GAIN_SCALARS
        data["sgs_scalars"] = GEODE_SGS_SCALARS
        data["fm_node_features"] = GEODE_FM_NODE_FEATURES
        data["axiom_count"] = GEODE_AXIOM_COUNT
        return data
