"""Pure-Python (zero-torch) GEODE 0006 architectural specification — Single Source of Truth.

Versioning policy: GEODE uses 4-digit zero-padded sequential revisions; GEODE `0006` is the active
5+2 revision (`ZeroModel` Exterior-GENERIC + `GEODE` + `GLINT`), mirrored to Industrial Kerf via
`python3 -m geode.export_rust_mirror`.

Both the PyTorch implementation (`geode.fm`, `geode.closure`, `geode.kmdl`) and the Industrial Kerf
Rust mirror code generator (`geode.export_rust_mirror`) read all dimensions, 8-axiom bitmasks,
`GeodeConfig`, `GeodeFMConfig`, `MoriZwanzigConfig`, and presets from this file so Python and Rust
never drift apart.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

GEODE_MODEL_FAMILY = "geode"
GEODE_MODEL_GENERATION = 6  # GEODE 0006: 5+2 Operator-Space Foundation Deflation + Mori-Zwanzig Closure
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
class GeodeConfig:
    """Configuration for the unified GEODE 0006 family (`fm_config` + `mz_config`)."""

    fm_config: Optional[GeodeFMConfig] = None
    mz_config: Optional[MoriZwanzigConfig] = None

    @classmethod
    def nano(cls) -> "GeodeConfig":
        return cls.fm_small()

    @classmethod
    def fm_small(cls) -> "GeodeConfig":
        return cls(
            fm_config=GeodeFMConfig.small(),
            mz_config=MoriZwanzigConfig.default_closure(),
        )

    @classmethod
    def fm_medium(cls) -> "GeodeConfig":
        return cls(
            fm_config=GeodeFMConfig.medium(),
            mz_config=MoriZwanzigConfig.default_closure(),
        )

    @classmethod
    def fm_large(cls) -> "GeodeConfig":
        return cls(
            fm_config=GeodeFMConfig.large(),
            mz_config=MoriZwanzigConfig.default_closure(),
        )

    def to_manifest_dict(self) -> dict[str, Any]:
        """Serialize canonical GEODE 0006 typed config for `.kmdl` JSON `manifest.config`."""
        data = asdict(self)
        data["generation"] = GEODE_MODEL_GENERATION
        data["fm_node_features"] = GEODE_FM_NODE_FEATURES
        data["axiom_count"] = GEODE_AXIOM_COUNT
        return data
