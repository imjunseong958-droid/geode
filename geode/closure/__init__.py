"""GEODE 0006 Passive Subgrid & Reduced Dynamics Closures (`geode.closure`)."""

from geode.closure.mori_zwanzig import MoriZwanzigClosure, MoriZwanzigState, rollout_passive
from geode.closure.symplectic_sgs import (
    SymplecticReservoirSgs,
    SymplecticReservoirState,
    SymplecticStepDiagnostics,
    backscatter_spectral_loss,
    build_periodic_grid_edges,
    deterministic_parseval_noise,
    discrete_curl_3d,
    discrete_divergence_3d,
    isotropic_energy_spectrum_3d,
    rollout_symplectic_sgs,
)

__all__ = [
    "MoriZwanzigClosure",
    "MoriZwanzigState",
    "SymplecticReservoirSgs",
    "SymplecticReservoirState",
    "SymplecticStepDiagnostics",
    "backscatter_spectral_loss",
    "build_periodic_grid_edges",
    "deterministic_parseval_noise",
    "discrete_curl_3d",
    "discrete_divergence_3d",
    "isotropic_energy_spectrum_3d",
    "rollout_passive",
    "rollout_symplectic_sgs",
]
