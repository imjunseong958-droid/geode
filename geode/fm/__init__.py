"""GEODE 0006 Operator-Space Foundation Accelerator (`geode.fm`).

Provides:
- Dimensionless operator whitening (`WhitenedOperator`, `extract_dimensionless_node_features`)
- Discrete Exterior Calculus complexes & Hiptmair-Xu Hodge auxiliary-space preconditioning (`hodge.py`)
- Transolver-3 associative tiled Physics-Token encoder with canonical 8-axiom prompt (`GeodeFM`)
- Balanced Neumann-Neumann (BNN) SPD Smoothed Deflation + Grassmann-drift amortized cache (`deflation.py`)
- 8-Axiom procedural multiphysics operator suite (`axioms.py`) & DDP training harness (`train.py`)
"""

from geode.fm.axioms import AxiomProblem, generate_axiom_problem, generate_multi_axiom_dataset
from geode.fm.deflation import (
    AmortizedDeflationCache,
    BnnDeflatedOperator,
    CertifiedSolveResult,
    DeflationBasis,
    DiracSchurInfo,
    LanczosRitzCertificate,
    SkewDiracDeflatedGmres,
    augment_contact_patch_basis,
    certified_deflated_pcg,
    compose_dirac_schur_basis,
    deflation_training_loss,
    extract_interface_svd_matrix_free,
    lanczos_ritz_certificate,
    solve_skew_dirac_deflated_gmres,
)
from geode.fm.hodge import DiscreteExteriorComplex, HiptmairXuPreconditioner, build_grid_complex_2d, build_grid_complex_3d
from geode.fm.transolver import GeodeFM, axiom_mask_to_prompt
from geode.fm.whitening import WhitenedOperator, extract_dimensionless_node_features

__all__ = [
    "AmortizedDeflationCache",
    "AxiomProblem",
    "BnnDeflatedOperator",
    "CertifiedSolveResult",
    "DeflationBasis",
    "DiracSchurInfo",
    "DiscreteExteriorComplex",
    "GeodeFM",
    "HiptmairXuPreconditioner",
    "LanczosRitzCertificate",
    "SkewDiracDeflatedGmres",
    "WhitenedOperator",
    "augment_contact_patch_basis",
    "axiom_mask_to_prompt",
    "build_grid_complex_2d",
    "build_grid_complex_3d",
    "certified_deflated_pcg",
    "compose_dirac_schur_basis",
    "deflation_training_loss",
    "extract_dimensionless_node_features",
    "extract_interface_svd_matrix_free",
    "generate_axiom_problem",
    "generate_multi_axiom_dataset",
    "lanczos_ritz_certificate",
    "solve_skew_dirac_deflated_gmres",
]
