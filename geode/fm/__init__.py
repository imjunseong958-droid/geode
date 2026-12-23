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
    DeflationBasis,
    certified_deflated_pcg,
    deflation_training_loss,
)
from geode.fm.hodge import DiscreteExteriorComplex, HiptmairXuPreconditioner, build_grid_complex_2d, build_grid_complex_3d
from geode.fm.transolver import GeodeFM, axiom_mask_to_prompt
from geode.fm.whitening import WhitenedOperator, extract_dimensionless_node_features

__all__ = [
    "AmortizedDeflationCache",
    "AxiomProblem",
    "BnnDeflatedOperator",
    "DeflationBasis",
    "DiscreteExteriorComplex",
    "GeodeFM",
    "HiptmairXuPreconditioner",
    "WhitenedOperator",
    "axiom_mask_to_prompt",
    "build_grid_complex_2d",
    "build_grid_complex_3d",
    "certified_deflated_pcg",
    "deflation_training_loss",
    "extract_dimensionless_node_features",
    "generate_axiom_problem",
    "generate_multi_axiom_dataset",
]
