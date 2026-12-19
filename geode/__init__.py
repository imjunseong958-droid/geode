"""GEODE 0001: Gauge-Equivariant Anisotropic-Sheaf Galerkin Multiplicative Unified 4D Multiphysics Operator."""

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
    GEODE_EDGE_SCALARS,
    GEODE_HYPER_LEN,
    GEODE_MOM_SCALARS,
    GEODE_NODE_SCALARS,
    GEODE_RG_GAIN_SCALARS,
    GEODE_SGS_SCALARS,
    GeodeConfig,
)

try:
    from geode.model import (
        GeodeLinearOperator,
        GeodeSaddlePointOperator,
        GeodeSolver,
        GeodeStepState,
    )
    from geode.sheaf import (
        AmgHierarchy,
        SheafEdgeBatch,
        SheafGaugeMap,
        SheafGraph,
        build_amg_hierarchy,
        compute_anisotropic_sheaf_edge_tensors,
        fuse_rigid_pairs_to_6dof_gauge,
        refresh_amg_metrics,
    )
except ModuleNotFoundError as _exc:  # Allow zero-torch `geode.spec` & `geode.export_rust_mirror`.
    if _exc.name != "torch":
        raise

__all__ = [
    "AmgHierarchy",
    "EDGE_BENDING",
    "EDGE_CONTACT",
    "EDGE_COUPLING",
    "EDGE_ELASTIC",
    "EDGE_FSI_COUPLE",
    "EDGE_SCALAR_FLUX",
    "EDGE_TIMOSHENKO_6DOF",
    "FIBER_DEFORMABLE",
    "FIBER_RIGID_6DOF",
    "FIBER_RIGID_ANG",
    "FIBER_RIGID_LIN",
    "FIBER_ROD_FRAME",
    "FIBER_SCALAR_FIELD",
    "GEODE_EDGE_SCALARS",
    "GEODE_HYPER_LEN",
    "GEODE_MOM_SCALARS",
    "GEODE_NODE_SCALARS",
    "GEODE_RG_GAIN_SCALARS",
    "GEODE_SGS_SCALARS",
    "GeodeConfig",
    "GeodeLinearOperator",
    "GeodeSaddlePointOperator",
    "GeodeSolver",
    "GeodeStepState",
    "SheafEdgeBatch",
    "SheafGaugeMap",
    "SheafGraph",
    "build_amg_hierarchy",
    "compute_anisotropic_sheaf_edge_tensors",
    "fuse_rigid_pairs_to_6dof_gauge",
    "refresh_amg_metrics",
]
