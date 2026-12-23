"""Pure-Python (zero-torch) tests for GEODE 0006 `geode.spec` and `geode.export_rust_mirror`."""

from __future__ import annotations

import sys
from pathlib import Path

from geode.export_rust_mirror import export_rust_mirror, render_rust_schema, render_wgsl_kernels
from geode.spec import (
    AXIOM_DIFFUSION,
    AXIOM_ELASTICITY,
    AXIOM_MAXWELL,
    AXIOM_POISSON,
    AXIOM_REACTION,
    AXIOM_STOKES,
    AXIOM_TRANSPORT,
    AXIOM_WAVE,
    EDGE_ACOUSTIC_FLUX,
    EDGE_RADIATIVE_ANISO,
    GEODE_AXIOM_BITS,
    GEODE_AXIOM_COUNT,
    GEODE_AXIOM_NAMES,
    GEODE_COARSEST_REG_FLOOR,
    GEODE_COARSEST_REG_SPAN,
    GEODE_EDGE_OUT_CHANNELS,
    GEODE_EDGE_SCALARS,
    GEODE_FM_NODE_FEATURES,
    GEODE_MODEL_GENERATION,
    GEODE_MODEL_VERSION,
    GEODE_MZ_TENSOR_NAMES,
    GEODE_NODE_SCALARS,
    GEODE_RG_GAIN_DELTA_MAX,
    GEODE_RG_GAIN_SCALARS,
    GEODE_SCALE_DELTA_MAX,
    GEODE_SGS_CLUMPING_MAX,
    GEODE_SGS_OUT_CHANNELS,
    GEODE_SGS_SCALARS,
    GEODE_SPD_OUT_CHANNELS,
    GPU_TENSOR_SLOTS,
    GeodeConfig,
    GeodeFMConfig,
    MoriZwanzigConfig,
    SymplecticReservoirSgsConfig,
)


def test_spec_presets_axioms_and_manifest_dict() -> None:
    assert GEODE_MODEL_GENERATION == 6
    assert GEODE_MODEL_VERSION == "0006"
    assert GEODE_AXIOM_COUNT == 8
    assert GEODE_FM_NODE_FEATURES == 12
    assert GEODE_MZ_TENSOR_NAMES == (
        "mz.L_Q_raw",
        "mz.A_J",
        "mz.L_Rz_raw",
        "mz.L_Rp_raw",
        "mz.B_z",
        "mz.B_z_nbr",
    )
    assert GEODE_AXIOM_NAMES == ("T", "D", "P", "W", "E", "S", "M", "R")
    assert GEODE_AXIOM_BITS == (
        AXIOM_TRANSPORT,
        AXIOM_DIFFUSION,
        AXIOM_POISSON,
        AXIOM_WAVE,
        AXIOM_ELASTICITY,
        AXIOM_STOKES,
        AXIOM_MAXWELL,
        AXIOM_REACTION,
    )
    assert (AXIOM_TRANSPORT, AXIOM_DIFFUSION, AXIOM_POISSON, AXIOM_WAVE) == (0x0001, 0x0002, 0x0004, 0x0008)
    assert (AXIOM_ELASTICITY, AXIOM_STOKES, AXIOM_MAXWELL, AXIOM_REACTION) == (0x0010, 0x0020, 0x0040, 0x0080)
    assert (AXIOM_POISSON | AXIOM_DIFFUSION | AXIOM_ELASTICITY) == 0x0016

    assert GEODE_RG_GAIN_DELTA_MAX == 0.25
    assert GEODE_SCALE_DELTA_MAX == 0.35
    assert GEODE_COARSEST_REG_FLOOR == 1.0e-7
    assert GEODE_COARSEST_REG_SPAN == 1.0e-5
    assert GEODE_SGS_CLUMPING_MAX == 2.0
    assert GEODE_SGS_OUT_CHANNELS == 4
    assert EDGE_RADIATIVE_ANISO == 7
    assert EDGE_ACOUSTIC_FLUX == 8

    for cfg in (GeodeConfig.nano(), GeodeConfig.spd_core(), GeodeConfig.core(), GeodeConfig.pro()):
        d = cfg.to_manifest_dict()
        assert d["generation"] == GEODE_MODEL_GENERATION == 6
        assert d["node_scalars"] == GEODE_NODE_SCALARS == 15
        assert d["edge_scalars"] == GEODE_EDGE_SCALARS == 17
        assert d["rg_gain_scalars"] == GEODE_RG_GAIN_SCALARS == 4
        assert d["sgs_scalars"] == GEODE_SGS_SCALARS == 8
        assert d["fm_node_features"] == GEODE_FM_NODE_FEATURES == 12
        assert d["axiom_count"] == GEODE_AXIOM_COUNT == 8
        assert d["fm_config"] is None
        assert d["mz_config"] is None
        # Stage-1 legacy momentum/GRU fields must not leak into canonical 0006 manifest.config
        for legacy_key in ("mem_dim", "use_momentum_head", "use_scalar_memory", "momentum_max_ratio", "mom_scalars"):
            assert legacy_key not in d

    for cfg, expected_rank in (
        (GeodeConfig.fm_small(), 8),
        (GeodeConfig.fm_medium(), 12),
        (GeodeConfig.fm_large(), 16),
    ):
        d = cfg.to_manifest_dict()
        assert d["fm_config"] is not None and d["fm_config"]["rank"] == expected_rank
        assert d["mz_config"] is not None and d["mz_config"]["two_hop"] is True

    assert GeodeFMConfig.small().d_model < GeodeFMConfig.medium().d_model < GeodeFMConfig.large().d_model
    assert MoriZwanzigConfig.default_closure().internal_dim == 4
    sgs_cfg = SymplecticReservoirSgsConfig.default_reservoir()
    sgs_dict = sgs_cfg.to_manifest_dict()
    assert sgs_dict["field_mode"] == "velocity" and sgs_dict["reservoir_stiffness"] > 0.0
    assert sgs_dict["t_sgs_scale"] >= 0.0 and sgs_dict["use_parseval_zero_mean"] is True


def test_rust_schema_and_wgsl_mirror_consistency(tmp_path: Path) -> None:
    schema_path, wgsl_path = export_rust_mirror(tmp_path)
    schema = schema_path.read_text(encoding="utf-8")
    wgsl = wgsl_path.read_text(encoding="utf-8")

    assert schema == render_rust_schema()
    assert wgsl == render_wgsl_kernels()
    assert f'GEODE_MODEL_VERSION: &str = "{GEODE_MODEL_VERSION}"' in schema
    assert f"GEODE_MODEL_GENERATION: u32 = {GEODE_MODEL_GENERATION};" in schema
    assert "pub const GEODE_AXIOM_TRANSPORT: u16 = 0x0001;" in schema
    assert "pub const GEODE_AXIOM_REACTION: u16 = 0x0080;" in schema
    assert f"GEODE_AXIOM_COUNT: usize = {GEODE_AXIOM_COUNT};" in schema
    assert f"GEODE_FM_NODE_FEATURES: usize = {GEODE_FM_NODE_FEATURES};" in schema
    assert f"GEODE_NODE_SCALARS: usize = {GEODE_NODE_SCALARS};" in schema
    assert f"GEODE_EDGE_SCALARS: usize = {GEODE_EDGE_SCALARS};" in schema
    assert f"GEODE_SGS_SCALARS: usize = {GEODE_SGS_SCALARS};" in schema
    assert f"GEODE_SPD_OUT_CHANNELS: usize = {GEODE_SPD_OUT_CHANNELS};" in schema
    assert f"GEODE_SGS_OUT_CHANNELS: usize = {GEODE_SGS_OUT_CHANNELS};" in schema
    assert f"GEODE_SGS_CLUMPING_MAX: f32 = {GEODE_SGS_CLUMPING_MAX!r};" in schema
    assert f"GEODE_EDGE_RADIATIVE_ANISO: u8 = {EDGE_RADIATIVE_ANISO};" in schema
    assert f"GEODE_EDGE_ACOUSTIC_FLUX: u8 = {EDGE_ACOUSTIC_FLUX};" in schema
    assert f"GEODE_RG_GAIN_DELTA_MAX: f32 = {GEODE_RG_GAIN_DELTA_MAX!r};" in schema
    assert f"GEODE_SCALE_DELTA_MAX: f32 = {GEODE_SCALE_DELTA_MAX!r};" in schema
    assert f"GEODE_COARSEST_REG_FLOOR: f64 = {GEODE_COARSEST_REG_FLOOR!r};" in schema
    assert f"GEODE_COARSEST_REG_SPAN: f64 = {GEODE_COARSEST_REG_SPAN!r};" in schema
    assert f"GPU_TENSOR_SLOT_COUNT: usize = {len(GPU_TENSOR_SLOTS)};" in schema
    assert len(GPU_TENSOR_SLOTS) == 16

    # Struct definitions for GEODE 0006 foundation & closure configs
    assert "pub struct GeodeFMConfig {" in schema
    assert "pub struct MoriZwanzigConfig {" in schema
    assert "pub fm_config: Option<GeodeFMConfig>," in schema
    assert "pub mz_config: Option<MoriZwanzigConfig>," in schema

    # Legacy Stage-1 momentum and geode_hyper[32] fallback must be completely absent
    for forbidden in (
        "GEODE_HYPER_LEN",
        "from_geode4_hyper_tensor",
        "to_geode4_hyper_tensor",
        "GEODE_MOM_SCALARS",
        "GEODE_MOM_OUT_CHANNELS",
        "use_momentum_head",
        "use_scalar_memory",
        "effective_mem_dim",
        "OFF_MOM_",
        "OFF_MEM_",
    ):
        assert forbidden not in schema

    # Every GPU slot index emitted in Rust must match its tensor name & WGSL offsets_buf usage.
    for idx, (const_name, tensor_name, _opt) in enumerate(GPU_TENSOR_SLOTS):
        assert f'"{tensor_name}"' in schema
        assert f"// [{idx}] {const_name}" in schema
        assert f"offsets_buf[{idx}u]" in wgsl

    # Verify all 7 residual-free + SGS WGSL compute entry points, no mom kernel, <= 5 storage buffers.
    for ep in (
        "fn geode_edge_l1",
        "fn geode_edge_l2",
        "fn geode_edge_out",
        "fn geode_node_l1",
        "fn geode_node_l2",
        "fn geode_node_heads",
        "fn geode_sgs_edge_coeffs",
    ):
        assert ep in wgsl
    assert "fn geode_mom_heads" not in wgsl
    assert wgsl.count("var<storage,") == 5
    assert f"e * {GEODE_EDGE_OUT_CHANNELS}u" in wgsl
    assert f"v * {GEODE_SPD_OUT_CHANNELS}u" in wgsl
    assert f"e * {GEODE_SGS_OUT_CHANNELS}u" in wgsl
    assert "output_buf[out_base + 3u] = r3;" in wgsl

    # Verify torch was never imported when running in a zero-torch environment
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules
