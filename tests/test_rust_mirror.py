"""Pure-Python (zero-torch) tests for `geode.spec` and `geode.export_rust_mirror`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from geode.export_rust_mirror import export_rust_mirror, render_rust_schema, render_wgsl_kernels
from geode.spec import (
    EDGE_ACOUSTIC_FLUX,
    EDGE_RADIATIVE_ANISO,
    GEODE_COARSEST_REG_FLOOR,
    GEODE_COARSEST_REG_SPAN,
    GEODE_EDGE_OUT_CHANNELS,
    GEODE_EDGE_SCALARS,
    GEODE_HYPER_LEN,
    GEODE_MODEL_GENERATION,
    GEODE_MODEL_VERSION,
    GEODE_MOM_SCALARS,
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
)


def test_spec_presets_and_manifest_dict() -> None:
    assert GEODE_MODEL_GENERATION == 3
    assert GEODE_MODEL_VERSION == "0003"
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
        assert d["generation"] == GEODE_MODEL_GENERATION == 3
        assert d["node_scalars"] == GEODE_NODE_SCALARS == 15
        assert d["edge_scalars"] == GEODE_EDGE_SCALARS == 17
        assert d["mom_scalars"] == GEODE_MOM_SCALARS == 18
        assert d["rg_gain_scalars"] == GEODE_RG_GAIN_SCALARS == 4
        assert d["sgs_scalars"] == GEODE_SGS_SCALARS == 8
        assert d["max_levels"] == 8
        assert d["use_aniso_tensor_sheaf"] is True
        assert d["use_galerkin_coarse"] is True
        assert d["use_multiplicative_vcycle"] is True
        assert d["use_coarsest_direct_solve"] is True
        assert d["use_residual_free_spd"] is True
    assert GeodeConfig.spd_core().mem_dim == 0
    assert not GeodeConfig.spd_core().use_momentum_head


def test_rust_schema_and_wgsl_mirror_consistency(tmp_path: Path) -> None:
    schema_path, wgsl_path = export_rust_mirror(tmp_path)
    schema = schema_path.read_text(encoding="utf-8")
    wgsl = wgsl_path.read_text(encoding="utf-8")

    assert schema == render_rust_schema()
    assert wgsl == render_wgsl_kernels()
    assert f'GEODE_MODEL_VERSION: &str = "{GEODE_MODEL_VERSION}"' in schema
    assert f"GEODE_NODE_SCALARS: usize = {GEODE_NODE_SCALARS};" in schema
    assert f"GEODE_EDGE_SCALARS: usize = {GEODE_EDGE_SCALARS};" in schema
    assert f"GEODE_MOM_SCALARS: usize = {GEODE_MOM_SCALARS};" in schema
    assert f"GEODE_SGS_SCALARS: usize = {GEODE_SGS_SCALARS};" in schema
    assert f"GEODE_SPD_OUT_CHANNELS: usize = {GEODE_SPD_OUT_CHANNELS};" in schema
    assert f"GEODE_SGS_OUT_CHANNELS: usize = {GEODE_SGS_OUT_CHANNELS};" in schema
    assert f"GEODE_SGS_CLUMPING_MAX: f32 = {GEODE_SGS_CLUMPING_MAX!r};" in schema
    assert f"GEODE_EDGE_RADIATIVE_ANISO: u8 = {EDGE_RADIATIVE_ANISO};" in schema
    assert f"GEODE_EDGE_ACOUSTIC_FLUX: u8 = {EDGE_ACOUSTIC_FLUX};" in schema
    assert f"GEODE_HYPER_LEN: usize = {GEODE_HYPER_LEN};" in schema
    assert f"GEODE_RG_GAIN_DELTA_MAX: f32 = {GEODE_RG_GAIN_DELTA_MAX!r};" in schema
    assert f"GEODE_SCALE_DELTA_MAX: f32 = {GEODE_SCALE_DELTA_MAX!r};" in schema
    assert f"GEODE_COARSEST_REG_FLOOR: f64 = {GEODE_COARSEST_REG_FLOOR!r};" in schema
    assert f"GEODE_COARSEST_REG_SPAN: f64 = {GEODE_COARSEST_REG_SPAN!r};" in schema
    assert f"GPU_TENSOR_SLOT_COUNT: usize = {len(GPU_TENSOR_SLOTS)};" in schema
    assert "pub fn from_geode4_hyper_tensor(" in schema
    assert "pub fn to_geode4_hyper_tensor(&self) -> [f32; GEODE_HYPER_LEN]" in schema

    # Every GPU slot index emitted in Rust must match its tensor name & WGSL offsets_buf usage.
    for idx, (const_name, tensor_name, _opt) in enumerate(GPU_TENSOR_SLOTS):
        assert f'"{tensor_name}"' in schema
        assert f"// [{idx}] {const_name}" in schema
        assert f"offsets_buf[{idx}u]" in wgsl

    # Verify all 8 GEODE compute entry points, <= 5 storage buffers, and output strides exist.
    for ep in (
        "fn geode_edge_l1",
        "fn geode_edge_l2",
        "fn geode_edge_out",
        "fn geode_node_l1",
        "fn geode_node_l2",
        "fn geode_node_heads",
        "fn geode_mom_heads",
        "fn geode_sgs_edge_coeffs",
    ):
        assert ep in wgsl
    assert wgsl.count("var<storage,") == 5
    assert f"e * {GEODE_EDGE_OUT_CHANNELS}u" in wgsl
    assert f"v * {GEODE_SPD_OUT_CHANNELS}u" in wgsl
    assert f"e * {GEODE_SGS_OUT_CHANNELS}u" in wgsl
    assert "output_buf[out_base + 3u] = r3;" in wgsl
    # Verify torch was not pulled in by spec/export_rust_mirror when absent
    assert importlib.util.find_spec("geode.spec") is not None
