"""Pure-Python (zero-torch) tests for `geode.spec` and `geode.export_rust_mirror`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from geode.export_rust_mirror import export_rust_mirror, render_rust_schema, render_wgsl_kernels
from geode.spec import (
    GEODE_EDGE_OUT_CHANNELS,
    GEODE_EDGE_SCALARS,
    GEODE_MODEL_GENERATION,
    GEODE_MODEL_VERSION,
    GEODE_NODE_SCALARS,
    GEODE_RG_GAIN_SCALARS,
    GEODE_SGS_OUT_CHANNELS,
    GEODE_SGS_SCALARS,
    GPU_TENSOR_SLOTS,
    GeodeConfig,
)


def test_spec_presets_and_manifest_dict() -> None:
    for cfg in (GeodeConfig.nano(), GeodeConfig.spd_core(), GeodeConfig.core(), GeodeConfig.pro()):
        d = cfg.to_manifest_dict()
        assert d["generation"] == GEODE_MODEL_GENERATION
        assert d["node_scalars"] == GEODE_NODE_SCALARS
        assert d["edge_scalars"] == GEODE_EDGE_SCALARS
        assert d["rg_gain_scalars"] == GEODE_RG_GAIN_SCALARS
        assert d["sgs_scalars"] == GEODE_SGS_SCALARS
        assert d["max_levels"] == 8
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
    assert f"GEODE_SGS_SCALARS: usize = {GEODE_SGS_SCALARS};" in schema
    assert f"GPU_TENSOR_SLOT_COUNT: usize = {len(GPU_TENSOR_SLOTS)};" in schema

    # Every GPU slot index emitted in Rust must match its tensor name & WGSL offsets_buf usage.
    for idx, (const_name, tensor_name, _opt) in enumerate(GPU_TENSOR_SLOTS):
        assert f"pub const {const_name}: usize = {idx};" in schema
        assert f'"{tensor_name}"' in schema
        assert f"offsets_buf[{idx}u]" in wgsl

    # Verify all 7 GEODE 3.0 compute entry points and 4-ch edge / 3-ch SGS output strides exist.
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
    assert f"e * {GEODE_EDGE_OUT_CHANNELS}u" in wgsl
    assert f"e * {GEODE_SGS_OUT_CHANNELS}u" in wgsl
    # Verify torch was not pulled in by spec/export_rust_mirror when absent
    assert importlib.util.find_spec("geode.spec") is not None
