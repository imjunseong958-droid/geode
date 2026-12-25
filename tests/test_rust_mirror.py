"""Pure-Python (zero-torch) tests for GEODE 0006 `geode.spec` and `geode.export_rust_mirror`."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from geode.export_rust_mirror import (
    KERF_SCHEMA_REL_DIR,
    check_rust_mirror,
    default_out_dir,
    export_rust_mirror,
    main,
    render_rust_schema,
)
from geode.spec import (
    AXIOM_DIFFUSION,
    AXIOM_ELASTICITY,
    AXIOM_MAXWELL,
    AXIOM_POISSON,
    AXIOM_REACTION,
    AXIOM_STOKES,
    AXIOM_TRANSPORT,
    AXIOM_WAVE,
    GEODE_AXIOM_BITS,
    GEODE_AXIOM_COUNT,
    GEODE_AXIOM_NAMES,
    GEODE_FM_NODE_FEATURES,
    GEODE_MODEL_FAMILY,
    GEODE_MODEL_GENERATION,
    GEODE_MODEL_VERSION,
    GEODE_MZ_TENSOR_NAMES,
    GEODE_NONCOMMERCIAL_LICENSE,
    GeodeConfig,
    GeodeFMConfig,
    MoriZwanzigConfig,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_spec_presets_axioms_and_manifest_dict() -> None:
    assert GEODE_MODEL_FAMILY == "geode"
    assert GEODE_MODEL_GENERATION == 6
    assert GEODE_MODEL_VERSION == "0006"
    assert GEODE_NONCOMMERCIAL_LICENSE == "PolyForm-Noncommercial-1.0.0"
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

    empty_d = GeodeConfig().to_manifest_dict()
    assert empty_d["generation"] == GEODE_MODEL_GENERATION == 6
    assert empty_d["fm_node_features"] == GEODE_FM_NODE_FEATURES == 12
    assert empty_d["axiom_count"] == GEODE_AXIOM_COUNT == 8
    assert empty_d["fm_config"] is None
    assert empty_d["mz_config"] is None

    # All legacy 0002/0004 Sheaf/SGS/momentum fields must be completely absent
    for legacy_key in (
        "hidden_node",
        "hidden_edge",
        "node_scalars",
        "edge_scalars",
        "rg_gain_scalars",
        "sgs_scalars",
        "use_true_sheaf",
        "use_sgs_flux_head",
        "mem_dim",
        "use_momentum_head",
        "use_scalar_memory",
        "momentum_max_ratio",
    ):
        assert legacy_key not in empty_d

    assert GeodeConfig.nano() == GeodeConfig.fm_small()
    for cfg, expected_rank in (
        (GeodeConfig.fm_small(), 8),
        (GeodeConfig.fm_medium(), 12),
        (GeodeConfig.fm_large(), 16),
    ):
        d = cfg.to_manifest_dict()
        assert d["fm_config"] is not None and d["fm_config"]["rank"] == expected_rank
        assert d["fm_config"]["use_warm_start"] is False
        assert d["mz_config"] is not None and d["mz_config"]["two_hop"] is True

    assert GeodeFMConfig.small().d_model < GeodeFMConfig.medium().d_model < GeodeFMConfig.large().d_model
    assert MoriZwanzigConfig.default_closure().internal_dim == 4


def test_rust_schema_mirror_consistency_and_check_flag(tmp_path: Path) -> None:
    schema_path = export_rust_mirror(tmp_path)
    assert schema_path == tmp_path / "schema.rs"
    assert not (tmp_path / "geode_mlp.wgsl").exists()

    schema = schema_path.read_text(encoding="utf-8")
    assert schema == render_rust_schema()
    assert f'GEODE_MODEL_VERSION: &str = "{GEODE_MODEL_VERSION}"' in schema
    assert f"GEODE_MODEL_GENERATION: u32 = {GEODE_MODEL_GENERATION};" in schema
    assert "pub const GEODE_AXIOM_TRANSPORT: u16 = 0x0001;" in schema
    assert "pub const GEODE_AXIOM_REACTION: u16 = 0x0080;" in schema
    assert f"GEODE_AXIOM_COUNT: usize = {GEODE_AXIOM_COUNT};" in schema
    assert f"GEODE_FM_NODE_FEATURES: usize = {GEODE_FM_NODE_FEATURES};" in schema
    assert "pub const GEODE_MZ_TENSOR_NAMES: [&str; 6] = [" in schema
    for name in GEODE_MZ_TENSOR_NAMES:
        assert f'"{name}"' in schema

    # Struct definitions for pure GEODE 0006 configs
    assert "pub struct GeodeFMConfig {" in schema
    assert "pub use_warm_start: bool," in schema
    assert "pub struct MoriZwanzigConfig {" in schema
    assert "pub struct GeodeConfig {" in schema
    assert "pub fm_config: Option<GeodeFMConfig>," in schema
    assert "pub mz_config: Option<MoriZwanzigConfig>," in schema

    # Legacy 0002/0004 Sheaf, SGS, WGSL, and momentum symbols must be completely absent
    for forbidden in (
        "GEODE_NODE_SCALARS",
        "GEODE_EDGE_SCALARS",
        "GEODE_RG_GAIN_",
        "GEODE_SGS_",
        "GEODE_SPD_OUT_CHANNELS",
        "GEODE_COARSEST_REG_",
        "GEODE_FIBER_",
        "GEODE_EDGE_",
        "GPU_TENSOR_SLOTS",
        "geode_mlp.wgsl",
        "hidden_node",
        "hidden_edge",
        "use_true_sheaf",
        "GEODE_HYPER_LEN",
        "use_momentum_head",
        "OFF_EDGE_",
    ):
        assert forbidden not in schema

    # --check flag: exits 0 on exact match, non-zero with diff on mismatch or missing file
    ok, diff = check_rust_mirror(tmp_path)
    assert ok and diff == ""
    assert main(["--check", "--out-dir", str(tmp_path)]) == 0

    proc_ok = subprocess.run(
        [sys.executable, "-m", "geode.export_rust_mirror", "--check", "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0

    # Tamper with schema.rs -> must fail with unified diff
    schema_path.write_text(schema + "\n// drifted\n", encoding="utf-8")
    ok_bad, diff_bad = check_rust_mirror(tmp_path)
    assert not ok_bad and "drifted" in diff_bad
    assert main(["--check", "--out-dir", str(tmp_path)]) == 1

    # Missing schema.rs -> must fail
    missing_dir = tmp_path / "does_not_exist"
    ok_miss, diff_miss = check_rust_mirror(missing_dir)
    assert not ok_miss and "Missing" in diff_miss
    assert main(["--check", "--out-dir", str(missing_dir)]) == 1

    # Verify torch was never imported when running in a zero-torch environment
    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules


def _read_pyproject_license(pyproject_path: Path) -> str:
    text = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10 fallback without extra dependencies
        match = re.search(
            r'^\s*license\s*=\s*(?:\{\s*text\s*=\s*"([^"]+)"\s*\}|"([^"]+)")',
            text,
            re.MULTILINE,
        )
        assert match is not None, f"Could not find [project].license in {pyproject_path}"
        return match.group(1) or match.group(2)
    data = tomllib.loads(text)
    license_entry = data["project"]["license"]
    if isinstance(license_entry, dict):
        return str(license_entry["text"])
    return str(license_entry)


def test_pyproject_license_matches_spec() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert _read_pyproject_license(pyproject_path) == GEODE_NONCOMMERCIAL_LICENSE
    assert "Apache-2.0" not in pyproject_path.read_text(encoding="utf-8")
    license_file = REPO_ROOT / "LICENSE"
    assert license_file.is_file(), "root PolyForm-Noncommercial-1.0.0 LICENSE file missing"
    assert "PolyForm Noncommercial License 1.0.0" in license_file.read_text(encoding="utf-8")


def test_kerf_repo_dir_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KERF_REPO_DIR", str(tmp_path))
    expected_dir = tmp_path / KERF_SCHEMA_REL_DIR
    assert default_out_dir() == expected_dir

    # Missing schema under KERF_REPO_DIR must fail --check
    assert main(["--check"]) == 1

    # Export and --check without --out-dir must honor KERF_REPO_DIR
    assert main([]) == 0
    schema_path = expected_dir / "schema.rs"
    assert schema_path.is_file()
    assert main(["--check"]) == 0

    # Drift must fail --check
    schema_path.write_text(schema_path.read_text(encoding="utf-8") + "\n// drifted\n", encoding="utf-8")
    assert main(["--check"]) == 1


def test_sibling_industrial_kerf_rust_mirror_if_present() -> None:
    kerf_repo = os.environ.get("KERF_REPO_DIR", "").strip()
    if kerf_repo:
        out_dir = Path(kerf_repo) / KERF_SCHEMA_REL_DIR
        ok, diff = check_rust_mirror(out_dir)
        assert ok, diff
        assert main(["--check"]) == 0
        return

    sibling_dir = REPO_ROOT.parent / "industrial-kerf" / KERF_SCHEMA_REL_DIR
    if not (sibling_dir / "schema.rs").is_file():
        pytest.skip("sibling industrial-kerf checkout not present; set KERF_REPO_DIR to enforce")
    ok, diff = check_rust_mirror(sibling_dir)
    assert ok, diff
    assert main(["--check", "--out-dir", str(sibling_dir)]) == 0
