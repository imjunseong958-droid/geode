"""End-to-end tests for the unified GEODE 0006 Kaggle console CLI and bootstrapper."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

from geode.cli import cli_main
from geode.gmdl import verify_and_read_gmdl
from geode.kaggle import parse_tiers, run_kaggle
from geode.spec import GEODE_MODEL_VERSION, GEODE_MZ_TENSOR_NAMES

REPO = Path(__file__).resolve().parents[1]


def _load_bootstrap_module():
    spec = importlib.util.spec_from_file_location("geode_kaggle_run", REPO / "kaggle_run.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_tiers_formats() -> None:
    assert parse_tiers("small,medium") == (("small", 300), ("medium", 400))
    assert parse_tiers("small:50,large:120") == (("small", 50), ("large", 120))
    assert parse_tiers("small,large", steps_override=10) == (("small", 10), ("large", 10))
    with pytest.raises(ValueError, match="Unknown GEODE tier"):
        parse_tiers("giant")


def test_geode_kaggle_smoke_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    rc = cli_main(
        [
            "kaggle",
            "--preset",
            "smoke",
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--skip-tests",
        ]
    )
    assert rc == 0

    summary = json.loads((out_dir / "kaggle_summary.json").read_text(encoding="utf-8"))
    assert summary["repo"] == "geode"
    assert summary["preset"] == "smoke"
    assert "small" in summary["results"]["scaling"]
    assert summary["results"]["zeroshot"]["amortized"]["fm_evals"] == 1
    assert summary["results"]["contact"]["crossings"] == 0
    assert summary["results"]["mori_zwanzig"]["max_delta_h"] <= 1e-10

    pure_gmdl = Path(summary["artifacts"]["pure_fm_mz_gmdl"])
    assert pure_gmdl.is_file()
    manifest, tensors, _ = verify_and_read_gmdl(pure_gmdl)
    assert manifest["version"] == GEODE_MODEL_VERSION
    assert manifest["metadata"]["has_fm"] == "1"
    assert manifest["metadata"]["has_mz"] == "1"
    assert sorted(k for k in tensors if k.startswith("mz.")) == sorted(GEODE_MZ_TENSOR_NAMES)


def test_geode_kaggle_dry_run_and_bootstrap_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    summary = run_kaggle(
        preset="smoke",
        out_dir=tmp_path / "dry",
        device="cpu",
        dry_run=True,
    )
    assert summary["repo"] == "geode"
    assert summary["dry_run"] is True
    assert not (tmp_path / "dry" / "geode0006_pure_fm_mz.gmdl").exists()

    boot = _load_bootstrap_module()
    assert boot.REPO_NAME == "geode"
    assert boot.RUNNER_MODULE == "geode.kaggle"
    monkeypatch.setattr(sys, "argv", ["ipykernel_launcher.py", "-f", "/tmp/kernel.json"])
    assert boot._default_argv(None) == []
    assert boot.main(["--bootstrap-help"]) == 0
    assert not list((REPO / "notebooks").glob("*.ipynb"))
