"""Bit-exact .kmdl v2 binary capsule exporter/verifier matching Industrial Kerf (`kerf-kmdl`).

Binary layout (little-endian, byte-for-byte compatible with `crates/core/kerf-kmdl/src/lib.rs`):
    [0..8]               magic = b"KMDL\\x02\\x00\\x00\\x00"
    [8..12]              manifest_len (u32 LE)
    [12..16]             reserved flags = 0 (u32 LE)
    [16..48]             SHA-256 over (KMDL_MAGIC || u64_le(manifest_len) || manifest_json
                                       || u64_le(slab_len) || tensor_slab)
    [48..48+m_len]       canonical UTF-8 JSON KmdlManifest (with typed `config`)
    [..slab_start]       zero padding up to 64-byte boundary
    [slab_start..]       64-byte-aligned contiguous tensor slab (F16 or F32)

GEODE 0006 Wire Contract:
    - Single active revision `version = "0006"` (`GEODE_MODEL_GENERATION = 6`), JSON `manifest.config`.
    - Supports pure `0006` capsules (`solver=None`, `has_sheaf="0"`) carrying `fm.*` (Transolver-3
      Physics-Token Smoothed Deflation) and/or `mz.*` (fixed-shape topology-agnostic Mori-Zwanzig
      GENERIC passive closure), as well as hybrid capsules with optional Sheaf V-cycle weights.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any, Optional

import numpy as np

from geode.spec import (
    GEODE_AXIOM_COUNT,
    GEODE_EDGE_SCALARS,
    GEODE_FM_NODE_FEATURES,
    GEODE_MODEL_FAMILY,
    GEODE_MODEL_VERSION,
    GEODE_MZ_TENSOR_NAMES,
    GEODE_NODE_SCALARS,
    GEODE_NONCOMMERCIAL_LICENSE,
    GEODE_SGS_SCALARS,
    GeodeConfig,
    GeodeFMConfig,
    MoriZwanzigConfig,
)

KMDL_MAGIC = b"KMDL\x02\x00\x00\x00"
KMDL_ALIGNMENT = 64
HEADER_BYTES = 48

_DISPOSED_STAGE1_PREFIXES: tuple[str, ...] = ("mom_enc.", "mom_head.", "mem_gate.", "mem_cand.")
_CANONICAL_MZ_LOCAL_NAMES: tuple[str, ...] = tuple(n.removeprefix("mz.") for n in GEODE_MZ_TENSOR_NAMES)


def _align_up(value: int, align: int = KMDL_ALIGNMENT) -> int:
    rem = value % align
    return value if rem == 0 else value + (align - rem)


def _compute_kmdl_sha256(manifest_json: bytes, tensor_slab: bytes) -> bytes:
    h = hashlib.sha256()
    h.update(KMDL_MAGIC)
    h.update(struct.pack("<Q", len(manifest_json)))
    h.update(manifest_json)
    h.update(struct.pack("<Q", len(tensor_slab)))
    h.update(tensor_slab)
    return h.digest()


def write_kmdl(out_path: str | Path, manifest: dict[str, Any], tensors: dict[str, np.ndarray]) -> dict[str, Any]:
    """Write a .kmdl v2 capsule of `tensors` under a `manifest`, recording 64-byte-aligned offsets."""
    slab, specs = bytearray(), []
    for name, arr in tensors.items():
        if arr.dtype not in (np.float16, np.float32):
            raise ValueError(f"Tensor '{name}' is {arr.dtype}; a capsule holds float16 or float32")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Parameter '{name}' contains non-finite values")
        raw = np.ascontiguousarray(arr).tobytes()
        slab.extend(b"\x00" * (_align_up(len(slab)) - len(slab)))
        label = "f16" if arr.dtype == np.float16 else "f32"
        specs.append(
            {
                "name": name,
                "dtype": label,
                "shape": [int(d) for d in arr.shape],
                "byte_offset": len(slab),
                "byte_len": len(raw),
            }
        )
        slab.extend(raw)
    slab.extend(b"\x00" * (_align_up(len(slab)) - len(slab)))
    slab_bytes = bytes(slab)
    manifest_json = json.dumps(manifest | {"tensors": specs}, separators=(",", ":"), sort_keys=True).encode("utf-8")
    digest = _compute_kmdl_sha256(manifest_json, slab_bytes)
    body = KMDL_MAGIC + struct.pack("<II", len(manifest_json), 0) + digest + manifest_json
    blob = body + b"\x00" * (_align_up(len(body)) - len(body)) + slab_bytes
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    return {
        "path": str(out_path),
        "total_bytes": len(blob),
        "slab_bytes": len(slab_bytes),
        "sha256": digest.hex(),
        "tensors": len(specs),
    }


def export_geode_to_kmdl(
    solver: Optional[Any],
    out_path: str | Path,
    model_id: str = "kerf.geode",
    version: str = GEODE_MODEL_VERSION,
    dtype: str = "f16",
    fm_model: Optional[Any] = None,
    mz_model: Optional[Any] = None,
) -> dict[str, Any]:
    """Export GEODE 0006 weights (`fm.*`, `mz.*`, and optional Sheaf V-cycle) to `.kmdl` v2.

    For pure GEODE 0006 capsules pass `solver=None` together with `fm_model` and/or `mz_model`,
    which sets `metadata.has_sheaf = "0"` and emits zero legacy Sheaf tensors.
    """
    if dtype not in ("f16", "f32"):
        raise ValueError(f"Unsupported kmdl dtype '{dtype}', expected 'f16' or 'f32'")
    if solver is None and fm_model is None and mz_model is None:
        raise ValueError("export_geode_to_kmdl requires at least one of solver, fm_model, or mz_model")

    np_dtype = np.float16 if dtype == "f16" else np.float32
    tensors: dict[str, np.ndarray] = {}

    cfg: GeodeConfig = solver.cfg if solver is not None else GeodeConfig.nano()
    if solver is not None:
        for name, param in solver.named_parameters():
            if name.startswith(_DISPOSED_STAGE1_PREFIXES):
                continue
            tensors[name] = param.detach().cpu().numpy().astype(np_dtype)

    fm_cfg: Optional[GeodeFMConfig] = getattr(fm_model, "cfg", None) if fm_model is not None else cfg.fm_config
    if fm_model is not None:
        for name, param in fm_model.named_parameters():
            tensors[f"fm.{name}"] = param.detach().cpu().numpy().astype(np_dtype)

    mz_cfg: Optional[MoriZwanzigConfig] = getattr(mz_model, "cfg", None) if mz_model is not None else cfg.mz_config
    if mz_model is not None:
        if hasattr(mz_model, "canonical_tensors"):
            mz_items = mz_model.canonical_tensors().items()
        else:
            named = dict(mz_model.named_parameters())
            mz_items = [(k, named[k]) for k in _CANONICAL_MZ_LOCAL_NAMES if k in named]
            if len(mz_items) != len(_CANONICAL_MZ_LOCAL_NAMES):
                missing = [k for k in _CANONICAL_MZ_LOCAL_NAMES if k not in named]
                raise ValueError(f"mz_model is missing canonical GEODE 0006 tensors: {missing}")
        for name, param in mz_items:
            key = name if name.startswith("mz.") else f"mz.{name}"
            tensors[key] = param.detach().cpu().numpy().astype(np_dtype)

    cfg_dict = cfg.to_manifest_dict()
    cfg_dict["fm_config"] = fm_cfg.to_manifest_dict() if fm_cfg is not None else None
    cfg_dict["mz_config"] = mz_cfg.to_manifest_dict() if mz_cfg is not None else None

    total_params = sum(int(arr.size) for arr in tensors.values())
    manifest = {
        "model_id": model_id,
        "version": version,
        "family": GEODE_MODEL_FAMILY,
        "slot": "variational_step",
        "architecture": GEODE_MODEL_FAMILY,
        "config": cfg_dict,
        "schema": {
            "inputs": [
                {"name": "g_phys", "dtype": "f32", "dims": [-1, 3]},
                {"name": "D_phys", "dtype": "f32", "dims": [-1, 3, 3]},
            ],
            "outputs": [
                {"name": "dq_phys", "dtype": "f32", "dims": [-1, 3]},
            ],
        },
        "estimated_step_us": 55 if cfg.hidden_node <= 48 else (85 if cfg.hidden_node <= 64 else 150),
        "max_storage_buffers": 6,
        "metadata": {
            "family": "GEODE",
            "generation": version,
            "license": GEODE_NONCOMMERCIAL_LICENSE,
            "domain_partition": "5+2 (ZeroModel Exterior-GENERIC + GEODE-FM + GLINT-Physics)",
            "params": str(total_params),
            "weight_dtype": dtype,
            "node_scalars": str(GEODE_NODE_SCALARS),
            "edge_scalars": str(GEODE_EDGE_SCALARS),
            "sgs_scalars": str(GEODE_SGS_SCALARS),
            "fm_node_features": str(GEODE_FM_NODE_FEATURES),
            "axiom_count": str(GEODE_AXIOM_COUNT),
            "has_sheaf": str(int(solver is not None)),
            "has_fm": str(int(fm_model is not None)),
            "has_mz": str(int(mz_model is not None)),
            "equivariance": "Dimensionless-Scale-Invariant BNN-SPD-SmoothedDeflation + MoriZwanzig-GENERIC",
        },
    }
    return write_kmdl(out_path, manifest, tensors) | {"dtype": dtype}


def verify_and_read_kmdl(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray], str]:
    """Read and cryptographically verify a .kmdl v2 capsule, returning (manifest, tensors, sha256)."""
    raw = Path(path).read_bytes()
    if len(raw) < HEADER_BYTES or raw[:8] != KMDL_MAGIC:
        raise ValueError("Invalid .kmdl v2 header or magic")
    m_len = struct.unpack("<I", raw[8:12])[0]
    expected_sha = raw[16:48]
    m_end = HEADER_BYTES + m_len
    slab_start = _align_up(m_end, KMDL_ALIGNMENT)
    if m_end > len(raw) or slab_start > len(raw):
        raise ValueError("Truncated .kmdl v2 manifest or slab header")
    manifest_json = raw[HEADER_BYTES:m_end]
    slab = raw[slab_start:]
    actual_sha = _compute_kmdl_sha256(manifest_json, slab)
    if actual_sha != expected_sha:
        raise ValueError("SHA-256 digest mismatch in .kmdl capsule")

    manifest = json.loads(manifest_json.decode("utf-8"))
    tensors: dict[str, np.ndarray] = {}
    dtype_map = {"f16": np.float16, "f32": np.float32, "i32": np.int32, "u32": np.uint32}
    for spec in manifest["tensors"]:
        off = int(spec["byte_offset"])
        blen = int(spec["byte_len"])
        if off < 0 or blen < 0 or off + blen > len(slab):
            raise ValueError(
                f"Tensor '{spec['name']}' slice [{off}:{off + blen}] out of slab bounds ({len(slab)})"
            )
        if off % KMDL_ALIGNMENT != 0:
            raise ValueError(f"Tensor '{spec['name']}' offset {off} not 64-byte aligned")
        dt_key = str(spec["dtype"]).lower()
        if dt_key not in dtype_map:
            raise ValueError(f"Tensor '{spec['name']}' has unsupported dtype '{spec['dtype']}'")
        np_dt = dtype_map[dt_key]
        expected_elems = int(np.prod(spec["shape"])) if spec["shape"] else 1
        if blen != expected_elems * np.dtype(np_dt).itemsize:
            raise ValueError(
                f"Tensor '{spec['name']}' byte_len {blen} does not match shape {spec['shape']} ({dt_key})"
            )
        arr = np.frombuffer(slab[off : off + blen], dtype=np_dt).reshape(spec["shape"]).copy()
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise ValueError(f"Tensor '{spec['name']}' contains non-finite values")
        tensors[spec["name"]] = arr
    return manifest, tensors, actual_sha.hex()
