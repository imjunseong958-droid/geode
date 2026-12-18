"""Bit-exact .kmdl v2 binary capsule exporter/verifier matching Industrial Kerf (kerf-oracle).

Binary layout (little-endian, byte-for-byte compatible with kerf-oracle/src/capsule/mod.rs):
    [0..8]               magic = b"KMDL\\x02\\x00\\x00\\x00"
    [8..12]              manifest_len (u32 LE)
    [12..16]             reserved flags = 0 (u32 LE)
    [16..48]             SHA-256 over (KMDL_MAGIC || u64_le(manifest_len) || manifest_json
                                       || u64_le(slab_len) || tensor_slab)
    [48..48+m_len]       canonical UTF-8 JSON ModelManifest
    [..slab_start]       zero padding up to 64-byte boundary
    [slab_start..]       64-byte-aligned contiguous tensor slab (F16 or F32)
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

from geode.model import GeodeSolver

KMDL_MAGIC = b"KMDL\x02\x00\x00\x00"
KMDL_ALIGNMENT = 64
HEADER_BYTES = 48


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


def export_geode_to_kmdl(
    solver: GeodeSolver,
    out_path: str | Path,
    model_id: str = "kerf.geode.core.v3",
    version: str = "0.3.0",
    dtype: str = "f16",
) -> dict[str, Any]:
    """Export trained GEODE weights to a verified, 64-byte-aligned .kmdl v2 binary capsule."""
    if dtype not in ("f16", "f32"):
        raise ValueError(f"Unsupported kmdl dtype '{dtype}', expected 'f16' or 'f32'")

    np_dtype = np.float16 if dtype == "f16" else np.float32
    kmdl_dtype = "f16" if dtype == "f16" else "f32"

    slab = bytearray()
    tensor_specs: list[dict[str, Any]] = []

    def append_tensor(name: str, arr: np.ndarray, t_dtype_label: str) -> None:
        raw = np.ascontiguousarray(arr).tobytes()
        offset = _align_up(len(slab), KMDL_ALIGNMENT)
        if offset > len(slab):
            slab.extend(b"\x00" * (offset - len(slab)))
        slab.extend(raw)
        tensor_specs.append(
            {
                "name": name,
                "dtype": t_dtype_label,
                "shape": [int(d) for d in arr.shape],
                "byte_offset": offset,
                "byte_len": len(raw),
            }
        )

    # Pack all trainable GEODE parameter tensors
    for name, param in solver.named_parameters():
        arr = param.detach().cpu().numpy().astype(np_dtype)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Parameter '{name}' contains non-finite values")
        append_tensor(name, arr, kmdl_dtype)

    # Pack architectural hyperparameters into a compact f32 tensor for zero-Python loading
    cfg = solver.cfg
    hyper = np.array(
        [
            float(cfg.hidden_node),
            float(cfg.hidden_edge),
            float(cfg.mem_dim),
            float(cfg.num_levels),
            float(cfg.spd_floor),
            float(cfg.edge_gain_max),
            float(cfg.momentum_max_ratio),
            1.0 if cfg.use_anisotropic_edge else 0.0,
            float(cfg.coarse_poly_order),
            1.0 if cfg.use_phi_gating else 0.0,
        ],
        dtype=np.float32,
    )
    append_tensor("geode_hyper", hyper, "f32")

    # Pad final slab to 64-byte boundary for clean GPU buffer alignment
    final_len = _align_up(len(slab), KMDL_ALIGNMENT)
    if final_len > len(slab):
        slab.extend(b"\x00" * (final_len - len(slab)))
    slab_bytes = bytes(slab)

    manifest = {
        "model_id": model_id,
        "version": version,
        "slot": "variational_step",
        "architecture": "geode_v3",
        "schema": {
            "inputs": [
                {"name": "g_phys", "dtype": "f32", "dims": [-1, 3]},
                {"name": "D_phys", "dtype": "f32", "dims": [-1, 3, 3]},
            ],
            "outputs": [
                {"name": "dq_phys", "dtype": "f32", "dims": [-1, 3]},
            ],
        },
        "tensors": tensor_specs,
        "estimated_step_us": 80 if cfg.hidden_node <= 64 else 160,
        "max_storage_buffers": 5,
        "metadata": {
            "family": "GEODE",
            "params": str(solver.num_parameters()),
            "weight_dtype": dtype,
            "equivariance": "O(3)/SO(3)-Weyl-SPD",
        },
    }
    manifest_json = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode("utf-8")
    digest = _compute_kmdl_sha256(manifest_json, slab_bytes)

    header = bytearray()
    header.extend(KMDL_MAGIC)
    header.extend(struct.pack("<I", len(manifest_json)))
    header.extend(struct.pack("<I", 0))
    header.extend(digest)
    assert len(header) == HEADER_BYTES

    body_end = HEADER_BYTES + len(manifest_json)
    slab_start = _align_up(body_end, KMDL_ALIGNMENT)
    pad = b"\x00" * (slab_start - body_end)
    blob = bytes(header) + manifest_json + pad + slab_bytes

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)

    return {
        "path": str(out_path),
        "total_bytes": len(blob),
        "slab_bytes": len(slab_bytes),
        "sha256": digest.hex(),
        "tensors": len(tensor_specs),
        "dtype": dtype,
    }


def verify_and_read_kmdl(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray], str]:
    """Read and cryptographically verify a .kmdl v2 capsule, returning (manifest, tensors, sha256)."""
    raw = Path(path).read_bytes()
    if len(raw) < HEADER_BYTES or raw[:8] != KMDL_MAGIC:
        raise ValueError("Invalid .kmdl v2 header or magic")
    m_len = struct.unpack("<I", raw[8:12])[0]
    expected_sha = raw[16:48]
    m_end = HEADER_BYTES + m_len
    slab_start = _align_up(m_end, KMDL_ALIGNMENT)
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
        if off % KMDL_ALIGNMENT != 0:
            raise ValueError(f"Tensor '{spec['name']}' offset {off} not 64-byte aligned")
        np_dt = dtype_map[str(spec["dtype"]).lower()]
        arr = np.frombuffer(slab[off : off + blen], dtype=np_dt).reshape(spec["shape"]).copy()
        tensors[spec["name"]] = arr
    return manifest, tensors, actual_sha.hex()
