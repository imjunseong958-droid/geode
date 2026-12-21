"""Bit-exact .kmdl v2 binary capsule exporter/verifier matching Industrial Kerf (`kerf-kmdl`).

Binary layout (little-endian, byte-for-byte compatible with `crates/core/kerf-kmdl/src/lib.rs`):
    [0..8]               magic = b"KMDL\\x02\\x00\\x00\\x00"
    [8..12]              manifest_len (u32 LE)
    [12..16]             reserved flags = 0 (u32 LE)
    [16..48]             SHA-256 over (KMDL_MAGIC || u64_le(manifest_len) || manifest_json
                                       || u64_le(slab_len) || tensor_slab)
    [48..48+m_len]       canonical UTF-8 JSON KmdlManifest (with free-form `config`)
    [..slab_start]       zero padding up to 64-byte boundary
    [slab_start..]       64-byte-aligned contiguous tensor slab (F16 or F32)

Model-Centric Compatibility Policy:
    This exporter follows `geode`'s evolving model architecture first. Whenever GEODE introduces
    new tensors, feature dimensions, heads, or a new major generation, update Industrial Kerf's
    `kerf-geode` / `kerf-kmdl` / `kerf-sim` consumers forward to match — never hold GEODE back
    to preserve legacy `.kmdl` compatibility.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

from geode.model import GeodeSolver
from geode.spec import (
    GEODE_EDGE_SCALARS,
    GEODE_HYPER_LEN,
    GEODE_MODEL_GENERATION,
    GEODE_MODEL_VERSION,
    GEODE_MOM_SCALARS,
    GEODE_NODE_SCALARS,
    GEODE_NONCOMMERCIAL_LICENSE,
    GEODE_SGS_SCALARS,
)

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
    model_id: str = "kerf.geode",
    version: str = GEODE_MODEL_VERSION,
    dtype: str = "f16",
) -> dict[str, Any]:
    """Export trained GEODE 0002 weights to a verified, 64-byte-aligned .kmdl v2 binary capsule."""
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

    for name, param in solver.named_parameters():
        arr = param.detach().cpu().numpy().astype(np_dtype)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Parameter '{name}' contains non-finite values")
        append_tensor(name, arr, kmdl_dtype)

    # Pack full GEODE 0002 architectural hyperparameters into a compact 32-float f32 tensor
    # (prefix-compatible with GEODE 1.x [0..10], 2.0 [10..18], 3.0 [18..26], + Tracks 11-15 [26..32]).
    cfg = solver.cfg
    hyper = np.array(
        [
            float(cfg.hidden_node),
            float(cfg.hidden_edge),
            float(cfg.mem_dim if cfg.use_scalar_memory else 0),
            float(cfg.num_levels),
            float(cfg.spd_floor),
            float(cfg.edge_gain_max),
            float(cfg.momentum_max_ratio),
            1.0 if cfg.use_anisotropic_edge else 0.0,
            float(cfg.coarse_poly_order),
            1.0 if cfg.use_phi_gating else 0.0,
            # GEODE 2.0 extensions [10..18]
            1.0 if cfg.use_6dof_coarse else 0.0,
            1.0 if cfg.use_true_sheaf else 0.0,
            1.0 if cfg.use_smoothed_prolongation else 0.0,
            float(cfg.prol_gain_max),
            1.0 if cfg.use_momentum_head else 0.0,
            1.0 if cfg.use_sgs_flux_head else 0.0,
            float(GEODE_NODE_SCALARS),
            float(GEODE_EDGE_SCALARS),
            # GEODE 3.0 extensions [18..26] (Tracks 7-10)
            1.0 if cfg.use_native_6dof_gauge else 0.0,
            1.0 if cfg.use_anisotropic_rot_weight else 0.0,
            1.0 if cfg.adaptive_levels else 0.0,
            1.0 if cfg.use_continuous_rg_gain else 0.0,
            1.0 if cfg.use_metriplectic_sgs else 0.0,
            float(cfg.max_levels),
            float(cfg.min_coarse_nodes),
            float(cfg.sgs_rev_max_angle),
            # Tracks 11-15 extensions [26..32] (GEODE 0002)
            float(cfg.omega_max),
            1.0 if cfg.use_aniso_tensor_sheaf else 0.0,
            1.0 if cfg.use_galerkin_coarse else 0.0,
            1.0 if cfg.use_multiplicative_vcycle else 0.0,
            1.0 if cfg.use_coarsest_direct_solve else 0.0,
            1.0 if cfg.use_residual_free_spd else 0.0,
        ],
        dtype=np.float32,
    )
    assert int(hyper.shape[0]) == GEODE_HYPER_LEN
    append_tensor("geode_hyper", hyper, "f32")

    final_len = _align_up(len(slab), KMDL_ALIGNMENT)
    if final_len > len(slab):
        slab.extend(b"\x00" * (final_len - len(slab)))
    slab_bytes = bytes(slab)

    manifest = {
        "model_id": model_id,
        "version": version,
        "family": "geode",
        "slot": "variational_step",
        "architecture": "geode",
        "config": cfg.to_manifest_dict(),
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
        "estimated_step_us": 55 if cfg.hidden_node <= 48 else (85 if cfg.hidden_node <= 64 else 150),
        "max_storage_buffers": 6,
        "metadata": {
            "family": "GEODE",
            "generation": GEODE_MODEL_VERSION,
            "license": GEODE_NONCOMMERCIAL_LICENSE,
            "domain_partition": "2-domain (ZeroModel + GEODE)",
            "params": str(solver.num_parameters()),
            "weight_dtype": dtype,
            "node_scalars": str(GEODE_NODE_SCALARS),
            "edge_scalars": str(GEODE_EDGE_SCALARS),
            "mom_scalars": str(GEODE_MOM_SCALARS),
            "sgs_scalars": str(GEODE_SGS_SCALARS),
            "equivariance": "Residual-Free Parity-Graded O(3)/SE(3)-AndersonDuffin-Galerkin-VCycle-Metriplectic-SPD",
            "features": (
                f"aniso_sheaf={int(cfg.use_aniso_tensor_sheaf)},galerkin={int(cfg.use_galerkin_coarse)},"
                f"vcycle={int(cfg.use_multiplicative_vcycle)},coarsest_chol={int(cfg.use_coarsest_direct_solve)},"
                f"res_free={int(cfg.use_residual_free_spd)},native6dof={int(cfg.use_native_6dof_gauge)},"
                f"wrot={int(cfg.use_anisotropic_rot_weight)},rg={int(cfg.adaptive_levels)},"
                f"rgmlp={int(cfg.use_continuous_rg_gain)},schur=1,metriplectic={int(cfg.use_metriplectic_sgs)},"
                f"gamblet={int(cfg.use_smoothed_prolongation)},sgs={int(cfg.use_sgs_flux_head)},"
                f"radiative_aniso=1,acoustic_flux=1,clumping=1"
            ),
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
