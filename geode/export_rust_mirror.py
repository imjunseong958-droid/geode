"""Generate Industrial Kerf's Rust schema (`schema.rs`) and WGSL kernels (`geode_mlp.wgsl`).

Model-Centric Staging (Futamura 1st Projection):
    `geode.spec` is the architectural source of truth for GEODE 0006. Running:

        python3 -m geode.export_rust_mirror --out-dir ../industrial-kerf/crates/compute/kerf-geode/src/generated

    regenerates both `schema.rs` and `geode_mlp.wgsl` with identical dimensions, canonical 8-axiom
    bitmask constants, serde-backed `GeodeConfig` / `GeodeFMConfig` / `MoriZwanzigConfig`, and
    named GPU weight-slab slot offsets (`OFF_*`) — eliminating manual 3-way synchronization between
    Python, Rust CPU, and WGSL GPU.
"""

from __future__ import annotations

import argparse
from pathlib import Path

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
    EDGE_BENDING,
    EDGE_CONTACT,
    EDGE_COUPLING,
    EDGE_ELASTIC,
    EDGE_FSI_COUPLE,
    EDGE_RADIATIVE_ANISO,
    EDGE_SCALAR_FLUX,
    EDGE_TIMOSHENKO_6DOF,
    FIBER_DEFORMABLE,
    FIBER_RIGID_6DOF,
    FIBER_RIGID_ANG,
    FIBER_RIGID_LIN,
    FIBER_ROD_FRAME,
    FIBER_SCALAR_FIELD,
    GEODE_AXIOM_COUNT,
    GEODE_COARSEST_REG_FLOOR,
    GEODE_COARSEST_REG_SPAN,
    GEODE_EDGE_OUT_CHANNELS,
    GEODE_EDGE_SCALARS,
    GEODE_FM_NODE_FEATURES,
    GEODE_MODEL_FAMILY,
    GEODE_MODEL_GENERATION,
    GEODE_MODEL_VERSION,
    GEODE_NODE_SCALARS,
    GEODE_NONCOMMERCIAL_LICENSE,
    GEODE_RG_GAIN_DELTA_MAX,
    GEODE_RG_GAIN_HIDDEN,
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
)


def _rust_val(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        s = repr(v)
        return s if ("." in s or "e" in s or "E" in s) else f"{s}.0"
    return str(v)


def _fm_preset_body(cfg: GeodeFMConfig, indent: str = "        ") -> str:
    return (
        f"{indent}Self {{\n"
        f"{indent}    in_features: {cfg.in_features},\n"
        f"{indent}    d_model: {cfg.d_model},\n"
        f"{indent}    num_layers: {cfg.num_layers},\n"
        f"{indent}    num_heads: {cfg.num_heads},\n"
        f"{indent}    num_tokens: {cfg.num_tokens},\n"
        f"{indent}    rank: {cfg.rank},\n"
        f"{indent}    smooth_steps: {cfg.smooth_steps},\n"
        f"{indent}    smooth_omega: {_rust_val(cfg.smooth_omega)},\n"
        f"{indent}    tile_size: {cfg.tile_size},\n"
        f"{indent}    grassmann_drift_tol: {_rust_val(cfg.grassmann_drift_tol)},\n"
        f"{indent}    use_hodge_aux: {_rust_val(cfg.use_hodge_aux)},\n"
        f"{indent}    use_warm_start: {_rust_val(cfg.use_warm_start)},\n"
        f"{indent}}}"
    )


def _mz_preset_body(cfg: MoriZwanzigConfig, indent: str = "        ") -> str:
    return (
        f"{indent}Self {{\n"
        f"{indent}    state_dim: {cfg.state_dim},\n"
        f"{indent}    internal_dim: {cfg.internal_dim},\n"
        f"{indent}    hidden_dim: {cfg.hidden_dim},\n"
        f"{indent}    two_hop: {_rust_val(cfg.two_hop)},\n"
        f"{indent}    spd_floor: {_rust_val(cfg.spd_floor)},\n"
        f"{indent}    dissipative_floor: {_rust_val(cfg.dissipative_floor)},\n"
        f"{indent}}}"
    )


def render_rust_schema() -> str:
    """Render `crates/compute/kerf-geode/src/generated/schema.rs` for GEODE 0006."""
    d = GeodeConfig.core()
    nano = GeodeConfig.nano()
    spd = GeodeConfig.spd_core()
    pro = GeodeConfig.pro()
    fm_s = GeodeFMConfig.small()
    fm_m = GeodeFMConfig.medium()
    fm_l = GeodeFMConfig.large()
    mz_d = MoriZwanzigConfig.default_closure()

    slot_entries = [
        (f'    ("{tensor}", {_rust_val(opt)}),', f"// [{idx}] {name}")
        for idx, (name, tensor, opt) in enumerate(GPU_TENSOR_SLOTS)
    ]
    col_w = max(len(lhs) for lhs, _ in slot_entries)
    slot_table = "\n".join(f"{lhs:<{col_w}} {rhs}" for lhs, rhs in slot_entries)

    def preset_body(cfg: GeodeConfig, fm_expr: str = "None", mz_expr: str = "None") -> str:
        return (
            f"        Self {{\n"
            f"            hidden_node: {cfg.hidden_node},\n"
            f"            hidden_edge: {cfg.hidden_edge},\n"
            f"            num_levels: {cfg.num_levels},\n"
            f"            max_levels: {cfg.max_levels},\n"
            f"            min_coarse_nodes: {cfg.min_coarse_nodes},\n"
            f"            coarse_poly_order: {cfg.coarse_poly_order},\n"
            f"            spd_floor: {_rust_val(cfg.spd_floor)},\n"
            f"            edge_gain_max: {_rust_val(cfg.edge_gain_max)},\n"
            f"            prol_gain_max: {_rust_val(cfg.prol_gain_max)},\n"
            f"            sgs_rev_max_angle: {_rust_val(cfg.sgs_rev_max_angle)},\n"
            f"            omega_max: {_rust_val(cfg.omega_max)},\n"
            f"            use_multigrid: {_rust_val(cfg.use_multigrid)},\n"
            f"            use_6dof_coarse: {_rust_val(cfg.use_6dof_coarse)},\n"
            f"            use_true_sheaf: {_rust_val(cfg.use_true_sheaf)},\n"
            f"            use_smoothed_prolongation: {_rust_val(cfg.use_smoothed_prolongation)},\n"
            f"            use_phi_gating: {_rust_val(cfg.use_phi_gating)},\n"
            f"            use_anisotropic_edge: {_rust_val(cfg.use_anisotropic_edge)},\n"
            f"            use_rank_spd_basis: {_rust_val(cfg.use_rank_spd_basis)},\n"
            f"            use_sgs_flux_head: {_rust_val(cfg.use_sgs_flux_head)},\n"
            f"            use_native_6dof_gauge: {_rust_val(cfg.use_native_6dof_gauge)},\n"
            f"            use_anisotropic_rot_weight: {_rust_val(cfg.use_anisotropic_rot_weight)},\n"
            f"            adaptive_levels: {_rust_val(cfg.adaptive_levels)},\n"
            f"            use_continuous_rg_gain: {_rust_val(cfg.use_continuous_rg_gain)},\n"
            f"            use_metriplectic_sgs: {_rust_val(cfg.use_metriplectic_sgs)},\n"
            f"            use_aniso_tensor_sheaf: {_rust_val(cfg.use_aniso_tensor_sheaf)},\n"
            f"            use_galerkin_coarse: {_rust_val(cfg.use_galerkin_coarse)},\n"
            f"            use_multiplicative_vcycle: {_rust_val(cfg.use_multiplicative_vcycle)},\n"
            f"            use_coarsest_direct_solve: {_rust_val(cfg.use_coarsest_direct_solve)},\n"
            f"            use_residual_free_spd: {_rust_val(cfg.use_residual_free_spd)},\n"
            f"            fm_config: {fm_expr},\n"
            f"            mz_config: {mz_expr},\n"
            f"        }}"
        )

    return f"""// @generated by `python3 -m geode.export_rust_mirror` from `geode/spec.py` (GEODE {GEODE_MODEL_VERSION}).
// Do not edit offsets or feature widths by hand; update `geode/spec.py` and regenerate.

use serde::{{Deserialize, Serialize}};

pub const GEODE_MODEL_FAMILY: &str = "{GEODE_MODEL_FAMILY}";
pub const GEODE_MODEL_GENERATION: u32 = {GEODE_MODEL_GENERATION};
pub const GEODE_MODEL_VERSION: &str = "{GEODE_MODEL_VERSION}";
pub const GEODE_NONCOMMERCIAL_LICENSE: &str = "{GEODE_NONCOMMERCIAL_LICENSE}";

// Canonical 8-Axiom u16 bitmask (bitwise OR for coupled Dirac-port multiphysics).
pub const GEODE_AXIOM_TRANSPORT: u16 = 0x{AXIOM_TRANSPORT:04X};
pub const GEODE_AXIOM_DIFFUSION: u16 = 0x{AXIOM_DIFFUSION:04X};
pub const GEODE_AXIOM_POISSON: u16 = 0x{AXIOM_POISSON:04X};
pub const GEODE_AXIOM_WAVE: u16 = 0x{AXIOM_WAVE:04X};
pub const GEODE_AXIOM_ELASTICITY: u16 = 0x{AXIOM_ELASTICITY:04X};
pub const GEODE_AXIOM_STOKES: u16 = 0x{AXIOM_STOKES:04X};
pub const GEODE_AXIOM_MAXWELL: u16 = 0x{AXIOM_MAXWELL:04X};
pub const GEODE_AXIOM_REACTION: u16 = 0x{AXIOM_REACTION:04X};
pub const GEODE_AXIOM_COUNT: usize = {GEODE_AXIOM_COUNT};
pub const GEODE_FM_NODE_FEATURES: usize = {GEODE_FM_NODE_FEATURES};

pub const GEODE_NODE_SCALARS: usize = {GEODE_NODE_SCALARS};
pub const GEODE_EDGE_SCALARS: usize = {GEODE_EDGE_SCALARS};
pub const GEODE_RG_GAIN_SCALARS: usize = {GEODE_RG_GAIN_SCALARS};
pub const GEODE_SGS_SCALARS: usize = {GEODE_SGS_SCALARS};

pub const GEODE_EDGE_OUT_CHANNELS: usize = {GEODE_EDGE_OUT_CHANNELS};
pub const GEODE_SPD_OUT_CHANNELS: usize = {GEODE_SPD_OUT_CHANNELS};
pub const GEODE_SGS_OUT_CHANNELS: usize = {GEODE_SGS_OUT_CHANNELS};
pub const GEODE_RG_GAIN_HIDDEN: usize = {GEODE_RG_GAIN_HIDDEN};

pub const GEODE_RG_GAIN_DELTA_MAX: f32 = {_rust_val(GEODE_RG_GAIN_DELTA_MAX)};
pub const GEODE_SCALE_DELTA_MAX: f32 = {_rust_val(GEODE_SCALE_DELTA_MAX)};
pub const GEODE_COARSEST_REG_FLOOR: f64 = {_rust_val(GEODE_COARSEST_REG_FLOOR)};
pub const GEODE_COARSEST_REG_SPAN: f64 = {_rust_val(GEODE_COARSEST_REG_SPAN)};
pub const GEODE_SGS_CLUMPING_MAX: f32 = {_rust_val(GEODE_SGS_CLUMPING_MAX)};

pub const GEODE_FIBER_DEFORMABLE: u8 = {FIBER_DEFORMABLE};
pub const GEODE_FIBER_RIGID_LINEAR: u8 = {FIBER_RIGID_LIN};
pub const GEODE_FIBER_RIGID_ANGULAR: u8 = {FIBER_RIGID_ANG};
pub const GEODE_FIBER_COSSERAT_ROD: u8 = {FIBER_ROD_FRAME};
pub const GEODE_FIBER_SCALAR_FIELD: u8 = {FIBER_SCALAR_FIELD};
pub const GEODE_FIBER_RIGID_6DOF: u8 = {FIBER_RIGID_6DOF};

pub const GEODE_EDGE_ELASTIC: u8 = {EDGE_ELASTIC};
pub const GEODE_EDGE_BENDING: u8 = {EDGE_BENDING};
pub const GEODE_EDGE_CONTACT: u8 = {EDGE_CONTACT};
pub const GEODE_EDGE_COUPLING: u8 = {EDGE_COUPLING};
pub const GEODE_EDGE_SCALAR_FLUX: u8 = {EDGE_SCALAR_FLUX};
pub const GEODE_EDGE_FSI_COUPLE: u8 = {EDGE_FSI_COUPLE};
pub const GEODE_EDGE_TIMOSHENKO_6DOF: u8 = {EDGE_TIMOSHENKO_6DOF};
pub const GEODE_EDGE_RADIATIVE_ANISO: u8 = {EDGE_RADIATIVE_ANISO};
pub const GEODE_EDGE_ACOUSTIC_FLUX: u8 = {EDGE_ACOUSTIC_FLUX};

// Named GPU weight-slab offset slots (kept in lockstep with `geode_mlp.wgsl`).
pub const GPU_TENSOR_SLOT_COUNT: usize = {len(GPU_TENSOR_SLOTS)};

/// Ordered `(tensor_name, is_optional)` table matching `offsets_buf[0..GPU_TENSOR_SLOT_COUNT]`.
pub const GPU_TENSOR_SLOTS: [(&str, bool); GPU_TENSOR_SLOT_COUNT] = [
{slot_table}
];

/// Typed GEODE {GEODE_MODEL_VERSION} Transolver-3 Physics-Token Smoothed Deflation config (`fm.*`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GeodeFMConfig {{
    pub in_features: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_tokens: usize,
    pub rank: usize,
    pub smooth_steps: usize,
    pub smooth_omega: f32,
    pub tile_size: usize,
    pub grassmann_drift_tol: f32,
    pub use_hodge_aux: bool,
    pub use_warm_start: bool,
}}

impl Default for GeodeFMConfig {{
    fn default() -> Self {{
        Self::medium()
    }}
}}

impl GeodeFMConfig {{
    pub const fn small() -> Self {{
{_fm_preset_body(fm_s)}
    }}

    pub const fn medium() -> Self {{
{_fm_preset_body(fm_m)}
    }}

    pub const fn large() -> Self {{
{_fm_preset_body(fm_l)}
    }}
}}

/// Typed GEODE {GEODE_MODEL_VERSION} Mori-Zwanzig internal-state (`z_c`) 2-hop GENERIC closure config (`mz.*`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MoriZwanzigConfig {{
    pub state_dim: usize,
    pub internal_dim: usize,
    pub hidden_dim: usize,
    pub two_hop: bool,
    pub spd_floor: f32,
    pub dissipative_floor: f32,
}}

impl Default for MoriZwanzigConfig {{
    fn default() -> Self {{
        Self::default_closure()
    }}
}}

impl MoriZwanzigConfig {{
    pub const fn default_closure() -> Self {{
{_mz_preset_body(mz_d)}
    }}
}}

/// Typed GEODE {GEODE_MODEL_VERSION} configuration deserialized directly from `.kmdl` JSON `manifest.config`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GeodeConfig {{
    pub hidden_node: usize,
    pub hidden_edge: usize,
    pub num_levels: usize,
    pub max_levels: usize,
    pub min_coarse_nodes: usize,
    pub coarse_poly_order: usize,
    pub spd_floor: f32,
    pub edge_gain_max: f32,
    pub prol_gain_max: f32,
    pub sgs_rev_max_angle: f32,
    pub omega_max: f32,
    pub use_multigrid: bool,
    pub use_6dof_coarse: bool,
    pub use_true_sheaf: bool,
    pub use_smoothed_prolongation: bool,
    pub use_phi_gating: bool,
    pub use_anisotropic_edge: bool,
    pub use_rank_spd_basis: bool,
    pub use_sgs_flux_head: bool,
    pub use_native_6dof_gauge: bool,
    pub use_anisotropic_rot_weight: bool,
    pub adaptive_levels: bool,
    pub use_continuous_rg_gain: bool,
    pub use_metriplectic_sgs: bool,
    pub use_aniso_tensor_sheaf: bool,
    pub use_galerkin_coarse: bool,
    pub use_multiplicative_vcycle: bool,
    pub use_coarsest_direct_solve: bool,
    pub use_residual_free_spd: bool,
    pub fm_config: Option<GeodeFMConfig>,
    pub mz_config: Option<MoriZwanzigConfig>,
}}

impl Default for GeodeConfig {{
    fn default() -> Self {{
        Self::core()
    }}
}}

impl GeodeConfig {{
    pub const fn nano() -> Self {{
{preset_body(nano)}
    }}

    pub const fn spd_core() -> Self {{
{preset_body(spd)}
    }}

    pub const fn core() -> Self {{
{preset_body(d)}
    }}

    pub const fn pro() -> Self {{
{preset_body(pro)}
    }}

    pub const fn fm_small() -> Self {{
{preset_body(nano, "Some(GeodeFMConfig::small())", "Some(MoriZwanzigConfig::default_closure())")}
    }}

    pub const fn fm_medium() -> Self {{
{preset_body(d, "Some(GeodeFMConfig::medium())", "Some(MoriZwanzigConfig::default_closure())")}
    }}

    pub const fn fm_large() -> Self {{
{preset_body(pro, "Some(GeodeFMConfig::large())", "Some(MoriZwanzigConfig::default_closure())")}
    }}
}}
"""


def render_wgsl_kernels() -> str:
    """Render `crates/compute/kerf-geode/src/generated/geode_mlp.wgsl` for GEODE 0006 (7 passes, <= 5 storage buffers)."""
    slot_idx = {name: i for i, (name, _t, _o) in enumerate(GPU_TENSOR_SLOTS)}

    return f"""// @generated by `python3 -m geode.export_rust_mirror` from `geode/spec.py` (GEODE {GEODE_MODEL_VERSION}).
// Strictly <= 5 storage buffers per bind group (WebGPU / Vulkan / Metal / DX12 / OpenCL portable).
//
// Shared bind group:
//   binding 0 (uniform):  GeodeUniforms
//     u.dims    = (num_edges, hidden_edge, num_nodes, hidden_node)
//     u.shape   = (reserved, node_in_offset_floats, edge_eh, node_nh)
//     u.offsets = (node_out_offset_floats, reserved, reserved, flags)
//                 flags bit0 = use_anisotropic_rot_weight, bit1 = use_smoothed_prolongation
//     u.params  = (edge_gain_ceil, prol_gain_max, 0.0, 0.0)
//   binding 1 (read):     input_a      [edge_feats (E*{GEODE_EDGE_SCALARS}) || node_feats (N*{GEODE_NODE_SCALARS})]
//   binding 2 (read):     weights_slab VRAM-resident f32-unpacked .kmdl weight slab
//   binding 3 (read):     offsets_buf  {len(GPU_TENSOR_SLOTS)} tensor f32-word offsets matching `schema.rs::GPU_TENSOR_SLOTS`
//   binding 4 (rw):       scratch      reusable [h1 || h2] ping-pong activation slab
//   binding 5 (rw):       output_buf   [edge_w (4*E) || spd_heads (N*{GEODE_SPD_OUT_CHANNELS})] or [sgs_raw ({GEODE_SGS_OUT_CHANNELS}*E)]

struct GeodeUniforms {{
    dims: vec4<u32>,
    shape: vec4<u32>,
    offsets: vec4<u32>,
    params: vec4<f32>,
}};

@group(0) @binding(0) var<uniform> u: GeodeUniforms;
@group(0) @binding(1) var<storage, read> input_a: array<f32>;
@group(0) @binding(2) var<storage, read> weights_slab: array<f32>;
@group(0) @binding(3) var<storage, read> offsets_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(5) var<storage, read_write> output_buf: array<f32>;

fn element(gid: vec3<u32>, groups: vec3<u32>) -> u32 {{
    return gid.y * groups.x * 64u + gid.x;
}}

fn silu(x: f32) -> f32 {{
    return x / (1.0 + exp(-x));
}}

// Pass 1: Residual-free EdgeMLP layer 1 ({GEODE_EDGE_SCALARS} -> H_e, SiLU) into scratch[0 .. E*H_e]
@compute @workgroup_size(64)
fn geode_edge_l1(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let idx = element(gid, groups);
    let eh = u.shape.z;
    if idx >= eh {{
        return;
    }}
    let he = u.dims.y;
    let es = {GEODE_EDGE_SCALARS}u;
    let e = idx / he;
    let c = idx - e * he;
    let w_off = offsets_buf[{slot_idx["OFF_EDGE_W0"]}u] + c * es;
    let b_off = offsets_buf[{slot_idx["OFF_EDGE_B0"]}u] + c;
    let x_base = e * es;
    var acc = weights_slab[b_off];
    for (var i = 0u; i < es; i = i + 1u) {{
        acc += weights_slab[w_off + i] * input_a[x_base + i];
    }}
    scratch[idx] = silu(acc);
}}

// Pass 2: Residual-free EdgeMLP layer 2 (H_e -> H_e, SiLU) into scratch[E*H_e .. 2*E*H_e]
@compute @workgroup_size(64)
fn geode_edge_l2(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let idx = element(gid, groups);
    let eh = u.shape.z;
    if idx >= eh {{
        return;
    }}
    let he = u.dims.y;
    let e = idx / he;
    let c = idx - e * he;
    let w_off = offsets_buf[{slot_idx["OFF_EDGE_W1"]}u] + c * he;
    let b_off = offsets_buf[{slot_idx["OFF_EDGE_B1"]}u] + c;
    let h_base = e * he;
    var acc = weights_slab[b_off];
    for (var i = 0u; i < he; i = i + 1u) {{
        acc += weights_slab[w_off + i] * scratch[h_base + i];
    }}
    scratch[eh + idx] = silu(acc);
}}

// Pass 3: GEODE {GEODE_MODEL_VERSION} 4-channel EdgeMLP output (H_e -> 4: w_par, w_perp, w_rot, w_prol) into output_buf[0 .. 4*E]
@compute @workgroup_size(64)
fn geode_edge_out(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let e = element(gid, groups);
    let num_edges = u.dims.x;
    if e >= num_edges {{
        return;
    }}
    let he = u.dims.y;
    let eh = u.shape.z;
    let use_w_rot = (u.offsets.w & 1u) != 0u;
    let use_prol = (u.offsets.w & 2u) != 0u;
    let h_base = eh + e * he;
    let w_off = offsets_buf[{slot_idx["OFF_EDGE_W2"]}u];
    let b_off = offsets_buf[{slot_idx["OFF_EDGE_B2"]}u];
    var r0 = weights_slab[b_off];
    var r1 = weights_slab[b_off + 1u];
    var r2 = weights_slab[b_off + 2u];
    var r3 = weights_slab[b_off + 3u];
    for (var i = 0u; i < he; i = i + 1u) {{
        let hv = scratch[h_base + i];
        r0 += weights_slab[w_off + i] * hv;
        r1 += weights_slab[w_off + he + i] * hv;
        r2 += weights_slab[w_off + 2u * he + i] * hv;
        r3 += weights_slab[w_off + 3u * he + i] * hv;
    }}
    let gain = u.params.x;
    let pgain = u.params.y;
    let w_par = gain / (1.0 + exp(-r0));
    let w_perp = gain / (1.0 + exp(-r1));
    let w_rot = select(w_perp, gain / (1.0 + exp(-r2)), use_w_rot);
    let w_prol = select(0.0, pgain / (1.0 + exp(-r3)), use_prol && pgain > 0.0);
    let out_base = e * {GEODE_EDGE_OUT_CHANNELS}u;
    output_buf[out_base] = w_par;
    output_buf[out_base + 1u] = w_perp;
    output_buf[out_base + 2u] = w_rot;
    output_buf[out_base + 3u] = w_prol;
}}

// Pass 4: Residual-Free NodeMLP layer 1 ({GEODE_NODE_SCALARS} -> H_n, SiLU) into scratch[0 .. N*H_n]
@compute @workgroup_size(64)
fn geode_node_l1(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let idx = element(gid, groups);
    let nh = u.shape.w;
    if idx >= nh {{
        return;
    }}
    let hn = u.dims.w;
    let in_dim = {GEODE_NODE_SCALARS}u;
    let v = idx / hn;
    let c = idx - v * hn;
    let x_base = u.shape.y + v * in_dim;
    let w_off = offsets_buf[{slot_idx["OFF_NODE_W0"]}u] + c * in_dim;
    let b_off = offsets_buf[{slot_idx["OFF_NODE_B0"]}u] + c;
    var acc = weights_slab[b_off];
    for (var i = 0u; i < in_dim; i = i + 1u) {{
        acc += weights_slab[w_off + i] * input_a[x_base + i];
    }}
    scratch[idx] = silu(acc);
}}

// Pass 5: Residual-Free NodeMLP layer 2 (H_n -> H_n, SiLU) into scratch[N*H_n .. 2*N*H_n]
@compute @workgroup_size(64)
fn geode_node_l2(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let idx = element(gid, groups);
    let nh = u.shape.w;
    if idx >= nh {{
        return;
    }}
    let hn = u.dims.w;
    let v = idx / hn;
    let c = idx - v * hn;
    let h_base = v * hn;
    let w_off = offsets_buf[{slot_idx["OFF_NODE_W1"]}u] + c * hn;
    let b_off = offsets_buf[{slot_idx["OFF_NODE_B1"]}u] + c;
    var acc = weights_slab[b_off];
    for (var i = 0u; i < hn; i = i + 1u) {{
        acc += weights_slab[w_off + i] * scratch[h_base + i];
    }}
    scratch[nh + idx] = silu(acc);
}}

// Pass 6: Residual-Free SPD head (H_n -> {GEODE_SPD_OUT_CHANNELS}: omega_pol, omega_rot, omega_mass, scale_pol, scale_rot)
@compute @workgroup_size(64)
fn geode_node_heads(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let v = element(gid, groups);
    let num_nodes = u.dims.z;
    if v >= num_nodes {{
        return;
    }}
    let hn = u.dims.w;
    let nh = u.shape.w;
    let h_base = nh + v * hn;
    let out_base = u.offsets.x + v * {GEODE_SPD_OUT_CHANNELS}u;

    let spd_w = offsets_buf[{slot_idx["OFF_SPD_W"]}u];
    let spd_b = offsets_buf[{slot_idx["OFF_SPD_B"]}u];
    for (var o = 0u; o < {GEODE_SPD_OUT_CHANNELS}u; o = o + 1u) {{
        var acc = weights_slab[spd_b + o];
        let wb = spd_w + o * hn;
        for (var k = 0u; k < hn; k = k + 1u) {{
            acc += weights_slab[wb + k] * scratch[h_base + k];
        }}
        output_buf[out_base + o] = acc;
    }}
}}

// Pass 7: Metriplectic SGS + Optical Clumping head ({GEODE_SGS_SCALARS} -> H_sgs SiLU -> {GEODE_SGS_OUT_CHANNELS} raw outputs)
@compute @workgroup_size(64)
fn geode_sgs_edge_coeffs(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {{
    let e = element(gid, groups);
    let num_edges = u.dims.x;
    if e >= num_edges {{
        return;
    }}
    let h_sgs = u.dims.y;
    let base = e * {GEODE_SGS_SCALARS}u;
    let w0_off = offsets_buf[{slot_idx["OFF_SGS_W0"]}u];
    let b0_off = offsets_buf[{slot_idx["OFF_SGS_B0"]}u];
    let w1_off = offsets_buf[{slot_idx["OFF_SGS_W1"]}u];
    let b1_off = offsets_buf[{slot_idx["OFF_SGS_B1"]}u];
    var r0 = weights_slab[b1_off];
    var r1 = weights_slab[b1_off + 1u];
    var r2 = weights_slab[b1_off + 2u];
    var r3 = weights_slab[b1_off + 3u];
    for (var c = 0u; c < h_sgs; c = c + 1u) {{
        let row = w0_off + c * {GEODE_SGS_SCALARS}u;
        var z = weights_slab[b0_off + c];
        for (var i = 0u; i < {GEODE_SGS_SCALARS}u; i = i + 1u) {{
            z += weights_slab[row + i] * input_a[base + i];
        }}
        let h = silu(z);
        r0 += weights_slab[w1_off + c] * h;
        r1 += weights_slab[w1_off + h_sgs + c] * h;
        r2 += weights_slab[w1_off + 2u * h_sgs + c] * h;
        r3 += weights_slab[w1_off + 3u * h_sgs + c] * h;
    }}
    let out_base = e * {GEODE_SGS_OUT_CHANNELS}u;
    output_buf[out_base] = r0;
    output_buf[out_base + 1u] = r1;
    output_buf[out_base + 2u] = r2;
    output_buf[out_base + 3u] = r3;
}}
"""


def export_rust_mirror(out_dir: str | Path) -> tuple[Path, Path]:
    """Write `schema.rs` and `geode_mlp.wgsl` into `out_dir`."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    schema_path = target / "schema.rs"
    wgsl_path = target / "geode_mlp.wgsl"
    schema_path.write_text(render_rust_schema(), encoding="utf-8")
    wgsl_path.write_text(render_wgsl_kernels(), encoding="utf-8")
    return schema_path, wgsl_path


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Generate GEODE {GEODE_MODEL_VERSION} Rust schema & WGSL MLP kernels")
    parser.add_argument("--out-dir", required=True, help="Output directory for schema.rs & geode_mlp.wgsl")
    args = parser.parse_args()
    schema_path, wgsl_path = export_rust_mirror(args.out_dir)
    print(f"Generated {schema_path} and {wgsl_path}")


if __name__ == "__main__":
    main()
