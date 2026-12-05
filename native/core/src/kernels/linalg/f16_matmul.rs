//! Mixed-precision `f32 x f16` GEMM and GEMV (`unpack2x16float`, WGSL 1.0 portable).

use std::fmt::Write as _;
use std::sync::OnceLock;

use crate::engine::{ErrorTrap, SubgroupVariant};
use crate::engine::error::{Hc4jError, Hc4jResult};
use crate::kernels::elementwise::grid_2d;
use crate::kernels::linalg::matmul::dispatch::{bind_group, tiled_grid};
use crate::kernels::linalg::matmul::plan::{Caps, FLAG_TRANS_B, TILE_64, TILE_128, TileConfig};
use crate::kernels::reduce::params_bytes;
use crate::memory::{TensorId, manager};

pub const MATMUL_F32_F16_GEMV_TRANS_B_WGSL: &str = r#"
struct Params {
    params: vec4<u32>,
}

@group(0) @binding(0) var<storage, read_write> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B_f16: array<u32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> partial: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let N = p.params.y;
    let K = p.params.z;
    let wg_idx = wid.x + wid.y * nwg.x;
    let local_row = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wg_idx * 8u + local_row;
    let k_pairs = K >> 1u;

    var sum = 0.0;
    if (row < N) {
        let b_base = row * k_pairs;
        for (var kp = lane; kp < k_pairs; kp = kp + 32u) {
            let packed_w = B_f16[b_base + kp];
            let w = unpack2x16float(packed_w);
            let a0 = A[kp * 2u];
            let a1 = A[kp * 2u + 1u];
            sum = fma(a0, w.x, fma(a1, w.y, sum));
        }
    }
    partial[lid.x] = sum;
    workgroupBarrier();

    if (lane < 16u) { partial[lid.x] = partial[lid.x] + partial[lid.x + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { partial[lid.x] = partial[lid.x] + partial[lid.x + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { partial[lid.x] = partial[lid.x] + partial[lid.x + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { partial[lid.x] = partial[lid.x] + partial[lid.x + 2u]; }
    workgroupBarrier();
    if (lane < 1u) { partial[lid.x] = partial[lid.x] + partial[lid.x + 1u]; }
    workgroupBarrier();

    if (lane == 0u && row < N) {
        OUT[row] = partial[lid.x];
    }
}
"#;

pub const MATMUL_F32_F16_GEMV_TRANS_B_VEC4_WGSL: &str = r#"
struct Params {
    params: vec4<u32>,
}

@group(0) @binding(0) var<storage, read_write> A: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> B_f16: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> partial: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let N = p.params.y;
    let K = p.params.z;
    let wg_idx = wid.x + wid.y * nwg.x;
    let local_row = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wg_idx * 8u + local_row;
    let k_octs = K >> 3u;

    var sum = 0.0;
    if (row < N) {
        let b_base = row * k_octs;
        for (var k8 = lane; k8 < k_octs; k8 = k8 + 32u) {
            let w = B_f16[b_base + k8];
            let a_lo = A[k8 * 2u];
            let a_hi = A[k8 * 2u + 1u];
            let w0 = unpack2x16float(w.x);
            let w1 = unpack2x16float(w.y);
            let w2 = unpack2x16float(w.z);
            let w3 = unpack2x16float(w.w);
            let w_lo = vec4<f32>(w0.x, w0.y, w1.x, w1.y);
            let w_hi = vec4<f32>(w2.x, w2.y, w3.x, w3.y);
            sum = sum + dot(a_lo, w_lo) + dot(a_hi, w_hi);
        }
    }
    partial[lid.x] = sum;
    workgroupBarrier();

    if (lane < 16u) { partial[lid.x] = partial[lid.x] + partial[lid.x + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { partial[lid.x] = partial[lid.x] + partial[lid.x + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { partial[lid.x] = partial[lid.x] + partial[lid.x + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { partial[lid.x] = partial[lid.x] + partial[lid.x + 2u]; }
    workgroupBarrier();
    if (lane < 1u) { partial[lid.x] = partial[lid.x] + partial[lid.x + 1u]; }
    workgroupBarrier();

    if (lane == 0u && row < N) {
        OUT[row] = partial[lid.x];
    }
}
"#;

/// Generates a subgroup-accelerated `f32 x f16^T` `vec4` GEMV shader supporting
/// fixed wave32 (`FixedWave(32)`), fixed wave64 (`FixedWave(64)`), and variable/sub-row
/// subgroups (`HybridWave(32 | 64)`, e.g. Intel Arc `8..32`).
pub fn f16_gemv_vec4_sg_wgsl(variant: SubgroupVariant) -> String {
    let lanes = variant.lanes_per_row();
    let rows_per_wg = 256 / lanes;
    let body = match variant {
        SubgroupVariant::FixedWave(_) => format!(
            r#"@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lane: u32,
) {{
    let N = p.params.y;
    let K = p.params.z;
    let wg_idx = wid.x + wid.y * nwg.x;
    let local_row = lid.x / {lanes}u;
    let lane = lid.x % {lanes}u;
    let row = wg_idx * {rows_per_wg}u + local_row;
    let k_octs = K >> 3u;

    var sum = 0.0;
    if (row < N) {{
        let b_base = row * k_octs;
        for (var k8 = lane; k8 < k_octs; k8 = k8 + {lanes}u) {{
            let w = B_f16[b_base + k8];
            let a_lo = A[k8 * 2u];
            let a_hi = A[k8 * 2u + 1u];
            let w0 = unpack2x16float(w.x);
            let w1 = unpack2x16float(w.y);
            let w2 = unpack2x16float(w.z);
            let w3 = unpack2x16float(w.w);
            let w_lo = vec4<f32>(w0.x, w0.y, w1.x, w1.y);
            let w_hi = vec4<f32>(w2.x, w2.y, w3.x, w3.y);
            sum = sum + dot(a_lo, w_lo) + dot(a_hi, w_hi);
        }}
    }}
    let total = subgroupAdd(sum);
    if (sg_lane == 0u && row < N) {{
        OUT[row] = total;
    }}
}}
"#
        ),
        SubgroupVariant::HybridWave(_) => format!(
            r#"var<workgroup> smem: array<f32, 128>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
) {{
    let N = p.params.y;
    let K = p.params.z;
    let wg_idx = wid.x + wid.y * nwg.x;
    let local_row = lid.x / {lanes}u;
    let lane = lid.x % {lanes}u;
    let row = wg_idx * {rows_per_wg}u + local_row;
    let k_octs = K >> 3u;

    var sum = 0.0;
    if (row < N) {{
        let b_base = row * k_octs;
        for (var k8 = lane; k8 < k_octs; k8 = k8 + {lanes}u) {{
            let w = B_f16[b_base + k8];
            let a_lo = A[k8 * 2u];
            let a_hi = A[k8 * 2u + 1u];
            let w0 = unpack2x16float(w.x);
            let w1 = unpack2x16float(w.y);
            let w2 = unpack2x16float(w.z);
            let w3 = unpack2x16float(w.w);
            let w_lo = vec4<f32>(w0.x, w0.y, w1.x, w1.y);
            let w_hi = vec4<f32>(w2.x, w2.y, w3.x, w3.y);
            sum = sum + dot(a_lo, w_lo) + dot(a_hi, w_hi);
        }}
    }}
    let sg_sum = subgroupAdd(sum);
    if (sg_lane == 0u) {{
        smem[local_row * 16u + (lane / sg_size)] = sg_sum;
    }}
    workgroupBarrier();
    if (lane == 0u && row < N) {{
        let subs = max(1u, {lanes}u / sg_size);
        var total = 0.0;
        let base_smem = local_row * 16u;
        for (var si = 0u; si < subs; si = si + 1u) {{
            total = total + smem[base_smem + si];
        }}
        OUT[row] = total;
    }}
}}
"#
        ),
    };
    format!(
        r#"struct Params {{
    params: vec4<u32>,
}}

@group(0) @binding(0) var<storage, read_write> A: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> B_f16: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

{body}"#
    )
}

pub const MATMUL_F32_F16_GEMV_TRANS_B_VEC4_SG_WGSL: &str = r#"
struct Params {
    params: vec4<u32>,
}

@group(0) @binding(0) var<storage, read_write> A: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> B_f16: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lane: u32,
) {
    let N = p.params.y;
    let K = p.params.z;
    let wg_idx = wid.x + wid.y * nwg.x;
    let local_row = lid.x / 32u;
    let row = wg_idx * 8u + local_row;
    let k_octs = K >> 3u;

    var sum = 0.0;
    if (row < N) {
        let b_base = row * k_octs;
        for (var k8 = sg_lane; k8 < k_octs; k8 = k8 + 32u) {
            let w = B_f16[b_base + k8];
            let a_lo = A[k8 * 2u];
            let a_hi = A[k8 * 2u + 1u];
            let w0 = unpack2x16float(w.x);
            let w1 = unpack2x16float(w.y);
            let w2 = unpack2x16float(w.z);
            let w3 = unpack2x16float(w.w);
            let w_lo = vec4<f32>(w0.x, w0.y, w1.x, w1.y);
            let w_hi = vec4<f32>(w2.x, w2.y, w3.x, w3.y);
            sum = sum + dot(a_lo, w_lo) + dot(a_hi, w_hi);
        }
    }
    let total = subgroupAdd(sum);
    if (sg_lane == 0u && row < N) {
        OUT[row] = total;
    }
}
"#;

pub const MATMUL_F32_F16_TILED16_WGSL: &str = r#"
struct Params {
    params: vec4<u32>,
}

@group(0) @binding(0) var<storage, read_write> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B_f16: array<u32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

fn load_f16(elem_idx: u32) -> f32 {
    let word = B_f16[elem_idx >> 1u];
    let pair = unpack2x16float(word);
    return select(pair.x, pair.y, (elem_idx & 1u) != 0u);
}

@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let M = p.params.x;
    let N = p.params.y;
    let K = p.params.z;
    let trans_b = p.params.w;
    let row = (wid.y + wid.z * nwg.y) * 16u + lid.y;
    let col = wid.x * 16u + lid.x;
    var acc = 0.0;
    let tiles = (K + 15u) / 16u;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let ka = t * 16u + lid.x;
        var va = 0.0;
        if (row < M && ka < K) { va = A[row * K + ka]; }
        tile_a[lid.y * 16u + lid.x] = va;

        let kb = t * 16u + lid.y;
        var vb = 0.0;
        if (kb < K && col < N) {
            let b_idx = select(kb * N + col, col * K + kb, trans_b != 0u);
            vb = load_f16(b_idx);
        }
        tile_b[lid.y * 16u + lid.x] = vb;

        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            acc = fma(tile_a[lid.y * 16u + kk], tile_b[kk * 16u + lid.x], acc);
        }
        workgroupBarrier();
    }
    if (row < M && col < N) {
        OUT[row * N + col] = acc;
    }
}
"#;

/// Generates a register-tiled `vec4` mixed-precision `f32 x f16^T` GEMM kernel for prefill (`m > 1`).
/// Requires `trans_b == true`, `K % 8 == 0`, and `N % 4 == 0`.
pub fn matmul_f32_f16_reg_trans_b_wgsl(cfg: TileConfig) -> String {
    let TileConfig { bm, bn, bk, tm, tn } = cfg;
    let tnv = tn / 4;
    let tx_count = bn / tn;
    let ty_count = bm / tm;
    let threads = tx_count * ty_count;
    let a_stride = bm + 1;
    let b_stride = bn + 1;
    let a_loads = (bm * bk / 4) / threads;
    let b_oct_total = bn * (bk / 8);
    let b_loads = b_oct_total.div_ceil(threads);
    let group_span = bn / tnv;

    let mut s = String::new();
    let _ = writeln!(s, "struct Params {{\n    params: vec4<u32>,\n}}\n");
    let _ = writeln!(s, "@group(0) @binding(0) var<storage, read_write> A: array<vec4<f32>>;");
    let _ = writeln!(s, "@group(0) @binding(1) var<storage, read_write> B_f16: array<vec4<u32>>;");
    let _ = writeln!(s, "@group(0) @binding(2) var<storage, read_write> OUT: array<vec4<f32>>;");
    let _ = writeln!(s, "@group(0) @binding(3) var<uniform> p: Params;\n");
    let _ = writeln!(s, "var<workgroup> As: array<f32, {}>;", bk * a_stride);
    let _ = writeln!(s, "var<workgroup> Bs: array<f32, {}>;\n", bk * b_stride);
    let _ = writeln!(s, "@compute @workgroup_size({tx_count}, {ty_count})");
    let _ = writeln!(
        s,
        "fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, \
         @builtin(num_workgroups) nwg: vec3<u32>) {{"
    );
    let _ = writeln!(s, "    let M = p.params.x; let N = p.params.y; let K = p.params.z;");
    let _ = writeln!(s, "    let row0 = (wid.y + wid.z * nwg.y) * {bm}u;");
    let _ = writeln!(s, "    let col0 = wid.x * {bn}u;");
    let _ = writeln!(s, "    let tx = lid.x; let ty = lid.y;");
    let _ = writeln!(s, "    let li = ty * {tx_count}u + tx;");
    let _ = writeln!(s, "    var acc: array<vec4<f32>, {}>;", tm * tnv);
    let _ = writeln!(s, "    let tiles = (K + {}u) / {bk}u;", bk - 1);
    let _ = writeln!(s, "    for (var t = 0u; t < tiles; t = t + 1u) {{");
    let _ = writeln!(s, "        let k0 = t * {bk}u;");

    // A tile: BM rows x BK columns -> As[k][m] (k-major, padded).
    for slot in 0..a_loads {
        let _ = writeln!(s, "        {{");
        let _ = writeln!(s, "            let idx = li + {}u;", slot * threads);
        let _ = writeln!(s, "            let r = idx / {}u; let kq = idx % {}u;", bk / 4, bk / 4);
        let _ = writeln!(s, "            let gr = row0 + r; let gk = k0 + kq * 4u;");
        let _ = writeln!(s, "            var v = vec4<f32>(0.0);");
        let _ = writeln!(s, "            if (gr < M && gk < K) {{ v = A[gr * (K >> 2u) + (gk >> 2u)]; }}");
        let _ = writeln!(s, "            let a0 = kq * {}u + r;", 4 * a_stride);
        for (q, c) in ["x", "y", "z", "w"].iter().enumerate() {
            let _ = writeln!(s, "            As[a0 + {}u] = v.{c};", q as u32 * a_stride);
        }
        let _ = writeln!(s, "        }}");
    }

    // B_f16 tile (transposed [N, K]): BN rows x BK columns -> Bs[k][n] (k-major, padded).
    for slot in 0..b_loads {
        let _ = writeln!(s, "        {{");
        let _ = writeln!(s, "            let idx = li + {}u;", slot * threads);
        if b_oct_total < threads {
            let _ = writeln!(s, "            if (idx < {b_oct_total}u) {{");
        }
        let indent = if b_oct_total < threads { "                " } else { "            " };
        let _ = writeln!(s, "{indent}let n_local = idx / {}u; let kq = idx % {}u;", bk / 8, bk / 8);
        let _ = writeln!(s, "{indent}let gn = col0 + n_local; let gk = k0 + kq * 8u;");
        let _ = writeln!(s, "{indent}var w = vec4<u32>(0u);");
        let _ = writeln!(s, "{indent}if (gn < N && gk < K) {{ w = B_f16[gn * (K >> 3u) + (gk >> 3u)]; }}");
        let _ = writeln!(s, "{indent}let w0 = unpack2x16float(w.x);");
        let _ = writeln!(s, "{indent}let w1 = unpack2x16float(w.y);");
        let _ = writeln!(s, "{indent}let w2 = unpack2x16float(w.z);");
        let _ = writeln!(s, "{indent}let w3 = unpack2x16float(w.w);");
        let _ = writeln!(s, "{indent}let k_base = kq * 8u;");
        for (pair_idx, var) in ["w0", "w1", "w2", "w3"].iter().enumerate() {
            let k_even = pair_idx * 2;
            let k_odd = k_even + 1;
            let _ = writeln!(s, "{indent}Bs[(k_base + {k_even}u) * {b_stride}u + n_local] = {var}.x;");
            let _ = writeln!(s, "{indent}Bs[(k_base + {k_odd}u) * {b_stride}u + n_local] = {var}.y;");
        }
        if b_oct_total < threads {
            let _ = writeln!(s, "            }}");
        }
        let _ = writeln!(s, "        }}");
    }
    let _ = writeln!(s, "        workgroupBarrier();");

    // Fully unrolled outer product over the tile's K.
    for kk in 0..bk {
        let _ = writeln!(s, "        {{");
        for i in 0..tm {
            let _ = writeln!(s, "            let a{i} = vec4<f32>(As[{}u + ty * {tm}u]);", kk * a_stride + i);
        }
        for j in 0..tnv {
            let _ = writeln!(s, "            let bb{j} = {}u + tx * 4u;", kk * b_stride + j * group_span);
            let _ = writeln!(
                s,
                "            let b{j} = vec4<f32>(Bs[bb{j}], Bs[bb{j} + 1u], Bs[bb{j} + 2u], Bs[bb{j} + 3u]);"
            );
        }
        for i in 0..tm {
            for j in 0..tnv {
                let slot = i * tnv + j;
                let _ = writeln!(s, "            acc[{slot}] = fma(a{i}, b{j}, acc[{slot}]);");
            }
        }
        let _ = writeln!(s, "        }}");
    }
    let _ = writeln!(s, "        workgroupBarrier();");
    let _ = writeln!(s, "    }}");

    for i in 0..tm {
        for j in 0..tnv {
            let slot = i * tnv + j;
            let _ = writeln!(s, "    {{");
            let _ = writeln!(s, "        let r = row0 + ty * {tm}u + {i}u;");
            let _ = writeln!(s, "        let c = col0 + {}u + tx * 4u;", j * group_span);
            let _ = writeln!(s, "        if (r < M && c < N) {{");
            let _ = writeln!(s, "            OUT[r * (N >> 2u) + (c >> 2u)] = acc[{slot}];");
            let _ = writeln!(s, "        }}");
            let _ = writeln!(s, "    }}");
        }
    }
    let _ = writeln!(s, "}}");
    s
}

/// Shared memory bytes required by [`matmul_f32_f16_reg_trans_b_native_f16_wgsl`].
pub fn native_f16_tile_shared_bytes(cfg: TileConfig) -> u32 {
    (cfg.bk * (cfg.bm + 2) + cfg.bk * (cfg.bn + 2)) * 2
}

/// Generates a native `enable f16;` register-tiled `vec4<f16>` mixed-precision `f32 x f16^T`
/// GEMM kernel for prefill (`m > 1`), storing shared tiles in `f16` (50% SMEM) and accumulating
/// 4-step `vec4<f16>` FMA chunks into `vec4<f32>` accumulators.
/// Requires `Capabilities::SHADER_FLOAT16`, `trans_b == true`, `K % 8 == 0`, and `N % 4 == 0`.
pub fn matmul_f32_f16_reg_trans_b_native_f16_wgsl(cfg: TileConfig) -> String {
    let TileConfig { bm, bn, bk, tm, tn } = cfg;
    let tnv = tn / 4;
    let tx_count = bn / tn;
    let ty_count = bm / tm;
    let threads = tx_count * ty_count;
    let a_stride = bm + 2;
    let b_stride = bn + 2;
    let a_loads = (bm * bk / 4) / threads;
    let b_oct_total = bn * (bk / 8);
    let b_loads = b_oct_total.div_ceil(threads);
    let group_span = bn / tnv;

    let mut s = String::new();
    let _ = writeln!(s, "enable f16;\n");
    let _ = writeln!(s, "struct Params {{\n    params: vec4<u32>,\n}}\n");
    let _ = writeln!(s, "@group(0) @binding(0) var<storage, read_write> A: array<vec4<f32>>;");
    let _ = writeln!(s, "@group(0) @binding(1) var<storage, read_write> B_f16: array<vec2<f16>>;");
    let _ = writeln!(s, "@group(0) @binding(2) var<storage, read_write> OUT: array<vec4<f32>>;");
    let _ = writeln!(s, "@group(0) @binding(3) var<uniform> p: Params;\n");
    let _ = writeln!(s, "var<workgroup> As: array<f16, {}>;", bk * a_stride);
    let _ = writeln!(s, "var<workgroup> Bs: array<f16, {}>;\n", bk * b_stride);
    let _ = writeln!(s, "@compute @workgroup_size({tx_count}, {ty_count})");
    let _ = writeln!(
        s,
        "fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, \
         @builtin(num_workgroups) nwg: vec3<u32>) {{"
    );
    let _ = writeln!(s, "    let M = p.params.x; let N = p.params.y; let K = p.params.z;");
    let _ = writeln!(s, "    let row0 = (wid.y + wid.z * nwg.y) * {bm}u;");
    let _ = writeln!(s, "    let col0 = wid.x * {bn}u;");
    let _ = writeln!(s, "    let tx = lid.x; let ty = lid.y;");
    let _ = writeln!(s, "    let li = ty * {tx_count}u + tx;");
    let _ = writeln!(s, "    var acc: array<vec4<f32>, {}>;", tm * tnv);
    let _ = writeln!(s, "    let tiles = (K + {}u) / {bk}u;", bk - 1);
    let _ = writeln!(s, "    for (var t = 0u; t < tiles; t = t + 1u) {{");
    let _ = writeln!(s, "        let k0 = t * {bk}u;");

    for slot in 0..a_loads {
        let _ = writeln!(s, "        {{");
        let _ = writeln!(s, "            let idx = li + {}u;", slot * threads);
        let _ = writeln!(s, "            let r = idx / {}u; let kq = idx % {}u;", bk / 4, bk / 4);
        let _ = writeln!(s, "            let gr = row0 + r; let gk = k0 + kq * 4u;");
        let _ = writeln!(s, "            var vh = vec4<f16>(0.0h);");
        let _ = writeln!(s, "            if (gr < M && gk < K) {{ vh = vec4<f16>(A[gr * (K >> 2u) + (gk >> 2u)]); }}");
        let _ = writeln!(s, "            let a0 = kq * {}u + r;", 4 * a_stride);
        for (q, c) in ["x", "y", "z", "w"].iter().enumerate() {
            let _ = writeln!(s, "            As[a0 + {}u] = vh.{c};", q as u32 * a_stride);
        }
        let _ = writeln!(s, "        }}");
    }

    for slot in 0..b_loads {
        let _ = writeln!(s, "        {{");
        let _ = writeln!(s, "            let idx = li + {}u;", slot * threads);
        if b_oct_total < threads {
            let _ = writeln!(s, "            if (idx < {b_oct_total}u) {{");
        }
        let indent = if b_oct_total < threads { "                " } else { "            " };
        let _ = writeln!(s, "{indent}let n_local = idx / {}u; let kq = idx % {}u;", bk / 8, bk / 8);
        let _ = writeln!(s, "{indent}let gn = col0 + n_local; let gk = k0 + kq * 8u;");
        let _ = writeln!(s, "{indent}var w0 = vec2<f16>(0.0h);");
        let _ = writeln!(s, "{indent}var w1 = vec2<f16>(0.0h);");
        let _ = writeln!(s, "{indent}var w2 = vec2<f16>(0.0h);");
        let _ = writeln!(s, "{indent}var w3 = vec2<f16>(0.0h);");
        let _ = writeln!(s, "{indent}if (gn < N && gk < K) {{");
        let _ = writeln!(s, "{indent}    let bp = gn * (K >> 1u) + (gk >> 1u);");
        let _ = writeln!(s, "{indent}    w0 = B_f16[bp];");
        let _ = writeln!(s, "{indent}    w1 = B_f16[bp + 1u];");
        let _ = writeln!(s, "{indent}    w2 = B_f16[bp + 2u];");
        let _ = writeln!(s, "{indent}    w3 = B_f16[bp + 3u];");
        let _ = writeln!(s, "{indent}}}");
        let _ = writeln!(s, "{indent}let k_base = kq * 8u;");
        for (pair_idx, var) in ["w0", "w1", "w2", "w3"].iter().enumerate() {
            let k_even = pair_idx * 2;
            let k_odd = k_even + 1;
            let _ = writeln!(s, "{indent}Bs[(k_base + {k_even}u) * {b_stride}u + n_local] = {var}.x;");
            let _ = writeln!(s, "{indent}Bs[(k_base + {k_odd}u) * {b_stride}u + n_local] = {var}.y;");
        }
        if b_oct_total < threads {
            let _ = writeln!(s, "            }}");
        }
        let _ = writeln!(s, "        }}");
    }
    let _ = writeln!(s, "        workgroupBarrier();");

    // 4-step vec4<f16> FMA sub-accumulators promoted periodically to f32 accumulators.
    for k_chunk in 0..(bk / 4) {
        let _ = writeln!(s, "        {{");
        let _ = writeln!(s, "            var sub: array<vec4<f16>, {}>;", tm * tnv);
        for k_sub in 0..4 {
            let kk = k_chunk * 4 + k_sub;
            let _ = writeln!(s, "            {{");
            for i in 0..tm {
                let _ = writeln!(s, "                let a{i} = vec4<f16>(As[{}u + ty * {tm}u]);", kk * a_stride + i);
            }
            for j in 0..tnv {
                let _ = writeln!(s, "                let bb{j} = {}u + tx * 4u;", kk * b_stride + j * group_span);
                let _ = writeln!(
                    s,
                    "                let b{j} = vec4<f16>(Bs[bb{j}], Bs[bb{j} + 1u], Bs[bb{j} + 2u], Bs[bb{j} + 3u]);"
                );
            }
            for i in 0..tm {
                for j in 0..tnv {
                    let slot = i * tnv + j;
                    if k_sub == 0 {
                        let _ = writeln!(s, "                sub[{slot}] = a{i} * b{j};");
                    } else {
                        let _ = writeln!(s, "                sub[{slot}] = fma(a{i}, b{j}, sub[{slot}]);");
                    }
                }
            }
            let _ = writeln!(s, "            }}");
        }
        for slot in 0..(tm * tnv) {
            let _ = writeln!(s, "            acc[{slot}] = acc[{slot}] + vec4<f32>(sub[{slot}]);");
        }
        let _ = writeln!(s, "        }}");
    }
    let _ = writeln!(s, "        workgroupBarrier();");
    let _ = writeln!(s, "    }}");

    for i in 0..tm {
        for j in 0..tnv {
            let slot = i * tnv + j;
            let _ = writeln!(s, "    {{");
            let _ = writeln!(s, "        let r = row0 + ty * {tm}u + {i}u;");
            let _ = writeln!(s, "        let c = col0 + {}u + tx * 4u;", j * group_span);
            let _ = writeln!(s, "        if (r < M && c < N) {{");
            let _ = writeln!(s, "            OUT[r * (N >> 2u) + (c >> 2u)] = acc[{slot}];");
            let _ = writeln!(s, "        }}");
            let _ = writeln!(s, "    }}");
        }
    }
    let _ = writeln!(s, "}}");
    s
}

/// Executes mixed-precision `f32 x f16` matrix multiplication returning `f32`.
/// Uses GEMV fast paths when `m == 1 && trans_b`, native `enable f16;` register-tiled GEMM
/// when `shader_f16` is supported, and portable `f32` register-tiled GEMM otherwise.
pub fn run_matmul_f32_f16(
    id_a: TensorId,
    id_b_f16: TensorId,
    id_out: TensorId,
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
) -> Hc4jResult<()> {
    if m == 0 || n == 0 || k == 0 {
        return Err(Hc4jError::InvalidParam("m, n, and k must be positive"));
    }
    if id_out == id_a || id_out == id_b_f16 {
        return Err(Hc4jError::InvalidParam("matmul result must not alias an operand"));
    }

    let mgr = manager()?;
    let engine = mgr.engine();

    let elems_a = (m as u64).checked_mul(k as u64).ok_or(Hc4jError::InvalidParam("overflow"))?;
    let elems_b = (n as u64).checked_mul(k as u64).ok_or(Hc4jError::InvalidParam("overflow"))?;
    let elems_out = (m as u64).checked_mul(n as u64).ok_or(Hc4jError::InvalidParam("overflow"))?;

    let req_a_bytes = elems_a * 4;
    let req_b_bytes = ((elems_b * 2) + 3) & !3;
    let req_out_bytes = elems_out * 4;

    let resident = mgr.acquire_resident(&[id_a, id_b_f16, id_out])?;
    if resident.spans[0].size < req_a_bytes {
        return Err(Hc4jError::InvalidParam("A matrix smaller than M*K"));
    }
    if resident.spans[1].size < req_b_bytes {
        return Err(Hc4jError::InvalidParam("B matrix smaller than K*N"));
    }
    if resident.spans[2].size < req_out_bytes {
        return Err(Hc4jError::InvalidParam("output matrix smaller than M*N"));
    }

    encode_matmul_f32_f16_resource(
        engine,
        &resident.spans[0],
        resident.spans[1].binding(),
        &resident.spans[2],
        req_a_bytes,
        req_b_bytes,
        req_out_bytes,
        m,
        n,
        k,
        flags,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_matmul_f32_f16_resource(
    engine: &crate::engine::GpuEngine,
    span_a: &crate::memory::DeviceSpan,
    b_binding: wgpu::BindingResource<'_>,
    span_out: &crate::memory::DeviceSpan,
    req_a_bytes: u64,
    req_b_bytes: u64,
    req_out_bytes: u64,
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
) -> Hc4jResult<()> {
    let trans_b = (flags & FLAG_TRANS_B) != 0;
    let use_gemv = m == 1 && trans_b && k.is_multiple_of(2);
    let use_vec4 = use_gemv && k.is_multiple_of(8);
    let sg_variant = if use_vec4 {
        engine.features.gemv_subgroup_variant()
    } else {
        None
    };

    static REG64_WGSL: OnceLock<String> = OnceLock::new();
    static REG128_WGSL: OnceLock<String> = OnceLock::new();
    static F16_NATIVE64_WGSL: OnceLock<String> = OnceLock::new();
    static F16_NATIVE128_WGSL: OnceLock<String> = OnceLock::new();
    static SG_WGSL_CACHE: [OnceLock<String>; 4] = [const { OnceLock::new() }; 4];

    let (pipeline_name, shader_source, grid, uniform_params) = if use_gemv {
        let rows_per_wg = sg_variant.map_or(8, |v| 256 / v.lanes_per_row());
        let n_wg = n.div_ceil(rows_per_wg);
        let (gx, gy) = grid_2d(n_wg, engine.limits.max_compute_workgroups_per_dimension);
        let (name, src): (String, &str) = match sg_variant {
            Some(SubgroupVariant::FixedWave(32)) => (
                "matmul_f32_f16_gemv_trans_b_vec4_sg".to_owned(),
                MATMUL_F32_F16_GEMV_TRANS_B_VEC4_SG_WGSL,
            ),
            Some(v) => {
                let idx = match v {
                    SubgroupVariant::FixedWave(64) => 0,
                    SubgroupVariant::HybridWave(64) => 1,
                    SubgroupVariant::HybridWave(_) => 2,
                    SubgroupVariant::FixedWave(_) => 3,
                };
                let wgsl = SG_WGSL_CACHE[idx].get_or_init(|| f16_gemv_vec4_sg_wgsl(v));
                (format!("matmul_f32_f16_gemv_trans_b_vec4_{}", v.tag()), wgsl.as_str())
            }
            None if use_vec4 => (
                "matmul_f32_f16_gemv_trans_b_vec4".to_owned(),
                MATMUL_F32_F16_GEMV_TRANS_B_VEC4_WGSL,
            ),
            None => (
                "matmul_f32_f16_gemv_trans_b".to_owned(),
                MATMUL_F32_F16_GEMV_TRANS_B_WGSL,
            ),
        };
        (name, src, (gx, gy, 1), [m, n, k, flags])
    } else if m > 1 && trans_b && k.is_multiple_of(8) && n.is_multiple_of(4) {
        let caps = Caps::of(engine);
        if engine.features.shader_f16 {
            let fits_native = |cfg: TileConfig| {
                cfg.threads() <= caps.invocations && native_f16_tile_shared_bytes(cfg) <= caps.workgroup_storage
            };
            let wgs128 = m.div_ceil(TILE_128.bm) * n.div_ceil(TILE_128.bn);
            let want_128 = caps.forced_tile == Some(TILE_128)
                || (caps.discrete
                    && m >= 64
                    && n >= 128
                    && (wgs128 >= 32 || (m >= 128 && n >= 2048)));
            if want_128 && fits_native(TILE_128) {
                let wgsl = F16_NATIVE128_WGSL
                    .get_or_init(|| matmul_f32_f16_reg_trans_b_native_f16_wgsl(TILE_128));
                let grid = tiled_grid(engine, n.div_ceil(TILE_128.bn), m.div_ceil(TILE_128.bm))?;
                (
                    "matmul_f32_f16_native128_trans_b".to_owned(),
                    wgsl.as_str(),
                    grid,
                    [m, n, k, 0],
                )
            } else if ((m >= 16 && n >= 64) || caps.forced_tile == Some(TILE_64)) && fits_native(TILE_64) {
                let wgsl = F16_NATIVE64_WGSL
                    .get_or_init(|| matmul_f32_f16_reg_trans_b_native_f16_wgsl(TILE_64));
                let grid = tiled_grid(engine, n.div_ceil(TILE_64.bn), m.div_ceil(TILE_64.bm))?;
                (
                    "matmul_f32_f16_native64_trans_b".to_owned(),
                    wgsl.as_str(),
                    grid,
                    [m, n, k, 0],
                )
            } else {
                let grid = tiled_grid(engine, n.div_ceil(16), m.div_ceil(16))?;
                ("matmul_f32_f16_tiled16".to_owned(), MATMUL_F32_F16_TILED16_WGSL, grid, [m, n, k, 1])
            }
        } else if caps.discrete && m >= 128 && n >= 128 && caps.fits(TILE_128) && caps.workgroup_storage >= 16_512 {
            let wgsl = REG128_WGSL.get_or_init(|| matmul_f32_f16_reg_trans_b_wgsl(TILE_128));
            let grid = tiled_grid(engine, n.div_ceil(TILE_128.bn), m.div_ceil(TILE_128.bm))?;
            ("matmul_f32_f16_reg128_trans_b".to_owned(), wgsl.as_str(), grid, [m, n, k, 0])
        } else if m >= 16 && n >= 64 && caps.fits(TILE_64) {
            let wgsl = REG64_WGSL.get_or_init(|| matmul_f32_f16_reg_trans_b_wgsl(TILE_64));
            let grid = tiled_grid(engine, n.div_ceil(TILE_64.bn), m.div_ceil(TILE_64.bm))?;
            ("matmul_f32_f16_reg64_trans_b".to_owned(), wgsl.as_str(), grid, [m, n, k, 0])
        } else {
            let grid = tiled_grid(engine, n.div_ceil(16), m.div_ceil(16))?;
            ("matmul_f32_f16_tiled16".to_owned(), MATMUL_F32_F16_TILED16_WGSL, grid, [m, n, k, 1])
        }
    } else {
        let grid = tiled_grid(engine, n.div_ceil(16), m.div_ceil(16))?;
        (
            "matmul_f32_f16_tiled16".to_owned(),
            MATMUL_F32_F16_TILED16_WGSL,
            grid,
            [m, n, k, if trans_b { 1 } else { 0 }],
        )
    };

    let pipeline = engine.get_or_compile(&pipeline_name, "main", shader_source)?;
    let trap = ErrorTrap::push(&engine.device);
    let recorded = engine.stream.record(1, "matmul (f32 x f16)", |rec| {
        let uniform = rec.uniform(&params_bytes(uniform_params))?;
        let bg = bind_group(
            engine,
            &pipeline,
            vec![span_a.binding(), b_binding, span_out.binding(), uniform],
        );
        rec.dispatch(&pipeline, &bg, grid, req_a_bytes + req_b_bytes + req_out_bytes);
        Ok(())
    });
    let trapped = trap.finish();
    recorded.and(trapped)
}
