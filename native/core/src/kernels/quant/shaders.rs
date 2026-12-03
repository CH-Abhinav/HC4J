//! Portable (`Capabilities::empty()`) and subgroup (`Capabilities::SUBGROUP`) WGSL
//! shader generators for `Q4_0`, `Q8_0`, `Q4_K`, and `Q6_K` dequantization,
//! Decode GEMV (`M = 1`), Prefill GEMM (`M > 1`), and Embedding Gather.

use super::types::QuantType;

const QUANT_READ_PRELUDE: &str = r#"
fn read_u8(byte_off: u32) -> u32 {
    return (B_Q[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_i8(byte_off: u32) -> i32 {
    let u = read_u8(byte_off);
    return select(i32(u), i32(u) - 256, u >= 128u);
}

fn read_u16(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    let rem = byte_off & 3u;
    return select(B_Q[w] & 0xFFFFu, B_Q[w] >> 16u, rem != 0u);
}

fn f16_to_f32(bits: u32) -> f32 {
    let sign = (bits & 0x8000u) << 16u;
    let exp = (bits >> 10u) & 0x1Fu;
    let mant = bits & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) {
            return bitcast<f32>(sign);
        }
        let val = f32(mant) * bitcast<f32>(0x33800000u);
        return select(val, -val, sign != 0u);
    }
    if (exp == 31u) {
        return bitcast<f32>(sign | 0x7F800000u | (mant << 13u));
    }
    return bitcast<f32>(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

fn read_f16(byte_off: u32) -> f32 {
    return f16_to_f32(read_u16(byte_off));
}
"#;

fn dequant_at_fn(qtype: QuantType) -> &'static str {
    match qtype {
        QuantType::Q4_0 => r#"
const BLOCK_SIZE: u32 = 32u;
const BLOCK_BYTES: u32 = 18u;

fn dequant_at(blk_byte: u32, elem: u32) -> f32 {
    let d = read_f16(blk_byte);
    let q_byte = read_u8(blk_byte + 2u + (elem & 15u));
    let nib = select(q_byte & 0x0Fu, q_byte >> 4u, elem >= 16u);
    return (f32(nib) - 8.0) * d;
}
"#,
        QuantType::Q8_0 => r#"
const BLOCK_SIZE: u32 = 32u;
const BLOCK_BYTES: u32 = 34u;

fn dequant_at(blk_byte: u32, elem: u32) -> f32 {
    let d = read_f16(blk_byte);
    let q = read_i8(blk_byte + 2u + elem);
    return f32(q) * d;
}
"#,
        QuantType::Q4_K => r#"
const BLOCK_SIZE: u32 = 256u;
const BLOCK_BYTES: u32 = 144u;

fn dequant_at(blk_byte: u32, elem: u32) -> f32 {
    let d = read_f16(blk_byte);
    let dmin = read_f16(blk_byte + 2u);
    let c = elem >> 6u;
    let rem64 = elem & 63u;
    let hi_half = rem64 >> 5u;
    let l = rem64 & 31u;
    let sub = c * 2u + hi_half;
    let sc_base = blk_byte + 4u;
    var sc: u32;
    var mn: u32;
    if (sub < 4u) {
        sc = read_u8(sc_base + sub) & 63u;
        mn = read_u8(sc_base + sub + 4u) & 63u;
    } else {
        let b_hi = read_u8(sc_base + sub + 4u);
        sc = (b_hi & 0x0Fu) | ((read_u8(sc_base + sub - 4u) >> 6u) << 4u);
        mn = (b_hi >> 4u) | ((read_u8(sc_base + sub) >> 6u) << 4u);
    }
    let q_byte = read_u8(blk_byte + 16u + c * 32u + l);
    let q = select(q_byte & 0x0Fu, q_byte >> 4u, hi_half != 0u);
    return d * f32(sc) * f32(q) - dmin * f32(mn);
}
"#,
        QuantType::Q6_K => r#"
const BLOCK_SIZE: u32 = 256u;
const BLOCK_BYTES: u32 = 210u;

fn dequant_at(blk_byte: u32, elem: u32) -> f32 {
    let half = elem >> 7u;
    let in_half = elem & 127u;
    let group = in_half >> 5u;
    let l = in_half & 31u;
    let is = l >> 4u;
    let ql_idx = half * 64u + l + select(0u, 32u, (group & 1u) != 0u);
    let ql_byte = read_u8(blk_byte + ql_idx);
    let ql_nib = select(ql_byte & 0x0Fu, ql_byte >> 4u, group >= 2u);
    let qh_byte = read_u8(blk_byte + 128u + half * 32u + l);
    let qh_bits = (qh_byte >> (group * 2u)) & 3u;
    let q = i32(ql_nib | (qh_bits << 4u)) - 32;
    let sc_idx = half * 8u + group * 2u + is;
    let sc = read_i8(blk_byte + 192u + sc_idx);
    let d = read_f16(blk_byte + 208u);
    return d * f32(sc) * f32(q);
}
"#,
    }
}

fn gemv_row_loop(qtype: QuantType) -> &'static str {
    match qtype {
        QuantType::Q4_0 => r#"
        for (var b = 0u; b < num_blocks_k; b = b + 1u) {
            let blk_byte = row_byte_base + b * 18u;
            let d = read_f16(blk_byte);
            let q_byte = read_u8(blk_byte + 2u + (lane & 15u));
            let q = select(q_byte & 0x0Fu, q_byte >> 4u, lane >= 16u);
            let w = (f32(q) - 8.0) * d;
            sum = fma(A[b * 32u + lane], w, sum);
        }
"#,
        QuantType::Q8_0 => r#"
        for (var b = 0u; b < num_blocks_k; b = b + 1u) {
            let blk_byte = row_byte_base + b * 34u;
            let d = read_f16(blk_byte);
            let q = read_i8(blk_byte + 2u + lane);
            sum = fma(A[b * 32u + lane], f32(q) * d, sum);
        }
"#,
        QuantType::Q4_K => r#"
        for (var b = 0u; b < num_blocks_k; b = b + 1u) {
            let blk_byte = row_byte_base + b * 144u;
            let d = read_f16(blk_byte);
            let dmin = read_f16(blk_byte + 2u);
            let sc_base = blk_byte + 4u;
            let s0 = read_u8(sc_base + 0u);
            let s1 = read_u8(sc_base + 1u);
            let s2 = read_u8(sc_base + 2u);
            let s3 = read_u8(sc_base + 3u);
            let s4 = read_u8(sc_base + 4u);
            let s5 = read_u8(sc_base + 5u);
            let s6 = read_u8(sc_base + 6u);
            let s7 = read_u8(sc_base + 7u);
            let s8 = read_u8(sc_base + 8u);
            let s9 = read_u8(sc_base + 9u);
            let s10 = read_u8(sc_base + 10u);
            let s11 = read_u8(sc_base + 11u);

            let sc0 = s0 & 63u;
            let mn0 = s4 & 63u;
            let sc1 = s1 & 63u;
            let mn1 = s5 & 63u;
            let sc2 = s2 & 63u;
            let mn2 = s6 & 63u;
            let sc3 = s3 & 63u;
            let mn3 = s7 & 63u;
            let sc4 = (s8 & 0x0Fu) | ((s0 >> 6u) << 4u);
            let mn4 = (s8 >> 4u) | ((s4 >> 6u) << 4u);
            let sc5 = (s9 & 0x0Fu) | ((s1 >> 6u) << 4u);
            let mn5 = (s9 >> 4u) | ((s5 >> 6u) << 4u);
            let sc6 = (s10 & 0x0Fu) | ((s2 >> 6u) << 4u);
            let mn6 = (s10 >> 4u) | ((s6 >> 6u) << 4u);
            let sc7 = (s11 & 0x0Fu) | ((s3 >> 6u) << 4u);
            let mn7 = (s11 >> 4u) | ((s7 >> 6u) << 4u);

            let a_base = b * 256u + lane;
            let q_base = blk_byte + 16u + lane;

            let q0 = read_u8(q_base);
            sum = fma(A[a_base], d * f32(sc0) * f32(q0 & 0x0Fu) - dmin * f32(mn0), sum);
            sum = fma(A[a_base + 32u], d * f32(sc1) * f32(q0 >> 4u) - dmin * f32(mn1), sum);

            let q1 = read_u8(q_base + 32u);
            sum = fma(A[a_base + 64u], d * f32(sc2) * f32(q1 & 0x0Fu) - dmin * f32(mn2), sum);
            sum = fma(A[a_base + 96u], d * f32(sc3) * f32(q1 >> 4u) - dmin * f32(mn3), sum);

            let q2 = read_u8(q_base + 64u);
            sum = fma(A[a_base + 128u], d * f32(sc4) * f32(q2 & 0x0Fu) - dmin * f32(mn4), sum);
            sum = fma(A[a_base + 160u], d * f32(sc5) * f32(q2 >> 4u) - dmin * f32(mn5), sum);

            let q3 = read_u8(q_base + 96u);
            sum = fma(A[a_base + 192u], d * f32(sc6) * f32(q3 & 0x0Fu) - dmin * f32(mn6), sum);
            sum = fma(A[a_base + 224u], d * f32(sc7) * f32(q3 >> 4u) - dmin * f32(mn7), sum);
        }
"#,
        QuantType::Q6_K => r#"
        let is = lane >> 4u;
        for (var b = 0u; b < num_blocks_k; b = b + 1u) {
            let blk_byte = row_byte_base + b * 210u;
            let d = read_f16(blk_byte + 208u);
            for (var half = 0u; half < 2u; half = half + 1u) {
                let ql_lo = read_u8(blk_byte + half * 64u + lane);
                let ql_hi = read_u8(blk_byte + half * 64u + lane + 32u);
                let qh_b = read_u8(blk_byte + 128u + half * 32u + lane);
                let sc_off = blk_byte + 192u + half * 8u + is;
                let sc0 = f32(read_i8(sc_off));
                let sc1 = f32(read_i8(sc_off + 2u));
                let sc2 = f32(read_i8(sc_off + 4u));
                let sc3 = f32(read_i8(sc_off + 6u));
                let q1 = f32(i32((ql_lo & 0x0Fu) | ((qh_b & 3u) << 4u)) - 32);
                let q2 = f32(i32((ql_hi & 0x0Fu) | (((qh_b >> 2u) & 3u) << 4u)) - 32);
                let q3 = f32(i32((ql_lo >> 4u) | (((qh_b >> 4u) & 3u) << 4u)) - 32);
                let q4 = f32(i32((ql_hi >> 4u) | (((qh_b >> 6u) & 3u) << 4u)) - 32);
                let a_base = b * 256u + half * 128u + lane;
                let hsum = fma(A[a_base], sc0 * q1,
                           fma(A[a_base + 32u], sc1 * q2,
                           fma(A[a_base + 64u], sc2 * q3,
                               A[a_base + 96u] * (sc3 * q4))));
                sum = fma(d, hsum, sum);
            }
        }
"#,
    }
}

/// Generates the portable (`Capabilities::empty()`) full dequantize WGSL shader for `qtype`.
pub fn dequantize_f32_wgsl(qtype: QuantType) -> String {
    let dequant = dequant_at_fn(qtype);
    format!(
        r#"struct Params {{
    num_elements: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}}

@group(0) @binding(0) var<storage, read_write> B_Q: array<u32>;
@group(0) @binding(1) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
{QUANT_READ_PRELUDE}
{dequant}
@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let idx = gid.x + gid.y * (nwg.x * 256u);
    if (idx >= p.num_elements) {{ return; }}
    let blk = idx / BLOCK_SIZE;
    let elem = idx % BLOCK_SIZE;
    OUT[idx] = dequant_at(blk * BLOCK_BYTES, elem);
}}
"#
    )
}

/// Generates the Decode GEMV (`M == 1`, `A: [1, K] @ B_Q: [N, K]^T -> OUT: [1, N]`) WGSL shader.
///
/// When `subgroup == false`, validates with `Capabilities::empty()`.
/// When `subgroup == true`, uses `subgroupAdd` and validates with `Capabilities::SUBGROUP`.
pub fn gemv_quant_wgsl(qtype: QuantType, subgroup: bool) -> String {
    let bs = qtype.block_size() as u32;
    let bb = qtype.block_bytes() as u32;
    let body = gemv_row_loop(qtype);
    if subgroup {
        format!(
            r#"struct Params {{
    params: vec4<u32>,
}}

@group(0) @binding(0) var<storage, read_write> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B_Q: array<u32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
{QUANT_READ_PRELUDE}
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_invocation_id) lane: u32,
) {{
    let N = p.params.y;
    let K = p.params.z;
    let wg_idx = wid.x + wid.y * nwg.x;
    let local_row = lid.x / 32u;
    let row = wg_idx * 8u + local_row;
    let num_blocks_k = K / {bs}u;

    var sum = 0.0;
    if (row < N) {{
        let row_byte_base = row * num_blocks_k * {bb}u;
{body}
    }}
    let total = subgroupAdd(sum);
    if (lane == 0u && row < N) {{
        OUT[row] = total;
    }}
}}
"#
        )
    } else {
        format!(
            r#"struct Params {{
    params: vec4<u32>,
}}

@group(0) @binding(0) var<storage, read_write> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B_Q: array<u32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> partial: array<f32, 256>;
{QUANT_READ_PRELUDE}
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let N = p.params.y;
    let K = p.params.z;
    let wg_idx = wid.x + wid.y * nwg.x;
    let local_row = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wg_idx * 8u + local_row;
    let num_blocks_k = K / {bs}u;

    var sum = 0.0;
    if (row < N) {{
        let row_byte_base = row * num_blocks_k * {bb}u;
{body}
    }}
    partial[lid.x] = sum;
    workgroupBarrier();

    if (lane < 16u) {{ partial[lid.x] = partial[lid.x] + partial[lid.x + 16u]; }}
    workgroupBarrier();
    if (lane < 8u) {{ partial[lid.x] = partial[lid.x] + partial[lid.x + 8u]; }}
    workgroupBarrier();
    if (lane < 4u) {{ partial[lid.x] = partial[lid.x] + partial[lid.x + 4u]; }}
    workgroupBarrier();
    if (lane < 2u) {{ partial[lid.x] = partial[lid.x] + partial[lid.x + 2u]; }}
    workgroupBarrier();
    if (lane < 1u) {{ partial[lid.x] = partial[lid.x] + partial[lid.x + 1u]; }}
    workgroupBarrier();

    if (lane == 0u && row < N) {{
        OUT[row] = partial[lid.x];
    }}
}}
"#
        )
    }
}

/// Generates the 16x16 tiled Prefill GEMM (`A: [M, K] @ B_Q: [N, K]^T -> OUT: [M, N]`) WGSL shader.
/// Validates with `Capabilities::empty()`.
pub fn gemm_tiled16_quant_wgsl(qtype: QuantType) -> String {
    let dequant = dequant_at_fn(qtype);
    format!(
        r#"struct Params {{
    params: vec4<u32>,
}}

@group(0) @binding(0) var<storage, read_write> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B_Q: array<u32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;
{QUANT_READ_PRELUDE}
{dequant}
@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let M = p.params.x;
    let N = p.params.y;
    let K = p.params.z;
    let num_blocks_k = K / BLOCK_SIZE;
    let row = (wid.y + wid.z * nwg.y) * 16u + lid.y;
    let col = wid.x * 16u + lid.x;

    var acc = 0.0;
    let tiles = (K + 15u) / 16u;
    for (var t = 0u; t < tiles; t = t + 1u) {{
        let ka = t * 16u + lid.x;
        var va = 0.0;
        if (row < M && ka < K) {{ va = A[row * K + ka]; }}
        tile_a[lid.y * 16u + lid.x] = va;

        let kb = t * 16u + lid.y;
        var vb = 0.0;
        if (kb < K && col < N) {{
            let blk = col * num_blocks_k + (kb / BLOCK_SIZE);
            let elem = kb % BLOCK_SIZE;
            vb = dequant_at(blk * BLOCK_BYTES, elem);
        }}
        tile_b[lid.y * 16u + lid.x] = vb;

        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk = kk + 1u) {{
            acc = fma(tile_a[lid.y * 16u + kk], tile_b[kk * 16u + lid.x], acc);
        }}
        workgroupBarrier();
    }}
    if (row < M && col < N) {{
        OUT[row * N + col] = acc;
    }}
}}
"#
    )
}

/// Generates the quantized Embedding Gather WGSL shader for `qtype`.
/// Validates with `Capabilities::empty()`.
pub fn embedding_quant_wgsl(qtype: QuantType) -> String {
    let dequant = dequant_at_fn(qtype);
    format!(
        r#"struct Params {{
    vocab_size: u32,
    hidden_dim: u32,
    num_tokens: u32,
    total: u32,
}}

@group(0) @binding(0) var<storage, read_write> B_Q: array<u32>;
@group(0) @binding(1) var<storage, read_write> INDICES: array<i32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
{QUANT_READ_PRELUDE}
{dequant}
@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let idx = gid.x + gid.y * (nwg.x * 256u);
    if (idx >= p.total) {{ return; }}

    let tok = idx / p.hidden_dim;
    let col = idx % p.hidden_dim;
    let row = INDICES[tok];
    if (row < 0 || u32(row) >= p.vocab_size) {{
        OUT[idx] = bitcast<f32>(0x7fc00000u);
    }} else {{
        let blocks_per_row = p.hidden_dim / BLOCK_SIZE;
        let blk = u32(row) * blocks_per_row + (col / BLOCK_SIZE);
        let elem = col % BLOCK_SIZE;
        OUT[idx] = dequant_at(blk * BLOCK_BYTES, elem);
    }}
}}
"#
    )
}
