//! Portable (`Capabilities::empty()`) and subgroup (`Capabilities::SUBGROUP`) WGSL
//! shader generators for `Q4_0`, `Q8_0`, `Q4_K`, and `Q6_K`:
//! - Coalesced `u32` word-load Decode GEMV (`M = 1`, wave32 / wave64 / hybrid)
//! - Cooperative-dequant `64x64` (`BK=32`, 4x4 register tile) Prefill GEMM (`M > 1`)
//! - Portable `16x16` Prefill fallback, full dequantize, and Embedding Gather.

use crate::engine::SubgroupVariant;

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

fn read_u32_at(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    let rem = byte_off & 3u;
    if (rem == 0u) {
        return B_Q[w];
    }
    let lo = B_Q[w];
    let hi = B_Q[w + 1u];
    let sh = rem * 8u;
    return (lo >> sh) | (hi << (32u - sh));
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

fn gemv_row_loop_u32(qtype: QuantType, lanes: u32) -> String {
    match qtype {
        QuantType::Q4_0 => {
            let blks_per_iter = lanes / 4;
            format!(
                r#"        let w_idx = lane & 3u;
        for (var b_base = 0u; b_base < num_blocks_k; b_base = b_base + {blks_per_iter}u) {{
            let b = b_base + (lane >> 2u);
            if (b < num_blocks_k) {{
                let blk_byte = row_byte_base + b * 18u;
                let d = read_f16(blk_byte);
                let w = read_u32_at(blk_byte + 2u + w_idx * 4u);
                let q_lo = vec4<f32>(
                    f32(w & 0x0Fu),
                    f32((w >> 8u) & 0x0Fu),
                    f32((w >> 16u) & 0x0Fu),
                    f32((w >> 24u) & 0x0Fu)
                );
                let q_hi = vec4<f32>(
                    f32((w >> 4u) & 0x0Fu),
                    f32((w >> 12u) & 0x0Fu),
                    f32((w >> 20u) & 0x0Fu),
                    f32((w >> 28u) & 0x0Fu)
                );
                let a_lo = A[b * 8u + w_idx];
                let a_hi = A[b * 8u + 4u + w_idx];
                let q_dot = dot(a_lo, q_lo) + dot(a_hi, q_hi);
                let a_sum = a_lo.x + a_lo.y + a_lo.z + a_lo.w + a_hi.x + a_hi.y + a_hi.z + a_hi.w;
                sum = fma(d, fma(-8.0, a_sum, q_dot), sum);
            }}
        }}
"#
            )
        }
        QuantType::Q8_0 => {
            let blks_per_iter = lanes / 8;
            format!(
                r#"        let w_idx = lane & 7u;
        for (var b_base = 0u; b_base < num_blocks_k; b_base = b_base + {blks_per_iter}u) {{
            let b = b_base + (lane >> 3u);
            if (b < num_blocks_k) {{
                let blk_byte = row_byte_base + b * 34u;
                let d = read_f16(blk_byte);
                let w = read_u32_at(blk_byte + 2u + w_idx * 4u);
                let q4 = vec4<f32>(
                    f32(i32(w << 24u) >> 24u),
                    f32(i32(w << 16u) >> 24u),
                    f32(i32(w << 8u) >> 24u),
                    f32(i32(w) >> 24u)
                );
                let a4 = A[b * 8u + w_idx];
                sum = fma(d, dot(a4, q4), sum);
            }}
        }}
"#
            )
        }
        QuantType::Q4_K => {
            let step = if lanes == 64 { "2u" } else { "1u" };
            let b_decl = if lanes == 64 {
                "let b = b_base + (lane >> 5u);\n            if (b < num_blocks_k) {"
            } else {
                "let b = b_base;\n            {"
            };
            format!(
                r#"        let lane32 = lane & 31u;
        let chunk = lane32 >> 3u;
        let w_in_chunk = lane32 & 7u;
        let row_u32_base = row * num_blocks_k * 36u;
        for (var b_base = 0u; b_base < num_blocks_k; b_base = b_base + {step}) {{
            {b_decl}
                let blk_u32 = row_u32_base + b * 36u;
                let w0 = B_Q[blk_u32];
                let d = f16_to_f32(w0 & 0xFFFFu);
                let dmin = f16_to_f32(w0 >> 16u);
                let s0 = B_Q[blk_u32 + 1u];
                let s1 = B_Q[blk_u32 + 2u];
                let s2 = B_Q[blk_u32 + 3u];

                var sc_lo: u32;
                var sc_hi: u32;
                var mn_lo: u32;
                var mn_hi: u32;
                if (chunk < 2u) {{
                    let sh = chunk * 16u;
                    let w_sc = s0 >> sh;
                    let w_mn = s1 >> sh;
                    sc_lo = w_sc & 0x3Fu;
                    sc_hi = (w_sc >> 8u) & 0x3Fu;
                    mn_lo = w_mn & 0x3Fu;
                    mn_hi = (w_mn >> 8u) & 0x3Fu;
                }} else {{
                    let sh = (chunk - 2u) * 16u;
                    let w_hi = s2 >> sh;
                    let w_s0 = s0 >> sh;
                    let w_s1 = s1 >> sh;
                    sc_lo = (w_hi & 0x0Fu) | (((w_s0 >> 6u) & 0x03u) << 4u);
                    mn_lo = ((w_hi >> 4u) & 0x0Fu) | (((w_s1 >> 6u) & 0x03u) << 4u);
                    sc_hi = ((w_hi >> 8u) & 0x0Fu) | (((w_s0 >> 14u) & 0x03u) << 4u);
                    mn_hi = ((w_hi >> 12u) & 0x0Fu) | (((w_s1 >> 14u) & 0x03u) << 4u);
                }}

                let qword = B_Q[blk_u32 + 4u + lane32];
                let q_lo = vec4<f32>(
                    f32(qword & 0x0Fu),
                    f32((qword >> 8u) & 0x0Fu),
                    f32((qword >> 16u) & 0x0Fu),
                    f32((qword >> 24u) & 0x0Fu)
                );
                let q_hi = vec4<f32>(
                    f32((qword >> 4u) & 0x0Fu),
                    f32((qword >> 12u) & 0x0Fu),
                    f32((qword >> 20u) & 0x0Fu),
                    f32((qword >> 28u) & 0x0Fu)
                );
                let a_idx = b * 64u + chunk * 16u + w_in_chunk;
                let a_lo = A[a_idx];
                let a_hi = A[a_idx + 8u];
                let a_lo_sum = a_lo.x + a_lo.y + a_lo.z + a_lo.w;
                let a_hi_sum = a_hi.x + a_hi.y + a_hi.z + a_hi.w;
                sum = fma(d * f32(sc_lo), dot(a_lo, q_lo), fma(-dmin * f32(mn_lo), a_lo_sum, sum));
                sum = fma(d * f32(sc_hi), dot(a_hi, q_hi), fma(-dmin * f32(mn_hi), a_hi_sum, sum));
            }}
        }}
"#
            )
        }
        QuantType::Q6_K => {
            let step = if lanes == 64 { "2u" } else { "1u" };
            let b_decl = if lanes == 64 {
                "let b = b_base + (lane >> 5u);\n            if (b < num_blocks_k) {"
            } else {
                "let b = b_base;\n            {"
            };
            format!(
                r#"        let lane32 = lane & 31u;
        let is = lane32 >> 4u;
        let sc_sh = is * 8u;
        for (var b_base = 0u; b_base < num_blocks_k; b_base = b_base + {step}) {{
            {b_decl}
                let blk_byte = row_byte_base + b * 210u;
                let d = read_f16(blk_byte + 208u);
                for (var half = 0u; half < 2u; half = half + 1u) {{
                    let ql_lo = read_u8(blk_byte + half * 64u + lane32);
                    let ql_hi = read_u8(blk_byte + half * 64u + lane32 + 32u);
                    let qh_b = read_u8(blk_byte + 128u + half * 32u + lane32);
                    let sc_base = blk_byte + 192u + half * 8u;
                    let sc_w0 = read_u32_at(sc_base);
                    let sc_w1 = read_u32_at(sc_base + 4u);
                    let sc0 = f32(i32((sc_w0 >> sc_sh) << 24u) >> 24u);
                    let sc1 = f32(i32((sc_w0 >> (sc_sh + 16u)) << 24u) >> 24u);
                    let sc2 = f32(i32((sc_w1 >> sc_sh) << 24u) >> 24u);
                    let sc3 = f32(i32((sc_w1 >> (sc_sh + 16u)) << 24u) >> 24u);
                    let q1 = f32(i32((ql_lo & 0x0Fu) | ((qh_b & 3u) << 4u)) - 32);
                    let q2 = f32(i32((ql_hi & 0x0Fu) | (((qh_b >> 2u) & 3u) << 4u)) - 32);
                    let q3 = f32(i32((ql_lo >> 4u) | (((qh_b >> 4u) & 3u) << 4u)) - 32);
                    let q4 = f32(i32((ql_hi >> 4u) | (((qh_b >> 6u) & 3u) << 4u)) - 32);
                    let a_base = b * 256u + half * 128u + lane32;
                    let hsum = fma(A[a_base], sc0 * q1,
                               fma(A[a_base + 32u], sc1 * q2,
                               fma(A[a_base + 64u], sc2 * q3,
                                   A[a_base + 96u] * (sc3 * q4))));
                    sum = fma(d, hsum, sum);
                }}
            }}
        }}
"#
            )
        }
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

/// Generates the coalesced `u32` Decode GEMV (`M == 1`) shader for any hardware subgroup mode.
pub fn gemv_quant_variant_wgsl(qtype: QuantType, sg: Option<SubgroupVariant>) -> String {
    let bs = qtype.block_size() as u32;
    let bb = qtype.block_bytes() as u32;
    let a_elem = if matches!(qtype, QuantType::Q6_K) { "f32" } else { "vec4<f32>" };
    let lanes = sg.map_or(32, SubgroupVariant::lanes_per_row);
    let rows_per_wg = 256 / lanes;
    let body = gemv_row_loop_u32(qtype, lanes);

    let reduction_block = match sg {
        Some(SubgroupVariant::FixedWave(_)) => r#"    let total = subgroupAdd(sum);
    if (sg_lane == 0u && row < N) {
        OUT[row] = total;
    }"#
        .to_owned(),
        Some(SubgroupVariant::HybridWave(_)) => format!(
            r#"    let sg_sum = subgroupAdd(sum);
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
    }}"#
        ),
        None => r#"    partial[lid.x] = sum;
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
    }"#
        .to_owned(),
    };

    let smem_decl = match sg {
        Some(SubgroupVariant::FixedWave(_)) => String::new(),
        Some(SubgroupVariant::HybridWave(_)) => "\nvar<workgroup> smem: array<f32, 128>;\n".to_owned(),
        None => "\nvar<workgroup> partial: array<f32, 256>;\n".to_owned(),
    };

    let builtins = match sg {
        Some(SubgroupVariant::FixedWave(_)) => {
            "\n    @builtin(workgroup_id) wid: vec3<u32>,\n    @builtin(local_invocation_id) lid: vec3<u32>,\n    @builtin(num_workgroups) nwg: vec3<u32>,\n    @builtin(subgroup_invocation_id) sg_lane: u32,"
        }
        Some(SubgroupVariant::HybridWave(_)) => {
            "\n    @builtin(workgroup_id) wid: vec3<u32>,\n    @builtin(local_invocation_id) lid: vec3<u32>,\n    @builtin(num_workgroups) nwg: vec3<u32>,\n    @builtin(subgroup_size) sg_size: u32,\n    @builtin(subgroup_invocation_id) sg_lane: u32,"
        }
        None => {
            "\n    @builtin(workgroup_id) wid: vec3<u32>,\n    @builtin(local_invocation_id) lid: vec3<u32>,\n    @builtin(num_workgroups) nwg: vec3<u32>,"
        }
    };

    format!(
        r#"struct Params {{
    params: vec4<u32>,
}}

@group(0) @binding(0) var<storage, read_write> A: array<{a_elem}>;
@group(0) @binding(1) var<storage, read_write> B_Q: array<u32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
{smem_decl}{QUANT_READ_PRELUDE}
@compute @workgroup_size(256)
fn main({builtins}
) {{
    let N = p.params.y;
    let K = p.params.z;
    let wg_idx = wid.x + wid.y * nwg.x;
    let local_row = lid.x / {lanes}u;
    let lane = lid.x % {lanes}u;
    let row = wg_idx * {rows_per_wg}u + local_row;
    let num_blocks_k = K / {bs}u;

    var sum = 0.0;
    if (row < N) {{
        let row_byte_base = row * num_blocks_k * {bb}u;
{body}
    }}
{reduction_block}
}}
"#
    )
}

/// Generates the Decode GEMV (`M == 1`, `A: [1, K] @ B_Q: [N, K]^T -> OUT: [1, N]`) WGSL shader.
///
/// When `subgroup == false`, validates with `Capabilities::empty()`.
/// When `subgroup == true`, uses `subgroupAdd` and validates with `Capabilities::SUBGROUP`.
pub fn gemv_quant_wgsl(qtype: QuantType, subgroup: bool) -> String {
    let sg = if subgroup { Some(SubgroupVariant::FixedWave(32)) } else { None };
    gemv_quant_variant_wgsl(qtype, sg)
}

fn tile_b_coop_dequant_body(qtype: QuantType) -> &'static str {
    match qtype {
        QuantType::Q4_0 => r#"
        if (gn < N) {
            let blk_byte = (gn * (K >> 5u) + (k0 >> 5u)) * 18u;
            let d = read_f16(blk_byte);
            let byte_off = blk_byte + 2u + (qtr & 1u) * 8u;
            let w0 = read_u32_at(byte_off);
            let w1 = read_u32_at(byte_off + 4u);
            let nsh = select(0u, 4u, qtr >= 2u);
            Bs[b_kbase + col_local] = (f32((w0 >> nsh) & 0x0Fu) - 8.0) * d;
            Bs[b_kbase + 64u + col_local] = (f32((w0 >> (nsh + 8u)) & 0x0Fu) - 8.0) * d;
            Bs[b_kbase + 128u + col_local] = (f32((w0 >> (nsh + 16u)) & 0x0Fu) - 8.0) * d;
            Bs[b_kbase + 192u + col_local] = (f32((w0 >> (nsh + 24u)) & 0x0Fu) - 8.0) * d;
            Bs[b_kbase + 256u + col_local] = (f32((w1 >> nsh) & 0x0Fu) - 8.0) * d;
            Bs[b_kbase + 320u + col_local] = (f32((w1 >> (nsh + 8u)) & 0x0Fu) - 8.0) * d;
            Bs[b_kbase + 384u + col_local] = (f32((w1 >> (nsh + 16u)) & 0x0Fu) - 8.0) * d;
            Bs[b_kbase + 448u + col_local] = (f32((w1 >> (nsh + 24u)) & 0x0Fu) - 8.0) * d;
        }
"#,
        QuantType::Q8_0 => r#"
        if (gn < N) {
            let blk_byte = (gn * (K >> 5u) + (k0 >> 5u)) * 34u;
            let d = read_f16(blk_byte);
            let byte_off = blk_byte + 2u + qtr * 8u;
            let w0 = read_u32_at(byte_off);
            let w1 = read_u32_at(byte_off + 4u);
            Bs[b_kbase + col_local] = f32(i32(w0 << 24u) >> 24u) * d;
            Bs[b_kbase + 64u + col_local] = f32(i32(w0 << 16u) >> 24u) * d;
            Bs[b_kbase + 128u + col_local] = f32(i32(w0 << 8u) >> 24u) * d;
            Bs[b_kbase + 192u + col_local] = f32(i32(w0) >> 24u) * d;
            Bs[b_kbase + 256u + col_local] = f32(i32(w1 << 24u) >> 24u) * d;
            Bs[b_kbase + 320u + col_local] = f32(i32(w1 << 16u) >> 24u) * d;
            Bs[b_kbase + 384u + col_local] = f32(i32(w1 << 8u) >> 24u) * d;
            Bs[b_kbase + 448u + col_local] = f32(i32(w1) >> 24u) * d;
        }
"#,
        QuantType::Q4_K => r#"
        if (gn < N) {
            let blk_u32 = (gn * (K >> 8u) + (k0 >> 8u)) * 36u;
            let w_dm = B_Q[blk_u32];
            let d = f16_to_f32(w_dm & 0xFFFFu);
            let dmin = f16_to_f32(w_dm >> 16u);
            let sub = (k0 & 255u) >> 5u;
            let chunk = sub >> 1u;
            let nsh = (sub & 1u) * 4u;
            var sc: u32;
            var mn: u32;
            if (sub < 4u) {
                let bshift = (sub & 3u) * 8u;
                sc = (B_Q[blk_u32 + 1u] >> bshift) & 0x3Fu;
                mn = (B_Q[blk_u32 + 2u] >> bshift) & 0x3Fu;
            } else {
                let bshift = (sub - 4u) * 8u;
                let bhi = (B_Q[blk_u32 + 3u] >> bshift) & 0xFFu;
                let s0_top = ((B_Q[blk_u32 + 1u] >> bshift) >> 6u) & 0x03u;
                let s1_top = ((B_Q[blk_u32 + 2u] >> bshift) >> 6u) & 0x03u;
                sc = (bhi & 0x0Fu) | (s0_top << 4u);
                mn = (bhi >> 4u) | (s1_top << 4u);
            }
            let d_sc = d * f32(sc);
            let dmin_mn = dmin * f32(mn);
            let qs_idx = blk_u32 + 4u + chunk * 8u + qtr * 2u;
            let w0 = B_Q[qs_idx];
            let w1 = B_Q[qs_idx + 1u];
            Bs[b_kbase + col_local] = fma(d_sc, f32((w0 >> nsh) & 0x0Fu), -dmin_mn);
            Bs[b_kbase + 64u + col_local] = fma(d_sc, f32((w0 >> (nsh + 8u)) & 0x0Fu), -dmin_mn);
            Bs[b_kbase + 128u + col_local] = fma(d_sc, f32((w0 >> (nsh + 16u)) & 0x0Fu), -dmin_mn);
            Bs[b_kbase + 192u + col_local] = fma(d_sc, f32((w0 >> (nsh + 24u)) & 0x0Fu), -dmin_mn);
            Bs[b_kbase + 256u + col_local] = fma(d_sc, f32((w1 >> nsh) & 0x0Fu), -dmin_mn);
            Bs[b_kbase + 320u + col_local] = fma(d_sc, f32((w1 >> (nsh + 8u)) & 0x0Fu), -dmin_mn);
            Bs[b_kbase + 384u + col_local] = f32((w1 >> (nsh + 16u)) & 0x0Fu) * d_sc - dmin_mn;
            Bs[b_kbase + 448u + col_local] = f32((w1 >> (nsh + 24u)) & 0x0Fu) * d_sc - dmin_mn;
        }
"#,
        QuantType::Q6_K => r#"
        if (gn < N) {
            let blk_byte = (gn * (K >> 8u) + (k0 >> 8u)) * 210u;
            let sub = (k0 & 255u) >> 5u;
            let half = sub >> 2u;
            let group = sub & 3u;
            let is = qtr >> 1u;
            let d = read_f16(blk_byte + 208u);
            let sc = f32(read_i8(blk_byte + 192u + half * 8u + group * 2u + is));
            let d_sc = d * sc;
            let ql_off = blk_byte + half * 64u + select(0u, 32u, (group & 1u) != 0u) + qtr * 8u;
            let qh_off = blk_byte + 128u + half * 32u + qtr * 8u;
            let ql_w0 = read_u32_at(ql_off);
            let ql_w1 = read_u32_at(ql_off + 4u);
            let qh_w0 = read_u32_at(qh_off);
            let qh_w1 = read_u32_at(qh_off + 4u);
            let ql_sh = select(0u, 4u, group >= 2u);
            let qh_sh = group * 2u;
            for (var i = 0u; i < 4u; i = i + 1u) {
                let bsh = i * 8u;
                let n0 = (ql_w0 >> (bsh + ql_sh)) & 0x0Fu;
                let h0 = (qh_w0 >> (bsh + qh_sh)) & 0x03u;
                Bs[b_kbase + i * 64u + col_local] = d_sc * f32(i32(n0 | (h0 << 4u)) - 32);

                let n1 = (ql_w1 >> (bsh + ql_sh)) & 0x0Fu;
                let h1 = (qh_w1 >> (bsh + qh_sh)) & 0x03u;
                Bs[b_kbase + (i + 4u) * 64u + col_local] = d_sc * f32(i32(n1 | (h1 << 4u)) - 32);
            }
        }
"#,
    }
}

/// Generates the cooperative-dequant `64x64` (`BK = 32`, `4x4` register tile per thread)
/// Prefill GEMM (`A: [M, K] @ B_Q: [N, K]^T -> OUT: [M, N]`) WGSL shader.
///
/// Uses `16 KiB` workgroup storage (`As[2048]` + `Bs[2048]`) and validates with `Capabilities::empty()`.
pub fn gemm_tiled64_quant_wgsl(qtype: QuantType) -> String {
    let b_fill = tile_b_coop_dequant_body(qtype);
    format!(
        r#"struct Params {{
    params: vec4<u32>,
}}

@group(0) @binding(0) var<storage, read_write> A: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> B_Q: array<u32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> As: array<f32, 2048>;
var<workgroup> Bs: array<f32, 2048>;
{QUANT_READ_PRELUDE}
@compute @workgroup_size(16, 16)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let M = p.params.x;
    let N = p.params.y;
    let K = p.params.z;
    let K4 = K >> 2u;
    let row0 = (wid.y + wid.z * nwg.y) * 64u;
    let col0 = wid.x * 64u;
    let tx = lid.x;
    let ty = lid.y;
    let li = ty * 16u + tx;

    var acc: array<vec4<f32>, 4>;
    let tiles = K / 32u;
    let kq = li & 7u;
    let r0_a = li >> 3u;
    let r1_a = r0_a + 32u;
    let a_kbase = kq * 256u;
    let col_local = li >> 2u;
    let qtr = li & 3u;
    let gn = col0 + col_local;
    let b_kbase = qtr * 512u;

    for (var t = 0u; t < tiles; t = t + 1u) {{
        let k0 = t * 32u;
        let ka4 = (k0 >> 2u) + kq;

        var v0 = vec4<f32>(0.0);
        if (row0 + r0_a < M) {{ v0 = A[(row0 + r0_a) * K4 + ka4]; }}
        As[a_kbase + r0_a] = v0.x;
        As[a_kbase + 64u + r0_a] = v0.y;
        As[a_kbase + 128u + r0_a] = v0.z;
        As[a_kbase + 192u + r0_a] = v0.w;

        var v1 = vec4<f32>(0.0);
        if (row0 + r1_a < M) {{ v1 = A[(row0 + r1_a) * K4 + ka4]; }}
        As[a_kbase + r1_a] = v1.x;
        As[a_kbase + 64u + r1_a] = v1.y;
        As[a_kbase + 128u + r1_a] = v1.z;
        As[a_kbase + 192u + r1_a] = v1.w;

        for (var zi = 0u; zi < 8u; zi = zi + 1u) {{
            Bs[b_kbase + zi * 64u + col_local] = 0.0;
        }}
{b_fill}
        workgroupBarrier();

        for (var kk = 0u; kk < 32u; kk = kk + 1u) {{
            let a_off = kk * 64u + ty * 4u;
            let a0 = vec4<f32>(As[a_off]);
            let a1 = vec4<f32>(As[a_off + 1u]);
            let a2 = vec4<f32>(As[a_off + 2u]);
            let a3 = vec4<f32>(As[a_off + 3u]);
            let b_off = kk * 64u + tx * 4u;
            let bv = vec4<f32>(Bs[b_off], Bs[b_off + 1u], Bs[b_off + 2u], Bs[b_off + 3u]);
            acc[0] = fma(a0, bv, acc[0]);
            acc[1] = fma(a1, bv, acc[1]);
            acc[2] = fma(a2, bv, acc[2]);
            acc[3] = fma(a3, bv, acc[3]);
        }}
        workgroupBarrier();
    }}

    let out_c = col0 + tx * 4u;
    for (var ri = 0u; ri < 4u; ri = ri + 1u) {{
        let out_r = row0 + ty * 4u + ri;
        if (out_r < M) {{
            let base = out_r * N + out_c;
            let v = acc[ri];
            if (out_c < N) {{ OUT[base] = v.x; }}
            if (out_c + 1u < N) {{ OUT[base + 1u] = v.y; }}
            if (out_c + 2u < N) {{ OUT[base + 2u] = v.z; }}
            if (out_c + 3u < N) {{ OUT[base + 3u] = v.w; }}
        }}
    }}
}}
"#
    )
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
