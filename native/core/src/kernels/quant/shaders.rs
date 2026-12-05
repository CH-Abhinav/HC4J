//! Portable (`Capabilities::empty()`) and subgroup (`Capabilities::SUBGROUP`) WGSL
//! shader generators for `Q4_0`, `Q8_0`, `Q4_K`, and `Q6_K`:
//! - Multi-row (`N_ROWS = 1 | 2 | 4`) coalesced `u32` word-load Decode GEMV (`M = 1`)
//! - Coalesced direct-`u32` GPU dequantizer to packed `F16` (`dequantize_f16`)
//! - Cooperative-dequant `64x64` (`BK=32`, 4x4 register tile) Prefill GEMM (`M > 1`)
//! - Portable `16x16` Prefill fallback, full `f32` dequantize, and Embedding Gather.

use std::fmt::Write as _;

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

const F16_TO_F32_FN: &str = r#"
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
"#;

fn gemv_multirow_loop_u32(qtype: QuantType, lanes: u32, n_rows: u32) -> String {
    let mut s = String::new();
    match qtype {
        QuantType::Q4_0 => {
            let blks_per_iter = lanes / 4;
            let _ = writeln!(s, "        let row_stride_b = num_blocks_k * 18u;");
            for i in 0..n_rows {
                let _ = writeln!(s, "        let rb{i} = min(base_row + {i}u, N - 1u) * row_stride_b;");
            }
            let _ = writeln!(s, "        let w_idx = lane & 3u;");
            let _ = writeln!(
                s,
                "        for (var b_base = 0u; b_base < num_blocks_k; b_base = b_base + {blks_per_iter}u) {{"
            );
            let _ = writeln!(s, "            let b = b_base + (lane >> 2u);");
            let _ = writeln!(s, "            if (b < num_blocks_k) {{");
            let _ = writeln!(s, "                let a_lo = A[b * 8u + w_idx];");
            let _ = writeln!(s, "                let a_hi = A[b * 8u + 4u + w_idx];");
            let _ = writeln!(
                s,
                "                let a_sum = a_lo.x + a_lo.y + a_lo.z + a_lo.w + a_hi.x + a_hi.y + a_hi.z + a_hi.w;"
            );
            for i in 0..n_rows {
                let _ = writeln!(s, "                {{");
                let _ = writeln!(s, "                    let blk_byte = rb{i} + b * 18u;");
                let _ = writeln!(s, "                    let u32_base = blk_byte >> 2u;");
                let _ = writeln!(s, "                    let is_odd = (blk_byte >> 1u) & 1u;");
                let _ = writeln!(
                    s,
                    "                    let d = f16_to_f32((B_Q[u32_base] >> (is_odd * 16u)) & 0xFFFFu);"
                );
                let _ = writeln!(s, "                    let wi = u32_base + w_idx;");
                let _ = writeln!(s, "                    var w: u32;");
                let _ = writeln!(s, "                    if (is_odd != 0u) {{");
                let _ = writeln!(s, "                        w = B_Q[wi + 1u];");
                let _ = writeln!(s, "                    }} else {{");
                let _ = writeln!(s, "                        w = (B_Q[wi] >> 16u) | (B_Q[wi + 1u] << 16u);");
                let _ = writeln!(s, "                    }}");
                let _ = writeln!(
                    s,
                    "                    let q_lo = vec4<f32>(f32(w & 0x0Fu), f32((w >> 8u) & 0x0Fu), f32((w >> 16u) & 0x0Fu), f32((w >> 24u) & 0x0Fu));"
                );
                let _ = writeln!(
                    s,
                    "                    let q_hi = vec4<f32>(f32((w >> 4u) & 0x0Fu), f32((w >> 12u) & 0x0Fu), f32((w >> 20u) & 0x0Fu), f32((w >> 28u) & 0x0Fu));"
                );
                let _ = writeln!(s, "                    let q_dot = dot(a_lo, q_lo) + dot(a_hi, q_hi);");
                let _ = writeln!(
                    s,
                    "                    acc{i} = fma(d, fma(-8.0, a_sum, q_dot), acc{i});"
                );
                let _ = writeln!(s, "                }}");
            }
            let _ = writeln!(s, "            }}");
            let _ = writeln!(s, "        }}");
        }
        QuantType::Q8_0 => {
            let blks_per_iter = lanes / 8;
            let _ = writeln!(s, "        let row_stride_b = num_blocks_k * 34u;");
            for i in 0..n_rows {
                let _ = writeln!(s, "        let rb{i} = min(base_row + {i}u, N - 1u) * row_stride_b;");
            }
            let _ = writeln!(s, "        let w_idx = lane & 7u;");
            let _ = writeln!(
                s,
                "        for (var b_base = 0u; b_base < num_blocks_k; b_base = b_base + {blks_per_iter}u) {{"
            );
            let _ = writeln!(s, "            let b = b_base + (lane >> 3u);");
            let _ = writeln!(s, "            if (b < num_blocks_k) {{");
            let _ = writeln!(s, "                let a4 = A[b * 8u + w_idx];");
            for i in 0..n_rows {
                let _ = writeln!(s, "                {{");
                let _ = writeln!(s, "                    let blk_byte = rb{i} + b * 34u;");
                let _ = writeln!(s, "                    let u32_base = blk_byte >> 2u;");
                let _ = writeln!(s, "                    let is_odd = (blk_byte >> 1u) & 1u;");
                let _ = writeln!(
                    s,
                    "                    let d = f16_to_f32((B_Q[u32_base] >> (is_odd * 16u)) & 0xFFFFu);"
                );
                let _ = writeln!(s, "                    let wi = u32_base + w_idx;");
                let _ = writeln!(s, "                    var w: u32;");
                let _ = writeln!(s, "                    if (is_odd != 0u) {{");
                let _ = writeln!(s, "                        w = B_Q[wi + 1u];");
                let _ = writeln!(s, "                    }} else {{");
                let _ = writeln!(s, "                        w = (B_Q[wi] >> 16u) | (B_Q[wi + 1u] << 16u);");
                let _ = writeln!(s, "                    }}");
                let _ = writeln!(s, "                    let q4 = vec4<f32>(unpack4xI8(w));");
                let _ = writeln!(s, "                    acc{i} = fma(d, dot(a4, q4), acc{i});");
                let _ = writeln!(s, "                }}");
            }
            let _ = writeln!(s, "            }}");
            let _ = writeln!(s, "        }}");
        }
        QuantType::Q4_K => {
            let step = if lanes == 64 { "2u" } else { "1u" };
            let _ = writeln!(s, "        let lane32 = lane & 31u;");
            let _ = writeln!(s, "        let chunk = lane32 >> 3u;");
            let _ = writeln!(s, "        let w_in_chunk = lane32 & 7u;");
            let _ = writeln!(s, "        let sh = (chunk & 1u) * 16u;");
            let _ = writeln!(s, "        let is_upper = chunk >= 2u;");
            let _ = writeln!(s, "        let row_u32_stride = num_blocks_k * 36u;");
            for i in 0..n_rows {
                let _ = writeln!(s, "        let rb{i} = min(base_row + {i}u, N - 1u) * row_u32_stride;");
            }
            let _ = writeln!(
                s,
                "        for (var b_base = 0u; b_base < num_blocks_k; b_base = b_base + {step}) {{"
            );
            if lanes == 64 {
                let _ = writeln!(s, "            let b = b_base + (lane >> 5u);");
                let _ = writeln!(s, "            if (b < num_blocks_k) {{");
            } else {
                let _ = writeln!(s, "            let b = b_base;");
                let _ = writeln!(s, "            {{");
            }
            let _ = writeln!(s, "                let a_idx = b * 64u + chunk * 16u + w_in_chunk;");
            let _ = writeln!(s, "                let a_lo = A[a_idx];");
            let _ = writeln!(s, "                let a_hi = A[a_idx + 8u];");
            let _ = writeln!(s, "                let a_lo_sum = a_lo.x + a_lo.y + a_lo.z + a_lo.w;");
            let _ = writeln!(s, "                let a_hi_sum = a_hi.x + a_hi.y + a_hi.z + a_hi.w;");
            for i in 0..n_rows {
                let _ = writeln!(s, "                {{");
                let _ = writeln!(s, "                    let blk_u32 = rb{i} + b * 36u;");
                let _ = writeln!(s, "                    let w0 = B_Q[blk_u32];");
                let _ = writeln!(s, "                    let d = f16_to_f32(w0 & 0xFFFFu);");
                let _ = writeln!(s, "                    let dmin = f16_to_f32(w0 >> 16u);");
                let _ = writeln!(s, "                    let ws0 = (B_Q[blk_u32 + 1u] >> sh) & 0xFFFFu;");
                let _ = writeln!(s, "                    let ws1 = (B_Q[blk_u32 + 2u] >> sh) & 0xFFFFu;");
                let _ = writeln!(s, "                    var sc_lo: u32;");
                let _ = writeln!(s, "                    var sc_hi: u32;");
                let _ = writeln!(s, "                    var mn_lo: u32;");
                let _ = writeln!(s, "                    var mn_hi: u32;");
                let _ = writeln!(s, "                    if (!is_upper) {{");
                let _ = writeln!(s, "                        sc_lo = ws0 & 0x3Fu;");
                let _ = writeln!(s, "                        sc_hi = (ws0 >> 8u) & 0x3Fu;");
                let _ = writeln!(s, "                        mn_lo = ws1 & 0x3Fu;");
                let _ = writeln!(s, "                        mn_hi = (ws1 >> 8u) & 0x3Fu;");
                let _ = writeln!(s, "                    }} else {{");
                let _ = writeln!(s, "                        let ws2 = (B_Q[blk_u32 + 3u] >> sh) & 0xFFFFu;");
                let _ = writeln!(
                    s,
                    "                        sc_lo = (ws2 & 0x0Fu) | (((ws0 >> 6u) & 0x03u) << 4u);"
                );
                let _ = writeln!(
                    s,
                    "                        mn_lo = ((ws2 >> 4u) & 0x0Fu) | (((ws1 >> 6u) & 0x03u) << 4u);"
                );
                let _ = writeln!(
                    s,
                    "                        sc_hi = ((ws2 >> 8u) & 0x0Fu) | (((ws0 >> 14u) & 0x03u) << 4u);"
                );
                let _ = writeln!(
                    s,
                    "                        mn_hi = ((ws2 >> 12u) & 0x0Fu) | (((ws1 >> 14u) & 0x03u) << 4u);"
                );
                let _ = writeln!(s, "                    }}");
                let _ = writeln!(s, "                    let qword = B_Q[blk_u32 + 4u + lane32];");
                let _ = writeln!(
                    s,
                    "                    let q_lo = vec4<f32>(f32(qword & 0x0Fu), f32((qword >> 8u) & 0x0Fu), f32((qword >> 16u) & 0x0Fu), f32((qword >> 24u) & 0x0Fu));"
                );
                let _ = writeln!(
                    s,
                    "                    let q_hi = vec4<f32>(f32((qword >> 4u) & 0x0Fu), f32((qword >> 12u) & 0x0Fu), f32((qword >> 20u) & 0x0Fu), f32((qword >> 28u) & 0x0Fu));"
                );
                let _ = writeln!(
                    s,
                    "                    acc{i} = fma(d * f32(sc_lo), dot(a_lo, q_lo), fma(-dmin * f32(mn_lo), a_lo_sum, acc{i}));"
                );
                let _ = writeln!(
                    s,
                    "                    acc{i} = fma(d * f32(sc_hi), dot(a_hi, q_hi), fma(-dmin * f32(mn_hi), a_hi_sum, acc{i}));"
                );
                let _ = writeln!(s, "                }}");
            }
            let _ = writeln!(s, "            }}");
            let _ = writeln!(s, "        }}");
        }
        QuantType::Q6_K => {
            let step = if lanes == 64 { "2u" } else { "1u" };
            let _ = writeln!(s, "        let lane32 = lane & 31u;");
            let _ = writeln!(s, "        let group = lane32 >> 3u;");
            let _ = writeln!(s, "        let l4 = lane32 & 7u;");
            let _ = writeln!(s, "        let ql_sh = select(0u, 4u, group >= 2u);");
            let _ = writeln!(s, "        let qh_sh = group * 2u;");
            let _ = writeln!(s, "        let is_sc = l4 >> 2u;");
            let _ = writeln!(s, "        let row_byte_stride = num_blocks_k * 210u;");
            for i in 0..n_rows {
                let _ = writeln!(s, "        let rb{i} = min(base_row + {i}u, N - 1u) * row_byte_stride;");
            }
            let _ = writeln!(
                s,
                "        for (var b_base = 0u; b_base < num_blocks_k; b_base = b_base + {step}) {{"
            );
            if lanes == 64 {
                let _ = writeln!(s, "            let b = b_base + (lane >> 5u);");
                let _ = writeln!(s, "            if (b < num_blocks_k) {{");
            } else {
                let _ = writeln!(s, "            let b = b_base;");
                let _ = writeln!(s, "            {{");
            }
            for i in 0..n_rows {
                let _ = writeln!(s, "                let byte_base{i} = rb{i} + b * 210u;");
                let _ = writeln!(s, "                let u32_base{i} = byte_base{i} >> 2u;");
                let _ = writeln!(s, "                let is_odd{i} = (byte_base{i} >> 1u) & 1u;");
                let _ = writeln!(
                    s,
                    "                let d{i} = f16_to_f32((B_Q[u32_base{i} + 52u] >> (is_odd{i} * 16u)) & 0xFFFFu);"
                );
            }
            let _ = writeln!(s, "                for (var half = 0u; half < 2u; half = half + 1u) {{");
            let _ = writeln!(s, "                    let a4 = A[b * 64u + half * 32u + lane32];");
            let _ = writeln!(
                s,
                "                    let ql_rel = half * 64u + select(0u, 32u, (group & 1u) != 0u) + l4 * 4u;"
            );
            let _ = writeln!(s, "                    let qh_rel = 128u + half * 32u + l4 * 4u;");
            let _ = writeln!(s, "                    let sc_idx = half * 8u + group * 2u + is_sc;");
            for i in 0..n_rows {
                let _ = writeln!(s, "                    {{");
                let _ = writeln!(s, "                        let sc_pos = sc_idx + is_odd{i} * 2u;");
                let _ = writeln!(s, "                        let sc_w = B_Q[u32_base{i} + 48u + (sc_pos >> 2u)];");
                let _ = writeln!(
                    s,
                    "                        let sc_b = (sc_w >> ((sc_pos & 3u) * 8u)) & 0xFFu;"
                );
                let _ = writeln!(
                    s,
                    "                        let sc = f32(select(i32(sc_b), i32(sc_b) - 256, sc_b >= 128u));"
                );
                let _ = writeln!(s, "                        let ql_wi = u32_base{i} + (ql_rel >> 2u);");
                let _ = writeln!(s, "                        var ql_w = B_Q[ql_wi];");
                let _ = writeln!(
                    s,
                    "                        if (is_odd{i} != 0u) {{ ql_w = (ql_w >> 16u) | (B_Q[ql_wi + 1u] << 16u); }}"
                );
                let _ = writeln!(s, "                        let qh_wi = u32_base{i} + (qh_rel >> 2u);");
                let _ = writeln!(s, "                        var qh_w = B_Q[qh_wi];");
                let _ = writeln!(
                    s,
                    "                        if (is_odd{i} != 0u) {{ qh_w = (qh_w >> 16u) | (B_Q[qh_wi + 1u] << 16u); }}"
                );
                let _ = writeln!(
                    s,
                    "                        let q0 = f32(i32(((ql_w >> ql_sh) & 0x0Fu) | (((qh_w >> qh_sh) & 0x03u) << 4u)) - 32);"
                );
                let _ = writeln!(
                    s,
                    "                        let q1 = f32(i32(((ql_w >> (8u + ql_sh)) & 0x0Fu) | (((qh_w >> (8u + qh_sh)) & 0x03u) << 4u)) - 32);"
                );
                let _ = writeln!(
                    s,
                    "                        let q2 = f32(i32(((ql_w >> (16u + ql_sh)) & 0x0Fu) | (((qh_w >> (16u + qh_sh)) & 0x03u) << 4u)) - 32);"
                );
                let _ = writeln!(
                    s,
                    "                        let q3 = f32(i32(((ql_w >> (24u + ql_sh)) & 0x0Fu) | (((qh_w >> (24u + qh_sh)) & 0x03u) << 4u)) - 32);"
                );
                let _ = writeln!(
                    s,
                    "                        acc{i} = fma(d{i} * sc, dot(a4, vec4<f32>(q0, q1, q2, q3)), acc{i});"
                );
                let _ = writeln!(s, "                    }}");
            }
            let _ = writeln!(s, "                }}");
            let _ = writeln!(s, "            }}");
            let _ = writeln!(s, "        }}");
        }
    }
    s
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

const F32_TO_F16_BITS_FN: &str = r#"
fn f32_to_f16_bits(val: f32) -> u32 {
    let bits = bitcast<u32>(val);
    let sign = (bits >> 16u) & 0x8000u;
    let abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits >= 0x7F800000u) {
        let mant = bits & 0x007FFFFFu;
        if (mant != 0u) {
            return sign | 0x7E00u | max(mant >> 13u, 1u);
        }
        return sign | 0x7C00u;
    }
    if (abs_bits >= 0x47800000u) {
        return sign | 0x7C00u;
    }
    let exp = (bits >> 23u) & 0xFFu;
    let frac = bits & 0x007FFFFFu;
    if (exp < 113u) {
        if (exp < 102u) {
            return sign;
        }
        let full_mant = 0x00800000u | frac;
        let shift = 126u - exp;
        let half_sub = (full_mant >> shift) & 0x03FFu;
        let rem = full_mant & ((1u << shift) - 1u);
        let mid = 1u << (shift - 1u);
        let round_up = select(0u, 1u, rem > mid || (rem == mid && (half_sub & 1u) != 0u));
        return sign + half_sub + round_up;
    }
    let new_exp = exp - 112u;
    let half_mant = frac >> 13u;
    let round_bits = frac & 0x1FFFu;
    let round_up = select(0u, 1u, round_bits > 0x1000u || (round_bits == 0x1000u && (half_mant & 1u) != 0u));
    return sign + (new_exp << 10u) + half_mant + round_up;
}

fn pack_f16_pair_portable(a: f32, b: f32) -> u32 {
    return f32_to_f16_bits(a) | (f32_to_f16_bits(b) << 16u);
}
"#;

/// Returns threads per quantized block used by [`dequantize_f16_wgsl`].
pub const fn dequantize_f16_threads_per_block(qtype: QuantType) -> u32 {
    match qtype {
        QuantType::Q4_0 => 4,
        QuantType::Q8_0 => 8,
        QuantType::Q4_K => 32,
        QuantType::Q6_K => 64,
    }
}

/// Generates a coalesced direct-`u32` GPU dequantizer from `qtype` straight to packed `DType::F16` (`u32` pairs).
/// When `fast_pack == false`, validates cleanly with `Capabilities::empty()`.
/// When `fast_pack == true`, uses hardware `pack2x16float` (`Capabilities::SHADER_FLOAT16_IN_FLOAT32`).
pub fn dequantize_f16_wgsl(qtype: QuantType, fast_pack: bool) -> String {
    let pack_prelude = if fast_pack {
        "\nfn pack_f16_pair(a: f32, b: f32) -> u32 {\n    return pack2x16float(vec2<f32>(a, b));\n}\n".to_owned()
    } else {
        format!(
            "{F32_TO_F16_BITS_FN}\nfn pack_f16_pair(a: f32, b: f32) -> u32 {{\n    return pack_f16_pair_portable(a, b);\n}}\n"
        )
    };

    let body = match qtype {
        QuantType::Q4_0 => r#"
    let blk = tid >> 2u;
    if (blk >= num_blocks) { return; }
    let w_idx = tid & 3u;
    let blk_byte = blk * 18u;
    let u32_base = blk_byte >> 2u;
    let is_odd = (blk_byte >> 1u) & 1u;
    let d = f16_to_f32((B_Q[u32_base] >> (is_odd * 16u)) & 0xFFFFu);
    let wi = u32_base + w_idx;
    var w: u32;
    if (is_odd != 0u) {
        w = B_Q[wi + 1u];
    } else {
        w = (B_Q[wi] >> 16u) | (B_Q[wi + 1u] << 16u);
    }
    let out_base = blk * 16u + w_idx * 2u;
    OUT_F16[out_base] = pack_f16_pair((f32(w & 0x0Fu) - 8.0) * d, (f32((w >> 8u) & 0x0Fu) - 8.0) * d);
    OUT_F16[out_base + 1u] = pack_f16_pair((f32((w >> 16u) & 0x0Fu) - 8.0) * d, (f32((w >> 24u) & 0x0Fu) - 8.0) * d);
    OUT_F16[out_base + 8u] = pack_f16_pair((f32((w >> 4u) & 0x0Fu) - 8.0) * d, (f32((w >> 12u) & 0x0Fu) - 8.0) * d);
    OUT_F16[out_base + 9u] = pack_f16_pair((f32((w >> 20u) & 0x0Fu) - 8.0) * d, (f32((w >> 28u) & 0x0Fu) - 8.0) * d);
"#
        .to_owned(),
        QuantType::Q8_0 => r#"
    let blk = tid >> 3u;
    if (blk >= num_blocks) { return; }
    let w_idx = tid & 7u;
    let blk_byte = blk * 34u;
    let u32_base = blk_byte >> 2u;
    let is_odd = (blk_byte >> 1u) & 1u;
    let d = f16_to_f32((B_Q[u32_base] >> (is_odd * 16u)) & 0xFFFFu);
    let wi = u32_base + w_idx;
    var w: u32;
    if (is_odd != 0u) {
        w = B_Q[wi + 1u];
    } else {
        w = (B_Q[wi] >> 16u) | (B_Q[wi + 1u] << 16u);
    }
    let q4 = vec4<f32>(unpack4xI8(w)) * d;
    let out_base = blk * 16u + w_idx * 2u;
    OUT_F16[out_base] = pack_f16_pair(q4.x, q4.y);
    OUT_F16[out_base + 1u] = pack_f16_pair(q4.z, q4.w);
"#
        .to_owned(),
        QuantType::Q4_K => r#"
    let blk = tid >> 5u;
    if (blk >= num_blocks) { return; }
    let lane = tid & 31u;
    let chunk = lane >> 3u;
    let w_in_chunk = lane & 7u;
    let sh = (chunk & 1u) * 16u;
    let blk_u32 = blk * 36u;
    let w0 = B_Q[blk_u32];
    let d = f16_to_f32(w0 & 0xFFFFu);
    let dmin = f16_to_f32(w0 >> 16u);
    let ws0 = (B_Q[blk_u32 + 1u] >> sh) & 0xFFFFu;
    let ws1 = (B_Q[blk_u32 + 2u] >> sh) & 0xFFFFu;
    var sc_lo: u32;
    var sc_hi: u32;
    var mn_lo: u32;
    var mn_hi: u32;
    if (chunk < 2u) {
        sc_lo = ws0 & 0x3Fu;
        sc_hi = (ws0 >> 8u) & 0x3Fu;
        mn_lo = ws1 & 0x3Fu;
        mn_hi = (ws1 >> 8u) & 0x3Fu;
    } else {
        let ws2 = (B_Q[blk_u32 + 3u] >> sh) & 0xFFFFu;
        sc_lo = (ws2 & 0x0Fu) | (((ws0 >> 6u) & 0x03u) << 4u);
        mn_lo = ((ws2 >> 4u) & 0x0Fu) | (((ws1 >> 6u) & 0x03u) << 4u);
        sc_hi = ((ws2 >> 8u) & 0x0Fu) | (((ws0 >> 14u) & 0x03u) << 4u);
        mn_hi = ((ws2 >> 12u) & 0x0Fu) | (((ws1 >> 14u) & 0x03u) << 4u);
    }
    let d_sc_lo = d * f32(sc_lo);
    let dmin_mn_lo = dmin * f32(mn_lo);
    let d_sc_hi = d * f32(sc_hi);
    let dmin_mn_hi = dmin * f32(mn_hi);
    let qword = B_Q[blk_u32 + 4u + lane];
    let out_base = blk * 128u + chunk * 32u + w_in_chunk * 2u;
    OUT_F16[out_base] = pack_f16_pair(
        fma(d_sc_lo, f32(qword & 0x0Fu), -dmin_mn_lo),
        fma(d_sc_lo, f32((qword >> 8u) & 0x0Fu), -dmin_mn_lo),
    );
    OUT_F16[out_base + 1u] = pack_f16_pair(
        fma(d_sc_lo, f32((qword >> 16u) & 0x0Fu), -dmin_mn_lo),
        fma(d_sc_lo, f32((qword >> 24u) & 0x0Fu), -dmin_mn_lo),
    );
    OUT_F16[out_base + 16u] = pack_f16_pair(
        fma(d_sc_hi, f32((qword >> 4u) & 0x0Fu), -dmin_mn_hi),
        fma(d_sc_hi, f32((qword >> 12u) & 0x0Fu), -dmin_mn_hi),
    );
    OUT_F16[out_base + 17u] = pack_f16_pair(
        fma(d_sc_hi, f32((qword >> 20u) & 0x0Fu), -dmin_mn_hi),
        fma(d_sc_hi, f32((qword >> 28u) & 0x0Fu), -dmin_mn_hi),
    );
"#
        .to_owned(),
        QuantType::Q6_K => r#"
    let blk = tid >> 6u;
    if (blk >= num_blocks) { return; }
    let t64 = tid & 63u;
    let half = t64 >> 5u;
    let lane32 = t64 & 31u;
    let group = lane32 >> 3u;
    let l4 = lane32 & 7u;
    let ql_sh = select(0u, 4u, group >= 2u);
    let qh_sh = group * 2u;
    let byte_base = blk * 210u;
    let u32_base = byte_base >> 2u;
    let is_odd = (byte_base >> 1u) & 1u;
    let d = f16_to_f32((B_Q[u32_base + 52u] >> (is_odd * 16u)) & 0xFFFFu);
    let sc_idx = half * 8u + group * 2u + (l4 >> 2u);
    let sc_pos = sc_idx + is_odd * 2u;
    let sc_w = B_Q[u32_base + 48u + (sc_pos >> 2u)];
    let sc_b = (sc_w >> ((sc_pos & 3u) * 8u)) & 0xFFu;
    let ds = d * f32(select(i32(sc_b), i32(sc_b) - 256, sc_b >= 128u));
    let ql_rel = half * 64u + select(0u, 32u, (group & 1u) != 0u) + l4 * 4u;
    let qh_rel = 128u + half * 32u + l4 * 4u;
    let ql_wi = u32_base + (ql_rel >> 2u);
    var ql_w = B_Q[ql_wi];
    if (is_odd != 0u) { ql_w = (ql_w >> 16u) | (B_Q[ql_wi + 1u] << 16u); }
    let qh_wi = u32_base + (qh_rel >> 2u);
    var qh_w = B_Q[qh_wi];
    if (is_odd != 0u) { qh_w = (qh_w >> 16u) | (B_Q[qh_wi + 1u] << 16u); }
    let q0 = f32(i32(((ql_w >> ql_sh) & 0x0Fu) | (((qh_w >> qh_sh) & 0x03u) << 4u)) - 32);
    let q1 = f32(i32(((ql_w >> (8u + ql_sh)) & 0x0Fu) | (((qh_w >> (8u + qh_sh)) & 0x03u) << 4u)) - 32);
    let q2 = f32(i32(((ql_w >> (16u + ql_sh)) & 0x0Fu) | (((qh_w >> (16u + qh_sh)) & 0x03u) << 4u)) - 32);
    let q3 = f32(i32(((ql_w >> (24u + ql_sh)) & 0x0Fu) | (((qh_w >> (24u + qh_sh)) & 0x03u) << 4u)) - 32);
    let out_base = blk * 128u + half * 64u + lane32 * 2u;
    OUT_F16[out_base] = pack_f16_pair(ds * q0, ds * q1);
    OUT_F16[out_base + 1u] = pack_f16_pair(ds * q2, ds * q3);
"#
        .to_owned(),
    };

    format!(
        r#"struct Params {{
    num_blocks: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}}

@group(0) @binding(0) var<storage, read_write> B_Q: array<u32>;
@group(0) @binding(1) var<storage, read_write> OUT_F16: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;
{F16_TO_F32_FN}{pack_prelude}
@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let tid = gid.x + gid.y * (nwg.x * 256u);
    let num_blocks = p.num_blocks;
{body}
}}
"#
    )
}

/// Generates the multi-row (`n_rows` in `{1, 2, 4}`) coalesced `u32` Decode GEMV (`M == 1`) shader.
pub fn gemv_quant_multirow_wgsl(qtype: QuantType, sg: Option<SubgroupVariant>, n_rows: u32) -> String {
    let n_rows = match n_rows {
        1 | 2 | 4 => n_rows,
        _ => 4,
    };
    let bs = qtype.block_size() as u32;
    let lanes = sg.map_or(32, SubgroupVariant::lanes_per_row);
    let warps_per_wg = if n_rows == 4 { 4 } else { 2 };
    let wg_size = warps_per_wg * lanes;
    let rows_per_wg = warps_per_wg * n_rows;
    let body = gemv_multirow_loop_u32(qtype, lanes, n_rows);

    let mut acc_decls = String::new();
    for i in 0..n_rows {
        let _ = writeln!(acc_decls, "    var acc{i}: f32 = 0.0;");
    }

    let reduction_block = match sg {
        Some(SubgroupVariant::FixedWave(_)) => {
            let mut r = String::new();
            for i in 0..n_rows {
                let _ = writeln!(r, "    let tot{i} = subgroupAdd(acc{i});");
            }
            let _ = writeln!(r, "    if (sg_lane == 0u) {{");
            for i in 0..n_rows {
                let _ = writeln!(r, "        if (base_row + {i}u < N) {{ OUT[base_row + {i}u] = tot{i}; }}");
            }
            let _ = writeln!(r, "    }}");
            r
        }
        Some(SubgroupVariant::HybridWave(_)) => {
            let mut r = String::new();
            for i in 0..n_rows {
                let _ = writeln!(r, "    let sg{i} = subgroupAdd(acc{i});");
            }
            let _ = writeln!(r, "    if (sg_lane == 0u) {{");
            let _ = writeln!(r, "        let s_base = (local_warp * 16u + (lane / sg_size)) * {n_rows}u;");
            for i in 0..n_rows {
                let _ = writeln!(r, "        smem[s_base + {i}u] = sg{i};");
            }
            let _ = writeln!(r, "    }}");
            let _ = writeln!(r, "    workgroupBarrier();");
            let _ = writeln!(r, "    if (lane == 0u) {{");
            let _ = writeln!(r, "        let subs = max(1u, {lanes}u / sg_size);");
            let _ = writeln!(r, "        let s_row_base = local_warp * (16u * {n_rows}u);");
            for i in 0..n_rows {
                let _ = writeln!(r, "        var tot{i}: f32 = 0.0;");
            }
            let _ = writeln!(r, "        for (var si = 0u; si < subs; si = si + 1u) {{");
            let _ = writeln!(r, "            let s_off = s_row_base + si * {n_rows}u;");
            for i in 0..n_rows {
                let _ = writeln!(r, "            tot{i} = tot{i} + smem[s_off + {i}u];");
            }
            let _ = writeln!(r, "        }}");
            for i in 0..n_rows {
                let _ = writeln!(r, "        if (base_row + {i}u < N) {{ OUT[base_row + {i}u] = tot{i}; }}");
            }
            let _ = writeln!(r, "    }}");
            r
        }
        None => {
            let mut r = String::new();
            let _ = writeln!(r, "    let p_base = lid.x * {n_rows}u;");
            for i in 0..n_rows {
                let _ = writeln!(r, "    partial[p_base + {i}u] = acc{i};");
            }
            let _ = writeln!(r, "    workgroupBarrier();");
            for st in [16u32, 8, 4, 2, 1] {
                let _ = writeln!(r, "    if (lane < {st}u) {{");
                let _ = writeln!(r, "        let p_other = (lid.x + {st}u) * {n_rows}u;");
                for i in 0..n_rows {
                    let _ = writeln!(r, "        partial[p_base + {i}u] = partial[p_base + {i}u] + partial[p_other + {i}u];");
                }
                let _ = writeln!(r, "    }}");
                let _ = writeln!(r, "    workgroupBarrier();");
            }
            let _ = writeln!(r, "    if (lane == 0u) {{");
            for i in 0..n_rows {
                let _ = writeln!(r, "        if (base_row + {i}u < N) {{ OUT[base_row + {i}u] = partial[p_base + {i}u]; }}");
            }
            let _ = writeln!(r, "    }}");
            r
        }
    };

    let smem_decl = match sg {
        Some(SubgroupVariant::FixedWave(_)) => String::new(),
        Some(SubgroupVariant::HybridWave(_)) => format!("\nvar<workgroup> smem: array<f32, {}>;\n", warps_per_wg * 16 * n_rows),
        None => format!("\nvar<workgroup> partial: array<f32, {}>;\n", wg_size * n_rows),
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

@group(0) @binding(0) var<storage, read_write> A: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> B_Q: array<u32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
{smem_decl}{F16_TO_F32_FN}
@compute @workgroup_size({wg_size})
fn main({builtins}
) {{
    let N = p.params.y;
    let K = p.params.z;
    let wg_idx = wid.x + wid.y * nwg.x;
    let local_warp = lid.x / {lanes}u;
    let lane = lid.x % {lanes}u;
    let base_row = wg_idx * {rows_per_wg}u + local_warp * {n_rows}u;
    let num_blocks_k = K / {bs}u;

{acc_decls}    if (base_row < N) {{
{body}
    }}
{reduction_block}
}}
"#
    )
}

/// Generates the coalesced `u32` Decode GEMV (`M == 1`, `N_ROWS = 4`) shader for any hardware subgroup mode.
pub fn gemv_quant_variant_wgsl(qtype: QuantType, sg: Option<SubgroupVariant>) -> String {
    gemv_quant_multirow_wgsl(qtype, sg, 4)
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
