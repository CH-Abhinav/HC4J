struct LinearParams {
    m: u32,
    n: u32,
    k: u32,
    weight_format: u32,
}

@group(0) @binding(0) var<storage, read_write> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> W_U32: array<u32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> params: LinearParams;

var<workgroup> tile_a: array<f32, 512>;
var<workgroup> tile_b: array<f32, 512>;

fn read_u8(byte_off: u32) -> u32 {
    return (W_U32[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_i8(byte_off: u32) -> i32 {
    let u = read_u8(byte_off);
    return select(i32(u), i32(u) - 256, u >= 128u);
}

fn read_u16(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    let rem = byte_off & 3u;
    return select(W_U32[w] & 0xFFFFu, W_U32[w] >> 16u, rem != 0u);
}

fn read_u32_at(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    let rem = byte_off & 3u;
    if (rem == 0u) {
        return W_U32[w];
    }
    let lo = W_U32[w];
    let hi = W_U32[w + 1u];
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

fn dequant_weight(row: u32, col: u32, k: u32, fmt: u32) -> f32 {
    if (fmt == 0u) {
        return bitcast<f32>(W_U32[row * k + col]);
    } else if (fmt == 1u) {
        let half_idx = row * (k >> 1u) + (col >> 1u);
        let word = W_U32[half_idx];
        let bits = select(word & 0xFFFFu, word >> 16u, (col & 1u) != 0u);
        return f16_to_f32(bits);
    } else if (fmt == 2u) {
        let blks = k >> 5u;
        let blk_byte = (row * blks + (col >> 5u)) * 18u;
        let elem = col & 31u;
        let d = read_f16(blk_byte);
        let qb = read_u8(blk_byte + 2u + (elem & 15u));
        let nib = select(qb & 0x0Fu, qb >> 4u, elem >= 16u);
        return (f32(nib) - 8.0) * d;
    } else if (fmt == 3u) {
        let blks = k >> 5u;
        let blk_byte = (row * blks + (col >> 5u)) * 34u;
        let elem = col & 31u;
        let d = read_f16(blk_byte);
        let q = read_i8(blk_byte + 2u + elem);
        return f32(q) * d;
    } else if (fmt == 4u) {
        let blks = k >> 8u;
        let blk_byte = (row * blks + (col >> 8u)) * 144u;
        let elem = col & 255u;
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
    } else {
        let blks = k >> 8u;
        let blk_byte = (row * blks + (col >> 8u)) * 210u;
        let elem = col & 255u;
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
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let M = params.m;
    let N = params.n;
    let K = params.k;
    let fmt = params.weight_format;
    let tid = lid.x;

    if (M == 0u || N == 0u || K == 0u) {
        return;
    }

    if (M == 1u) {
        let wg_idx = wid.x + wid.y * nwg.x;
        let local_row = tid >> 5u;
        let lane = tid & 31u;
        let row = wg_idx * 8u + local_row;

        var sum: f32 = 0.0;
        if (row < N) {
            if (fmt == 0u) {
                let base = row * K;
                for (var kk = lane; kk < K; kk = kk + 32u) {
                    sum = fma(A[kk], bitcast<f32>(W_U32[base + kk]), sum);
                }
            } else if (fmt == 1u) {
                let k_pairs = K >> 1u;
                let base = row * k_pairs;
                for (var kp = lane; kp < k_pairs; kp = kp + 32u) {
                    let word = W_U32[base + kp];
                    let w0 = f16_to_f32(word & 0xFFFFu);
                    let w1 = f16_to_f32(word >> 16u);
                    sum = fma(A[2u * kp], w0, fma(A[2u * kp + 1u], w1, sum));
                }
            } else if (fmt == 2u) {
                let num_blks = K >> 5u;
                let row_byte_base = row * num_blks * 18u;
                let w_idx = lane & 3u;
                for (var bb = 0u; bb < num_blks; bb = bb + 8u) {
                    let b = bb + (lane >> 2u);
                    if (b < num_blks) {
                        let blk_byte = row_byte_base + b * 18u;
                        let d = read_f16(blk_byte);
                        let w = read_u32_at(blk_byte + 2u + w_idx * 4u);
                        let a_base = b * 32u + w_idx * 4u;
                        var q_dot = 0.0;
                        var a_sum = 0.0;
                        for (var i = 0u; i < 4u; i = i + 1u) {
                            let sh = i * 8u;
                            let byte_v = (w >> sh) & 0xFFu;
                            let a_lo = A[a_base + i];
                            let a_hi = A[a_base + 16u + i];
                            q_dot = fma(a_lo, f32(byte_v & 0x0Fu), fma(a_hi, f32(byte_v >> 4u), q_dot));
                            a_sum = a_sum + a_lo + a_hi;
                        }
                        sum = fma(d, fma(-8.0, a_sum, q_dot), sum);
                    }
                }
            } else if (fmt == 3u) {
                let num_blks = K >> 5u;
                let row_byte_base = row * num_blks * 34u;
                let w_idx = lane & 7u;
                for (var bb = 0u; bb < num_blks; bb = bb + 4u) {
                    let b = bb + (lane >> 3u);
                    if (b < num_blks) {
                        let blk_byte = row_byte_base + b * 34u;
                        let d = read_f16(blk_byte);
                        let w = read_u32_at(blk_byte + 2u + w_idx * 4u);
                        let a_base = b * 32u + w_idx * 4u;
                        let q0 = f32(i32(w << 24u) >> 24u);
                        let q1 = f32(i32(w << 16u) >> 24u);
                        let q2 = f32(i32(w << 8u) >> 24u);
                        let q3 = f32(i32(w) >> 24u);
                        let bdot = fma(A[a_base], q0, fma(A[a_base + 1u], q1, fma(A[a_base + 2u], q2, A[a_base + 3u] * q3)));
                        sum = fma(d, bdot, sum);
                    }
                }
            } else if (fmt == 4u) {
                let num_blks = K >> 8u;
                let row_u32_base = row * num_blks * 36u;
                let chunk = lane >> 3u;
                let w_in_chunk = lane & 7u;
                for (var b = 0u; b < num_blks; b = b + 1u) {
                    let blk_u32 = row_u32_base + b * 36u;
                    let w0 = W_U32[blk_u32];
                    let d = f16_to_f32(w0 & 0xFFFFu);
                    let dmin = f16_to_f32(w0 >> 16u);
                    let s0 = W_U32[blk_u32 + 1u];
                    let s1 = W_U32[blk_u32 + 2u];
                    let s2 = W_U32[blk_u32 + 3u];
                    var sc_lo: u32;
                    var sc_hi: u32;
                    var mn_lo: u32;
                    var mn_hi: u32;
                    if (chunk < 2u) {
                        let sh = chunk * 16u;
                        let w_sc = s0 >> sh;
                        let w_mn = s1 >> sh;
                        sc_lo = w_sc & 0x3Fu;
                        sc_hi = (w_sc >> 8u) & 0x3Fu;
                        mn_lo = w_mn & 0x3Fu;
                        mn_hi = (w_mn >> 8u) & 0x3Fu;
                    } else {
                        let sh = (chunk - 2u) * 16u;
                        let w_hi = s2 >> sh;
                        let w_s0 = s0 >> sh;
                        let w_s1 = s1 >> sh;
                        sc_lo = (w_hi & 0x0Fu) | (((w_s0 >> 6u) & 0x03u) << 4u);
                        mn_lo = ((w_hi >> 4u) & 0x0Fu) | (((w_s1 >> 6u) & 0x03u) << 4u);
                        sc_hi = ((w_hi >> 8u) & 0x0Fu) | (((w_s0 >> 14u) & 0x03u) << 4u);
                        mn_hi = ((w_hi >> 12u) & 0x0Fu) | (((w_s1 >> 14u) & 0x03u) << 4u);
                    }
                    let qword = W_U32[blk_u32 + 4u + lane];
                    let a_base_lo = b * 256u + chunk * 64u + w_in_chunk * 4u;
                    let a_base_hi = a_base_lo + 32u;
                    var qdot_lo = 0.0;
                    var qdot_hi = 0.0;
                    var asum_lo = 0.0;
                    var asum_hi = 0.0;
                    for (var i = 0u; i < 4u; i = i + 1u) {
                        let sh = i * 8u;
                        let qb = (qword >> sh) & 0xFFu;
                        let alo = A[a_base_lo + i];
                        let ahi = A[a_base_hi + i];
                        qdot_lo = fma(alo, f32(qb & 0x0Fu), qdot_lo);
                        qdot_hi = fma(ahi, f32(qb >> 4u), qdot_hi);
                        asum_lo = asum_lo + alo;
                        asum_hi = asum_hi + ahi;
                    }
                    sum = fma(d * f32(sc_lo), qdot_lo, fma(-dmin * f32(mn_lo), asum_lo, sum));
                    sum = fma(d * f32(sc_hi), qdot_hi, fma(-dmin * f32(mn_hi), asum_hi, sum));
                }
            } else {
                let num_blks = K >> 8u;
                let row_byte_base = row * num_blks * 210u;
                let is = lane >> 4u;
                let sc_sh = is * 8u;
                for (var b = 0u; b < num_blks; b = b + 1u) {
                    let blk_byte = row_byte_base + b * 210u;
                    let d = read_f16(blk_byte + 208u);
                    for (var half = 0u; half < 2u; half = half + 1u) {
                        let ql_lo = read_u8(blk_byte + half * 64u + lane);
                        let ql_hi = read_u8(blk_byte + half * 64u + lane + 32u);
                        let qh_b = read_u8(blk_byte + 128u + half * 32u + lane);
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
                        let a_base = b * 256u + half * 128u + lane;
                        let hsum = fma(A[a_base], sc0 * q1,
                                   fma(A[a_base + 32u], sc1 * q2,
                                   fma(A[a_base + 64u], sc2 * q3,
                                       A[a_base + 96u] * (sc3 * q4))));
                        sum = fma(d, hsum, sum);
                    }
                }
            }
        }

        tile_a[tid] = sum;
        workgroupBarrier();
        for (var s = 16u; s > 0u; s = s >> 1u) {
            if (lane < s) {
                tile_a[tid] = tile_a[tid] + tile_a[tid + s];
            }
            workgroupBarrier();
        }
        if (lane == 0u && row < N) {
            OUT[row] = tile_a[tid];
        }
        return;
    }

    // M > 1 batched tiled GEMM (BM = 16, BN = 16, BK = 32)
    let tx = tid & 15u;
    let ty = tid >> 4u;
    let m0 = wid.y * 16u;
    let n0 = wid.x * 16u;
    var acc: f32 = 0.0;

    for (var k0 = 0u; k0 < K; k0 = k0 + 32u) {
        let count_k = min(32u, K - k0);
        for (var e = tid; e < 512u; e = e + 256u) {
            let r = e >> 5u;
            let kc = e & 31u;
            let gm = m0 + r;
            let gn = n0 + r;
            let gk = k0 + kc;
            tile_a[e] = select(0.0, A[gm * K + gk], gm < M && gk < K);
            var w_val = 0.0;
            if (gn < N && gk < K) {
                w_val = dequant_weight(gn, gk, K, fmt);
            }
            tile_b[e] = w_val;
        }
        workgroupBarrier();

        for (var kk = 0u; kk < count_k; kk = kk + 1u) {
            acc = fma(tile_a[ty * 32u + kk], tile_b[tx * 32u + kk], acc);
        }
        workgroupBarrier();
    }

    if (m0 + ty < M && n0 + tx < N) {
        OUT[(m0 + ty) * N + (n0 + tx)] = acc;
    }
}
