//! GGML block quantization specifications and `llama.cpp`-exact CPU reference
//! quantize / dequantize implementations.

use crate::engine::error::{Hc4jError, Hc4jResult};

pub use crate::collective::cpu_kernels::f16_bits_to_f32;

/// Supported GPU-accelerated GGML quantization formats.
///
/// Discriminants match the stable C-ABI wire codes (`HC4X_QUANT_*`).
#[allow(non_camel_case_types)]
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum QuantType {
    /// 4-bit symmetric block quantization: 32 elements / 18 bytes (`d: f16` + 16 split-half nibble bytes).
    Q4_0 = 0,
    /// 8-bit symmetric block quantization: 32 elements / 34 bytes (`d: f16` + 32 signed `i8` weights).
    Q8_0 = 1,
    /// 4-bit K-quant super-block: 256 elements / 144 bytes (`d: f16`, `dmin: f16`, 12 B packed 6-bit scales, 128 B nibbles).
    Q4_K = 2,
    /// 6-bit K-quant super-block: 256 elements / 210 bytes (128 B `ql`, 64 B `qh`, 16 B `i8` scales, `d: f16`).
    Q6_K = 3,
}

impl QuantType {
    /// Converts a C-ABI `HC4X_QUANT_*` wire code into a [`QuantType`].
    pub fn from_code(code: u32) -> Hc4jResult<Self> {
        match code {
            0 => Ok(Self::Q4_0),
            1 => Ok(Self::Q8_0),
            2 => Ok(Self::Q4_K),
            3 => Ok(Self::Q6_K),
            _ => Err(Hc4jError::InvalidParam("unknown QuantType wire code")),
        }
    }

    /// Converts a GGUF/GGML tensor type ID (`2`, `8`, `12`, `14`) into a [`QuantType`].
    pub const fn from_ggml_type(ggml_type: u32) -> Option<Self> {
        match ggml_type {
            2 => Some(Self::Q4_0),
            8 => Some(Self::Q8_0),
            12 => Some(Self::Q4_K),
            14 => Some(Self::Q6_K),
            _ => None,
        }
    }

    /// Returns the GGUF/GGML type ID (`2`, `8`, `12`, `14`).
    pub const fn ggml_type_id(self) -> u32 {
        match self {
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::Q4_K => 12,
            Self::Q6_K => 14,
        }
    }

    /// Number of scalar weights per quantized block (`32` or `256`).
    pub const fn block_size(self) -> usize {
        match self {
            Self::Q4_0 | Self::Q8_0 => 32,
            Self::Q4_K | Self::Q6_K => 256,
        }
    }

    /// Encoded byte length of one quantized block (`18`, `34`, `144`, or `210`).
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::Q4_K => 144,
            Self::Q6_K => 210,
        }
    }

    /// Computes the exact encoded byte size for `num_elements`, validating divisibility by `block_size`.
    pub fn byte_size_for_elements(self, num_elements: u64) -> Hc4jResult<u64> {
        let bs = self.block_size() as u64;
        if num_elements == 0 || !num_elements.is_multiple_of(bs) {
            return Err(Hc4jError::InvalidParam(
                "quantized element count must be non-zero and divisible by block_size",
            ));
        }
        let blocks = num_elements / bs;
        blocks
            .checked_mul(self.block_bytes() as u64)
            .ok_or(Hc4jError::InvalidParam("quantized byte size overflows u64"))
    }

    /// Computes the exact encoded byte size of a single row of `cols` elements.
    pub fn row_bytes(self, cols: usize) -> Hc4jResult<usize> {
        let bs = self.block_size();
        if cols == 0 || !cols.is_multiple_of(bs) {
            return Err(Hc4jError::InvalidParam(
                "quantized row width must be non-zero and divisible by block_size",
            ));
        }
        (cols / bs)
            .checked_mul(self.block_bytes())
            .ok_or(Hc4jError::InvalidParam("quantized row byte size overflows usize"))
    }
}

/// Converts IEEE-754 `f32` to round-to-nearest-even `f16` bits (`u16`).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7FFF_FFFF;

    if abs >= 0x7F80_0000 {
        // NaN or Inf
        if abs > 0x7F80_0000 {
            let mant = ((bits & 0x007F_FFFF) >> 13).max(1) as u16;
            return sign | 0x7C00 | (mant & 0x03FF);
        }
        return sign | 0x7C00;
    }

    if abs >= 0x4780_0000 {
        // Overflow to +/- Inf (max f16 is 65504.0, round threshold at 65520.0 = 0x477FF000)
        return sign | 0x7C00;
    }

    if abs < 0x3880_0000 {
        // Subnormal or zero in f16 (exponent < -14)
        if abs < 0x3300_0000 {
            return sign;
        }
        let exp = (abs >> 23) as i32;
        let mant = (abs & 0x007F_FFFF) | 0x0080_0000;
        let shift = (126 - exp) as u32; // >= 14
        let half_mant = mant >> shift;
        let round_bit = 1u32 << (shift - 1);
        let sticky_mask = round_bit - 1;
        let rem = mant & (round_bit | sticky_mask);
        let inc = u32::from(rem > round_bit || (rem == round_bit && (half_mant & 1) != 0));
        return sign | ((half_mant + inc) as u16);
    }

    let exp = ((abs >> 23) - (127 - 15)) as u16;
    let mant = (abs & 0x007F_FFFF) >> 13;
    let rem = abs & 0x1FFF;
    let inc = u16::from(rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0));
    let raw = (exp << 10) | (mant as u16);
    sign | raw.wrapping_add(inc)
}

/// Converts IEEE-754 `bf16` bits (`u16`) to `f32`.
#[inline]
pub const fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Converts `f32` to round-to-nearest-even `bf16` bits (`u16`).
#[inline]
pub const fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

/// Unpacks 6-bit scale and min from `Q4_K` `scales: [u8; 12]` matching `llama.cpp` `get_scale_min_k4`.
#[inline]
pub const fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

/// CPU reference dequantization matching `llama.cpp` byte-for-byte.
pub fn dequantize_row_cpu(qtype: QuantType, bytes: &[u8], out_f32: &mut [f32]) -> Hc4jResult<()> {
    let expected_bytes = qtype.byte_size_for_elements(out_f32.len() as u64)? as usize;
    if bytes.len() < expected_bytes {
        return Err(Hc4jError::InvalidParam(
            "quantized input byte slice shorter than expected",
        ));
    }

    let bs = qtype.block_size();
    let bb = qtype.block_bytes();
    let num_blocks = out_f32.len() / bs;

    match qtype {
        QuantType::Q4_0 => {
            for b in 0..num_blocks {
                let blk = &bytes[b * bb..(b + 1) * bb];
                let d = f16_bits_to_f32(read_u16_le(blk, 0));
                let qs = &blk[2..18];
                let out = &mut out_f32[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = qs[j];
                    let x0 = ((byte & 0x0F) as i32 - 8) as f32;
                    let x1 = ((byte >> 4) as i32 - 8) as f32;
                    out[j] = x0 * d;
                    out[j + 16] = x1 * d;
                }
            }
        }
        QuantType::Q8_0 => {
            for b in 0..num_blocks {
                let blk = &bytes[b * bb..(b + 1) * bb];
                let d = f16_bits_to_f32(read_u16_le(blk, 0));
                let qs = &blk[2..34];
                let out = &mut out_f32[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    out[j] = (qs[j] as i8 as f32) * d;
                }
            }
        }
        QuantType::Q4_K => {
            for b in 0..num_blocks {
                let blk = &bytes[b * bb..(b + 1) * bb];
                let d = f16_bits_to_f32(read_u16_le(blk, 0));
                let dmin = f16_bits_to_f32(read_u16_le(blk, 2));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let out = &mut out_f32[b * 256..(b + 1) * 256];

                for c in 0..4 {
                    let (sc0, m0) = get_scale_min_k4(2 * c, scales);
                    let (sc1, m1) = get_scale_min_k4(2 * c + 1, scales);
                    let d1 = d * (sc0 as f32);
                    let min1 = dmin * (m0 as f32);
                    let d2 = d * (sc1 as f32);
                    let min2 = dmin * (m1 as f32);
                    let q_chunk = &qs[c * 32..(c + 1) * 32];
                    let o_chunk = &mut out[c * 64..(c + 1) * 64];
                    for l in 0..32 {
                        let byte = q_chunk[l];
                        o_chunk[l] = d1 * ((byte & 0x0F) as f32) - min1;
                        o_chunk[l + 32] = d2 * ((byte >> 4) as f32) - min2;
                    }
                }
            }
        }
        QuantType::Q6_K => {
            for b in 0..num_blocks {
                let blk = &bytes[b * bb..(b + 1) * bb];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let scales = &blk[192..208];
                let d = f16_bits_to_f32(read_u16_le(blk, 208));
                let out = &mut out_f32[b * 256..(b + 1) * 256];

                for half in 0..2 {
                    let n = half * 128;
                    let ql_off = half * 64;
                    let qh_off = half * 32;
                    let sc_off = half * 8;
                    for l in 0..32 {
                        let is = l / 16;
                        let ql_lo = ql[ql_off + l];
                        let ql_hi = ql[ql_off + l + 32];
                        let qh_b = qh[qh_off + l];

                        let q1 = (((ql_lo & 0x0F) | ((qh_b & 3) << 4)) as i32) - 32;
                        let q2 = (((ql_hi & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql_lo >> 4) | (((qh_b >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql_hi >> 4) | (((qh_b >> 6) & 3) << 4)) as i32) - 32;

                        out[n + l] = d * (scales[sc_off + is] as i8 as f32) * (q1 as f32);
                        out[n + l + 32] = d * (scales[sc_off + is + 2] as i8 as f32) * (q2 as f32);
                        out[n + l + 64] = d * (scales[sc_off + is + 4] as i8 as f32) * (q3 as f32);
                        out[n + l + 96] = d * (scales[sc_off + is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
        }
    }
    Ok(())
}

/// CPU reference quantizer producing valid `llama.cpp`-compatible quantized blocks.
pub fn quantize_row_cpu(qtype: QuantType, src_f32: &[f32]) -> Hc4jResult<Vec<u8>> {
    let expected_bytes = qtype.byte_size_for_elements(src_f32.len() as u64)? as usize;
    let bs = qtype.block_size();
    let bb = qtype.block_bytes();
    let num_blocks = src_f32.len() / bs;
    let mut out = vec![0u8; expected_bytes];

    match qtype {
        QuantType::Q4_0 => {
            for b in 0..num_blocks {
                let src = &src_f32[b * 32..(b + 1) * 32];
                let mut amax = 0.0f32;
                let mut max_val = 0.0f32;
                for &v in src {
                    if v.abs() > amax {
                        amax = v.abs();
                        max_val = v;
                    }
                }
                let d_bits = f32_to_f16_bits(max_val / -8.0);
                let d = f16_bits_to_f32(d_bits);
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };

                let blk = &mut out[b * bb..(b + 1) * bb];
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                for j in 0..16 {
                    let x0 = src[j] * id;
                    let x1 = src[j + 16] * id;
                    let xi0 = ((x0 + 8.5).floor() as i32).clamp(0, 15) as u8;
                    let xi1 = ((x1 + 8.5).floor() as i32).clamp(0, 15) as u8;
                    blk[2 + j] = xi0 | (xi1 << 4);
                }
            }
        }
        QuantType::Q8_0 => {
            for b in 0..num_blocks {
                let src = &src_f32[b * 32..(b + 1) * 32];
                let amax = src.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let d_bits = f32_to_f16_bits(amax / 127.0);
                let d = f16_bits_to_f32(d_bits);
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };

                let blk = &mut out[b * bb..(b + 1) * bb];
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                for j in 0..32 {
                    let q = (src[j] * id).round().clamp(-127.0, 127.0) as i8;
                    blk[2 + j] = q as u8;
                }
            }
        }
        QuantType::Q4_K => {
            for b in 0..num_blocks {
                let src = &src_f32[b * 256..(b + 1) * 256];
                let mut sub_scales = [0.0f32; 8];
                let mut sub_mins = [0.0f32; 8];
                let mut max_scale = 0.0f32;
                let mut max_min = 0.0f32;

                for j in 0..8 {
                    let sub = &src[j * 32..(j + 1) * 32];
                    let mut vmin = 0.0f32;
                    let mut vmax = sub[0];
                    for &v in sub {
                        if v < vmin {
                            vmin = v;
                        }
                        if v > vmax {
                            vmax = v;
                        }
                    }
                    let sc = ((vmax - vmin) / 15.0).max(0.0);
                    let m = -vmin;
                    sub_scales[j] = sc;
                    sub_mins[j] = m;
                    if sc > max_scale {
                        max_scale = sc;
                    }
                    if m > max_min {
                        max_min = m;
                    }
                }

                let d_bits = f32_to_f16_bits(max_scale / 63.0);
                let dmin_bits = f32_to_f16_bits(max_min / 63.0);
                let d = f16_bits_to_f32(d_bits);
                let dmin = f16_bits_to_f32(dmin_bits);

                let mut sc_q = [0u8; 8];
                let mut m_q = [0u8; 8];
                for j in 0..8 {
                    sc_q[j] = if d > 0.0 {
                        ((sub_scales[j] / d).round() as i32).clamp(0, 63) as u8
                    } else {
                        0
                    };
                    m_q[j] = if dmin > 0.0 {
                        ((sub_mins[j] / dmin).round() as i32).clamp(0, 63) as u8
                    } else {
                        0
                    };
                }

                let blk = &mut out[b * bb..(b + 1) * bb];
                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());

                for j in 0..4 {
                    blk[4 + j] = sc_q[j] | ((sc_q[j + 4] >> 4) << 6);
                    blk[8 + j] = m_q[j] | ((m_q[j + 4] >> 4) << 6);
                    blk[12 + j] = (sc_q[j + 4] & 0x0F) | ((m_q[j + 4] & 0x0F) << 4);
                }

                for c in 0..4 {
                    let (s0, mn0) = get_scale_min_k4(2 * c, &blk[4..16]);
                    let (s1, mn1) = get_scale_min_k4(2 * c + 1, &blk[4..16]);
                    let eff_d0 = d * (s0 as f32);
                    let eff_m0 = dmin * (mn0 as f32);
                    let eff_d1 = d * (s1 as f32);
                    let eff_m1 = dmin * (mn1 as f32);
                    let inv0 = if eff_d0 > 0.0 { 1.0 / eff_d0 } else { 0.0 };
                    let inv1 = if eff_d1 > 0.0 { 1.0 / eff_d1 } else { 0.0 };

                    let sub = &src[c * 64..(c + 1) * 64];
                    let qs = &mut blk[16 + c * 32..16 + (c + 1) * 32];
                    for l in 0..32 {
                        let q0 = ((sub[l] + eff_m0) * inv0).round().clamp(0.0, 15.0) as u8;
                        let q1 = ((sub[l + 32] + eff_m1) * inv1).round().clamp(0.0, 15.0) as u8;
                        qs[l] = q0 | (q1 << 4);
                    }
                }
            }
        }
        QuantType::Q6_K => {
            for b in 0..num_blocks {
                let src = &src_f32[b * 256..(b + 1) * 256];
                let mut sb_scales = [0.0f32; 16];
                let mut max_sb_scale = 0.0f32;
                for sb in 0..16 {
                    let sub = &src[sb * 16..(sb + 1) * 16];
                    let mut amax = 0.0f32;
                    let mut signed_max = 0.0f32;
                    for &v in sub {
                        if v.abs() > amax {
                            amax = v.abs();
                            signed_max = v;
                        }
                    }
                    let sc = signed_max / -32.0;
                    sb_scales[sb] = sc;
                    if sc.abs() > max_sb_scale {
                        max_sb_scale = sc.abs();
                    }
                }

                let d_bits = f32_to_f16_bits(max_sb_scale / 127.0);
                let d = f16_bits_to_f32(d_bits);

                let blk = &mut out[b * bb..(b + 1) * bb];
                blk[208..210].copy_from_slice(&d_bits.to_le_bytes());

                let mut q_u6 = [32u8; 256];
                for sb in 0..16 {
                    let sc_i8 = if d != 0.0 {
                        ((sb_scales[sb] / d).round() as i32).clamp(-127, 127) as i8
                    } else {
                        0
                    };
                    blk[192 + sb] = sc_i8 as u8;
                    let eff_sc = d * (sc_i8 as f32);
                    let inv = if eff_sc != 0.0 { 1.0 / eff_sc } else { 0.0 };
                    for j in 0..16 {
                        let q = ((src[sb * 16 + j] * inv).round() as i32).clamp(-32, 31);
                        q_u6[sb * 16 + j] = (q + 32) as u8;
                    }
                }

                for half in 0..2 {
                    let n = half * 128;
                    let ql_off = half * 64;
                    let qh_off = 128 + half * 32;
                    for l in 0..32 {
                        let q1 = q_u6[n + l];
                        let q2 = q_u6[n + l + 32];
                        let q3 = q_u6[n + l + 64];
                        let q4 = q_u6[n + l + 96];

                        blk[ql_off + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                        blk[ql_off + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                        blk[qh_off + l] = ((q1 >> 4) & 3)
                            | (((q2 >> 4) & 3) << 2)
                            | (((q3 >> 4) & 3) << 4)
                            | (((q4 >> 4) & 3) << 6);
                    }
                }
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trip_and_subnormals() {
        for &val in &[0.0f32, -0.0, 1.0, -2.5, 0.0625, 65504.0, 1e-4, -3.140625] {
            let bits = f32_to_f16_bits(val);
            let back = f16_bits_to_f32(bits);
            assert!((back - val).abs() <= val.abs() * 1e-3 + 1e-6, "val={val} back={back}");
        }
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
    }

    #[test]
    fn quant_type_metadata_and_validation() {
        assert_eq!(QuantType::Q4_0.block_size(), 32);
        assert_eq!(QuantType::Q4_0.block_bytes(), 18);
        assert_eq!(QuantType::Q8_0.block_size(), 32);
        assert_eq!(QuantType::Q8_0.block_bytes(), 34);
        assert_eq!(QuantType::Q4_K.block_size(), 256);
        assert_eq!(QuantType::Q4_K.block_bytes(), 144);
        assert_eq!(QuantType::Q6_K.block_size(), 256);
        assert_eq!(QuantType::Q6_K.block_bytes(), 210);

        assert_eq!(QuantType::Q4_0.byte_size_for_elements(64).unwrap(), 36);
        assert_eq!(QuantType::Q8_0.byte_size_for_elements(64).unwrap(), 68);
        assert_eq!(QuantType::Q4_K.byte_size_for_elements(512).unwrap(), 288);
        assert_eq!(QuantType::Q6_K.byte_size_for_elements(512).unwrap(), 420);

        assert!(QuantType::Q4_0.byte_size_for_elements(0).is_err());
        assert!(QuantType::Q4_0.byte_size_for_elements(31).is_err());
        assert!(QuantType::Q4_K.byte_size_for_elements(128).is_err());
    }

    #[test]
    fn q4_0_known_vector_split_half_nibble_order() {
        // d = 0.5 (0x3800)
        // Byte qs[j] has low nibble for elem[j] and high nibble for elem[j + 16].
        let mut block = vec![0u8; 18];
        block[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        for j in 0..16 {
            let lo = (j as u8) & 0x0F; // elem[j] = (j - 8) * 0.5
            let hi = (15 - j) as u8; // elem[j + 16] = ((15 - j) - 8) * 0.5
            block[2 + j] = lo | (hi << 4);
        }
        let mut out = vec![0.0f32; 32];
        dequantize_row_cpu(QuantType::Q4_0, &block, &mut out).unwrap();
        for j in 0..16 {
            assert_eq!(out[j], ((j as i32) - 8) as f32 * 0.5);
            assert_eq!(out[j + 16], ((15 - j as i32) - 8) as f32 * 0.5);
        }
    }

    #[test]
    fn q8_0_known_vector_signed_i8() {
        // d = 0.25 (0x3400)
        let mut block = vec![0u8; 34];
        block[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
        for j in 0..32 {
            let v = (j as i8) - 16; // -16 .. +15
            block[2 + j] = v as u8;
        }
        let mut out = vec![0.0f32; 32];
        dequantize_row_cpu(QuantType::Q8_0, &block, &mut out).unwrap();
        for (j, &got) in out.iter().enumerate() {
            assert_eq!(got, ((j as i32) - 16) as f32 * 0.25);
        }
    }

    #[test]
    fn q4_k_known_vector_all_8_packed_scales_and_mins() {
        // d = 1.0 (0x3C00), dmin = 0.5 (0x3800)
        let mut block = vec![0u8; 144];
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x3800u16.to_le_bytes());

        // Distinct 6-bit scales and mins across all 8 sub-blocks (exercising j >= 4 high-bit unpacking!)
        let sc = [1u8, 2, 3, 4, 21, 37, 49, 63];
        let mn = [0u8, 1, 2, 3, 19, 33, 52, 60];
        for j in 0..4 {
            block[4 + j] = sc[j] | ((sc[j + 4] >> 4) << 6);
            block[8 + j] = mn[j] | ((mn[j + 4] >> 4) << 6);
            block[12 + j] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4);
        }
        for c in 0..4 {
            for l in 0..32 {
                let q0 = ((l + c) % 16) as u8;
                let q1 = ((31 + c - l) % 16) as u8;
                block[16 + c * 32 + l] = q0 | (q1 << 4);
            }
        }

        let mut out = vec![0.0f32; 256];
        dequantize_row_cpu(QuantType::Q4_K, &block, &mut out).unwrap();
        for c in 0..4 {
            for l in 0..32 {
                let q0 = ((l + c) % 16) as f32;
                let q1 = ((31 + c - l) % 16) as f32;
                let exp0 = 1.0 * (sc[2 * c] as f32) * q0 - 0.5 * (mn[2 * c] as f32);
                let exp1 = 1.0 * (sc[2 * c + 1] as f32) * q1 - 0.5 * (mn[2 * c + 1] as f32);
                assert_eq!(out[c * 64 + l], exp0);
                assert_eq!(out[c * 64 + 32 + l], exp1);
            }
        }
    }

    #[test]
    fn q6_k_known_vector_both_halves_qh_and_signed_scales() {
        let mut block = vec![0u8; 210];
        // d = 0.25 (0x3400)
        block[208..210].copy_from_slice(&0x3400u16.to_le_bytes());
        // Signed i8 scales across all 16 sub-blocks
        let scales: [i8; 16] = [1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16];
        for (i, &s) in scales.iter().enumerate() {
            block[192 + i] = s as u8;
        }
        // Deterministic 6-bit values across all 256 elements
        let mut vals_u6 = [0u8; 256];
        for (i, v) in vals_u6.iter_mut().enumerate() {
            *v = ((i * 7 + 3) % 64) as u8;
        }
        for half in 0..2 {
            let n = half * 128;
            let ql_off = half * 64;
            let qh_off = 128 + half * 32;
            for l in 0..32 {
                let q1 = vals_u6[n + l];
                let q2 = vals_u6[n + l + 32];
                let q3 = vals_u6[n + l + 64];
                let q4 = vals_u6[n + l + 96];
                block[ql_off + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                block[ql_off + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                block[qh_off + l] =
                    ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6);
            }
        }

        let mut out = vec![0.0f32; 256];
        dequantize_row_cpu(QuantType::Q6_K, &block, &mut out).unwrap();
        for i in 0..256 {
            let sb = i / 16;
            let expected = 0.25 * (scales[sb] as f32) * ((vals_u6[i] as i32 - 32) as f32);
            assert_eq!(out[i], expected, "mismatch at element {i}");
        }
    }

    #[test]
    fn cpu_quantize_dequantize_round_trip_all_formats() {
        let n = 512usize;
        let src: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.137).sin()) * 2.5).collect();
        for qtype in [QuantType::Q4_0, QuantType::Q8_0, QuantType::Q4_K, QuantType::Q6_K] {
            let packed = quantize_row_cpu(qtype, &src).unwrap();
            let mut decoded = vec![0.0f32; n];
            dequantize_row_cpu(qtype, &packed, &mut decoded).unwrap();
            let max_err = src
                .iter()
                .zip(&decoded)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let limit = match qtype {
                QuantType::Q8_0 => 0.03,
                QuantType::Q6_K => 0.08,
                QuantType::Q4_K => 0.25,
                QuantType::Q4_0 => 0.35,
            };
            assert!(max_err < limit, "{qtype:?} max_err={max_err} >= {limit}");
        }
    }
}
