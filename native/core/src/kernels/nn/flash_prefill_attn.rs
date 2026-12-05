//! Single-dispatch fused FlashAttention Prefill kernel (`F32` and packed `F16` KV cache).
//!
//! Computes causal grouped-query / multi-head attention across `Q: [seq_len, num_heads, head_dim]`
//! directly against pre-allocated VRAM KV caches `[num_kv_heads, max_seq_len, head_dim]`
//! with built-in causal masking, optional sliding-window restriction, and optional logit softcap.
//! Eliminates KV unpacking, GQA broadcast expansion, CPU causal masks, and `[H, S, T]`
//! score/probability materialization.

use crate::engine::ErrorTrap;
use crate::engine::error::{Hc4jError, Hc4jResult};
use crate::kernels::elementwise::grid_2d;
use crate::kernels::linalg::matmul::dispatch::bind_group;
use crate::memory::{TensorId, manager};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FlashPrefillParams {
    params0: [u32; 4], // seq_len, total_len, pos_offset, max_seq_len
    params1: [u32; 4], // num_heads, num_kv_heads, head_dim, scale_bits
    params2: [u32; 4], // sliding_window, softcap_bits, 0, 0
}

pub const FLASH_PREFILL_ATTN_F32_WGSL: &str = r#"
struct FlashPrefillParams {
    params0: vec4<u32>,
    params1: vec4<u32>,
    params2: vec4<u32>,
}

@group(0) @binding(0) var<storage, read_write> Q: array<f32>;
@group(0) @binding(1) var<storage, read_write> K_CACHE: array<f32>;
@group(0) @binding(2) var<storage, read_write> V_CACHE: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(4) var<uniform> p: FlashPrefillParams;

var<workgroup> sq: array<f32, 256>;
var<workgroup> sm: array<f32, 256>;
var<workgroup> sl: array<f32, 256>;
var<workgroup> weights: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let seq_len = p.params0.x;
    let total_len = p.params0.y;
    let pos_offset = p.params0.z;
    let max_seq_len = p.params0.w;

    let num_heads = p.params1.x;
    let num_kv_heads = p.params1.y;
    let head_dim = p.params1.z;
    let scale = bitcast<f32>(p.params1.w);

    let sliding_window = p.params2.x;
    let softcap = bitcast<f32>(p.params2.y);

    let wg_idx = wid.x + wid.y * nwg.x;
    let total_pairs = seq_len * num_heads;
    if (wg_idx >= total_pairs) { return; }

    let s = wg_idx / num_heads;
    let h = wg_idx % num_heads;
    let tid = lid.x;
    let kv_h = h / (num_heads / num_kv_heads);
    let q_base = (s * num_heads + h) * head_dim;

    let q_pos = pos_offset + s;
    let t_end = min(total_len, q_pos + 1u);
    let t_start = select(
        0u,
        (q_pos + 1u) - sliding_window,
        sliding_window > 0u && (q_pos + 1u) > sliding_window,
    );

    if (head_dim <= 256u && tid < head_dim) {
        sq[tid] = Q[q_base + tid];
    } else if (head_dim > 256u) {
        for (var d = tid; d < head_dim; d = d + 256u) {
            OUT[q_base + d] = 0.0;
        }
    }
    workgroupBarrier();

    var m_running = -3.402823e38;
    var l_running = 0.0;
    var acc_v = 0.0;
    let kv_head_base = kv_h * max_seq_len * head_dim;

    for (var t0 = t_start; t0 < t_end; t0 = t0 + 256u) {
        let t = t0 + tid;
        var score = -3.402823e38;
        if (t < t_end) {
            let k_base = kv_head_base + t * head_dim;
            var dot_val = 0.0;
            if (head_dim <= 256u) {
                for (var d = 0u; d < head_dim; d = d + 1u) {
                    dot_val = fma(sq[d], K_CACHE[k_base + d], dot_val);
                }
            } else {
                for (var d = 0u; d < head_dim; d = d + 1u) {
                    dot_val = fma(Q[q_base + d], K_CACHE[k_base + d], dot_val);
                }
            }
            score = dot_val * scale;
            if (softcap > 0.0) {
                score = softcap * tanh(clamp(score / softcap, -10.0, 10.0));
            }
        }
        weights[tid] = score;
        sm[tid] = score;
        workgroupBarrier();

        for (var st = 128u; st > 0u; st = st >> 1u) {
            if (tid < st) {
                sm[tid] = max(sm[tid], sm[tid + st]);
            }
            workgroupBarrier();
        }
        let m_tile = sm[0];
        let is_cont = t0 > t_start;
        let m_new = select(m_tile, max(m_running, m_tile), is_cont);
        let alpha = select(0.0, exp(m_running - m_new), is_cont);

        let w = select(0.0, exp(weights[tid] - m_new), t < t_end);
        weights[tid] = w;
        sl[tid] = w;
        workgroupBarrier();

        for (var st = 128u; st > 0u; st = st >> 1u) {
            if (tid < st) {
                sl[tid] = sl[tid] + sl[tid + st];
            }
            workgroupBarrier();
        }
        l_running = l_running * alpha + sl[0];
        m_running = m_new;

        let count = min(256u, t_end - t0);
        if (head_dim <= 256u) {
            acc_v = acc_v * alpha;
            if (tid < head_dim) {
                let v_col_base = kv_head_base + t0 * head_dim + tid;
                for (var j = 0u; j < count; j = j + 1u) {
                    acc_v = fma(weights[j], V_CACHE[v_col_base + j * head_dim], acc_v);
                }
            }
        } else {
            for (var d = tid; d < head_dim; d = d + 256u) {
                var acc = OUT[q_base + d] * alpha;
                let v_col_base = kv_head_base + t0 * head_dim + d;
                for (var j = 0u; j < count; j = j + 1u) {
                    acc = fma(weights[j], V_CACHE[v_col_base + j * head_dim], acc);
                }
                OUT[q_base + d] = acc;
            }
        }
        workgroupBarrier();
    }

    let inv_l = select(0.0, 1.0 / max(l_running, 1e-30), t_end > t_start);
    if (head_dim <= 256u) {
        if (tid < head_dim) {
            OUT[q_base + tid] = acc_v * inv_l;
        }
    } else {
        for (var d = tid; d < head_dim; d = d + 256u) {
            OUT[q_base + d] = OUT[q_base + d] * inv_l;
        }
    }
}
"#;

pub const FLASH_PREFILL_ATTN_F16_KV_WGSL: &str = r#"
struct FlashPrefillParams {
    params0: vec4<u32>,
    params1: vec4<u32>,
    params2: vec4<u32>,
}

@group(0) @binding(0) var<storage, read_write> Q: array<f32>;
@group(0) @binding(1) var<storage, read_write> K_CACHE: array<u32>;
@group(0) @binding(2) var<storage, read_write> V_CACHE: array<u32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(4) var<uniform> p: FlashPrefillParams;

var<workgroup> sq: array<f32, 256>;
var<workgroup> sm: array<f32, 256>;
var<workgroup> sl: array<f32, 256>;
var<workgroup> weights: array<f32, 256>;

fn f16_bits_to_f32(bits: u32) -> f32 {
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

fn read_v_f16(v_pair_base: u32, d: u32) -> f32 {
    let packed = V_CACHE[v_pair_base + (d >> 1u)];
    let bits = select(packed & 0xFFFFu, packed >> 16u, (d & 1u) != 0u);
    return f16_bits_to_f32(bits);
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let seq_len = p.params0.x;
    let total_len = p.params0.y;
    let pos_offset = p.params0.z;
    let max_seq_len = p.params0.w;

    let num_heads = p.params1.x;
    let num_kv_heads = p.params1.y;
    let head_dim = p.params1.z;
    let half_dim = head_dim >> 1u;
    let scale = bitcast<f32>(p.params1.w);

    let sliding_window = p.params2.x;
    let softcap = bitcast<f32>(p.params2.y);

    let wg_idx = wid.x + wid.y * nwg.x;
    let total_pairs = seq_len * num_heads;
    if (wg_idx >= total_pairs) { return; }

    let s = wg_idx / num_heads;
    let h = wg_idx % num_heads;
    let tid = lid.x;
    let kv_h = h / (num_heads / num_kv_heads);
    let q_base = (s * num_heads + h) * head_dim;

    let q_pos = pos_offset + s;
    let t_end = min(total_len, q_pos + 1u);
    let t_start = select(
        0u,
        (q_pos + 1u) - sliding_window,
        sliding_window > 0u && (q_pos + 1u) > sliding_window,
    );

    if (head_dim <= 256u && tid < head_dim) {
        sq[tid] = Q[q_base + tid];
    } else if (head_dim > 256u) {
        for (var d = tid; d < head_dim; d = d + 256u) {
            OUT[q_base + d] = 0.0;
        }
    }
    workgroupBarrier();

    var m_running = -3.402823e38;
    var l_running = 0.0;
    var acc_v = 0.0;
    let kv_head_pair_base = kv_h * max_seq_len * half_dim;

    for (var t0 = t_start; t0 < t_end; t0 = t0 + 256u) {
        let t = t0 + tid;
        var score = -3.402823e38;
        if (t < t_end) {
            let k_pair_base = kv_head_pair_base + t * half_dim;
            var dot_val = 0.0;
            if (head_dim <= 256u) {
                for (var p_idx = 0u; p_idx < half_dim; p_idx = p_idx + 1u) {
                    let packed = K_CACHE[k_pair_base + p_idx];
                    let k0 = f16_bits_to_f32(packed & 0xFFFFu);
                    let k1 = f16_bits_to_f32(packed >> 16u);
                    dot_val = fma(sq[2u * p_idx], k0, fma(sq[2u * p_idx + 1u], k1, dot_val));
                }
            } else {
                for (var p_idx = 0u; p_idx < half_dim; p_idx = p_idx + 1u) {
                    let packed = K_CACHE[k_pair_base + p_idx];
                    let k0 = f16_bits_to_f32(packed & 0xFFFFu);
                    let k1 = f16_bits_to_f32(packed >> 16u);
                    let q0 = Q[q_base + 2u * p_idx];
                    let q1 = Q[q_base + 2u * p_idx + 1u];
                    dot_val = fma(q0, k0, fma(q1, k1, dot_val));
                }
            }
            score = dot_val * scale;
            if (softcap > 0.0) {
                score = softcap * tanh(clamp(score / softcap, -10.0, 10.0));
            }
        }
        weights[tid] = score;
        sm[tid] = score;
        workgroupBarrier();

        for (var st = 128u; st > 0u; st = st >> 1u) {
            if (tid < st) {
                sm[tid] = max(sm[tid], sm[tid + st]);
            }
            workgroupBarrier();
        }
        let m_tile = sm[0];
        let is_cont = t0 > t_start;
        let m_new = select(m_tile, max(m_running, m_tile), is_cont);
        let alpha = select(0.0, exp(m_running - m_new), is_cont);

        let w = select(0.0, exp(weights[tid] - m_new), t < t_end);
        weights[tid] = w;
        sl[tid] = w;
        workgroupBarrier();

        for (var st = 128u; st > 0u; st = st >> 1u) {
            if (tid < st) {
                sl[tid] = sl[tid] + sl[tid + st];
            }
            workgroupBarrier();
        }
        l_running = l_running * alpha + sl[0];
        m_running = m_new;

        let count = min(256u, t_end - t0);
        if (head_dim <= 256u) {
            acc_v = acc_v * alpha;
            if (tid < head_dim) {
                let d_pair = tid >> 1u;
                let odd = (tid & 1u) != 0u;
                var v_pair_base = kv_head_pair_base + t0 * half_dim + d_pair;
                for (var j = 0u; j < count; j = j + 1u) {
                    let packed = V_CACHE[v_pair_base];
                    let bits = select(packed & 0xFFFFu, packed >> 16u, odd);
                    acc_v = fma(weights[j], f16_bits_to_f32(bits), acc_v);
                    v_pair_base = v_pair_base + half_dim;
                }
            }
        } else {
            for (var d = tid; d < head_dim; d = d + 256u) {
                var acc = OUT[q_base + d] * alpha;
                for (var j = 0u; j < count; j = j + 1u) {
                    let v_pair_base = kv_head_pair_base + (t0 + j) * half_dim;
                    acc = fma(weights[j], read_v_f16(v_pair_base, d), acc);
                }
                OUT[q_base + d] = acc;
            }
        }
        workgroupBarrier();
    }

    let inv_l = select(0.0, 1.0 / max(l_running, 1e-30), t_end > t_start);
    if (head_dim <= 256u) {
        if (tid < head_dim) {
            OUT[q_base + tid] = acc_v * inv_l;
        }
    } else {
        for (var d = tid; d < head_dim; d = d + 256u) {
            OUT[q_base + d] = OUT[q_base + d] * inv_l;
        }
    }
}
"#;

/// Executes single-dispatch fused FlashAttention Prefill (or sliding-window / softcap decode)
/// directly against VRAM KV caches `[num_kv_heads, max_seq_len, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn run_flash_prefill_attn(
    id_q: TensorId,
    id_k_cache: TensorId,
    id_v_cache: TensorId,
    id_out: TensorId,
    seq_len: u32,
    total_len: u32,
    pos_offset: u32,
    max_seq_len: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    sliding_window: u32,
    softcap: f32,
    kv_is_f16: bool,
) -> Hc4jResult<()> {
    if seq_len == 0 || total_len == 0 || max_seq_len == 0 || num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
        return Err(Hc4jError::InvalidParam(
            "flash_prefill_attn dimensions must be positive",
        ));
    }
    if !num_heads.is_multiple_of(num_kv_heads) {
        return Err(Hc4jError::InvalidParam(
            "flash_prefill_attn num_heads must be divisible by num_kv_heads",
        ));
    }
    if total_len > max_seq_len {
        return Err(Hc4jError::InvalidParam(
            "flash_prefill_attn total_len exceeds max_seq_len",
        ));
    }
    if kv_is_f16 && !head_dim.is_multiple_of(2) {
        return Err(Hc4jError::InvalidParam(
            "flash_prefill_attn with F16 KV cache requires even head_dim",
        ));
    }
    if !scale.is_finite() || !softcap.is_finite() || softcap < 0.0 {
        return Err(Hc4jError::InvalidParam(
            "flash_prefill_attn scale must be finite and softcap >= 0",
        ));
    }
    if id_out == id_q || id_out == id_k_cache || id_out == id_v_cache {
        return Err(Hc4jError::InvalidParam(
            "flash_prefill_attn output must not alias Q, K_cache, or V_cache",
        ));
    }

    let kv_elem_bytes: u64 = if kv_is_f16 { 2 } else { 4 };
    let q_elems = u64::from(seq_len)
        .checked_mul(u64::from(num_heads))
        .and_then(|v| v.checked_mul(u64::from(head_dim)))
        .ok_or(Hc4jError::InvalidParam("flash_prefill_attn Q elements overflow"))?;
    let kv_elems = u64::from(num_kv_heads)
        .checked_mul(u64::from(max_seq_len))
        .and_then(|v| v.checked_mul(u64::from(head_dim)))
        .ok_or(Hc4jError::InvalidParam("flash_prefill_attn KV cache elements overflow"))?;

    let req_q_bytes = q_elems.checked_mul(4).ok_or(Hc4jError::InvalidParam("Q bytes overflow"))?;
    let req_kv_bytes = kv_elems
        .checked_mul(kv_elem_bytes)
        .ok_or(Hc4jError::InvalidParam("KV bytes overflow"))?;

    let mgr = manager()?;
    let engine = mgr.engine();
    let max_binding = engine.limits.max_storage_buffer_binding_size;
    if req_q_bytes > max_binding || req_kv_bytes > max_binding {
        return Err(Hc4jError::Unsupported(
            "flash_prefill_attn operand exceeds max storage buffer binding limit",
        ));
    }
    if mgr.size_of(id_q)? != req_q_bytes || mgr.size_of(id_out)? != req_q_bytes {
        return Err(Hc4jError::InvalidParam("flash_prefill_attn Q/OUT byte size mismatch"));
    }
    if mgr.size_of(id_k_cache)? != req_kv_bytes || mgr.size_of(id_v_cache)? != req_kv_bytes {
        return Err(Hc4jError::InvalidParam("flash_prefill_attn KV cache byte size mismatch"));
    }

    let resident = mgr.acquire_resident(&[id_q, id_k_cache, id_v_cache, id_out])?;
    if resident.spans[0].size < req_q_bytes
        || resident.spans[1].size < req_kv_bytes
        || resident.spans[2].size < req_kv_bytes
        || resident.spans[3].size < req_q_bytes
    {
        return Err(Hc4jError::InvalidParam(
            "flash_prefill_attn span size smaller than required bytes",
        ));
    }

    let total_wg = seq_len
        .checked_mul(num_heads)
        .ok_or(Hc4jError::InvalidParam("flash_prefill_attn seq_len * num_heads overflows"))?;
    let (gx, gy) = grid_2d(total_wg, engine.limits.max_compute_workgroups_per_dimension);
    let (pipeline_name, wgsl) = if kv_is_f16 {
        ("flash_prefill_attn_f16_kv", FLASH_PREFILL_ATTN_F16_KV_WGSL)
    } else {
        ("flash_prefill_attn_f32", FLASH_PREFILL_ATTN_F32_WGSL)
    };
    let pipeline = engine.get_or_compile(pipeline_name, "main", wgsl)?;
    let params = FlashPrefillParams {
        params0: [seq_len, total_len, pos_offset, max_seq_len],
        params1: [num_heads, num_kv_heads, head_dim, scale.to_bits()],
        params2: [sliding_window, softcap.to_bits(), 0, 0],
    };

    let active_kv_bytes = u64::from(num_kv_heads) * u64::from(total_len) * u64::from(head_dim) * kv_elem_bytes;
    let bytes_touched = req_q_bytes * 2 + active_kv_bytes * 2;

    let trap = ErrorTrap::push(&engine.device);
    let recorded = engine.stream.record(1, "nn (flash_prefill_attn)", |rec| {
        let uniform = rec.uniform(bytemuck::bytes_of(&params))?;
        let bg = bind_group(
            engine,
            &pipeline,
            vec![
                resident.spans[0].binding(),
                resident.spans[1].binding(),
                resident.spans[2].binding(),
                resident.spans[3].binding(),
                uniform,
            ],
        );
        rec.dispatch(&pipeline, &bg, (gx, gy, 1), bytes_touched);
        Ok(())
    });
    let trapped = trap.finish();
    recorded.and(trapped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flash_prefill_shaders_have_no_read_only_storage() {
        assert!(!FLASH_PREFILL_ATTN_F32_WGSL.contains("storage, read>"));
        assert!(!FLASH_PREFILL_ATTN_F16_KV_WGSL.contains("storage, read>"));
    }
}
