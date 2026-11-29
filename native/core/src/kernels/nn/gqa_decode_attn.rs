//! Single-dispatch fused Grouped-Query Attention (GQA/MHA) decode kernel.
//!
//! Reads directly from pre-allocated VRAM KV caches `[num_kv_heads, max_seq_len, head_dim]`
//! up to `total_len` tokens with zero KV slicing, zero GQA head-expansion, zero permutes,
//! and zero intermediate score allocations.

use crate::engine::ErrorTrap;
use crate::engine::error::{Hc4jError, Hc4jResult};
use crate::kernels::elementwise::grid_2d;
use crate::kernels::linalg::matmul::dispatch::bind_group;
use crate::memory::{TensorId, manager};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GqaDecodeParams {
    params0: [u32; 4],
    params1: [u32; 4],
}

pub const GQA_DECODE_ATTN_F32_WGSL: &str = r#"
struct GqaDecodeParams {
    params0: vec4<u32>,
    params1: vec4<u32>,
}

@group(0) @binding(0) var<storage, read_write> Q: array<f32>;
@group(0) @binding(1) var<storage, read_write> K_CACHE: array<f32>;
@group(0) @binding(2) var<storage, read_write> V_CACHE: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(4) var<uniform> p: GqaDecodeParams;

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
    let num_heads = p.params0.x;
    let num_kv_heads = p.params0.y;
    let max_seq_len = p.params0.z;
    let total_len = p.params0.w;
    let head_dim = p.params1.x;
    let scale = bitcast<f32>(p.params1.y);

    let h = wid.x + wid.y * nwg.x;
    if (h >= num_heads) { return; }

    let tid = lid.x;
    let group_size = num_heads / num_kv_heads;
    let kv_h = h / group_size;
    let q_base = h * head_dim;

    if (head_dim <= 256u && tid < head_dim) {
        sq[tid] = Q[q_base + tid];
    }
    workgroupBarrier();

    // Pass 1: Online max & sum-exp across 0..total_len
    var m_local = -3.402823e38;
    var l_local = 0.0;
    for (var t = tid; t < total_len; t = t + 256u) {
        let k_base = (kv_h * max_seq_len + t) * head_dim;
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
        let score = dot_val * scale;
        if (l_local == 0.0) {
            m_local = score;
            l_local = 1.0;
        } else {
            let m_new = max(m_local, score);
            l_local = l_local * exp(m_local - m_new) + exp(score - m_new);
            m_local = m_new;
        }
    }

    sm[tid] = m_local;
    sl[tid] = l_local;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            let m1 = sm[tid];
            let l1 = sl[tid];
            let m2 = sm[tid + s];
            let l2 = sl[tid + s];
            if (l2 > 0.0) {
                if (l1 == 0.0) {
                    sm[tid] = m2;
                    sl[tid] = l2;
                } else {
                    let m_new = max(m1, m2);
                    sl[tid] = l1 * exp(m1 - m_new) + l2 * exp(m2 - m_new);
                    sm[tid] = m_new;
                }
            }
        }
        workgroupBarrier();
    }
    let m_h = sm[0];
    let l_h = max(sl[0], 1e-30);

    // Pass 2: Tiled normalized weight * V accumulation (256 tokens per tile)
    var sum_v = 0.0;
    let v_head_base = kv_h * max_seq_len * head_dim;
    for (var t0 = 0u; t0 < total_len; t0 = t0 + 256u) {
        let t = t0 + tid;
        var w_t = 0.0;
        if (t < total_len) {
            let k_base = (kv_h * max_seq_len + t) * head_dim;
            var dot_val = 0.0;
            if (head_dim <= 256u) {
                for (var dd = 0u; dd < head_dim; dd = dd + 1u) {
                    dot_val = fma(sq[dd], K_CACHE[k_base + dd], dot_val);
                }
            } else {
                for (var dd = 0u; dd < head_dim; dd = dd + 1u) {
                    dot_val = fma(Q[q_base + dd], K_CACHE[k_base + dd], dot_val);
                }
            }
            w_t = exp(dot_val * scale - m_h) / l_h;
        }
        weights[tid] = w_t;
        workgroupBarrier();

        let count = min(256u, total_len - t0);
        if (head_dim <= 256u) {
            if (tid < head_dim) {
                let v_col_base = v_head_base + tid;
                for (var j = 0u; j < count; j = j + 1u) {
                    sum_v = fma(weights[j], V_CACHE[v_col_base + (t0 + j) * head_dim], sum_v);
                }
            }
        } else {
            for (var d = tid; d < head_dim; d = d + 256u) {
                var acc = select(0.0, OUT[q_base + d], t0 > 0u);
                let v_col_base = v_head_base + d;
                for (var j = 0u; j < count; j = j + 1u) {
                    acc = fma(weights[j], V_CACHE[v_col_base + (t0 + j) * head_dim], acc);
                }
                OUT[q_base + d] = acc;
            }
        }
        workgroupBarrier();
    }

    if (head_dim <= 256u && tid < head_dim) {
        OUT[q_base + tid] = sum_v;
    }
}
"#;

/// Executes single-token GQA/MHA decode attention directly against pre-allocated VRAM KV caches.
#[allow(clippy::too_many_arguments)]
pub fn run_gqa_decode_attn_f32(
    id_q: TensorId,
    id_k_cache: TensorId,
    id_v_cache: TensorId,
    id_out: TensorId,
    num_heads: u32,
    num_kv_heads: u32,
    max_seq_len: u32,
    total_len: u32,
    head_dim: u32,
    scale_bits: u32,
) -> Hc4jResult<()> {
    if num_heads == 0 || num_kv_heads == 0 || max_seq_len == 0 || total_len == 0 || head_dim == 0 {
        return Err(Hc4jError::InvalidParam(
            "gqa_decode_attn dimensions (num_heads, num_kv_heads, max_seq_len, total_len, head_dim) must be positive",
        ));
    }
    if !num_heads.is_multiple_of(num_kv_heads) {
        return Err(Hc4jError::InvalidParam(
            "gqa_decode_attn num_heads must be divisible by num_kv_heads",
        ));
    }
    if total_len > max_seq_len {
        return Err(Hc4jError::InvalidParam(
            "gqa_decode_attn total_len exceeds max_seq_len",
        ));
    }
    if id_out == id_q || id_out == id_k_cache || id_out == id_v_cache {
        return Err(Hc4jError::InvalidParam(
            "gqa_decode_attn output must not alias Q, K_cache, or V_cache",
        ));
    }
    if !f32::from_bits(scale_bits).is_finite() {
        return Err(Hc4jError::InvalidParam("gqa_decode_attn scale must be finite"));
    }

    let q_elems = u64::from(num_heads)
        .checked_mul(u64::from(head_dim))
        .ok_or(Hc4jError::InvalidParam("gqa_decode_attn Q elements overflow"))?;
    let kv_elems = u64::from(num_kv_heads)
        .checked_mul(u64::from(max_seq_len))
        .and_then(|v| v.checked_mul(u64::from(head_dim)))
        .ok_or(Hc4jError::InvalidParam("gqa_decode_attn KV cache elements overflow"))?;

    let req_q_bytes = q_elems.checked_mul(4).ok_or(Hc4jError::InvalidParam("Q bytes overflow"))?;
    let req_kv_bytes = kv_elems.checked_mul(4).ok_or(Hc4jError::InvalidParam("KV bytes overflow"))?;

    let mgr = manager()?;
    let engine = mgr.engine();
    let max_binding = engine.limits.max_storage_buffer_binding_size;
    if req_q_bytes > max_binding || req_kv_bytes > max_binding {
        return Err(Hc4jError::Unsupported(
            "gqa_decode_attn operand exceeds max storage buffer binding limit",
        ));
    }

    if mgr.size_of(id_q)? != req_q_bytes || mgr.size_of(id_out)? != req_q_bytes {
        return Err(Hc4jError::InvalidParam("gqa_decode_attn Q/OUT byte size mismatch"));
    }
    if mgr.size_of(id_k_cache)? != req_kv_bytes || mgr.size_of(id_v_cache)? != req_kv_bytes {
        return Err(Hc4jError::InvalidParam("gqa_decode_attn KV cache byte size mismatch"));
    }

    let resident = mgr.acquire_resident(&[id_q, id_k_cache, id_v_cache, id_out])?;
    if resident.spans[0].size < req_q_bytes
        || resident.spans[1].size < req_kv_bytes
        || resident.spans[2].size < req_kv_bytes
        || resident.spans[3].size < req_q_bytes
    {
        return Err(Hc4jError::InvalidParam(
            "gqa_decode_attn span size smaller than required bytes",
        ));
    }

    let (gx, gy) = grid_2d(num_heads, engine.limits.max_compute_workgroups_per_dimension);
    let pipeline = engine.get_or_compile("gqa_decode_attn_f32", "main", GQA_DECODE_ATTN_F32_WGSL)?;
    let params = GqaDecodeParams {
        params0: [num_heads, num_kv_heads, max_seq_len, total_len],
        params1: [head_dim, scale_bits, 0, 0],
    };

    let active_kv_bytes = u64::from(num_kv_heads) * u64::from(total_len) * u64::from(head_dim) * 4;
    let bytes_touched = req_q_bytes * 2 + active_kv_bytes * 2;

    let trap = ErrorTrap::push(&engine.device);
    let recorded = engine.stream.record(1, "nn (gqa_decode_attn)", |rec| {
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
