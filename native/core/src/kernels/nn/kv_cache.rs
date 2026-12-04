//! GPU-resident KV-cache append & transpose kernel.
//!
//! Copies and transposes incoming Key or Value slices of shape
//! `[seq_len, num_kv_heads, head_dim]` directly into a pre-allocated VRAM cache
//! of shape `[num_kv_heads, max_seq_len, head_dim]` at
//! `[0..num_kv_heads, pos_offset..pos_offset+seq_len, 0..head_dim]`.

use crate::engine::error::{Hc4jError, Hc4jResult};
use crate::memory::{TensorId, manager};
use crate::kernels::elementwise::grid_for_threads;
use crate::kernels::linalg::matmul::dispatch::bind_group;
use crate::engine::ErrorTrap;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct KvAppendParams {
    params0: [u32; 4],
    params1: [u32; 4],
}

pub const KV_CACHE_APPEND_F32_WGSL: &str = r#"
struct KvAppendParams {
    params0: vec4<u32>,
    params1: vec4<u32>,
}

@group(0) @binding(0) var<storage, read_write> SRC: array<f32>;
@group(0) @binding(1) var<storage, read_write> CACHE: array<f32>;
@group(0) @binding(2) var<uniform> p: KvAppendParams;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = gid.x + gid.y * (nwg.x * 256u);
    let num_kv_heads = p.params0.x;
    let max_seq_len = p.params0.y;
    let head_dim = p.params0.z;
    let pos_offset = p.params1.x;
    let total_elems = p.params1.y;

    if (tid >= total_elems) { return; }

    let d = tid % head_dim;
    let tmp = tid / head_dim;
    let h = tmp % num_kv_heads;
    let s = tmp / num_kv_heads;
    let dst = (h * max_seq_len + (pos_offset + s)) * head_dim + d;
    CACHE[dst] = SRC[tid];
}
"#;

pub const KV_CACHE_APPEND_F16_WGSL: &str = r#"
struct KvAppendParams {
    params0: vec4<u32>,
    params1: vec4<u32>,
}

@group(0) @binding(0) var<storage, read_write> SRC: array<f32>;
@group(0) @binding(1) var<storage, read_write> CACHE_F16: array<u32>;
@group(0) @binding(2) var<uniform> p: KvAppendParams;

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

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = gid.x + gid.y * (nwg.x * 256u);
    let num_kv_heads = p.params0.x;
    let max_seq_len = p.params0.y;
    let half_dim = p.params0.z >> 1u;
    let pos_offset = p.params1.x;
    let total_pairs = p.params1.y;

    if (tid >= total_pairs) { return; }

    let p_idx = tid % half_dim;
    let tmp = tid / half_dim;
    let h = tmp % num_kv_heads;
    let s = tmp / num_kv_heads;
    let src_base = ((s * num_kv_heads + h) * (half_dim * 2u)) + 2u * p_idx;
    let b0 = f32_to_f16_bits(SRC[src_base]);
    let b1 = f32_to_f16_bits(SRC[src_base + 1u]);
    let dst = (h * max_seq_len + (pos_offset + s)) * half_dim + p_idx;
    CACHE_F16[dst] = b0 | (b1 << 16u);
}
"#;

pub const KV_CACHE_UNPACK_F16_WGSL: &str = r#"
struct KvAppendParams {
    params0: vec4<u32>,
    params1: vec4<u32>,
}

@group(0) @binding(0) var<storage, read_write> CACHE_F16: array<u32>;
@group(0) @binding(1) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(2) var<uniform> p: KvAppendParams;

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

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = gid.x + gid.y * (nwg.x * 256u);
    let max_seq_len = p.params0.y;
    let half_dim = p.params0.z >> 1u;
    let slice_len = p.params0.w;
    let start_pos = p.params1.x;
    let total_pairs = p.params1.y;

    if (tid >= total_pairs) { return; }

    let p_idx = tid % half_dim;
    let tmp = tid / half_dim;
    let s = tmp % slice_len;
    let h = tmp / slice_len;
    let src = (h * max_seq_len + (start_pos + s)) * half_dim + p_idx;
    let packed = CACHE_F16[src];
    let dst_base = tid * 2u;
    OUT[dst_base] = f16_bits_to_f32(packed & 0xFFFFu);
    OUT[dst_base + 1u] = f16_bits_to_f32(packed >> 16u);
}
"#;

/// Appends `[seq_len, num_kv_heads, head_dim]` f32 elements from `id_src`
/// into `[num_kv_heads, max_seq_len, head_dim]` `id_cache` starting at `pos_offset`.
pub fn run_kv_cache_append_f32(
    id_src: TensorId,
    id_cache: TensorId,
    num_kv_heads: u32,
    max_seq_len: u32,
    head_dim: u32,
    seq_len: u32,
    pos_offset: u32,
) -> Hc4jResult<()> {
    if num_kv_heads == 0 || max_seq_len == 0 || head_dim == 0 || seq_len == 0 {
        return Err(Hc4jError::InvalidParam(
            "kv_cache_append dimensions (num_kv_heads, max_seq_len, head_dim, seq_len) must be positive",
        ));
    }
    if id_src == id_cache {
        return Err(Hc4jError::InvalidParam("kv_cache_append source and cache must not alias"));
    }
    let end_pos = pos_offset
        .checked_add(seq_len)
        .ok_or(Hc4jError::InvalidParam("kv_cache_append pos_offset + seq_len overflows u32"))?;
    if end_pos > max_seq_len {
        return Err(Hc4jError::InvalidParam("kv_cache_append pos_offset + seq_len exceeds max_seq_len"));
    }

    let total_elems = u64::from(seq_len)
        .checked_mul(u64::from(num_kv_heads))
        .and_then(|v| v.checked_mul(u64::from(head_dim)))
        .ok_or(Hc4jError::InvalidParam("kv_cache_append src elements overflow"))?;
    let total_elems_u32 =
        u32::try_from(total_elems).map_err(|_| Hc4jError::Unsupported("kv_cache_append src elements exceed u32"))?;

    let cache_elems = u64::from(num_kv_heads)
        .checked_mul(u64::from(max_seq_len))
        .and_then(|v| v.checked_mul(u64::from(head_dim)))
        .ok_or(Hc4jError::InvalidParam("kv_cache_append cache elements overflow"))?;

    let req_src_bytes = total_elems
        .checked_mul(4)
        .ok_or(Hc4jError::InvalidParam("kv_cache_append src byte count overflow"))?;
    let req_cache_bytes = cache_elems
        .checked_mul(4)
        .ok_or(Hc4jError::InvalidParam("kv_cache_append cache byte count overflow"))?;

    let mgr = manager()?;
    let engine = mgr.engine();
    let max_binding = engine.limits.max_storage_buffer_binding_size;
    if req_src_bytes > max_binding || req_cache_bytes > max_binding {
        return Err(Hc4jError::Unsupported(
            "kv_cache_append operand exceeds max storage buffer binding limit",
        ));
    }

    if mgr.size_of(id_src)? != req_src_bytes {
        return Err(Hc4jError::InvalidParam("kv_cache_append src byte size mismatch"));
    }
    if mgr.size_of(id_cache)? != req_cache_bytes {
        return Err(Hc4jError::InvalidParam("kv_cache_append cache byte size mismatch"));
    }

    let resident = mgr.acquire_resident(&[id_src, id_cache])?;
    if resident.spans[0].size < req_src_bytes || resident.spans[1].size < req_cache_bytes {
        return Err(Hc4jError::InvalidParam("kv_cache_append span size smaller than required bytes"));
    }

    let grid = grid_for_threads(engine, total_elems)?;
    let pipeline = engine.get_or_compile("kv_cache_append_f32", "main", KV_CACHE_APPEND_F32_WGSL)?;
    let params = KvAppendParams {
        params0: [num_kv_heads, max_seq_len, head_dim, seq_len],
        params1: [pos_offset, total_elems_u32, 0, 0],
    };

    let trap = ErrorTrap::push(&engine.device);
    let recorded = engine.stream.record(1, "nn (kv_cache_append)", |rec| {
        let uniform = rec.uniform(bytemuck::bytes_of(&params))?;
        let bg = bind_group(
            engine,
            &pipeline,
            vec![resident.spans[0].binding(), resident.spans[1].binding(), uniform],
        );
        rec.dispatch(&pipeline, &bg, grid, req_src_bytes * 2);
        Ok(())
    });
    let trapped = trap.finish();
    recorded.and(trapped)
}

/// Appends `[seq_len, num_kv_heads, head_dim]` `f32` elements from `id_src`
/// into packed `f16` `[num_kv_heads, max_seq_len, head_dim / 2]` (`u32`) `id_cache`.
pub fn run_kv_cache_append_f16(
    id_src: TensorId,
    id_cache: TensorId,
    num_kv_heads: u32,
    max_seq_len: u32,
    head_dim: u32,
    seq_len: u32,
    pos_offset: u32,
) -> Hc4jResult<()> {
    if num_kv_heads == 0 || max_seq_len == 0 || head_dim == 0 || seq_len == 0 {
        return Err(Hc4jError::InvalidParam(
            "kv_cache_append_f16 dimensions (num_kv_heads, max_seq_len, head_dim, seq_len) must be positive",
        ));
    }
    if !head_dim.is_multiple_of(2) {
        return Err(Hc4jError::InvalidParam(
            "kv_cache_append_f16 requires head_dim to be even",
        ));
    }
    if id_src == id_cache {
        return Err(Hc4jError::InvalidParam("kv_cache_append_f16 source and cache must not alias"));
    }
    let end_pos = pos_offset
        .checked_add(seq_len)
        .ok_or(Hc4jError::InvalidParam("kv_cache_append_f16 pos_offset + seq_len overflows u32"))?;
    if end_pos > max_seq_len {
        return Err(Hc4jError::InvalidParam("kv_cache_append_f16 pos_offset + seq_len exceeds max_seq_len"));
    }

    let total_elems = u64::from(seq_len)
        .checked_mul(u64::from(num_kv_heads))
        .and_then(|v| v.checked_mul(u64::from(head_dim)))
        .ok_or(Hc4jError::InvalidParam("kv_cache_append_f16 src elements overflow"))?;
    let total_pairs = total_elems / 2;
    let total_pairs_u32 =
        u32::try_from(total_pairs).map_err(|_| Hc4jError::Unsupported("kv_cache_append_f16 pairs exceed u32"))?;

    let cache_elems = u64::from(num_kv_heads)
        .checked_mul(u64::from(max_seq_len))
        .and_then(|v| v.checked_mul(u64::from(head_dim)))
        .ok_or(Hc4jError::InvalidParam("kv_cache_append_f16 cache elements overflow"))?;

    let req_src_bytes = total_elems
        .checked_mul(4)
        .ok_or(Hc4jError::InvalidParam("kv_cache_append_f16 src bytes overflow"))?;
    let req_cache_bytes = cache_elems
        .checked_mul(2)
        .ok_or(Hc4jError::InvalidParam("kv_cache_append_f16 cache bytes overflow"))?;

    let mgr = manager()?;
    let engine = mgr.engine();
    let max_binding = engine.limits.max_storage_buffer_binding_size;
    if req_src_bytes > max_binding || req_cache_bytes > max_binding {
        return Err(Hc4jError::Unsupported(
            "kv_cache_append_f16 operand exceeds max storage buffer binding limit",
        ));
    }

    if mgr.size_of(id_src)? != req_src_bytes {
        return Err(Hc4jError::InvalidParam("kv_cache_append_f16 src byte size mismatch"));
    }
    if mgr.size_of(id_cache)? != req_cache_bytes {
        return Err(Hc4jError::InvalidParam("kv_cache_append_f16 cache byte size mismatch"));
    }

    let resident = mgr.acquire_resident(&[id_src, id_cache])?;
    if resident.spans[0].size < req_src_bytes || resident.spans[1].size < req_cache_bytes {
        return Err(Hc4jError::InvalidParam("kv_cache_append_f16 span size smaller than required bytes"));
    }

    let grid = grid_for_threads(engine, total_pairs)?;
    let pipeline = engine.get_or_compile("kv_cache_append_f16", "main", KV_CACHE_APPEND_F16_WGSL)?;
    let params = KvAppendParams {
        params0: [num_kv_heads, max_seq_len, head_dim, seq_len],
        params1: [pos_offset, total_pairs_u32, 0, 0],
    };

    let trap = ErrorTrap::push(&engine.device);
    let recorded = engine.stream.record(1, "nn (kv_cache_append_f16)", |rec| {
        let uniform = rec.uniform(bytemuck::bytes_of(&params))?;
        let bg = bind_group(
            engine,
            &pipeline,
            vec![resident.spans[0].binding(), resident.spans[1].binding(), uniform],
        );
        rec.dispatch(&pipeline, &bg, grid, req_src_bytes + total_elems * 2);
        Ok(())
    });
    let trapped = trap.finish();
    recorded.and(trapped)
}

/// Unpacks `[0..num_kv_heads, start_pos..start_pos + len, 0..head_dim]` from a packed
/// `f16` KV cache into a contiguous `f32` tensor `[num_kv_heads, len, head_dim]`.
pub fn run_kv_cache_unpack_f16(
    id_cache: TensorId,
    id_out: TensorId,
    num_kv_heads: u32,
    max_seq_len: u32,
    head_dim: u32,
    start_pos: u32,
    len: u32,
) -> Hc4jResult<()> {
    if num_kv_heads == 0 || max_seq_len == 0 || head_dim == 0 || len == 0 {
        return Err(Hc4jError::InvalidParam(
            "kv_cache_unpack_f16 dimensions (num_kv_heads, max_seq_len, head_dim, len) must be positive",
        ));
    }
    if !head_dim.is_multiple_of(2) {
        return Err(Hc4jError::InvalidParam(
            "kv_cache_unpack_f16 requires head_dim to be even",
        ));
    }
    if id_cache == id_out {
        return Err(Hc4jError::InvalidParam("kv_cache_unpack_f16 cache and output must not alias"));
    }
    let end_pos = start_pos
        .checked_add(len)
        .ok_or(Hc4jError::InvalidParam("kv_cache_unpack_f16 start_pos + len overflows u32"))?;
    if end_pos > max_seq_len {
        return Err(Hc4jError::InvalidParam("kv_cache_unpack_f16 start_pos + len exceeds max_seq_len"));
    }

    let out_elems = u64::from(num_kv_heads)
        .checked_mul(u64::from(len))
        .and_then(|v| v.checked_mul(u64::from(head_dim)))
        .ok_or(Hc4jError::InvalidParam("kv_cache_unpack_f16 out elements overflow"))?;
    let total_pairs = out_elems / 2;
    let total_pairs_u32 =
        u32::try_from(total_pairs).map_err(|_| Hc4jError::Unsupported("kv_cache_unpack_f16 pairs exceed u32"))?;

    let cache_elems = u64::from(num_kv_heads)
        .checked_mul(u64::from(max_seq_len))
        .and_then(|v| v.checked_mul(u64::from(head_dim)))
        .ok_or(Hc4jError::InvalidParam("kv_cache_unpack_f16 cache elements overflow"))?;

    let req_cache_bytes = cache_elems
        .checked_mul(2)
        .ok_or(Hc4jError::InvalidParam("kv_cache_unpack_f16 cache bytes overflow"))?;
    let req_out_bytes = out_elems
        .checked_mul(4)
        .ok_or(Hc4jError::InvalidParam("kv_cache_unpack_f16 out bytes overflow"))?;

    let mgr = manager()?;
    let engine = mgr.engine();
    let max_binding = engine.limits.max_storage_buffer_binding_size;
    if req_cache_bytes > max_binding || req_out_bytes > max_binding {
        return Err(Hc4jError::Unsupported(
            "kv_cache_unpack_f16 operand exceeds max storage buffer binding limit",
        ));
    }

    if mgr.size_of(id_cache)? != req_cache_bytes {
        return Err(Hc4jError::InvalidParam("kv_cache_unpack_f16 cache byte size mismatch"));
    }
    if mgr.size_of(id_out)? != req_out_bytes {
        return Err(Hc4jError::InvalidParam("kv_cache_unpack_f16 out byte size mismatch"));
    }

    let resident = mgr.acquire_resident(&[id_cache, id_out])?;
    if resident.spans[0].size < req_cache_bytes || resident.spans[1].size < req_out_bytes {
        return Err(Hc4jError::InvalidParam("kv_cache_unpack_f16 span size smaller than required bytes"));
    }

    let grid = grid_for_threads(engine, total_pairs)?;
    let pipeline = engine.get_or_compile("kv_cache_unpack_f16", "main", KV_CACHE_UNPACK_F16_WGSL)?;
    let params = KvAppendParams {
        params0: [num_kv_heads, max_seq_len, head_dim, len],
        params1: [start_pos, total_pairs_u32, 0, 0],
    };

    let trap = ErrorTrap::push(&engine.device);
    let recorded = engine.stream.record(1, "nn (kv_cache_unpack_f16)", |rec| {
        let uniform = rec.uniform(bytemuck::bytes_of(&params))?;
        let bg = bind_group(
            engine,
            &pipeline,
            vec![resident.spans[0].binding(), resident.spans[1].binding(), uniform],
        );
        rec.dispatch(&pipeline, &bg, grid, out_elems * 2 + req_out_bytes);
        Ok(())
    });
    let trapped = trap.finish();
    recorded.and(trapped)
}
