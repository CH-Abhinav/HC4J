//! GPU dispatchers for `Q4_0`, `Q8_0`, `Q4_K`, and `Q6_K` dequantization,
//! Decode GEMV (`M = 1`, portable & subgroup), Prefill GEMM (`M > 1`),
//! and quantized Embedding Gather.

use std::sync::OnceLock;

use crate::engine::{ErrorTrap, SubgroupVariant};
use crate::engine::error::{Hc4jError, Hc4jResult};
use crate::kernels::elementwise::{grid_2d, grid_for_threads};
use crate::kernels::linalg::f16_matmul::encode_matmul_f32_f16_resource;
use crate::kernels::linalg::matmul::dispatch::{bind_group, tiled_grid};
use crate::kernels::linalg::matmul::plan::FLAG_TRANS_B;
use crate::kernels::reduce::params_bytes;
use crate::memory::{TensorId, manager};

use super::shaders::{
    dequantize_f16_threads_per_block, dequantize_f16_wgsl, dequantize_f32_wgsl, embedding_quant_wgsl,
    gemm_tiled64_quant_wgsl, gemv_quant_multirow_wgsl,
};
use super::types::QuantType;

fn align_up_4(bytes: u64) -> Hc4jResult<u64> {
    bytes
        .checked_add(3)
        .map(|v| v & !3)
        .ok_or(Hc4jError::InvalidParam("quantized byte size overflows u64"))
}

fn qtype_index(qtype: QuantType) -> usize {
    qtype as u32 as usize
}

fn qtype_tag(qtype: QuantType) -> &'static str {
    match qtype {
        QuantType::Q4_0 => "q4_0",
        QuantType::Q8_0 => "q8_0",
        QuantType::Q4_K => "q4_k",
        QuantType::Q6_K => "q6_k",
    }
}

/// Dequantizes a `QuantType` buffer (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) into `f32`.
pub fn run_dequantize_f32(
    id_quant: TensorId,
    id_out: TensorId,
    num_elements: u64,
    quant_type: u32,
) -> Hc4jResult<()> {
    let qtype = QuantType::from_code(quant_type)?;
    if id_quant == id_out {
        return Err(Hc4jError::InvalidParam(
            "dequantize output must not alias quantized input",
        ));
    }

    let raw_q_bytes = qtype.byte_size_for_elements(num_elements)?;
    if raw_q_bytes > u32::MAX as u64 {
        return Err(Hc4jError::Unsupported(
            "quantized tensor exceeds 4 GiB u32 byte offset limit",
        ));
    }
    let req_q_bytes = align_up_4(raw_q_bytes)?;
    let req_out_bytes = num_elements
        .checked_mul(4)
        .ok_or(Hc4jError::InvalidParam("dequantize output bytes overflow u64"))?;
    let num_elems_u32 = u32::try_from(num_elements)
        .map_err(|_| Hc4jError::Unsupported("dequantize num_elements exceeds u32"))?;

    let mgr = manager()?;
    let engine = mgr.engine();

    let resident = mgr.acquire_resident(&[id_quant, id_out])?;
    if resident.spans[0].size < req_q_bytes {
        return Err(Hc4jError::InvalidParam(
            "quantized input buffer smaller than required blocks",
        ));
    }
    if resident.spans[1].size < req_out_bytes {
        return Err(Hc4jError::InvalidParam(
            "dequantize output buffer smaller than num_elements * 4",
        ));
    }

    static SHADERS: [OnceLock<String>; 4] = [
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
    ];
    let wgsl = SHADERS[qtype_index(qtype)].get_or_init(|| dequantize_f32_wgsl(qtype));
    let pipeline_name = match qtype {
        QuantType::Q4_0 => "dequantize_f32_q4_0",
        QuantType::Q8_0 => "dequantize_f32_q8_0",
        QuantType::Q4_K => "dequantize_f32_q4_k",
        QuantType::Q6_K => "dequantize_f32_q6_k",
    };

    let grid = grid_for_threads(engine, num_elements)?;
    let pipeline = engine.get_or_compile(pipeline_name, "main", wgsl)?;

    let trap = ErrorTrap::push(&engine.device);
    let recorded = engine.stream.record(1, "quant (dequantize_f32)", |rec| {
        let uniform = rec.uniform(&params_bytes([num_elems_u32, 0, 0, 0]))?;
        let bg = bind_group(
            engine,
            &pipeline,
            vec![
                resident.spans[0].binding(),
                resident.spans[1].binding(),
                uniform,
            ],
        );
        rec.dispatch(&pipeline, &bg, grid, req_q_bytes + req_out_bytes);
        Ok(())
    });
    let trapped = trap.finish();
    recorded.and(trapped)
}

#[allow(clippy::too_many_arguments)]
fn encode_dequantize_f16_resource(
    engine: &crate::engine::GpuEngine,
    span_q: &crate::memory::DeviceSpan,
    out_binding: wgpu::BindingResource<'_>,
    num_elements: u64,
    qtype: QuantType,
    req_q_bytes: u64,
    req_out_bytes: u64,
) -> Hc4jResult<()> {
    let num_blocks = num_elements / (qtype.block_size() as u64);
    let num_blocks_u32 = u32::try_from(num_blocks)
        .map_err(|_| Hc4jError::Unsupported("dequantize_f16 num_blocks exceeds u32"))?;
    let total_threads = num_blocks
        .checked_mul(u64::from(dequantize_f16_threads_per_block(qtype)))
        .ok_or(Hc4jError::InvalidParam("dequantize_f16 thread count overflows"))?;

    static PORTABLE_SHADERS: [OnceLock<String>; 4] = [const { OnceLock::new() }; 4];
    static FAST_SHADERS: [OnceLock<String>; 4] = [const { OnceLock::new() }; 4];

    let idx = qtype_index(qtype);
    let tag = qtype_tag(qtype);
    let fast_pack = engine.features.shader_f16;
    let wgsl = if fast_pack {
        FAST_SHADERS[idx].get_or_init(|| dequantize_f16_wgsl(qtype, true))
    } else {
        PORTABLE_SHADERS[idx].get_or_init(|| dequantize_f16_wgsl(qtype, false))
    };
    let pipeline_name = if fast_pack {
        format!("dequantize_f16_{tag}_fast")
    } else {
        format!("dequantize_f16_{tag}")
    };

    let grid = grid_for_threads(engine, total_threads)?;
    let pipeline = engine.get_or_compile(&pipeline_name, "main", wgsl)?;

    let trap = ErrorTrap::push(&engine.device);
    let recorded = engine.stream.record(1, "quant (dequantize_f16)", |rec| {
        let uniform = rec.uniform(&params_bytes([num_blocks_u32, 0, 0, 0]))?;
        let bg = bind_group(engine, &pipeline, vec![span_q.binding(), out_binding, uniform]);
        rec.dispatch(&pipeline, &bg, grid, req_q_bytes + req_out_bytes);
        Ok(())
    });
    let trapped = trap.finish();
    recorded.and(trapped)
}

/// Dequantizes a `QuantType` buffer (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) straight into packed `DType::F16` (`u32` pairs).
pub fn run_dequantize_f16(
    id_quant: TensorId,
    id_out_f16: TensorId,
    num_elements: u64,
    quant_type: u32,
) -> Hc4jResult<()> {
    let qtype = QuantType::from_code(quant_type)?;
    if id_quant == id_out_f16 {
        return Err(Hc4jError::InvalidParam(
            "dequantize_f16 output must not alias quantized input",
        ));
    }

    let raw_q_bytes = qtype.byte_size_for_elements(num_elements)?;
    if raw_q_bytes > u32::MAX as u64 {
        return Err(Hc4jError::Unsupported(
            "quantized tensor exceeds 4 GiB u32 byte offset limit",
        ));
    }
    let req_q_bytes = align_up_4(raw_q_bytes)?;
    let raw_out_bytes = num_elements
        .checked_mul(2)
        .ok_or(Hc4jError::InvalidParam("dequantize_f16 output bytes overflow u64"))?;
    let req_out_bytes = align_up_4(raw_out_bytes)?;

    let mgr = manager()?;
    let engine = mgr.engine();

    let resident = mgr.acquire_resident(&[id_quant, id_out_f16])?;
    if resident.spans[0].size < req_q_bytes {
        return Err(Hc4jError::InvalidParam(
            "quantized input buffer smaller than required blocks",
        ));
    }
    if resident.spans[1].size < req_out_bytes {
        return Err(Hc4jError::InvalidParam(
            "dequantize_f16 output buffer smaller than packed num_elements * 2",
        ));
    }

    encode_dequantize_f16_resource(
        engine,
        &resident.spans[0],
        resident.spans[1].binding(),
        num_elements,
        qtype,
        req_q_bytes,
        req_out_bytes,
    )
}

/// Computes `C[M, N] = A[M, K] @ dequant(B_quant[N, K])^T` directly in `f32` registers.
/// Uses multi-row subgroup Decode GEMV (`M == 1`) when supported, portable tree GEMV otherwise,
/// and tiled Prefill GEMM for `M > 1`.
pub fn run_matmul_f32_quant(
    id_a: TensorId,
    id_b_quant: TensorId,
    id_out: TensorId,
    m: u32,
    n: u32,
    k: u32,
    quant_type: u32,
) -> Hc4jResult<()> {
    run_matmul_f32_quant_impl(id_a, id_b_quant, id_out, m, n, k, quant_type, false, None)
}

#[cfg(test)]
pub(crate) fn run_matmul_f32_quant_portable(
    id_a: TensorId,
    id_b_quant: TensorId,
    id_out: TensorId,
    m: u32,
    n: u32,
    k: u32,
    quant_type: u32,
) -> Hc4jResult<()> {
    run_matmul_f32_quant_impl(id_a, id_b_quant, id_out, m, n, k, quant_type, true, None)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_matmul_f32_quant_with_rows(
    id_a: TensorId,
    id_b_quant: TensorId,
    id_out: TensorId,
    m: u32,
    n: u32,
    k: u32,
    quant_type: u32,
    force_portable: bool,
    force_n_rows: u32,
) -> Hc4jResult<()> {
    run_matmul_f32_quant_impl(
        id_a,
        id_b_quant,
        id_out,
        m,
        n,
        k,
        quant_type,
        force_portable,
        Some(force_n_rows),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_matmul_f32_quant_impl(
    id_a: TensorId,
    id_b_quant: TensorId,
    id_out: TensorId,
    m: u32,
    n: u32,
    k: u32,
    quant_type: u32,
    force_portable: bool,
    force_n_rows: Option<u32>,
) -> Hc4jResult<()> {
    let qtype = QuantType::from_code(quant_type)?;
    if m == 0 || n == 0 || k == 0 {
        return Err(Hc4jError::InvalidParam("m, n, and k must be positive"));
    }
    if !(k as usize).is_multiple_of(qtype.block_size()) {
        return Err(Hc4jError::InvalidParam(
            "quantized matmul inner K dimension must be divisible by block_size",
        ));
    }
    if id_out == id_a || id_out == id_b_quant {
        return Err(Hc4jError::InvalidParam("matmul result must not alias an operand"));
    }

    let elems_a = (m as u64)
        .checked_mul(k as u64)
        .ok_or(Hc4jError::InvalidParam("A element count overflows u64"))?;
    let elems_b = (n as u64)
        .checked_mul(k as u64)
        .ok_or(Hc4jError::InvalidParam("B element count overflows u64"))?;
    let elems_out = (m as u64)
        .checked_mul(n as u64)
        .ok_or(Hc4jError::InvalidParam("output element count overflows u64"))?;

    let raw_b_bytes = qtype.byte_size_for_elements(elems_b)?;
    if raw_b_bytes > u32::MAX as u64 {
        return Err(Hc4jError::Unsupported(
            "quantized weight matrix exceeds 4 GiB u32 byte offset limit",
        ));
    }

    let req_a_bytes = elems_a
        .checked_mul(4)
        .ok_or(Hc4jError::InvalidParam("A byte size overflows u64"))?;
    let req_b_bytes = align_up_4(raw_b_bytes)?;
    let req_out_bytes = elems_out
        .checked_mul(4)
        .ok_or(Hc4jError::InvalidParam("output byte size overflows u64"))?;

    let mgr = manager()?;
    let engine = mgr.engine();

    let resident = mgr.acquire_resident(&[id_a, id_b_quant, id_out])?;
    if resident.spans[0].size < req_a_bytes {
        return Err(Hc4jError::InvalidParam("A matrix smaller than M * K"));
    }
    if resident.spans[1].size < req_b_bytes {
        return Err(Hc4jError::InvalidParam("quantized B matrix smaller than N * K blocks"));
    }
    if resident.spans[2].size < req_out_bytes {
        return Err(Hc4jError::InvalidParam("output matrix smaller than M * N"));
    }

    static GEMV_PORTABLE: [[OnceLock<String>; 4]; 3] =
        [const { [const { OnceLock::new() }; 4] }; 3];
    static GEMV_SG32: [[OnceLock<String>; 4]; 3] =
        [const { [const { OnceLock::new() }; 4] }; 3];
    static GEMV_SG64: [[OnceLock<String>; 4]; 3] =
        [const { [const { OnceLock::new() }; 4] }; 3];
    static GEMV_SGH32: [[OnceLock<String>; 4]; 3] =
        [const { [const { OnceLock::new() }; 4] }; 3];
    static GEMV_SGH64: [[OnceLock<String>; 4]; 3] =
        [const { [const { OnceLock::new() }; 4] }; 3];
    static GEMM_TILED64: [OnceLock<String>; 4] = [const { OnceLock::new() }; 4];

    let idx = qtype_index(qtype);
    let tag = qtype_tag(qtype);
    let sg_variant = if force_portable {
        None
    } else {
        engine.features.gemv_subgroup_variant()
    };

    let (pipeline_name, wgsl, grid) = if m == 1 {
        let n_rows = match force_n_rows {
            Some(1) => 1u32,
            Some(2) => 2u32,
            Some(_) => 4u32,
            None => {
                if n > 512 {
                    4
                } else if n > 128 {
                    2
                } else {
                    1
                }
            }
        };
        let nr_idx = match n_rows {
            1 => 0,
            2 => 1,
            _ => 2,
        };
        let warps_per_wg = if n_rows == 4 { 4u32 } else { 2u32 };
        let rows_per_wg = warps_per_wg * n_rows;
        let n_wg = n.div_ceil(rows_per_wg);
        let (gx, gy) = grid_2d(n_wg, engine.limits.max_compute_workgroups_per_dimension);
        match sg_variant {
            Some(v) => {
                let cache = match v {
                    SubgroupVariant::FixedWave(64) => &GEMV_SG64[nr_idx][idx],
                    SubgroupVariant::FixedWave(_) => &GEMV_SG32[nr_idx][idx],
                    SubgroupVariant::HybridWave(64) => &GEMV_SGH64[nr_idx][idx],
                    SubgroupVariant::HybridWave(_) => &GEMV_SGH32[nr_idx][idx],
                };
                let src = cache.get_or_init(|| gemv_quant_multirow_wgsl(qtype, Some(v), n_rows));
                (
                    format!("matmul_f32_{tag}_gemv_{}_r{n_rows}", v.tag()),
                    src.as_str(),
                    (gx, gy, 1),
                )
            }
            None => {
                let src = GEMV_PORTABLE[nr_idx][idx]
                    .get_or_init(|| gemv_quant_multirow_wgsl(qtype, None, n_rows));
                (
                    format!("matmul_f32_{tag}_gemv_u32_r{n_rows}"),
                    src.as_str(),
                    (gx, gy, 1),
                )
            }
        }
    } else {
        if m >= 16
            && let Some(raw_f16_bytes) = elems_b.checked_mul(2)
            && let Ok(req_f16_bytes) = align_up_4(raw_f16_bytes)
            && req_f16_bytes <= engine.limits.max_storage_buffer_binding_size
            && req_f16_bytes <= engine.limits.max_buffer_size
            && let Ok(scratch) = engine.acquire_quant_f16_scratch(req_f16_bytes)
        {
            let scratch_size = std::num::NonZeroU64::new(req_f16_bytes);
            let b_res_deq = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &scratch,
                offset: 0,
                size: scratch_size,
            });
            let b_res_mm = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &scratch,
                offset: 0,
                size: scratch_size,
            });
            struct StreamBatch<'a> {
                stream: &'a crate::engine::stream::CommandStream,
                ended: bool,
            }
            impl Drop for StreamBatch<'_> {
                fn drop(&mut self) {
                    if !self.ended {
                        let _ = self.stream.end_batch();
                    }
                }
            }
            engine.stream.begin_batch();
            let mut batch = StreamBatch { stream: &engine.stream, ended: false };
            encode_dequantize_f16_resource(
                engine,
                &resident.spans[1],
                b_res_deq,
                elems_b,
                qtype,
                req_b_bytes,
                req_f16_bytes,
            )?;
            encode_matmul_f32_f16_resource(
                engine,
                &resident.spans[0],
                b_res_mm,
                &resident.spans[2],
                req_a_bytes,
                req_f16_bytes,
                req_out_bytes,
                m,
                n,
                k,
                FLAG_TRANS_B,
            )?;
            batch.ended = true;
            return engine.stream.end_batch();
        }
        let src = GEMM_TILED64[idx].get_or_init(|| gemm_tiled64_quant_wgsl(qtype));
        let grid = tiled_grid(engine, n.div_ceil(64), m.div_ceil(64))?;
        (format!("matmul_f32_{tag}_tiled64"), src.as_str(), grid)
    };

    let pipeline = engine.get_or_compile(&pipeline_name, "main", wgsl)?;
    let trap = ErrorTrap::push(&engine.device);
    let recorded = engine.stream.record(1, "matmul (f32 x quant)", |rec| {
        let uniform = rec.uniform(&params_bytes([m, n, k, quant_type]))?;
        let bg = bind_group(
            engine,
            &pipeline,
            vec![
                resident.spans[0].binding(),
                resident.spans[1].binding(),
                resident.spans[2].binding(),
                uniform,
            ],
        );
        rec.dispatch(&pipeline, &bg, grid, req_a_bytes + req_b_bytes + req_out_bytes);
        Ok(())
    });
    let trapped = trap.finish();
    recorded.and(trapped)
}

/// Fused quantized token embedding gather: `out[tok, col] = dequant(table_quant[indices[tok], col])`.
/// Out-of-bounds token indices (`< 0 || >= vocab_size`) write IEEE-754 `NaN`.
pub fn run_embedding_quant(
    id_table_quant: TensorId,
    id_indices: TensorId,
    id_out: TensorId,
    vocab_size: u32,
    hidden_dim: u32,
    num_tokens: u32,
    quant_type: u32,
) -> Hc4jResult<()> {
    let qtype = QuantType::from_code(quant_type)?;
    if vocab_size == 0 || hidden_dim == 0 || num_tokens == 0 {
        return Err(Hc4jError::InvalidParam(
            "vocab_size, hidden_dim, and num_tokens must be positive",
        ));
    }
    if !(hidden_dim as usize).is_multiple_of(qtype.block_size()) {
        return Err(Hc4jError::InvalidParam(
            "quantized embedding hidden_dim must be divisible by block_size",
        ));
    }
    if id_out == id_table_quant || id_out == id_indices {
        return Err(Hc4jError::InvalidParam(
            "embedding output must not alias table or indices",
        ));
    }

    let table_elems = (vocab_size as u64)
        .checked_mul(hidden_dim as u64)
        .ok_or(Hc4jError::InvalidParam("embedding table elements overflow u64"))?;
    let total = (num_tokens as u64)
        .checked_mul(hidden_dim as u64)
        .ok_or(Hc4jError::InvalidParam("embedding output elements overflow u64"))?;

    let raw_table_bytes = qtype.byte_size_for_elements(table_elems)?;
    if raw_table_bytes > u32::MAX as u64 {
        return Err(Hc4jError::Unsupported(
            "quantized embedding table exceeds 4 GiB u32 byte offset limit",
        ));
    }
    let req_table_bytes = align_up_4(raw_table_bytes)?;
    let req_indices_bytes = (num_tokens as u64)
        .checked_mul(4)
        .ok_or(Hc4jError::InvalidParam("indices byte size overflows u64"))?;
    let req_out_bytes = total
        .checked_mul(4)
        .ok_or(Hc4jError::InvalidParam("output byte size overflows u64"))?;
    let total_u32 = u32::try_from(total)
        .map_err(|_| Hc4jError::Unsupported("embedding total outputs exceed u32"))?;

    let mgr = manager()?;
    let engine = mgr.engine();

    let resident = mgr.acquire_resident(&[id_table_quant, id_indices, id_out])?;
    if resident.spans[0].size < req_table_bytes {
        return Err(Hc4jError::InvalidParam(
            "quantized embedding table smaller than vocab_size * hidden_dim blocks",
        ));
    }
    if resident.spans[1].size < req_indices_bytes {
        return Err(Hc4jError::InvalidParam("indices buffer smaller than num_tokens"));
    }
    if resident.spans[2].size < req_out_bytes {
        return Err(Hc4jError::InvalidParam(
            "output buffer smaller than num_tokens * hidden_dim",
        ));
    }

    static EMBED_SHADERS: [OnceLock<String>; 4] = [
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
    ];
    let wgsl = EMBED_SHADERS[qtype_index(qtype)].get_or_init(|| embedding_quant_wgsl(qtype));
    let pipeline_name = format!("embedding_{}", qtype_tag(qtype));

    let grid = grid_for_threads(engine, total)?;
    let pipeline = engine.get_or_compile(&pipeline_name, "main", wgsl)?;

    let trap = ErrorTrap::push(&engine.device);
    let recorded = engine.stream.record(1, "nn (embedding_quant)", |rec| {
        let uniform = rec.uniform(&params_bytes([vocab_size, hidden_dim, num_tokens, total_u32]))?;
        let bg = bind_group(
            engine,
            &pipeline,
            vec![
                resident.spans[0].binding(),
                resident.spans[1].binding(),
                resident.spans[2].binding(),
                uniform,
            ],
        );
        rec.dispatch(&pipeline, &bg, grid, req_indices_bytes + req_out_bytes);
        Ok(())
    });
    let trapped = trap.finish();
    recorded.and(trapped)
}
