//! C-ABI entry points for block-quantized kernels (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`):
//! full dequantization, fused Decode GEMV / Prefill GEMM, and quantized embedding lookup (3 symbols).

use hc4rs::engine::error::ffi_guard;
use hc4rs::kernels::quant::{run_dequantize_f32, run_embedding_quant, run_matmul_f32_quant};

#[unsafe(no_mangle)]
pub extern "C" fn dispatch_dequantize_f32(
    id_quant: u64,
    id_out: u64,
    num_elements: u64,
    quant_type: u32,
) -> i32 {
    ffi_guard("dispatch_dequantize_f32", || {
        run_dequantize_f32(id_quant, id_out, num_elements, quant_type)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn dispatch_matmul_f32_quant(
    id_a: u64,
    id_b_quant: u64,
    id_out: u64,
    m: u32,
    n: u32,
    k: u32,
    quant_type: u32,
) -> i32 {
    ffi_guard("dispatch_matmul_f32_quant", || {
        run_matmul_f32_quant(id_a, id_b_quant, id_out, m, n, k, quant_type)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn dispatch_embedding_quant(
    id_table_quant: u64,
    id_indices: u64,
    id_out: u64,
    vocab_size: u32,
    hidden_dim: u32,
    num_tokens: u32,
    quant_type: u32,
) -> i32 {
    ffi_guard("dispatch_embedding_quant", || {
        run_embedding_quant(
            id_table_quant,
            id_indices,
            id_out,
            vocab_size,
            hidden_dim,
            num_tokens,
            quant_type,
        )
    })
}
