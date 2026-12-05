//! GGML block-quantized formats (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`), CPU reference
//! codecs, WGSL kernels, and GPU dispatchers.

pub mod dispatch;
pub mod shaders;
pub mod types;

pub use dispatch::{
    run_dequantize_f16, run_dequantize_f32, run_embedding_quant, run_matmul_f32_quant,
};
pub use types::{
    QuantType, bf16_bits_to_f32, dequantize_row_cpu, f16_bits_to_f32, f32_to_bf16_bits,
    f32_to_f16_bits, quantize_row_cpu,
};
