//! Every WGSL source the engine can generate, parsed and validated by naga.
//! Runs without a GPU and catches shader bugs at `cargo test` time instead of
//! as runtime validation errors.

use naga::valid::{Capabilities, ValidationFlags, Validator};

use crate::engine::SubgroupVariant;
use crate::kernels::elementwise::{COPY_STRIDED_WGSL, generate_unary_shader, generate_unary_shader_with};
use crate::kernels::fusion::{self, op};
use crate::kernels::linalg::batched::BATCHED_TILED16_WGSL;
use crate::kernels::linalg::f16_matmul::{
    MATMUL_F32_F16_GEMV_TRANS_B_VEC4_SG_WGSL, MATMUL_F32_F16_GEMV_TRANS_B_VEC4_WGSL,
    MATMUL_F32_F16_GEMV_TRANS_B_WGSL, MATMUL_F32_F16_TILED16_WGSL,
    f16_gemv_vec4_sg_wgsl, matmul_f32_f16_reg_trans_b_native_f16_wgsl,
    matmul_f32_f16_reg_trans_b_wgsl,
};
use crate::kernels::linalg::matmul::{
    TILE_64, TILE_128, TILED16_WGSL, TRANSPOSE_WGSL, gemv_cols_wgsl, gemv_rows_wgsl, register_kernel_wgsl,
};
use crate::kernels::math::{
    CAST_F16_TO_F32_WGSL, CAST_F32_TO_F16_WGSL, CAST_F32_TO_I32_WGSL, CAST_I32_TO_F32_WGSL, DataType,
    SIGN_F32_PRELUDE, generate_compare_shader, generate_elem_shader, generate_functional_binary_shader,
    generate_same_dtype_copy_wgsl, generate_unary_i32_shader, generate_where_shader,
};
use crate::kernels::nn::{
    Activation, RowOp, gated_act_mul_split_wgsl, gated_act_mul_wgsl, residual_rms_norm_wgsl,
    row_bias_wgsl, split_qkv_wgsl,
};
use crate::kernels::quant::QuantType;
use crate::kernels::quant::shaders::{
    dequantize_f16_wgsl, dequantize_f32_wgsl, embedding_quant_wgsl, gemm_tiled16_quant_wgsl,
    gemm_tiled64_quant_wgsl, gemv_quant_multirow_wgsl, gemv_quant_variant_wgsl, gemv_quant_wgsl,
};
use crate::kernels::reduce::{
    Load, ReduceOp, axis_argmax_wgsl, axis_kernel_wgsl, flat_kernel_wgsl, row_argmax_wgsl, row_kernel_wgsl,
};

fn validate_with(name: &str, wgsl: &str, capabilities: Capabilities) {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("{name}: parse error\n{}\n{wgsl}", e.emit_to_string(wgsl)));
    if let Err(e) = Validator::new(ValidationFlags::all(), capabilities).validate(&module) {
        panic!("{name}: validation error {e:?}\n{wgsl}");
    }
}

/// Portable kernels must validate with no optional capabilities at all.
fn validate(name: &str, wgsl: &str) {
    validate_with(name, wgsl, Capabilities::empty());
}

#[test]
fn unary_suites() {
    let ops = [
        "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "exp", "log",
        "log2", "0.4342944819032518 * log", "sqrt", "abs", "floor", "ceil", "round", "inverseSqrt",
    ];
    for op in ops {
        validate(op, &generate_unary_shader(op));
    }
    let sign_f32_shader = generate_unary_shader_with(SIGN_F32_PRELUDE, "sign4_f32", "sign1_f32");
    validate("sign_f32", &sign_f32_shader);
}

#[test]
fn strided_copy_shader() {
    validate("copy_strided", COPY_STRIDED_WGSL);
}

#[test]
fn binary_arithmetic() {
    for dtype in [DataType::I32, DataType::F32] {
        for op in ["+", "-", "*", "/"] {
            validate(&format!("{op} {dtype:?}"), &generate_elem_shader(dtype, op));
        }
    }
}

#[test]
fn fused_kernels() {
    let sample = [
        op::word(op::LOAD, 0),
        op::word(op::SIN, 0),
        op::word(op::LOAD, 1),
        op::word(op::ADD, 0),
        op::word(op::LOAD, 2),
        op::word(op::MUL, 0),
        op::word(op::CONST, 0),
        2.0f32.to_bits(),
        op::word(op::ADD, 0),
    ];
    validate("fused sample", &fusion::compile(&sample, 3).unwrap().wgsl);

    let unary = [
        op::NEG, op::ABS, op::SIN, op::COS, op::TAN, op::ASIN, op::ACOS, op::ATAN, op::SINH, op::COSH, op::TANH,
        op::ASINH, op::ACOSH, op::ATANH, op::EXP, op::LOG, op::SQRT,
        // Activations: not built-ins, so each one also has to bring its
        // helper definition into the generated shader.
        op::RELU, op::SIGMOID, op::GELU, op::SILU, op::SOFTPLUS,
    ];
    let binary = [op::ADD, op::SUB, op::MUL, op::DIV, op::MAX, op::MIN, op::POW];
    let mut program = vec![op::word(op::LOAD, 0)];
    program.extend(unary.iter().map(|&u| op::word(u, 0)));
    for b in binary {
        program.push(op::word(op::LOAD, 1));
        program.push(op::word(b, 0));
    }
    validate("fused all opcodes", &fusion::compile(&program, 2).unwrap().wgsl);
}

#[test]
fn register_tiled_gemm_variants() {
    for cfg in [TILE_64, TILE_128] {
        for vec4 in [true, false] {
            validate(&format!("gemm {cfg:?} vec4={vec4}"), &register_kernel_wgsl(cfg, vec4));
        }
    }
}

#[test]
fn small_gemm_gemv_and_transpose() {
    validate("tiled16", TILED16_WGSL);
    validate("transpose", TRANSPOSE_WGSL);
    for lanes in [32, 256] {
        for vec4 in [true, false] {
            validate(&format!("gemv rows {lanes} vec4={vec4}"), &gemv_rows_wgsl(lanes, vec4, false));
        }
    }
    for cols in [4, 16, 64] {
        validate(&format!("gemv cols {cols}"), &gemv_cols_wgsl(cols));
    }
}

#[test]
fn subgroup_gemv_needs_and_passes_with_the_subgroup_capability() {
    for vec4 in [true, false] {
        let wgsl = gemv_rows_wgsl(256, vec4, true);
        validate_with("gemv rows subgroup", &wgsl, Capabilities::SUBGROUP);
        let module = naga::front::wgsl::parse_str(&wgsl).unwrap();
        assert!(
            Validator::new(ValidationFlags::all(), Capabilities::empty()).validate(&module).is_err(),
            "subgroup kernel must not validate without the capability"
        );
    }
}

#[test]
fn activation_suite() {
    for act in [
        Activation::Relu,
        Activation::LeakyRelu,
        Activation::Elu,
        Activation::Gelu,
        Activation::Silu,
        Activation::Sigmoid,
        Activation::Softplus,
    ] {
        let prelude = act.prelude();
        let wgsl = generate_unary_shader_with(&prelude, "hc4j_act4", "hc4j_act1");
        validate(act.name(), &wgsl);
    }
}

#[test]
fn reduction_kernels() {
    for op in [ReduceOp::Sum, ReduceOp::Mean, ReduceOp::Max, ReduceOp::Min] {
        for load in [Load::Value, Load::Square, Load::Diff2] {
            for finalize in [false, true] {
                validate(&format!("flat {} {:?} fin={finalize}", op.name(), load), &flat_kernel_wgsl(op, load, finalize));
            }
            validate(&format!("rows {} {:?}", op.name(), load), &row_kernel_wgsl(op, load));
        }
    }
    validate("argmax rows", &row_argmax_wgsl(true));
    validate("argmin rows", &row_argmax_wgsl(false));
}

#[test]
fn nn_row_kernels() {
    for op in [
        RowOp::Softmax,
        RowOp::LogSoftmax,
        RowOp::LayerNorm { affine: true },
        RowOp::LayerNorm { affine: false },
        RowOp::RmsNorm { affine: true },
        RowOp::RmsNorm { affine: false },
        RowOp::CrossEntropy,
    ] {
        validate(&op.name(), &op.wgsl());
    }
    validate("row bias", &row_bias_wgsl());
    validate("residual_rms_norm_affine", &residual_rms_norm_wgsl(true));
    validate("residual_rms_norm_plain", &residual_rms_norm_wgsl(false));
    validate("gated_act_mul_swiglu", &gated_act_mul_wgsl(false));
    validate("gated_act_mul_geglu", &gated_act_mul_wgsl(true));
    validate("gated_act_mul_split_swiglu", &gated_act_mul_split_wgsl(false));
    validate("gated_act_mul_split_geglu", &gated_act_mul_split_wgsl(true));
    validate("split_qkv", &split_qkv_wgsl());
}

#[test]
fn fused_activations_define_only_the_helpers_they_use() {
    // A fused relu must declare hc4j_relu and nothing else: an unused
    // function still costs shader-compile time under D3D12.
    let program = [op::word(op::LOAD, 0), op::word(op::RELU, 0)];
    let wgsl = fusion::compile(&program, 1).unwrap().wgsl;
    assert!(wgsl.contains("fn hc4j_relu(x: vec4<f32>)"));
    assert!(!wgsl.contains("hc4j_gelu"));
    validate("fused relu", &wgsl);

    // A constant whose raw bits look like an opcode must not pull in a
    // helper: payload words are data, not instructions.
    let payload = f32::from_bits(0x2300_0000).to_bits();
    let tricky = [op::word(op::LOAD, 0), op::word(op::CONST, 0), payload, op::word(op::MUL, 0)];
    let wgsl = fusion::compile(&tricky, 1).unwrap().wgsl;
    assert!(!wgsl.contains("hc4j_"), "a CONST payload must not define a helper");
    validate("fused const payload", &wgsl);
}

#[test]
fn batched_gemm_shader() {
    validate("batched_tiled16", BATCHED_TILED16_WGSL);
}

#[test]
fn unary_i32_suite() {
    for op in 0..4 {
        validate(&format!("unary_i32_{op}"), &generate_unary_i32_shader(op));
    }
}

#[test]
fn functional_binary_suite() {
    validate("pow_f32", &generate_functional_binary_shader(DataType::F32, "pow"));
    for dt in [DataType::F32, DataType::I32] {
        validate(&format!("max_{dt:?}"), &generate_functional_binary_shader(dt, "max"));
        validate(&format!("min_{dt:?}"), &generate_functional_binary_shader(dt, "min"));
    }
}

#[test]
fn compare_suite() {
    for dt in [DataType::F32, DataType::I32] {
        for cmp_op in 0..6 {
            validate(&format!("compare_{dt:?}_{cmp_op}"), &generate_compare_shader(dt, cmp_op).unwrap());
        }
    }
}

#[test]
fn where_suite() {
    for cond_dt in [DataType::F32, DataType::I32] {
        for val_dt in [DataType::F32, DataType::I32] {
            validate(&format!("where_{cond_dt:?}_{val_dt:?}"), &generate_where_shader(cond_dt, val_dt));
        }
    }
}

#[test]
fn cast_suite() {
    validate("cast_f32_to_i32", CAST_F32_TO_I32_WGSL);
    validate("cast_i32_to_f32", CAST_I32_TO_F32_WGSL);
    validate("cast_f32_to_f32", &generate_same_dtype_copy_wgsl(DataType::F32));
    validate("cast_i32_to_i32", &generate_same_dtype_copy_wgsl(DataType::I32));
}

#[test]
fn axis_reductions_suite() {
    for op in [ReduceOp::Sum, ReduceOp::Mean, ReduceOp::Max, ReduceOp::Min, ReduceOp::Prod] {
        validate(&format!("axis_reduce_{}", op.name()), &axis_kernel_wgsl(op));
    }
    validate("axis_argmax", &axis_argmax_wgsl(true));
    validate("axis_argmin", &axis_argmax_wgsl(false));
}

#[test]
fn collective_gemm_bias_act_shader() {
    validate("collective_gemm_bias_act", include_str!("../../collective/vulkan/gemm_bias_act.wgsl"));
}

#[test]
fn collective_split_kv_attn_shader() {
    validate("collective_split_kv_attn", include_str!("../../collective/vulkan/split_kv_attn.wgsl"));
    validate("collective_kv_append", include_str!("../../collective/vulkan/kv_append.wgsl"));
    validate("collective_gated_act_mul", include_str!("../../collective/vulkan/gated_act_mul.wgsl"));
    validate("collective_linear_trans_b", include_str!("../../collective/vulkan/linear_trans_b.wgsl"));
}

#[test]
fn collective_reduce_shader() {
    validate("collective_reduce", include_str!("../../collective/vulkan/reduce.wgsl"));
}

#[test]
fn collective_vram_bw_and_elem_mul_shaders() {
    validate("collective_bench_vram_bw", include_str!("../../collective/vulkan/bench_vram_bw.wgsl"));
    validate("collective_elem_mul", include_str!("../../collective/vulkan/elem_mul.wgsl"));
}

#[test]
fn f16_and_transformer_shaders() {
    // Pure f32 / bitwise f16-pair transformer primitives validate with zero capabilities:
    validate("embedding_f32", crate::kernels::nn::embedding::EMBEDDING_F32_WGSL);
    validate("rope_f32", crate::kernels::nn::rope::ROPE_F32_WGSL);
    validate("kv_cache_append_f32", crate::kernels::nn::kv_cache::KV_CACHE_APPEND_F32_WGSL);
    validate("kv_cache_append_f16", crate::kernels::nn::kv_cache::KV_CACHE_APPEND_F16_WGSL);
    validate("kv_cache_unpack_f16", crate::kernels::nn::kv_cache::KV_CACHE_UNPACK_F16_WGSL);
    validate("gqa_decode_attn_f32", crate::kernels::nn::gqa_decode_attn::GQA_DECODE_ATTN_F32_WGSL);
    validate(
        "gqa_decode_attn_f16_kv",
        crate::kernels::nn::gqa_decode_attn::GQA_DECODE_ATTN_F16_KV_WGSL,
    );
    validate(
        "flash_prefill_attn_f32",
        crate::kernels::nn::flash_prefill_attn::FLASH_PREFILL_ATTN_F32_WGSL,
    );
    validate(
        "flash_prefill_attn_f16_kv",
        crate::kernels::nn::flash_prefill_attn::FLASH_PREFILL_ATTN_F16_KV_WGSL,
    );

    // Portable f16 shaders use standard WGSL 1.0 pack2x16float/unpack2x16float (no `enable f16;`):
    let f16_in_f32 = Capabilities::SHADER_FLOAT16_IN_FLOAT32;
    validate_with("cast_f32_to_f16", CAST_F32_TO_F16_WGSL, f16_in_f32);
    validate_with("cast_f16_to_f32", CAST_F16_TO_F32_WGSL, f16_in_f32);
    validate_with("matmul_f32_f16_gemv_trans_b", MATMUL_F32_F16_GEMV_TRANS_B_WGSL, f16_in_f32);
    validate_with("matmul_f32_f16_gemv_trans_b_vec4", MATMUL_F32_F16_GEMV_TRANS_B_VEC4_WGSL, f16_in_f32);
    validate_with(
        "matmul_f32_f16_gemv_trans_b_vec4_sg",
        MATMUL_F32_F16_GEMV_TRANS_B_VEC4_SG_WGSL,
        f16_in_f32 | Capabilities::SUBGROUP,
    );
    for variant in [
        SubgroupVariant::FixedWave(32),
        SubgroupVariant::FixedWave(64),
        SubgroupVariant::HybridWave(32),
        SubgroupVariant::HybridWave(64),
    ] {
        let src = f16_gemv_vec4_sg_wgsl(variant);
        validate_with(
            &format!("f16_gemv_{variant:?}"),
            &src,
            f16_in_f32 | Capabilities::SUBGROUP,
        );
    }
    let sg_mod = naga::front::wgsl::parse_str(MATMUL_F32_F16_GEMV_TRANS_B_VEC4_SG_WGSL).unwrap();
    assert!(
        Validator::new(ValidationFlags::all(), f16_in_f32).validate(&sg_mod).is_err(),
        "subgroup f16 vec4 gemv must require Capabilities::SUBGROUP"
    );
    validate_with("matmul_f32_f16_tiled16", MATMUL_F32_F16_TILED16_WGSL, f16_in_f32);
    validate_with(
        "matmul_f32_f16_reg64_trans_b",
        &matmul_f32_f16_reg_trans_b_wgsl(TILE_64),
        f16_in_f32,
    );
    validate_with(
        "matmul_f32_f16_reg128_trans_b",
        &matmul_f32_f16_reg_trans_b_wgsl(TILE_128),
        f16_in_f32,
    );
    for (label, cfg) in [("native64", TILE_64), ("native128", TILE_128)] {
        let src = matmul_f32_f16_reg_trans_b_native_f16_wgsl(cfg);
        validate_with(&format!("matmul_f32_f16_{label}_trans_b"), &src, Capabilities::SHADER_FLOAT16);
        let parsed = naga::front::wgsl::parse_str(&src).unwrap();
        assert!(
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&parsed)
                .is_err(),
            "{label} enable f16 shader must require Capabilities::SHADER_FLOAT16"
        );
    }
    validate_with("embedding_f16", crate::kernels::nn::embedding::EMBEDDING_F16_WGSL, f16_in_f32);
}

#[test]
fn quantized_kernels_portable_and_subgroup_validation() {
    for qtype in [QuantType::Q4_0, QuantType::Q8_0, QuantType::Q4_K, QuantType::Q6_K] {
        // Every portable shader MUST validate with Capabilities::empty() (zero f16 / subgroup requirement).
        validate(&format!("dequantize_f32_{qtype:?}"), &dequantize_f32_wgsl(qtype));
        validate(&format!("dequantize_f16_portable_{qtype:?}"), &dequantize_f16_wgsl(qtype, false));
        validate_with(
            &format!("dequantize_f16_fast_{qtype:?}"),
            &dequantize_f16_wgsl(qtype, true),
            Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        );
        validate(&format!("gemv_portable_{qtype:?}"), &gemv_quant_wgsl(qtype, false));
        validate(&format!("gemm_tiled16_{qtype:?}"), &gemm_tiled16_quant_wgsl(qtype));
        validate(&format!("gemm_tiled64_{qtype:?}"), &gemm_tiled64_quant_wgsl(qtype));
        validate(&format!("embedding_quant_{qtype:?}"), &embedding_quant_wgsl(qtype));

        for n_rows in [1u32, 2, 4] {
            validate(
                &format!("gemv_portable_{qtype:?}_r{n_rows}"),
                &gemv_quant_multirow_wgsl(qtype, None, n_rows),
            );
            // Optional subgroup Decode GEMV MUST validate across Fixed32, Fixed64, and Hybrid 32/64
            // with Capabilities::SUBGROUP and MUST NOT validate with Capabilities::empty().
            for variant in [
                SubgroupVariant::FixedWave(32),
                SubgroupVariant::FixedWave(64),
                SubgroupVariant::HybridWave(32),
                SubgroupVariant::HybridWave(64),
            ] {
                let sg_src = gemv_quant_multirow_wgsl(qtype, Some(variant), n_rows);
                validate_with(
                    &format!("gemv_{variant:?}_{qtype:?}_r{n_rows}"),
                    &sg_src,
                    Capabilities::SUBGROUP,
                );
                let sg_mod = naga::front::wgsl::parse_str(&sg_src).unwrap();
                assert!(
                    Validator::new(ValidationFlags::all(), Capabilities::empty())
                        .validate(&sg_mod)
                        .is_err(),
                    "subgroup {qtype:?} ({variant:?} r{n_rows}) gemv must require Capabilities::SUBGROUP"
                );
            }
        }
        assert!(!gemv_quant_variant_wgsl(qtype, Some(SubgroupVariant::FixedWave(32))).is_empty());
        assert!(!gemv_quant_wgsl(qtype, true).is_empty());
    }
}

