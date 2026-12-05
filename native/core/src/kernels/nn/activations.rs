//! Elementwise neural network activations.

use crate::engine::ErrorTrap;
use crate::engine::error::{Hc4jError, Hc4jResult};
use crate::kernels::elementwise::{WORKGROUP_SIZE, UnaryKernel, grid_for_threads};
use crate::kernels::linalg::matmul::dispatch::bind_group;
use crate::kernels::reduce::uniform_bytes;
use crate::memory::{TensorId, manager};

/// Elementwise activations. `alpha` is only read by the parameterised ones.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Activation {
    Relu,
    LeakyRelu,
    Elu,
    /// The tanh approximation, as used by GPT-2/BERT — not the erf form,
    /// which WGSL has no built-in for.
    Gelu,
    Silu,
    Sigmoid,
    Softplus,
}

impl Activation {
    pub fn name(self) -> &'static str {
        match self {
            Activation::Relu => "relu",
            Activation::LeakyRelu => "leaky_relu",
            Activation::Elu => "elu",
            Activation::Gelu => "gelu",
            Activation::Silu => "silu",
            Activation::Sigmoid => "sigmoid",
            Activation::Softplus => "softplus",
        }
    }

    /// Codes mirrored by `hc4j.ops.NnOps.Activation`.
    pub fn from_code(code: u32) -> Hc4jResult<Self> {
        match code {
            0 => Ok(Activation::Relu),
            1 => Ok(Activation::LeakyRelu),
            2 => Ok(Activation::Elu),
            3 => Ok(Activation::Gelu),
            4 => Ok(Activation::Silu),
            5 => Ok(Activation::Sigmoid),
            6 => Ok(Activation::Softplus),
            _ => Err(Hc4jError::InvalidParam("unknown activation")),
        }
    }

    /// Whether the op reads `dims.params.z` as an f32 parameter.
    pub fn takes_alpha(self) -> bool {
        matches!(self, Activation::LeakyRelu | Activation::Elu)
    }

    /// The function body, with `__T__` for the operand type. `__T__(c)` is a
    /// splat for the vec4 width and a no-op conversion for the scalar one, so
    /// one body serves both.
    fn body(self) -> &'static str {
        match self {
            Activation::Relu => "return max(x, __T__(0.0));",
            // select, not max: a slope above 1 would make max() wrong.
            Activation::LeakyRelu => {
                "let a = bitcast<f32>(dims.params.z);\n    \
                 return select(__T__(a) * x, x, x > __T__(0.0));"
            }
            // min(x, 0) keeps the unselected arm from overflowing to inf.
            Activation::Elu => {
                "let a = bitcast<f32>(dims.params.z);\n    \
                 let neg = __T__(a) * (exp(min(x, __T__(0.0))) - __T__(1.0));\n    \
                 return select(neg, x, x > __T__(0.0));"
            }
            // tanh saturates by |a| = 10 (within 1 ulp of f32 1.0), and the
            // cubic reaches a ~= 24000 at x = 88. Unclamped, a driver that
            // evaluates tanh as (e^2a - 1)/(e^2a + 1) returns inf/inf = NaN,
            // so gelu(88) came out NaN instead of 88.
            Activation::Gelu => {
                "let cubic = __T__(0.7978845608028654) * (x + __T__(0.044715) * x * x * x);\n    \
                 let inner = clamp(cubic, __T__(-10.0), __T__(10.0));\n    \
                 return __T__(0.5) * x * (__T__(1.0) + tanh(inner));"
            }
            // e = exp(-|x|) is in (0, 1], so neither arm can overflow.
            Activation::Silu => {
                "let e = exp(-abs(x));\n    \
                 let num = select(e, __T__(1.0), x >= __T__(0.0));\n    \
                 return x * num / (__T__(1.0) + e);"
            }
            Activation::Sigmoid => {
                "let e = exp(-abs(x));\n    \
                 let num = select(e, __T__(1.0), x >= __T__(0.0));\n    \
                 return num / (__T__(1.0) + e);"
            }
            Activation::Softplus => {
                "return max(x, __T__(0.0)) + log(__T__(1.0) + exp(-abs(x)));"
            }
        }
    }

    /// WGSL prelude: the same body at both widths.
    pub fn prelude(self) -> String {
        format!("{}\n{}", self.vec4_fn("hc4j_act4"), self.scalar_fn("hc4j_act1"))
    }

    /// The vec4 form under a chosen name, for shaders that need several
    /// activations at once — the fused kernels work only in `vec4<f32>`.
    pub fn vec4_fn(self, name: &str) -> String {
        format!(
            "fn {name}(x: vec4<f32>) -> vec4<f32> {{\n    {}\n}}\n",
            self.body().replace("__T__", "vec4<f32>")
        )
    }

    fn scalar_fn(self, name: &str) -> String {
        format!(
            "fn {name}(x: f32) -> f32 {{\n    {}\n}}\n",
            self.body().replace("__T__", "f32")
        )
    }

    pub fn kernel(self, prelude: &str, alpha: f32) -> UnaryKernel<'_> {
        UnaryKernel {
            family: "nn",
            op_name: self.name(),
            prelude,
            op4: "hc4j_act4",
            op1: "hc4j_act1",
            alpha_bits: if self.takes_alpha() { alpha.to_bits() } else { 0 },
            param_w_bits: 0,
        }
    }
}

fn gated_act_helper_wgsl(use_geglu: bool) -> &'static str {
    if use_geglu {
        r#"fn gated_act(x: f32) -> f32 {
    let cubic = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    let inner = clamp(cubic, -10.0, 10.0);
    return 0.5 * x * (1.0 + tanh(inner));
}"#
    } else {
        r#"fn gated_act(x: f32) -> f32 {
    let e = exp(-abs(x));
    let num = select(e, 1.0, x >= 0.0);
    return x * num / (1.0 + e);
}"#
    }
}

/// Generates the portable (`Capabilities::empty()`) fused SwiGLU/GeGLU WGSL shader:
/// `OUT[i] = act(GATE[i]) * UP[i]`.
pub fn gated_act_mul_wgsl(use_geglu: bool) -> String {
    let wg = WORKGROUP_SIZE;
    let helper = gated_act_helper_wgsl(use_geglu);
    format!(
        r#"struct Params {{
    params: vec4<u32>,
}}

@group(0) @binding(0) var<storage, read_write> GATE: array<f32>;
@group(0) @binding(1) var<storage, read_write> UP: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

{helper}

@compute @workgroup_size({wg})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * (nwg.x * {wg}u);
    if (i >= p.params.x) {{ return; }}
    OUT[i] = gated_act(GATE[i]) * UP[i];
}}
"#
    )
}

/// Generates the split-input fused SwiGLU/GeGLU WGSL shader operating directly on
/// concatenated `[rows, 2 * inter_dim]` output from a merged `[W_gate; W_up]` linear projection.
pub fn gated_act_mul_split_wgsl(use_geglu: bool) -> String {
    let wg = WORKGROUP_SIZE;
    let helper = gated_act_helper_wgsl(use_geglu);
    format!(
        r#"struct Params {{
    params: vec4<u32>,
}}

@group(0) @binding(0) var<storage, read_write> GATE_UP: array<f32>;
@group(0) @binding(1) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

{helper}

@compute @workgroup_size({wg})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * (nwg.x * {wg}u);
    let total = p.params.x;
    if (i >= total) {{ return; }}
    let inter = p.params.y;
    let r = i / inter;
    let c = i % inter;
    let row_base = r * (inter * 2u);
    OUT[i] = gated_act(GATE_UP[row_base + c]) * GATE_UP[row_base + inter + c];
}}
"#
    )
}

/// Generates the portable (`Capabilities::empty()`) QKV split WGSL shader:
/// splits `QKV: [rows, q_dim + 2 * kv_dim]` into contiguous `Q`, `K`, `V`.
pub fn split_qkv_wgsl() -> String {
    let wg = WORKGROUP_SIZE;
    format!(
        r#"struct Params {{
    params: vec4<u32>,
}}

@group(0) @binding(0) var<storage, read_write> QKV: array<f32>;
@group(0) @binding(1) var<storage, read_write> Q: array<f32>;
@group(0) @binding(2) var<storage, read_write> K: array<f32>;
@group(0) @binding(3) var<storage, read_write> V: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size({wg})
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let i = gid.x + gid.y * (nwg.x * {wg}u);
    let total = p.params.x;
    if (i >= total) {{ return; }}
    let q_dim = p.params.y;
    let kv_dim = p.params.z;
    let row_stride = q_dim + 2u * kv_dim;
    let r = i / row_stride;
    let c = i % row_stride;
    let val = QKV[i];
    if (c < q_dim) {{
        Q[r * q_dim + c] = val;
    }} else if (c < q_dim + kv_dim) {{
        K[r * kv_dim + (c - q_dim)] = val;
    }} else {{
        V[r * kv_dim + (c - q_dim - kv_dim)] = val;
    }}
}}
"#
    )
}

/// Fused elementwise gated activation multiply: `OUT[i] = silu_or_gelu(GATE[i]) * UP[i]`.
/// In-place safe (`id_out == id_gate` or `id_out == id_up`).
pub fn run_gated_act_mul_f32(
    id_gate: TensorId,
    id_up: TensorId,
    id_out: TensorId,
    len: usize,
    use_geglu: bool,
) -> Hc4jResult<()> {
    if len == 0 {
        return Err(Hc4jError::InvalidParam("gated_act_mul length must be positive"));
    }
    let req_bytes = (len as u64)
        .checked_mul(4)
        .ok_or(Hc4jError::InvalidParam("gated_act_mul byte size overflows"))?;
    let len_u32 = u32::try_from(len).map_err(|_| Hc4jError::Unsupported("gated_act_mul len exceeds u32"))?;

    let mgr = manager()?;
    let engine = mgr.engine();
    if req_bytes > engine.limits.max_storage_buffer_binding_size {
        return Err(Hc4jError::Unsupported("gated_act_mul exceeds storage-binding limit"));
    }
    if mgr.size_of(id_gate)? != req_bytes
        || mgr.size_of(id_up)? != req_bytes
        || mgr.size_of(id_out)? != req_bytes
    {
        return Err(Hc4jError::InvalidParam("gated_act_mul tensor size mismatch"));
    }

    let resident = mgr.acquire_resident(&[id_gate, id_up, id_out])?;
    let (name, wgsl) = if use_geglu {
        ("nn_gated_act_mul_geglu", gated_act_mul_wgsl(true))
    } else {
        ("nn_gated_act_mul_swiglu", gated_act_mul_wgsl(false))
    };
    let pipeline = engine.get_or_compile(name, "main", &wgsl)?;
    let grid = grid_for_threads(engine, len as u64)?;

    let trap = ErrorTrap::push(&engine.device);
    let recorded = engine.stream.record(1, "nn (gated_act_mul)", |rec| {
        let uniform = rec.uniform(&uniform_bytes([len_u32, 0, 0, 0]))?;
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
        rec.dispatch(&pipeline, &bg, grid, req_bytes * 3);
        Ok(())
    });
    let trapped = trap.finish();
    recorded.and(trapped)
}

/// Fused split-input gated activation multiply over concatenated `[rows, 2 * inter_dim]`:
/// `OUT[r, c] = act(GATE_UP[r, c]) * GATE_UP[r, inter_dim + c]`.
pub fn run_gated_act_mul_split_f32(
    id_gate_up: TensorId,
    id_out: TensorId,
    rows: u32,
    inter_dim: u32,
    use_geglu: bool,
) -> Hc4jResult<()> {
    if rows == 0 || inter_dim == 0 {
        return Err(Hc4jError::InvalidParam("rows and inter_dim must be positive"));
    }
    if id_gate_up == id_out {
        return Err(Hc4jError::InvalidParam("gated_act_mul_split output must not alias input"));
    }
    let out_elems = u64::from(rows)
        .checked_mul(u64::from(inter_dim))
        .ok_or(Hc4jError::InvalidParam("gated_act_mul_split elements overflow"))?;
    let in_elems = out_elems
        .checked_mul(2)
        .ok_or(Hc4jError::InvalidParam("gated_act_mul_split input elements overflow"))?;
    let total_u32 =
        u32::try_from(out_elems).map_err(|_| Hc4jError::Unsupported("gated_act_mul_split exceeds u32"))?;

    let mgr = manager()?;
    let engine = mgr.engine();
    if in_elems * 4 > engine.limits.max_storage_buffer_binding_size {
        return Err(Hc4jError::Unsupported("gated_act_mul_split exceeds storage-binding limit"));
    }
    if mgr.size_of(id_gate_up)? != in_elems * 4 || mgr.size_of(id_out)? != out_elems * 4 {
        return Err(Hc4jError::InvalidParam("gated_act_mul_split tensor size mismatch"));
    }

    let resident = mgr.acquire_resident(&[id_gate_up, id_out])?;
    let (name, wgsl) = if use_geglu {
        ("nn_gated_act_mul_split_geglu", gated_act_mul_split_wgsl(true))
    } else {
        ("nn_gated_act_mul_split_swiglu", gated_act_mul_split_wgsl(false))
    };
    let pipeline = engine.get_or_compile(name, "main", &wgsl)?;
    let grid = grid_for_threads(engine, out_elems)?;

    let trap = ErrorTrap::push(&engine.device);
    let recorded = engine.stream.record(1, "nn (gated_act_mul_split)", |rec| {
        let uniform = rec.uniform(&uniform_bytes([total_u32, inter_dim, 0, 0]))?;
        let bg = bind_group(
            engine,
            &pipeline,
            vec![resident.spans[0].binding(), resident.spans[1].binding(), uniform],
        );
        rec.dispatch(&pipeline, &bg, grid, (in_elems + out_elems) * 4);
        Ok(())
    });
    let trapped = trap.finish();
    recorded.and(trapped)
}

/// Splits concatenated `QKV: [rows, q_dim + 2 * kv_dim]` into contiguous `Q`, `K`, and `V`.
pub fn run_split_qkv_f32(
    id_qkv: TensorId,
    id_q: TensorId,
    id_k: TensorId,
    id_v: TensorId,
    rows: u32,
    q_dim: u32,
    kv_dim: u32,
) -> Hc4jResult<()> {
    if rows == 0 || q_dim == 0 || kv_dim == 0 {
        return Err(Hc4jError::InvalidParam("split_qkv dimensions must be positive"));
    }
    let row_stride = u64::from(q_dim) + 2 * u64::from(kv_dim);
    let total_elems = u64::from(rows)
        .checked_mul(row_stride)
        .ok_or(Hc4jError::InvalidParam("split_qkv elements overflow"))?;
    let total_u32 = u32::try_from(total_elems).map_err(|_| Hc4jError::Unsupported("split_qkv exceeds u32"))?;
    let q_elems = u64::from(rows) * u64::from(q_dim);
    let kv_elems = u64::from(rows) * u64::from(kv_dim);

    let mgr = manager()?;
    let engine = mgr.engine();
    if total_elems * 4 > engine.limits.max_storage_buffer_binding_size {
        return Err(Hc4jError::Unsupported("split_qkv exceeds storage-binding limit"));
    }
    if mgr.size_of(id_qkv)? != total_elems * 4
        || mgr.size_of(id_q)? != q_elems * 4
        || mgr.size_of(id_k)? != kv_elems * 4
        || mgr.size_of(id_v)? != kv_elems * 4
    {
        return Err(Hc4jError::InvalidParam("split_qkv buffer size mismatch"));
    }

    let resident = mgr.acquire_resident(&[id_qkv, id_q, id_k, id_v])?;
    let pipeline = engine.get_or_compile("nn_split_qkv", "main", &split_qkv_wgsl())?;
    let grid = grid_for_threads(engine, total_elems)?;

    let trap = ErrorTrap::push(&engine.device);
    let recorded = engine.stream.record(1, "nn (split_qkv)", |rec| {
        let uniform = rec.uniform(&uniform_bytes([total_u32, q_dim, kv_dim, 0]))?;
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
        rec.dispatch(&pipeline, &bg, grid, total_elems * 8);
        Ok(())
    });
    let trapped = trap.finish();
    recorded.and(trapped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_codes_round_trip() {
        let all = [
            Activation::Relu,
            Activation::LeakyRelu,
            Activation::Elu,
            Activation::Gelu,
            Activation::Silu,
            Activation::Sigmoid,
            Activation::Softplus,
        ];
        for (code, expected) in all.iter().enumerate() {
            assert_eq!(Activation::from_code(code as u32).expect("valid code"), *expected);
        }
        assert!(Activation::from_code(all.len() as u32).is_err());
    }

    #[test]
    fn both_widths_are_generated_from_one_body() {
        // The vec4 and scalar paths of the unary template must not drift, so
        // they come from the same body with __T__ substituted.
        for act in [Activation::Relu, Activation::Gelu, Activation::Silu] {
            let prelude = act.prelude();
            assert!(prelude.contains("fn hc4j_act4(x: vec4<f32>) -> vec4<f32>"));
            assert!(prelude.contains("fn hc4j_act1(x: f32) -> f32"));
            assert!(!prelude.contains("__T__"), "{}: unsubstituted type", act.name());
        }
    }

    #[test]
    fn only_parameterised_activations_read_alpha() {
        let prelude = Activation::LeakyRelu.prelude();
        assert!(prelude.contains("dims.params.z"));
        assert!(!Activation::Relu.prelude().contains("dims.params.z"));
        // An alpha passed to an op that ignores it must not reach the uniform,
        // where it would look like a parameter to a cached pipeline.
        assert_eq!(Activation::Relu.kernel("", 0.1).alpha_bits, 0);
        assert_eq!(Activation::LeakyRelu.kernel("", 0.1).alpha_bits, 0.1f32.to_bits());
    }

    #[test]
    fn every_exp_argument_is_non_positive() {
        // What keeps sigmoid, SiLU and softplus finite for large |x|.
        for act in [Activation::Sigmoid, Activation::Silu, Activation::Softplus] {
            let body = act.body();
            assert!(body.contains("exp(-abs(x))"), "{} must clamp its exp", act.name());
            assert!(!body.contains("exp(x)"), "{} has an unclamped exp", act.name());
        }
    }
}
