//! GPU integration tests exercising pure-Rust `hc4rs` engine, memory, and
//! kernel dispatchers (with C-style status shims mirroring the ABI tests).

use std::sync::{Mutex, MutexGuard};

use crate::engine::get_engine;
use crate::kernels::fusion::op;
use crate::kernels::linalg::FLAG_TRANS_A;
#[allow(unused_imports)]
use crate::kernels::linalg::FLAG_TRANS_B;
use crate::kernels::nn::Activation;
use crate::memory::manager;

#[allow(clippy::too_many_arguments, dead_code)]
mod shim {
    use crate::engine;
    use crate::engine::error::{HC4J_SUCCESS, Hc4jError, Hc4jResult, ffi_guard};
    use crate::kernels::elementwise::{BinaryStrided, UnaryStrided, run_copy_strided, run_unary_kernel, shaders::UnaryKernel};
    use crate::kernels::fusion::run_fused_dispatch;
    use crate::kernels::linalg::{run_batched_matmul, run_matmul, run_matmul_f32_f16};
    use crate::kernels::math::{
        BinaryOp, ExpOp, SIGN_F32_PRELUDE, TrigOp, run_abs_f32, run_binary, run_cast, run_cast_f16_to_f32,
        run_cast_f32_to_f16, run_ceil_f32, run_clamp_f32, run_compare, run_exp_op, run_floor_f32, run_i32_unary,
        run_maximum, run_minimum, run_neg_f32, run_pow_f32, run_round_f32, run_rsqrt_f32, run_trig_op, run_where,
    };
    use crate::kernels::nn::{
        run_activation_f32, run_cross_entropy_rows, run_embedding, run_gqa_decode_attn_f32,
        run_kv_cache_append_f32, run_layernorm_rows_f32, run_rmsnorm_rows_f32, run_rope_f32,
        run_row_bias, run_softmax_rows_f32,
    };
    use crate::kernels::reduce::{
        Load, ReduceOp, run_axis_argmax, run_axis_reduce_f32, run_full, run_row_argmax, run_rows,
    };
    use crate::memory;

    unsafe fn slice_from_raw<'a>(ptr: *const u32, len: usize) -> Hc4jResult<&'a [u32]> {
        if len == 0 {
            return Ok(&[]);
        }
        if ptr.is_null() {
            return Err(Hc4jError::InvalidParam("null pointer"));
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
    }

    unsafe fn strided2<'a>(
        rank: u32,
        shape: *const u32,
        sa: *const u32,
        sc: *const u32,
        is_contig: u32,
    ) -> Hc4jResult<Option<UnaryStrided<'a>>> {
        if is_contig != 0 {
            return Ok(None);
        }
        let r = rank as usize;
        Ok(Some((
            unsafe { slice_from_raw(shape, r)? },
            unsafe { slice_from_raw(sa, r)? },
            unsafe { slice_from_raw(sc, r)? },
        )))
    }

    unsafe fn strided3<'a>(
        rank: u32,
        shape: *const u32,
        sa: *const u32,
        sb: *const u32,
        sc: *const u32,
        is_contig: u32,
    ) -> Hc4jResult<Option<BinaryStrided<'a>>> {
        if is_contig != 0 {
            return Ok(None);
        }
        let r = rank as usize;
        Ok(Some((
            unsafe { slice_from_raw(shape, r)? },
            unsafe { slice_from_raw(sa, r)? },
            unsafe { slice_from_raw(sb, r)? },
            unsafe { slice_from_raw(sc, r)? },
        )))
    }

    pub fn hc4j_gpu_alloc(length: usize) -> u64 {
        memory::alloc(length).unwrap_or(0)
    }
    pub fn hc4j_gpu_alloc_uninit(length: usize) -> u64 {
        memory::alloc_uninit(length).unwrap_or(0)
    }
    pub fn hc4j_gpu_alloc_bytes(bytes: u64, zeroed: u32) -> u64 {
        memory::alloc_bytes(bytes, zeroed != 0).unwrap_or(0)
    }
    pub unsafe fn hc4j_gpu_write(id: u64, ptr: *const f32, len: usize) -> i32 {
        ffi_guard("write", || {
            if ptr.is_null() || len == 0 {
                return Err(Hc4jError::InvalidParam("null or empty"));
            }
            let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len * 4) };
            memory::write_bytes(id, bytes)
        })
    }
    pub unsafe fn hc4j_gpu_download(id: u64, ptr: *mut f32, len: usize) -> i32 {
        ffi_guard("download", || {
            if ptr.is_null() || len == 0 {
                return Err(Hc4jError::InvalidParam("null or empty"));
            }
            let bytes = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u8>(), len * 4) };
            memory::download_bytes(id, bytes)
        })
    }
    pub unsafe fn hc4j_gpu_download_bytes(id: u64, ptr: *mut u8, bytes: usize) -> i32 {
        ffi_guard("download_bytes", || {
            if ptr.is_null() || bytes == 0 {
                return Err(Hc4jError::InvalidParam("null or empty"));
            }
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr, bytes) };
            memory::download_bytes(id, slice)
        })
    }
    pub fn hc4j_gpu_free(id: u64) -> i32 {
        ffi_guard("free", || memory::free(id))
    }
    pub fn hc4j_mem_residency(id: u64) -> i32 {
        let mut r = 0;
        let s = ffi_guard("residency", || {
            r = memory::residency(id)?;
            Ok(())
        });
        if s == HC4J_SUCCESS { r } else { s }
    }
    pub fn hc4j_batch_begin() -> i32 {
        ffi_guard("batch_begin", engine::batch_begin)
    }
    pub fn hc4j_batch_end() -> i32 {
        ffi_guard("batch_end", engine::batch_end)
    }

    pub unsafe fn dispatch_add_f32(a: u64, b: u64, out: u64, rank: u32, s: *const u32, sa: *const u32, sb: *const u32, sc: *const u32, len: usize, c: u32) -> i32 {
        ffi_guard("add_f32", || run_binary(BinaryOp::Add, 1, a, b, out, len, unsafe { strided3(rank, s, sa, sb, sc, c)? }))
    }
    pub unsafe fn dispatch_mul(a: u64, b: u64, out: u64, rank: u32, s: *const u32, sa: *const u32, sb: *const u32, sc: *const u32, len: usize, c: u32, dt: u32) -> i32 {
        ffi_guard("mul", || run_binary(BinaryOp::Mul, dt, a, b, out, len, unsafe { strided3(rank, s, sa, sb, sc, c)? }))
    }
    pub unsafe fn dispatch_exp_f32(a: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sc: *const u32, l: usize, c: u32) -> i32 {
        ffi_guard("exp", || run_exp_op(ExpOp::Exp, a, out, l, unsafe { strided2(r, s, sa, sc, c)? }))
    }
    pub unsafe fn dispatch_sin_f32(a: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sc: *const u32, l: usize, c: u32) -> i32 {
        ffi_guard("sin", || run_trig_op(TrigOp::Sin, a, out, l, unsafe { strided2(r, s, sa, sc, c)? }))
    }
    pub unsafe fn dispatch_cos_f32(a: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sc: *const u32, l: usize, c: u32) -> i32 {
        ffi_guard("cos", || run_trig_op(TrigOp::Cos, a, out, l, unsafe { strided2(r, s, sa, sc, c)? }))
    }
    pub unsafe fn dispatch_abs_f32(a: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sc: *const u32, l: usize, c: u32) -> i32 {
        ffi_guard("abs", || run_abs_f32(a, out, l, unsafe { strided2(r, s, sa, sc, c)? }))
    }
    pub unsafe fn dispatch_neg_f32(a: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sc: *const u32, l: usize, c: u32) -> i32 {
        ffi_guard("neg", || run_neg_f32(a, out, l, unsafe { strided2(r, s, sa, sc, c)? }))
    }
    pub unsafe fn dispatch_rsqrt_f32(a: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sc: *const u32, l: usize, c: u32) -> i32 {
        ffi_guard("rsqrt", || run_rsqrt_f32(a, out, l, unsafe { strided2(r, s, sa, sc, c)? }))
    }
    pub unsafe fn dispatch_floor_f32(a: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sc: *const u32, l: usize, c: u32) -> i32 {
        ffi_guard("floor", || run_floor_f32(a, out, l, unsafe { strided2(r, s, sa, sc, c)? }))
    }
    pub unsafe fn dispatch_ceil_f32(a: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sc: *const u32, l: usize, c: u32) -> i32 {
        ffi_guard("ceil", || run_ceil_f32(a, out, l, unsafe { strided2(r, s, sa, sc, c)? }))
    }
    pub unsafe fn dispatch_round_f32(a: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sc: *const u32, l: usize, c: u32) -> i32 {
        ffi_guard("round", || run_round_f32(a, out, l, unsafe { strided2(r, s, sa, sc, c)? }))
    }
    pub unsafe fn dispatch_sign_f32(a: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sc: *const u32, l: usize, c: u32) -> i32 {
        ffi_guard("sign", || {
            let k = UnaryKernel { family: "math", op_name: "sign", prelude: SIGN_F32_PRELUDE, op4: "sign4_f32", op1: "sign1_f32", alpha_bits: 0, param_w_bits: 0 };
            run_unary_kernel(k, a, out, l, unsafe { strided2(r, s, sa, sc, c)? })
        })
    }
    pub unsafe fn dispatch_clamp_f32(a: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sc: *const u32, l: usize, c: u32, lo: f32, hi: f32) -> i32 {
        ffi_guard("clamp", || run_clamp_f32(a, out, l, unsafe { strided2(r, s, sa, sc, c)? }, lo, hi))
    }
    pub unsafe fn dispatch_unary_i32(a: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sc: *const u32, l: usize, c: u32, op_code: u32, pz: u32, pw: u32) -> i32 {
        ffi_guard("unary_i32", || run_i32_unary(op_code, a, out, l, unsafe { strided2(r, s, sa, sc, c)? }, pz, pw))
    }
    pub unsafe fn dispatch_pow_f32(a: u64, b: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sb: *const u32, sc: *const u32, l: usize, c: u32) -> i32 {
        ffi_guard("pow", || run_pow_f32(a, b, out, l, unsafe { strided3(r, s, sa, sb, sc, c)? }))
    }
    pub unsafe fn dispatch_maximum(a: u64, b: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sb: *const u32, sc: *const u32, l: usize, c: u32, dt: u32) -> i32 {
        ffi_guard("maximum", || run_maximum(a, b, out, l, unsafe { strided3(r, s, sa, sb, sc, c)? }, dt))
    }
    pub unsafe fn dispatch_minimum(a: u64, b: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sb: *const u32, sc: *const u32, l: usize, c: u32, dt: u32) -> i32 {
        ffi_guard("minimum", || run_minimum(a, b, out, l, unsafe { strided3(r, s, sa, sb, sc, c)? }, dt))
    }
    pub unsafe fn dispatch_compare(a: u64, b: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sb: *const u32, sc: *const u32, l: usize, c: u32, dt: u32, cmp: u32) -> i32 {
        ffi_guard("compare", || run_compare(a, b, out, l, unsafe { strided3(r, s, sa, sb, sc, c)? }, dt, cmp))
    }
    pub unsafe fn dispatch_where(cond: u64, x: u64, y: u64, out: u64, r: u32, s: *const u32, sc0: *const u32, sx: *const u32, sy: *const u32, so: *const u32, l: usize, c: u32, cdt: u32, vdt: u32) -> i32 {
        ffi_guard("where", || {
            let st = if c != 0 {
                None
            } else {
                let rank = r as usize;
                Some((
                    unsafe { slice_from_raw(s, rank)? },
                    unsafe { slice_from_raw(sc0, rank)? },
                    unsafe { slice_from_raw(sx, rank)? },
                    unsafe { slice_from_raw(sy, rank)? },
                    unsafe { slice_from_raw(so, rank)? },
                ))
            };
            run_where(cond, x, y, out, l, st, cdt, vdt)
        })
    }
    pub unsafe fn dispatch_cast(src: u64, out: u64, len: u64, sdt: u32, ddt: u32) -> i32 {
        ffi_guard("cast", || run_cast(src, out, len, sdt, ddt))
    }
    pub fn dispatch_cast_f32_to_f16(src: u64, out: u64, len: u64) -> i32 {
        ffi_guard("cast_f32_to_f16", || run_cast_f32_to_f16(src, out, len))
    }
    pub fn dispatch_cast_f16_to_f32(src: u64, out: u64, len: u64) -> i32 {
        ffi_guard("cast_f16_to_f32", || run_cast_f16_to_f32(src, out, len))
    }
    pub unsafe fn dispatch_copy_strided(src: u64, out: u64, src_offset: u64, r: u32, s: *const u32, ss: *const u32, len: usize) -> i32 {
        ffi_guard("copy_strided", || {
            let rank = r as usize;
            run_copy_strided(src, out, src_offset, unsafe { slice_from_raw(s, rank)? }, unsafe { slice_from_raw(ss, rank)? }, len)
        })
    }
    pub unsafe fn hc4j_fused_dispatch(program: *const u32, plen: u32, inputs: *const u64, n_in: u32, out: u64) -> i32 {
        ffi_guard("fused", || {
            if program.is_null() || inputs.is_null() || plen == 0 || n_in == 0 {
                return Err(Hc4jError::InvalidParam("null or empty"));
            }
            let p = unsafe { std::slice::from_raw_parts(program, plen as usize) };
            let i = unsafe { std::slice::from_raw_parts(inputs, n_in as usize) };
            run_fused_dispatch(p, i, out)
        })
    }
    pub fn dispatch_matmul_f32_ex(a: u64, b: u64, out: u64, m: u32, n: u32, k: u32, flags: u32) -> i32 {
        ffi_guard("matmul", || run_matmul(a, b, out, m, n, k, flags))
    }
    pub fn dispatch_matmul_f32_f16(a: u64, b_f16: u64, out: u64, m: u32, n: u32, k: u32, flags: u32) -> i32 {
        ffi_guard("matmul_f16", || run_matmul_f32_f16(a, b_f16, out, m, n, k, flags))
    }
    pub unsafe fn dispatch_batched_matmul_f32(a: u64, b: u64, out: u64, m: u32, n: u32, k: u32, br: u32, bs: *const u32, sa: *const u32, sb: *const u32, flags: u32) -> i32 {
        ffi_guard("batched_matmul", || {
            let r = br as usize;
            if bs.is_null() || sa.is_null() || sb.is_null() {
                return Err(Hc4jError::InvalidParam("null pointer"));
            }
            run_batched_matmul(
                a, b, out, m, n, k, br,
                unsafe { std::slice::from_raw_parts(bs, r) },
                unsafe { std::slice::from_raw_parts(sa, r) },
                unsafe { std::slice::from_raw_parts(sb, r) },
                flags,
            )
        })
    }
    pub unsafe fn dispatch_activation_f32(a: u64, out: u64, r: u32, s: *const u32, sa: *const u32, sc: *const u32, l: usize, c: u32, act: u32, alpha: u32) -> i32 {
        ffi_guard("activation", || run_activation_f32(a, out, l, unsafe { strided2(r, s, sa, sc, c)? }, act, alpha))
    }
    pub fn dispatch_softmax_rows_f32(a: u64, out: u64, rows: u32, cols: u32, log: u32) -> i32 {
        ffi_guard("softmax", || run_softmax_rows_f32(a, out, rows, cols, log != 0))
    }
    pub fn dispatch_layernorm_rows_f32(a: u64, g: u64, b: u64, out: u64, rows: u32, cols: u32, eps: u32) -> i32 {
        ffi_guard("layernorm", || run_layernorm_rows_f32(a, g, b, out, rows, cols, eps))
    }
    pub fn dispatch_rmsnorm_rows_f32(a: u64, g: u64, out: u64, rows: u32, cols: u32, eps: u32) -> i32 {
        ffi_guard("rmsnorm", || run_rmsnorm_rows_f32(a, g, out, rows, cols, eps))
    }
    pub fn dispatch_cross_entropy_rows(a: u64, t: u64, out: u64, rows: u32, cols: u32) -> i32 {
        ffi_guard("cross_entropy", || run_cross_entropy_rows(a, t, out, rows, cols))
    }
    pub fn dispatch_add_row_bias_f32(a: u64, b: u64, out: u64, rows: u32, cols: u32) -> i32 {
        ffi_guard("bias", || run_row_bias(a, b, out, rows, cols))
    }
    pub fn dispatch_kv_cache_append_f32(src: u64, cache: u64, h: u32, max_s: u32, d: u32, s: u32, pos: u32) -> i32 {
        ffi_guard("kv_cache", || run_kv_cache_append_f32(src, cache, h, max_s, d, s, pos))
    }
    pub fn dispatch_gqa_decode_attn_f32(
        q: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        num_heads: u32,
        num_kv_heads: u32,
        max_seq_len: u32,
        total_len: u32,
        head_dim: u32,
        scale_bits: u32,
    ) -> i32 {
        ffi_guard("gqa_decode_attn", || {
            run_gqa_decode_attn_f32(
                q,
                k_cache,
                v_cache,
                out,
                num_heads,
                num_kv_heads,
                max_seq_len,
                total_len,
                head_dim,
                scale_bits,
            )
        })
    }
    pub fn dispatch_embedding(t: u64, idx: u64, out: u64, v: u32, h: u32, n: u32, f16: u32) -> i32 {
        ffi_guard("embedding", || run_embedding(t, idx, out, v, h, n, f16 != 0))
    }
    pub fn dispatch_rope_f32(i: u64, o: u64, b: u32, s: u32, h: u32, d: u32, pos: u32, th: u32) -> i32 {
        ffi_guard("rope", || run_rope_f32(i, o, b, s, h, d, pos, th))
    }
    pub fn dispatch_reduce_f32(a: u64, out: u64, len: u64, op: u32) -> i32 {
        ffi_guard("reduce", || run_full(ReduceOp::from_code(op)?, Load::Value, a, 0, out, len))
    }
    pub fn dispatch_reduce_square_f32(a: u64, out: u64, len: u64, op: u32) -> i32 {
        ffi_guard("reduce_sq", || run_full(ReduceOp::from_code(op)?, Load::Square, a, 0, out, len))
    }
    pub fn dispatch_reduce_diff2_f32(a: u64, b: u64, out: u64, len: u64, op: u32) -> i32 {
        ffi_guard("reduce_diff2", || run_full(ReduceOp::from_code(op)?, Load::Diff2, a, b, out, len))
    }
    pub fn dispatch_reduce_rows_f32(a: u64, out: u64, rows: u32, cols: u32, op: u32) -> i32 {
        ffi_guard("reduce_rows", || run_rows(ReduceOp::from_code(op)?, Load::Value, a, 0, out, rows, cols))
    }
    pub fn dispatch_argmax_rows(a: u64, out: u64, rows: u32, cols: u32, largest: u32) -> i32 {
        ffi_guard("argmax_rows", || run_row_argmax(a, out, rows, cols, largest != 0))
    }
    pub unsafe fn dispatch_reduce_axis_f32(a: u64, out: u64, outer: u32, axis: u32, inner: u32, op: u32) -> i32 {
        ffi_guard("reduce_axis", || run_axis_reduce_f32(ReduceOp::from_code(op)?, a, out, outer, axis, inner))
    }
    pub unsafe fn dispatch_argmax_axis(a: u64, out: u64, outer: u32, axis: u32, inner: u32, largest: u32) -> i32 {
        ffi_guard("argmax_axis", || run_axis_argmax(a, out, outer, axis, inner, largest != 0))
    }
}

use shim::*;

static GPU: Mutex<()> = Mutex::new(());

/// WGSL guarantees sin/cos only to 2^-11 absolute error on [-pi, pi]; Intel
/// hardware measures ~2e-5. Tighter tolerances would test the driver.
const TRIG_TOL: f32 = 1.0 / 2048.0;

fn gpu() -> Option<MutexGuard<'static, ()>> {
    let guard = GPU.lock().unwrap_or_else(|p| p.into_inner());
    get_engine().ok().map(|_| guard)
}

fn upload(data: &[f32]) -> u64 {
    let id = hc4j_gpu_alloc(data.len());
    assert_ne!(id, 0, "alloc failed");
    assert_eq!(unsafe { hc4j_gpu_write(id, data.as_ptr(), data.len()) }, 0);
    id
}

fn download(id: u64, len: usize) -> Vec<f32> {
    let mut out = vec![0f32; len];
    assert_eq!(unsafe { hc4j_gpu_download(id, out.as_mut_ptr(), len) }, 0);
    out
}

fn free(id: u64) {
    assert_eq!(hc4j_gpu_free(id), 0);
}

/// Deterministic values in [-1, 1).
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn contiguous_unary(f: unsafe fn(u64, u64, u32, *const u32, *const u32, *const u32, usize, u32) -> i32, a: u64, out: u64, n: usize) -> i32 {
    unsafe { f(a, out, 0, std::ptr::null(), std::ptr::null(), std::ptr::null(), n, 1) }
}

#[test]
fn strided_add_reads_a_transposed_view() {
    let Some(_gpu) = gpu() else { return };
    let (rows, cols) = (3usize, 5usize);
    let a: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
    // b is stored 5x3; read through strides [1, 3] it is its own 3x5 transpose.
    let b_stored: Vec<f32> = (0..rows * cols).map(|i| 100.0 * i as f32).collect();
    let (ia, ib) = (upload(&a), upload(&b_stored));
    let out = hc4j_gpu_alloc(rows * cols);
    let shape = [rows as u32, cols as u32];
    let strides_a = [cols as u32, 1];
    let strides_b = [1u32, rows as u32];
    let strides_c = [cols as u32, 1];
    let status = unsafe {
        dispatch_add_f32(
            ia, ib, out, 2,
            shape.as_ptr(), strides_a.as_ptr(), strides_b.as_ptr(), strides_c.as_ptr(),
            rows * cols, 0,
        )
    };
    assert_eq!(status, 0);
    let got = download(out, rows * cols);
    for i in 0..rows {
        for j in 0..cols {
            assert_eq!(got[i * cols + j], a[i * cols + j] + b_stored[j * rows + i], "({i},{j})");
        }
    }
    for id in [ia, ib, out] {
        free(id);
    }
}

#[test]
fn both_grid_paths_fold_past_the_67m_workgroup_limit() {
    let Some(_gpu) = gpu() else { return };
    // 67.2M elements > 65535 * 1024: the contiguous path needs 65,625
    // workgroups and the strided path (one element per thread) 262,500.
    let n = 67_200_000usize;
    let host: Vec<f32> = (0..n).map(|i| (i % 1000) as f32 * 0.001 - 0.5).collect();
    let a = upload(&host);
    let out = hc4j_gpu_alloc_uninit(n);

    assert_eq!(contiguous_unary(dispatch_exp_f32, a, out, n), 0);
    let got = download(out, n);
    let bad = (0..n).filter(|&i| (got[i] - host[i].exp()).abs() > 1e-5).count();
    assert_eq!(bad, 0, "contiguous: {bad} wrong elements (first/last must be covered)");

    let shape = [n as u32];
    let unit = [1u32];
    let max_binding = get_engine().unwrap().limits.max_storage_buffer_binding_size;
    let status = unsafe { dispatch_exp_f32(a, out, 1, shape.as_ptr(), unit.as_ptr(), unit.as_ptr(), n, 0) };
    if (n as u64) * 4 <= max_binding {
        assert_eq!(status, 0);
        let got = download(out, n);
        let bad = (0..n).filter(|&i| (got[i] - host[i].exp()).abs() > 1e-5).count();
        assert_eq!(bad, 0, "strided: {bad} wrong elements");
        free(a);
        free(out);
    } else {
        assert_eq!(
            status,
            crate::engine::error::HC4J_ERR_UNSUPPORTED,
            "strided dispatch above max_storage_buffer_binding_size must report UNSUPPORTED"
        );
        free(a);
        free(out);

        // Still verify strided 2D-grid folding (> 65,535 workgroups * 256 threads = 16,776,960 elems)
        // at a size that fits the adapter's storage-binding limit (e.g. Mesa Lavapipe's 128 MiB cap).
        let strided_n = ((max_binding / 4) as usize).min(17_000_000usize);
        assert!(strided_n > 65_535 * 256, "max_binding too small for strided grid-fold test: {max_binding}");
        let sa = upload(&host[..strided_n]);
        let sout = hc4j_gpu_alloc_uninit(strided_n);
        let s_shape = [strided_n as u32];
        let s_status = unsafe {
            dispatch_exp_f32(sa, sout, 1, s_shape.as_ptr(), unit.as_ptr(), unit.as_ptr(), strided_n, 0)
        };
        assert_eq!(s_status, 0);
        let s_got = download(sout, strided_n);
        let s_bad = (0..strided_n).filter(|&i| (s_got[i] - host[i].exp()).abs() > 1e-5).count();
        assert_eq!(s_bad, 0, "strided folded: {s_bad} wrong elements");
        free(sa);
        free(sout);
    }
}

#[test]
fn in_place_elementwise_ops() {
    let Some(_gpu) = gpu() else { return };
    let n = 10_007;
    let host = noise(n, 1);
    let a = upload(&host);
    assert_eq!(contiguous_unary(dispatch_sin_f32, a, a, n), 0);
    let got = download(a, n);
    assert!(got.iter().zip(&host).all(|(g, h)| (g - h.sin()).abs() < TRIG_TOL));

    let b = upload(&host);
    let status = unsafe {
        dispatch_add_f32(a, b, a, 0, std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), n, 1)
    };
    assert_eq!(status, 0);
    let got = download(a, n);
    assert!(got.iter().zip(&host).all(|(g, h)| (g - (h.sin() + h)).abs() < TRIG_TOL));
    free(a);
    free(b);
}

#[test]
fn fused_dispatch_matches_cpu() {
    let Some(_gpu) = gpu() else { return };
    let n = 1003;
    let (x0, x1, x2) = (noise(n, 2), noise(n, 3), noise(n, 4));
    let ids = [upload(&x0), upload(&x1), upload(&x2)];
    let out = hc4j_gpu_alloc_uninit(n);
    let program = [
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
    let status = unsafe { hc4j_fused_dispatch(program.as_ptr(), program.len() as u32, ids.as_ptr(), 3, out) };
    assert_eq!(status, 0);
    let got = download(out, n);
    for i in 0..n {
        let want = (x0[i].sin() + x1[i]) * x2[i] + 2.0;
        // sin error (2^-11) scaled by |x2| < 1, plus rounding.
        assert!((got[i] - want).abs() < TRIG_TOL + 1e-5, "i={i} got={} want={want}", got[i]);
    }
    // A malformed program is an error code, not a crash.
    let bad = [op::word(op::ADD, 0)];
    assert!(unsafe { hc4j_fused_dispatch(bad.as_ptr(), 1, ids.as_ptr(), 3, out) } < 0);
    for id in ids.into_iter().chain([out]) {
        free(id);
    }
}

/// Exact-ish reference (f64) plus, per element, the sum of |a·b| terms that
/// bounds f32 accumulation error: |fl(Σ) - Σ| <= k·u·Σ|a·b| for any order.
fn cpu_matmul(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, ta: bool, tb: bool) -> Vec<(f64, f64)> {
    let at = |i: usize, p: usize| if ta { a[p * m + i] } else { a[i * k + p] } as f64;
    let bt = |p: usize, j: usize| if tb { b[j * k + p] } else { b[p * n + j] } as f64;
    let mut c = vec![(0f64, 0f64); m * n];
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] = (0..k).fold((0.0, 0.0), |(s, abs), p| {
                let t = at(i, p) * bt(p, j);
                (s + t, abs + t.abs())
            });
        }
    }
    c
}

#[test]
fn matmul_kernels_match_cpu() {
    let Some(_gpu) = gpu() else { return };
    let shapes = [(67, 33, 129), (128, 128, 128), (130, 70, 90), (1, 300, 257), (300, 1, 1500), (1, 1, 4096)];
    for (si, &(m, n, k)) in shapes.iter().enumerate() {
        for flags in [0, FLAG_TRANS_A, FLAG_TRANS_B, FLAG_TRANS_A | FLAG_TRANS_B] {
            let a = noise(m * k, 10 + si as u64);
            let b = noise(k * n, 20 + si as u64);
            let (ia, ib) = (upload(&a), upload(&b));
            let out = hc4j_gpu_alloc_uninit(m * n);
            let status = dispatch_matmul_f32_ex(ia, ib, out, m as u32, n as u32, k as u32, flags);
            assert_eq!(status, 0, "{m}x{n}x{k} flags={flags}");
            let got = download(out, m * n);
            let want = cpu_matmul(&a, &b, m, n, k, flags & 1 != 0, flags & 2 != 0);
            let unit = f32::EPSILON as f64 / 2.0;
            for (idx, (&g, &(w, abs))) in got.iter().zip(&want).enumerate() {
                let tol = 2.0 * k as f64 * unit * abs + 1e-6;
                assert!((g as f64 - w).abs() <= tol, "{m}x{n}x{k} flags={flags} @{idx}: got {g} want {w} tol {tol}");
            }
            for id in [ia, ib, out] {
                free(id);
            }
        }
    }
}

#[test]
fn small_tensors_use_slab_regions_and_quarantine_until_retired() {
    let Some(_gpu) = gpu() else { return };
    let mgr = manager().unwrap();
    let n = 1000;
    let x = upload(&noise(n, 5));
    let before = mgr.stats();

    assert_eq!(hc4j_batch_begin(), 0);
    let first = hc4j_gpu_alloc_uninit(n);
    assert_eq!(contiguous_unary(dispatch_sin_f32, x, first, n), 0);
    // Freed while its dispatch is still only recorded: must be quarantined.
    free(first);
    assert!(mgr.stats().quarantined > before.quarantined, "freed region must wait for its epoch");
    let second = hc4j_gpu_alloc_uninit(n);
    assert_eq!(contiguous_unary(dispatch_cos_f32, x, second, n), 0);
    assert_eq!(hc4j_batch_end(), 0);

    let after = mgr.stats();
    assert!(after.region_allocs >= before.region_allocs + 2, "small outputs come from slabs");
    assert_eq!(after.dedicated_buffers, before.dedicated_buffers, "no create_buffer per op");
    let host = download(x, n);
    let got = download(second, n);
    assert!(got.iter().zip(&host).all(|(g, h)| (g - h.cos()).abs() < TRIG_TOL));

    // Once the batch retires, the quarantine drains on the next allocation.
    get_engine().unwrap().stream.wait_epoch(get_engine().unwrap().stream.retire_epoch()).unwrap();
    let probe = hc4j_gpu_alloc_uninit(n);
    assert_eq!(mgr.stats().quarantined, 0);
    for id in [x, second, probe] {
        free(id);
    }
}

#[test]
fn a_batch_is_one_submission() {
    let Some(_gpu) = gpu() else { return };
    let engine = get_engine().unwrap();
    let n = 4096;
    let x = upload(&noise(n, 6));
    let out = hc4j_gpu_alloc_uninit(n);
    engine.stream.flush();
    let before = engine.stream.stats();
    assert_eq!(hc4j_batch_begin(), 0);
    for i in 0..40 {
        let f = if i % 2 == 0 { dispatch_sin_f32 } else { dispatch_cos_f32 };
        assert_eq!(contiguous_unary(f, if i == 0 { x } else { out }, out, n), 0);
    }
    assert_eq!(hc4j_batch_end(), 0);
    let after = engine.stream.stats();
    assert_eq!(after.dispatches - before.dispatches, 40);
    assert_eq!(after.submissions - before.submissions, 1, "40 ops, one queue.submit");

    let mut want: Vec<f32> = download(x, n);
    for i in 0..40 {
        for v in &mut want {
            *v = if i % 2 == 0 { v.sin() } else { v.cos() };
        }
    }
    let got = download(out, n);
    assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 40.0 * TRIG_TOL));
    free(x);
    free(out);
}

#[test]
fn matmul_streams_when_the_working_set_exceeds_vram() {
    let Some(_gpu) = gpu() else { return };
    let mgr = manager().unwrap();
    let restore = mgr.stats().vram_budget;
    // 1 MiB of VRAM: B (256 KiB) stays resident, A and C (2 MiB each) cannot.
    mgr.configure(1 << 20, 0).unwrap();
    let before = mgr.stats().streamed_ops;

    let (m, n, k) = (2048usize, 256usize, 256usize);
    let a = noise(m * k, 31);
    let b = noise(k * n, 32);
    let (ia, ib) = (upload(&a), upload(&b));
    let out = hc4j_gpu_alloc_uninit(m * n);
    assert_ne!(hc4j_mem_residency(ia), 0, "A should not be VRAM-resident at this budget");

    for flags in [0, FLAG_TRANS_B] {
        let status = dispatch_matmul_f32_ex(ia, ib, out, m as u32, n as u32, k as u32, flags);
        assert_eq!(status, 0, "flags={flags}");
        let got = download(out, m * n);
        let want = cpu_matmul(&a, &b, m, n, k, false, flags & 2 != 0);
        let unit = f32::EPSILON as f64 / 2.0;
        for (idx, (&g, &(w, abs))) in got.iter().zip(&want).enumerate() {
            let tol = 2.0 * k as f64 * unit * abs + 1e-6;
            assert!((g as f64 - w).abs() <= tol, "flags={flags} @{idx}: got {g} want {w}");
        }
    }
    // A streamed GEMV: 8 MiB of A, one row block at a time.
    let (gm, gk) = (4096usize, 512usize);
    let ga = noise(gm * gk, 33);
    let gx = noise(gk, 34);
    let (iga, igx) = (upload(&ga), upload(&gx));
    let gout = hc4j_gpu_alloc_uninit(gm);
    assert_eq!(dispatch_matmul_f32_ex(iga, igx, gout, gm as u32, 1, gk as u32, 0), 0);
    let got = download(gout, gm);
    let want = cpu_matmul(&ga, &gx, gm, 1, gk, false, false);
    let unit = f32::EPSILON as f64 / 2.0;
    for (idx, (&g, &(w, abs))) in got.iter().zip(&want).enumerate() {
        assert!((g as f64 - w).abs() <= 2.0 * gk as f64 * unit * abs + 1e-6, "gemv @{idx}");
    }

    let after = mgr.stats().streamed_ops;
    assert!(after >= before + 3, "streaming path ran ({} ops)", after - before);
    // A stored-transposed A cannot be streamed: reading its logical rows would
    // need the whole matrix resident. Same A storage, read as K x M = 2048 x 256.
    let wide_b = upload(&noise(m * n, 35)); // k' = 2048 by n' = 256
    let small_out = hc4j_gpu_alloc_uninit(k * n);
    assert_eq!(
        dispatch_matmul_f32_ex(ia, wide_b, small_out, k as u32, n as u32, m as u32, FLAG_TRANS_A),
        crate::engine::error::HC4J_ERR_UNSUPPORTED
    );

    for id in [ia, ib, out, iga, igx, gout, wide_b, small_out] {
        free(id);
    }
    mgr.configure(restore, 0).unwrap();
}

#[test]
fn matmul_blocks_over_k_when_b_does_not_fit_either() {
    let Some(_gpu) = gpu() else { return };
    let mgr = manager().unwrap();
    let restore = mgr.stats().vram_budget;
    // 256 KiB of VRAM: B alone (512 KiB) cannot be resident, so the product
    // has to be blocked over K and accumulated in VRAM.
    mgr.configure(256 << 10, 0).unwrap();
    let before = mgr.stats().streamed_ops;
    let unit = f32::EPSILON as f64 / 2.0;

    // Blocked GEMM.
    let (m, n, k) = (512usize, 256usize, 512usize);
    let a = noise(m * k, 41);
    let b = noise(k * n, 42);
    let (ia, ib) = (upload(&a), upload(&b));
    let out = hc4j_gpu_alloc_uninit(m * n);
    assert_eq!(dispatch_matmul_f32_ex(ia, ib, out, m as u32, n as u32, k as u32, 0), 0);
    let got = download(out, m * n);
    let want = cpu_matmul(&a, &b, m, n, k, false, false);
    for (idx, (&g, &(w, abs))) in got.iter().zip(&want).enumerate() {
        let tol = 2.0 * k as f64 * unit * abs + 1e-6;
        assert!((g as f64 - w).abs() <= tol, "gemm @{idx}: got {g} want {w} tol {tol}");
    }

    // Blocked GEMV: the vector itself (512 KiB) does not fit, so the row
    // kernel accumulates across K blocks.
    let (gm, gk) = (8usize, 131_072usize);
    let ga = noise(gm * gk, 43);
    let gx = noise(gk, 44);
    let (iga, igx) = (upload(&ga), upload(&gx));
    let gout = hc4j_gpu_alloc_uninit(gm);
    assert_eq!(dispatch_matmul_f32_ex(iga, igx, gout, gm as u32, 1, gk as u32, 0), 0);
    let got = download(gout, gm);
    let want = cpu_matmul(&ga, &gx, gm, 1, gk, false, false);
    for (idx, (&g, &(w, abs))) in got.iter().zip(&want).enumerate() {
        assert!((g as f64 - w).abs() <= 2.0 * gk as f64 * unit * abs + 1e-6, "gemv @{idx}: got {g} want {w}");
    }

    assert!(mgr.stats().streamed_ops >= before + 2, "blocked path ran");
    // A stored-transposed B cannot be transposed in place when it does not
    // fit: ib (512x256) serves as both A (m x k) and a stored-transposed
    // B (n x k) for m = n = 512, k = 256.
    let square_out = hc4j_gpu_alloc_uninit(m * m);
    assert_eq!(
        dispatch_matmul_f32_ex(ib, ib, square_out, m as u32, m as u32, n as u32, FLAG_TRANS_B),
        crate::engine::error::HC4J_ERR_UNSUPPORTED
    );

    for id in [ia, ib, out, iga, igx, gout, square_out] {
        free(id);
    }
    mgr.configure(restore, 0).unwrap();
}

/// f64 reference for one activation, so the GPU is compared against the
/// mathematical definition rather than against another f32 computation.
fn cpu_activation(act: Activation, x: f64, alpha: f64) -> f64 {
    match act {
        Activation::Relu => x.max(0.0),
        Activation::LeakyRelu => {
            if x > 0.0 {
                x
            } else {
                alpha * x
            }
        }
        Activation::Elu => {
            if x > 0.0 {
                x
            } else {
                alpha * (x.exp() - 1.0)
            }
        }
        Activation::Gelu => {
            let inner = 0.797_884_560_802_865_4 * (x + 0.044715 * x * x * x);
            0.5 * x * (1.0 + inner.tanh())
        }
        Activation::Silu => x / (1.0 + (-x).exp()),
        Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        Activation::Softplus => x.max(0.0) + (1.0 + (-x.abs()).exp()).ln(),
    }
}

#[test]
fn activations_match_cpu_including_the_vec4_tail() {
    let Some(_guard) = gpu() else { return };
    // 1003 is not a multiple of 4, so the scalar tail path runs as well as
    // the vec4 fast path.
    let n = 1003;
    let mut host = noise(n, 11);
    // Pin down the saturating ends and the kink at zero, where the stable
    // formulations differ from the naive ones.
    host[0] = 0.0;
    host[1] = -0.0;
    host[2] = 88.0;
    host[3] = -88.0;
    host[4] = 1e-8;
    host[5] = -1e-8;
    let a = upload(&host);
    let out = hc4j_gpu_alloc_uninit(n);

    for act in [
        Activation::Relu,
        Activation::LeakyRelu,
        Activation::Elu,
        Activation::Gelu,
        Activation::Silu,
        Activation::Sigmoid,
        Activation::Softplus,
    ] {
        let alpha = 0.125f32;
        let status = unsafe {
            dispatch_activation_f32(
                a,
                out,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                n,
                1,
                act as u32,
                alpha.to_bits(),
            )
        };
        assert_eq!(status, 0, "{} dispatch", act.name());
        let got = download(out, n);
        for (i, (&g, &x)) in got.iter().zip(host.iter()).enumerate() {
            let want = cpu_activation(act, x as f64, alpha as f64);
            let tol = 1e-5 * want.abs().max(1.0);
            assert!(
                (g as f64 - want).abs() <= tol,
                "{} at {i}: x={x} got {g} want {want}",
                act.name()
            );
            assert!(g.is_finite(), "{} at {i}: x={x} produced {g}", act.name());
        }
    }
    free(a);
    free(out);
}

#[test]
fn activations_run_in_place() {
    let Some(_guard) = gpu() else { return };
    let n = 257;
    let host = noise(n, 12);
    let a = upload(&host);
    let status = unsafe {
        dispatch_activation_f32(
            a,
            a,
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            n,
            1,
            Activation::Relu as u32,
            0,
        )
    };
    assert_eq!(status, 0);
    for (i, (&g, &x)) in download(a, n).iter().zip(host.iter()).enumerate() {
        assert_eq!(g, x.max(0.0), "in-place relu at {i}");
    }
    free(a);
}

#[test]
fn full_reductions_match_cpu_at_sizes_that_need_two_passes() {
    let Some(_guard) = gpu() else { return };
    // Past 256 * 4 * 1024 elements pass 1 saturates at MAX_PARTIALS and the
    // grid-stride loop covers the rest, which is the path worth testing.
    for &n in &[1usize, 3, 256, 1024, 1_048_577] {
        let host = noise(n, 13);
        let a = upload(&host);
        let out = hc4j_gpu_alloc_uninit(1);
        for (code, name) in [(0u32, "sum"), (1, "mean"), (2, "max"), (3, "min")] {
            assert_eq!(dispatch_reduce_f32(a, out, n as u64, code), 0, "{name} dispatch");
            let got = download(out, 1)[0] as f64;
            let want: f64 = match code {
                0 => host.iter().map(|&v| v as f64).sum(),
                1 => host.iter().map(|&v| v as f64).sum::<f64>() / n as f64,
                2 => host.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64)),
                _ => host.iter().fold(f64::INFINITY, |m, &v| m.min(v as f64)),
            };
            // Tree summation error grows with log(n), not n.
            let tol = 1e-6 * (n as f64).log2().max(1.0) * want.abs().max(1.0);
            assert!((got - want).abs() <= tol, "{name} n={n}: got {got} want {want}");
        }
        free(a);
        free(out);
    }
}

#[test]
fn mse_reduces_a_difference_without_an_intermediate_tensor() {
    let Some(_guard) = gpu() else { return };
    let n = 4096;
    let (pred, target) = (noise(n, 14), noise(n, 15));
    let (a, b) = (upload(&pred), upload(&target));
    let out = hc4j_gpu_alloc_uninit(1);
    assert_eq!(dispatch_reduce_diff2_f32(a, b, out, n as u64, 1), 0);
    let got = download(out, 1)[0] as f64;
    let want = pred
        .iter()
        .zip(target.iter())
        .map(|(&p, &t)| (p as f64 - t as f64).powi(2))
        .sum::<f64>()
        / n as f64;
    assert!((got - want).abs() <= 1e-6 * want.max(1.0), "mse: got {got} want {want}");

    // Sum of squares, the other folded load.
    assert_eq!(dispatch_reduce_square_f32(a, out, n as u64, 0), 0);
    let sq = download(out, 1)[0] as f64;
    let want_sq = pred.iter().map(|&p| (p as f64).powi(2)).sum::<f64>();
    assert!((sq - want_sq).abs() <= 1e-5 * want_sq.max(1.0), "sumsq: got {sq} want {want_sq}");
    free(a);
    free(b);
    free(out);
}

#[test]
fn row_reductions_and_argmax_match_cpu() {
    let Some(_guard) = gpu() else { return };
    // cols > 256 forces the strided walk; rows > 1 exercises the grid.
    let (rows, cols) = (37usize, 613usize);
    let host = noise(rows * cols, 16);
    let a = upload(&host);
    let out = hc4j_gpu_alloc_uninit(rows);

    for (code, name) in [(0u32, "sum"), (1, "mean"), (2, "max"), (3, "min")] {
        assert_eq!(dispatch_reduce_rows_f32(a, out, rows as u32, cols as u32, code), 0, "{name}");
        let got = download(out, rows);
        for r in 0..rows {
            let row = &host[r * cols..(r + 1) * cols];
            let want: f64 = match code {
                0 => row.iter().map(|&v| v as f64).sum(),
                1 => row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64,
                2 => row.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64)),
                _ => row.iter().fold(f64::INFINITY, |m, &v| m.min(v as f64)),
            };
            let tol = 1e-5 * want.abs().max(1.0);
            assert!((got[r] as f64 - want).abs() <= tol, "{name} row {r}: got {} want {want}", got[r]);
        }
    }

    let idx = hc4j_gpu_alloc_uninit(rows);
    assert_eq!(dispatch_argmax_rows(a, idx, rows as u32, cols as u32, 1), 0);
    let mut got_idx = vec![0i32; rows];
    assert_eq!(
        unsafe { hc4j_gpu_download(idx, got_idx.as_mut_ptr().cast::<f32>(), rows) },
        0
    );
    for r in 0..rows {
        let row = &host[r * cols..(r + 1) * cols];
        let want = row
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) })
            .0;
        assert_eq!(got_idx[r] as usize, want, "argmax row {r}");
    }
    free(a);
    free(out);
    free(idx);
}

#[test]
fn softmax_is_stable_and_sums_to_one() {
    let Some(_guard) = gpu() else { return };
    let (rows, cols) = (11usize, 500usize);
    let mut host = noise(rows * cols, 17);
    // A row whose logits would overflow exp() without the max subtraction.
    for (c, slot) in host[..cols].iter_mut().enumerate() {
        *slot = 90.0 + c as f32;
    }
    let a = upload(&host);
    let out = hc4j_gpu_alloc_uninit(rows * cols);

    assert_eq!(dispatch_softmax_rows_f32(a, out, rows as u32, cols as u32, 0), 0);
    let got = download(out, rows * cols);
    for r in 0..rows {
        let row = &host[r * cols..(r + 1) * cols];
        let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        let exps: Vec<f64> = row.iter().map(|&v| (v as f64 - m).exp()).collect();
        let sum: f64 = exps.iter().sum();
        let mut total = 0.0f64;
        for c in 0..cols {
            let want = exps[c] / sum;
            let g = got[r * cols + c] as f64;
            assert!(g.is_finite(), "softmax row {r} col {c} is {g}");
            assert!((g - want).abs() <= 1e-6, "softmax row {r} col {c}: got {g} want {want}");
            total += g;
        }
        assert!((total - 1.0).abs() < 1e-4, "softmax row {r} sums to {total}");
    }

    // log-softmax over the same data.
    assert_eq!(dispatch_softmax_rows_f32(a, out, rows as u32, cols as u32, 1), 0);
    let got_log = download(out, rows * cols);
    for r in 0..rows {
        let row = &host[r * cols..(r + 1) * cols];
        let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        let lse = m + row.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
        for c in 0..cols {
            let want = row[c] as f64 - lse;
            let g = got_log[r * cols + c] as f64;
            assert!((g - want).abs() <= 1e-4, "log_softmax row {r} col {c}: got {g} want {want}");
        }
    }
    free(a);
    free(out);
}

#[test]
fn layer_norm_and_rms_norm_match_cpu() {
    let Some(_guard) = gpu() else { return };
    let (rows, cols) = (9usize, 777usize);
    let host = noise(rows * cols, 18);
    let gamma: Vec<f32> = (0..cols).map(|c| 0.5 + (c % 7) as f32 * 0.1).collect();
    let beta: Vec<f32> = (0..cols).map(|c| -0.25 + (c % 5) as f32 * 0.05).collect();
    let (a, g, b) = (upload(&host), upload(&gamma), upload(&beta));
    let out = hc4j_gpu_alloc_uninit(rows * cols);
    let eps = 1e-5f32;

    assert_eq!(
        dispatch_layernorm_rows_f32(a, g, b, out, rows as u32, cols as u32, eps.to_bits()),
        0
    );
    let got = download(out, rows * cols);
    for r in 0..rows {
        let row = &host[r * cols..(r + 1) * cols];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / cols as f64;
        let inv = 1.0 / (var + eps as f64).sqrt();
        for c in 0..cols {
            let want = (row[c] as f64 - mean) * inv * gamma[c] as f64 + beta[c] as f64;
            let g = got[r * cols + c] as f64;
            assert!((g - want).abs() <= 1e-4, "layernorm row {r} col {c}: got {g} want {want}");
        }
    }

    // Without the affine transform each row must come out zero-mean and
    // unit-variance.
    assert_eq!(
        dispatch_layernorm_rows_f32(a, 0, 0, out, rows as u32, cols as u32, eps.to_bits()),
        0
    );
    let plain = download(out, rows * cols);
    for r in 0..rows {
        let row = &plain[r * cols..(r + 1) * cols];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / cols as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / cols as f64;
        assert!(mean.abs() < 1e-4, "layernorm row {r} mean {mean}");
        assert!((var - 1.0).abs() < 1e-3, "layernorm row {r} var {var}");
    }

    assert_eq!(
        dispatch_rmsnorm_rows_f32(a, g, out, rows as u32, cols as u32, eps.to_bits()),
        0
    );
    let rms = download(out, rows * cols);
    for r in 0..rows {
        let row = &host[r * cols..(r + 1) * cols];
        let ms = row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / cols as f64;
        let inv = 1.0 / (ms + eps as f64).sqrt();
        for c in 0..cols {
            let want = row[c] as f64 * inv * gamma[c] as f64;
            let g = rms[r * cols + c] as f64;
            assert!((g - want).abs() <= 1e-4, "rmsnorm row {r} col {c}: got {g} want {want}");
        }
    }
    free(a);
    free(g);
    free(b);
    free(out);
}

#[test]
fn layer_norm_rejects_half_an_affine_pair() {
    let Some(_guard) = gpu() else { return };
    let (rows, cols) = (2usize, 8usize);
    let a = upload(&noise(rows * cols, 19));
    let g = upload(&vec![1.0; cols]);
    let out = hc4j_gpu_alloc_uninit(rows * cols);
    assert_eq!(
        dispatch_layernorm_rows_f32(a, g, 0, out, rows as u32, cols as u32, 0),
        crate::engine::error::HC4J_ERR_INVALID_PARAM
    );
    free(a);
    free(g);
    free(out);
}

#[test]
fn cross_entropy_matches_cpu_and_flags_bad_classes() {
    let Some(_guard) = gpu() else { return };
    let (rows, cols) = (13usize, 101usize);
    let logits = noise(rows * cols, 20);
    let targets: Vec<i32> = (0..rows).map(|r| (r * 7 % cols) as i32).collect();
    let a = upload(&logits);
    let t = hc4j_gpu_alloc(rows);
    assert_eq!(unsafe { hc4j_gpu_write(t, targets.as_ptr().cast::<f32>(), rows) }, 0);
    let out = hc4j_gpu_alloc_uninit(rows);

    assert_eq!(dispatch_cross_entropy_rows(a, t, out, rows as u32, cols as u32), 0);
    let got = download(out, rows);
    for r in 0..rows {
        let row = &logits[r * cols..(r + 1) * cols];
        let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        let lse = m + row.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
        let want = lse - row[targets[r] as usize] as f64;
        assert!(
            (got[r] as f64 - want).abs() <= 1e-5,
            "cross entropy row {r}: got {} want {want}",
            got[r]
        );
    }

    // An out-of-range class must surface, not read a neighbouring row.
    let bad: Vec<i32> = vec![cols as i32; rows];
    assert_eq!(unsafe { hc4j_gpu_write(t, bad.as_ptr().cast::<f32>(), rows) }, 0);
    assert_eq!(dispatch_cross_entropy_rows(a, t, out, rows as u32, cols as u32), 0);
    assert!(download(out, rows).iter().all(|v| v.is_nan()), "bad class must give NaN");
    free(a);
    free(t);
    free(out);
}

#[test]
fn row_bias_broadcasts_and_runs_in_place() {
    let Some(_guard) = gpu() else { return };
    let (rows, cols) = (64usize, 71usize);
    let host = noise(rows * cols, 21);
    let bias = noise(cols, 22);
    let (a, b) = (upload(&host), upload(&bias));
    let out = hc4j_gpu_alloc_uninit(rows * cols);

    assert_eq!(dispatch_add_row_bias_f32(a, b, out, rows as u32, cols as u32), 0);
    for (i, &g) in download(out, rows * cols).iter().enumerate() {
        let want = host[i] + bias[i % cols];
        assert!((g - want).abs() <= 1e-6, "bias at {i}: got {g} want {want}");
    }

    // In place: the output aliases the input.
    assert_eq!(dispatch_add_row_bias_f32(a, b, a, rows as u32, cols as u32), 0);
    for (i, &g) in download(a, rows * cols).iter().enumerate() {
        let want = host[i] + bias[i % cols];
        assert!((g - want).abs() <= 1e-6, "in-place bias at {i}: got {g} want {want}");
    }
    free(a);
    free(b);
    free(out);
}

#[test]
fn an_mlp_layer_composes_gemm_bias_and_activation() {
    let Some(_guard) = gpu() else { return };
    // y = gelu(x . w + b), the shape of every feed-forward block.
    let (m, k, n) = (24usize, 40usize, 16usize);
    let (x, w, b) = (noise(m * k, 23), noise(k * n, 24), noise(n, 25));
    let (idx, idw, idb) = (upload(&x), upload(&w), upload(&b));
    let out = hc4j_gpu_alloc_uninit(m * n);

    assert_eq!(dispatch_matmul_f32_ex(idx, idw, out, m as u32, n as u32, k as u32, 0), 0);
    assert_eq!(dispatch_add_row_bias_f32(out, idb, out, m as u32, n as u32), 0);
    let status = unsafe {
        dispatch_activation_f32(
            out,
            out,
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            m * n,
            1,
            Activation::Gelu as u32,
            0,
        )
    };
    assert_eq!(status, 0);

    let got = download(out, m * n);
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += x[r * k + i] as f64 * w[i * n + c] as f64;
            }
            let want = cpu_activation(Activation::Gelu, acc + b[c] as f64, 0.0);
            let g = got[r * n + c] as f64;
            assert!((g - want).abs() <= 1e-4, "mlp at ({r},{c}): got {g} want {want}");
        }
    }
    free(idx);
    free(idw);
    free(idb);
    free(out);
}

#[test]
fn a_cancelled_zero_fill_leaves_no_phantom_epoch() {
    let Some(_gpu) = gpu() else { return };
    let engine = get_engine().unwrap();
    let mgr = manager().unwrap();
    engine.stream.flush();

    // hc4j_gpu_alloc zeroes, which queues a clear; writing the whole tensor
    // cancels it again. That used to leave `pending` set with nothing to
    // submit, so retire_epoch named an epoch no submission would claim and
    // any region quarantined against it could never be reclaimed.
    let n = 1000;
    let host = noise(n, 44);
    let id = hc4j_gpu_alloc(n);
    assert_ne!(id, 0, "alloc failed");
    assert_eq!(unsafe { hc4j_gpu_write(id, host.as_ptr(), n) }, 0);

    // The invariant: whatever retire_epoch hands out, wait_epoch can satisfy.
    let epoch = engine.stream.retire_epoch();
    engine.stream.wait_epoch(epoch).expect("retire_epoch must name a reachable epoch");

    free(id);
    let budget = mgr.stats().vram_budget;
    mgr.configure(budget, 0).expect("quarantine must drain");
    assert_eq!(mgr.stats().quarantined, 0, "freed region should be back in its slab");
}

fn upload_i32(data: &[i32]) -> u64 {
    let id = hc4j_gpu_alloc(data.len());
    assert_ne!(id, 0, "alloc failed");
    assert_eq!(unsafe { hc4j_gpu_write(id, data.as_ptr().cast::<f32>(), data.len()) }, 0);
    id
}

fn download_i32(id: u64, len: usize) -> Vec<i32> {
    let mut out = vec![0i32; len];
    assert_eq!(unsafe { hc4j_gpu_download(id, out.as_mut_ptr().cast::<f32>(), len) }, 0);
    out
}

#[test]
fn strided_copy_transpose_broadcast_and_offset() {
    let Some(_gpu) = gpu() else { return };

    // 1. 2D Transpose copy on f32 (3x4 -> 4x3)
    let src_data: Vec<f32> = (1..=12).map(|x| x as f32).collect();
    let src_id = upload(&src_data);
    let out_id = hc4j_gpu_alloc_uninit(12);

    let shape = [4u32, 3u32];
    let src_strides = [1u32, 4u32]; // row-major [3, 4] transposed is stride [1, 4]
    let status = unsafe {
        dispatch_copy_strided(src_id, out_id, 0, 2, shape.as_ptr(), src_strides.as_ptr(), 12)
    };
    assert_eq!(status, 0);
    let got = download(out_id, 12);
    // Transposed 3x4:
    // [ 1,  2,  3,  4 ]
    // [ 5,  6,  7,  8 ]
    // [ 9, 10, 11, 12 ]
    // -> 4x3:
    // col 0: 1, 5, 9
    // col 1: 2, 6, 10
    // col 2: 3, 7, 11
    // col 3: 4, 8, 12
    let expected = vec![1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0, 4.0, 8.0, 12.0];
    assert_eq!(got, expected);
    free(out_id);

    // 2. Non-zero offset slice (row 1 of 3x4, offset = 4, length = 4)
    let out_slice = hc4j_gpu_alloc_uninit(4);
    let slice_shape = [4u32];
    let slice_strides = [1u32];
    let status_slice = unsafe {
        dispatch_copy_strided(src_id, out_slice, 4, 1, slice_shape.as_ptr(), slice_strides.as_ptr(), 4)
    };
    assert_eq!(status_slice, 0);
    let got_slice = download(out_slice, 4);
    assert_eq!(got_slice, vec![5.0, 6.0, 7.0, 8.0]);
    free(out_slice);

    // 3. Broadcast stride-0 copy (1x4 broadcast to 3x4)
    let out_bcast = hc4j_gpu_alloc_uninit(12);
    let bcast_shape = [3u32, 4u32];
    let bcast_strides = [0u32, 1u32]; // row 0 repeated 3 times
    let status_bcast = unsafe {
        dispatch_copy_strided(src_id, out_bcast, 0, 2, bcast_shape.as_ptr(), bcast_strides.as_ptr(), 12)
    };
    assert_eq!(status_bcast, 0);
    let got_bcast = download(out_bcast, 12);
    let expected_bcast = vec![
        1.0, 2.0, 3.0, 4.0,
        1.0, 2.0, 3.0, 4.0,
        1.0, 2.0, 3.0, 4.0,
    ];
    assert_eq!(got_bcast, expected_bcast);
    free(out_bcast);
    free(src_id);

    // 4. i32 strided copy with negative & large values
    let src_i32: Vec<i32> = vec![-100, 200, -300, 400, -500, 600];
    let src_i32_id = upload_i32(&src_i32);
    let out_i32_id = hc4j_gpu_alloc_uninit(6);
    let i32_shape = [3u32, 2u32];
    let i32_strides = [1u32, 3u32]; // transpose 2x3 -> 3x2
    let status_i32 = unsafe {
        dispatch_copy_strided(src_i32_id, out_i32_id, 0, 2, i32_shape.as_ptr(), i32_strides.as_ptr(), 6)
    };
    assert_eq!(status_i32, 0);
    let got_i32 = download_i32(out_i32_id, 6);
    // [-100, 200, -300]
    // [-500, 600,  ---] wait, 2x3:
    // row 0: -100, 200, -300
    // row 1: 400, -500, 600
    // col 0: -100, 400
    // col 1: 200, -500
    // col 2: -300, 600
    assert_eq!(got_i32, vec![-100, 400, 200, -500, -300, 600]);
    free(src_i32_id);
    free(out_i32_id);
}

#[test]
fn strided_broadcast_binary_ops() {
    let Some(_gpu) = gpu() else { return };

    // [4, 1] + [1, 5] -> [4, 5]
    let a_data = vec![10.0f32, 20.0, 30.0, 40.0];
    let b_data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
    let a_id = upload(&a_data);
    let b_id = upload(&b_data);
    let out_id = hc4j_gpu_alloc_uninit(20);

    let shape = [4u32, 5u32];
    let strides_a = [1u32, 0u32]; // [4, 1] broadcast along dim 1
    let strides_b = [0u32, 1u32]; // [1, 5] broadcast along dim 0
    let strides_c = [5u32, 1u32];

    let status = unsafe {
        dispatch_add_f32(
            a_id, b_id, out_id, 2,
            shape.as_ptr(), strides_a.as_ptr(), strides_b.as_ptr(), strides_c.as_ptr(),
            20, 0,
        )
    };
    assert_eq!(status, 0);
    let got = download(out_id, 20);
    for r in 0..4 {
        for c in 0..5 {
            let expected = a_data[r] + b_data[c];
            assert_eq!(got[r * 5 + c], expected);
        }
    }
    free(a_id);
    free(b_id);
    free(out_id);

    // [2, 3, 4] * [4] -> [2, 3, 4]
    let total = 2 * 3 * 4;
    let x_data: Vec<f32> = (1..=total).map(|v| v as f32).collect();
    let y_data = vec![2.0f32, 3.0, 4.0, 5.0];
    let x_id = upload(&x_data);
    let y_id = upload(&y_data);
    let mul_out = hc4j_gpu_alloc_uninit(total);

    let shape3d = [2u32, 3u32, 4u32];
    let strides_x = [12u32, 4u32, 1u32];
    let strides_y = [0u32, 0u32, 1u32];
    let strides_out = [12u32, 4u32, 1u32];

    let status_mul = unsafe {
        dispatch_mul(
            x_id, y_id, mul_out, 3,
            shape3d.as_ptr(), strides_x.as_ptr(), strides_y.as_ptr(), strides_out.as_ptr(),
            total, 0, 1, // dtype 1 = f32
        )
    };
    assert_eq!(status_mul, 0);
    let got_mul = download(mul_out, total);
    for i in 0..total {
        let expected = x_data[i] * y_data[i % 4];
        assert_eq!(got_mul[i], expected);
    }
    free(x_id);
    free(y_id);
    free(mul_out);
}

#[test]
fn in_place_self_aliasing_and_mutations() {
    let Some(_gpu) = gpu() else { return };
    let n = 256;
    let host: Vec<f32> = (1..=n).map(|x| x as f32).collect();
    let a = upload(&host);

    // a.addi(a) -> a = a + a
    let status = unsafe {
        dispatch_add_f32(
            a, a, a, 0,
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            n, 1,
        )
    };
    assert_eq!(status, 0);
    let got = download(a, n);
    for i in 0..n {
        assert_eq!(got[i], host[i] * 2.0);
    }

    // a.muli(2.0 via a itself: a = a * a)
    let status_mul = unsafe {
        dispatch_mul(
            a, a, a, 0,
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            n, 1, 1,
        )
    };
    assert_eq!(status_mul, 0);
    let got_mul = download(a, n);
    for i in 0..n {
        let doubled = host[i] * 2.0;
        assert_eq!(got_mul[i], doubled * doubled);
    }

    free(a);
}

#[test]
fn batched_matmul_gpu_test() {
    let Some(_gpu) = gpu() else { return };
    // [2, 3, 4] @ [2, 4, 2] -> [2, 3, 2]
    let (m, k, n) = (3usize, 4usize, 2usize);
    let batch_count = 2usize;
    let a_batch_len = m * k;
    let b_batch_len = k * n;
    let c_batch_len = m * n;

    let a_data: Vec<f32> = (0..batch_count * a_batch_len).map(|i| (i as f32) * 0.5).collect();
    let b_data: Vec<f32> = (0..batch_count * b_batch_len).map(|i| (i as f32) * 0.25).collect();

    let id_a = upload(&a_data);
    let id_b = upload(&b_data);
    let id_c = hc4j_gpu_alloc(batch_count * c_batch_len);

    let batch_shape = [batch_count as u32];
    let a_batch_strides = [a_batch_len as u32];
    let b_batch_strides = [b_batch_len as u32];

    let status = unsafe {
        dispatch_batched_matmul_f32(
            id_a, id_b, id_c,
            m as u32, n as u32, k as u32,
            1,
            batch_shape.as_ptr(),
            a_batch_strides.as_ptr(),
            b_batch_strides.as_ptr(),
            0,
        )
    };
    assert_eq!(status, 0);

    let got_c = download(id_c, batch_count * c_batch_len);
    for b in 0..batch_count {
        for row in 0..m {
            for col in 0..n {
                let mut expected = 0.0f32;
                for p in 0..k {
                    let a_val = a_data[b * a_batch_len + row * k + p];
                    let b_val = b_data[b * b_batch_len + p * n + col];
                    expected += a_val * b_val;
                }
                let actual = got_c[b * c_batch_len + row * n + col];
                assert!((actual - expected).abs() < 1e-4, "at ({b}, {row}, {col}): got {actual}, expected {expected}");
            }
        }
    }

    // Now test broadcasting B: [2, 3, 4] @ [1, 4, 2] -> [2, 3, 2] with b_batch_strides = [0]
    let id_b_broadcast = upload(&b_data[..b_batch_len]);
    let b_bcast_strides = [0u32];
    let status_bcast = unsafe {
        dispatch_batched_matmul_f32(
            id_a, id_b_broadcast, id_c,
            m as u32, n as u32, k as u32,
            1,
            batch_shape.as_ptr(),
            a_batch_strides.as_ptr(),
            b_bcast_strides.as_ptr(),
            0,
        )
    };
    assert_eq!(status_bcast, 0);

    let got_bcast = download(id_c, batch_count * c_batch_len);
    for b in 0..batch_count {
        for row in 0..m {
            for col in 0..n {
                let mut expected = 0.0f32;
                for p in 0..k {
                    let a_val = a_data[b * a_batch_len + row * k + p];
                    let b_val = b_data[p * n + col];
                    expected += a_val * b_val;
                }
                let actual = got_bcast[b * c_batch_len + row * n + col];
                assert!((actual - expected).abs() < 1e-4, "bcast at ({b}, {row}, {col}): got {actual}, expected {expected}");
            }
        }
    }

    free(id_a);
    free(id_b);
    free(id_b_broadcast);
    free(id_c);
}

#[test]
fn math_unary_ops_gpu_test() {
    let Some(_gpu) = gpu() else { return };
    let input_f32 = vec![-4.5f32, -1.2, 0.0, 1.8, 9.0];
    let n = input_f32.len();
    let id_in = upload(&input_f32);
    let id_out = hc4j_gpu_alloc(n);

    // abs
    assert_eq!(contiguous_unary(dispatch_abs_f32, id_in, id_out, n), 0);
    let out = download(id_out, n);
    for i in 0..n {
        assert!((out[i] - input_f32[i].abs()).abs() < 1e-5);
    }

    // neg
    assert_eq!(contiguous_unary(dispatch_neg_f32, id_in, id_out, n), 0);
    let out = download(id_out, n);
    for i in 0..n {
        assert!((out[i] - (-input_f32[i])).abs() < 1e-5);
    }

    // floor
    assert_eq!(contiguous_unary(dispatch_floor_f32, id_in, id_out, n), 0);
    let out = download(id_out, n);
    for i in 0..n {
        assert_eq!(out[i], input_f32[i].floor());
    }

    // ceil
    assert_eq!(contiguous_unary(dispatch_ceil_f32, id_in, id_out, n), 0);
    let out = download(id_out, n);
    for i in 0..n {
        assert_eq!(out[i], input_f32[i].ceil());
    }

    // clamp between -1.0 and 2.0
    let status_clamp = unsafe {
        dispatch_clamp_f32(
            id_in, id_out, 0,
            std::ptr::null(), std::ptr::null(), std::ptr::null(),
            n, 1, -1.0f32, 2.0f32,
        )
    };
    assert_eq!(status_clamp, 0);
    let out = download(id_out, n);
    for i in 0..n {
        let expected = input_f32[i].clamp(-1.0, 2.0);
        assert!((out[i] - expected).abs() < 1e-5);
    }

    // sign f32
    assert_eq!(contiguous_unary(dispatch_sign_f32, id_in, id_out, n), 0);
    let out = download(id_out, n);
    for i in 0..n {
        let expected = if input_f32[i] > 0.0 { 1.0 } else if input_f32[i] < 0.0 { -1.0 } else { 0.0 };
        assert!((out[i] - expected).abs() < 1e-5);
    }

    // sign f32 in-place
    assert_eq!(contiguous_unary(dispatch_sign_f32, id_out, id_out, n), 0);
    let out_inplace = download(id_out, n);
    for i in 0..n {
        let expected = if input_f32[i] > 0.0 { 1.0 } else if input_f32[i] < 0.0 { -1.0 } else { 0.0 };
        assert!((out_inplace[i] - expected).abs() < 1e-5);
    }

    free(id_in);
    free(id_out);

    // i32 unary: abs, neg, sign, clamp
    let input_i32 = vec![-10i32, -5, 0, 3, 15];
    let ni = input_i32.len();
    let id_in_i = upload_i32(&input_i32);
    let id_out_i = hc4j_gpu_alloc(ni);

    // abs (op_code 0)
    let s = unsafe { dispatch_unary_i32(id_in_i, id_out_i, 0, std::ptr::null(), std::ptr::null(), std::ptr::null(), ni, 1, 0, 0, 0) };
    assert_eq!(s, 0);
    let out_i = download_i32(id_out_i, ni);
    for i in 0..ni {
        assert_eq!(out_i[i], input_i32[i].abs());
    }

    // neg (op_code 1)
    let s = unsafe { dispatch_unary_i32(id_in_i, id_out_i, 0, std::ptr::null(), std::ptr::null(), std::ptr::null(), ni, 1, 1, 0, 0) };
    assert_eq!(s, 0);
    let out_i = download_i32(id_out_i, ni);
    for i in 0..ni {
        assert_eq!(out_i[i], -input_i32[i]);
    }

    // sign (op_code 2)
    let s = unsafe { dispatch_unary_i32(id_in_i, id_out_i, 0, std::ptr::null(), std::ptr::null(), std::ptr::null(), ni, 1, 2, 0, 0) };
    assert_eq!(s, 0);
    let out_i = download_i32(id_out_i, ni);
    for i in 0..ni {
        assert_eq!(out_i[i], input_i32[i].signum());
    }

    // clamp (op_code 3) between -2 and 8
    let s = unsafe { dispatch_unary_i32(id_in_i, id_out_i, 0, std::ptr::null(), std::ptr::null(), std::ptr::null(), ni, 1, 3, (-2i32) as u32, 8u32) };
    assert_eq!(s, 0);
    let out_i = download_i32(id_out_i, ni);
    for i in 0..ni {
        assert_eq!(out_i[i], input_i32[i].clamp(-2, 8));
    }

    free(id_in_i);
    free(id_out_i);
}

#[test]
fn functional_binary_gpu_test() {
    let Some(_gpu) = gpu() else { return };
    let a = vec![2.0f32, 3.0, 4.0, 5.0];
    let b = vec![3.0f32, 2.0, 0.5, 1.0];
    let n = a.len();
    let id_a = upload(&a);
    let id_b = upload(&b);
    let id_out = hc4j_gpu_alloc(n);

    // pow
    let s = unsafe {
        dispatch_pow_f32(
            id_a, id_b, id_out, 0,
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            n, 1,
        )
    };
    assert_eq!(s, 0);
    let out = download(id_out, n);
    for i in 0..n {
        assert!((out[i] - a[i].powf(b[i])).abs() < 1e-4);
    }

    // maximum f32 (dtype 1)
    let s = unsafe {
        dispatch_maximum(
            id_a, id_b, id_out, 0,
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            n, 1, 1,
        )
    };
    assert_eq!(s, 0);
    let out = download(id_out, n);
    for i in 0..n {
        assert_eq!(out[i], a[i].max(b[i]));
    }

    // minimum f32 (dtype 1)
    let s = unsafe {
        dispatch_minimum(
            id_a, id_b, id_out, 0,
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            n, 1, 1,
        )
    };
    assert_eq!(s, 0);
    let out = download(id_out, n);
    for i in 0..n {
        assert_eq!(out[i], a[i].min(b[i]));
    }

    free(id_a);
    free(id_b);
    free(id_out);
}

#[test]
fn compare_and_where_gpu_test() {
    let Some(_gpu) = gpu() else { return };
    let a = vec![1.0f32, 5.0, 3.0, 7.0];
    let b = vec![2.0f32, 5.0, 1.0, 9.0];
    let n = a.len();
    let id_a = upload(&a);
    let id_b = upload(&b);
    let id_mask = hc4j_gpu_alloc(n);

    // eq (cmp_op 0)
    let s = unsafe {
        dispatch_compare(
            id_a, id_b, id_mask, 0,
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            n, 1, 1, 0,
        )
    };
    assert_eq!(s, 0);
    let mask = download_i32(id_mask, n);
    assert_eq!(mask, vec![0, 1, 0, 0]);

    // gt (cmp_op 2)
    let s = unsafe {
        dispatch_compare(
            id_a, id_b, id_mask, 0,
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            n, 1, 1, 2,
        )
    };
    assert_eq!(s, 0);
    let mask = download_i32(id_mask, n);
    assert_eq!(mask, vec![0, 0, 1, 0]);

    // where: cond_mask ? x : y
    let x = vec![10.0f32, 20.0, 30.0, 40.0];
    let y = vec![-10.0f32, -20.0, -30.0, -40.0];
    let id_x = upload(&x);
    let id_y = upload(&y);
    let id_res = hc4j_gpu_alloc(n);

    // cond_dtype = 0 (i32), val_dtype = 1 (f32)
    let s = unsafe {
        dispatch_where(
            id_mask, id_x, id_y, id_res, 0,
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            n, 1, 0, 1,
        )
    };
    assert_eq!(s, 0);
    let res = download(id_res, n);
    // mask is [0, 0, 1, 0] from gt: index 2 should have x[2]=30.0, others y[i]
    assert_eq!(res, vec![-10.0f32, -20.0, 30.0, -40.0]);

    free(id_a);
    free(id_b);
    free(id_mask);
    free(id_x);
    free(id_y);
    free(id_res);
}

#[test]
fn cast_gpu_test() {
    let Some(_gpu) = gpu() else { return };
    let f_data = vec![-2.9f32, -0.1, 0.0, 3.4, 7.8];
    let n = f_data.len();
    let id_f = upload(&f_data);
    let id_i = hc4j_gpu_alloc(n);

    // cast f32 (dtype 1) -> i32 (dtype 0)
    let s = unsafe { dispatch_cast(id_f, id_i, n as u64, 1, 0) };
    assert_eq!(s, 0);
    let got_i = download_i32(id_i, n);
    for i in 0..n {
        assert_eq!(got_i[i], f_data[i] as i32);
    }

    // cast back i32 -> f32
    let id_f_back = hc4j_gpu_alloc(n);
    let s2 = unsafe { dispatch_cast(id_i, id_f_back, n as u64, 0, 1) };
    assert_eq!(s2, 0);
    let got_f = download(id_f_back, n);
    for i in 0..n {
        assert_eq!(got_f[i], got_i[i] as f32);
    }

    free(id_f);
    free(id_i);
    free(id_f_back);
}

#[test]
fn axis_reduce_and_argmax_gpu_test() {
    let Some(_gpu) = gpu() else { return };
    // Tensor shape [2, 3, 4], total 24
    let data: Vec<f32> = (0..24).map(|x| (x + 1) as f32).collect();
    let id_in = upload(&data);

    // Reduce along axis 1: outer = 2, axis_dim = 3, inner = 4.
    // out shape is [2, 4], length 8.
    let id_out = hc4j_gpu_alloc(8);

    // Sum (op 0)
    let s = unsafe { dispatch_reduce_axis_f32(id_in, id_out, 2, 3, 4, 0) };
    assert_eq!(s, 0);
    let out = download(id_out, 8);
    for o in 0..2 {
        for inn in 0..4 {
            let mut sum = 0.0f32;
            for a in 0..3 {
                sum += data[o * 12 + a * 4 + inn];
            }
            assert_eq!(out[o * 4 + inn], sum);
        }
    }

    // Prod (op 4) along axis 1 for smaller numbers:
    let small_data = vec![
        1.0f32, 2.0, 3.0, 4.0,
        2.0,    1.0, 2.0, 1.0,
        3.0,    2.0, 1.0, 2.0,
    ]; // shape [1, 3, 4] -> reduce axis 1 -> [1, 4]
    let id_small = upload(&small_data);
    let id_prod_out = hc4j_gpu_alloc(4);
    let s = unsafe { dispatch_reduce_axis_f32(id_small, id_prod_out, 1, 3, 4, 4) };
    assert_eq!(s, 0);
    let prod_res = download(id_prod_out, 4);
    assert_eq!(prod_res, vec![6.0f32, 4.0, 6.0, 8.0]);

    // Argmax along axis 1 on small_data:
    // col 0: values are [1, 2, 3] -> argmax = 2
    // col 1: values are [2, 1, 2] -> argmax = 0 (first max)
    // col 2: values are [3, 2, 1] -> argmax = 0
    // col 3: values are [4, 1, 2] -> argmax = 0
    let id_argmax_out = hc4j_gpu_alloc(4);
    let s = unsafe { dispatch_argmax_axis(id_small, id_argmax_out, 1, 3, 4, 1) };
    assert_eq!(s, 0);
    let argmax_res = download_i32(id_argmax_out, 4);
    assert_eq!(argmax_res, vec![2, 0, 0, 0]);

    free(id_in);
    free(id_out);
    free(id_small);
    free(id_prod_out);
    free(id_argmax_out);
}

#[test]
fn f32_to_f16_cast_round_trip() {
    let Some(_gpu) = gpu() else { return };
    let n = 1003usize; // Odd length to test padding & non-aligned byte boundaries
    let host: Vec<f32> = (0..n)
        .map(|i| {
            let v = (i as f32 - 500.0) * 0.05;
            if i % 10 == 0 { 0.0 } else { v }
        })
        .collect();

    let id_f32 = upload(&host);
    let bytes_f16 = (n * 2) as u64;
    let id_f16 = hc4j_gpu_alloc_bytes(bytes_f16, 1);
    assert_ne!(id_f16, 0);

    assert_eq!(dispatch_cast_f32_to_f16(id_f32, id_f16, n as u64), 0);

    // Verify byte download preserves exact byte length:
    let mut f16_bytes = vec![0u8; n * 2];
    assert_eq!(
        unsafe { hc4j_gpu_download_bytes(id_f16, f16_bytes.as_mut_ptr(), n * 2) },
        0
    );

    // Cast back to f32 on GPU:
    let id_back = hc4j_gpu_alloc(n);
    assert_eq!(dispatch_cast_f16_to_f32(id_f16, id_back, n as u64), 0);

    let got = download(id_back, n);
    for i in 0..n {
        let diff = (got[i] - host[i]).abs();
        let tol = 1e-2 * host[i].abs().max(1.0);
        assert!(diff <= tol, "Mismatch at {i}: expected {}, got {}", host[i], got[i]);
    }

    free(id_f32);
    free(id_f16);
    free(id_back);
}

#[test]
fn mixed_precision_matmul_f32_f16() {
    let Some(_gpu) = gpu() else { return };

    // Case 1: M = 1 Decode GEMV (trans_b = 1)
    {
        let (m, n, k) = (1u32, 32u32, 64u32);
        let a_data = noise((m * k) as usize, 42);
        let b_data = noise((n * k) as usize, 43);

        let id_a = upload(&a_data);
        let id_b_f32 = upload(&b_data);
        let id_b_f16 = hc4j_gpu_alloc_bytes((n * k * 2) as u64, 1);
        assert_eq!(
            dispatch_cast_f32_to_f16(id_b_f32, id_b_f16, (n * k) as u64),
            0
        );

        let id_out = hc4j_gpu_alloc((m * n) as usize);
        assert_eq!(
            dispatch_matmul_f32_f16(id_a, id_b_f16, id_out, m, n, k, FLAG_TRANS_B),
            0
        );

        let got = download(id_out, (m * n) as usize);
        for col in 0..n as usize {
            let mut expected = 0.0f64;
            for p in 0..k as usize {
                expected += (a_data[p] as f64) * (b_data[col * (k as usize) + p] as f64);
            }
            let diff = ((got[col] as f64) - expected).abs();
            assert!(diff <= 2e-2, "Decode GEMV mismatch at {col}: expected {expected}, got {}", got[col]);
        }

        free(id_a);
        free(id_b_f32);
        free(id_b_f16);
        free(id_out);
    }

    // Case 2: M = 17, N = 35, K = 64 GEMM (both trans_b = 0 and trans_b = 1)
    {
        let (m, n, k) = (17u32, 35u32, 64u32);
        let a_data = noise((m * k) as usize, 101);

        for flags in [0u32, FLAG_TRANS_B] {
            let trans_b = flags != 0;
            let b_data = noise((n * k) as usize, 202);

            let id_a = upload(&a_data);
            let id_b_f32 = upload(&b_data);
            let id_b_f16 = hc4j_gpu_alloc_bytes((n * k * 2) as u64, 1);
            assert_eq!(
                dispatch_cast_f32_to_f16(id_b_f32, id_b_f16, (n * k) as u64),
                0
            );

            let id_out = hc4j_gpu_alloc((m * n) as usize);
            assert_eq!(
                dispatch_matmul_f32_f16(id_a, id_b_f16, id_out, m, n, k, flags),
                0
            );

            let got = download(id_out, (m * n) as usize);
            for r in 0..m as usize {
                for c in 0..n as usize {
                    let mut expected = 0.0f64;
                    for p in 0..k as usize {
                        let b_val = if trans_b {
                            b_data[c * (k as usize) + p]
                        } else {
                            b_data[p * (n as usize) + c]
                        };
                        expected += (a_data[r * (k as usize) + p] as f64) * (b_val as f64);
                    }
                    let idx = r * (n as usize) + c;
                    let diff = ((got[idx] as f64) - expected).abs();
                    assert!(
                        diff <= 5e-2,
                        "GEMM flags={flags} mismatch at ({r},{c}): expected {expected}, got {}",
                        got[idx]
                    );
                }
            }

            free(id_a);
            free(id_b_f32);
            free(id_b_f16);
            free(id_out);
        }
    }
}

#[test]
fn embedding_lookup_f32_and_f16() {
    let Some(_gpu) = gpu() else { return };
    let (vocab, hidden, tokens) = (16u32, 32u32, 5u32);
    let table_data = noise((vocab * hidden) as usize, 77);
    let indices: Vec<i32> = vec![0, 15, 3, -1, 20]; // 2 valid, 1 middle, 2 out-of-bounds

    let id_table_f32 = upload(&table_data);
    let id_indices = hc4j_gpu_alloc(tokens as usize);
    assert_eq!(
        unsafe { hc4j_gpu_write(id_indices, indices.as_ptr().cast::<f32>(), tokens as usize) },
        0
    );

    // Test f32 table
    let id_out_f32 = hc4j_gpu_alloc((tokens * hidden) as usize);
    assert_eq!(
        dispatch_embedding(
            id_table_f32,
            id_indices,
            id_out_f32,
            vocab,
            hidden,
            tokens,
            0
        ),
        0
    );
    let got_f32 = download(id_out_f32, (tokens * hidden) as usize);
    for t in 0..tokens as usize {
        let row = indices[t];
        for c in 0..hidden as usize {
            let val = got_f32[t * (hidden as usize) + c];
            if row < 0 || row >= vocab as i32 {
                assert!(val.is_nan(), "Expected NaN for out-of-bounds row {row}");
            } else {
                let want = table_data[(row as usize) * (hidden as usize) + c];
                assert_eq!(val, want);
            }
        }
    }

    // Test f16 table
    let id_table_f16 = hc4j_gpu_alloc_bytes((vocab * hidden * 2) as u64, 1);
    assert_eq!(
        dispatch_cast_f32_to_f16(id_table_f32, id_table_f16, (vocab * hidden) as u64),
        0
    );
    let id_out_f16 = hc4j_gpu_alloc((tokens * hidden) as usize);
    assert_eq!(
        dispatch_embedding(
            id_table_f16,
            id_indices,
            id_out_f16,
            vocab,
            hidden,
            tokens,
            1
        ),
        0
    );
    let got_f16 = download(id_out_f16, (tokens * hidden) as usize);
    for t in 0..tokens as usize {
        let row = indices[t];
        for c in 0..hidden as usize {
            let val = got_f16[t * (hidden as usize) + c];
            if row < 0 || row >= vocab as i32 {
                assert!(val.is_nan(), "Expected NaN for out-of-bounds row {row}");
            } else {
                let want = table_data[(row as usize) * (hidden as usize) + c];
                let diff = (val - want).abs();
                assert!(diff <= 1e-2, "Embedding f16 mismatch at ({t},{c}): expected {want}, got {val}");
            }
        }
    }

    free(id_table_f32);
    free(id_table_f16);
    free(id_indices);
    free(id_out_f32);
    free(id_out_f16);
}

#[test]
fn rope_neox_half_split() {
    let Some(_gpu) = gpu() else { return };
    let (batch, seq_len, num_heads, head_dim) = (2u32, 4u32, 3u32, 16u32);
    let total = (batch * seq_len * num_heads * head_dim) as usize;
    let input = noise(total, 999);
    let theta = 10000.0f32;

    for (pos_offset, in_place) in [(0u32, false), (7u32, false), (0u32, true), (5u32, true)] {
        let id_in = upload(&input);
        let id_out = if in_place {
            id_in
        } else {
            hc4j_gpu_alloc(total)
        };

        assert_eq!(
            dispatch_rope_f32(
                id_in,
                id_out,
                batch,
                seq_len,
                num_heads,
                head_dim,
                pos_offset,
                theta.to_bits(),
            ),
            0
        );

        let got = download(id_out, total);
        let half = (head_dim / 2) as usize;

        for b in 0..batch as usize {
            for s in 0..seq_len as usize {
                for h in 0..num_heads as usize {
                    let base = ((b * (seq_len as usize) + s) * (num_heads as usize) + h) * (head_dim as usize);
                    let pos = (pos_offset as usize + s) as f64;
                    for d in 0..half {
                        let freq = (-(theta as f64).ln() * (2.0 * (d as f64)) / (head_dim as f64)).exp();
                        let angle = pos * freq;
                        let c = angle.cos() as f32;
                        let sn = angle.sin() as f32;

                        let x0 = input[base + d];
                        let x1 = input[base + d + half];
                        let exp0 = x0 * c - x1 * sn;
                        let exp1 = x0 * sn + x1 * c;

                        let diff0 = (got[base + d] - exp0).abs();
                        let diff1 = (got[base + d + half] - exp1).abs();
                        assert!(
                            diff0 <= 1e-4,
                            "RoPE mismatch at first half ({b},{s},{h},{d}): expected {exp0}, got {}",
                            got[base + d]
                        );
                        assert!(
                            diff1 <= 1e-4,
                            "RoPE mismatch at second half ({b},{s},{h},{d}): expected {exp1}, got {}",
                            got[base + d + half]
                        );
                    }
                }
            }
        }

        if in_place {
            free(id_in);
        } else {
            free(id_in);
            free(id_out);
        }
    }
}

#[test]
fn kv_cache_append_prefill_and_decode() {
    let Some(_gpu) = gpu() else { return };
    let (num_kv_heads, max_seq_len, head_dim) = (2u32, 6u32, 4u32);
    let cache_elems = (num_kv_heads * max_seq_len * head_dim) as usize;
    let init_sentinel = -999.0f32;
    let cache_init = vec![init_sentinel; cache_elems];
    let id_cache = upload(&cache_init);

    // Prefill step: seq_len = 3, pos_offset = 0
    let prefill_seq = 3u32;
    let prefill_src: Vec<f32> = (0..(prefill_seq * num_kv_heads * head_dim) as usize)
        .map(|i| (i as f32) + 1.0)
        .collect();
    let id_prefill = upload(&prefill_src);

    assert_eq!(
        dispatch_kv_cache_append_f32(id_prefill, id_cache, num_kv_heads, max_seq_len, head_dim, prefill_seq, 0),
        0
    );

    // Decode step: seq_len = 1, pos_offset = 3
    let decode_seq = 1u32;
    let decode_src: Vec<f32> = (0..(decode_seq * num_kv_heads * head_dim) as usize)
        .map(|i| 100.0 + (i as f32))
        .collect();
    let id_decode = upload(&decode_src);

    assert_eq!(
        dispatch_kv_cache_append_f32(id_decode, id_cache, num_kv_heads, max_seq_len, head_dim, decode_seq, 3),
        0
    );

    // Out-of-bounds and aliasing guards
    assert_ne!(
        dispatch_kv_cache_append_f32(id_decode, id_cache, num_kv_heads, max_seq_len, head_dim, decode_seq, 6),
        0
    );
    assert_ne!(
        dispatch_kv_cache_append_f32(id_cache, id_cache, num_kv_heads, max_seq_len, head_dim, decode_seq, 0),
        0
    );

    let got = download(id_cache, cache_elems);
    for h in 0..num_kv_heads as usize {
        for pos in 0..max_seq_len as usize {
            for d in 0..head_dim as usize {
                let cache_idx = (h * (max_seq_len as usize) + pos) * (head_dim as usize) + d;
                let expected = if pos < 3 {
                    let src_idx = (pos * (num_kv_heads as usize) + h) * (head_dim as usize) + d;
                    prefill_src[src_idx]
                } else if pos == 3 {
                    let src_idx = h * (head_dim as usize) + d;
                    decode_src[src_idx]
                } else {
                    init_sentinel
                };
                assert_eq!(
                    got[cache_idx], expected,
                    "KV cache mismatch at (h={h}, pos={pos}, d={d})"
                );
            }
        }
    }

    free(id_prefill);
    free(id_decode);
    free(id_cache);
}

#[test]
fn bounded_chunked_and_consecutive_uploads_match_exact_readback() {
    let Some(_gpu) = gpu() else { return };

    // 1. Single 48 MiB tensor (> 16 MiB SINGLE_SHOT_UPLOAD) exercises 3x 16 MiB chunked upload + tail drain.
    let big_elems = (48 << 20) / 4;
    let big_host: Vec<f32> = (0..big_elems).map(|i| ((i % 251) as f32) * 0.125 - 4.0).collect();
    let big_id = upload(&big_host);
    let big_got = download(big_id, big_elems);
    assert_eq!(big_got, big_host, "48 MiB chunked upload readback mismatch");
    free(big_id);

    // 2. 12 consecutive 8 MiB single-shot uploads (96 MiB total) trigger pending_upload_bytes >= 32 MiB drains.
    let chunk_elems = (8 << 20) / 4;
    let mut ids = Vec::with_capacity(12);
    for t in 0..12usize {
        let host: Vec<f32> = (0..chunk_elems)
            .map(|i| ((i + t * 17) % 127) as f32 * 0.25 + (t as f32))
            .collect();
        let id = upload(&host);
        ids.push((id, host));
    }
    for (t, (id, expected)) in ids.into_iter().enumerate() {
        let got = download(id, chunk_elems);
        assert_eq!(got, expected, "8 MiB consecutive upload #{t} readback mismatch");
        free(id);
    }
}

#[test]
fn vec4_f16_gemv_and_llm_shapes_match_cpu() {
    let Some(_gpu) = gpu() else { return };

    // Exercises: k % 8 != 0 fallback (66), and Qwen2.5-1.5B MLP/proj LLM shapes (1536 x 8960 & 8960 x 1536)
    for (n, k) in [(17u32, 66u32), (8960u32, 1536u32), (1536u32, 8960u32)] {
        // Exact binary fractions in FP16 so quantization error is zero
        let a_data: Vec<f32> = (0..k as usize).map(|i| ((i % 13) as f32) * 0.03125 - 0.1875).collect();
        let b_data: Vec<f32> = (0..(n as usize) * (k as usize))
            .map(|i| (((i * 7 + 3) % 15) as f32) * 0.03125 - 0.21875)
            .collect();

        let id_a = upload(&a_data);
        let id_b_f32 = upload(&b_data);
        let id_b_f16 = hc4j_gpu_alloc_bytes((u64::from(n) * u64::from(k) * 2 + 3) & !3, 1);
        assert_eq!(
            dispatch_cast_f32_to_f16(id_b_f32, id_b_f16, u64::from(n) * u64::from(k)),
            0
        );

        let id_out = hc4j_gpu_alloc(n as usize);
        assert_eq!(
            dispatch_matmul_f32_f16(id_a, id_b_f16, id_out, 1, n, k, FLAG_TRANS_B),
            0
        );

        let got = download(id_out, n as usize);
        for (row, &got_val) in got.iter().enumerate() {
            let base = row * (k as usize);
            let mut expected = 0.0f64;
            for p in 0..k as usize {
                expected += (a_data[p] as f64) * (b_data[base + p] as f64);
            }
            let diff = ((got_val as f64) - expected).abs();
            assert!(
                diff <= 1e-2,
                "f16 GEMV (n={n}, k={k}) mismatch at row {row}: expected {expected}, got {got_val}"
            );
        }

        free(id_a);
        free(id_b_f32);
        free(id_b_f16);
        free(id_out);
    }
}

#[test]
fn register_tiled_f16_prefill_gemm_matches_cpu() {
    let Some(_gpu) = gpu() else { return };

    // Exercises:
    // - (39, 128, 64): non-multiple of 64 m (exact Qwen Prefill S=39 shape, hits TILE_64)
    // - (131, 256, 128): non-multiple of 128 m (hits TILE_128 on discrete, TILE_64 on iGPU)
    for (m, n, k) in [(39u32, 128u32, 64u32), (131u32, 256u32, 128u32)] {
        // Exact binary fractions in FP16 so quantization error is zero
        let a_data: Vec<f32> = (0..(m as usize) * (k as usize))
            .map(|i| ((i % 13) as f32) * 0.03125 - 0.1875)
            .collect();
        let b_data: Vec<f32> = (0..(n as usize) * (k as usize))
            .map(|i| (((i * 7 + 3) % 15) as f32) * 0.03125 - 0.21875)
            .collect();

        let id_a = upload(&a_data);
        let id_b_f32 = upload(&b_data);
        let id_b_f16 = hc4j_gpu_alloc_bytes((u64::from(n) * u64::from(k) * 2 + 3) & !3, 1);
        assert_eq!(
            dispatch_cast_f32_to_f16(id_b_f32, id_b_f16, u64::from(n) * u64::from(k)),
            0
        );

        let id_out = hc4j_gpu_alloc((m as usize) * (n as usize));
        assert_eq!(
            dispatch_matmul_f32_f16(id_a, id_b_f16, id_out, m, n, k, FLAG_TRANS_B),
            0
        );

        let got = download(id_out, (m as usize) * (n as usize));
        for row in 0..m as usize {
            for col in 0..n as usize {
                let mut expected = 0.0f64;
                for p in 0..k as usize {
                    expected += (a_data[row * (k as usize) + p] as f64)
                        * (b_data[col * (k as usize) + p] as f64);
                }
                let got_val = got[row * (n as usize) + col];
                let diff = ((got_val as f64) - expected).abs();
                assert!(
                    diff <= 2e-2,
                    "register-tiled f16 prefill GEMM (m={m}, n={n}, k={k}) mismatch at ({row},{col}): expected {expected}, got {got_val}"
                );
            }
        }

        free(id_a);
        free(id_b_f32);
        free(id_b_f16);
        free(id_out);
    }
}

#[test]
fn gqa_decode_attn_mha_and_gqa_match_f64_reference() {
    let Some(_gpu) = gpu() else { return };

    // Case 1: GQA with total_len < max_seq_len (max_seq_len=512, total_len=41, head_dim=128, H=12, KV_H=2)
    // Case 2: MHA with total_len > 256 (multi-tile Pass 2: max_seq_len=300, total_len=270, head_dim=64, H=4, KV_H=4)
    for (num_heads, num_kv_heads, max_seq_len, total_len, head_dim) in [
        (12u32, 2u32, 512u32, 41u32, 128u32),
        (4u32, 4u32, 300u32, 270u32, 64u32),
    ] {
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let q_len = (num_heads * head_dim) as usize;
        let kv_len = (num_kv_heads * max_seq_len * head_dim) as usize;

        let q_data: Vec<f32> = (0..q_len).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let k_data: Vec<f32> = (0..kv_len).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
        let v_data: Vec<f32> = (0..kv_len).map(|i| ((i % 29) as f32 - 14.0) * 0.07).collect();

        let id_q = upload(&q_data);
        let id_k = upload(&k_data);
        let id_v = upload(&v_data);
        let id_out = hc4j_gpu_alloc(q_len);

        assert_eq!(
            dispatch_gqa_decode_attn_f32(
                id_q,
                id_k,
                id_v,
                id_out,
                num_heads,
                num_kv_heads,
                max_seq_len,
                total_len,
                head_dim,
                scale.to_bits(),
            ),
            0
        );

        // Bounds & aliasing validation guards
        assert_ne!(
            dispatch_gqa_decode_attn_f32(
                id_q,
                id_k,
                id_v,
                id_out,
                num_heads,
                num_kv_heads,
                max_seq_len,
                max_seq_len + 1,
                head_dim,
                scale.to_bits(),
            ),
            0
        );
        assert_ne!(
            dispatch_gqa_decode_attn_f32(
                id_q,
                id_k,
                id_v,
                id_q,
                num_heads,
                num_kv_heads,
                max_seq_len,
                total_len,
                head_dim,
                scale.to_bits(),
            ),
            0
        );

        let got = download(id_out, q_len);
        let group_size = (num_heads / num_kv_heads) as usize;
        for h in 0..num_heads as usize {
            let kv_h = h / group_size;
            let mut scores = Vec::with_capacity(total_len as usize);
            let mut m_h = f64::NEG_INFINITY;
            for t in 0..total_len as usize {
                let k_base = (kv_h * (max_seq_len as usize) + t) * (head_dim as usize);
                let mut dot = 0.0f64;
                for d in 0..head_dim as usize {
                    dot += (q_data[h * (head_dim as usize) + d] as f64) * (k_data[k_base + d] as f64);
                }
                let s = dot * (scale as f64);
                if s > m_h {
                    m_h = s;
                }
                scores.push(s);
            }
            let mut l_h = 0.0f64;
            let mut weights = Vec::with_capacity(total_len as usize);
            for s in scores {
                let w = (s - m_h).exp();
                l_h += w;
                weights.push(w);
            }
            for d in 0..head_dim as usize {
                let mut acc = 0.0f64;
                for (t, &w) in weights.iter().enumerate() {
                    let v_idx = (kv_h * (max_seq_len as usize) + t) * (head_dim as usize) + d;
                    acc += (w / l_h) * (v_data[v_idx] as f64);
                }
                let idx = h * (head_dim as usize) + d;
                let diff = ((got[idx] as f64) - acc).abs();
                assert!(
                    diff <= 1e-4,
                    "GQA decode mismatch (H={num_heads}, KV_H={num_kv_heads}, T={total_len}, D={head_dim}) at ({h},{d}): expected {acc}, got {}",
                    got[idx]
                );
            }
        }

        free(id_q);
        free(id_k);
        free(id_v);
        free(id_out);
    }
}

#[test]
fn quantized_kernels_gpu_parity_all_4_formats() {
    use crate::kernels::quant::dispatch::{
        run_dequantize_f32, run_embedding_quant, run_matmul_f32_quant, run_matmul_f32_quant_portable,
    };
    use crate::kernels::quant::{QuantType, dequantize_row_cpu, quantize_row_cpu};

    let Some(_gpu) = gpu() else { return };

    for qtype in [QuantType::Q4_0, QuantType::Q8_0, QuantType::Q4_K, QuantType::Q6_K] {
        let code = qtype as u32;

        // 1. GPU dequantize_f32 parity against CPU reference
        let num_elems = 1024usize;
        let src_deq: Vec<f32> = (0..num_elems)
            .map(|i| ((i as f32 * 0.173).sin() + (i as f32 * 0.041).cos()) * 1.8)
            .collect();
        let q_bytes = quantize_row_cpu(qtype, &src_deq).unwrap();
        let mut cpu_deq = vec![0.0f32; num_elems];
        dequantize_row_cpu(qtype, &q_bytes, &mut cpu_deq).unwrap();

        let id_q = crate::memory::alloc_bytes(q_bytes.len() as u64, false).unwrap();
        crate::memory::write_bytes(id_q, &q_bytes).unwrap();
        let id_out = hc4j_gpu_alloc(num_elems);
        run_dequantize_f32(id_q, id_out, num_elems as u64, code).unwrap();
        let gpu_deq = download(id_out, num_elems);

        let max_deq_err = cpu_deq
            .iter()
            .zip(&gpu_deq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_deq_err <= 1e-5,
            "{qtype:?} dequantize_f32 max error {max_deq_err} > 1e-5"
        );
        // Aliasing guard
        assert!(run_dequantize_f32(id_q, id_q, num_elems as u64, code).is_err());
        free(id_q);
        free(id_out);

        // 2. Decode GEMV (M=1, N=65, K=512) — test BOTH default (subgroup if available) AND forced portable!
        let n_dec = 65u32;
        let k_dim = 512u32;
        let b_src: Vec<f32> = (0..(n_dec * k_dim) as usize)
            .map(|i| (((i * 13) % 97) as f32 - 48.0) * 0.025)
            .collect();
        let b_bytes = quantize_row_cpu(qtype, &b_src).unwrap();
        let mut b_deq = vec![0.0f32; (n_dec * k_dim) as usize];
        dequantize_row_cpu(qtype, &b_bytes, &mut b_deq).unwrap();

        let a_dec: Vec<f32> = (0..k_dim as usize)
            .map(|i| ((i as f32 * 0.11).cos()) * 0.9)
            .collect();

        let id_a_dec = upload(&a_dec);
        let id_b = crate::memory::alloc_bytes(b_bytes.len() as u64, false).unwrap();
        crate::memory::write_bytes(id_b, &b_bytes).unwrap();
        let id_out_dec = hc4j_gpu_alloc(n_dec as usize);

        run_matmul_f32_quant(id_a_dec, id_b, id_out_dec, 1, n_dec, k_dim, code).unwrap();
        let got_dec = download(id_out_dec, n_dec as usize);

        run_matmul_f32_quant_portable(id_a_dec, id_b, id_out_dec, 1, n_dec, k_dim, code).unwrap();
        let got_dec_portable = download(id_out_dec, n_dec as usize);

        let mut max_gemv_err = 0.0f64;
        let mut max_gemv_port_err = 0.0f64;
        for row in 0..n_dec as usize {
            let mut ref_dot = 0.0f64;
            for col in 0..k_dim as usize {
                ref_dot += (a_dec[col] as f64) * (b_deq[row * k_dim as usize + col] as f64);
            }
            max_gemv_err = max_gemv_err.max((got_dec[row] as f64 - ref_dot).abs());
            max_gemv_port_err = max_gemv_port_err.max((got_dec_portable[row] as f64 - ref_dot).abs());
        }
        assert!(
            max_gemv_err <= 1e-3,
            "{qtype:?} Decode GEMV max error {max_gemv_err} > 1e-3"
        );
        assert!(
            max_gemv_port_err <= 1e-3,
            "{qtype:?} Portable Decode GEMV max error {max_gemv_port_err} > 1e-3"
        );

        free(id_a_dec);
        free(id_out_dec);

        // 3. Prefill GEMM (M=19, N=37, K=512)
        let m_pre = 19u32;
        let n_pre = 37u32;
        let a_pre: Vec<f32> = (0..(m_pre * k_dim) as usize)
            .map(|i| (((i * 7) % 53) as f32 - 26.0) * 0.03)
            .collect();
        let id_a_pre = upload(&a_pre);
        let id_out_pre = hc4j_gpu_alloc((m_pre * n_pre) as usize);

        run_matmul_f32_quant(id_a_pre, id_b, id_out_pre, m_pre, n_pre, k_dim, code).unwrap();
        let got_pre = download(id_out_pre, (m_pre * n_pre) as usize);

        let mut max_gemm_err = 0.0f64;
        for r in 0..m_pre as usize {
            for c in 0..n_pre as usize {
                let mut ref_dot = 0.0f64;
                for kk in 0..k_dim as usize {
                    ref_dot += (a_pre[r * k_dim as usize + kk] as f64) * (b_deq[c * k_dim as usize + kk] as f64);
                }
                let got_val = got_pre[r * n_pre as usize + c] as f64;
                max_gemm_err = max_gemm_err.max((got_val - ref_dot).abs());
            }
        }
        assert!(
            max_gemm_err <= 2e-2,
            "{qtype:?} Prefill GEMM max error {max_gemm_err} > 2e-2"
        );
        free(id_a_pre);
        free(id_b);
        free(id_out_pre);

        // 4. Quantized Embedding Gather (vocab=16, hidden=256, tokens=[0, 7, 15, -1, 16])
        let vocab = 16u32;
        let hidden = 256u32;
        let table_src: Vec<f32> = (0..(vocab * hidden) as usize)
            .map(|i| ((i as f32 * 0.07).sin()) * 1.5)
            .collect();
        let table_bytes = quantize_row_cpu(qtype, &table_src).unwrap();
        let mut table_deq = vec![0.0f32; (vocab * hidden) as usize];
        dequantize_row_cpu(qtype, &table_bytes, &mut table_deq).unwrap();

        let tokens = [0i32, 7, 15, -1, 16];
        let id_table = crate::memory::alloc_bytes(table_bytes.len() as u64, false).unwrap();
        crate::memory::write_bytes(id_table, &table_bytes).unwrap();
        let id_toks = crate::memory::alloc_bytes((tokens.len() * 4) as u64, false).unwrap();
        crate::memory::write_bytes(id_toks, bytemuck::cast_slice(&tokens)).unwrap();
        let id_emb_out = hc4j_gpu_alloc(tokens.len() * hidden as usize);

        run_embedding_quant(id_table, id_toks, id_emb_out, vocab, hidden, tokens.len() as u32, code).unwrap();
        let got_emb = download(id_emb_out, tokens.len() * hidden as usize);

        for (t_idx, &tok) in tokens.iter().enumerate() {
            let row_slice = &got_emb[t_idx * hidden as usize..(t_idx + 1) * hidden as usize];
            if tok < 0 || tok >= vocab as i32 {
                assert!(
                    row_slice.iter().all(|v| v.is_nan()),
                    "{qtype:?} OOB token {tok} must produce NaN"
                );
            } else {
                let ref_row = &table_deq[tok as usize * hidden as usize..(tok as usize + 1) * hidden as usize];
                let max_emb_err = row_slice
                    .iter()
                    .zip(ref_row)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_emb_err <= 1e-5,
                    "{qtype:?} embedding token {tok} max error {max_emb_err} > 1e-5"
                );
            }
        }
        free(id_table);
        free(id_toks);
        free(id_emb_out);
    }
}

#[test]
fn rope_neox_and_interleaved_match_f64_reference() {
    use crate::kernels::nn::rope::run_rope_f32_with_mode;

    let Some(_gpu) = gpu() else { return };
    let (batch, seq_len, num_heads, head_dim) = (2u32, 3u32, 4u32, 8u32);
    let pos_offset = 5u32;
    let theta = 100_000.0f32;
    let n = (batch * seq_len * num_heads * head_dim) as usize;
    let src: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() * 1.5).collect();

    for interleaved in [false, true] {
        let id_in = upload(&src);
        let id_out = hc4j_gpu_alloc(n);
        run_rope_f32_with_mode(
            id_in,
            id_out,
            batch,
            seq_len,
            num_heads,
            head_dim,
            pos_offset,
            theta.to_bits(),
            interleaved,
        )
        .unwrap();
        let got = download(id_out, n);

        let half = (head_dim / 2) as usize;
        for b in 0..batch as usize {
            for s in 0..seq_len as usize {
                let pos = (pos_offset as usize + s) as f64;
                for h in 0..num_heads as usize {
                    let base = ((b * seq_len as usize + s) * num_heads as usize + h) * head_dim as usize;
                    for d in 0..half {
                        let freq = (-((theta as f64).ln()) * (2 * d) as f64 / head_dim as f64).exp();
                        let angle = pos * freq;
                        let (sn, cs) = angle.sin_cos();
                        let (i0, i1) = if interleaved {
                            (base + 2 * d, base + 2 * d + 1)
                        } else {
                            (base + d, base + d + half)
                        };
                        let x0 = src[i0] as f64;
                        let x1 = src[i1] as f64;
                        let exp0 = x0 * cs - x1 * sn;
                        let exp1 = x0 * sn + x1 * cs;
                        assert!(
                            (got[i0] as f64 - exp0).abs() <= 1e-4,
                            "interleaved={interleaved} idx0={i0} got={} exp={exp0}",
                            got[i0]
                        );
                        assert!(
                            (got[i1] as f64 - exp1).abs() <= 1e-4,
                            "interleaved={interleaved} idx1={i1} got={} exp={exp1}",
                            got[i1]
                        );
                    }
                }
            }
        }
        free(id_in);
        free(id_out);
    }
}

#[test]
fn cast_same_dtype_copy_f32_and_i32_on_gpu() {
    let Some(_gpu) = gpu() else { return };

    // Non-multiple-of-4 length exercises both vec4 body and scalar tail.
    let f_in = vec![
        -3.5f32, 0.0, 1.25, -9.75, 42.125, -0.001, 17.0, 8.5, -1.0, 2.0, -3.0, 4.0, 5.5, -6.5, 7.25, -8.75, 9.5,
        -10.25, 11.125,
    ];
    let id_f_in = upload(&f_in);
    let id_f_out = hc4j_gpu_alloc(f_in.len());
    assert_eq!(unsafe { dispatch_cast(id_f_in, id_f_out, f_in.len() as u64, 1, 1) }, 0);
    assert_eq!(download(id_f_out, f_in.len()), f_in);
    free(id_f_in);
    free(id_f_out);

    let i_in = vec![
        -1000i32, 0, 42, -99, 123456, -777, 1, 2, -3, 4, 5, -6, 7, -8, 9, -10, 11, -12, 13,
    ];
    let id_i_in = upload_i32(&i_in);
    let id_i_out = hc4j_gpu_alloc(i_in.len());
    assert_eq!(unsafe { dispatch_cast(id_i_in, id_i_out, i_in.len() as u64, 0, 0) }, 0);
    assert_eq!(download_i32(id_i_out, i_in.len()), i_in);
    free(id_i_in);
    free(id_i_out);
}

#[test]
fn batched_matmul_multichunk_uniform_slots_do_not_overwrite() {
    use crate::kernels::linalg::batched::run_batched_matmul_with_chunk_cap;

    let Some(_gpu) = gpu() else { return };
    let (batch, m, k, n) = (5usize, 4usize, 8usize, 3usize);
    let mut a = Vec::with_capacity(batch * m * k);
    let mut b = Vec::with_capacity(batch * k * n);
    for z in 0..batch {
        for i in 0..(m * k) {
            a.push(((z + 1) as f32) * 0.25 + ((i % 7) as f32 - 3.0) * 0.1);
        }
        for i in 0..(k * n) {
            b.push(((z + 1) as f32) * 0.15 - ((i % 5) as f32 - 2.0) * 0.2);
        }
    }
    let id_a = upload(&a);
    let id_b = upload(&b);
    let id_out = hc4j_gpu_alloc(batch * m * n);

    let bshape = [batch as u32];
    let stride_a = [(m * k) as u32];
    let stride_b = [(k * n) as u32];
    // Cap Z chunks at 2 so batch_count=5 dispatches chunks [2, 2, 1] at offsets 0, 2, 4 in one stream call.
    run_batched_matmul_with_chunk_cap(
        id_a,
        id_b,
        id_out,
        m as u32,
        n as u32,
        k as u32,
        1,
        &bshape,
        &stride_a,
        &stride_b,
        0,
        2,
    )
    .unwrap();

    let got = download(id_out, batch * m * n);
    for z in 0..batch {
        for r in 0..m {
            for c in 0..n {
                let mut ref_sum = 0.0f64;
                for kk in 0..k {
                    ref_sum += (a[z * m * k + r * k + kk] as f64) * (b[z * k * n + kk * n + c] as f64);
                }
                let val = got[z * m * n + r * n + c] as f64;
                assert!(
                    (val - ref_sum).abs() <= 1e-4,
                    "batched chunk z={z} ({r},{c}): got {val}, expected {ref_sum}"
                );
            }
        }
    }
    free(id_a);
    free(id_b);
    free(id_out);
}

#[test]
fn flexible_subgroup_feature_selection_covers_nvidia_amd_and_intel() {
    use crate::engine::{EngineFeatures, SubgroupVariant};

    let nvidia = EngineFeatures {
        subgroups: true,
        shader_f16: true,
        subgroup_min_size: 32,
        subgroup_max_size: 32,
    };
    assert_eq!(nvidia.supports_fixed_subgroup(), Some(32));
    assert!(nvidia.supports_general_subgroups());
    assert_eq!(nvidia.gemv_subgroup_variant(), Some(SubgroupVariant::FixedWave(32)));

    let amd_w64 = EngineFeatures {
        subgroups: true,
        shader_f16: true,
        subgroup_min_size: 64,
        subgroup_max_size: 64,
    };
    assert_eq!(amd_w64.supports_fixed_subgroup(), Some(64));
    assert!(amd_w64.supports_general_subgroups());
    assert_eq!(amd_w64.gemv_subgroup_variant(), Some(SubgroupVariant::FixedWave(64)));

    let intel_var = EngineFeatures {
        subgroups: true,
        shader_f16: true,
        subgroup_min_size: 8,
        subgroup_max_size: 32,
    };
    assert_eq!(intel_var.supports_fixed_subgroup(), None);
    assert!(intel_var.supports_general_subgroups());
    assert_eq!(intel_var.gemv_subgroup_variant(), Some(SubgroupVariant::HybridWave(32)));

    let off = EngineFeatures {
        subgroups: false,
        shader_f16: false,
        subgroup_min_size: 16,
        subgroup_max_size: 16,
    };
    assert_eq!(off.supports_fixed_subgroup(), None);
    assert!(!off.supports_general_subgroups());
    assert_eq!(off.gemv_subgroup_variant(), None);
}

#[test]
fn quantized_large_gemv_and_tiled64_prefill_parity() {
    use crate::kernels::quant::dispatch::run_matmul_f32_quant;
    use crate::kernels::quant::{QuantType, dequantize_row_cpu, quantize_row_cpu};

    let Some(_gpu) = gpu() else { return };

    for qtype in [QuantType::Q4_0, QuantType::Q8_0, QuantType::Q4_K, QuantType::Q6_K] {
        let code = qtype as u32;
        // N = 128, K = 1024 Decode GEMV (even & odd multi-block alignment across 210B/34B/18B blocks)
        let (n_dec, k_dec) = (128u32, 1024u32);
        let b_src: Vec<f32> = (0..(n_dec * k_dec) as usize)
            .map(|i| (((i * 19 + 5) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let b_bytes = quantize_row_cpu(qtype, &b_src).unwrap();
        let mut b_deq = vec![0.0f32; (n_dec * k_dec) as usize];
        dequantize_row_cpu(qtype, &b_bytes, &mut b_deq).unwrap();
        let a_dec: Vec<f32> = (0..k_dec as usize)
            .map(|i| ((i as f32 * 0.073).sin()) * 0.65)
            .collect();

        let id_a_dec = upload(&a_dec);
        let id_b_dec = crate::memory::alloc_bytes(b_bytes.len() as u64, false).unwrap();
        crate::memory::write_bytes(id_b_dec, &b_bytes).unwrap();
        let id_out_dec = hc4j_gpu_alloc(n_dec as usize);
        run_matmul_f32_quant(id_a_dec, id_b_dec, id_out_dec, 1, n_dec, k_dec, code).unwrap();
        let got_dec = download(id_out_dec, n_dec as usize);
        for row in 0..n_dec as usize {
            let mut ref_dot = 0.0f64;
            for col in 0..k_dec as usize {
                ref_dot += (a_dec[col] as f64) * (b_deq[row * k_dec as usize + col] as f64);
            }
            let diff = (got_dec[row] as f64 - ref_dot).abs();
            assert!(
                diff <= 1e-3,
                "{qtype:?} N=128 K=1024 Decode GEMV mismatch row {row}: diff={diff}"
            );
        }
        free(id_a_dec);
        free(id_b_dec);
        free(id_out_dec);

        // Multi-tile ragged TILE_64 Prefill GEMM: M=67, N=130, K=512
        let (m_pre, n_pre, k_pre) = (67u32, 130u32, 512u32);
        let b_pre_src: Vec<f32> = (0..(n_pre * k_pre) as usize)
            .map(|i| (((i * 11 + 7) % 67) as f32 - 33.0) * 0.025)
            .collect();
        let b_pre_bytes = quantize_row_cpu(qtype, &b_pre_src).unwrap();
        let mut b_pre_deq = vec![0.0f32; (n_pre * k_pre) as usize];
        dequantize_row_cpu(qtype, &b_pre_bytes, &mut b_pre_deq).unwrap();
        let a_pre: Vec<f32> = (0..(m_pre * k_pre) as usize)
            .map(|i| (((i * 3) % 41) as f32 - 20.0) * 0.025)
            .collect();

        let id_a_pre = upload(&a_pre);
        let id_b_pre = crate::memory::alloc_bytes(b_pre_bytes.len() as u64, false).unwrap();
        crate::memory::write_bytes(id_b_pre, &b_pre_bytes).unwrap();
        let id_out_pre = hc4j_gpu_alloc((m_pre * n_pre) as usize);
        run_matmul_f32_quant(id_a_pre, id_b_pre, id_out_pre, m_pre, n_pre, k_pre, code).unwrap();
        let got_pre = download(id_out_pre, (m_pre * n_pre) as usize);
        for r in [0usize, 15, 63, 64, 66] {
            for c in [0usize, 31, 63, 64, 127, 129] {
                let mut ref_dot = 0.0f64;
                for kk in 0..k_pre as usize {
                    ref_dot += (a_pre[r * k_pre as usize + kk] as f64)
                        * (b_pre_deq[c * k_pre as usize + kk] as f64);
                }
                let diff = (got_pre[r * n_pre as usize + c] as f64 - ref_dot).abs();
                assert!(
                    diff <= 2e-2,
                    "{qtype:?} TILE_64 Prefill mismatch at ({r},{c}): diff={diff}"
                );
            }
        }
        free(id_a_pre);
        free(id_b_pre);
        free(id_out_pre);
    }
}

#[test]
fn kv_cache_f16_append_and_fused_gqa_decode_parity() {
    use crate::{DType, Nn, Tensor};
    let Some(_gpu) = gpu() else { return };

    for &head_dim in &[64usize, 288usize] {
        let num_heads = 4usize;
        let num_kv_heads = 2usize;
        let max_seq_len = 16usize;
        let prefill_len = 5usize;
        let total_len = prefill_len + 1;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let k_cache_f32 = Tensor::zeros(&[num_kv_heads, max_seq_len, head_dim], DType::F32).unwrap();
        let v_cache_f32 = Tensor::zeros(&[num_kv_heads, max_seq_len, head_dim], DType::F32).unwrap();
        let k_cache_f16 = Tensor::zeros(&[num_kv_heads, max_seq_len, head_dim], DType::F16).unwrap();
        let v_cache_f16 = Tensor::zeros(&[num_kv_heads, max_seq_len, head_dim], DType::F16).unwrap();

        let f32_kv_bytes = crate::memory::manager().unwrap().size_of(k_cache_f32.id()).unwrap()
            + crate::memory::manager().unwrap().size_of(v_cache_f32.id()).unwrap();
        let f16_kv_bytes = crate::memory::manager().unwrap().size_of(k_cache_f16.id()).unwrap()
            + crate::memory::manager().unwrap().size_of(v_cache_f16.id()).unwrap();
        assert_eq!(f16_kv_bytes * 2, f32_kv_bytes, "F16 KV cache must use exactly 50% VRAM of F32");

        let k_all: Vec<f32> = (0..total_len * num_kv_heads * head_dim)
            .map(|i| (((i * 13 + 5) % 89) as f32 - 44.0) * 0.04)
            .collect();
        let v_all: Vec<f32> = (0..total_len * num_kv_heads * head_dim)
            .map(|i| (((i * 7 + 11) % 79) as f32 - 39.0) * 0.04)
            .collect();

        let k_pre = Tensor::from_f32(&k_all[..prefill_len * num_kv_heads * head_dim], &[prefill_len, num_kv_heads, head_dim]).unwrap();
        let v_pre = Tensor::from_f32(&v_all[..prefill_len * num_kv_heads * head_dim], &[prefill_len, num_kv_heads, head_dim]).unwrap();
        let k_one = Tensor::from_f32(&k_all[prefill_len * num_kv_heads * head_dim..], &[1, num_kv_heads, head_dim]).unwrap();
        let v_one = Tensor::from_f32(&v_all[prefill_len * num_kv_heads * head_dim..], &[1, num_kv_heads, head_dim]).unwrap();

        Nn::kv_cache_append_f16(&k_cache_f16, &k_pre, 0).unwrap();
        Nn::kv_cache_append_f16(&v_cache_f16, &v_pre, 0).unwrap();
        Nn::kv_cache_append_f16(&k_cache_f16, &k_one, prefill_len as u32).unwrap();
        Nn::kv_cache_append_f16(&v_cache_f16, &v_one, prefill_len as u32).unwrap();

        // Check unpack slice parity
        let k_unpacked = Nn::kv_cache_unpack_f16(&k_cache_f16, 0, total_len as u32).unwrap();
        assert_eq!(k_unpacked.shape(), &[num_kv_heads, total_len, head_dim]);
        let k_unpacked_vec = k_unpacked.to_f32_vec().unwrap();
        for h in 0..num_kv_heads {
            for t in 0..total_len {
                for d in 0..head_dim {
                    let exp = k_all[(t * num_kv_heads + h) * head_dim + d];
                    let got = k_unpacked_vec[(h * total_len + t) * head_dim + d];
                    assert!((got - exp).abs() <= 2e-3, "unpack_f16 mismatch d={head_dim} h={h} t={t} d={d}: got={got} exp={exp}");
                }
            }
        }

        let q_vec: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| (((i * 19 + 3) % 61) as f32 - 30.0) * 0.05)
            .collect();
        let q = Tensor::from_f32(&q_vec, &[1, num_heads, head_dim]).unwrap();
        let out_f16 = Nn::fused_gqa_decode_attn_f16_kv(&q, &k_cache_f16, &v_cache_f16, total_len as u32, scale).unwrap();
        let got_out = out_f16.to_f32_vec().unwrap();

        let group = num_heads / num_kv_heads;
        let mut max_err = 0.0f64;
        for h in 0..num_heads {
            let kv_h = h / group;
            let mut scores = Vec::with_capacity(total_len);
            let mut m = f64::NEG_INFINITY;
            for t in 0..total_len {
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    let qv = q_vec[h * head_dim + d] as f64;
                    let kv = k_all[(t * num_kv_heads + kv_h) * head_dim + d] as f64;
                    dot += qv * kv;
                }
                let s = dot * (scale as f64);
                m = m.max(s);
                scores.push(s);
            }
            let exps: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            for d in 0..head_dim {
                let mut ref_d = 0.0f64;
                for t in 0..total_len {
                    let vv = v_all[(t * num_kv_heads + kv_h) * head_dim + d] as f64;
                    ref_d += (exps[t] / sum_e) * vv;
                }
                max_err = max_err.max((got_out[h * head_dim + d] as f64 - ref_d).abs());
            }
        }
        assert!(
            max_err <= 5e-3,
            "head_dim={head_dim} F16 KV decode parity failed: max_err={max_err}"
        );
    }
}

#[test]
fn quantized_multirow_gemv_and_two_stage_f16_prefill_parity() {
    use crate::kernels::quant::dispatch::{
        run_dequantize_f16, run_matmul_f32_quant, run_matmul_f32_quant_with_rows,
    };
    use crate::kernels::quant::{QuantType, dequantize_row_cpu, f16_bits_to_f32, f32_to_f16_bits, quantize_row_cpu};
    let Some(_gpu) = gpu() else { return };

    for qtype in [QuantType::Q4_0, QuantType::Q8_0, QuantType::Q4_K, QuantType::Q6_K] {
        let code = qtype as u32;

        // 1. Multi-row Decode GEMV across narrow (65), odd (131), and wide (512) shapes (including explicit N_ROWS=4)
        for &(n_dec, k_dec) in &[(65u32, 512u32), (131u32, 512u32), (512u32, 1024u32)] {
            let b_src: Vec<f32> = (0..(n_dec * k_dec) as usize)
                .map(|i| (((i * 19 + 3) % 79) as f32 - 39.0) * 0.02)
                .collect();
            let b_bytes = quantize_row_cpu(qtype, &b_src).unwrap();
            let mut b_deq = vec![0.0f32; (n_dec * k_dec) as usize];
            dequantize_row_cpu(qtype, &b_bytes, &mut b_deq).unwrap();
            let a_vec: Vec<f32> = (0..k_dec as usize)
                .map(|i| (((i * 7 + 1) % 31) as f32 - 15.0) * 0.03)
                .collect();

            let id_a = upload(&a_vec);
            let id_b = crate::memory::alloc_bytes(b_bytes.len() as u64, false).unwrap();
            crate::memory::write_bytes(id_b, &b_bytes).unwrap();
            let id_out = hc4j_gpu_alloc(n_dec as usize);

            // Auto dispatch (n_rows = 1, 2, 4 by N) AND explicit n_rows = 4 boundary test
            for &explicit_r4 in &[false, true] {
                if explicit_r4 {
                    run_matmul_f32_quant_with_rows(id_a, id_b, id_out, 1, n_dec, k_dec, code, false, 4).unwrap();
                } else {
                    run_matmul_f32_quant(id_a, id_b, id_out, 1, n_dec, k_dec, code).unwrap();
                }
                let got = download(id_out, n_dec as usize);
                let mut max_err = 0.0f64;
                for row in 0..n_dec as usize {
                    let mut ref_dot = 0.0f64;
                    for kk in 0..k_dec as usize {
                        ref_dot += (a_vec[kk] as f64) * (b_deq[row * k_dec as usize + kk] as f64);
                    }
                    max_err = max_err.max((got[row] as f64 - ref_dot).abs());
                }
                assert!(
                    max_err <= 1e-3,
                    "{qtype:?} multirow GEMV (N={n_dec}, K={k_dec}, explicit_r4={explicit_r4}) err {max_err} > 1e-3"
                );
            }
            free(id_a);
            free(id_b);
            free(id_out);
        }

        // 2. Coalesced GPU dequantize_f16 parity (against CPU dequant -> IEEE F16 round-trip)
        let numel = 8usize * 512;
        let deq_src: Vec<f32> = (0..numel)
            .map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.018)
            .collect();
        let q_bytes = quantize_row_cpu(qtype, &deq_src).unwrap();
        let mut cpu_deq = vec![0.0f32; numel];
        dequantize_row_cpu(qtype, &q_bytes, &mut cpu_deq).unwrap();

        let id_q = crate::memory::alloc_bytes(q_bytes.len() as u64, false).unwrap();
        crate::memory::write_bytes(id_q, &q_bytes).unwrap();
        let id_f16 = hc4j_gpu_alloc_bytes((numel * 2) as u64, 0);
        run_dequantize_f16(id_q, id_f16, numel as u64, code).unwrap();
        let mut got_f16_bytes = vec![0u8; numel * 2];
        assert_eq!(
            unsafe { hc4j_gpu_download_bytes(id_f16, got_f16_bytes.as_mut_ptr(), numel * 2) },
            0
        );
        for (i, chunk) in got_f16_bytes.as_chunks::<2>().0.iter().enumerate() {
            let got = f16_bits_to_f32(u16::from_le_bytes(*chunk));
            let exp = f16_bits_to_f32(f32_to_f16_bits(cpu_deq[i]));
            assert!(
                (got - exp).abs() <= 1e-3,
                "{qtype:?} dequantize_f16[{i}]: got={got} exp={exp}"
            );
        }
        free(id_q);
        free(id_f16);

        // 3. Two-stage Prefill GEMM across M=19 & M=64 and N=131 / N=128, K=512
        for &(m_pre, n_pre) in &[(19u32, 131u32), (64u32, 131u32), (64u32, 128u32)] {
            let k_pre = 512u32;
            let b_pre_src: Vec<f32> = (0..(n_pre * k_pre) as usize)
                .map(|i| (((i * 23 + 7) % 61) as f32 - 30.0) * 0.02)
                .collect();
            let b_pre_bytes = quantize_row_cpu(qtype, &b_pre_src).unwrap();
            let mut b_pre_deq = vec![0.0f32; (n_pre * k_pre) as usize];
            dequantize_row_cpu(qtype, &b_pre_bytes, &mut b_pre_deq).unwrap();
            let a_pre: Vec<f32> = (0..(m_pre * k_pre) as usize)
                .map(|i| (((i * 5) % 37) as f32 - 18.0) * 0.025)
                .collect();

            let id_a_pre = upload(&a_pre);
            let id_b_pre = crate::memory::alloc_bytes(b_pre_bytes.len() as u64, false).unwrap();
            crate::memory::write_bytes(id_b_pre, &b_pre_bytes).unwrap();
            let id_out_pre = hc4j_gpu_alloc((m_pre * n_pre) as usize);
            run_matmul_f32_quant(id_a_pre, id_b_pre, id_out_pre, m_pre, n_pre, k_pre, code).unwrap();
            let got_pre = download(id_out_pre, (m_pre * n_pre) as usize);

            let mut max_err = 0.0f64;
            for r in 0..m_pre as usize {
                for c in 0..n_pre as usize {
                    let mut ref_dot = 0.0f64;
                    for kk in 0..k_pre as usize {
                        ref_dot += (a_pre[r * k_pre as usize + kk] as f64)
                            * (b_pre_deq[c * k_pre as usize + kk] as f64);
                    }
                    max_err = max_err.max((got_pre[r * n_pre as usize + c] as f64 - ref_dot).abs());
                }
            }
            assert!(
                max_err <= 2e-2,
                "{qtype:?} two-stage Prefill (M={m_pre}, N={n_pre}) err {max_err} > 2e-2"
            );
            free(id_a_pre);
            free(id_b_pre);
            free(id_out_pre);
        }
    }
}

#[test]
fn flash_prefill_attn_gpu_parity() {
    use crate::{DType, Nn, Tensor};
    let Some(_gpu) = gpu() else { return };

    let num_heads = 6usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize;
    let max_seq_len = 24usize;
    let pos_offset = 5usize;
    let seq_len = 7usize;
    let total_len = pos_offset + seq_len;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let gqa_ratio = num_heads / num_kv_heads;

    let k_past: Vec<f32> = (0..pos_offset * num_kv_heads * head_dim)
        .map(|i| ((i as f32 * 0.13).sin()) * 0.45)
        .collect();
    let v_past: Vec<f32> = (0..pos_offset * num_kv_heads * head_dim)
        .map(|i| ((i as f32 * 0.17 + 0.4).cos()) * 0.5)
        .collect();
    let k_new: Vec<f32> = (0..seq_len * num_kv_heads * head_dim)
        .map(|i| ((i as f32 * 0.19 - 0.2).cos()) * 0.48)
        .collect();
    let v_new: Vec<f32> = (0..seq_len * num_kv_heads * head_dim)
        .map(|i| ((i as f32 * 0.11 + 0.8).sin()) * 0.42)
        .collect();
    let q_data: Vec<f32> = (0..seq_len * num_heads * head_dim)
        .map(|i| ((i as f32 * 0.23 + 0.1).sin()) * 0.6)
        .collect();

    let q = Tensor::from_f32(&q_data, &[seq_len, num_heads, head_dim]).unwrap();
    let k_past_t = Tensor::from_f32(&k_past, &[pos_offset, num_kv_heads, head_dim]).unwrap();
    let v_past_t = Tensor::from_f32(&v_past, &[pos_offset, num_kv_heads, head_dim]).unwrap();
    let k_new_t = Tensor::from_f32(&k_new, &[seq_len, num_kv_heads, head_dim]).unwrap();
    let v_new_t = Tensor::from_f32(&v_new, &[seq_len, num_kv_heads, head_dim]).unwrap();

    let mut k_all = Vec::with_capacity(total_len * num_kv_heads * head_dim);
    k_all.extend_from_slice(&k_past);
    k_all.extend_from_slice(&k_new);
    let mut v_all = Vec::with_capacity(total_len * num_kv_heads * head_dim);
    v_all.extend_from_slice(&v_past);
    v_all.extend_from_slice(&v_new);

    for &kv_dtype in &[DType::F32, DType::F16] {
        let k_cache = Tensor::zeros(&[num_kv_heads, max_seq_len, head_dim], kv_dtype).unwrap();
        let v_cache = Tensor::zeros(&[num_kv_heads, max_seq_len, head_dim], kv_dtype).unwrap();
        match kv_dtype {
            DType::F32 => {
                Nn::kv_cache_append(&k_cache, &k_past_t, 0).unwrap();
                Nn::kv_cache_append(&v_cache, &v_past_t, 0).unwrap();
                Nn::kv_cache_append(&k_cache, &k_new_t, pos_offset as u32).unwrap();
                Nn::kv_cache_append(&v_cache, &v_new_t, pos_offset as u32).unwrap();
            }
            DType::F16 => {
                Nn::kv_cache_append_f16(&k_cache, &k_past_t, 0).unwrap();
                Nn::kv_cache_append_f16(&v_cache, &v_past_t, 0).unwrap();
                Nn::kv_cache_append_f16(&k_cache, &k_new_t, pos_offset as u32).unwrap();
                Nn::kv_cache_append_f16(&v_cache, &v_new_t, pos_offset as u32).unwrap();
            }
            DType::I32 => unreachable!(),
        }

        for &(win, softcap) in &[(0u32, 0.0f32), (4u32, 30.0f32)] {
            let out = Nn::flash_prefill_attn(
                &q,
                &k_cache,
                &v_cache,
                total_len as u32,
                pos_offset as u32,
                scale,
                win,
                softcap,
            )
            .unwrap();
            let got = out.to_f32_vec().unwrap();

            let mut max_err = 0.0f64;
            for s in 0..seq_len {
                let q_pos = pos_offset + s;
                let t_end = total_len.min(q_pos + 1);
                let t_start = if win > 0 && q_pos + 1 > win as usize {
                    (q_pos + 1) - win as usize
                } else {
                    0
                };
                for h in 0..num_heads {
                    let kv_h = h / gqa_ratio;
                    let mut scores = Vec::with_capacity(t_end - t_start);
                    let mut max_s = f64::NEG_INFINITY;
                    for t in t_start..t_end {
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            let qv = q_data[(s * num_heads + h) * head_dim + d] as f64;
                            let kv = k_all[(t * num_kv_heads + kv_h) * head_dim + d] as f64;
                            dot += qv * kv;
                        }
                        let mut sc = dot * (scale as f64);
                        if softcap > 0.0 {
                            let cap = softcap as f64;
                            sc = cap * (sc / cap).tanh();
                        }
                        max_s = max_s.max(sc);
                        scores.push(sc);
                    }
                    let exps: Vec<f64> = scores.iter().map(|&v| (v - max_s).exp()).collect();
                    let sum_e: f64 = exps.iter().sum();
                    for d in 0..head_dim {
                        let mut ref_d = 0.0f64;
                        for (idx_t, t) in (t_start..t_end).enumerate() {
                            let vv = v_all[(t * num_kv_heads + kv_h) * head_dim + d] as f64;
                            ref_d += (exps[idx_t] / sum_e) * vv;
                        }
                        let g = got[(s * num_heads + h) * head_dim + d] as f64;
                        max_err = max_err.max((g - ref_d).abs());
                    }
                }
            }
            let tol = if kv_dtype == DType::F16 { 5e-3 } else { 1e-4 };
            assert!(
                max_err <= tol,
                "flash_prefill_attn kv={kv_dtype:?} win={win} cap={softcap}: max_err={max_err} > {tol}"
            );
        }
    }
}

#[test]
fn fused_gated_act_mul_and_residual_rms_norm_gpu_parity() {
    use crate::{Nn, Tensor};
    let Some(_gpu) = gpu() else { return };

    // 1. SwiGLU & GeGLU (paired AND split concatenated [gate; up])
    let rows = 5usize;
    let inter = 137usize;
    let gate_data: Vec<f32> = (0..rows * inter)
        .map(|i| ((i as f32 * 0.17).sin()) * 4.5)
        .collect();
    let up_data: Vec<f32> = (0..rows * inter)
        .map(|i| ((i as f32 * 0.29 - 0.5).cos()) * 2.0)
        .collect();
    let mut gate_up_data = Vec::with_capacity(rows * 2 * inter);
    for r in 0..rows {
        gate_up_data.extend_from_slice(&gate_data[r * inter..(r + 1) * inter]);
        gate_up_data.extend_from_slice(&up_data[r * inter..(r + 1) * inter]);
    }

    let gate_t = Tensor::from_f32(&gate_data, &[rows, inter]).unwrap();
    let up_t = Tensor::from_f32(&up_data, &[rows, inter]).unwrap();
    let gu_t = Tensor::from_f32(&gate_up_data, &[rows, 2 * inter]).unwrap();

    for &use_geglu in &[false, true] {
        let out_pair = Nn::gated_act_mul(&gate_t, &up_t, use_geglu).unwrap().to_f32_vec().unwrap();
        let out_split = Nn::gated_act_mul_split(&gu_t, use_geglu).unwrap().to_f32_vec().unwrap();
        for i in 0..rows * inter {
            let g = gate_data[i] as f64;
            let u = up_data[i] as f64;
            let act = if use_geglu {
                let c = 0.7978845608028654 * (g + 0.044715 * g * g * g);
                0.5 * g * (1.0 + c.clamp(-10.0, 10.0).tanh())
            } else {
                g / (1.0 + (-g).exp())
            };
            let expected = act * u;
            assert!(
                (out_pair[i] as f64 - expected).abs() <= 1e-5,
                "gated_act_mul geglu={use_geglu} mismatch at {i}: got={} exp={expected}",
                out_pair[i]
            );
            assert!(
                (out_split[i] as f64 - expected).abs() <= 1e-5,
                "gated_act_mul_split geglu={use_geglu} mismatch at {i}: got={} exp={expected}",
                out_split[i]
            );
        }
    }

    // 2. split_qkv parity
    let (q_dim, kv_dim) = (192usize, 64usize);
    let qkv_cols = q_dim + 2 * kv_dim;
    let qkv_data: Vec<f32> = (0..rows * qkv_cols).map(|i| (i as f32) * 0.01 - 1.2).collect();
    let qkv_t = Tensor::from_f32(&qkv_data, &[rows, qkv_cols]).unwrap();
    let (qt, kt, vt) = Nn::split_qkv(&qkv_t, q_dim, kv_dim).unwrap();
    let (qv, kv, vv) = (qt.to_f32_vec().unwrap(), kt.to_f32_vec().unwrap(), vt.to_f32_vec().unwrap());
    for r in 0..rows {
        let base = r * qkv_cols;
        assert_eq!(&qv[r * q_dim..(r + 1) * q_dim], &qkv_data[base..base + q_dim]);
        assert_eq!(&kv[r * kv_dim..(r + 1) * kv_dim], &qkv_data[base + q_dim..base + q_dim + kv_dim]);
        assert_eq!(&vv[r * kv_dim..(r + 1) * kv_dim], &qkv_data[base + q_dim + kv_dim..base + qkv_cols]);
    }

    // 3. residual_rms_norm (affine & plain, verifying in-place x update AND normalized output)
    let cols = 192usize;
    let eps = 1e-5f32;
    let x_init: Vec<f32> = (0..rows * cols).map(|i| ((i as f32 * 0.13).sin()) * 1.4).collect();
    let res_data: Vec<f32> = (0..rows * cols).map(|i| ((i as f32 * 0.21 + 0.3).cos()) * 0.7).collect();
    let gamma_data: Vec<f32> = (0..cols).map(|c| 0.5 + (c as f32) * 0.005).collect();
    let gamma_t = Tensor::from_f32(&gamma_data, &[cols]).unwrap();
    let res_t = Tensor::from_f32(&res_data, &[rows, cols]).unwrap();

    for &affine in &[true, false] {
        let x_t = Tensor::from_f32(&x_init, &[rows, cols]).unwrap();
        let norm_t = Nn::residual_rms_norm(
            &x_t,
            &res_t,
            if affine { Some(&gamma_t) } else { None },
            eps,
        )
        .unwrap();
        let x_updated = x_t.to_f32_vec().unwrap();
        let norm_got = norm_t.to_f32_vec().unwrap();

        for r in 0..rows {
            let mut sum_sq = 0.0f64;
            let mut row_upd = vec![0.0f64; cols];
            for (c, slot) in row_upd.iter_mut().enumerate().take(cols) {
                let idx = r * cols + c;
                let u = (x_init[idx] as f64) + (res_data[idx] as f64);
                *slot = u;
                sum_sq += u * u;
                assert!(
                    (x_updated[idx] as f64 - u).abs() <= 1e-5,
                    "residual_rms_norm in-place x[{idx}] mismatch"
                );
            }
            let inv_rms = 1.0 / ((sum_sq / (cols as f64)) + (eps as f64)).sqrt();
            for (c, &u) in row_upd.iter().enumerate() {
                let idx = r * cols + c;
                let expected = u * inv_rms * if affine { gamma_data[c] as f64 } else { 1.0 };
                assert!(
                    (norm_got[idx] as f64 - expected).abs() <= 1e-5,
                    "residual_rms_norm out[{idx}] (affine={affine}) err > 1e-5"
                );
            }
        }
    }
}

