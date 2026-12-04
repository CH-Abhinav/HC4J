//! Comprehensive end-to-end GPU tests for `hc4x-llm`:
//! 1. Llama 3 GGUF (Q4_K + Q6_K mixed quant, interleaved RoPE, gpt2 BPE) vs f64 reference
//! 2. Qwen3 GGUF (Q4_K + Q6_K + per-head QK-RMSNorm + QKV biases) vs f64 reference
//! 3. Dense Gemma GGUF & HF Safetensors (embed scale, 4-norm, GeGLU, sliding window,
//!    attention & final softcap, HF +1 norm offset parity) vs f64 reference
//! 4. Hardware-counter proof: 4-byte greedy D2H argmax + zero steady-state VRAM leak
//! 5. Live Auto-Morphing (T4 Prefill != CPU_IN_PLACE) + 2-rank Collective Split-KV Decode parity
//! 6. Live smoke check against local `tools/models/smollm2-135m` & `tools/models/qwen2.5-0.5b` (if present)

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hc4rs::io::gguf::{GgufValue, GgufWriter};
use hc4rs::{
    Collective, DType, DeviceProfileC, DeviceRole, Engine, HOST_CPU_RANK, HostCpuProfile, LinkInfo, QuantType,
    RolePlan, ShardAllocation, SplitKvAssignment, TRANSPORT_HOST_STAGED,
};
use hc4x_llm::{
    ChatMessage, ChatRole, GenerationConfig, LlmRunner, Model, ModelArch, ModelConfig,
    SafetensorsWriter, SamplerConfig, StreamDecoder,
};

const VOCAB: usize = 64;
const HIDDEN: usize = 256;
const INTER: usize = 256;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const EPS: f32 = 1e-5;

// ============================================================================
// Deterministic f16 & GGML Q4_K / Q6_K block packers & independent f64 decoders
// ============================================================================

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0 {
        return sign;
    }
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        return sign;
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x03ff) as i32;
    if exp == 0 {
        if frac == 0 {
            return sign * 0.0;
        }
        return sign * (frac as f64) * 2.0f64.powi(-24);
    }
    if exp == 31 {
        return if frac == 0 { sign * f64::INFINITY } else { f64::NAN };
    }
    sign * (1.0 + (frac as f64) / 1024.0) * 2.0f64.powi(exp - 15)
}

/// Packs exact valid GGML `Q4_K` bytes (144 B per 256-element block) from deterministic seed
/// and returns both `(encoded_bytes, exact_f64_matrix)`.
fn make_deterministic_q4_k(rows: usize, cols: usize, seed: u64) -> (Vec<u8>, Vec<f64>) {
    assert!(cols.is_multiple_of(256));
    let blocks_per_row = cols / 256;
    let total_blocks = rows * blocks_per_row;
    let mut bytes = Vec::with_capacity(total_blocks * 144);
    let mut f64_out = vec![0.0f64; rows * cols];
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng >> 32
    };

    for r in 0..rows {
        for b in 0..blocks_per_row {
            let d_bits = f32_to_f16_bits(0.015 + ((next_u() % 10) as f32) * 0.002);
            let dmin_bits = f32_to_f16_bits(0.01 + ((next_u() % 5) as f32) * 0.002);
            let d = f16_bits_to_f64(d_bits);
            let dmin = f16_bits_to_f64(dmin_bits);

            bytes.extend_from_slice(&d_bits.to_le_bytes());
            bytes.extend_from_slice(&dmin_bits.to_le_bytes());

            // 8 sub-blocks: keep scales and mins < 16 cleanly so 6-bit packed format matches both representations.
            let mut sc = [0u8; 8];
            let mut mn = [0u8; 8];
            for j in 0..8 {
                sc[j] = ((next_u() % 7) + 1) as u8;
                mn[j] = (next_u() % 4) as u8;
            }
            let mut packed_scales = [0u8; 12];
            packed_scales[..4].copy_from_slice(&sc[..4]);
            packed_scales[4..8].copy_from_slice(&mn[..4]);
            for j in 4..8 {
                packed_scales[j + 4] = (sc[j] & 0x0F) | ((mn[j] & 0x0F) << 4);
            }
            bytes.extend_from_slice(&packed_scales);

            let base_idx = r * cols + b * 256;
            for chunk in 0..4 {
                let mut qs = [0u8; 32];
                for l in 0..32 {
                    let lo = (next_u() % 16) as u8;
                    let hi = (next_u() % 16) as u8;
                    qs[l] = lo | (hi << 4);
                    let sb_lo = chunk * 2;
                    let sb_hi = chunk * 2 + 1;
                    f64_out[base_idx + chunk * 64 + l] =
                        d * (sc[sb_lo] as f64) * (lo as f64) - dmin * (mn[sb_lo] as f64);
                    f64_out[base_idx + chunk * 64 + 32 + l] =
                        d * (sc[sb_hi] as f64) * (hi as f64) - dmin * (mn[sb_hi] as f64);
                }
                bytes.extend_from_slice(&qs);
            }
        }
    }
    (bytes, f64_out)
}

/// Packs exact valid GGML `Q6_K` bytes (210 B per 256-element block) from deterministic seed
/// and returns `(encoded_bytes, exact_f64_matrix)`.
fn make_deterministic_q6_k(rows: usize, cols: usize, seed: u64) -> (Vec<u8>, Vec<f64>) {
    assert!(cols.is_multiple_of(256));
    let blocks_per_row = cols / 256;
    let total_blocks = rows * blocks_per_row;
    let mut bytes = Vec::with_capacity(total_blocks * 210);
    let mut f64_out = vec![0.0f64; rows * cols];
    let mut rng = seed ^ 0xA076_1D64_78BD_642F;
    let mut next_u = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        rng >> 32
    };

    for r in 0..rows {
        for b in 0..blocks_per_row {
            let mut ql = [0u8; 128];
            let mut qh = [0u8; 64];
            let mut scales = [0i8; 16];
            for item in &mut ql {
                *item = (next_u() & 0xFF) as u8;
            }
            for item in &mut qh {
                *item = (next_u() & 0xFF) as u8;
            }
            for s in &mut scales {
                *s = ((next_u() % 9) as i8) - 4;
            }
            let d_bits = f32_to_f16_bits(0.012 + ((next_u() % 8) as f32) * 0.002);
            let d = f16_bits_to_f64(d_bits);

            bytes.extend_from_slice(&ql);
            bytes.extend_from_slice(&qh);
            for &s in &scales {
                bytes.push(s as u8);
            }
            bytes.extend_from_slice(&d_bits.to_le_bytes());

            let base_idx = r * cols + b * 256;
            for half in 0..2 {
                let ql_off = half * 64;
                let qh_off = half * 32;
                let sc_off = half * 8;
                let out_off = base_idx + half * 128;
                for l in 0..32 {
                    let is = l / 16;
                    let qh_byte = qh[qh_off + l];
                    let ql0 = ql[ql_off + l];
                    let ql1 = ql[ql_off + l + 32];

                    let q1 = ((ql0 & 0x0F) | ((qh_byte & 0x03) << 4)) as i32 - 32;
                    let q2 = ((ql1 & 0x0F) | (((qh_byte >> 2) & 0x03) << 4)) as i32 - 32;
                    let q3 = (((ql0 >> 4) & 0x0F) | (((qh_byte >> 4) & 0x03) << 4)) as i32 - 32;
                    let q4 = (((ql1 >> 4) & 0x0F) | (((qh_byte >> 6) & 0x03) << 4)) as i32 - 32;

                    f64_out[out_off + l] = d * (scales[sc_off + is] as f64) * (q1 as f64);
                    f64_out[out_off + l + 32] = d * (scales[sc_off + is + 2] as f64) * (q2 as f64);
                    f64_out[out_off + l + 64] = d * (scales[sc_off + is + 4] as f64) * (q3 as f64);
                    f64_out[out_off + l + 96] = d * (scales[sc_off + is + 6] as f64) * (q4 as f64);
                }
            }
        }
    }
    (bytes, f64_out)
}

fn make_deterministic_vec_f32(len: usize, base: f32, step: f32, seed: u64) -> (Vec<f32>, Vec<f64>) {
    let mut f32_out = Vec::with_capacity(len);
    let mut f64_out = Vec::with_capacity(len);
    let mut rng = seed ^ 0x517cc1b727220a95;
    for i in 0..len {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let frac = ((rng >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
        let v = base + frac * step + ((i % 7) as f32) * 0.003;
        f32_out.push(v);
        f64_out.push(v as f64);
    }
    (f32_out, f64_out)
}

// ============================================================================
// Pure-Rust independent f64 Transformer reference engine
// ============================================================================

struct RefLayer<'a> {
    attn_norm: &'a [f64],
    post_attn_norm: Option<&'a [f64]>,
    q_proj: &'a [f64],
    k_proj: &'a [f64],
    v_proj: &'a [f64],
    o_proj: &'a [f64],
    q_bias: Option<&'a [f64]>,
    k_bias: Option<&'a [f64]>,
    v_bias: Option<&'a [f64]>,
    q_norm: Option<&'a [f64]>,
    k_norm: Option<&'a [f64]>,
    ffn_norm: &'a [f64],
    post_ffn_norm: Option<&'a [f64]>,
    gate_proj: &'a [f64],
    up_proj: &'a [f64],
    down_proj: &'a [f64],
}

fn ref_rms_norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let cols = w.len();
    let rows = x.len() / cols;
    let mut out = vec![0.0f64; x.len()];
    for r in 0..rows {
        let off = r * cols;
        let ss: f64 = x[off..off + cols].iter().map(|v| v * v).sum::<f64>() / (cols as f64);
        let inv = 1.0 / (ss + eps).sqrt();
        for c in 0..cols {
            out[off + c] = x[off + c] * inv * w[c];
        }
    }
    out
}

fn ref_linear(x: &[f64], w: &[f64], bias: Option<&[f64]>, rows: usize, in_c: usize, out_c: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * out_c];
    for r in 0..rows {
        let x_row = &x[r * in_c..(r + 1) * in_c];
        for o in 0..out_c {
            let w_row = &w[o * in_c..(o + 1) * in_c];
            let mut sum = 0.0f64;
            for c in 0..in_c {
                sum += x_row[c] * w_row[c];
            }
            if let Some(b) = bias {
                sum += b[o];
            }
            out[r * out_c + o] = sum;
        }
    }
    out
}

fn ref_rope(x: &mut [f64], seq_len: usize, num_heads: usize, head_dim: usize, pos_offset: usize, theta: f64, interleaved: bool) {
    let half = head_dim / 2;
    for s in 0..seq_len {
        let pos = (pos_offset + s) as f64;
        for h in 0..num_heads {
            let base = (s * num_heads + h) * head_dim;
            for d in 0..half {
                let freq = pos / theta.powf((2 * d) as f64 / head_dim as f64);
                let cos = freq.cos();
                let sin = freq.sin();
                let (i0, i1) = if interleaved {
                    (base + 2 * d, base + 2 * d + 1)
                } else {
                    (base + d, base + d + half)
                };
                let x0 = x[i0];
                let x1 = x[i1];
                x[i0] = x0 * cos - x1 * sin;
                x[i1] = x0 * sin + x1 * cos;
            }
        }
    }
}

fn ref_gelu(v: f64) -> f64 {
    0.5 * v * (1.0 + ((2.0f64 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v)).tanh())
}

fn ref_silu(v: f64) -> f64 {
    v / (1.0 + (-v).exp())
}

#[allow(clippy::too_many_arguments)]
fn ref_transformer_forward_all(
    cfg: &ModelConfig,
    token_embd: &[f64],
    output_norm: &[f64],
    lm_head: &[f64],
    layers: &[RefLayer<'_>],
    tokens: &[u32],
) -> Vec<Vec<f64>> {
    let total = tokens.len();
    let mut k_cache = vec![vec![0.0f64; total * KV_HEADS * HEAD_DIM]; LAYERS];
    let mut v_cache = vec![vec![0.0f64; total * KV_HEADS * HEAD_DIM]; LAYERS];
    let mut all_logits = Vec::with_capacity(total);
    let eps = cfg.rms_norm_eps as f64;
    let q_dim = HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;
    let gqa = HEADS / KV_HEADS;
    let scale = 1.0 / (HEAD_DIM as f64).sqrt();

    for (pos, &tok) in tokens.iter().enumerate() {
        let mut x: Vec<f64> = token_embd[(tok as usize) * HIDDEN..(tok as usize + 1) * HIDDEN].to_vec();
        for v in &mut x {
            *v *= cfg.embed_scale as f64;
        }

        for l in 0..LAYERS {
            let lw = &layers[l];
            let residual = x.clone();
            let h = ref_rms_norm(&residual, lw.attn_norm, eps);
            let mut q = ref_linear(&h, lw.q_proj, lw.q_bias, 1, HIDDEN, q_dim);
            let mut k = ref_linear(&h, lw.k_proj, lw.k_bias, 1, HIDDEN, kv_dim);
            let v = ref_linear(&h, lw.v_proj, lw.v_bias, 1, HIDDEN, kv_dim);

            if let Some(qn) = lw.q_norm {
                q = ref_rms_norm(&q, qn, eps);
            }
            if let Some(kn) = lw.k_norm {
                k = ref_rms_norm(&k, kn, eps);
            }

            let theta = cfg.layer_rope_theta(l) as f64;
            ref_rope(&mut q, 1, HEADS, HEAD_DIM, pos, theta, cfg.rope_interleaved);
            ref_rope(&mut k, 1, KV_HEADS, HEAD_DIM, pos, theta, cfg.rope_interleaved);

            k_cache[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
            v_cache[l][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);

            let start_k = if cfg.is_sliding_layer(l)
                && let Some(win) = cfg.sliding_window
                && pos >= win
            {
                pos + 1 - win
            } else {
                0
            };

            let mut attn_out = vec![0.0f64; q_dim];
            for head in 0..HEADS {
                let kv_h = head / gqa;
                let q_vec = &q[head * HEAD_DIM..(head + 1) * HEAD_DIM];
                let mut scores = Vec::with_capacity(pos + 1 - start_k);
                let mut max_s = f64::NEG_INFINITY;
                for t in start_k..=pos {
                    let k_off = t * kv_dim + kv_h * HEAD_DIM;
                    let mut dot = 0.0f64;
                    for d in 0..HEAD_DIM {
                        dot += q_vec[d] * k_cache[l][k_off + d];
                    }
                    let mut s = dot * scale;
                    if let Some(cap) = cfg.attn_logit_softcap
                        && cap > 0.0
                    {
                        let c = cap as f64;
                        s = c * (s / c).tanh();
                    }
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut exps = Vec::with_capacity(scores.len());
                let mut sum_exp = 0.0f64;
                for s in scores {
                    let e = (s - max_s).exp();
                    sum_exp += e;
                    exps.push(e);
                }
                for (idx, t) in (start_k..=pos).enumerate() {
                    let p = exps[idx] / sum_exp;
                    let v_off = t * kv_dim + kv_h * HEAD_DIM;
                    for d in 0..HEAD_DIM {
                        attn_out[head * HEAD_DIM + d] += p * v_cache[l][v_off + d];
                    }
                }
            }

            let mut o_out = ref_linear(&attn_out, lw.o_proj, None, 1, q_dim, HIDDEN);
            if let Some(pan) = lw.post_attn_norm {
                o_out = ref_rms_norm(&o_out, pan, eps);
            }
            let mut h_mid = vec![0.0f64; HIDDEN];
            for i in 0..HIDDEN {
                h_mid[i] = residual[i] + o_out[i];
            }

            let ffn_in = ref_rms_norm(&h_mid, lw.ffn_norm, eps);
            let gate = ref_linear(&ffn_in, lw.gate_proj, None, 1, HIDDEN, INTER);
            let up = ref_linear(&ffn_in, lw.up_proj, None, 1, HIDDEN, INTER);
            let mut gated = vec![0.0f64; INTER];
            for i in 0..INTER {
                let g = if cfg.use_geglu { ref_gelu(gate[i]) } else { ref_silu(gate[i]) };
                gated[i] = g * up[i];
            }
            let mut down = ref_linear(&gated, lw.down_proj, None, 1, INTER, HIDDEN);
            if let Some(pfn) = lw.post_ffn_norm {
                down = ref_rms_norm(&down, pfn, eps);
            }
            for i in 0..HIDDEN {
                x[i] = h_mid[i] + down[i];
            }
        }

        let norm_out = ref_rms_norm(&x, output_norm, eps);
        let mut logits = ref_linear(&norm_out, lm_head, None, 1, HIDDEN, VOCAB);
        if let Some(cap) = cfg.final_logit_softcap
            && cap > 0.0
        {
            let c = cap as f64;
            for v in &mut logits {
                *v = c * (*v / c).tanh();
            }
        }
        all_logits.push(logits);
    }

    all_logits
}

fn write_simple_gpt2_gguf_tokenizer(writer: &mut GgufWriter) {
    let mut vocab: Vec<GgufValue> = (0..VOCAB)
        .map(|i| {
            if i == 0 {
                GgufValue::String("<|endoftext|>".into())
            } else if i == 1 {
                GgufValue::String("<|begin_of_text|>".into())
            } else {
                GgufValue::String(format!("t{i}"))
            }
        })
        .collect();
    // Ensure ASCII chars exist for simple prompt encoding
    vocab[2] = GgufValue::String("a".into());
    vocab[3] = GgufValue::String("b".into());
    vocab[4] = GgufValue::String("c".into());
    vocab[5] = GgufValue::String("d".into());

    writer.set_metadata("tokenizer.ggml.model", GgufValue::String("gpt2".into()));
    writer.set_metadata("tokenizer.ggml.tokens", GgufValue::Array(vocab));
    writer.set_metadata("tokenizer.ggml.merges", GgufValue::Array(vec![]));
    writer.set_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(1));
    writer.set_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(0));
}

fn write_simple_hf_tokenizer(path: &Path) {
    let mut vocab = BTreeMap::new();
    vocab.insert("<bos>".into(), 0usize);
    vocab.insert("<eos>".into(), 1);
    for i in 2..VOCAB {
        vocab.insert(format!("t{i}"), i);
    }
    let json = format!(
        r#"{{
            "added_tokens": [
                {{"id": 0, "content": "<bos>", "special": true}},
                {{"id": 1, "content": "<eos>", "special": true}}
            ],
            "model": {{
                "vocab": {},
                "merges": []
            }}
        }}"#,
        serde_vocab_json(&vocab)
    );
    fs::write(path, json).unwrap();
}

fn serde_vocab_json(vocab: &BTreeMap<String, usize>) -> String {
    let mut s = String::from("{");
    for (idx, (k, v)) in vocab.iter().enumerate() {
        if idx > 0 {
            s.push(',');
        }
        s.push_str(&format!("\"{k}\":{v}"));
    }
    s.push('}');
    s
}

struct SynthLayerStorage {
    attn_norm_f32: Vec<f32>,
    attn_norm_f64: Vec<f64>,
    q_bytes: Vec<u8>,
    q_f64: Vec<f64>,
    k_bytes: Vec<u8>,
    k_f64: Vec<f64>,
    v_bytes: Vec<u8>,
    v_f64: Vec<f64>,
    o_bytes: Vec<u8>,
    o_f64: Vec<f64>,
    q_bias_f32: Vec<f32>,
    q_bias_f64: Vec<f64>,
    k_bias_f32: Vec<f32>,
    k_bias_f64: Vec<f64>,
    v_bias_f32: Vec<f32>,
    v_bias_f64: Vec<f64>,
    q_norm_f32: Vec<f32>,
    q_norm_f64: Vec<f64>,
    k_norm_f32: Vec<f32>,
    k_norm_f64: Vec<f64>,
    ffn_norm_f32: Vec<f32>,
    ffn_norm_f64: Vec<f64>,
    gate_bytes: Vec<u8>,
    gate_f64: Vec<f64>,
    up_bytes: Vec<u8>,
    up_f64: Vec<f64>,
    down_bytes: Vec<u8>,
    down_f64: Vec<f64>,
}

fn build_synth_layer_quant(seed_base: u64) -> SynthLayerStorage {
    let kv_dim = KV_HEADS * HEAD_DIM;
    let (attn_norm_f32, attn_norm_f64) = make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, seed_base + 1);
    let (q_bytes, q_f64) = make_deterministic_q4_k(HIDDEN, HIDDEN, seed_base + 3);
    let (k_bytes, k_f64) = make_deterministic_q4_k(kv_dim, HIDDEN, seed_base + 4);
    let (v_bytes, v_f64) = make_deterministic_q4_k(kv_dim, HIDDEN, seed_base + 5);
    let (o_bytes, o_f64) = make_deterministic_q4_k(HIDDEN, HIDDEN, seed_base + 6);
    let (q_bias_f32, q_bias_f64) = make_deterministic_vec_f32(HIDDEN, 0.0, 0.08, seed_base + 7);
    let (k_bias_f32, k_bias_f64) = make_deterministic_vec_f32(kv_dim, 0.0, 0.08, seed_base + 8);
    let (v_bias_f32, v_bias_f64) = make_deterministic_vec_f32(kv_dim, 0.0, 0.08, seed_base + 9);
    let (q_norm_f32, q_norm_f64) = make_deterministic_vec_f32(HEAD_DIM, 1.0, 0.15, seed_base + 10);
    let (k_norm_f32, k_norm_f64) = make_deterministic_vec_f32(HEAD_DIM, 1.0, 0.15, seed_base + 11);
    let (ffn_norm_f32, ffn_norm_f64) = make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, seed_base + 12);
    let (gate_bytes, gate_f64) = make_deterministic_q4_k(INTER, HIDDEN, seed_base + 14);
    let (up_bytes, up_f64) = make_deterministic_q4_k(INTER, HIDDEN, seed_base + 15);
    let (down_bytes, down_f64) = make_deterministic_q4_k(HIDDEN, INTER, seed_base + 16);
    SynthLayerStorage {
        attn_norm_f32,
        attn_norm_f64,
        q_bytes,
        q_f64,
        k_bytes,
        k_f64,
        v_bytes,
        v_f64,
        o_bytes,
        o_f64,
        q_bias_f32,
        q_bias_f64,
        k_bias_f32,
        k_bias_f64,
        v_bias_f32,
        v_bias_f64,
        q_norm_f32,
        q_norm_f64,
        k_norm_f32,
        k_norm_f64,
        ffn_norm_f32,
        ffn_norm_f64,
        gate_bytes,
        gate_f64,
        up_bytes,
        up_f64,
        down_bytes,
        down_f64,
    }
}

#[allow(clippy::too_many_arguments)]
fn assert_prefill_decode_matches_reference(
    runner: &mut LlmRunner,
    cfg: &ModelConfig,
    token_embd_f64: &[f64],
    output_norm_f64: &[f64],
    lm_head_f64: &[f64],
    ref_layers: &[RefLayer<'_>],
    tol: f64,
    label: &str,
) {
    let mut seq = vec![2u32, 5, 9, 13, 17];
    let prefill_len = seq.len();
    runner.reset();
    let pf_logits = runner.forward_batch(&seq, 0).unwrap();
    let pf_host = pf_logits.to_f32_vec().unwrap();
    assert_eq!(pf_host.len(), prefill_len * VOCAB);

    let mut cur_tok = runner.greedy_next_token_id(&pf_logits).unwrap();
    let mut gpu_steps = vec![(
        prefill_len - 1,
        pf_host[(prefill_len - 1) * VOCAB..prefill_len * VOCAB].to_vec(),
    )];

    for _ in 0..3 {
        let pos = seq.len();
        seq.push(cur_tok);
        let d_logits = runner.forward_token(cur_tok, pos).unwrap();
        let d_host = d_logits.to_f32_vec().unwrap();
        cur_tok = runner.greedy_next_token_id(&d_logits).unwrap();
        gpu_steps.push((pos, d_host));
    }

    let ref_all = ref_transformer_forward_all(cfg, token_embd_f64, output_norm_f64, lm_head_f64, ref_layers, &seq);
    for (pos, gpu_row) in gpu_steps {
        let ref_row = &ref_all[pos];
        let mut max_diff = 0.0f64;
        for v in 0..VOCAB {
            max_diff = max_diff.max((gpu_row[v] as f64 - ref_row[v]).abs());
        }
        assert!(
            max_diff <= tol,
            "{label} pos={pos}: max_abs_diff={max_diff:.6} exceeded tolerance {tol}"
        );
    }
}

#[test]
fn llama3_gguf_q4_k_q6_k_interleaved_rope_matches_f64_reference() {
    let mut path = std::env::temp_dir();
    path.push("hc4x_test_llama3_q4k_q6k.gguf");

    let (embd_bytes, embd_f64) = make_deterministic_q6_k(VOCAB, HIDDEN, 100);
    let (lm_bytes, lm_f64) = make_deterministic_q6_k(VOCAB, HIDDEN, 200);
    let (out_norm_f32, out_norm_f64) = make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, 300);
    let l0 = build_synth_layer_quant(1000);
    let l1 = build_synth_layer_quant(2000);

    let mut w = GgufWriter::new();
    w.set_metadata("general.architecture", GgufValue::String("llama".into()));
    w.set_metadata("llama.vocab_size", GgufValue::U32(VOCAB as u32));
    w.set_metadata("llama.embedding_length", GgufValue::U32(HIDDEN as u32));
    w.set_metadata("llama.feed_forward_length", GgufValue::U32(INTER as u32));
    w.set_metadata("llama.block_count", GgufValue::U32(LAYERS as u32));
    w.set_metadata("llama.attention.head_count", GgufValue::U32(HEADS as u32));
    w.set_metadata("llama.attention.head_count_kv", GgufValue::U32(KV_HEADS as u32));
    w.set_metadata("llama.attention.key_length", GgufValue::U32(HEAD_DIM as u32));
    w.set_metadata("llama.attention.layer_norm_rms_epsilon", GgufValue::F32(EPS));
    w.set_metadata("llama.rope.freq_base", GgufValue::F32(500_000.0));
    w.set_metadata("llama.context_length", GgufValue::U32(256));
    write_simple_gpt2_gguf_tokenizer(&mut w);

    w.add_quantized("token_embd.weight", &[VOCAB, HIDDEN], QuantType::Q6_K, embd_bytes).unwrap();
    w.add_quantized("output.weight", &[VOCAB, HIDDEN], QuantType::Q6_K, lm_bytes).unwrap();
    w.add_f32("output_norm.weight", &[HIDDEN], &out_norm_f32).unwrap();

    for (idx, l) in [&l0, &l1].iter().enumerate() {
        let p = format!("blk.{idx}");
        w.add_f32(format!("{p}.attn_norm.weight"), &[HIDDEN], &l.attn_norm_f32).unwrap();
        w.add_quantized(format!("{p}.attn_q.weight"), &[HIDDEN, HIDDEN], QuantType::Q4_K, l.q_bytes.clone()).unwrap();
        w.add_quantized(format!("{p}.attn_k.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, l.k_bytes.clone()).unwrap();
        w.add_quantized(format!("{p}.attn_v.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, l.v_bytes.clone()).unwrap();
        w.add_quantized(format!("{p}.attn_output.weight"), &[HIDDEN, HIDDEN], QuantType::Q4_K, l.o_bytes.clone()).unwrap();
        w.add_f32(format!("{p}.ffn_norm.weight"), &[HIDDEN], &l.ffn_norm_f32).unwrap();
        w.add_quantized(format!("{p}.ffn_gate.weight"), &[INTER, HIDDEN], QuantType::Q4_K, l.gate_bytes.clone()).unwrap();
        w.add_quantized(format!("{p}.ffn_up.weight"), &[INTER, HIDDEN], QuantType::Q4_K, l.up_bytes.clone()).unwrap();
        w.add_quantized(format!("{p}.ffn_down.weight"), &[HIDDEN, INTER], QuantType::Q4_K, l.down_bytes.clone()).unwrap();
    }
    w.write_to_file(&path).unwrap();

    let model = Model::load(&path).unwrap();
    assert_eq!(model.config.arch, ModelArch::Llama);
    assert!(model.config.rope_interleaved);
    let cfg = model.config.clone();
    let (mut runner, _tok, _chat) = model.into_runner_with_kv_dtype(64, DType::F32).unwrap();

    let ref_layers = [&l0, &l1]
        .iter()
        .map(|l| RefLayer {
            attn_norm: &l.attn_norm_f64,
            post_attn_norm: None,
            q_proj: &l.q_f64,
            k_proj: &l.k_f64,
            v_proj: &l.v_f64,
            o_proj: &l.o_f64,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm: None,
            k_norm: None,
            ffn_norm: &l.ffn_norm_f64,
            post_ffn_norm: None,
            gate_proj: &l.gate_f64,
            up_proj: &l.up_f64,
            down_proj: &l.down_f64,
        })
        .collect::<Vec<_>>();

    assert_prefill_decode_matches_reference(
        &mut runner,
        &cfg,
        &embd_f64,
        &out_norm_f64,
        &lm_f64,
        &ref_layers,
        1e-3,
        "Llama3-GGUF-Q4K-Q6K",
    );
    let _ = fs::remove_file(&path);
}

#[test]
fn qwen3_gguf_qk_rmsnorm_and_qkv_biases_matches_f64_reference() {
    let mut path = std::env::temp_dir();
    path.push("hc4x_test_qwen3_qknorm.gguf");

    let (embd_bytes, embd_f64) = make_deterministic_q6_k(VOCAB, HIDDEN, 1100);
    let (out_norm_f32, out_norm_f64) = make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, 1300);
    let l0 = build_synth_layer_quant(3000);
    let l1 = build_synth_layer_quant(4000);

    let mut w = GgufWriter::new();
    w.set_metadata("general.architecture", GgufValue::String("qwen3".into()));
    w.set_metadata("qwen3.vocab_size", GgufValue::U32(VOCAB as u32));
    w.set_metadata("qwen3.embedding_length", GgufValue::U32(HIDDEN as u32));
    w.set_metadata("qwen3.feed_forward_length", GgufValue::U32(INTER as u32));
    w.set_metadata("qwen3.block_count", GgufValue::U32(LAYERS as u32));
    w.set_metadata("qwen3.attention.head_count", GgufValue::U32(HEADS as u32));
    w.set_metadata("qwen3.attention.head_count_kv", GgufValue::U32(KV_HEADS as u32));
    w.set_metadata("qwen3.attention.key_length", GgufValue::U32(HEAD_DIM as u32));
    w.set_metadata("qwen3.attention.layer_norm_rms_epsilon", GgufValue::F32(EPS));
    w.set_metadata("qwen3.rope.freq_base", GgufValue::F32(1_000_000.0));
    w.set_metadata("qwen3.context_length", GgufValue::U32(256));
    write_simple_gpt2_gguf_tokenizer(&mut w);

    w.add_quantized("token_embd.weight", &[VOCAB, HIDDEN], QuantType::Q6_K, embd_bytes).unwrap();
    w.add_f32("output_norm.weight", &[HIDDEN], &out_norm_f32).unwrap();

    for (idx, l) in [&l0, &l1].iter().enumerate() {
        let p = format!("blk.{idx}");
        w.add_f32(format!("{p}.attn_norm.weight"), &[HIDDEN], &l.attn_norm_f32).unwrap();
        w.add_quantized(format!("{p}.attn_q.weight"), &[HIDDEN, HIDDEN], QuantType::Q4_K, l.q_bytes.clone()).unwrap();
        w.add_quantized(format!("{p}.attn_k.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, l.k_bytes.clone()).unwrap();
        w.add_quantized(format!("{p}.attn_v.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, l.v_bytes.clone()).unwrap();
        w.add_quantized(format!("{p}.attn_output.weight"), &[HIDDEN, HIDDEN], QuantType::Q4_K, l.o_bytes.clone()).unwrap();
        w.add_f32(format!("{p}.attn_q.bias"), &[HIDDEN], &l.q_bias_f32).unwrap();
        w.add_f32(format!("{p}.attn_k.bias"), &[KV_HEADS * HEAD_DIM], &l.k_bias_f32).unwrap();
        w.add_f32(format!("{p}.attn_v.bias"), &[KV_HEADS * HEAD_DIM], &l.v_bias_f32).unwrap();
        w.add_f32(format!("{p}.attn_q_norm.weight"), &[HEAD_DIM], &l.q_norm_f32).unwrap();
        w.add_f32(format!("{p}.attn_k_norm.weight"), &[HEAD_DIM], &l.k_norm_f32).unwrap();
        w.add_f32(format!("{p}.ffn_norm.weight"), &[HIDDEN], &l.ffn_norm_f32).unwrap();
        w.add_quantized(format!("{p}.ffn_gate.weight"), &[INTER, HIDDEN], QuantType::Q4_K, l.gate_bytes.clone()).unwrap();
        w.add_quantized(format!("{p}.ffn_up.weight"), &[INTER, HIDDEN], QuantType::Q4_K, l.up_bytes.clone()).unwrap();
        w.add_quantized(format!("{p}.ffn_down.weight"), &[HIDDEN, INTER], QuantType::Q4_K, l.down_bytes.clone()).unwrap();
    }
    w.write_to_file(&path).unwrap();

    let model = Model::load(&path).unwrap();
    assert_eq!(model.config.arch, ModelArch::Qwen3);
    assert!(!model.config.rope_interleaved);
    let cfg = model.config.clone();
    let (mut runner, _tok, _chat) = model.into_runner_with_kv_dtype(64, DType::F32).unwrap();

    let ref_layers = [&l0, &l1]
        .iter()
        .map(|l| RefLayer {
            attn_norm: &l.attn_norm_f64,
            post_attn_norm: None,
            q_proj: &l.q_f64,
            k_proj: &l.k_f64,
            v_proj: &l.v_f64,
            o_proj: &l.o_f64,
            q_bias: Some(&l.q_bias_f64),
            k_bias: Some(&l.k_bias_f64),
            v_bias: Some(&l.v_bias_f64),
            q_norm: Some(&l.q_norm_f64),
            k_norm: Some(&l.k_norm_f64),
            ffn_norm: &l.ffn_norm_f64,
            post_ffn_norm: None,
            gate_proj: &l.gate_f64,
            up_proj: &l.up_f64,
            down_proj: &l.down_f64,
        })
        .collect::<Vec<_>>();

    assert_prefill_decode_matches_reference(
        &mut runner,
        &cfg,
        &embd_f64,
        &out_norm_f64,
        &embd_f64, // tied output_weight
        &ref_layers,
        1e-3,
        "Qwen3-GGUF-QKNorm",
    );
    let _ = fs::remove_file(&path);
}

#[test]
fn dense_gemma_gguf_and_safetensors_4norm_geglu_softcap_sliding_window_match_f64_reference() {
    let tmp = std::env::temp_dir();
    let gguf_path = tmp.join("hc4x_test_gemma3.gguf");
    let hf_dir = tmp.join("hc4x_test_gemma3_hf");
    let _ = fs::remove_dir_all(&hf_dir);
    fs::create_dir_all(&hf_dir).unwrap();

    let (embd_f32, embd_f64) = make_deterministic_vec_f32(VOCAB * HIDDEN, 0.0, 0.08, 5000);
    let (out_norm_f32, out_norm_f64) = make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, 5100);

    let make_f32_layer = |seed: u64| {
        let kv_dim = KV_HEADS * HEAD_DIM;
        (
            make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, seed + 1),
            make_deterministic_vec_f32(HIDDEN, 1.0, 0.12, seed + 2),
            make_deterministic_vec_f32(HIDDEN * HIDDEN, 0.0, 0.06, seed + 3),
            make_deterministic_vec_f32(kv_dim * HIDDEN, 0.0, 0.06, seed + 4),
            make_deterministic_vec_f32(kv_dim * HIDDEN, 0.0, 0.06, seed + 5),
            make_deterministic_vec_f32(HIDDEN * HIDDEN, 0.0, 0.06, seed + 6),
            make_deterministic_vec_f32(HEAD_DIM, 1.0, 0.1, seed + 7),
            make_deterministic_vec_f32(HEAD_DIM, 1.0, 0.1, seed + 8),
            make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, seed + 9),
            make_deterministic_vec_f32(HIDDEN, 1.0, 0.12, seed + 10),
            make_deterministic_vec_f32(INTER * HIDDEN, 0.0, 0.06, seed + 11),
            make_deterministic_vec_f32(INTER * HIDDEN, 0.0, 0.06, seed + 12),
            make_deterministic_vec_f32(HIDDEN * INTER, 0.0, 0.06, seed + 13),
        )
    };
    let l0 = make_f32_layer(6000);
    let l1 = make_f32_layer(7000);

    // 1. Write Gemma 3 GGUF (weights pre-baked w, F32/F16 exact comparison)
    {
        let mut w = GgufWriter::new();
        w.set_metadata("general.architecture", GgufValue::String("gemma3".into()));
        w.set_metadata("gemma3.vocab_size", GgufValue::U32(VOCAB as u32));
        w.set_metadata("gemma3.embedding_length", GgufValue::U32(HIDDEN as u32));
        w.set_metadata("gemma3.feed_forward_length", GgufValue::U32(INTER as u32));
        w.set_metadata("gemma3.block_count", GgufValue::U32(LAYERS as u32));
        w.set_metadata("gemma3.attention.head_count", GgufValue::U32(HEADS as u32));
        w.set_metadata("gemma3.attention.head_count_kv", GgufValue::U32(KV_HEADS as u32));
        w.set_metadata("gemma3.attention.key_length", GgufValue::U32(HEAD_DIM as u32));
        w.set_metadata("gemma3.attention.layer_norm_rms_epsilon", GgufValue::F32(EPS));
        w.set_metadata("gemma3.rope.freq_base", GgufValue::F32(1_000_000.0));
        w.set_metadata("gemma3.attention.sliding_window", GgufValue::U32(3));
        w.set_metadata("gemma3.attention.sliding_window_pattern", GgufValue::U32(2));
        w.set_metadata("gemma3.attn_logit_softcapping", GgufValue::F32(30.0));
        w.set_metadata("gemma3.final_logit_softcapping", GgufValue::F32(30.0));
        w.set_metadata("gemma3.context_length", GgufValue::U32(256));
        write_simple_gpt2_gguf_tokenizer(&mut w);

        w.add_f32("token_embd.weight", &[VOCAB, HIDDEN], &embd_f32).unwrap();
        w.add_f32("output_norm.weight", &[HIDDEN], &out_norm_f32).unwrap();
        for (idx, l) in [&l0, &l1].iter().enumerate() {
            let p = format!("blk.{idx}");
            w.add_f32(format!("{p}.attn_norm.weight"), &[HIDDEN], &l.0 .0).unwrap();
            w.add_f32(format!("{p}.post_attention_norm.weight"), &[HIDDEN], &l.1 .0).unwrap();
            w.add_f32(format!("{p}.attn_q.weight"), &[HIDDEN, HIDDEN], &l.2 .0).unwrap();
            w.add_f32(format!("{p}.attn_k.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], &l.3 .0).unwrap();
            w.add_f32(format!("{p}.attn_v.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], &l.4 .0).unwrap();
            w.add_f32(format!("{p}.attn_output.weight"), &[HIDDEN, HIDDEN], &l.5 .0).unwrap();
            w.add_f32(format!("{p}.attn_q_norm.weight"), &[HEAD_DIM], &l.6 .0).unwrap();
            w.add_f32(format!("{p}.attn_k_norm.weight"), &[HEAD_DIM], &l.7 .0).unwrap();
            w.add_f32(format!("{p}.ffn_norm.weight"), &[HIDDEN], &l.8 .0).unwrap();
            w.add_f32(format!("{p}.post_ffw_norm.weight"), &[HIDDEN], &l.9 .0).unwrap();
            w.add_f32(format!("{p}.ffn_gate.weight"), &[INTER, HIDDEN], &l.10 .0).unwrap();
            w.add_f32(format!("{p}.ffn_up.weight"), &[INTER, HIDDEN], &l.11 .0).unwrap();
            w.add_f32(format!("{p}.ffn_down.weight"), &[HIDDEN, INTER], &l.12 .0).unwrap();
        }
        w.write_to_file(&gguf_path).unwrap();
    }

    // 2. Write matching HF Safetensors Gemma 3 (norm weights stored as `w - 1.0` per HF convention!)
    {
        let sub1 = |v: &[f32]| -> Vec<f32> { v.iter().map(|&x| x - 1.0).collect() };
        let cfg_json = format!(
            r#"{{
                "model_type": "gemma3_text",
                "vocab_size": {VOCAB},
                "hidden_size": {HIDDEN},
                "intermediate_size": {INTER},
                "num_hidden_layers": {LAYERS},
                "num_attention_heads": {HEADS},
                "num_key_value_heads": {KV_HEADS},
                "head_dim": {HEAD_DIM},
                "rms_norm_eps": {EPS},
                "rope_theta": 1000000.0,
                "sliding_window": 3,
                "sliding_window_pattern": 2,
                "attn_logit_softcapping": 30.0,
                "final_logit_softcapping": 30.0,
                "tie_word_embeddings": true
            }}"#
        );
        fs::write(hf_dir.join("config.json"), cfg_json).unwrap();
        write_simple_hf_tokenizer(&hf_dir.join("tokenizer.json"));

        let mut sw = SafetensorsWriter::new();
        sw.add_f32("model.embed_tokens.weight", &[VOCAB, HIDDEN], &embd_f32);
        sw.add_f32("model.norm.weight", &[HIDDEN], &sub1(&out_norm_f32));
        for (idx, l) in [&l0, &l1].iter().enumerate() {
            let p = format!("model.layers.{idx}");
            sw.add_f32(format!("{p}.input_layernorm.weight"), &[HIDDEN], &sub1(&l.0 .0));
            sw.add_f32(format!("{p}.post_attention_layernorm.weight"), &[HIDDEN], &sub1(&l.1 .0));
            sw.add_f32(format!("{p}.self_attn.q_proj.weight"), &[HIDDEN, HIDDEN], &l.2 .0);
            sw.add_f32(format!("{p}.self_attn.k_proj.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], &l.3 .0);
            sw.add_f32(format!("{p}.self_attn.v_proj.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], &l.4 .0);
            sw.add_f32(format!("{p}.self_attn.o_proj.weight"), &[HIDDEN, HIDDEN], &l.5 .0);
            sw.add_f32(format!("{p}.self_attn.q_norm.weight"), &[HEAD_DIM], &sub1(&l.6 .0));
            sw.add_f32(format!("{p}.self_attn.k_norm.weight"), &[HEAD_DIM], &sub1(&l.7 .0));
            sw.add_f32(format!("{p}.pre_feedforward_layernorm.weight"), &[HIDDEN], &sub1(&l.8 .0));
            sw.add_f32(format!("{p}.post_feedforward_layernorm.weight"), &[HIDDEN], &sub1(&l.9 .0));
            sw.add_f32(format!("{p}.mlp.gate_proj.weight"), &[INTER, HIDDEN], &l.10 .0);
            sw.add_f32(format!("{p}.mlp.up_proj.weight"), &[INTER, HIDDEN], &l.11 .0);
            sw.add_f32(format!("{p}.mlp.down_proj.weight"), &[HIDDEN, INTER], &l.12 .0);
        }
        sw.write_to_file(hf_dir.join("model.safetensors")).unwrap();
    }

    let ref_layers = [&l0, &l1]
        .iter()
        .map(|l| RefLayer {
            attn_norm: &l.0 .1,
            post_attn_norm: Some(&l.1 .1),
            q_proj: &l.2 .1,
            k_proj: &l.3 .1,
            v_proj: &l.4 .1,
            o_proj: &l.5 .1,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm: Some(&l.6 .1),
            k_norm: Some(&l.7 .1),
            ffn_norm: &l.8 .1,
            post_ffn_norm: Some(&l.9 .1),
            gate_proj: &l.10 .1,
            up_proj: &l.11 .1,
            down_proj: &l.12 .1,
        })
        .collect::<Vec<_>>();

    // Verify GGUF Gemma3
    let m_gguf = Model::load(&gguf_path).unwrap();
    assert_eq!(m_gguf.config.arch, ModelArch::Gemma);
    assert!((m_gguf.config.embed_scale - (HIDDEN as f32).sqrt()).abs() < 1e-4);
    assert!(m_gguf.config.use_geglu);
    let cfg_gguf = m_gguf.config.clone();
    let (mut r_gguf, _, _) = m_gguf.into_runner_with_kv_dtype(64, DType::F32).unwrap();
    assert_prefill_decode_matches_reference(
        &mut r_gguf,
        &cfg_gguf,
        &embd_f64,
        &out_norm_f64,
        &embd_f64,
        &ref_layers,
        1e-3,
        "Gemma3-GGUF",
    );

    // Verify HF Safetensors Gemma3 (+1.0 norm convention yields identical outputs!)
    let m_hf = Model::load_with_dtype(&hf_dir, DType::F32).unwrap();
    let cfg_hf = m_hf.config.clone();
    let (mut r_hf, _, _) = m_hf.into_runner_with_kv_dtype(64, DType::F32).unwrap();
    assert_prefill_decode_matches_reference(
        &mut r_hf,
        &cfg_hf,
        &embd_f64,
        &out_norm_f64,
        &embd_f64,
        &ref_layers,
        1e-3,
        "Gemma3-Safetensors-F32",
    );

    let _ = fs::remove_file(&gguf_path);
    let _ = fs::remove_dir_all(&hf_dir);
}

#[test]
fn greedy_argmax_transfers_only_4_bytes_and_zero_vram_leak() {
    let mut path = std::env::temp_dir();
    path.push("hc4x_test_hw_counters.gguf");

    let (embd_bytes, _) = make_deterministic_q6_k(VOCAB, HIDDEN, 9100);
    let (out_norm_f32, _) = make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, 9200);
    let l0 = build_synth_layer_quant(9300);

    let mut w = GgufWriter::new();
    w.set_metadata("general.architecture", GgufValue::String("llama".into()));
    w.set_metadata("llama.vocab_size", GgufValue::U32(VOCAB as u32));
    w.set_metadata("llama.embedding_length", GgufValue::U32(HIDDEN as u32));
    w.set_metadata("llama.feed_forward_length", GgufValue::U32(INTER as u32));
    w.set_metadata("llama.block_count", GgufValue::U32(1));
    w.set_metadata("llama.attention.head_count", GgufValue::U32(HEADS as u32));
    w.set_metadata("llama.attention.head_count_kv", GgufValue::U32(KV_HEADS as u32));
    w.set_metadata("llama.attention.key_length", GgufValue::U32(HEAD_DIM as u32));
    w.set_metadata("llama.attention.layer_norm_rms_epsilon", GgufValue::F32(EPS));
    w.set_metadata("llama.rope.freq_base", GgufValue::F32(10_000.0));
    w.set_metadata("llama.context_length", GgufValue::U32(64));
    write_simple_gpt2_gguf_tokenizer(&mut w);
    w.add_quantized("token_embd.weight", &[VOCAB, HIDDEN], QuantType::Q6_K, embd_bytes).unwrap();
    w.add_f32("output_norm.weight", &[HIDDEN], &out_norm_f32).unwrap();
    w.add_f32("blk.0.attn_norm.weight", &[HIDDEN], &l0.attn_norm_f32).unwrap();
    w.add_quantized("blk.0.attn_q.weight", &[HIDDEN, HIDDEN], QuantType::Q4_K, l0.q_bytes.clone()).unwrap();
    w.add_quantized("blk.0.attn_k.weight", &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, l0.k_bytes.clone()).unwrap();
    w.add_quantized("blk.0.attn_v.weight", &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, l0.v_bytes.clone()).unwrap();
    w.add_quantized("blk.0.attn_output.weight", &[HIDDEN, HIDDEN], QuantType::Q4_K, l0.o_bytes.clone()).unwrap();
    w.add_f32("blk.0.ffn_norm.weight", &[HIDDEN], &l0.ffn_norm_f32).unwrap();
    w.add_quantized("blk.0.ffn_gate.weight", &[INTER, HIDDEN], QuantType::Q4_K, l0.gate_bytes.clone()).unwrap();
    w.add_quantized("blk.0.ffn_up.weight", &[INTER, HIDDEN], QuantType::Q4_K, l0.up_bytes.clone()).unwrap();
    w.add_quantized("blk.0.ffn_down.weight", &[HIDDEN, INTER], QuantType::Q4_K, l0.down_bytes.clone()).unwrap();
    w.write_to_file(&path).unwrap();

    let engine = Engine::init().unwrap();
    // Warm up slab pool once so steady-state VRAM measurements reflect zero leaks.
    {
        let m = Model::load(&path).unwrap();
        let (mut r, _, _) = m.into_runner(16).unwrap();
        let l = r.forward_batch(&[2, 3], 0).unwrap();
        let _ = r.greedy_next_token_id(&l).unwrap();
    }
    engine.synchronize().unwrap();
    let mem_before = engine.memory_stats().unwrap();

    {
        let m = Model::load(&path).unwrap();
        let (mut r, _, _) = m.into_runner(16).unwrap();
        let pre = r.forward_batch(&[2, 3, 4], 0).unwrap();
        let tok0 = r.greedy_next_token_id(&pre).unwrap();
        engine.synchronize().unwrap();

        let d2h_before = engine.stats().unwrap().device_to_host_bytes;
        let dec = r.forward_token(tok0, 3).unwrap();
        let _tok1 = r.greedy_next_token_id(&dec).unwrap();
        let d2h_after = engine.stats().unwrap().device_to_host_bytes;
        assert_eq!(
            d2h_after - d2h_before,
            4,
            "greedy decode step must read back ONLY 4 bytes (single i32 argmax)"
        );
    }
    engine.synchronize().unwrap();
    let mem_after = engine.memory_stats().unwrap();
    assert_eq!(mem_after.tensors_device, mem_before.tensors_device);
    assert_eq!(mem_after.vram_used, mem_before.vram_used);

    let _ = fs::remove_file(&path);
}

#[test]
fn live_auto_morphing_t4_prefill_and_split_kv_collective_decode_parity() {
    let mut path = std::env::temp_dir();
    path.push("hc4x_test_automorph_splitkv.gguf");

    let (embd_bytes, _) = make_deterministic_q6_k(VOCAB, HIDDEN, 8100);
    let (out_norm_f32, _) = make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, 8200);
    let l0 = build_synth_layer_quant(8300);

    let mut w = GgufWriter::new();
    w.set_metadata("general.architecture", GgufValue::String("qwen2".into()));
    w.set_metadata("qwen2.vocab_size", GgufValue::U32(VOCAB as u32));
    w.set_metadata("qwen2.embedding_length", GgufValue::U32(HIDDEN as u32));
    w.set_metadata("qwen2.feed_forward_length", GgufValue::U32(INTER as u32));
    w.set_metadata("qwen2.block_count", GgufValue::U32(1));
    w.set_metadata("qwen2.attention.head_count", GgufValue::U32(HEADS as u32));
    w.set_metadata("qwen2.attention.head_count_kv", GgufValue::U32(KV_HEADS as u32));
    w.set_metadata("qwen2.attention.key_length", GgufValue::U32(HEAD_DIM as u32));
    w.set_metadata("qwen2.attention.layer_norm_rms_epsilon", GgufValue::F32(EPS));
    w.set_metadata("qwen2.rope.freq_base", GgufValue::F32(100_000.0));
    w.set_metadata("qwen2.context_length", GgufValue::U32(64));
    write_simple_gpt2_gguf_tokenizer(&mut w);
    w.add_quantized("token_embd.weight", &[VOCAB, HIDDEN], QuantType::Q6_K, embd_bytes).unwrap();
    w.add_f32("output_norm.weight", &[HIDDEN], &out_norm_f32).unwrap();
    w.add_f32("blk.0.attn_norm.weight", &[HIDDEN], &l0.attn_norm_f32).unwrap();
    w.add_quantized("blk.0.attn_q.weight", &[HIDDEN, HIDDEN], QuantType::Q4_K, l0.q_bytes.clone()).unwrap();
    w.add_quantized("blk.0.attn_k.weight", &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, l0.k_bytes.clone()).unwrap();
    w.add_quantized("blk.0.attn_v.weight", &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, l0.v_bytes.clone()).unwrap();
    w.add_quantized("blk.0.attn_output.weight", &[HIDDEN, HIDDEN], QuantType::Q4_K, l0.o_bytes.clone()).unwrap();
    w.add_f32("blk.0.ffn_norm.weight", &[HIDDEN], &l0.ffn_norm_f32).unwrap();
    w.add_quantized("blk.0.ffn_gate.weight", &[INTER, HIDDEN], QuantType::Q4_K, l0.gate_bytes.clone()).unwrap();
    w.add_quantized("blk.0.ffn_up.weight", &[INTER, HIDDEN], QuantType::Q4_K, l0.up_bytes.clone()).unwrap();
    w.add_quantized("blk.0.ffn_down.weight", &[HIDDEN, INTER], QuantType::Q4_K, l0.down_bytes.clone()).unwrap();
    w.write_to_file(&path).unwrap();

    let model = Model::load(&path).unwrap();
    let (mut runner, _, _) = model.into_runner_with_kv_dtype(64, DType::F32).unwrap();

    // 1. Kaggle 2x Tesla T4 + Host CPU: Prefill (seq_len=39) MUST NEVER choose CPU_IN_PLACE
    let t4 = DeviceProfileC {
        rank: 0,
        vendor_id: 0x10DE,
        device_id: 0x1EB8,
        device_type: 2,
        vram_bytes: 15 * 1024 * 1024 * 1024,
        compute_gflops: 3000.0,
        vram_bandwidth_gbps: 256.0,
    };
    let mut t4_1 = t4;
    t4_1.rank = 1;
    let devices = [t4, t4_1];
    let links = [
        LinkInfo {
            src_rank: 0,
            dst_rank: 1,
            bandwidth_gbps: 8.0,
            transport: TRANSPORT_HOST_STAGED,
            loopback: 0,
            latency_us: 20.0,
        },
        LinkInfo {
            src_rank: 1,
            dst_rank: 0,
            bandwidth_gbps: 8.0,
            transport: TRANSPORT_HOST_STAGED,
            loopback: 0,
            latency_us: 20.0,
        },
    ];
    let cpu = HostCpuProfile {
        ram_bytes: 16 * 1024 * 1024 * 1024,
        compute_gflops: 250.0,
        ram_bandwidth_gbps: 40.0,
        aggregate_pcie_gbps: 16.0,
    };
    let prefill_plan = runner.plan_phase(&devices, &links, 39, 39, cpu).unwrap();
    assert_ne!(
        prefill_plan.regime, "CPU_IN_PLACE",
        "2x T4 prefill should run on GPU (ALL_GPU_SHARD or STRAGGLER_PRUNED), got {:?}",
        prefill_plan.regime
    );

    // 2. Live 2-rank Collective Split-KV Decode parity against single-GPU forward_token
    let prompt = [2u32, 3, 4, 5, 6, 7];
    let _ = runner.forward_batch(&prompt, 0).unwrap();
    let single_logits = runner.forward_token(8, 6).unwrap();
    let single_vec = single_logits.to_f32_vec().unwrap();
    let single_tok = runner.greedy_next_token_id(&single_logits).unwrap();

    // Rewind to same prompt KV state and run Split-KV across 2 ranks
    runner.reset();
    let _ = runner.forward_batch(&prompt, 0).unwrap();
    let coll = Collective::open(2).unwrap();
    let base_plan = runner.plan_phase(&devices, &links, 1, 7, HostCpuProfile::disabled()).unwrap();
    let split_plan = RolePlan {
        split_kv_assignments: vec![
            SplitKvAssignment {
                rank: 0,
                role: DeviceRole::TensorParallel,
                kv_tokens: 4,
                estimated_local_attn_ms: 0.1,
                estimated_comm_ms: 0.0,
                estimated_total_ms: 0.1,
                kv_memory_bytes: 4096,
            },
            SplitKvAssignment {
                rank: 1,
                role: DeviceRole::SplitKvReclaimed,
                kv_tokens: 3,
                estimated_local_attn_ms: 0.1,
                estimated_comm_ms: 0.0,
                estimated_total_ms: 0.1,
                kv_memory_bytes: 3072,
            },
        ],
        ..base_plan
    };
    let split_logits = runner.forward_token_collective(8, 6, &coll, &split_plan).unwrap();
    let split_vec = split_logits.to_f32_vec().unwrap();
    let split_tok = runner.greedy_next_token_id(&split_logits).unwrap();

    assert_eq!(split_tok, single_tok);
    let mut max_diff = 0.0f32;
    for (a, b) in split_vec.iter().zip(single_vec.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(
        max_diff <= 1e-3,
        "2-rank Collective Split-KV decode parity failed: max_abs_diff={max_diff:.6}"
    );

    let _ = fs::remove_file(&path);
}

#[test]
fn live_local_models_smollm2_and_qwen25_smoke() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
    let candidates = [
        ("SmolLM2-135M", repo_root.join("tools/models/smollm2-135m")),
        ("Qwen2.5-0.5B", repo_root.join("tools/models/qwen2.5-0.5b")),
    ];

    let mut found_any = false;
    for (label, dir) in candidates {
        if !dir.join("config.json").is_file() {
            continue;
        }
        found_any = true;
        let model = Model::load(&dir).unwrap();
        let (mut runner, tok, tmpl) = model.into_runner(256).unwrap();
        let prompt = tmpl.format(
            &[ChatMessage {
                role: ChatRole::User,
                content: "What is the capital of France?".into(),
            }],
            true,
        );
        let prompt_ids = tok.encode(&prompt, true);
        let mut stop_ids = runner.config().eos_token_ids.clone();
        if let Some(eos) = tok.eos_token_id
            && !stop_ids.contains(&eos)
        {
            stop_ids.push(eos);
        }
        let cfg = GenerationConfig {
            max_new_tokens: 24,
            sampler: SamplerConfig::greedy(),
            stop_token_ids: stop_ids,
            enable_auto_morph: true,
            ..GenerationConfig::default()
        };
        let mut decoder = StreamDecoder::new();
        let mut text = String::new();
        let stats = runner
            .generate(&prompt_ids, &cfg, |id| {
                text.push_str(&decoder.push(&tok, id, true));
                true
            })
            .unwrap();
        text.push_str(&decoder.flush());
        let mem = runner.engine().memory_stats().unwrap();
        println!(
            "[LIVE {label}] prompt_toks={} gen_toks={} prefill={:.2} tok/s decode={:.2} tok/s regimes={}/{} vram={} MiB | output={:?}",
            stats.prompt_tokens,
            stats.generated_tokens,
            stats.prefill_tok_per_sec,
            stats.decode_tok_per_sec,
            stats.prefill_regime,
            stats.decode_regime,
            mem.vram_used / (1024 * 1024),
            text
        );
        assert!(
            !stats.tokens.is_empty(),
            "{label} generated zero tokens"
        );
        assert!(
            text.to_ascii_lowercase().contains("paris"),
            "{label} expected 'Paris' in output, got: {text:?}"
        );
    }

    if !found_any {
        println!("[LIVE SMOKE] skipped: tools/models/smollm2-135m and qwen2.5-0.5b not found on disk");
    }
}

#[test]
fn prefill_last_s8_batched_and_sliced_matches_f64_reference() {
    let mut path = std::env::temp_dir();
    path.push("hc4x_test_prefill_last_s8.gguf");

    let (embd_bytes, embd_f64) = make_deterministic_q6_k(VOCAB, HIDDEN, 9100);
    let (norm_f32, norm_f64) = make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, 9200);
    let synth_layers: Vec<_> = (0..LAYERS)
        .map(|l| build_synth_layer_quant(9300 + (l as u64) * 100))
        .collect();

    let mut w = GgufWriter::new();
    w.set_metadata("general.architecture", GgufValue::String("qwen2".into()));
    w.set_metadata("qwen2.vocab_size", GgufValue::U32(VOCAB as u32));
    w.set_metadata("qwen2.embedding_length", GgufValue::U32(HIDDEN as u32));
    w.set_metadata("qwen2.feed_forward_length", GgufValue::U32(INTER as u32));
    w.set_metadata("qwen2.block_count", GgufValue::U32(LAYERS as u32));
    w.set_metadata("qwen2.attention.head_count", GgufValue::U32(HEADS as u32));
    w.set_metadata("qwen2.attention.head_count_kv", GgufValue::U32(KV_HEADS as u32));
    w.set_metadata("qwen2.attention.key_length", GgufValue::U32(HEAD_DIM as u32));
    w.set_metadata("qwen2.attention.layer_norm_rms_epsilon", GgufValue::F32(EPS));
    w.set_metadata("qwen2.rope.freq_base", GgufValue::F32(100_000.0));
    w.set_metadata("qwen2.context_length", GgufValue::U32(64));
    write_simple_gpt2_gguf_tokenizer(&mut w);
    w.add_quantized("token_embd.weight", &[VOCAB, HIDDEN], QuantType::Q6_K, embd_bytes).unwrap();
    w.add_f32("output_norm.weight", &[HIDDEN], &norm_f32).unwrap();
    for (l, lw) in synth_layers.iter().enumerate() {
        w.add_f32(format!("blk.{l}.attn_norm.weight"), &[HIDDEN], &lw.attn_norm_f32).unwrap();
        w.add_quantized(format!("blk.{l}.attn_q.weight"), &[HIDDEN, HIDDEN], QuantType::Q4_K, lw.q_bytes.clone()).unwrap();
        w.add_quantized(format!("blk.{l}.attn_k.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, lw.k_bytes.clone()).unwrap();
        w.add_quantized(format!("blk.{l}.attn_v.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, lw.v_bytes.clone()).unwrap();
        w.add_quantized(format!("blk.{l}.attn_output.weight"), &[HIDDEN, HIDDEN], QuantType::Q4_K, lw.o_bytes.clone()).unwrap();
        w.add_f32(format!("blk.{l}.ffn_norm.weight"), &[HIDDEN], &lw.ffn_norm_f32).unwrap();
        w.add_quantized(format!("blk.{l}.ffn_gate.weight"), &[INTER, HIDDEN], QuantType::Q4_K, lw.gate_bytes.clone()).unwrap();
        w.add_quantized(format!("blk.{l}.ffn_up.weight"), &[INTER, HIDDEN], QuantType::Q4_K, lw.up_bytes.clone()).unwrap();
        w.add_quantized(format!("blk.{l}.ffn_down.weight"), &[HIDDEN, INTER], QuantType::Q4_K, lw.down_bytes.clone()).unwrap();
    }
    w.write_to_file(&path).unwrap();

    let model = Model::load(&path).unwrap();
    let cfg = model.config.clone();
    let (mut runner, _, _) = model.into_runner_with_kv_dtype(64, DType::F32).unwrap();
    let seq8 = [1u32, 4, 7, 11, 15, 19, 23, 27];
    let last_logits = runner.forward_prefill_last(&seq8, 0).unwrap();
    assert_eq!(last_logits.shape(), &[1, VOCAB]);
    let last_vec = last_logits.to_f32_vec().unwrap();

    let ref_layers: Vec<RefLayer<'_>> = synth_layers
        .iter()
        .map(|lw| RefLayer {
            attn_norm: &lw.attn_norm_f64,
            post_attn_norm: None,
            q_proj: &lw.q_f64,
            k_proj: &lw.k_f64,
            v_proj: &lw.v_f64,
            o_proj: &lw.o_f64,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm: None,
            k_norm: None,
            ffn_norm: &lw.ffn_norm_f64,
            post_ffn_norm: None,
            gate_proj: &lw.gate_f64,
            up_proj: &lw.up_f64,
            down_proj: &lw.down_f64,
        })
        .collect();
    let ref_all = ref_transformer_forward_all(&cfg, &embd_f64, &norm_f64, &embd_f64, &ref_layers, &seq8);
    let max_last_diff = last_vec
        .iter()
        .zip(&ref_all[7])
        .map(|(a, b)| ((*a as f64) - *b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_last_diff <= 1e-2,
        "forward_prefill_last (S=8) parity failed: max_diff={max_last_diff}"
    );
    let _ = fs::remove_file(&path);
}

#[test]
fn f16_kv_cache_parity_and_50pct_vram_savings() {
    // Test A: Verify Qwen3 GGUF (Q4_K+Q6_K) and Dense Gemma (F32 4-norm+GeGLU+softcap+sliding_window)
    // using default DType::F16 KV-cache use strictly 50% KV VRAM vs DType::F32 and match f64 <= 2e-2
    // with identical greedy tokens across Prefill + 4 Decode steps.
    let tmp = std::env::temp_dir();
    let qwen_path = tmp.join("hc4x_test_17b_f16kv_qwen3.gguf");
    let gemma_dir = tmp.join("hc4x_test_17b_f16kv_gemma_hf");
    let _ = fs::remove_dir_all(&gemma_dir);
    fs::create_dir_all(&gemma_dir).unwrap();

    // 1. Qwen3 GGUF
    {
        let (embd_bytes, embd_f64) = make_deterministic_q6_k(VOCAB, HIDDEN, 11_100);
        let (norm_f32, norm_f64) = make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, 11_200);
        let l0 = build_synth_layer_quant(11_300);
        let l1 = build_synth_layer_quant(11_600);

        let mut w = GgufWriter::new();
        w.set_metadata("general.architecture", GgufValue::String("qwen3".into()));
        w.set_metadata("qwen3.vocab_size", GgufValue::U32(VOCAB as u32));
        w.set_metadata("qwen3.embedding_length", GgufValue::U32(HIDDEN as u32));
        w.set_metadata("qwen3.feed_forward_length", GgufValue::U32(INTER as u32));
        w.set_metadata("qwen3.block_count", GgufValue::U32(LAYERS as u32));
        w.set_metadata("qwen3.attention.head_count", GgufValue::U32(HEADS as u32));
        w.set_metadata("qwen3.attention.head_count_kv", GgufValue::U32(KV_HEADS as u32));
        w.set_metadata("qwen3.attention.key_length", GgufValue::U32(HEAD_DIM as u32));
        w.set_metadata("qwen3.attention.layer_norm_rms_epsilon", GgufValue::F32(EPS));
        w.set_metadata("qwen3.rope.freq_base", GgufValue::F32(1_000_000.0));
        w.set_metadata("qwen3.context_length", GgufValue::U32(128));
        write_simple_gpt2_gguf_tokenizer(&mut w);
        w.add_quantized("token_embd.weight", &[VOCAB, HIDDEN], QuantType::Q6_K, embd_bytes).unwrap();
        w.add_f32("output_norm.weight", &[HIDDEN], &norm_f32).unwrap();
        for (idx, l) in [&l0, &l1].iter().enumerate() {
            let p = format!("blk.{idx}");
            w.add_f32(format!("{p}.attn_norm.weight"), &[HIDDEN], &l.attn_norm_f32).unwrap();
            w.add_quantized(format!("{p}.attn_q.weight"), &[HIDDEN, HIDDEN], QuantType::Q4_K, l.q_bytes.clone()).unwrap();
            w.add_quantized(format!("{p}.attn_k.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, l.k_bytes.clone()).unwrap();
            w.add_quantized(format!("{p}.attn_v.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, l.v_bytes.clone()).unwrap();
            w.add_quantized(format!("{p}.attn_output.weight"), &[HIDDEN, HIDDEN], QuantType::Q4_K, l.o_bytes.clone()).unwrap();
            w.add_f32(format!("{p}.attn_q.bias"), &[HIDDEN], &l.q_bias_f32).unwrap();
            w.add_f32(format!("{p}.attn_k.bias"), &[KV_HEADS * HEAD_DIM], &l.k_bias_f32).unwrap();
            w.add_f32(format!("{p}.attn_v.bias"), &[KV_HEADS * HEAD_DIM], &l.v_bias_f32).unwrap();
            w.add_f32(format!("{p}.attn_q_norm.weight"), &[HEAD_DIM], &l.q_norm_f32).unwrap();
            w.add_f32(format!("{p}.attn_k_norm.weight"), &[HEAD_DIM], &l.k_norm_f32).unwrap();
            w.add_f32(format!("{p}.ffn_norm.weight"), &[HIDDEN], &l.ffn_norm_f32).unwrap();
            w.add_quantized(format!("{p}.ffn_gate.weight"), &[INTER, HIDDEN], QuantType::Q4_K, l.gate_bytes.clone()).unwrap();
            w.add_quantized(format!("{p}.ffn_up.weight"), &[INTER, HIDDEN], QuantType::Q4_K, l.up_bytes.clone()).unwrap();
            w.add_quantized(format!("{p}.ffn_down.weight"), &[HIDDEN, INTER], QuantType::Q4_K, l.down_bytes.clone()).unwrap();
        }
        w.write_to_file(&qwen_path).unwrap();

        let m_f16 = Model::load(&qwen_path).unwrap();
        let cfg = m_f16.config.clone();
        let (mut r_f16, _, _) = m_f16.into_runner(64).unwrap();
        assert_eq!(r_f16.kv_dtype(), DType::F16);

        let m_f32 = Model::load(&qwen_path).unwrap();
        let (mut r_f32, _, _) = m_f32.into_runner_with_kv_dtype(64, DType::F32).unwrap();
        assert_eq!(r_f32.kv_dtype(), DType::F32);
        assert_eq!(r_f16.kv_cache_bytes() * 2, r_f32.kv_cache_bytes());

        let ref_layers: Vec<RefLayer<'_>> = [&l0, &l1]
            .iter()
            .map(|l| RefLayer {
                attn_norm: &l.attn_norm_f64,
                post_attn_norm: None,
                q_proj: &l.q_f64,
                k_proj: &l.k_f64,
                v_proj: &l.v_f64,
                o_proj: &l.o_f64,
                q_bias: Some(&l.q_bias_f64),
                k_bias: Some(&l.k_bias_f64),
                v_bias: Some(&l.v_bias_f64),
                q_norm: Some(&l.q_norm_f64),
                k_norm: Some(&l.k_norm_f64),
                ffn_norm: &l.ffn_norm_f64,
                post_ffn_norm: None,
                gate_proj: &l.gate_f64,
                up_proj: &l.up_f64,
                down_proj: &l.down_f64,
            })
            .collect();

        assert_prefill_decode_matches_reference(&mut r_f16, &cfg, &embd_f64, &norm_f64, &embd_f64, &ref_layers, 2e-2, "Qwen3-F16KV");
        r_f16.reset();
        r_f32.reset();
        let pf16 = r_f16.forward_prefill_last(&[2, 5, 9, 13, 17], 0).unwrap();
        let pf32 = r_f32.forward_prefill_last(&[2, 5, 9, 13, 17], 0).unwrap();
        let mut t16 = vec![r_f16.greedy_next_token_id(&pf16).unwrap()];
        let mut t32 = vec![r_f32.greedy_next_token_id(&pf32).unwrap()];
        for step in 0..4 {
            let l16 = r_f16.forward_token(*t16.last().unwrap(), 5 + step).unwrap();
            let l32 = r_f32.forward_token(*t32.last().unwrap(), 5 + step).unwrap();
            t16.push(r_f16.greedy_next_token_id(&l16).unwrap());
            t32.push(r_f32.greedy_next_token_id(&l32).unwrap());
        }
        assert_eq!(t16, t32, "Qwen3 F16 KV greedy tokens must match F32 KV 100%");
    }

    // 2. Dense Gemma Safetensors
    {
        let (embd_f32, embd_f64) = make_deterministic_vec_f32(VOCAB * HIDDEN, 0.0, 0.08, 12_000);
        let (out_norm_f32, out_norm_f64) = make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, 12_100);
        let make_l = |seed: u64| {
            let kv_dim = KV_HEADS * HEAD_DIM;
            (
                make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, seed + 1),
                make_deterministic_vec_f32(HIDDEN, 1.0, 0.12, seed + 2),
                make_deterministic_vec_f32(HIDDEN * HIDDEN, 0.0, 0.06, seed + 3),
                make_deterministic_vec_f32(kv_dim * HIDDEN, 0.0, 0.06, seed + 4),
                make_deterministic_vec_f32(kv_dim * HIDDEN, 0.0, 0.06, seed + 5),
                make_deterministic_vec_f32(HIDDEN * HIDDEN, 0.0, 0.06, seed + 6),
                make_deterministic_vec_f32(HEAD_DIM, 1.0, 0.1, seed + 7),
                make_deterministic_vec_f32(HEAD_DIM, 1.0, 0.1, seed + 8),
                make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, seed + 9),
                make_deterministic_vec_f32(HIDDEN, 1.0, 0.12, seed + 10),
                make_deterministic_vec_f32(INTER * HIDDEN, 0.0, 0.06, seed + 11),
                make_deterministic_vec_f32(INTER * HIDDEN, 0.0, 0.06, seed + 12),
                make_deterministic_vec_f32(HIDDEN * INTER, 0.0, 0.06, seed + 13),
            )
        };
        let l0 = make_l(12_300);
        let l1 = make_l(12_600);
        let sub1 = |v: &[f32]| -> Vec<f32> { v.iter().map(|x| x - 1.0).collect() };
        let cfg_json = format!(
            r#"{{
                "model_type": "gemma3_text",
                "vocab_size": {VOCAB},
                "hidden_size": {HIDDEN},
                "intermediate_size": {INTER},
                "num_hidden_layers": {LAYERS},
                "num_attention_heads": {HEADS},
                "num_key_value_heads": {KV_HEADS},
                "head_dim": {HEAD_DIM},
                "rms_norm_eps": {EPS},
                "rope_theta": 1000000.0,
                "sliding_window": 3,
                "sliding_window_pattern": 2,
                "attn_logit_softcapping": 30.0,
                "final_logit_softcapping": 30.0,
                "tie_word_embeddings": true
            }}"#
        );
        fs::write(gemma_dir.join("config.json"), cfg_json).unwrap();
        write_simple_hf_tokenizer(&gemma_dir.join("tokenizer.json"));
        let mut sw = SafetensorsWriter::new();
        sw.add_f32("model.embed_tokens.weight", &[VOCAB, HIDDEN], &embd_f32);
        sw.add_f32("model.norm.weight", &[HIDDEN], &sub1(&out_norm_f32));
        for (idx, l) in [&l0, &l1].iter().enumerate() {
            let p = format!("model.layers.{idx}");
            sw.add_f32(format!("{p}.input_layernorm.weight"), &[HIDDEN], &sub1(&l.0 .0));
            sw.add_f32(format!("{p}.post_attention_layernorm.weight"), &[HIDDEN], &sub1(&l.1 .0));
            sw.add_f32(format!("{p}.self_attn.q_proj.weight"), &[HIDDEN, HIDDEN], &l.2 .0);
            sw.add_f32(format!("{p}.self_attn.k_proj.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], &l.3 .0);
            sw.add_f32(format!("{p}.self_attn.v_proj.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], &l.4 .0);
            sw.add_f32(format!("{p}.self_attn.o_proj.weight"), &[HIDDEN, HIDDEN], &l.5 .0);
            sw.add_f32(format!("{p}.self_attn.q_norm.weight"), &[HEAD_DIM], &sub1(&l.6 .0));
            sw.add_f32(format!("{p}.self_attn.k_norm.weight"), &[HEAD_DIM], &sub1(&l.7 .0));
            sw.add_f32(format!("{p}.pre_feedforward_layernorm.weight"), &[HIDDEN], &sub1(&l.8 .0));
            sw.add_f32(format!("{p}.post_feedforward_layernorm.weight"), &[HIDDEN], &sub1(&l.9 .0));
            sw.add_f32(format!("{p}.mlp.gate_proj.weight"), &[INTER, HIDDEN], &l.10 .0);
            sw.add_f32(format!("{p}.mlp.up_proj.weight"), &[INTER, HIDDEN], &l.11 .0);
            sw.add_f32(format!("{p}.mlp.down_proj.weight"), &[HIDDEN, INTER], &l.12 .0);
        }
        sw.write_to_file(gemma_dir.join("model.safetensors")).unwrap();

        let m_f16 = Model::load_with_dtype(&gemma_dir, DType::F32).unwrap();
        let cfg = m_f16.config.clone();
        let (mut r_f16, _, _) = m_f16.into_runner(64).unwrap();
        let m_f32 = Model::load_with_dtype(&gemma_dir, DType::F32).unwrap();
        let (mut r_f32, _, _) = m_f32.into_runner_with_kv_dtype(64, DType::F32).unwrap();
        assert_eq!(r_f16.kv_cache_bytes() * 2, r_f32.kv_cache_bytes());

        let ref_layers: Vec<RefLayer<'_>> = [&l0, &l1]
            .iter()
            .map(|l| RefLayer {
                attn_norm: &l.0 .1,
                post_attn_norm: Some(&l.1 .1),
                q_proj: &l.2 .1,
                k_proj: &l.3 .1,
                v_proj: &l.4 .1,
                o_proj: &l.5 .1,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                q_norm: Some(&l.6 .1),
                k_norm: Some(&l.7 .1),
                ffn_norm: &l.8 .1,
                post_ffn_norm: Some(&l.9 .1),
                gate_proj: &l.10 .1,
                up_proj: &l.11 .1,
                down_proj: &l.12 .1,
            })
            .collect();
        assert_prefill_decode_matches_reference(&mut r_f16, &cfg, &embd_f64, &out_norm_f64, &embd_f64, &ref_layers, 2e-2, "Gemma3-F16KV");
        r_f16.reset();
        r_f32.reset();

        let pf16 = r_f16.forward_prefill_last(&[2, 5, 9, 13, 17], 0).unwrap();
        let pf32 = r_f32.forward_prefill_last(&[2, 5, 9, 13, 17], 0).unwrap();
        let mut t16 = vec![r_f16.greedy_next_token_id(&pf16).unwrap()];
        let mut t32 = vec![r_f32.greedy_next_token_id(&pf32).unwrap()];
        for step in 0..4 {
            let l16 = r_f16.forward_token(*t16.last().unwrap(), 5 + step).unwrap();
            let l32 = r_f32.forward_token(*t32.last().unwrap(), 5 + step).unwrap();
            t16.push(r_f16.greedy_next_token_id(&l16).unwrap());
            t32.push(r_f32.greedy_next_token_id(&l32).unwrap());
        }
        assert_eq!(t16, t32, "Gemma3 F16 KV greedy tokens must match F32 KV 100%");
    }

    let _ = fs::remove_file(&qwen_path);
    let _ = fs::remove_dir_all(&gemma_dir);
}

#[test]
fn multi_gpu_tp_mlp_q4k_f16_f32_parity_and_allreduce_proof() {
    // Test B: Verify real Multi-GPU Tensor-Parallel MLP across Q4_K+Q6_K GGUF, F16 Safetensors,
    // and F32 Safetensors (inter = 512 >= 2 * 256 so Q4_K aligns cleanly on 2 ranks).
    const INTER_TP: usize = 512;
    let tmp = std::env::temp_dir();
    let gguf_path = tmp.join("hc4x_test_17b_tp_q4k.gguf");
    let hf_dir = tmp.join("hc4x_test_17b_tp_hf");
    let _ = fs::remove_dir_all(&hf_dir);
    fs::create_dir_all(&hf_dir).unwrap();

    let t4 = DeviceProfileC {
        rank: 0,
        vendor_id: 0x10DE,
        device_id: 0x1EB8,
        device_type: 2,
        vram_bytes: 15 * 1024 * 1024 * 1024,
        compute_gflops: 3000.0,
        vram_bandwidth_gbps: 256.0,
    };
    let mut t4_1 = t4;
    t4_1.rank = 1;
    let devices = [t4, t4_1];
    let links = [
        LinkInfo {
            src_rank: 0,
            dst_rank: 1,
            bandwidth_gbps: 12.0,
            transport: TRANSPORT_HOST_STAGED,
            loopback: 0,
            latency_us: 15.0,
        },
        LinkInfo {
            src_rank: 1,
            dst_rank: 0,
            bandwidth_gbps: 12.0,
            transport: TRANSPORT_HOST_STAGED,
            loopback: 0,
            latency_us: 15.0,
        },
    ];

    let build_2rank_tp_plan = |runner: &LlmRunner| -> RolePlan {
        let mut plan = runner
            .plan_phase(&devices, &links, 8, 8, HostCpuProfile::disabled())
            .unwrap();
        plan.tp_plan.active_ranks = vec![0, 1];
        plan.tp_plan.allocations = vec![
            ShardAllocation {
                rank: 0,
                units: (INTER_TP / 2) as u64,
                share_ratio: 0.5,
                estimated_compute_ms: 0.1,
                estimated_memory_bytes: 0,
                excluded_as_straggler: false,
                vram_units: (INTER_TP / 2) as u64,
                host_stream_units: 0,
                disk_stream_units: 0,
                cpu_in_place_units: 0,
            },
            ShardAllocation {
                rank: 1,
                units: (INTER_TP / 2) as u64,
                share_ratio: 0.5,
                estimated_compute_ms: 0.1,
                estimated_memory_bytes: 0,
                excluded_as_straggler: false,
                vram_units: (INTER_TP / 2) as u64,
                host_stream_units: 0,
                disk_stream_units: 0,
                cpu_in_place_units: 0,
            },
        ];
        plan.split_kv_assignments.clear();
        plan
    };

    // 1. Q4_K + Q6_K GGUF with INTER_TP = 512
    {
        let (embd_bytes, _) = make_deterministic_q6_k(VOCAB, HIDDEN, 13_100);
        let (norm_f32, _) = make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, 13_200);
        let mut w = GgufWriter::new();
        w.set_metadata("general.architecture", GgufValue::String("qwen2".into()));
        w.set_metadata("qwen2.vocab_size", GgufValue::U32(VOCAB as u32));
        w.set_metadata("qwen2.embedding_length", GgufValue::U32(HIDDEN as u32));
        w.set_metadata("qwen2.feed_forward_length", GgufValue::U32(INTER_TP as u32));
        w.set_metadata("qwen2.block_count", GgufValue::U32(LAYERS as u32));
        w.set_metadata("qwen2.attention.head_count", GgufValue::U32(HEADS as u32));
        w.set_metadata("qwen2.attention.head_count_kv", GgufValue::U32(KV_HEADS as u32));
        w.set_metadata("qwen2.attention.key_length", GgufValue::U32(HEAD_DIM as u32));
        w.set_metadata("qwen2.attention.layer_norm_rms_epsilon", GgufValue::F32(EPS));
        w.set_metadata("qwen2.rope.freq_base", GgufValue::F32(100_000.0));
        w.set_metadata("qwen2.context_length", GgufValue::U32(64));
        write_simple_gpt2_gguf_tokenizer(&mut w);
        w.add_quantized("token_embd.weight", &[VOCAB, HIDDEN], QuantType::Q6_K, embd_bytes).unwrap();
        w.add_f32("output_norm.weight", &[HIDDEN], &norm_f32).unwrap();
        for l in 0..LAYERS {
            let base = 13_300 + (l as u64) * 100;
            let lw = build_synth_layer_quant(base);
            let (g_b, _) = make_deterministic_q4_k(INTER_TP, HIDDEN, base + 50);
            let (u_b, _) = make_deterministic_q4_k(INTER_TP, HIDDEN, base + 60);
            let (d_b, _) = make_deterministic_q4_k(HIDDEN, INTER_TP, base + 70);
            w.add_f32(format!("blk.{l}.attn_norm.weight"), &[HIDDEN], &lw.attn_norm_f32).unwrap();
            w.add_quantized(format!("blk.{l}.attn_q.weight"), &[HIDDEN, HIDDEN], QuantType::Q4_K, lw.q_bytes).unwrap();
            w.add_quantized(format!("blk.{l}.attn_k.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, lw.k_bytes).unwrap();
            w.add_quantized(format!("blk.{l}.attn_v.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, lw.v_bytes).unwrap();
            w.add_quantized(format!("blk.{l}.attn_output.weight"), &[HIDDEN, HIDDEN], QuantType::Q4_K, lw.o_bytes).unwrap();
            w.add_f32(format!("blk.{l}.ffn_norm.weight"), &[HIDDEN], &lw.ffn_norm_f32).unwrap();
            w.add_quantized(format!("blk.{l}.ffn_gate.weight"), &[INTER_TP, HIDDEN], QuantType::Q4_K, g_b).unwrap();
            w.add_quantized(format!("blk.{l}.ffn_up.weight"), &[INTER_TP, HIDDEN], QuantType::Q4_K, u_b).unwrap();
            w.add_quantized(format!("blk.{l}.ffn_down.weight"), &[HIDDEN, INTER_TP], QuantType::Q4_K, d_b).unwrap();
        }
        w.write_to_file(&gguf_path).unwrap();

        let (mut r_single, _, _) = Model::load(&gguf_path).unwrap().into_runner_with_kv_dtype(64, DType::F32).unwrap();
        let (mut r_tp, _, _) = Model::load(&gguf_path).unwrap().into_runner_with_kv_dtype(64, DType::F32).unwrap();
        let coll = Arc::new(Collective::open(2).unwrap());
        let tp_plan = build_2rank_tp_plan(&r_tp);
        r_tp.attach_distributed(coll, &tp_plan).unwrap();

        let prompt = [1u32, 4, 7, 11];
        let pf_s = r_single.forward_prefill_last(&prompt, 0).unwrap();
        let pf_tp = r_tp.forward_prefill_last(&prompt, 0).unwrap();
        let max_pf = pf_s.to_f32_vec().unwrap().iter().zip(pf_tp.to_f32_vec().unwrap()).map(|(a, b)| (*a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_pf <= 1e-3, "Q4_K TP Prefill logits mismatch: max_diff={max_pf}");

        let mut g_cfg = GenerationConfig {
            max_new_tokens: 4,
            sampler: SamplerConfig::greedy(),
            stop_token_ids: vec![VOCAB as u32 + 100],
            ..GenerationConfig::default()
        };
        let stats_single = r_single.generate(&prompt, &g_cfg, |_| true).unwrap();
        g_cfg.distributed_ranks = None; // runtime already attached
        let stats_tp = r_tp.generate(&prompt, &g_cfg, |_| true).unwrap();
        assert_eq!(stats_tp.tp_mlp_ranks, vec![0, 1]);
        assert_eq!(stats_tp.tokens, stats_single.tokens, "Q4_K TP generated tokens must match 100%");
        let num_steps = (1 + stats_tp.generated_tokens.saturating_sub(1)) as u64;
        assert_eq!(stats_tp.tp_allreduce_count, (LAYERS as u64) * num_steps);
    }

    // 2. Safetensors F16 and F32 TP MLP parity
    {
        let (embd_f32, _) = make_deterministic_vec_f32(VOCAB * HIDDEN, 0.0, 0.05, 14_000);
        let (norm_f32, _) = make_deterministic_vec_f32(HIDDEN, 1.0, 0.08, 14_100);
        let cfg_json = format!(
            r#"{{
                "model_type": "qwen2",
                "vocab_size": {VOCAB},
                "hidden_size": {HIDDEN},
                "intermediate_size": {INTER_TP},
                "num_hidden_layers": {LAYERS},
                "num_attention_heads": {HEADS},
                "num_key_value_heads": {KV_HEADS},
                "head_dim": {HEAD_DIM},
                "rms_norm_eps": {EPS},
                "rope_theta": 100000.0,
                "tie_word_embeddings": true
            }}"#
        );
        fs::write(hf_dir.join("config.json"), cfg_json).unwrap();
        write_simple_hf_tokenizer(&hf_dir.join("tokenizer.json"));
        let mut sw = SafetensorsWriter::new();
        sw.add_f32("model.embed_tokens.weight", &[VOCAB, HIDDEN], &embd_f32);
        sw.add_f32("model.norm.weight", &[HIDDEN], &norm_f32);
        for l in 0..LAYERS {
            let s = 14_200 + (l as u64) * 50;
            let p = format!("model.layers.{l}");
            sw.add_f32(format!("{p}.input_layernorm.weight"), &[HIDDEN], &make_deterministic_vec_f32(HIDDEN, 1.0, 0.08, s + 1).0);
            sw.add_f32(format!("{p}.self_attn.q_proj.weight"), &[HIDDEN, HIDDEN], &make_deterministic_vec_f32(HIDDEN * HIDDEN, 0.0, 0.04, s + 2).0);
            sw.add_f32(format!("{p}.self_attn.k_proj.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], &make_deterministic_vec_f32(KV_HEADS * HEAD_DIM * HIDDEN, 0.0, 0.04, s + 3).0);
            sw.add_f32(format!("{p}.self_attn.v_proj.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], &make_deterministic_vec_f32(KV_HEADS * HEAD_DIM * HIDDEN, 0.0, 0.04, s + 4).0);
            sw.add_f32(format!("{p}.self_attn.o_proj.weight"), &[HIDDEN, HIDDEN], &make_deterministic_vec_f32(HIDDEN * HIDDEN, 0.0, 0.04, s + 5).0);
            sw.add_f32(format!("{p}.post_attention_layernorm.weight"), &[HIDDEN], &make_deterministic_vec_f32(HIDDEN, 1.0, 0.08, s + 6).0);
            sw.add_f32(format!("{p}.mlp.gate_proj.weight"), &[INTER_TP, HIDDEN], &make_deterministic_vec_f32(INTER_TP * HIDDEN, 0.0, 0.04, s + 7).0);
            sw.add_f32(format!("{p}.mlp.up_proj.weight"), &[INTER_TP, HIDDEN], &make_deterministic_vec_f32(INTER_TP * HIDDEN, 0.0, 0.04, s + 8).0);
            sw.add_f32(format!("{p}.mlp.down_proj.weight"), &[HIDDEN, INTER_TP], &make_deterministic_vec_f32(HIDDEN * INTER_TP, 0.0, 0.04, s + 9).0);
        }
        sw.write_to_file(hf_dir.join("model.safetensors")).unwrap();

        for w_dtype in [DType::F16, DType::F32] {
            let (mut r_single, _, _) = Model::load_with_dtype(&hf_dir, w_dtype).unwrap().into_runner_with_kv_dtype(64, DType::F32).unwrap();
            let (mut r_tp, _, _) = Model::load_with_dtype(&hf_dir, w_dtype).unwrap().into_runner_with_kv_dtype(64, DType::F32).unwrap();
            let coll = Arc::new(Collective::open(2).unwrap());
            let tp_plan = build_2rank_tp_plan(&r_tp);
            r_tp.attach_distributed(coll, &tp_plan).unwrap();

            let prompt = [2u32, 5, 8, 12];
            let pf_s = r_single.forward_prefill_last(&prompt, 0).unwrap();
            let pf_tp = r_tp.forward_prefill_last(&prompt, 0).unwrap();
            let max_pf = pf_s.to_f32_vec().unwrap().iter().zip(pf_tp.to_f32_vec().unwrap()).map(|(a, b)| (*a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_pf <= 1e-3, "{w_dtype:?} TP Prefill parity failed: max_diff={max_pf}");

            let tok = r_single.greedy_next_token_id(&pf_s).unwrap();
            let dec_s = r_single.forward_token(tok, prompt.len()).unwrap();
            let dec_tp = r_tp.forward_token(tok, prompt.len()).unwrap();
            let max_dec = dec_s.to_f32_vec().unwrap().iter().zip(dec_tp.to_f32_vec().unwrap()).map(|(a, b)| (*a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_dec <= 1e-3, "{w_dtype:?} TP Decode parity failed: max_diff={max_dec}");
        }
    }

    let _ = fs::remove_file(&gguf_path);
    let _ = fs::remove_dir_all(&hf_dir);
}

#[test]
fn persistent_zero_reupload_split_kv_decode_proof() {
    // Test C: Run 5 consecutive Decode steps (T = 10..14) with 3 persistent Split-KV workers
    // (GPU 0 + Reclaimed GPU 1 + Host CPU). Assert uploaded bytes per Decode step equals strictly
    // 1 token's KV bytes (O(1), zero full-cache re-upload) and logits match f64 reference <= 1e-3.
    let mut path = std::env::temp_dir();
    path.push("hc4x_test_17b_persistent_splitkv.gguf");

    let (embd_bytes, embd_f64) = make_deterministic_q6_k(VOCAB, HIDDEN, 15_100);
    let (norm_f32, norm_f64) = make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, 15_200);
    let layers_s: Vec<_> = (0..LAYERS).map(|l| build_synth_layer_quant(15_300 + (l as u64) * 100)).collect();

    let mut w = GgufWriter::new();
    w.set_metadata("general.architecture", GgufValue::String("qwen2".into()));
    w.set_metadata("qwen2.vocab_size", GgufValue::U32(VOCAB as u32));
    w.set_metadata("qwen2.embedding_length", GgufValue::U32(HIDDEN as u32));
    w.set_metadata("qwen2.feed_forward_length", GgufValue::U32(INTER as u32));
    w.set_metadata("qwen2.block_count", GgufValue::U32(LAYERS as u32));
    w.set_metadata("qwen2.attention.head_count", GgufValue::U32(HEADS as u32));
    w.set_metadata("qwen2.attention.head_count_kv", GgufValue::U32(KV_HEADS as u32));
    w.set_metadata("qwen2.attention.key_length", GgufValue::U32(HEAD_DIM as u32));
    w.set_metadata("qwen2.attention.layer_norm_rms_epsilon", GgufValue::F32(EPS));
    w.set_metadata("qwen2.rope.freq_base", GgufValue::F32(100_000.0));
    w.set_metadata("qwen2.context_length", GgufValue::U32(64));
    write_simple_gpt2_gguf_tokenizer(&mut w);
    w.add_quantized("token_embd.weight", &[VOCAB, HIDDEN], QuantType::Q6_K, embd_bytes).unwrap();
    w.add_f32("output_norm.weight", &[HIDDEN], &norm_f32).unwrap();
    for (l, lw) in layers_s.iter().enumerate() {
        w.add_f32(format!("blk.{l}.attn_norm.weight"), &[HIDDEN], &lw.attn_norm_f32).unwrap();
        w.add_quantized(format!("blk.{l}.attn_q.weight"), &[HIDDEN, HIDDEN], QuantType::Q4_K, lw.q_bytes.clone()).unwrap();
        w.add_quantized(format!("blk.{l}.attn_k.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, lw.k_bytes.clone()).unwrap();
        w.add_quantized(format!("blk.{l}.attn_v.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, lw.v_bytes.clone()).unwrap();
        w.add_quantized(format!("blk.{l}.attn_output.weight"), &[HIDDEN, HIDDEN], QuantType::Q4_K, lw.o_bytes.clone()).unwrap();
        w.add_f32(format!("blk.{l}.ffn_norm.weight"), &[HIDDEN], &lw.ffn_norm_f32).unwrap();
        w.add_quantized(format!("blk.{l}.ffn_gate.weight"), &[INTER, HIDDEN], QuantType::Q4_K, lw.gate_bytes.clone()).unwrap();
        w.add_quantized(format!("blk.{l}.ffn_up.weight"), &[INTER, HIDDEN], QuantType::Q4_K, lw.up_bytes.clone()).unwrap();
        w.add_quantized(format!("blk.{l}.ffn_down.weight"), &[HIDDEN, INTER], QuantType::Q4_K, lw.down_bytes.clone()).unwrap();
    }
    w.write_to_file(&path).unwrap();

    let model = Model::load(&path).unwrap();
    let cfg = model.config.clone();
    let (mut runner, _, _) = model.into_runner_with_kv_dtype(64, DType::F32).unwrap();

    let t4 = DeviceProfileC {
        rank: 0,
        vendor_id: 0x10DE,
        device_id: 0x1EB8,
        device_type: 2,
        vram_bytes: 15 * 1024 * 1024 * 1024,
        compute_gflops: 3000.0,
        vram_bandwidth_gbps: 256.0,
    };
    let mut t4_1 = t4;
    t4_1.rank = 1;
    let devices = [t4, t4_1];
    let links = [
        LinkInfo { src_rank: 0, dst_rank: 1, bandwidth_gbps: 10.0, transport: TRANSPORT_HOST_STAGED, loopback: 0, latency_us: 20.0 },
        LinkInfo { src_rank: 1, dst_rank: 0, bandwidth_gbps: 10.0, transport: TRANSPORT_HOST_STAGED, loopback: 0, latency_us: 20.0 },
    ];
    let mut plan = runner.plan_phase(&devices, &links, 1, 16, HostCpuProfile::disabled()).unwrap();
    plan.tp_plan.active_ranks = vec![0];
    plan.split_kv_assignments = vec![
        SplitKvAssignment { rank: 0, role: DeviceRole::TensorParallel, kv_tokens: 6, estimated_local_attn_ms: 0.1, estimated_comm_ms: 0.0, estimated_total_ms: 0.1, kv_memory_bytes: 4096 },
        SplitKvAssignment { rank: 1, role: DeviceRole::SplitKvReclaimed, kv_tokens: 6, estimated_local_attn_ms: 0.1, estimated_comm_ms: 0.0, estimated_total_ms: 0.1, kv_memory_bytes: 4096 },
        SplitKvAssignment { rank: HOST_CPU_RANK, role: DeviceRole::CpuInPlace, kv_tokens: 4, estimated_local_attn_ms: 0.1, estimated_comm_ms: 0.0, estimated_total_ms: 0.1, kv_memory_bytes: 2048 },
    ];

    let coll = Arc::new(Collective::open(2).unwrap());
    runner.attach_distributed(coll, &plan).unwrap();

    // Prefill 9 tokens (positions 0..8), then run 5 consecutive Decode steps (positions 9..13 => T = 10..14)
    let mut seq = vec![1u32, 3, 5, 7, 9, 11, 13, 15, 17];
    let pf_logits = runner.forward_prefill_last(&seq, 0).unwrap();
    let mut cur_tok = runner.greedy_next_token_id(&pf_logits).unwrap();
    let one_tok_kv_bytes = (2 * KV_HEADS * HEAD_DIM * 4 * LAYERS) as u64;

    let mut gpu_decode_logits = Vec::new();
    for pos in 9..14 {
        seq.push(cur_tok);
        let (_, _, skv_workers, up_before) = runner.distributed_stats();
        assert_eq!(skv_workers, 3);
        let logits = runner.forward_token(cur_tok, pos).unwrap();
        let (_, _, _, up_after) = runner.distributed_stats();
        assert_eq!(
            up_after - up_before,
            one_tok_kv_bytes,
            "pos={pos} (T={}): Split-KV upload must be strictly O(1) = {one_tok_kv_bytes} bytes, got {}",
            pos + 1,
            up_after - up_before
        );
        cur_tok = runner.greedy_next_token_id(&logits).unwrap();
        gpu_decode_logits.push((pos, logits.to_f32_vec().unwrap()));
    }

    let ref_layers: Vec<RefLayer<'_>> = layers_s
        .iter()
        .map(|lw| RefLayer {
            attn_norm: &lw.attn_norm_f64,
            post_attn_norm: None,
            q_proj: &lw.q_f64,
            k_proj: &lw.k_f64,
            v_proj: &lw.v_f64,
            o_proj: &lw.o_f64,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm: None,
            k_norm: None,
            ffn_norm: &lw.ffn_norm_f64,
            post_ffn_norm: None,
            gate_proj: &lw.gate_f64,
            up_proj: &lw.up_f64,
            down_proj: &lw.down_f64,
        })
        .collect();
    let ref_all = ref_transformer_forward_all(&cfg, &embd_f64, &norm_f64, &embd_f64, &ref_layers, &seq);
    for (pos, got_row) in gpu_decode_logits {
        let max_diff = got_row
            .iter()
            .zip(&ref_all[pos])
            .map(|(a, b)| (*a as f64 - *b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_diff <= 1e-3, "persistent Split-KV decode T={} parity failed: max_diff={max_diff}", pos + 1);
    }

    let _ = fs::remove_file(&path);
}

#[test]
fn zero_vram_leak_f16_kv_and_distributed_runner_drop() {
    // Test D: Assert zero leaked VRAM tensors after dropping both F16-KV single-GPU
    // and distributed multi-GPU LlmRunner instances.
    const INTER_D: usize = 512;
    let mut path = std::env::temp_dir();
    path.push("hc4x_test_17b_vram_leak.gguf");

    let (embd_bytes, _) = make_deterministic_q6_k(VOCAB, HIDDEN, 16_100);
    let (norm_f32, _) = make_deterministic_vec_f32(HIDDEN, 1.0, 0.1, 16_200);
    let lw = build_synth_layer_quant(16_300);
    let (g_b, _) = make_deterministic_q4_k(INTER_D, HIDDEN, 16_400);
    let (u_b, _) = make_deterministic_q4_k(INTER_D, HIDDEN, 16_410);
    let (d_b, _) = make_deterministic_q4_k(HIDDEN, INTER_D, 16_420);

    let mut w = GgufWriter::new();
    w.set_metadata("general.architecture", GgufValue::String("qwen2".into()));
    w.set_metadata("qwen2.vocab_size", GgufValue::U32(VOCAB as u32));
    w.set_metadata("qwen2.embedding_length", GgufValue::U32(HIDDEN as u32));
    w.set_metadata("qwen2.feed_forward_length", GgufValue::U32(INTER_D as u32));
    w.set_metadata("qwen2.block_count", GgufValue::U32(1));
    w.set_metadata("qwen2.attention.head_count", GgufValue::U32(HEADS as u32));
    w.set_metadata("qwen2.attention.head_count_kv", GgufValue::U32(KV_HEADS as u32));
    w.set_metadata("qwen2.attention.key_length", GgufValue::U32(HEAD_DIM as u32));
    w.set_metadata("qwen2.attention.layer_norm_rms_epsilon", GgufValue::F32(EPS));
    w.set_metadata("qwen2.rope.freq_base", GgufValue::F32(100_000.0));
    w.set_metadata("qwen2.context_length", GgufValue::U32(64));
    write_simple_gpt2_gguf_tokenizer(&mut w);
    w.add_quantized("token_embd.weight", &[VOCAB, HIDDEN], QuantType::Q6_K, embd_bytes).unwrap();
    w.add_f32("output_norm.weight", &[HIDDEN], &norm_f32).unwrap();
    w.add_f32("blk.0.attn_norm.weight", &[HIDDEN], &lw.attn_norm_f32).unwrap();
    w.add_quantized("blk.0.attn_q.weight", &[HIDDEN, HIDDEN], QuantType::Q4_K, lw.q_bytes).unwrap();
    w.add_quantized("blk.0.attn_k.weight", &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, lw.k_bytes).unwrap();
    w.add_quantized("blk.0.attn_v.weight", &[KV_HEADS * HEAD_DIM, HIDDEN], QuantType::Q4_K, lw.v_bytes).unwrap();
    w.add_quantized("blk.0.attn_output.weight", &[HIDDEN, HIDDEN], QuantType::Q4_K, lw.o_bytes).unwrap();
    w.add_f32("blk.0.ffn_norm.weight", &[HIDDEN], &lw.ffn_norm_f32).unwrap();
    w.add_quantized("blk.0.ffn_gate.weight", &[INTER_D, HIDDEN], QuantType::Q4_K, g_b).unwrap();
    w.add_quantized("blk.0.ffn_up.weight", &[INTER_D, HIDDEN], QuantType::Q4_K, u_b).unwrap();
    w.add_quantized("blk.0.ffn_down.weight", &[HIDDEN, INTER_D], QuantType::Q4_K, d_b).unwrap();
    w.write_to_file(&path).unwrap();

    let engine = Engine::init().unwrap();
    // Warm up slab pool once
    {
        let m = Model::load(&path).unwrap();
        let (mut r, _, _) = m.into_runner(16).unwrap();
        let l = r.forward_prefill_last(&[2, 3], 0).unwrap();
        let _ = r.greedy_next_token_id(&l).unwrap();
    }
    engine.synchronize().unwrap();
    let mem_before = engine.memory_stats().unwrap();

    // 1. Single-GPU F16-KV runner
    {
        let m = Model::load(&path).unwrap();
        let (mut r, _, _) = m.into_runner(16).unwrap();
        assert_eq!(r.kv_dtype(), DType::F16);
        let l = r.forward_prefill_last(&[2, 3, 4], 0).unwrap();
        let t = r.greedy_next_token_id(&l).unwrap();
        let d = r.forward_token(t, 3).unwrap();
        let _ = r.greedy_next_token_id(&d).unwrap();
    }

    // 2. Distributed multi-GPU runner (TP MLP + Persistent Split-KV)
    {
        let m = Model::load(&path).unwrap();
        let (mut r, _, _) = m.into_runner(16).unwrap();
        let t4 = DeviceProfileC {
            rank: 0,
            vendor_id: 0x10DE,
            device_id: 0x1EB8,
            device_type: 2,
            vram_bytes: 15 * 1024 * 1024 * 1024,
            compute_gflops: 3000.0,
            vram_bandwidth_gbps: 256.0,
        };
        let mut t4_1 = t4;
        t4_1.rank = 1;
        let devices = [t4, t4_1];
        let links = [
            LinkInfo { src_rank: 0, dst_rank: 1, bandwidth_gbps: 10.0, transport: TRANSPORT_HOST_STAGED, loopback: 0, latency_us: 20.0 },
            LinkInfo { src_rank: 1, dst_rank: 0, bandwidth_gbps: 10.0, transport: TRANSPORT_HOST_STAGED, loopback: 0, latency_us: 20.0 },
        ];
        let mut plan = r.plan_phase(&devices, &links, 8, 16, HostCpuProfile::disabled()).unwrap();
        plan.tp_plan.active_ranks = vec![0, 1];
        plan.tp_plan.allocations = vec![
            ShardAllocation { rank: 0, units: 256, share_ratio: 0.5, estimated_compute_ms: 0.1, estimated_memory_bytes: 0, excluded_as_straggler: false, vram_units: 256, host_stream_units: 0, disk_stream_units: 0, cpu_in_place_units: 0 },
            ShardAllocation { rank: 1, units: 256, share_ratio: 0.5, estimated_compute_ms: 0.1, estimated_memory_bytes: 0, excluded_as_straggler: false, vram_units: 256, host_stream_units: 0, disk_stream_units: 0, cpu_in_place_units: 0 },
        ];
        plan.split_kv_assignments = vec![
            SplitKvAssignment { rank: 0, role: DeviceRole::TensorParallel, kv_tokens: 8, estimated_local_attn_ms: 0.1, estimated_comm_ms: 0.0, estimated_total_ms: 0.1, kv_memory_bytes: 4096 },
            SplitKvAssignment { rank: 1, role: DeviceRole::SplitKvReclaimed, kv_tokens: 8, estimated_local_attn_ms: 0.1, estimated_comm_ms: 0.0, estimated_total_ms: 0.1, kv_memory_bytes: 4096 },
        ];
        let coll = Arc::new(Collective::open(2).unwrap());
        r.attach_distributed(coll, &plan).unwrap();
        let l = r.forward_prefill_last(&[2, 3, 4], 0).unwrap();
        let t = r.greedy_next_token_id(&l).unwrap();
        let d = r.forward_token(t, 3).unwrap();
        let _ = r.greedy_next_token_id(&d).unwrap();
    }

    engine.synchronize().unwrap();
    let mem_after = engine.memory_stats().unwrap();
    assert_eq!(mem_after.tensors_device, mem_before.tensors_device, "leaked device tensors after runner drop");
    assert_eq!(mem_after.vram_used, mem_before.vram_used, "leaked VRAM bytes after runner drop");

    let _ = fs::remove_file(&path);
}

