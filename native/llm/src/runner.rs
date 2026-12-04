//! 100% GPU Transformer inference runner (`LlmRunner`) supporting:
//! - Qwen3 (per-head QK-RMSNorm, optional biases, explicit head_dim)
//! - Qwen2 / Qwen2.5 (QKV biases)
//! - Llama 3 / SmolLM2 / Mistral (interleaved GGUF RoPE & NeoX HF RoPE)
//! - Dense Gemma 2 / 3 / 4 (embed scale sqrt(d), 4-norm per layer, GeGLU,
//!   sliding-window attention, attention & final logit softcapping)
//! - 4-byte GPU greedy argmax (`Nn::argmax_rows`), VRAM KV caches, `Engine::open_batch()`,
//!   and Live Prefill -> Decode Auto-Morphing + Split-KV Reclamation via `Optimizer::plan_roles`.

use std::time::Instant;

use hc4rs::{
    Collective, Cpu, DType, DeviceProfileC, Engine, Hc4jError, Hc4jResult, HostCpuProfile, Linalg, LinkInfo, Nn,
    Optimizer, RolePlan, SplitKvSpec, Tensor, WorkloadSpec,
};

use crate::config::ModelConfig;
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::{StreamDecoder, Tokenizer};
use crate::weights::ModelWeights;

/// Generation parameters for [`LlmRunner::generate`].
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub sampler: SamplerConfig,
    pub stop_token_ids: Vec<u32>,
    pub enable_auto_morph: bool,
    pub distributed_ranks: Option<u32>,
    pub host_cpu: HostCpuProfile,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            sampler: SamplerConfig::default(),
            stop_token_ids: Vec::new(),
            enable_auto_morph: true,
            distributed_ranks: None,
            host_cpu: HostCpuProfile::disabled(),
        }
    }
}

/// Telemetry returned by [`LlmRunner::generate`].
#[derive(Debug, Clone)]
pub struct GenerationStats {
    pub tokens: Vec<u32>,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_tok_per_sec: f64,
    pub decode_tok_per_sec: f64,
    pub prefill_regime: String,
    pub decode_regime: String,
    pub reclaimed_kv_gpus: u32,
    pub finish_reason: String,
    pub live_vram_bytes: u64,
    pub morph_trace: Vec<String>,
}

/// 100% GPU stateful Transformer runner with VRAM-resident KV caches.
pub struct LlmRunner {
    engine: Engine,
    config: ModelConfig,
    weights: ModelWeights,
    k_caches: Vec<Tensor>,
    v_caches: Vec<Tensor>,
    max_seq_len: usize,
    cur_pos: usize,
}

impl LlmRunner {
    pub fn new(config: ModelConfig, weights: ModelWeights, max_seq_len: usize) -> Hc4jResult<Self> {
        let engine = Engine::init()?;
        let cap = max_seq_len.max(1).min(config.max_position_embeddings.max(1));
        let mut k_caches = Vec::with_capacity(config.num_hidden_layers);
        let mut v_caches = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            k_caches.push(Tensor::zeros(&[config.num_key_value_heads, cap, config.head_dim], DType::F32)?);
            v_caches.push(Tensor::zeros(&[config.num_key_value_heads, cap, config.head_dim], DType::F32)?);
        }
        Ok(Self {
            engine,
            config,
            weights,
            k_caches,
            v_caches,
            max_seq_len: cap,
            cur_pos: 0,
        })
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn weights(&self) -> &ModelWeights {
        &self.weights
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn current_pos(&self) -> usize {
        self.cur_pos
    }

    /// Resets sequence position (`cur_pos = 0`) without reallocating VRAM KV caches.
    pub fn reset(&mut self) {
        self.cur_pos = 0;
    }

    /// Resets KV-cache cursor cleanly for a new conversation or request.
    pub fn reset_kv_cache(&mut self) {
        self.cur_pos = 0;
    }

    /// Runs a single token at `pos` (`decode`) returning logits `[1, vocab_size]` on GPU.
    pub fn forward_token(&mut self, token: u32, pos: usize) -> Hc4jResult<Tensor> {
        self.forward_batch(&[token], pos)
    }

    /// Runs a prompt batch or single decode token starting at `pos` on GPU,
    /// returning logits `[seq_len, vocab_size]` on GPU.
    pub fn forward_batch(&mut self, tokens: &[u32], pos: usize) -> Hc4jResult<Tensor> {
        self.forward_batch_internal(tokens, pos, false, None)
    }

    /// Runs batched prompt prefill returning ONLY the final token's logits `[1, vocab_size]` on GPU,
    /// slicing hidden states before `output_norm` and `lm_head`.
    pub fn forward_prefill_last(&mut self, tokens: &[u32], pos: usize) -> Hc4jResult<Tensor> {
        self.forward_batch_internal(tokens, pos, true, None)
    }

    /// Runs a single decode step distributing attention KV shards via `Collective` + `RolePlan`.
    pub fn forward_token_collective(
        &mut self,
        token: u32,
        pos: usize,
        collective: &Collective,
        plan: &RolePlan,
    ) -> Hc4jResult<Tensor> {
        self.forward_batch_internal(&[token], pos, true, Some((collective, plan)))
    }

    fn forward_batch_internal(
        &mut self,
        tokens: &[u32],
        pos: usize,
        last_only: bool,
        collective_ctx: Option<(&Collective, &RolePlan)>,
    ) -> Hc4jResult<Tensor> {
        let seq_len = tokens.len();
        if seq_len == 0 {
            return Err(Hc4jError::InvalidParam("forward_batch requires at least 1 token"));
        }
        let total_len = pos + seq_len;
        if total_len > self.max_seq_len {
            return Err(Hc4jError::InvalidParam("sequence exceeds max_seq_len KV cache capacity"));
        }

        let i32_tokens: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let token_ids = Tensor::from_i32(&i32_tokens, &[seq_len])?;

        let need_global_mask = seq_len > 1;
        let global_mask = if need_global_mask {
            Some(build_attention_mask(
                seq_len,
                pos,
                total_len,
                0,
                self.config.num_attention_heads,
            )?)
        } else {
            None
        };

        let sliding_win = self.config.sliding_window.unwrap_or(0);
        let need_sliding_mask = sliding_win > 0 && (seq_len > 1 || total_len > sliding_win);
        let sliding_mask = if need_sliding_mask {
            Some(build_attention_mask(
                seq_len,
                pos,
                total_len,
                sliding_win,
                self.config.num_attention_heads,
            )?)
        } else {
            None
        };

        // Batch ALL GPU compute dispatches (both Prefill and single-token Decode) into one stream window.
        let _batch_guard = if collective_ctx.is_none() {
            Some(self.engine.open_batch()?)
        } else {
            None
        };

        let mut x = self.weights.token_embd.embedding(&token_ids)?; // [S, hidden]
        if (self.config.embed_scale - 1.0).abs() > 1e-6 {
            x = x.mul_scalar(self.config.embed_scale)?;
        }

        let q_dim = self.config.num_attention_heads * self.config.head_dim;
        let attn_scale = 1.0f32 / (self.config.head_dim as f32).sqrt();
        let gqa_ratio = self.config.gqa_ratio();

        for layer_idx in 0..self.config.num_hidden_layers {
            let lw = &self.weights.layers[layer_idx];
            let residual = x;

            // 1. Pre-attention RMSNorm
            let h = Nn::rms_norm(&residual, Some(&lw.attn_norm), self.config.rms_norm_eps)?;

            // 2. Q / K / V linear projections (quantized / F16 / F32 transparently)
            let q_proj = lw.q_proj.linear_transposed(&h, lw.q_bias.as_ref())?; // [S, q_dim]
            let k_proj = lw.k_proj.linear_transposed(&h, lw.k_bias.as_ref())?; // [S, kv_dim]
            let v_proj = lw.v_proj.linear_transposed(&h, lw.v_bias.as_ref())?; // [S, kv_dim]

            let mut q_3d = q_proj.reshape(&[seq_len, self.config.num_attention_heads, self.config.head_dim])?;
            let mut k_3d = k_proj.reshape(&[seq_len, self.config.num_key_value_heads, self.config.head_dim])?;
            let v_3d = v_proj.reshape(&[seq_len, self.config.num_key_value_heads, self.config.head_dim])?;

            // Optional per-head QK-RMSNorm (Qwen3 / Gemma 3 & 4) BEFORE RoPE!
            if let Some(q_norm) = &lw.q_norm {
                q_3d = Nn::rms_norm(&q_3d, Some(q_norm), self.config.rms_norm_eps)?;
            }
            if let Some(k_norm) = &lw.k_norm {
                k_3d = Nn::rms_norm(&k_3d, Some(k_norm), self.config.rms_norm_eps)?;
            }

            // 3. Rotary Position Embeddings (interleaved for GGUF Llama/Mistral, NeoX otherwise)
            let theta = self.config.layer_rope_theta(layer_idx);
            let q_rope = Nn::rope_with_mode(&q_3d, pos as u32, theta, self.config.rope_interleaved)?;
            let k_rope = Nn::rope_with_mode(&k_3d, pos as u32, theta, self.config.rope_interleaved)?;

            // 4. Append K & V into VRAM caches [num_kv_heads, max_seq_len, head_dim]
            Nn::kv_cache_append(&self.k_caches[layer_idx], &k_rope, pos as u32)?;
            Nn::kv_cache_append(&self.v_caches[layer_idx], &v_3d, pos as u32)?;

            // 5. Attention
            let is_sliding = self.config.is_sliding_layer(layer_idx);
            let sliding_blocks_fused = is_sliding && sliding_win > 0 && total_len > sliding_win;
            let attn_flat = if let Some((coll, plan)) = collective_ctx
                && seq_len == 1
                && self.config.attn_logit_softcap.is_none()
                && !sliding_blocks_fused
            {
                self.run_split_kv_decode(coll, plan, layer_idx, &q_rope, total_len, attn_scale)?
            } else if seq_len == 1 && self.config.attn_logit_softcap.is_none() && !sliding_blocks_fused {
                Nn::fused_gqa_decode_attn(
                    &q_rope,
                    &self.k_caches[layer_idx],
                    &self.v_caches[layer_idx],
                    total_len as u32,
                    attn_scale,
                )?
            } else {
                // General GPU batched path (Prefill S>1, attention softcap, or active sliding window)
                let k_slice = self.k_caches[layer_idx].slice_ranges(&[
                    (0, self.config.num_key_value_heads),
                    (0, total_len),
                    (0, self.config.head_dim),
                ])?;
                let v_slice = self.v_caches[layer_idx].slice_ranges(&[
                    (0, self.config.num_key_value_heads),
                    (0, total_len),
                    (0, self.config.head_dim),
                ])?;

                let (k_heads, v_heads) = if gqa_ratio == 1 {
                    (k_slice, v_slice)
                } else {
                    let k_exp = k_slice
                        .unsqueeze(1)?
                        .broadcast_to(&[
                            self.config.num_key_value_heads,
                            gqa_ratio,
                            total_len,
                            self.config.head_dim,
                        ])?
                        .contiguous()?
                        .reshape(&[self.config.num_attention_heads, total_len, self.config.head_dim])?;
                    let v_exp = v_slice
                        .unsqueeze(1)?
                        .broadcast_to(&[
                            self.config.num_key_value_heads,
                            gqa_ratio,
                            total_len,
                            self.config.head_dim,
                        ])?
                        .contiguous()?
                        .reshape(&[self.config.num_attention_heads, total_len, self.config.head_dim])?;
                    (k_exp, v_exp)
                };

                let q_heads = q_rope.permute(&[1, 0, 2])?; // [num_heads, S, head_dim]
                let k_heads_t = k_heads.permute(&[0, 2, 1])?; // [num_heads, head_dim, total_len]
                let mut scores = Linalg::matmul_batched(&q_heads, &k_heads_t)?.mul_scalar(attn_scale)?;

                if let Some(cap) = self.config.attn_logit_softcap
                    && cap > 0.0
                {
                    scores = scores.mul_scalar(1.0 / cap)?.tanh()?.mul_scalar(cap)?;
                }

                let mask = if is_sliding && sliding_win > 0 {
                    sliding_mask.as_ref()
                } else {
                    global_mask.as_ref()
                };
                if let Some(m) = mask {
                    scores = scores.add(m)?;
                }

                let probs = Nn::softmax(&scores)?; // [num_heads, S, total_len]
                let ctx = Linalg::matmul_batched(&probs, &v_heads)?; // [num_heads, S, head_dim]
                ctx.permute(&[1, 0, 2])?
                    .contiguous()?
                    .reshape(&[seq_len, q_dim])?
            };

            let mut attn_proj = lw.o_proj.linear_transposed(&attn_flat, lw.o_bias.as_ref())?;
            if let Some(post_attn_norm) = &lw.post_attn_norm {
                attn_proj = Nn::rms_norm(&attn_proj, Some(post_attn_norm), self.config.rms_norm_eps)?;
            }
            let h_mid = residual.add(&attn_proj)?;

            // 6. Pre-FFN RMSNorm + SwiGLU / GeGLU + Optional Post-FFN RMSNorm
            let ffn_in = Nn::rms_norm(&h_mid, Some(&lw.ffn_norm), self.config.rms_norm_eps)?;
            let gate = lw.gate_proj.linear_transposed(&ffn_in, None)?;
            let up = lw.up_proj.linear_transposed(&ffn_in, None)?;
            let act_gate = if self.config.use_geglu {
                Nn::gelu(&gate)?
            } else {
                Nn::silu(&gate)?
            };
            let ffn_hidden = act_gate.mul(&up)?;
            let mut ffn_out = lw.down_proj.linear_transposed(&ffn_hidden, None)?;
            if let Some(post_ffn_norm) = &lw.post_ffn_norm {
                ffn_out = Nn::rms_norm(&ffn_out, Some(post_ffn_norm), self.config.rms_norm_eps)?;
            }
            x = h_mid.add(&ffn_out)?;
        }

        self.cur_pos = total_len;

        // 7. Slice last token BEFORE Final RMSNorm & LM head when only next-token logits are needed
        let x_for_head = if last_only && seq_len > 1 {
            x.slice_ranges(&[(seq_len - 1, seq_len), (0, self.config.hidden_size)])?
                .contiguous()?
        } else {
            x
        };
        let norm_out = Nn::rms_norm(&x_for_head, Some(&self.weights.output_norm), self.config.rms_norm_eps)?;
        let mut logits = self.weights.lm_head().linear_transposed(&norm_out, None)?;
        if let Some(cap) = self.config.final_logit_softcap
            && cap > 0.0
        {
            logits = logits.mul_scalar(1.0 / cap)?.tanh()?.mul_scalar(cap)?;
        }
        Ok(logits)
    }

    fn run_split_kv_decode(
        &self,
        collective: &Collective,
        plan: &RolePlan,
        layer_idx: usize,
        q_rope: &Tensor,
        total_len: usize,
        scale: f32,
    ) -> Hc4jResult<Tensor> {
        let q_host = q_rope.contiguous()?.to_f32_vec()?;
        let k_all = self.k_caches[layer_idx]
            .slice_ranges(&[
                (0, self.config.num_key_value_heads),
                (0, total_len),
                (0, self.config.head_dim),
            ])?
            .contiguous()?
            .to_f32_vec()?;
        let v_all = self.v_caches[layer_idx]
            .slice_ranges(&[
                (0, self.config.num_key_value_heads),
                (0, total_len),
                (0, self.config.head_dim),
            ])?
            .contiguous()?
            .to_f32_vec()?;

        let mut part_os: Vec<Vec<f32>> = Vec::new();
        let mut part_stats: Vec<Vec<f32>> = Vec::new();
        let q_elems = self.config.num_attention_heads * self.config.head_dim;
        let stats_elems = self.config.num_attention_heads * 2;
        let mut tok_cursor = 0usize;

        for assign in &plan.split_kv_assignments {
            let local_tokens = (assign.kv_tokens as usize).min(total_len.saturating_sub(tok_cursor));
            if local_tokens == 0 {
                continue;
            }
            let tok_end = tok_cursor + local_tokens;
            let k_shard = slice_kv_tokens(
                &k_all,
                self.config.num_key_value_heads,
                total_len,
                self.config.head_dim,
                tok_cursor,
                tok_end,
            );
            let v_shard = slice_kv_tokens(
                &v_all,
                self.config.num_key_value_heads,
                total_len,
                self.config.head_dim,
                tok_cursor,
                tok_end,
            );
            tok_cursor = tok_end;

            let mut out_o = vec![0.0f32; q_elems];
            let mut out_stats = vec![0.0f32; stats_elems];
            if assign.rank < 0 {
                Cpu::split_kv_attn_f32(
                    &q_host,
                    &k_shard,
                    &v_shard,
                    &mut out_o,
                    &mut out_stats,
                    local_tokens,
                    self.config.num_attention_heads,
                    self.config.num_key_value_heads,
                    self.config.head_dim,
                    scale,
                )?;
            } else {
                let rank = assign.rank as u32;
                let kv_elems = (self.config.num_key_value_heads * local_tokens * self.config.head_dim) as u64;
                let buf_q = collective.alloc(rank, q_elems as u64)?;
                let buf_k = collective.alloc(rank, kv_elems)?;
                let buf_v = collective.alloc(rank, kv_elems)?;
                let buf_o = collective.alloc(rank, q_elems as u64)?;
                let buf_s = collective.alloc(rank, stats_elems as u64)?;
                collective.write(buf_q, &q_host)?;
                collective.write(buf_k, &k_shard)?;
                collective.write(buf_v, &v_shard)?;
                collective.split_kv_attn(
                    rank,
                    buf_q,
                    buf_k,
                    buf_v,
                    buf_o,
                    buf_s,
                    self.config.num_attention_heads as u32,
                    self.config.num_key_value_heads as u32,
                    self.config.head_dim as u32,
                    local_tokens as u32,
                    scale,
                )?;
                collective.read(buf_o, &mut out_o)?;
                collective.read(buf_s, &mut out_stats)?;
                collective.free(buf_q)?;
                collective.free(buf_k)?;
                collective.free(buf_v)?;
                collective.free(buf_o)?;
                collective.free(buf_s)?;
            }
            part_os.push(out_o);
            part_stats.push(out_stats);
        }

        if part_os.is_empty() {
            return Err(Hc4jError::InvalidParam("Split-KV plan produced zero assigned tokens"));
        }

        let mut merged_o = vec![0.0f32; q_elems];
        let o_refs: Vec<&[f32]> = part_os.iter().map(Vec::as_slice).collect();
        let s_refs: Vec<&[f32]> = part_stats.iter().map(Vec::as_slice).collect();
        Collective::merge_split_kv_f32(
            self.config.num_attention_heads as u32,
            self.config.head_dim as u32,
            &o_refs,
            &s_refs,
            &mut merged_o,
        )?;
        Tensor::from_f32(&merged_o, &[1, q_elems])
    }

    /// Selects the greedy argmax token ID on the GPU and downloads only 4 bytes (`i32`).
    pub fn greedy_next_token_id(&self, logits: &Tensor) -> Hc4jResult<u32> {
        let shape = logits.shape();
        if shape.len() != 2 {
            return Err(Hc4jError::InvalidParam("logits must be 2-D [seq_len, vocab_size]"));
        }
        let rows = shape[0];
        let vocab = shape[1];
        let last_row = if rows == 1 {
            logits.clone()
        } else {
            logits.slice_ranges(&[(rows - 1, rows), (0, vocab)])?.contiguous()?
        };
        let idx_tensor = Nn::argmax_rows(&last_row)?;
        let vals = idx_tensor.to_i32_vec()?;
        vals.first()
            .copied()
            .map(|id| id.max(0) as u32)
            .ok_or(Hc4jError::InvalidParam("empty argmax result"))
    }

    /// Computes exact zero-parameter phase planning via [`Optimizer::plan_roles`]
    /// for either Prefill (`seq_len > 1`) or Decode (`seq_len == 1, kv_len >= 1`).
    pub fn plan_phase(
        &self,
        devices: &[DeviceProfileC],
        links: &[LinkInfo],
        seq_len: usize,
        kv_len: usize,
        host_cpu: HostCpuProfile,
    ) -> Hc4jResult<RolePlan> {
        let total_units = (self.config.intermediate_size.max(1)) as u64;
        let q_dim = self.config.num_attention_heads * self.config.head_dim;
        let layer_linear_elems = (self.config.hidden_size as f64)
            * ((q_dim * 2
                + self.config.kv_dim() * 2
                + self.config.intermediate_size * 3) as f64);
        let total_flops = 2.0
            * (self.config.num_hidden_layers as f64)
            * (seq_len.max(1) as f64)
            * layer_linear_elems;
        let flops_per_unit = (total_flops / total_units as f64).max(1.0);
        let total_weight_bytes = self.weights.total_bytes().max(total_units);
        let bytes_per_unit = total_weight_bytes.div_ceil(total_units);
        let sync_bytes = 2
            * (self.config.num_hidden_layers as u64)
            * (seq_len.max(1) as u64)
            * (self.config.hidden_size as u64)
            * 4;

        let mut tp_spec = WorkloadSpec::new(total_units, flops_per_unit, bytes_per_unit, sync_bytes);
        tp_spec.io_multiplier = 1.0;
        tp_spec.host_cpu = host_cpu;

        let kv_tokens = (kv_len.max(1)) as u64;
        let kv_bytes_per_token =
            (2 * self.config.num_hidden_layers * self.config.num_key_value_heads * self.config.head_dim * 4) as u64;
        let attn_flops_per_token =
            (4 * self.config.num_hidden_layers * self.config.num_attention_heads * self.config.head_dim) as f64;
        let query_and_partial_bytes = (4 * self.config.num_attention_heads * self.config.head_dim * 4) as u64;

        let mut kv_spec = SplitKvSpec::new(
            kv_tokens,
            kv_bytes_per_token.max(1),
            attn_flops_per_token.max(1.0),
            query_and_partial_bytes.max(1),
        );
        let gpu_count = devices.len().max(1) as u64;
        kv_spec.reserved_weight_bytes_per_gpu = total_weight_bytes / gpu_count;

        Optimizer::plan_roles(devices, links, &tp_spec, &kv_spec)
    }

    /// Generates `max_new_tokens` tokens end-to-end with GPU Prefill -> Decode execution
    /// and invokes `on_token(token_id)` on each generated token (`return false` to stop early).
    pub fn generate<F>(
        &mut self,
        prompt_tokens: &[u32],
        cfg: &GenerationConfig,
        mut on_token: F,
    ) -> Hc4jResult<GenerationStats>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(Hc4jError::InvalidParam("prompt_tokens must not be empty"));
        }
        self.reset();

        let mut stop_ids = cfg.stop_token_ids.clone();
        for &eos in &self.config.eos_token_ids {
            if !stop_ids.contains(&eos) {
                stop_ids.push(eos);
            }
        }

        let dist_ranks = cfg.distributed_ranks.filter(|&r| r > 1);
        let collective = dist_ranks.and_then(|ranks| Collective::open(ranks).ok());

        let mut morph_trace = Vec::new();
        let (prefill_regime, decode_regime, reclaimed_kv_gpus, decode_plan) = if let Some(ref coll) = collective
            && let Some(ranks) = dist_ranks
            && let Ok(profiles) = coll.device_profiles()
            && let Ok(links) = coll.links()
        {
            let p_plan = self.plan_phase(
                &profiles,
                &links,
                prompt_tokens.len(),
                prompt_tokens.len(),
                cfg.host_cpu,
            )?;
            let d_plan = self.plan_phase(
                &profiles,
                &links,
                1,
                prompt_tokens.len() + cfg.max_new_tokens.max(1),
                cfg.host_cpu,
            )?;
            morph_trace.push(format!(
                "prefill(seq={}): {} (tp={:.2}ms, gpus={})",
                prompt_tokens.len(),
                p_plan.regime,
                p_plan.estimated_tp_ms,
                p_plan.tp_plan.active_ranks.len()
            ));
            if p_plan.regime != d_plan.regime || d_plan.reclaimed_gpu_count > 0 || ranks > 1 {
                morph_trace.push(format!(
                    "decode(kv={}): {} (tp={:.2}ms, attn={:.2}ms, reclaimed_gpus={}, cpu_kv={})",
                    prompt_tokens.len() + cfg.max_new_tokens.max(1),
                    d_plan.regime,
                    d_plan.estimated_tp_ms,
                    d_plan.estimated_attention_ms,
                    d_plan.reclaimed_gpu_count,
                    d_plan.cpu_reclaimed
                ));
            }
            (
                p_plan.regime.to_owned(),
                d_plan.regime.to_owned(),
                d_plan.reclaimed_gpu_count,
                Some(d_plan),
            )
        } else {
            ("SINGLE_GPU".to_owned(), "SINGLE_GPU".to_owned(), 0, None)
        };

        let t_prefill = Instant::now();
        let prefill_logits = self.forward_prefill_last(prompt_tokens, 0)?;
        self.engine.synchronize()?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut sampler = Sampler::new(cfg.sampler);
        let mut history: Vec<u32> = prompt_tokens.to_vec();
        let mut generated = Vec::new();
        let mut finish_reason = "length".to_owned();

        let mut next_tok = self.sample_last_row(&prefill_logits, &mut sampler, &history)?;
        let t_decode = Instant::now();

        let use_collective_decode = cfg.distributed_ranks.is_some()
            && collective.is_some()
            && decode_plan
                .as_ref()
                .is_some_and(|p| p.split_kv_assignments.iter().filter(|a| a.kv_tokens > 0).count() > 1);

        for step in 0..cfg.max_new_tokens {
            if stop_ids.contains(&next_tok) {
                finish_reason = "stop".to_owned();
                break;
            }
            generated.push(next_tok);
            history.push(next_tok);
            if !on_token(next_tok) {
                finish_reason = "stop".to_owned();
                break;
            }
            if step + 1 >= cfg.max_new_tokens || self.cur_pos >= self.max_seq_len {
                finish_reason = "length".to_owned();
                break;
            }
            let decode_logits = if use_collective_decode
                && let (Some(coll), Some(plan)) = (collective.as_ref(), decode_plan.as_ref())
            {
                self.forward_token_collective(next_tok, self.cur_pos, coll, plan)?
            } else {
                self.forward_token(next_tok, self.cur_pos)?
            };
            next_tok = self.sample_last_row(&decode_logits, &mut sampler, &history)?;
        }

        self.engine.synchronize()?;
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let live_vram_bytes = self.engine.memory_stats().map(|m| m.vram_used).unwrap_or(0);

        let prefill_tok_per_sec = if prefill_ms > 0.0 {
            (prompt_tokens.len() as f64) * 1000.0 / prefill_ms
        } else {
            0.0
        };
        let decode_tok_per_sec = if decode_ms > 0.0 && !generated.is_empty() {
            (generated.len() as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };

        Ok(GenerationStats {
            tokens: generated.clone(),
            prompt_tokens: prompt_tokens.len(),
            generated_tokens: generated.len(),
            prefill_ms,
            decode_ms,
            prefill_tok_per_sec,
            decode_tok_per_sec,
            prefill_regime,
            decode_regime,
            reclaimed_kv_gpus,
            finish_reason,
            live_vram_bytes,
            morph_trace,
        })
    }

    /// Streams valid UTF-8 text chunks via [`StreamDecoder`], honoring optional string `stop_sequences`,
    /// returning the complete generated string and [`GenerationStats`].
    pub fn generate_stream<F>(
        &mut self,
        tokenizer: &Tokenizer,
        prompt_tokens: &[u32],
        cfg: &GenerationConfig,
        stop_sequences: &[String],
        mut on_text: F,
    ) -> Hc4jResult<(String, GenerationStats)>
    where
        F: FnMut(&str) -> bool,
    {
        let mut local_cfg = cfg.clone();
        if let Some(eos) = tokenizer.eos_token_id
            && !local_cfg.stop_token_ids.contains(&eos)
        {
            local_cfg.stop_token_ids.push(eos);
        }

        let max_stop_len = stop_sequences.iter().map(String::len).max().unwrap_or(0);
        let mut decoder = StreamDecoder::new();
        let mut pending = String::new();
        let mut emitted = String::new();
        let mut stopped_by_seq = false;
        let mut client_aborted = false;

        let mut stats = self.generate(prompt_tokens, &local_cfg, |tok_id| {
            let piece = decoder.push(tokenizer, tok_id, true);
            if piece.is_empty() {
                return true;
            }
            pending.push_str(&piece);
            if let Some(earliest) = earliest_stop_index(&pending, stop_sequences) {
                if earliest > 0 {
                    let safe = &pending[..earliest];
                    emitted.push_str(safe);
                    if !on_text(safe) {
                        client_aborted = true;
                    }
                }
                pending.clear();
                stopped_by_seq = true;
                return false;
            }
            if max_stop_len == 0 {
                emitted.push_str(&pending);
                let keep = on_text(&pending);
                pending.clear();
                if !keep {
                    client_aborted = true;
                }
                return keep;
            }
            let keep_tail = max_stop_len - 1;
            if pending.len() > keep_tail {
                let mut flush_end = pending.len() - keep_tail;
                while flush_end > 0 && !pending.is_char_boundary(flush_end) {
                    flush_end -= 1;
                }
                if flush_end > 0 {
                    let safe = pending[..flush_end].to_owned();
                    pending.drain(..flush_end);
                    emitted.push_str(&safe);
                    if !on_text(&safe) {
                        client_aborted = true;
                        return false;
                    }
                }
            }
            true
        })?;

        if !stopped_by_seq && !client_aborted {
            let tail = decoder.flush();
            if !tail.is_empty() {
                pending.push_str(&tail);
            }
            if let Some(earliest) = earliest_stop_index(&pending, stop_sequences) {
                if earliest > 0 {
                    let safe = &pending[..earliest];
                    emitted.push_str(safe);
                    let _ = on_text(safe);
                }
                stopped_by_seq = true;
            } else if !pending.is_empty() {
                emitted.push_str(&pending);
                let _ = on_text(&pending);
            }
        }
        if stopped_by_seq {
            stats.finish_reason = "stop".to_owned();
        }
        Ok((emitted, stats))
    }

    fn sample_last_row(
        &self,
        logits: &Tensor,
        sampler: &mut Sampler,
        history: &[u32],
    ) -> Hc4jResult<u32> {
        if sampler.config().is_pure_greedy() {
            return self.greedy_next_token_id(logits);
        }
        let shape = logits.shape();
        let rows = shape[0];
        let vocab = shape[1];
        let last_row = if rows == 1 {
            logits.contiguous()?
        } else {
            logits.slice_ranges(&[(rows - 1, rows), (0, vocab)])?.contiguous()?
        };
        let host_logits = last_row.to_f32_vec()?;
        Ok(sampler.sample(&host_logits, history))
    }
}

fn build_attention_mask(
    seq_len: usize,
    pos_offset: usize,
    total_len: usize,
    sliding_window: usize,
    num_heads: usize,
) -> Hc4jResult<Tensor> {
    let mut mask = vec![0.0f32; seq_len * total_len];
    for q_idx in 0..seq_len {
        let abs_q = pos_offset + q_idx;
        let row_off = q_idx * total_len;
        for k_idx in 0..total_len {
            let masked_future = k_idx > abs_q;
            let masked_window =
                sliding_window > 0 && abs_q >= sliding_window && k_idx <= abs_q - sliding_window;
            if masked_future || masked_window {
                mask[row_off + k_idx] = -1.0e9;
            }
        }
    }
    let m = Tensor::from_f32(&mask, &[1, seq_len, total_len])?;
    m.broadcast_to(&[num_heads, seq_len, total_len])
}

fn slice_kv_tokens(
    src: &[f32],
    num_kv_heads: usize,
    total_len: usize,
    head_dim: usize,
    tok_start: usize,
    tok_end: usize,
) -> Vec<f32> {
    let local_tokens = tok_end - tok_start;
    let mut out = Vec::with_capacity(num_kv_heads * local_tokens * head_dim);
    for h in 0..num_kv_heads {
        let start = (h * total_len + tok_start) * head_dim;
        let end = (h * total_len + tok_end) * head_dim;
        out.extend_from_slice(&src[start..end]);
    }
    out
}

fn earliest_stop_index(haystack: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| haystack.find(s.as_str()))
        .min()
}
