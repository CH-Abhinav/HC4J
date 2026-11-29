//! Unified transformer configuration parsed from GGUF metadata or HuggingFace `config.json`.

use std::fs;
use std::path::Path;

use hc4rs::{GgufFile, GgufValue, Hc4jError, Hc4jResult};

use crate::json::JsonValue;

/// Supported open-weight decoder architectures.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ModelArch {
    Llama,
    Qwen2,
    Qwen3,
    Mistral,
    Gemma,
}

impl ModelArch {
    pub fn from_str_tag(tag: &str) -> Hc4jResult<Self> {
        match tag.to_ascii_lowercase().as_str() {
            "llama" => Ok(Self::Llama),
            "qwen2" => Ok(Self::Qwen2),
            "qwen3" => Ok(Self::Qwen3),
            "mistral" => Ok(Self::Mistral),
            "gemma" | "gemma2" | "gemma3" | "gemma3_text" | "gemma4" | "gemma4_text" => Ok(Self::Gemma),
            _ => Err(Hc4jError::Unsupported("unsupported model architecture")),
        }
    }
}

/// Unified architecture hyperparameters across GGUF and HuggingFace checkpoints.
#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub arch: ModelArch,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_theta_local: Option<f32>,
    pub rope_interleaved: bool,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub qkv_bias: bool,
    pub use_geglu: bool,
    pub embed_scale: f32,
    pub sliding_window: Option<usize>,
    pub sliding_window_pattern: Option<usize>,
    pub attn_logit_softcap: Option<f32>,
    pub final_logit_softcap: Option<f32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub from_gguf: bool,
}

impl ModelConfig {
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn gqa_ratio(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads.max(1)
    }

    /// Returns `true` if layer `layer_idx` uses local sliding-window attention.
    pub fn is_sliding_layer(&self, layer_idx: usize) -> bool {
        if self.sliding_window.is_none() {
            return false;
        }
        match self.sliding_window_pattern {
            Some(p) if p > 0 => !(layer_idx + 1).is_multiple_of(p),
            _ => true,
        }
    }

    /// Returns the RoPE base frequency for `layer_idx` (`rope_theta_local` on sliding layers if set).
    pub fn layer_rope_theta(&self, layer_idx: usize) -> f32 {
        if self.is_sliding_layer(layer_idx) {
            self.rope_theta_local.unwrap_or(self.rope_theta)
        } else {
            self.rope_theta
        }
    }

    /// Parses [`ModelConfig`] from GGUF header metadata (`<arch>.*`).
    pub fn from_gguf(gguf: &GgufFile) -> Hc4jResult<Self> {
        let raw_arch = gguf
            .architecture()
            .ok_or(Hc4jError::InvalidParam("GGUF missing general.architecture"))?;
        let arch = ModelArch::from_str_tag(raw_arch)?;

        let meta_u32 = |suffix: &str| -> Option<u32> {
            gguf.get_meta(&format!("{raw_arch}.{suffix}"))
                .and_then(GgufValue::as_u32)
        };
        let meta_f32 = |suffix: &str| -> Option<f32> {
            gguf.get_meta(&format!("{raw_arch}.{suffix}"))
                .and_then(GgufValue::as_f32)
        };

        let tokens_len = gguf
            .get_meta("tokenizer.ggml.tokens")
            .and_then(|v| match v {
                GgufValue::Array(arr) => Some(arr.len()),
                _ => None,
            })
            .unwrap_or(0);
        let vocab_size = meta_u32("vocab_size")
            .map(|v| v as usize)
            .filter(|&v| v > 0)
            .or((tokens_len > 0).then_some(tokens_len))
            .or_else(|| {
                gguf.tensor_info("token_embd.weight")
                    .and_then(|info| info.logical_shape.first().map(|&d| d as usize))
            })
            .ok_or(Hc4jError::InvalidParam("GGUF missing vocab_size"))?;

        let hidden_size = meta_u32("embedding_length")
            .map(|v| v as usize)
            .ok_or(Hc4jError::InvalidParam("GGUF missing embedding_length"))?;
        let intermediate_size = meta_u32("feed_forward_length")
            .map(|v| v as usize)
            .ok_or(Hc4jError::InvalidParam("GGUF missing feed_forward_length"))?;
        let num_hidden_layers = meta_u32("block_count")
            .map(|v| v as usize)
            .ok_or(Hc4jError::InvalidParam("GGUF missing block_count"))?;
        let num_attention_heads = meta_u32("attention.head_count")
            .map(|v| v as usize)
            .ok_or(Hc4jError::InvalidParam("GGUF missing attention.head_count"))?;
        let num_key_value_heads = meta_u32("attention.head_count_kv")
            .map(|v| v as usize)
            .unwrap_or(num_attention_heads);
        let head_dim = meta_u32("attention.key_length")
            .map(|v| v as usize)
            .filter(|&v| v > 0)
            .unwrap_or(hidden_size / num_attention_heads.max(1));
        let rms_norm_eps = meta_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_theta = meta_f32("rope.freq_base").unwrap_or(10000.0);
        let rope_theta_local = meta_f32("rope.freq_base_local")
            .or_else(|| meta_f32("rope.local_freq_base"));
        let max_position_embeddings = meta_u32("context_length")
            .map(|v| v as usize)
            .unwrap_or(2048);

        let tie_word_embeddings = gguf
            .get_meta("general.tie_word_embeddings")
            .and_then(GgufValue::as_bool)
            .unwrap_or_else(|| gguf.tensor_info("output.weight").is_none());

        let qkv_bias = gguf.tensor_info("blk.0.attn_q.bias").is_some()
            || gguf.tensor_info("blk.0.attn_k.bias").is_some()
            || gguf.tensor_info("blk.0.attn_v.bias").is_some();

        let rope_interleaved = matches!(arch, ModelArch::Llama | ModelArch::Mistral);
        let use_geglu = arch == ModelArch::Gemma;
        let embed_scale = if arch == ModelArch::Gemma {
            (hidden_size as f32).sqrt()
        } else {
            1.0
        };

        let sliding_window = meta_u32("attention.sliding_window")
            .filter(|&w| w > 0)
            .map(|w| w as usize);
        let sliding_window_pattern = meta_u32("attention.sliding_window_pattern")
            .filter(|&p| p > 0)
            .map(|p| p as usize)
            .or_else(|| {
                let lc = raw_arch.to_ascii_lowercase();
                if lc == "gemma2" && sliding_window.is_some() {
                    Some(2)
                } else if lc == "gemma3" && sliding_window.is_some() {
                    Some(6)
                } else {
                    None
                }
            });

        let attn_logit_softcap = meta_f32("attn_logit_softcapping").filter(|&c| c > 0.0);
        let final_logit_softcap = meta_f32("final_logit_softcapping").filter(|&c| c > 0.0);

        let bos_token_id = gguf
            .get_meta("tokenizer.ggml.bos_token_id")
            .and_then(GgufValue::as_u32);
        let mut eos_token_ids = Vec::new();
        if let Some(eos) = gguf
            .get_meta("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u32)
        {
            eos_token_ids.push(eos);
        }

        Ok(Self {
            arch,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            rope_theta_local,
            rope_interleaved,
            max_position_embeddings,
            tie_word_embeddings,
            qkv_bias,
            use_geglu,
            embed_scale,
            sliding_window,
            sliding_window_pattern,
            attn_logit_softcap,
            final_logit_softcap,
            bos_token_id,
            eos_token_ids,
            from_gguf: true,
        })
    }

    /// Parses [`ModelConfig`] from a HuggingFace `config.json` file.
    pub fn from_hf_json_file(path: impl AsRef<Path>) -> Hc4jResult<Self> {
        let json = fs::read_to_string(path).map_err(Hc4jError::HostIo)?;
        Self::from_hf_json_str(&json)
    }

    /// Parses [`ModelConfig`] from a HuggingFace `config.json` string.
    pub fn from_hf_json_str(json: &str) -> Hc4jResult<Self> {
        let parsed = JsonValue::parse(json)?;
        // Gemma3/4 multimodal configs nest text hyperparameters inside "text_config".
        let root = parsed.get("text_config").unwrap_or(&parsed);
        let model_type = root
            .get("model_type")
            .and_then(JsonValue::as_str)
            .or_else(|| parsed.get("model_type").and_then(JsonValue::as_str))
            .unwrap_or("llama");
        let arch = ModelArch::from_str_tag(model_type)?;

        let vocab_size = root
            .get("vocab_size")
            .and_then(JsonValue::as_usize)
            .unwrap_or(32000);
        let hidden_size = root
            .get("hidden_size")
            .and_then(JsonValue::as_usize)
            .ok_or(Hc4jError::InvalidParam("config.json missing hidden_size"))?;
        let intermediate_size = root
            .get("intermediate_size")
            .and_then(JsonValue::as_usize)
            .ok_or(Hc4jError::InvalidParam("config.json missing intermediate_size"))?;
        let num_hidden_layers = root
            .get("num_hidden_layers")
            .and_then(JsonValue::as_usize)
            .ok_or(Hc4jError::InvalidParam("config.json missing num_hidden_layers"))?;
        let num_attention_heads = root
            .get("num_attention_heads")
            .and_then(JsonValue::as_usize)
            .ok_or(Hc4jError::InvalidParam("config.json missing num_attention_heads"))?;
        let num_key_value_heads = root
            .get("num_key_value_heads")
            .and_then(JsonValue::as_usize)
            .unwrap_or(num_attention_heads);
        let head_dim = root
            .get("head_dim")
            .and_then(JsonValue::as_usize)
            .filter(|&d| d > 0)
            .unwrap_or(hidden_size / num_attention_heads.max(1));
        let rms_norm_eps = root
            .get("rms_norm_eps")
            .and_then(JsonValue::as_f32)
            .unwrap_or(1e-5);
        let rope_theta = root
            .get("rope_theta")
            .and_then(JsonValue::as_f32)
            .unwrap_or(10000.0);
        let rope_theta_local = root
            .get("rope_local_base_freq")
            .and_then(JsonValue::as_f32);
        let rope_interleaved = root
            .get("rope_interleaved")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let max_position_embeddings = root
            .get("max_position_embeddings")
            .and_then(JsonValue::as_usize)
            .unwrap_or(2048);
        let tie_word_embeddings = root
            .get("tie_word_embeddings")
            .or_else(|| parsed.get("tie_word_embeddings"))
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let qkv_bias = root
            .get("attention_bias")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false)
            || root
                .get("qkv_bias")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);

        let hidden_act = root
            .get("hidden_act")
            .or_else(|| root.get("hidden_activation"))
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let use_geglu = arch == ModelArch::Gemma
            || hidden_act.eq_ignore_ascii_case("gelu_pytorch_tanh")
            || hidden_act.eq_ignore_ascii_case("gelu")
            || hidden_act.eq_ignore_ascii_case("geglu");
        let embed_scale = if arch == ModelArch::Gemma {
            (hidden_size as f32).sqrt()
        } else {
            1.0
        };

        let use_sliding = root
            .get("use_sliding_window")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        let sliding_window = if use_sliding {
            root.get("sliding_window")
                .and_then(JsonValue::as_usize)
                .filter(|&w| w > 0)
        } else {
            None
        };
        let sliding_window_pattern = root
            .get("sliding_window_pattern")
            .and_then(JsonValue::as_usize)
            .filter(|&p| p > 0);
        let attn_logit_softcap = root
            .get("attn_logit_softcapping")
            .and_then(JsonValue::as_f32)
            .filter(|&c| c > 0.0);
        let final_logit_softcap = root
            .get("final_logit_softcapping")
            .and_then(JsonValue::as_f32)
            .filter(|&c| c > 0.0);

        let bos_token_id = root
            .get("bos_token_id")
            .or_else(|| parsed.get("bos_token_id"))
            .and_then(JsonValue::as_u64)
            .and_then(|v| u32::try_from(v).ok());

        let mut eos_token_ids = Vec::new();
        if let Some(eos_val) = root.get("eos_token_id").or_else(|| parsed.get("eos_token_id")) {
            if let Some(id) = eos_val.as_u64().and_then(|v| u32::try_from(v).ok()) {
                eos_token_ids.push(id);
            } else if let Some(arr) = eos_val.as_array() {
                for item in arr {
                    if let Some(id) = item.as_u64().and_then(|v| u32::try_from(v).ok())
                        && !eos_token_ids.contains(&id)
                    {
                        eos_token_ids.push(id);
                    }
                }
            }
        }

        Ok(Self {
            arch,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            rope_theta_local,
            rope_interleaved,
            max_position_embeddings,
            tie_word_embeddings,
            qkv_bias,
            use_geglu,
            embed_scale,
            sliding_window,
            sliding_window_pattern,
            attn_logit_softcap,
            final_logit_softcap,
            bos_token_id,
            eos_token_ids,
            from_gguf: false,
        })
    }
}
