//! Standalone zero-JVM, zero-new-dependency Rust LLM inference engine (`hc4x-llm`)
//! built on top of `hc4rs`.

pub mod chat;
pub mod config;
pub mod distributed;
pub mod json;
pub mod runner;
pub mod safetensors;
pub mod sampler;
pub mod tokenizer;
pub mod weights;

use std::fs;
use std::path::Path;

use hc4rs::io::gguf::{GgufFile, GgufValue};
use hc4rs::{DType, Engine, Hc4jError, Hc4jResult};

pub use chat::{ChatMessage, ChatRole, ChatTemplate};
pub use config::{ModelArch, ModelConfig};
pub use distributed::{DistributedRuntime, DistributedTpMlp, PersistentSplitKv};
pub use json::{JsonValue, escape_json_str};
pub use runner::{GenerationConfig, GenerationStats, LlmRunner};
pub use safetensors::{SafetensorsDType, SafetensorsReader, SafetensorsTensorInfo, SafetensorsWriter};
pub use sampler::{Sampler, SamplerConfig};
pub use tokenizer::{StreamDecoder, Tokenizer};
pub use weights::{LayerWeights, ModelWeights, WeightMatrix};

/// Loaded LLM bundle containing config, tokenizer, chat template, and VRAM weights.
pub struct Model {
    pub config: ModelConfig,
    pub tokenizer: Tokenizer,
    pub chat_template: ChatTemplate,
    pub weights: ModelWeights,
}

impl Model {
    /// Loads a model from a `.gguf` file, a `.safetensors` file, an index JSON, or a HuggingFace model directory.
    /// HF float checkpoints default to `F16` weights on GPU (`DType::F16`).
    pub fn load(path: impl AsRef<Path>) -> Hc4jResult<Self> {
        Self::load_with_dtype(path, DType::F16)
    }

    /// Loads a model with an explicit target dtype (`F16` or `F32`) for non-quantized checkpoints.
    pub fn load_with_dtype(path: impl AsRef<Path>, target_dtype: DType) -> Hc4jResult<Self> {
        Engine::init()?;
        let p = path.as_ref();
        let is_hf = p.is_dir()
            || p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors") || ext.eq_ignore_ascii_case("json"));

        if is_hf {
            let dir = if p.is_dir() {
                p
            } else {
                p.parent()
                    .ok_or(Hc4jError::InvalidParam("safetensors file has no parent directory"))?
            };
            let config = ModelConfig::from_hf_json_file(dir.join("config.json"))?;
            let weights = ModelWeights::load(p, &config, target_dtype)?;
            let mut tokenizer = Tokenizer::from_hf_json_file(&dir.join("tokenizer.json"))?;
            if tokenizer.bos_token_id.is_none() {
                tokenizer.bos_token_id = config.bos_token_id;
            }
            if tokenizer.eos_token_id.is_none() {
                tokenizer.eos_token_id = config.eos_token_ids.first().copied();
            }
            let tmpl_hint = read_hf_chat_template_hint(dir);
            let chat_template = ChatTemplate::detect(config.arch, tmpl_hint.as_deref());
            Ok(Self {
                config,
                tokenizer,
                chat_template,
                weights,
            })
        } else {
            let gguf = GgufFile::open(p)?;
            let config = ModelConfig::from_gguf(&gguf)?;
            let weights = ModelWeights::from_gguf(&gguf, &config)?;
            let mut tokenizer = Tokenizer::from_gguf(&gguf)?;
            if tokenizer.bos_token_id.is_none() {
                tokenizer.bos_token_id = config.bos_token_id;
            }
            if tokenizer.eos_token_id.is_none() {
                tokenizer.eos_token_id = config.eos_token_ids.first().copied();
            }
            let tmpl_hint = gguf.metadata().get("tokenizer.chat_template").and_then(GgufValue::as_str);
            let chat_template = ChatTemplate::detect(config.arch, tmpl_hint);
            Ok(Self {
                config,
                tokenizer,
                chat_template,
                weights,
            })
        }
    }

    /// Consumes the weights and builds a stateful [`LlmRunner`] paired with its [`Tokenizer`] and [`ChatTemplate`]
    /// (defaulting KV cache dtype to `F16` when `head_dim % 2 == 0`).
    pub fn into_runner(self, max_seq_len: usize) -> Hc4jResult<(LlmRunner, Tokenizer, ChatTemplate)> {
        let runner = LlmRunner::new(self.config, self.weights, max_seq_len)?;
        Ok((runner, self.tokenizer, self.chat_template))
    }

    /// Consumes the weights and builds a stateful [`LlmRunner`] with explicit KV cache dtype (`DType::F16` or `DType::F32`).
    pub fn into_runner_with_kv_dtype(
        self,
        max_seq_len: usize,
        kv_dtype: DType,
    ) -> Hc4jResult<(LlmRunner, Tokenizer, ChatTemplate)> {
        let runner = LlmRunner::new_with_kv_dtype(self.config, self.weights, max_seq_len, kv_dtype)?;
        Ok((runner, self.tokenizer, self.chat_template))
    }
}

/// Runs end-to-end tokenized generation and streams UTF-8 decoded chunks through `on_text`.
pub fn generate_text<F>(
    runner: &mut LlmRunner,
    tokenizer: &Tokenizer,
    prompt: &str,
    add_special_tokens: bool,
    cfg: &GenerationConfig,
    on_text: F,
) -> Hc4jResult<(String, GenerationStats)>
where
    F: FnMut(&str) -> bool,
{
    let prompt_tokens = tokenizer.encode(prompt, add_special_tokens);
    runner.generate_stream(tokenizer, &prompt_tokens, cfg, &[], on_text)
}

fn read_hf_chat_template_hint(dir: &Path) -> Option<String> {
    let raw = fs::read_to_string(dir.join("tokenizer_config.json")).ok()?;
    let json = JsonValue::parse(&raw).ok()?;
    json.get("chat_template")
        .and_then(JsonValue::as_str)
        .map(str::to_owned)
}
