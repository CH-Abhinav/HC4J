//! Unified GPU weight representation (`F32`, `F16`, `QuantizedTensor`) and zero-bloat
//! loaders for GGUF (`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`/`F16`/`F32`) and HuggingFace `.safetensors`.

use std::path::Path;

use hc4rs::{DType, GgufFile, Hc4jError, Hc4jResult, Linalg, Nn, QuantizedTensor, Tensor};

use crate::config::{ModelArch, ModelConfig};
use crate::safetensors::SafetensorsReader;

/// Weight matrix stored natively in GPU memory as `F32`, packed `F16`, GGML `QuantizedTensor`,
/// or offloaded onto distributed Tensor-Parallel rank buffers (`ShardedOffload`).
#[derive(Debug, Clone)]
pub enum WeightMatrix {
    F32(Tensor),
    F16(Tensor),
    Quant(QuantizedTensor),
    ShardedOffload { shape: Vec<usize> },
}

impl WeightMatrix {
    /// Returns logical `[out_features, in_features]` shape.
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32(t) | Self::F16(t) => t.shape(),
            Self::Quant(q) => q.shape(),
            Self::ShardedOffload { shape } => shape,
        }
    }

    /// Computes `x @ weight^T (+ bias)` using the optimal kernel for the stored format.
    pub fn linear_transposed(&self, x: &Tensor, bias: Option<&Tensor>) -> Hc4jResult<Tensor> {
        match self {
            Self::F32(w) | Self::F16(w) => Nn::linear_transposed(x, w, bias),
            Self::Quant(q) => {
                let y = Linalg::matmul_quantized(x, q)?;
                match bias {
                    Some(b) => Nn::add_row_bias(&y, b),
                    None => Ok(y),
                }
            }
            Self::ShardedOffload { .. } => Err(Hc4jError::InvalidParam(
                "weight matrix is sharded across distributed Tensor-Parallel ranks",
            )),
        }
    }

    /// Gathers embedding rows for `I32` `token_ids` using `F32`, `F16`, or fused quantized gather.
    pub fn embedding(&self, token_ids: &Tensor) -> Hc4jResult<Tensor> {
        match self {
            Self::F32(w) | Self::F16(w) => Nn::embedding(w, token_ids),
            Self::Quant(q) => Nn::embedding_quantized(q, token_ids),
            Self::ShardedOffload { .. } => Err(Hc4jError::InvalidParam(
                "embedding weight is offloaded across distributed ranks",
            )),
        }
    }

    /// Approximate VRAM footprint in bytes on rank-0 single-GPU engine.
    pub fn byte_size(&self) -> u64 {
        match self {
            Self::F32(t) => (t.numel() as u64) * 4,
            Self::F16(t) => (t.numel() as u64) * 2,
            Self::Quant(q) => q.byte_size(),
            Self::ShardedOffload { .. } => 0,
        }
    }

    /// Returns `F16` tensor if stored as `F16`, or `F32` tensor if stored as `F32` (`None` if quantized/offloaded).
    pub fn as_tensor(&self) -> Option<&Tensor> {
        match self {
            Self::F32(t) | Self::F16(t) => Some(t),
            Self::Quant(_) | Self::ShardedOffload { .. } => None,
        }
    }

    /// Returns (`raw_bytes`, `weight_format_code`, `block_size_elems`, `block_bytes`).
    /// Format codes match `collective/vulkan/linear_trans_b.wgsl`:
    /// `0=F32, 1=F16, 2=Q4_0, 3=Q8_0, 4=Q4_K, 5=Q6_K`.
    pub fn raw_bytes_and_spec(&self) -> Hc4jResult<(Vec<u8>, u32, usize, usize)> {
        match self {
            Self::F32(t) => Ok((t.raw_bytes()?, 0, 1, 4)),
            Self::F16(t) => Ok((t.raw_bytes()?, 1, 2, 4)),
            Self::Quant(q) => {
                let qt = q.quant_type();
                Ok((q.raw_bytes()?, (qt as u32) + 2, qt.block_size(), qt.block_bytes()))
            }
            Self::ShardedOffload { .. } => Err(Hc4jError::InvalidParam(
                "cannot extract bytes from already-offloaded weight matrix",
            )),
        }
    }
}

/// Per-layer transformer weights (supporting both 2-norm and 4-norm architectures + QK-norm + QKV biases).
#[derive(Debug)]
pub struct LayerWeights {
    pub attn_norm: Tensor,
    pub post_attn_norm: Option<Tensor>,
    pub qkv_proj: Option<WeightMatrix>,
    pub qkv_bias: Option<Tensor>,
    pub q_proj: WeightMatrix,
    pub k_proj: WeightMatrix,
    pub v_proj: WeightMatrix,
    pub o_proj: WeightMatrix,
    pub q_bias: Option<Tensor>,
    pub k_bias: Option<Tensor>,
    pub v_bias: Option<Tensor>,
    pub o_bias: Option<Tensor>,
    pub q_norm: Option<Tensor>,
    pub k_norm: Option<Tensor>,
    pub ffn_norm: Tensor,
    pub post_ffn_norm: Option<Tensor>,
    pub gate_up_proj: Option<WeightMatrix>,
    pub gate_proj: WeightMatrix,
    pub up_proj: WeightMatrix,
    pub down_proj: WeightMatrix,
}

fn try_concat_weights(mats: &[&WeightMatrix]) -> Hc4jResult<Option<WeightMatrix>> {
    if mats.len() < 2 {
        return Ok(None);
    }
    let cols = mats[0].shape().get(1).copied().unwrap_or(0);
    if cols == 0 || mats.iter().any(|m| m.shape().len() != 2 || m.shape()[1] != cols) {
        return Ok(None);
    }
    let sum_rows: usize = mats.iter().map(|m| m.shape()[0]).sum();
    let total_bytes: u64 = mats.iter().map(|m| m.byte_size()).sum();
    if total_bytes > u32::MAX as u64 {
        return Ok(None);
    }

    match mats[0] {
        WeightMatrix::Quant(q0) => {
            let qt = q0.quant_type();
            if !mats
                .iter()
                .all(|m| matches!(m, WeightMatrix::Quant(q) if q.quant_type() == qt))
            {
                return Ok(None);
            }
            let mut merged = Vec::with_capacity(total_bytes as usize);
            for m in mats {
                let WeightMatrix::Quant(q) = m else { unreachable!() };
                merged.extend_from_slice(&q.raw_bytes()?);
            }
            Ok(Some(WeightMatrix::Quant(QuantizedTensor::from_bytes(
                &merged,
                qt,
                &[sum_rows, cols],
            )?)))
        }
        WeightMatrix::F16(_) => {
            if !cols.is_multiple_of(2)
                || !mats.iter().all(|m| matches!(m, WeightMatrix::F16(_)))
            {
                return Ok(None);
            }
            let mut merged_u16 = Vec::with_capacity(sum_rows * cols);
            for m in mats {
                let WeightMatrix::F16(t) = m else { unreachable!() };
                let raw = t.raw_bytes()?;
                for pair in raw.as_chunks::<2>().0 {
                    merged_u16.push(u16::from_le_bytes(*pair));
                }
            }
            Ok(Some(WeightMatrix::F16(Tensor::from_slice_f16_bits(
                &merged_u16,
                &[sum_rows, cols],
            )?)))
        }
        WeightMatrix::F32(_) => {
            if !mats.iter().all(|m| matches!(m, WeightMatrix::F32(_))) {
                return Ok(None);
            }
            let mut merged_f32 = Vec::with_capacity(sum_rows * cols);
            for m in mats {
                let WeightMatrix::F32(t) = m else { unreachable!() };
                merged_f32.extend_from_slice(&t.to_f32_vec()?);
            }
            Ok(Some(WeightMatrix::F32(Tensor::from_f32(
                &merged_f32,
                &[sum_rows, cols],
            )?)))
        }
        WeightMatrix::ShardedOffload { .. } => Ok(None),
    }
}

impl LayerWeights {
    /// Concatenates compatible `[W_q; W_k; W_v]` (`qkv_proj`) and `[W_gate; W_up]` (`gate_up_proj`)
    /// at load time and releases the separate copies immediately so single-GPU VRAM stays 1x.
    pub fn try_merge_projections(&mut self) -> Hc4jResult<()> {
        if self.qkv_proj.is_none() {
            let bias_compat = matches!(
                (&self.q_bias, &self.k_bias, &self.v_bias),
                (None, None, None) | (Some(_), Some(_), Some(_))
            );
            if bias_compat
                && let Ok(Some(merged_qkv)) = try_concat_weights(&[&self.q_proj, &self.k_proj, &self.v_proj])
            {
                if let (Some(qb), Some(kb), Some(vb)) = (&self.q_bias, &self.k_bias, &self.v_bias) {
                    let mut cat_bias = qb.to_f32_vec()?;
                    cat_bias.extend_from_slice(&kb.to_f32_vec()?);
                    cat_bias.extend_from_slice(&vb.to_f32_vec()?);
                    let total_cols = cat_bias.len();
                    self.qkv_bias = Some(Tensor::from_f32(&cat_bias, &[total_cols])?);
                    self.q_bias = None;
                    self.k_bias = None;
                    self.v_bias = None;
                }
                let q_shape = self.q_proj.shape().to_vec();
                let k_shape = self.k_proj.shape().to_vec();
                let v_shape = self.v_proj.shape().to_vec();
                self.q_proj = WeightMatrix::ShardedOffload { shape: q_shape };
                self.k_proj = WeightMatrix::ShardedOffload { shape: k_shape };
                self.v_proj = WeightMatrix::ShardedOffload { shape: v_shape };
                self.qkv_proj = Some(merged_qkv);
            }
        }

        if self.gate_up_proj.is_none()
            && let Ok(Some(merged_gu)) = try_concat_weights(&[&self.gate_proj, &self.up_proj])
        {
            let g_shape = self.gate_proj.shape().to_vec();
            let u_shape = self.up_proj.shape().to_vec();
            self.gate_proj = WeightMatrix::ShardedOffload { shape: g_shape };
            self.up_proj = WeightMatrix::ShardedOffload { shape: u_shape };
            self.gate_up_proj = Some(merged_gu);
        }
        Ok(())
    }

    /// Replaces single-GPU `gate_proj`, `up_proj`, and `down_proj` weights with
    /// lightweight shape placeholders once they have been sharded onto TP rank buffers.
    pub fn release_mlp_single_gpu(&mut self) {
        let g_shape = self.gate_proj.shape().to_vec();
        let u_shape = self.up_proj.shape().to_vec();
        let d_shape = self.down_proj.shape().to_vec();
        self.gate_up_proj = None;
        self.gate_proj = WeightMatrix::ShardedOffload { shape: g_shape };
        self.up_proj = WeightMatrix::ShardedOffload { shape: u_shape };
        self.down_proj = WeightMatrix::ShardedOffload { shape: d_shape };
    }
}

/// Complete GPU-resident decoder model weights.
#[derive(Debug)]
pub struct ModelWeights {
    pub token_embd: WeightMatrix,
    pub output_norm: Tensor,
    pub lm_head: Option<WeightMatrix>,
    pub layers: Vec<LayerWeights>,
}

impl ModelWeights {
    /// Returns `lm_head` if untied, otherwise falls back to `token_embd`.
    pub fn lm_head(&self) -> &WeightMatrix {
        self.lm_head.as_ref().unwrap_or(&self.token_embd)
    }

    /// Approximate total model weight bytes resident in GPU memory.
    pub fn total_bytes(&self) -> u64 {
        let mut total = self.token_embd.byte_size() + (self.output_norm.numel() as u64) * 4;
        if let Some(ref lm) = self.lm_head {
            total += lm.byte_size();
        }
        for l in &self.layers {
            total += l.qkv_proj.as_ref().map_or(0, WeightMatrix::byte_size)
                + l.q_proj.byte_size()
                + l.k_proj.byte_size()
                + l.v_proj.byte_size()
                + l.o_proj.byte_size()
                + l.gate_up_proj.as_ref().map_or(0, WeightMatrix::byte_size)
                + l.gate_proj.byte_size()
                + l.up_proj.byte_size()
                + l.down_proj.byte_size();
        }
        total
    }

    /// Loads model weights from either a `.gguf` file or a HuggingFace Safetensors directory/file.
    pub fn load(path: impl AsRef<Path>, config: &ModelConfig, target_float_dtype: DType) -> Hc4jResult<Self> {
        let path = path.as_ref();
        if path.is_file() && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
            let gguf = GgufFile::open(path)?;
            Self::from_gguf(&gguf, config)
        } else {
            let reader = SafetensorsReader::open(path)?;
            Self::from_safetensors(&reader, config, target_float_dtype)
        }
    }

    /// Loads weights from an already-opened [`GgufFile`], keeping quantized tensors natively quantized in VRAM.
    pub fn from_gguf(gguf: &GgufFile, config: &ModelConfig) -> Hc4jResult<Self> {
        let load_matrix = |name: &str| -> Hc4jResult<WeightMatrix> {
            let info = gguf.tensor_info(name).ok_or(Hc4jError::NotFound)?;
            if info.ggml_type.to_quant_type().is_some() {
                Ok(WeightMatrix::Quant(gguf.load_quantized_tensor(name)?))
            } else if info.ggml_type == hc4rs::GgmlType::F32 {
                Ok(WeightMatrix::F32(gguf.load_f32_tensor(name)?))
            } else {
                Ok(WeightMatrix::F16(gguf.load_f16_tensor(name)?))
            }
        };
        let load_opt_f32 = |name: &str| -> Hc4jResult<Option<Tensor>> {
            if gguf.tensor_info(name).is_some() {
                Ok(Some(gguf.load_f32_tensor(name)?))
            } else {
                Ok(None)
            }
        };

        let token_embd = load_matrix("token_embd.weight")?;
        let output_norm = gguf.load_f32_tensor("output_norm.weight")?;
        let lm_head = if gguf.tensor_info("output.weight").is_some() {
            Some(load_matrix("output.weight")?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let mut lw = LayerWeights {
                attn_norm: gguf.load_f32_tensor(&format!("blk.{l}.attn_norm.weight"))?,
                post_attn_norm: match load_opt_f32(&format!("blk.{l}.post_attention_norm.weight"))? {
                    Some(t) => Some(t),
                    None => load_opt_f32(&format!("blk.{l}.post_attn_norm.weight"))?,
                },
                qkv_proj: None,
                qkv_bias: None,
                q_proj: load_matrix(&format!("blk.{l}.attn_q.weight"))?,
                k_proj: load_matrix(&format!("blk.{l}.attn_k.weight"))?,
                v_proj: load_matrix(&format!("blk.{l}.attn_v.weight"))?,
                o_proj: load_matrix(&format!("blk.{l}.attn_output.weight"))?,
                q_bias: load_opt_f32(&format!("blk.{l}.attn_q.bias"))?,
                k_bias: load_opt_f32(&format!("blk.{l}.attn_k.bias"))?,
                v_bias: load_opt_f32(&format!("blk.{l}.attn_v.bias"))?,
                o_bias: load_opt_f32(&format!("blk.{l}.attn_output.bias"))?,
                q_norm: load_opt_f32(&format!("blk.{l}.attn_q_norm.weight"))?,
                k_norm: load_opt_f32(&format!("blk.{l}.attn_k_norm.weight"))?,
                ffn_norm: gguf.load_f32_tensor(&format!("blk.{l}.ffn_norm.weight"))?,
                post_ffn_norm: match load_opt_f32(&format!("blk.{l}.post_ffw_norm.weight"))? {
                    Some(t) => Some(t),
                    None => load_opt_f32(&format!("blk.{l}.post_ffn_norm.weight"))?,
                },
                gate_up_proj: None,
                gate_proj: load_matrix(&format!("blk.{l}.ffn_gate.weight"))?,
                up_proj: load_matrix(&format!("blk.{l}.ffn_up.weight"))?,
                down_proj: load_matrix(&format!("blk.{l}.ffn_down.weight"))?,
            };
            lw.try_merge_projections()?;
            layers.push(lw);
        }

        Ok(Self {
            token_embd,
            output_norm,
            lm_head,
            layers,
        })
    }

    /// Loads weights from a HuggingFace [`SafetensorsReader`].
    /// Applies the `+1.0` offset to Gemma norm weights stored in HuggingFace checkpoints.
    pub fn from_safetensors(
        reader: &SafetensorsReader,
        config: &ModelConfig,
        target_float_dtype: DType,
    ) -> Hc4jResult<Self> {
        let dtype = match target_float_dtype {
            DType::F32 | DType::F16 => target_float_dtype,
            DType::I32 => return Err(Hc4jError::InvalidParam("target_float_dtype must be F32 or F16")),
        };
        let gemma_norm_offset = config.arch == ModelArch::Gemma && !config.from_gguf;
        let has_4_norms = reader.has_tensor("model.layers.0.pre_feedforward_layernorm.weight");

        let load_matrix = |name: &str| -> Hc4jResult<WeightMatrix> {
            let t = reader.load_tensor(name, dtype)?;
            Ok(match dtype {
                DType::F32 => WeightMatrix::F32(t),
                DType::F16 => WeightMatrix::F16(t),
                DType::I32 => unreachable!(),
            })
        };
        let load_norm = |name: &str| -> Hc4jResult<Tensor> {
            let t = reader.load_tensor(name, DType::F32)?;
            if gemma_norm_offset {
                t.add_scalar(1.0)
            } else {
                Ok(t)
            }
        };
        let load_opt_norm = |name: &str| -> Hc4jResult<Option<Tensor>> {
            if reader.has_tensor(name) {
                Ok(Some(load_norm(name)?))
            } else {
                Ok(None)
            }
        };
        let load_opt_f32 = |name: &str| -> Hc4jResult<Option<Tensor>> {
            if reader.has_tensor(name) {
                Ok(Some(reader.load_tensor(name, DType::F32)?))
            } else {
                Ok(None)
            }
        };

        let token_embd = load_matrix("model.embed_tokens.weight")?;
        let output_norm = load_norm("model.norm.weight")?;
        let lm_head = if !config.tie_word_embeddings && reader.has_tensor("lm_head.weight") {
            Some(load_matrix("lm_head.weight")?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let attn_norm = load_norm(&format!("{p}.input_layernorm.weight"))?;
            let (post_attn_norm, ffn_norm, post_ffn_norm) = if has_4_norms {
                (
                    load_opt_norm(&format!("{p}.post_attention_layernorm.weight"))?,
                    load_norm(&format!("{p}.pre_feedforward_layernorm.weight"))?,
                    load_opt_norm(&format!("{p}.post_feedforward_layernorm.weight"))?,
                )
            } else {
                (
                    None,
                    load_norm(&format!("{p}.post_attention_layernorm.weight"))?,
                    None,
                )
            };

            let mut lw = LayerWeights {
                attn_norm,
                post_attn_norm,
                qkv_proj: None,
                qkv_bias: None,
                q_proj: load_matrix(&format!("{p}.self_attn.q_proj.weight"))?,
                k_proj: load_matrix(&format!("{p}.self_attn.k_proj.weight"))?,
                v_proj: load_matrix(&format!("{p}.self_attn.v_proj.weight"))?,
                o_proj: load_matrix(&format!("{p}.self_attn.o_proj.weight"))?,
                q_bias: load_opt_f32(&format!("{p}.self_attn.q_proj.bias"))?,
                k_bias: load_opt_f32(&format!("{p}.self_attn.k_proj.bias"))?,
                v_bias: load_opt_f32(&format!("{p}.self_attn.v_proj.bias"))?,
                o_bias: load_opt_f32(&format!("{p}.self_attn.o_proj.bias"))?,
                q_norm: load_opt_norm(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: load_opt_norm(&format!("{p}.self_attn.k_norm.weight"))?,
                ffn_norm,
                post_ffn_norm,
                gate_up_proj: None,
                gate_proj: load_matrix(&format!("{p}.mlp.gate_proj.weight"))?,
                up_proj: load_matrix(&format!("{p}.mlp.up_proj.weight"))?,
                down_proj: load_matrix(&format!("{p}.mlp.down_proj.weight"))?,
            };
            lw.try_merge_projections()?;
            layers.push(lw);
        }

        Ok(Self {
            token_embd,
            output_norm,
            lm_head,
            layers,
        })
    }
}
