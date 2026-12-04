# Quantization & GGUF

`hc4x` executes quantized linear layers and token embeddings **directly from packed quantized VRAM buffers** (dequantizing blocks inside registers in WGSL, without materializing full `f32` weight matrices).

---

## 1. Supported Block Formats (`QuantType`)

All 4 formats are verified in `native/core/src/kernels/quant/types.rs` (`block_elements` × `block_bytes`):

| `QuantType` | Code | Elements / Block | Bytes / Block | Block Layout |
| :--- | :---: | :---: | :---: | :--- |
| **`Q4_0`** | `0` | `32` | `18` | `f16` scale `d` (`2 B`) + `16 B` split-half 4-bit nibbles |
| **`Q8_0`** | `1` | `32` | `34` | `f16` scale `d` (`2 B`) + `32 B` signed `i8` weights |
| **`Q4_K`** | `2` | `256` | `144` | `f16 d` (`2 B`) + `f16 dmin` (`2 B`) + `12 B` packed 6-bit sub-block scales/mins + `128 B` nibbles |
| **`Q6_K`** | `3` | `256` | `210` | `128 B` low nibbles (`ql`) + `64 B` high 2-bits (`qh`) + `16 B` `i8` scales + `f16 d` at offset `208` |

*Requirements:* `QuantizedTensor` shapes are validated so `last_dim % block_size == 0` (`u32::MAX` raw byte cap; requires VRAM residency).

---

## 2. Fused Quantized Kernels (`kernels/quant/`)

- **Decode GEMV (`M == 1`, `gemv_quant_wgsl`):** Dispatches `@workgroup_size(256)` (`8` rows/workgroup, `32` lanes/row). Reads packed weight blocks directly in registers and reduces across 32 lanes via `subgroupAdd` when `subgroup_min == subgroup_max == 32`, falling back to shared memory `partial[256]` otherwise (e.g. `subgroups=false` Intel iGPUs or wave64 AMD GPUs).
- **Prefill GEMM (`M > 1`, `gemm_tiled16_quant_wgsl`):** `16×16` shared-memory tile calling `dequant_at` into `tile_b[256]`.
- **Quantized Embedding (`embedding_quant_wgsl`):** Indexed row gather (`I32` token IDs → `F32` `[num_tokens, hidden_dim]`).
- **Explicit Dequantization (`dequantize_f32_wgsl`):** Unpacks `[N]` or `[rows, cols]` `QuantizedTensor` → contiguous `f32` `Tensor`.

---

## 3. Cross-Language Usage

- **Rust (`hc4rs`):**
  ```rust
  use hc4rs::{Linalg, Nn, QuantType, QuantizedTensor, Tensor};
  let qw = QuantizedTensor::from_bytes(&bytes, QuantType::Q4K, &[out_dim, in_dim])?;
  let y = Linalg::matmul_quantized(&x, &qw)?;          // x @ qw^T
  let emb = Nn::embedding_quantized(&qw, &token_ids)?; // token lookup
  let full_f32 = qw.dequantize()?;
  ```
- **Java 25 (`hc4j`):** `QuantizedTensor.fromBytes(bytes, QuantType.Q4_K, rows, cols)` (or `fromSegment(...)`), `Linalg.matmulQuantized(a, qw)`, `Nn.embeddingQuantized(qw, ids)`, `qw.dequantize()`.
- **Python (`hc4py`):** `hc4py.QuantizedTensor.from_bytes(raw, hc4py.QuantType.Q4_K, (rows, cols))`, `hc4py.linalg.matmul_quantized(a, qw)`, `hc4py.nn.embedding_quantized(qw, ids)`.

---

## 4. GGUF v2 / v3 Reader & Writer (`hc4rs::io::gguf`)

- Reads **GGUF v2 and v3**, writes **GGUF v3** (`GgufWriter`).
- Loads `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, `F32`, `F16`, and `BF16` directly.
- Other GGML types (`Q4_1`, `Q5_0`, `Q5_1`, `Q8_1`, `Q2_K`, `Q3_K`, `Q5_K`, `Q8_K`) are parsed in metadata tables and rejected cleanly with `Hc4jError::Unsupported`.
