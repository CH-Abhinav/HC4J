# `hc4x` System Architecture

`hc4x` centralizes GPU memory management, WGSL/SPIR-V kernels, Vulkan P2P collectives, exact heterogeneous scheduling, and native LLM inference inside a **4-crate Rust workspace** (`native/`), exposed through a panic-guarded C99 ABI (`native/include/hc4x.h`, 116 functions, 13 structs).

---

## 1. 4-Crate Rust Workspace (`native/`)

| Crate | Path | Type & Key Dependencies | Responsibility |
| :--- | :--- | :--- | :--- |
| **`hc4rs`** | [`native/core/`](../../native/core/) | Library (`edition = "2024"`, MSRV `1.88`); `wgpu 30.0.0`, `ash 0.38`, `pollster`, `bytemuck`, `naga 30.0.0` | Engine, command stream, 3-tier memory manager, WGSL/SPIR-V compute kernels, GGUF I/O, Vulkan P2P + `wgpu` collectives, CPU AVX2 kernels, Theorems 1–4 planner, safe Rust SDK |
| **`hc4x-ffi`** | [`native/ffi/`](../../native/ffi/) | `cdylib` -> `hc4j.dll` / `libhc4j.so` / `libhc4j.dylib` | `ffi_guard`-wrapped `#[unsafe(no_mangle)] extern "C"` surface implementing all 116 exports of `hc4x.h` |
| **`hc4x-llm`** | [`native/llm/`](../../native/llm/) | Library; depends strictly on `hc4rs` | Zero-external-dep transformer inference (`Llama`, `Qwen2`, `Qwen3`, `Mistral`, `Gemma` 2/3/4), GGUF & Safetensors loaders, BPE/SentencePiece tokenizers, KV-cache runner, sampler, chat templates |
| **`hc4x-cli`** | [`native/cli/`](../../native/cli/) | Binary `hc4x`; depends on `hc4rs`, `hc4x-llm` | `info`, `run`, OpenAI HTTP `serve`, `bench`, and `hf://` OS `curl` downloader |

---

## 2. Language Runtime Tiers

- **Tier 1 (Zero C-ABI Overhead / First-Class Runtimes):**
  - **Rust (`hc4rs`, `hc4x-llm`, `hc4x-cli`):** Native Rust ownership over `Tensor`, `Engine`, `LlmRunner`, `Collective`, and `Optimizer`.
  - **Java 25 (`core/` → `hc4j`, JPMS `requires java.base`):** Binds `112/116` C-ABI symbols via static final Panama `MethodHandle`s (`NativeBindings.java`) with 5-stage SHA-256-verified `NativeLoader`, atomic ref-counted `VramHandle`, `GpuScope`, `DistributedExecutor`, `DistributedMlpSession`, and `SplitKvSession`.
- **Tier 2 (Thin Zero-Logic Wrappers):**
  - **Python (`sdks/python/` → `hc4py`):** Standard-library `ctypes.CDLL` binding all `116` C symbols and `13` structs with optional zero-copy `numpy` interop.
  - **Community Bundles:** Path A (native C-ABI: C/C++, Go, TypeScript/Bun, C#, Swift) and Path B (JVM over `hc4j`: Kotlin, Scala, Clojure). See [sdk-authoring-guide.md](../contributing/sdk-authoring-guide.md).

---

## 3. Command Stream & WGSL / SPIR-V Pipeline (`native/core/src/engine/`)

- **Adapter Selection (`adapter.rs`):** Ranks `(device_rank, backend_rank, Reverse(index))` preferring `DiscreteGpu > IntegratedGpu > VirtualGpu > Other > Cpu` and `Dx12` on Windows vs `Vulkan`/`Metal` elsewhere (`GL` excluded by default). Applies `for_resource_creation = Some(90)` on Windows to prevent silent WDDM host-RAM paging and overrides WebGPU storage binding / buffer size defaults up to `adapter.limits()`.
- **Persistent Compute Pass (`stream.rs`):** `CommandStream` keeps one active `ComputePass<'static>` open across consecutive compute ops (`MAX_BATCH_PASSES = 1024`), rotates a `256 KiB` `"HC4J Uniform Ring"` (`1024 x 256 B` slots) uploaded once per flush, defers `PendingClear`s, and tracks monotonically increasing `submitted_epoch` / `completed_epoch` completion callbacks.
- **Shader Compilation & D3D12/Vulkan Workarounds:**
  - `native/core/build.rs` compiles `reduce`, `elem_mul`, `split_kv_attn`, `gemm_bias_act`, `bench_fma`, `bench_vram_bw`, `reg64`, and `reg128` via `naga 30.0.0` to SPIR-V 1.2 for raw Vulkan collectives.
  - Core compute uses runtime-cached WGSL keyed by `"{shader_name}::{entry_point}"` with `zero_initialize_workgroup_memory: false` (eliminating D3D12 FXC compile hangs), `var<storage, read_write>` across every storage binding (wgpu slab aliasing rule), 2-D/3-D grid folding (`65535` workgroup cap), and `"hc4j-warmup"` background matmul precompilation (`HC4J_WARMUP=0` disables).
