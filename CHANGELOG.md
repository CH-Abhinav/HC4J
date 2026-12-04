# Changelog

All notable changes to **hc4x** (`CH-Abhinav/HC4X`, including the `hc4rs` Rust core, `hc4x` CLI, `hc4x-llm` inference runtime, `hc4j` Java 25 SDK, and `hc4py` Python SDK) are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.0] — Unreleased

First unified release of the `hc4x` heterogeneous GPU compute, Vulkan P2P collective, exact scheduling, and zero-CUDA LLM ecosystem.

### Core Rust Engine (`hc4rs`) & 3-Tier Memory Manager
- Added lock-free `wgpu 30.0.0` command streaming (`CommandStream`, `Recorder`, `BatchGuard`) sharing persistent compute passes (`MAX_BATCH_PASSES = 1024`, `256 KiB` uniform ring, deferred `PendingClear`, epoch tracking) across Vulkan, Direct3D 12, Metal, and Mesa Lavapipe.
- Added adapter ranking (`DiscreteGpu > IntegratedGpu > VirtualGpu > Other > Cpu`; DX12 preferred over Vulkan on Windows, plus `HC4J_BACKEND`, `HC4J_ADAPTER`, and WDDM `for_resource_creation = Some(90)` paging guard).
- Added 3-tier memory manager (`VRAM -> Host RAM -> auto-deleting Disk spill`) with lock-free atomic `Budget` enforcement, dual `BTreeMap` LRU eviction, `BTreeMap`/`BTreeSet` best-fit slab sub-allocator with epoch quarantine, `on_driver_oom` clamping, `2 x 32 MiB` `ReadbackRing`, and out-of-core streaming for contiguous elementwise ops, `fusion`, and 2-D `f32` `matmul`.
- Added WGSL kernel families: `elementwise`/`math` (`f32`/`i32`/`f16` casts, 12 trig, 5 exp/log, unary, compares, `where`, 8-D strided views), `fusion` (dynamic SSA `vec4<f32>` WGSL compiler with LVN + commutative canonicalization + unused-helper pruning), `linalg` (`TILE_128`, `TILE_64`, `TILED16`, `GemvRows`/`GemvCols` with `subgroupAdd`, `f16_matmul`, 6-D broadcast `batched`), `nn` (`activations`, `row_ops`, `embedding`, `rope`, `kv_cache`, `gqa_decode_attn`), and `reduce` (2-pass full, row-wise, axis, argmax/argmin).
- Validated portable WGSL shaders via `naga 30.0.0` at build & test time (`Capabilities::empty()`, subgroup, and packed-f16 suites) with D3D12 FXC workarounds (`zero_initialize_workgroup_memory: false`, GELU `[-10, 10]` clamp).

### Quantization (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`), Portable `f16` & GGUF v2/v3 Reader
- Added packed IEEE-754 `f16` support via `unpack2x16float` / `pack2x16float` inside WGSL 1.0 (works even on GPUs reporting `shader_f16=false`).
- Added `QuantizedTensor` (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) with fused dequant-in-registers GEMV/GEMM (`dispatch_matmul_f32_quant`), fused quantized embedding gather (`dispatch_embedding_quant`), and full tensor dequantizer (`dispatch_dequantize_f32`).
- Added GGUF v2/v3 reader and GGUF v3 writer (`hc4rs::io::gguf`) alongside `F32`/`F16`/`BF16` tensor conversion.

### Multi-GPU Vulkan P2P Collectives & Exact Zero-Parameter Optimizer
- Added raw Vulkan 1.2 (`ash 0.38`) collective transport with 3-tier probing: Tier 1 (`OPAQUE_FD` / `VK_EXT_external_memory_dma_buf` / `OPAQUE_WIN32`), Tier 1.5 (`VK_EXT_external_memory_host` with `2 MiB` Linux hugepages or `VirtualAlloc`), and persistent double-buffered Tier 2 host staging (`probe_latency_us` using timeline semaphores; `wgpu` fallback on macOS).
- Added live sentinel payload corruption checks (`-1.0` pre-clear + head/tail sentinel verification) automatically rejecting silent broken P2P driver imports (verified on Kaggle 2× Tesla T4).
- Added dual-queue continuous spin-wait Ring AllReduce (`hc4j_collective_allreduce_sum[_subset]`), hierarchical multi-island AllReduce, `gemm_bias_act` (with build-time SPIR-V `reg64`/`reg128`), `split_kv_attn`, `elem_mul`, `HC4J_TOPO_V5` disk topology cache, and `AVX2+FMA+F16C` CPU kernels (`hc4j_cpu_*`).
- Implemented Exact Theorems 1–4 planner (`ring_tsp`, `mst_islands`, `convex_spill`, `role_planner`) supporting `O(N^2 2^N)` bottleneck-TSP, zero-parameter MST islands, 3-tier spill LP with explicit Host CPU worker (`rank = -1`), and Zero-Waste Split-KV straggler reclamation.

### Native Rust LLM Engine (`hc4x-llm`) & Standalone `hc4x` CLI
- Added standalone `hc4x-llm` crate depending solely on `hc4rs`: supports `Llama`, `Qwen2`, `Qwen3`, `Mistral`, and `Gemma` (2/3/4), GGUF + HF Safetensors loaders, BPE/SentencePiece tokenizers, online GQA decode attention, sampler, and chat templates (`ChatMl`, `Llama3`, `Gemma`, `Mistral`, `Raw`).
- Added `hc4x` CLI binary (`hc4x-cli`) with `info`, `run` (one-shot & interactive REPL + `hf://` OS `curl` downloader), `serve` (OpenAI-compatible `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` JSON + SSE), and `bench` (`--quick`, `--json`, `--include-cpu`, `--model`).

### Java 25 Flagship SDK (`hc4j`) & Examples / Benchmarks
- Delivered strict JPMS (`requires java.base`) Java 25 SDK over Panama Foreign Function & Memory API (`112/116` C symbols bound) with 5-stage SHA-256-verified `NativeLoader`, atomic ref-counted `VramHandle`, `GpuScope`, `GpuBatch`, `Tensor` (rank-8 views, slices, broadcasting), `QuantizedTensor`, `FusedExpr`, `DistributedExecutor`, `DistributedMlpSession`, and `SplitKvSession`.
- Added `:examples` (`LlamaRunner` + mmap `SafetensorsReader`) and `:benchmarks` (21 JMH microbenchmarks across 25 parameterized cases).

### Thin Python SDK (`hc4py`) & C99 ABI (`hc4x.h`, 116 Symbols)
- Stabilized panic-guarded `native/ffi` (`hc4x-ffi`) & `native/include/hc4x.h` exposing `116` C functions and `13` `#[repr(C)]` structs (`MemStats`, `EngineStats`, `AdapterInfoC`, `LinkInfo`, `DeviceProfileC`, `IslandHeaderC`, `HostCpuProfileC`, `WorkloadSpecC`, `ShardAllocationC`, `WorkloadPlanHeaderC`, `SplitKvSpecC`, `SplitKvAssignmentC`, `RolePlanHeaderC`).
- Added zero-required-dependency Python 3.10+ `ctypes` SDK (`hc4py`) binding all `116` symbols and `13` structs with optional zero-copy NumPy bridge and custom PEP 427 wheel builder (`scripts/build_hc4py_wheel.py`).

### Cross-OS CI/CD & Prebuilt Distribution Packaging
- Configured `.github/workflows/ci.yml` (3-OS MSRV 1.88 + `-D warnings` Clippy, full Linux Lavapipe end-to-end GPU test stack, Windows/macOS cross-OS builds, strict JPMS checks, installer dry-runs) and `.github/workflows/release.yml` (5-platform release artifacts, PyPI, `crates.io`, and Maven Central Portal automation).
- Rebranded repository URLs and release metadata to `CH-Abhinav/HC4X` while keeping binary/package/module identifiers (`hc4j`, `hc4rs`, `hc4py`, `hc4x`) 100% backwards-compatible.
- Verified baseline: `211` Rust tests + `209` Java tests + `16` Python tests with `0` warnings.

---

## [0.0.1] — 2026-08-02

- Initial proof-of-concept: WGSL trigonometric kernels bound into Java Panama FFM over `wgpu`.
