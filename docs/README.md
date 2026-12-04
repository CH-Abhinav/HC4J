# `hc4x` Documentation Hub

Welcome to the official documentation for **`hc4x`** (`CH-Abhinav/HC4X`) — the zero-CUDA heterogeneous GPU tensor engine (`hc4rs`), raw Vulkan P2P collective runtime, standalone GGUF/Safetensors LLM engine & CLI (`hc4x-llm`, `hc4x`), **Java 25** flagship SDK (`hc4j`), and **Python** SDK (`hc4py`).

---

## Guides (`docs/guide/`)

| Document | Focus |
| :--- | :--- |
| [Getting Started](guide/getting-started.md) | Install & first GPU compute across `hc4x` CLI, Rust, Java 25, and Python |
| [Tensors, DTypes & Views](guide/tensors-and-views.md) | `f32`/`i32`/`f16`, atomic ref-counted handles, slicing, broadcasting, aliasing safety, `GpuScope`, zero-copy `MemorySegment` & NumPy |
| [Quantization & GGUF](guide/quantization-and-gguf.md) | `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K` layouts, GGUF v2/v3, fused GEMV/GEMM & `QuantizedTensor` across Rust/Java/Python |
| [CLI & OpenAI Server](guide/cli-and-openai-server.md) | `hc4x run`, `hf://` pulls, `hc4x serve` (Open WebUI / Cline / Cursor / `curl` SSE), `hc4x bench`, `hc4x info` |
| [Multi-GPU & Collectives](guide/multi-gpu-and-collectives.md) | Vulkan P2P, Tier 1/1.5/2, `WorkloadPlanner`, `DistributedExecutor`, `SplitKvSession` & environment variables |
| [Kernel Fusion](guide/kernel-fusion.md) | `FusedExpr` SSA WGSL compiler, postfix wire encoding, LVN & canonicalization |

## Architecture & Internals (`docs/internals/`)

| Document | Focus |
| :--- | :--- |
| [Architecture](internals/architecture.md) | 4-crate Rust workspace (`hc4rs`/`hc4x-ffi`/`hc4x-llm`/`hc4x-cli`), Java 25 Panama FFM, Python `ctypes`, WGSL/SPIR-V pipeline |
| [Memory Tiering & Streaming](internals/memory-tiering.md) | 3-tier VRAM → Host RAM → Disk spill, lock-free atomic budgets, best-fit slabs, epoch quarantine, OOM clamping, streaming matrix |
| [Vulkan P2P & Topology](internals/vulkan-p2p-topology.md) | Tier 1 `dma_buf`/`OPAQUE_WIN32`, Tier 1.5 `VK_EXT_external_memory_host`, Tier 2 + timeline probes, dual-queue ring, sentinel integrity checks, `HC4J_TOPO_V5` cache |
| [Exact Convex Optimizer](internals/exact-convex-optimizer.md) | Theorems 1–4 ($O(N^2 2^N)$ bottleneck-TSP, MST islands, 3-tier convex spill + Host CPU node + minimax, Zero-Waste Split-KV Reclamation) |

## Reference (`docs/reference/`)

| Document | Focus |
| :--- | :--- |
| [Java 25 API (`hc4j`)](reference/api-java.md) | Exported JPMS packages: `hc4j`, `hc4j.engine`, `hc4j.linalg`, `hc4j.nn`, `hc4j.collective` |
| [Rust API (`hc4rs` & `hc4x-llm`)](reference/api-rust.md) | Safe Rust tensors, kernels, collectives, optimizer, GGUF/Safetensors loaders & LLM runner |
| [Python API (`hc4py`)](reference/api-python.md) | `hc4py` modules, `Tensor`, `QuantizedTensor`, `FusedExpr`, `Collective`, `optimizer` |
| [C99 ABI Reference](reference/c-abi-reference.md) | All 116 functions, 13 `#[repr(C)]` structs & status codes in `native/include/hc4x.h` |
| [Performance & Benchmarks](reference/performance.md) | Verified 2× Tesla T4 vs. PyTorch/NCCL/cuBLAS, Intel UHD 620 DX12, Lavapipe & JMH methodology |

## Contributing (`docs/contributing/`)

| Document | Focus |
| :--- | :--- |
| [Contributing Index](contributing/README.md) | Module layout, verification gates & entry points |
| [SDK Authoring Guide](contributing/sdk-authoring-guide.md) | Contract, 116 C-ABI exports, safety invariants & starter blueprints for Path A (FFI) and Path B (JVM) |
