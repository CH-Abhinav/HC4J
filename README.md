# hc4x — Zero-CUDA Heterogeneous GPU Compute, Vulkan P2P Collectives & Multi-Language LLM Inference Engine

[![CI](https://github.com/CH-Abhinav/HC4X/actions/workflows/ci.yml/badge.svg)](https://github.com/CH-Abhinav/HC4X/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Rust MSRV 1.88](https://img.shields.io/badge/Rust-MSRV%201.88%20(2024)-orange.svg)](native/Cargo.toml)
[![Java 25 Panama FFM](https://img.shields.io/badge/Java-25%20Panama%20FFM%20%2F%20JPMS-red.svg)](core/build.gradle)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](sdks/python/pyproject.toml)

[Quickstart](#30-second-quickstart) • [Benchmarks](#benchmarks-zero-cuda-vs-pytorch-cuda--nccl) • [Hardware Leaderboard](HARDWARE.md) • [Architecture](#architecture) • [Docs](docs/README.md) • [SDK Authoring Guide](docs/contributing/sdk-authoring-guide.md)

**hc4x** is a vendor-neutral GPU tensor engine, raw Vulkan P2P collective runtime, exact heterogeneous workload scheduler, and native GGUF/Safetensors LLM inference stack written in safe Rust (`hc4rs`, `hc4x-llm`, `hc4x-cli`) with first-class **Java 25 Panama FFM** (`hc4j`) and **Python** (`hc4py`) SDKs — with zero CUDA or cuBLAS dependencies.

## Why hc4x?

- **Zero CUDA Lock-In:** Runs on NVIDIA, AMD, Intel (including `shader_f16=false` iGPUs), and Apple Silicon from a single portable WGSL 1.0 + raw Vulkan (`ash 0.38`) core over `wgpu 30` (Vulkan / DX12 / Metal).
- **Topology-Aware Multi-GPU Collectives:** 3-tier automatic interconnect probing (Tier 1 `OPAQUE_FD` / `dma_buf` / `OPAQUE_WIN32` → Tier 1.5 `VK_EXT_external_memory_host` → Tier 2 staged channels, with timeline-semaphore latency probing), live payload integrity verification, dual-queue continuous spin-wait Ring AllReduce, and zero-parameter MST fast-island clustering.
- **Never-OOM 3-Tier Memory & Exact Convex Optimizer:** VRAM → Host RAM → auto-deleting Disk spill slab allocator with epoch quarantine + Exact Theorems 1–4 ($O(N^2 2^N)$ bottleneck-TSP, MST dendrogram, 3-tier convex spilling with explicit Host CPU node + $O(m \log m)$ minimax, and Zero-Waste Split-KV Straggler Reclamation).
- **Native GGUF (`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`) + Safetensors LLM Engine & OpenAI Server:** Standalone `hc4x` CLI (`run`, `serve`, `bench`, `info`) running Llama 3, Qwen2.5, Qwen3, Mistral, and Dense Gemma (2/3/4) with zero JVM or Python runtime required.
- **Two-Tier Multi-Language Ecosystem:** Rust (`hc4rs`) and Java 25 (`hc4j`, pure `java.base` JPMS) as Tier-1 first-class runtimes; Python (`hc4py`) and community SDKs as thin, zero-business-logic wrappers over `native/include/hc4x.h` (116 C-ABI symbols) or `hc4j` (for JVM languages).

---

## Benchmarks: Zero-CUDA vs. PyTorch CUDA / NCCL

All tables below report verified warm measurements on real **2× NVIDIA Tesla T4** hardware (Kaggle Linux, Vulkan driver `580.178.04`, `subgroups=true`, `shader_f16=true`, zero CUDA runtime). See [HARDWARE.md](HARDWARE.md) and [docs/reference/performance.md](docs/reference/performance.md) for consumer Intel UHD 620 DX12 numbers and full methodology.

> [!IMPORTANT]
> **Real Hardware Integrity Story (Live Probe Catch):** On Kaggle's virtualized 2× T4 PCIe fabric (`device_groups: 2`, `sizes=[1, 1]`), NVIDIA's Vulkan driver permitted `OPAQUE_FD` export/import without returning a Vulkan API error, yet reads returned silent corrupted data (`idx=0, got=-1, expected=7.5`). `hc4x`'s sentinel payload integrity verifier caught the corruption automatically, rejected Tier 1, and fell back to verified Tier 1.5 `HOST_SHARED_DMA` (`4.9–5.0 GB/s`, `~700–875 us`).

### 1. 2× Tesla T4 Ring AllReduce BusBW (Dual-Queue Spin-Wait vs. NVIDIA CUDA NCCL)

| Payload (`N = 2`) | NCCL Default | NCCL SHM | `hc4x` Direct | `hc4x` Copy (`HOST_SHARED_DMA`) | `hc4x` Staged (Tier 2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1 MiB** | `0.43 ms` (`2.45 GB/s`) | `0.38 ms` (`2.75 GB/s`) | `0.49 ms` (`2.14 GB/s`) | `0.51 ms` (`2.05 GB/s`) | `0.78 ms` (`1.35 GB/s`) |
| **4 MiB** | `1.14 ms` (`3.67 GB/s`) | `1.14 ms` (`3.69 GB/s`) | — | `1.52 ms` (`2.77 GB/s`) | `2.63 ms` (`1.60 GB/s`) |
| **16 MiB** | `4.31 ms` (`3.89 GB/s`) | `4.23 ms` (`3.96 GB/s`) | — | `5.27 ms` (`3.18 GB/s`) | `9.23 ms` (`1.82 GB/s`) |
| **64 MiB (`slices=4`)** | `16.78 ms` (`4.00 GB/s`) | `16.67 ms` (`4.03 GB/s`) | `15.93 ms` (`4.21 GB/s`) | **`14.71 ms` (`4.56 GB/s`, +13.3% vs NCCL)** | `32.15 ms` (`2.09 GB/s`, 2.18× slower) |

### 2. End-to-End Qwen2.5-1.5B-Instruct FP16 & Single-GPU Kernels vs. PyTorch CUDA

| Workload (1× Tesla T4) | PyTorch CUDA | `hc4x` Vulkan (No Tensor Cores) | Comparison / Accuracy |
| :--- | :---: | :---: | :--- |
| **Qwen2.5-1.5B Short (`S=39`, `TILE_64`)** | Prefill `853.6 tok/s`, Decode `26.10 tok/s` | Prefill `236.55 tok/s` (`164.87 ms`), **Decode `39.15 tok/s` (`25.54 ms/tok`)** | **+50.0% faster Decode** (Java 25, `3,098 MiB` VRAM) |
| **Qwen2.5-1.5B Long (`S=126`, `TILE_128`)** | Prefill `2,881.7 tok/s`, Decode `25.60 tok/s` | Prefill `431.66 tok/s` (`291.90 ms`), **Decode `38.65 tok/s` (`25.87 ms/tok`)** | **+51.0% faster Decode** (prefill uses Tensor Cores on PT) |
| **Qwen1.5B LM Head GEMV (`1536 -> 151936`, F16)** | `3,393 us` (`137.6 GB/s`) | **`1,970 us` (`236.9 GB/s`)** | **1.72× faster than PyTorch CUDA** |
| **Llama-8B Up / Down GEMV (`M=1`, F16)** | `475 us` (`247.4 GB/s`) / `487 us` (`241.4 GB/s`) | `635 us` (`184.8 GB/s`) / `644 us` (`182.4 GB/s`) | `75%` / `76%` of CUDA bandwidth |
| **FP32 GEMM `1024³` / `2048³` / `4096³`** | `0.65` / `4.02` / `33.18 ms` (`3.32` / `4.27` / `4.14 TF`) | `1.07` / `6.73` / `41.31 ms` (`2.01` / `2.55` / `3.33 TF`) | `60.5%` / `59.8%` / **`80.3%` of cuBLAS** (`max err 0.00e+00` at `4096³`) |

### 3. 2-GPU Tensor-Parallel GEMM + AllReduce (`Y = A0@B0 + A1@B1`, FP32) vs. PyTorch + NCCL

| Shape (Sync Bytes) | PyTorch CUDA + NCCL | `hc4x` Vulkan P2P/DMA | End-to-End Verdict |
| :--- | :---: | :---: | :--- |
| **`512×4096×4096` (`8 MiB`)** | `5.38 ms` (`3.2 + 2.22`) | **`4.98 ms` (`2.3 + 2.70`)** | **`hc4x` wins end-to-end** (`max_abs_err = 3.43e-07`) |
| **`1024×4096×4096` (`16 MiB`)** | `9.98 ms` (`6.1 + 3.89`) | **`8.37 ms` (`3.8 + 4.51`)** | **`hc4x` wins end-to-end (+19% faster)** |
| **`2048×4096×4096` (`32 MiB`)** | `13.78 ms` (`5.7 + 7.95`) | `15.10 ms` (`7.1 + 7.91`) | Sync `1.00×` parity |
| **`4096×4096×4096` (`64 MiB`)** | `27.64 ms` (`11.1 + 16.30`) | `29.07 ms` (`14.4 + 14.68`) | **Sync `1.11×` faster than NCCL** |

Run `hc4x bench` on your own GPU and open a PR to add your row to [HARDWARE.md](HARDWARE.md)!

---

## 30-Second Quickstart

### Standalone CLI (`hc4x`)

Install the prebuilt binary on Linux/macOS or Windows, or run from source:

```bash
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/CH-Abhinav/HC4X/main/scripts/install.sh | sh
```
```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/CH-Abhinav/HC4X/main/scripts/install.ps1 | iex
```

```bash
hc4x info
hc4x run hf://Qwen/Qwen2.5-0.5B-Instruct-GGUF --prompt "Explain Vulkan subgroups cleanly"
hc4x serve hf://Qwen/Qwen2.5-0.5B-Instruct-GGUF --port 8080
hc4x bench --quick
```

Query the OpenAI-compatible server with streaming SSE or JSON:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Hello hc4x!"}],"stream":true}'
```

### Python (`hc4py`)

```bash
pip install "hc4py[numpy]"
```

```python
import numpy as np
import hc4py

with hc4py.Tensor.from_numpy(np.random.randn(512, 512).astype(np.float32)) as a, \
     hc4py.Tensor.from_numpy(np.random.randn(512, 512).astype(np.float32)) as b, \
     hc4py.linalg.matmul(a, b) as c:
    out = c.numpy()  # Zero-copy pointer upload/download over C ABI

with hc4py.Collective(ranks=2) as col:
    plan = hc4py.optimizer.plan_work(
        col.device_profiles(), col.topology(),
        hc4py.optimizer.WorkloadSpec(total_units=4096, flops_per_unit=1e7, bytes_per_unit=8192),
    )
```

### Java 25 (`hc4j`)

Coordinates: `io.github.ch-abhinav:hc4j:0.1.0` (launch JVM with `--enable-native-access=ALL-UNNAMED`).

```java
import hc4j.*;
import hc4j.linalg.Linalg;
import java.lang.foreign.Arena;

try (GpuScope scope = GpuScope.open(); Arena host = Arena.ofConfined()) {
    var seg = host.allocateFrom(DType.f32.layout, new float[128 * 256]);
    Tensor a = scope.track(Tensor.fromSegment(seg, DType.f32, 128, 256));
    QuantizedTensor qW = scope.track(
            QuantizedTensor.fromBytes(q4kBytes, QuantType.Q4_K, 512, 256));
    Tensor y = scope.track(Linalg.matmulQuantized(a, qW));
}
```

### Rust (`hc4rs`)

```bash
cargo add hc4rs
```

```rust
use hc4rs::{Collective, Linalg, Tensor};

let a = Tensor::from_f32(&vec![1.0; 256 * 256], &[256, 256])?;
let b = Tensor::from_f32(&vec![2.0; 256 * 256], &[256, 256])?;
let c = Linalg::matmul(&a, &b)?;
let col = Collective::open(2)?;
println!("backend={} links={}", col.backend_name()?, col.links()?.len());
```

---

## Architecture

```
  +------------------------------------------------------------------------+
  |                  Tier-1 Runtimes & Standalone Binaries                 |
  |   Rust SDK & Engine: hc4rs   |  Native LLM & CLI: hc4x-llm / hc4x      |
  |   Java 25 Flagship:  hc4j (pure java.base JPMS over Panama FFM)        |
  +----------------------------------+-------------------------------------+
                                     |
  +----------------------------------v-------------------------------------+
  |             Tier-2 Thin SDKs & Stable C99 ABI Boundary                 |
  |   Python SDK: hc4py (ctypes) | Community C/C++/Go/TS/Kotlin/Scala SDKs |
  |   native/ffi (hc4x-ffi -> hc4j.dll / libhc4j.so / libhc4j.dylib)       |
  |   native/include/hc4x.h (116 panic-guarded functions, 13 structs)      |
  +----------------------------------+-------------------------------------+
                                     |
  +----------------------------------v-------------------------------------+
  |                   native/core (hc4rs Core Engine)                      |
  |   CommandStream + WGSL/SPIR-V Kernels (wgpu 30 / naga 30)              |
  |   3-Tier Memory Manager (VRAM slabs + Host RAM + Disk spill)           |
  |   Raw Vulkan P2P Collectives (ash 0.38: T1 / T1.5 / T2) + CPU AVX2     |
  |   Exact Theorems 1-4 Optimizer (Ring TSP, MST Islands, Convex Spill)   |
  +------------------------------------------------------------------------+
```

---

## Honest `v0.1.0` Scope & Limitations

- **Forward-pass inference & collectives only:** No autograd / backward pass / optimizer training loops yet (planned for future releases).
- **Single-host multi-device only:** Collectives span physical/loopback GPUs plus local host CPU on one machine; multi-node TCP/RDMA clustering is out of scope for `v0.1.0`.
- **LLM runtime scope (`hc4x-llm`):** Supports dense Llama, Qwen2, Qwen3, Mistral, and Dense Gemma (2/3/4) in GGUF (`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`) and Safetensors (`F32`/`F16`/`BF16`). No MoE, vision encoders, LoRA, YaRN/NTK `rope_scaling`, or continuous batching yet; `hc4x run --distributed` currently wires Split-KV decode across ranks (prefill remains single-GPU).
- **No hardware Tensor Cores yet:** `hc4x` uses portable WGSL 1.0 + SPIR-V 1.2; `VK_KHR_cooperative_matrix` Tensor Core acceleration for prefill GEMM is planned for `v0.2+`.

---

## Documentation & Community

- **[Full Documentation Hub](docs/README.md)** — Guides, Internals, API References, and Contributing Guides
- **[Hardware Leaderboard](HARDWARE.md)** — Verified hardware results & submission steps
- **[Changelog](CHANGELOG.md)** & **[Contributing Guide](CONTRIBUTING.md)**
- Licensed under the [Apache License 2.0](LICENSE).
