# Performance & Verified Benchmark Reference

All figures below were measured directly on real hardware (`2× NVIDIA Tesla T4` Kaggle Linux Vulkan + `Intel UHD Graphics 620` Windows DX12 / Mesa Lavapipe). See [HARDWARE.md](../../HARDWARE.md) for the community leaderboard.

---

## 1. Environment A: 2× NVIDIA Tesla T4 (Kaggle Linux, Vulkan `580.178.04`, Zero CUDA)

- **Device Probes (Warm Median):** NVIDIA Tesla T4 (`15.2 GiB` VRAM, `227–238 GB/s` VRAM BW, `2.65–3.98 TFLOP/s` FP32 FMA, dedicated DMA transfer queue `compute_qf=0, send_qf=1`, `subgroups=true`, `shader_f16=true`).
- **Live Integrity Verification Catch:** Virtualized PCIe (`device_groups: 2`, `sizes=[1, 1]`) allowed `OPAQUE_FD` export/import without Vulkan API errors, but returned corrupted data (`idx=0, got=-1, expected=7.5`). `hc4x`'s sentinel check rejected Tier 1 automatically and selected **Tier 1.5 `HOST_SHARED_DMA`** (`4.9–5.0 GB/s`, `~700–875 us`).

### Multi-GPU Ring AllReduce BusBW (`N = 2`) vs. NVIDIA CUDA NCCL

| Payload | NCCL Default | NCCL SHM | `hc4x` Direct | `hc4x` Copy (`HOST_SHARED_DMA`) | `hc4x` Staged (Tier 2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1 MiB` | `0.43 ms` (`2.45 GB/s`) | `0.38 ms` (`2.75 GB/s`) | `0.49 ms` (`2.14 GB/s`) | `0.51 ms` (`2.05 GB/s`) | `0.78 ms` (`1.35 GB/s`) |
| `4 MiB` | `1.14 ms` (`3.67 GB/s`) | `1.14 ms` (`3.69 GB/s`) | — | `1.52 ms` (`2.77 GB/s`) | `2.63 ms` (`1.60 GB/s`) |
| `16 MiB` | `4.31 ms` (`3.89 GB/s`) | `4.23 ms` (`3.96 GB/s`) | — | `5.27 ms` (`3.18 GB/s`) | `9.23 ms` (`1.82 GB/s`) |
| `64 MiB` (`slices=4`) | `16.78 ms` (`4.00 GB/s`) | `16.67 ms` (`4.03 GB/s`) | `15.93 ms` (`4.21 GB/s`) | **`14.71 ms` (`4.56 GB/s`, +13.3% vs NCCL)** | `32.15 ms` (`2.09 GB/s`, `2.18×` slower) |

### 1-GPU FP32 GEMM (`C = A @ B`) vs. PyTorch CUDA / cuBLAS

| Shape | PyTorch CUDA / cuBLAS | `hc4x` Vulkan | Ratio / Max Abs Error |
| :--- | :---: | :---: | :--- |
| `1024×1024×1024` | `0.65 ms` (`3.32 TF`) | `1.07 ms` (`2.01 TF`) | `60.5%`, `max err 1.91e-05` |
| `2048×2048×2048` | `4.02 ms` (`4.27 TF`) | `6.73 ms` (`2.55 TF`) | `59.8%`, `max err 4.01e-05` |
| `4096×4096×4096` | `33.18 ms` (`4.14 TF`) | `41.31 ms` (`3.33 TF`) | **`80.3%` of cuBLAS**, `max err 0.00e+00` |

### 1-GPU Decode GEMV (`M = 1`, F16 Weights `y = x @ W^T`) vs. PyTorch CUDA FP16

| Projection | PyTorch CUDA FP16 | `hc4x` Vulkan | Ratio |
| :--- | :---: | :---: | :--- |
| **Qwen1.5B LM Head (`1536 -> 151936`)** | `3,393 us` (`137.6 GB/s`) | **`1,970 us` (`236.9 GB/s`)** | **`1.72×` faster than PyTorch CUDA** |
| **Llama-8B Up** | `475 us` (`247.4 GB/s`) | `635 us` (`184.8 GB/s`) | `75%` |
| **Llama-8B Down** | `487 us` (`241.4 GB/s`) | `644 us` (`182.4 GB/s`) | `76%` |

### 2-GPU Tensor-Parallel GEMM + AllReduce (`Y = A0@B0 + A1@B1`, FP32)

| Shape (Sync Bytes) | PyTorch CUDA + NCCL | `hc4x` Vulkan P2P/DMA | Notes |
| :--- | :---: | :---: | :--- |
| `512×4096×4096` (`8 MB`) | `5.38 ms` (`3.2 + 2.22`) | **`4.98 ms` (`2.3 + 2.70`)** | `hc4x` wins end-to-end (`max_abs_err = 3.43e-07`) |
| `1024×4096×4096` (`16 MB`) | `9.98 ms` (`6.1 + 3.89`) | **`8.37 ms` (`3.8 + 4.51`)** | **`hc4x` wins end-to-end (+19% faster)** |
| `2048×4096×4096` (`32 MB`) | `13.78 ms` (`5.7 + 7.95`) | `15.10 ms` (`7.1 + 7.91`) | Sync `1.00×` parity |
| `4096×4096×4096` (`64 MB`) | `27.64 ms` (`11.1 + 16.30`) | `29.07 ms` (`14.4 + 14.68`) | Sync `1.11×` faster than NCCL |

### End-to-End `Qwen2.5-1.5B-Instruct` FP16 Inference (`3,098 MiB` VRAM, Java 25)

| Prompt Length | `hc4x` Prefill | `hc4x` Decode | PyTorch CUDA FP16 | Decode Speedup |
| :--- | :---: | :---: | :---: | :---: |
| Short (`S=39`, `TILE_64`) | `236.55 tok/s` (`164.87 ms`) | **`39.15 tok/s`** (`25.54 ms/tok`) | Prefill `853.6`, Decode `26.10 tok/s` | **`+50.0%` faster** |
| Long (`S=126`, `TILE_128`) | `431.66 tok/s` (`291.90 ms`) | **`38.65 tok/s`** (`25.87 ms/tok`) | Prefill `2,881.7`, Decode `25.60 tok/s` | **`+51.0%` faster** |

---

## 2. Environment B: Intel UHD Graphics 620 (Windows `x86_64`, DX12, `subgroups=false`, `shader_f16=false`)

- **Standalone `hc4x` / `hc4x-llm`:**
  - `SmolLM2-135M-Instruct` (`F16`, `310 MiB` VRAM): Prefill **`29.38 tok/s`**, Decode **`15.07 tok/s`**.
  - `Qwen2.5-0.5B-Instruct` (`F16`, `1,027 MiB` VRAM): Prefill **`14.19 tok/s`**, Decode **`15.63 tok/s`** (`hc4x.exe` CLI: **`12.7 tok/s`**).
- **`hc4x bench --quick`:** FP32 GEMM (`512³`) `0.071 TF`, `F16` GEMV `3.85 GB/s`, `Q4_K` GEMV `0.92 GB/s`, `PEER_TO_PEER` loopback `2.60 GB/s` (`463 us`).
- **Heterogeneous Cross-Vendor (Intel UHD 620 + Mesa Lavapipe `llvmpipe`):** `HOST_SHARED_DMA` (`VK_EXT_external_memory_host`, zero CPU memcpy) measured **`1.7–2.1 GB/s`** (`loopback=false`) vs `0.3 GB/s` `HOST_STAGED` (`6×` faster); 4-rank mixed ring auto-clustered into 2 islands (`[0,3]@P2P`, `[1,2]@HOST_SHARED_DMA`).

---

## 3. Reproducing Benchmarks & JMH Suite

```bash
# Native quick / full hardware benchmark & Markdown row generator
./native/target/release/hc4x bench --quick
./native/target/release/hc4x bench --include-cpu --model ./model.gguf

# Java JMH microbenchmark suite (21 @Benchmark methods, 25 parameterized cases)
./gradlew :benchmarks:jmh
```
JMH outputs JSON results to `benchmarks/build/reports/jmh/results.json` (`2` warmup, `5` measurement iterations, `1` fork, calling `Engine.synchronize()` inside each timed op).
