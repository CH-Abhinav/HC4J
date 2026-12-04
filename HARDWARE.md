# Hardware Leaderboard (`HARDWARE.md`)

Verified real-hardware measurements collected with `hc4x bench` and the `hc4x` LLM suite. Every figure below was observed directly on physical hardware (zero extrapolated or synthetic claims).

## Submit Your Hardware in 3 Steps

1. **Install `hc4x`** (prebuilt binary from [Releases](https://github.com/CH-Abhinav/HC4X/releases) or `cargo build --manifest-path native/Cargo.toml --release -p hc4x-cli`).
2. **Run the built-in benchmark:**
   ```bash
   hc4x bench
   # Optionally include end-to-end 16-token greedy generation on a GGUF checkpoint:
   hc4x bench --model ./path/to/model.gguf
   # Optionally enable the host CPU worker in the convex role planner:
   hc4x bench --include-cpu
   ```
3. **Submit your row:** Copy the emitted Markdown table row + `hc4x info` output and either open a PR updating this file or use the [Hardware Benchmark Issue template](.github/ISSUE_TEMPLATE/hardware_benchmark.md).

---

## 1. Single-GPU & Multi-GPU Compute / Quantization

| Device & OS | Backend & Capabilities | FP32 GEMM (`1024³` / `2048³` / `4096³`) | F16 GEMV (`M=1`) | Q4_K GEMV (`M=1`) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **NVIDIA Tesla T4 (`15.2 GiB`)** · Kaggle Linux | Vulkan (`580.178.04`) · `subgroups=true`, `shader_f16=true` | `1.07 ms` (`2.01 TF`) / `6.73 ms` (`2.55 TF`) / `41.31 ms` (`3.33 TF`) | `236.9 GB/s` (Qwen1.5B Head) / `184.8 GB/s` (Llama-8B Up) | — | `80.3%` of cuBLAS at `4096³` (`max_err=0.00e+00`); warm FMA probe `2.65–3.98 TF`, VRAM BW `227–238 GB/s` |
| **Intel UHD Graphics 620** · Windows `x86_64` | DX12 · `subgroups=false`, `shader_f16=false` | `512³`: `0.071 TF` (`hc4x bench --quick`) | `3.85 GB/s` | `0.92 GB/s` | Portable WGSL 1.0 (`unpack2x16float`, zero `enable f16;`) |

---

## 2. Heterogeneous Multi-Device & Collective Interconnect

| Hardware Topology & OS | Probed Tier Selection | Peak AllReduce / Hop BW | Topology & Integrity Notes |
| :--- | :--- | :---: | :--- |
| **2× NVIDIA Tesla T4** · Kaggle Linux (`device_groups: 2`, `sizes=[1, 1]`) | **Tier 1.5 `HOST_SHARED_DMA`** (live verifier rejected silent-corrupt Tier 1 `OPAQUE_FD`) | **`4.56 GB/s` BusBW at `64 MiB` (`14.71 ms`, `+13.3%` vs CUDA NCCL)**; `16 MiB` `3.18 GB/s`; `4 MiB` `2.77 GB/s`; `1 MiB` `2.14 GB/s` (`direct`) | Tier 1 probe caught silent cross-GPU read corruption (`idx=0, got=-1, expected=7.5`); `HOST_SHARED_DMA` probed `4.9–5.0 GB/s` (`~700–875 us`); Tier 2 staged `2.09 GB/s` at `64 MiB` |
| **2× NVIDIA Tesla T4 — TP GEMM + AllReduce (`Y = A0@B0 + A1@B1`, FP32)** | Tier 1.5 `HOST_SHARED_DMA` | `512×4096×4096`: **`4.98 ms`** (vs PT+NCCL `5.38 ms`); `1024×4096×4096`: **`8.37 ms`** (+19% vs `9.98 ms`) | `2048`: `15.10 ms` (`1.00×` sync parity); `4096`: `29.07 ms` (`1.11×` faster sync than NCCL); `max_abs_err=3.43e-07` |
| **Intel UHD 620 + Mesa Lavapipe (`llvmpipe`)** · Windows `x86_64` | Cross-vendor `HOST_SHARED_DMA` (`VK_EXT_external_memory_host`, `loopback=false`) | **`1.7–2.1 GB/s`** vs `0.3 GB/s` staged (`6×` faster) | 4-rank mixed ring auto-clustered into 2 fast islands: `[0, 3]@P2P` + `[1, 2]@HOST_SHARED_DMA` |
| **Intel UHD 620 (2-rank loopback)** · Windows `x86_64` | `PEER_TO_PEER` loopback (`hc4x bench --quick`) | `2.60 GB/s` (`463 us`) | Validated via `VK_KHR_external_memory_win32` |

---

## 3. End-to-End LLM Inference

| Hardware & Backend | Runtime & Model | Prompt / Context | Prefill Speed | Decode Speed | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1× NVIDIA Tesla T4** · Kaggle Linux Vulkan | `hc4j` (Java 25) · `Qwen2.5-1.5B-Instruct` FP16 (`3,098 MiB` VRAM) | Short (`S=39`, `TILE_64`) | `236.55 tok/s` (`164.87 ms`) | **`39.15 tok/s`** (`25.54 ms/tok`) | **+50.0% faster Decode** vs PyTorch CUDA FP16 (`26.10 tok/s`) |
| **1× NVIDIA Tesla T4** · Kaggle Linux Vulkan | `hc4j` (Java 25) · `Qwen2.5-1.5B-Instruct` FP16 (`3,098 MiB` VRAM) | Long (`S=126`, `TILE_128`) | `431.66 tok/s` (`291.90 ms`) | **`38.65 tok/s`** (`25.87 ms/tok`) | **+51.0% faster Decode** vs PyTorch CUDA FP16 (`25.60 tok/s`) |
| **Intel UHD Graphics 620** · Windows DX12 | Rust `hc4x-llm` · `SmolLM2-135M-Instruct` FP16 (`310 MiB` VRAM) | Interactive / Warm | `29.38 tok/s` | `15.07 tok/s` | Zero `shader_f16` / zero subgroups |
| **Intel UHD Graphics 620** · Windows DX12 | Rust `hc4x-llm` / `hc4x.exe` · `Qwen2.5-0.5B-Instruct` FP16 (`1,027 MiB` VRAM) | Interactive / Warm | `14.19 tok/s` | `15.63 tok/s` (`12.7 tok/s` CLI) | Zero `shader_f16` / zero subgroups |

---

## Most Wanted Community Submissions

We actively welcome PRs adding verified rows from:
- **Discrete NVIDIA GPUs:** RTX 3090 / 4090 / 5090 (single-GPU & dual-GPU NVLink / PCIe Vulkan P2P).
- **AMD RDNA3 / RDNA4 GPUs:** RX 7900 XTX / RX 9070 XT (Linux RADV `dma_buf` & Windows Vulkan).
- **Intel Arc Discrete GPUs:** Arc B580 / A770 (`subgroups=true`, `shader_f16=true`).
- **Apple Silicon:** M1 / M2 / M3 / M4 unified-memory Metal measurements (`hc4x bench`).
- **Heterogeneous Hybrid Laptops / Workstations:** Mixed dGPU + iGPU + CPU configs reporting `reclaimedGpus=1` from `hc4x bench --include-cpu`.
