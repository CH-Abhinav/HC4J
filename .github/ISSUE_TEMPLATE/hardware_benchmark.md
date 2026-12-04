---
name: Hardware Benchmark Submission
about: Submit verified `hc4x bench` and `hc4x info` measurements for HARDWARE.md
title: "[Benchmark]: <GPU / Machine Summary>"
labels: benchmark
---

Thanks for helping expand [HARDWARE.md](../../HARDWARE.md)!

### 1. System & Adapter Info (`hc4x info`)
```text
<paste full `hc4x info` output>
```

### 2. Benchmark Output (`hc4x bench`)
Paste the Markdown row(s) / summary emitted by `hc4x bench` (optionally add `--include-cpu` and/or `--model <path.gguf>`):

```text
<paste `hc4x bench` output here>
```

### 3. Additional Context (Optional)
- **Driver Version & Power Mode:** (e.g. plugged-in vs battery, NVIDIA driver version, Mesa RADV version)
- **Multi-GPU / Interconnect Notes:** (e.g. PCIe topology, Tier 1 `OPAQUE_FD`/`dma_buf` vs Tier 1.5 `HOST_SHARED_DMA` selected)
- **Comparison Notes:** (optional side-by-side `llama.cpp` / PyTorch CUDA / NCCL command & timing)
