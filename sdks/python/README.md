# `hc4py` — Zero-CUDA Heterogeneous GPU Compute & Collective SDK for Python

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://github.com/CH-Abhinav/HC4X/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://github.com/CH-Abhinav/HC4X)

**`hc4py`** is the thin, zero-required-dependency Python 3.10+ SDK for **[hc4x](https://github.com/CH-Abhinav/HC4X)** — powered by the safe Rust WebGPU + raw Vulkan (`ash`) core (`hc4x-ffi`) over Vulkan, Direct3D 12, and Metal without CUDA or cuBLAS.

---

## Install

```bash
pip install "hc4py[numpy]"
```

For source builds from the monorepo:

```bash
cargo build --manifest-path native/Cargo.toml --release -p hc4x-ffi
python3 scripts/build_hc4py_wheel.py --classifier linux-x86_64 --native-lib native/target/release/libhc4j.so --out-dir dist-wheels
```

---

## Quickstart

### 1. Zero-Copy NumPy GPU Compute & Kernel Fusion

```python
import numpy as np
import hc4py

with hc4py.Tensor.from_numpy(np.random.randn(512, 512).astype(np.float32)) as a, \
     hc4py.Tensor.from_numpy(np.random.randn(512, 512).astype(np.float32)) as b, \
     hc4py.linalg.matmul(a, b) as c, \
     c.lazy().sin().add(1.0).silu().eval() as act:
    result = act.numpy()
```

### 2. Quantized GPU Inference Primitives (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`)

```python
import numpy as np
import hc4py

with hc4py.QuantizedTensor.from_bytes(q4k_bytes, hc4py.QuantType.Q4_K, (out_dim, in_dim)) as qw, \
     hc4py.Tensor.from_numpy(np.ones((1, in_dim), dtype=np.float32)) as x, \
     hc4py.linalg.matmul_quantized(x, qw) as y:
    out = y.numpy()
```

### 3. Multi-GPU Vulkan P2P Collectives & Exact Convex Optimizer

```python
import hc4py

with hc4py.Collective(ranks=2) as col:
    plan = hc4py.optimizer.plan_work(
        col.device_profiles(),
        col.topology(),
        hc4py.optimizer.WorkloadSpec(total_units=4096, flops_per_unit=1e7, bytes_per_unit=8192),
    )
    print(col.backend_name(), col.islands(), plan.estimated_makespan_ms)
```

---

## Links

- **Repository & Issue Tracker:** <https://github.com/CH-Abhinav/HC4X>
- **Full Documentation Hub:** <https://github.com/CH-Abhinav/HC4X/blob/main/docs/README.md>
- **Python API Reference:** <https://github.com/CH-Abhinav/HC4X/blob/main/docs/reference/api-python.md>
- **Hardware Leaderboard:** <https://github.com/CH-Abhinav/HC4X/blob/main/HARDWARE.md>
