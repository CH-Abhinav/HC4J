# Python API Reference (`hc4py`)

Zero-required-dependency Python `3.10+` SDK wrapping all 116 C-ABI exports of `native/include/hc4x.h` via `ctypes.CDLL`, with optional `numpy>=1.24` zero-copy pointer integration (`sdks/python/hc4py/`).

---

## 1. Engine & Telemetry (`hc4py.engine`, `hc4py.dtype`)

- **`DType`:** `DType.i32` (`0`), `DType.f32` (`1`), `DType.f16` (`2`), `itemsize`, `struct_code`, `numpy_dtype`, `from_code`, `from_numpy`; plus `has_numpy()`, `pack_f16()`, `unpack_f16()`.
- **Engine functions:** `init()`, `ensure_initialized()`, `is_gpu_available()`, `synchronize()`, `last_error()`, `configure_memory(vram_budget_bytes, host_budget_bytes)`, `adapter_info() -> AdapterInfo`, `engine_stats() -> EngineTelemetry`, `mem_stats() -> MemoryTelemetry`, `batch()` context manager.
- **Typed Exceptions (`hc4py._ffi`):** `Hc4xError` base class with `NotFoundError` (`-1`), `InvalidParamError` (`-2`), `ReadbackError` (`-3`), `OutOfMemoryError` (`-4`), `DeviceError` (`-5`), `GpuValidationError` (`-6`), `HostIoError` (`-7`), `UnsupportedError` (`-8`), `EngineError`.

---

## 2. Tensors, Quantization & Fusion (`hc4py.tensor`, `hc4py.quant`, `hc4py.fusion`)

- **`Tensor`:**
  - Constructors: `empty`, `zeros`, `ones`, `full`, `arange`, `from_numpy`, `from_list`.
  - Transfers: `numpy()`, `to_flat_list()`, `to_list()`, `item()`, `close()`.
  - Views & layout: `shape`, `strides`, `offset`, `dtype`, `ndim`, `size`, `nbytes`, `is_contiguous`, `is_closed`, `vram_id`, `T`, `view`, `transpose`, `slice`, `contiguous`, `copy`, `cast`, `has_identical_layout`.
  - Operators & in-place: `+`/`-`/`*`/`/` (and `add_`, `sub_`, `mul_`, `div_`), `eq`/`ne`/`gt`/`ge`/`lt`/`le`, `lazy() -> FusedExpr`.
- **`QuantizedTensor` & `QuantType`:** `QuantType` (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`), `QuantizedTensor.from_bytes(data, quant_type, shape)`, `dequantize()`, `residency`, `close()`.
- **`FusedExpr`:** `FusedExpr.of(tensor)`, fluent unary/activation (`neg`, `abs`, `sin`..`atanh`, `exp`, `log`, `sqrt`, `relu`, `sigmoid`, `gelu`, `silu`, `softplus`), binary (`add`, `sub`, `mul`, `div`, `max`, `min`, `pow`), and `eval(out=None)`.

---

## 3. Math, Linalg, NN, Collectives & Optimizer

- **`hc4py.math`:** `add`, `sub`, `mul`, `div`, `maximum`, `minimum`, `pow`, 12 trig (`sin`..`atanh`), 5 exp (`exp`, `log`, `log2`, `log10`, `sqrt`), unary (`abs`, `neg`, `sign`, `rsqrt`, `floor`, `ceil`, `round`, `clamp`), compares (`eq`, `ne`, `gt`, `ge`, `lt`, `le`), `where(cond, x, y, out=None)`.
- **`hc4py.linalg`:** `matmul`, `matmul_transposed_b`, `matmul_quantized`, `transpose`, `matmul_plan(m, n, k, transpose_a=False, transpose_b=False) -> MatmulPlan` (`Kernel`).
- **`hc4py.nn`:** `activation`, `relu`, `gelu`, `silu`, `sigmoid`, `softplus`, `leaky_relu`, `elu`, `softmax`, `log_softmax`, `layer_norm`, `rms_norm`, `cross_entropy`, `add_row_bias`, `linear`, `linear_transposed`, `reduce`, `sum`, `mean`, `max_value`, `min_value`, `prod`, `reduce_rows`, `argmax_rows`, `reduce_axis`, `argmax_axis`, `embedding`, `embedding_quantized`, `rope`, `kv_cache_append`, `gqa_decode_attention`.
- **`hc4py.collective` & `hc4py.optimizer`:** `Collective`, `CollectiveBuffer`, `Link`, `DeviceProfile`, `IslandInfo`, `Transport`, `merge_split_kv`, `HostCpuProfile`, `WorkloadSpec`, `WorkloadPlan`, `SplitKvSpec`, `RolePlan`, `ShardAllocation`, `SplitKvAssignment`, `DeviceRole`, `HOST_CPU_RANK`, `plan_work`, `plan_roles`.

*Known `v0.1.0` Python gaps:* `hc4j_cpu_*`, `hc4j_gpu_alloc_uninit`, `hc4j_mem_evict`, and `reduce_{square,diff2}` are bound in `_ffi/bindings.py` without high-level wrappers yet; no PyTorch/DLPack bridge or Python LLM wrapper exists.
