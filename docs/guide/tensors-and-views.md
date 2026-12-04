# Tensors, DTypes & Views

`hc4x` tensors represent GPU-managed buffers identified across FFI by opaque `uint64_t` handles (`TensorId`). The Rust memory manager (`native/core/src/memory/`) owns the underlying `wgpu::Buffer`, host spillover buffer, and disk spill file.

---

## 1. Data Types (`DType`)

| DType | Code | Bytes | Kernel & Compute Support |
| :--- | :---: | :---: | :--- |
| **`i32`** | `0` | `4` | Elementwise arithmetic (`add`/`sub`/`mul`/`div`), `maximum`/`minimum`, compares, `where`, embedding indices, argmax/argmin outputs, `f32 <-> i32` cast. |
| **`f32`** | `1` | `4` | Full elementwise, trig, exp/log, `FusedExpr`, GEMM/GEMV/batched GEMM, NN ops (`norm`, `softmax`, `rope`, `kv_cache`, `gqa_decode_attn`), reductions. |
| **`f16`** | `2` | `2` | Packed IEEE-754 half storage (`pack2x16float` / `unpack2x16float` in WGSL 1.0); mixed `f32 @ f16 -> f32` GEMM/GEMV (`dispatch_matmul_f32_f16`), F16 embedding lookup (`dispatch_embedding`), `f32 <-> f16` casts. Works even when `shader_f16=false`. |

`DType::F16` tensors do **not** run general strided `contiguous()` copies (`Tensor::contiguous()` rejects `F16`).

---

## 2. Ref-Counted Views, Slicing & Strides

Zero-copy views share one underlying allocation handle (`VramHandle` in Java, `_VramHandle` in Python, `Arc<TensorInner>` in Rust) up to **rank 8**:
- **Java `Tensor`:** `reshape`, `flatten`, `T()`, `transposeView`, `permute`, `squeeze`, `expandDims` / `unsqueeze`, `broadcastTo`, `slice(Slice...)`, `contiguous()`, `copy()`.
- **Python `Tensor`:** `view(shape)`, `transpose(dim0, dim1)` / `.T`, `slice(...)` / `tensor[...]`, `contiguous()`, `copy()`.
- **Rust `Tensor`:** `reshape`, `permute`, `unsqueeze`, `broadcast_to`, `slice_ranges`, `contiguous`.

`contiguous()` short-circuits cleanly (`0` GPU copy, increments handle refcount) whenever `is_contiguous() == true && offset == 0`. Otherwise it allocates a packed output and runs `dispatch_copy_strided` (`f32`/`i32` only).

---

## 3. Aliasing Rules & Caller-Allocated Outputs

Every op in Java (`a.sin(out)`), Python (`hc4py.math.sin(a, out=out)`), and C ABI supports writing into a pre-allocated contiguous zero-offset output tensor:
- **Legal in-place aliasing:** Elementwise unary/binary ops when layouts match (`a.sin(a)`, `a.add(b, a)`).
- **Layout-mismatched self-aliasing guard:** SDKs automatically materialize `a.add_(a.T)` or `t.sin(out=t.T)` through a temporary buffer when `src` and `out` share a `vram_id` with differing strides or offsets.
- **Forbidden aliasing:** `matmul`, `matmul_transposed_b`, `transpose`, `embedding`, and `kv_cache_append` reject destination aliasing with any input operand.

---

## 4. Deterministic Lifetimes (`GpuScope`) & Zero-Copy Host Transfers

- **Java 25:** Wrap intermediate allocations in `try (GpuScope scope = GpuScope.open()) { Tensor t = scope.track(...); }` for LIFO cleanup before falling back to `NativeCleaner`.
  - Off-heap zero-copy FFI pointer bridge: `Tensor.fromSegment(MemorySegment, DType, shape...)`, `tensor.copyFrom(MemorySegment)`, `tensor.copyTo(MemorySegment)`.
- **Python:** Use `with` context managers on `Tensor` / `QuantizedTensor` / `Collective`.
  - Zero-copy pointer bridge for contiguous C-order NumPy arrays: `Tensor.from_numpy(arr)` and `t.numpy()`.
- **Rust:** Ownership + `Drop` immediately releases the buffer to the slab quarantine queue.
