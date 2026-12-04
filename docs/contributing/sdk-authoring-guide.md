# `hc4x` SDK Authoring Guide

Welcome to the engineering guide for building thin, idiomatic language SDKs under the **`hc4x`** ([CH-Abhinav/HC4X](https://github.com/CH-Abhinav/HC4X)) umbrella (`hc4rs`, `hc4j`, `hc4py`, and community bindings).

All compute kernels, tiered memory management (`VRAM -> Host RAM -> Disk`), Vulkan P2P collectives, and the Exact Zero-Parameter Optimizer (Theorems 1–4 + Zero-Waste Split-KV Reclamation) live once in the native Rust engine (`hc4rs` / `hc4x-ffi`). New language SDKs are **thin, zero-business-logic wrappers** that expose idiomatic ergonomics while enforcing strict safety invariants.

---

## 1. Two-Path Architecture Overview

```
                    +---------------------------------------------------+
                    |              native/core/  (hc4rs)                |
                    |  Safe Rust Engine: wgpu 30, ash 0.38, naga 30,   |
                    |  3-tier memory, WGSL/SPIR-V kernels, collectives, |
                    |  Theorems 1-4 + Split-KV Exact Optimizer          |
                    +-------------------------+-------------------------+
                                              |
                    +-------------------------v-------------------------+
                    |    native/ffi/  (hc4x-ffi -> libhc4j / hc4j.dll)  |
                    |  native/include/hc4x.h (116 exports, 13 structs)  |
                    |  Every symbol wrapped in ffi_guard (zero panics)  |
                    +------------+------------------------+-------------+
                                 |                        |
         Path A: Native C-ABI    |                        |  Path B: JVM / JPMS
       (ctypes / bun:ffi / cgo)  |                        |  (Panama FFM via hc4j)
     +---------------------------v----+            +------v-----------------------+
     | Python:  hc4py (sdks/python/)  |            | Java 25: hc4j (core/ module) |
     | C / C++: direct hc4x.h include |            | Kotlin:  hc4kt (extension)   |
     | TS/Bun:  hc4ts (future)        |            | Scala:   hc4sc (future)      |
     | Go / C# / Swift (future)       |            | Clojure: hc4clj (future)     |
     +--------------------------------+            +------------------------------+
```

### Choosing Your Integration Path

| Target Language / Ecosystem | Recommended Path | Why |
| :--- | :--- | :--- |
| **Python, TypeScript/Bun, Go, C#, Swift, C/C++, Zig** | **Path A (Native C-ABI over `hc4x-ffi`)** | Consumes `hc4j.dll` / `libhc4j.so` / `libhc4j.dylib` via [`native/include/hc4x.h`](../../native/include/hc4x.h) using each runtime's native FFI (`ctypes`, `bun:ffi`, `cgo`, `.NET LibraryImport`, Swift C interop). |
| **Kotlin, Scala, Clojure, Groovy** | **Path B (JVM Bundle over `hc4j`)** | Depends on JPMS module `hc4j` directly (pure `java.base`, zero runtime dependencies). Inherits Panama FFM downcalls, `Cleaner` + ref-counted `VramHandle`, `GpuScope`, `DistributedExecutor`, and `.safetensors` loaders with zero C boilerplate. |
| **Rust** | **Direct Tier-1 (`hc4rs`)** | Add `hc4rs` dependency directly; use safe Rust `Tensor`, `Linalg`, `Nn`, `Collective`, and `Optimizer` APIs without crossing C-ABI. |

---

## 2. Canonical Domain Organization

| Module / Package | Responsibilities |
| :--- | :--- |
| `_ffi` / `internal.ffi` | Shared-library resolution, C struct layouts, status-code -> exception mapping, `hc4j_last_error` query |
| `dtype` | `i32` (`0`), `f32` (`1`), `f16` (`2`), item byte sizes, IEEE-754 half-precision host conversion helpers |
| `engine` | Lazy GPU initialization, synchronous barrier, command batching (`batch`), adapter & memory telemetry |
| `tensor` / `quant` | Ref-counted VRAM handles (`Tensor`, `QuantizedTensor`), strided view metadata, NumPy / `MemorySegment` zero-copy bridges |
| `math` | Elementwise binary arithmetic, 12 trig ops, 5 exp/log/sqrt ops, unary math, `clamp`, comparisons (`eq..le`), `where`, `cast` |
| `linalg` | `matmul`, `batched_matmul`, `matmul_transposed_b` (`f32×f32` & `f32×f16`), `matmul_quantized`, 2-D `transpose`, `matmul_plan` |
| `nn` | 7 activations, `softmax`, `log_softmax`, `layer_norm`, `rms_norm`, `cross_entropy`, `add_row_bias`, reductions, `embedding`, `embedding_quantized`, `rope`, `kv_cache_append`, `gqa_decode_attention` |
| `fusion` | Lazy expression AST/DAG compiler producing `hc4j_fused_dispatch` postfix bytecode |
| `collective` | Multi-GPU `Collective` runtime, topology discovery, `allreduce_sum`, `gemm_bias_act`, `split_kv_attn`, `elem_mul`, `merge_split_kv` |
| `optimizer` | Direct binding to `hc4j_optimizer_plan_work` and `hc4j_optimizer_plan_roles` (no local math reimplementation) |

---

## 3. Complete C-ABI Reference (`native/include/hc4x.h`)

Every exported symbol resides in `native/ffi/` (`#[unsafe(no_mangle)] pub extern "C"`), is panic-guarded via `hc4rs::engine::error::ffi_guard`, and returns `int32_t` (`>= 0` on success, `< 0` on error) or `uint64_t` handle (`0` on allocation failure).

### 3.1 Status Codes & Diagnostics (`hc4j_last_error`)

| Constant | Value | Meaning | Recommended Exception / Error |
| :--- | :---: | :--- | :--- |
| `HC4J_SUCCESS` | `0` | Success (non-negative counts may also return `> 0`) | — |
| `HC4J_ERR_NOT_FOUND` | `-1` | Invalid or freed VRAM buffer / collective handle ID | `NotFoundError` / `IllegalStateException` |
| `HC4J_ERR_INVALID_PARAM` | `-2` | Null pointer, zero length, dtype/shape mismatch | `InvalidParamError` / `IllegalArgumentException` |
| `HC4J_ERR_GPU_READBACK` | `-3` | Staging map/readback failure | `ReadbackError` / `RuntimeException` |
| `HC4J_ERR_OUT_OF_MEMORY` | `-4` | VRAM, host RAM, and Tier-2 disk spill exhausted | `OutOfMemoryError` / `GpuOutOfMemoryException` |
| `HC4J_ERR_DEVICE` | `-5` | GPU unavailable, device lost, or submission panic guard | `DeviceError` / `IllegalStateException` |
| `HC4J_ERR_GPU_VALIDATION` | `-6` | wgpu/Vulkan shader or pipeline validation error | `GpuValidationError` / `IllegalStateException` |
| `HC4J_ERR_HOST_IO` | `-7` | Tier-2 disk spill read/write failure | `HostIoError` / `RuntimeException` |
| `HC4J_ERR_UNSUPPORTED` | `-8` | Valid request unsupported by active layout/kernel | `UnsupportedError` / `UnsupportedOperationException` |

**Diagnostics Pattern (`hc4j_last_error`):**
Whenever any C-ABI call returns `< 0` (or allocation returns `0`), immediately invoke:
```c
uint8_t diag[512];
int32_t len = hc4j_last_error(diag, sizeof(diag)); // thread-local UTF-8, NUL-terminated
```
Passing `(NULL, 0)` queries the full UTF-8 byte length without copying. `hc4j_last_error` uses `ffi_guard_preserve_error`, so querying it never overwrites the stored diagnostic.

### 3.2 Symbol Groups (116 Total Exports)

1. **Engine & Error Diagnostics (`engine_abi.rs` — 7):**
   `hc4j_init_gpu`, `hc4j_batch_begin`, `hc4j_batch_end`, `hc4j_synchronize`, `hc4j_engine_stats`, `hc4j_adapter_info`, `hc4j_last_error`
2. **Tiered Tensor Memory Management (`memory_abi.rs` — 12):**
   `hc4j_gpu_alloc`, `hc4j_gpu_alloc_uninit`, `hc4j_gpu_alloc_bytes`, `hc4j_gpu_write_bytes`, `hc4j_gpu_download_bytes`, `hc4j_gpu_write`, `hc4j_gpu_free`, `hc4j_gpu_download`, `hc4j_mem_configure`, `hc4j_mem_stats`, `hc4j_mem_residency`, `hc4j_mem_evict`
3. **Math, Elementwise, Compare, Selection & Casts (`math_abi.rs` — 43):**
   - Binary (`add`, `sub`, `mul`, `div`) × 2 (`dispatch_<op>` typed + `dispatch_<op>_f32` aliases) = 8
   - Trig (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`) = 12
   - Exp/Log (`exp`, `ln`, `log2`, `log10`, `sqrt`) = 5
   - Unary math & clamp (`abs`, `neg`, `rsqrt`, `floor`, `ceil`, `round`, `sign`, `clamp_f32`, `unary_i32`) = 9
   - Multi-operand & selection (`pow_f32`, `maximum`, `minimum`, `compare`, `where`) = 5
   - Casts & strided copy (`cast`, `cast_f32_to_f16`, `cast_f16_to_f32`, `copy_strided`) = 4
4. **Linear Algebra (`linalg_abi.rs` — 6):**
   `dispatch_matmul_f32`, `dispatch_matmul_f32_ex`, `dispatch_batched_matmul_f32`, `dispatch_matmul_f32_f16`, `dispatch_transpose_f32`, `hc4j_matmul_plan`
5. **Neural Networks, Reductions & Fusion (`nn_abi.rs` — 18):**
   - NN & Transformer (10): `dispatch_activation_f32`, `dispatch_softmax_rows_f32`, `dispatch_layernorm_rows_f32`, `dispatch_rmsnorm_rows_f32`, `dispatch_cross_entropy_rows`, `dispatch_add_row_bias_f32`, `dispatch_kv_cache_append_f32`, `dispatch_gqa_decode_attn_f32`, `dispatch_embedding`, `dispatch_rope_f32`
   - Reductions (7): `dispatch_reduce_f32`, `dispatch_reduce_square_f32`, `dispatch_reduce_diff2_f32`, `dispatch_reduce_rows_f32`, `dispatch_argmax_rows`, `dispatch_reduce_axis_f32`, `dispatch_argmax_axis`
   - Fusion DAG Compiler (1): `hc4j_fused_dispatch`
6. **Collective Runtime, Split-KV Merge & Host CPU Kernels (`collective_abi.rs` — 25):**
   - Collectives (21): `hc4j_collective_create`, `hc4j_collective_destroy`, `hc4j_collective_ranks`, `hc4j_collective_link_count`, `hc4j_collective_link`, `hc4j_collective_device_name`, `hc4j_collective_backend_name`, `hc4j_collective_alloc`, `hc4j_collective_free`, `hc4j_collective_write`, `hc4j_collective_read`, `hc4j_collective_allreduce_sum`, `hc4j_collective_allreduce_sum_subset`, `hc4j_collective_gemm_bias_act`, `hc4j_collective_split_kv_attn`, `hc4j_collective_device_profile`, `hc4j_collective_ring_order`, `hc4j_collective_island_count`, `hc4j_collective_island`, `hc4j_collective_merge_split_kv_f32`, `hc4j_collective_elem_mul`
   - Host CPU AVX2 Kernels (4): `hc4j_cpu_gemm_f32`, `hc4j_cpu_gemm_f32_f16`, `hc4j_cpu_mlp_slice_f32`, `hc4j_cpu_split_kv_attn_f32`
7. **Exact Theorems 1–4 Optimizer (`optimizer_abi.rs` — 2):**
   `hc4j_optimizer_plan_work`, `hc4j_optimizer_plan_roles`
8. **Quantization (`quant_abi.rs` — 3):**
   `dispatch_dequantize_f32`, `dispatch_matmul_f32_quant`, `dispatch_embedding_quant`

### 3.3 Exact `#[repr(C)]` Struct Layouts (13 Structs)

Every struct uses natural C alignment (`8`-byte aligned due to `u64`/`f64` fields, zero internal padding holes):

| C Struct (`hc4x.h`) | Byte Size | Field Layout Summary |
| :--- | :---: | :--- |
| `MemStats` | `168` | `21 × uint64_t` counters (`vram_budget..quarantined`) |
| `EngineStats` | `104` | `13 × uint64_t` (`submissions..subgroup_max_size`) |
| `AdapterInfoC` | `668` | `7 × uint32_t`, `uint8_t name[256]`, `driver[128]`, `driver_info[256]` |
| `LinkInfo` | `32` | `u32 src(0), u32 dst(4), f64 bw(8), u32 transport(16), u32 loopback(20), f64 lat_us(24)` |
| `DeviceProfileC` | `40` | `u32 rank(0), u32 vendor(4), u32 dev(8), u32 dev_type(12), u64 vram(16), f64 gflops(24), f64 vram_bw(32)` |
| `IslandHeaderC` | `16` | `u32 id(0), u32 leader(4), u32 transport(8), u32 member_count(12)` |
| `HostCpuProfileC` | `32` | `u64 ram_bytes(0), f64 gflops(8), f64 ram_bw(16), f64 agg_pcie(24)` |
| `WorkloadSpecC` | `120` | `u64 units(0)..u64 disk_cap(72), u32 micro_batches(80), u32 allow_spilling(84), HostCpuProfileC(88)` |
| `ShardAllocationC` | `72` | `i32 rank(0), u32 excluded(4), u64 units(8)..u64 cpu_in_place_units(64)` |
| `WorkloadPlanHeaderC` | `40` | `u64 units(0), f64 makespan(8), f64 compute(16), f64 sync(24), u32 allocs(32), u32 active(36)` |
| `SplitKvSpecC` | `48` | `u64 tokens(0), u64 bytes_per_tok(8), f64 flops(16), u64 rpc_bytes(24), u64 reserved(32), f64 vram_util(40)` |
| `SplitKvAssignmentC` | `48` | `i32 rank(0), u32 role(4), u64 tokens(8), f64 attn_ms(16), f64 comm_ms(24), f64 total_ms(32), u64 mem(40)` |
| `RolePlanHeaderC` | `80` | `WorkloadPlanHeaderC tp_header(0..40), f64 tp_ms(40), f64 attn_ms(48), u64 tokens(56), u32 split_cnt(64), u32 reclaimed(68), u32 cpu_rec(72), u32 regime(76)` |

Always allocate output arrays sized `device_count + 1` to accommodate the optional `HOST_CPU_RANK = -1` entry.

---

## 4. `FusedExpr` Stack-Machine Bytecode Specification

`hc4j_fused_dispatch(program, program_len, inputs, n_inputs, id_out)` lowers and compiles a single dynamic `vec4<f32>` SSA WGSL kernel for arbitrary elementwise expressions over same-shape contiguous `f32` tensors.

### Word Encoding
Every instruction is a 32-bit unsigned integer (`MAX_PROGRAM_WORDS = 1024`, `MAX_STACK = 64`):
```
word = ((opcode & 0xFF) << 24) | (operand & 0x00FFFFFF)
```

| Category | Opcode Hex | Meaning | Stack Effect / Trailing Words |
| :--- | :---: | :--- | :--- |
| Memory / Const | `0x01` (`LOAD`) | Push `inputs[operand][idx]` | `() -> (x)` |
| Memory / Const | `0x02` (`CONST`) | Push inline IEEE-754 `f32` constant | **Next word** holds raw `uint32_t` float32 bits; `() -> (c)` |
| Unary Math | `0x10` `NEG`, `0x11` `ABS` | `-x`, `|x|` | `(x) -> (r)` |
| Unary Trig | `0x12..0x1D` | `SIN(12), COS(13), TAN(14), ASIN(15), ACOS(16), ATAN(17), SINH(18), COSH(19), TANH(1A), ASINH(1B), ACOSH(1C), ATANH(1D)` | `(x) -> (r)` |
| Unary Exp/Log | `0x1E..0x20` | `EXP(1E), LOG(1F), SQRT(20)` | `(x) -> (r)` |
| Activations | `0x21..0x25` | `RELU(21), SIGMOID(22), GELU(23), SILU(24), SOFTPLUS(25)` | `(x) -> (r)` |
| Binary Ops | `0x40..0x46` | `ADD(40), SUB(41), MUL(42), DIV(43), MAX(44), MIN(45), POW(46)` | Pops `right`, pops `left`, pushes `op(left, right)` |

Emit instructions in strict post-order, deduplicating identical input handles into unique `0 .. n_inputs - 1` slots.

---

## 5. Seven Mandatory Correctness & Safety Invariants

1. **Ref-Counted Handle Ownership Across Views:** Share `vram_id` in a thread-safe reference-counted handle (`retain()` on view creation, `release()` on `close()` / finalizer); invoke `hc4j_gpu_free` only at refcount `0`.
2. **`contiguous()` Short-Circuit View Invariant:** Return a newly retained zero-copy view when `is_contiguous == true && offset == 0`; otherwise materialize via `dispatch_copy_strided` (`f32`/`i32`).
3. **Deterministic Close + Idempotency + Open Guard:** Support deterministic scoped cleanup + atomic idempotent `close()` and fast-fail `ensure_open()` on closed handles.
4. **Layout-Mismatched In-Place Aliasing Guard:** Detect `src.vram_id == out.vram_id && !has_identical_layout(src, out)` (e.g., `a.add_(a.T)`) and copy `src` into a temporary buffer before dispatching.
5. **Contiguous Zero-Offset Destination Guarantee:** Validate `out.is_contiguous && out.offset == 0` before dispatching any kernel write, and forbid destination aliasing in `matmul`, `matmul_transposed_b`, `matmul_quantized`, `transpose`, `embedding`, and `kv_cache_append`.
6. **Zero Optimizer / Merge Re-Implementation:** Call `hc4j_optimizer_plan_work`, `hc4j_optimizer_plan_roles`, and `hc4j_collective_merge_split_kv_f32` natively via FFI.
7. **Rich Error Propagation:** On any `< 0` status or `0` handle return, query `hc4j_last_error` and raise the SDK's typed error class.

---

## 6. Ten-Point SDK Conformance Checklist

- [ ] **1. Zero Third-Party Runtime Requirements:** Standard-library FFI only (`numpy` etc. optional).
- [ ] **2. Full Struct & Constant Parity:** Exact `sizeof` & field-offset tests against `native/include/hc4x.h` (all 13 structs).
- [ ] **3. Panic-Safe Error Mapping:** All 9 status codes (`0 .. -8`) map to typed errors with `hc4j_last_error` text.
- [ ] **4. Handle Lifecycle & Leak Guard:** Ref-counted handles + deterministic `close()` + GC fallback tested across views & exceptions.
- [ ] **5. Aliasing & Stride Safety:** `a.add_(a.T)`, sliced offsets (`offset > 0`), and broadcasting tested end-to-end.
- [ ] **6. Zero-Copy Array Interop + Stdlib Fallback:** Native pointer upload/download alongside pure stdlib fallback.
- [ ] **7. Complete Domain Coverage:** Covers `engine`, `math`, `linalg`, `quant`, `nn`, and `fusion` (`FusedExpr`).
- [ ] **8. Collective & Optimizer Integration:** Calls `hc4j_collective_*`, `hc4j_collective_merge_split_kv_f32`, and `hc4j_optimizer_*`.
- [ ] **9. Live GPU + Offline/Optimizer Test Suite:** Runs cleanly on GPU/Lavapipe and skips GPU-only suites gracefully headless.
- [ ] **10. Documentation & Licensing:** Apache-2.0 header/license metadata + quickstart docs.

---

## 7. Path A Starter Blueprints (Native C-ABI)

### 7.1 TypeScript / Bun (`bun:ffi`)

```ts
import { dlopen, FFIType, ptr } from "bun:ffi";

const lib = dlopen("libhc4j.so", {
  hc4j_init_gpu: { args: [], returns: FFIType.i32 },
  hc4j_last_error: { args: [FFIType.ptr, FFIType.u32], returns: FFIType.i32 },
  hc4j_gpu_alloc_bytes: { args: [FFIType.u64, FFIType.u32], returns: FFIType.u64 },
  hc4j_gpu_write_bytes: { args: [FFIType.u64, FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  hc4j_gpu_download_bytes: { args: [FFIType.u64, FFIType.ptr, FFIType.u64], returns: FFIType.i32 },
  hc4j_gpu_free: { args: [FFIType.u64], returns: FFIType.i32 },
}).symbols;

const host = new Float32Array([1, 2, 3, 4]);
const vramId = lib.hc4j_gpu_alloc_bytes(BigInt(host.byteLength), 0);
lib.hc4j_gpu_write_bytes(vramId, ptr(host), BigInt(host.byteLength));
```

### 7.2 Go (`cgo` over `native/include/hc4x.h`)

```go
/*
#cgo CFLAGS: -I${SRCDIR}/../../native/include
#cgo LDFLAGS: -L${SRCDIR}/../../native/target/release -lhc4j
#include "hc4x.h"
*/
import "C"
import (
    "fmt"
    "unsafe"
)

func CheckStatus(code C.int32_t, ctx string) error {
    if code >= 0 {
        return nil
    }
    var buf [512]C.uint8_t
    n := C.hc4j_last_error(&buf[0], 512)
    detail := ""
    if n > 0 {
        detail = C.GoStringN((*C.char)(unsafe.Pointer(&buf[0])), C.int(n))
    }
    return fmt.Errorf("%s failed (%d): %s", ctx, int(code), detail)
}
```

### 7.3 C# / .NET 8 (`LibraryImport` + Explicit 40-Byte `DeviceProfileC`)

```csharp
using System.Runtime.InteropServices;

[StructLayout(LayoutKind.Sequential)]
public struct DeviceProfileC
{
    public uint Rank, VendorId, DeviceId, DeviceType;
    public ulong VramBytes;
    public double ComputeGflops;
    public double VramBandwidthGbps;
}

internal static partial class NativeMethods
{
    [LibraryImport("hc4j")]
    internal static partial int hc4j_init_gpu();

    [LibraryImport("hc4j")]
    internal static partial int hc4j_last_error(Span<byte> buf, uint cap);

    [LibraryImport("hc4j")]
    internal static partial ulong hc4j_gpu_alloc_bytes(ulong bytes, uint zeroed);
}
```

---

## 8. Path B Starter Blueprints (JVM Ecosystem over `hc4j`)

JVM languages (`Kotlin`, `Scala`, `Clojure`, `Groovy`) depend directly on Maven/Gradle artifact `io.github.ch-abhinav:hc4j:0.1.0` (`requires hc4j;` in JPMS or standard classpath + `--enable-native-access=ALL-UNNAMED`).

```kotlin
package hc4kt

import hc4j.GpuScope
import hc4j.Tensor

inline fun <T> gpuScope(block: GpuScope.() -> T): T =
    GpuScope.open().use { scope -> scope.block() }

operator fun Tensor.plus(other: Tensor): Tensor = this.add(other)
operator fun Tensor.times(other: Tensor): Tensor = this.mul(other)
infix fun Tensor.matmul(other: Tensor): Tensor = this.matmul(other)
```
