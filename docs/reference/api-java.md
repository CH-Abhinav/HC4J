# Java 25 API Reference (`hc4j`)

Strict JPMS module `hc4j` (`requires java.base` only) targeting JDK 25 with Panama FFM (`--enable-native-access=ALL-UNNAMED` or `--enable-native-access=hc4j`). Maven coordinates: `io.github.ch-abhinav:hc4j:0.1.0`.

---

## 1. Exported Packages

| Package | Primary Classes & Records |
| :--- | :--- |
| **`hc4j`** | `Tensor`, `QuantizedTensor`, `QuantType`, `DType`, `Slice`, `FusedExpr`, `GpuScope`, `HC4J` |
| **`hc4j.engine`** | `Engine`, `GpuBatch`, `AdapterInfo`, `EngineStats`, `MemoryStats`, `Residency`, `GpuOutOfMemoryException` |
| **`hc4j.linalg`** | `Linalg`, `Linalg.Kernel`, `Linalg.Plan` |
| **`hc4j.nn`** | `Nn`, `Activation`, `Reduction` |
| **`hc4j.collective`** | `Collective`, `CollectiveBuffer`, `DistributedExecutor`, `DistributedMlpSession`, `SplitKvSession`, `WorkloadPlanner`, `WorkloadSpec`, `WorkloadPlan`, `RolePlan`, `ShardAllocation`, `SplitKvSpec`, `SplitKvAssignment`, `HostCpuProfile`, `DeviceProfile`, `DeviceRole`, `Island`, `Link`, `Transport`, `DistributedResult`, `ExecutionReport` |

---

## 2. Core Tensors, Quantization & Lifetimes (`hc4j`)

- **`DType`:** `i32` (`0`), `f32` (`1`), `f16` (`2`).
- **`QuantType`:** `Q4_0` (`32`, `18 B`), `Q8_0` (`32`, `34 B`), `Q4_K` (`256`, `144 B`), `Q6_K` (`256`, `210 B`) with `byteSizeForElements(long)`.
- **`Tensor`:**
  - Factories: `zeros`, `ones`, `empty`, `full`, `arange`, `linspace`, `eye`, `fromArray(float[]|int[], shape...)`, `fromSegment(MemorySegment, DType, shape...)`, `fromHalfBits(short[], shape...)`.
  - Host reads: `toFloatArray`, `toIntArray`, `toHalfBitsArray`, `toFloatArrayFromF16`, `copyTo(MemorySegment)`, `copyFrom(MemorySegment)`, `item()`, `itemInt()`.
  - Zero-copy views (rank <= 8): `reshape`, `flatten`, `T`, `transposeView`, `permute`, `squeeze`, `expandDims`/`unsqueeze`, `broadcastTo`, `slice(Slice...)`, `contiguous`, `copy`.
  - Lifecycle: `residency()`, `evict()`, `close()`, `isClosed()`.
  - Ops: fluent + caller-allocated (`out`) overloads for binary/scalar/in-place arithmetic (`add`, `sub`, `mul`, `div`, `rsub`, `rdiv`, `addi`..), trig (`sin`..`atanh`), exp/log (`exp`, `log`, `log2`, `log10`, `sqrt`), unary (`abs`, `neg`, `rsqrt`, `floor`, `ceil`, `round`, `sign`, `clamp`), `pow`, `maximum`, `minimum`, compares (`eq`, `ne`, `gt`, `ge`, `lt`, `le`), `where`, `cast(DType)`, `lazy()` (`FusedExpr`). `HC4J` mirrors all factory and tensor ops statically.
- **`QuantizedTensor`:** `fromBytes(byte[], QuantType, shape...)`, `fromSegment(MemorySegment, QuantType, shape...)`, `dequantize()`, `getShape()`, `getSize()`, `getByteSize()`, `getQuantType()`, `residency()`, `close()`.
- **`GpuScope`:** `GpuScope.open()`, `track(AutoCloseable)`, `detach(...)`, `trackedCount()`, plus scoped tensor factory methods (`zeros`, `empty`, `fromArray`, `fromSegment`, ...).

---

## 3. Engine, Linalg & NN (`hc4j.engine`, `hc4j.linalg`, `hc4j.nn`)

- **`Engine`:** `initialize()`, `isGpuAvailable()`, `synchronize()`, `openBatch()` (`GpuBatch`), `configureMemory(vramBytes, hostBytes)`, `adapterInfo()`, `engineStats()`, `memoryStats()`, `nativePlatform()`.
- **`Linalg`:** `matmul`, `matmulTransposedB`, `matmulQuantized(a, bTransposed[, out])`, `dot`, `norm`, `diagonal`, `trace`, `cosineSimilarity`, `transpose`, `matmulPlan(m, n, k[, transposeA, transposeB])`.
- **`Nn`:** `relu`, `gelu`, `silu`, `sigmoid`, `softplus`, `leakyRelu`, `elu`, `softmax`, `logSoftmax`, `layerNorm`, `rmsNorm`, `crossEntropy`, `addRowBias`, `linear`, `sum`, `mean`, `maxValue`, `minValue`, `prod`, `reduceRows`, `argmaxRows`, `argminRows`, `reduceAxis`, `argmaxAxis`, `embedding`, `embeddingQuantized`, `rope`, `kvCacheAppend`, `gqaDecodeAttention`.

---

## 4. Collectives & Exact Scheduling (`hc4j.collective`)

- **`Collective`:** `open(ranks)`, `ranks()`, `backendName()`, `deviceName(rank)`, `topology()`, `deviceProfiles()`, `ringOrder()`, `islands()`, `allocate(rank, elements)`, `allReduceSum`, `allReduceSumSubset`, `gemmBiasAct`, `splitKvAttention`, `elemMul`, `planWork`, `planRoles`.
- **`DistributedExecutor` & Sessions:** `DistributedExecutor.matmul`, `transformerMlp`, `splitKvAttention`, `openMlpSession` / `openSwigluMlpSession` (`DistributedMlpSession`), `SplitKvSession.open(...)`, `WorkloadPlanner.plan` / `planRoles`.
