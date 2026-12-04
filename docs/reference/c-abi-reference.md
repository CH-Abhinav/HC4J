# C99 ABI Reference (`native/include/hc4x.h`)

Canonical ABI contract implemented in `native/ffi/src/*.rs` (`hc4j.dll` / `libhc4j.so` / `libhc4j.dylib`) exporting **116** `extern "C"` panic-guarded symbols and **13** naturally aligned `#[repr(C)]` structs.

---

## 1. Status Codes & Conventions

Every dispatch returns `int32_t` (`>= 0` success, `< 0` error); allocators return `uint64_t` (`0` failure). Inspect details via `hc4j_last_error(uint8_t* buf, uint32_t cap)` (`ffi_guard_preserve_error`).

| Constant | Value | Meaning |
| :--- | :---: | :--- |
| `HC4J_SUCCESS` | `0` | Success (counts may return `> 0`) |
| `HC4J_ERR_NOT_FOUND` | `-1` | Invalid or freed VRAM / collective handle |
| `HC4J_ERR_INVALID_PARAM` | `-2` | Null pointer, bad dtype/shape/flags, layout error |
| `HC4J_ERR_GPU_READBACK` | `-3` | Staging `MAP_READ` mapping failure |
| `HC4J_ERR_OUT_OF_MEMORY` | `-4` | VRAM, Host RAM, and disk budgets exhausted |
| `HC4J_ERR_DEVICE` | `-5` | GPU unavailable, device lost, or caught panic |
| `HC4J_ERR_GPU_VALIDATION` | `-6` | WebGPU / Vulkan validation error |
| `HC4J_ERR_HOST_IO` | `-7` | Tier-2 disk spill I/O failure |
| `HC4J_ERR_UNSUPPORTED` | `-8` | Request unsupported by active backend/layout |

Float parameters cross as raw IEEE-754 `uint32_t` bit patterns (`alpha_bits`, `eps_bits`, `theta_bits`, `scale_bits`) except `dispatch_clamp_f32(..., float lo, float hi)`.

---

## 2. All 13 `#[repr(C)]` Structs

| Struct | Size (B) | Summary |
| :--- | :---: | :--- |
| `MemStats` | `168` | `21 × uint64_t`: VRAM/Host/disk usage & budgets, tensor counts, evictions, page-ins, spills, driver OOMs, streamed ops, slabs & quarantine |
| `EngineStats` | `104` | `13 × uint64_t`: submissions, dispatches, kernel/H2D/D2H bytes, batches, completed/submitted epochs, feature bitmask, device_type, backend, subgroup_min/max |
| `AdapterInfoC` | `668` | `7 × uint32_t` (`vendor_id`, `device_id`, `device_type`, `backend`, `name_len`, `driver_len`, `driver_info_len`) + `name[256]`, `driver[128]`, `driver_info[256]` |
| `LinkInfo` | `32` | `uint32_t src_rank, dst_rank`, `double bandwidth_gbps`, `uint32_t transport, loopback`, `double latency_us` |
| `DeviceProfileC` | `40` | `uint32_t rank, vendor_id, device_id, device_type`, `uint64_t vram_bytes`, `double compute_gflops, vram_bandwidth_gbps` |
| `IslandHeaderC` | `16` | `uint32_t id, leader_rank, internal_transport, member_count` |
| `HostCpuProfileC` | `32` | `uint64_t ram_bytes`, `double compute_gflops, ram_bandwidth_gbps, aggregate_pcie_gbps` |
| `WorkloadSpecC` | `120` | `total_units`, `flops_per_unit`, `bytes_per_unit`, `sync_bytes`, `io_multiplier`, `vram_utilization`, `streaming_overlap_gamma`, `default_pcie_gbps`, `disk_bandwidth_gbps`, `disk_capacity_bytes`, `micro_batches`, `allow_spilling`, `HostCpuProfileC` |
| `ShardAllocationC` | `72` | `int32_t rank`, `uint32_t excluded_as_straggler`, `uint64_t units`, `double share_ratio, estimated_compute_ms`, `uint64_t estimated_memory_bytes, vram_units, host_stream_units, disk_stream_units, cpu_in_place_units` |
| `WorkloadPlanHeaderC` | `40` | `total_units`, `estimated_makespan_ms`, `estimated_compute_ms`, `estimated_sync_ms`, `allocation_count`, `active_rank_count` |
| `SplitKvSpecC` | `48` | `total_kv_tokens`, `kv_bytes_per_token`, `attention_flops_per_token`, `query_and_partial_bytes`, `reserved_weight_bytes_per_gpu`, `vram_utilization` |
| `SplitKvAssignmentC` | `48` | `int32_t rank`, `uint32_t role`, `uint64_t kv_tokens`, `double estimated_local_attn_ms, estimated_comm_ms, estimated_total_ms`, `uint64_t kv_memory_bytes` |
| `RolePlanHeaderC` | `80` | `WorkloadPlanHeaderC tp_header` (`40 B`) + `estimated_tp_ms`, `estimated_attention_ms`, `total_kv_tokens`, `split_kv_count`, `reclaimed_gpu_count`, `cpu_reclaimed`, `regime_code` |

---

## 3. All 116 Exported C Functions

| Group (`native/ffi/src/`) | Count | Symbols |
| :--- | :---: | :--- |
| **1. Engine (`engine_abi.rs`)** | **7** | `hc4j_init_gpu`, `hc4j_batch_begin`, `hc4j_batch_end`, `hc4j_synchronize`, `hc4j_engine_stats`, `hc4j_adapter_info`, `hc4j_last_error` |
| **2. Memory (`memory_abi.rs`)** | **12** | `hc4j_gpu_alloc`, `hc4j_gpu_alloc_uninit`, `hc4j_gpu_alloc_bytes`, `hc4j_gpu_write_bytes`, `hc4j_gpu_download_bytes`, `hc4j_gpu_write`, `hc4j_gpu_free`, `hc4j_gpu_download`, `hc4j_mem_configure`, `hc4j_mem_stats`, `hc4j_mem_residency`, `hc4j_mem_evict` |
| **3. Math (`math_abi.rs`)** | **43** | Typed binary (`dispatch_{add,sub,mul,div}` + `_f32` aliases = 8), 12 trig (`dispatch_{sin,cos,tan,asin,acos,atan,sinh,cosh,tanh,asinh,acosh,atanh}_f32`), 5 exp/log (`dispatch_{exp,ln,log2,log10,sqrt}_f32`), 9 unary/clamp (`dispatch_{abs,neg,rsqrt,floor,ceil,round,sign,clamp}_f32`, `dispatch_unary_i32`), 5 multi/compare (`dispatch_pow_f32`, `dispatch_maximum`, `dispatch_minimum`, `dispatch_compare`, `dispatch_where`), 4 casts/copy (`dispatch_cast`, `dispatch_cast_f32_to_f16`, `dispatch_cast_f16_to_f32`, `dispatch_copy_strided`) |
| **4. Linalg (`linalg_abi.rs`)** | **6** | `dispatch_matmul_f32`, `dispatch_matmul_f32_ex`, `dispatch_batched_matmul_f32`, `dispatch_matmul_f32_f16`, `dispatch_transpose_f32`, `hc4j_matmul_plan` |
| **5. NN, Reduce & Fusion (`nn_abi.rs`)** | **18** | `dispatch_activation_f32`, `dispatch_softmax_rows_f32`, `dispatch_layernorm_rows_f32`, `dispatch_rmsnorm_rows_f32`, `dispatch_cross_entropy_rows`, `dispatch_add_row_bias_f32`, `dispatch_kv_cache_append_f32`, `dispatch_gqa_decode_attn_f32`, `dispatch_embedding`, `dispatch_rope_f32`, `dispatch_reduce_f32`, `dispatch_reduce_square_f32`, `dispatch_reduce_diff2_f32`, `dispatch_reduce_rows_f32`, `dispatch_argmax_rows`, `dispatch_reduce_axis_f32`, `dispatch_argmax_axis`, `hc4j_fused_dispatch` |
| **6. Collectives & CPU (`collective_abi.rs`)** | **25** | 21 collectives (`hc4j_collective_{create,destroy,ranks,link_count,link,device_name,backend_name,alloc,free,write,read,allreduce_sum,allreduce_sum_subset,gemm_bias_act,split_kv_attn,device_profile,ring_order,island_count,island,merge_split_kv_f32,elem_mul}`) + 4 CPU AVX2 kernels (`hc4j_cpu_{gemm_f32,gemm_f32_f16,mlp_slice_f32,split_kv_attn_f32}`) |
| **7. Optimizer (`optimizer_abi.rs`)** | **2** | `hc4j_optimizer_plan_work`, `hc4j_optimizer_plan_roles` |
| **8. Quantization (`quant_abi.rs`)** | **3** | `dispatch_dequantize_f32`, `dispatch_matmul_f32_quant`, `dispatch_embedding_quant` |
| **Total** | **116** | Verified 1-to-1 against [`native/include/hc4x.h`](../../native/include/hc4x.h) |
