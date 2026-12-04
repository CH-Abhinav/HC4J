# Raw Vulkan P2P Collectives & Topology Probing

`native/core/src/collective/` implements hardware-probed multi-GPU communication across raw Vulkan 1.2 (`ash 0.38`, enabled by default on Windows and Linux via `vulkan-p2p`) plus a portable `WgpuStagedBackend` fallback (used on macOS and when `HC4J_COLLECTIVE_BACKEND=wgpu`).

---

## 1. Three-Tier Transport Discovery & Verification (`vulkan/device.rs`, `vulkan/topology.rs`)

For each rank `0 .. N - 1`, `VulkanP2pBackend` opens a `VkDevice` with a primary `COMPUTE | TRANSFER` queue and prefers an auxiliary `send_queue`:
- **`dedicated-dma`**: Dedicated `TRANSFER`-only queue family (`transfer_flags` without graphics/compute, e.g., NVIDIA Tesla T4 `compute_qf=0, send_qf=1`).
- **`dual-queue`**: Second queue within the same family.
- **`shared-queue`**: Single queue fallback.

Every directed pair `(src, dst)` is probed in priority order and must pass **live sentinel payload verification** (`verify_sentinel_slices` clears `dst` to `-1.0`, copies data containing head+tail sentinel floats, and checks every sentinel matches before trusting the path):

1. **Tier 1 — `PEER_TO_PEER (1)`:**
   - Linux: `VK_KHR_external_memory_fd` (`OPAQUE_FD` if matching vendor & `driver_uuid`; otherwise `VK_EXT_external_memory_dma_buf`).
   - Windows: `VK_KHR_external_memory_win32` (`OPAQUE_WIN32`).
   - Acceptance rule: `bw >= 0.90 * tier2_bw` and verified sentinel payload (catches virtualized/driver bugs such as Kaggle 2× T4 `OPAQUE_FD` silent corruption).
2. **Tier 1.5 — `HOST_SHARED_DMA (2)`:**
   - Allocates pinned host memory (`VirtualAlloc` on Windows; `2 MiB` `posix_memalign` + `MADV_HUGEPAGE` + `mlock` on Linux) and imports the same virtual address range into both `VkDevice`s via `VK_EXT_external_memory_host`.
   - Preferred over Tier 1 if `bw_t1_5 > 1.15 * bw_t1`, or accepted whenever `bw_t1_5 >= 0.90 * tier2_bw`.
   - `HC4J_COLLECTIVE_DIRECT_REDUCE=1` allows destination compute shaders to reduce directly from the imported host buffer.
3. **Tier 2 — `HOST_STAGED (0)`:**
   - Persistent double-buffered `EdgeSlotBacking::Tier2Staged` (`HOST_VISIBLE | HOST_COHERENT` mapped pointers + host `copy_nonoverlapping`) in `VulkanP2pBackend` (`probe_latency_us` exercises Vulkan timeline semaphores; `VK_KHR_external_semaphore_fd` is probed at device init while hot-path ring ops synchronize via binary `vk::Fence` + adaptive spin).

---

## 2. Live Benchmarking, Dual-Queue Continuous Ring & Topology Cache

- **Compute & Bandwidth Probes:** Each physical rank benchmarks `bench_fma.wgsl` (compute GFLOP/s) and `bench_vram_bw.wgsl` (`vec4<f32>` VRAM bandwidth GB/s); every link measures `4 MiB × 4` sustained bandwidth and `4 KiB × 16` ping-pong latency.
- **Persistent Ring Cache (`EdgeChannelCache`):** Allocates double-buffered `EdgeSlot` pairs (`EDGE_PIPELINE_SLOTS = 2`), splitting payloads into `1`/`2`/`4` (or `HC4J_COLLECTIVE_SLICES`) sub-slices to overlap `send_queue` DMA copies, `wait_fence_adaptive` (`HC4J_COLLECTIVE_SPIN_US = 200`), and `queue` compute reductions (`reduce.wgsl`).
- **Hierarchical Island Mode (`HC4J_COLLECTIVE_ALGO`):** When MST clustering detects multiple islands and at least one island has `>= 2` members, `hierarchical_allreduce` performs intra-island reduce → inter-island leader Ring AllReduce → intra-island broadcast.
- **Topology Disk Cache (`topology_cache.rs`):** Persists probed profiles and link metrics under `<HC4J_CACHE_DIR>/topology/topo_<fnv1a64>.cache` using header **`HC4J_TOPO_V5`**. Set `HC4J_COLLECTIVE_REPROBE=1` or `HC4J_COLLECTIVE_CACHE=0` to force fresh probing.
