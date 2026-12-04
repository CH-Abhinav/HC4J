# Memory Tiering, Slabs & Out-of-Core Streaming

`native/core/src/memory/` manages tensor residency across **VRAM**, **Host RAM**, and **Disk** behind opaque `TensorId` (`uint64_t`) handles so callers never hold raw GPU pointers.

---

## 1. Three-Tier Storage Model & Lock-Free Budgets

`Budget` (`budget.rs`) enforces `used <= limit` using lock-free `AtomicU64` CAS loops and RAII `Reservation` guards:
- **Defaults (`memory/mod.rs`):** Host RAM `4 GiB` (`HC4J_HOST_BUDGET_MB`); VRAM `8 GiB` Discrete, `2 GiB` Integrated, `1 GiB` Other/Virtual/CPU (`HC4J_VRAM_BUDGET_MB`).

| Tier | Backing Representation | Mechanics & CoW Behavior |
| :--- | :--- | :--- |
| **Tier 0: VRAM (`DeviceResident`)** | `wgpu::Buffer` (`STORAGE \| COPY_SRC \| COPY_DST`, dedicated or slab `Region`) | Allocated if `bytes <= vram.limit() && bytes <= limits.max_buffer_size`. |
| **Tier 1: Host RAM (`HostResident`)** | `Arc<Vec<u8>>` (`try_reserve_exact`) | Copy-on-write mutation via `unshare()`; fallback target when VRAM evicts. |
| **Tier 2: Disk (`Evicted`)** | Anonymous `SpillFile` (`FILE_FLAG_DELETE_ON_CLOSE` on Win; immediate `unlink` on Unix) | Positional I/O (`seek_read`/`read_at`) under `<temp>/hc4j-spill` (`HC4J_SPILL_DIR`); CoW `rewrite_prefix` with `COPY_CHUNK = 8 MiB`. |
| **`InTransit`** | Ephemeral transfer state | Concurrent accessors wait on `settled: Condvar` (`SETTLE_TIMEOUT = 300s`). |

---

## 2. Slab Sub-Allocator & Epoch Quarantine (`slab.rs`)

- **Thresholds:** Alignment `min_storage_buffer_offset_alignment.max(4).next_power_of_two()`; `slab_size = (vram.limit() / 8).clamp(4 MiB, 64 MiB)` capped to `min(max_storage_buffer_binding_size, max_buffer_size)`; `region_max = slab_size / 4` (`<= 16 MiB` allocations sub-allocate from slabs).
- **Best-Fit Index:** `RangeAllocator` maintains `by_offset: BTreeMap<u64, u64>` (`O(log n)` coalescing) and `by_size: BTreeSet<(u64, u64)>` (`O(log n)` best-fit). Keeps 1 empty spare slab normally and releases all empty slabs under memory pressure.
- **Epoch Quarantine:** Dropping a slab `Region` pushes `(slab_idx, offset, size, retire_epoch)`. Slots become reusable only once `q.epoch <= stream.completed_epoch()`. Under allocation pressure, `drain_quarantine()` synchronizes up to `newest_quarantine_epoch`.

---

## 3. Eviction, Driver OOM Clamping & Staging

- **Dual LRU (`lru.rs`):** `device_lru` and `host_lru` (`BTreeMap<u64, TensorId>`) preserve monotonic ticks across tier demotions and pin tensors during execution (`PinGuard` prevents `free()` races).
- **Allocation Ladder (`alloc.rs`):** `reclaim_slabs(false)` → try alloc → `drain_quarantine()` → `release_spare_slabs()` → `evict_one()` (demoting `pins == 0` blocks to Host or Disk).
- **Driver OOM Clamp:** If `wgpu` fails buffer creation, `on_driver_oom` halves/clamps `vram.limit` down to `committed.max(64 MiB)` across up to `4` retries.
- **Staging (`transfer.rs`):** Downloads use a `2 × 32 MiB` persistent `MAP_READ` `ReadbackRing`; uploads `<= 16 MiB` (`SINGLE_SHOT_UPLOAD`) go through `write_buffer_staged`, while larger/file uploads stream in `16 MiB` chunks (`UPLOAD_INFLIGHT = 1`).

---

## 4. Out-of-Core Streaming Support Matrix

| Op Family | Streams Past VRAM? | Exact Mechanics & Limits |
| :--- | :---: | :--- |
| Contiguous unary/binary math, `fusion`, activations, `f32 <-> i32` | **Yes** | `elementwise/streaming.rs`: triggers on `acquire_resident` OOM; double-buffered scratch tile from `32 MiB` down to `1 MiB` (`DEVICE_OUTPUT_INFLIGHT = 2`). |
| 2-D `f32` `matmul` (`NN` / `NT`) | **Partial** | `matmul/streaming.rs`: Step 1 row-blocks `A`/`C` in `8 MiB` chunks (`B` resident, no `trans_a`); Step 2 `run_matmul_blocked` blocks `M`+`K` (`1` row of `B`+`C` must fit VRAM; no `trans_a` or `trans_b`). |
| Strided ops, `where`, `f32 <-> f16` cast, `batched`, `f16_matmul`, `transpose`, `nn`, `quant`, `reduce` | **No** | Require VRAM residency (`acquire_resident`; most bounded by `max_storage_buffer_binding_size` or `u32::MAX` elements). |
