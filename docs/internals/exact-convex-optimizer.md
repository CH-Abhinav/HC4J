# Exact Zero-Parameter Heterogeneous Optimizer (`planner/`)

Both `hc4rs::collective::planner` (`native/core/src/collective/planner/`) and the pure-Java fallback (`core/src/main/java/hc4j/internal/collective/`) solve heterogeneous partitioning without magic hyperparameters using **Theorems 1–4** across GPUs and an optional explicit Host CPU node (`rank = -1`).

---

## 1. Theorem 1 — Shared-Root Bottleneck-TSP Ring (`ring_tsp.rs`)

- **Problem:** Given measured directed `(bandwidth_gbps, latency_us)` across `N` devices, find the Hamiltonian cycle maximizing ring bottleneck throughput and accurate Hockney subset communication time $T_{\text{sync}}(m, D) = 2(m-1)L_{\max} + \frac{2(m-1)}{m} \frac{D}{B_{\min}}$.
- **Algorithm:**
  - `N <= 12`: Exact $O(N^2 2^N)$ Held-Karp bitmask DP precomputing every subset $S \subseteq \{0 \dots N-1\}$ in one pass (`precompute_all_subsets_ring_for_payload`).
  - `N > 12`: Nearest-neighbor bottleneck greedy + 2-opt tour improvement.

---

## 2. Theorem 2 — Zero-Parameter MST Fast-Island Clustering (`mst_islands.rs`)

- **Problem:** Mixed topologies (e.g., 2 P2P GPUs + 1 `HOST_SHARED_DMA` CPU/iGPU) stall a flat ring on the slowest link. Partition devices into fast islands automatically with **zero user thresholds**.
- **Algorithm:** Build a Kruskal Maximum Spanning Tree over `(transport_rank, w_sym)` descending, evaluate all `m` level cuts of the dendrogram, and select the partition minimizing hierarchical makespan $T_{\text{intra,max}} + T_{\text{lead}}$ across exact subset Hockney sync costs.

---

## 3. Theorem 3 — 3-Tier Convex Spilling + Host CPU Node + $O(m \log m)$ Minimax (`convex_spill.rs`)

Given active GPU subset $S$ (enumerated exhaustively over $2^N - 1$ subsets for `N <= 12`, greedy straggler-pruned for `N > 12`) and optional `HostCpuProfile`:
- **Per-device piecewise-linear convex capacity curve:**
  1. `vram_units`: up to `vram_util * vram_bytes / bytes_per_unit` (compute cost only).
  2. `host_stream_units`: spillable up to Host RAM budget with overlap factor $\alpha = 1 - \gamma_{\text{overlap}}$ over PCIe (`allow_spilling = true`).
  3. `disk_stream_units`: spillable to disk (`disk_bandwidth_gbps`, `disk_capacity_bytes`).
  4. `cpu_in_place_units`: explicit Host CPU node (`HOST_CPU_RANK = -1`) capped by `host_cpu.ram_bytes` and `ram_bandwidth_gbps` / `compute_gflops`.
- **Exact Solver:** Brackets global target makespan $T^*$ ($\le 101$ expansions), runs `64`-step continuous bisection matching $\sum_i u_i(T^*) \ge U$, and rounds fractional units via an $O(m \log m)$ min-heap minimizing $\max_i t_i(u_i + 1)$.

---

## 4. Theorem 4 — Zero-Waste Split-KV Straggler Reclamation (`role_planner.rs`)

- **Problem:** A weak GPU or host CPU excluded from Tensor-Parallel (`TP`) prefill/MLP matmuls (to avoid becoming a straggler) normally sits idle during attention decode, while TP GPUs reserve weight + KV memory.
- **Algorithm:** Reclaims excluded GPUs (`DEVICE_ROLE_SPLIT_KV`) and/or the Host CPU (`DEVICE_ROLE_HOST_CPU`) to host KV-cache shards (`kv_tokens`, `split_kv_attn`) and run parallel partial attention, solving minimax `attn_ms + comm_ms` via `64`-doubling + `72`-step bisection + $O(m \log m)$ min-heap rounding.
- Returns `RolePlanHeaderC` classifying the execution regime (`AllTp`, `HybridTpAndSplitKv`, or `SingleGpuOnly`).
