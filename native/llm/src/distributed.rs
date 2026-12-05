//! Persistent multi-GPU distributed runtime (`DistributedRuntime`) for `hc4x-llm`:
//! - `PersistentSplitKv`: pre-allocated per-worker KV shards (`Collective` GPUs + Host CPU RAM)
//!   with incremental $O(1)$ single-token append (`kv_append_f32`) and concurrent single-pass
//!   online-softmax `split_kv_attn_strided`.
//! - `DistributedTpMlp`: Tensor-Parallel MLP weight sharding (`F32`, `F16`, `Q4_0`, `Q8_0`, `Q4_K`,
//!   `Q6_K`) aligned to GGML super-block boundaries across active ranks with concurrent per-rank
//!   `linear_transposed_b` + `gated_act_mul` + `allreduce_sum_subset`.

use std::sync::Arc;

use hc4rs::{Collective, Cpu, HOST_CPU_RANK, Hc4jError, Hc4jResult, RolePlan, Tensor};

use crate::config::ModelConfig;
use crate::weights::ModelWeights;

/// Per-worker shard descriptor for [`PersistentSplitKv`].
#[derive(Debug)]
struct SplitKvWorker {
    rank: i32,
    max_shard_tokens: usize,
    k_shards: Vec<u64>,
    v_shards: Vec<u64>,
    k_cpu_shards: Vec<Vec<f32>>,
    v_cpu_shards: Vec<Vec<f32>>,
    q_buf: u64,
    out_o_buf: u64,
    out_stats_buf: u64,
    new_kv_buf: u64,
    new_kv_cap_tokens: usize,
}

/// Persistent pre-allocated multi-worker Split-KV cache and execution engine.
#[derive(Debug)]
pub struct PersistentSplitKv {
    collective: Arc<Collective>,
    num_layers: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
    workers: Vec<SplitKvWorker>,
    owner_of_pos: Vec<usize>,
    worker_local_offset_of_pos: Vec<usize>,
    layer_synced_tokens: Vec<usize>,
    pub uploaded_bytes: u64,
}

impl PersistentSplitKv {
    /// Pre-allocates persistent KV shard buffers for all active Split-KV workers in `plan`.
    /// Returns `Ok(None)` if fewer than 2 workers hold positive KV assignments.
    pub fn from_role_plan(
        collective: Arc<Collective>,
        config: &ModelConfig,
        plan: &RolePlan,
        max_seq_len: usize,
    ) -> Hc4jResult<Option<Self>> {
        let mut active: Vec<(i32, u64)> = plan
            .split_kv_assignments
            .iter()
            .filter(|a| a.kv_tokens > 0)
            .map(|a| (a.rank, a.kv_tokens))
            .collect();
        if active.len() < 2 {
            return Ok(None);
        }

        // Allocate worker capacities proportionally so total capacity == max_seq_len and every worker >= 1 token.
        let weights: Vec<u64> = active.iter().map(|&(_, t)| t.max(1)).collect();
        let capacities = apportion_counts(&weights, max_seq_len.max(active.len()));

        let num_layers = config.num_hidden_layers;
        let num_heads = config.num_attention_heads;
        let num_kv_heads = config.num_key_value_heads;
        let head_dim = config.head_dim;

        let mut workers = Vec::with_capacity(active.len());
        let mut alloc_ok = true;
        for ((rank, _), cap) in active.drain(..).zip(capacities.iter().copied()) {
            let shard_elems = (num_kv_heads * cap * head_dim) as u64;
            let mut k_shards = Vec::new();
            let mut v_shards = Vec::new();
            let mut k_cpu_shards = Vec::new();
            let mut v_cpu_shards = Vec::new();
            let mut q_buf = 0u64;
            let mut out_o_buf = 0u64;
            let mut out_stats_buf = 0u64;

            if rank == HOST_CPU_RANK {
                for _ in 0..num_layers {
                    k_cpu_shards.push(vec![0.0f32; shard_elems as usize]);
                    v_cpu_shards.push(vec![0.0f32; shard_elems as usize]);
                }
            } else {
                let r_u32 = u32::try_from(rank)
                    .map_err(|_| Hc4jError::InvalidParam("negative non-CPU Split-KV rank"))?;
                for _ in 0..num_layers {
                    match (collective.alloc(r_u32, shard_elems), collective.alloc(r_u32, shard_elems)) {
                        (Ok(kb), Ok(vb)) => {
                            k_shards.push(kb);
                            v_shards.push(vb);
                        }
                        (kb, vb) => {
                            if let Ok(id) = kb {
                                let _ = collective.free(id);
                            }
                            if let Ok(id) = vb {
                                let _ = collective.free(id);
                            }
                            alloc_ok = false;
                            break;
                        }
                    }
                }
                if alloc_ok {
                    q_buf = collective.alloc(r_u32, (num_heads * head_dim) as u64)?;
                    out_o_buf = collective.alloc(r_u32, (num_heads * head_dim) as u64)?;
                    out_stats_buf = collective.alloc(r_u32, (num_heads * 2) as u64)?;
                }
            }

            workers.push(SplitKvWorker {
                rank,
                max_shard_tokens: cap,
                k_shards,
                v_shards,
                k_cpu_shards,
                v_cpu_shards,
                q_buf,
                out_o_buf,
                out_stats_buf,
                new_kv_buf: 0,
                new_kv_cap_tokens: 0,
            });
            if !alloc_ok {
                return Err(Hc4jError::OutOfMemory);
            }
        }

        // Build deterministic proportional token-to-worker routing across 0..max_seq_len so every prefix
        // is distributed proportionally across workers without hot-spotting rank 0 early in decode.
        let (owner_of_pos, worker_local_offset_of_pos) = build_proportional_schedule(&capacities, max_seq_len);

        Ok(Some(Self {
            collective,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            max_seq_len,
            workers,
            owner_of_pos,
            worker_local_offset_of_pos,
            layer_synced_tokens: vec![0; num_layers],
            uploaded_bytes: 0,
        }))
    }

    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    pub fn layer_synced_tokens(&self, layer_idx: usize) -> usize {
        self.layer_synced_tokens.get(layer_idx).copied().unwrap_or(0)
    }

    pub fn reset(&mut self) {
        self.layer_synced_tokens.fill(0);
        self.uploaded_bytes = 0;
    }

    fn worker_tokens_before(&self, pos: usize) -> Vec<usize> {
        let mut counts = vec![0usize; self.workers.len()];
        for &w in self.owner_of_pos.iter().take(pos.min(self.max_seq_len)) {
            counts[w] += 1;
        }
        counts
    }

    /// Appends `seq_len` newly computed KV tokens (`[seq_len, num_kv_heads, head_dim]`)
    /// at `[pos .. pos + seq_len)` incrementally into target worker shards ($O(\text{seq\_len})$).
    pub fn append_new_tokens(
        &mut self,
        layer_idx: usize,
        pos: usize,
        seq_len: usize,
        k_new: &[f32],
        v_new: &[f32],
    ) -> Hc4jResult<()> {
        if seq_len == 0 {
            return Ok(());
        }
        if layer_idx >= self.num_layers || pos + seq_len > self.max_seq_len {
            return Err(Hc4jError::InvalidParam("PersistentSplitKv append out of bounds"));
        }
        let token_elems = self.num_kv_heads * self.head_dim;
        if k_new.len() < seq_len * token_elems || v_new.len() < seq_len * token_elems {
            return Err(Hc4jError::InvalidParam("PersistentSplitKv new K/V slice too small"));
        }

        let num_workers = self.workers.len();
        let mut per_worker_k: Vec<Vec<f32>> = vec![Vec::new(); num_workers];
        let mut per_worker_v: Vec<Vec<f32>> = vec![Vec::new(); num_workers];
        let mut per_worker_start_off: Vec<Option<usize>> = vec![None; num_workers];
        let mut per_worker_count: Vec<usize> = vec![0usize; num_workers];

        for s in 0..seq_len {
            let abs_pos = pos + s;
            let w_idx = self.owner_of_pos[abs_pos];
            let local_off = self.worker_local_offset_of_pos[abs_pos];
            if per_worker_start_off[w_idx].is_none() {
                per_worker_start_off[w_idx] = Some(local_off);
            }
            per_worker_count[w_idx] += 1;
            let src_slice = s * token_elems..(s + 1) * token_elems;
            per_worker_k[w_idx].extend_from_slice(&k_new[src_slice.clone()]);
            per_worker_v[w_idx].extend_from_slice(&v_new[src_slice]);
        }

        for w_idx in 0..num_workers {
            let count = per_worker_count[w_idx];
            if count == 0 {
                continue;
            }
            let start_off = per_worker_start_off[w_idx].unwrap_or(0);
            let w = &mut self.workers[w_idx];
            if w.rank == HOST_CPU_RANK {
                let k_dst = &mut w.k_cpu_shards[layer_idx];
                let v_dst = &mut w.v_cpu_shards[layer_idx];
                for s in 0..count {
                    for h in 0..self.num_kv_heads {
                        let dst_off = (h * w.max_shard_tokens + (start_off + s)) * self.head_dim;
                        let src_off = (s * self.num_kv_heads + h) * self.head_dim;
                        k_dst[dst_off..dst_off + self.head_dim]
                            .copy_from_slice(&per_worker_k[w_idx][src_off..src_off + self.head_dim]);
                        v_dst[dst_off..dst_off + self.head_dim]
                            .copy_from_slice(&per_worker_v[w_idx][src_off..src_off + self.head_dim]);
                    }
                }
            } else {
                let rank_u32 = w.rank as u32;
                let needed_elems = count * token_elems;
                if w.new_kv_cap_tokens != count {
                    if w.new_kv_buf != 0 {
                        let _ = self.collective.free(w.new_kv_buf);
                    }
                    w.new_kv_buf = self.collective.alloc(rank_u32, needed_elems as u64)?;
                    w.new_kv_cap_tokens = count;
                }
                self.collective.write(w.new_kv_buf, &per_worker_k[w_idx])?;
                self.collective.kv_append_f32(
                    rank_u32,
                    w.new_kv_buf,
                    w.k_shards[layer_idx],
                    self.num_kv_heads as u32,
                    w.max_shard_tokens as u32,
                    self.head_dim as u32,
                    count as u32,
                    start_off as u32,
                )?;
                self.collective.write(w.new_kv_buf, &per_worker_v[w_idx])?;
                self.collective.kv_append_f32(
                    rank_u32,
                    w.new_kv_buf,
                    w.v_shards[layer_idx],
                    self.num_kv_heads as u32,
                    w.max_shard_tokens as u32,
                    self.head_dim as u32,
                    count as u32,
                    start_off as u32,
                )?;
            }
        }

        self.layer_synced_tokens[layer_idx] = pos + seq_len;
        self.uploaded_bytes += (seq_len * 2 * token_elems * std::mem::size_of::<f32>()) as u64;
        Ok(())
    }

    /// Runs concurrent multi-worker Split-KV decode attention using only the persistent GPU/CPU shards
    /// without re-uploading historical tokens.
    pub fn decode_attention(
        &self,
        layer_idx: usize,
        q_host: &[f32],
        total_len: usize,
        scale: f32,
    ) -> Hc4jResult<Vec<f32>> {
        if layer_idx >= self.num_layers || total_len > self.max_seq_len {
            return Err(Hc4jError::InvalidParam("PersistentSplitKv decode out of bounds"));
        }
        let q_elems = self.num_heads * self.head_dim;
        if q_host.len() != q_elems {
            return Err(Hc4jError::InvalidParam("PersistentSplitKv query length mismatch"));
        }
        let counts = self.worker_tokens_before(total_len);
        let stats_elems = self.num_heads * 2;

        // Upload Q once to every active GPU worker and execute all workers concurrently.
        for (w, &cnt) in self.workers.iter().zip(&counts) {
            if cnt > 0 && w.rank != HOST_CPU_RANK {
                self.collective.write(w.q_buf, q_host)?;
            }
        }

        type WorkerPartial = Hc4jResult<Option<(Vec<f32>, Vec<f32>)>>;
        let results: Vec<WorkerPartial> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(self.workers.len());
            for (w, &local_len) in self.workers.iter().zip(&counts) {
                let coll = &self.collective;
                let num_heads = self.num_heads;
                let num_kv_heads = self.num_kv_heads;
                let head_dim = self.head_dim;
                handles.push(scope.spawn(move || -> WorkerPartial {
                    if local_len == 0 {
                        return Ok(None);
                    }
                    let mut out_o = vec![0.0f32; q_elems];
                    let mut out_stats = vec![0.0f32; stats_elems];
                    if w.rank == HOST_CPU_RANK {
                        Cpu::split_kv_attn_strided_f32(
                            q_host,
                            &w.k_cpu_shards[layer_idx],
                            &w.v_cpu_shards[layer_idx],
                            &mut out_o,
                            &mut out_stats,
                            local_len,
                            w.max_shard_tokens,
                            num_heads,
                            num_kv_heads,
                            head_dim,
                            scale,
                        )?;
                    } else {
                        let r = w.rank as u32;
                        coll.split_kv_attn_strided(
                            r,
                            w.q_buf,
                            w.k_shards[layer_idx],
                            w.v_shards[layer_idx],
                            w.out_o_buf,
                            w.out_stats_buf,
                            num_heads as u32,
                            num_kv_heads as u32,
                            head_dim as u32,
                            local_len as u32,
                            w.max_shard_tokens as u32,
                            scale,
                        )?;
                        coll.read(w.out_o_buf, &mut out_o)?;
                        coll.read(w.out_stats_buf, &mut out_stats)?;
                    }
                    Ok(Some((out_o, out_stats)))
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err(Hc4jError::Device("Split-KV worker panicked".into()))))
                .collect()
        });

        let mut partials = Vec::with_capacity(self.workers.len());
        for res in results {
            if let Some(pair) = res? {
                partials.push(pair);
            }
        }
        if partials.is_empty() {
            return Err(Hc4jError::InvalidParam("PersistentSplitKv had zero populated workers"));
        }

        let o_refs: Vec<&[f32]> = partials.iter().map(|p| p.0.as_slice()).collect();
        let s_refs: Vec<&[f32]> = partials.iter().map(|p| p.1.as_slice()).collect();
        let mut merged = vec![0.0f32; q_elems];
        Collective::merge_split_kv_f32(
            self.num_heads as u32,
            self.head_dim as u32,
            &o_refs,
            &s_refs,
            &mut merged,
        )?;
        Ok(merged)
    }
}

impl Drop for PersistentSplitKv {
    fn drop(&mut self) {
        for w in &self.workers {
            for &id in &w.k_shards {
                let _ = self.collective.free(id);
            }
            for &id in &w.v_shards {
                let _ = self.collective.free(id);
            }
            if w.q_buf != 0 {
                let _ = self.collective.free(w.q_buf);
            }
            if w.out_o_buf != 0 {
                let _ = self.collective.free(w.out_o_buf);
            }
            if w.out_stats_buf != 0 {
                let _ = self.collective.free(w.out_stats_buf);
            }
            if w.new_kv_buf != 0 {
                let _ = self.collective.free(w.new_kv_buf);
            }
        }
    }
}

#[derive(Debug)]
struct TpMlpRankShard {
    rank: u32,
    shard_h: usize,
    gate_fmt: u32,
    up_fmt: u32,
    down_fmt: u32,
    gate_buf: u64,
    up_buf: u64,
    down_buf: u64,
}

#[derive(Debug)]
struct TpMlpScratch {
    rank: u32,
    max_shard_h: usize,
    seq_cap: usize,
    x_buf: u64,
    gate_out: u64,
    up_out: u64,
    act_out: u64,
    y_partial: u64,
}

/// Real Tensor-Parallel Multi-GPU MLP engine sharding `gate_proj`, `up_proj`, and `down_proj`
/// across active ranks (`F32`, `F16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) with active-subset AllReduce.
#[derive(Debug)]
pub struct DistributedTpMlp {
    collective: Arc<Collective>,
    active_ranks: Vec<u32>,
    hidden_size: usize,
    use_geglu: bool,
    layer_shards: Vec<Vec<TpMlpRankShard>>,
    scratch: Vec<TpMlpScratch>,
    pub allreduce_count: u64,
}

impl DistributedTpMlp {
    /// Shards MLP weights across `plan.tp_plan.active_ranks` (>= 2) respecting GGML block boundaries,
    /// freeing single-GPU MLP copies once uploaded.
    pub fn from_role_plan(
        collective: Arc<Collective>,
        config: &ModelConfig,
        weights: &mut ModelWeights,
        plan: &RolePlan,
    ) -> Hc4jResult<Option<Self>> {
        let mut rank_units: Vec<(u32, u64)> = plan
            .tp_plan
            .active_ranks
            .iter()
            .filter(|&&r| r >= 0)
            .filter_map(|&r| {
                plan.tp_plan
                    .allocations
                    .iter()
                    .find(|a| a.rank == r && a.units > 0)
                    .map(|a| (r as u32, a.units))
            })
            .collect();
        if rank_units.len() < 2 {
            return Ok(None);
        }

        let hidden = config.hidden_size;
        let inter = config.intermediate_size;
        let num_layers = weights.layers.len();
        if num_layers == 0 {
            return Ok(None);
        }

        // Compute coarsest alignment unit required across all layers' down_proj (K-split dimension) & F16.
        let mut align = 1usize;
        for lw in &weights.layers {
            let (g_fmt, u_fmt) = if let Some(ref gu) = lw.gate_up_proj {
                let (_, fmt, _, _) = gu.raw_bytes_and_spec()?;
                (fmt, fmt)
            } else {
                let (_, g_fmt, _, _) = lw.gate_proj.raw_bytes_and_spec()?;
                let (_, u_fmt, _, _) = lw.up_proj.raw_bytes_and_spec()?;
                (g_fmt, u_fmt)
            };
            let (_, d_fmt, d_bs, _) = lw.down_proj.raw_bytes_and_spec()?;
            align = align.max(d_bs);
            if g_fmt == 1 || u_fmt == 1 || d_fmt == 1 {
                align = align.max(2);
            }
        }
        if !inter.is_multiple_of(align) || inter / align < 2 {
            // Cannot split into >= 2 whole blocks across multiple ranks safely.
            return Ok(None);
        }
        let total_blocks = inter / align;
        if rank_units.len() > total_blocks {
            rank_units.truncate(total_blocks);
        }
        if rank_units.len() < 2 {
            return Ok(None);
        }

        let unit_weights: Vec<u64> = rank_units.iter().map(|&(_, u)| u).collect();
        let block_counts = apportion_counts(&unit_weights, total_blocks);
        let shard_hs: Vec<usize> = block_counts.iter().map(|&b| b * align).collect();
        let active_ranks: Vec<u32> = rank_units.iter().map(|&(r, _)| r).collect();

        let mut layer_shards = Vec::with_capacity(num_layers);
        for lw in &weights.layers {
            let (g_bytes, g_fmt, g_bs, g_bb, u_bytes, u_fmt, u_bs, u_bb) = if let Some(ref gu) = lw.gate_up_proj {
                let (gu_bytes, gu_fmt, gu_bs, gu_bb) = gu.raw_bytes_and_spec()?;
                let row_bytes = (hidden / gu_bs) * gu_bb;
                let half = inter * row_bytes;
                let g = gu_bytes[..half].to_vec();
                let u = gu_bytes[half..].to_vec();
                (g, gu_fmt, gu_bs, gu_bb, u, gu_fmt, gu_bs, gu_bb)
            } else {
                let (g_bytes, g_fmt, g_bs, g_bb) = lw.gate_proj.raw_bytes_and_spec()?;
                let (u_bytes, u_fmt, u_bs, u_bb) = lw.up_proj.raw_bytes_and_spec()?;
                (g_bytes, g_fmt, g_bs, g_bb, u_bytes, u_fmt, u_bs, u_bb)
            };
            let (d_bytes, d_fmt, d_bs, d_bb) = lw.down_proj.raw_bytes_and_spec()?;

            let g_row_bytes = (hidden / g_bs) * g_bb;
            let u_row_bytes = (hidden / u_bs) * u_bb;
            let d_row_bytes = (inter / d_bs) * d_bb;

            let mut per_rank = Vec::with_capacity(active_ranks.len());
            let mut h_start = 0usize;
            for (&rank, &shard_h) in active_ranks.iter().zip(&shard_hs) {
                let h_end = h_start + shard_h;
                let gate_slice = &g_bytes[h_start * g_row_bytes..h_end * g_row_bytes];
                let up_slice = &u_bytes[h_start * u_row_bytes..h_end * u_row_bytes];

                let col_b0 = (h_start / d_bs) * d_bb;
                let col_b1 = (h_end / d_bs) * d_bb;
                let col_span = col_b1 - col_b0;
                let mut down_slice = Vec::with_capacity(hidden * col_span);
                for r in 0..hidden {
                    let row_off = r * d_row_bytes;
                    down_slice.extend_from_slice(&d_bytes[row_off + col_b0..row_off + col_b1]);
                }

                let gate_buf = collective.alloc_bytes(rank, gate_slice.len() as u64)?;
                collective.write_bytes(gate_buf, gate_slice)?;
                let up_buf = collective.alloc_bytes(rank, up_slice.len() as u64)?;
                collective.write_bytes(up_buf, up_slice)?;
                let down_buf = collective.alloc_bytes(rank, down_slice.len() as u64)?;
                collective.write_bytes(down_buf, &down_slice)?;

                per_rank.push(TpMlpRankShard {
                    rank,
                    shard_h,
                    gate_fmt: g_fmt,
                    up_fmt: u_fmt,
                    down_fmt: d_fmt,
                    gate_buf,
                    up_buf,
                    down_buf,
                });
                h_start = h_end;
            }
            layer_shards.push(per_rank);
        }

        // Release single-GPU MLP copies now that shards are persisted on TP ranks.
        for lw in &mut weights.layers {
            lw.release_mlp_single_gpu();
        }

        let scratch = active_ranks
            .iter()
            .zip(&shard_hs)
            .map(|(&rank, &shard_h)| TpMlpScratch {
                rank,
                max_shard_h: shard_h,
                seq_cap: 0,
                x_buf: 0,
                gate_out: 0,
                up_out: 0,
                act_out: 0,
                y_partial: 0,
            })
            .collect();

        Ok(Some(Self {
            collective,
            active_ranks,
            hidden_size: hidden,
            use_geglu: config.use_geglu,
            layer_shards,
            scratch,
            allreduce_count: 0,
        }))
    }

    pub fn active_ranks(&self) -> &[u32] {
        &self.active_ranks
    }

    fn ensure_scratch(&mut self, seq_len: usize) -> Hc4jResult<()> {
        if self.scratch.first().is_some_and(|s| s.seq_cap == seq_len) {
            return Ok(());
        }
        let d = self.hidden_size;
        for s in &mut self.scratch {
            for id in [s.x_buf, s.gate_out, s.up_out, s.act_out, s.y_partial] {
                if id != 0 {
                    let _ = self.collective.free(id);
                }
            }
            s.x_buf = self.collective.alloc(s.rank, (seq_len * d) as u64)?;
            s.gate_out = self.collective.alloc(s.rank, (seq_len * s.max_shard_h) as u64)?;
            s.up_out = self.collective.alloc(s.rank, (seq_len * s.max_shard_h) as u64)?;
            s.act_out = self.collective.alloc(s.rank, (seq_len * s.max_shard_h) as u64)?;
            s.y_partial = self.collective.alloc(s.rank, (seq_len * d) as u64)?;
            s.seq_cap = seq_len;
        }
        Ok(())
    }

    /// Executes `ffn_in -> TP sharded SwiGLU/GeGLU -> active-subset AllReduce` for `layer_idx`.
    pub fn forward_layer(&mut self, layer_idx: usize, ffn_in: &Tensor, seq_len: usize) -> Hc4jResult<Tensor> {
        if layer_idx >= self.layer_shards.len() {
            return Err(Hc4jError::InvalidParam("DistributedTpMlp layer_idx out of bounds"));
        }
        let d = self.hidden_size;
        let x_host = ffn_in.contiguous()?.to_f32_vec()?;
        if x_host.len() != seq_len * d {
            return Err(Hc4jError::InvalidParam("DistributedTpMlp input shape mismatch"));
        }

        self.ensure_scratch(seq_len)?;

        let shards = &self.layer_shards[layer_idx];
        let scratch = &self.scratch;
        let coll = &self.collective;
        let use_geglu = self.use_geglu;

        for sc in scratch {
            coll.write(sc.x_buf, &x_host)?;
        }

        let results: Vec<Hc4jResult<()>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(shards.len());
            for (sh, sc) in shards.iter().zip(scratch.iter()) {
                handles.push(scope.spawn(move || -> Hc4jResult<()> {
                    coll.linear_transposed_b(
                        sh.rank,
                        sc.x_buf,
                        sh.gate_buf,
                        sc.gate_out,
                        seq_len as u32,
                        sh.shard_h as u32,
                        d as u32,
                        sh.gate_fmt,
                    )?;
                    coll.linear_transposed_b(
                        sh.rank,
                        sc.x_buf,
                        sh.up_buf,
                        sc.up_out,
                        seq_len as u32,
                        sh.shard_h as u32,
                        d as u32,
                        sh.up_fmt,
                    )?;
                    coll.gated_act_mul(
                        sh.rank,
                        sc.gate_out,
                        sc.up_out,
                        sc.act_out,
                        (seq_len * sh.shard_h) as u32,
                        use_geglu,
                    )?;
                    coll.linear_transposed_b(
                        sh.rank,
                        sc.act_out,
                        sh.down_buf,
                        sc.y_partial,
                        seq_len as u32,
                        d as u32,
                        sh.shard_h as u32,
                        sh.down_fmt,
                    )?;
                    Ok(())
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err(Hc4jError::Device("TP MLP worker panicked".into()))))
                .collect()
        });
        for r in results {
            r?;
        }

        let y_bufs: Vec<u64> = self.scratch.iter().map(|s| s.y_partial).collect();
        self.collective.allreduce_sum_subset(&y_bufs)?;
        self.allreduce_count += 1;

        let mut out_host = vec![0.0f32; seq_len * d];
        self.collective.read(self.scratch[0].y_partial, &mut out_host)?;
        Tensor::from_f32(&out_host, &[seq_len, d])
    }
}

impl Drop for DistributedTpMlp {
    fn drop(&mut self) {
        for layer in &self.layer_shards {
            for sh in layer {
                let _ = self.collective.free(sh.gate_buf);
                let _ = self.collective.free(sh.up_buf);
                let _ = self.collective.free(sh.down_buf);
            }
        }
        for s in &self.scratch {
            for id in [s.x_buf, s.gate_out, s.up_out, s.act_out, s.y_partial] {
                if id != 0 {
                    let _ = self.collective.free(id);
                }
            }
        }
    }
}

/// Combined persistent distributed runtime attached to `LlmRunner`.
#[derive(Debug)]
pub struct DistributedRuntime {
    pub collective: Arc<Collective>,
    pub split_kv: Option<PersistentSplitKv>,
    pub tp_mlp: Option<DistributedTpMlp>,
}

impl DistributedRuntime {
    pub fn reset_kv(&mut self) {
        if let Some(ref mut skv) = self.split_kv {
            skv.reset();
        }
    }
}

fn apportion_counts(weights: &[u64], total: usize) -> Vec<usize> {
    let n = weights.len();
    let mut counts = vec![1usize; n];
    if total <= n {
        counts.truncate(n);
        for (i, c) in counts.iter_mut().enumerate() {
            *c = usize::from(i < total);
        }
        return counts;
    }
    let rem_total = total - n;
    let sum_w: f64 = weights.iter().map(|&w| w.max(1) as f64).sum::<f64>().max(1.0);
    let mut frac = Vec::with_capacity(n);
    let mut assigned = n;
    for (i, &w) in weights.iter().enumerate() {
        let exact = (rem_total as f64) * ((w.max(1) as f64) / sum_w);
        let floor_add = exact.floor() as usize;
        counts[i] += floor_add;
        assigned += floor_add;
        frac.push((exact - floor_add as f64, i));
    }
    frac.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, i) in frac.into_iter().take(total - assigned) {
        counts[i] += 1;
    }
    counts
}

fn build_proportional_schedule(capacities: &[usize], total: usize) -> (Vec<usize>, Vec<usize>) {
    let n = capacities.len();
    let cap_sum: f64 = capacities.iter().map(|&c| c as f64).sum::<f64>().max(1.0);
    let mut cur = vec![0usize; n];
    let mut owner_of_pos = Vec::with_capacity(total);
    let mut local_off_of_pos = Vec::with_capacity(total);

    for pos in 0..total {
        let target_total = (pos + 1) as f64;
        let mut best_w = 0usize;
        let mut best_deficit = f64::NEG_INFINITY;
        for (w, &cap) in capacities.iter().enumerate() {
            if cur[w] >= cap {
                continue;
            }
            let target = target_total * (cap as f64 / cap_sum);
            let deficit = target - (cur[w] as f64);
            if deficit > best_deficit {
                best_deficit = deficit;
                best_w = w;
            }
        }
        let off = cur[best_w];
        cur[best_w] += 1;
        owner_of_pos.push(best_w);
        local_off_of_pos.push(off);
    }

    (owner_of_pos, local_off_of_pos)
}
