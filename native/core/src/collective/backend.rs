use crate::engine::error::{Hc4jError, Hc4jResult};

/// Returns required raw byte size for `W[n, k]` in `weight_format`
/// (`0 = F32, 1 = F16, 2 = Q4_0, 3 = Q8_0, 4 = Q4_K, 5 = Q6_K`).
pub(crate) fn linear_trans_b_weight_bytes(n: u32, k: u32, weight_format: u32) -> Hc4jResult<u64> {
    if n == 0 || k == 0 {
        return Err(Hc4jError::InvalidParam("linear_transposed_b requires positive m, n, k"));
    }
    let total = u64::from(n)
        .checked_mul(u64::from(k))
        .ok_or(Hc4jError::InvalidParam("weight element count overflows u64"))?;
    match weight_format {
        0 => total.checked_mul(4).ok_or(Hc4jError::InvalidParam("F32 weight bytes overflow")),
        1 => {
            if !k.is_multiple_of(2) {
                return Err(Hc4jError::InvalidParam("F16 weight requires even k"));
            }
            total.checked_mul(2).ok_or(Hc4jError::InvalidParam("F16 weight bytes overflow"))
        }
        2 => {
            if !k.is_multiple_of(32) {
                return Err(Hc4jError::InvalidParam("Q4_0 weight requires k divisible by 32"));
            }
            (total / 32).checked_mul(18).ok_or(Hc4jError::InvalidParam("Q4_0 weight bytes overflow"))
        }
        3 => {
            if !k.is_multiple_of(32) {
                return Err(Hc4jError::InvalidParam("Q8_0 weight requires k divisible by 32"));
            }
            (total / 32).checked_mul(34).ok_or(Hc4jError::InvalidParam("Q8_0 weight bytes overflow"))
        }
        4 => {
            if !k.is_multiple_of(256) {
                return Err(Hc4jError::InvalidParam("Q4_K weight requires k divisible by 256"));
            }
            (total / 256).checked_mul(144).ok_or(Hc4jError::InvalidParam("Q4_K weight bytes overflow"))
        }
        5 => {
            if !k.is_multiple_of(256) {
                return Err(Hc4jError::InvalidParam("Q6_K weight requires k divisible by 256"));
            }
            (total / 256).checked_mul(210).ok_or(Hc4jError::InvalidParam("Q6_K weight bytes overflow"))
        }
        _ => Err(Hc4jError::InvalidParam("unknown linear_transposed_b weight_format")),
    }
}

/// Folds `total_groups` into `(gx, gy, 1)` where neither axis exceeds `max_dim`.
pub(crate) fn fold_groups_2d(total_groups: u32, max_dim: u32) -> Hc4jResult<(u32, u32, u32)> {
    let lim = max_dim.max(1);
    let g = total_groups.max(1);
    if g <= lim {
        return Ok((g, 1, 1));
    }
    let gy = g.div_ceil(lim);
    if gy > lim {
        return Err(Hc4jError::Unsupported("collective dispatch exceeds 2-D workgroup limit"));
    }
    Ok((g.div_ceil(gy), gy, 1))
}

// ============================================================================
// Transport constants matching Java hc4j.collective.Transport
// ============================================================================

pub const TRANSPORT_HOST_STAGED: u32 = 0;
pub const TRANSPORT_PEER_TO_PEER: u32 = 1;
pub const TRANSPORT_HOST_SHARED_DMA: u32 = 2; // Reserved for Step 3B Windows Tier 1.5

/// How a directed rank-to-rank hop moves its bytes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Transport {
    HostStaged,
    PeerToPeer,
    HostSharedDma,
}

impl Transport {
    pub fn code(self) -> u32 {
        match self {
            Transport::HostStaged => TRANSPORT_HOST_STAGED,
            Transport::PeerToPeer => TRANSPORT_PEER_TO_PEER,
            Transport::HostSharedDma => TRANSPORT_HOST_SHARED_DMA,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Transport::HostStaged => "HOST_STAGED",
            Transport::PeerToPeer => "PEER_TO_PEER",
            Transport::HostSharedDma => "HOST_SHARED_DMA",
        }
    }
}

// ============================================================================
// LinkInfo matching the exact 32-byte C-ABI Link layout
// ============================================================================

/// One directed edge of the topology graph (exact 32-byte C-ABI layout).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LinkInfo {
    pub src_rank: u32,
    pub dst_rank: u32,
    /// Measured throughput of the hop, in GB/s.
    pub bandwidth_gbps: f64,
    /// [`Transport::code`] / `TRANSPORT_*`.
    pub transport: u32,
    /// 1 when both ranks sit on the same physical adapter (loopback), so the
    /// figure is an intra-GPU copy rather than a link between two devices.
    pub loopback: u32,
    /// Measured fixed ping latency of the hop, in microseconds.
    pub latency_us: f64,
}

pub type Link = LinkInfo;

/// Above this, a link is reported as fast enough to treat as peer-class.
pub const PEER_CLASS_GBPS: f64 = 8.0;

/// Whether a measured hop reaches peer-class bandwidth.
pub fn is_peer_class(gbps: f64) -> bool {
    gbps >= PEER_CLASS_GBPS
}

// ============================================================================
// DeviceProfileC matching the exact 40-byte C-ABI DeviceProfile layout
// ============================================================================

/// Hardware profile of a single GPU rank (exact 40-byte C-ABI layout).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceProfileC {
    pub rank: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: u32, // 0=Other, 1=Integrated, 2=Discrete, 3=Virtual, 4=Cpu
    pub vram_bytes: u64,
    pub compute_gflops: f64,
    pub vram_bandwidth_gbps: f64,
}

pub type DeviceProfileInfo = DeviceProfileC;

// ============================================================================
// CollectiveBackend trait
// ============================================================================

/// Backend-agnostic abstraction for multi-GPU collective communications.
pub trait CollectiveBackend: Send + Sync {
    #[allow(dead_code)]
    fn backend_name(&self) -> &'static str;
    fn ranks(&self) -> usize;
    fn device_name(&self, rank: usize) -> Hc4jResult<String>;
    fn links(&self) -> &[LinkInfo];
    fn alloc(&self, rank: usize, elements: u64) -> Hc4jResult<u64>;
    fn alloc_bytes(&self, rank: usize, byte_len: u64) -> Hc4jResult<u64>;
    fn free(&self, buffer_id: u64) -> Hc4jResult<()>;
    fn write(&self, buffer_id: u64, data: &[f32]) -> Hc4jResult<()>;
    fn write_bytes(&self, buffer_id: u64, data: &[u8]) -> Hc4jResult<()>;
    fn read(&self, buffer_id: u64, out: &mut [f32]) -> Hc4jResult<()>;
    fn allreduce_sum(&self, buffers: &[u64]) -> Hc4jResult<()>;

    // Step 4C-2: Multi-GPU Execution Bridge
    fn allreduce_sum_subset(&self, buffers: &[u64]) -> Hc4jResult<()>;

    #[allow(clippy::too_many_arguments)]
    fn gemm_bias_act(
        &self,
        rank: usize,
        buf_a: u64,
        buf_b: u64,
        buf_bias: u64, // 0 = no bias
        buf_c: u64,
        m: u32,
        n: u32,
        k: u32,
        flags: u32,
    ) -> Hc4jResult<()>;

    #[allow(clippy::too_many_arguments)]
    fn split_kv_attn(
        &self,
        rank: usize,
        buf_q: u64,
        buf_k: u64,
        buf_v: u64,
        buf_out_o: u64,
        buf_out_stats: u64,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        local_tokens: u32,
        scale: f32,
    ) -> Hc4jResult<()> {
        self.split_kv_attn_strided(
            rank,
            buf_q,
            buf_k,
            buf_v,
            buf_out_o,
            buf_out_stats,
            num_heads,
            num_kv_heads,
            head_dim,
            local_tokens,
            local_tokens,
            scale,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn split_kv_attn_strided(
        &self,
        rank: usize,
        buf_q: u64,
        buf_k: u64,
        buf_v: u64,
        buf_out_o: u64,
        buf_out_stats: u64,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        local_tokens: u32,
        cache_stride_tokens: u32,
        scale: f32,
    ) -> Hc4jResult<()>;

    #[allow(clippy::too_many_arguments)]
    fn kv_append_f32(
        &self,
        rank: usize,
        buf_src: u64,
        buf_cache: u64,
        num_kv_heads: u32,
        max_shard_tokens: u32,
        head_dim: u32,
        seq_len: u32,
        pos_offset: u32,
    ) -> Hc4jResult<()>;

    #[allow(clippy::too_many_arguments)]
    fn linear_transposed_b(
        &self,
        rank: usize,
        buf_a: u64,
        buf_w: u64,
        buf_c: u64,
        m: u32,
        n: u32,
        k: u32,
        weight_format: u32,
    ) -> Hc4jResult<()>;

    fn gated_act_mul(
        &self,
        rank: usize,
        buf_gate: u64,
        buf_up: u64,
        buf_out: u64,
        len: u32,
        use_geglu: bool,
    ) -> Hc4jResult<()>;

    fn elem_mul(
        &self,
        rank: usize,
        buf_a: u64,
        buf_b: u64,
        buf_out: u64,
        count: u32,
    ) -> Hc4jResult<()>;

    // Step 3D: Profiling, Ring Order & Islands
    fn device_profiles(&self) -> &[DeviceProfileC];
    fn ring_order(&self) -> &[u32];
    fn islands(&self) -> &[super::planner::IslandInfo];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_link_info_c_abi_layout_size() {
        assert_eq!(std::mem::size_of::<LinkInfo>(), 32);
        assert_eq!(std::mem::size_of::<DeviceProfileC>(), 40);
    }
}
