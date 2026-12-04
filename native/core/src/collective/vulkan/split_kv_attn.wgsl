struct SplitKvParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    local_tokens: u32,
    scale_bits: u32,
    cache_stride_tokens: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read_write> q: array<f32>;
@group(0) @binding(1) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(2) var<storage, read_write> v_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_o: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_stats: array<f32>;
@group(0) @binding(5) var<uniform> params: SplitKvParams;

var<workgroup> sq: array<f32, 256>;
var<workgroup> sm: array<f32, 256>;
var<workgroup> sl: array<f32, 256>;
var<workgroup> weights: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let h = wid.x;
    let tid = lid.x;

    if (params.num_heads == 0u || params.num_kv_heads == 0u || params.head_dim == 0u || h >= params.num_heads) {
        return;
    }

    if (params.local_tokens == 0u) {
        if (tid == 0u) {
            out_stats[2u * h] = -3.4028235e38;
            out_stats[2u * h + 1u] = 0.0;
        }
        let num_d_tiles = (params.head_dim + 255u) >> 8u;
        for (var d_tile: u32 = 0u; d_tile < num_d_tiles; d_tile = d_tile + 1u) {
            let d = d_tile * 256u + tid;
            if (d < params.head_dim) {
                out_o[h * params.head_dim + d] = 0.0;
            }
        }
        return;
    }

    let stride_tokens = select(params.local_tokens, params.cache_stride_tokens, params.cache_stride_tokens != 0u);
    let group_size = params.num_heads / params.num_kv_heads;
    let kv_h = h / group_size;
    let scale = bitcast<f32>(params.scale_bits);
    let q_base = h * params.head_dim;

    if (params.head_dim <= 256u && tid < params.head_dim) {
        sq[tid] = q[q_base + tid];
    }
    workgroupBarrier();

    // Single-pass online softmax (FlashDecoding): reads k_cache once and emits (out_o, [m_h, l_h]).
    var m_running: f32 = -3.4028235e38;
    var l_running: f32 = 0.0;
    var acc_v: f32 = 0.0;
    let kv_head_base = kv_h * stride_tokens * params.head_dim;

    for (var t0: u32 = 0u; t0 < params.local_tokens; t0 = t0 + 256u) {
        let t = t0 + tid;
        var score: f32 = -3.4028235e38;
        if (t < params.local_tokens) {
            let k_off = kv_head_base + t * params.head_dim;
            var dot_val: f32 = 0.0;
            if (params.head_dim <= 256u) {
                for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
                    dot_val = fma(sq[d], k_cache[k_off + d], dot_val);
                }
            } else {
                for (var d: u32 = 0u; d < params.head_dim; d = d + 1u) {
                    dot_val = fma(q[q_base + d], k_cache[k_off + d], dot_val);
                }
            }
            score = dot_val * scale;
        }

        weights[tid] = score;
        sm[tid] = score;
        workgroupBarrier();

        for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                sm[tid] = max(sm[tid], sm[tid + stride]);
            }
            workgroupBarrier();
        }
        let m_tile = sm[0];
        let m_new = select(m_tile, max(m_running, m_tile), t0 > 0u);
        let alpha = select(0.0, exp(m_running - m_new), t0 > 0u);

        let w = select(0.0, exp(weights[tid] - m_new), t < params.local_tokens);
        weights[tid] = w;
        sl[tid] = w;
        workgroupBarrier();

        for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                sl[tid] = sl[tid] + sl[tid + stride];
            }
            workgroupBarrier();
        }
        let l_tile = sl[0];
        l_running = l_running * alpha + l_tile;
        m_running = m_new;

        let tile_len = min(256u, params.local_tokens - t0);
        if (params.head_dim <= 256u) {
            acc_v = acc_v * alpha;
            if (tid < params.head_dim) {
                let v_col_base = kv_head_base + t0 * params.head_dim + tid;
                for (var j: u32 = 0u; j < tile_len; j = j + 1u) {
                    acc_v = fma(weights[j], v_cache[v_col_base + j * params.head_dim], acc_v);
                }
            }
        } else {
            for (var d: u32 = tid; d < params.head_dim; d = d + 256u) {
                var acc = select(0.0, out_o[q_base + d] * alpha, t0 > 0u);
                let v_col_base = kv_head_base + t0 * params.head_dim + d;
                for (var j: u32 = 0u; j < tile_len; j = j + 1u) {
                    acc = fma(weights[j], v_cache[v_col_base + j * params.head_dim], acc);
                }
                out_o[q_base + d] = acc;
            }
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        out_stats[2u * h] = m_running;
        out_stats[2u * h + 1u] = l_running;
    }

    let inv_l = 1.0 / max(l_running, 1e-30);
    if (params.head_dim <= 256u) {
        if (tid < params.head_dim) {
            out_o[q_base + tid] = acc_v * inv_l;
        }
    } else {
        for (var d: u32 = tid; d < params.head_dim; d = d + 256u) {
            out_o[q_base + d] = out_o[q_base + d] * inv_l;
        }
    }
}
