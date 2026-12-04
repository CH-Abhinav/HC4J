struct KvAppendParams {
    params0: vec4<u32>,
    params1: vec4<u32>,
}

@group(0) @binding(0) var<storage, read_write> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> cache: array<f32>;
@group(0) @binding(2) var<uniform> p: KvAppendParams;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let tid = gid.x + gid.y * (nwg.x * 256u);
    let num_kv_heads = p.params0.x;
    let max_shard_tokens = p.params0.y;
    let head_dim = p.params0.z;
    let pos_offset = p.params1.x;
    let total_elems = p.params1.y;

    if (tid >= total_elems || num_kv_heads == 0u || max_shard_tokens == 0u || head_dim == 0u) {
        return;
    }

    let d = tid % head_dim;
    let tmp = tid / head_dim;
    let h = tmp % num_kv_heads;
    let s = tmp / num_kv_heads;
    let dst = (h * max_shard_tokens + (pos_offset + s)) * head_dim + d;
    cache[dst] = src[tid];
}
