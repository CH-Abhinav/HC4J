struct GatedActParams {
    count: u32,
    use_geglu: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read_write> gate: array<f32>;
@group(0) @binding(1) var<storage, read_write> up: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: GatedActParams;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * (nwg.x * 256u);
    if (idx >= params.count) {
        return;
    }
    let g = gate[idx];
    let u = up[idx];
    var act: f32;
    if (params.use_geglu == 0u) {
        let e = exp(-abs(g));
        let num = select(e, 1.0, g >= 0.0);
        act = g * num / (1.0 + e);
    } else {
        let cubic = 0.7978845608028654 * (g + 0.044715 * g * g * g);
        let inner = clamp(cubic, -10.0, 10.0);
        act = 0.5 * g * (1.0 + tanh(inner));
    }
    out[idx] = act * u;
}
