use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

fn compile_wgsl_str_to_spv_caps(
    label: &str,
    wgsl_source: &str,
    out_path: &Path,
    caps: naga::valid::Capabilities,
) {
    let module = naga::front::wgsl::parse_str(wgsl_source)
        .unwrap_or_else(|e| panic!("Failed to parse {label}: {e}"));

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        caps,
    );
    let module_info = validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("Failed to validate {label}: {e}"));

    let options = naga::back::spv::Options {
        lang_version: (1, 2),
        ..Default::default()
    };

    let spv = naga::back::spv::write_vec(&module, &module_info, &options, None)
        .unwrap_or_else(|e| panic!("Failed to generate SPIR-V from {label}: {e}"));

    let spv_bytes: &[u8] = bytemuck::cast_slice(&spv);
    fs::write(out_path, spv_bytes)
        .unwrap_or_else(|e| panic!("Failed to write {}: {e}", out_path.display()));
}

fn compile_wgsl_str_to_spv(label: &str, wgsl_source: &str, out_path: &Path) {
    compile_wgsl_str_to_spv_caps(label, wgsl_source, out_path, naga::valid::Capabilities::all());
}

fn compile_wgsl_to_spv(src_path: &str, out_path: &Path) {
    println!("cargo:rerun-if-changed={src_path}");
    let wgsl_source = fs::read_to_string(src_path)
        .unwrap_or_else(|e| panic!("Failed to read {src_path}: {e}"));
    compile_wgsl_str_to_spv(src_path, &wgsl_source, out_path);
}

fn compile_portable_wgsl_to_spv(src_path: &str, out_path: &Path) {
    println!("cargo:rerun-if-changed={src_path}");
    let wgsl_source = fs::read_to_string(src_path)
        .unwrap_or_else(|e| panic!("Failed to read {src_path}: {e}"));
    compile_wgsl_str_to_spv_caps(
        src_path,
        &wgsl_source,
        out_path,
        naga::valid::Capabilities::empty(),
    );
}

fn generate_register_gemm_bias_act_wgsl(bm: u32, bn: u32, bk: u32, tm: u32, tn: u32) -> String {
    let tnv = tn / 4;
    let tx_count = bn / tn;
    let ty_count = bm / tm;
    let threads = tx_count * ty_count;
    let a_stride = bm + 1;
    let bs_row = bn / 4;
    let a_loads = (bm * bk / 4) / threads;
    let b_loads = (bk * bn / 4) / threads;
    let group_span = bn / tnv;

    let mut s = String::new();
    let _ = writeln!(
        s,
        r#"struct GemmParams {{
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
}}

@group(0) @binding(0) var<storage, read_write> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> b: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> bias: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> c: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> params: GemmParams;

var<workgroup> As: array<f32, {as_len}>;
var<workgroup> Bs: array<vec4<f32>, {bs_len}>;

fn apply_act_vec4(x: vec4<f32>, act_code: u32) -> vec4<f32> {{
    if (act_code == 1u) {{
        let cubic = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        let inner = clamp(cubic, vec4<f32>(-10.0), vec4<f32>(10.0));
        return 0.5 * x * (vec4<f32>(1.0) + tanh(inner));
    }} else if (act_code == 2u) {{
        let e = exp(-abs(x));
        let num = select(e, vec4<f32>(1.0), x >= vec4<f32>(0.0));
        return x * num / (vec4<f32>(1.0) + e);
    }} else if (act_code == 3u) {{
        return max(x, vec4<f32>(0.0));
    }}
    return x;
}}

@compute @workgroup_size({tx_count}, {ty_count}, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{"#,
        as_len = bk * a_stride,
        bs_len = bk * bs_row
    );
    let _ = writeln!(s, "    let M = params.m; let N = params.n; let K = params.k;");
    let _ = writeln!(s, "    let row0 = (wid.y + wid.z * nwg.y) * {bm}u;");
    let _ = writeln!(s, "    let col0 = wid.x * {bn}u;");
    let _ = writeln!(s, "    let tx = lid.x; let ty = lid.y;");
    let _ = writeln!(s, "    let li = ty * {tx_count}u + tx;");
    let _ = writeln!(s, "    var acc: array<vec4<f32>, {}>;", tm * tnv);
    let _ = writeln!(s, "    let tiles = (K + {}u) / {bk}u;", bk - 1);
    let _ = writeln!(s, "    for (var t = 0u; t < tiles; t = t + 1u) {{");
    let _ = writeln!(s, "        let k0 = t * {bk}u;");

    for slot in 0..a_loads {
        let _ = writeln!(s, "        {{");
        let _ = writeln!(s, "            let idx = li + {}u;", slot * threads);
        let _ = writeln!(s, "            let r = idx / {}u; let kq = idx % {}u;", bk / 4, bk / 4);
        let _ = writeln!(s, "            let gr = row0 + r; let gk = k0 + kq * 4u;");
        let _ = writeln!(s, "            var v = vec4<f32>(0.0);");
        let _ = writeln!(s, "            if (gr < M && gk < K) {{ v = a[(gr * K + gk) / 4u]; }}");
        let _ = writeln!(s, "            let a0 = kq * {}u + r;", 4 * a_stride);
        for (q, comp) in ["x", "y", "z", "w"].iter().enumerate() {
            let _ = writeln!(s, "            As[a0 + {}u] = v.{comp};", q as u32 * a_stride);
        }
        let _ = writeln!(s, "        }}");
    }

    for slot in 0..b_loads {
        let _ = writeln!(s, "        {{");
        let _ = writeln!(s, "            let idx = li + {}u;", slot * threads);
        let _ = writeln!(s, "            let kr = idx / {bs_row}u; let cq = idx % {bs_row}u;");
        let _ = writeln!(s, "            let gk = k0 + kr; let gc = col0 + cq * 4u;");
        let _ = writeln!(s, "            var v = vec4<f32>(0.0);");
        let _ = writeln!(s, "            if (gk < K && gc < N) {{ v = b[(gk * N + gc) / 4u]; }}");
        let _ = writeln!(s, "            Bs[kr * {bs_row}u + cq] = v;");
        let _ = writeln!(s, "        }}");
    }
    let _ = writeln!(s, "        workgroupBarrier();");

    for kk in 0..bk {
        let _ = writeln!(s, "        {{");
        for i in 0..tm {
            let _ = writeln!(s, "            let a{i} = vec4<f32>(As[{}u + ty * {tm}u]);", kk * a_stride + i);
        }
        for j in 0..tnv {
            let _ = writeln!(s, "            let b{j} = Bs[{}u + tx];", kk * bs_row + j * (group_span / 4));
        }
        for i in 0..tm {
            for j in 0..tnv {
                let slot = i * tnv + j;
                let _ = writeln!(s, "            acc[{slot}] = fma(a{i}, b{j}, acc[{slot}]);");
            }
        }
        let _ = writeln!(s, "        }}");
    }
    let _ = writeln!(s, "        workgroupBarrier();");
    let _ = writeln!(s, "    }}");

    let _ = writeln!(s, "    let has_bias = (params.flags & 1u) != 0u;");
    let _ = writeln!(s, "    let act = (params.flags >> 1u) & 3u;");
    for i in 0..tm {
        for j in 0..tnv {
            let slot = i * tnv + j;
            let _ = writeln!(s, "    {{");
            let _ = writeln!(s, "        let r = row0 + ty * {tm}u + {i}u;");
            let _ = writeln!(s, "        let col = col0 + {}u + tx * 4u;", j * group_span);
            let _ = writeln!(s, "        if (r < M && col < N) {{");
            let _ = writeln!(s, "            var v = acc[{slot}];");
            let _ = writeln!(s, "            if (has_bias) {{ v = v + bias[col / 4u]; }}");
            let _ = writeln!(s, "            c[(r * N + col) / 4u] = apply_act_vec4(v, act);");
            let _ = writeln!(s, "        }}");
            let _ = writeln!(s, "    }}");
        }
    }
    let _ = writeln!(s, "}}");
    s
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    compile_wgsl_to_spv("src/collective/vulkan/reduce.wgsl", &out_dir.join("collective_reduce.spv"));
    compile_wgsl_to_spv("src/collective/vulkan/bench_fma.wgsl", &out_dir.join("collective_bench_fma.spv"));
    compile_wgsl_to_spv("src/collective/vulkan/bench_vram_bw.wgsl", &out_dir.join("collective_bench_vram_bw.spv"));
    compile_wgsl_to_spv("src/collective/vulkan/gemm_bias_act.wgsl", &out_dir.join("collective_gemm_bias_act.spv"));
    compile_wgsl_str_to_spv(
        "collective_gemm_bias_act_reg64",
        &generate_register_gemm_bias_act_wgsl(64, 64, 16, 4, 4),
        &out_dir.join("collective_gemm_bias_act_reg64.spv"),
    );
    compile_wgsl_str_to_spv(
        "collective_gemm_bias_act_reg128",
        &generate_register_gemm_bias_act_wgsl(128, 128, 16, 8, 8),
        &out_dir.join("collective_gemm_bias_act_reg128.spv"),
    );
    compile_portable_wgsl_to_spv("src/collective/vulkan/split_kv_attn.wgsl", &out_dir.join("collective_split_kv_attn.spv"));
    compile_wgsl_to_spv("src/collective/vulkan/elem_mul.wgsl", &out_dir.join("collective_elem_mul.spv"));
    compile_portable_wgsl_to_spv("src/collective/vulkan/kv_append.wgsl", &out_dir.join("collective_kv_append.spv"));
    compile_portable_wgsl_to_spv("src/collective/vulkan/gated_act_mul.wgsl", &out_dir.join("collective_gated_act_mul.spv"));
    compile_portable_wgsl_to_spv("src/collective/vulkan/linear_trans_b.wgsl", &out_dir.join("collective_linear_trans_b.spv"));
}
