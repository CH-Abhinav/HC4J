//! `hc4x bench` — Single-GPU + Multi-GPU benchmarks, optional LLM tok/s,
//! JSON export, and copy-paste `HARDWARE.md` Markdown row generator.

use std::time::Instant;

use hc4rs::{
    Collective, DType, Engine, HostCpuProfile, Linalg, Optimizer, QuantType, QuantizedTensor, SplitKvSpec, Tensor,
    TRANSPORT_HOST_SHARED_DMA, TRANSPORT_PEER_TO_PEER, WorkloadSpec,
};
use hc4x_llm::{GenerationConfig, Model, SamplerConfig, escape_json_str};

use crate::args::BenchArgs;
use crate::cmd_info::{FEATURE_SHADER_F16, FEATURE_SUBGROUPS, backend_name, device_type_name, os_arch_label, probe_engine_snapshot};
use crate::hf;

#[derive(Clone, Debug)]
pub struct BenchReport {
    pub adapter: String,
    pub device_type: String,
    pub backend: String,
    pub os_arch: String,
    pub subgroups: bool,
    pub shader_f16: bool,
    pub quick: bool,
    pub fp32_gemm_dim: usize,
    pub fp32_gemm_ms: f64,
    pub fp32_gemm_tflops: f64,
    pub gemv_dim: usize,
    pub f16_gemv_ms: f64,
    pub f16_gemv_gbps: f64,
    pub q8_0_gemv_ms: f64,
    pub q8_0_gemv_gbps: f64,
    pub q8_0_speedup: f64,
    pub q4_k_gemv_ms: f64,
    pub q4_k_gemv_gbps: f64,
    pub q4_k_speedup: f64,
    pub collective_ranks: u32,
    pub collective_transport: Option<String>,
    pub collective_link_gbps: Option<f64>,
    pub collective_latency_us: Option<f64>,
    pub allreduce_mib: usize,
    pub allreduce_busbw_gbps: Option<f64>,
    pub hetero_plan_regime: Option<String>,
    pub model_label: Option<String>,
    pub model_prefill_tok_s: Option<f64>,
    pub model_decode_tok_s: Option<f64>,
    pub model_vram_mib: Option<u64>,
}

impl BenchReport {
    pub fn to_markdown_row(&self) -> String {
        let coll_col = match (&self.collective_transport, self.collective_link_gbps, self.allreduce_busbw_gbps) {
            (Some(tr), Some(bw), Some(bus)) => format!("{tr} {bw:.1} GB/s (BusBW {bus:.1} GB/s)"),
            (Some(tr), Some(bw), None) => format!("{tr} {bw:.1} GB/s"),
            _ => "—".to_owned(),
        };
        let model_col = match (self.model_prefill_tok_s, self.model_decode_tok_s) {
            (Some(p), Some(d)) => format!("{p:.1} / {d:.1} tok/s"),
            _ => "—".to_owned(),
        };
        format!(
            "| {} | {} | {} | {:.2} TF | {:.1} GB/s | {:.1} GB/s ({:.2}x) | {} | {} |",
            self.adapter,
            self.backend,
            self.os_arch,
            self.fp32_gemm_tflops,
            self.f16_gemv_gbps,
            self.q4_k_gemv_gbps,
            self.q4_k_speedup,
            coll_col,
            model_col
        )
    }

    pub fn to_json_string(&self) -> String {
        let opt_f64 = |v: Option<f64>| match v {
            Some(x) => format!("{x:.4}"),
            None => "null".to_owned(),
        };
        let opt_u64 = |v: Option<u64>| match v {
            Some(x) => x.to_string(),
            None => "null".to_owned(),
        };
        let opt_str = |v: &Option<String>| match v {
            Some(s) => escape_json_str(s),
            None => "null".to_owned(),
        };

        format!(
            "{{\
             \"adapter\":{},\"device_type\":{},\"backend\":{},\"os_arch\":{},\
             \"subgroups\":{},\"shader_f16\":{},\"quick\":{},\
             \"fp32_gemm\":{{\"dim\":{},\"ms\":{:.3},\"tflops\":{:.4}}},\
             \"gemv_f16\":{{\"dim\":{},\"ms\":{:.3},\"gbps\":{:.2}}},\
             \"gemv_q8_0\":{{\"dim\":{},\"ms\":{:.3},\"gbps\":{:.2},\"speedup_vs_f16\":{:.2}}},\
             \"gemv_q4_k\":{{\"dim\":{},\"ms\":{:.3},\"gbps\":{:.2},\"speedup_vs_f16\":{:.2}}},\
             \"collective\":{{\"ranks\":{},\"transport\":{},\"link_gbps\":{},\"latency_us\":{},\"allreduce_mib\":{},\"allreduce_busbw_gbps\":{},\"hetero_regime\":{}}},\
             \"model\":{{\"name\":{},\"prefill_tok_s\":{},\"decode_tok_s\":{},\"vram_mib\":{}}},\
             \"markdown_row\":{}\
             }}",
            escape_json_str(&self.adapter),
            escape_json_str(&self.device_type),
            escape_json_str(&self.backend),
            escape_json_str(&self.os_arch),
            self.subgroups,
            self.shader_f16,
            self.quick,
            self.fp32_gemm_dim,
            self.fp32_gemm_ms,
            self.fp32_gemm_tflops,
            self.gemv_dim,
            self.f16_gemv_ms,
            self.f16_gemv_gbps,
            self.gemv_dim,
            self.q8_0_gemv_ms,
            self.q8_0_gemv_gbps,
            self.q8_0_speedup,
            self.gemv_dim,
            self.q4_k_gemv_ms,
            self.q4_k_gemv_gbps,
            self.q4_k_speedup,
            self.collective_ranks,
            opt_str(&self.collective_transport),
            opt_f64(self.collective_link_gbps),
            opt_f64(self.collective_latency_us),
            self.allreduce_mib,
            opt_f64(self.allreduce_busbw_gbps),
            opt_str(&self.hetero_plan_regime),
            opt_str(&self.model_label),
            opt_f64(self.model_prefill_tok_s),
            opt_f64(self.model_decode_tok_s),
            opt_u64(self.model_vram_mib),
            escape_json_str(&self.to_markdown_row())
        )
    }
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    if samples.len().is_multiple_of(2) && !samples.is_empty() {
        0.5 * (samples[mid - 1] + samples[mid])
    } else {
        samples.get(mid).copied().unwrap_or(0.0)
    }
}

fn transport_name(code: u32) -> &'static str {
    match code {
        TRANSPORT_PEER_TO_PEER => "PEER_TO_PEER",
        TRANSPORT_HOST_SHARED_DMA => "HOST_SHARED_DMA",
        _ => "HOST_STAGED",
    }
}

fn bench_op(engine: &Engine, iters: usize, mut op: impl FnMut() -> Result<(), String>) -> Result<f64, String> {
    // 3 warm-up dispatches so discrete GPUs ramp up to peak P0 clocks before timing.
    for _ in 0..3 {
        op()?;
    }
    engine
        .synchronize()
        .map_err(|e| format!("GPU sync failed during warmup: {e:?}"))?;

    let mut timings = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        op()?;
        engine
            .synchronize()
            .map_err(|e| format!("GPU sync failed during bench: {e:?}"))?;
        timings.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(median_ms(&mut timings))
}

fn bench_batched_gemv<T>(
    engine: &Engine,
    iters: usize,
    batch_dispatches: usize,
    mut op: impl FnMut() -> Result<T, String>,
) -> Result<f64, String> {
    let n = batch_dispatches.max(1);
    // 2 full batched warm-ups before measuring sustained memory bandwidth.
    for _ in 0..2 {
        let mut warm = Vec::with_capacity(n);
        {
            let _batch = engine
                .open_batch()
                .map_err(|e| format!("open_batch failed during GEMV warmup: {e:?}"))?;
            for _ in 0..n {
                warm.push(op()?);
            }
        }
        engine
            .synchronize()
            .map_err(|e| format!("GPU sync failed during GEMV warmup: {e:?}"))?;
    }

    let mut timings = Vec::with_capacity(iters);
    for _ in 0..iters {
        let mut kept = Vec::with_capacity(n);
        let t0 = Instant::now();
        {
            let _batch = engine
                .open_batch()
                .map_err(|e| format!("open_batch failed during GEMV bench: {e:?}"))?;
            for _ in 0..n {
                kept.push(op()?);
            }
        }
        engine
            .synchronize()
            .map_err(|e| format!("GPU sync failed during GEMV bench: {e:?}"))?;
        timings.push(t0.elapsed().as_secs_f64() * 1000.0 / (n as f64));
    }
    Ok(median_ms(&mut timings))
}

pub fn run_bench(args: &BenchArgs) -> Result<BenchReport, String> {
    let engine = Engine::init().map_err(|e| format!("GPU engine init failed: {e:?}"))?;
    let (adapter, stats, _) = probe_engine_snapshot()?;

    let gemm_dim = if args.quick { 512 } else { 2048 };
    let gemv_dim = if args.quick { 1024 } else { 4096 };
    let gemm_iters = if args.quick { 2 } else { 3 };
    let gemv_iters = if args.quick { 3 } else { 5 };

    // 1. FP32 GEMM
    let a_gemm = Tensor::zeros(&[gemm_dim, gemm_dim], DType::F32)
        .map_err(|e| format!("alloc gemm A failed: {e:?}"))?;
    let b_gemm = Tensor::zeros(&[gemm_dim, gemm_dim], DType::F32)
        .map_err(|e| format!("alloc gemm B failed: {e:?}"))?;
    let fp32_gemm_ms = bench_op(&engine, gemm_iters, || {
        let _ = Linalg::matmul(&a_gemm, &b_gemm).map_err(|e| format!("FP32 GEMM failed: {e:?}"))?;
        Ok(())
    })?;
    drop(a_gemm);
    drop(b_gemm);
    let fp32_gemm_tflops =
        (2.0 * (gemm_dim as f64).powi(3)) / ((fp32_gemm_ms * 1e-3) * 1e12);

    // 2. Decode GEMV (F16, Q8_0, Q4_K) — batched (16x) to measure sustained GPU bandwidth
    const GEMV_BATCH: usize = 16;
    let x_vec = Tensor::zeros(&[1, gemv_dim], DType::F32)
        .map_err(|e| format!("alloc gemv X failed: {e:?}"))?;
    let w_f16 = Tensor::zeros(&[gemv_dim, gemv_dim], DType::F16)
        .map_err(|e| format!("alloc gemv F16 failed: {e:?}"))?;
    let f16_gemv_ms = bench_batched_gemv(&engine, gemv_iters, GEMV_BATCH, || {
        Linalg::matmul_transposed_b(&x_vec, &w_f16).map_err(|e| format!("F16 GEMV failed: {e:?}"))
    })?;
    drop(w_f16);
    let f16_bytes = (gemv_dim as f64) * (gemv_dim as f64) * 2.0;
    let f16_gemv_gbps = f16_bytes / ((f16_gemv_ms * 1e-3) * 1e9);

    let q8_bytes_len = QuantType::Q8_0
        .byte_size_for_elements((gemv_dim * gemv_dim) as u64)
        .map_err(|e| format!("Q8_0 size err: {e:?}"))? as usize;
    let q8_raw = vec![0u8; q8_bytes_len];
    let w_q8 = QuantizedTensor::from_bytes(&q8_raw, QuantType::Q8_0, &[gemv_dim, gemv_dim])
        .map_err(|e| format!("Q8_0 upload failed: {e:?}"))?;
    let q8_0_gemv_ms = bench_batched_gemv(&engine, gemv_iters, GEMV_BATCH, || {
        Linalg::matmul_quantized(&x_vec, &w_q8).map_err(|e| format!("Q8_0 GEMV failed: {e:?}"))
    })?;
    let q8_0_gemv_gbps = (q8_bytes_len as f64) / ((q8_0_gemv_ms * 1e-3) * 1e9);
    let q8_0_speedup = if q8_0_gemv_ms > 0.0 { f16_gemv_ms / q8_0_gemv_ms } else { 0.0 };
    drop(w_q8);

    let q4k_bytes_len = QuantType::Q4_K
        .byte_size_for_elements((gemv_dim * gemv_dim) as u64)
        .map_err(|e| format!("Q4_K size err: {e:?}"))? as usize;
    let q4k_raw = vec![0u8; q4k_bytes_len];
    let w_q4k = QuantizedTensor::from_bytes(&q4k_raw, QuantType::Q4_K, &[gemv_dim, gemv_dim])
        .map_err(|e| format!("Q4_K upload failed: {e:?}"))?;
    let q4_k_gemv_ms = bench_batched_gemv(&engine, gemv_iters, GEMV_BATCH, || {
        Linalg::matmul_quantized(&x_vec, &w_q4k).map_err(|e| format!("Q4_K GEMV failed: {e:?}"))
    })?;
    let q4_k_gemv_gbps = (q4k_bytes_len as f64) / ((q4_k_gemv_ms * 1e-3) * 1e9);
    let q4_k_speedup = if q4_k_gemv_ms > 0.0 { f16_gemv_ms / q4_k_gemv_ms } else { 0.0 };
    drop(w_q4k);
    drop(x_vec);

    // 3. Multi-GPU Collective Probe + AllReduce BusBW
    let req_ranks = args.ranks.unwrap_or(2).max(1);
    let allreduce_mib = if args.quick { 2 } else { 16 };
    let mut collective_ranks = 0u32;
    let mut collective_transport = None;
    let mut collective_link_gbps = None;
    let mut collective_latency_us = None;
    let mut allreduce_busbw_gbps = None;
    let mut hetero_plan_regime = None;

    if let Ok(coll) = Collective::open(req_ranks) {
        collective_ranks = coll.ranks().unwrap_or(0);
        if let Ok(links) = coll.links()
            && let Some(best) = links
                .iter()
                .filter(|l| l.src_rank != l.dst_rank)
                .max_by(|a, b| a.bandwidth_gbps.total_cmp(&b.bandwidth_gbps))
        {
            collective_transport = Some(transport_name(best.transport).to_owned());
            collective_link_gbps = Some(best.bandwidth_gbps);
            collective_latency_us = Some(best.latency_us);
        }

        if args.include_cpu
            && let (Ok(profiles), Ok(links)) = (coll.device_profiles(), coll.links())
        {
            let cpu = HostCpuProfile {
                ram_bytes: 16 * 1024 * 1024 * 1024,
                compute_gflops: 250.0,
                ram_bandwidth_gbps: 45.0,
                aggregate_pcie_gbps: 16.0,
            };
            let mut spec = WorkloadSpec::new(1024, 1e6, 4096, 1024 * 1024);
            spec.host_cpu = cpu;
            let kv = SplitKvSpec::new(256, 4096, 2e5, 65536);
            if let Ok(plan) = Optimizer::plan_roles(&profiles, &links, &spec, &kv) {
                hetero_plan_regime = Some(plan.regime.to_owned());
            }
        }

        if req_ranks >= 2 {
            let elems = (allreduce_mib * 1024 * 1024) / 4;
            let payload = vec![0.25f32; elems];
            let mut bufs = Vec::with_capacity(req_ranks as usize);
            let mut alloc_ok = true;
            for r in 0..req_ranks {
                match coll.alloc(r, elems as u64) {
                    Ok(id) => {
                        if coll.write(id, &payload).is_err() {
                            alloc_ok = false;
                        }
                        bufs.push(id);
                    }
                    Err(_) => {
                        alloc_ok = false;
                        break;
                    }
                }
            }
            if alloc_ok && bufs.len() == req_ranks as usize && coll.allreduce_sum(&bufs).is_ok() {
                let iters = if args.quick { 2 } else { 3 };
                let mut times = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let t0 = Instant::now();
                    if coll.allreduce_sum(&bufs).is_ok() {
                        times.push(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                if !times.is_empty() {
                    let med_ms = median_ms(&mut times);
                    let bytes = (elems * 4) as f64;
                    let n = req_ranks as f64;
                    let bus_bytes = bytes * 2.0 * (n - 1.0) / n;
                    allreduce_busbw_gbps = Some(bus_bytes / ((med_ms * 1e-3) * 1e9));
                }
            }
            for id in bufs {
                let _ = coll.free(id);
            }
        }
    }

    // 4. Optional End-to-End LLM Benchmark (--model)
    let mut model_label = None;
    let mut model_prefill_tok_s = None;
    let mut model_decode_tok_s = None;
    let mut model_vram_mib = None;

    if let Some(ref raw_model) = args.model {
        let resolved = hf::resolve_model_target(raw_model)?;
        model_label = Some(
            resolved
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| raw_model.clone()),
        );
        let model = Model::load(&resolved)
            .map_err(|e| format!("failed to load benchmark model {}: {e:?}", resolved.display()))?;
        let bos = model.config.bos_token_id.or(model.tokenizer.bos_token_id).unwrap_or(1);
        let (mut runner, _, _) = model
            .into_runner(256)
            .map_err(|e| format!("failed to init LlmRunner: {e:?}"))?;

        let _ = runner.forward_token(bos, 0);
        runner.reset_kv_cache();

        let prompt = vec![bos; 16];
        let cfg = GenerationConfig {
            max_new_tokens: 16,
            sampler: SamplerConfig::greedy(),
            stop_token_ids: Vec::new(),
            enable_auto_morph: true,
            ..GenerationConfig::default()
        };
        let gen_stats = runner
            .generate(&prompt, &cfg, |_| true)
            .map_err(|e| format!("model benchmark failed: {e:?}"))?;
        model_prefill_tok_s = Some(gen_stats.prefill_tok_per_sec);
        model_decode_tok_s = Some(gen_stats.decode_tok_per_sec);
        model_vram_mib = Some(gen_stats.live_vram_bytes / (1024 * 1024));
    }

    Ok(BenchReport {
        adapter: adapter.name,
        device_type: device_type_name(adapter.device_type).to_owned(),
        backend: backend_name(stats.backend as u32).to_owned(),
        os_arch: os_arch_label(),
        subgroups: (stats.features & FEATURE_SUBGROUPS) != 0,
        shader_f16: (stats.features & FEATURE_SHADER_F16) != 0,
        quick: args.quick,
        fp32_gemm_dim: gemm_dim,
        fp32_gemm_ms,
        fp32_gemm_tflops,
        gemv_dim,
        f16_gemv_ms,
        f16_gemv_gbps,
        q8_0_gemv_ms,
        q8_0_gemv_gbps,
        q8_0_speedup,
        q4_k_gemv_ms,
        q4_k_gemv_gbps,
        q4_k_speedup,
        collective_ranks,
        collective_transport,
        collective_link_gbps,
        collective_latency_us,
        allreduce_mib,
        allreduce_busbw_gbps,
        hetero_plan_regime,
        model_label,
        model_prefill_tok_s,
        model_decode_tok_s,
        model_vram_mib,
    })
}

pub fn execute_bench(args: &BenchArgs) -> Result<(), String> {
    let report = run_bench(args)?;
    if args.json {
        println!("{}", report.to_json_string());
        return Ok(());
    }

    println!("=== HC4X Hardware Benchmark ===");
    println!(
        "GPU       : {} ({}, {})",
        report.adapter, report.device_type, report.backend
    );
    println!(
        "OS / Arch : {} | subgroups={} | shader_f16={}",
        report.os_arch, report.subgroups, report.shader_f16
    );
    println!(
        "FP32 GEMM ({0}x{0}x{0}) : {1:.2} ms | {2:.3} TFLOP/s",
        report.fp32_gemm_dim, report.fp32_gemm_ms, report.fp32_gemm_tflops
    );
    println!(
        "F16  GEMV (1x{0}x{0})     : {1:.2} ms | {2:.2} GB/s",
        report.gemv_dim, report.f16_gemv_ms, report.f16_gemv_gbps
    );
    println!(
        "Q8_0 GEMV (1x{0}x{0})     : {1:.2} ms | {2:.2} GB/s ({3:.2}x vs F16)",
        report.gemv_dim, report.q8_0_gemv_ms, report.q8_0_gemv_gbps, report.q8_0_speedup
    );
    println!(
        "Q4_K GEMV (1x{0}x{0})     : {1:.2} ms | {2:.2} GB/s ({3:.2}x vs F16)",
        report.gemv_dim, report.q4_k_gemv_ms, report.q4_k_gemv_gbps, report.q4_k_speedup
    );
    if report.collective_ranks > 0 {
        println!(
            "Collective ({} ranks)    : transport={} | link={:.2} GB/s ({:.0} us) | {} MiB AllReduce BusBW={:.2} GB/s",
            report.collective_ranks,
            report.collective_transport.as_deref().unwrap_or("NONE"),
            report.collective_link_gbps.unwrap_or(0.0),
            report.collective_latency_us.unwrap_or(0.0),
            report.allreduce_mib,
            report.allreduce_busbw_gbps.unwrap_or(0.0)
        );
    }
    if let Some(ref reg) = report.hetero_plan_regime {
        println!("Hetero CPU Plan Regime   : {reg}");
    }
    if let (Some(name), Some(p), Some(d), Some(v)) = (
        report.model_label.as_ref(),
        report.model_prefill_tok_s,
        report.model_decode_tok_s,
        report.model_vram_mib,
    ) {
        println!("LLM ({name}) : prefill={p:.2} tok/s | decode={d:.2} tok/s | vram={v} MiB");
    }

    println!("\nCopy-paste this row into HARDWARE.md (PRs welcome!):");
    println!("{}", report.to_markdown_row());
    Ok(())
}
