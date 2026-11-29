//! `hc4x info` — fast hardware, adapter, backend, and memory budget probe.

use std::env::consts::{ARCH, OS};

use hc4rs::{AdapterInfo, Engine, EngineStats, MemStats};

pub const FEATURE_SUBGROUPS: u64 = 1;
pub const FEATURE_SHADER_F16: u64 = 2;

pub fn backend_name(code: u32) -> &'static str {
    match code {
        1 => "Vulkan",
        2 => "Metal",
        3 => "Dx12",
        4 => "OpenGL",
        5 => "WebGPU",
        _ => "Unknown",
    }
}

pub fn device_type_name(code: u32) -> &'static str {
    match code {
        1 => "IntegratedGpu",
        2 => "DiscreteGpu",
        3 => "VirtualGpu",
        4 => "Cpu",
        _ => "Other",
    }
}

pub fn os_arch_label() -> String {
    let os_pretty = match OS {
        "windows" => "Windows",
        "linux" => "Linux",
        "macos" => "macOS",
        other => other,
    };
    format!("{os_pretty} {ARCH}")
}

pub fn probe_engine_snapshot() -> Result<(AdapterInfo, EngineStats, MemStats), String> {
    let engine = Engine::init().map_err(|e| format!("failed to initialize GPU engine: {e:?}"))?;
    let adapter = engine
        .adapter_info()
        .map_err(|e| format!("failed to query adapter info: {e:?}"))?;
    let stats = engine
        .stats()
        .map_err(|e| format!("failed to query engine stats: {e:?}"))?;
    let mem = engine
        .memory_stats()
        .map_err(|e| format!("failed to query memory stats: {e:?}"))?;
    Ok((adapter, stats, mem))
}

pub fn run_info() -> Result<(), String> {
    let (adapter, stats, mem) = probe_engine_snapshot()?;
    let subgroups = (stats.features & FEATURE_SUBGROUPS) != 0;
    let shader_f16 = (stats.features & FEATURE_SHADER_F16) != 0;

    println!("hc4x v{}", env!("CARGO_PKG_VERSION"));
    println!("OS / Arch     : {}", os_arch_label());
    println!("Adapter       : {}", adapter.name);
    println!(
        "Device Type   : {} (vendor=0x{:04x}, device=0x{:04x})",
        device_type_name(adapter.device_type),
        adapter.vendor_id,
        adapter.device_id
    );
    println!("Backend       : {}", backend_name(adapter.backend));
    if !adapter.driver.is_empty() || !adapter.driver_info.is_empty() {
        println!("Driver        : {} {}", adapter.driver, adapter.driver_info);
    }
    println!(
        "Features      : subgroups={} ({}..{}) | shader_f16={}",
        subgroups, stats.subgroup_min_size, stats.subgroup_max_size, shader_f16
    );
    println!(
        "Memory Usage  : vram_used={} MiB | host_used={} MiB | tensors_device={}",
        mem.vram_used / (1024 * 1024),
        mem.host_used / (1024 * 1024),
        mem.tensors_device
    );
    Ok(())
}
