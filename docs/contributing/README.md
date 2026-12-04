# Contributing to `hc4x`

Welcome to the contributor docs for **`hc4x`** ([CH-Abhinav/HC4X](https://github.com/CH-Abhinav/HC4X)). Start with the root [CONTRIBUTING.md](../../CONTRIBUTING.md) for setup, invariants, and PR workflow, and read [`sdk-authoring-guide.md`](sdk-authoring-guide.md) before authoring new language bindings.

## Repository Layout

| Component | Path | Purpose |
| :--- | :--- | :--- |
| **Rust Core Engine (`hc4rs`)** | [`native/core/`](../../native/core/) | Pure safe Rust GPU engine (`wgpu 30`, `ash 0.38`, `naga 30`), 3-tier memory manager, WGSL/SPIR-V kernels, Vulkan P2P collectives, CPU AVX2 kernels, Exact Theorems 1–4 optimizer |
| **C-ABI Shared Library (`hc4x-ffi`)** | [`native/ffi/`](../../native/ffi/) | Panic-guarded `cdylib` (`hc4j.dll` / `libhc4j.so` / `libhc4j.dylib`) exporting all **116** C-ABI entry points |
| **Canonical C99 Header** | [`native/include/hc4x.h`](../../native/include/hc4x.h) | Canonical contract for all **116** C-ABI signatures and **13** `#[repr(C)]` structs |
| **Native Rust LLM (`hc4x-llm`)** | [`native/llm/`](../../native/llm/) | Zero-extra-dep LLM inference engine (`Llama`, `Qwen2`, `Qwen3`, `Mistral`, `Gemma`, GGUF v2/v3 + Safetensors) |
| **Standalone CLI (`hc4x-cli`)** | [`native/cli/`](../../native/cli/) | `hc4x` binary (`run`, OpenAI HTTP `serve`, `bench`, `info`, `hf://` pulls) |
| **Java 25 Flagship Runtime (`hc4j`)** | [`core/`](../../core/), [`examples/`](../../examples/), [`benchmarks/`](../../benchmarks/) | Strict 5-package JPMS `java.base`-only SDK over Panama FFM, `GpuScope`, `DistributedExecutor`, `.safetensors` runner, and JMH benchmarks |
| **Python Thin SDK (`hc4py`)** | [`sdks/python/`](../../sdks/python/) | Zero-required-dependency Python 3.10+ `ctypes` wrapper with optional zero-copy NumPy bridge |
| **SDK Authoring Guide** | [`sdk-authoring-guide.md`](sdk-authoring-guide.md) | Two-path SDK architecture, complete 116-symbol C-ABI reference, invariants, and starter blueprints |

## Quick Verification Commands

```bash
# Rust Workspace (MSRV 1.88 / Clippy -D warnings / Tests)
cargo clippy --manifest-path native/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path native/Cargo.toml --workspace

# Java 25 Suite + Javadoc + strict JPMS gate
./gradlew :core:test :examples:test :core:javadoc :examples:javadoc -PskipRustBuild=true

# Python SDK (hc4py)
PYTHONPATH=sdks/python python3 -m unittest discover -s sdks/python/tests -v
```
