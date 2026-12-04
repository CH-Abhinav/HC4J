# Contributing to `hc4x`

Thank you for helping build **`hc4x`** (`CH-Abhinav/HC4X`) — the zero-CUDA heterogeneous GPU tensor engine, raw Vulkan P2P runtime, exact workload optimizer, and multi-language LLM stack.

---

## Three Ways to Contribute

| Contribution Tier | Time Commitment | High-Impact Examples |
| :--- | :---: | :--- |
| **1. Hardware Leaderboard PR** | ~30 seconds | Run `hc4x bench` (or `--include-cpu` / `--model`) on NVIDIA, AMD, Intel Arc, or Apple Silicon and submit a PR to [HARDWARE.md](HARDWARE.md) or via the [Hardware Benchmark template](.github/ISSUE_TEMPLATE/hardware_benchmark.md). |
| **2. Weekend Kernel / SDK / LLM PR** | 1–2 days | Add/improve WGSL ops, wire additional GGUF quant formats, expand [hc4py](sdks/python/) wrappers or community bindings per [sdk-authoring-guide.md](docs/contributing/sdk-authoring-guide.md), or add `hc4x-llm` chat/model features. |
| **3. Deep Vulkan / Optimizer / Core PR** | Deep dive | Improve subgroup portability (`wave64` / Intel Xe), FlashAttention prefill kernels, timeline-semaphore ring pipelining, `hc4x-llm` multi-GPU tensor parallelism, or out-of-core batched ops. |

---

## Local Development Setup & Verification Commands

### Prerequisites
- **Rust:** Stable toolchain + MSRV **`1.88`** (`edition = "2024"`).
- **Java:** **JDK 25** (with Gradle Wrapper `./gradlew` / `.\gradlew.bat`; Gradle picks up `--enable-native-access=ALL-UNNAMED` automatically).
- **Python:** **Python 3.10+** (`numpy>=1.24` optional for zero-copy array tests).
- **GPU / Driver:** Vulkan, DX12 (Windows), or Metal (macOS). Headless Linux/Windows CI tests run under Mesa Lavapipe (`VK_ICD_FILENAMES=.../lvp_icd.*.json`).

### Exact Verification Commands (Run Before Opening a PR)

```bash
# 1. Rust workspace lint + full tests (use --test-threads=1 on Lavapipe)
cargo clippy --manifest-path native/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path native/Cargo.toml --workspace

# 2. Build release native shared library (hc4j.dll / libhc4j.so / libhc4j.dylib) + CLI
cargo build --manifest-path native/Cargo.toml --release -p hc4x-ffi -p hc4x-cli

# 3. Java 25 tests, strict JPMS check & Javadoc gate (-PskipRustBuild=true reuses release binary above)
./gradlew :core:test :examples:test :core:javadoc :examples:javadoc -PskipRustBuild=true

# 4. Python hc4py suite (Unix) / PowerShell ($env:PYTHONPATH="sdks/python")
PYTHONPATH=sdks/python python3 -m unittest discover -s sdks/python/tests -v
```

---

## Non-Negotiable Engineering Invariants

1. **MSRV 1.88 & Zero Warnings:** `native/` must check cleanly under Rust `1.88` and pass `cargo clippy --workspace --all-targets -- -D warnings` with zero warnings across Linux, Windows, and macOS.
2. **Panic-Safe C ABI (`ffi_guard`):** Every `#[unsafe(no_mangle)] pub extern "C"` symbol in [native/ffi/](native/ffi/) must match [native/include/hc4x.h](native/include/hc4x.h), wrap execution in `ffi_guard` (`ffi_guard_preserve_error` for `hc4j_last_error`), and set thread-local error text rather than unwinding across FFI.
3. **Portable WGSL + Naga Validation:** All compute storage bindings use `var<storage, read_write>` (satisfying WebGPU aliasing rules on slab slices). Every new or edited shader must pass `naga` validation (`Capabilities::empty()` for portable WGSL 1.0 unless explicitly capability-gated). Avoid `zero_initialize_workgroup_memory` hangs on D3D12 FXC.
4. **Strict `java.base` JPMS (`hc4j`):** `core/` must require only `java.base` (`module-info.java`), keep exported packages limited to `hc4j`, `hc4j.engine`, `hc4j.linalg`, `hc4j.nn`, `hc4j.collective`, pass `-Xdoclint:all,-missing`, and include Apache-2.0 `SLASHSTAR_STYLE` license headers on new `.java` files.
5. **Thin SDK Rule:** Never re-implement math, WGSL kernels, split-KV merges, or Theorems 1–4 optimizer solvers inside Path A SDKs (`hc4py` or new language bindings). Route directly through the 116 symbols in `hc4x.h`.

---

## Where to Look Next

- **[Documentation Hub](docs/README.md)**
- **[Contributing Guides & SDK Authoring Contract](docs/contributing/sdk-authoring-guide.md)**
- **[Hardware Leaderboard](HARDWARE.md)**
- **[Pull Request Checklist](.github/PULL_REQUEST_TEMPLATE.md)** & **[Issue Templates](.github/ISSUE_TEMPLATE/bug_report.md)**
