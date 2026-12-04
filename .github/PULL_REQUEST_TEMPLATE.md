## Summary

Describe what this PR changes and why. If fixing a bug or submitting `HARDWARE.md` results, link the relevant issue.

## Checklist

- [ ] **Rust (`hc4rs` / `hc4x-ffi` / `hc4x-llm` / `hc4x-cli`):**
  - `cargo clippy --manifest-path native/Cargo.toml --workspace --all-targets -- -D warnings` passes with 0 warnings.
  - `cargo test --manifest-path native/Cargo.toml --workspace` passes (`MSRV 1.88` compatible).
- [ ] **Java 25 (`hc4j`):**
  - `./gradlew :core:test :examples:test :core:javadoc :examples:javadoc` passes with 0 Javadoc/javac warnings.
  - Strict JPMS descriptor preserves `requires java.base` only and exported packages (`hc4j`, `hc4j.engine`, `hc4j.linalg`, `hc4j.nn`, `hc4j.collective`).
- [ ] **Python (`hc4py`):**
  - `PYTHONPATH=sdks/python python -m unittest discover -s sdks/python/tests -v` passes.
- [ ] **Invariants & Docs:**
  - C-ABI changes (if any) update `native/include/hc4x.h`, wrap every entry point in `ffi_guard`, and keep C struct layout tests passing.
  - WGSL changes pass `naga` validation and avoid breaking `shader_f16=false` / `subgroups=false` paths.
  - Relevant documentation (`README.md`, `CHANGELOG.md`, `HARDWARE.md`, `docs/`) updated with no broken Markdown links.
