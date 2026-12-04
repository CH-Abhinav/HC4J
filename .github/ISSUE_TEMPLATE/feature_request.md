---
name: Feature Request
about: Propose a new kernel, quantization format, LLM architecture, SDK binding, or collective feature
title: "[Feature]: "
labels: enhancement
---

### Problem / Use Case
What workload, model architecture, hardware setup, or language ecosystem does this unblock?

### Proposed Design
Describe the API, CLI flags, shader/collective behavior, or SDK integration path (see `docs/contributing/sdk-authoring-guide.md`).

### Scope & Compatibility Notes
- Which layers are affected (`hc4rs`, `hc4x-ffi` / `hc4x.h`, `hc4j`, `hc4py`, `hc4x-llm`, `hc4x-cli`)?
- Does this preserve portable WGSL 1.0 fallback (e.g., for `shader_f16=false` / `subgroups=false` GPUs)?
- Any backwards-compatibility considerations?
