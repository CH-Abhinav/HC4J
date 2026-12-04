# CLI (`hc4x`) & OpenAI-Compatible Server

The `hc4x` standalone CLI (`native/cli/`, `hc4x-cli` crate) bundles `hc4rs` + `hc4x-llm` with zero JVM, Python, or third-party HTTP dependencies.

---

## 1. Subcommands & Exact Flags (`native/cli/src/args.rs`)

### `hc4x info`
Prints version, OS/Arch, `AdapterInfo` (name, backend, driver, device type), subgroup min/max sizes, `shader_f16` capability, and `MemoryStats` budgets.

### `hc4x run <model>`
Runs one-shot generation (`--prompt`) or an interactive multi-turn REPL (`/clear`, `/exit`, `/quit` commands; REPL resets and re-prefills full conversation on each turn).

| Flag | Default | Meaning |
| :--- | :---: | :--- |
| `-p, --prompt <text>` | *(interactive REPL)* | Run single prompt and exit |
| `-s, --system <text>` | *(none)* | System prompt |
| `-n, --max-tokens <N>` | `256` | Max generated tokens (`--max-new-tokens` alias) |
| `--max-seq-len <N>` | `2048` | Preallocated KV cache sequence length |
| `--dtype <f16\|f32>` | `f16` | Target weight dtype for non-quantized checkpoints |
| `--temp <float>` | `0.0` | Sampling temperature (`0.0` = GPU `argmax_rows` greedy) |
| `--top-k <N>` | `40` | Top-K cutoff |
| `--top-p <float>` | `0.95` | Nucleus sampling probability |
| `--repeat-penalty <float>` | `1.0` | Repetition penalty |
| `--seed <u64>` | `42` | SplitMix64 PRNG seed |
| `--chat-template <mode>` | `auto` | `auto`, `chatml`, `llama3`, `gemma`, `mistral`, or `raw` (`--raw`) |
| `--distributed [ranks]` | *(off)* | Enable `Collective` Split-KV decode (`0` = auto-detect) |
| `--cpu-gflops` / `--cpu-ram-bw` | `250.0` / `50.0` | Host CPU profile hints for role planning |
| `--warmup` / `--no-stats` | `false` | Precompile pipelines / suppress tok/s stats line |

### `hc4x serve <model>`
Starts an OpenAI-compatible HTTP/1.1 server (`TcpListener`, `16 MiB` request cap, `30s` read timeout). Requests serialize cleanly behind `Mutex<ServerEngineState>` (no continuous batching or prefix caching in `v0.1.0`; `--distributed` passes `HostCpuProfile::disabled()`).

- **Flags:** `--host 127.0.0.1`, `--port 8080`, `--model-name <alias>`, `--max-seq-len 2048`, `--dtype f16`, `--chat-template auto`, `--distributed [ranks]`.
- **Endpoints:**
  - `GET /health`
  - `GET /v1/models`
  - `POST /v1/chat/completions` (JSON + SSE `"stream": true`; returns standard `usage` plus `"hc4x_timings"` with `prefill_ms`, `decode_ms`, `prefill_tok_s`, `decode_tok_s`)
  - `OPTIONS *` (`204 No Content` CORS preflight)

Compatible with Open WebUI, Cline, Cursor, Continue, and standard OpenAI client SDKs (base URL `http://127.0.0.1:8080/v1`).

### `hc4x bench`
- Runs (1) `512³`/`2048³` FP32 GEMM, (2) `1×D @ D×D` (`D=1024/4096`) `F16` vs `Q8_0` vs `Q4_K` GEMV, (3) `2 MiB` / `16 MiB` Ring AllReduce (plus optional `--include-cpu` `plan_roles`), and (4) optional `--model <path>` 16-token greedy generation.
- Flags: `--quick`, `--model <path>`, `--ranks <N>`, `--include-cpu`, `--json`. Emits `--json` or ready-to-paste `HARDWARE.md` Markdown rows.

---

## 2. Hugging Face Hub Pulls (`hf://`, `native/cli/src/hf.rs`)

Both `run` and `serve` accept local paths (`.gguf`, `.safetensors`, or HF folder) OR `hf://owner/repo[:file.gguf]` (also `owner/repo[:file.gguf]`):
- Automatically ranks GGUFs if `:file.gguf` is omitted (`Q4_K_M > q4_k_m > Q4_0 > Q8_0 > first .gguf`), or downloads HF Safetensors configs/shards from branch `main`.
- Invokes OS `curl`/`curl.exe` with optional `HF_TOKEN` Bearer auth into `.part` files under `$HC4X_CACHE_DIR/models` (`%LOCALAPPDATA%\hc4x\models` on Windows, `~/.cache/hc4x/models` on Unix).
- *Note:* `v0.1.0` uses single-shot `curl` downloads without `-C -` resume or remote ETag/SHA-256 checks.
