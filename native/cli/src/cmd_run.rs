//! `hc4x run <model>` — one-shot streaming inference and multi-turn interactive chat REPL.

use std::io::{self, BufRead, Write};

use hc4rs::{Collective, DType, HostCpuProfile};
use hc4x_llm::{
    ChatMessage, ChatRole, ChatTemplate, GenerationConfig, GenerationStats, Model, ModelArch, SamplerConfig,
    Tokenizer,
};

use crate::args::{ChatTemplateArg, RunArgs};
use crate::hf;

pub fn select_chat_template(arch: ModelArch, detected: ChatTemplate, arg: ChatTemplateArg) -> ChatTemplate {
    let _ = arch;
    match arg {
        ChatTemplateArg::Auto => detected,
        ChatTemplateArg::ChatMl => ChatTemplate::ChatMl,
        ChatTemplateArg::Llama3 => ChatTemplate::Llama3,
        ChatTemplateArg::Gemma => ChatTemplate::Gemma,
        ChatTemplateArg::Mistral => ChatTemplate::Mistral,
        ChatTemplateArg::Raw => ChatTemplate::Raw,
    }
}

pub fn build_prompt_tokens(
    tokenizer: &Tokenizer,
    template: ChatTemplate,
    messages: &[ChatMessage],
) -> Vec<u32> {
    if template == ChatTemplate::Raw {
        let joined: String = messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        return tokenizer.encode(&joined, true);
    }
    let formatted = template.format(messages, true);
    // Avoid doubling BOS if the template already emitted an explicit BOS marker (<|begin_of_text|>, <bos>, <start_of_turn>).
    let already_has_bos = formatted.starts_with("<|begin_of_text|>")
        || formatted.starts_with("<bos>")
        || formatted.starts_with("<start_of_turn>");
    tokenizer.encode(&formatted, !already_has_bos)
}

pub fn resolve_distributed_ranks(arg: Option<u32>) -> Option<u32> {
    match arg {
        None | Some(1) => None,
        Some(0) => {
            let detected = Collective::open(1)
                .and_then(|c| c.device_profiles())
                .map(|p| p.len() as u32)
                .unwrap_or(1);
            Some(detected.max(2))
        }
        Some(n) => Some(n),
    }
}

fn print_stats_stderr(stats: &GenerationStats, distributed: bool) {
    let vram_mib = stats.live_vram_bytes / (1024 * 1024);
    let kv_tag = match stats.kv_dtype {
        DType::F16 => "f16",
        DType::F32 => "f32",
        DType::I32 => "i32",
    };
    eprintln!(
        "\n[hc4x] prefill: {:.1} tok/s ({} toks, {:.0} ms) | decode: {:.1} tok/s ({} toks, {:.0} ms) | vram: {} MiB | kv: {}",
        stats.prefill_tok_per_sec,
        stats.prompt_tokens,
        stats.prefill_ms,
        stats.decode_tok_per_sec,
        stats.generated_tokens,
        stats.decode_ms,
        vram_mib,
        kv_tag
    );
    if distributed {
        if !stats.morph_trace.is_empty() {
            eprintln!("[hc4x] auto-morph: {}", stats.morph_trace.join(" -> "));
        }
        eprintln!(
            "[hc4x] distributed: tp_ranks={:?} tp_allreduces={} split_kv_workers={} split_kv_uploaded={} B",
            stats.tp_mlp_ranks,
            stats.tp_allreduce_count,
            stats.split_kv_workers,
            stats.split_kv_uploaded_bytes
        );
    }
}

pub fn execute_run(args: &RunArgs) -> Result<(), String> {
    let resolved_path = hf::resolve_model_target(&args.model)?;
    let model = Model::load_with_dtype(&resolved_path, args.dtype)
        .map_err(|e| format!("failed to load model {}: {e:?}", resolved_path.display()))?;

    let arch = model.config.arch;
    let bos_fallback = model.config.bos_token_id.or(model.tokenizer.bos_token_id).unwrap_or(1);
    let eff_kv = if !model.config.head_dim.is_multiple_of(2) && args.kv_dtype == DType::F16 {
        DType::F32
    } else {
        args.kv_dtype
    };
    let (mut runner, tokenizer, detected_template) = model
        .into_runner_with_kv_dtype(args.max_seq_len, eff_kv)
        .map_err(|e| format!("failed to initialize LlmRunner: {e:?}"))?;

    let template = select_chat_template(arch, detected_template, args.chat_template);
    let dist_ranks = resolve_distributed_ranks(args.distributed);
    let host_cpu = if dist_ranks.is_some() {
        HostCpuProfile {
            ram_bytes: 16 * 1024 * 1024 * 1024,
            compute_gflops: args.cpu_gflops,
            ram_bandwidth_gbps: args.cpu_ram_bw,
            aggregate_pcie_gbps: 16.0,
        }
    } else {
        HostCpuProfile::disabled()
    };

    let gen_cfg = GenerationConfig {
        max_new_tokens: args.max_tokens,
        sampler: SamplerConfig {
            temperature: args.temperature,
            top_k: args.top_k,
            top_p: args.top_p,
            repeat_penalty: args.repeat_penalty,
            seed: args.seed,
        },
        stop_token_ids: runner.config().eos_token_ids.clone(),
        enable_auto_morph: true,
        distributed_ranks: dist_ranks,
        host_cpu,
    };

    if args.warmup {
        let warm_len = 16.min(runner.max_seq_len()).max(1);
        if warm_len > 1 {
            let _ = runner.forward_prefill_last(&vec![bos_fallback; warm_len], 0);
            runner.reset_kv_cache();
        }
        let _ = runner.forward_token(bos_fallback, 0);
        runner.reset_kv_cache();
        let _ = runner.engine().synchronize();
    }

    if let Some(ref prompt_text) = args.prompt {
        let mut msgs = Vec::new();
        if let Some(ref sys) = args.system {
            msgs.push(ChatMessage {
                role: ChatRole::System,
                content: sys.clone(),
            });
        }
        msgs.push(ChatMessage {
            role: ChatRole::User,
            content: prompt_text.clone(),
        });

        let prompt_ids = build_prompt_tokens(&tokenizer, template, &msgs);
        let mut stdout = io::stdout();
        let (_, stats) = runner
            .generate_stream(&tokenizer, &prompt_ids, &gen_cfg, &[], |chunk| {
                let _ = stdout.write_all(chunk.as_bytes());
                let _ = stdout.flush();
                true
            })
            .map_err(|e| format!("generation failed: {e:?}"))?;
        let _ = writeln!(stdout);
        let _ = stdout.flush();

        if !args.no_stats {
            print_stats_stderr(&stats, dist_ranks.is_some());
        }
        return Ok(());
    }

    // Interactive multi-turn REPL
    eprintln!(
        "[hc4x] interactive chat ({:?}, template={template:?}). Commands: /clear, /exit",
        arch
    );
    let mut history: Vec<ChatMessage> = Vec::new();
    if let Some(ref sys) = args.system {
        history.push(ChatMessage {
            role: ChatRole::System,
            content: sys.clone(),
        });
    }

    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut stdout = io::stdout();

    loop {
        eprint!("\n> ");
        let _ = io::stderr().flush();
        let Some(Ok(line)) = lines.next() else {
            break;
        };
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/exit" || input == "/quit" {
            break;
        }
        if input == "/clear" {
            history.retain(|m| m.role == ChatRole::System);
            runner.reset_kv_cache();
            eprintln!("[hc4x] conversation & KV cache cleared.");
            continue;
        }

        history.push(ChatMessage {
            role: ChatRole::User,
            content: input.to_owned(),
        });
        let prompt_ids = build_prompt_tokens(&tokenizer, template, &history);
        let (reply, stats) = runner
            .generate_stream(&tokenizer, &prompt_ids, &gen_cfg, &[], |chunk| {
                let _ = stdout.write_all(chunk.as_bytes());
                let _ = stdout.flush();
                true
            })
            .map_err(|e| format!("generation failed: {e:?}"))?;
        let _ = writeln!(stdout);
        let _ = stdout.flush();

        history.push(ChatMessage {
            role: ChatRole::Assistant,
            content: reply,
        });
        if !args.no_stats {
            print_stats_stderr(&stats, dist_ranks.is_some());
        }
    }

    Ok(())
}
