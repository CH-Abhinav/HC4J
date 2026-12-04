//! Zero-dependency CLI argument parser for `hc4x`.

use hc4rs::DType;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ChatTemplateArg {
    Auto,
    ChatMl,
    Llama3,
    Gemma,
    Mistral,
    Raw,
}

impl ChatTemplateArg {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "chatml" | "chat-ml" => Ok(Self::ChatMl),
            "llama3" | "llama-3" | "llama" => Ok(Self::Llama3),
            "gemma" => Ok(Self::Gemma),
            "mistral" => Ok(Self::Mistral),
            "raw" => Ok(Self::Raw),
            _ => Err(format!("unknown --chat-template value: {s}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RunArgs {
    pub model: String,
    pub prompt: Option<String>,
    pub system: Option<String>,
    pub max_tokens: usize,
    pub max_seq_len: usize,
    pub dtype: DType,
    pub kv_dtype: DType,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
    pub chat_template: ChatTemplateArg,
    pub distributed: Option<u32>,
    pub cpu_gflops: f64,
    pub cpu_ram_bw: f64,
    pub warmup: bool,
    pub no_stats: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ServeArgs {
    pub model: String,
    pub host: String,
    pub port: u16,
    pub model_name: Option<String>,
    pub max_seq_len: usize,
    pub dtype: DType,
    pub kv_dtype: DType,
    pub chat_template: ChatTemplateArg,
    pub distributed: Option<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BenchArgs {
    pub quick: bool,
    pub model: Option<String>,
    pub ranks: Option<u32>,
    pub include_cpu: bool,
    pub json: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CliAction {
    Help,
    Version,
    Info,
    Run(RunArgs),
    Serve(ServeArgs),
    Bench(BenchArgs),
}

pub fn help_text() -> &'static str {
    "\
hc4x — Zero-CUDA Portable GPU LLM Inference CLI

USAGE:
  hc4x <COMMAND> [OPTIONS]

COMMANDS:
  run <model>       Run inference (one-shot --prompt or interactive multi-turn REPL)
  serve <model>     Start OpenAI-compatible HTTP/1.1 API server (/v1/chat/completions)
  bench             Run single-GPU & multi-GPU benchmarks + generate HARDWARE.md row
  info              Probe GPU adapter, backend, capabilities, and memory budget

OPTIONS:
  -h, --help        Print help information
  -V, --version     Print version information

EXAMPLES:
  hc4x info
  hc4x run hf://Qwen/Qwen2.5-0.5B-Instruct-GGUF --prompt \"Explain WebGPU\"
  hc4x serve ./models/qwen2.5-0.5b --port 8080
  hc4x bench --quick
"
}

pub fn parse_args<S: AsRef<str>>(raw: &[S]) -> Result<CliAction, String> {
    let args: Vec<&str> = raw.iter().map(AsRef::as_ref).collect();
    if args.is_empty() {
        return Ok(CliAction::Help);
    }
    let cmd = args[0];
    if cmd == "-h" || cmd == "--help" || cmd == "help" {
        return Ok(CliAction::Help);
    }
    if cmd == "-V" || cmd == "--version" || cmd == "version" {
        return Ok(CliAction::Version);
    }

    let rest = &args[1..];
    if rest.iter().any(|&a| a == "-h" || a == "--help") {
        return Ok(CliAction::Help);
    }

    match cmd {
        "info" => parse_info(rest),
        "run" => parse_run(rest).map(CliAction::Run),
        "serve" => parse_serve(rest).map(CliAction::Serve),
        "bench" => parse_bench(rest).map(CliAction::Bench),
        other => Err(format!("unknown subcommand '{other}'. Run `hc4x --help` for usage.")),
    }
}

fn parse_info(rest: &[&str]) -> Result<CliAction, String> {
    if let Some(unexpected) = rest.first() {
        return Err(format!("unexpected argument for `info`: {unexpected}"));
    }
    Ok(CliAction::Info)
}

fn parse_dtype(s: &str) -> Result<DType, String> {
    match s.to_ascii_lowercase().as_str() {
        "f16" | "fp16" | "half" => Ok(DType::F16),
        "f32" | "fp32" | "float" => Ok(DType::F32),
        _ => Err(format!("unsupported --dtype '{s}' (expected f16 or f32)")),
    }
}

fn take_value<'a>(args: &[&'a str], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    if *i + 1 >= args.len() {
        return Err(format!("flag `{flag}` requires a value"));
    }
    *i += 1;
    Ok(args[*i])
}

fn parse_distributed_opt(args: &[&str], i: &mut usize) -> u32 {
    if *i + 1 < args.len()
        && !args[*i + 1].starts_with('-')
        && let Ok(n) = args[*i + 1].parse::<u32>()
    {
        *i += 1;
        return n.max(1);
    }
    0 // 0 triggers auto-detect GPU count (minimum 2 if testing)
}

fn parse_run(args: &[&str]) -> Result<RunArgs, String> {
    let mut model: Option<String> = None;
    let mut out = RunArgs {
        model: String::new(),
        prompt: None,
        system: None,
        max_tokens: 256,
        max_seq_len: 2048,
        dtype: DType::F16,
        kv_dtype: DType::F16,
        temperature: 0.0,
        top_k: 40,
        top_p: 0.95,
        repeat_penalty: 1.0,
        seed: 42,
        chat_template: ChatTemplateArg::Auto,
        distributed: None,
        cpu_gflops: 250.0,
        cpu_ram_bw: 50.0,
        warmup: false,
        no_stats: false,
    };

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i];
        match a {
            "-p" | "--prompt" => out.prompt = Some(take_value(args, &mut i, a)?.to_owned()),
            "-s" | "--system" => out.system = Some(take_value(args, &mut i, a)?.to_owned()),
            "-n" | "--max-tokens" | "--max-new-tokens" => {
                let v = take_value(args, &mut i, a)?;
                out.max_tokens = v.parse().map_err(|_| format!("invalid {a}: {v}"))?;
            }
            "--max-seq-len" => {
                let v = take_value(args, &mut i, a)?;
                out.max_seq_len = v.parse().map_err(|_| format!("invalid {a}: {v}"))?;
            }
            "--dtype" => {
                let v = take_value(args, &mut i, a)?;
                out.dtype = parse_dtype(v)?;
            }
            "--kv-dtype" => {
                let v = take_value(args, &mut i, a)?;
                out.kv_dtype = parse_dtype(v)?;
            }
            "--temp" | "--temperature" => {
                let v = take_value(args, &mut i, a)?;
                out.temperature = v.parse().map_err(|_| format!("invalid {a}: {v}"))?;
            }
            "--top-k" => {
                let v = take_value(args, &mut i, a)?;
                out.top_k = v.parse().map_err(|_| format!("invalid {a}: {v}"))?;
            }
            "--top-p" => {
                let v = take_value(args, &mut i, a)?;
                out.top_p = v.parse().map_err(|_| format!("invalid {a}: {v}"))?;
            }
            "--repeat-penalty" => {
                let v = take_value(args, &mut i, a)?;
                out.repeat_penalty = v.parse().map_err(|_| format!("invalid {a}: {v}"))?;
            }
            "--seed" => {
                let v = take_value(args, &mut i, a)?;
                out.seed = v.parse().map_err(|_| format!("invalid {a}: {v}"))?;
            }
            "--chat-template" => {
                let v = take_value(args, &mut i, a)?;
                out.chat_template = ChatTemplateArg::parse(v)?;
            }
            "--raw" => out.chat_template = ChatTemplateArg::Raw,
            "--distributed" => out.distributed = Some(parse_distributed_opt(args, &mut i)),
            "--cpu-gflops" => {
                let v = take_value(args, &mut i, a)?;
                out.cpu_gflops = v.parse().map_err(|_| format!("invalid {a}: {v}"))?;
            }
            "--cpu-ram-bw" => {
                let v = take_value(args, &mut i, a)?;
                out.cpu_ram_bw = v.parse().map_err(|_| format!("invalid {a}: {v}"))?;
            }
            "--warmup" => out.warmup = true,
            "--no-stats" => out.no_stats = true,
            _ if a.starts_with('-') => return Err(format!("unknown flag for `run`: {a}")),
            _ => {
                if model.is_some() {
                    return Err(format!("unexpected positional argument: {a}"));
                }
                model = Some(a.to_owned());
            }
        }
        i += 1;
    }

    out.model = model.ok_or_else(|| "usage: hc4x run <model> [OPTIONS]".to_owned())?;
    Ok(out)
}

fn parse_serve(args: &[&str]) -> Result<ServeArgs, String> {
    let mut model: Option<String> = None;
    let mut out = ServeArgs {
        model: String::new(),
        host: "127.0.0.1".to_owned(),
        port: 8080,
        model_name: None,
        max_seq_len: 2048,
        dtype: DType::F16,
        kv_dtype: DType::F16,
        chat_template: ChatTemplateArg::Auto,
        distributed: None,
    };

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i];
        match a {
            "--host" => out.host = take_value(args, &mut i, a)?.to_owned(),
            "--port" => {
                let v = take_value(args, &mut i, a)?;
                out.port = v.parse().map_err(|_| format!("invalid --port: {v}"))?;
            }
            "--model-name" => out.model_name = Some(take_value(args, &mut i, a)?.to_owned()),
            "--max-seq-len" => {
                let v = take_value(args, &mut i, a)?;
                out.max_seq_len = v.parse().map_err(|_| format!("invalid --max-seq-len: {v}"))?;
            }
            "--dtype" => {
                let v = take_value(args, &mut i, a)?;
                out.dtype = parse_dtype(v)?;
            }
            "--kv-dtype" => {
                let v = take_value(args, &mut i, a)?;
                out.kv_dtype = parse_dtype(v)?;
            }
            "--chat-template" => {
                let v = take_value(args, &mut i, a)?;
                out.chat_template = ChatTemplateArg::parse(v)?;
            }
            "--distributed" => out.distributed = Some(parse_distributed_opt(args, &mut i)),
            _ if a.starts_with('-') => return Err(format!("unknown flag for `serve`: {a}")),
            _ => {
                if model.is_some() {
                    return Err(format!("unexpected positional argument: {a}"));
                }
                model = Some(a.to_owned());
            }
        }
        i += 1;
    }

    out.model = model.ok_or_else(|| "usage: hc4x serve <model> [OPTIONS]".to_owned())?;
    Ok(out)
}

fn parse_bench(args: &[&str]) -> Result<BenchArgs, String> {
    let mut out = BenchArgs {
        quick: false,
        model: None,
        ranks: None,
        include_cpu: false,
        json: false,
    };

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i];
        match a {
            "--quick" => out.quick = true,
            "--model" => out.model = Some(take_value(args, &mut i, a)?.to_owned()),
            "--ranks" => {
                let v = take_value(args, &mut i, a)?;
                out.ranks = Some(v.parse().map_err(|_| format!("invalid --ranks: {v}"))?);
            }
            "--include-cpu" => out.include_cpu = true,
            "--json" => out.json = true,
            _ => return Err(format!("unknown flag for `bench`: {a}")),
        }
        i += 1;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_subcommands_and_flags() {
        assert_eq!(parse_args(&["--help"]).unwrap(), CliAction::Help);
        assert_eq!(parse_args(&["-V"]).unwrap(), CliAction::Version);
        assert_eq!(parse_args(&["info"]).unwrap(), CliAction::Info);

        let r = match parse_args(&[
            "run",
            "hf://Qwen/Qwen3-4B-GGUF",
            "--prompt",
            "hi",
            "--max-tokens",
            "32",
            "--dtype",
            "f32",
            "--distributed",
            "--warmup",
        ])
        .unwrap()
        {
            CliAction::Run(r) => r,
            other => panic!("unexpected: {other:?}"),
        };
        assert_eq!(r.model, "hf://Qwen/Qwen3-4B-GGUF");
        assert_eq!(r.prompt.as_deref(), Some("hi"));
        assert_eq!(r.max_tokens, 32);
        assert_eq!(r.dtype, DType::F32);
        assert_eq!(r.distributed, Some(0));
        assert!(r.warmup);

        let r2 = match parse_args(&["run", "m.gguf", "--distributed", "2", "--raw", "--kv-dtype", "f32"]).unwrap() {
            CliAction::Run(r) => r,
            other => panic!("unexpected: {other:?}"),
        };
        assert_eq!(r2.distributed, Some(2));
        assert_eq!(r2.chat_template, ChatTemplateArg::Raw);
        assert_eq!(r2.kv_dtype, DType::F32);

        let s = match parse_args(&["serve", "./dir", "--host", "0.0.0.0", "--port", "9090", "--kv-dtype", "f16"]).unwrap() {
            CliAction::Serve(s) => s,
            other => panic!("unexpected: {other:?}"),
        };
        assert_eq!(s.host, "0.0.0.0");
        assert_eq!(s.port, 9090);
        assert_eq!(s.kv_dtype, DType::F16);

        let b = match parse_args(&["bench", "--quick", "--json", "--ranks", "2", "--include-cpu"]).unwrap() {
            CliAction::Bench(b) => b,
            other => panic!("unexpected: {other:?}"),
        };
        assert!(b.quick);
        assert!(b.json);
        assert_eq!(b.ranks, Some(2));
        assert!(b.include_cpu);

        assert!(parse_args(&["run"]).is_err());
        assert!(parse_args(&["bogus"]).is_err());
    }
}
