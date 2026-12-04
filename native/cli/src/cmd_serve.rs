//! `hc4x serve <model>` — pure-Rust stdlib HTTP/1.1 OpenAI-compatible API server
//! (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions` with SSE streaming & CORS).

use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hc4rs::{DType, Engine, HostCpuProfile};
use hc4x_llm::{
    ChatMessage, ChatRole, ChatTemplate, GenerationConfig, JsonValue, LlmRunner, Model, SamplerConfig, Tokenizer,
    escape_json_str,
};

use crate::args::ServeArgs;
use crate::cmd_info::{backend_name, probe_engine_snapshot};
use crate::cmd_run::{build_prompt_tokens, resolve_distributed_ranks, select_chat_template};
use crate::hf;

pub struct ServerEngineState {
    pub runner: LlmRunner,
    pub tokenizer: Tokenizer,
    pub template: ChatTemplate,
}

pub struct ServerState {
    pub model_name: String,
    pub adapter_name: String,
    pub backend_name: String,
    pub distributed_ranks: Option<u32>,
    pub default_stop_ids: Vec<u32>,
    pub engine: Mutex<ServerEngineState>,
    pub req_counter: AtomicU64,
}

impl ServerState {
    pub fn from_model_path(
        resolved_path: &Path,
        args: &ServeArgs,
    ) -> Result<Self, String> {
        let model = Model::load_with_dtype(resolved_path, args.dtype)
            .map_err(|e| format!("failed to load model {}: {e:?}", resolved_path.display()))?;
        let arch = model.config.arch;
        let stop_ids = model.config.eos_token_ids.clone();
        let eff_kv = if !model.config.head_dim.is_multiple_of(2) && args.kv_dtype == DType::F16 {
            DType::F32
        } else {
            args.kv_dtype
        };
        let (runner, tokenizer, detected_template) = model
            .into_runner_with_kv_dtype(args.max_seq_len, eff_kv)
            .map_err(|e| format!("failed to initialize LlmRunner: {e:?}"))?;

        let template = select_chat_template(arch, detected_template, args.chat_template);
        let (adapter, stats, _) = probe_engine_snapshot()?;
        let default_name = args.model_name.clone().unwrap_or_else(|| {
            resolved_path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "hc4x-model".to_owned())
        });
        let distributed_ranks = resolve_distributed_ranks(args.distributed);

        Ok(Self {
            model_name: default_name,
            adapter_name: adapter.name,
            backend_name: backend_name(stats.backend as u32).to_owned(),
            distributed_ranks,
            default_stop_ids: stop_ids,
            engine: Mutex::new(ServerEngineState {
                runner,
                tokenizer,
                template,
            }),
            req_counter: AtomicU64::new(1),
        })
    }
}

/// Binds an HTTP/1.1 listener (supports `port == 0`) and serves until `stop` becomes `true`.
pub fn bind_server(
    host: &str,
    port: u16,
    state: Arc<ServerState>,
    stop: Arc<AtomicBool>,
) -> Result<(SocketAddr, JoinHandle<()>), String> {
    let addr_str = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr_str)
        .map_err(|e| format!("failed to bind {addr_str}: {e}"))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("failed to query local_addr: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed setting nonblocking listener: {e}"))?;

    let handle = thread::spawn(move || {
        while !stop.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((stream, _peer)) => {
                    let _ = stream.set_nonblocking(false);
                    let st = Arc::clone(&state);
                    thread::spawn(move || {
                        let _ = handle_connection(stream, &st);
                    });
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(15));
                }
                Err(_) => break,
            }
        }
    });

    Ok((local_addr, handle))
}

pub fn execute_serve(args: &ServeArgs) -> Result<(), String> {
    let resolved = hf::resolve_model_target(&args.model)?;
    let state = Arc::new(ServerState::from_model_path(&resolved, args)?);
    let stop = Arc::new(AtomicBool::new(false));
    let (addr, handle) = bind_server(&args.host, args.port, Arc::clone(&state), stop)?;

    eprintln!(
        "[hc4x] OpenAI server listening on http://{addr} | model={} | gpu={} ({})",
        state.model_name, state.adapter_name, state.backend_name
    );
    eprintln!("[hc4x] endpoints: GET /health, GET /v1/models, POST /v1/chat/completions");

    let _ = handle.join();
    Ok(())
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn cors_headers() -> &'static str {
    "Access-Control-Allow-Origin: *\r\n\
     Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
     Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
}

fn send_json_response<W: Write>(stream: &mut W, status: &str, body: &str) -> std::io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         {}\
         \r\n\
         {}",
        body.len(),
        cors_headers(),
        body
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn send_error<W: Write>(stream: &mut W, status: &str, msg: &str, err_type: &str) -> std::io::Result<()> {
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":{}}}}}",
        escape_json_str(msg),
        escape_json_str(err_type)
    );
    send_json_response(stream, status, &body)
}

fn handle_connection(mut stream: TcpStream, state: &ServerState) -> std::io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream.try_clone()?);
    handle_http_rw(&mut reader, &mut stream, state)
}

/// Processes a single HTTP/1.1 request from `reader` and writes the HTTP/1.1 response (or SSE stream) to `writer`.
pub fn handle_http_rw<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    state: &ServerState,
) -> std::io::Result<()> {
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return send_error(writer, "400 Bad Request", "malformed HTTP request line", "invalid_request_error");
    }
    let method = parts[0];
    let raw_path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("Content-Length")
        {
            content_length = v.trim().parse::<usize>().unwrap_or(0);
        }
    }

    if content_length > 16 * 1024 * 1024 {
        return send_error(writer, "413 Payload Too Large", "request body exceeds 16 MiB limit", "invalid_request_error");
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    if method == "OPTIONS" {
        let resp = format!(
            "HTTP/1.1 204 No Content\r\n\
             Content-Length: 0\r\n\
             Connection: close\r\n\
             {}\
             \r\n",
            cors_headers()
        );
        writer.write_all(resp.as_bytes())?;
        return writer.flush();
    }

    if method == "GET" && raw_path == "/health" {
        let vram_mib = Engine::init()
            .and_then(|e| e.memory_stats())
            .map(|m| m.vram_used / (1024 * 1024))
            .unwrap_or(0);
        let payload = format!(
            "{{\"status\":\"ok\",\"model\":{},\"adapter\":{},\"backend\":{},\"vram_mib\":{}}}",
            escape_json_str(&state.model_name),
            escape_json_str(&state.adapter_name),
            escape_json_str(&state.backend_name),
            vram_mib
        );
        return send_json_response(writer, "200 OK", &payload);
    }

    if method == "GET" && raw_path == "/v1/models" {
        let created = unix_timestamp();
        let payload = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"hc4x\"}}]}}",
            escape_json_str(&state.model_name),
            created
        );
        return send_json_response(writer, "200 OK", &payload);
    }

    if method == "POST" && raw_path == "/v1/chat/completions" {
        return handle_chat_completions(writer, state, &body);
    }

    send_error(writer, "404 Not Found", "endpoint not found", "invalid_request_error")
}

struct ChatCompletionParams {
    messages: Vec<ChatMessage>,
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repeat_penalty: f32,
    seed: u64,
    stream: bool,
    stops: Vec<String>,
}

fn parse_chat_request(body: &[u8]) -> Result<ChatCompletionParams, String> {
    let text = std::str::from_utf8(body).map_err(|_| "request body is not valid UTF-8".to_owned())?;
    let json = JsonValue::parse(text).map_err(|e| format!("invalid JSON body: {e:?}"))?;

    let msg_arr = json
        .get("messages")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing or non-array `messages` field".to_owned())?;
    if msg_arr.is_empty() {
        return Err("`messages` array must contain at least one message".to_owned());
    }

    let mut messages = Vec::with_capacity(msg_arr.len());
    for item in msg_arr {
        let role_str = item
            .get("role")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "each message requires string `role`".to_owned())?;
        let content = item
            .get("content")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "each message requires string `content`".to_owned())?;
        let role = match role_str.to_ascii_lowercase().as_str() {
            "system" => ChatRole::System,
            "assistant" => ChatRole::Assistant,
            "user" => ChatRole::User,
            _ => return Err(format!("unsupported message role: {role_str}")),
        };
        messages.push(ChatMessage {
            role,
            content: content.to_owned(),
        });
    }

    let max_tokens = json
        .get("max_tokens")
        .and_then(JsonValue::as_usize)
        .unwrap_or(256);
    let temperature = json
        .get("temperature")
        .and_then(JsonValue::as_f32)
        .unwrap_or(0.0);
    let top_k = json.get("top_k").and_then(JsonValue::as_usize).unwrap_or(40);
    let top_p = json.get("top_p").and_then(JsonValue::as_f32).unwrap_or(0.95);
    let repeat_penalty = json
        .get("repeat_penalty")
        .and_then(JsonValue::as_f32)
        .unwrap_or(1.0);
    let seed = json.get("seed").and_then(JsonValue::as_u64).unwrap_or(42);
    let stream = json.get("stream").and_then(JsonValue::as_bool).unwrap_or(false);

    let mut stops = Vec::new();
    if let Some(stop_val) = json.get("stop") {
        if let Some(s) = stop_val.as_str() {
            stops.push(s.to_owned());
        } else if let Some(arr) = stop_val.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    stops.push(s.to_owned());
                }
            }
        }
    }

    Ok(ChatCompletionParams {
        messages,
        max_tokens,
        temperature,
        top_k,
        top_p,
        repeat_penalty,
        seed,
        stream,
        stops,
    })
}

fn handle_chat_completions<W: Write>(
    stream: &mut W,
    state: &ServerState,
    body: &[u8],
) -> std::io::Result<()> {
    let params = match parse_chat_request(body) {
        Ok(p) => p,
        Err(msg) => return send_error(stream, "400 Bad Request", &msg, "invalid_request_error"),
    };

    let req_seq = state.req_counter.fetch_add(1, Ordering::Relaxed);
    let created = unix_timestamp();
    let cmpl_id = format!("chatcmpl-{created}-{req_seq}");

    let gen_cfg = GenerationConfig {
        max_new_tokens: params.max_tokens,
        sampler: SamplerConfig {
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
            repeat_penalty: params.repeat_penalty,
            seed: params.seed,
        },
        stop_token_ids: state.default_stop_ids.clone(),
        enable_auto_morph: true,
        distributed_ranks: state.distributed_ranks,
        host_cpu: HostCpuProfile::disabled(),
    };

    let Ok(mut guard) = state.engine.lock() else {
        return send_error(stream, "500 Internal Server Error", "engine lock poisoned", "server_error");
    };
    let ServerEngineState {
        ref mut runner,
        ref tokenizer,
        template,
    } = *guard;
    runner.reset_kv_cache();
    let prompt_ids = build_prompt_tokens(tokenizer, template, &params.messages);

    if params.stream {
        let header = format!(
            "HTTP/1.1 200 OK\r\n\
             Content-Type: text/event-stream\r\n\
             Cache-Control: no-cache\r\n\
             Connection: close\r\n\
             {}\
             \r\n",
            cors_headers()
        );
        stream.write_all(header.as_bytes())?;

        let init_chunk = format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n",
            escape_json_str(&cmpl_id),
            created,
            escape_json_str(&state.model_name)
        );
        stream.write_all(init_chunk.as_bytes())?;
        stream.flush()?;

        let mut socket_alive = true;
        let gen_res = runner.generate_stream(tokenizer, &prompt_ids, &gen_cfg, &params.stops, |chunk| {
            let line = format!(
                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                escape_json_str(&cmpl_id),
                created,
                escape_json_str(&state.model_name),
                escape_json_str(chunk)
            );
            if stream.write_all(line.as_bytes()).is_err() || stream.flush().is_err() {
                socket_alive = false;
                return false;
            }
            true
        });

        if !socket_alive {
            return Ok(());
        }
        let finish_reason = match gen_res {
            Ok((_, stats)) => stats.finish_reason,
            Err(_) => "stop".to_owned(),
        };
        let end_chunk = format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}\n\n\
             data: [DONE]\n\n",
            escape_json_str(&cmpl_id),
            created,
            escape_json_str(&state.model_name),
            escape_json_str(&finish_reason)
        );
        let _ = stream.write_all(end_chunk.as_bytes());
        let _ = stream.flush();
        return Ok(());
    }

    match runner.generate_stream(tokenizer, &prompt_ids, &gen_cfg, &params.stops, |_| true) {
        Ok((text, stats)) => {
            let total_toks = stats.prompt_tokens + stats.generated_tokens;
            let body = format!(
                "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"hc4x_timings\":{{\"prefill_ms\":{:.2},\"decode_ms\":{:.2},\"prefill_tok_s\":{:.2},\"decode_tok_s\":{:.2}}}}}",
                escape_json_str(&cmpl_id),
                created,
                escape_json_str(&state.model_name),
                escape_json_str(&text),
                escape_json_str(&stats.finish_reason),
                stats.prompt_tokens,
                stats.generated_tokens,
                total_toks,
                stats.prefill_ms,
                stats.decode_ms,
                stats.prefill_tok_per_sec,
                stats.decode_tok_per_sec
            );
            send_json_response(stream, "200 OK", &body)
        }
        Err(e) => send_error(
            stream,
            "500 Internal Server Error",
            &format!("inference failed: {e:?}"),
            "server_error",
        ),
    }
}
