//! End-to-end tests for `hc4x-cli`:
//! - OpenAI HTTP/1.1 `serve` endpoint verification (`OPTIONS`, `/health`, `/v1/models`,
//!   `POST /v1/chat/completions` both `stream=false` and `stream=true` SSE parity + `400 Bad Request`)
//! - `bench --quick` JSON & HARDWARE.md Markdown row verification
//! - `hc4x run` binary subprocess invocation on a synthetic GGUF model

use std::fs;
use std::io::{Cursor, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use hc4rs::io::gguf::{GgufValue, GgufWriter};
use hc4rs::QuantType;
use hc4x_cli::args::{BenchArgs, ChatTemplateArg, ServeArgs};
use hc4x_cli::cmd_bench::run_bench;
use hc4x_cli::cmd_serve::{ServerState, bind_server, handle_http_rw};
use hc4x_llm::JsonValue;

const VOCAB: usize = 64;
const HIDDEN: usize = 256;
const INTER: usize = 256;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0 {
        return sign;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        return sign;
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

fn make_q4_k_bytes(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let blocks_per_row = cols / 256;
    let mut bytes = Vec::with_capacity(rows * blocks_per_row * 144);
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng >> 32
    };
    for _ in 0..(rows * blocks_per_row) {
        let d_bits = f32_to_f16_bits(0.02 + ((next_u() % 5) as f32) * 0.004);
        let dmin_bits = f32_to_f16_bits(0.01);
        bytes.extend_from_slice(&d_bits.to_le_bytes());
        bytes.extend_from_slice(&dmin_bits.to_le_bytes());
        let mut scales = [1u8; 12];
        for s in &mut scales {
            *s = ((next_u() % 5) + 1) as u8;
        }
        bytes.extend_from_slice(&scales);
        for _ in 0..128 {
            bytes.push((next_u() & 0xFF) as u8);
        }
    }
    bytes
}

fn make_q6_k_bytes(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let blocks_per_row = cols / 256;
    let mut bytes = Vec::with_capacity(rows * blocks_per_row * 210);
    let mut rng = seed ^ 0xA076_1D64_78BD_642F;
    let mut next_u = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        rng >> 32
    };
    for _ in 0..(rows * blocks_per_row) {
        for _ in 0..128 {
            bytes.push((next_u() & 0xFF) as u8);
        }
        for _ in 0..64 {
            bytes.push((next_u() & 0xFF) as u8);
        }
        for _ in 0..16 {
            bytes.push((((next_u() % 7) as i8) - 3) as u8);
        }
        let d_bits = f32_to_f16_bits(0.02);
        bytes.extend_from_slice(&d_bits.to_le_bytes());
    }
    bytes
}

fn build_synthetic_qwen2_gguf(path: &Path) {
    let mut vocab: Vec<GgufValue> = Vec::with_capacity(VOCAB);
    vocab.push(GgufValue::String("<|endoftext|>".into()));
    vocab.push(GgufValue::String("<|im_start|>".into()));
    vocab.push(GgufValue::String("<|im_end|>".into()));
    let seed_words = ["user", "assistant", "system", "\n", "hi", "hello", "ok", "world"];
    for (i, w) in seed_words.iter().enumerate() {
        let _ = i;
        vocab.push(GgufValue::String((*w).into()));
    }
    for i in vocab.len()..VOCAB {
        vocab.push(GgufValue::String(format!("w{i}")));
    }

    let mut token_types = vec![1u32; VOCAB];
    token_types[0] = 3;
    token_types[1] = 3;
    token_types[2] = 3;

    let mut w = GgufWriter::new();
    w.set_metadata("general.architecture", GgufValue::String("qwen2".into()));
    w.set_metadata("qwen2.vocab_size", GgufValue::U32(VOCAB as u32));
    w.set_metadata("qwen2.embedding_length", GgufValue::U32(HIDDEN as u32));
    w.set_metadata("qwen2.feed_forward_length", GgufValue::U32(INTER as u32));
    w.set_metadata("qwen2.block_count", GgufValue::U32(1));
    w.set_metadata("qwen2.attention.head_count", GgufValue::U32(HEADS as u32));
    w.set_metadata("qwen2.attention.head_count_kv", GgufValue::U32(KV_HEADS as u32));
    w.set_metadata("qwen2.attention.key_length", GgufValue::U32(HEAD_DIM as u32));
    w.set_metadata("qwen2.attention.layer_norm_rms_epsilon", GgufValue::F32(1e-5));
    w.set_metadata("qwen2.rope.freq_base", GgufValue::F32(100_000.0));
    w.set_metadata("qwen2.context_length", GgufValue::U32(128));
    w.set_metadata("tokenizer.ggml.model", GgufValue::String("gpt2".into()));
    w.set_metadata("tokenizer.ggml.tokens", GgufValue::Array(vocab));
    w.set_metadata("tokenizer.ggml.merges", GgufValue::Array(vec![]));
    w.set_metadata(
        "tokenizer.ggml.token_type",
        GgufValue::Array(token_types.into_iter().map(GgufValue::U32).collect()),
    );
    w.set_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(0));
    w.set_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(2));

    let ones = vec![1.0f32; HIDDEN];
    w.add_quantized(
        "token_embd.weight",
        &[VOCAB, HIDDEN],
        QuantType::Q6_K,
        make_q6_k_bytes(VOCAB, HIDDEN, 1),
    )
    .unwrap();
    w.add_quantized(
        "output.weight",
        &[VOCAB, HIDDEN],
        QuantType::Q6_K,
        make_q6_k_bytes(VOCAB, HIDDEN, 2),
    )
    .unwrap();
    w.add_f32("output_norm.weight", &[HIDDEN], &ones).unwrap();
    w.add_f32("blk.0.attn_norm.weight", &[HIDDEN], &ones).unwrap();
    w.add_quantized(
        "blk.0.attn_q.weight",
        &[HIDDEN, HIDDEN],
        QuantType::Q4_K,
        make_q4_k_bytes(HIDDEN, HIDDEN, 3),
    )
    .unwrap();
    w.add_quantized(
        "blk.0.attn_k.weight",
        &[KV_HEADS * HEAD_DIM, HIDDEN],
        QuantType::Q4_K,
        make_q4_k_bytes(KV_HEADS * HEAD_DIM, HIDDEN, 4),
    )
    .unwrap();
    w.add_quantized(
        "blk.0.attn_v.weight",
        &[KV_HEADS * HEAD_DIM, HIDDEN],
        QuantType::Q4_K,
        make_q4_k_bytes(KV_HEADS * HEAD_DIM, HIDDEN, 5),
    )
    .unwrap();
    w.add_quantized(
        "blk.0.attn_output.weight",
        &[HIDDEN, HIDDEN],
        QuantType::Q4_K,
        make_q4_k_bytes(HIDDEN, HIDDEN, 6),
    )
    .unwrap();
    w.add_f32("blk.0.ffn_norm.weight", &[HIDDEN], &ones).unwrap();
    w.add_quantized(
        "blk.0.ffn_gate.weight",
        &[INTER, HIDDEN],
        QuantType::Q4_K,
        make_q4_k_bytes(INTER, HIDDEN, 7),
    )
    .unwrap();
    w.add_quantized(
        "blk.0.ffn_up.weight",
        &[INTER, HIDDEN],
        QuantType::Q4_K,
        make_q4_k_bytes(INTER, HIDDEN, 8),
    )
    .unwrap();
    w.add_quantized(
        "blk.0.ffn_down.weight",
        &[HIDDEN, INTER],
        QuantType::Q4_K,
        make_q4_k_bytes(HIDDEN, INTER, 9),
    )
    .unwrap();
    w.write_to_file(path).unwrap();
}

fn send_http(addr: SocketAddr, state: &ServerState, req: &str) -> (String, String, String) {
    let raw = match TcpStream::connect(addr) {
        Ok(mut stream) => {
            stream.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
            stream.write_all(req.as_bytes()).unwrap();
            stream.flush().unwrap();
            let mut buf = Vec::new();
            stream.read_to_end(&mut buf).unwrap();
            buf
        }
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            // Windows AppContainer sandbox may forbid loopback TcpStream::connect; exercise the exact HTTP/1.1 handler in-process.
            let mut reader = Cursor::new(req.as_bytes());
            let mut buf = Vec::new();
            handle_http_rw(&mut reader, &mut buf, state).unwrap();
            buf
        }
        Err(e) => panic!("unexpected TCP connect failure: {e:?}"),
    };
    let full = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = full.split_once("\r\n\r\n").unwrap_or((&full, ""));
    let status = head.lines().next().unwrap_or("").to_owned();
    (status, head.to_owned(), body.to_owned())
}

#[test]
fn serve_openai_http_stream_and_nonstream_e2e() {
    let mut path = std::env::temp_dir();
    path.push("hc4x_cli_test_serve.gguf");
    build_synthetic_qwen2_gguf(&path);

    let serve_args = ServeArgs {
        model: path.to_string_lossy().into_owned(),
        host: "127.0.0.1".to_owned(),
        port: 0,
        model_name: Some("test-qwen2-q4k".to_owned()),
        max_seq_len: 128,
        dtype: hc4rs::DType::F32,
        kv_dtype: hc4rs::DType::F16,
        chat_template: ChatTemplateArg::ChatMl,
        distributed: None,
    };
    let state = Arc::new(ServerState::from_model_path(&path, &serve_args).unwrap());
    let stop = Arc::new(AtomicBool::new(false));
    let (addr, handle) = bind_server("127.0.0.1", 0, Arc::clone(&state), Arc::clone(&stop)).unwrap();

    // 1. OPTIONS CORS preflight
    let (st_opt, hdr_opt, _) = send_http(
        addr,
        &state,
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(st_opt.contains("204"), "expected 204, got {st_opt}");
    assert!(hdr_opt.contains("Access-Control-Allow-Origin: *"));

    // 2. GET /health
    let (st_h, _, body_h) = send_http(addr, &state, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(st_h.contains("200"), "expected 200, got {st_h}");
    let health_json = JsonValue::parse(&body_h).unwrap();
    assert_eq!(health_json.get("status").and_then(JsonValue::as_str), Some("ok"));

    // 3. GET /v1/models
    let (st_m, _, body_m) = send_http(addr, &state, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(st_m.contains("200"), "expected 200, got {st_m}");
    let models_json = JsonValue::parse(&body_m).unwrap();
    let listed_id = models_json
        .get("data")
        .and_then(JsonValue::as_array)
        .and_then(|a| a.first())
        .and_then(|m| m.get("id"))
        .and_then(JsonValue::as_str);
    assert_eq!(listed_id, Some("test-qwen2-q4k"));

    // 4. POST /v1/chat/completions (non-streaming)
    let req_payload = r#"{"model":"test-qwen2-q4k","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0.0,"stream":false}"#;
    let http_nonstream = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        req_payload.len(),
        req_payload
    );
    let (st_ns, _, body_ns) = send_http(addr, &state, &http_nonstream);
    assert!(st_ns.contains("200"), "expected 200, got {st_ns}: {body_ns}");
    let ns_json = JsonValue::parse(&body_ns).unwrap();
    let ns_choice = &ns_json.get("choices").unwrap().as_array().unwrap()[0];
    assert_eq!(
        ns_choice
            .get("message")
            .unwrap()
            .get("role")
            .and_then(JsonValue::as_str),
        Some("assistant")
    );
    let ns_content = ns_choice
        .get("message")
        .unwrap()
        .get("content")
        .and_then(JsonValue::as_str)
        .unwrap()
        .to_owned();
    assert!(
        ns_json
            .get("usage")
            .unwrap()
            .get("completion_tokens")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0)
            > 0
    );
    assert!(
        ns_json
            .get("hc4x_timings")
            .unwrap()
            .get("decode_tok_s")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0)
            > 0.0
    );

    // 5. POST /v1/chat/completions (SSE streaming)
    let stream_payload = r#"{"model":"test-qwen2-q4k","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0.0,"stream":true}"#;
    let http_stream = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        stream_payload.len(),
        stream_payload
    );
    let (st_ss, hdr_ss, body_ss) = send_http(addr, &state, &http_stream);
    assert!(st_ss.contains("200"), "expected 200, got {st_ss}");
    assert!(hdr_ss.to_ascii_lowercase().contains("text/event-stream"));
    assert!(body_ss.contains("data: [DONE]"));

    let mut sse_concat = String::new();
    let mut saw_finish = false;
    for line in body_ss.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        let chunk = JsonValue::parse(data).unwrap();
        let choice = &chunk.get("choices").unwrap().as_array().unwrap()[0];
        if let Some(piece) = choice
            .get("delta")
            .and_then(|d| d.get("content"))
            .and_then(JsonValue::as_str)
        {
            sse_concat.push_str(piece);
        }
        if let Some(fr) = choice.get("finish_reason").and_then(JsonValue::as_str)
            && !fr.is_empty()
        {
            saw_finish = true;
        }
    }
    assert!(saw_finish, "SSE stream did not emit finish_reason chunk");
    assert_eq!(
        sse_concat, ns_content,
        "concatenated SSE chunks must match non-streaming response exactly"
    );

    // 6. POST invalid JSON & missing messages -> 400 Bad Request without crashing
    let bad_http = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4\r\n\r\n{bad";
    let (st_bad, _, body_bad) = send_http(addr, &state, bad_http);
    assert!(st_bad.contains("400"), "expected 400, got {st_bad}");
    let err_json = JsonValue::parse(&body_bad).unwrap();
    assert_eq!(
        err_json
            .get("error")
            .unwrap()
            .get("type")
            .and_then(JsonValue::as_str),
        Some("invalid_request_error")
    );

    let missing_msgs = r#"{"model":"test"}"#;
    let missing_http = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
        missing_msgs.len(),
        missing_msgs
    );
    let (st_miss, _, _) = send_http(addr, &state, &missing_http);
    assert!(st_miss.contains("400"), "expected 400, got {st_miss}");

    stop.store(true, Ordering::Release);
    handle.join().unwrap();
    let _ = fs::remove_file(&path);
}

#[test]
fn bench_quick_markdown_and_json_e2e() {
    let report = run_bench(&BenchArgs {
        quick: true,
        model: None,
        ranks: Some(2),
        include_cpu: true,
        json: false,
    })
    .unwrap();

    assert!(report.fp32_gemm_tflops > 0.0);
    assert!(report.f16_gemv_gbps > 0.0);
    assert!(report.q8_0_gemv_gbps > 0.0);
    assert!(report.q4_k_gemv_gbps > 0.0);

    let json = JsonValue::parse(&report.to_json_string()).unwrap();
    assert!(
        json.get("fp32_gemm")
            .unwrap()
            .get("tflops")
            .and_then(JsonValue::as_f64)
            .unwrap()
            > 0.0
    );
    let row = report.to_markdown_row();
    assert!(row.starts_with("| ") && row.ends_with(" |"));
    assert_eq!(row.matches('|').count(), 9);
}

#[test]
fn run_subcommand_on_synthetic_gguf_e2e() {
    let mut path = std::env::temp_dir();
    path.push("hc4x_cli_test_run.gguf");
    build_synthetic_qwen2_gguf(&path);

    let bin = env!("CARGO_BIN_EXE_hc4x");
    let output = Command::new(bin)
        .args([
            "run",
            &path.to_string_lossy(),
            "--prompt",
            "hi",
            "--max-tokens",
            "4",
            "--no-stats",
        ])
        .output()
        .unwrap();

    let _ = fs::remove_file(&path);
    assert!(
        output.status.success(),
        "hc4x run failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(!stdout.trim().is_empty(), "expected non-empty generated stdout");
}
