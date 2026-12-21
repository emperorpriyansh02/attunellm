//! The HTTP server end to end on the CPU: the tiny Llama fixture behind real
//! HTTP, with a tokenizer whose 96 tokens are printable ASCII and newline.
//! Every answer is checked against the model called directly.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;

use attunellm_cli::server::chat::{ChatTemplate, Message};
use attunellm_cli::server::{self, EngineFacts, EngineThread, LiveEngine, Served};
use attunellm_core::{
    BatchLanguageModel, LiveIo, SchedulerConfig, TextTokenizer, TokenizerError, generate,
    serve_live,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig};
use attunellm_quant::DequantRegistry;
use serde_json::{Value, json};

/// Token i is the character 32 + i; token 95 is a newline.
struct Ascii;

impl TextTokenizer for Ascii {
    fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        text.chars()
            .map(|c| match c {
                '\n' => Ok(95),
                ' '..='~' => Ok(c as u32 - 32),
                _ => Err(TokenizerError(format!("{c:?} is not ASCII"))),
            })
            .collect()
    }
    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        Ok(ids
            .iter()
            .map(|&i| {
                if i == 95 {
                    '\n'
                } else {
                    char::from(32 + i as u8)
                }
            })
            .collect())
    }
}

/// A chat template short enough for the tiny model's 64 positions.
const SHORT: &str = "{% for m in messages %}{{ m.role[0] }}:{{ m.content }}\n{% endfor %}a:";

fn tiny(max_batch: usize) -> Llama<CpuBackend> {
    let dir: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "attunellm-model",
        "tests",
        "fixtures",
        "tiny_llama",
    ]
    .iter()
    .collect();
    let config =
        LlamaConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let layout = KvLayout::for_batch(max_batch, 64, 4);
    Llama::load(
        CpuBackend,
        &file,
        &DequantRegistry::with_defaults(),
        config,
        layout,
    )
    .unwrap()
}

struct Tiny(Llama<CpuBackend>);

impl LiveEngine for Tiny {
    fn facts(&self) -> EngineFacts {
        EngineFacts {
            max_context: BatchLanguageModel::max_context(&self.0),
            stop: Vec::new(),
            description: "tiny".into(),
        }
    }
    fn serve(&mut self, io: &mut dyn LiveIo) {
        let config = SchedulerConfig::for_model(&self.0);
        serve_live(&mut self.0, config, io);
    }
}

/// A running server; stops when dropped.
struct Running {
    port: u16,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.stop.take().unwrap().send(());
        self.thread.take().unwrap().join().unwrap();
    }
}

fn start(stop_ids: Vec<u32>, max_batch: usize) -> Running {
    let engine =
        EngineThread::start(move || Ok(Box::new(Tiny(tiny(max_batch))) as Box<dyn LiveEngine>))
            .unwrap();
    let served = Served {
        name: "tiny".into(),
        tokenizer: Arc::new(Ascii),
        chat: ChatTemplate::new(SHORT, "", "", true).unwrap(),
        stop: stop_ids,
    };
    let router = server::router(served, &engine);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let thread = std::thread::spawn(move || {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let listener = tokio::net::TcpListener::from_std(listener).unwrap();
            server::run(listener, router, async {
                let _ = stopped.await;
            })
            .await
            .unwrap();
        });
        engine.stop();
    });
    Running {
        port,
        stop: Some(stop),
        thread: Some(thread),
    }
}

/// One HTTP/1.1 request; returns the status and the body (de-chunked).
fn http(port: u16, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    let raw = String::from_utf8(raw).unwrap();
    let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    let body = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        let mut out = String::new();
        let mut rest = rest;
        loop {
            let (size, after) = rest.split_once("\r\n").unwrap();
            let size = usize::from_str_radix(size.trim(), 16).unwrap();
            if size == 0 {
                break;
            }
            out.push_str(&after[..size]);
            rest = &after[size + 2..];
        }
        out
    } else {
        rest.to_string()
    };
    (status, body)
}

fn post(port: u16, path: &str, body: Value) -> (u16, Value) {
    let (status, text) = http(port, "POST", path, &body.to_string());
    (
        status,
        serde_json::from_str(&text).unwrap_or(Value::String(text)),
    )
}

/// The data of every server-sent event in a body.
fn events(body: &str) -> Vec<String> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data: ").map(str::to_string))
        .collect()
}

/// What the model generates greedily for `prompt`, decoded.
fn expected(prompt: &str, n: usize) -> (Vec<u32>, String) {
    let ids = Ascii.encode(prompt).unwrap();
    let out = generate(&mut tiny(1), &ids, n, &[]).unwrap();
    let text = Ascii.decode(&out).unwrap();
    (out, text)
}

fn greedy(prompt: &str, max_tokens: usize) -> Value {
    json!({"model": "tiny", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0})
}

#[test]
fn health_and_models() {
    let s = start(Vec::new(), 4);
    assert_eq!(http(s.port, "GET", "/health", "").0, 200);
    let (status, body) = http(s.port, "GET", "/v1/models", "");
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 200);
    assert_eq!(body["data"][0]["id"], "tiny");
    assert_eq!(body["data"][0]["max_model_len"], 64);
}

#[test]
fn a_completion_is_the_models_greedy_text() {
    let s = start(Vec::new(), 4);
    let (_, want) = expected("Hello, world", 12);
    let (status, body) = post(s.port, "/v1/completions", greedy("Hello, world", 12));
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["choices"][0]["text"], want);
    assert_eq!(body["choices"][0]["finish_reason"], "length");
    assert_eq!(
        body["usage"],
        json!({"prompt_tokens": 12, "completion_tokens": 12, "total_tokens": 24})
    );
}

#[test]
fn a_stream_says_the_same_in_pieces() {
    let s = start(Vec::new(), 4);
    let (_, want) = expected("Once upon", 15);
    let mut body = greedy("Once upon", 15);
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    let (status, raw) = http(s.port, "POST", "/v1/completions", &body.to_string());
    assert_eq!(status, 200);
    let data = events(&raw);
    assert_eq!(data.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = data[..data.len() - 1]
        .iter()
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    let text: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(text, want);
    assert!(chunks.len() > 3, "streamed in pieces");
    let finish = &chunks[chunks.len() - 2];
    assert_eq!(finish["choices"][0]["finish_reason"], "length");
    assert_eq!(chunks.last().unwrap()["usage"]["completion_tokens"], 15);
}

#[test]
fn a_stop_string_ends_the_text_before_it() {
    let s = start(Vec::new(), 4);
    let (_, want) = expected("abc", 20);
    let stop: String = want.chars().skip(5).take(2).collect();
    let cut = want.find(&stop).unwrap();
    let mut body = greedy("abc", 20);
    body["stop"] = json!([stop]);
    let (_, body) = post(s.port, "/v1/completions", body);
    assert_eq!(body["choices"][0]["text"], want[..cut]);
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
}

#[test]
fn an_end_of_sequence_token_ends_the_request_unless_ignored() {
    let (ids, want) = expected("xyz", 10);
    let s = start(vec![ids[3]], 4);
    let first = ids.iter().position(|&t| t == ids[3]).unwrap();
    let (_, body) = post(s.port, "/v1/completions", greedy("xyz", 10));
    assert_eq!(
        body["choices"][0]["text"],
        Ascii.decode(&ids[..first]).unwrap()
    );
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["completion_tokens"], first + 1);
    let mut ignore = greedy("xyz", 10);
    ignore["ignore_eos"] = json!(true);
    let (_, body) = post(s.port, "/v1/completions", ignore);
    assert_eq!(body["choices"][0]["text"], want);
}

#[test]
fn requests_served_together_each_get_their_own_text() {
    let s = start(Vec::new(), 4);
    let prompts: [&'static str; 6] = ["one", "two two", "three!", "4", "fifty five", "six?"];
    let port = s.port;
    let threads: Vec<_> = prompts
        .into_iter()
        .map(|p| std::thread::spawn(move || post(port, "/v1/completions", greedy(p, 14)).1))
        .collect();
    for (p, t) in prompts.iter().zip(threads) {
        let body = t.join().unwrap();
        assert_eq!(body["choices"][0]["text"], expected(p, 14).1, "{p}");
    }
}

#[test]
fn chat_renders_the_template_then_completes() {
    let s = start(Vec::new(), 4);
    let messages = vec![
        Message {
            role: "system".into(),
            content: "Be brief.".into(),
        },
        Message {
            role: "user".into(),
            content: "Hi".into(),
        },
    ];
    let prompt = ChatTemplate::new(SHORT, "", "", true)
        .unwrap()
        .render(&messages)
        .unwrap();
    let (_, want) = expected(&prompt, 8);
    let body = json!({"model": "tiny", "temperature": 0, "max_tokens": 8, "messages": [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]});
    let (status, body) = post(s.port, "/v1/chat/completions", body.clone());
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
    assert_eq!(body["choices"][0]["message"]["content"], want);
    let mut stream = json!({"model": "tiny", "temperature": 0, "max_tokens": 8, "stream": true,
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]});
    stream["max_completion_tokens"] = json!(8);
    let (_, raw) = http(s.port, "POST", "/v1/chat/completions", &stream.to_string());
    let data = events(&raw);
    let chunks: Vec<Value> = data[..data.len() - 1]
        .iter()
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(chunks[0]["object"], "chat.completion.chunk");
    let text: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, want);
}

#[test]
fn bad_requests_get_openai_errors() {
    let s = start(Vec::new(), 4);
    let long = "x".repeat(60);
    for body in [
        greedy(&long, 10), // 70 tokens > 64
        json!({"model": "tiny", "prompt": "a", "n": 2}),
        json!({"model": "other", "prompt": "a"}),
        json!({"model": "tiny", "prompt": "é"}), // not in the vocabulary
        json!({"model": "tiny"}),                // no prompt
    ] {
        let (status, err) = post(s.port, "/v1/completions", body.clone());
        assert_eq!(status, 400, "{body}");
        assert_eq!(err["error"]["type"], "BadRequestError", "{err}");
        assert!(
            err["error"]["message"]
                .as_str()
                .is_some_and(|m| !m.is_empty())
        );
    }
    let (status, err) = post(s.port, "/v1/completions", greedy(&long, 10));
    assert_eq!(status, 400);
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("maximum context length is 64")
    );
    let (status, _) = http(s.port, "POST", "/v1/completions", "{not json");
    assert_eq!(status, 400);
}

#[test]
fn a_client_that_leaves_frees_its_place() {
    // One sequence at a time: if the abandoned request kept running, the
    // next one would wait for all of it.
    let s = start(Vec::new(), 1);
    let mut body = greedy("leave", 50);
    body["stream"] = json!(true);
    let mut c = TcpStream::connect(("127.0.0.1", s.port)).unwrap();
    let text = body.to_string();
    write!(
        c,
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{text}",
        text.len()
    )
    .unwrap();
    let mut first = [0u8; 64];
    let _ = c.read(&mut first).unwrap();
    drop(c);
    let (_, want) = expected("stay", 5);
    let (status, body) = post(s.port, "/v1/completions", greedy("stay", 5));
    assert_eq!(status, 200);
    assert_eq!(body["choices"][0]["text"], want);
}
