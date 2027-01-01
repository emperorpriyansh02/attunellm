//! The HTTP server end to end on the CPU: the tiny Llama fixture behind real
//! HTTP, with a tokenizer whose 96 tokens are printable ASCII and newline.
//! Every answer is checked against the model called directly.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;

use attunellm_cli::server::chat::{ChatTemplate, Message};
use attunellm_cli::server::tools::Effort;
use attunellm_cli::server::{self, EngineFacts, EngineThread, LiveEngine, Served};
use attunellm_core::{
    BatchLanguageModel, Command, Event, GenerateError, LiveIo, SchedulerConfig, TextTokenizer,
    TokenText, TokenizerError, generate, logits_along, serve_live,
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
    fn token_texts(&self) -> Result<Vec<Option<TokenText>>, TokenizerError> {
        let texts = (0..96).map(|t| TokenText::Bytes(self.decode(&[t]).unwrap().into()));
        let end = TokenText::Special("<end>".into());
        Ok(texts.chain([end]).map(Some).collect())
    }
}

/// `Ascii` with a token for each thinking marker, as Qwen's has.
struct Marked;

impl TextTokenizer for Marked {
    fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let marked = text
            .replace("</think>", "\u{2}")
            .replace("<think>", "\u{1}");
        let ids = marked.split_inclusive(['\u{1}', '\u{2}']).map(|part| {
            let text = part.trim_end_matches(['\u{1}', '\u{2}']);
            let marker = part[text.len()..].bytes().map(|b| 96 + u32::from(b));
            Ok(Ascii.encode(text)?.into_iter().chain(marker).collect())
        });
        Ok(ids.collect::<Result<Vec<Vec<u32>>, _>>()?.concat())
    }
    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let texts = ids.iter().map(|&id| match id {
            97 => Ok("<think>".to_string()),
            98 => Ok("</think>".to_string()),
            id => Ascii.decode(&[id]),
        });
        texts.collect()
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
            vocab_size: BatchLanguageModel::vocab_size(&self.0),
            stop: Vec::new(),
            description: "tiny".into(),
            sees: false,
        }
    }
    fn serve(&mut self, io: &mut dyn LiveIo) {
        let config = SchedulerConfig::for_model(&self.0);
        serve_live(&mut self.0, config, io);
    }
}

/// An engine that answers every request with the same text, then a stop
/// token (96), and keeps the last prompt. An answer that breaks the form
/// asked for ends in `#` where it does.
struct Scripted {
    answer: String,
    prompt: Arc<std::sync::Mutex<String>>,
}

impl LiveEngine for Scripted {
    fn facts(&self) -> EngineFacts {
        EngineFacts {
            max_context: 10_000,
            vocab_size: 99, // with the end token and the markers
            stop: Vec::new(),
            description: "scripted".into(),
            sees: false,
        }
    }
    fn serve(&mut self, io: &mut dyn LiveIo) {
        let mut commands = Vec::new();
        loop {
            io.receive(true, &mut commands);
            for command in commands.drain(..) {
                let request = match command {
                    Command::Submit(r) => r,
                    Command::Abort(_) => continue,
                    Command::Stop => return,
                };
                *self.prompt.lock().unwrap() = Marked.decode(&request.prompt).unwrap();
                let mut tokens = match &request.sampling.thought {
                    // As the scheduler goes by it.
                    Some(limit) => {
                        let own = Marked.encode(&self.answer).unwrap();
                        let (mut at, mut own) = (limit.start(), own.into_iter());
                        let next = || {
                            let token = limit.forced(at).or_else(|| own.next())?;
                            at = limit.next(at, token);
                            Some(token)
                        };
                        std::iter::from_fn(next).collect()
                    }
                    None => Ascii.encode(&self.answer).unwrap(),
                };
                tokens.push(96);
                if let Some(form) = &request.sampling.constraint {
                    let mut state = form.0.start();
                    let broken = tokens.iter().position(|&t| {
                        let ok = form.0.allowed(state)[t as usize / 64] >> (t % 64) & 1 == 1;
                        state = form.0.next(state, t);
                        !ok
                    });
                    if let Some(i) = broken {
                        tokens.truncate(i);
                        tokens.extend([3, 96]);
                    }
                }
                tokens.truncate(request.max_new);
                let sent = tokens.iter().all(|&token| {
                    io.emit(&Event::Token {
                        id: request.id,
                        token,
                        logprobs: None,
                    })
                });
                if sent {
                    io.emit(&Event::Finished {
                        id: request.id,
                        tokens,
                        preemptions: 0,
                        cached_tokens: 0,
                    });
                }
            }
        }
    }
}

/// An engine whose every step fails.
struct Broken;

impl LiveEngine for Broken {
    fn facts(&self) -> EngineFacts {
        EngineFacts {
            max_context: 64,
            vocab_size: 96,
            stop: Vec::new(),
            description: "broken".into(),
            sees: false,
        }
    }
    fn serve(&mut self, io: &mut dyn LiveIo) {
        let mut commands = Vec::new();
        loop {
            io.receive(true, &mut commands);
            for command in commands.drain(..) {
                match command {
                    Command::Submit(r) => {
                        io.fail(&[r.id], GenerateError::Model("the device fell over".into()))
                    }
                    Command::Abort(_) => {}
                    Command::Stop => return,
                }
            }
        }
    }
}

/// A server whose model writes `answer`, and where its prompts land.
fn scripted(template: &str, answer: &str) -> (Running, Arc<std::sync::Mutex<String>>) {
    thinking(template, answer, Arc::new(Ascii), Effort::Free)
}

/// The same with its tokenizer, and how much it thinks where not told.
fn thinking(
    template: &str,
    answer: &str,
    tokenizer: Arc<dyn TextTokenizer + Send + Sync>,
    effort: Effort,
) -> (Running, Arc<std::sync::Mutex<String>>) {
    let prompt = Arc::new(std::sync::Mutex::new(String::new()));
    let engine = Scripted {
        answer: answer.into(),
        prompt: prompt.clone(),
    };
    let engine = EngineThread::start(move || Ok(Box::new(engine) as Box<dyn LiveEngine>)).unwrap();
    (
        run_as(engine, template, vec![96], tokenizer, effort),
        prompt,
    )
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
    run(engine, SHORT, stop_ids)
}

fn run(engine: EngineThread, template: &str, stop_ids: Vec<u32>) -> Running {
    run_as(engine, template, stop_ids, Arc::new(Ascii), Effort::Free)
}

fn run_as(
    engine: EngineThread,
    template: &str,
    stop_ids: Vec<u32>,
    tokenizer: Arc<dyn TextTokenizer + Send + Sync>,
    thinking: Effort,
) -> Running {
    let served = Served {
        name: "tiny".into(),
        tokenizer,
        chat: ChatTemplate::new(template, "", "", true).unwrap(),
        stop: stop_ids,
        separate_reasoning: false,
        thinking,
        defaults: Default::default(),
        sight: None,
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
        json!({"prompt_tokens": 12, "completion_tokens": 12, "total_tokens": 24,
            "prompt_tokens_details": {"cached_tokens": 0}})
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
        Message::text("system", "Be brief."),
        Message::text("user", "Hi"),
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
        json!({"model": "tiny", "prompt": "a", "n": 0}),
        json!({"model": "tiny", "prompt": [1, 96]}), // the vocabulary ends at 95
        json!({"model": "tiny", "prompt": [[1], []]}),
        json!({"model": "tiny", "prompt": "a", "logit_bias": {"96": 1}}),
        json!({"model": "tiny", "prompt": "a", "max_tokens": u64::MAX}),
        json!({"model": "tiny", "prompt": "a", "temprature": 0}), // a misspelt field
        json!({"model": "tiny", "prompt": "é"}),                  // not in the vocabulary
        json!({"model": "tiny"}),                                 // no prompt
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
fn a_failing_engine_is_not_the_clients_fault() {
    let engine = EngineThread::start(|| Ok(Box::new(Broken) as Box<dyn LiveEngine>)).unwrap();
    let s = run(engine, "", Vec::new());
    for _ in 0..2 {
        let (status, err) = post(s.port, "/v1/completions", greedy("ab", 4));
        assert_eq!(status, 500, "{err}");
        let message = err["error"]["message"].as_str().unwrap();
        assert!(message.contains("the device fell over"), "{err}");
    }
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

// ---------------------------------------------------------------- after vLLM's
// tests/entrypoints/openai (test_completion.py, test_chat.py) and SGLang's
// test_openai_server.py, both Apache-2.0: the same promises, each checked
// against the model called directly.

/// The model's log-probabilities after `ids`, and the greedy token.
fn scores(ids: &[u32]) -> (Vec<f64>, usize) {
    let mut m = tiny(1);
    let rows = logits_along(&mut m, ids).unwrap();
    let row = &rows[rows.len() - m.vocab_size()..];
    let sum: f64 = row.iter().map(|&v| (v as f64).exp()).sum();
    let all: Vec<f64> = row.iter().map(|&v| v as f64 - sum.ln()).collect();
    let best = (0..all.len())
        .rev()
        .max_by(|&a, &b| all[a].total_cmp(&all[b]));
    (all, best.unwrap())
}

fn char_of(id: usize) -> String {
    Ascii.decode(&[id as u32]).unwrap()
}

fn close(a: &Value, b: f64) {
    let a = a.as_f64().unwrap();
    assert!((a - b).abs() < 1e-4, "{a} {b}");
}

#[test]
fn completion_logprobs_are_the_models_own() {
    let s = start(Vec::new(), 4);
    let mut body = greedy("Hello", 6);
    let (_, plain) = post(s.port, "/v1/completions", body.clone());
    assert_eq!(plain["choices"][0]["logprobs"], Value::Null);
    for top in [0, 1, 5] {
        body["logprobs"] = json!(top);
        let (status, got) = post(s.port, "/v1/completions", body.clone());
        assert_eq!(status, 200, "{got}");
        let c = &got["choices"][0];
        assert_eq!(
            c["text"], plain["choices"][0]["text"],
            "asking changed the text"
        );
        let l = &c["logprobs"];
        let mut ids = Ascii.encode("Hello").unwrap();
        for i in 0..6 {
            let (all, best) = scores(&ids);
            assert_eq!(l["tokens"][i], char_of(best));
            assert_eq!(l["text_offset"][i], i);
            close(&l["token_logprobs"][i], all[best]);
            // The `top` most likely; with 0, still the picked token.
            let tops = l["top_logprobs"][i].as_object().unwrap();
            assert_eq!(tops.len(), top.max(1));
            let mut order: Vec<usize> = (0..all.len()).collect();
            order.sort_by(|&a, &b| all[b].total_cmp(&all[a]));
            for &t in &order[..top.max(1)] {
                close(&tops[&char_of(t)], all[t]);
            }
            ids.push(best as u32);
        }
        assert_eq!(l["tokens"].as_array().unwrap().len(), 6);
    }
}

#[test]
fn chat_logprobs_have_openais_layout() {
    let s = start(Vec::new(), 4);
    let body = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4,
        "temperature": 0, "logprobs": true, "top_logprobs": 3});
    let (status, got) = post(s.port, "/v1/chat/completions", body.clone());
    assert_eq!(status, 200, "{got}");
    let content = got["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(content.len(), 4);
    let text: String = content
        .iter()
        .map(|e| e["token"].as_str().unwrap())
        .collect();
    assert_eq!(got["choices"][0]["message"]["content"], text);
    let (all, best) = scores(&Ascii.encode("u:hi\na:").unwrap());
    close(&content[0]["logprob"], all[best]);
    for e in content {
        assert_eq!(e["bytes"], json!(e["token"].as_str().unwrap().as_bytes()));
        let top = e["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 3);
        assert_eq!(top[0]["token"], e["token"]); // greedy picks the most likely
        assert!(top[1]["logprob"].as_f64() <= top[0]["logprob"].as_f64());
    }
    // Without a count: the picked tokens alone.
    let mut bare = body;
    bare.as_object_mut().unwrap().remove("top_logprobs");
    let (_, got) = post(s.port, "/v1/chat/completions", bare);
    assert_eq!(
        got["choices"][0]["logprobs"]["content"][0]["top_logprobs"],
        json!([])
    );
}

/// One streamed answer: its text, its logprobs' tokens, its finish reason.
type Joined = (String, Vec<String>, String);

/// Joins a stream's chunks by choice, with the usage objects seen.
fn join(body: &str, chat: bool) -> (Vec<Joined>, Vec<Value>) {
    let events = events(body);
    assert_eq!(events.last().unwrap(), "[DONE]");
    let (mut out, mut usages): (Vec<Joined>, _) = (Vec::new(), Vec::new());
    let mut head = None;
    for e in &events[..events.len() - 1] {
        let v: Value = serde_json::from_str(e).unwrap();
        assert!(v.get("error").is_none(), "{v}");
        let same = (v["id"].clone(), v["created"].clone(), v["model"].clone());
        assert_eq!(*head.get_or_insert(same.clone()), same);
        if v["choices"].as_array().unwrap().is_empty() {
            usages.push(v["usage"].clone());
            continue;
        }
        assert!(usages.is_empty(), "text after the usage");
        let c = &v["choices"][0];
        let i = c["index"].as_u64().unwrap() as usize;
        out.resize(out.len().max(i + 1), Default::default());
        assert_eq!(out[i].2, "", "a chunk after choice {i} finished");
        let (text, tokens) = if chat {
            (
                &c["delta"]["content"],
                c["logprobs"]["content"].as_array().cloned(),
            )
        } else {
            (&c["text"], c["logprobs"]["tokens"].as_array().cloned())
        };
        out[i].0.push_str(text.as_str().unwrap_or(""));
        for t in tokens.unwrap_or_default() {
            let t = if chat { &t["token"] } else { &t };
            out[i].1.push(t.as_str().unwrap().to_string());
        }
        if let Some(f) = c["finish_reason"].as_str() {
            out[i].2 = f.to_string();
        }
    }
    (out, usages)
}

#[test]
fn a_stream_brings_every_logprob_once_and_the_offsets_run_on() {
    let s = start(Vec::new(), 4);
    let mut body = greedy("Hello", 6);
    body["logprobs"] = json!(2);
    let (_, whole) = post(s.port, "/v1/completions", body.clone());
    body["stream"] = json!(true);
    let (_, raw) = http(s.port, "POST", "/v1/completions", &body.to_string());
    let mut got =
        json!({"tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": []});
    for e in events(&raw) {
        let Ok(v) = serde_json::from_str::<Value>(&e) else {
            continue;
        };
        for (name, list) in got.as_object_mut().unwrap() {
            if let Some(more) = v["choices"][0]["logprobs"][name].as_array() {
                list.as_array_mut().unwrap().extend(more.iter().cloned());
            }
        }
    }
    assert_eq!(got, whole["choices"][0]["logprobs"]);
    // Text held back for a stop string still brings its tokens' values.
    let text = whole["choices"][0]["text"].as_str().unwrap();
    body["stop"] = json!([format!("{}~~", &text[4..])]); // begins like the end; never completes
    let (_, raw) = http(s.port, "POST", "/v1/completions", &body.to_string());
    let (choices, _) = join(&raw, false);
    assert_eq!(choices[0].0, text);
    assert_eq!(choices[0].1.concat(), text);
}

#[test]
fn several_prompts_and_answers_come_back_in_order() {
    // vLLM test_batch_completions and test_parallel_no_streaming.
    let s = start(Vec::new(), 3); // fewer places than answers
    let ids = Ascii.encode("two").unwrap();
    let texts = [expected("one", 5).1, expected("two", 5).1];
    for prompt in [
        json!(["one", "two"]),
        json!([Ascii.encode("one").unwrap(), ids.clone()]),
    ] {
        let mut body = greedy("", 5);
        body["prompt"] = prompt;
        body["n"] = json!(2);
        let (status, got) = post(s.port, "/v1/completions", body.clone());
        assert_eq!(status, 200, "{got}");
        let choices = got["choices"].as_array().unwrap();
        assert_eq!(choices.len(), 4);
        for (i, c) in choices.iter().enumerate() {
            assert_eq!((&c["index"], &c["text"]), (&json!(i), &json!(texts[i / 2])));
        }
        // Each prompt counts once, every answer counts.
        assert_eq!(
            got["usage"],
            json!({"prompt_tokens": 6, "completion_tokens": 20, "total_tokens": 26})
        );
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": true});
        let (_, raw) = http(s.port, "POST", "/v1/completions", &body.to_string());
        let (streamed, usages) = join(&raw, false);
        assert_eq!(streamed.len(), 4);
        for (i, c) in streamed.iter().enumerate() {
            assert_eq!(
                (c.0.as_str(), c.2.as_str()),
                (texts[i / 2].as_str(), "length")
            );
        }
        assert_eq!(usages, [got["usage"].clone()]);
    }
    // One list of ids is one prompt.
    let mut body = greedy("", 5);
    body["prompt"] = json!(ids);
    let (_, got) = post(s.port, "/v1/completions", body);
    assert_eq!(got["choices"].as_array().unwrap().len(), 1);
    assert_eq!(got["choices"][0]["text"], texts[1]);
}

#[test]
fn n_seeded_answers_differ_and_repeat() {
    let s = start(Vec::new(), 4);
    let mut body = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 12,
        "temperature": 1.5, "seed": 5, "n": 3});
    let texts = |v: &Value| -> Vec<String> {
        let c = v["choices"].as_array().unwrap().iter();
        c.map(|c| c["message"]["content"].as_str().unwrap().to_string())
            .collect()
    };
    let (_, a) = post(s.port, "/v1/chat/completions", body.clone());
    let (_, b) = post(s.port, "/v1/chat/completions", body.clone());
    let a = texts(&a);
    assert_eq!(a, texts(&b), "the same seed gave other answers");
    assert!(a[0] != a[1] && a[1] != a[2] && a[0] != a[2], "{a:?}");
    // The stream draws the same, and answer i is what seed 5 + i gives alone.
    body["stream"] = json!(true);
    let (_, raw) = http(s.port, "POST", "/v1/chat/completions", &body.to_string());
    let streamed: Vec<String> = join(&raw, true).0.into_iter().map(|c| c.0).collect();
    assert_eq!(streamed, a);
    body["stream"] = json!(false);
    body["n"] = json!(1);
    body["seed"] = json!(7);
    let (_, one) = post(s.port, "/v1/chat/completions", body);
    assert_eq!(texts(&one), a[2..]);
}

#[test]
fn logit_bias_forces_and_bans_tokens() {
    let s = start(Vec::new(), 4);
    let mut body = greedy("Hello", 5);
    body["logit_bias"] = json!({"40": 100}); // token 40 is 'H'
    let (_, got) = post(s.port, "/v1/completions", body.clone());
    assert_eq!(got["choices"][0]["text"], "HHHHH");
    let (ids, text) = expected("Hello", 1);
    body["logit_bias"] = json!({ids[0].to_string(): -100});
    let (_, got) = post(s.port, "/v1/completions", body.clone());
    assert!(!got["choices"][0]["text"].as_str().unwrap().contains(&text));
    // The log-probabilities stay the model's: the bias is not in them.
    body["logit_bias"] = json!({"40": 100});
    body["logprobs"] = json!(0);
    let (_, got) = post(s.port, "/v1/completions", body);
    let (all, _) = scores(&Ascii.encode("Hello").unwrap());
    close(&got["choices"][0]["logprobs"]["token_logprobs"][0], all[40]);
}

#[test]
fn echo_puts_the_prompt_before_the_answer() {
    let s = start(Vec::new(), 4);
    let want = format!("Hello{}", expected("Hello", 5).1);
    for prompt in [json!("Hello"), json!(Ascii.encode("Hello").unwrap())] {
        let mut body = greedy("", 5);
        body["prompt"] = prompt;
        body["echo"] = json!(true);
        body["stop"] = json!("ell"); // in the prompt: no reason to stop
        let (_, got) = post(s.port, "/v1/completions", body.clone());
        assert_eq!(got["choices"][0]["text"], want);
        assert_eq!(got["usage"]["completion_tokens"], 5);
        body["stream"] = json!(true);
        let (_, raw) = http(s.port, "POST", "/v1/completions", &body.to_string());
        assert_eq!(join(&raw, false).0[0].0, want);
    }
}

#[test]
fn a_wrong_model_is_not_found_and_one_bad_prompt_refuses_all() {
    let s = start(Vec::new(), 2);
    for (path, body) in [
        ("/v1/completions", json!({"model": "other", "prompt": "a"})),
        (
            "/v1/chat/completions",
            json!({"model": "other", "messages": []}),
        ),
    ] {
        let (status, err) = post(s.port, path, body);
        assert_eq!(
            (status, &err["error"]["type"]),
            (404, &json!("NotFoundError"))
        );
        assert!(
            err["error"]["message"]
                .as_str()
                .unwrap()
                .contains("`other` does not exist")
        );
    }
    let mut body = greedy("", 5);
    body["prompt"] = json!(["fine", "x".repeat(70)]);
    body["stream"] = json!(true); // still a plain 400, before any chunk
    let (status, err) = post(s.port, "/v1/completions", body);
    assert_eq!(
        (status, &err["error"]["type"]),
        (400, &json!("BadRequestError"))
    );
}

#[test]
fn a_client_that_leaves_frees_every_answers_place() {
    // Six long answers on one place: if any kept running, the next request
    // would wait for it.
    let s = start(Vec::new(), 1);
    let mut body = greedy("leave", 50);
    body["stream"] = json!(true);
    body["n"] = json!(6);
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
    let (status, body) = post(s.port, "/v1/completions", greedy("stay", 5));
    assert_eq!(status, 200);
    assert_eq!(body["choices"][0]["text"], expected("stay", 5).1);
}

/// A template in Qwen's manner: tools, calls and thinking.
const TOOLS: &str = "{% if tools %}<tools>{% for t in tools %}{{ t | tojson }}{% endfor %}</tools>{% endif %}\
    {% for m in messages %}{{ m.role }}:{{ m.content }}{% for c in m.tool_calls %}\
    <tool_call>{{ c.function | tojson }}</tool_call>{% endfor %}{{ '\n' }}{% endfor %}assistant:\
    {% if enable_thinking %}<think>\n{% endif %}{# </think> #}";

fn weather() -> Value {
    json!([{"type": "function", "function": {"name": "get_weather", "description": "The weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}])
}

const ANSWER: &str = "I look.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

#[test]
fn a_chat_with_tools_answers_with_a_call() {
    let (s, prompt) = scripted(TOOLS, ANSWER);
    let ask = json!({"model": "tiny", "tools": weather(), "messages": [{"role": "user", "content": "Weather?"}]});
    let (status, body) = post(s.port, "/v1/chat/completions", ask.clone());
    assert_eq!(status, 200, "{body}");
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], "I look.");
    let call = &choice["message"]["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert_eq!(
        call["function"],
        json!({"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"})
    );
    assert!(call["id"].as_str().unwrap().starts_with("call_"));
    // The template saw the tool as the client wrote it, keys in order.
    assert!(prompt.lock().unwrap().starts_with(
        "<tools>{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": "
    ));

    // The result goes back, with the call as this server wrote it.
    let mut next = ask.clone();
    let history = next["messages"].as_array_mut().unwrap();
    history.push(choice["message"].clone());
    history.push(json!({"role": "tool", "tool_call_id": call["id"], "content": "sunny"}));
    let (status, body) = post(s.port, "/v1/chat/completions", next);
    assert_eq!(status, 200, "{body}");
    assert!(prompt.lock().unwrap().ends_with(
        "assistant:I look.<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call>\n\
         tool:sunny\nassistant:"
    ));

    // Told not to call, the model gets no tools and its text is left alone.
    let mut none = ask;
    none["tool_choice"] = json!("none");
    let (_, body) = post(s.port, "/v1/chat/completions", none);
    assert_eq!(body["choices"][0]["message"]["content"], ANSWER);
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert!(!prompt.lock().unwrap().contains("<tools>"));
}

#[test]
fn a_streamed_call_adds_up_to_the_whole_one() {
    let (s, _) = scripted(TOOLS, ANSWER);
    let body = json!({"model": "tiny", "stream": true, "tools": weather(),
        "messages": [{"role": "user", "content": "Weather?"}]});
    let (_, raw) = http(s.port, "POST", "/v1/chat/completions", &body.to_string());
    let chunks: Vec<Value> = events(&raw)
        .iter()
        .filter_map(|d| serde_json::from_str(d).ok())
        .collect();
    let (mut content, mut name, mut arguments, mut ids) =
        (String::new(), String::new(), String::new(), 0);
    for c in &chunks {
        let delta = &c["choices"][0]["delta"];
        content += delta["content"].as_str().unwrap_or("");
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            assert_eq!(call["index"], 0);
            ids += usize::from(call["id"].is_string());
            name += call["function"]["name"].as_str().unwrap_or("");
            arguments += call["function"]["arguments"].as_str().unwrap_or("");
        }
    }
    assert_eq!(
        (content.as_str(), name.as_str(), ids),
        ("I look.", "get_weather", 1)
    );
    assert_eq!(arguments, "{\"city\": \"Paris\"}");
    let last = &chunks.last().unwrap()["choices"][0];
    assert_eq!(
        (&last["finish_reason"], &last["delta"]),
        (&json!("tool_calls"), &json!({}))
    );
}

#[test]
fn a_call_cut_by_max_tokens_ends_with_length() {
    let (s, _) = scripted(TOOLS, ANSWER);
    let body = json!({"model": "tiny", "max_tokens": 70, "tools": weather(),
        "messages": [{"role": "user", "content": "Weather?"}]});
    let (_, body) = post(s.port, "/v1/chat/completions", body);
    assert_eq!(body["choices"][0]["finish_reason"], "length");
}

#[test]
fn a_model_without_tools_in_its_template_gets_them_in_the_prompt() {
    let (s, prompt) = scripted(SHORT, ANSWER);
    let body = json!({"model": "tiny", "tools": weather(), "messages": [{"role": "user", "content": "Weather?"}]});
    let (status, body) = post(s.port, "/v1/chat/completions", body);
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    let prompt = prompt.lock().unwrap();
    assert!(prompt.contains("<tools>") && prompt.ends_with("Weather?\na:"));
}

#[test]
fn thinking_comes_apart_when_asked() {
    let (s, prompt) = scripted(TOOLS, "Let me see.\n</think>\n\nIt is noon.");
    let mut body = json!({"model": "tiny", "chat_template_kwargs": {"enable_thinking": true},
        "messages": [{"role": "user", "content": "Time?"}]});
    let (_, whole) = post(s.port, "/v1/chat/completions", body.clone());
    let content = &whole["choices"][0]["message"]["content"];
    assert_eq!(content, "Let me see.\n</think>\n\nIt is noon.");
    assert!(prompt.lock().unwrap().ends_with("<think>\n"));
    body["separate_reasoning"] = json!(true);
    let (_, apart) = post(s.port, "/v1/chat/completions", body);
    let message = &apart["choices"][0]["message"];
    assert_eq!(message["content"], "It is noon.");
    assert_eq!(message["reasoning_content"], "Let me see.");
}

/// A template that knows no `enable_thinking`: that of Qwen3.5 27B distilled
/// from Claude, for one.
const ALWAYS: &str = "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}\
    assistant:<think>\n{# </think> #}";

/// The model's thinking and answer for `more` in a request to `path`.
fn thinks(s: &Running, path: &str, more: Value) -> (String, String) {
    let mut body = json!({"model": "tiny", "max_tokens": 5000, "stream": false,
        "messages": [{"role": "user", "content": "Time?"}]});
    let fields = body.as_object_mut().unwrap();
    fields.extend(more.as_object().unwrap().clone());
    let (status, r) = post(s.port, path, body);
    assert_eq!(status, 200, "{r}");
    let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
    if path == "/v1/messages" {
        let of = |kind: &str, field: &str| {
            let parts = r["content"].as_array().unwrap().iter();
            let mut parts = parts.filter(|p| p["type"] == kind);
            parts.next().map_or(String::new(), |p| text(&p[field]))
        };
        return (of("thinking", "thinking"), of("text", "text"));
    }
    let (m, thought) = match path {
        "/api/chat" => (&r["message"], "thinking"),
        _ => (&r["choices"][0]["message"], "reasoning_content"),
    };
    (text(&m[thought]), text(&m["content"]))
}

/// Off, low, medium, high and a number, in OpenAI's, Anthropic's and
/// Ollama's words, for a template with a switch and for one without.
#[test]
fn a_thought_is_as_long_as_the_request_allows() {
    let long = "a thought. ".repeat(200);
    let answer = format!("{long}\n</think>\n\nIt is noon.");
    let openai = "/v1/chat/completions";
    for template in [ALWAYS, TOOLS] {
        let start = |effort| thinking(template, &answer, Arc::new(Marked), effort);
        let (s, prompt) = start(Effort::Free);
        let told = |path: &str, more: Value| {
            let mut asked = json!({"separate_reasoning": true});
            if path != openai {
                asked = json!({});
            }
            let fields = asked.as_object_mut().unwrap();
            fields.extend(more.as_object().unwrap().clone());
            thinks(&s, path, asked)
        };
        let on = json!({"enable_thinking": true});
        let whole = told(openai, json!({"chat_template_kwargs": on}));
        assert_eq!(whole, (long.trim_end().into(), "It is noon.".into()));
        assert_eq!(told(openai, json!({"reasoning_effort": "high"})), whole);
        assert_eq!(told("/api/chat", json!({"think": true})), whole);

        // Cut after so many tokens, here characters, with a sentence that
        // says so; then the answer, which goes on where this model was.
        let cut = |(thought, _): (String, String), most: usize| {
            let (own, end) = thought.split_once("\n\nConsidering").unwrap();
            assert!(
                end.ends_with("based on the thinking directly now."),
                "{end}"
            );
            assert!((own.len()..own.len() + 2).contains(&most), "{own}");
        };
        cut(told(openai, json!({"reasoning_effort": "low"})), 1024);
        cut(told(openai, json!({"reasoning_effort": "minimal"})), 256);
        cut(
            told(
                openai,
                json!({"thinking_budget": 33, "chat_template_kwargs": on}),
            ),
            33,
        );
        cut(
            told(
                openai,
                json!({"thinking_token_budget": 34, "reasoning_effort": "high"}),
            ),
            34,
        );
        cut(told("/api/chat", json!({"think": "low"})), 1024);
        let claude = json!({"thinking": {"type": "enabled", "budget_tokens": 50}});
        cut(told("/v1/messages", claude), 50);

        // Off: the prompt itself closes the thought, whatever the template.
        for (path, off) in [
            (openai, json!({"reasoning_effort": "none"})),
            (openai, json!({"thinking_budget": 0})),
            (
                openai,
                json!({"chat_template_kwargs": {"enable_thinking": false}}),
            ),
            ("/api/chat", json!({"think": false})),
            ("/v1/messages", json!({})),
        ] {
            let (thought, _) = told(path, off.clone());
            assert_eq!(thought, "", "{off}");
            let prompt = prompt.lock().unwrap();
            let open = prompt.contains("<think>") && !prompt.ends_with("<think>\n\n</think>\n\n");
            assert!(!open, "{off}: {prompt}");
        }
        drop(s);

        // What the server was told holds where a request does not say.
        let (s, _) = start(Effort::Tokens(40));
        let asked = json!({"separate_reasoning": true});
        cut(thinks(&s, openai, asked), 40);
        let asked = json!({"separate_reasoning": true, "reasoning_effort": "high"});
        assert_eq!(thinks(&s, openai, asked), whole);
    }
}

fn ask_weather(more: Value) -> Value {
    let mut body = json!({"model": "tiny", "tools": weather(),
        "messages": [{"role": "user", "content": "Weather?"}]});
    body.as_object_mut()
        .unwrap()
        .extend(more.as_object().unwrap().clone());
    body
}

const CALL: &str =
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

#[test]
fn a_forced_call_allows_nothing_but_calls() {
    let named = json!({"type": "function", "function": {"name": "get_weather"}});
    let twice = format!("{CALL}\n{CALL}");
    let content = |answer: &str, more: Value| {
        let (s, _) = scripted(TOOLS, answer);
        let (status, body) = post(s.port, "/v1/chat/completions", ask_weather(more));
        assert_eq!(status, 200, "{body}");
        let m = &body["choices"][0]["message"];
        let calls = m["tool_calls"].as_array().map_or(0, Vec::len);
        (m["content"].clone(), calls)
    };
    for choice in [json!("required"), named.clone()] {
        assert_eq!(
            content(CALL, json!({"tool_choice": choice})),
            (Value::Null, 1)
        );
        assert_eq!(
            content("Hello", json!({"tool_choice": choice})),
            (json!("#"), 0)
        );
    }
    // The model may think first; several calls only where they are wanted.
    let thought = format!("<think>\nParis, then.\n</think>\n\n{CALL}");
    assert_eq!(
        content(&thought, json!({"tool_choice": "required"})),
        (Value::Null, 1)
    );
    assert_eq!(
        content(&twice, json!({"tool_choice": "required"})),
        (Value::Null, 2)
    );
    for one in [
        json!({"tool_choice": named}),
        json!({"tool_choice": "required", "parallel_tool_calls": false}),
    ] {
        assert_eq!(content(&twice, one).1, 1);
    }
}

#[test]
fn an_answer_of_a_form_may_be_a_call_instead() {
    let form = json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x",
        "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}}}});
    for (answer, content, calls) in [
        ("{\"ok\": true}", json!("{\"ok\": true}"), 0),
        (
            "<think>\nsure\n</think>\n\n{\"ok\": true}",
            json!("{\"ok\": true}"),
            0,
        ),
        (CALL, Value::Null, 1),
        ("{\"ok\": 1}", json!("{\"ok\": #"), 0),
        ("Sure", json!("#"), 0),
    ] {
        let (s, _) = scripted(TOOLS, answer);
        let (_, body) = post(s.port, "/v1/chat/completions", ask_weather(form.clone()));
        let m = &body["choices"][0]["message"];
        assert_eq!(m["content"], content, "{answer}");
        assert_eq!(m["tool_calls"].as_array().map_or(0, Vec::len), calls);
    }
}

/// The tiny model knows no JSON at all: every character that makes its
/// answers valid is the form's doing. Greedy and sampled, whole and
/// streamed, alone and beside a free request.
#[test]
fn a_model_that_knows_no_json_writes_what_the_schema_says() {
    // `~` ends an answer: the last character but one.
    let s = start(vec![94], 4);
    let mut whole_ones = 0;
    let schema = json!({"type": "object", "required": ["n", "s"], "properties": {
        "n": {"type": "integer", "minimum": 10, "maximum": 99},
        "s": {"type": "string", "pattern": "^[a-c]{2}$"}}});
    let (_, free) = post(s.port, "/v1/completions", greedy("free", 20));
    for seed in 0..12 {
        let mut body = greedy("go", 60);
        body["temperature"] = json!(if seed == 0 { 0.0 } else { 1.0 });
        body["seed"] = json!(seed);
        body["guided_json"] = schema.clone();
        body["logprobs"] = json!(1);
        let (whole, beside) = std::thread::scope(|t| {
            let a = t.spawn(|| post(s.port, "/v1/completions", body.clone()).1);
            let b = t.spawn(|| post(s.port, "/v1/completions", greedy("free", 20)).1);
            (a.join().unwrap(), b.join().unwrap())
        });
        assert_eq!(beside["choices"][0]["text"], free["choices"][0]["text"]);
        let choice = &whole["choices"][0];
        if choice["finish_reason"] == "length" {
            continue; // spaces used the tiny model's 64 positions up
        }
        whole_ones += 1;
        let text = choice["text"].as_str().unwrap();
        let v: Value = serde_json::from_str(text).unwrap_or_else(|e| panic!("{e}: {text}"));
        assert!((10..=99).contains(&v["n"].as_i64().unwrap()), "{text}");
        assert!(
            v["s"].as_str().unwrap().chars().all(|c| "abc".contains(c)),
            "{text}"
        );
        body["stream"] = json!(true);
        body.as_object_mut().unwrap().remove("logprobs");
        let (_, raw) = http(s.port, "POST", "/v1/completions", &body.to_string());
        let streamed: String = events(&raw)
            .iter()
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .map(|c| c["choices"][0]["text"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(streamed, text);
    }
    assert!(whole_ones >= 6, "only {whole_ones} answers ended");
    let mut choice = greedy("go", 20);
    choice["guided_choice"] = json!(["yes", "no", "maybe"]);
    let (_, body) = post(s.port, "/v1/completions", choice.clone());
    let text = body["choices"][0]["text"].as_str().unwrap();
    assert!(["yes", "no", "maybe"].contains(&text), "{text}");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    // A form that cannot be kept to is refused, not ignored.
    choice["guided_choice"] = Value::Null;
    choice["guided_json"] = json!({"type": "array", "uniqueItems": true});
    let (status, body) = post(s.port, "/v1/completions", choice);
    assert_eq!(status, 400);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("uniqueItems")
    );
}

#[test]
fn a_form_needs_a_token_that_ends_it() {
    // None, and one the model has no logits for.
    for stop in [Vec::new(), vec![96]] {
        let s = start(stop, 1);
        let mut body = greedy("go", 20);
        body["guided_regex"] = json!("a+");
        let (status, _) = post(s.port, "/v1/completions", body);
        assert_eq!(status, 400);
    }
}

/// A stream's named events.
fn named_events(body: &str) -> Vec<(String, Value)> {
    body.split("\n\n")
        .filter(|e| !e.is_empty())
        .map(|e| {
            let (name, data) = e.split_once('\n').unwrap();
            let data = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
            (name.strip_prefix("event: ").unwrap().to_string(), data)
        })
        .collect()
}

/// A thought, then a call.
const THINKS: &str = "Look it up.\n</think>\n\nI look.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

fn claudes() -> Value {
    json!({"model": "tiny", "max_tokens": 50_000, "system": [{"type": "text", "text": "Be brief."}],
        "thinking": {"type": "enabled", "budget_tokens": 1024}, "metadata": {"user_id": "x"},
        "tools": [{"name": "get_weather", "description": "The weather", "input_schema":
            {"type": "object", "properties": {"city": {"type": "string"}}}}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Weather?"}]}]})
}

#[test]
fn anthropics_messages_think_call_and_take_results() {
    let (s, prompt) = scripted(TOOLS, THINKS);
    let (status, m) = post(s.port, "/v1/messages", claudes());
    assert_eq!(status, 200, "{m}");
    assert_eq!(
        (&m["type"], &m["role"], &m["stop_reason"]),
        (&json!("message"), &json!("assistant"), &json!("tool_use"))
    );
    let content = m["content"].as_array().unwrap();
    assert_eq!(content[0]["thinking"], "Look it up.");
    assert_eq!(content[1], json!({"type": "text", "text": "I look."}));
    assert_eq!(content[2]["input"], json!({"city": "Paris"}));
    let asked = prompt.lock().unwrap().clone();
    assert!(asked.contains("system:Be brief.\nuser:Weather?\nassistant:<think>\n"));
    let count = |v: &Value| v["usage"]["input_tokens"].as_u64().unwrap() as usize;
    assert_eq!(count(&m), asked.len()); // a token is a character here

    // Counting gives the same without an answer.
    let (_, counted) = post(s.port, "/v1/messages/count_tokens", claudes());
    assert_eq!(counted, json!({"input_tokens": asked.len()}));

    // The answer as it came goes back, with the call's result.
    let mut next = claudes();
    let history = next["messages"].as_array_mut().unwrap();
    history.push(json!({"role": "assistant", "content": content}));
    history.push(json!({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": content[2]["id"], "content": [{"type": "text", "text": "sunny"}]},
        {"type": "text", "text": "And?"}]}));
    let (status, m) = post(s.port, "/v1/messages", next);
    assert_eq!(status, 200, "{m}");
    assert!(prompt.lock().unwrap().contains(
        "assistant:I look.<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call>\n\
         tool:sunny\nuser:And?\n"
    ));

    // Its errors have its shape.
    let mut bad = claudes();
    bad["tools"][0]["type"] = json!("web_search_20250305");
    let (status, e) = post(s.port, "/v1/messages", bad);
    assert_eq!((status, &e["type"]), (400, &json!("error")));
    assert_eq!(e["error"]["type"], "invalid_request_error");
    let mut other = claudes();
    other["model"] = json!("another");
    let (status, e) = post(s.port, "/v1/messages", other);
    assert_eq!(
        (status, &e["error"]["type"]),
        (404, &json!("not_found_error"))
    );
}

#[test]
fn anthropics_stream_adds_up_to_the_whole_message() {
    let (s, _) = scripted(TOOLS, THINKS);
    let (_, whole) = post(s.port, "/v1/messages", claudes());
    let mut body = claudes();
    body["stream"] = json!(true);
    let (_, raw) = http(s.port, "POST", "/v1/messages", &body.to_string());
    let mut blocks: Vec<Value> = Vec::new();
    let (mut input, mut open, mut end) = (String::new(), false, Value::Null);
    let all = named_events(&raw);
    assert_eq!(all[0].0, "message_start");
    assert_eq!(all.last().unwrap().0, "message_stop");
    for (name, e) in &all {
        assert_eq!(e["type"], **name);
        match name.as_str() {
            "content_block_start" => {
                assert!(!open && e["index"] == blocks.len());
                blocks.push(e["content_block"].clone());
                open = true;
            }
            "content_block_delta" => {
                assert!(open && e["index"] == blocks.len() - 1);
                let (d, block) = (&e["delta"], blocks.last_mut().unwrap());
                let (kind, field) = match d["type"].as_str().unwrap() {
                    "text_delta" => ("text", "text"),
                    "thinking_delta" => ("thinking", "thinking"),
                    "input_json_delta" => {
                        input += d["partial_json"].as_str().unwrap();
                        continue;
                    }
                    other => panic!("{other}"),
                };
                assert_eq!(block["type"], kind);
                let more = block[field].as_str().unwrap().to_string() + d[field].as_str().unwrap();
                block[field] = json!(more);
            }
            "content_block_stop" => open = false,
            "message_delta" => end = e.clone(),
            _ => {}
        }
    }
    blocks[2]["input"] = serde_json::from_str(&input).unwrap();
    for (b, w) in blocks.iter().zip(whole["content"].as_array().unwrap()) {
        let mut w = w.clone();
        if b["type"] == "tool_use" {
            w["id"] = b["id"].clone(); // each answer's call has its own
        }
        assert_eq!(*b, w);
    }
    assert_eq!(end["delta"]["stop_reason"], "tool_use");
    assert_eq!(
        end["usage"]["output_tokens"],
        whole["usage"]["output_tokens"]
    );
}

#[test]
fn anthropics_says_what_ended_an_answer() {
    let (s, prompt) = scripted(TOOLS, "One, two, three.");
    let ask = |more: Value| {
        let mut body = json!({"model": "tiny", "max_tokens": 100,
            "messages": [{"role": "user", "content": "Count"}]});
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        let (status, m) = post(s.port, "/v1/messages", body);
        assert_eq!(status, 200, "{m}");
        let text = m["content"][0]["text"].as_str().unwrap_or("").to_string();
        (text, m["stop_reason"].clone(), m["stop_sequence"].clone())
    };
    assert_eq!(
        ask(json!({})),
        ("One, two, three.".into(), json!("end_turn"), Value::Null)
    );
    // Not asked to think, a model that can is told not to.
    assert!(!prompt.lock().unwrap().contains("<think>"));
    assert_eq!(
        ask(json!({"stop_sequences": ["zzz", ", th"]})),
        ("One, two".into(), json!("stop_sequence"), json!(", th"))
    );
    assert_eq!(
        ask(json!({"max_tokens": 3})),
        ("One".into(), json!("max_tokens"), Value::Null)
    );
}

/// A body's lines, each JSON.
fn lines(body: &str) -> Vec<Value> {
    let lines = body.lines().filter(|l| !l.is_empty());
    lines.map(|l| serde_json::from_str(l).unwrap()).collect()
}

#[test]
fn ollamas_chat_streams_lines_and_whole_calls() {
    let (s, prompt) = scripted(TOOLS, THINKS);
    let mut ask = json!({"model": "tiny:latest", "tools": weather(), "think": true, "keep_alive": "5m",
        "options": {"num_ctx": 4096, "num_predict": -1, "temperature": 0},
        "messages": [{"role": "user", "content": "Weather?"}]});
    // As its command line's clients: streamed, though not asked to.
    let (status, raw) = http(s.port, "POST", "/api/chat", &ask.to_string());
    assert_eq!(status, 200, "{raw}");
    let all = lines(&raw);
    let join = |field: &str| -> String {
        let texts = all.iter().filter_map(|l| l["message"][field].as_str());
        texts.collect()
    };
    assert_eq!(
        (join("thinking").as_str(), join("content").as_str()),
        ("Look it up.", "I look.")
    );
    let last = all.last().unwrap();
    assert_eq!(
        (&last["done"], &last["done_reason"]),
        (&json!(true), &json!("stop"))
    );
    assert_eq!(last["prompt_eval_count"], prompt.lock().unwrap().len());
    assert!(all[..all.len() - 1].iter().all(|l| l["done"] == false));
    let calls: Vec<&Value> = (all.iter())
        .filter_map(|l| l["message"]["tool_calls"].as_array())
        .flatten()
        .collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["arguments"], json!({"city": "Paris"}));

    ask["stream"] = json!(false);
    let (_, whole) = post(s.port, "/api/chat", ask.clone());
    let m = &whole["message"];
    assert_eq!(
        (
            &m["content"],
            &m["thinking"],
            &m["tool_calls"][0]["function"]
        ),
        (
            &json!("I look."),
            &json!("Look it up."),
            &calls[0]["function"]
        )
    );
    // What it wrote goes back, with the result by the tool's name.
    let history = ask["messages"].as_array_mut().unwrap();
    history.push(m.clone());
    history.push(json!({"role": "tool", "tool_name": "get_weather", "content": "sunny"}));
    let (status, e) = post(s.port, "/api/chat", ask);
    assert_eq!(status, 200, "{e}");
    assert!(
        prompt
            .lock()
            .unwrap()
            .contains("</tool_call>\ntool:sunny\n")
    );
}

#[test]
fn ollamas_generate_and_its_questions_about_the_model() {
    let (s, prompt) = scripted(TOOLS, "{\"a\": 1}");
    let ask = |more: Value| {
        let mut body = json!({"model": "tiny", "prompt": "Go", "stream": false});
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        post(s.port, "/api/generate", body)
    };
    let (status, r) = ask(json!({"system": "Be brief."}));
    assert_eq!((status, &r["response"]), (200, &json!("{\"a\": 1}")));
    assert_eq!(
        *prompt.lock().unwrap(),
        "system:Be brief.\nuser:Go\nassistant:"
    );
    let (_, r) = ask(json!({"raw": true, "options": {"num_predict": 3}}));
    assert_eq!(
        (&r["response"], &r["done_reason"]),
        (&json!("{\"a"), &json!("length"))
    );
    assert_eq!(*prompt.lock().unwrap(), "Go");
    // A form: the answer keeps to this one and breaks that one.
    let form = |kind: &str| {
        json!({"format": {"type": "object", "properties": {"a": {"type": kind}},
        "required": ["a"], "additionalProperties": false}})
    };
    assert_eq!(ask(form("integer")).1["response"], "{\"a\": 1}");
    assert_eq!(ask(form("string")).1["response"], "{\"a\": #");
    assert_eq!(ask(json!({"format": "json"})).1["response"], "{\"a\": 1}");
    assert_eq!(ask(json!({"prompt": ""})).1["done_reason"], "load");

    let (status, e) = ask(json!({"model": "llama3"}));
    assert_eq!(
        (status, &e["error"]),
        (404, &json!("model 'llama3' not found"))
    );
    assert_eq!(ask(json!({"options": {"mirostat": 2}})).0, 400);
    assert_eq!(ask(json!({"suffix": "end"})).0, 400);

    let get = |path: &str| {
        let (status, body) = http(s.port, "GET", path, "");
        assert_eq!(status, 200, "{path}");
        body
    };
    let tags: Value = serde_json::from_str(&get("/api/tags")).unwrap();
    assert_eq!(tags["models"][0]["name"], "tiny");
    let version: Value = serde_json::from_str(&get("/api/version")).unwrap();
    assert!(version["version"].is_string());
    let (_, shown) = post(s.port, "/api/show", json!({"model": "tiny"}));
    assert_eq!(
        shown["capabilities"],
        json!(["completion", "tools", "thinking"])
    );
}

#[test]
fn responses_are_items_and_go_on_by_id() {
    let (s, prompt) = scripted(TOOLS, THINKS);
    let tool = json!({"type": "function", "name": "get_weather", "description": "The weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}});
    let ask = json!({"model": "tiny", "instructions": "Be brief.", "input": "Weather?",
        "tools": [tool], "reasoning": {"effort": "low"}});
    let (status, r) = post(s.port, "/v1/responses", ask.clone());
    assert_eq!(status, 200, "{r}");
    assert_eq!(
        (&r["object"], &r["status"]),
        (&json!("response"), &json!("completed"))
    );
    let output = r["output"].as_array().unwrap();
    let kinds: Vec<&str> = output.iter().map(|i| i["type"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["reasoning", "message", "function_call"]);
    assert_eq!(output[1]["content"][0]["text"], "I look.");
    assert_eq!(output[2]["arguments"], "{\"city\": \"Paris\"}");
    assert_eq!(r["usage"]["output_tokens_details"]["reasoning_tokens"], 11);
    assert!(
        prompt
            .lock()
            .unwrap()
            .contains("system:Be brief.\nuser:Weather?\nassistant:<think>")
    );

    // On from it by its id, with the call's result alone; and the same with
    // the whole of it written out.
    let result =
        json!({"type": "function_call_output", "call_id": output[2]["call_id"], "output": "sunny"});
    let mut by_id = ask.clone();
    by_id["previous_response_id"] = r["id"].clone();
    by_id["input"] = json!([result]);
    let (status, next) = post(s.port, "/v1/responses", by_id);
    assert_eq!(status, 200, "{next}");
    let first = prompt.lock().unwrap().clone();
    assert!(
        first.contains("user:Weather?\nassistant:I look.<tool_call>"),
        "{first}"
    );
    assert!(first.contains("tool:sunny\n"));
    let mut written = ask.clone();
    let mut items =
        vec![json!({"role": "user", "content": [{"type": "input_text", "text": "Weather?"}]})];
    items.extend(output.iter().cloned());
    items.push(result);
    written["input"] = json!(items);
    assert_eq!(post(s.port, "/v1/responses", written).0, 200);
    assert_eq!(*prompt.lock().unwrap(), first);

    // Not kept when told so; a tool not here is refused.
    let mut unkept = ask.clone();
    unkept["store"] = json!(false);
    let (_, r) = post(s.port, "/v1/responses", unkept);
    let mut after = ask.clone();
    after["previous_response_id"] = r["id"].clone();
    assert_eq!(post(s.port, "/v1/responses", after).0, 404);
    let mut search = ask;
    search["tools"] = json!([{"type": "web_search"}]);
    assert_eq!(post(s.port, "/v1/responses", search).0, 400);
}

#[test]
fn a_streamed_response_adds_up_to_its_last_event() {
    let (s, _) = scripted(TOOLS, THINKS);
    let body = json!({"model": "tiny", "input": "Weather?", "stream": true, "reasoning": {"effort": "low"},
        "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]});
    let (_, raw) = http(s.port, "POST", "/v1/responses", &body.to_string());
    let all = named_events(&raw);
    let mut texts: Vec<String> = Vec::new();
    let mut open = Vec::new();
    for (i, (name, e)) in all.iter().enumerate() {
        assert_eq!(
            (&e["type"], &e["sequence_number"]),
            (&json!(name), &json!(i))
        );
        match name.as_str() {
            "response.output_item.added" => {
                assert_eq!(e["output_index"], texts.len());
                texts.push(String::new());
                open.push(e["item"]["id"].clone());
            }
            n if n.ends_with(".delta") => {
                assert_eq!(e["item_id"], *open.last().unwrap());
                *texts.last_mut().unwrap() += e["delta"].as_str().unwrap();
            }
            _ => {}
        }
    }
    assert_eq!(all[0].0, "response.created");
    let (name, last) = all.last().unwrap();
    assert_eq!(name, "response.completed");
    let output = last["response"]["output"].as_array().unwrap();
    let whole: Vec<&Value> = (output.iter())
        .map(|i| match i["type"].as_str() {
            Some("function_call") => &i["arguments"],
            _ => &i["content"][0]["text"],
        })
        .collect();
    assert_eq!(json!(texts), json!(whole));
    assert_eq!(texts, ["Look it up.", "I look.", "{\"city\": \"Paris\"}"]);
}

#[test]
fn a_chat_too_long_loses_its_oldest_messages_when_asked() {
    // The tiny model has 64 positions, SHORT's prompt two and a line end
    // more than each message.
    let s = start(Vec::new(), 2);
    let turn = |i: usize| {
        [
            json!({"role": "user", "content": format!("question {i}")}),
            json!({"role": "assistant", "content": format!("answer {i}")}),
        ]
    };
    let mut messages = vec![json!({"role": "system", "content": "short"})];
    messages.extend((0..5).flat_map(turn));
    messages.push(json!({"role": "user", "content": "last"}));
    let mut body =
        json!({"model": "tiny", "messages": messages, "max_tokens": 8, "temperature": 0});
    assert_eq!(post(s.port, "/v1/chat/completions", body.clone()).0, 400);
    body["truncation"] = json!("auto");
    let (status, r) = post(s.port, "/v1/chat/completions", body.clone());
    assert_eq!(status, 200, "{r}");
    // The system's message, the last question, and the one turn that fits.
    let left = "s:short\nu:question 4\na:answer 4\nu:last\na:";
    assert_eq!(r["usage"]["prompt_tokens"], left.len());
    assert_eq!(r["choices"][0]["message"]["content"], expected(left, 8).1);
    // Ollama does so unless told not to.
    let mut ollama = json!({"model": "tiny", "messages": body["messages"], "stream": false,
        "options": {"temperature": 0, "num_predict": 8}});
    let (_, r) = post(s.port, "/api/chat", ollama.clone());
    assert_eq!(r["message"]["content"], expected(left, 8).1);
    ollama["truncate"] = json!(false);
    assert_eq!(post(s.port, "/api/chat", ollama).0, 400);
    // vLLM's way for one prompt: its last tokens.
    let long = "abcdefgh".repeat(10);
    let mut body = greedy(&long, 8);
    body["truncate_prompt_tokens"] = json!(10);
    let (_, r) = post(s.port, "/v1/completions", body.clone());
    assert_eq!(r["choices"][0]["text"], expected(&long[70..], 8).1);
    body["truncate_prompt_tokens"] = json!(-1);
    let (_, r) = post(s.port, "/v1/completions", body);
    assert_eq!(r["usage"]["prompt_tokens"], 64 - 8);
}

#[test]
fn no_answer_ends_before_min_tokens() {
    let (ids, text) = expected("ab", 12);
    let s = start(vec![ids[2]], 2);
    let ask = |more: Value| {
        let mut body = greedy("ab", 12);
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        let (status, r) = post(s.port, "/v1/completions", body);
        assert_eq!(status, 200, "{r}");
        let tokens = r["usage"]["completion_tokens"].as_u64().unwrap();
        (
            r["choices"][0]["text"].as_str().unwrap().to_string(),
            tokens,
        )
    };
    let end = ids.iter().position(|&t| t == ids[2]).unwrap() as u64 + 1;
    assert_eq!(ask(json!({})).1, end);
    let (longer, tokens) = ask(json!({"min_tokens": 6}));
    assert!(tokens >= 6);
    assert!(!longer[..5].contains(char_of(ids[2] as usize).as_str()));
    // Stop strings count only after that as well, and may stay in the text.
    let stop = &text[1..2];
    let (kept, _) =
        ask(json!({"stop": stop, "include_stop_str_in_output": true, "ignore_eos": true}));
    assert_eq!(kept, text[..text.find(stop).unwrap() + 1]);
    let (_, tokens) = ask(json!({"stop": stop, "min_tokens": 5, "ignore_eos": true}));
    assert!(tokens > 5);
    let mut bad = greedy("ab", 3);
    bad["min_tokens"] = json!(4);
    assert_eq!(post(s.port, "/v1/completions", bad).0, 400);
}

#[test]
fn a_grammar_or_tags_of_the_clients_own_bind_the_answer() {
    let (s, _) = scripted(TOOLS, "yes: <n>12</n> ok");
    let ask = |more: Value| {
        let mut body = json!({"model": "tiny", "messages": [{"role": "user", "content": "?"}]});
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        let (status, r) = post(s.port, "/v1/chat/completions", body);
        let text = r["choices"][0]["message"]["content"].as_str();
        (status, text.unwrap_or_default().to_string())
    };
    let all = "yes: <n>12</n> ok";
    let good = "root ::= (\"yes\" | \"no\") \": <n>\" [0-9]+ \"</n>\" .*";
    assert_eq!(ask(json!({"guided_grammar": good})), (200, all.into()));
    assert_eq!(ask(json!({"ebnf": good})).1, all);
    let bad = json!({"structured_outputs": {"grammar": "root ::= \"yes: <n>\" [0-1]+"}});
    assert_eq!(ask(bad).1, "yes: <n>1#");
    assert_eq!(ask(json!({"guided_grammar": "root ::= nothing"})).0, 400);
    let tags = |kind: &str| {
        json!({"response_format": {"type": "structural_tag", "triggers": ["<n>"],
        "structures": [{"begin": "<n>", "schema": {"type": kind}, "end": "</n>"}]}})
    };
    assert_eq!(ask(tags("integer")).1, all);
    assert_eq!(ask(tags("string")).1, "yes: <n>#");
}

#[test]
fn text_and_tokens_change_into_each_other() {
    let s = start(Vec::new(), 2);
    let (_, r) = post(
        s.port,
        "/tokenize",
        json!({"model": "tiny", "prompt": "abc"}),
    );
    assert_eq!(
        r,
        json!({"count": 3, "max_model_len": 64, "tokens": [65, 66, 67]})
    );
    let (_, r) = post(
        s.port,
        "/tokenize",
        json!({"messages": [{"role": "user", "content": "hi"}]}),
    );
    assert_eq!(r["count"], "u:hi\na:".len());
    let (_, r) = post(s.port, "/detokenize", json!({"tokens": [65, 66, 67]}));
    assert_eq!(r, json!({"prompt": "abc"}));
    assert_eq!(post(s.port, "/detokenize", json!({"tokens": [96]})).0, 400);
}
