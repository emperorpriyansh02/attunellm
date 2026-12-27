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
    BatchLanguageModel, Command, Event, LiveIo, SchedulerConfig, TextTokenizer, TokenText,
    TokenizerError, generate, logits_along, serve_live,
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
            vocab_size: 97, // with the end token
            stop: Vec::new(),
            description: "scripted".into(),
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
                *self.prompt.lock().unwrap() = Ascii.decode(&request.prompt).unwrap();
                let mut tokens = Ascii.encode(&self.answer).unwrap();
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

/// A server whose model writes `answer`, and where its prompts land.
fn scripted(template: &str, answer: &str) -> (Running, Arc<std::sync::Mutex<String>>) {
    let prompt = Arc::new(std::sync::Mutex::new(String::new()));
    let engine = Scripted {
        answer: answer.into(),
        prompt: prompt.clone(),
    };
    let engine = EngineThread::start(move || Ok(Box::new(engine) as Box<dyn LiveEngine>)).unwrap();
    (run(engine, template, vec![96]), prompt)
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
    let served = Served {
        name: "tiny".into(),
        tokenizer: Arc::new(Ascii),
        chat: ChatTemplate::new(template, "", "", true).unwrap(),
        stop: stop_ids,
        separate_reasoning: false,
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
