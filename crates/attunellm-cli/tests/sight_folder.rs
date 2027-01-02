//! Model folders that see, served over HTTP: pictures sent as files in each
//! API's own way, and answers that are transformers' (attunellm-model's
//! `fixtures/make_gemma_vision_fixtures.py`).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use attunellm_cli::server::{self, EngineThread, LiveEngine, Served};
use attunellm_cli::sight::{Link, Medium, Sight};
use attunellm_cli::{Device, Engine, Limits, gguf_folder};
use attunellm_core::TextTokenizer;
use attunellm_tokenizer::HfTokenizer;
use serde_json::{Value, json};

fn crate_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(name)
}

fn model(name: &str) -> PathBuf {
    crate_dir("attunellm-model/tests/fixtures").join(name)
}

/// Bytes in base64.
fn base64(bytes: &[u8]) -> String {
    const ALL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for three in bytes.chunks(3) {
        let mut all = [0; 3];
        all[..three.len()].copy_from_slice(three);
        let bits = u32::from_be_bytes([0, all[0], all[1], all[2]]);
        for i in 0..4 {
            let code = ALL[(bits >> (18 - 6 * i)) as usize & 63] as char;
            out.push(if i > three.len() { '=' } else { code });
        }
    }
    out
}

fn scene() -> String {
    let file = crate_dir("attunellm-image/tests/fixtures").join("scene.png");
    base64(&std::fs::read(file).unwrap())
}

struct Running {
    port: u16,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.stop.take().map(|s| s.send(()));
        let _ = self.thread.take().map(|t| t.join());
    }
}

fn serve(name: &str, pictures: bool) -> Running {
    serve_steps(name, pictures, 96)
}

/// With steps of at most `max_tokens` tokens.
fn serve_steps(name: &str, pictures: bool, max_tokens: usize) -> Running {
    let dir = gguf_folder(&model(name)).unwrap();
    let limits = Limits {
        max_batch: 4,
        // A window of Voxtral's is 375 tokens.
        max_context: if name.contains("voxtral") { 512 } else { 128 },
        max_tokens,
        page_size: 8,
        pictures,
        ..Limits::default()
    };
    let d = dir.clone();
    let engine = EngineThread::start(move || {
        Engine::open(&d, limits, Device::Cpu)
            .map(|e| Box::new(e) as Box<dyn LiveEngine>)
            .map_err(|e| e.to_string())
    })
    .unwrap();
    assert_eq!(engine.facts.sees, pictures);
    let tokenizer = HfTokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let sight = Sight::open(&dir, |t| tokenizer.encode(t).ok()).unwrap();
    let served = Served {
        name: "m".into(),
        tokenizer: Arc::new(tokenizer),
        chat: server::chat::ChatTemplate::from_dir(&dir).unwrap(),
        stop: Vec::new(),
        separate_reasoning: false,
        thinking: server::tools::Effort::Free,
        defaults: Default::default(),
        sight: sight.filter(|_| pictures),
    };
    let router = server::router(served, &engine);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let thread = std::thread::spawn(move || {
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            let listener = tokio::net::TcpListener::from_std(listener).unwrap();
            let end = async {
                let _ = stopped.await;
            };
            server::run(listener, router, end).await.unwrap();
        });
        engine.stop();
    });
    Running {
        port,
        stop: Some(stop),
        thread: Some(thread),
    }
}

fn post(s: &Running, path: &str, body: &Value) -> (u16, Value) {
    let body = body.to_string();
    let mut c = std::net::TcpStream::connect(("127.0.0.1", s.port)).unwrap();
    write!(
        c,
        "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut raw = String::new();
    c.read_to_string(&mut raw).unwrap();
    let status = raw[9..12].parse().unwrap();
    let (_, body) = raw.split_once("\r\n\r\n").unwrap();
    let from = body.find('{').unwrap_or(0);
    let to = body.rfind('}').map_or(body.len(), |i| i + 1);
    let json = serde_json::from_str(&body[from..to]);
    (status, json.unwrap_or_else(|e| panic!("{e}: {raw}")))
}

fn reference(name: &str) -> Value {
    let text = std::fs::read_to_string(model(&format!("{name}_ref.json"))).unwrap();
    serde_json::from_str::<Value>(&text).unwrap()["chat"].clone()
}

#[test]
fn a_chat_with_pictures_is_answered_as_by_transformers_in_every_api() {
    let s = serve("tiny_gemma3_vision", true);
    let want = reference("tiny_gemma3_vision");
    let (text, n) = (&want["text"], want["ids"].as_array().unwrap().len());
    let data = scene();
    let url = format!("data:image/png;base64,{data}");

    let image = json!({"type": "image_url", "image_url": {"url": url}});
    let said = |t: &str| json!({"type": "text", "text": t});
    let messages = json!([
        {"role": "user", "content": [image, said("look at this")]},
        {"role": "assistant", "content": "that is w40"},
        {"role": "user", "content": [said("and "), image, said("w41")]},
    ]);
    let chat = json!({"messages": messages, "max_tokens": 8, "temperature": 0});
    for round in 0..2 {
        let (status, got) = post(&s, "/v1/chat/completions", &chat);
        assert_eq!(status, 200, "{got}");
        assert_eq!(got["choices"][0]["message"]["content"], *text);
        assert_eq!(got["usage"]["prompt_tokens"], n);
        let cached = got["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64();
        assert_eq!(cached.unwrap_or(0) > 40, round == 1, "{got}");
    }
    let (_, tokens) = post(&s, "/tokenize", &json!({"messages": messages}));
    assert_eq!(tokens["tokens"], want["ids"]);

    let image = json!({"type": "image", "source": {"type": "base64", "media_type": "image/png",
        "data": data}});
    let body = json!({"model": "m", "max_tokens": 8, "temperature": 0, "messages": [
        {"role": "user", "content": [image, said("look at this")]},
        {"role": "assistant", "content": "that is w40"},
        {"role": "user", "content": [said("and "), image, said("w41")]}]});
    let (status, got) = post(&s, "/v1/messages", &body);
    assert_eq!((status, &got["content"][0]["text"]), (200, text), "{got}");
    let (_, count) = post(&s, "/v1/messages/count_tokens", &body);
    assert_eq!(count["input_tokens"], n);

    let image = json!({"type": "input_image", "image_url": url});
    let said = |t: &str| json!({"type": "input_text", "text": t});
    let (status, got) = post(
        &s,
        "/v1/responses",
        &json!({"max_output_tokens": 8, "temperature": 0, "input": [
            {"role": "user", "content": [image, said("look at this")]},
            {"role": "assistant", "content": [{"type": "output_text", "text": "that is w40"}]},
            {"role": "user", "content": [said("and "), image, said("w41")]}]}),
    );
    assert_eq!(status, 200, "{got}");
    assert_eq!(got["output"][0]["content"][0]["text"], *text);

    // Ollama's pictures come before the text.
    let ollama = json!({"model": "m", "stream": false, "options": {"temperature": 0, "num_predict": 8},
        "messages": [{"role": "user", "content": "look at this", "images": [data]}]});
    let (status, chat) = post(&s, "/api/chat", &ollama);
    assert_eq!(status, 200, "{chat}");
    let same = json!({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": url}, {"type": "text", "text": "look at this"}]}],
        "max_tokens": 8, "temperature": 0});
    let (_, want) = post(&s, "/v1/chat/completions", &same);
    assert_eq!(
        chat["message"]["content"],
        want["choices"][0]["message"]["content"]
    );
    let generate = json!({"model": "m", "stream": false, "prompt": "look at this", "images": [data],
        "options": {"temperature": 0, "num_predict": 8}});
    let (_, got) = post(&s, "/api/generate", &generate);
    assert_eq!(got["response"], chat["message"]["content"]);
    let (_, about) = post(&s, "/api/show", &json!({"model": "m"}));
    let can = about["capabilities"].as_array().unwrap();
    assert!(can.contains(&json!("vision")));
}

#[test]
fn gemmas_hear_and_see_files_as_transformers_does() {
    let speech = crate_dir("attunellm-audio/tests/fixtures").join("speech.wav");
    let file = std::fs::read(speech).unwrap();
    let picture = json!({"type": "image_url", "image_url": {
        "url": format!("data:image/png;base64,{}", scene())}});
    let sounds = |file: &[u8]| {
        let speech = base64(file);
        let url = format!("data:audio/wav;base64,{speech}");
        [
            json!({"type": "input_audio", "input_audio": {"data": speech, "format": "wav"}}),
            json!({"type": "audio_url", "audio_url": {"url": url}}),
        ]
    };
    // Gemma 3n's reference is of a clip of a multiple of 128 samples.
    let whole = (file.len() - 44) / 256 * 256;
    let mut cut = file[..44 + whole].to_vec();
    cut[4..8].copy_from_slice(&(whole as u32 + 36).to_le_bytes());
    cut[40..44].copy_from_slice(&(whole as u32).to_le_bytes());
    // As safetensors, and as GGUF with the towers in a file beside.
    let both = ["tiny_gemma4_small", "tiny_gemma4_unified"];
    let both = both.iter().flat_map(|n| [(*n, ""), (*n, "_gguf")]);
    for (name, form) in both.chain([("tiny_gemma3n_sight", "")]) {
        let sounds = sounds(if name.contains("3n") { &cut } else { &file });
        let s = serve(&format!("{name}{form}"), true);
        let text = std::fs::read_to_string(model(&format!("{name}_ref.json"))).unwrap();
        let want: Value = serde_json::from_str(&text).unwrap();
        let parts = [
            ("picture", &picture),
            ("sound", &sounds[0]),
            ("sound", &sounds[1]),
        ];
        for (key, part) in parts {
            let content = json!([part, {"type": "text", "text": "what is this"}]);
            let messages = json!([{"role": "user", "content": content}]);
            let (_, tokens) = post(&s, "/tokenize", &json!({"messages": messages}));
            assert_eq!(tokens["tokens"], want[key]["ids"], "{name}{form}, {key}");
            let chat = json!({"messages": messages, "max_tokens": 8, "temperature": 0});
            let (status, got) = post(&s, "/v1/chat/completions", &chat);
            assert_eq!(status, 200, "{got}");
            let said = &got["choices"][0]["message"]["content"];
            assert_eq!(*said, want[key]["text"], "{name}{form}, {key}");
        }
        let (_, about) = post(&s, "/api/show", &json!({"model": "m"}));
        let can = about["capabilities"].as_array().unwrap();
        assert!(can.contains(&json!("vision")) && can.contains(&json!("audio")));
    }
}

/// Mistral's: lines of a picture that end with tokens of the text, more of
/// them than a step takes, in a model stored as values, in 8 bits, as GGUF with
/// the eye in a file beside, and in Mistral's own format.
#[test]
fn mistrals_see_files_as_transformers_does() {
    let url = format!("data:image/png;base64,{}", scene());
    let picture = json!({"type": "image_url", "image_url": {"url": url}});
    for (name, tokens) in [
        ("tiny_mistral3_sight", 96),
        ("tiny_mistral3_sight", 7),
        ("tiny_mistral3_sight_fp8", 96),
        ("tiny_mistral3_sight_gguf", 96),
        ("tiny_mistral3_sight_native", 96),
    ] {
        let of = name.trim_end_matches("_gguf").trim_end_matches("_native");
        let file = format!("{of}_ref.json");
        let text = std::fs::read_to_string(model(&file)).unwrap();
        let want = &serde_json::from_str::<Value>(&text).unwrap()["picture"];
        let s = serve_steps(name, true, tokens);
        let content = json!([picture, {"type": "text", "text": "what is this"}]);
        let messages = json!([{"role": "user", "content": content}]);
        let (_, all) = post(&s, "/tokenize", &json!({"messages": messages}));
        assert_eq!(all["tokens"], want["ids"], "{name}");
        let chat = json!({"messages": messages, "max_tokens": 8, "temperature": 0});
        // The second time from the cache.
        for again in 0..2 {
            let (status, got) = post(&s, "/v1/chat/completions", &chat);
            assert_eq!(status, 200, "{got}");
            let said = &got["choices"][0]["message"]["content"];
            assert_eq!(*said, want["text"], "{name}, steps of {tokens}, {again}");
        }
    }
}

/// Qwen's: a picture's tokens have places of their own, a line and a column,
/// and the text after it goes on from its longer side.
#[test]
fn qwens_see_files_as_transformers_does() {
    let url = format!("data:image/png;base64,{}", scene());
    let picture = json!({"type": "image_url", "image_url": {"url": url}});
    for (name, steps) in [
        ("tiny_qwen3_vl", 96),
        ("tiny_qwen3_vl", 7),
        ("tiny_qwen25_vl", 96),
        ("tiny_qwen25_vl", 7),
        ("tiny_qwen3_vl_gguf", 96),
        ("tiny_qwen25_vl_gguf", 96),
    ] {
        let of = name.trim_end_matches("_gguf");
        let text = std::fs::read_to_string(model(&format!("{of}_ref.json"))).unwrap();
        let want = &serde_json::from_str::<Value>(&text).unwrap()["picture"];
        let s = serve_steps(name, true, steps);
        let content = json!([picture, {"type": "text", "text": "what is this"}]);
        let messages = json!([{"role": "user", "content": content}]);
        let (_, all) = post(&s, "/tokenize", &json!({"messages": messages}));
        assert_eq!(all["tokens"], want["ids"], "{name}");
        let chat = json!({"messages": messages, "max_tokens": 8, "temperature": 0});
        // The second time from the cache.
        for again in 0..2 {
            let (status, got) = post(&s, "/v1/chat/completions", &chat);
            assert_eq!(status, 200, "{got}");
            let said = &got["choices"][0]["message"]["content"];
            assert_eq!(*said, want["text"], "{name}, steps of {steps}, {again}");
        }
    }
}

/// Voxtral's: a clip of any length up to 20 minutes, in whole windows of 30 s,
/// read over as many steps as it takes.
#[test]
fn voxtral_hears_a_clip_in_a_chat_as_transformers_does() {
    let text = std::fs::read_to_string(model("tiny_voxtral_ref.json")).unwrap();
    let want = &serde_json::from_str::<Value>(&text).unwrap()["a"]["chat"];
    let wav = crate_dir("attunellm-audio").join("tests/fixtures/speech.wav");
    let data = base64(&std::fs::read(wav).unwrap());
    let sound = json!({"type": "input_audio", "input_audio": {"data": data, "format": "wav"}});
    let messages =
        json!([{"role": "user", "content": [sound, {"type": "text", "text": "w70 w71"}]}]);
    for steps in [512, 96] {
        let s = serve_steps("tiny_voxtral", true, steps);
        let (_, all) = post(&s, "/tokenize", &json!({"messages": messages}));
        assert!(all["tokens"] == want["prompt"], "another prompt: {all}");
        let chat = json!({"messages": messages, "max_tokens": 8, "temperature": 0});
        for again in 0..2 {
            let (status, got) = post(&s, "/v1/chat/completions", &chat);
            assert_eq!(status, 200, "{got}");
            let words = want["tokens"].as_array().unwrap().iter();
            let words: Vec<_> = words.map(|t| format!("w{t}")).collect();
            let said = &got["choices"][0]["message"]["content"];
            let said = said.as_str().unwrap().trim_start();
            assert_eq!(said, words.join(" "), "steps of {steps}, {again}");
        }
    }
}

#[test]
fn a_model_that_writes_blocks_answers_chats_as_transformers_does() {
    let s = serve("tiny_diffusiongemma", true);
    let text = std::fs::read_to_string(model("tiny_diffusiongemma_ref.json")).unwrap();
    let want: Value = serde_json::from_str(&text).unwrap();
    let url = format!("data:image/png;base64,{}", scene());
    let picture = json!({"type": "image_url", "image_url": {"url": url}});
    let words = json!({"type": "text", "text": "what is this"});
    let chat = |content: Value, more: Value| {
        let mut body = json!({"messages": [{"role": "user", "content": content}],
            "max_tokens": 24, "temperature": 0, "seed": 7, "stop_token_ids": [1]});
        for (key, value) in more.as_object().unwrap() {
            body[key] = value.clone();
        }
        body
    };
    for (key, content) in [
        ("text", json!([words])),
        ("picture", json!([picture, words])),
    ] {
        let want = &want["chats"][key];
        let body = chat(content, json!({}));
        let (_, tokens) = post(&s, "/tokenize", &json!({"messages": body["messages"]}));
        assert_eq!(tokens["tokens"], want["ids"], "{key}");
        let (status, got) = post(&s, "/v1/chat/completions", &body);
        assert_eq!(status, 200, "{got}");
        let said = &got["choices"][0]["message"]["content"];
        assert_eq!(*said, want["text"], "{key}");
    }
    // What needs one token after another is refused, not answered wrongly.
    for more in [
        json!({"logprobs": true}),
        json!({"response_format": {"type": "json_object"}}),
    ] {
        let (status, got) = post(&s, "/v1/chat/completions", &chat(json!([words]), more));
        assert_eq!(status, 400, "{got}");
    }
}

#[test]
fn a_model_with_an_encoder_answers_chats_as_transformers_does() {
    let text = std::fs::read_to_string(model("tiny_t5gemma_ref.json")).unwrap();
    let want: Value = serde_json::from_str(&text).unwrap();
    let url = format!("data:image/png;base64,{}", scene());
    let picture = json!({"type": "image_url", "image_url": {"url": url}});
    let words = json!({"type": "text", "text": "what is this"});
    for (name, sees) in [("t5gemma", false), ("t5gemma2", true)] {
        let s = serve(&format!("tiny_{name}"), sees);
        let mut chats = vec![("text", json!([words]))];
        if sees {
            chats.push(("picture", json!([picture, words])));
        }
        for (key, content) in chats {
            let want = &want[format!("{name}_chats")][key];
            let messages = json!([{"role": "user", "content": content}]);
            let (_, tokens) = post(&s, "/tokenize", &json!({"messages": messages}));
            assert_eq!(tokens["tokens"], want["ids"], "{name}, {key}");
            let chat = json!({"messages": messages, "max_tokens": 24, "temperature": 0});
            for again in 0..2 {
                let (status, got) = post(&s, "/v1/chat/completions", &chat);
                assert_eq!(status, 200, "{got}");
                let said = &got["choices"][0]["message"]["content"];
                assert_eq!(*said, want["text"], "{name}, {key}, {again}");
            }
            // The answer may be one word again and again: what the first token
            // could have been tells more.
            let mut ask = chat.clone();
            ask["logprobs"] = true.into();
            ask["top_logprobs"] = 5.into();
            let (_, got) = post(&s, "/v1/chat/completions", &ask);
            let top = &got["choices"][0]["logprobs"]["content"][0]["top_logprobs"];
            let top: Vec<f64> = (top.as_array().unwrap().iter())
                .map(|t| t["logprob"].as_f64().unwrap())
                .collect();
            for (got, want) in top.iter().zip(want["first"].as_array().unwrap()) {
                let far = (got - want.as_f64().unwrap()).abs();
                assert!(far < 1e-4, "{name}, {key}: {top:?} {}", want);
            }
            assert_eq!(top.len(), 5);
        }
    }
}

#[test]
fn paligemma_reads_its_pictures_and_the_text_after_them() {
    let s = serve("tiny_paligemma", true);
    let want = reference("tiny_paligemma");
    let url = format!("data:image/png;base64,{}", scene());
    let messages = json!([{"role": "user", "content": [
        {"type": "text", "text": "what is here"}, {"type": "image_url", "image_url": {"url": url}}]}]);
    let (_, tokens) = post(&s, "/tokenize", &json!({"messages": messages}));
    assert_eq!(tokens["tokens"], want["ids"]);
    let chat = json!({"messages": messages, "max_tokens": 8, "temperature": 0});
    let (status, got) = post(&s, "/v1/chat/completions", &chat);
    assert_eq!(status, 200, "{got}");
    assert_eq!(got["choices"][0]["message"]["content"], want["text"]);
}

#[test]
fn a_gguf_model_sees_through_the_mmproj_file_beside_it() {
    let s = serve("tiny_gemma3_vision_gguf", true);
    let want = reference("tiny_gemma3_vision");
    let image = json!({"type": "image_url", "image_url": {
        "url": format!("data:image/png;base64,{}", scene())}});
    let said = |t: &str| json!({"type": "text", "text": t});
    let messages = json!([
        {"role": "user", "content": [image, said("look at this")]},
        {"role": "assistant", "content": "that is w40"},
        {"role": "user", "content": [said("and "), image, said("w41")]},
    ]);
    let chat = json!({"messages": messages, "max_tokens": 8, "temperature": 0});
    let (status, got) = post(&s, "/v1/chat/completions", &chat);
    assert_eq!(status, 200, "{got}");
    assert_eq!(got["choices"][0]["message"]["content"], want["text"]);
    // A file of its own, given by name, finds the tower too.
    let file = model("tiny_gemma3_vision_gguf").join("model-F16.gguf");
    assert!(gguf_folder(&file).unwrap().join("mmproj.gguf").exists());
}

#[test]
fn a_linked_picture_is_fetched_where_allowed() {
    let dir = model("tiny_gemma3_vision");
    let tokenizer = HfTokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let sight = Sight::open(&dir, |t| tokenizer.encode(t).ok()).unwrap();
    let sight = sight.unwrap().fetching(true);
    let file = crate_dir("attunellm-image/tests/fixtures").join("scene.png");
    let file = std::fs::read(file).unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let sent = file.clone();
    let site = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut c, _) = listener.accept().unwrap();
            let mut asked = [0; 1024];
            let n = c.read(&mut asked).unwrap();
            let found = asked[..n].starts_with(b"GET /scene.png ");
            let status = if found { "200 OK" } else { "404 Not Found" };
            let head = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                sent.len()
            );
            c.write_all(head.as_bytes()).unwrap();
            c.write_all(&sent).unwrap();
        }
    });
    let link = |name: &str| Link {
        medium: Medium::Picture,
        url: format!("http://127.0.0.1:{port}/{name}"),
    };
    let shown = sight.show(&link("scene.png"));
    assert_eq!(shown.unwrap(), sight.read(Medium::Picture, &file).unwrap());
    let missing = sight.show(&link("other.png"));
    assert!(missing.unwrap_err().contains("404"));
    site.join().unwrap();
}

#[test]
fn what_is_no_picture_is_refused() {
    let s = serve("tiny_gemma3_vision", true);
    let ask = |s: &Running, url: &str, text: &str| {
        let content = json!([{"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": text}]);
        let body = json!({"messages": [{"role": "user", "content": content}], "max_tokens": 2});
        let (status, got) = post(s, "/v1/chat/completions", &body);
        (status, got["error"]["message"].to_string())
    };
    let good = format!("data:image/png;base64,{}", scene());
    assert_eq!(ask(&s, &good, "look").0, 200);
    for (url, why) in [
        ("data:image/png;base64,AAAA", "not a picture"),
        ("data:image/png;base64,!", "is broken"),
        ("http://localhost/x.png", "--fetch-media"),
        ("/etc/passwd", "data: or http"),
    ] {
        let (status, message) = ask(&s, url, "look");
        assert!(status == 400 && message.contains(why), "{url}: {message}");
    }
    // A client cannot write a picture's sign into the text.
    let (status, message) = ask(&s, &good, "look <start_of_image>");
    assert!(
        status == 400 && message.contains("places for 2"),
        "{message}"
    );
    // The same model without its tower.
    let s = serve("tiny_gemma3_vision", false);
    let (status, message) = ask(&s, &good, "look");
    assert!(status == 400 && message.contains("no pictures"));
}
