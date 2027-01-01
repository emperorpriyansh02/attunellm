//! Ollama's API: `/api/chat`, `/api/generate` and what its clients ask about
//! the models. One model is served, the one this server was started with, so
//! there is nothing to pull, make or unload.

use crate::sight::Medium;
use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response, Result as AxumResult};
use serde_json::{Map, Value, json};

use super::answer::{self, NDJSON, Writer, chat_body, json_body};
use super::openai::{BadRequest, CompletionBody, Defaults, KeepLast, Kind};
use super::tools::{Part, Thinking, ToolFormat};
use super::{
    ApiError, AppState, Before, CallIds, Ended, Finish, Jobs, begin_chat, chat::strftime, now,
    start,
};

/// What Ollama takes where neither the request nor the model says. Its
/// penalty on repetition is left out: it looks at the last 64 tokens alone.
const DEFAULTS: Defaults = Defaults {
    temperature: Some(0.8),
    top_p: Some(0.9),
    top_k: Some(40),
    min_p: None,
    repetition_penalty: None,
};

/// Options about the machine and the loading of a model, set when this
/// server started.
const HARMLESS: [&str; 13] = [
    "num_ctx",
    "num_keep",
    "num_batch",
    "num_gpu",
    "main_gpu",
    "num_thread",
    "numa",
    "low_vram",
    "use_mmap",
    "use_mlock",
    "vocab_only",
    "f16_kv",
    "repeat_last_n",
];

fn refuse<T>(why: impl Into<String>) -> Result<T, BadRequest> {
    Err(BadRequest(why.into()))
}

/// Ollama's `options` as OpenAI's and vLLM's fields.
fn options(b: &Value, into: &mut Map<String, Value>) -> Result<(), BadRequest> {
    for (name, v) in b["options"].as_object().into_iter().flatten() {
        let to = match name.as_str() {
            _ if v.is_null() || HARMLESS.contains(&name.as_str()) => continue,
            "num_predict" => match v.as_i64() {
                Some(n) if n < 0 => continue, // as many as there is room for
                _ => "max_tokens",
            },
            "repeat_penalty" => "repetition_penalty",
            "seed" => {
                // Any whole number; Ollama takes negative ones as well.
                let seed = v.as_i64().map(|s| json!(s as u64));
                into.insert("seed".into(), seed.unwrap_or_else(|| v.clone()));
                continue;
            }
            "temperature" | "top_k" | "top_p" | "min_p" | "stop" | "presence_penalty"
            | "frequency_penalty" => name,
            "mirostat" if v == 0 => continue,
            "typical_p" | "tfs_z" if v.as_f64() == Some(1.0) => continue,
            "mirostat_eta" | "mirostat_tau" => continue, // nothing without mirostat
            other => return refuse(format!("the option `{other}` is not supported")),
        };
        into.insert(to.into(), v.clone());
    }
    Ok(())
}

/// Ollama's request in OpenAI's words, `messages` its messages.
fn chat_of(b: &Value, messages: Vec<Value>) -> Result<Value, BadRequest> {
    let mut chat = Map::new();
    chat.insert("messages".into(), messages.into());
    options(b, &mut chat)?;
    if let Some(tools) = b["tools"].as_array().filter(|t| !t.is_empty()) {
        chat.insert("tools".into(), tools.clone().into());
    }
    let format = match &b["format"] {
        Value::Null => None,
        Value::String(s) if s.is_empty() => None,
        Value::String(s) if s == "json" => Some(json!({"type": "json_object"})),
        schema @ Value::Object(_) => {
            Some(json!({"type": "json_schema", "json_schema": {"schema": schema}}))
        }
        _ => return refuse("format must be \"json\" or a JSON schema"),
    };
    chat.extend(format.map(|f| ("response_format".to_string(), f)));
    let think = match &b["think"] {
        Value::Bool(on) => Some(json!({"enable_thinking": on})),
        Value::String(level) => Some(json!({"enable_thinking": true, "reasoning_effort": level})),
        _ => None,
    };
    chat.extend(think.map(|t| ("chat_template_kwargs".to_string(), t)));
    chat.insert("separate_reasoning".into(), true.into());
    if b["truncate"] != false {
        chat.insert("truncation".into(), "auto".into());
    }
    Ok(chat.into())
}

/// A content with Ollama's `images` (files in base64) before its text.
fn with_images(text: &Value, images: &Value) -> Result<Value, BadRequest> {
    let images = match images {
        Value::Null => return Ok(text.clone()),
        Value::Array(images) if images.is_empty() => return Ok(text.clone()),
        Value::Array(images) => images,
        _ => return refuse("images must be a list of files in base64"),
    };
    let mut parts = Vec::with_capacity(images.len() + 1);
    for image in images {
        let Some(data) = image.as_str() else {
            return refuse("images must be a list of files in base64");
        };
        let url = match data.starts_with("data:") {
            true => data.to_string(),
            false => format!("data:;base64,{data}"),
        };
        parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
    }
    parts.push(json!({"type": "text", "text": text.as_str().unwrap_or_default()}));
    Ok(parts.into())
}

fn message(m: &Value) -> Result<Value, BadRequest> {
    let mut out = json!({"role": m["role"], "content": with_images(&m["content"], &m["images"])?});
    for (from, to) in [
        ("thinking", "reasoning_content"),
        ("tool_name", "name"),
        ("tool_calls", "tool_calls"),
        ("tool_call_id", "tool_call_id"),
    ] {
        if !m[from].is_null() {
            out[to] = m[from].clone();
        }
    }
    for call in out["tool_calls"].as_array_mut().into_iter().flatten() {
        call["type"] = "function".into();
    }
    Ok(out)
}

fn error(e: &ApiError) -> Value {
    json!({"error": e.message})
}

/// Refuses a model that is not here, in Ollama's words; `:latest` is the
/// same as no tag.
fn serves(st: &AppState, b: &Value) -> Result<(), ApiError> {
    let name = b["model"].as_str().or(b["name"].as_str());
    let Some(name) = name.filter(|n| !n.is_empty()) else {
        return Err(ApiError::bad("model is required"));
    };
    if name.strip_suffix(":latest").unwrap_or(name) != st.served.name {
        return Err(ApiError {
            status: StatusCode::NOT_FOUND,
            message: format!("model '{name}' not found"),
        });
    }
    Ok(())
}

/// Writes Ollama's answer, a line of JSON for each piece.
struct Lines {
    model: String,
    /// `/api/chat` has messages, `/api/generate` a text.
    chat: bool,
    prompt_tokens: usize,
    began: Instant,
    /// When the answer's first piece came.
    first: Option<Instant>,
    text: String,
    thinking: String,
    calls: Vec<Value>,
    /// The call being written: its id, name and arguments, which go out whole.
    open: Option<(String, String, String)>,
}

impl Lines {
    /// One piece, with what is not empty; `more` holds the last line's facts.
    fn line(&self, text: &str, thinking: &str, calls: &[Value], more: Value) -> Value {
        let mut o = json!({"model": self.model, "done": false,
            "created_at": strftime("%Y-%m-%dT%H:%M:%SZ", now())});
        let to = if self.chat {
            o["message"] = json!({"role": "assistant", "content": text});
            &mut o["message"]
        } else {
            o["response"] = text.into();
            &mut o
        };
        if !thinking.is_empty() {
            to["thinking"] = thinking.into();
        }
        if !calls.is_empty() {
            to["tool_calls"] = calls.into();
        }
        if let (Some(o), Value::Object(more)) = (o.as_object_mut(), more) {
            o.extend(more);
        }
        o
    }

    fn close_call(&mut self, out: &mut String) {
        let Some((id, name, arguments)) = self.open.take() else {
            return;
        };
        // Arguments cut short by num_predict make no call.
        if let Ok(arguments @ Value::Object(_)) = serde_json::from_str(&arguments) {
            let call = json!({"id": id, "function": {
                "index": self.calls.len(), "name": name, "arguments": arguments}});
            let line = self.line("", "", std::slice::from_ref(&call), Value::Null);
            out.push_str(&format!("{line}\n"));
            self.calls.push(call);
        }
    }

    fn facts(&self, ended: &Ended) -> Value {
        let done = Instant::now();
        let first = self.first.unwrap_or(done);
        let nanos = |from: Instant, to: Instant| (to - from).as_nanos() as u64;
        json!({
            "done": true,
            "done_reason": if ended.finish == Finish::Length { "length" } else { "stop" },
            "total_duration": nanos(self.began, done),
            "load_duration": 0,
            "prompt_eval_count": self.prompt_tokens,
            "prompt_eval_duration": nanos(self.began, first),
            "eval_count": ended.tokens,
            "eval_duration": nanos(first, done),
        })
    }
}

impl Writer for Lines {
    fn begin(&mut self, _: &mut String) {}

    fn part(&mut self, part: Part, ids: &CallIds, out: &mut String) {
        self.first.get_or_insert_with(Instant::now);
        if !matches!(part, Part::Arguments { .. }) {
            self.close_call(out);
        }
        let line = match part {
            Part::Text(t) if t.is_empty() => return,
            Part::Text(t) => {
                self.text.push_str(&t);
                self.line(&t, "", &[], Value::Null)
            }
            Part::Reasoning(t) => {
                self.thinking.push_str(&t);
                self.line("", &t, &[], Value::Null)
            }
            Part::Call { index, name } => {
                self.open = Some((ids.of(index), name, String::new()));
                return;
            }
            Part::Arguments { text, .. } => {
                if let Some(open) = &mut self.open {
                    open.2.push_str(&text);
                }
                return;
            }
        };
        out.push_str(&format!("{line}\n"));
    }

    fn end(&mut self, ended: &Ended, out: &mut String) {
        self.close_call(out);
        let line = self.line("", "", &[], self.facts(ended));
        out.push_str(&format!("{line}\n"));
    }

    fn error(&mut self, e: &ApiError, out: &mut String) {
        out.push_str(&format!("{}\n", error(e)));
    }

    fn whole(&mut self, ended: &Ended) -> Value {
        self.line(&self.text, &self.thinking, &self.calls, self.facts(ended))
    }
}

/// An empty request only loads the model, which is always here.
fn loaded(st: &AppState, chat: bool) -> Response {
    let lines = Lines::new(st, chat, 0);
    let facts = json!({"done": true, "done_reason": "load"});
    Json(lines.line("", "", &[], facts)).into_response()
}

impl Lines {
    fn new(st: &AppState, chat: bool, prompt_tokens: usize) -> Self {
        Self {
            model: st.served.name.clone(),
            chat,
            prompt_tokens,
            began: Instant::now(),
            first: None,
            text: String::new(),
            thinking: String::new(),
            calls: Vec::new(),
            open: None,
        }
    }
}

async fn respond(
    st: Arc<AppState>,
    b: &Value,
    mut jobs: Jobs,
    chat: bool,
) -> Result<Response, ApiError> {
    let writer = Lines::new(&st, chat, jobs.prompt_tokens);
    let job = jobs.jobs.remove(0);
    // Streamed unless told not to.
    let streamed = (b["stream"] != false).then_some(NDJSON);
    answer::respond(st, job, writer, streamed).await
}

/// The model's defaults, then Ollama's.
fn defaults(st: &AppState) -> Defaults {
    let d = &st.served.defaults;
    Defaults {
        temperature: d.temperature.or(DEFAULTS.temperature),
        top_p: d.top_p.or(DEFAULTS.top_p),
        top_k: d.top_k.or(DEFAULTS.top_k),
        ..*d
    }
}

async fn answer_chat(
    st: Arc<AppState>,
    b: Value,
    messages: Vec<Value>,
    chat: bool,
) -> Result<Response, ApiError> {
    let mut body = chat_body(chat_of(&b, messages)?)?;
    body.common.fill(&defaults(&st));
    let jobs = begin_chat(&st, body, true).await?;
    respond(st, &b, jobs, chat).await
}

pub(super) async fn chat(State(st): State<Arc<AppState>>, bytes: Bytes) -> AxumResult<Response> {
    let answer = async {
        let b = json_body(&bytes)?;
        serves(&st, &b)?;
        let messages = b["messages"].as_array().into_iter().flatten().map(message);
        let messages: Vec<Value> = messages.collect::<Result<_, _>>()?;
        if messages.is_empty() {
            return Ok(loaded(&st, true));
        }
        answer_chat(st, b, messages, true).await
    };
    answer::or_error(answer.await, error)
}

pub(super) async fn generate(
    State(st): State<Arc<AppState>>,
    bytes: Bytes,
) -> AxumResult<Response> {
    let answer = async {
        let b = json_body(&bytes)?;
        serves(&st, &b)?;
        for name in ["suffix", "template", "context"] {
            let v = &b[name];
            let empty = v.is_null() || *v == "" || v.as_array().is_some_and(Vec::is_empty);
            if !empty {
                return Err(ApiError::bad(format!("`{name}` is not supported")));
            }
        }
        let prompt = b["prompt"].as_str().unwrap_or_default();
        if prompt.is_empty() {
            return Ok(loaded(&st, false));
        }
        if b["raw"] != true {
            let content = with_images(&b["prompt"], &b["images"])?;
            let user = json!({"role": "user", "content": content});
            let system = b["system"].as_str().filter(|s| !s.is_empty());
            let system = system.map(|s| json!({"role": "system", "content": s}));
            let messages = system.into_iter().chain([user]).collect();
            return answer_chat(st, b, messages, false).await;
        }
        if b["images"].as_array().is_some_and(|i| !i.is_empty()) {
            return Err(ApiError::bad("`images` with `raw` is not supported"));
        }
        // The prompt as it is, without the model's chat template.
        let mut raw = Map::new();
        raw.insert("prompt".into(), prompt.into());
        options(&b, &mut raw)?;
        let body = serde_json::from_value::<CompletionBody>(raw.into());
        let mut body = body.map_err(|e| ApiError::bad(e.to_string()))?;
        body.common.fill(&defaults(&st));
        let mut spec = body.common.check(Kind::Completion)?;
        spec.max_tokens = spec.max_tokens.or(Some(st.max_context));
        spec.up_to = true;
        spec.keep_last = Some(KeepLast::WhatFits);
        let prompts = body.prompts()?;
        let jobs = start(&st, &prompts, spec, Kind::Completion, None, Before::Nothing)?;
        respond(st, &b, jobs, false).await
    };
    answer::or_error(answer.await, error)
}

/// The one model, for the lists of those there are and those running.
pub(super) async fn tags(State(st): State<Arc<AppState>>) -> Json<Value> {
    let name = &st.served.name;
    let at = strftime("%Y-%m-%dT%H:%M:%SZ", st.created);
    Json(json!({"models": [{
        "name": name, "model": name, "modified_at": at, "size": 0, "digest": "",
        "context_length": st.max_context,
        "details": {"format": "", "family": "", "families": [], "parameter_size": "",
            "quantization_level": ""},
    }]}))
}

pub(super) async fn show(State(st): State<Arc<AppState>>, bytes: Bytes) -> AxumResult<Response> {
    let show = || {
        let b = json_body(&bytes)?;
        serves(&st, &b)?;
        let source = st.served.chat.source();
        let mut can = vec!["completion"];
        can.extend(ToolFormat::of_template(source).map(|_| "tools"));
        can.extend(Thinking::of_template(source).map(|_| "thinking"));
        if let Some(sight) = &st.served.sight {
            let senses = [(Medium::Picture, "vision"), (Medium::Sound, "audio")];
            let has = senses.into_iter().filter(|(k, _)| sight.takes(*k));
            can.extend(has.map(|(_, name)| name));
        }
        Ok(Json(json!({
            "template": source, "capabilities": can,
            "details": {"format": "", "family": "", "families": [], "parameter_size": "",
                "quantization_level": ""},
            "model_info": {"general.architecture": "attunellm",
                "attunellm.context_length": st.max_context},
        }))
        .into_response())
    };
    answer::or_error(show(), error)
}

pub(super) async fn version() -> Json<Value> {
    Json(json!({"version": env!("CARGO_PKG_VERSION")}))
}
