//! Anthropic's Messages API: `/v1/messages` and its `count_tokens`, for
//! clients written for Claude (its SDKs, Claude Code).

use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response, Result as AxumResult};
use serde_json::{Map, Value, json};

use super::answer::{self, SSE, Writer, chat_body, event, json_body};
use super::openai::{BadRequest, ChatBody, Kind};
use super::tools::Part;
use super::{ApiError, AppState, CallIds, Ended, Finish, begin_chat, chat_prompt};

/// Fields that change nothing in an answer here.
const HARMLESS: [&str; 4] = [
    "metadata",
    "service_tier",
    "context_management",
    "inference_geo",
];

fn refuse<T>(why: impl Into<String>) -> Result<T, BadRequest> {
    Err(BadRequest(why.into()))
}

/// A text, or the texts of a list of text blocks.
fn texts(v: &Value, what: &str) -> Result<String, BadRequest> {
    let mut all = Vec::new();
    match v {
        Value::Null => {}
        Value::String(s) => return Ok(s.clone()),
        Value::Array(blocks) => {
            for b in blocks {
                match (b["type"].as_str(), b["text"].as_str()) {
                    (Some("text"), Some(t)) => all.push(t),
                    (kind, _) => {
                        let kind = kind.unwrap_or("?");
                        return refuse(format!("{what} of type {kind} is not supported"));
                    }
                }
            }
        }
        _ => return refuse(format!("{what} must be a text or a list of blocks")),
    }
    Ok(all.join("\n"))
}

/// An image's source as an `image_url` part.
fn image(source: &Value) -> Result<Value, BadRequest> {
    let url = match (source["type"].as_str(), &source["data"], &source["url"]) {
        (Some("base64"), Value::String(data), _) => {
            let kind = source["media_type"].as_str().unwrap_or_default();
            format!("data:{kind};base64,{data}")
        }
        (Some("url"), _, Value::String(url)) => url.clone(),
        _ => return refuse("an image needs a source of type base64 or url"),
    };
    Ok(json!({"type": "image_url", "image_url": {"url": url}}))
}

/// One of Anthropic's messages as OpenAI's: the results of tools first, each
/// a message of its own.
fn message(m: &Value, out: &mut Vec<Value>) -> Result<(), BadRequest> {
    let Some(role) = m["role"].as_str() else {
        return refuse("a message needs a role");
    };
    let blocks = match &m["content"] {
        Value::String(s) => {
            out.push(json!({"role": role, "content": s}));
            return Ok(());
        }
        Value::Array(blocks) => blocks,
        _ => return refuse("a message's content must be a text or a list of blocks"),
    };
    let (mut said, mut thought, mut calls) = (Vec::new(), Vec::new(), Vec::new());
    for b in blocks {
        match b["type"].as_str().unwrap_or("?") {
            "text" => said.push(json!({"type": "text", "text": b["text"]})),
            "image" => said.push(image(&b["source"])?),
            "thinking" => thought.push(b["thinking"].as_str().unwrap_or_default()),
            "redacted_thinking" => {}
            "tool_use" => calls.push(json!({"id": b["id"], "type": "function",
                "function": {"name": b["name"], "arguments": b["input"]}})),
            "tool_result" => out.push(json!({"role": "tool", "tool_call_id": b["tool_use_id"],
                "content": texts(&b["content"], "a tool result")?})),
            kind => return refuse(format!("content of type {kind} is not supported")),
        }
    }
    if said.is_empty() && thought.is_empty() && calls.is_empty() {
        return Ok(()); // results only
    }
    // Blocks of text are lines of one.
    let mut content: Vec<Value> = Vec::with_capacity(said.len());
    for part in said {
        match content.last_mut() {
            Some(last) if last["type"] == "text" && part["type"] == "text" => {
                let both = [&last["text"], &part["text"]].map(|t| t.as_str().unwrap_or_default());
                last["text"] = both.join("\n").into();
            }
            _ => content.push(part),
        }
    }
    let content = match &content[..] {
        [] => "".into(),
        [only] if only["type"] == "text" => only["text"].clone(),
        _ => content.into(),
    };
    let mut message = json!({"role": role, "content": content});
    if !thought.is_empty() {
        message["reasoning_content"] = thought.join("\n").into();
    }
    if !calls.is_empty() {
        message["tool_calls"] = calls.into();
    }
    out.push(message);
    Ok(())
}

fn tool(t: &Value) -> Result<Value, BadRequest> {
    match t["type"].as_str() {
        None | Some("custom") => Ok(json!({"type": "function", "function": {
            "name": t["name"], "description": t["description"].as_str().unwrap_or_default(),
            "parameters": t["input_schema"]}})),
        Some(kind) => refuse(format!("the server tool {kind} is not here")),
    }
}

/// Anthropic's request in OpenAI's words.
fn chat_of(b: &Value) -> Result<Value, BadRequest> {
    let mut chat = Map::new();
    let mut messages = Vec::new();
    let system = texts(&b["system"], "a system prompt")?;
    if !system.is_empty() {
        messages.push(json!({"role": "system", "content": system}));
    }
    let Some(list) = b["messages"].as_array() else {
        return refuse("messages must be a list");
    };
    for m in list {
        message(m, &mut messages)?;
    }
    chat.insert("messages".into(), messages.into());
    // A thinking model thinks only where it is asked to, as Claude.
    let mut thinks = false;
    for (name, v) in b.as_object().into_iter().flatten() {
        let mut set = |name: &str, v: Value| chat.insert(name.into(), v);
        match name.as_str() {
            "system" | "messages" => {}
            _ if v.is_null() || HARMLESS.contains(&name.as_str()) => {}
            "model" | "max_tokens" | "temperature" | "top_p" | "top_k" | "stream" => {
                set(name, v.clone());
            }
            "stop_sequences" => {
                set("stop", v.clone());
            }
            "tools" => {
                let tools = v.as_array().into_iter().flatten().map(tool);
                set("tools", tools.collect::<Result<_, _>>()?);
            }
            "tool_choice" => {
                let choice = match v["type"].as_str() {
                    Some("auto") => json!("auto"),
                    Some("any") => json!("required"),
                    Some("none") => json!("none"),
                    Some("tool") => json!({"type": "function", "function": {"name": v["name"]}}),
                    _ => return refuse("tool_choice must be auto, any, tool or none"),
                };
                set("tool_choice", choice);
                if v["disable_parallel_tool_use"] == true {
                    set("parallel_tool_calls", false.into());
                }
            }
            "thinking" => {
                thinks = v["type"] != "disabled";
                if let (true, Some(most)) = (thinks, v["budget_tokens"].as_u64()) {
                    set("thinking_budget", most.into());
                }
            }
            "output_config" | "output_format" => {
                let format = if name == "output_config" {
                    &v["format"]
                } else {
                    v
                };
                if format["type"] == "json_schema" {
                    let schema = json!({"schema": format["schema"]});
                    set(
                        "response_format",
                        json!({"type": "json_schema", "json_schema": schema}),
                    );
                } else if !format.is_null() {
                    return refuse("the output format must be json_schema");
                }
            }
            other => return refuse(format!("`{other}` is not supported")),
        }
    }
    chat.insert("separate_reasoning".into(), true.into());
    chat.insert(
        "chat_template_kwargs".into(),
        json!({"enable_thinking": thinks}),
    );
    Ok(chat.into())
}

fn error(e: &ApiError) -> Value {
    let kind = match e.status {
        StatusCode::BAD_REQUEST => "invalid_request_error",
        StatusCode::NOT_FOUND => "not_found_error",
        _ => "api_error",
    };
    json!({"type": "error", "error": {"type": kind, "message": e.message}})
}

/// Writes Anthropic's message: a list of blocks, each opened, added to and
/// closed.
struct Message {
    id: usize,
    model: String,
    prompt_tokens: usize,
    /// The blocks so far; the last is open until another begins.
    blocks: Vec<Value>,
    /// The open call's input, a JSON text.
    input: String,
}

impl Message {
    fn object(&self, content: Value) -> Value {
        json!({"id": format!("msg_{}", self.id), "type": "message", "role": "assistant",
            "model": self.model, "content": content, "stop_reason": null, "stop_sequence": null,
            "usage": {"input_tokens": self.prompt_tokens, "output_tokens": 0}})
    }

    fn close(&mut self, out: &mut String) {
        let Some(last) = self.blocks.len().checked_sub(1) else {
            return;
        };
        if self.blocks[last]["type"] == "tool_use" {
            // An input cut short by max_tokens is no JSON: what there is of
            // it went out in the stream.
            let input = serde_json::from_str(&std::mem::take(&mut self.input));
            self.blocks[last]["input"] = input.unwrap_or_else(|_| json!({}));
        }
        let stop = json!({"type": "content_block_stop", "index": last});
        event("content_block_stop", &stop, out);
    }

    fn open(&mut self, block: Value, out: &mut String) {
        self.close(out);
        let start = json!({"type": "content_block_start", "index": self.blocks.len(),
            "content_block": block});
        event("content_block_start", &start, out);
        self.blocks.push(block);
    }

    fn delta(&self, delta: Value, out: &mut String) {
        let delta = json!({"type": "content_block_delta", "index": self.blocks.len() - 1,
            "delta": delta});
        event("content_block_delta", &delta, out);
    }

    /// More text for a block of this kind, a new one if another is open.
    fn add(&mut self, kind: &str, text: String, out: &mut String) {
        if self.blocks.last().is_none_or(|b| b["type"] != kind) {
            let mut block = json!({"type": kind, kind: ""});
            if kind == "thinking" {
                block["signature"] = "".into();
            }
            self.open(block, out);
        }
        self.delta(json!({"type": format!("{kind}_delta"), kind: text}), out);
        if let Some(Value::String(all)) = self.blocks.last_mut().map(|b| &mut b[kind]) {
            all.push_str(&text);
        }
    }

    fn reason(ended: &Ended) -> &'static str {
        match ended.finish {
            Finish::ToolCalls => "tool_use",
            Finish::Length => "max_tokens",
            Finish::Stop if ended.stop.is_some() => "stop_sequence",
            Finish::Stop => "end_turn",
        }
    }

    /// The prompt's tokens from the cache are counted apart.
    fn usage(&self, ended: &Ended) -> Value {
        let cached = ended.cached.unwrap_or(0);
        json!({"input_tokens": self.prompt_tokens - cached, "cache_read_input_tokens": cached,
            "cache_creation_input_tokens": 0, "output_tokens": ended.tokens})
    }
}

impl Writer for Message {
    fn begin(&mut self, out: &mut String) {
        let start = json!({"type": "message_start", "message": self.object(json!([]))});
        event("message_start", &start, out);
    }

    fn part(&mut self, part: Part, ids: &CallIds, out: &mut String) {
        match part {
            Part::Text(t) if t.is_empty() => {}
            Part::Text(t) => self.add("text", t, out),
            Part::Reasoning(t) => self.add("thinking", t, out),
            Part::Call { index, name } => {
                let id = ids.of(index);
                self.open(
                    json!({"type": "tool_use", "id": id, "name": name, "input": {}}),
                    out,
                );
            }
            Part::Arguments { text, .. } => {
                self.input.push_str(&text);
                self.delta(
                    json!({"type": "input_json_delta", "partial_json": text}),
                    out,
                );
            }
        }
    }

    fn end(&mut self, ended: &Ended, out: &mut String) {
        self.close(out);
        let delta = json!({"type": "message_delta", "usage": self.usage(ended),
            "delta": {"stop_reason": Self::reason(ended), "stop_sequence": ended.stop}});
        event("message_delta", &delta, out);
        event("message_stop", &json!({"type": "message_stop"}), out);
    }

    fn error(&mut self, e: &ApiError, out: &mut String) {
        event("error", &error(e), out);
    }

    fn whole(&mut self, ended: &Ended) -> Value {
        let blocks = std::mem::take(&mut self.blocks);
        let mut o = self.object(blocks.into());
        o["stop_reason"] = Self::reason(ended).into();
        o["stop_sequence"] = json!(ended.stop);
        o["usage"] = self.usage(ended);
        o
    }
}

/// The request, checked as far as the model's name.
fn read(st: &AppState, bytes: &Bytes) -> Result<ChatBody, ApiError> {
    let chat = chat_body(chat_of(&json_body(bytes)?)?)?;
    st.serves(chat.common.model.as_deref())?;
    Ok(chat)
}

async fn answer_to(st: Arc<AppState>, bytes: &Bytes) -> Result<Response, ApiError> {
    let chat = read(&st, bytes)?;
    if chat.common.max_tokens.is_none() {
        return Err(ApiError::bad("max_tokens is required"));
    }
    let streamed = chat.common.stream.then_some(SSE);
    // Its clients ask for far more tokens than small models have room for.
    let mut jobs = begin_chat(&st, chat, true).await?;
    let job = jobs.jobs.remove(0);
    let writer = Message {
        id: job.id,
        model: st.served.name.clone(),
        prompt_tokens: jobs.prompt_tokens,
        blocks: Vec::new(),
        input: String::new(),
    };
    answer::respond(st, job, writer, streamed).await
}

pub(super) async fn messages(
    State(st): State<Arc<AppState>>,
    bytes: Bytes,
) -> AxumResult<Response> {
    answer::or_error(answer_to(st, &bytes).await, error)
}

pub(super) async fn count_tokens(
    State(st): State<Arc<AppState>>,
    bytes: Bytes,
) -> AxumResult<Response> {
    let count = || {
        let chat = read(&st, &bytes)?;
        let mut spec = chat.common.check(Kind::Chat)?;
        let (prompt, ..) = chat_prompt(&st, &chat, &mut spec)?;
        let (ids, _) = st.served.tokens(&prompt)?;
        Ok(Json(json!({"input_tokens": ids.len()})).into_response())
    };
    answer::or_error(count(), error)
}
