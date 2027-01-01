//! OpenAI's newer API, `/v1/responses`: what goes in and comes out is a list
//! of items (messages, calls, their results, thoughts), and a request may go
//! on from an earlier response by its id.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{Response, Result as AxumResult};
use serde_json::{Map, Value, json};

use super::answer::{self, SSE, Writer, chat_body, event, json_body};
use super::openai::BadRequest;
use super::tools::Part;
use super::{ApiError, AppState, CallIds, Ended, Finish, begin_chat, now};

/// How many chats are kept to go on with.
const MOST_KEPT: usize = 1000;

type Chat = Arc<Vec<Value>>;

/// The latest responses' chats, answers and all, by id.
#[derive(Default)]
pub(super) struct Kept(Mutex<VecDeque<(String, Chat)>>);

impl Kept {
    fn get(&self, id: &str) -> Option<Chat> {
        let kept = self.0.lock().unwrap_or_else(|e| e.into_inner());
        kept.iter().rev().find(|k| k.0 == id).map(|k| k.1.clone())
    }

    fn put(&self, id: String, chat: Vec<Value>) {
        let mut kept = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() >= MOST_KEPT {
            kept.pop_front();
        }
        kept.push_back((id, Arc::new(chat)));
    }
}

/// Fields that change nothing in an answer here.
const HARMLESS: [&str; 9] = [
    "metadata",
    "user",
    "service_tier",
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "include",
    "store",
    "stream_options",
];

fn refuse<T>(why: impl Into<String>) -> Result<T, BadRequest> {
    Err(BadRequest(why.into()))
}

/// A text, or the texts of a list of parts.
fn texts(v: &Value) -> Result<String, BadRequest> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Null => Ok(String::new()),
        Value::Array(parts) => (parts.iter())
            .map(|p| match p["type"].as_str() {
                Some("input_text" | "output_text" | "text" | "reasoning_text") => {
                    Ok(p["text"].as_str().unwrap_or_default())
                }
                kind => refuse(format!(
                    "content of type {} is not supported",
                    kind.unwrap_or("?")
                )),
            })
            .collect(),
        _ => refuse("content must be a text or a list of parts"),
    }
}

/// What a user said: a text, or a list of parts if there are pictures in it.
fn content(v: &Value) -> Result<Value, BadRequest> {
    let parts = v.as_array().map_or(&[][..], Vec::as_slice);
    if !parts.iter().any(|p| p["type"] == "input_image") {
        return Ok(texts(v)?.into());
    }
    let parts = parts.iter().map(|p| match p["type"].as_str() {
        Some("input_image") => match p["image_url"].as_str() {
            Some(url) => Ok(json!({"type": "image_url", "image_url": {"url": url}})),
            None => refuse("an input_image needs an image_url: files are not kept here"),
        },
        _ => Ok(json!({"type": "text", "text": texts(&json!([p]))?})),
    });
    Ok(parts.collect::<Result<Vec<_>, _>>()?.into())
}

/// Adds an item to the messages. An assistant's thought, text and calls are
/// items of their own here, and one message there.
fn item(i: &Value, messages: &mut Vec<Value>) -> Result<(), BadRequest> {
    let assistant = |messages: &mut Vec<Value>, name: &str| {
        let open = messages
            .last()
            .is_some_and(|m| m["role"] == "assistant" && (name == "tool_calls" || m[name] == ""));
        if !open {
            messages.push(json!({"role": "assistant", "content": ""}));
        }
        messages.len() - 1
    };
    match i["type"].as_str().unwrap_or("message") {
        "message" => {
            if i["role"] == "assistant" {
                let text = texts(&i["content"])?;
                let at = assistant(messages, "content");
                messages[at]["content"] = text.into();
            } else {
                messages.push(json!({"role": i["role"], "content": content(&i["content"])?}));
            }
        }
        "reasoning" => {
            let text = texts(&i["content"])?;
            if !text.is_empty() {
                messages
                    .push(json!({"role": "assistant", "content": "", "reasoning_content": text}));
            }
        }
        "function_call" => {
            let at = assistant(messages, "tool_calls");
            let call = json!({"id": i["call_id"], "type": "function",
                "function": {"name": i["name"], "arguments": i["arguments"]}});
            match messages[at]["tool_calls"].as_array_mut() {
                Some(calls) => calls.push(call),
                None => messages[at]["tool_calls"] = json!([call]),
            }
        }
        "function_call_output" => messages.push(json!({"role": "tool",
            "tool_call_id": i["call_id"], "content": texts(&i["output"])?})),
        kind => return refuse(format!("input items of type {kind} are not supported")),
    }
    Ok(())
}

/// The request's messages, after those of the chat it goes on with.
fn messages_of(b: &Value, earlier: &[Value]) -> Result<Vec<Value>, BadRequest> {
    let mut messages = earlier.to_vec();
    match &b["input"] {
        Value::String(s) => messages.push(json!({"role": "user", "content": s})),
        Value::Array(items) => {
            for i in items {
                item(i, &mut messages)?;
            }
        }
        _ => return refuse("input must be a text or a list of items"),
    }
    Ok(messages)
}

/// The request in OpenAI's older words.
fn chat_of(b: &Value, messages: &[Value]) -> Result<Value, BadRequest> {
    let mut chat = Map::new();
    let system = b["instructions"].as_str().filter(|s| !s.is_empty());
    let system = system.map(|s| json!({"role": "system", "content": s}));
    let all: Vec<Value> = system.into_iter().chain(messages.iter().cloned()).collect();
    chat.insert("messages".into(), all.into());
    chat.insert("separate_reasoning".into(), true.into());
    for (name, v) in b.as_object().into_iter().flatten() {
        let mut set = |name: &str, v: Value| chat.insert(name.into(), v);
        match name.as_str() {
            "input" | "instructions" | "previous_response_id" => {}
            _ if v.is_null() || HARMLESS.contains(&name.as_str()) => {}
            "model"
            | "temperature"
            | "top_p"
            | "top_k"
            | "min_p"
            | "seed"
            | "stream"
            | "parallel_tool_calls"
            | "truncation"
            | "repetition_penalty"
            | "stop" => {
                set(name, v.clone());
            }
            "max_output_tokens" => {
                set("max_tokens", v.clone());
            }
            "tools" => {
                let mut tools = Vec::new();
                for t in v.as_array().into_iter().flatten() {
                    if t["type"] != "function" {
                        return refuse("only tools of type function are supported");
                    }
                    let mut f = t.clone();
                    if let Some(f) = f.as_object_mut() {
                        f.remove("type");
                    }
                    tools.push(json!({"type": "function", "function": f}));
                }
                set("tools", tools.into());
            }
            "tool_choice" => {
                set(
                    name,
                    match v["name"].as_str() {
                        Some(n) if v["type"] == "function" => {
                            json!({"type": "function", "function": {"name": n}})
                        }
                        _ => v.clone(),
                    },
                );
            }
            "text" => match v["format"]["type"].as_str() {
                None | Some("text") => {}
                Some("json_schema") => {
                    let schema = json!({"schema": v["format"]["schema"]});
                    set(
                        "response_format",
                        json!({"type": "json_schema", "json_schema": schema}),
                    );
                }
                _ => {
                    set("response_format", v["format"].clone());
                }
            },
            "reasoning" => {
                if let Some(effort) = v["effort"].as_str() {
                    set("reasoning_effort", effort.into());
                }
            }
            "background" | "top_logprobs" if *v == false || *v == 0 => {}
            other => return refuse(format!("`{other}` is not supported")),
        }
    }
    Ok(chat.into())
}

/// Writes a response: its items, each opened, added to and closed.
struct Items {
    st: Arc<AppState>,
    id: String,
    created: u64,
    /// The request, which a response repeats.
    request: Value,
    prompt_tokens: usize,
    /// The chat so far, to be kept with the answer; None if it is not.
    chat: Option<Vec<Value>>,
    items: Vec<Value>,
    /// What the last item, still open, holds.
    text: String,
    /// Whether the last item is open.
    open: bool,
    events: usize,
}

impl Items {
    /// The response as a whole at this moment.
    fn object(&self, status: &str) -> Value {
        let r = &self.request;
        let or = |name: &str, other: Value| match &r[name] {
            Value::Null => other,
            v => v.clone(),
        };
        json!({
            "id": self.id, "object": "response", "created_at": self.created, "status": status,
            "error": null, "incomplete_details": null, "model": self.st.served.name,
            "output": self.items, "instructions": r["instructions"],
            "max_output_tokens": r["max_output_tokens"], "metadata": or("metadata", json!({})),
            "parallel_tool_calls": or("parallel_tool_calls", true.into()),
            "previous_response_id": r["previous_response_id"],
            "reasoning": or("reasoning", json!({"effort": null, "summary": null})),
            "store": self.chat.is_some(), "temperature": r["temperature"], "top_p": r["top_p"],
            "text": or("text", json!({"format": {"type": "text"}})),
            "tool_choice": or("tool_choice", "auto".into()), "tools": or("tools", json!([])),
            "truncation": or("truncation", "disabled".into()), "usage": null,
        })
    }

    fn event(&mut self, name: &str, mut data: Value, out: &mut String) {
        data["type"] = name.into();
        data["sequence_number"] = self.events.into();
        self.events += 1;
        event(name, &data, out);
    }

    /// An event about the last item, or its only part.
    fn about(&mut self, name: &str, mut data: Value, out: &mut String) {
        let last = self.items.len() - 1;
        data["output_index"] = last.into();
        data["item_id"] = self.items[last]["id"].clone();
        if self.items[last]["type"] != "function_call" {
            data["content_index"] = 0.into();
        }
        self.event(name, data, out);
    }

    fn kind(&self) -> &str {
        self.items
            .last()
            .filter(|_| self.open)
            .and_then(|i| i["type"].as_str())
            .unwrap_or_default()
    }

    /// The part a message or a thought holds, with `text`.
    fn content(kind: &str, text: &str) -> Value {
        match kind {
            "message" => json!({"type": "output_text", "text": text, "annotations": []}),
            _ => json!({"type": "reasoning_text", "text": text}),
        }
    }

    fn open(&mut self, item: Value, out: &mut String) {
        self.close("completed", out);
        let index = self.items.len();
        self.items.push(item.clone());
        self.open = true;
        let kind = self.kind().to_string();
        let added = json!({"output_index": index, "item": item});
        self.event("response.output_item.added", added, out);
        if kind != "function_call" {
            let part = json!({"part": Self::content(&kind, "")});
            self.about("response.content_part.added", part, out);
        }
    }

    fn close(&mut self, status: &str, out: &mut String) {
        if !self.open {
            return;
        }
        let kind = self.kind().to_string();
        let text = std::mem::take(&mut self.text);
        match kind.as_str() {
            "function_call" => {
                let done = json!({"arguments": text});
                self.about("response.function_call_arguments.done", done, out);
            }
            _ => {
                let name = if kind == "message" {
                    "response.output_text.done"
                } else {
                    "response.reasoning_text.done"
                };
                self.about(name, json!({"text": text}), out);
                let part = json!({"part": Self::content(&kind, &text)});
                self.about("response.content_part.done", part, out);
            }
        }
        let index = self.items.len() - 1;
        let last = &mut self.items[index];
        last["status"] = status.into();
        if kind == "function_call" {
            last["arguments"] = text.into();
        } else {
            last["content"] = json!([Self::content(&kind, &text)]);
        }
        let done = json!({"output_index": index, "item": last});
        self.open = false;
        self.event("response.output_item.done", done, out);
    }

    /// More text for an item of this kind, a new one if another is open.
    fn add(&mut self, kind: &str, text: String, out: &mut String) {
        if self.kind() != kind {
            let n = self.items.len();
            let item = match kind {
                "message" => json!({"id": format!("msg_{}_{n}", self.id), "type": kind,
                    "role": "assistant", "status": "in_progress", "content": []}),
                _ => json!({"id": format!("rs_{}_{n}", self.id), "type": kind, "summary": [],
                    "status": "in_progress", "content": []}),
            };
            self.open(item, out);
        }
        let name = if kind == "message" {
            "response.output_text.delta"
        } else {
            "response.reasoning_text.delta"
        };
        self.about(name, json!({"delta": text}), out);
        self.text.push_str(&text);
    }

    fn ended(&self, ended: &Ended) -> Value {
        let cut = ended.finish == Finish::Length;
        let mut o = self.object(if cut { "incomplete" } else { "completed" });
        if cut {
            o["incomplete_details"] = json!({"reason": "max_output_tokens"});
        }
        let thoughts = self.items.iter().filter(|i| i["type"] == "reasoning");
        let thoughts = thoughts.filter_map(|i| i["content"][0]["text"].as_str());
        let tokenizer = &self.st.served.tokenizer;
        let thought: usize = thoughts
            .filter_map(|t| tokenizer.encode_rendered(t).ok())
            .map(|ids| ids.len())
            .sum();
        o["usage"] = json!({
            "input_tokens": self.prompt_tokens,
            "input_tokens_details": {"cached_tokens": ended.cached.unwrap_or(0)},
            "output_tokens": ended.tokens,
            "output_tokens_details": {"reasoning_tokens": thought.min(ended.tokens)},
            "total_tokens": self.prompt_tokens + ended.tokens,
        });
        o
    }
}

impl Writer for Items {
    fn begin(&mut self, out: &mut String) {
        for name in ["response.created", "response.in_progress"] {
            let data = json!({"response": self.object("in_progress")});
            self.event(name, data, out);
        }
    }

    fn part(&mut self, part: Part, ids: &CallIds, out: &mut String) {
        match part {
            Part::Text(t) if t.is_empty() => {}
            Part::Text(t) => self.add("message", t, out),
            Part::Reasoning(t) => self.add("reasoning", t, out),
            Part::Call { index, name } => {
                let id = format!("fc_{}_{}", self.id, self.items.len());
                let item = json!({"id": id, "type": "function_call", "status": "in_progress",
                    "call_id": ids.of(index), "name": name, "arguments": ""});
                self.open(item, out);
            }
            Part::Arguments { text, .. } => {
                let delta = json!({"delta": text});
                self.about("response.function_call_arguments.delta", delta, out);
                self.text.push_str(&text);
            }
        }
    }

    fn end(&mut self, ended: &Ended, out: &mut String) {
        let status = match ended.finish {
            Finish::Length => "incomplete",
            _ => "completed",
        };
        self.close(status, out);
        let data = json!({"response": self.ended(ended)});
        self.event(&format!("response.{status}"), data, out);
        if let Some(mut chat) = self.chat.take() {
            // Its own items can always be read back.
            let read = self.items.iter().try_for_each(|i| item(i, &mut chat));
            if read.is_ok() {
                self.st.responses.put(self.id.clone(), chat);
            }
            self.chat = Some(Vec::new());
        }
    }

    fn error(&mut self, e: &ApiError, out: &mut String) {
        let mut response = self.object("failed");
        response["error"] = json!({"code": "server_error", "message": e.message});
        self.event("response.failed", json!({"response": response}), out);
    }

    fn whole(&mut self, ended: &Ended) -> Value {
        self.ended(ended)
    }
}

async fn answer_to(st: Arc<AppState>, bytes: &Bytes) -> Result<Response, ApiError> {
    let b = json_body(bytes)?;
    st.serves(b["model"].as_str())?;
    let earlier = match b["previous_response_id"].as_str() {
        None => Chat::default(),
        Some(id) => st.responses.get(id).ok_or_else(|| ApiError {
            status: StatusCode::NOT_FOUND,
            message: format!("Previous response with id '{id}' not found."),
        })?,
    };
    let messages = messages_of(&b, &earlier)?;
    let chat = chat_body(chat_of(&b, &messages)?)?;
    let streamed = chat.common.stream.then_some(SSE);
    let mut jobs = begin_chat(&st, chat, true).await?;
    let job = jobs.jobs.remove(0);
    let created = now();
    let writer = Items {
        st: st.clone(),
        // No two alike, after a restart either.
        id: format!("resp_{created:x}{:x}", job.id),
        created,
        prompt_tokens: jobs.prompt_tokens,
        chat: (b["store"] != false).then_some(messages),
        request: b,
        items: Vec::new(),
        text: String::new(),
        open: false,
        events: 0,
    };
    answer::respond(st, job, writer, streamed).await
}

pub(super) async fn create(State(st): State<Arc<AppState>>, bytes: Bytes) -> AxumResult<Response> {
    answer::or_error(answer_to(st, &bytes).await, ApiError::body)
}
