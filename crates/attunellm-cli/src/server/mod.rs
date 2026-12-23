//! The OpenAI-compatible HTTP server: `/v1/completions`,
//! `/v1/chat/completions` (both streamed or not), `/v1/models` and `/health`.
//!
//! One engine thread owns the model (device buffers are not `Send`) and runs
//! the core's `serve_live` loop. HTTP handlers run on tokio: they check the
//! request, tokenize the prompt, and send it to the engine thread with a
//! channel of their own for its tokens. Text is made from tokens on the
//! handler's side, so the engine loop only ever moves token ids. A client
//! that disconnects drops its channel; the engine notices at the request's
//! next token and aborts it, freeing its pages.

pub mod chat;
pub mod embeddings;
pub mod openai;
pub mod speech;
pub mod text;

use std::collections::HashMap;
use std::convert::Infallible;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::{SystemTime, UNIX_EPOCH};

use attunellm_core::{
    Command, Event, GenerateError, LiveIo, Request, SamplingParams, TextTokenizer,
};
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use chat::ChatTemplate;
use openai::{BadRequest, ChatBody, CompletionBody, Generation};
use text::TextStream;

/// What the engine thread runs: a model and its scheduler, serving commands.
pub trait LiveEngine {
    /// The facts the HTTP side needs.
    fn facts(&self) -> EngineFacts;

    /// Serves until a `Stop` comes or the command channel closes.
    fn serve(&mut self, io: &mut dyn LiveIo);
}

/// What the HTTP side needs to know about the engine.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineFacts {
    /// The most tokens a request may hold, prompt and completion together.
    pub max_context: usize,
    /// End-of-sequence ids from the model's config.
    pub stop: Vec<u32>,
    /// One line for the log: device, precision, batch.
    pub description: String,
}

/// From the HTTP side to the engine thread.
enum ToEngine {
    Submit(Request, UnboundedSender<FromEngine>),
    Abort(usize),
    Stop,
}

/// From the engine thread to one request's handler.
#[derive(Debug)]
enum FromEngine {
    Token(u32),
    Done,
    Error(String),
}

/// The engine thread's end of the channels.
struct ChannelIo {
    rx: Receiver<ToEngine>,
    outs: HashMap<usize, UnboundedSender<FromEngine>>,
}

impl ChannelIo {
    fn take(&mut self, message: ToEngine, into: &mut Vec<Command>) {
        match message {
            ToEngine::Submit(request, out) => {
                self.outs.insert(request.id, out);
                into.push(Command::Submit(request));
            }
            ToEngine::Abort(id) => {
                self.outs.remove(&id);
                into.push(Command::Abort(id));
            }
            ToEngine::Stop => into.push(Command::Stop),
        }
    }
}

impl LiveIo for ChannelIo {
    fn receive(&mut self, wait: bool, into: &mut Vec<Command>) {
        if wait {
            match self.rx.recv() {
                Ok(message) => self.take(message, into),
                Err(_) => {
                    into.push(Command::Stop);
                    return;
                }
            }
        }
        loop {
            match self.rx.try_recv() {
                Ok(message) => self.take(message, into),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    into.push(Command::Stop);
                    break;
                }
            }
        }
    }

    fn emit(&mut self, event: &Event) -> bool {
        match event {
            Event::Token { id, token } => {
                let sent = self
                    .outs
                    .get(id)
                    .is_some_and(|out| out.send(FromEngine::Token(*token)).is_ok());
                if !sent {
                    self.outs.remove(id);
                }
                sent
            }
            Event::Finished { id, .. } => {
                if let Some(out) = self.outs.remove(id) {
                    let _ = out.send(FromEngine::Done);
                }
                true
            }
        }
    }

    fn reject(&mut self, id: usize, error: GenerateError) {
        if let Some(out) = self.outs.remove(&id) {
            let _ = out.send(FromEngine::Error(error.to_string()));
        }
    }
}

/// The engine thread, and the way to reach it.
pub struct EngineThread {
    tx: Sender<ToEngine>,
    handle: Option<std::thread::JoinHandle<()>>,
    pub facts: EngineFacts,
}

impl EngineThread {
    /// Builds the engine on its own thread with `factory` (loading a model
    /// can take a while) and waits until it is ready or has failed.
    pub fn start<F>(factory: F) -> Result<Self, String>
    where
        F: FnOnce() -> Result<Box<dyn LiveEngine>, String> + Send + 'static,
    {
        let (tx, rx) = std::sync::mpsc::channel();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let handle = std::thread::Builder::new()
            .name("attunellm-engine".to_string())
            .spawn(move || {
                let mut engine = match factory() {
                    Ok(engine) => engine,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(engine.facts()));
                engine.serve(&mut ChannelIo {
                    rx,
                    outs: HashMap::new(),
                });
            })
            .map_err(|e| format!("cannot start the engine thread: {e}"))?;
        let facts = ready_rx
            .recv()
            .map_err(|_| "the engine thread ended while starting".to_string())??;
        Ok(Self {
            tx,
            handle: Some(handle),
            facts,
        })
    }

    /// Asks the engine to stop and waits for it.
    pub fn stop(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        let _ = self.tx.send(ToEngine::Stop);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for EngineThread {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// What the server answers with, besides the engine.
pub struct Served {
    /// The name clients use in `model`.
    pub name: String,
    pub tokenizer: Arc<dyn TextTokenizer + Send + Sync>,
    pub chat: ChatTemplate,
    /// Every id that ends a request unless it asks `ignore_eos`.
    pub stop: Vec<u32>,
}

struct AppState {
    served: Served,
    engine: Sender<ToEngine>,
    max_context: usize,
    next_id: AtomicUsize,
    created: u64,
}

impl AppState {
    fn abort(&self, id: usize) {
        let _ = self.engine.send(ToEngine::Abort(id));
    }
}

/// An error in OpenAI's shape.
#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
        }
    }
}

impl From<BadRequest> for ApiError {
    fn from(e: BadRequest) -> Self {
        Self::bad(e.0)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = match self.status {
            StatusCode::BAD_REQUEST => "BadRequestError",
            StatusCode::NOT_FOUND => "NotFoundError",
            _ => "InternalServerError",
        };
        let body = json!({"error": {
            "message": self.message, "type": kind, "param": null, "code": self.status.as_u16(),
        }});
        (self.status, Json(body)).into_response()
    }
}

/// The routes, on top of a running engine.
pub fn router(served: Served, engine: &EngineThread) -> Router {
    let state = Arc::new(AppState {
        served,
        engine: engine.tx.clone(),
        max_context: engine.facts.max_context,
        next_id: AtomicUsize::new(0),
        created: now(),
    });
    Router::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route("/v1/models", get(models))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state)
}

/// Serves `router` on `listener` until `shutdown` completes.
pub async fn run(
    listener: TcpListener,
    router: Router,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown)
        .await
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

async fn models(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{
        "id": st.served.name, "object": "model", "created": st.created,
        "owned_by": "attunellm", "max_model_len": st.max_context,
    }]}))
}

/// Which endpoint a request came through: it decides the response's shape.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Completion,
    Chat,
}

/// A request handed to the engine.
struct Job {
    id: usize,
    prompt_tokens: usize,
    /// The prompt's last tokens: the text stream starts after them.
    prompt_tail: Vec<u32>,
    spec: Generation,
    stop_ids: Vec<u32>,
    rx: UnboundedReceiver<FromEngine>,
}

/// Tokenizes `prompt`, checks it fits, and hands it to the engine.
fn start(st: &AppState, prompt: &str, spec: Generation, kind: Kind) -> Result<Job, ApiError> {
    let ids = st
        .served
        .tokenizer
        .encode(prompt)
        .map_err(|e| ApiError::bad(e.to_string()))?;
    if ids.is_empty() {
        return Err(ApiError::bad("the prompt has no tokens"));
    }
    let room = st.max_context.saturating_sub(ids.len());
    let max_tokens = match (spec.max_tokens, kind) {
        (Some(n), _) => n,
        (None, Kind::Chat) => room,
        (None, Kind::Completion) => 16.min(room),
    };
    if max_tokens == 0 || ids.len() + max_tokens > st.max_context {
        return Err(ApiError::bad(format!(
            "This model's maximum context length is {} tokens. However, you requested {} tokens \
             ({} in the prompt, {max_tokens} for the completion).",
            st.max_context,
            ids.len() + max_tokens,
            ids.len()
        )));
    }
    let id = st.next_id.fetch_add(1, Ordering::Relaxed);
    // End-of-sequence unless ignored, and the request's own stop tokens.
    let mut stop_ids = if spec.ignore_eos {
        Vec::new()
    } else {
        st.served.stop.clone()
    };
    stop_ids.extend(spec.stop_token_ids.iter().copied());
    let sampling = SamplingParams {
        temperature: spec.temperature,
        top_k: spec.top_k,
        top_p: spec.top_p,
        min_p: spec.min_p,
        repetition_penalty: spec.repetition_penalty,
        presence_penalty: spec.presence_penalty,
        frequency_penalty: spec.frequency_penalty,
        seed: spec.seed.unwrap_or_else(|| random_seed(id)),
        stop_loops: false,
    };
    let request = Request {
        id,
        prompt: ids,
        max_new: max_tokens,
        stop: stop_ids.clone(),
        sampling,
        media: None,
    };
    let prompt_tokens = request.prompt.len();
    let prompt_tail = request.prompt[prompt_tokens.saturating_sub(8)..].to_vec();
    let (tx, rx) = unbounded_channel();
    st.engine
        .send(ToEngine::Submit(request, tx))
        .map_err(|_| ApiError::internal("the engine has stopped"))?;
    Ok(Job {
        id,
        prompt_tokens,
        prompt_tail,
        spec,
        stop_ids,
        rx,
    })
}

/// A seed for a request that brought none: different every time.
fn random_seed(id: usize) -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    nanos ^ (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// How a request ended.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Finish {
    /// End of sequence or a stop string.
    Stop,
    /// `max_tokens` reached.
    Length,
}

impl Finish {
    fn name(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
        }
    }
}

/// What comes out of a job, piece by piece.
enum Piece {
    Text(String),
    End {
        finish: Finish,
        completion_tokens: usize,
    },
}

/// Reads a job's tokens and turns them into text pieces, ending with `End`.
/// Calls `on_piece` for each; stops early (aborting the job) if it returns
/// false.
async fn drive(
    st: &AppState,
    mut job: Job,
    mut on_piece: impl FnMut(Piece) -> bool,
) -> Result<(), ApiError> {
    let mut text = TextStream::with_prompt(
        st.served.tokenizer.clone(),
        job.spec.stop.clone(),
        &job.prompt_tail,
    );
    let mut tokens = 0;
    let mut finish = Finish::Length;
    let bad = |e: attunellm_core::TokenizerError| ApiError::internal(e.to_string());
    loop {
        match job.rx.recv().await {
            Some(FromEngine::Token(token)) => {
                tokens += 1;
                if job.stop_ids.contains(&token) {
                    finish = Finish::Stop;
                    continue; // the end-of-sequence token is not text
                }
                let piece = text.push(token).map_err(bad)?;
                if !piece.is_empty() && !on_piece(Piece::Text(piece)) {
                    st.abort(job.id);
                    return Ok(());
                }
                if text.stopped() {
                    finish = Finish::Stop;
                    st.abort(job.id);
                    break;
                }
            }
            Some(FromEngine::Done) => break,
            Some(FromEngine::Error(e)) => return Err(ApiError::bad(e)),
            None => return Err(ApiError::internal("the engine stopped")),
        }
    }
    let rest = text.finish().map_err(bad)?;
    if !rest.is_empty() && !on_piece(Piece::Text(rest)) {
        return Ok(());
    }
    on_piece(Piece::End {
        finish,
        completion_tokens: tokens,
    });
    Ok(())
}

fn usage(prompt: usize, completion: usize) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion})
}

/// The JSON body, or OpenAI's error when it does not parse.
fn body<T>(parsed: Result<Json<T>, JsonRejection>) -> Result<T, ApiError> {
    parsed
        .map(|Json(b)| b)
        .map_err(|e| ApiError::bad(e.body_text()))
}

async fn completions(
    State(st): State<Arc<AppState>>,
    parsed: Result<Json<CompletionBody>, JsonRejection>,
) -> Result<Response, ApiError> {
    let b = body(parsed)?;
    let spec = b.common.check(&st.served.name)?;
    let job = start(&st, b.prompt()?, spec, Kind::Completion)?;
    respond(st, job, Kind::Completion).await
}

async fn chat_completions(
    State(st): State<Arc<AppState>>,
    parsed: Result<Json<ChatBody>, JsonRejection>,
) -> Result<Response, ApiError> {
    let b = body(parsed)?;
    let spec = b.common.check(&st.served.name)?;
    let prompt = st
        .served
        .chat
        .render(&b.messages()?)
        .map_err(ApiError::bad)?;
    let job = start(&st, &prompt, spec, Kind::Chat)?;
    respond(st, job, Kind::Chat).await
}

/// One response object: whole, or one chunk of a stream.
fn object(st: &AppState, kind: Kind, id: usize, choice: Value, usage: Option<Value>) -> Value {
    let (prefix, object) = match kind {
        Kind::Completion => ("cmpl", "text_completion"),
        Kind::Chat => ("chatcmpl", "chat.completion"),
    };
    let mut o = json!({
        "id": format!("{prefix}-{id}"), "object": object, "created": now(),
        "model": st.served.name, "choices": [choice],
    });
    if let Some(u) = usage {
        o["usage"] = u;
    }
    o
}

async fn respond(st: Arc<AppState>, job: Job, kind: Kind) -> Result<Response, ApiError> {
    if job.spec.stream {
        return Ok(stream(st, job, kind));
    }
    let (id, prompt_tokens) = (job.id, job.prompt_tokens);
    let mut text = String::new();
    let mut end = (Finish::Length, 0);
    drive(&st, job, |piece| {
        match piece {
            Piece::Text(t) => text.push_str(&t),
            Piece::End {
                finish,
                completion_tokens,
            } => end = (finish, completion_tokens),
        }
        true
    })
    .await?;
    let choice = match kind {
        Kind::Completion => json!({
            "index": 0, "text": text, "logprobs": null, "finish_reason": end.0.name(),
        }),
        Kind::Chat => json!({
            "index": 0, "message": {"role": "assistant", "content": text},
            "logprobs": null, "finish_reason": end.0.name(),
        }),
    };
    let usage = usage(prompt_tokens, end.1);
    Ok(Json(object(&st, kind, id, choice, Some(usage))).into_response())
}

/// Server-sent events: one chunk per piece of text, a last chunk with the
/// finish reason, optionally the usage, then `[DONE]`.
fn stream(st: Arc<AppState>, job: Job, kind: Kind) -> Response {
    // Unbounded: a request's output is bounded by its max_tokens anyway, and
    // the engine side must never wait on a slow client.
    let (tx, rx) = unbounded_channel::<SseEvent>();
    let (id, prompt_tokens, include_usage) = (job.id, job.prompt_tokens, job.spec.include_usage);
    tokio::spawn(async move {
        let chunk = |st: &AppState, choice: Value| {
            let mut o = object(st, kind, id, choice, None);
            if kind == Kind::Chat {
                o["object"] = json!("chat.completion.chunk");
            }
            SseEvent::default().data(o.to_string())
        };
        if kind == Kind::Chat {
            let first = json!({"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null});
            if tx.send(chunk(&st, first)).is_err() {
                st.abort(id);
                return;
            }
        }
        let mut tail = Vec::new();
        let result = drive(&st, job, |piece| {
            let event = match piece {
                Piece::Text(t) => chunk(
                    &st,
                    match kind {
                        Kind::Completion => {
                            json!({"index": 0, "text": t, "logprobs": null, "finish_reason": null})
                        }
                        Kind::Chat => json!({"index": 0, "delta": {"content": t}, "finish_reason": null}),
                    },
                ),
                Piece::End {
                    finish,
                    completion_tokens,
                } => {
                    let last = match kind {
                        Kind::Completion => json!({
                            "index": 0, "text": "", "logprobs": null, "finish_reason": finish.name(),
                        }),
                        Kind::Chat => json!({"index": 0, "delta": {}, "finish_reason": finish.name()}),
                    };
                    tail.push(chunk(&st, last));
                    if include_usage {
                        let mut o = object(&st, kind, id, json!(null), Some(usage(prompt_tokens, completion_tokens)));
                        o["choices"] = json!([]);
                        if kind == Kind::Chat {
                            o["object"] = json!("chat.completion.chunk");
                        }
                        tail.push(SseEvent::default().data(o.to_string()));
                    }
                    return true;
                }
            };
            tx.send(event).is_ok() // false: the client left
        })
        .await;
        if let Err(e) = result {
            let error = json!({"error": {"message": e.message, "type": "InternalServerError", "code": e.status.as_u16()}});
            tail.push(SseEvent::default().data(error.to_string()));
        }
        tail.push(SseEvent::default().data("[DONE]"));
        for event in tail {
            if tx.send(event).is_err() {
                return;
            }
        }
    });
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|e| (Ok::<_, Infallible>(e), rx))
    });
    Sse::new(stream).into_response()
}
