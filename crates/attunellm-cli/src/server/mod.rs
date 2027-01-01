//! The HTTP server. OpenAI's API: `/v1/completions`, `/v1/chat/completions`
//! and `/v1/responses`; Anthropic's: `/v1/messages`; Ollama's: `/api/chat`
//! and `/api/generate`; all streamed or not. Every chat, whoever's words it
//! came in, becomes a `ChatBody` and takes one way through the engine.
//!
//! One engine thread owns the model (device buffers are not `Send`) and runs
//! the core's `serve_live` loop. HTTP handlers run on tokio: they check the
//! request, tokenize the prompt, and send it to the engine thread with a
//! channel of their own for its tokens. Text is made from tokens on the
//! handler's side, so the engine loop only ever moves token ids. A client
//! that disconnects drops its channel; the engine notices at the request's
//! next token and aborts it, freeing its pages.

mod answer;
mod anthropic;
pub mod chat;
pub mod embeddings;
mod form;
mod ollama;
pub mod openai;
mod python;
mod responses;
pub mod speech;
pub mod text;
pub mod tools;

use std::collections::HashMap;
use std::convert::Infallible;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::{SystemTime, UNIX_EPOCH};

use attunellm_core::{
    Command, DraftStats, Event, GenerateError, LiveIo, Media, PieceKind, Request, SamplingParams,
    StepCosts, TextTokenizer, TokenLogprobs, is_media_token,
};
use attunellm_grammar::{Before, Form};
use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::future::try_join_all;
use serde_json::{Map, Value, json};
use tokio::net::TcpListener;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use crate::sight::{self, Medium, Shown, Sight};
use chat::{ChatTemplate, Message};
use openai::{
    BadRequest, ChatBody, CompletionBody, Defaults, Generation, KeepLast, Kind, Prompt, ToolChoice,
};
use text::{TextStream, token_text};
use tools::{AnswerParser, Effort, Part, Reading, Thinking, ToolFormat};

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
    /// Token ids run from 0 up to this.
    pub vocab_size: usize,
    /// End-of-sequence ids from the model's config.
    pub stop: Vec<u32>,
    /// One line for the log: device, precision, batch.
    pub description: String,
    /// Whether it reads the pictures in a prompt.
    pub sees: bool,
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
    Token(u32, Option<TokenLogprobs>),
    /// The prompt's tokens that came from the cache.
    Done(usize),
    /// The request can not be served as it was asked.
    Refused(String),
    /// The engine failed while serving it.
    Failed(String),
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
    fn drafted(&mut self, stats: DraftStats, costs: StepCosts) {
        let ms = |s: f32| s * 1e3;
        eprintln!(
            "drafts: {} of {} tokens right in {} drafts, a head's {} of {}; a step takes {:.1} ms, \
             each token {:.3}, checking drafts {:.1} and {:.3} a token, the head {:.1} and {:.1} a round",
            stats.right,
            stats.tokens,
            stats.drafts,
            stats.head_right,
            stats.head_tokens,
            ms(costs.step),
            ms(costs.token),
            ms(costs.drafts),
            ms(costs.drafted),
            ms(costs.head),
            ms(costs.round),
        );
    }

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
            Event::Token {
                id,
                token,
                logprobs,
            } => {
                let sent = self.outs.get(id).is_some_and(|out| {
                    out.send(FromEngine::Token(*token, logprobs.clone()))
                        .is_ok()
                });
                if !sent {
                    self.outs.remove(id);
                }
                sent
            }
            Event::Finished {
                id, cached_tokens, ..
            } => {
                if let Some(out) = self.outs.remove(id) {
                    let _ = out.send(FromEngine::Done(*cached_tokens));
                }
                true
            }
        }
    }

    fn reject(&mut self, id: usize, error: GenerateError) {
        if let Some(out) = self.outs.remove(&id) {
            let _ = out.send(FromEngine::Refused(error.to_string()));
        }
    }

    fn fail(&mut self, ids: &[usize], error: GenerateError) {
        eprintln!("a step failed, and {} requests with it: {error}", ids.len());
        for id in ids {
            if let Some(out) = self.outs.remove(id) {
                let _ = out.send(FromEngine::Failed(error.to_string()));
            }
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
    /// Chat answers give the model's thinking in `reasoning_content`, unless
    /// a request says otherwise.
    pub separate_reasoning: bool,
    /// How much the model may think where a request does not say.
    pub thinking: Effort,
    /// What requests get where they say nothing.
    pub defaults: Defaults,
    /// How the model wants pictures, if it reads any.
    pub sight: Option<Sight>,
}

impl Served {
    /// A chat's tokens and the media they stand for.
    fn tokens(&self, chat: &Written) -> Result<(Vec<u32>, Option<Media>), ApiError> {
        let encode = |text: &str| self.tokenizer.encode_rendered(text);
        match &self.sight {
            Some(sight) => sight
                .prompt(&chat.text, &chat.pictures, encode)
                .map_err(ApiError::bad),
            None => encode(&chat.text)
                .map(|ids| (ids, None))
                .map_err(|e| ApiError::bad(e.to_string())),
        }
    }
}

struct AppState {
    served: Served,
    engine: Sender<ToEngine>,
    max_context: usize,
    vocab_size: usize,
    next_id: AtomicUsize,
    forms: form::Forms,
    /// Chats that `/v1/responses` may go on with.
    responses: responses::Kept,
    created: u64,
}

impl AppState {
    fn abort(&self, id: usize) {
        let _ = self.engine.send(ToEngine::Abort(id));
    }

    /// Refuses a `model` that is not the one served (none given is fine).
    fn serves(&self, model: Option<&str>) -> Result<(), ApiError> {
        match model {
            Some(m) if m != self.served.name => Err(ApiError {
                status: StatusCode::NOT_FOUND,
                message: format!(
                    "The model `{m}` does not exist. This server serves `{}`.",
                    self.served.name
                ),
            }),
            _ => Ok(()),
        }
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

impl ApiError {
    fn body(&self) -> Value {
        let kind = match self.status {
            StatusCode::BAD_REQUEST => "BadRequestError",
            StatusCode::NOT_FOUND => "NotFoundError",
            _ => "InternalServerError",
        };
        json!({"error": {
            "message": self.message, "type": kind, "param": null, "code": self.status.as_u16(),
        }})
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}

/// The routes, on top of a running engine.
pub fn router(served: Served, engine: &EngineThread) -> Router {
    let state = Arc::new(AppState {
        served,
        engine: engine.tx.clone(),
        max_context: engine.facts.max_context,
        vocab_size: engine.facts.vocab_size,
        next_id: AtomicUsize::new(0),
        forms: form::Forms::default(),
        responses: responses::Kept::default(),
        created: now(),
    });
    Router::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route("/v1/models", get(models))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/responses", post(responses::create))
        .route("/v1/messages", post(anthropic::messages))
        .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
        .route("/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize))
        .route("/", get(|| async { "attunellm is running" }))
        .route("/api/chat", post(ollama::chat))
        .route("/api/generate", post(ollama::generate))
        .route("/api/tags", get(ollama::tags))
        .route("/api/ps", get(ollama::tags))
        .route("/api/show", post(ollama::show))
        .route("/api/version", get(ollama::version))
        // Long chats and their files are more than axum's 2 MB.
        .layer(DefaultBodyLimit::max(64 << 20))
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

/// One answer being made: a prompt's `index`-th, on its way through the engine.
struct Job {
    id: usize,
    /// The answer's `index` in the response: prompts in order, each with `n`.
    index: usize,
    /// The text before the answer's (`echo`), or empty.
    echo: String,
    /// The prompt's last tokens: the text stream starts after them.
    prompt_tail: Vec<u32>,
    spec: Arc<Generation>,
    /// How to tell calls and thinking from the answer; None leaves the text
    /// as it is.
    reading: Option<Arc<Reading>>,
    stop_ids: Vec<u32>,
    rx: UnboundedReceiver<FromEngine>,
}

/// Every answer one HTTP request asked for.
struct Jobs {
    jobs: Vec<Job>,
    /// Each prompt's tokens once, however many answers it has.
    prompt_tokens: usize,
}

/// Tokenizes every prompt, checks that each fits, and hands `n` requests
/// for each to the engine: all of them, or none. `before` is what may stand
/// before the answer's form.
fn start(
    st: &AppState,
    prompts: &[Prompt],
    mut spec: Generation,
    kind: Kind,
    reading: Option<Reading>,
    before: Before,
) -> Result<Jobs, ApiError> {
    let reading = reading.map(Arc::new);
    let constraint = match spec.form.take() {
        Some(form) => {
            // Those the model can write.
            let mut ends = st.served.stop.clone();
            ends.retain(|&t| (t as usize) < st.vocab_size);
            let tokenizer = st.served.tokenizer.as_ref();
            let constraint = st.forms.constraint(form, before, tokenizer, &ends);
            Some(constraint.map_err(ApiError::bad)?)
        }
        None => None,
    };
    if let Some(&(t, _)) = spec
        .logit_bias
        .iter()
        .find(|b| b.0 as usize >= st.vocab_size)
    {
        return Err(ApiError::bad(format!(
            "logit_bias: token {t} is outside the vocabulary of {}",
            st.vocab_size
        )));
    }
    let mut ready = Vec::with_capacity(prompts.len());
    for prompt in prompts {
        let mut media = None;
        let ids = match prompt {
            Prompt::Text(text) => st
                .served
                .tokenizer
                .encode(text)
                .map_err(|e| ApiError::bad(e.to_string()))?,
            Prompt::Ids(ids) => ids.clone(),
            Prompt::Chat(chat) => {
                let (ids, read) = st.served.tokens(chat)?;
                media = read;
                ids
            }
        };
        let keep = match spec.keep_last {
            _ if media.is_some() => ids.len(),
            None => ids.len(),
            Some(KeepLast::Tokens(n)) => n,
            Some(KeepLast::WhatFits) => st.max_context - reserve(st, &spec),
        };
        let ids = ids[ids.len().saturating_sub(keep)..].to_vec();
        if ids.is_empty() {
            return Err(ApiError::bad("the prompt has no tokens"));
        }
        let outside = |t: &&u32| **t as usize >= st.vocab_size && !is_media_token(**t);
        if let Some(t) = ids.iter().find(outside) {
            return Err(ApiError::bad(format!(
                "the prompt's token {t} is outside the vocabulary of {}",
                st.vocab_size
            )));
        }
        let room = st.max_context.saturating_sub(ids.len());
        let max_tokens = match (spec.max_tokens, kind) {
            (Some(n), _) if spec.up_to => n.min(room),
            (Some(n), _) => n,
            (None, Kind::Chat) => room,
            (None, Kind::Completion) => 16.min(room),
        };
        if max_tokens == 0 || max_tokens > room {
            return Err(ApiError::bad(format!(
                "This model's maximum context length is {} tokens. However, you requested {} tokens \
                 ({} in the prompt, {max_tokens} for the completion).",
                st.max_context,
                ids.len().saturating_add(max_tokens),
                ids.len()
            )));
        }
        let echo = match (spec.echo, prompt) {
            (false, _) => String::new(),
            (true, Prompt::Text(text) | Prompt::Chat(Written { text, .. })) => text.clone(),
            (true, Prompt::Ids(ids)) => if spec.skip_special_tokens {
                st.served.tokenizer.decode_text(ids)
            } else {
                st.served.tokenizer.decode(ids)
            }
            .map_err(|e| ApiError::bad(e.to_string()))?,
        };
        ready.push((ids, media.map(Arc::new), max_tokens, echo));
    }
    // End-of-sequence unless ignored, and the request's own stop tokens.
    let mut stop_ids = if spec.ignore_eos {
        Vec::new()
    } else {
        st.served.stop.clone()
    };
    stop_ids.extend(spec.stop_token_ids.iter().copied());
    let spec = Arc::new(spec);
    let mut jobs = Vec::with_capacity(ready.len() * spec.n);
    let mut prompt_tokens = 0;
    for (ids, media, max_new, echo) in ready {
        prompt_tokens += ids.len();
        for choice in 0..spec.n {
            let id = st.next_id.fetch_add(1, Ordering::Relaxed);
            let sampling = SamplingParams {
                temperature: spec.temperature,
                top_k: spec.top_k,
                top_p: spec.top_p,
                min_p: spec.min_p,
                repetition_penalty: spec.repetition_penalty,
                presence_penalty: spec.presence_penalty,
                frequency_penalty: spec.frequency_penalty,
                logit_bias: spec.logit_bias.clone(),
                logprobs: spec.logprobs,
                // Each of `n` answers draws its own: seed, seed + 1, … as vLLM.
                seed: spec
                    .seed
                    .map_or_else(|| random_seed(id), |s| s.wrapping_add(choice as u64)),
                stop_loops: false,
                constraint: constraint.clone(),
                min_new: spec.min_tokens,
                thought: spec.thought.clone(),
            };
            let (tx, rx) = unbounded_channel();
            let request = Request {
                id,
                prompt: ids.clone(),
                max_new,
                stop: stop_ids.clone(),
                sampling,
                media: media.clone(),
            };
            st.engine
                .send(ToEngine::Submit(request, tx))
                .map_err(|_| ApiError::internal("the engine has stopped"))?;
            jobs.push(Job {
                id,
                index: jobs.len(),
                echo: echo.clone(),
                prompt_tail: tail(&ids),
                spec: spec.clone(),
                reading: reading.clone(),
                stop_ids: stop_ids.clone(),
                rx,
            });
        }
    }
    Ok(Jobs {
        jobs,
        prompt_tokens,
    })
}

/// The last tokens of a prompt that are text, which the answer's follows.
fn tail(ids: &[u32]) -> Vec<u32> {
    let last = &ids[ids.len().saturating_sub(8)..];
    let from = last.iter().rposition(|&t| is_media_token(t));
    last[from.map_or(0, |i| i + 1)..].to_vec()
}

/// The room to leave after a prompt that is cut to fit, for its answer.
fn reserve(st: &AppState, spec: &Generation) -> usize {
    let some = (st.max_context / 4).max(1);
    let wanted = match spec.max_tokens {
        Some(n) if spec.up_to => n.min(some),
        Some(n) => n,
        None => some,
    };
    wanted.min(st.max_context - 1)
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
    /// The model ended its answer with calls to tools.
    ToolCalls,
}

impl Finish {
    /// The same end for an answer with this many calls: a finished one
    /// waits for their results.
    fn with_calls(self, calls: usize) -> Self {
        match self {
            Finish::Stop if calls > 0 => Finish::ToolCalls,
            other => other,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::ToolCalls => "tool_calls",
        }
    }
}

/// New tokens with their log-probabilities, in order.
type Scored = Vec<(u32, TokenLogprobs)>;

/// What comes out of a job, piece by piece. Every token's log-probabilities
/// come once, with the first piece after it (a piece can hold several tokens,
/// and a token can wait for the rest of a character).
enum Piece {
    Text(String, Scored),
    End(Ended, Scored),
}

/// How an answer ended.
struct Ended {
    finish: Finish,
    /// Its tokens.
    tokens: usize,
    /// The prompt's that came from the cache; None where a stop string ended
    /// the answer before the engine could say.
    cached: Option<usize>,
    /// The stop string that ended it.
    stop: Option<String>,
}

/// Reads a job's tokens and turns them into text pieces, ending with `End`.
/// Calls `on_piece` for each; stops early (aborting the job) if it returns
/// false.
async fn drive(
    st: &AppState,
    mut job: Job,
    mut on_piece: impl FnMut(Piece) -> bool,
) -> Result<(), ApiError> {
    if !job.echo.is_empty() && !on_piece(Piece::Text(std::mem::take(&mut job.echo), Vec::new())) {
        st.abort(job.id);
        return Ok(());
    }
    let mut text = TextStream::with_prompt(
        st.served.tokenizer.clone(),
        job.spec.stop.clone(),
        &job.prompt_tail,
    )
    .skip_special(
        job.spec.skip_special_tokens
            && !job
                .reading
                .as_ref()
                .is_some_and(|r| r.needs_special_tokens()),
    )
    .include_stop(job.spec.include_stop)
    .min_tokens(job.spec.min_tokens);
    let mut tokens = 0;
    let mut finish = Finish::Length;
    let mut cached = None;
    let mut scored = Scored::new();
    let bad = |e: attunellm_core::TokenizerError| ApiError::internal(e.to_string());
    loop {
        match job.rx.recv().await {
            Some(FromEngine::Token(token, logprobs)) => {
                tokens += 1;
                scored.extend(logprobs.map(|l| (token, l)));
                if job.stop_ids.contains(&token) {
                    finish = Finish::Stop;
                    continue; // the end-of-sequence token is not text
                }
                let piece = text.push(token).map_err(bad)?;
                if !piece.is_empty() && !on_piece(Piece::Text(piece, std::mem::take(&mut scored))) {
                    st.abort(job.id);
                    return Ok(());
                }
                if text.stopped() {
                    finish = Finish::Stop;
                    st.abort(job.id);
                    break;
                }
            }
            Some(FromEngine::Done(n)) => {
                cached = Some(n);
                break;
            }
            Some(FromEngine::Refused(e)) => return Err(ApiError::bad(e)),
            Some(FromEngine::Failed(e)) => return Err(ApiError::internal(e)),
            None => return Err(ApiError::internal("the engine stopped")),
        }
    }
    let rest = text.finish().map_err(bad)?;
    if !rest.is_empty() && !on_piece(Piece::Text(rest, std::mem::take(&mut scored))) {
        return Ok(());
    }
    let stop = text.stop().map(String::from);
    if stop.is_some() {
        finish = Finish::Stop;
    }
    let ended = Ended {
        finish,
        tokens,
        cached,
        stop,
    };
    on_piece(Piece::End(ended, scored));
    Ok(())
}

/// `ends`: each answer's tokens and those of its prompt from the cache.
fn usage(prompt: usize, ends: &[(usize, Option<usize>)]) -> Value {
    let completion: usize = ends.iter().map(|e| e.0).sum();
    let mut usage = json!({
        "prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
    });
    // With several answers a prompt would count more than once.
    if let [(_, Some(cached))] = ends {
        usage["prompt_tokens_details"] = json!({"cached_tokens": cached});
    }
    usage
}

/// Log-probabilities in each endpoint's own layout.
struct LogprobWriter {
    kind: Kind,
    /// Alternatives per token; None writes null.
    top: Option<usize>,
    /// Where the next token's text starts, in characters (completions).
    offset: usize,
}

impl LogprobWriter {
    /// JSON has no infinity: vLLM's floor for an impossible token.
    const FLOOR: f32 = -9999.0;

    fn write(&mut self, st: &AppState, scored: &Scored) -> Result<Value, ApiError> {
        let Some(top) = self.top else {
            return Ok(Value::Null);
        };
        let text = |t: u32| {
            token_text(st.served.tokenizer.as_ref(), t)
                .map_err(|e| ApiError::internal(e.to_string()))
        };
        if self.kind == Kind::Chat {
            let entry = |t: u32, lp: f32| -> Result<Value, ApiError> {
                let token = text(t)?;
                Ok(
                    json!({"token": token, "logprob": lp.max(Self::FLOOR), "bytes": token.as_bytes()}),
                )
            };
            let content = scored
                .iter()
                .map(|(t, l)| {
                    let mut e = entry(*t, l.logprob)?;
                    let best = l.top.iter().take(top).map(|&(t, lp)| entry(t, lp));
                    e["top_logprobs"] = Value::Array(best.collect::<Result<_, _>>()?);
                    Ok(e)
                })
                .collect::<Result<Vec<_>, ApiError>>()?;
            return Ok(json!({"content": content}));
        }
        let (mut tokens, mut values, mut tops, mut offsets) = (vec![], vec![], vec![], vec![]);
        for (t, l) in scored {
            let token = text(*t)?;
            // The most likely tokens and the one picked, which wins its text
            // if another token reads the same.
            let mut map = serde_json::Map::new();
            for &(t, lp) in l.top.iter().take(top) {
                map.entry(text(t)?).or_insert(json!(lp.max(Self::FLOOR)));
            }
            map.insert(token.clone(), json!(l.logprob.max(Self::FLOOR)));
            tops.push(Value::Object(map));
            values.push(json!(l.logprob.max(Self::FLOOR)));
            offsets.push(self.offset);
            self.offset += token.chars().count();
            tokens.push(token);
        }
        Ok(
            json!({"tokens": tokens, "token_logprobs": values, "top_logprobs": tops, "text_offset": offsets}),
        )
    }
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
    let mut b = body(parsed)?;
    st.serves(b.common.model.as_deref())?;
    b.common.fill(&st.served.defaults);
    let spec = b.common.check(Kind::Completion)?;
    let jobs = start(
        &st,
        &b.prompts()?,
        spec,
        Kind::Completion,
        None,
        Before::Nothing,
    )?;
    respond(st, jobs, Kind::Completion).await
}

/// How much the model may think in answer to `b`: what it says itself, or
/// what the server was told. `kwargs` come to say so too.
fn effort(served: &Served, b: &ChatBody, kwargs: &mut Map<String, Value>) -> Effort {
    if let Some(Value::String(level)) = kwargs.get_mut("reasoning_effort") {
        *level = tools::known_level(served.chat.source(), level).to_string();
    }
    let switch = kwargs.get("enable_thinking").and_then(Value::as_bool);
    let level = kwargs.get("reasoning_effort").and_then(Value::as_str);
    let effort = match (b.thinking_budget, switch, level) {
        (Some(n), ..) => Effort::of_tokens(n),
        (_, Some(false), _) => Effort::Off,
        // A template that knows levels tells the model.
        (_, _, Some(_)) if served.chat.source().contains("reasoning_effort") => Effort::Free,
        (_, _, Some(level)) => Effort::from_name(level).unwrap_or(Effort::Free),
        (_, Some(true), _) => Effort::Free,
        (None, None, None) => served.thinking,
    };
    // `Free` is what the template does by itself.
    if effort != Effort::Free {
        let thinks = Value::Bool(effort != Effort::Off);
        kwargs.entry("enable_thinking").or_insert(thinks);
    }
    effort
}

/// A chat as its template wrote it, with the pictures it has signs for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Written {
    pub text: String,
    pub pictures: Vec<Arc<Shown>>,
}

/// A chat's prompt, how to read its answers, and what may stand before
/// their form. A form in `spec` becomes one that also lets the model call
/// its tools, or, where a call is asked for, one of calls alone.
fn chat_prompt(
    st: &AppState,
    b: &ChatBody,
    spec: &mut Generation,
) -> Result<(Written, Option<Reading>, Before), ApiError> {
    let served = &st.served;
    let source = served.chat.source();
    let usage = b.tool_use()?;
    let (mut messages, links) = b.messages()?;
    let pictures = match (&served.sight, links.is_empty()) {
        (_, true) => Vec::new(),
        (None, _) => return Err(ApiError::bad("this model reads no pictures and no sound")),
        (Some(sight), _) => (links.iter())
            .map(|link| sight.show(link).map(Arc::new).map_err(ApiError::bad))
            .collect::<Result<_, _>>()?,
    };
    if !source.contains("developer") {
        // OpenAI's newer name for the system's role.
        for m in messages.iter_mut().filter(|m| m.role == "developer") {
            m.role = "system".into();
        }
    }
    let native = ToolFormat::of_template(source);
    if native == Some(ToolFormat::Mistral) {
        tools::nine_character_ids(&mut messages);
    }
    let offered = match usage.choice {
        ToolChoice::None => Vec::new(),
        _ => usage.tools,
    };
    let format = (!offered.is_empty()).then(|| native.unwrap_or(ToolFormat::Hermes));
    if let Some(format) = format {
        let calls = |tools: Vec<Value>, several| Form::Calls {
            style: format.call_style(source),
            tools,
            several,
        };
        spec.form = match (&usage.choice, spec.form.take()) {
            (ToolChoice::Named(name), _) => {
                let named = |t: &&Value| t["function"]["name"] == **name;
                Some(calls(
                    offered.iter().filter(named).cloned().collect(),
                    false,
                ))
            }
            (ToolChoice::Required, _) => Some(calls(offered.clone(), usage.parallel)),
            (_, Some(answer)) => Some(Form::Either(vec![
                calls(offered.clone(), usage.parallel),
                answer,
            ])),
            (_, None) => None,
        };
    }
    let in_template: &[Value] = if native.is_some() {
        &offered
    } else {
        messages = tools::plain_messages(&messages, &offered);
        &[]
    };
    let mut kwargs = b.template_kwargs()?;
    let thinking = Thinking::of_template(source);
    let effort = effort(served, b, &mut kwargs);
    let render = |messages: &[Message]| {
        let marked = messages.iter().flat_map(|m| sight::marked(&m.content));
        let pictures = marked.map(|k| pictures[k].clone()).collect();
        let messages = chat::to_json(messages).map_err(ApiError::internal)?;
        let prompt = served.chat.render_with(&messages, in_template, &kwargs);
        let prompt = prompt.map_err(ApiError::bad)?;
        // Some templates open a thought whatever `enable_thinking` says.
        let text = match thinking {
            Some(t) if effort == Effort::Off => t.closed(prompt),
            _ => prompt,
        };
        Ok(Written { text, pictures })
    };
    let prompt = if b.trims()? {
        let room = st.max_context - reserve(st, spec);
        latest_that_fit(&messages, render, |prompt| {
            Ok(served.tokens(prompt)?.0.len() <= room)
        })?
    } else {
        render(&messages)?
    };
    // A thought before an answer of some form is not part of that answer.
    let separate = b
        .separate_reasoning
        .unwrap_or(served.separate_reasoning || spec.form.is_some());
    let limit = thinking.and_then(|t| t.limit(effort, &prompt.text, served.tokenizer.as_ref()));
    spec.thought = limit.map(Arc::new);
    let before = thinking.map_or(Before::Nothing, |t| t.before(&prompt.text, separate));
    let reading = (format.is_some() || (separate && thinking.is_some())).then(|| Reading {
        format,
        tools: Arc::new(offered),
        parallel: usage.parallel,
        thinking,
        separate,
        inside: thinking.is_some_and(|t| t.is_open(&prompt.text)),
    });
    Ok((prompt, reading, before))
}

/// The prompt of `messages`, without its oldest where it does not `fit`: the
/// system's stay, and what is left begins with a user's. The last user's
/// message and all after it always stay.
fn latest_that_fit(
    messages: &[Message],
    render: impl Fn(&[Message]) -> Result<Written, ApiError>,
    fits: impl Fn(&Written) -> Result<bool, ApiError>,
) -> Result<Written, ApiError> {
    let whole = render(messages)?;
    if fits(&whole)? {
        return Ok(whole);
    }
    let users = messages
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == "user");
    let starts: Vec<usize> = users.map(|(i, _)| i).collect();
    let Some(&last) = starts.last() else {
        return Ok(whole);
    };
    let from = |start: usize| {
        let system = messages[..start].iter().filter(|m| m.role == "system");
        let kept: Vec<Message> = system.chain(&messages[start..]).cloned().collect();
        render(&kept)
    };
    // The first start that fits; a later one makes a shorter prompt.
    let (mut low, mut high, mut best) = (0, starts.len(), None);
    while low < high {
        let middle = (low + high) / 2;
        let prompt = from(starts[middle])?;
        if fits(&prompt)? {
            (high, best) = (middle, Some(prompt));
        } else {
            low = middle + 1;
        }
    }
    best.map_or_else(|| from(last), Ok)
}

/// A chat's answers under way in the engine. `up_to`: its `max_tokens` is
/// only a limit.
fn start_chat(st: &AppState, mut b: ChatBody, up_to: bool) -> Result<Jobs, ApiError> {
    b.common.fill(&st.served.defaults);
    let mut spec = b.common.check(Kind::Chat)?;
    spec.up_to = up_to;
    let (prompt, reading, before) = chat_prompt(st, &b, &mut spec)?;
    let prompts = [Prompt::Chat(prompt)];
    start(st, &prompts, spec, Kind::Chat, reading, before)
}

/// `start_chat`; away from the threads that answer clients if it has
/// pictures, which take a while to fetch, decode and cut.
async fn begin_chat(st: &Arc<AppState>, b: ChatBody, up_to: bool) -> Result<Jobs, ApiError> {
    if !b.has_media() {
        return start_chat(st, b, up_to);
    }
    let st = st.clone();
    let started = tokio::task::spawn_blocking(move || start_chat(&st, b, up_to));
    started
        .await
        .map_err(|e| ApiError::internal(e.to_string()))?
}

async fn chat_completions(
    State(st): State<Arc<AppState>>,
    parsed: Result<Json<ChatBody>, JsonRejection>,
) -> Result<Response, ApiError> {
    let b = body(parsed)?;
    st.serves(b.common.model.as_deref())?;
    let jobs = begin_chat(&st, b, false).await?;
    respond(st, jobs, Kind::Chat).await
}

/// vLLM's: a prompt's or a chat's tokens.
async fn tokenize(
    State(st): State<Arc<AppState>>,
    parsed: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let b = body(parsed)?;
    st.serves(b["model"].as_str())?;
    let ids = match b["prompt"].as_str() {
        Some(text) => {
            (st.served.tokenizer.encode(text)).map_err(|e| ApiError::bad(e.to_string()))?
        }
        None if b["messages"].is_array() => {
            let chat = answer::chat_body(b)?;
            let mut spec = chat.common.check(Kind::Chat)?;
            let (prompt, ..) = chat_prompt(&st, &chat, &mut spec)?;
            let (mut ids, media) = st.served.tokens(&prompt)?;
            if let (Some(sight), Some(media)) = (&st.served.sight, media) {
                for p in &media.pieces {
                    let kind = match p.kind {
                        PieceKind::Picture { .. } => Medium::Picture,
                        PieceKind::Sound => Medium::Sound,
                    };
                    ids[p.at..p.end()].fill(sight.soft(kind));
                }
            }
            ids
        }
        None => return Err(ApiError::bad("give a `prompt` or `messages`")),
    };
    Ok(Json(
        json!({"count": ids.len(), "max_model_len": st.max_context, "tokens": ids}),
    ))
}

/// vLLM's: the text of tokens.
async fn detokenize(
    State(st): State<Arc<AppState>>,
    parsed: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let b = body(parsed)?;
    st.serves(b["model"].as_str())?;
    let ids: Vec<u32> = serde_json::from_value(b["tokens"].clone())
        .map_err(|_| ApiError::bad("tokens must be a list of token ids"))?;
    if let Some(t) = ids.iter().find(|&&t| t as usize >= st.vocab_size) {
        return Err(ApiError::bad(format!(
            "token {t} is outside the vocabulary of {}",
            st.vocab_size
        )));
    }
    let text = st.served.tokenizer.decode(&ids);
    let text = text.map_err(|e| ApiError::bad(e.to_string()))?;
    Ok(Json(json!({"prompt": text})))
}

/// What every object of one response repeats: whole, or chunks of a stream.
struct Head {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
}

impl Head {
    fn new(st: &AppState, kind: Kind, id: usize, stream: bool) -> Self {
        let (prefix, object) = match (kind, stream) {
            (Kind::Completion, _) => ("cmpl", "text_completion"),
            (Kind::Chat, false) => ("chatcmpl", "chat.completion"),
            (Kind::Chat, true) => ("chatcmpl", "chat.completion.chunk"),
        };
        Self {
            id: format!("{prefix}-{id}"),
            object,
            created: now(),
            model: st.served.name.clone(),
        }
    }

    fn object(&self, choices: Vec<Value>, usage: Option<Value>) -> Value {
        let mut o = json!({
            "id": self.id, "object": self.object, "created": self.created,
            "model": self.model, "choices": choices,
        });
        if let Some(u) = usage {
            o["usage"] = u;
        }
        o
    }
}

/// The ids of one answer's calls.
struct CallIds {
    reading: Option<Arc<Reading>>,
    seed: u64,
}

impl CallIds {
    fn new(job: &Job) -> Self {
        Self {
            reading: job.reading.clone(),
            seed: random_seed(job.id),
        }
    }

    fn of(&self, index: usize) -> String {
        self.reading
            .as_ref()
            .map_or_else(String::new, |r| r.call_id(self.seed ^ index as u64))
    }

    /// A streamed chat's `delta` for one part of the answer.
    fn delta(&self, part: Part) -> Value {
        match part {
            Part::Text(t) => json!({"content": t}),
            Part::Reasoning(t) => json!({"reasoning_content": t}),
            Part::Call { index, name } => json!({"tool_calls": [{
                "index": index, "id": self.of(index), "type": "function",
                "function": {"name": name, "arguments": ""}}]}),
            Part::Arguments { index, text } => {
                json!({"tool_calls": [{"index": index, "function": {"arguments": text}}]})
            }
        }
    }
}

/// One whole answer: its `choices` entry and how many tokens it has.
async fn collect(st: &AppState, job: Job, kind: Kind) -> Result<(Value, Ended), ApiError> {
    let index = job.index;
    let mut writer = LogprobWriter {
        kind,
        top: job.spec.logprobs,
        offset: 0,
    };
    let (mut text, mut scored, mut end) = (String::new(), Scored::new(), None);
    let mut parser = job.reading.as_deref().cloned().map(AnswerParser::new);
    let ids = CallIds::new(&job);
    let mut parts = Vec::new();
    drive(st, job, |piece| {
        match piece {
            Piece::Text(t, s) => {
                match &mut parser {
                    Some(p) => p.push(&t, &mut parts),
                    None => text.push_str(&t),
                }
                scored.extend(s);
            }
            Piece::End(ended, rest) => {
                scored.extend(rest);
                end = Some(ended);
            }
        }
        true
    })
    .await?;
    let mut end = end.ok_or_else(|| ApiError::internal("the answer has no end"))?;
    let logprobs = writer.write(st, &scored)?;
    let (mut reasoning, mut calls) = (String::new(), Vec::new());
    if let Some(p) = &mut parser {
        p.finish(&mut parts);
        end.finish = end.finish.with_calls(p.calls());
    }
    for part in parts {
        match part {
            Part::Text(t) => text.push_str(&t),
            Part::Reasoning(t) => reasoning.push_str(&t),
            Part::Call { name, .. } => calls.push((name, String::new())),
            Part::Arguments { index, text } => calls[index].1.push_str(&text),
        }
    }
    let mut choice =
        json!({"index": index, "logprobs": logprobs, "finish_reason": end.finish.name()});
    match kind {
        Kind::Completion => choice["text"] = json!(text),
        Kind::Chat => {
            // OpenAI's: an answer of calls alone has no content.
            let content = (calls.is_empty() || !text.is_empty()).then_some(text);
            let mut message = json!({"role": "assistant", "content": content});
            if !reasoning.is_empty() {
                message["reasoning_content"] = json!(reasoning);
            }
            if !calls.is_empty() {
                let calls = calls.into_iter().enumerate().map(|(i, (name, arguments))| {
                    json!({"id": ids.of(i), "type": "function",
                        "function": {"name": name, "arguments": arguments}})
                });
                message["tool_calls"] = calls.collect();
            }
            choice["message"] = message;
        }
    }
    Ok((choice, end))
}

async fn respond(st: Arc<AppState>, jobs: Jobs, kind: Kind) -> Result<Response, ApiError> {
    let first = &jobs.jobs[0];
    if first.spec.stream {
        return Ok(stream(st, jobs, kind));
    }
    let head = Head::new(&st, kind, first.id, false);
    // An error in one drops the others, and the engine aborts them.
    let answers = try_join_all(jobs.jobs.into_iter().map(|j| collect(&st, j, kind))).await?;
    let ends: Vec<_> = answers.iter().map(|a| (a.1.tokens, a.1.cached)).collect();
    let choices = answers.into_iter().map(|a| a.0).collect();
    let usage = usage(jobs.prompt_tokens, &ends);
    Ok(Json(head.object(choices, Some(usage))).into_response())
}

/// Sends one answer's chunks as they come: for chat the role first, then one
/// per piece of text, then one with the finish reason. Returns its tokens and
/// those of its prompt from the cache, or None once the client has left.
async fn stream_one(
    st: &AppState,
    job: Job,
    kind: Kind,
    head: &Head,
    tx: &UnboundedSender<SseEvent>,
) -> Result<Option<(usize, Option<usize>)>, ApiError> {
    let index = job.index;
    let mut writer = LogprobWriter {
        kind,
        top: job.spec.logprobs,
        offset: 0,
    };
    let mut parser = job.reading.as_deref().cloned().map(AnswerParser::new);
    let ids = CallIds::new(&job);
    // `part` None: a chunk with nothing of its own (the last).
    let chunk = |part: Option<Part>, logprobs: Value, finish: Option<Finish>| {
        let mut choice = json!({
            "index": index, "logprobs": logprobs, "finish_reason": finish.map(Finish::name),
        });
        match kind {
            Kind::Completion => {
                choice["text"] = match part {
                    Some(Part::Text(t)) => json!(t),
                    _ => json!(""),
                }
            }
            Kind::Chat => choice["delta"] = part.map_or(json!({}), |p| ids.delta(p)),
        }
        head.object(vec![choice], None)
    };
    let send = |o: Value| tx.send(SseEvent::default().data(o.to_string())).is_ok();
    if kind == Kind::Chat {
        let mut o = chunk(Some(Part::Text(String::new())), Value::Null, None);
        o["choices"][0]["delta"]["role"] = json!("assistant");
        if !send(o) {
            st.abort(job.id);
            return Ok(None);
        }
    }
    let (mut tokens, mut failed) = (None, None);
    let mut parts = Vec::new();
    let mut scored = Scored::new();
    drive(st, job, |piece| {
        let mut finish = None;
        match (piece, &mut parser) {
            (Piece::Text(t, s), None) => {
                parts.push(Part::Text(t));
                scored.extend(s);
            }
            (Piece::Text(t, s), Some(p)) => {
                p.push(&t, &mut parts);
                scored.extend(s);
                if parts.is_empty() {
                    return true; // held back: its tokens go with the next part
                }
            }
            (Piece::End(ended, rest), p) => {
                let end = ended.finish;
                tokens = Some((ended.tokens, ended.cached));
                scored.extend(rest);
                finish = Some(match p {
                    Some(p) => {
                        p.finish(&mut parts);
                        end.with_calls(p.calls())
                    }
                    None => end,
                });
            }
        }
        // Null, not an empty list, where a chunk brings no token.
        let logprobs = if scored.is_empty() {
            Ok(Value::Null)
        } else {
            writer.write(st, &scored)
        };
        scored.clear();
        let mut logprobs = match logprobs {
            Ok(l) => l,
            Err(e) => {
                failed = Some(e);
                return false;
            }
        };
        // The tokens go with the first chunk; false: the client left.
        parts
            .drain(..)
            .all(|p| send(chunk(Some(p), logprobs.take(), None)))
            && (finish.is_none() || send(chunk(None, logprobs.take(), finish)))
    })
    .await?;
    failed.map_or(Ok(tokens), Err)
}

/// Server-sent events: every answer's chunks as they come, then optionally
/// the usage of all of them, then `[DONE]`.
fn stream(st: Arc<AppState>, jobs: Jobs, kind: Kind) -> Response {
    // Unbounded: a request's output is bounded by its max_tokens anyway, and
    // the engine side must never wait on a slow client.
    let (tx, rx) = unbounded_channel::<SseEvent>();
    tokio::spawn(async move {
        let first = &jobs.jobs[0];
        let include_usage = first.spec.include_usage;
        let head = Head::new(&st, kind, first.id, true);
        let all = jobs.jobs.into_iter();
        let result = try_join_all(all.map(|j| stream_one(&st, j, kind, &head, &tx))).await;
        let last = match result {
            Ok(ends) => match ends.into_iter().collect::<Option<Vec<_>>>() {
                None => return, // the client left
                Some(ends) if include_usage => {
                    Some(head.object(Vec::new(), Some(usage(jobs.prompt_tokens, &ends))))
                }
                Some(_) => None,
            },
            Err(e) => Some(e.body()),
        };
        for data in last
            .map(|o| o.to_string())
            .into_iter()
            .chain(["[DONE]".to_string()])
        {
            if tx.send(SseEvent::default().data(data)).is_err() {
                return;
            }
        }
    });
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|e| (Ok::<_, Infallible>(e), rx))
    });
    Sse::new(stream).into_response()
}
