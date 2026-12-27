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
mod form;
pub mod openai;
mod python;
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
    Command, Event, GenerateError, LiveIo, Request, SamplingParams, TextTokenizer, TokenLogprobs,
};
use attunellm_grammar::{Before, Form};
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::future::try_join_all;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use chat::ChatTemplate;
use openai::{BadRequest, ChatBody, CompletionBody, Generation, Kind, Prompt, ToolChoice};
use text::{TextStream, token_text};
use tools::{AnswerParser, Part, Reading, Thinking, ToolFormat};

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
    /// Chat answers give the model's thinking in `reasoning_content`, unless
    /// a request says otherwise.
    pub separate_reasoning: bool,
}

struct AppState {
    served: Served,
    engine: Sender<ToEngine>,
    max_context: usize,
    vocab_size: usize,
    next_id: AtomicUsize,
    forms: form::Forms,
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
        let ids = match prompt {
            // A chat prompt holds the special tokens its template wrote, so
            // none are added to it.
            Prompt::Text(text) => match kind {
                Kind::Chat => st.served.tokenizer.encode_rendered(text),
                Kind::Completion => st.served.tokenizer.encode(text),
            }
            .map_err(|e| ApiError::bad(e.to_string()))?,
            Prompt::Ids(ids) => ids.clone(),
        };
        if ids.is_empty() {
            return Err(ApiError::bad("the prompt has no tokens"));
        }
        if let Some(t) = ids.iter().find(|&&t| t as usize >= st.vocab_size) {
            return Err(ApiError::bad(format!(
                "the prompt's token {t} is outside the vocabulary of {}",
                st.vocab_size
            )));
        }
        let room = st.max_context.saturating_sub(ids.len());
        let max_tokens = match (spec.max_tokens, kind) {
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
            (true, Prompt::Text(text)) => text.clone(),
            (true, Prompt::Ids(ids)) => if spec.skip_special_tokens {
                st.served.tokenizer.decode_text(ids)
            } else {
                st.served.tokenizer.decode(ids)
            }
            .map_err(|e| ApiError::bad(e.to_string()))?,
        };
        ready.push((ids, max_tokens, echo));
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
    for (ids, max_new, echo) in ready {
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
            };
            let (tx, rx) = unbounded_channel();
            let request = Request {
                id,
                prompt: ids.clone(),
                max_new,
                stop: stop_ids.clone(),
                sampling,
                media: None,
            };
            st.engine
                .send(ToEngine::Submit(request, tx))
                .map_err(|_| ApiError::internal("the engine has stopped"))?;
            jobs.push(Job {
                id,
                index: jobs.len(),
                echo: echo.clone(),
                prompt_tail: ids[ids.len().saturating_sub(8)..].to_vec(),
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
    End {
        finish: Finish,
        completion_tokens: usize,
        rest: Scored,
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
    );
    let mut tokens = 0;
    let mut finish = Finish::Length;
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
            Some(FromEngine::Done) => break,
            Some(FromEngine::Error(e)) => return Err(ApiError::bad(e)),
            None => return Err(ApiError::internal("the engine stopped")),
        }
    }
    let rest = text.finish().map_err(bad)?;
    if !rest.is_empty() && !on_piece(Piece::Text(rest, std::mem::take(&mut scored))) {
        return Ok(());
    }
    on_piece(Piece::End {
        finish,
        completion_tokens: tokens,
        rest: scored,
    });
    Ok(())
}

fn usage(prompt: usize, completion: usize) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion})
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
    let b = body(parsed)?;
    st.serves(b.common.model.as_deref())?;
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

/// A chat's prompt, how to read its answers, and what may stand before
/// their form. A form in `spec` becomes one that also lets the model call
/// its tools, or, where a call is asked for, one of calls alone.
fn chat_prompt(
    served: &Served,
    b: &ChatBody,
    spec: &mut Generation,
) -> Result<(String, Option<Reading>, Before), ApiError> {
    let source = served.chat.source();
    let usage = b.tool_use()?;
    let mut messages = b.messages()?;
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
    let messages = serde_json::to_value(messages).map_err(|e| ApiError::internal(e.to_string()))?;
    let prompt = served
        .chat
        .render_with(&messages, in_template, &b.template_kwargs()?)
        .map_err(ApiError::bad)?;
    // A thought before an answer of some form is not part of that answer.
    let separate = b
        .separate_reasoning
        .unwrap_or(served.separate_reasoning || spec.form.is_some());
    let thinking = Thinking::of_template(source);
    let before = thinking.map_or(Before::Nothing, |t| t.before(&prompt, separate));
    let reading = (format.is_some() || (separate && thinking.is_some())).then(|| Reading {
        format,
        tools: Arc::new(offered),
        parallel: usage.parallel,
        thinking,
        separate,
        inside: thinking.is_some_and(|t| t.is_open(&prompt)),
    });
    Ok((prompt, reading, before))
}

async fn chat_completions(
    State(st): State<Arc<AppState>>,
    parsed: Result<Json<ChatBody>, JsonRejection>,
) -> Result<Response, ApiError> {
    let b = body(parsed)?;
    st.serves(b.common.model.as_deref())?;
    let mut spec = b.common.check(Kind::Chat)?;
    let (prompt, reading, before) = chat_prompt(&st.served, &b, &mut spec)?;
    let jobs = start(
        &st,
        &[Prompt::Text(prompt)],
        spec,
        Kind::Chat,
        reading,
        before,
    )?;
    respond(st, jobs, Kind::Chat).await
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
async fn collect(st: &AppState, job: Job, kind: Kind) -> Result<(Value, usize), ApiError> {
    let index = job.index;
    let mut writer = LogprobWriter {
        kind,
        top: job.spec.logprobs,
        offset: 0,
    };
    let (mut text, mut scored, mut end) = (String::new(), Scored::new(), (Finish::Length, 0));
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
            Piece::End {
                finish,
                completion_tokens,
                rest,
            } => {
                scored.extend(rest);
                end = (finish, completion_tokens);
            }
        }
        true
    })
    .await?;
    let logprobs = writer.write(st, &scored)?;
    let (mut reasoning, mut calls) = (String::new(), Vec::new());
    if let Some(p) = &mut parser {
        p.finish(&mut parts);
        end.0 = end.0.with_calls(p.calls());
    }
    for part in parts {
        match part {
            Part::Text(t) => text.push_str(&t),
            Part::Reasoning(t) => reasoning.push_str(&t),
            Part::Call { name, .. } => calls.push((name, String::new())),
            Part::Arguments { index, text } => calls[index].1.push_str(&text),
        }
    }
    let mut choice = json!({"index": index, "logprobs": logprobs, "finish_reason": end.0.name()});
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
    Ok((choice, end.1))
}

async fn respond(st: Arc<AppState>, jobs: Jobs, kind: Kind) -> Result<Response, ApiError> {
    let first = &jobs.jobs[0];
    if first.spec.stream {
        return Ok(stream(st, jobs, kind));
    }
    let head = Head::new(&st, kind, first.id, false);
    // An error in one drops the others, and the engine aborts them.
    let answers = try_join_all(jobs.jobs.into_iter().map(|j| collect(&st, j, kind))).await?;
    let completion = answers.iter().map(|a| a.1).sum();
    let choices = answers.into_iter().map(|a| a.0).collect();
    let usage = usage(jobs.prompt_tokens, completion);
    Ok(Json(head.object(choices, Some(usage))).into_response())
}

/// Sends one answer's chunks as they come: for chat the role first, then one
/// per piece of text, then one with the finish reason. Returns its tokens,
/// or None once the client has left.
async fn stream_one(
    st: &AppState,
    job: Job,
    kind: Kind,
    head: &Head,
    tx: &UnboundedSender<SseEvent>,
) -> Result<Option<usize>, ApiError> {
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
            (
                Piece::End {
                    finish: end,
                    completion_tokens,
                    rest,
                },
                p,
            ) => {
                tokens = Some(completion_tokens);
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
            Ok(tokens) => match tokens.into_iter().sum::<Option<usize>>() {
                None => return, // the client left
                Some(n) if include_usage => {
                    Some(head.object(Vec::new(), Some(usage(jobs.prompt_tokens, n))))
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
