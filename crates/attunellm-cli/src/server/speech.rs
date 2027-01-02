//! OpenAI's audio routes for a speech model: `/v1/audio/transcriptions` and
//! `/v1/audio/translations` (a multipart form with `file`, and optionally
//! `language`, `response_format` json, text or verbose_json, and
//! `temperature`), plus `/v1/models` and `/health`.
//!
//! A handler decodes the file and makes its log-mel windows on a blocking
//! thread, hands each window to the engine thread as a request with its
//! media, and joins the windows' text in order. The engine thread runs the
//! same live loop as for text, so windows of many requests share each step.
//! A client that goes away drops its channels, and the engine aborts its
//! windows at their next token.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Sender;

use attunellm_core::{LiveIo, SamplingParams, SchedulerConfig, serve_clip_live, serve_live};
use attunellm_model::Task;
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use tokio::sync::mpsc::unbounded_channel;

use super::{ApiError, EngineFacts, EngineThread, FromEngine, LiveEngine, ToEngine, now};
use crate::speech::{SpeechFront, SpeechModel};

/// The largest file a request may upload.
const MAX_UPLOAD: usize = 1 << 30;

/// The engine side: a speech model, served by the live loop.
pub struct SpeechEngine {
    pub model: SpeechModel,
    pub description: String,
}

impl LiveEngine for SpeechEngine {
    fn facts(&self) -> EngineFacts {
        EngineFacts {
            max_context: self.model.max_context(),
            vocab_size: match &self.model {
                SpeechModel::Generative(m) => m.vocab_size(),
                _ => 0, // speech requests hold no token ids
            },
            stop: Vec::new(),
            description: self.description.clone(),
            sees: false,
        }
    }

    fn serve(&mut self, io: &mut dyn LiveIo) {
        match &mut self.model {
            SpeechModel::Generative(m) => {
                let config = SchedulerConfig::for_model(m.as_ref());
                serve_live(m.as_mut(), config, io);
            }
            SpeechModel::Clip(m) => serve_clip_live(m.as_mut(), io),
        }
    }
}

struct SpeechState {
    name: String,
    front: Arc<SpeechFront>,
    engine: Sender<ToEngine>,
    max_context: usize,
    next_id: Arc<AtomicUsize>,
    created: u64,
}

/// The routes, on top of a running speech engine.
pub fn router(name: String, front: Arc<SpeechFront>, engine: &EngineThread) -> Router {
    let state = state(name, front, engine, 0);
    let about = Router::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route("/v1/models", get(models))
        .with_state(state.clone());
    about.merge(audio(state))
}

/// The audio routes alone, beside those of a model that chats too. Its
/// requests have numbers of their own.
pub fn beside_chats(name: String, front: Arc<SpeechFront>, engine: &EngineThread) -> Router {
    audio(state(name, front, engine, usize::MAX / 2))
}

fn state(
    name: String,
    front: Arc<SpeechFront>,
    engine: &EngineThread,
    first: usize,
) -> Arc<SpeechState> {
    Arc::new(SpeechState {
        name,
        front,
        engine: engine.tx.clone(),
        max_context: engine.facts.max_context,
        next_id: Arc::new(AtomicUsize::new(first)),
        created: now(),
    })
}

fn audio(state: Arc<SpeechState>) -> Router {
    Router::new()
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/v1/audio/translations", post(translations))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
        .with_state(state)
}

async fn models(State(st): State<Arc<SpeechState>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{
        "id": st.name, "object": "model", "created": st.created,
        "owned_by": "attunellm", "max_model_len": st.max_context,
    }]}))
}

async fn transcriptions(
    State(st): State<Arc<SpeechState>>,
    form: Multipart,
) -> Result<Response, ApiError> {
    answer(st, form, Task::Transcribe).await
}

async fn translations(
    State(st): State<Arc<SpeechState>>,
    form: Multipart,
) -> Result<Response, ApiError> {
    answer(st, form, Task::Translate).await
}

/// What a request's form asks for.
struct Form {
    file: Option<axum::body::Bytes>,
    language: Option<String>,
    format: String,
    temperature: f32,
}

async fn read_form(mut form: Multipart) -> Result<Form, ApiError> {
    let bad = |e: axum::extract::multipart::MultipartError| ApiError::bad(e.to_string());
    let mut f = Form {
        file: None,
        language: None,
        format: "json".to_string(),
        temperature: 0.0,
    };
    while let Some(field) = form.next_field().await.map_err(bad)? {
        match field.name().unwrap_or_default() {
            "file" => f.file = Some(field.bytes().await.map_err(bad)?),
            "language" => {
                let l = field.text().await.map_err(bad)?;
                f.language = (!l.trim().is_empty()).then(|| l.trim().to_string());
            }
            "response_format" => f.format = field.text().await.map_err(bad)?,
            "temperature" => {
                let t = field.text().await.map_err(bad)?;
                f.temperature = t
                    .trim()
                    .parse()
                    .ok()
                    .filter(|t: &f32| (0.0..=2.0).contains(t))
                    .ok_or_else(|| ApiError::bad("`temperature` must be between 0 and 2"))?;
            }
            // `model`, `prompt`, `timestamp_granularities[]`: read, not used.
            _ => {
                field.bytes().await.map_err(bad)?;
            }
        }
    }
    if !matches!(f.format.as_str(), "json" | "text" | "verbose_json") {
        return Err(ApiError::bad(format!(
            "response_format `{}`: use json, text or verbose_json",
            f.format
        )));
    }
    Ok(f)
}

async fn answer(st: Arc<SpeechState>, form: Multipart, task: Task) -> Result<Response, ApiError> {
    let f = read_form(form).await?;
    let file = f.file.ok_or_else(|| ApiError::bad("`file` is missing"))?;
    let sampling = SamplingParams {
        temperature: f.temperature,
        ..SamplingParams::default()
    };
    // Decoding and the log-mel windows take CPU time: off the async threads.
    let (front, ids, language) = (st.front.clone(), st.next_id.clone(), f.language.clone());
    let (requests, seconds) = tokio::task::spawn_blocking(move || {
        let samples = front.load_audio(&file)?;
        let requests = front.requests(&samples, language.as_deref(), task, sampling, || {
            ids.fetch_add(1, Ordering::Relaxed)
        })?;
        Ok::<_, crate::EngineError>((requests, front.seconds(&samples)))
    })
    .await
    .map_err(|e| ApiError::internal(e.to_string()))?
    .map_err(|e| ApiError::bad(e.to_string()))?;
    let mut windows = Vec::with_capacity(requests.len());
    for mut r in requests {
        // The engine beside a chat may be opened with a shorter context than
        // the model's own.
        let room = st.max_context.saturating_sub(r.prompt.len());
        r.max_new = r.max_new.min(room).max(1);
        let (tx, rx) = unbounded_channel();
        let max_new = r.max_new;
        st.engine
            .send(ToEngine::Submit(r, tx))
            .map_err(|_| ApiError::internal("the engine has stopped"))?;
        windows.push((rx, max_new));
    }
    let mut text = String::new();
    for (mut rx, max_new) in windows {
        let mut tokens = Vec::new();
        loop {
            match rx.recv().await {
                Some(FromEngine::Token(t, _)) => tokens.push(t),
                Some(FromEngine::Done(_)) => break,
                Some(FromEngine::Refused(e) | FromEngine::Failed(e)) => {
                    return Err(ApiError::internal(e));
                }
                None => return Err(ApiError::internal("the engine has stopped")),
            }
        }
        let piece = st
            .front
            .text(&tokens, max_new)
            .map_err(|e| ApiError::internal(e.to_string()))?;
        if st.front.spaces_windows() && !text.is_empty() {
            text.push(' ');
        }
        text.push_str(&piece);
    }
    let text = text.trim().to_string();
    Ok(match f.format.as_str() {
        "text" => ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], text).into_response(),
        "verbose_json" => Json(json!({
            "task": match task { Task::Transcribe => "transcribe", Task::Translate => "translate" },
            "language": f.language.as_deref().unwrap_or("en"),
            "duration": seconds,
            "text": text,
            "segments": [],
        }))
        .into_response(),
        _ => Json(json!({ "text": text })).into_response(),
    })
}
