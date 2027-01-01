//! The embeddings server: OpenAI's `/v1/embeddings`, with `/v1/models` and
//! `/health`.
//!
//! One thread owns the model (device buffers are not `Send`). Handlers
//! tokenize their inputs and send them with a reply channel; the thread
//! takes every request that is waiting and embeds them together, as many
//! per call as the model takes (dynamic batching), then answers each.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, TryRecvError};

use attunellm_core::{TextTokenizer, normalize};
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::oneshot;

use crate::embed::{Embedder, Prompts};

/// One request's inputs and where its vectors go.
struct Job {
    inputs: Vec<Vec<u32>>,
    reply: oneshot::Sender<Result<Vec<Vec<f32>>, String>>,
}

/// The most requests the thread gathers into one round.
const ROUND: usize = 256;

/// The model's thread, and the way to reach it.
pub struct EmbedThread {
    tx: Option<Sender<Job>>,
    handle: Option<std::thread::JoinHandle<()>>,
    pub description: String,
    pub dim: usize,
    pub normalized: bool,
    pub prompts: Prompts,
}

impl EmbedThread {
    /// Builds the embedder on its own thread with `factory` and waits until
    /// it is ready or has failed.
    pub fn start<F>(factory: F) -> Result<Self, String>
    where
        F: FnOnce() -> Result<Embedder, String> + Send + 'static,
    {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let handle = std::thread::Builder::new()
            .name("attunellm-embedder".to_string())
            .spawn(move || {
                let mut embedder = match factory() {
                    Ok(e) => e,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let facts = (
                    embedder.description.clone(),
                    embedder.dim(),
                    embedder.spec.normalize,
                    embedder.prompts.clone(),
                );
                let _ = ready_tx.send(Ok(facts));
                serve(&mut embedder, &rx);
            })
            .map_err(|e| format!("cannot start the embedding thread: {e}"))?;
        let (description, dim, normalized, prompts) = ready_rx
            .recv()
            .map_err(|_| "the embedding thread ended while starting".to_string())??;
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
            description,
            dim,
            normalized,
            prompts,
        })
    }

    /// Closes the channel and waits for the thread.
    pub fn stop(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for EmbedThread {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Answers rounds of waiting requests until every sender is gone.
fn serve(embedder: &mut Embedder, rx: &Receiver<Job>) {
    while let Ok(first) = rx.recv() {
        let mut jobs = vec![first];
        while jobs.len() < ROUND {
            match rx.try_recv() {
                Ok(job) => jobs.push(job),
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
        let all: Vec<Vec<u32>> = jobs.iter().flat_map(|j| j.inputs.iter().cloned()).collect();
        match embedder.embed_ids(&all) {
            Ok(vectors) => {
                let mut vectors = vectors.into_iter();
                for job in jobs {
                    let mine: Vec<Vec<f32>> = vectors.by_ref().take(job.inputs.len()).collect();
                    let _ = job.reply.send(Ok(mine));
                }
            }
            Err(e) => {
                for job in jobs {
                    let _ = job.reply.send(Err(e.to_string()));
                }
            }
        }
    }
}

struct AppState {
    name: String,
    tokenizer: Arc<dyn TextTokenizer + Send + Sync>,
    tx: Sender<Job>,
    dim: usize,
    normalized: bool,
    prompts: Prompts,
}

/// The routes, on top of a running embedder.
pub fn router(
    name: String,
    tokenizer: Arc<dyn TextTokenizer + Send + Sync>,
    thread: &EmbedThread,
) -> Router {
    let state = Arc::new(AppState {
        name,
        tokenizer,
        tx: thread.tx.clone().expect("a running thread"),
        dim: thread.dim,
        normalized: thread.normalized,
        prompts: thread.prompts.clone(),
    });
    Router::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route("/v1/models", get(models))
        .route("/v1/embeddings", post(embeddings))
        .with_state(state)
}

async fn models(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{
        "id": st.name, "object": "model", "owned_by": "attunellm", "dimensions": st.dim,
    }]}))
}

/// OpenAI's input: a text, texts, token ids, or lists of token ids.
#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Text(String),
    Texts(Vec<String>),
    Ids(Vec<u32>),
    IdLists(Vec<Vec<u32>>),
}

#[derive(Deserialize)]
struct Body {
    input: Input,
    #[serde(default)]
    encoding_format: Option<String>,
    #[serde(default)]
    dimensions: Option<usize>,
    /// Which of the model's prompts to put before each text
    /// (sentence-transformers' name for it): "query", "document".
    #[serde(default)]
    prompt_name: Option<String>,
}

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    let kind = if status == StatusCode::BAD_REQUEST {
        "BadRequestError"
    } else {
        "InternalServerError"
    };
    let body = json!({"error": {"message": message.into(), "type": kind, "param": null, "code": status.as_u16()}});
    (status, Json(body)).into_response()
}

/// Little-endian f32 bytes in base64, as OpenAI's `encoding_format: base64`.
fn base64(v: &[f32]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for (i, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            if i <= c.len() {
                out.push(TABLE[(n >> shift) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

async fn embeddings(
    State(st): State<Arc<AppState>>,
    body: Result<Json<Body>, JsonRejection>,
) -> Response {
    let Json(body) = match body {
        Ok(b) => b,
        Err(e) => return error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    let prompt = match st.prompts.get(body.prompt_name.as_deref()) {
        Ok(p) => p,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    let encode = |t: &str| {
        let ids = match prompt.is_empty() {
            true => st.tokenizer.encode(t),
            false => st.tokenizer.encode(&format!("{prompt}{t}")),
        };
        ids.map_err(|e| e.to_string())
    };
    let inputs: Result<Vec<Vec<u32>>, String> = match body.input {
        Input::Text(t) => encode(&t).map(|ids| vec![ids]),
        Input::Texts(ts) => ts.iter().map(|t| encode(t)).collect(),
        Input::Ids(ids) => Ok(vec![ids]),
        Input::IdLists(lists) => Ok(lists),
    };
    let inputs = match inputs {
        Ok(i) if !i.is_empty() && i.iter().all(|x| !x.is_empty()) => i,
        Ok(_) => return error(StatusCode::BAD_REQUEST, "input must not be empty"),
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    let base64_out = match body.encoding_format.as_deref() {
        None | Some("float") => false,
        Some("base64") => true,
        Some(other) => {
            return error(
                StatusCode::BAD_REQUEST,
                format!("encoding_format `{other}`: use float or base64"),
            );
        }
    };
    if body.dimensions.is_some_and(|d| d == 0 || d > st.dim) {
        return error(
            StatusCode::BAD_REQUEST,
            format!("dimensions must be 1 to {}", st.dim),
        );
    }
    let tokens: usize = inputs.iter().map(Vec::len).sum();
    let (reply, rx) = oneshot::channel();
    if st.tx.send(Job { inputs, reply }).is_err() {
        return error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "the embedder has stopped",
        );
    }
    let vectors = match rx.await {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return error(StatusCode::BAD_REQUEST, e),
        Err(_) => {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "the embedder has stopped",
            );
        }
    };
    let data: Vec<Value> = vectors
        .into_iter()
        .enumerate()
        .map(|(index, mut v)| {
            // Matryoshka: the leading values, scaled again if the model scales.
            if let Some(d) = body.dimensions {
                v.truncate(d);
                if st.normalized {
                    normalize(&mut v);
                }
            }
            let embedding = if base64_out {
                json!(base64(&v))
            } else {
                json!(v)
            };
            json!({"object": "embedding", "index": index, "embedding": embedding})
        })
        .collect();
    Json(json!({
        "object": "list", "data": data, "model": st.name,
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_is_the_little_endian_bytes() {
        // 1.0f32 = 00 00 80 3F
        assert_eq!(base64(&[1.0]), "AACAPw==");
        assert_eq!(base64(&[]), "");
    }

    #[test]
    fn every_input_shape_parses() {
        for (text, n) in [
            (r#"{"input": "hi"}"#, 1),
            (r#"{"input": ["a", "b"]}"#, 2),
            (r#"{"input": [1, 2, 3]}"#, 1),
            (r#"{"input": [[1, 2], [3]]}"#, 2),
        ] {
            let b: Body = serde_json::from_str(text).unwrap();
            let got = match b.input {
                Input::Text(_) | Input::Ids(_) => 1,
                Input::Texts(t) => t.len(),
                Input::IdLists(l) => l.len(),
            };
            assert_eq!(got, n, "{text}");
        }
    }
}
