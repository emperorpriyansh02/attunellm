//! One answer to a chat, written in another API's words than OpenAI's chat
//! completions: whole, or as it comes.

use std::convert::Infallible;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::http::header::CONTENT_TYPE;
use axum::response::{IntoResponse, Response};
use axum::{Json, response::Result as AxumResult};
use serde_json::Value;
use tokio::sync::mpsc::unbounded_channel;

use super::openai::ChatBody;
use super::tools::{AnswerParser, Part};
use super::{ApiError, AppState, CallIds, Ended, Job, Piece, drive};

pub(super) const SSE: &str = "text/event-stream";
pub(super) const NDJSON: &str = "application/x-ndjson";

/// An API's way to write an answer. The pieces of a stream go to `out`; the
/// writer keeps what `whole` needs.
pub(super) trait Writer: Send + 'static {
    fn begin(&mut self, out: &mut String);
    /// `ids` gives a call its id.
    fn part(&mut self, part: Part, ids: &CallIds, out: &mut String);
    fn end(&mut self, ended: &Ended, out: &mut String);
    /// What went wrong after the stream had begun.
    fn error(&mut self, e: &ApiError, out: &mut String);
    /// The whole answer, after `end`.
    fn whole(&mut self, ended: &Ended) -> Value;
}

/// A server-sent event with its name.
pub(super) fn event(name: &str, data: &Value, out: &mut String) {
    out.push_str(&format!("event: {name}\ndata: {data}\n\n"));
}

/// A request's body, whatever content type it claims (Ollama's clients
/// often claim none).
pub(super) fn json_body(bytes: &Bytes) -> Result<Value, ApiError> {
    match serde_json::from_slice(bytes) {
        Ok(v @ Value::Object(_)) => Ok(v),
        Ok(_) => Err(ApiError::bad("the body must be a JSON object")),
        Err(e) => Err(ApiError::bad(format!("the body is not JSON: {e}"))),
    }
}

/// A request already put into OpenAI's words.
pub(super) fn chat_body(v: Value) -> Result<ChatBody, ApiError> {
    serde_json::from_value(v).map_err(|e| ApiError::bad(e.to_string()))
}

/// `result`, or its error in an API's own shape.
pub(super) fn or_error(
    result: Result<Response, ApiError>,
    shape: impl FnOnce(&ApiError) -> Value,
) -> AxumResult<Response> {
    Ok(result.unwrap_or_else(|e| (e.status, Json(shape(&e))).into_response()))
}

/// Reads the answer into `writer`; `send` takes what it writes and says
/// whether the client is still there. None once it has left.
async fn write(
    st: &AppState,
    job: Job,
    writer: &mut impl Writer,
    mut send: impl FnMut(String) -> bool,
) -> Result<Option<Ended>, ApiError> {
    let ids = CallIds::new(&job);
    let mut parser = job.reading.as_deref().cloned().map(AnswerParser::new);
    let mut parts = Vec::new();
    let mut ended = None;
    let mut out = String::new();
    writer.begin(&mut out);
    if !send(std::mem::take(&mut out)) {
        st.abort(job.id);
        return Ok(None);
    }
    drive(st, job, |piece| {
        let mut end = None;
        match (piece, &mut parser) {
            (Piece::Text(t, _), None) => parts.push(Part::Text(t)),
            (Piece::Text(t, _), Some(p)) => p.push(&t, &mut parts),
            (Piece::End(mut e, _), p) => {
                if let Some(p) = p {
                    p.finish(&mut parts);
                    e.finish = e.finish.with_calls(p.calls());
                }
                end = Some(e);
            }
        }
        for part in parts.drain(..) {
            writer.part(part, &ids, &mut out);
        }
        if let Some(e) = end {
            writer.end(&e, &mut out);
            ended = Some(e);
        }
        out.is_empty() || send(std::mem::take(&mut out))
    })
    .await?;
    Ok(ended)
}

/// The response to a request with one answer: `streamed` with this content
/// type, or whole.
pub(super) async fn respond(
    st: Arc<AppState>,
    job: Job,
    mut writer: impl Writer,
    streamed: Option<&'static str>,
) -> Result<Response, ApiError> {
    let Some(content_type) = streamed else {
        let ended = write(&st, job, &mut writer, |_| true).await?;
        let ended = ended.ok_or_else(|| ApiError::internal("the answer has no end"))?;
        return Ok(Json(writer.whole(&ended)).into_response());
    };
    let (tx, rx) = unbounded_channel::<String>();
    tokio::spawn(async move {
        let sent = write(&st, job, &mut writer, |s| tx.send(s).is_ok()).await;
        if let Err(e) = sent {
            let mut out = String::new();
            writer.error(&e, &mut out);
            let _ = tx.send(out);
        }
    });
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|s| (Ok::<_, Infallible>(s), rx))
    });
    Ok(([(CONTENT_TYPE, content_type)], Body::from_stream(stream)).into_response())
}
