// SPDX-License-Identifier: MIT OR Apache-2.0
//! Ollama-native routes (ROADMAP A6, `docs/A6-EMBEDDINGS-ROUTES-DESIGN.md`). Slice 1: `POST /api/embed`.
//!
//! A thin shape adapter over the same embedding core as `/v1/embeddings` ([`crate::api::openai::embeddings`]):
//! one tokenizer/forward/pool/normalise path, two request and response shapes. The shape follows Ollama's
//! `docs/api.md` "Generate Embeddings" (read 2026-11-28); what the docs do not say is NOT guessed here (see the
//! design note section 6): error-body wording, the duration unit's documentation, normalisation of real Ollama.

use std::sync::Arc;
use std::time::Instant;

use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::post,
};
use serde::{Deserialize, Serialize};

use crate::api::AppState;
use crate::api::manager::Lease;
use crate::api::openai::embeddings::{
    EmbeddingError, EmbeddingInput, EmbeddingRequest, EmbeddingResponse, EmbeddingValue, ErrorKind,
    LoadedEmbedder, build_response, validate,
};
use crate::api::openai::embeddings_route::{Lookup, lookup};

/// Ollama-shaped routes. Mounted with the OpenAI-compatible API (same switch, same authentication).
pub fn routes() -> Router<AppState> {
    Router::new().route("/api/embed", post(embed))
}

/// `POST /api/embed` body. `options` and `keep_alive` are accepted (clients send them); neither changes an embedding
/// here, and `keep_alive` is not yet mapped to the model lease.
#[derive(Debug, Deserialize)]
pub struct EmbedRequest {
    /// Name of the embedding model.
    pub model: String,
    /// A string or a list of strings to embed.
    pub input: serde_json::Value,
    /// Ollama's truncation switch. This server does not truncate: over-length input is refused
    /// either way.
    #[serde(default)]
    pub truncate: Option<bool>,
    /// Requested embedding length.
    #[serde(default)]
    pub dimensions: Option<usize>,
    #[serde(default)]
    #[allow(
        dead_code,
        reason = "accepted so Ollama clients that send it are not refused; it does not change an embedding here"
    )]
    /// Accepted and ignored.
    pub options: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(
        dead_code,
        reason = "accepted so Ollama clients that send it are not refused; it does not change an embedding here"
    )]
    /// Accepted and ignored.
    pub keep_alive: Option<serde_json::Value>,
}

/// `POST /api/embed` response.
#[derive(Debug, Serialize)]
pub struct EmbedResponse {
    /// Name of the model that produced the embeddings.
    pub model: String,
    /// One vector per input, in input order.
    pub embeddings: Vec<Vec<f32>>,
    /// Nanoseconds for the whole call.
    pub total_duration: u64,
    /// Nanoseconds spent resolving the model, including loading it when it was not resident.
    pub load_duration: u64,
    /// Input tokens summed over the inputs, including special tokens.
    pub prompt_eval_count: usize,
}

/// Ollama's error body: `{"error": "<message>"}`.
fn ollama_error(status: StatusCode, message: impl Into<String>) -> Response {
    (status, Json(serde_json::json!({ "error": message.into() }))).into_response()
}

fn bad(message: impl Into<String>) -> Response {
    ollama_error(StatusCode::BAD_REQUEST, message)
}

/// The texts of `input`: a string or a list of strings. A media object (`image`/`audio`/`video`, which Ollama's
/// docs allow for models that take them) and any other element is refused by name, never dropped.
fn texts_of(input: &serde_json::Value) -> Result<Vec<String>, String> {
    use serde_json::Value;
    let element = |at: Option<usize>, v: &Value| -> Result<String, String> {
        let place = at.map_or_else(|| "input".to_string(), |i| format!("input[{i}]"));
        match v {
            Value::String(s) => Ok(s.clone()),
            Value::Object(_) => Err(format!(
                "{place} is an object: media inputs (image, audio) are not supported by this server"
            )),
            other => Err(format!(
                "{place} must be a string, got {}",
                json_kind(other)
            )),
        }
    };
    match input {
        Value::Array(items) if items.is_empty() => Err("input is an empty list".into()),
        Value::Array(items) => items
            .iter()
            .enumerate()
            .map(|(i, v)| element(Some(i), v))
            .collect(),
        single => element(None, single).map(|s| vec![s]),
    }
}

fn json_kind(v: &serde_json::Value) -> &'static str {
    match v {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "a boolean",
        serde_json::Value::Number(_) => "a number",
        serde_json::Value::String(_) => "a string",
        serde_json::Value::Array(_) => "an array",
        serde_json::Value::Object(_) => "an object",
    }
}

/// An embedding failure as an Ollama response. Over-length input is a 400 whatever `truncate` says (the encoder cannot
/// truncate yet), and the message says so when the caller left truncation on.
fn from_embedding_error(e: EmbeddingError, truncate: bool) -> Response {
    let status = match e.kind {
        ErrorKind::Invalid => StatusCode::BAD_REQUEST,
        ErrorKind::Internal => StatusCode::INTERNAL_SERVER_ERROR,
    };
    let mut message = e.message;
    if truncate && e.param == "input" && message.contains("over the limit") {
        message.push_str(
            " (this server does not truncate yet: truncate=true cannot shorten it; send a shorter input)",
        );
    }
    ollama_error(status, message)
}

fn nanos_since(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// The encoder for `model` and the lease that pins it, or the response to send instead. A chat model (no embedding
/// head) and an unknown name are 400s that name the model.
async fn resolve(
    state: &AppState,
    model: &str,
) -> Result<(Arc<LoadedEmbedder>, Option<Lease>), Box<Response>> {
    lookup(state, model).await.map_err(|e| match e {
        Lookup::Rejected(response) => response,
        Lookup::NotLoaded => Box::new(bad(format!("model \"{model}\" is not loaded"))),
        Lookup::NotEmbedding => Box::new(bad(format!(
            "model \"{model}\" does not support embeddings: it has no embedding head"
        ))),
    })
}

/// Validate and run the shared core off the async runtime (a forward pass is blocking CPU/GPU work).
async fn run_core(
    loaded: Arc<LoadedEmbedder>,
    request: EmbeddingRequest,
    truncate: bool,
) -> Result<EmbeddingResponse, Box<Response>> {
    let name = request.model.clone();
    let done = tokio::task::spawn_blocking(move || {
        let v = validate(&request, &loaded.spec)?;
        build_response(&name, &v, &loaded.spec, loaded.embedder.as_ref())
    })
    .await;
    match done {
        Ok(Ok(response)) => Ok(response),
        Ok(Err(e)) => Err(Box::new(from_embedding_error(e, truncate))),
        Err(join) => Err(Box::new(ollama_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("the embedding task failed: {join}"),
        ))),
    }
}

/// The core's OpenAI-shaped response as Ollama's `/api/embed` body (float vectors; the core is asked for floats).
fn embed_response(
    response: EmbeddingResponse,
    load_duration: u64,
    started: Instant,
) -> EmbedResponse {
    let embeddings = response
        .data
        .into_iter()
        .map(|o| match o.embedding {
            EmbeddingValue::Float(v) => v,
            EmbeddingValue::Base64(_) => Vec::new(),
        })
        .collect();
    EmbedResponse {
        model: response.model,
        embeddings,
        total_duration: nanos_since(started),
        load_duration,
        prompt_eval_count: response.usage.prompt_tokens,
    }
}

async fn embed(State(state): State<AppState>, Json(req): Json<EmbedRequest>) -> Response {
    let started = Instant::now();
    let texts = match texts_of(&req.input) {
        Ok(t) => t,
        Err(m) => return bad(m),
    };
    let (loaded, _lease) = match resolve(&state, &req.model).await {
        Ok(found) => found,
        Err(response) => return *response,
    };
    let load_duration = nanos_since(started);
    let core_request = EmbeddingRequest {
        model: req.model,
        input: EmbeddingInput::Many(texts),
        encoding_format: None,
        dimensions: req.dimensions,
        user: None,
    };
    match run_core(loaded, core_request, req.truncate.unwrap_or(true)).await {
        Ok(response) => Json(embed_response(response, load_duration, started)).into_response(),
        Err(response) => *response,
    }
}
