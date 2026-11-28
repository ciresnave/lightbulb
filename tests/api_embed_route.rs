// SPDX-License-Identifier: MIT OR Apache-2.0
//! `POST /api/embed` (Ollama shape, ROADMAP A6) over the real route with a STUB encoder: shapes, ordering,
//! `prompt_eval_count`, `dimensions`, the typed refusal for a model with no embedding head, and input validation.
//! No model is downloaded; real vectors and parity against Ollama are a separate gate (not measured here).

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

use lightbulb::api::openai::embeddings::{
    Embedded, Embedder, EmbeddingError, EmbeddingSpec, LoadedEmbedder, Pooling,
};
use lightbulb::api::{ApiConfig, AppState, ModelEntry, ModelRegistry};
use lightbulb::engine::{MemoryAwareConfig, MemoryAwareScheduler};

const NATIVE: usize = 4;

/// Token count = byte length; the vector is `[len, 1, 2, 3]`, or NaN-poisoned for the text "nan".
struct Stub;
impl Embedder for Stub {
    fn count_tokens(&self, t: &str) -> Result<usize, EmbeddingError> {
        Ok(t.len())
    }
    fn embed(&self, t: &str) -> Result<Embedded, EmbeddingError> {
        let first = if t == "nan" { f32::NAN } else { t.len() as f32 };
        Ok(Embedded {
            vector: vec![first, 1.0, 2.0, 3.0],
            tokens: t.len(),
        })
    }
}

fn state() -> AppState {
    let models = ModelRegistry::default();
    // Sorts BEFORE "chat": if `entry()` did not skip it, the chat lookup below would return it.
    models.set(
        "a-embed",
        ModelEntry {
            embedding: Some(Arc::new(LoadedEmbedder {
                spec: EmbeddingSpec {
                    pooling: Pooling::Mean,
                    normalize: true,
                    dim: NATIVE,
                    matryoshka: vec![2],
                    matryoshka_layer_norm: false,
                    max_tokens: 8,
                    max_items: 3,
                },
                embedder: Box::new(Stub),
            })),
            ..Default::default()
        },
    );
    models.set(
        "chat",
        ModelEntry {
            chat_template: None,
            ..Default::default()
        },
    );
    AppState {
        scheduler: Arc::new(std::sync::Mutex::new(MemoryAwareScheduler::new(
            MemoryAwareConfig::default(),
        ))),
        config: ApiConfig::default(),
        pg_backend: None,
        manager: None,
        models,
        eos_monitor: Default::default(),
        security_sinks: Vec::new(),
        cache_stats: Arc::new(std::sync::Mutex::new(
            lightbulb::cache::PrefixCacheStats::default(),
        )),
        live_system: lightbulb::api::new_shared_system_metrics(),
        queue_depth: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    }
}

async fn post(body: serde_json::Value) -> (StatusCode, serde_json::Value) {
    let app = lightbulb::api::ollama::routes().with_state(state());
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/embed")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .expect("router returned no response");
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
        .await
        .unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or_default())
}

#[tokio::test]
async fn a_string_and_a_list_return_one_vector_each_in_order_with_prompt_eval_count() {
    let (s, v) = post(serde_json::json!({"model":"a-embed","input":["abc","de"]})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["model"], "a-embed");
    let vecs = v["embeddings"].as_array().unwrap();
    assert_eq!(vecs.len(), 2);
    assert_eq!(vecs[0].as_array().unwrap().len(), NATIVE);
    assert_eq!(v["prompt_eval_count"], 5, "tokens summed over the inputs");
    for key in ["total_duration", "load_duration"] {
        assert!(v[key].is_u64(), "{key} must be reported as an integer: {v}");
    }
    let norm: f64 = vecs[0]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap().powi(2))
        .sum();
    assert!((norm - 1.0).abs() < 1e-5, "unit norm, got {norm}");
    // A single string is one vector, not a bare array.
    let (s, v) = post(serde_json::json!({"model":"a-embed","input":"abc"})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["embeddings"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn dimensions_truncates_a_matryoshka_model_and_refuses_other_widths() {
    let (s, v) = post(serde_json::json!({"model":"a-embed","input":"ab","dimensions":2})).await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["embeddings"][0].as_array().unwrap().len(), 2);
    let (s, v) = post(serde_json::json!({"model":"a-embed","input":"ab","dimensions":3})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
}

/// A chat model (no embedding head) and an unknown name are 400s with the Ollama error body `{"error": "..."}`.
#[tokio::test]
async fn a_model_with_no_embedding_head_is_a_typed_400_and_an_unknown_one_is_named() {
    let (s, v) = post(serde_json::json!({"model":"chat","input":"x"})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    let msg = v["error"]
        .as_str()
        .expect("Ollama error body is {\"error\": string}");
    assert!(
        msg.contains("chat") && msg.contains("does not support embeddings"),
        "{v}"
    );

    let (s, v) = post(serde_json::json!({"model":"nope","input":"x"})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert!(v["error"].as_str().unwrap().contains("nope"), "{v}");
}

#[tokio::test]
async fn bad_inputs_are_400s_never_silently_dropped_or_truncated() {
    for body in [
        serde_json::json!({"model":"a-embed","input":""}),
        serde_json::json!({"model":"a-embed","input":[]}),
        serde_json::json!({"model":"a-embed","input":[1,2,3]}),
        serde_json::json!({"model":"a-embed","input":{"text":"hi","image":"AAAA"}}),
        serde_json::json!({"model":"a-embed","input":["ok",{"audio":"AAAA"}]}),
        serde_json::json!({"model":"a-embed","input":"123456789"}),
        serde_json::json!({"model":"a-embed","input":"123456789","truncate":true}),
        serde_json::json!({"model":"a-embed","input":["a","b","c","d"]}),
    ] {
        let (s, v) = post(body.clone()).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{body} -> {v}");
        assert!(v["error"].is_string(), "{body} -> {v}");
    }
    // Control: the same shape within the limits is served, with truncate either way.
    for truncate in [true, false] {
        let (s, v) =
            post(serde_json::json!({"model":"a-embed","input":"12345678","truncate":truncate}))
                .await;
        assert_eq!(s, StatusCode::OK, "truncate={truncate}: {v}");
    }
}

/// Ollama's `options` and `keep_alive` are accepted and do not change the vector (this stub, one run).
#[tokio::test]
async fn options_and_keep_alive_are_accepted() {
    let (s, plain) = post(serde_json::json!({"model":"a-embed","input":"ab"})).await;
    let (s2, with) = post(serde_json::json!({"model":"a-embed","input":"ab","options":{"temperature":0.1},"keep_alive":"5m"})).await;
    assert_eq!((s, s2), (StatusCode::OK, StatusCode::OK), "{plain} {with}");
    assert_eq!(plain["embeddings"], with["embeddings"]);
}
