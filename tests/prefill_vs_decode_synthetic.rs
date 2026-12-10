// SPDX-License-Identifier: MIT OR Apache-2.0
//! A prefill of N tokens and a prefill of fewer tokens followed by decode steps must predict the
//! same next token (ROADMAP C1): the CI-run twin of `c1_prefill_vs_decode.rs`, which needs a GGUF
//! checkpoint.
//!
//! A decode step reads the KV cache and a single-pass prefill does not, so a cache that is written
//! or read wrongly makes the two disagree. The checkpoint has random weights, so every prediction
//! depends on the tokens before it.

mod support;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use lightbulb::api::{ApiConfig, AppState};
use lightbulb::engine::{MemoryAwareConfig, MemoryAwareScheduler};
use lightbulb::model_fuel::model_runner::ModelRunner;
use tower::ServiceExt;

/// 12 prompt tokens and 10 generated ones, so the sequence crosses the 16-slot KV block boundary.
const PROMPT: &str = "tok5 tok9 tok13 tok21 tok34 tok55 tok89 tok8 tok3 tok2 tok44 tok61";
const GENERATED: usize = 10;

fn app(model: &std::path::Path) -> axum::Router {
    let scheduler = std::sync::Arc::new(std::sync::Mutex::new(MemoryAwareScheduler::new(
        MemoryAwareConfig::default(),
    )));
    let (tx, ctrl_tx) = ModelRunner::start(
        model,
        1,
        512,
        Some("f32".to_string()),
        8,
        std::sync::Arc::new(std::sync::Mutex::new(
            lightbulb::cache::PrefixCacheStats::default(),
        )),
        scheduler.clone(),
    )
    .expect("starting the runner");
    let state = AppState {
        scheduler,
        config: ApiConfig::default(),
        pg_backend: None,
        manager: None,
        models: lightbulb::api::ModelRegistry::single(
            "lightbulb-default",
            lightbulb::api::ModelEntry {
                inference_tx: Some(tx),
                cache_control: Some(ctrl_tx),
                chat_template: None,
                ..Default::default()
            },
        ),
        eos_monitor: Default::default(),
        security_sinks: Vec::new(),
        cache_stats: Default::default(),
        live_system: lightbulb::api::new_shared_system_metrics(),
        queue_depth: Default::default(),
    };
    lightbulb::api::openai::routes().with_state(state)
}

/// Greedy completion of `prompt`: the generated words and the prompt token count.
async fn complete(app: &axum::Router, prompt: &str, max_tokens: usize) -> (Vec<String>, u64) {
    let body = serde_json::json!({
        "model": "lightbulb-default",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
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
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let text = v["choices"][0]["text"].as_str().expect("no text");
    eprintln!("{max_tokens} after {prompt:?}: {text:?}");
    (
        text.split_whitespace().map(str::to_string).collect(),
        v["usage"]["prompt_tokens"].as_u64().expect("no usage"),
    )
}

#[tokio::test]
async fn a_longer_prefill_predicts_what_the_decode_steps_predicted() {
    let model = tempfile::tempdir().expect("tempdir");
    support::write_synthetic_checkpoint(model.path(), &support::SyntheticArchitecture::default())
        .expect("writing the synthetic checkpoint");
    let app = app(model.path());

    let prompt_len = PROMPT.split_whitespace().count() as u64;
    let (decoded, n) = complete(&app, PROMPT, GENERATED).await;
    assert_eq!(n, prompt_len, "each word must be one token");
    assert_eq!(decoded.len(), GENERATED, "{decoded:?}");
    // Without this, a model that repeats one token would pass whatever the cache held.
    assert!(
        decoded.iter().any(|w| w != &decoded[0]),
        "the output does not vary: {decoded:?}"
    );

    // Feed the first k generated tokens back as prompt: the prefill must then predict token k+1.
    // Each on a fresh runner, so no prompt can reuse KV blocks an earlier request wrote.
    for k in 1..GENERATED {
        let prompt = format!("{PROMPT} {}", decoded[..k].join(" "));
        let (next, n) = complete(&self::app(model.path()), &prompt, 1).await;
        assert_eq!(n, prompt_len + k as u64, "precondition: k tokens appended");
        assert_eq!(next, decoded[k..=k], "after {k} generated tokens");
    }
}
