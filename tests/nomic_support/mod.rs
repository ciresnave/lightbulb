// SPDX-License-Identifier: MIT OR Apache-2.0
//! Helpers shared by `tests/nomic_gpu.rs` and `tests/nomic_gpu_served.rs`: the reference fixture, the model directory,
//! and the in-process server arm that samples the card's memory.
#![allow(dead_code)]

use std::path::PathBuf;

use lightbulb::api::openai::nomic_embedder::NomicEmbedder;

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let n = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (n(a) * n(b))
}

#[derive(serde::Deserialize)]
pub struct Row {
    pub text: String,
    pub embedding: Vec<f32>,
}

#[derive(serde::Deserialize)]
pub struct Fixture {
    pub rows: Vec<Row>,
}

pub fn model_dir() -> PathBuf {
    std::env::var_os("NOMIC_EMBED_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\lightbulb-models\nomic-embed-text-v1.5"))
}

/// Text of roughly `n` tokens (counted by the model's own tokenizer, so the number printed is the real one).
pub fn text_of_about(emb: &NomicEmbedder, n: usize) -> String {
    use lightbulb::api::openai::embeddings::Embedder;
    let unit = "the quick brown fox jumps over the lazy dog and then rests by the river. ";
    let per = emb.count_tokens(unit).unwrap();
    format!("search_document: {}", unit.repeat(n / per))
}

// ---- F3 device option: `LIGHTBULB_EMBEDDING_DEVICE` through the real server path --------------------------------

pub mod served {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use axum::body::Body;
    use axum::http::Request;
    use lightbulb::api::embedding_models::EmbeddingDevice;
    use lightbulb::api::fuel_loader::{FuelLoader, StartParams};
    use lightbulb::api::manager::{FreeBytes, ModelManager};
    use lightbulb::api::{ApiConfig, AppState, ModelRegistry};
    use lightbulb::engine::{MemoryAwareConfig, MemoryAwareScheduler};
    use tower::ServiceExt;

    pub fn state(parent: &std::path::Path, device: EmbeddingDevice) -> AppState {
        let models = ModelRegistry::default();
        let mut state = AppState {
            scheduler: Arc::new(std::sync::Mutex::new(MemoryAwareScheduler::new(
                MemoryAwareConfig::default(),
            ))),
            config: ApiConfig {
                models_dir: Some(parent.to_string_lossy().into_owned()),
                embedding_device: device,
                ..ApiConfig::default()
            },
            pg_backend: None,
            manager: None,
            models: models.clone(),
            eos_monitor: Default::default(),
            security_sinks: Vec::new(),
            cache_stats: Arc::new(std::sync::Mutex::new(
                lightbulb::cache::PrefixCacheStats::default(),
            )),
            live_system: lightbulb::api::new_shared_system_metrics(),
            queue_depth: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        };
        let free: FreeBytes = Arc::new(|| u64::MAX);
        state.manager = Some(Arc::new(ModelManager::new(
            models,
            Arc::new(FuelLoader::new(parent, StartParams::from_state(&state))),
            free,
            std::time::Duration::from_secs(30),
        )));
        state
    }

    pub async fn call(
        state: &AppState,
        method: &str,
        uri: &str,
        body: serde_json::Value,
    ) -> (u16, serde_json::Value) {
        let resp = lightbulb::api::openai::routes()
            .with_state(state.clone())
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = resp.status().as_u16();
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 24)
            .await
            .unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or_default())
    }

    fn gpu_used_mib() -> u64 {
        std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().lines().next().and_then(|l| l.trim().parse().ok()))
            .expect("nvidia-smi must report memory.used: this gate measures the GPU")
    }

    /// GPU memory used while `f` runs: (baseline MiB, peak MiB), sampled every 100 ms on another thread.
    pub async fn watched<F: std::future::Future>(f: F) -> (F::Output, u64, u64) {
        let base = gpu_used_mib();
        let peak = Arc::new(AtomicU64::new(base));
        let stop = Arc::new(AtomicBool::new(false));
        let (p, s) = (peak.clone(), stop.clone());
        let t = std::thread::spawn(move || {
            while !s.load(Ordering::Relaxed) {
                p.fetch_max(gpu_used_mib(), Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        });
        let out = f.await;
        stop.store(true, Ordering::Relaxed);
        t.join().unwrap();
        (out, base, peak.load(Ordering::Relaxed))
    }
}

pub fn floats(v: &serde_json::Value) -> Vec<f32> {
    v["data"][0]["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

pub async fn listed_device(state: &lightbulb::api::AppState, name: &str) -> String {
    let (_, v) = served::call(state, "GET", "/v1/models", serde_json::json!({})).await;
    v["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == name)
        .unwrap()["lightbulb_device"]
        .as_str()
        .unwrap()
        .to_string()
}

/// One arm: serve a short and a long input on `device`, check status, label and cosine, and return the GPU memory
/// the requests added (nvidia-smi peak minus baseline).
pub async fn served_arm(
    device: lightbulb::api::embedding_models::EmbeddingDevice,
    parent: &std::path::Path,
    name: &str,
    fx: &Fixture,
    long: &str,
) -> u64 {
    let state = served::state(parent, device);
    let embed = |input: serde_json::Value| {
        served::call(
            &state,
            "POST",
            "/v1/embeddings",
            serde_json::json!({"model": name, "input": input}),
        )
    };
    let ((s_short, v_short, s_long), base, peak) = served::watched(async {
        let (s1, v1) = embed(fx.rows[1].text.clone().into()).await;
        let (s2, _) = embed(long.into()).await;
        (s1, v1, s2)
    })
    .await;
    assert_eq!((s_short, s_long), (200, 200), "{v_short}");
    let c = cosine(&floats(&v_short), &fx.rows[1].embedding);
    let label = listed_device(&state, name).await;
    eprintln!(
        "DEVICE {device:?}: gpu memory base {base} MiB peak {peak} MiB (+{}), listed {label}, cosine {c:.6}",
        peak - base
    );
    assert_eq!(
        label,
        device.label(),
        "/v1/models must report the device the encoder really holds"
    );
    assert!(c >= 0.999, "{device:?}: cosine {c}");
    peak - base
}
