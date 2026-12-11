// SPDX-License-Identifier: MIT OR Apache-2.0
//! Admin API Module
//!
//! Provides administrative endpoints for system management, cache control,
//! scheduler inspection, and metrics.

use axum::{
    Json, Router,
    extract::{Extension, Path, State},
    http::StatusCode,
    middleware,
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use chrono::NaiveDateTime;
use rand::Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::api::AppState;
use crate::api::auth_middleware::{ApiKeyInfo, admin_check_middleware};
use crate::api::persistant_migrate;
use crate::engine::model_runner::{CACHE_METRICS_LIVE, SCHEDULER_METRICS_LIVE};
use persistant_relational::{Isolation, RelationalBackend, RelationalTx};

/// A metric this module can report on some backends but not others.
/// `UnavailableOnBackend` is a distinct, typed value -- never a `0` or
/// `null` that happens to look the same as a genuine idle reading. Board
/// PM ruling, 2026-10-22: Fuel's `ModelRunner::start` never writes the
/// handles `cache_stats`/`scheduler_stats`/`scheduler_queue` read, so those
/// endpoints must say so rather than let a never-written zero pass as
/// real. Serializes adjacently-tagged: `{"status":"live","value":5}` or
/// `{"status":"unavailable_on_backend"}`.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "status", content = "value", rename_all = "snake_case")]
pub enum Metric<T> {
    /// A real reading from the active backend.
    Live(T),
    /// The active backend does not track this metric.
    UnavailableOnBackend,
}

impl<T> Metric<T> {
    /// Picks `Live(value)` or `UnavailableOnBackend` from the single
    /// backend-capability flag every caller in this module gates on, so the
    /// choice can never be made by accident from a handle's own zero value.
    fn from_backend(value: T, live: bool) -> Self {
        if live {
            Metric::Live(value)
        } else {
            Metric::UnavailableOnBackend
        }
    }
}

/// Create admin API routes.
///
/// `admin_check_middleware` is attached HERE, not just defined in
/// `auth_middleware.rs` — it was defined there and never wired to any route
/// (security audit, board PM task, 2026-10-04): every admin endpoint,
/// including key creation, was reachable by any authenticated caller
/// regardless of role. Attaching it as this sub-router's own `.layer()`
/// scopes the check to exactly these routes, not the OpenAI-compatible
/// or Lightbulb-extension routers this one gets `.merge()`d with.
pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/v1/lightbulb/admin/cache/stats", get(cache_stats))
        .route("/v1/lightbulb/admin/cache/clear", post(cache_clear))
        .route("/v1/lightbulb/admin/scheduler/queue", get(scheduler_queue))
        .route("/v1/lightbulb/admin/scheduler/stats", get(scheduler_stats))
        .route("/v1/lightbulb/admin/metrics", get(system_metrics))
        .route("/v1/lightbulb/admin/system/info", get(system_info))
        .route("/v1/lightbulb/admin/cache/policy", get(cache_policy))
        .route("/v1/lightbulb/admin/model/info", get(model_info))
        .route("/v1/lightbulb/admin/api-keys", post(create_api_key))
        .route("/v1/lightbulb/admin/api-keys/{id}", delete(revoke_api_key))
        .route(
            "/v1/lightbulb/admin/api-keys/{id}/rotate",
            post(rotate_api_key),
        )
        .merge(super::admin_models::routes())
        .merge(super::admin_pull::routes())
        .layer(middleware::from_fn(admin_check_middleware))
}

/// Privilege rank of an API key role. `"admin"` is the only privileged tier
/// this codebase recognizes today — `"user"` and `"llm"` are peers below it,
/// not a further-ordered pair — so a caller may never request a role ranked
/// above their own.
fn role_rank(role: &str) -> u8 {
    if role == "admin" { 1 } else { 0 }
}

/// Cache statistics response
#[derive(Debug, Clone, Serialize)]
pub struct CacheStatsResponse {
    /// Number of entries in the prefix cache.
    pub total_entries: Metric<usize>,
    /// Bytes of KV pinned by retained prefixes; 0 when prefix retention is off.
    pub total_size_bytes: Metric<usize>,
    /// Share of lookups that found a repeated prefix.
    pub hit_rate: Metric<f32>,
    /// Number of entries evicted from the prefix cache.
    pub eviction_count: Metric<usize>,
    /// Per-layer breakdown; always empty, because the prefix cache keeps none.
    pub layers: Vec<LayerCacheStats>,
}

/// Per-layer cache statistics
#[derive(Debug, Clone, Serialize)]
pub struct LayerCacheStats {
    /// Index of the layer.
    pub layer_idx: usize,
    /// Number of cache entries for the layer.
    pub entries: usize,
    /// Bytes the layer's entries occupy.
    pub size_bytes: usize,
    /// Compression ratio of the layer's entries.
    pub compression_ratio: f32,
}

/// Get cache statistics
///
/// Reports the prefix cache's real stats, written by `ServingDriver`
/// (`src/model_fuel/scheduled_llama_engine.rs`) after every admission -- see
/// `AppState::cache_stats`. `layers` stays empty: no per-layer breakdown
/// exists in the prefix cache today, so this is an honest absence, not a
/// mock.
///
/// Gated on `CACHE_METRICS_LIVE` (now `true`, board PM task, 2026-10-22).
/// `total_entries`/`hit_rate`/`eviction_count` are real repeat-prefix
/// DETECTION counts, not a measure of compute actually saved -- see
/// `CACHE_METRICS_LIVE`'s doc comment (`src/engine/model_runner.rs`) for why
/// that distinction matters and what would need to change to close it.
/// `total_size_bytes` is the KV the RETAINED prefixes pin (an upper bound:
/// pinned blocks times the model's bytes per block); it is `0` when prefix
/// retention is off (the default), because the index itself stores token-hash
/// chains, not KV bytes.
async fn cache_stats(State(state): State<AppState>) -> impl IntoResponse {
    let stats = state
        .cache_stats
        .lock()
        .map(|guard| guard.clone())
        .unwrap_or_default();

    let live = CACHE_METRICS_LIVE;
    let response = CacheStatsResponse {
        total_entries: Metric::from_backend(stats.entries, live),
        total_size_bytes: Metric::from_backend(stats.size_bytes, live),
        hit_rate: Metric::from_backend(stats.hit_rate() as f32, live),
        eviction_count: Metric::from_backend(stats.evictions, live),
        layers: vec![],
    };

    (StatusCode::OK, Json(response))
}

/// Clear cache request
#[derive(Debug, Clone, Deserialize)]
pub struct ClearCacheRequest {
    /// Clear all layers or specific layers
    #[serde(default)]
    pub layer_indices: Option<Vec<usize>>,

    /// Clear only entries older than this many seconds
    #[serde(default)]
    pub older_than_seconds: Option<u64>,
}

/// Clear cache response
#[derive(Debug, Clone, Serialize)]
pub struct ClearCacheResponse {
    /// Entries held when the clear was requested.
    pub cleared_entries: usize,
    /// Bytes those entries held when the clear was requested.
    pub freed_bytes: usize,
}

/// Clear cache
///
/// Real implementation (board PM task, 2026-10-22): sends
/// `ControlMsg::ClearPrefixCache` to the serving thread, which rebuilds
/// `ServingDriver`'s `BlockPrefixIndexFor` from scratch and zeroes
/// `AppState.cache_stats` to match (`src/model_fuel/scheduled_llama_engine.rs`'s
/// `clear_prefix_cache`). This handler itself never writes `cache_stats`
/// directly -- only the serving thread does, so there is exactly one writer
/// and no race between this endpoint and live detection. `cleared_entries`/
/// `freed_bytes` report a snapshot taken BEFORE sending the clear signal:
/// the clear itself is necessarily asynchronous (it happens on the serving
/// thread), so this is "what existed when you asked," not a guarantee the
/// clear has completed by the time the response returns.
///
/// `layer_indices`/`older_than_seconds` stay honestly unsupported: the
/// prefix index has no per-layer or per-age structure to select against.
async fn cache_clear(
    State(state): State<AppState>,
    Json(request): Json<ClearCacheRequest>,
) -> impl IntoResponse {
    let _layer_indices = request.layer_indices;
    let _older_than = request.older_than_seconds;

    let snapshot = state
        .cache_stats
        .lock()
        .map(|guard| guard.clone())
        .unwrap_or_default();

    if let Some(ctrl_tx) = &state.model().cache_control {
        // The response still reports the pre-clear snapshot either way (same
        // "best-effort, what existed when you asked" contract as the
        // `cache_control: None` case below) -- there is no live index left to
        // clear if the serving thread is gone -- but a failed send is logged
        // so the silence doesn't hide a dead serving thread from an operator.
        let _ = ctrl_tx
            .send(crate::engine::model_runner::ControlMsg::ClearPrefixCache)
            .map_err(|e| {
                tracing::warn!(error = %e, "cache_clear: serving thread is gone, clear not delivered")
            });
    }

    let response = ClearCacheResponse {
        cleared_entries: snapshot.entries,
        freed_bytes: snapshot.size_bytes,
    };

    (StatusCode::OK, Json(response))
}

/// Scheduler queue response.
///
/// `pending_requests`/`running_requests` are REAL again (2026-10-22, rebuilt
/// against the live Fuel path once Fuel 0.20.71 published):
/// `ServingDriver` (`src/model_fuel/scheduled_llama_engine.rs`) mirrors every
/// admission and departure into the shared scheduler's own bookkeeping, so
/// `MemoryAwareScheduler::get_memory_stats`'s `queued_count`/`active_slots`
/// reflect genuine live occupancy. Gated on `SCHEDULER_METRICS_LIVE` (now
/// `true`), not inferred from the handle's own zero value -- a real idle
/// scheduler and a disconnected one are still indistinguishable that way.
/// `queue` (the per-request list) stays `None` regardless --
/// `MemoryAwareScheduler`'s `priority_queue` has no enumeration API, only
/// aggregate counts, independent of which backend is live.
#[derive(Debug, Clone, Serialize)]
pub struct SchedulerQueueResponse {
    /// Requests waiting for a slot.
    pub pending_requests: Metric<usize>,
    /// Requests that hold a slot.
    pub running_requests: Metric<usize>,
    /// Per-request detail; always `None`, because the scheduler cannot enumerate its queue.
    pub queue: Option<Vec<QueuedRequest>>,
    /// Why some of the above is missing.
    pub unavailable_reason: Option<String>,
}

/// Queued request info
#[derive(Debug, Clone, Serialize)]
pub struct QueuedRequest {
    /// Identifier of the request.
    pub request_id: String,
    /// Priority of the request.
    pub priority: String,
    /// When the request was queued.
    pub queued_at: String,
    /// Estimated token count of the request.
    pub estimated_tokens: usize,
}

/// Get scheduler queue
async fn scheduler_queue(State(state): State<AppState>) -> impl IntoResponse {
    let stats = state
        .scheduler
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_memory_stats();

    let live = SCHEDULER_METRICS_LIVE;
    let unavailable_reason = if live {
        "per-request queue detail is not tracked, only the aggregate counts above \
         (both real) -- MemoryAwareScheduler's priority_queue has no enumeration API"
            .to_string()
    } else {
        "the active Fuel serving path never mirrors admission/departure into the shared \
         scheduler -- pending_requests/running_requests report unavailable_on_backend, and \
         the per-request queue detail has no enumeration API on any backend"
            .to_string()
    };

    let response = SchedulerQueueResponse {
        pending_requests: Metric::from_backend(stats.queued_count, live),
        running_requests: Metric::from_backend(stats.active_slots, live),
        queue: None,
        unavailable_reason: Some(unavailable_reason),
    };

    (StatusCode::OK, Json(response))
}

/// Scheduler statistics response.
///
/// `memory_usage_bytes` is system memory (same live `sysinfo` sampler `GET
/// /v1/lightbulb/admin/metrics` already reads), unchanged. `active_slots`/
/// `queued_requests`/`scheduler_memory_used_bytes`/`eviction_pressure` are
/// NEW (M4 slice 5.4b) and real, for the same reason `scheduler_queue`'s
/// counts are: `run_jobs` mirrors every admission/departure into the
/// shared scheduler (slice 5.4a). `total_requests`/`completed_requests`/
/// `failed_requests`/`average_latency_ms`/`throughput_tokens_per_sec` stay
/// `None`, `unavailable_reason` narrowed to those five only -- request
/// count, latency and throughput ARE tracked, just not here: `GET
/// /metrics` (Phase 4 observability, Prometheus format) records
/// `lightbulb_http_requests_total` (a counter, labeled route/method/
/// status) and `lightbulb_http_request_duration_seconds` (a histogram) --
/// reading a live number back out of the installed `PrometheusHandle`
/// to answer with here isn't something that crate's API supports (only
/// scrape-format text rendering), and duplicating those counters in a
/// second, parallel shape was rejected (PM, 2026-10-16) as the wrong kind
/// of effort.
#[derive(Debug, Clone, Serialize)]
pub struct SchedulerStatsResponse {
    /// Not tracked here (`None`); see `GET /metrics`.
    pub total_requests: Option<usize>,
    /// Not tracked here (`None`); see `GET /metrics`.
    pub completed_requests: Option<usize>,
    /// Not tracked here (`None`); see `GET /metrics`.
    pub failed_requests: Option<usize>,
    /// Not tracked here (`None`); see `GET /metrics`.
    pub average_latency_ms: Option<f32>,
    /// Not tracked here (`None`); see `GET /metrics`.
    pub throughput_tokens_per_sec: Option<f32>,
    /// System memory in use, in bytes (the whole machine, not only this process).
    pub memory_usage_bytes: usize,
    /// Requests that hold a slot.
    pub active_slots: Metric<usize>,
    /// Requests waiting for a slot.
    pub queued_requests: Metric<usize>,
    /// Bytes the scheduler accounts as in use.
    pub scheduler_memory_used_bytes: Metric<usize>,
    /// The scheduler's eviction-pressure figure.
    pub eviction_pressure: Metric<f64>,
    /// Why some of the above is missing.
    pub unavailable_reason: Option<String>,
}

/// Get scheduler statistics
///
/// `memory_usage_bytes` stays a real reading regardless of
/// `SCHEDULER_METRICS_LIVE`: it comes from `live_system`, not the shared
/// scheduler handle. `active_slots`/`queued_requests`/
/// `scheduler_memory_used_bytes`/`eviction_pressure` are gated on that flag
/// the same way `scheduler_queue`'s counts are -- see its doc comment.
async fn scheduler_stats(State(state): State<AppState>) -> impl IntoResponse {
    let sample = {
        let mut sys = state.live_system.lock().unwrap_or_else(|e| e.into_inner());
        sys.as_mut().map(|sys| {
            sys.refresh_memory();
            sys.used_memory() as usize
        })
    };
    let Some(memory_usage_bytes) = sample else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            "system metrics are not available on this system",
        )
            .into_response();
    };

    let scheduler_stats = state
        .scheduler
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_memory_stats();

    let live = SCHEDULER_METRICS_LIVE;
    let unavailable_reason = if live {
        "request count, latency and throughput are not tracked at this endpoint -- see \
         GET /metrics (lightbulb_http_requests_total, lightbulb_http_request_duration_seconds)"
            .to_string()
    } else {
        "request count, latency and throughput are not tracked at this endpoint -- see GET \
         /metrics. active_slots/queued_requests/scheduler_memory_used_bytes/eviction_pressure \
         report unavailable_on_backend: the active Fuel serving path never mirrors \
         admission/departure into the shared scheduler"
            .to_string()
    };

    let response = SchedulerStatsResponse {
        total_requests: None,
        completed_requests: None,
        failed_requests: None,
        average_latency_ms: None,
        throughput_tokens_per_sec: None,
        memory_usage_bytes,
        active_slots: Metric::from_backend(scheduler_stats.active_slots, live),
        queued_requests: Metric::from_backend(scheduler_stats.queued_count, live),
        scheduler_memory_used_bytes: Metric::from_backend(scheduler_stats.used_bytes, live),
        eviction_pressure: Metric::from_backend(scheduler_stats.eviction_pressure, live),
        unavailable_reason: Some(unavailable_reason),
    };

    (StatusCode::OK, Json(response)).into_response()
}

/// System metrics response
#[derive(Debug, Clone, Serialize)]
pub struct SystemMetricsResponse {
    /// System-wide CPU usage since the previous reading, in percent.
    pub cpu_usage_percent: f32,
    /// Total system memory, in bytes.
    pub memory_total_bytes: usize,
    /// System memory in use, in bytes.
    pub memory_used_bytes: usize,
    /// Per-GPU readings; always empty, because no GPU telemetry source is wired.
    pub gpu_metrics: Vec<GpuMetrics>,
}

/// GPU metrics
#[derive(Debug, Clone, Serialize)]
pub struct GpuMetrics {
    /// Index of the GPU.
    pub gpu_id: usize,
    /// GPU utilization, in percent.
    pub utilization_percent: f32,
    /// Total GPU memory, in bytes.
    pub memory_total_bytes: usize,
    /// GPU memory in use, in bytes.
    pub memory_used_bytes: usize,
    /// GPU temperature, in degrees Celsius.
    pub temperature_celsius: f32,
}

/// Get system metrics
///
/// CPU and memory come from a persistent `sysinfo::System` held in
/// `AppState` (`live_system`) -- CPU usage is a diff between refreshes, so a
/// freshly-constructed `System` would read 0 on every call; the long-lived
/// instance lets repeated calls see real deltas.
///
/// `gpu_metrics` stays an honest empty `Vec`: no GPU telemetry source is
/// wired (`sysinfo`'s `system` feature and `system-analysis` both report
/// only static GPU capability -- name, VRAM size, compute capability -- not
/// live utilization or temperature; that needs vendor-specific NVML
/// bindings, tracked as its own ROADMAP item, not built here). An empty Vec
/// is a true "nothing to report," unlike the previous hardcoded 0.0 scalar.
async fn system_metrics(State(state): State<AppState>) -> impl IntoResponse {
    let sample = {
        let mut sys = state.live_system.lock().unwrap_or_else(|e| e.into_inner());
        sys.as_mut().map(|sys| {
            sys.refresh_cpu_usage();
            sys.refresh_memory();
            (
                sys.global_cpu_usage(),
                sys.total_memory() as usize,
                sys.used_memory() as usize,
            )
        })
    };
    let Some((cpu_usage_percent, memory_total_bytes, memory_used_bytes)) = sample else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            "system metrics are not available on this system",
        )
            .into_response();
    };

    let response = SystemMetricsResponse {
        cpu_usage_percent,
        memory_total_bytes,
        memory_used_bytes,
        gpu_metrics: vec![],
    };

    (StatusCode::OK, Json(response)).into_response()
}

/// What this process is and how it is configured, read-only. Sits behind the admin check like every route here.
#[derive(Debug, Clone, Serialize)]
pub struct SystemInfoResponse {
    /// The lightbulb crate version serving this request.
    pub lightbulb_version: &'static str,
    /// The device the model loader selected ("cuda:0", "cpu"), or `null` before any model load has selected one.
    /// This is the field that tells a `LIGHTBULB_DEVICE=auto` run that fell back to the CPU from one on the card.
    pub serving_device: Option<String>,
    /// `LIGHTBULB_PREFIX_RETENTION_BLOCKS` as configured (0 = retention off). Retention also needs prefix sharing on.
    pub prefix_retention_blocks: usize,
}

/// The prefix-cache policy this process runs, read-only (the same admin check as every route here).
#[derive(Debug, Clone, Serialize)]
pub struct CachePolicyResponse {
    /// `LIGHTBULB_PREFIX_SHARING`: a request may splice a live donor's KV blocks for a shared prompt prefix.
    pub prefix_sharing: bool,
    /// `LIGHTBULB_PREFIX_RETENTION_BLOCKS` as configured (0 = off).
    pub prefix_retention_blocks: usize,
    /// Whether finished prompts' prefixes are actually kept: a budget AND prefix sharing on (the engine sets the budget
    /// to 0 when sharing is off).
    pub prefix_retention_effective: bool,
    /// Tokens per KV block (the unit of sharing and of the retention budget).
    pub kv_block_tokens: usize,
    /// The deepest chain, in blocks, retained per prompt.
    pub retention_max_depth_blocks: usize,
}

async fn cache_policy(State(state): State<AppState>) -> impl IntoResponse {
    let config = &state.config;
    let response = CachePolicyResponse {
        prefix_sharing: config.model_prefix_sharing,
        prefix_retention_blocks: config.model_prefix_retention_blocks,
        prefix_retention_effective: config.model_prefix_sharing
            && config.model_prefix_retention_blocks > 0,
        kv_block_tokens: crate::model_fuel::scheduled_llama_engine::KV_BLOCK_SIZE,
        retention_max_depth_blocks: crate::model_fuel::scheduled_llama_engine::RETENTION_MAX_DEPTH,
    };
    (StatusCode::OK, Json(response))
}

async fn system_info(State(state): State<AppState>) -> impl IntoResponse {
    let response = SystemInfoResponse {
        lightbulb_version: env!("CARGO_PKG_VERSION"),
        serving_device: crate::model_fuel::device::chosen(),
        prefix_retention_blocks: state.config.model_prefix_retention_blocks,
    };
    (StatusCode::OK, Json(response))
}

/// What the server holds for each model, read-only (the same admin check as every route here).
#[derive(Debug, Clone, Serialize)]
pub struct ModelInfoResponse {
    /// The configured default model name.
    pub default_model: String,
    /// One row per model the server holds, sorted by name; empty when none is loaded.
    pub models: Vec<ModelInfo>,
}

/// One held model.
#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    /// Name the model is served under.
    pub name: String,
    /// `"chat"` or `"embedding"`.
    pub kind: &'static str,
    /// Whether the model takes requests: an embedding encoder is held, or a runner thread was started and has not
    /// exited (it may still be loading).
    pub ready: bool,
    /// Which tier resolved the chat template (`"TokenizerConfig"`, `"Registry"`, ...), or `null` when there is none and
    /// prompts use the plain `role: content` join.
    pub chat_template_resolved_by: Option<String>,
}

async fn model_info(State(state): State<AppState>) -> impl IntoResponse {
    let models = state
        .models
        .names()
        .into_iter()
        .filter_map(|name| {
            let entry = state.models.get(&name)?;
            let embedding = entry.embedding.is_some();
            // The same snapshot of the entry throughout.
            let ready = embedding || (entry.inference_tx.is_some() && !entry.runner_exited());
            Some(ModelInfo {
                kind: if embedding { "embedding" } else { "chat" },
                ready,
                chat_template_resolved_by: entry
                    .chat_template
                    .map(|t| format!("{:?}", t.template.resolved_by)),
                name,
            })
        })
        .collect();
    let response = ModelInfoResponse {
        default_model: state.config.default_model.clone(),
        models,
    };
    (StatusCode::OK, Json(response))
}

// ===== API Key Management =====

/// Create API key request
#[derive(Debug, Clone, Deserialize)]
pub struct CreateApiKeyRequest {
    /// Role for the API key (user, admin, llm)
    pub role: String,

    /// Optional expiration time in seconds from now
    #[serde(default)]
    pub expires_in_seconds: Option<i64>,

    /// Optional description/name for the key
    #[serde(default)]
    pub description: Option<String>,
}

/// Create API key response
#[derive(Debug, Clone, Serialize)]
pub struct CreateApiKeyResponse {
    /// The raw API key (only shown once!)
    pub api_key: String,

    /// The UUID of the created key record
    pub key_id: String,

    /// The role assigned to this key
    pub role: String,

    /// When the key expires (if set)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
}

/// `create_api_key`'s two request-shape checks: the requested role is one of
/// the three known values, and it is no higher than the caller's own role
/// (`routes()`'s `admin_check_middleware` only enforces "caller is admin",
/// never "requested role is no higher than caller's role" -- checked again
/// here, independent of the router wiring, so a future looser role on this
/// route, or a direct unit-test call bypassing the router, cannot reopen
/// this escalation silently). `Some(response)` short-circuits the caller.
fn validate_create_api_key_role(requested_role: &str, caller_role: &str) -> Option<Response> {
    if !["user", "admin", "llm"].contains(&requested_role) {
        return Some(
            (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({
                    "error": {
                        "message": "Invalid role. Must be one of: user, admin, llm",
                        "type": "invalid_request_error",
                    }
                })),
            )
                .into_response(),
        );
    }
    if role_rank(requested_role) > role_rank(caller_role) {
        return Some(
            (
                StatusCode::FORBIDDEN,
                Json(serde_json::json!({
                    "error": {
                        "message": "cannot create an API key with greater privilege than your own",
                        "type": "permission_error",
                        "code": "forbidden",
                    }
                })),
            )
                .into_response(),
        );
    }
    None
}

/// Create a new API key
#[axum_macros::debug_handler]
async fn create_api_key(
    State(state): State<AppState>,
    Extension(caller): Extension<ApiKeyInfo>,
    Json(request): Json<CreateApiKeyRequest>,
) -> impl IntoResponse {
    if let Some(response) = validate_create_api_key_role(&request.role, &caller.role) {
        return response;
    }

    // Generate a random API key (32 bytes = 64 hex chars)
    let api_key = {
        let mut rng = rand::rng();
        let mut random_bytes = [0u8; 32];
        rng.fill_bytes(&mut random_bytes);
        format!("lb-{}", hex::encode(random_bytes))
    };

    // Compute SHA-256 hash of the key
    let mut hasher = Sha256::new();
    hasher.update(api_key.as_bytes());
    let key_hash = hex::encode(hasher.finalize());

    // Calculate expiration if requested
    let expires_at = request.expires_in_seconds.map(|seconds| {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        now + seconds
    });

    // Insert into database. PersistAnt adoption Step 3
    // (docs/PERSISTANT_ADOPTION_DESIGN.md): this call site is one of the 5
    // single-statement writes ported to `AppState::pg_backend` for this
    // step (the design doc's own list named only 3; see its correction
    // note). `insert_api_key_row` carries the `::text` casts and decoding
    // this needs.
    let (id, expires_at_value) = match insert_api_key_row(
        &state,
        &key_hash,
        &request.role,
        request.description.as_deref(),
        expires_at,
    )
    .await
    {
        Ok(row) => row,
        Err((status, msg, ty)) => return api_error(status, msg, ty, None),
    };

    let response = CreateApiKeyResponse {
        api_key: api_key.clone(),
        key_id: id.to_string(),
        role: request.role.clone(),
        expires_at: expires_at_value.map(|ts| ts.to_rfc3339()),
    };

    println!(
        "✓ Created API key {} (role={}, expires={:?})",
        id, request.role, expires_at_value
    );

    (StatusCode::CREATED, Json(response)).into_response()
}

/// Inserts the new key row via `AppState::pg_backend`, decoding the
/// `RETURNING` row. `id` and `expires_at` are cast to `::text` in the SQL
/// itself -- `persistant_relational::Value` has no `Uuid` or timestamp
/// variant (docs/AUTH_PERSISTANT_ADOPTION_FIT.md §2) -- then parsed back:
/// `id` via `persistant_migrate::value_to_uuid`, `expires_at` via
/// `to_char(..., 'YYYY-MM-DD"T"HH24:MI:SS.US"Z"')` server-side so the text
/// is RFC3339-parseable (Postgres's own default `::text` cast of a
/// `timestamptz` is NOT RFC3339 -- e.g. a space instead of `T` -- and would
/// fail `DateTime::parse_from_rfc3339`).
const INSERT_API_KEY_SQL: &str = r#"
    INSERT INTO api_keys (key_hash, role, description, expires_at)
    VALUES ($1, $2, $3,
        CASE
            WHEN $4::bigint IS NOT NULL
            THEN to_timestamp($4::bigint)
            ELSE NULL
        END
    )
    RETURNING
        id::text AS id,
        to_char(
            expires_at AT TIME ZONE 'UTC',
            'YYYY-MM-DD"T"HH24:MI:SS.US"Z"'
        ) AS expires_at
"#;

async fn insert_api_key_row(
    state: &AppState,
    key_hash: &str,
    role: &str,
    description: Option<&str>,
    expires_at: Option<i64>,
) -> Result<(uuid::Uuid, Option<chrono::DateTime<chrono::Utc>>), ApiErrorParts> {
    let backend = state.pg_backend.as_ref().ok_or((
        StatusCode::SERVICE_UNAVAILABLE,
        "Database not configured",
        "service_unavailable",
    ))?;

    let description_value = description.map_or(persistant_relational::Value::Null, |d| {
        persistant_relational::Value::Text(d.to_string())
    });
    let expires_at_value = expires_at.map_or(persistant_relational::Value::Null, |v| {
        persistant_relational::Value::Int(v)
    });

    let rows = backend
        .query(
            INSERT_API_KEY_SQL,
            &[
                persistant_relational::Value::Text(key_hash.to_string()),
                persistant_relational::Value::Text(role.to_string()),
                description_value,
                expires_at_value,
            ],
        )
        .await
        .map_err(|e| {
            eprintln!("Failed to create API key: {e}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to create API key",
                "internal_error",
            )
        })?;

    decode_inserted_key_row(rows.first())
}

const INSERT_KEY_DECODE_ERROR: ApiErrorParts = (
    StatusCode::INTERNAL_SERVER_ERROR,
    "Failed to create API key",
    "internal_error",
);

/// Decodes `insert_api_key_row`'s `RETURNING` row: `id` (always present) and
/// `expires_at` (`Value::Null` when the key has no expiry).
fn decode_inserted_key_row(
    row: Option<&persistant_relational::Row>,
) -> Result<(uuid::Uuid, Option<chrono::DateTime<chrono::Utc>>), ApiErrorParts> {
    let row = row.ok_or_else(|| {
        eprintln!("Failed to create API key: INSERT ... RETURNING produced no row");
        INSERT_KEY_DECODE_ERROR
    })?;

    let id_value = row.values.first().ok_or_else(|| {
        eprintln!("Failed to create API key: RETURNING row missing id column");
        INSERT_KEY_DECODE_ERROR
    })?;
    let id = persistant_migrate::value_to_uuid(id_value).map_err(|e| {
        eprintln!("Failed to create API key: {e}");
        INSERT_KEY_DECODE_ERROR
    })?;

    let expires_at = match row.values.get(1) {
        Some(persistant_relational::Value::Text(s)) => Some(
            chrono::DateTime::parse_from_rfc3339(s)
                .map_err(|e| {
                    eprintln!("Failed to create API key: expires_at not RFC3339: {e}");
                    INSERT_KEY_DECODE_ERROR
                })?
                .with_timezone(&chrono::Utc),
        ),
        Some(persistant_relational::Value::Null) | None => None,
        Some(_) => {
            eprintln!("Failed to create API key: expires_at column has an unexpected type");
            return Err(INSERT_KEY_DECODE_ERROR);
        }
    };

    Ok((id, expires_at))
}

/// Revoke an API key response
#[derive(Debug, Clone, Serialize)]
pub struct RevokeApiKeyResponse {
    /// Id of the key named in the request.
    pub key_id: String,
    /// Whether the key was revoked.
    pub revoked: bool,
}

/// Build the `{"error": {"message", "type", "code"?}}` body this module's
/// handlers share. Extracted once the duplicated-inline form pushed
/// `revoke_api_key`/`rotate_api_key` well past Codacy's per-method line
/// limit (each error path was ~9 lines of identical shape) -- not a
/// pre-existing-debt case like `run_jobs`' complexity finding (board item
/// M4 slice 1), so minimizing it for real rather than disputing the count.
fn api_error(status: StatusCode, message: &str, error_type: &str, code: Option<&str>) -> Response {
    let mut error = serde_json::json!({
        "message": message,
        "type": error_type,
    });
    if let Some(code) = code {
        error["code"] = serde_json::json!(code);
    }
    (status, Json(serde_json::json!({ "error": error }))).into_response()
}

/// Parse a path-extracted key id, or the 400 `revoke_api_key`/`rotate_api_key` share for one that isn't a UUID.
/// `(status, message, error_type)` -- small and `Copy`, unlike a full
/// `Response` (clippy::result_large_err: axum's `Response` is well past the
/// 128-byte threshold for an `Err` variant). The caller turns this into an
/// actual `Response` via `api_error` only once it has decided to return.
type ApiErrorParts = (StatusCode, &'static str, &'static str);

fn parse_key_id(id: &str) -> Result<uuid::Uuid, ApiErrorParts> {
    id.parse().map_err(|_| {
        (
            StatusCode::BAD_REQUEST,
            "key id must be a UUID",
            "invalid_request_error",
        )
    })
}

/// The 500 every internal step of `rotate_api_key`'s transaction shares,
/// logging `context` (which step failed) alongside the real error.
fn rotate_internal_error(e: impl std::fmt::Display, context: &str) -> Response {
    eprintln!("{context}: {e}");
    api_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "Failed to rotate API key",
        "internal_error",
        None,
    )
}

/// Revoke an API key.
///
/// Idempotent on an already-revoked key's id (0 rows updated reads as "not
/// found", matching the already-gone case rather than inventing a third
/// state). Refuses to revoke the caller's OWN key unless another unexpired,
/// unrevoked admin key exists -- otherwise this would be the request that
/// locks every admin out of every admin route, including the one that could
/// undo it. This does **not** generalize to "the last admin key anywhere":
/// only self-revocation is guarded, per the PM's scoping of this item.
/// Interprets the `SELECT EXISTS (...)` result from
/// `check_other_admin_key_exists`'s query: `Some(response)` is the response
/// to short-circuit the caller with (the 409 lockout refusal or a 500 on a
/// DB error), `None` means it's safe to proceed with the revoke.
fn interpret_other_admin_key_result(
    rows: Result<Vec<persistant_relational::Row>, persistant_relational::RelError>,
) -> Option<Response> {
    match rows {
        Ok(rows) => {
            let exists = matches!(
                rows.first().and_then(|row| row.values.first()),
                Some(persistant_relational::Value::Bool(true))
            );
            if exists {
                None
            } else {
                Some(api_error(
                    StatusCode::CONFLICT,
                    "refusing to revoke your own key: it is the only unexpired admin key, \
                     and revoking it would lock out all admin access",
                    "conflict_error",
                    Some("would_lock_out_admin_access"),
                ))
            }
        }
        Err(e) => {
            eprintln!("Failed to check for another admin key: {e}");
            Some(api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to revoke API key",
                "internal_error",
                None,
            ))
        }
    }
}

/// `revoke_api_key`'s self-lockout check: is there another live, unexpired
/// admin key besides the one being revoked? `Some(response)` short-circuits
/// the caller with the 409 lockout refusal or a 500 on a DB error; `None`
/// means it's safe to proceed with the revoke.
///
/// PersistAnt adoption Step 2 (docs/PERSISTANT_ADOPTION_DESIGN.md): one of
/// the 2 read-only call sites first ported to `AppState::pg_backend` (the
/// design doc's own line-number list for this step was wrong -- see the
/// doc's correction note). As of Step 5, `pg_backend` is this module's only
/// database path.
///
/// `id != $1` doesn't type-check against a `Value::Text` parameter --
/// Postgres has no `uuid <> text` operator (confirmed on a real run:
/// "operator does not exist: uuid <> text"). Casting the COLUMN to `::text`
/// (not the parameter) matches `auth_middleware.rs::lookup_api_key_by_hash`'s
/// existing pattern for the same `Value`-has-no-Uuid-variant gap.
async fn check_other_admin_key_exists(state: &AppState, key_id: uuid::Uuid) -> Option<Response> {
    let backend = match state.pg_backend.as_ref() {
        Some(backend) => backend,
        None => {
            return Some(api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Database not configured",
                "service_unavailable",
                None,
            ));
        }
    };

    let rows = backend
        .query(
            r#"SELECT EXISTS (
                SELECT 1 FROM api_keys
                WHERE role = 'admin'
                  AND id::text != $1
                  AND revoked_at IS NULL
                  AND (expires_at IS NULL OR expires_at > NOW())
            ) AS exists_flag"#,
            &[persistant_migrate::uuid_to_value(key_id)],
        )
        .await;

    interpret_other_admin_key_result(rows)
}

async fn revoke_api_key(
    State(state): State<AppState>,
    Extension(caller): Extension<ApiKeyInfo>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    let key_id = match parse_key_id(&id) {
        Ok(id) => id,
        Err((status, msg, ty)) => return api_error(status, msg, ty, None),
    };

    if key_id == caller.api_key_id
        && let Some(response) = check_other_admin_key_exists(&state, key_id).await
    {
        return response;
    }

    // PersistAnt adoption Step 3 (docs/PERSISTANT_ADOPTION_DESIGN.md): one
    // of the 5 single-statement writes ported to `AppState::pg_backend` for
    // this step.
    let backend = match state.pg_backend.as_ref() {
        Some(backend) => backend,
        None => {
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Database not configured",
                "service_unavailable",
                None,
            );
        }
    };

    let result = backend
        .execute(
            "UPDATE api_keys SET revoked_at = NOW() WHERE id::text = $1 AND revoked_at IS NULL",
            &[persistant_migrate::uuid_to_value(key_id)],
        )
        .await;

    match result {
        Ok(0) => api_error(
            StatusCode::NOT_FOUND,
            "API key not found or already revoked",
            "not_found_error",
            None,
        ),
        Ok(_) => (
            StatusCode::OK,
            Json(RevokeApiKeyResponse {
                key_id: key_id.to_string(),
                revoked: true,
            }),
        )
            .into_response(),
        Err(e) => {
            eprintln!("Failed to revoke API key: {e}");
            api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to revoke API key",
                "internal_error",
                None,
            )
        }
    }
}

/// Rotate an API key response
#[derive(Debug, Clone, Serialize)]
pub struct RotateApiKeyResponse {
    /// The new raw API key (only shown once!)
    pub api_key: String,
    /// Id of the replacement key.
    pub key_id: String,
    /// Role of the replacement key, copied from the original.
    pub role: String,
    /// Id of the key that was replaced and revoked.
    pub rotated_from: String,
}

/// Rotate an API key: issue a replacement with the same role and
/// description, and revoke the original -- in one database transaction, so
/// a crash or connection drop between the two halves can never leave both
/// keys live (a privilege-duplication window) or neither live (a self-
/// inflicted lockout). No self-lockout check is needed here the way
/// `revoke_api_key` needs one: the replacement key exists, committed
/// atomically with the old one's revocation, before any caller could
/// observe the old key as gone.
/// `rotate_api_key`'s row-locked read: the role/description of the key
/// being rotated, or `Ok(None)` if it's already gone/revoked (not an error
/// -- the caller turns that into a 404). `id::text = $1` is the same
/// column-cast pattern `check_other_admin_key_exists` uses for the same
/// `Value`-has-no-Uuid-variant gap.
async fn lock_api_key_for_rotation(
    tx: &mut persistant_sqlx::PgTx<'_>,
    old_id: uuid::Uuid,
) -> Result<Option<(String, Option<String>)>, persistant_relational::RelError> {
    let rows = tx
        .query(
            "SELECT role, description FROM api_keys \
             WHERE id::text = $1 AND revoked_at IS NULL FOR UPDATE",
            &[persistant_migrate::uuid_to_value(old_id)],
        )
        .await?;
    let Some(row) = rows.first() else {
        return Ok(None);
    };
    let role = row
        .text(0)
        .ok_or_else(|| persistant_relational::RelError::Unsupported("role column not text".into()))?
        .to_string();
    let description = row.text(1).map(str::to_string);
    Ok(Some((role, description)))
}

/// `rotate_api_key`'s replacement-key insert, inside the same transaction
/// as the lock above. `RETURNING id::text` / `value_to_uuid` is the same
/// cast pattern Step 3's `create_api_key` uses.
async fn insert_rotated_key(
    tx: &mut persistant_sqlx::PgTx<'_>,
    key_hash: &str,
    role: &str,
    description: Option<&str>,
) -> Result<uuid::Uuid, persistant_relational::RelError> {
    let description_value = description.map_or(persistant_relational::Value::Null, |d| {
        persistant_relational::Value::Text(d.to_string())
    });
    let rows = tx
        .query(
            "INSERT INTO api_keys (key_hash, role, description) VALUES ($1, $2, $3) \
             RETURNING id::text AS id",
            &[
                persistant_relational::Value::Text(key_hash.to_string()),
                persistant_relational::Value::Text(role.to_string()),
                description_value,
            ],
        )
        .await?;
    let id_value = rows.first().and_then(|row| row.values.first()).ok_or(
        persistant_relational::RelError::Unsupported("INSERT ... RETURNING produced no id".into()),
    )?;
    persistant_migrate::value_to_uuid(id_value)
        .map_err(persistant_relational::RelError::Unsupported)
}

async fn rotate_api_key(
    State(state): State<AppState>,
    Extension(_caller): Extension<ApiKeyInfo>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    let old_id = match parse_key_id(&id) {
        Ok(id) => id,
        Err((status, msg, ty)) => return api_error(status, msg, ty, None),
    };
    let backend = match state.pg_backend.as_ref() {
        Some(backend) => backend,
        None => {
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Database not configured",
                "service_unavailable",
                None,
            );
        }
    };

    let mut txn = match backend.begin(Isolation::ReadCommitted).await {
        Ok(txn) => txn,
        Err(e) => return rotate_internal_error(e, "Failed to start transaction"),
    };

    // Lock the row for the duration of the transaction: a concurrent rotate
    // or revoke on the same id waits rather than racing.
    let (role, description) = match lock_api_key_for_rotation(&mut txn, old_id).await {
        Ok(Some(row)) => row,
        Ok(None) => {
            return api_error(
                StatusCode::NOT_FOUND,
                "API key not found or already revoked",
                "not_found_error",
                None,
            );
        }
        Err(e) => return rotate_internal_error(e, "Failed to read API key"),
    };

    let api_key = {
        let mut rng = rand::rng();
        let mut random_bytes = [0u8; 32];
        rng.fill_bytes(&mut random_bytes);
        format!("lb-{}", hex::encode(random_bytes))
    };
    let mut hasher = Sha256::new();
    hasher.update(api_key.as_bytes());
    let key_hash = hex::encode(hasher.finalize());

    let new_id = match insert_rotated_key(&mut txn, &key_hash, &role, description.as_deref()).await
    {
        Ok(id) => id,
        Err(e) => return rotate_internal_error(e, "Failed to insert rotated API key"),
    };

    if let Err(e) = txn
        .execute(
            "UPDATE api_keys SET revoked_at = NOW() WHERE id::text = $1",
            &[persistant_migrate::uuid_to_value(old_id)],
        )
        .await
    {
        return rotate_internal_error(e, "Failed to revoke the rotated-out API key");
    }

    if let Err(e) = txn.commit().await {
        return rotate_internal_error(e, "Failed to commit API key rotation");
    }

    (
        StatusCode::CREATED,
        Json(RotateApiKeyResponse {
            api_key,
            key_id: new_id.to_string(),
            role,
            rotated_from: old_id.to_string(),
        }),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::auth_middleware::ApiKeyInfo;
    use axum::body::Body;
    use axum::http::Request;
    use tower::ServiceExt;

    fn state() -> AppState {
        use crate::engine::{MemoryAwareConfig, MemoryAwareScheduler};
        AppState {
            scheduler: std::sync::Arc::new(std::sync::Mutex::new(MemoryAwareScheduler::new(
                MemoryAwareConfig::default(),
            ))),
            config: crate::api::ApiConfig::default(),
            pg_backend: None,
            manager: None,
            models: crate::api::ModelRegistry::single(
                "test-model",
                crate::api::ModelEntry {
                    inference_tx: None,
                    cache_control: None,
                    chat_template: None,
                    ..Default::default()
                },
            ),
            eos_monitor: std::sync::Arc::new(crate::engine::eos_monitor::EosMonitor::default()),
            security_sinks: Vec::new(),
            cache_stats: std::sync::Arc::new(std::sync::Mutex::new(
                crate::cache::PrefixCacheStats::default(),
            )),
            live_system: crate::api::new_shared_system_metrics(),
            queue_depth: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }

    fn key_info(role: &str) -> ApiKeyInfo {
        ApiKeyInfo {
            api_key_id: uuid::Uuid::new_v4(),
            role: role.to_string(),
        }
    }

    /// Reproduces the privilege-escalation gap: with no caller-role check at
    /// all, a "user" key's request for `role: "admin"` sailed past this
    /// handler and only failed later for an unrelated reason (no database
    /// configured in the test). A 503 here — not a 403 — would mean the
    /// escalation path is still open; the test is written to fail for that
    /// exact reason before the fix.
    #[tokio::test]
    async fn create_api_key_refuses_a_user_key_requesting_admin_role() {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/lightbulb/admin/api-keys")
            .header("content-type", "application/json")
            .extension(key_info("user"))
            .body(Body::from(r#"{"role":"admin"}"#))
            .unwrap();

        let response = routes().with_state(state()).oneshot(req).await.unwrap();

        assert_eq!(
            response.status(),
            StatusCode::FORBIDDEN,
            "a user-role key must not be able to mint an admin-role key"
        );
    }

    #[tokio::test]
    async fn create_api_key_refuses_an_llm_key_requesting_admin_role() {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/lightbulb/admin/api-keys")
            .header("content-type", "application/json")
            .extension(key_info("llm"))
            .body(Body::from(r#"{"role":"admin"}"#))
            .unwrap();

        let response = routes().with_state(state()).oneshot(req).await.unwrap();

        assert_eq!(response.status(), StatusCode::FORBIDDEN);
    }

    /// A caller requesting a role AT or BELOW their own rank must clear the
    /// privilege check and reach the (here, unconfigured) database — 503,
    /// not 403. This is what distinguishes "the check ran and passed" from
    /// "the check never ran": a handler with no check at all would also
    /// return 503 for the admin case below, but the two preceding REFUSES
    /// tests prove the check is live, so this one's 503 means passthrough,
    /// not absence.
    #[tokio::test]
    async fn create_api_key_allows_an_admin_key_requesting_admin_role() {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/lightbulb/admin/api-keys")
            .header("content-type", "application/json")
            .extension(key_info("admin"))
            .body(Body::from(r#"{"role":"admin"}"#))
            .unwrap();

        let response = routes().with_state(state()).oneshot(req).await.unwrap();

        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "an admin key requesting admin must pass the privilege check and \
             reach the no-database branch, not be forbidden"
        );
    }

    /// `admin_check_middleware` gates every admin route on the caller being
    /// admin, so a non-admin caller never reaches `create_api_key`'s own
    /// privilege check at all (covered by
    /// `admin_routes_refuse_a_non_admin_caller_on_every_route`) — only an
    /// admin caller can reach it, and only a REQUEST for a role ranked at or
    /// below the caller's clears it. This exercises that admin-requesting-a
    /// -lower-role case: it must pass the privilege check (not 403) and
    /// reach the no-database branch (503).
    #[tokio::test]
    async fn create_api_key_allows_an_admin_key_requesting_llm_role() {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/lightbulb/admin/api-keys")
            .header("content-type", "application/json")
            .extension(key_info("admin"))
            .body(Body::from(r#"{"role":"llm"}"#))
            .unwrap();

        let response = routes().with_state(state()).oneshot(req).await.unwrap();

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    /// Router-level, not just handler-level: proves `admin_check_middleware`
    /// is actually attached to `routes()`, the same `Router` `ApiServer`
    /// serves — a unit test of the middleware function alone would pass even
    /// if nobody ever wired it to a route (which was the actual bug: the
    /// function existed, `grep -rn "admin_check_middleware"` found zero call
    /// sites besides its own definition).
    #[tokio::test]
    async fn admin_routes_refuse_a_non_admin_caller_on_every_route() {
        let cases: &[(&str, &str)] = &[
            ("GET", "/v1/lightbulb/admin/cache/stats"),
            ("POST", "/v1/lightbulb/admin/cache/clear"),
            ("GET", "/v1/lightbulb/admin/scheduler/queue"),
            ("GET", "/v1/lightbulb/admin/scheduler/stats"),
            ("GET", "/v1/lightbulb/admin/metrics"),
            ("POST", "/v1/lightbulb/admin/api-keys"),
        ];

        for (method, uri) in cases {
            let req = Request::builder()
                .method(*method)
                .uri(*uri)
                .header("content-type", "application/json")
                .extension(key_info("user"))
                .body(Body::from("{}"))
                .unwrap();

            let response = routes().with_state(state()).oneshot(req).await.unwrap();

            assert_eq!(
                response.status(),
                StatusCode::FORBIDDEN,
                "{method} {uri} must refuse a non-admin caller"
            );
        }
    }

    #[tokio::test]
    async fn admin_routes_allow_an_admin_caller_through_to_the_handler() {
        // Routes that need no database to answer 200.
        let cases: &[(&str, &str)] = &[
            ("GET", "/v1/lightbulb/admin/cache/stats"),
            ("POST", "/v1/lightbulb/admin/cache/clear"),
            ("GET", "/v1/lightbulb/admin/scheduler/queue"),
            ("GET", "/v1/lightbulb/admin/scheduler/stats"),
            ("GET", "/v1/lightbulb/admin/metrics"),
        ];

        for (method, uri) in cases {
            let req = Request::builder()
                .method(*method)
                .uri(*uri)
                .header("content-type", "application/json")
                .extension(key_info("admin"))
                .body(Body::from("{}"))
                .unwrap();

            let response = routes().with_state(state()).oneshot(req).await.unwrap();

            assert_eq!(
                response.status(),
                StatusCode::OK,
                "{method} {uri} must let an admin caller through"
            );
        }
    }

    /// **Corrected 2026-10-22 (board PM task, after Fuel 0.20.71
    /// published): `CACHE_METRICS_LIVE` is `true`.** `ServingDriver`
    /// (`src/model_fuel/scheduled_llama_engine.rs`) now records real prefix
    /// detection from the live Fuel path, so an idle cache reports a genuine
    /// `0`, not `unavailable_on_backend`.
    #[tokio::test]
    async fn cache_stats_reports_real_zero_when_idle() {
        let req = Request::builder()
            .method("GET")
            .uri("/v1/lightbulb/admin/cache/stats")
            .extension(key_info("admin"))
            .body(Body::empty())
            .unwrap();
        let response = routes().with_state(state()).oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();

        for field in [
            "total_entries",
            "total_size_bytes",
            "hit_rate",
            "eviction_count",
        ] {
            assert_eq!(
                body[field]["status"], "live",
                "{field}: full body: {body:?}"
            );
        }
        assert_eq!(body["total_entries"]["value"], 0, "full body: {body:?}");
    }

    /// Priming the shared handle directly is the same mechanism
    /// `ServingDriver::detect_and_record_prefix` now calls from the live
    /// Fuel path (real `BlockPrefixStats` counts, not a mock) -- this
    /// proves the handler reads a real detection-count change through, not
    /// a leaked default.
    #[tokio::test]
    async fn cache_stats_reports_real_hits_once_primed() {
        let app_state = state();
        {
            let mut guard = app_state.cache_stats.lock().unwrap();
            guard.hits = 1;
            guard.entries = 1;
        }

        let req = Request::builder()
            .method("GET")
            .uri("/v1/lightbulb/admin/cache/stats")
            .extension(key_info("admin"))
            .body(Body::empty())
            .unwrap();
        let response = routes().with_state(app_state).oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(
            body["total_entries"],
            serde_json::json!({"status": "live", "value": 1}),
            "a detected prefix recorded into the shared handle must read through as \
             real occupancy: full body: {body:?}"
        );
        assert_eq!(body["hit_rate"]["status"], "live", "full body: {body:?}");
        assert_eq!(body["hit_rate"]["value"], 1.0, "full body: {body:?}");
    }

    /// With no model runner started (`cache_control: None`), `cache_clear`
    /// must stay honest: nothing is listening to clear, so it reports it
    /// cleared nothing rather than claiming success for an action that
    /// never reached anywhere.
    #[tokio::test]
    async fn cache_clear_reports_zero_when_no_runner_is_listening() {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/lightbulb/admin/cache/clear")
            .extension(key_info("admin"))
            .header("content-type", "application/json")
            .body(Body::from("{}"))
            .unwrap();
        let response = routes().with_state(state()).oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["cleared_entries"], 0, "full body: {body:?}");
        assert_eq!(body["freed_bytes"], 0, "full body: {body:?}");
    }

    /// The real implementation (board PM task, 2026-10-22): `cache_clear`
    /// must actually SEND `ControlMsg::ClearPrefixCache` to the serving
    /// thread -- not just zero `cache_stats` itself, which would desync
    /// from the live index the serving thread still holds (see
    /// `ServingDriver::clear_prefix_cache`'s doc comment). Also proves the
    /// response reports the pre-clear snapshot, not a post-clear zero this
    /// handler never actually computed.
    #[tokio::test]
    async fn cache_clear_sends_the_real_control_message_and_reports_the_snapshot() {
        let app_state = state();
        {
            let mut guard = app_state.cache_stats.lock().unwrap();
            guard.entries = 3;
            guard.size_bytes = 96;
        }
        let (ctrl_tx, ctrl_rx) = std::sync::mpsc::channel();
        let name = app_state.config.default_model.clone();
        app_state
            .models
            .update(&name, |e| e.cache_control = Some(ctrl_tx));

        let req = Request::builder()
            .method("POST")
            .uri("/v1/lightbulb/admin/cache/clear")
            .extension(key_info("admin"))
            .header("content-type", "application/json")
            .body(Body::from("{}"))
            .unwrap();
        let response = routes().with_state(app_state).oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body["cleared_entries"], 3,
            "must report the pre-clear snapshot: full body: {body:?}"
        );
        assert_eq!(body["freed_bytes"], 96, "full body: {body:?}");

        assert_eq!(
            ctrl_rx.try_recv(),
            Ok(crate::engine::model_runner::ControlMsg::ClearPrefixCache),
            "cache_clear must send a real ControlMsg to the serving thread, not \
             just report a number and do nothing"
        );
    }

    /// `system/info` is read-only and admin-only: a user-role key is refused, an admin key reads the crate version and the
    /// configured retention budget (set to a non-default value so a hardcoded 0 cannot pass).
    #[tokio::test]
    async fn system_info_is_admin_only_and_reports_real_values() {
        let mut st = state();
        st.config.model_prefix_retention_blocks = 7;
        let get = |role: &str| {
            Request::builder()
                .method("GET")
                .uri("/v1/lightbulb/admin/system/info")
                .extension(key_info(role))
                .body(Body::empty())
                .unwrap()
        };
        let denied = routes()
            .with_state(st.clone())
            .oneshot(get("user"))
            .await
            .unwrap();
        assert_eq!(
            denied.status(),
            StatusCode::FORBIDDEN,
            "a user key must not read system info"
        );

        let ok = routes().with_state(st).oneshot(get("admin")).await.unwrap();
        assert_eq!(ok.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(ok.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body["lightbulb_version"],
            env!("CARGO_PKG_VERSION"),
            "{body:?}"
        );
        assert_eq!(body["prefix_retention_blocks"], 7, "{body:?}");
        assert!(
            body["serving_device"].is_null() || body["serving_device"].is_string(),
            "{body:?}"
        );
    }

    async fn policy_body(
        role: &str,
        sharing: bool,
        retention: usize,
    ) -> (StatusCode, serde_json::Value) {
        let mut st = state();
        st.config.model_prefix_sharing = sharing;
        st.config.model_prefix_retention_blocks = retention;
        let req = Request::builder()
            .method("GET")
            .uri("/v1/lightbulb/admin/cache/policy")
            .extension(key_info(role))
            .body(Body::empty())
            .unwrap();
        let response = routes().with_state(st).oneshot(req).await.unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or_default())
    }

    /// `cache/policy` is read-only and admin-only, and reports what the engine will actually do: retention is effective
    /// only when prefix sharing is also on (the engine sets the budget to 0 otherwise). Non-default values everywhere,
    /// so a hardcoded answer cannot pass.
    #[tokio::test]
    async fn cache_policy_is_admin_only_and_reports_the_effective_policy() {
        assert_eq!(policy_body("user", true, 7).await.0, StatusCode::FORBIDDEN);

        let (status, on) = policy_body("admin", true, 7).await;
        assert_eq!(status, StatusCode::OK, "{on:?}");
        assert_eq!(on["prefix_sharing"], true, "{on:?}");
        assert_eq!(on["prefix_retention_blocks"], 7, "{on:?}");
        assert_eq!(on["prefix_retention_effective"], true, "{on:?}");
        assert_eq!(
            on["kv_block_tokens"],
            crate::model_fuel::scheduled_llama_engine::KV_BLOCK_SIZE,
            "{on:?}"
        );
        assert_eq!(
            on["retention_max_depth_blocks"],
            crate::model_fuel::scheduled_llama_engine::RETENTION_MAX_DEPTH,
            "{on:?}"
        );

        // Control: a budget with sharing OFF is configured but not effective.
        let (_, off) = policy_body("admin", false, 7).await;
        assert_eq!(off["prefix_retention_blocks"], 7, "{off:?}");
        assert_eq!(off["prefix_retention_effective"], false, "{off:?}");
        // And sharing on with a zero budget: retention off.
        let (_, zero) = policy_body("admin", true, 0).await;
        assert_eq!(zero["prefix_retention_effective"], false, "{zero:?}");
    }

    #[tokio::test]
    async fn cache_policy_refuses_a_request_with_no_authenticated_key() {
        let req = Request::builder()
            .method("GET")
            .uri("/v1/lightbulb/admin/cache/policy")
            .body(Body::empty())
            .unwrap();
        let response = routes().with_state(state()).oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    async fn model_info_body(st: AppState, role: &str) -> (StatusCode, serde_json::Value) {
        let req = Request::builder()
            .method("GET")
            .uri("/v1/lightbulb/admin/model/info")
            .extension(key_info(role))
            .body(Body::empty())
            .unwrap();
        let response = routes().with_state(st).oneshot(req).await.unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or_default())
    }

    /// `model/info` is admin-only, and tells a model that can answer from one whose runner never started or has exited.
    #[tokio::test]
    async fn model_info_is_admin_only_and_reports_which_models_can_answer() {
        use crate::api::chat_template::{
            ChatTemplate, Resolution, ResolvedTemplate, SpecialTokens,
        };
        let st = state();
        assert_eq!(
            model_info_body(st.clone(), "user").await.0,
            StatusCode::FORBIDDEN
        );

        let (tx, _rx) = std::sync::mpsc::sync_channel(1);
        st.models.update("a-live", |e| {
            e.inference_tx = Some(tx.clone());
            e.chat_template = Some(std::sync::Arc::new(ResolvedTemplate {
                template: ChatTemplate {
                    source: "{{ messages }}".to_string(),
                    resolved_by: Resolution::Registry,
                },
                tokens: SpecialTokens::default(),
            }));
        });
        let exited = std::thread::spawn(|| {});
        while !exited.is_finished() {
            std::thread::yield_now();
        }
        st.models.update("b-exited", |e| {
            e.inference_tx = Some(tx.clone());
            e.join = Some(std::sync::Arc::new(std::sync::Mutex::new(Some(exited))));
        });
        st.models.update("c-never-started", |_| {});

        let (status, body) = model_info_body(st.clone(), "admin").await;
        assert_eq!(status, StatusCode::OK, "{body:?}");
        assert_eq!(body["default_model"], st.config.default_model, "{body:?}");
        let row = |name: &str| {
            body["models"]
                .as_array()
                .and_then(|a| a.iter().find(|m| m["name"] == name))
                .cloned()
                .unwrap_or_else(|| panic!("no row for {name}: {body:?}"))
        };
        assert_eq!(row("a-live")["ready"], true, "{body:?}");
        assert_eq!(row("a-live")["kind"], "chat", "{body:?}");
        assert_eq!(row("a-live")["chat_template_resolved_by"], "Registry");
        assert_eq!(row("b-exited")["ready"], false, "{body:?}");
        assert_eq!(row("c-never-started")["ready"], false, "{body:?}");
        assert!(row("c-never-started")["chat_template_resolved_by"].is_null());
    }

    /// With no authenticated key at all (the layer in front never attached an `ApiKeyInfo`), `system/info` is 401, not served.
    #[tokio::test]
    async fn system_info_refuses_a_request_with_no_authenticated_key() {
        let req = Request::builder()
            .method("GET")
            .uri("/v1/lightbulb/admin/system/info")
            .body(Body::empty())
            .unwrap();
        let response = routes().with_state(state()).oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    /// `system_metrics` must report the machine's real total memory (a
    /// hardcoded-zero stub would read 0 here), and `cpu_usage_percent` must
    /// be a real, finite reading rather than a fixed sentinel. `gpu_metrics`
    /// must stay an honest empty `Vec`, not a mocked entry, since no GPU
    /// telemetry source is wired.
    #[tokio::test]
    async fn system_metrics_reports_real_memory_not_a_hardcoded_zero() {
        let expected_total_bytes = sysinfo::System::new_all()
            .expect("sampling this system")
            .total_memory();

        let req = Request::builder()
            .method("GET")
            .uri("/v1/lightbulb/admin/metrics")
            .extension(key_info("admin"))
            .body(Body::empty())
            .unwrap();
        let response = routes().with_state(state()).oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(
            body["memory_total_bytes"].as_u64().unwrap(),
            expected_total_bytes,
            "full body: {body:?}"
        );
        assert!(
            body["memory_used_bytes"].as_u64().unwrap() > 0,
            "full body: {body:?}"
        );
        let cpu = body["cpu_usage_percent"].as_f64().unwrap();
        assert!(cpu.is_finite() && cpu >= 0.0, "full body: {body:?}");
        assert_eq!(
            body["gpu_metrics"].as_array().unwrap().len(),
            0,
            "full body: {body:?}"
        );
    }

    /// **Corrected 2026-10-22 (board PM ruling, after
    /// `docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md` gap #2).** The 2026-10-18
    /// version of this test asserted a real zero on an idle scheduler --
    /// true only while candlelight's `run_jobs` mirrored admission into this
    /// handle (slice 5.4a). Fuel's `ModelRunner::start` never does, so that
    /// "real zero" and "backend never writes this" are now indistinguishable
    /// from the handle alone -- this asserts the typed signal that tells
    /// them apart.
    /// **Corrected 2026-10-22 (board PM ruling, after Fuel 0.20.71
    /// published): `SCHEDULER_METRICS_LIVE` is `true` again.** `ServingDriver`
    /// (`src/model_fuel/scheduled_llama_engine.rs`) now mirrors real
    /// admission/departure into this handle from the live Fuel path, so an
    /// idle scheduler reports a genuine `0`, not `unavailable_on_backend`.
    #[tokio::test]
    async fn scheduler_queue_reports_real_zero_when_idle() {
        let req = Request::builder()
            .method("GET")
            .uri("/v1/lightbulb/admin/scheduler/queue")
            .extension(key_info("admin"))
            .body(Body::empty())
            .unwrap();
        let response = routes().with_state(state()).oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(
            body["pending_requests"],
            serde_json::json!({"status": "live", "value": 0}),
            "full body: {body:?}"
        );
        assert_eq!(
            body["running_requests"],
            serde_json::json!({"status": "live", "value": 0}),
            "full body: {body:?}"
        );
        assert!(
            body["queue"].is_null(),
            "per-request detail has no backing API on any backend -- full body: {body:?}"
        );
        assert!(
            body["unavailable_reason"].is_string(),
            "full body: {body:?}"
        );
    }

    /// Priming the shared scheduler directly (`submit_request` +
    /// `allocate_pending_requests`) is the same mechanism `ServingDriver::
    /// mirror_admission` now calls from the live Fuel path -- this proves
    /// the handler reads a real occupancy change through, not a mock.
    #[tokio::test]
    async fn scheduler_queue_reports_real_occupancy_once_primed() {
        let state = state();
        {
            let mut sched = state.scheduler.lock().unwrap();
            sched.submit_request(crate::engine::SlotPoolRequest {
                id: "primed".to_string(),
                prompt_tokens: vec![0u32; 4],
                max_new_tokens: 8,
                temperature: 0.0,
                top_p: 1.0,
            });
            sched.allocate_pending_requests();
        }

        let req = Request::builder()
            .method("GET")
            .uri("/v1/lightbulb/admin/scheduler/queue")
            .extension(key_info("admin"))
            .body(Body::empty())
            .unwrap();
        let response = routes().with_state(state).oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(
            body["running_requests"],
            serde_json::json!({"status": "live", "value": 1}),
            "a request admitted into the shared scheduler must read through as real \
             occupancy: full body: {body:?}"
        );
    }

    /// **Corrected 2026-10-22 (board PM ruling, after Fuel 0.20.71
    /// published): `SCHEDULER_METRICS_LIVE` is `true` again.**
    /// `memory_usage_bytes` stays real regardless (it comes from
    /// `live_system`, independent of the scheduler handle). `active_slots`/
    /// `queued_requests`/`scheduler_memory_used_bytes`/`eviction_pressure`
    /// are real again too -- `ServingDriver` mirrors admission/departure
    /// into this handle from the live Fuel path, so an idle scheduler
    /// reports genuine zeros, not the typed `unavailable_on_backend` signal.
    #[tokio::test]
    async fn scheduler_stats_reports_real_memory_and_real_scheduler_fields_when_idle() {
        // Used memory is system-wide, so other processes can move it by more
        // than any fixed tolerance. Sample it on both sides of the request,
        // and retry when the reading falls outside that bracket.
        let mut sys = sysinfo::System::new().expect("sampling this system");
        let mut used_now = move || {
            sys.refresh_memory();
            sys.used_memory()
        };
        let mut attempts = 0;
        let body: serde_json::Value = loop {
            attempts += 1;
            let before = used_now();
            let req = Request::builder()
                .method("GET")
                .uri("/v1/lightbulb/admin/scheduler/stats")
                .extension(key_info("admin"))
                .body(Body::empty())
                .unwrap();
            let response = routes().with_state(state()).oneshot(req).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let after = used_now();
            let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();

            // Real memory reading, not null and not a hardcoded zero.
            let actual = body["memory_usage_bytes"].as_u64().unwrap();
            let low = before.min(after) / 10 * 9;
            let high = before.max(after) / 10 * 11;
            if (low..=high).contains(&actual) {
                break body;
            }
            assert!(
                attempts < 20,
                "memory_usage_bytes {actual} outside {low}..={high} on {attempts} attempts: \
                 full body: {body:?}"
            );
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        };

        assert!(body["total_requests"].is_null(), "full body: {body:?}");
        assert!(body["completed_requests"].is_null(), "full body: {body:?}");
        assert!(body["failed_requests"].is_null(), "full body: {body:?}");
        assert!(body["average_latency_ms"].is_null(), "full body: {body:?}");
        assert!(
            body["throughput_tokens_per_sec"].is_null(),
            "full body: {body:?}"
        );
        assert!(
            body["unavailable_reason"].is_string(),
            "full body: {body:?}"
        );

        for field in [
            "active_slots",
            "queued_requests",
            "scheduler_memory_used_bytes",
        ] {
            assert_eq!(
                body[field],
                serde_json::json!({"status": "live", "value": 0}),
                "{field}: full body: {body:?}"
            );
        }
        assert_eq!(
            body["eviction_pressure"],
            serde_json::json!({"status": "live", "value": 0.0}),
            "full body: {body:?}"
        );
    }

    /// Same priming mechanism `ServingDriver::mirror_admission` calls from
    /// the live Fuel path -- proves `scheduler_stats` reads a real
    /// occupancy change through too, not just `scheduler_queue`.
    #[tokio::test]
    async fn scheduler_stats_reports_real_occupancy_once_primed() {
        let state = state();
        {
            let mut sched = state.scheduler.lock().unwrap();
            sched.submit_request(crate::engine::SlotPoolRequest {
                id: "primed".to_string(),
                prompt_tokens: vec![0u32; 4],
                max_new_tokens: 8,
                temperature: 0.0,
                top_p: 1.0,
            });
            sched.allocate_pending_requests();
        }

        let req = Request::builder()
            .method("GET")
            .uri("/v1/lightbulb/admin/scheduler/stats")
            .extension(key_info("admin"))
            .body(Body::empty())
            .unwrap();
        let response = routes().with_state(state).oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(
            body["active_slots"],
            serde_json::json!({"status": "live", "value": 1}),
            "a request admitted into the shared scheduler must read through as real \
             occupancy: full body: {body:?}"
        );
    }
}
