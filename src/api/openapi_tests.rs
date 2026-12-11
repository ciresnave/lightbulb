// SPDX-License-Identifier: MIT OR Apache-2.0
//! `docs/openapi.json` lists the paths and methods the router serves.
//!
//! Two directions: every `.route("…")` literal in the router sources (and every reserved extension path) is in the
//! spec, and every spec path answers with exactly the methods the spec gives it. Request schemas are not checked.

use std::collections::{BTreeMap, BTreeSet};

use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header};
use tower::ServiceExt;

use super::auth_middleware::ApiKeyInfo;
use super::{AppState, admin, lightbulb, ollama, openai};

/// Served by `ApiServer::build_router` outside authentication; GET only.
const UNAUTHENTICATED: [&str; 3] = ["/health", "/health/ready", "/metrics"];

const ROUTER_SOURCES: [&str; 6] = [
    include_str!("openai/mod.rs"),
    include_str!("ollama.rs"),
    include_str!("admin.rs"),
    include_str!("admin_models.rs"),
    include_str!("admin_pull.rs"),
    include_str!("server.rs"),
];

/// Path → lower-case methods, as the spec states them.
fn spec_routes() -> BTreeMap<String, BTreeSet<String>> {
    let spec: serde_json::Value =
        serde_json::from_str(include_str!("../../docs/openapi.json")).expect("spec is not JSON");
    spec["paths"]
        .as_object()
        .expect("spec has no paths object")
        .iter()
        .map(|(path, item)| {
            let methods = item.as_object().expect("path item is not an object");
            (path.clone(), methods.keys().cloned().collect())
        })
        .collect()
}

/// The string literal opening each `.route(` call.
fn route_literals(source: &str) -> Vec<&str> {
    source
        .split(".route(")
        .skip(1)
        .filter_map(|rest| rest.trim_start().strip_prefix('"'))
        .filter_map(|rest| rest.split('"').next())
        .collect()
}

fn state() -> AppState {
    use crate::engine::{MemoryAwareConfig, MemoryAwareScheduler};
    AppState {
        scheduler: std::sync::Arc::new(std::sync::Mutex::new(MemoryAwareScheduler::new(
            MemoryAwareConfig::default(),
        ))),
        config: crate::api::ApiConfig::default(),
        pg_backend: None,
        manager: None,
        models: crate::api::ModelRegistry::single("test-model", Default::default()),
        eos_monitor: Default::default(),
        security_sinks: Vec::new(),
        cache_stats: std::sync::Arc::new(std::sync::Mutex::new(
            crate::cache::PrefixCacheStats::default(),
        )),
        live_system: crate::api::new_shared_system_metrics(),
        queue_depth: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    }
}

#[test]
fn every_route_in_the_router_sources_is_in_the_spec() {
    let documented = spec_routes();
    let served: BTreeSet<&str> = ROUTER_SOURCES
        .iter()
        .flat_map(|source| route_literals(source))
        .chain(lightbulb::RESERVED.iter().map(|&(path, _)| path))
        .collect();
    let missing: Vec<_> = served
        .iter()
        .filter(|path| !documented.contains_key(**path))
        .collect();
    assert!(missing.is_empty(), "not in docs/openapi.json: {missing:?}");
    // The other way round, so a removed route leaves the spec too.
    let stale: Vec<_> = documented
        .keys()
        .filter(|path| !served.contains(path.as_str()))
        .collect();
    assert!(stale.is_empty(), "in docs/openapi.json only: {stale:?}");
}

#[tokio::test]
async fn each_documented_path_has_exactly_the_documented_methods() {
    let app = openai::routes()
        .merge(ollama::routes())
        .merge(admin::routes())
        .merge(lightbulb::routes())
        .with_state(state());

    for (path, methods) in spec_routes() {
        if UNAUTHENTICATED.contains(&path.as_str()) {
            assert_eq!(methods, BTreeSet::from(["get".to_string()]), "{path}");
            continue;
        }
        // No route takes PATCH, so a known path answers 405 and names its methods in `Allow`.
        let concrete = path.replace(['{', '}'], "");
        let mut request = Request::builder()
            .method(Method::PATCH)
            .uri(&concrete)
            .body(Body::empty())
            .expect("request");
        // The admin router checks the caller's role before anything else.
        request.extensions_mut().insert(ApiKeyInfo {
            api_key_id: uuid::Uuid::nil(),
            role: "admin".to_string(),
        });
        let response = app.clone().oneshot(request).await.expect("response");
        assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED, "{path}");
        let allowed: BTreeSet<String> = response
            .headers()
            .get(header::ALLOW)
            .expect("405 without an Allow header")
            .to_str()
            .expect("Allow header")
            .split(',')
            .map(|m| m.trim().to_ascii_lowercase())
            .filter(|m| !m.is_empty() && m != "head")
            .collect();
        assert_eq!(allowed, methods, "{path}");
    }
}
