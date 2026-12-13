// SPDX-License-Identifier: MIT OR Apache-2.0
//! Lightbulb API Server
//!
//! Main entry point for the Lightbulb inference server.

use anyhow::Result;
use clap::Parser;
use lightbulb::api::{ApiConfig, ApiServer};
use lightbulb::engine::{MemoryAwareScheduler, memory_aware_scheduler::MemoryAwareConfig};
use std::env;
use std::sync::Arc;

/// Lightbulb inference server. Configuration is by environment variable
/// (`DATABASE_URL`, `LIGHTBULB_BIND_ADDRESS`, `LIGHTBULB_MODELS_DIR`, ...; see
/// QUICKSTART.md); the only flag is `--no-auth`.
#[derive(Parser, Debug)]
#[command(name = "lightbulb", version)]
struct Cli {
    /// Run without authentication, for this one invocation. Deliberately a
    /// flag and not an env var: it must be a choice made per start, not
    /// something that can sit in a deployment's environment and silently
    /// apply to every future start. See `lightbulb::api::validate_auth_policy`.
    #[arg(long)]
    no_auth: bool,
}

fn main() -> Result<()> {
    // Flags first, in a synchronous entrypoint: `--help`/`--version` (and a
    // rejected flag) must exit before the async runtime, logging,
    // configuration or any database access exist (CodeRipper OPS-011).
    run(Cli::parse())
}

#[tokio::main]
async fn run(cli: Cli) -> Result<()> {
    lightbulb::logging::init_tracing("info,lightbulb=debug");

    // Load configuration from environment
    let database_url = env::var("DATABASE_URL").ok();

    let bind_address =
        env::var("LIGHTBULB_BIND_ADDRESS").unwrap_or_else(|_| "0.0.0.0:8080".to_string());

    let models_dir = env::var("LIGHTBULB_MODELS_DIR").ok();

    let default_model =
        env::var("LIGHTBULB_DEFAULT_MODEL").unwrap_or_else(|_| "default".to_string());

    // No fallback (security audit item 5): a hardcoded
    // "change-me-in-production" default meant every deployment that never
    // set this started with the same known secret. `None` when unset — see
    // `ApiConfig::jwt_secret`'s own doc for why that's required rather than
    // a weaker default now that nothing reads this value yet anyway.
    let jwt_secret = env::var("LIGHTBULB_JWT_SECRET").ok();

    // `--no-auth`: see `Cli::no_auth` for why this is a flag and not an env var.
    let no_auth = cli.no_auth;

    // Only a peer IP listed here may supply `X-Forwarded-For` to the
    // pre-auth attempt limiter (security audit item 3) — see
    // `ApiConfig::trusted_proxies`'s own doc for why an unconfigured
    // default must be empty, not "trust everyone" or "trust no one
    // forever." Comma-separated; an entry that fails to parse as an IP is
    // dropped rather than refusing startup over it.
    let trusted_proxies: Vec<std::net::IpAddr> = env::var("LIGHTBULB_TRUSTED_PROXIES")
        .ok()
        .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
        .unwrap_or_default();

    let max_auth_attempts_per_minute_per_ip =
        env::var("LIGHTBULB_MAX_AUTH_ATTEMPTS_PER_MINUTE_PER_IP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(300);

    // Issue #130: the strict, failures-only brute-force limiter, separate
    // from the flood limiter above — see `ApiConfig::
    // max_auth_failures_per_minute_per_ip`'s own doc.
    let max_auth_failures_per_minute_per_ip =
        env::var("LIGHTBULB_MAX_AUTH_FAILURES_PER_MINUTE_PER_IP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);

    let request_timeout_ms = env::var("LIGHTBULB_REQUEST_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300_000);

    // Security audit item 4. A deployment secret, env var only — never a
    // contact file. `None` means only `LogSink` is active; see
    // `ApiConfig::security_alert_email`'s own doc for why a configured
    // address here does NOT mean alert delivery is implemented.
    let security_alert_email = env::var("SECURITY_ALERT_EMAIL").ok();

    // Phase 4 config-management item: these four had no env override at
    // all before this -- a deployment that needed a different batch
    // size, context length, queue depth or rate limit than the hardcoded
    // default had no way to set one short of recompiling.
    let rate_limit_per_minute = env::var("LIGHTBULB_RATE_LIMIT_PER_MINUTE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
    let model_max_batch_size = env::var("LIGHTBULB_MODEL_MAX_BATCH_SIZE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16);
    let model_context_length = env::var("LIGHTBULB_MODEL_CONTEXT_LENGTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let model_max_queue_depth = env::var("LIGHTBULB_MODEL_MAX_QUEUE_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    // On unless switched off (#227).
    let model_prefix_sharing =
        parse_prefix_sharing(env::var("LIGHTBULB_PREFIX_SHARING").ok().as_deref());
    // Off unless explicitly enabled: lets a model load on a GPU that reports
    // it cannot fit (ROADMAP B9). CPU never refuses, so this changes nothing there.
    let model_allow_oversize = env::var("LIGHTBULB_ALLOW_OVERSIZE_MODEL")
        .map(|v| parse_flag(&v))
        .unwrap_or(false);

    // Retention keeps a finished prompt's KV blocks for the next request: a bad value, or retention without the
    // sharing that uses it, stops startup rather than silently doing nothing.
    let model_prefix_retention_blocks = parse_retention_blocks(
        env::var("LIGHTBULB_PREFIX_RETENTION_BLOCKS")
            .ok()
            .as_deref(),
        model_prefix_sharing,
    )
    .map_err(|e| anyhow::anyhow!("LIGHTBULB_PREFIX_RETENTION_BLOCKS: {e}"))?;
    // A bad or unusable device stops startup: an embedding server asked for the GPU must not quietly run on the CPU.
    let embedding_device = match lightbulb::api::embedding_models::EmbeddingDevice::parse(
        &env::var("LIGHTBULB_EMBEDDING_DEVICE").unwrap_or_default(),
    ) {
        Ok(d) => d,
        Err(e) => anyhow::bail!("LIGHTBULB_EMBEDDING_DEVICE: {e}"),
    };
    if let Err(e) = embedding_device.check_available() {
        anyhow::bail!(
            "LIGHTBULB_EMBEDDING_DEVICE={}: {e}",
            embedding_device.label()
        );
    }

    let cors_allowed_origins: Vec<String> = env::var("LIGHTBULB_CORS_ORIGINS")
        .map(|v| {
            v.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();

    // A bad value stops startup: silently keeping (or dropping) audit rows is the wrong way to be wrong.
    let audit_retention_days = match lightbulb::api::audit_retention::parse_retention_days(
        &env::var("LIGHTBULB_AUDIT_RETENTION_DAYS").unwrap_or_default(),
    ) {
        Ok(days) => days,
        Err(e) => anyhow::bail!("LIGHTBULB_AUDIT_RETENTION_DAYS: {e}"),
    };

    // A bad value stops startup: a typo'd cap silently reverting to the default is the wrong way to be wrong.
    let max_request_body_bytes = match lightbulb::api::parse_max_request_body_bytes(
        &env::var("LIGHTBULB_MAX_REQUEST_BODY_BYTES").unwrap_or_default(),
    ) {
        Ok(bytes) => bytes,
        Err(e) => anyhow::bail!("LIGHTBULB_MAX_REQUEST_BODY_BYTES: {e}"),
    };

    // Create API configuration
    let config = ApiConfig {
        database_url: database_url.clone(),
        bind_address,
        enable_openai_api: true,
        enable_admin_api: database_url.is_some(), // Disable admin API without database
        enable_lightbulb_extensions: true,
        enable_metrics_endpoint: true,
        jwt_secret,
        rate_limit_per_minute,
        models_dir,
        default_model,
        model_max_batch_size,
        model_context_length,
        model_max_queue_depth,
        model_prefix_sharing,
        model_prefix_retention_blocks,
        model_allow_oversize,
        embedding_device,
        request_timeout_ms,
        enable_audit_log: database_url.is_some(), // Disable audit logging without database
        tls: Default::default(),                  // TLS disabled by default
        no_auth,
        trusted_proxies,
        max_auth_attempts_per_minute_per_ip,
        max_auth_failures_per_minute_per_ip,
        security_alert_email,
        cors_allowed_origins,
        audit_retention_days,
        max_request_body_bytes,
    };

    tracing::info!("Starting Lightbulb API server");
    match &database_url {
        // Never the raw URL: it carries the password (userinfo or `?password=`).
        Some(url) => tracing::info!("Database: {}", lightbulb::logging::redact_database_url(url)),
        None => tracing::info!("Database: none (auth/audit disabled)"),
    }
    tracing::info!("Listening on: {}", config.bind_address);

    let scheduler_config = scheduler_config_from_env();
    scheduler_config.validate()?;

    let scheduler = Arc::new(std::sync::Mutex::new(MemoryAwareScheduler::new(
        scheduler_config,
    )));

    // Create and start server
    let server = ApiServer::new(config, scheduler).await?;
    server.serve().await?;

    Ok(())
}

/// The scheduler's `max_memory_bytes`: `LIGHTBULB_MAX_MEMORY_BYTES` if set,
/// else what the serving device reports available, else 8 GiB. The chosen
/// value and its source are logged.
fn resolve_scheduler_budget() -> usize {
    use lightbulb::model_fuel::preflight::{device_available_bytes, resolve_max_memory};
    let raw = env::var("LIGHTBULB_MAX_MEMORY_BYTES").ok();
    let explicit = raw.as_deref().and_then(|v| v.trim().parse::<u64>().ok());
    if let (Some(v), None) = (&raw, explicit) {
        tracing::warn!(
            "LIGHTBULB_MAX_MEMORY_BYTES={v:?} is not a whole number of bytes; ignoring it"
        );
    }
    let device_available = if explicit.is_some() {
        None
    } else {
        device_available_bytes(&lightbulb::model_fuel::device::select())
    };
    let (bytes, source) = resolve_max_memory(explicit, device_available, 8 * 1024 * 1024 * 1024);
    tracing::info!(
        "scheduler max_memory_bytes = {bytes} (from {})",
        source.describe()
    );
    usize::try_from(bytes).unwrap_or(usize::MAX)
}

/// Create memory-aware scheduler. Phase 4 config-management item:
/// these five had no env override and no startup validation at all
/// before this -- see MemoryAwareConfig::validate's own doc comment.
fn scheduler_config_from_env() -> MemoryAwareConfig {
    MemoryAwareConfig {
        max_memory_bytes: resolve_scheduler_budget(),
        memory_per_slot_base: env::var("LIGHTBULB_MEMORY_PER_SLOT_BASE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100 * 1024 * 1024), // 100MB
        memory_per_token: env::var("LIGHTBULB_MEMORY_PER_TOKEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(50 * 1024), // 50KB per token
        eviction_pressure_threshold: env::var("LIGHTBULB_EVICTION_PRESSURE_THRESHOLD")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.85),
        memory_safety_margin: env::var("LIGHTBULB_MEMORY_SAFETY_MARGIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.1),
    }
}

/// `LIGHTBULB_PREFIX_SHARING`: unset = on. A set value is read by [`parse_flag`],
/// so `0`, `false`, `off`, an empty or a misspelt value all switch sharing off.
fn parse_prefix_sharing(raw: Option<&str>) -> bool {
    raw.is_none_or(parse_flag)
}

/// `LIGHTBULB_PREFIX_RETENTION_BLOCKS`: unset or `0` = off; a block count needs `LIGHTBULB_PREFIX_SHARING` on.
fn parse_retention_blocks(raw: Option<&str>, sharing: bool) -> Result<usize, String> {
    let Some(raw) = raw else { return Ok(0) };
    let n: usize = raw
        .trim()
        .parse()
        .map_err(|_| format!("{raw:?} is not a block count (a non-negative integer; 0 = off)"))?;
    if n > 0 && !sharing {
        return Err(
            "needs LIGHTBULB_PREFIX_SHARING on: retained prefixes are only used by sharing".into(),
        );
    }
    Ok(n)
}

/// `1`/`true`/`yes`/`on` (any case, surrounding whitespace ignored) enable a
/// flag; anything else -- including an empty or misspelt value -- leaves it off.
fn parse_flag(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

#[cfg(test)]
mod tests {
    use super::{parse_flag, parse_prefix_sharing, parse_retention_blocks};

    #[test]
    fn prefix_sharing_is_on_unless_switched_off() {
        assert!(parse_prefix_sharing(None));
        assert!(parse_prefix_sharing(Some("1")));
        for off in ["0", "false", "OFF", "", "ture"] {
            assert!(!parse_prefix_sharing(Some(off)), "{off:?} must switch off");
        }
    }

    #[test]
    fn retention_blocks_parse_and_refuse_by_name() {
        assert_eq!(parse_retention_blocks(None, false), Ok(0));
        assert_eq!(parse_retention_blocks(Some("0"), false), Ok(0));
        assert_eq!(parse_retention_blocks(Some(" 128 "), true), Ok(128));
        for bad in ["abc", "-1", "1.5", ""] {
            assert!(parse_retention_blocks(Some(bad), true).is_err(), "{bad:?}");
        }
        let e = parse_retention_blocks(Some("64"), false).unwrap_err();
        assert!(e.contains("LIGHTBULB_PREFIX_SHARING"), "{e}");
    }

    #[test]
    fn parse_flag_enables_only_on_explicit_truthy_values() {
        for on in ["1", "true", "TRUE", " yes ", "On"] {
            assert!(parse_flag(on), "{on:?} must enable");
        }
        for off in ["", "0", "false", "off", "ture", "2"] {
            assert!(!parse_flag(off), "{off:?} must not enable");
        }
    }
}
