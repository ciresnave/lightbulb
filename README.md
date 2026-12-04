# lightbulb (WIP)

An ML inference and training library and server, written in Rust, exposing an
OpenAI-compatible HTTP API.

## Status

Working and under active development. The server builds, starts, and serves
completions; the library carries ~650 unit tests plus integration suites that
drive the real HTTP surface against a local checkpoint.

It is **not** released and the API is **not** stable.

## Backends

**Lightbulb runs its models entirely through Fuel** (`src/model_fuel/`,
crate `fuel` on crates.io). The candlelight backend (a fork of Hugging Face
Candle) that used to be the default was removed entirely on 2026-10-22
(CireSnave: "Remove all dependencies on Candle and Candlelight..."; PR #195).
There is no compile-time choice between backends any more — `fuel-engine` is
now a no-op feature flag kept only so existing callers don't break, and an
ordinary `cargo build` gives you Fuel regardless of whether it's passed.

`fuel` and its sibling crates (`fuel-cpu-backend`, `fuel-transformers`,
`fuel-loaders`, `fuel-ir`, `fuel-inference`, `fuel-cuda-backend`) are
unconditional dependencies, pinned by version on crates.io (`0.25.10` at
this writing, see `Cargo.toml`; first moved off the git source 2026-10-22, PR #196) — see the comments
around the dependency in `Cargo.toml` for the history.

Removing candlelight opened two real, tracked capability gaps (the
`cache_stats`/`scheduler_stats`/`scheduler_queue` admin endpoints have no
live data source on Fuel's path; AWQ quantized-inference parity is
unverified against the portfolio's other quantization code) — see
`docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md` for the full accounting and
`ROADMAP.md` for routing.

Other features: `cuda`, `fuel-cuda`, `vulkan`. Op placement on the Fuel path is
per-op and decided by Fuel's planner — enabling a GPU feature does not mean
every op runs there.

## Binaries

- `lightbulb` — the server (what `cargo run` starts)
- `lightbulb-cli` — client for a running server
- `lightbulb-probe` — measures which chat template a checkpoint actually
  responds to, for checkpoints that do not declare one

## Building

Use `-j 4`.

```sh
cargo build -j 4
cargo test  -j 4 --lib
```

Full build parallelism ICEs rustc on some machines here and surfaces as
misleading `rlib format` or `E0786 paging file` errors that look like unrelated
bugs. This was diagnosed by elimination; `-j 4` is the standing workaround.

## Models

The server reads `LIGHTBULB_MODELS_DIR` only (see the quickstart below). The
test suite resolves model directories in this order, a convention shared across
these projects:

1. `$LIGHTBULB_MODELS_DIR`
2. `$MODELS_DIR`
3. `C:\Models`

## Experimental switches

| Variable | Default | Effect |
|---|---|---|
| `LIGHTBULB_PREFIX_SHARING` | off | `1`/`true`/`yes`/`on` lets a request splice a live donor's KV blocks for a shared block-aligned prompt prefix instead of prefilling it again. Experimental: no benchmark yet shows a win (Fuel's paged attention has no fused CUDA kernel), so it stays off by default. Prefix-hit *detection* (the `cache_stats` counters) runs either way. Library users set `ApiConfig::model_prefix_sharing` or pass `EngineOptions` to `ModelRunner::start_with_options`; only the binary reads the variable. |
| `LIGHTBULB_ALLOW_OVERSIZE_MODEL` | off | `1`/`true`/`yes`/`on` loads a model even when the serving GPU reports its weights cannot fit. Without it a GPU load whose on-disk weight size exceeds the available VRAM is refused; on the CPU the same finding only logs a warning and loads (free RAM is soft). Library users set `ApiConfig::model_allow_oversize` or `EngineOptions::allow_oversize_model`. |
| `LIGHTBULB_DEVICE` | `auto` | Which device serves: `auto`, `cpu`, `cuda:<n>`, or a case-insensitive part of a device name (`p40`). `auto` is the CPU with no accelerator, the one accelerator if there is one, and with several the one with the most **total** memory (the runners-up are logged). An explicit selector naming a device that is absent, or a name matching several, is an error that lists the devices; it never falls back to the CPU. The list comes from Fuel's device inventory and covers CUDA only, with the `fuel-cuda` feature; Vulkan and ROCm wait on Fuel. `LIGHTBULB_CUDA_DEVICE_INDEX=n` still works and means `cuda:n`; setting both is an error, and a non-numeric index is now an error instead of silently meaning card 0. |

Pin checkpoint fixtures by revision. A plain `git clone` of a Hugging Face repo
tracks its default branch and moves under you on `git pull`, which silently
invalidates recorded measurements.

## Documentation

Current design and planning work lives in:

- `docs/superpowers/specs/` — design documents
- `docs/superpowers/plans/` — implementation plans
- `docs/API.md` — the HTTP API

**Much of the rest of `docs/` is historical.** Roughly forty `M*_`-prefixed
milestone and completion notes date from the candlelight era and describe an
earlier architecture. They are kept for provenance, not as a description of the
present. `V1_ROADMAP.md` in particular was written against a state that no
longer exists — its Phase 1 is complete despite being labelled as blocking.

> **Removed 2026-08-15:** a ~250-entry "Literature index" and a matching link
> list used to sit here. Every entry pointed into `docs/summaries/`, which has
> never existed in this repository's history — the summaries were local files
> that were never committed. The index was removed rather than left as several
> hundred dead links. Recover it from git history if those files resurface.

## Links

- [Roadmap](./ROADMAP.md)
- [Candle](https://github.com/huggingface/candle) — upstream of the candlelight fork
- [candle-vllm](https://github.com/EricLBuehler/candle-vllm) — design influence (batching, scheduler, paged KV cache)
- [atoma-infer](https://github.com/atoma-network/atoma-infer) — design influence (kernels, sampling, loaders, server)

## License

This project is dual-licensed under either of:

- MIT License
- Apache License, Version 2.0

The dual license is declared in `Cargo.toml` (`license = "MIT OR Apache-2.0"`).

The license texts are `LICENSE-MIT` and `LICENSE-APACHE` at the repository root. Third-party
attributions are in [`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md) (provenance method and
evidence: [`PROVENANCE.md`](PROVENANCE.md)).

## CPU-only quickstart

Run a chat model on the CPU through the API server. No GPU, database or API key is needed. Building and downloading the model need the network; serving does not.

You need:

- a Rust toolchain with edition 2024 support, `git`, `curl` and a C/C++ compiler (the build compiles C and C++ code);
- on Windows, the MSVC C++ build tools (Visual Studio Build Tools, "Desktop development with C++"). The commands are bash syntax, so run them in Git Bash;
- about 2.2 GB of disk for the model, plus about 2 GB of build output and the downloaded crates;
- about 7 GB of free memory. The server's preflight reports 4.80 GB (weights and KV cache), but the process measured about 6.9 GiB after one chat request.

The timings and sizes here come from one Windows machine with an existing Rust setup, which had CMake and no NASM installed.

**1. Clone and build:**

```bash
git clone https://github.com/ciresnave/lightbulb
cd lightbulb
cargo build --release -j 4
```

The build took about 14 minutes on that machine.

**2. Download a model** (TinyLlama 1.1B Chat, Apache-2.0, pinned to one revision) into its own folder under `./models`:

```bash
mkdir -p models/tinyllama
base=https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/fe8a4ea1ffedaf415f4da2f062534de366a451e6
for f in config.json tokenizer.json tokenizer_config.json model.safetensors; do
  curl -fL -o models/tinyllama/$f $base/$f
done
```

**3. Start the server** and leave it running. `--no-auth` is only accepted on loopback when no database is configured:

```bash
LIGHTBULB_MODELS_DIR=./models LIGHTBULB_DEFAULT_MODEL=tinyllama LIGHTBULB_BIND_ADDRESS=127.0.0.1:8080 cargo run --release -j 4 -- --no-auth
```

The model loads before the server answers. Compiler warnings print first; Ctrl+C stops the server. A warning that authentication is off is expected.

**4. In a second terminal**, once `curl http://127.0.0.1:8080/health` prints `OK`:

```bash
curl http://127.0.0.1:8080/v1/models
```

The list holds one entry with `"id":"tinyllama"` and `"lightbulb_loaded":true`. If `data` is empty, the model did not load: the server log says why.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json"   -d '{"model":"tinyllama","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":30,"temperature":0}'
```

The reply's `content` was `The capital of France is Paris.` when this was run. CPU generation is slow: this reply (8 tokens) took about 52 seconds, with nothing printed until it was done.

### Model layouts

`LIGHTBULB_DEFAULT_MODEL` names one entry directly inside `LIGHTBULB_MODELS_DIR`:

- a **folder** is read as SafeTensors (as above);
- a **`.gguf` file** is read as GGUF. It must be named with its extension; a folder that contains a `.gguf` file is not read as GGUF. `lightbulb-cli pull <repo>:<quant> --models-dir ./models` downloads one.

`QUICKSTART.md` has the authenticated, database-backed setup.

## TLS/SSL Configuration

Lightbulb's API server supports comprehensive TLS/SSL configuration for secure HTTPS deployments. The implementation includes automatic certificate management, HTTP-to-HTTPS redirects, and support for multiple deployment scenarios.

### Quick Start: Self-Signed Certificates (Development)

For development and testing, enable self-signed certificates:

```rust
use lightbulb::api::{ApiConfig, TlsConfig, CertificateSource};

let config = ApiConfig {
    bind_address: "127.0.0.1:8080".to_string(),
    tls: TlsConfig {
        enabled: true,
        cert_source: CertificateSource::SelfSigned {
            cache_dir: "./certs".to_string(),
        },
        https_bind_address: Some("127.0.0.1:8443".to_string()),
        force_https: true,
    },
    // ... other config
};
```

### Certificate Management Strategies

Lightbulb supports four deployment scenarios:

#### 1. HTTP-Only (Development/Testing)

```rust
let tls = TlsConfig {
    enabled: false,
    ..Default::default()
};
```

**Use case:** Local development, CI/CD environments, internal testing

#### 2. Self-Signed Certificates (Internal/Development)

```rust
let tls = TlsConfig {
    enabled: true,
    cert_source: CertificateSource::SelfSigned {
        cache_dir: "./certs".to_string(),
    },
    https_bind_address: Some("0.0.0.0:8443".to_string()),
    force_https: true,
};
```

**Features:**
- Automatic certificate generation with Subject Alternative Names
- Certificate caching (30-day validity with auto-renewal)
- Suitable for internal networks and development environments
- No external dependencies

**Use case:** Development servers, internal tools, testing environments

#### 3. Existing Certificates (Production)

```rust
let tls = TlsConfig {
    enabled: true,
    cert_source: CertificateSource::Existing {
        cert_path: "/etc/letsencrypt/live/example.com/fullchain.pem".to_string(),
        key_path: "/etc/letsencrypt/live/example.com/privkey.pem".to_string(),
    },
    https_bind_address: Some("0.0.0.0:443".to_string()),
    force_https: true,
};
```

**Features:**
- Use certificates from Let's Encrypt, commercial CAs, or internal PKI
- Automatic certificate validation with 30-day renewal buffer
- Supports PEM format certificates

**Use case:** Production deployments with reverse proxies (nginx, Caddy, Traefik)

#### 4. ACME/Let's Encrypt (HTTP-01)

```rust
let tls = TlsConfig {
    enabled: true,
    cert_source: CertificateSource::Acme {
        directory_url: "https://acme-v02.api.letsencrypt.org/directory".to_string(),
        domains: vec!["api.example.com".to_string()],
        contact_email: "admin@example.com".to_string(),
        cert_dir: "/var/lib/lightbulb/certs".into(),
        cache_dir: "/var/lib/lightbulb/acme".into(),
        allow_self_signed_fallback: false, // default; see below
        challenge_bind_address: None,      // default 0.0.0.0:80, where the CA validates over plain HTTP
    },
    https_bind_address: Some("0.0.0.0:443".to_string()),
    force_https: true,
};
```

**Features:**
- HTTP-01 challenge handler infrastructure in place
- ACME account and order management framework
- Serves a valid certificate already cached as `acme_cert.pem`/`acme_key.pem` in `cert_dir`
- Otherwise issues one over HTTP-01 (the account credentials are kept in `cache_dir`) and caches it
- Installs the ring crypto provider explicitly at startup
- Certificate renewal logic with 30-day buffer

**Status:** issuance is tested against a local test CA (`tests/pebble/README.md`), not against a public CA; a running server checks every 12 hours and replaces a certificate that has 30 days or less left, without a restart (a failed renewal is logged at ERROR, retried hourly, and the current certificate stays in service; renewal against a CA has not been run end to end). A start whose renewal fails serves the cached certificate while it is unexpired. The CA must reach `challenge_bind_address` on plain HTTP (port 80 by default). If issuance does not succeed and no valid certificate is cached, the server does not start rather than serve a self-signed certificate you did not ask for; `allow_self_signed_fallback: true` opts in to a self-signed certificate for the first domain (logged at WARN on every start). For a certificate behind Caddy or nginx use `CertificateSource::Existing`.

**Use case:** Production deployments without reverse proxy, direct internet-facing servers

### HTTP-to-HTTPS Redirect

When `force_https: true`, Lightbulb automatically redirects HTTP requests to HTTPS:

```rust
let tls = TlsConfig {
    enabled: true,
    force_https: true,
    https_bind_address: Some("0.0.0.0:8443".to_string()),
    cert_source: CertificateSource::SelfSigned {
        cache_dir: "./certs".to_string(),
    },
};
```

**Features:**
- Preserves original request path and query parameters
- Supports `X-Forwarded-Proto` header for reverse proxy setups
- Returns 301 Permanent Redirect for SEO compliance

### Dual HTTP/HTTPS Servers

When TLS is enabled, Lightbulb runs both HTTP and HTTPS servers simultaneously:

```rust
// HTTP server on :8080 (redirects to HTTPS if force_https=true)
// HTTPS server on :8443 (serves API requests securely)
```

This allows:
- HTTP health checks while serving HTTPS traffic
- ACME HTTP-01 challenge responses on port 80
- Gradual migration from HTTP to HTTPS

### Configuration Reference

```rust
pub struct TlsConfig {
    /// Enable TLS/SSL support
    pub enabled: bool,
    
    /// Certificate source strategy
    pub cert_source: CertificateSource,
    
    /// HTTPS bind address (None = derive from HTTP address with port 8443)
    pub https_bind_address: Option<String>,
    
    /// Force HTTP-to-HTTPS redirects
    pub force_https: bool,
}

pub enum CertificateSource {
    /// Use existing certificate files
    Existing {
        cert_path: String,
        key_path: String,
    },
    
    /// Generate self-signed certificates
    SelfSigned {
        cache_dir: String,
    },
    
    /// Acquire certificates via ACME protocol (Let's Encrypt)
    Acme {
        directory_url: String,
        domains: Vec<String>,
        contact_email: String,
        cert_dir: PathBuf,
        cache_dir: PathBuf,
        /// Default false: do not start instead of serving self-signed when issuance does not succeed.
        allow_self_signed_fallback: bool,
        /// Where the plain-HTTP challenge responder binds while issuing (default `0.0.0.0:80`).
        challenge_bind_address: Option<String>,
    },
}
```

### Certificate Validation and Renewal

Lightbulb automatically validates certificates and triggers renewal when:
- Certificate is expired
- Certificate expires within 30 days
- Certificate file is missing or invalid

For self-signed certificates, renewal regenerates the certificate automatically. For existing certificates, check your certificate provider's renewal process.

### Security Considerations

1. **File Permissions:** Ensure certificate and key files have restrictive permissions:
   ```bash
   chmod 600 /path/to/privkey.pem
   chmod 644 /path/to/fullchain.pem
   ```

2. **Self-Signed Certificates:** Not suitable for public-facing production servers. Browsers will show security warnings. Use only for:
   - Development environments
   - Internal networks with trusted clients
   - Testing scenarios

3. **Reverse Proxy Setup:** For production, consider using a reverse proxy (nginx, Caddy) to handle TLS termination:
   - Reverse proxy manages certificates (Let's Encrypt, commercial CA)
   - Lightbulb runs with TLS disabled behind the proxy
   - Proxy forwards traffic to Lightbulb's HTTP endpoint

4. **Port Requirements:** 
   - Port 80 required for ACME HTTP-01 challenges
   - Port 443 standard for HTTPS
   - Custom ports supported (e.g., 8443 for development)

### Testing TLS Configuration

```bash
# Test HTTPS endpoint
curl -k https://localhost:8443/health

# Test HTTP-to-HTTPS redirect
curl -v http://localhost:8080/health
# Should return 301 redirect to https://localhost:8443/health

# Verify certificate details
openssl s_client -connect localhost:8443 -showcerts
```

### Troubleshooting

**Issue:** "Certificate validation failed"
- **Solution:** Check certificate file paths and permissions. Ensure certificate is valid and not expired.

**Issue:** "Address already in use"
- **Solution:** Another service is using the HTTPS port. Change `https_bind_address` or stop the conflicting service.

**Issue:** "ACME challenge failed"
- **Solution:** Ensure port 80 is accessible from the internet. Check firewall rules and DNS configuration.

**Issue:** Browser security warning with self-signed certificates
- **Solution:** This is expected behavior. For development, add exception in browser. For production, use certificates from a trusted CA.

## Multi-GPU Inference

**Not available.** The tensor/pipeline/hybrid parallel code (`distributed_cache`, `pipeline_parallel`, `tensor_parallel`) was deleted with the candlelight removal (PR #195) and has not been rebuilt on Fuel. Only the plain `multi_gpu::{config, topology}` types remain (configuration and device-topology discovery); nothing serves a request across several GPUs. The history is in `ROADMAP.md` (M3.6, marked superseded) and `docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md`; `docs/MULTI_GPU_INTEGRATION.md` and `docs/M3_6_MULTI_GPU_ARCHITECTURE.md` describe the removed design.
