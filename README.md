# lightbulb (WIP)

An ML inference and training library and server, written in Rust, exposing an
OpenAI-compatible HTTP API.

## Status

Working and under active development. The server builds, starts, and serves
completions; the library carries unit tests plus integration suites that
drive the real HTTP surface against a local checkpoint.

It is **not** released and the API is **not** stable.

## CPU-only quickstart

Run a chat model on the CPU through the API server. No GPU, database or API key is needed. Building and downloading the model need the network; serving does not.

You need:

- a Rust toolchain with edition 2024 support, `git`, `curl` and a C/C++ compiler (the build compiles C and C++ code);
- on Windows, the MSVC C++ build tools (Visual Studio Build Tools, "Desktop development with C++"). The commands are bash syntax, so run them in Git Bash;
- about 2.2 GB of disk for the model, plus about 2 GB of build output and the downloaded crates;
- about 16 GB of free memory for this model. The server's preflight counts about 6.9 GB (weights as f32, and the KV cache), which matches the 6.9 GiB the process measured resident once loaded; answering a chat request then took it to a **peak of 15.3 GiB** (peak working set; peak commit the same).
- on an 8 GB machine, do not expect this quickstart to work: the peak is about twice the physical memory, so expect heavy paging or an out-of-memory failure. It has not been tried on one.

CMake and NASM are not required: on Windows with the MSVC tools the release build succeeded with neither available. Elsewhere this has not been checked. The timings and sizes here come from one Windows machine with an existing Rust setup.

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

Compiler warnings print first. `/health` can answer before the model has finished loading (about 10 to 40 seconds on that machine). A warning that authentication is off is expected.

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
- a **`.gguf` file** is read as GGUF. It must be named with its extension; a folder that contains a `.gguf` file is not read as GGUF. `lightbulb-cli pull <repo>:<quant>` downloads one. For example (about 640 MB), after the build in step 1:

```bash
./target/release/lightbulb-cli pull Qwen/Qwen3-0.6B-GGUF:Q8_0 --models-dir ./models
```

  Then start the server as in step 3 with `LIGHTBULB_DEFAULT_MODEL=Qwen3-0.6B-Q8_0.gguf`. Its memory preflight reported 16.22 GB (mostly KV cache), far more than the file size.

With a server running, `./target/release/lightbulb-cli --url http://127.0.0.1:8080 list` shows its models.

`QUICKSTART.md` has the authenticated, database-backed setup.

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
every op runs there. This README does not cover building with those features:
its build commands and prerequisites are for the CPU-only build.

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

Run these in a clone (quickstart step 1). The integration suites need setup that
this README does not cover.

Full build parallelism ICEs rustc on some machines here and surfaces as
misleading `rlib format` or `E0786 paging file` errors that look like unrelated
bugs. This was diagnosed by elimination; `-j 4` is the standing workaround.

## Models

The server reads `LIGHTBULB_MODELS_DIR` only (see the quickstart above). The
test suite resolves model directories in this order, a convention shared across
these projects:

1. `$LIGHTBULB_MODELS_DIR`
2. `$MODELS_DIR`
3. `C:\Models`

## Experimental switches

| Variable | Default | Effect |
|---|---|---|
| `LIGHTBULB_PREFIX_SHARING` | on | A request splices a live donor's KV blocks for a shared block-aligned prompt prefix instead of prefilling it again. `0`/`false`/`off` (or any other value than `1`/`true`/`yes`/`on`) switches it off. Hybrid models never share. Prefix-hit *detection* (the `cache_stats` counters) runs either way. Library users set `ApiConfig::model_prefix_sharing` or pass `EngineOptions` to `ModelRunner::start_with_options`; only the binary reads the variable. |
| `LIGHTBULB_ALLOW_OVERSIZE_MODEL` | off | `1`/`true`/`yes`/`on` loads a model even when the serving GPU reports its weights cannot fit. Without it a GPU load whose on-disk weight size exceeds the available VRAM is refused; on the CPU the same finding only logs a warning and loads (free RAM is soft). Library users set `ApiConfig::model_allow_oversize` or `EngineOptions::allow_oversize_model`. |
| `LIGHTBULB_DEVICE` | `auto` | Which device serves: `auto`, `cpu`, `cuda:<n>`, `vulkan:<n>`, or a case-insensitive part of a device name (`p40`). `auto` is the CPU with no CUDA device, the one CUDA device if there is one, and with several the one with the most **total** memory (the runners-up are logged). An explicit selector naming a device that is absent, or a name matching several, is an error that lists the devices; it never falls back to the CPU. The list comes from Fuel's device inventory: CUDA devices with the `fuel-cuda` feature, Vulkan devices with the `vulkan` feature; ROCm waits on Fuel. `auto` never chooses a Vulkan device: ask for one with `vulkan:<n>` or its name (a name both backends list means the CUDA entry). Vulkan serving has been seen on one setup only (TinyLlama 1.1B Q4_0 on an RTX 4070 Laptop GPU, Fuel 0.94.2, same text as the CPU); its speed has not been measured. `LIGHTBULB_CUDA_DEVICE_INDEX=n` still works and means `cuda:n`; setting both is an error, and a non-numeric index is now an error instead of silently meaning card 0. |

Pin checkpoint fixtures by revision. A plain `git clone` of a Hugging Face repo
tracks its default branch and moves under you on `git pull`, which silently
invalidates recorded measurements.

## Documentation

Current design and planning work lives in:

- `docs/superpowers/specs/` — design documents
- `docs/superpowers/plans/` — implementation plans
- `docs/API.md` — the HTTP API
- `docs/DEPLOYMENT.md` — running a server others can reach
- `docs/MIGRATION.md` — what to change when upgrading
- `docs/ARCHITECTURE.md` — how a request travels through the server
- `docs/TUNING.md` — what each performance setting changes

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

## TLS/SSL Configuration

**For embedders only.** TLS is configured through the library's `ApiConfig::tls`.
The `lightbulb` binary has no flag, environment variable or config file for it and
always serves plain HTTP; to put HTTPS in front of the binary, use a reverse proxy
(nginx, Caddy) and keep the binary on loopback.

### Self-signed certificate (development)

A complete program (it also needs `anyhow` and `tokio` with `macros` and
`rt-multi-thread` as dependencies). It serves HTTP on 8080 and HTTPS on 8443,
without authentication, on loopback only:

```rust
use std::sync::{Arc, Mutex};

use lightbulb::api::{ApiConfig, ApiServer};
use lightbulb::engine::{MemoryAwareScheduler, memory_aware_scheduler::MemoryAwareConfig};
use lightbulb::tls::{CertificateSource, TlsConfig};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let config = ApiConfig {
        bind_address: "127.0.0.1:8080".to_string(),
        no_auth: true, // no database: only accepted on loopback
        enable_admin_api: false,
        enable_audit_log: false,
        tls: TlsConfig {
            enabled: true,
            cert_source: CertificateSource::SelfSigned {
                common_name: "localhost".to_string(),
                san_list: vec!["localhost".to_string(), "127.0.0.1".to_string()],
                cert_dir: "./certs".into(),
            },
            https_bind_address: Some("127.0.0.1:8443".to_string()),
            force_https: false,
        },
        ..Default::default()
    };
    let scheduler = Arc::new(Mutex::new(MemoryAwareScheduler::new(
        MemoryAwareConfig::default(),
    )));
    ApiServer::new(config, scheduler).await?.serve().await?;
    Ok(())
}
```

The certificate and key are written to `cert_dir` as `cert.pem` and `key.pem`,
valid for one year, and reused; one with 30 days or less left is replaced at the
next start. Browsers warn about self-signed certificates.

The other sources below are values for the same `tls` field. `TlsConfig::default()`
is TLS off.

### Existing certificate files

```rust
let tls = TlsConfig {
    enabled: true,
    cert_source: CertificateSource::Existing {
        cert_path: "/etc/letsencrypt/live/example.com/fullchain.pem".into(),
        key_path: "/etc/letsencrypt/live/example.com/privkey.pem".into(),
    },
    https_bind_address: Some("0.0.0.0:443".to_string()),
    force_https: false,
};
```

PEM files, read once at start. Their expiry is not checked and they are not
renewed or reloaded: that is for whatever issued them. Restrict the key file's
permissions.

### ACME/Let's Encrypt (HTTP-01)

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
    force_https: false,
};
```

**Features:**
- Serves a valid certificate already cached as `acme_cert.pem`/`acme_key.pem` in `cert_dir`
- Otherwise issues one over HTTP-01 (the account credentials are kept in `cache_dir`) and caches it
- Installs the ring crypto provider explicitly at startup
- Renews while running (see Status)

**Status:** issuance is tested against a local test CA (`tests/pebble/README.md`), not against a public CA; a running server checks every 12 hours and replaces a certificate that has 30 days or less left, without a restart (a failed renewal is logged at ERROR, retried hourly, and the current certificate stays in service; renewal against a CA has not been run end to end). A start whose renewal fails serves the cached certificate while it is unexpired. The CA must reach `challenge_bind_address` on plain HTTP (port 80 by default). If issuance does not succeed and no valid certificate is cached, the server does not start rather than serve a self-signed certificate you did not ask for; `allow_self_signed_fallback: true` opts in to a self-signed certificate for the first domain (logged at WARN on every start). For a certificate behind Caddy or nginx use `CertificateSource::Existing`.

**Use case:** Production deployments without reverse proxy, direct internet-facing servers

### `force_https` and the HTTP port

With TLS enabled, both listeners run. `https_bind_address: None` derives the HTTPS
address from `bind_address` (`:8080` becomes `:8443`).

- With `force_https: false` (the default) the HTTP port serves the whole API in
  plain text as well.
- `force_https: true` redirects only requests that arrive over HTTP: they get
  `308 Permanent Redirect` to the host the request named, on the HTTPS port.
  A single `X-Forwarded-Proto: https` skips the redirect only when the peer is loopback
  or listed in `trusted_proxies`.

### Testing it

These work against a running program built like the one above, **not** against
the `lightbulb` binary:

```bash
curl -k https://localhost:8443/health   # OK
curl http://localhost:8080/health       # OK (force_https is false)
openssl s_client -connect localhost:8443 -showcerts   # needs openssl
```

If ACME issuance does not succeed, check that the CA can reach the challenge
address (port 80) and that DNS points at this machine.

## Multi-GPU Inference

**Not available.** The tensor/pipeline/hybrid parallel code (`distributed_cache`, `pipeline_parallel`, `tensor_parallel`) was deleted with the candlelight removal (PR #195) and has not been rebuilt on Fuel. Only the plain `multi_gpu::{config, topology}` types remain (configuration and device-topology discovery); nothing serves a request across several GPUs. The history is in `ROADMAP.md` (M3.6, marked superseded) and `docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md`; `docs/MULTI_GPU_INTEGRATION.md` and `docs/M3_6_MULTI_GPU_ARCHITECTURE.md` describe the removed design.
