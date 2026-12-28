# Changelog

## 0.48.0 — **BREAKING**: `persistant` 0.30; dependency bumps; FlashAttn decode parity test

The public field `pg_backend: Option<persistant_sqlx::PgBackend>` now takes the `persistant-sqlx` 0.30 type. Also bumped: `mlmf-*` 0.13, `jsonschema` 0.67, `persistant` and `persistant-relational` 0.30, `kiss-ref-core` and `kiss-ops-vocab` 0.10, `httpant-client` 0.10, the whole `baracuda` family to alpha.313 (moving the driver alone did not compile under `fuel-cuda`), and `tokio`, `uuid` and `thiserror`. `tokenizers` 1.0 is held for its own port. New `tests/gpu_flashattn_decode_parity.rs` compares bf16 decode with f32 on CUDA (ROADMAP C2). Verified locally: the clippy gate, `cargo test` without the two live-server load tests (1277 passed), `cargo check --features fuel-cuda --all-targets`, `cargo deny`.

## 0.47.7 — ignored-test disposition: `SemanticSearch::with_query_embedder`, served-driver bench example

Every remaining `#[ignore]` now has a disposition (ROADMAP C1c1..C1c8). `SemanticSearch::with_query_embedder` (new) lets `test_semantic_search_score_threshold` run with a deterministic embedder, so that test is no longer ignored. `bench_served_driver_steps` became `examples/served_driver_bench.rs` over a `#[doc(hidden)]` `served_driver_step_timings`. `quantized_llama_gguf_serves_a_coherent_completion` was re-measured at Fuel 0.101.1 and passes (137 s); its stale ignore text is corrected. `selfhosted.yml` gains a step that runs the four model-dependent ignored lib tests and asserts four passed; the PostgreSQL step in `ci.yml` asserts `1 passed`. The `#[ignore]` count is 69. Verified locally: `scripts/clippy_gate.py`, `cargo doc`, and the lib suite (1031 passed, 0 failed, 5 ignored).

## 0.47.6 — logit_bias is applied

`logit_bias` on `/v1/chat/completions` and `/v1/completions` now changes the sampling instead of being refused. The request's map of token id (a string) to a bias in `[-100, 100]` is passed to Fuel 0.101, which adds it to the logits before temperature and the top-k, top-p and min-p filters; the reported logprobs stay those of the unbiased distribution. A bad key, a value outside the range or a map of the wrong shape is a 400 with the reason, and so is a token id outside the tokenizer's vocabulary on a non-streaming request (a stream reports it as an error event, because its headers are already sent). `null` and `{}` change nothing.

Verified on the tiny test model: +100 on a token greedy would not pick makes every step choose it, -100 removes the token greedy picks, and an id past the vocabulary is rejected at admission. No real checkpoint has been run with a bias.

Fuel is pinned to 0.101.1 (from 0.101.0); the lockfile and the third-party licence list are refreshed to match.

## 0.47.5 — Fuel 0.101.0; echo + logprobs scores the prompt

The Fuel pin moves from 0.95.2 to 0.101.0 (all 12 `fuel*` entries), with a full `cargo update`. Fuel 0.101.0 adds a `logit_bias` field on `SamplingParams` (lightbulb sends none and still refuses one at the API) and `capture_prompt_logprobs` / `take_prompt_logprobs`.

`/v1/completions` with `echo: true` and `logprobs: N` used to be a 400; it now scores every prompt token (C4, the input to a perplexity measurement). The response lists the prompt tokens first, then the generated ones; the first token and any token whose KV was reused from a shared prefix have a `null` logprob, and a prompt token has no alternatives (`top_logprobs` is `null` for it). `max_tokens` must still be at least 1. Verified: `cargo test --lib` passes (1028, 7 ignored); a tiny-model test checks each prompt-token score against a separate session's logprob for the same token; no real checkpoint has been scored yet.

## 0.47.4 — Tests, docs

The GPU tests pass in the default run: `nomic_gpu` serialises on a process-wide card lock, its memory-delta test moves to its own binary (`tests/nomic_gpu_served.rs`, helpers in `tests/nomic_support/mod.rs`), and `gpu_paged_vs_contiguous_per_token` loses `#[ignore]` and names its own arm (PlanOnce, capture off, both arms, one sequence) unless `LB_PLAN` is set. New `CLAUDE.md` carries the nvcc `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` rule (board 682 D). ROADMAP: the C2 FlashAttention blocker is retracted (Fuel registers a CUDA decode arm, f16/bf16, `seq_q == 1`, read at Fuel 7c9d7d758, not run) and D5 is split into D5a-D5d. No `src/` change.

Verified on an RTX 4070 laptop with the nvcc define set locally: CUDA 13.3, `nomic_gpu` 5/5 twice, `nomic_gpu_served` 2/2 twice, the paged test passes; CUDA 13.5.79 with cuDNN 9.29 (cold build, new worktree path), all three pass. These tests are `fuel-cuda`-gated and do not run on GitHub.

— lane: lightbulb

## 0.47.3 — CI

The `deny` job's cargo-deny action is repinned to the fix that restores the Docker action's `--all-features` default (coderipper 0.52.7); the job name, the checks and `deny.toml` are unchanged.

## 0.47.2 — Cargo.lock refresh, sharded GGUF checked end to end, blocker text re-checked against Fuel 0.95.2

**Dependencies.** `Cargo.lock` refreshed within the existing requirements (58 crates, none a requirement change); `docs/THIRD_PARTY_LICENSES.tsv` regenerated with CI's command (677 to 673 rows). `cargo test --locked --lib`: 1024 passed, 7 ignored.

**Error text.** The `UnsupportedDtype` message no longer cites fuel#489 as the blocker (Fuel 0.95.2 has the BF16-weight matmul): it says BF16 weights are served with `LIGHTBULB_SERVING_PRECISION=bf16` (SafeTensors directories), that a per-request `dtype` is not wired, and that F16 weights and BF16/F16 activations are not supported. The accepted values are unchanged.

**Checked, no code change.** A two-shard GGUF (SmolLM2-135M Q8_0, split with the new `scripts/split_gguf.py`) loads and returns the same greedy text as the unsplit file (CPU, 16 tokens, one prompt). ROADMAP B1, B2, B5, B11 and C5 rows updated; B2 is blocked on Fuel (`PagedDecodeModel` exists only for the Llama, Llama3, Qwen3 and Laguna types).

## 0.47.1 — CI

The `deny` job runs cargo-deny from the checksummed release binary of CodeRipper's composite action (cargo-deny 0.20.2, SHA-256 checked, no Docker Hub pull, which throttles) instead of the EmbarkStudios Docker image. The job name, the checks and `deny.toml` are unchanged.

— lane: coderipper

## 0.47.0 — **BREAKING**: the `lightbulb_result` response field is removed; CI compiles the `vulkan` feature; a local benchmark history for `decode_step_bench`

**BREAKING:** a chat completion no longer carries the top-level `lightbulb_result` field (`ChatCompletionResponse::lightbulb_result`
and the JSON key are gone). A request with `lightbulb.output_contract` still runs its validate-and-retry loop and returns the final
attempt's text in `choices[0]` with `usage` over every attempt, but the response no longer reports `parse_success`, `attempts`,
`latency_ms` or the parsed `output`. Migration: a client that read `lightbulb_result` and needs a guaranteed shape sends the
standard `response_format` (`json_object` or `json_schema`) and parses `choices[0].message.content` itself. No in-repo
consumer read the field outside its own tests (searched `git ls-files`: `chat.rs`, `contracts/`, docs); the contract test now
asserts the key is absent.

No CI job built the `vulkan` feature, so a change that broke it would have passed every check. The Linux job now
compiles the library and tests with `--features vulkan`. It compiles only: hosted runners have no GPU. CUDA is not
covered, because a hosted runner has no CUDA toolkit.

Also records in `ROADMAP.md` (I1) a greedy comparison of Laguna XS 2.1 with llama.cpp on one prompt.

`decode_step_bench` keeps a local benchmark history when `LB_BENCH_HISTORY` names a file: it appends one JSON line per
run and prints the change since the last run of the same model file, device, prompt length and step count.

New, opt-in: `LIGHTBULB_SERVING_PRECISION=bf16` serves a SafeTensors-directory model with bf16 projection matrices and a
bf16 KV pool (about half the bytes of each); the default stays `f32` and every existing golden is unchanged. bf16 runs Fuel's
promoted regime (155 promoting casts per realize on TinyLlama 1.1B per Fuel, different accumulation), so its logits differ.
A `.gguf` ignores it. Verified on a tiny synthetic model on CPU only (its own frozen tokens, alone and batched); no real-model
memory, speed or divergence measurement yet. An unknown value refuses to load.

`persistant`, `persistant-sqlx` and `persistant-relational` move from 0.28.4 to 0.29.6 (no source change was needed; the library and test targets compile and the 1024 library tests pass; the Postgres tests need a database and were not run locally).

## 0.46.0 — **BREAKING**: a non-empty `logit_bias` is a 400; tool history reaches the model; an upgrade guide

`/v1/chat/completions` and `/v1/completions` refuse a `logit_bias` with any entry. It was silently ignored, so the
output was not biased and nothing said so. `null` and `{}` are still accepted. For library users, `ExtraSampling`
has a new public field, `has_logit_bias`.

Multi-turn tool use on `/v1/chat/completions`: an assistant message with `tool_calls` may now carry `content: null`
or no `content` (both were refused), and earlier `tool_calls` and tool results reach the model's chat template when
the follow-up request offers no tools or sets `tool_choice: "none"` (only `role` and `content` did). Requests with `lightbulb.output_contract` keep them
too, on every attempt.

`docs/MIGRATION.md`: what to change when upgrading, for the breaking releases since 0.29.0 that ask something of an
operator or a library user (ROADMAP D2), written from this file; no upgrade was run from it.

Two comments corrected: `check_admission` does count live sessions, and the memory preflight says why it counts
Laguna's mapped expert weights in full.

Fuel 0.95.2 (from 0.95.0), which adds a CUDA kernel binding for Laguna's stacked experts; no model was run on CUDA. Laguna S 2.1 (Q4_K_M) was run on the CPU: it generates, at about 5 seconds a token on a 63 GiB machine.

Tests: batched and alone output are now compared on a real GGUF (`LIGHTBULB_GGUF`), also as a self-hosted workflow step.

## 0.45.0 — **BREAKING**: Fuel 0.95.0; a device plan for Laguna S 2.1; `ConnectionPool::get` fixed; deployment, architecture and tuning guides

A note on what serving Poolside's Laguna S 2.1 needs (ROADMAP I1), written from the Q4_K_M file's header and Fuel 0.94.2's
source. Nothing was run.

`ConnectionPool::get` no longer returns "Connection pool exhausted". Only a pool made with `max_size` 0 could return it; that
pool now calls `create`, like any other with nothing idle. `max_size` limits idle connections, as documented. `get` also
releases the pool's lock before it calls `create`, so a slow `create` no longer blocks other callers.

`docs/DEPLOYMENT.md`: running a server others can reach (ROADMAP D2), written from the source. `QUICKSTART.md` no longer asks for
`sqlx migrate`, and names the `fuel-cuda` feature and the pinned toolchain.

`docs/ARCHITECTURE.md`: how a request travels through the server and which library modules it does not use (ROADMAP D2).

`docs/TUNING.md`: what each performance setting changes, written from the source; nothing was measured (ROADMAP D2).

Fuel 0.94.2 to 0.95.0 (breaking in Fuel). The measurements this entry cites were taken before the bump.

## 0.44.0 — **BREAKING**: the client address behind a trusted proxy is read from the right of `X-Forwarded-For`

With `LIGHTBULB_TRUSTED_PROXIES` set, the per-address limiters now use the right-most `X-Forwarded-For` entry that is not a
listed proxy, across every header line. Before, they used the first entry of the first line, which is not necessarily the one
the proxy added. Behind a chain of proxies, list every proxy in `LIGHTBULB_TRUSTED_PROXIES`.

## 0.43.1 — Vulkan serves a model

With the `vulkan` feature and `LIGHTBULB_DEVICE=vulkan:<n>`, a model now loads and serves (Fuel 0.94.x; before, the
device was refused at load). Seen on one setup: TinyLlama 1.1B Q4_0 on an RTX 4070 Laptop GPU gave the same text as
the CPU on two prompts. Speed has not been measured, and no other card or model has been tried.

## 0.43.0 — **BREAKING**: Fuel 0.94.2; mlmf 0.12.5

The Fuel crates move from 0.93.0 to 0.94.2 (`fuel::Device` is part of the public API) and the mlmf crates from
0.12.3 to 0.12.5. No source change was needed.

The real Laguna XS 2.1 Q4_K_M GGUF completes on the CPU with Fuel 0.94.1 (peak working set 22.2 GB on a 64 GB machine). With
Fuel 0.93.0 it loaded but no completion was obtained.

## 0.42.1 — GGUF `laguna` (Poolside Laguna) is served

- A GGUF declaring `general.architecture = "laguna"` now loads and serves through the paged decoder that Fuel
  0.93.0 provides for it (ROADMAP I1), instead of being refused by name. Both end-of-turn ids stop generation.
- The memory preflight counts Laguna's quantized matrices as Fuel keeps them, and its KV cache from
  `head_count_kv` and `key_length`.
- Verified on a synthetic checkpoint (F32 and Q4_K) through the HTTP API
  (`tests/gguf_synthetic_serving.rs`). The real XS 2.1 file loads; no completion has been obtained from it yet.

## 0.42.0 — **BREAKING**: Fuel 0.93.0; prefix sharing on by default; byte-level GGUF tokenizers add BOS

Fuel 0.93.0 (from 0.92.0).

Prefix sharing is now ON by default (#227): `LIGHTBULB_PREFIX_SHARING` unset, `ApiConfig::default()` and `EngineOptions::default()` (so also `ModelRunner::start`) share. `0`/`false`/`off`, or any value other than `1`/`true`/`yes`/`on`, switches the variable off. Hybrid models still never share; prefix retention stays off (`0` blocks).

A GGUF with a byte-level BPE tokenizer (`tokenizer.ggml.model = gpt2`) now follows its `add_bos_token` and `add_eos_token` (ROADMAP B22); only `laguna` did before. When `add_bos_token` is absent, `llama-bpe` (Llama 3) adds BOS, as its `tokenizer.json` does, and the other `pre` values do not. This changes the prompt ids of `/v1/completions` and of chat templates that do not write BOS themselves, on `llama-bpe`, `command-r` and `deepseek` GGUFs. `gguf_bpe_tokenizer_fidelity` now compares ids with special tokens on for `llama-bpe` and `laguna`: the `llama-bpe` pair disagreed on all 134 cases before and on none after.

Also removes an internal working record that did not belong in the repository.

## 0.41.0 — **BREAKING**: Fuel 0.92.0; Vulkan device selection; the Laguna tokenizer

The Fuel crates move from 0.89.6 to 0.92.0 (`fuel::Device` is part of the public API). No source change was needed.

With the `vulkan` feature, `model_fuel::device::select` now lists Vulkan devices and acts on `LIGHTBULB_DEVICE=vulkan:<n>` or a device name (ROADMAP F6); until now it ignored them. **No model serves on Vulkan yet**: Fuel cannot yet make a tensor on a Vulkan device (seen with 0.89.6 on an RTX 4070 Laptop GPU with TinyLlama 1.1B Q4_0, which the CPU serves), so choosing one is refused at load with that reason. `auto` still chooses CUDA or the CPU and never Vulkan, and a name both backends list means the CUDA entry. The load preflight reads the Vulkan device's listed total memory.

Preparation for serving Poolside Laguna (ROADMAP I1; **no Laguna model serves yet**, Fuel has no paged decoder for it). A GGUF with `tokenizer.ggml.pre = laguna` now rebuilds its tokenizer: the splitting rule from `poolside/Laguna-XS-2.1`'s `tokenizer.json`, `<think>`, `<tool_call>` and the other user-defined tokens kept by a decode that skips special tokens, and the BOS token prefixed. Checked against that `tokenizer.json` on the XS Q4_K_M GGUF: 0 disagreements over 134 cases, with and without BOS. `general.architecture = laguna` is refused by name with the reason, and the GGUF loader code reads `eot_token_id` as a second EOS id for it.

## 0.40.0 — **BREAKING**: GGUF version 1 files are no longer read; headers are read by `mlmf-gguf` (ROADMAP B13)

`src/gguf/parser.rs` is now a thin layer over the `mlmf-gguf` crate (`mlmf-core` and `mlmf-ggml` become direct dependencies). This follows the 2026-11-10 ruling that GGUF version 1 is not supported.

- **Version 1 is refused** with "GGUF version 1 is not supported; versions 2 and 3 are", even when Fuel's reader could open the file. The derived-merges allowlist entry whose only verified file was a version 1 file is removed.
- A repeated metadata key now keeps its **first** value (it kept the last), in both `metadata()` and `lightning_metadata()`.
- The tensor directory alone is refused, with metadata still available, when it cannot be read, when a tensor's ggml type is unknown or its shape does not fit the type, or when `general.alignment` is declared but is not a `uint32` power of two. An unknown type used to be listed with its raw code. A repeated tensor name now lists the first record only.
- A file declaring more than 65,536 metadata keys is not read by this parser.
- Metadata arrays may nest 64 deep (was 8), and any non-zero byte reads as a true boolean (values above 1 were refused).

Verified with tests built on synthetic files (`src/gguf/parser.rs`).

## 0.39.3 — docs: ROADMAP F11 retired

ROADMAP row F11 (the AWQ qwen3 reference test) is retired. The test on the archive branch drives `AwqQwen3` and `load_awq_llama`, deleted in 0.16.0 (#195), so it cannot be finished as written. The independent AWQ reference under `scripts/awq_reference/` stays. Docs only; checked by the roadmap tests.

## 0.39.2 — rustls builders move to `builder_with_provider`

rustls 0.23.49 deprecates `ClientConfig::builder`, `ServerConfig::builder` and `ring::default_provider`. The HTTPS listener and the ACME code now build their configs with `builder_with_provider` and the ring provider from one helper, `acme_issue::crypto_provider`, the only place the deprecated ring constructor is named (allowed there once: ring has no post-quantum key exchange, and `aws-lc-rs` stays out of the build on purpose). The provider is unchanged, so TLS behaviour is too. The clippy `deprecated` ceiling goes from 10 to 0; the other ceilings tighten to today's counts. Verified with the ACME renewal and issuance tests and the full test suite.

## 0.39.1 — Cargo.lock refreshed to the latest compatible releases

`cargo update` on the lockfile: transitive crates move to their newest releases within their declared ranges. Nothing in `Cargo.toml` changes, so the public API and the minimum Rust version are untouched. Fourteen crates stay one release behind so the PR stays under the diff limit: `windows-registry` 0.6.1, `zune-core` 0.5.1, `ahash` 0.8.12, `email_address` 0.2.9, `simd_cesu8` 1.2.0, `ipnet` 2.12.0, `anstyle-parse` 1.0.0, `crossbeam-utils` 0.8.22, `const-oid` 0.10.2, `unicode-width` 0.2.2, `rustc-hash` 2.1.3, `tracing-core` 0.1.36, `quinn-udp` 0.5.15 and `flate2` 1.1.9. rustls 0.23.49 deprecates `ClientConfig::builder`, `ServerConfig::builder` and `rustls::crypto::ring::default_provider`, so the clippy `deprecated` ceiling goes from 4 to 10; moving those call sites to `builder_with_provider` is a separate change. `docs/THIRD_PARTY_LICENSES.tsv` is regenerated. Verified with the full pre-PR gate list.

## 0.39.0 — **BREAKING**: direct dependencies moved to their latest major releases

Moved to the latest release: base64 0.23, httpant-client 0.9, jsonschema 0.65, kiss-ops-vocab and kiss-ref-core 0.7,
metrics 0.25, metrics-exporter-prometheus 0.19, minijinja and minijinja-contrib 3, parking_lot 0.13, the persistant
crates 0.28, rand 0.10, refinery 0.10, reqwest 0.13 (rustls without a bundled crypto provider; the CLI installs ring),
sha2 0.11, sysinfo 0.40, tokenizers 0.23 and tower-http 0.7.

Visible changes:
- `SharedSystemMetrics` is now `Arc<Mutex<Option<sysinfo::System>>>`: sysinfo 0.40 can fail to read a system. On such
  a machine `/metrics` omits the two memory gauges, and `/v1/lightbulb/admin/metrics` and
  `/v1/lightbulb/admin/scheduler/stats` answer 503 (documented in `docs/openapi.json`).
- Public tokenizer types follow tokenizers 0.23; errors setting a GGUF tokenizer's normalizer or special tokens are now
  returned instead of dropped.
- Chat templates run on minijinja 3 (objects are built with `Value::from_pairs`; whitespace trimming is configured
  through the syntax builder). Rendered prompts are unchanged: the template test suites pass.

Verified with the CI test command on Windows, CPU. No GPU run and no real-checkpoint run.

## 0.38.0 — **BREAKING**: Fuel 0.89.6 and mlmf 0.12.3

Fuel 0.87.0 -> 0.89.6 (every `fuel-*` crate this project names) and mlmf 0.11.49 -> 0.12.3. Public items that take or
return Fuel types are now on 0.89.6, which is why this is breaking. No source change was needed.

Verified with the CI test command on Windows, CPU. No GPU run and no real-checkpoint run.

## 0.37.2 — docs: an OpenAPI description of the HTTP API

`docs/openapi.json` (OpenAPI 3.1, hand-maintained) describes the routes the server serves: the OpenAI-compatible
and Ollama-shaped endpoints, the admin API, the reserved extension routes that answer 501, and health and metrics
(ROADMAP A11). It is a file in the repository; no route serves it. A test fails when its paths or methods differ
from the router's. The request schemas in it are not checked by that test.

## 0.37.1 — fix: GGUF tensor helpers return an error for sizes and offsets that do not fit

`quantization::gguf_ops::extract_tensor_bytes`, `extract_tensor_f32`, `calculate_model_size` and
`get_all_tensor_metadata` now compute tensor sizes and positions with checked arithmetic, and return an error when a
value does not fit or the tensor reaches past the end of the file.

## 0.37.0 — **BREAKING**: `CompletionRequest` gains `best_of`; more public items documented; `dequantize_tensor` accepts input at any address

Doc comments for the public items of the GGUF parser, the model-runner types, adaptive provider selection, checkpoint
metadata, the context cache and connection pool, the `/v1/completions` response types, the quantization formats,
conversation history, query-analysis errors and operators, and the slot pool (ROADMAP G5). A doc comment that sat on a
private helper now sits on `create_checkpoint`, and the quantization module header now says which two formats it
converts.

The remaining undocumented public items in the library are documented too, including decomposition, context
compression, GPU interconnect topology, device selection, model loading and download, the `/api/embed` and `/v1/models`
types, and prefix-cache statistics. The library now warns on a public item without documentation, and the clippy
gate rejects the warning.

`quantization::dequantize_tensor` no longer requires its input bytes to be aligned, and an element count too large for
the data is always returned as an error. Both have tests; the alignment test failed before the change.

`ModelMemoryProfile::total_bytes_per_request` is deprecated: it returns the same value as
`kv_cache_bytes_per_request` (ROADMAP G6).

`/v1/completions` honours `best_of` (`1..=8`, otherwise a 400; it was silently ignored): that many candidates are
generated one after another and the one with the highest mean token log-probability is returned.
`usage.completion_tokens` counts all of them. Breaking only for code that builds the public `CompletionRequest`
struct field by field (ROADMAP A5). Tested against a stub runner, not a real model.

Test-only: output contracts now run in CI through a real model runner on a synthetic checkpoint, as does a check that a longer prefill predicts what the decode steps predicted (ROADMAP C1); ragged-length batches are checked
against solo runs (ROADMAP C2).

`serde` is updated to 1.0.230; 1.0.229 was yanked.

## 0.36.4 — documentation, text handling

Doc comments for the public items of the KV policy adapter, chat template resolution, relevance search,
context injection and metadata scheduling (ROADMAP G5). They state which behaviour is still a placeholder and
which settings are not enforced. In relevance search, length limits on text now end on a character boundary.

## 0.36.3 — GGUF reader limits

The GGUF header reader now does all its reads through one bounds-checked helper and applies explicit limits to the sizes
and nesting it takes from a file. Files that load today load unchanged. Covered by new unit tests.

## 0.36.2 — test and docs only

The admin scheduler-stats test no longer fails when other processes move system memory by more than 10% between its
two readings: it samples memory on both sides of the request and retries a reading that falls outside that bracket.

Every public item in `src/api/admin.rs`, `src/api/openai/chat.rs`, `src/api/openai/embeddings.rs`,
`src/engine/mod.rs` and `src/engine/production_providers.rs` now has a doc comment (ROADMAP G5): `-W missing-docs`
on the library goes from 666 warnings to 472. The `production_providers` docs also no longer claim real embeddings or
web search: its vectors are hash-derived placeholders, its search results are mock data, and its file watcher only
reports changes the caller records.

## 0.36.1 — internal module cycles removed

The remaining five module cycles that CodeRipper's MOD-002 reported are gone (ROADMAP G3, G7 to G9): in
`engine`, `multi_gpu`, `api`, `model_fuel`, and between `tls` and the ACME modules. Code moved between
modules without behaviour changes, and every public path is unchanged.

## 0.36.0 — **BREAKING**: `execute_contract_with_runner` and `ModelRunner` moved

`execute_contract_with_runner` moved from `lightbulb::contracts::executor` to `lightbulb::api::openai::contract_runner`.
Its signature is unchanged. This removes the dependency of `contracts` on `api` (ROADMAP G1).

`ModelRunner` moved from `lightbulb::engine` (and `lightbulb::engine::model_runner`) to `lightbulb::model_fuel::model_runner`.
Its methods are unchanged, and the job, option and error types stay in `engine::model_runner`. This removes the dependency of `engine` on `model_fuel` (ROADMAP G2).

## 0.35.1 — Fixed

The memory preflight now counts a SafeTensors model's weights as the f32 they are loaded as, read from the files'
headers, instead of by their size on disk. A bf16 checkpoint was under-counted by half (TinyLlama 1.1B: 2.05 GB
reported against about 4.10 GB loaded), so a GPU that cannot hold the weights could pass the check.

## 0.35.0 — Laguna 2.1 chat support: its template renders, `enable_thinking`, reasoning returned apart from the answer, tool calls parsed; `tojson` and numbers match `transformers`

Chat templates that use the `transformers` `{% generation %}` tag, such as those of Laguna XS 2.1 and S 2.1, failed to
parse in minijinja. The tag now renders its body. Checked: both templates render the same text as `transformers` 5.27.0
over three conversations, one with tools (`tests/chat_template_laguna.rs`). No Laguna model was loaded or run.

`tojson` in a chat template now writes what `transformers` writes, for every model: `{"a": 1}` rather than
`{"a":1}`, `<`, `>`, `&` and `'` unescaped, and `ensure_ascii` and `indent` accepted. A template that used `tojson`
(typically for tool definitions) now produces a different prompt.

Numbers in tool definitions and tool-call arguments reached a chat template as a map,
`{"$serde_json::private::Number": "2"}`, because a dependency enables serde_json's `arbitrary_precision`. They now
reach it as numbers (the Laguna test renders integer and float arguments).

`/v1/chat/completions` accepts `chat_template_kwargs` with `enable_thinking` and `preserve_thinking` (booleans), bound
as variables of the checkpoint's chat template; left unset, the template's own default applies. Any other key is now
an error (it was silently ignored). `ChatCompletionRequest` has the new field `chat_template_kwargs`.

For a checkpoint with the Laguna (`poolside_v1`) template, `/v1/chat/completions` returns the model's reasoning as
`reasoning_content`, apart from `content`, streamed and not, and reads its
`<tool_call>NAME<arg_key>…</arg_key><arg_value>…</arg_value></tool_call>` tool calls. History messages may carry
`reasoning_content` (or `reasoning`) for the template to show. `ChatMessage` has the new fields `reasoning_content` and
`reasoning`. Tested against a stub model; no Laguna model was loaded or run.

## 0.34.0 — **BREAKING**: Fuel 0.87.0

Take Fuel 0.87.0 (from 0.75.0). Breaking because Fuel types are part of lightbulb's public API and a pre-1.0 minor
bump of Fuel is incompatible with 0.75. No lightbulb source change was needed: all targets compile unchanged.

ROADMAP gains section I, rows I1-I4, for serving Poolside Laguna XS 2.1 and S 2.1 (load path, `{% generation %}`,
`enable_thinking`, `poolside_v1` parsers). Rows only; nothing is implemented.

Also takes serde_json 1.0.157 (from 1.0.151) in `Cargo.lock`, and regenerates `docs/THIRD_PARTY_LICENSES.tsv`.

## 0.33.0 — **BREAKING**: Fuel 0.67.0 to 0.75.0

- **Dependencies:** every `fuel*` requirement moves from 0.67.0 to 0.75.0. Breaking for library consumers because
  Fuel types appear in this crate's public API. The lock also takes baracuda `0.1.0-alpha.250`. No source change was
  needed. `cargo check --all-targets` passed with default features, with `fuel-cuda` and with `vulkan`; those two are
  compile checks, with no CUDA or Vulkan run.

## 0.32.0 — **BREAKING**: `force_https` believes `X-Forwarded-Proto` only from loopback or a listed proxy; persistant 0.18

In 0.29.4 through 0.31.1, with TLS and `force_https` enabled, a plain-HTTP request was served without the redirect, whoever sent it, in two ways: it carried `X-Forwarded-Proto: https`, or its request line named an absolute `https://` target. Both now count only from loopback or an address in `trusted_proxies` (`LIGHTBULB_TRUSTED_PROXIES`), and a request with more than one `X-Forwarded-Proto` value is redirected. A reverse proxy on another host must be listed.

The redirect goes to the host the request named, on the HTTPS listener's port (it was `https://localhost/<path>` for HTTP/1.1); a request naming no usable host gets 400.

`persistant`, `persistant-sqlx` and `persistant-relational` move from 0.17.1 to 0.18.40 (they require Rust 1.94; the pinned toolchain is 1.98.0). The lockfile also moves `capant` from 0.1.0 to 0.1.16.

0.31.2 was merged but not published. Its changes ship in this release:

A server with an ACME source now checks its certificate every 12 hours and replaces one with 30 days or less left without a restart: the TLS config takes its certificate from a swappable resolver, and the challenge tokens go into the handler the server's own router answers from (a challenge address the server already holds is not an error). An attempt is limited to 10 minutes, a certificate another process wrote to the same directory is picked up at the next check, and the task stops when the server does. A failed renewal is logged at ERROR, retried hourly, and the current certificate stays in service; a start whose renewal fails serves the cached certificate while it is unexpired, where it used to refuse.

A cached certificate chain is read the same way whether or not its base64 is padded.

A cached key that does not belong to the cached certificate is treated as nothing cached, and the cached key file is owner-only on Unix.

Verified by unit tests (a real in-memory TLS handshake before and after a swap; the renewal window; the failure paths; chains with and without padding). Against the local Pebble CA (not a public one) a second certificate was issued while another listener held the challenge port; the 12-hour loop itself has not been run against a CA. Fixed on the way: the challenge responder was aborted without being waited for, so the port could still be held when the server bound it.

Added `GET /v1/lightbulb/admin/model/info` (admin-only): the default model name and, per held model, its kind, whether it can answer now, and which tier resolved its chat template.

`force_https` redirects only requests that arrive over HTTP.

README: quickstart moved ahead of Building and now states the measured peak memory; the TLS section is marked embedder-only and rewritten against the real `TlsConfig` (the earlier snippets named fields that do not exist; the new ones compile); a real `lightbulb-cli pull` example; `/models/` is ignored by git.

## 0.31.2 — ACME renewal while running; admin model/info

A server with an ACME source now checks its certificate every 12 hours and replaces one with 30 days or less left without a restart: the TLS config takes its certificate from a swappable resolver, and the challenge tokens go into the handler the server's own router answers from (a challenge address the server already holds is not an error). An attempt is limited to 10 minutes, a certificate another process wrote to the same directory is picked up at the next check, and the task stops when the server does. A failed renewal is logged at ERROR, retried hourly, and the current certificate stays in service; a start whose renewal fails serves the cached certificate while it is unexpired, where it used to refuse.

A cached certificate chain is read the same way whether or not its base64 is padded.

A cached key that does not belong to the cached certificate is treated as nothing cached, and the cached key file is owner-only on Unix.

Verified by unit tests (a real in-memory TLS handshake before and after a swap; the renewal window; the failure paths; chains with and without padding). Against the local Pebble CA (not a public one) a second certificate was issued while another listener held the challenge port; the 12-hour loop itself has not been run against a CA. Fixed on the way: the challenge responder was aborted without being waited for, so the port could still be held when the server bound it.

Added `GET /v1/lightbulb/admin/model/info` (admin-only): the default model name and, per held model, its kind, whether it can answer now, and which tier resolved its chat template.

`force_https` redirects only requests that arrive over HTTP.

README: quickstart moved ahead of Building and now states the measured peak memory; the TLS section is marked embedder-only and rewritten against the real `TlsConfig` (the earlier snippets named fields that do not exist; the new ones compile); a real `lightbulb-cli pull` example; `/models/` is ignored by git.

## 0.31.1 — bench: context-count harness and a CUDA-contexts-opened counter

Adds `model_fuel::device::cuda_devices_opened()`, a counter of CUDA devices (each a new CUDA context in Fuel) opened at the two places that call `CudaDevice::new`, and `examples/context_count_bench.rs`, which loads, serves the same greedy prompt on, and unloads (join) one model N times, printing CUDA devices opened, median TTFT and decode tok/s, and a read-only `nvidia-smi` line sampled after each cycle (`LB_SAME_ENGINE=1` is the no-reload control). ROADMAP B18 records the context counts read from the code. Nothing in serving reads the counter.

## 0.31.0 — **BREAKING**: Fuel 0.67.0 and hf-hub 1.0

Takes Fuel 0.67.0 for every `fuel-*` dependency (was 0.60.0). The lockfile moves with it: `hf-hub` 0.5.0 to 1.0.0 (with the
`hf-xet` crates it pulls), `unpopped-vocab` 0.66.26, the `mlmf-*` crates 0.12.3 and the Baracuda line to
`0.1.0-alpha.246`. Fuel 0.67.0 loads `llama`-architecture GGUF attention rows in Hugging Face order (fuel#750), so such files load different weights than before.

`docs/FRESH-EYES-TRIAL.md` now opens by saying the 0.30.1 trial was not fully isolated (auto-loaded workspace rules and memory index; repository URL given by the task). With it, TinyLlama (Q8_0, Q4_0, Q4_K_M) and SmolLM2-360M (Q8_0) GGUF files each answered one chat prompt correctly on CPU (one run per file; not a quality benchmark).

## 0.30.2 — docs: fresh-eyes README trial recorded; quickstart states clone, memory and timing

Adds `docs/FRESH-EYES-TRIAL.md` (one agent run of the 0.30.1 README quickstart: pass, with its gaps) and fixes five gaps in the quickstart: the clone command, memory (preflight 4.80 GB, about 6.9 GiB measured), build time and disk, CPU reply time, and Windows build prerequisites; also warnings and Ctrl+C. Docs only.

## 0.30.1 — api: a loaded SafeTensors chat model is listed by /v1/models; README quickstart rewritten

With a models directory, `GET /v1/models` listed only `.gguf` files and embedding models, so a loaded SafeTensors chat model was missing (`data: []`) although it answered requests; every loaded chat model is now listed (test red first). `cargo run` starts the server (`default-run`). The README quickstart names a model, a pinned download, the expected output and the two model layouts; its model files and requests were run on CPU on Windows.

## 0.30.0 — **BREAKING**: `CertificateSource::Acme` gains `challenge_bind_address`; ACME issuance over HTTP-01 (tested against a local test CA)

When no valid ACME certificate is cached, the server now issues one over HTTP-01 (`src/acme_issue.rs`): the account credentials are kept in `cache_dir`, the plain-HTTP challenge responder from slice 1 binds `challenge_bind_address` (new `Option<String>` field on `CertificateSource::Acme`, default `0.0.0.0:80`, `#[serde(default)]`; a struct-literal construction must add it) and the certificate is cached. If issuance does not succeed the server does not start unless `allow_self_signed_fallback` is set. The ring crypto provider is installed explicitly at startup. instant-acme gains its `hyper-rustls` feature (Cargo.toml +1 feature; the crate is already in the lock). Tested against a LOCAL Pebble test CA (`tests/pebble`, both images pinned by digest, loopback-only directory; the test prints a SKIPPED notice when `LIGHTBULB_PEBBLE_URL` is unset, so hosted CI shows the skip and the box's self-hosted runner runs it); NOT tested against any public CA; the success arm of the certificate path is exercised through `acme_issue::issue`, not through the server entry point. Renewal while running is not built.

## 0.29.6 — admin: GET cache/policy reports the prefix-cache policy this process runs

Adds a read-only admin route `GET /v1/lightbulb/admin/cache/policy` (same admin check as the other admin routes: no key is 401, a user key 403): `prefix_sharing`, `prefix_retention_blocks`, `prefix_retention_effective` (a budget AND prefix sharing on, the engine's own rule), `kv_block_tokens` and `retention_max_depth_blocks`. `KV_BLOCK_SIZE` and `RETENTION_MAX_DEPTH` become `pub(crate)` (the route is in a different module of the same crate) so it reads the engine's values instead of copies. No general config route: the configuration holds connection settings. Authorisation is covered by tests that attach the key info directly, not by a test through the real authentication layer. Tests (a 501 stub first, then the handler): admin-only with non-default values, the effective rule with both controls (budget with sharing off, sharing with a zero budget), and the unauthenticated refusal. Also restores the doc comment of the system_metrics test, which an earlier insertion had split.

## 0.29.5 — gguf: the parser reads GGUF v1 headers (u32 widths)

`parse_gguf` now accepts GGUF v1 (counts, string lengths, array lengths and tensor dimensions are `u32`; tensor offsets stay `u64`), so `tinyllamas-stories-260k-f32.gguf` (48 tensors, 18 KV pairs, 512-token vocabulary; the last tensor ends exactly at the end of the file) has readable metadata, tokenizer and tensor directory. Fuel's reader still refuses v1, so its tensors cannot be loaded: the file stays unservable. Test first: the synthetic v1 header test returned "Unsupported GGUF version: 1" before the change. The version-gate tests now refuse version 4; `gguf_dtype_census` reports a v1 refusal by the live reader as its own row instead of a dtype refusal. Corpus (34 files): sweep 28 rebuilt / 6 refused (was 27 / 7); dtype census 14 accepted, 1 version-refused, 0 dtype-refused.

## 0.29.4 — tls: ACME HTTP-01 challenge responder is answered before the HTTPS redirect and authentication (slice 1, no issuance yet)

Adds `tls::with_acme_challenge`, which mounts the existing `AcmeChallengeHandler` as the outermost layer, and wires it into `serve` only when TLS is enabled with an ACME certificate source. A CA validates over plain HTTP, so `/.well-known/acme-challenge/{token}` must not be redirected to HTTPS or require an API key. Tests (red first: 308 where 200/404 were expected): a known token is 200 with its key authorisation over plain HTTP, an unknown token is 404, any other path (including another `.well-known` path) is still redirected. No issuance flow adds tokens yet, so every token is 404 today; nothing was run against any CA. The `serve` wiring is not covered by a test.

## 0.29.3 — api: POST /api/embed (Ollama shape) over the shared embedding core; typed refusal for a model with no embedding head

Adds the Ollama-shaped `POST /api/embed` (input string or list, `dimensions`, `truncate`, `options`/`keep_alive` accepted; response `embeddings`, `total_duration`, `load_duration`, `prompt_eval_count`; error body `{"error": ...}`), mounted with the OpenAI API under the same switch and authentication. It shares `validate`/`build_response` with `/v1/embeddings`, whose model lookup is now a shared helper with unchanged wording. A chat model or any model with no embedding head is a 400 `does not support embeddings`. Stub encoder; no real vectors; no parity vs Ollama (not measured). Deviation: `truncate=true` over-length is a 400 (the server does not truncate yet). Tests: 5 new route tests (red first: 501 skeleton) and the 7 existing `/v1/embeddings` route tests.

## 0.29.2 — docs: A8 ACME design note (HTTP-01 first, redirect exemption, swappable certificate, test plan)

Adds docs/A8-ACME-DESIGN.md and points the ROADMAP A8 row at it. States what exists at e477df2 (instant-acme 0.8.5 already a dependency, AcmeChallengeHandler unused, one-shot ServerConfig, no redirect exemption, default HTTP port 8080), the decisions proposed, a test plan with no real CA in CI, and what is not measured: nothing was run against any CA. Docs only.

## 0.29.1 — admin: GET /v1/lightbulb/admin/system/info; cache stats total_size_bytes reports the KV pinned by retained prefixes

Adds a read-only admin route `system/info` (lightbulb version, the serving device the loader chose or null, the configured prefix-retention budget), behind the same admin-role check as the other admin routes (a user key gets 403). `cache/stats` `total_size_bytes` was always 0; it is now the KV bytes the retained prefixes pin (pinned blocks x the model bytes per KV block, an upper bound; 0 with retention off, the default). The prefix_sharing_bench prints it. Tests: system/info is admin-only and reports real values (retention set to 7 so a hardcoded 0 fails); the engine publishes pinned x block bytes and resets on clear (red first: 0 vs 4000). One real-model reading in ROADMAP: 26,542,080 B = 36 blocks on SmolLM2-135M, an upper bound.

## 0.29.0 — **BREAKING**: `CertificateSource::Acme` gains `allow_self_signed_fallback`; ACME with nothing cached now refuses instead of serving self-signed

ACME acquisition is not implemented, and `get_acme_certificate` used to substitute a self-signed certificate with only a log line. It now returns an error unless the new `allow_self_signed_fallback` (default `false`, `#[serde(default)]`) is set; with it set the fallback is generated and logged at WARN on every start. A valid cached `acme_cert.pem`/`acme_key.pem` is served either way. Tests: refuse by default (red first: the old code returned a certificate), opt-in serves, cached cert served without the opt-in, flag defaults to false. README ACME section corrected (it documented fields that do not exist). Library API only: no CLI or environment setting reaches ACME today.

## 0.28.6 — docs: A6 embeddings routes design note (Ollama /api/embed, what Fuel can and cannot serve)

Adds docs/A6-EMBEDDINGS-ROUTES-DESIGN.md and a dated A6 ROADMAP line recording that the PM superseded the 2026-10-25 deferral (AS RELAYED by pm-kernels; not a decision of this lane, and the PM's own words were not read). Findings from Fuel (pooled vectors only for stella_v5/nvembed_v2; no GGUF encoder loader) are tabulated; the /api/embed shape is cited from Ollama docs/api.md; what is not measured is listed. Docs only.

## 0.28.5 — test: retention pinned-block accounting is checked against the pool; ROADMAP records the KV cost

Adds a test that compares RetainedStore::pinned_blocks with the blocks the pool actually holds after the donor departs (control: retention off returns all blocks); measured equal on the tiny model. ROADMAP P0-1 (a) records the per-model KV cost as arithmetic and what is still unmeasured. Test and docs only.

## 0.28.4 — fix: quantize_tensor/dequantize_tensor on Q4K is a typed error, not a panic

`dequantize_tensor` and `quantize_tensor` called `ggml-quants` 0.1.0 `Q4K`, whose `quantize`/`dequantize` are `todo!()`, so any Q4_K input panicked; both arms now return an error naming Q4K and the reason, and the module doc example no longer uses it. Tests pin every unsupported dtype (12) in both directions with Q4_0/Q8_0 as the positive control. ROADMAP re-measures the "four unopenable GGUFs" (now one: GGUF v1) and the dtype holes. Library API only: nothing in serving calls these functions.

## 0.28.3 — docs: ROADMAP records the GPU prefill profile; bench LB_ARMS knob

ROADMAP P0-1 (a) now says why the GPU retention run is inconclusive: Fuel paged prefill is one token per forward and launch-bound (nsys, n=1, SmolLM2-135M f16). `prefix_sharing_bench` gains `LB_ARMS=off|on` (run one arm, for profiling) and prints the device it chose. Example and docs only.

## 0.28.2 — docs: ROADMAP records the prefix-retention slice 5 measurements

ROADMAP P0-1 (a) now holds the slice 5 numbers: CPU n=5 on SmolLM2-135M (retained sharer 2.9 s vs 129.5 s cold, control 0.977x, bit-identical) and a GPU run that is stated as inconclusive (CPU-class timings, device not named in the long run). Docs only; no code change.

## 0.28.1 — prefix retention chain depth 64 -> 256 blocks; bench knob and CPU measurement (not breaking)

The retained chain registered at most 64 blocks per prompt; measured on a ~1149-token prompt (71 blocks) that left ~125 tokens to prefill and cost 23-40 s to first token against 5-6 s with the whole prefix (SmolLM2-135M Q8_0, CPU, n=1, a loaded shared machine). `RETENTION_MAX_DEPTH` is now 256 blocks. `examples/prefix_sharing_bench` gains `LB_RETENTION_BLOCKS` (use a small `LB_DONOR_NEW` so the donor is gone when the sharers arrive). ROADMAP P0-1 (a) records the numbers and their limits: one repetition, a no-share control that differed 1.125x between arms, no GPU number.

## 0.28.0 — **BREAKING**: deps: Fuel 0.59.0 -> 0.60.0 (all fuel-* pins)

All `fuel-*` pins move from 0.59.0 to 0.60.0. Fuel's own CHANGELOG calls 0.60.0 a dependency re-pin (baracuda alpha.231, cuda-seam 0.61.0, unpopped-vocab 0.61.10, fireline 0.12, onemkl 0.6.1) that is breaking only because Fuel re-exports types from those crates; it lists no API change and nothing about `InferenceContext` or the weight residency. No lightbulb source changed. Verified on the CPU build: `cargo check --all-targets` clean; `cargo test --lib` 942 passed, `nomic_reference` 7, `pull_resume` 2; clippy_gate exit 0; `cargo tree -d` shows one copy of every fuel-*, unpopped-vocab, fireline, baracuda and onemkl crate (the lock takes unpopped-vocab 0.60.32 -> 0.61.10 and fireline-grammar 0.12.0). NOT verified: the CUDA build and the GPU tests (the residency path through `InferenceContext`, the served-on-CUDA gate), which need a full baracuda alpha.231 rebuild; the full `cargo test --no-fail-fast` result is stated in the PR.

## 0.27.0 — **BREAKING**: `ApiConfig.model_prefix_retention_blocks` and `EngineOptions.prefix_retention_blocks` added; prefix retention slices 1-4 (off by default)

Prompt prefixes can outlive their donor: `model_fuel::prefix_retention` (`PrefixSource`, a bounded LRU `RetainedStore` that evicts deepest-first so a chain stays prefix-closed, typed refusals that evict nothing), `BlockPrefixIndexFor::with_seed` (model/adapter identity in the chain key; empty seed = the existing key), and `adopt`/`owned_by`/`remove_key_owned`. The serving driver queues a finished-prompt chain and, after each step, registers it with Fuel's `register_prefix` (a refusal means the blocks are not filled yet and leaves the pool untouched, so the deepest registration is the readiness probe), then moves the index entries from the live donor to the retained chain so `mirror_departure`'s `forget_donor` no longer ends reuse. The budget is 0 at every construction site today (retention OFF, behaviour unchanged); the env var, eviction under pool pressure and measurements are slices 3-5 (`docs/PREFIX-CACHE-DESIGN.md`).

Verified: 7 store/key unit tests plus 3 driver tests (a second identical prompt after the donor finished takes a real splice with a completion bit-identical to a cold one; control: retention 0 is a cold admit; `cache_clear` drops the retained prefixes). Mutants: shallow-first eviction and never-evicting each fail 2 store tests; skipping the index hand-over fails the driver test. Not measured: any TTFT or GPU number.

Slice 3 (same fragment): eviction under pool pressure. Fuel's paged admission is optimistic (exhaustion surfaces as that session's `Failed`), so `try_admit` checks free blocks up front and evicts retained prefixes LRU-first, deepest first, until the request fits (`a_live_request_evicts_retained_prefixes_instead_of_failing`; control: the same tight pool without the rule fails the request; a request that fits evicts nothing; removing the rule fails the first test). Known limit: a prompt whose session finishes in its prefill step (`max_new` 1) is never retained.

Slice 4: `LIGHTBULB_PREFIX_RETENTION_BLOCKS` (default 0 = off; needs `LIGHTBULB_PREFIX_SHARING`; a bad value or a count without sharing stops startup), plumbed through `ApiConfig`, `StartParams` and `EngineOptions` to the driver (0 for models where sharing is refused, e.g. hybrids). `cache_stats` `entries`/`evictions` follow retained entries; an admin read of pinned blocks is not built. The chain key is the token chain: one driver serves one model with its own pool and no adapter exists in the serving path, so no cross-model or cross-adapter hit is possible today; `BlockPrefixIndexFor::with_seed` is there for when one does.

**Migration:** `ApiConfig` literals add `model_prefix_retention_blocks: 0` or end with `..ApiConfig::default()`; `EngineOptions` literals add `prefix_retention_blocks: 0` or use `..Default::default()`.

## 0.26.1 — embedding CUDA arm keeps its weights resident (InferenceContext); ROADMAP F11/F12 rows

The `/v1/embeddings` CUDA arm realizes through Fuel's `InferenceContext` on one held device, the only realize path that consults the per-device weight residency (fuel-tensor `const_residency`); `Tensor::realize_f32_cuda`, which it used before, never does and re-uploaded all 112 weights (546,926,592 bytes) on every request. Measured on an RTX 4070 Laptop (nomic-embed-text-v1.5, 13 tokens, `tests/nomic_gpu.rs`): request 1 uploads=112 hits=0 (2762 ms), request 2 uploads=112 hits=112, i.e. nothing uploaded (1128 ms; the old path's warm mean was 2277 ms, n=3 vs n=1, same box, other lanes also on the GPU). `NomicEmbedder::weight_residency()` reports (hits, uploads, resident bytes), and dropping the encoder clears the device's residency (fuel's unload call) so the card gets the memory back; another model on that device re-uploads its own weights next time. Control: a CPU encoder reports no residency; the test failed before the change (all counters 0). ROADMAP F11 (AWQ qwen3 reference test) and F12 (paged-prefix-sharing wip) record two stale remote branches.

A CUDA realize error or panic in the embedding arm is now an `EmbeddingError(Internal)` carrying the cause (test `a_realize_failure_is_a_typed_internal_error_not_a_panic`), not a panic of the request. **Measured limit:** unloading a CUDA embedding model through the real manager frees only part of its memory (741 MiB loaded, 608 MiB after): the CUDA context and Fuel's pool keep the rest. Each encoder owns its own Fuel device, so dropping one leaves another encoder's resident weights in place (test `dropping_one_encoder_leaves_another_encoders_weights_resident`); the cost is one weight copy per encoder per card. The served-on-CUDA test must run alone (Fuel's pool keeps memory across tests in one process). Added by pm-assist from the lane's READY.

## 0.26.0 — **BREAKING**: `ApiConfig.embedding_device` and `Unloaded.runner` added (exhaustive pub structs)

`/v1/embeddings` can run on CUDA: `LIGHTBULB_EMBEDDING_DEVICE=cpu|cuda[:n]` (default cpu; needs a `fuel-cuda` build). An unavailable device stops startup or answers HTTP 500 naming it, never a silent CPU run; `vulkan` is refused by name (not built in). `/v1/models` reports `lightbulb_device`. Unloading an embedding entry now reports "n/a (no runner thread: embedding entry)" (admin `runner`, manager log) instead of reading like a failure; `runner_joined` is kept. Also: GPU nomic gate and measurements, F1 resume proof against a local Range server, `docs/PREFIX-CACHE-DESIGN.md` (design only).

**Migration:** `ApiConfig` literals add `embedding_device: EmbeddingDevice::Cpu` or end with `..ApiConfig::default()`; exhaustive matches or destructures of `registry::Unloaded` add the `runner: RunnerOutcome` field (or `..`). Verified: gpu-run test (cuda +1029 MiB vs cpu +0 MiB, cosine 1.000000 over HTTP both), `Cuda(99)` gives HTTP 500 naming 99, resume served 42,278,585 B vs a restart control's 67,108,864 B. UNMEASURED: per-request weight upload share.

## 0.25.0 — **BREAKING**: Fuel 0.57.0 -> 0.59.0 (all fuel-* pins); public API carries fuel types

All eleven `fuel-*` pins move to 0.59.0 (`unpopped-vocab` follows in the lock, 0.58.5 -> 0.60.32). Fuel's 0.58.0 and 0.59.0 BREAKING entries are dependency takes (onemkl, baracuda, cuda-seam, unpopped-vocab, fireline) in types that lightbulb's own code does not construct, so no source change was needed; but lightbulb's public API names fuel types, so the take is breaking for lightbulb's consumers. Verified: `cargo check --all-targets` clean; one copy of every `fuel-*` crate (`cargo tree -d`); the CI test command passes 1144 tests; the nomic gate ran against the real checkpoint (cosine 1.000000 on every reference sentence, Matryoshka widths included). Not run: any GPU path.

Breaking for consumers: `gguf::{TensorInfo, Value}`, `to_device` -> `fuel::Device`, `fuel::DType` in `memory::utils`, and the `fuel_transformers` / `fuel::Device` fields in `model_fuel::loader` now name fuel 0.59 types.

## 0.24.14 — docs: ROADMAP F3 marked done for nomic-embed-text-v1.5, with its limits

ROADMAP row F3 said "scheduled (design note)" after #343 and #345 shipped `/v1/embeddings`. It now says what shipped, where it was verified (local, with the checkpoint; hosted CI skips the gate) and what is not done or not measured. Documentation only; no code or version-bearing file changed.

## 0.24.13 — F3: `POST /v1/embeddings` serving nomic-embed-text-v1.5 (safetensors), with Matryoshka `dimensions`

`POST /v1/embeddings` is live over the slice-1 core. A models directory may now hold an embedding model as a DIRECTORY of Hugging Face files (`model.safetensors`, `tokenizer.json`, `config.json` with `model_type: nomic_bert`); the manager loads it on demand and evicts it like a chat model, `GET /v1/models` lists it with `lightbulb_kind: "embedding"` (a chat model's JSON is unchanged), and a request naming a chat model, or a chat request naming an embedding model, is a 400 that says so. Only nomic-embed-text-v1.5 is supported (a directory of any other architecture is neither listed nor loaded); Ollama's GGUF embedders are NOT loadable (Fuel has no GGUF encoder path). Errors: 400 for a bad request (unknown model, wrong kind, token-id input, empty or over-long input, a bad `encoding_format`, a `dimensions` the model was not trained for), 500 for a model-side failure (a non-finite vector, a wrong width). Credit: the model is nomic-ai/nomic-embed-text-v1.5 by Nomic AI, Apache-2.0, https://huggingface.co/nomic-ai/nomic-embed-text-v1.5; the weights are never in this repository.

**Fixed in passing (found while adding the embedding kind):** `ModelRegistry::entry()`, the lookup every chat handler uses, returned the first entry by name, so an embedding model that sorts before the chat model would have answered chat requests with no runner. It now skips embedding entries (a test goes red without the filter).

`dimensions` follows the model card (README.md at revision e9b6763023c6, lines 2676-2734): layer-norm the FULL 768 vector (no affine, eps 1e-5), slice, L2; the native width is mean pooling then L2 with no layer norm. Widths 64, 128, 256, 512.

**Verified (local, not in hosted CI):** against reference vectors from the model's own fp32 ONNX export run by onnxruntime 1.32.0 (not sentence-transformers with `trust_remote_code`; `tools/gen-nomic-reference.py`, fixture `tests/fixtures/nomic-embed-text-v1.5-reference.json`, checkpoint revision e9b6763023c6, sha256 in its PROVENANCE.txt): all 5 sentences reach cosine 1.000000 at 768, and all 20 sentence-by-width pairs reach >= 0.999 at 64/128/256/512; a pooling control (CLS 0.90-0.94, last-token 0.85-0.91 against the mean's 1.0); position invariance and summed usage; and the whole server path (models directory, manager loading on demand, the route, `/v1/models`) over the real checkpoint, cosine 1.000000. CPU, f32, debug build, Windows; 5 short sentences.

**Not verified, and limits:** hosted CI has no checkpoint, so `tests/nomic_reference.rs` skips there with a printed reason (a failure under `LIGHTBULB_REQUIRE_MODEL=1`; a failure, never a skip, when `NOMIC_EMBED_DIR` is set but incomplete); no CI download was added. The tokenizer shares its method with the reference (the same `tokenizer.json`), so it is cross-checked by token count only. The layer norm changes the cosine by only about 1e-5 on these sentences, so the reference comparison cannot prove that step is present; a hand-computed unit test pins it. No GPU run, no long inputs, no batching beyond a loop of single sequences.

## 0.24.12 — **BREAKING**: Fuel 0.56.1 -> 0.57.0 (NaN logit row is a typed error; greedy ties take the first index)

Every `fuel-*` pin moves from 0.56.1 to 0.57.0 (crates.io). Read: the fuel v0.57.0 CHANGELOG. **What broke: nothing compiled differently** (`cargo check --all-targets`, no source change: Lightbulb calls neither `sample_logits` nor `spec_argmax` directly). **What changed in behaviour:** a default-sampling request (no top_p, penalties or logprobs) whose model produces a NaN logit now fails with HTTP 500 instead of being answered with a token picked from the row (Fuel's published `sample_logits` did that from 0.19.1 to 0.56.1), and greedy ties take the FIRST index (was last). Lightbulb's greedy output can differ from the previous release on a row with tied maxima. Verified: the new test `a_nan_logit_row_fails_a_default_sampling_request_instead_of_picking_a_token` (temperature 0 and 0.7, each with a NaN-free control served 200); `cargo test --tests` with the CI skip list: 40 binaries, 1109 passed, 0 failed, 62 ignored; no golden needed regenerating. Not verified: CUDA/Vulkan builds, self-hosted tests, a real checkpoint.

## 0.24.11 — F3 slice 1: `/v1/embeddings` core (not routed yet)

`src/api/openai/embeddings.rs`: request and response types, input validation (string, string array, token arrays; empty and over-long inputs and a wrong `dimensions` width are errors, never truncation), `encoding_format` float and base64, `dimensions`, usage counts, and a stub embedder behind a trait. The route is NOT wired: it needs an embedding kind in the model registry, which is slice 2 (safetensors nomic-embed-text through Fuel's `lazy_nomic_bert`, design: `docs/F3-EMBEDDINGS-DESIGN.md`). Verified: 9 unit tests (`cargo test --lib api::openai::embeddings`). Not verified: any real model, any HTTP call.

## 0.24.10 — Fuel 0.47.32 -> 0.56.1 (all fuel-* pins, `mlmf-*` 0.11.49)

Every `fuel-*` pin moves from 0.47.32 to 0.56.1 (crates.io; the first release since 0.47.32; `unpopped-vocab` 0.47.0 -> 0.58.5, one copy in `Cargo.lock`). Read: the fuel v0.56.1 CHANGELOG Breaking sections, 0.48 to 0.56. **What broke: nothing compiled differently; `cargo check --all-targets` passes with no source change.** What touches Lightbulb:

- `fuel-transformers` `sample_argmax` now returns a typed `Err` on a NaN logit. Lightbulb never calls it (serving samples inside `fuel-inference`), but its own `model_fuel::generate::argmax` skipped NaN silently, so the shipped decode loop `generate_greedy` now uses the new `try_argmax` (NaN or empty row = `Err`, first index on ties); `argmax` stays as the NaN-skipping reference the goldens pin. Two unit tests, with the legacy `argmax` as the control.
- Open, reported to Fuel: a request with default sampling extras takes `fuel::lazy::sample_logits` (`max_by` over `partial_cmp`), which still picks a token from a NaN row; only requests with sampling extras go through `sample_with_params`, which errors on a non-finite logit and reaches the client as a failed session. Not changed here: moving default requests to the params path changes tie-breaking (last index vs first) and would move the goldens.
- Checked, no effect: argmax/argmin NaN rule (CPU, Metal), FlashAttn masked/NaN-row contract, `Tensor::var` divisor, Metal NaN-propagating max/min, `FusedOpParams` new variants, the `mkl` feature removal (Lightbulb names none), IQ `QuantType` variants (no exhaustive match here), sk6 to sk8 structure keys (telemetry feature, unused).

## 0.24.9 — feat: background model pulls with job progress

`POST /v1/lightbulb/admin/models/pull` accepts `"wait": false`: it answers 202 with a job id at once and downloads in the background, and `GET /v1/lightbulb/admin/models/pull/{id}` reports `state`, per-file `downloaded`/`total` bytes and the final result or failing status. Without `wait` the route behaves as before. Tested against the localhost stub Hub (progress, failure status, unknown job 404, 202 and validation order); the real Hub is not run. ROADMAP F1 and F2 rows updated.

## 0.24.8 — F3 scheduled, F4, F7 and F9 closed (docs only)

Docs only: ROADMAP F3 (`/v1/embeddings`) is scheduled with a design note (`docs/F3-EMBEDDINGS-DESIGN.md`); F4 (per-token streamed tool calls) is closed as decided no and recorded in `docs/API.md`; F9 (Cherry capture) is closed as moot; Ollama-native routes (F7, census row 23) are closed as not now (board 514). Decisions: CireSnave board 505, 2026-11-26. No code changed.

## 0.24.7 — maintenance: G4 module splits (MOD-005 outliers cleared), portfolio pin 0.48.1, ROADMAP section H

G4: five verbatim moves with no behaviour change: tool-call handling and the SSE stream builder out of `api/openai/chat.rs`, the `engine/mod.rs` re-exports into two grouped files, `impl ApiServer` into `api/server.rs`, the `serve_*` loaders into `scheduled_llama_engine/serve_loaders.rs`. `coderipper check MOD-005` (0.48.1): four outliers before, none after. CI pin moved to coderipper#375 (installs CodeRipper 0.48.1). ROADMAP gains section H (one row per open docs-drift item) and G4 is marked done.

## 0.24.6 — Q4_K, Q5_K and Q3_K synthetic GGUF encoders (tests)

Test support gains `quantize_q4_k`, `quantize_q5_k` and `quantize_q3_k` (144-, 176- and 110-byte ggml blocks from f32), the input a Q4_K/Q5_K differential against Fuel's Vulkan kernels needs. `tests/gguf_kquant_encoders.rs` decodes their output with a line-for-line port of ggml's dequantisers incl. `_q3_K`'s scale unpacking (llama.cpp 76f186d, MIT; credited in `docs/THIRD_PARTY_NOTICES.md`) and asserts a per-sub-block error bound; seeded bugs (scale/min swapped, high-bit plane or Q3_K `hmask` dropped) must violate it, and encoder mutations (high-bit plane, scale/min packing, nibble order, Q3_K `hmask`, scale high bits, 2-bit field order) each fail the round trip. No library change. The same bytes are also decoded through the published `fuel-quantized` 0.47.32 (`dequant_ggml_bytes`, new dev-dependency from crates.io) and must agree with the ggml port to 1e-5: that is the check the encoders were built for, and it passes for Q3_K, Q4_K and Q5_K.

## 0.24.5 — C1 the metadata differential runs on synthetic GGUFs

The differential test between our GGUF metadata reader and the loaders (`our_metadata_agrees_with_the_loaders_on_synthetic_files`) now has a counterpart that needs no corpus: it writes an F32, Q8_0, Q4_0, Q6_K, templated and chain-output synthetic file and requires both readers to read each and agree key for key (exact count, so an unreadable file fails instead of being skipped). Adding an unreadable file turns it red. The corpus version stays `#[ignore]`d for real files. `the_derivation_never_misses_a_declared_merge_and_over_generates` pins the merge derivation's two measured properties on a hand-checkable vocabulary (never misses a declared merge, over-generates the other valid split), without a corpus; a derivation skipping one-character splits turns it red. Also adds `docs/SELF_HOSTED_TESTS.md` and ROADMAP row C1b: the design for running the real-model `#[ignore]`d tests on the self-hosted runner (environment-gated via `LIGHTBULB_REQUIRE_MODEL` / `LIGHTBULB_REQUIRE_CORPUS`, paths only, a passed-count check, a dispatch-first workflow). Design only; nothing is built. The 12 corpus tests of `spm_derivation_tests` are no longer `#[ignore]`d: they skip without a corpus and fail under `LIGHTBULB_REQUIRE_CORPUS=1`. A new CI gate (`scripts/ignore_census.py`, `docs/ignore-count.txt`) fails when the `#[ignore]` count changes without the recorded number. `selfhosted.yml` is written, dispatch-only and unregistered: it cannot run until a runner exists.

## 0.24.4 — A5 logprobs on streamed chat

A streamed chat request with `logprobs: true` (and `top_logprobs`) now carries each token's entry on that token's own `chat.completion.chunk` (`choices[0].logprobs.content[0]`, the same entry shape as the non-streaming response); the finish chunk carries none, and a request that did not ask has no `logprobs` key on any chunk. Streaming with `response_format`, `lightbulb.output_contract`, or `tools` stays a 400 with `logprobs` (those paths replay a buffered reply). Mechanism: a new `StreamItem::Logprob` sent just ahead of its `Token` for a session that asked, fed by a new `SchedulerDriver::take_step_logprobs`. `StreamItem` is a public enum: a consumer with an exhaustive `match` needs one more arm (the bundled `prefix_sharing_bench` example has it). Verified by a handler test over the SSE frames (which caught that the streaming job was not carrying `logprobs` at all), a runner test, and a real-Fuel driver test (one entry per streamed token, none for a session that did not ask); and `a_synthetic_gguf_streams_logprobs_on_each_token_chunk` runs it through real Fuel, the real runner and the SSE handler over the synthetic GGUF (not a trained model). Completions has no streaming mode. The synthetic GGUF writer gains a Q6_K (K-quant) encoder, so a K-quant file is served in default CI (hidden and feed-forward size are now 256, whole super-blocks); a round-trip test against llama.cpp's layout pins the encoder, because the constant-output model serves the same token even through a wrong layout. A chain-output synthetic GGUF (one-hot embeddings, the output matrix as a next-token table) emits a known sequence and then the EOS, so a stop arriving mid-generation and a cap cutting it short are asserted (ROADMAP C1 EOS timing). Fixed: a stream no longer sends the end-of-sequence token's text (`</s>`) as a final content delta; the stop is the `finish_reason`, as on the non-streaming path (found by the templated-chain test, red first).

## 0.24.3 — A5 logprobs on chat and completions; A4 tool-call history through the chat template; C1/C2 synthetic-checkpoint tests

`logprobs` / `top_logprobs` (chat, `0..=20`) and `logprobs: N` (completions, `0..=20`) now return each generated token's log-probability and its best alternatives, from Fuel's per-session `SamplingParams::logprobs` (values are under the model's own distribution, before temperature, filters and penalties). Chat gets `choices[].logprobs.content[]`, completions get the parallel-array shape with `text_offset`; a stop sequence cuts the entries with the text. Non-streaming only: `logprobs` with `stream`, `response_format` or `lightbulb.output_contract` (chat), and with `echo` (completions), is a 400, as are `top_logprobs` without `logprobs: true` and values above 20. `logit_bias` still has no Fuel type. Verified by a real-Fuel tiny-model driver test (one entry per generated token, greedy picks the top alternative, a session that did not ask records none), a runner mapping test, and handler tests for both endpoints; a real GGUF run is not covered.

- **Review fixes (Pip, #335):** logprob entries now carry `text_len`, the bytes each token adds to the decoded text (a character split across tokens is counted whole), so a stop sequence or a tool call that shortens the returned content drops the entries it cuts or passes, and `text_offset` follows the text. Chat logprobs are built from the content actually returned.

**A4 (tool-call history).** When a request offers `tools` and the checkpoint's own chat template renders them, the conversation now reaches the template with the assistant's earlier `tool_calls` (arguments as an object, as `transformers` passes them) and each tool result's `tool_call_id` and `name`, not only `role` and `content`; before, a follow-up turn that carried a tool result rendered the call and its result as bare text. New `ChatTemplate::render_json_with_tools` takes HF-shaped message values; `render_with_tools` delegates to it and renders as before. Verified on a hand-written template (history reaches it; a history without tool turns renders unchanged) and by dropping the `tool_calls` conversion, which fails the test; not checked against a real model's template on a multi-turn tool conversation. A message's `name` is now passed to the template whenever the request supplies one (HF does the same).

**C1/C2 (tests, CI).** The three `#[ignore]`d `loader_f32` tests (`every_weight_is_f32`, `f32_and_stock_loaders_agree`, `loader_surfaces_eos_and_tokenizer`) and `stepwise_logits_match_the_reference_loop_exactly` now run on the synthetic checkpoint instead of needing a downloaded TinyLlama; they assert loader plumbing, not trained values. Test-only. `fuel_runner_serves_a_default_temperature_completion` (`fuel_engine_http`) also runs on it, in a new CI step (`synthetic`, `--features fuel-engine`); its request named model `tinyllama`, which the server refuses (400), so it could not have passed even with the real checkpoint: fixed to `lightbulb-default` in both tests of that file. `plan_once_vs_replan` (`paged_plan_once`) runs on it as a wiring check (both arms decode, the control holds no plan, the flag takes); its timings are of a toy model. `loads_a_synthetic_checkpoint_from_a_local_dir` (`loader.rs`) is the same load-and-check-config test on the fixture, added beside the ignored real-TinyLlama one, which keeps the real-value assertions. A shared synthetic GGUF header writer (`tests/support/gguf.rs`, moved out of `chat_template_render.rs`, which now uses it) lets `two_runs_over_a_synthetic_corpus_are_byte_identical` run the metadata dump's determinism check without a corpus. `the_sweep_runs_clean_over_a_synthetic_gguf` runs the metadata sibling sweep over one synthetic file (plumbing only; real checkpoints still need the corpus). `an_unverified_pre_tokenizer_is_refused_by_name_on_a_synthetic_gguf` runs the unverified-`pre` refusal on a header-only GGUF (control: a verified `pre` there makes it fail). `the_dtype_gap_guard_holds_over_synthetic_one_tensor_files` runs the dtype-table guard over one-tensor header-only files (the shared writer gained `gguf_bytes_with_tensor`; a dtype outside the table makes it fail). C2: `a_session_emits_the_same_tokens_alone_and_batched_with_others` re-derives the deleted batch-isolation check on the paged driver (tiny Fuel model, greedy). A constant-output synthetic checkpoint (`write_constant_output_checkpoint`: zeroed projections, one favoured output row, so greedy emits one fixed token) gives `api_result_metadata` two tests that run everywhere (`constant_model_a_capped_generation_reports_length_and_its_token_count`, `constant_model_an_eos_stops_the_generation_and_reports_stop`: `finish_reason` and exact `usage` on both endpoints), run by the CI `synthetic` step; the stop test fails when given the non-EOS model. A synthetic GGUF with real F32 tensors (`support/gguf.rs::constant_output_gguf_bytes`) lets `tests/gguf_synthetic_serving.rs` run the GGUF serving path end to end in the default CI test step (header, byte-level tokenizer rebuild, weight load, runner, generation): exact `finish_reason`, `usage` and decoded content for a model that always emits one token, and the stop arm for one that emits the EOS; the same file with every matrix quantised to Q8_0 (norms F32) is served too (`a_q8_0_synthetic_gguf_is_served_and_decodes_the_same_token`), and so is Q4_0 (`a_q4_0_synthetic_gguf_is_served_and_decodes_the_same_token`, the format of the repo's own TinyLlama file), so the quantised load and matmul path runs in CI; the K-quants (Q4_K, Q6_K, ...) are not covered. `a_synthetic_gguf_returns_logprobs` is the first logprobs check through real Fuel end to end (real driver, runner and handler over the synthetic GGUF: one entry per token, token text from the file's vocabulary, logprob ~0 for the dominant token, the requested alternatives), which the PR description had listed as not covered; it is still not a real trained model. `the_ggufs_chat_template_reaches_the_prompt_on_both_paths` checks, on the synthetic GGUF with an embedded `tokenizer.chat_template`, that `usage.prompt_tokens` equals the rendered template's token count on both the non-streaming and the streaming path (and differs from the legacy join's: the file without the template fails it); this is the property `chat_template_e2e`'s two TinyLlama tests probe through model behaviour, which stay ignored. `a_q8_1_gguf_is_refused_by_name_not_served` re-verifies ROADMAP B12 on Fuel 0.47.32: a Q8_1 matrix is refused at model load with an error naming Q8_1 and GAP-125 (still a Fuel gap). `tests/gguf_synthetic_models_dir.rs` runs the models-directory path with the real `FuelLoader` on two synthetic GGUFs (`/v1/models` listing, a request loads its model on demand, a second model loads on the next request and answers as itself, an unknown name is a 400); CPU only, no eviction under memory pressure. **Docs:** `docs/TROUBLESHOOTING.md` (ROADMAP D2's troubleshooting guide): what the server answers when a model name is wrong, memory is short, the queue is full, a load is refused, a request times out, or a tool_choice / response_format cannot be met; messages are quoted from the source.

## 0.24.2 — A4 tools through the checkpoint's own chat template

A request with `tools` now renders them through the checkpoint's own chat template (`ChatTemplate::render_with_tools`, tools bound as the template's `tools` variable) when the template uses `tools` and its rendering names every offered tool; otherwise Lightbulb's injected instruction is used as before. Replies from a natively prompted model are parsed per family (`src/api/openai/tool_parsers.rs`: Llama-3.1 `<|python_tag|>`, Mistral `[TOOL_CALLS]`, Qwen3.5 XML typed by the tool schema, bare JSON); only offered tool names count. Verified by parser unit tests, a Qwen3.5 template fixture, and handler-level tests of both the native and fallback arms. Not covered: no real tool-capable GGUF was run on the native path. Known limit: assistant `tool_calls` and `tool`-role history are not passed to the native template (the raw message carries role and content only), so multi-turn tool use degrades as on the injected path.

## 0.24.1 — A5 `top_k`, `min_p` and `repetition_penalty` on chat and completions

`/v1/chat/completions` and `/v1/completions` accept `top_k`, `min_p` and `repetition_penalty` (the llama.cpp / vLLM names; not OpenAI fields) and pass them to Fuel's `SamplingParams` through `SamplingExtras` -> `try_admit` -> `add_session_with_params`. `top_k < 0`, `min_p` outside `[0, 1]` and `repetition_penalty <= 0` (or NaN) are a 400; `top_k` 0, `min_p` 0 and `repetition_penalty` 1.0 are off, so a request that sets none of them takes the plain sampling path exactly as before. `SamplingExtras` no longer derives `Default` (its off value for `repetition_penalty` is 1.0, not 0.0); it has a hand-written `Default`. Verified by `extra_sampling_validates_and_maps` and the existing extras-reach-the-job tests on both endpoints. Not covered: real GGUF output under these knobs (needs a GPU slot-go), `logprobs` and `logit_bias` (no Fuel type), still open on A5.

## 0.24.0 — **BREAKING**: `ApiConfig::max_request_body_bytes`, `InferenceJob::seed`, `InferenceJob::extras` and a `SchedulerDriver::try_admit` argument added; `LIGHTBULB_MAX_REQUEST_BODY_BYTES`; per-request `seed` (ROADMAP A7, A5)

The request-body cap (still 2 MiB by default, 413 above it) is now configurable: `ApiConfig` gains a public field `max_request_body_bytes`, set from `LIGHTBULB_MAX_REQUEST_BODY_BYTES` (whole number of bytes of at least 1; `0` or a non-number refuses to start, as `LIGHTBULB_AUDIT_RETENTION_DAYS` does). A struct literal of `ApiConfig` without `..Default::default()` stops compiling. Tests: the parser (blank, number, 0, text, negative) and one route answering 200 under a larger cap and 413 under a smaller one with the same body. `docs/CONFIGURATION.md` lists the variable (36 names, 0 missing, 0 extra against `git grep` of `src/`).

Also in this entry (ROADMAP A5): the OpenAI `seed` request field on `/v1/chat/completions` and `/v1/completions`. With `temperature > 0`, the same seed, prompt and settings reproduce the same tokens on the same build and device; greedy ignores it; a negative value is reinterpreted as `u64`; chat `n` runs take `seed + i` so the choices differ yet reproduce. `ChatCompletionRequest`, `CompletionRequest` and `InferenceJob` each gain a public `seed` field, so a struct literal of any of them without `..Default::default()` (or, for `InferenceJob`, with no such option) stops compiling. Verified by three tests with a mutation each: the paged driver (same seed reproduces, other seeds differ, greedy unaffected; mutated to ignore the seed, the reproduce test fails), the runner (`job.seed` reaches `try_admit`), and the HTTP layer (plain, streaming, `n=3` giving 40/41/42, negative; the `n` offset and the streaming literal each mutated, each fails). The `ApiServer` router now also has a test that the configured body cap is the one enforced (mutated to the constant, it fails with 200 for 413). Not covered: a real GGUF model reproducing under a seed (needs a GPU/model slot).

Also (ROADMAP A5): `top_p`, `presence_penalty` and `frequency_penalty` on `/v1/chat/completions` and `/v1/completions` now take effect instead of `top_p != 1` being a 400. `top_p` must be in `(0, 1]` and each penalty in `[-2, 2]`, else 400; a request using none of them takes the unchanged sampling path. They reach Fuel's `add_session_with_params` via a new `SamplingExtras` on `InferenceJob` and a new `extras` argument of `SchedulerDriver::try_admit`, so `InferenceJob` literals and `SchedulerDriver` impls need updating (BREAKING). Six mutants (driver ignores extras, drops `top_p`, drops the presence penalty, API drops `top_p`, runner drops `job.extras`, no range check) each fail the tests on the matching assertion. Still unsupported: `logit_bias`, `top_k`, `min_p`, repetition penalty, `logprobs`. Not covered: a real GGUF model under these settings (needs a GPU/model slot).

Dependencies: mlmf-gguf, mlmf-source-hub and mlmf-hf-layout 0.11.29 -> 0.11.49 (includes source-hub bearer-token Debug redaction).

## 0.23.70 — docs: environment-variable reference (ROADMAP D2)

Adds `docs/CONFIGURATION.md`, a table of every `LIGHTBULB_*` variable read under `src/` (35 names; 14 were documented before), with defaults and which values refuse to start, and links it from QUICKSTART. Checked by diffing `git grep -o LIGHTBULB_[A-Z0-9_]+ -- src` against the file both ways: 0 missing, 0 extra (the same diff against the old docs found 21 missing). Docs only; no code changed.

## 0.23.69 — baracuda 0.1.0-alpha.148

Repins `baracuda-driver` (optional, `fuel-cuda`) to `0.1.0-alpha.148`, the newest on crates.io, and moves the 17 baracuda crates in `Cargo.lock` from alpha.95 to alpha.148. The `fuel-cuda` feature now also enables `fuel-model-llama/cuda`: without it `tests/gpu_paged_vs_contiguous.rs` did not compile (`forward_with_kv_context_captured` is gated on that feature). `cargo check --locked --features fuel-cuda --all-targets` passes.

## 0.23.68 — CI: CodeRipper 0.47.5 pin

Moves the portfolio workflow pin in `.github/workflows/ci.yml` from coderipper#307 (0.43.49) to coderipper#356 (`c72a6e0`, installs 0.47.5). The rule-id migration tool (`tools/migrate-rule-ids.py` at c72a6e0) reports nothing to migrate: `.coderipper.toml` and the CI files hold no old rule names (only `SEC-002` ids).

## 0.23.67 — sharded GGUF loads; Fuel 0.47.32 (ROADMAP B5)

### Added
- A split GGUF (`<prefix>-00001-of-0000N.gguf`, llama.cpp `gguf-split`) now loads as one model: both GGUF loaders resolve any named shard to shard 1 and Fuel opens the whole set from it (fuel#660). An incomplete set is still refused up front, naming the shard given and the missing siblings. `/v1/models` lists a complete set once, as its shard-1 file name, and not shards 2 and up; the memory preflight sums the on-disk size and the resident estimate over every shard.

### Changed
- Fuel dependencies 0.46.2 -> 0.47.32 (the first crates.io release carrying sharded GGUF); `mlmf-*` follow to 0.11.29 through Fuel.

## 0.23.66 — docs

### Changed

- Docs only: an internal working record was updated.

## 0.23.65 — audit-log retention (ROADMAP A7)

### Added
- `LIGHTBULB_AUDIT_RETENTION_DAYS=N` deletes `audit_logs` rows older than N days, once an hour in a background task. Unset keeps every row, as before. Zero or a non-number stops startup with a message instead of being read as "delete everything". Tests cover the parsing and pin the purge statement to `audit_logs` only; the delete itself needs PostgreSQL and was not run here.

## 0.23.64 — model pull: disk-space check and admin route (ROADMAP F1)

### Added
`lightbulb-cli pull` and the new `POST /v1/lightbulb/admin/models/pull` (`{"model":"repo[:quant]"}`, admin role) now refuse before downloading when the models directory's disk cannot hold the files not already present (typed `InsufficientSpace`, HTTP 507). The route answers when the download ends and reports no progress; other codes: 400 bad spec, 404 no matching `.gguf`, 409 repo already being pulled, 501 no models directory, 502 Hub or download failure. `sysinfo` gains its `disk` feature (no new crate in `Cargo.lock`). Verified with 17 unit tests against a localhost stub Hub (disk refusal with an exactly-enough control, route refusals 400/401/403/409/501); not run against the real Hub.

## 0.23.63 — docs

### Changed

- Docs only: an internal working record was updated.

## 0.23.61 — ARC declaration and ROADMAP rows G1-G6

### Changed
Adds the `[architecture]` declaration to `.coderipper.toml`: 22 components (the top-level modules), four layers (foundation, core, backends, surface), and two dated waivers (`contracts` -> `api`, `engine` -> `model_fuel`, until 2027-02-28) for the two upward edges that close the two MOD-002 cycles. With it ARC-001 now runs (was not run); ARC-002 reports the same two cycles. ROADMAP section G records the programme and its rows. Config and docs only; no code change. Measured with coderipper 0.43.54.

## 0.23.60 — MOD-003 reach-throughs removed

### Changed
CodeRipper MOD-003 (reaching through a sibling module's inner modules for items its entry point re-exports) went from 7 findings (17 reach-throughs) to 0 (coderipper 0.43.54, `check MOD-003`). Seven files now import `InferenceJob`, `ModelRunner`, `SpeculativeConfig`, `SlotPoolRequest`, `H2OPolicy`, `SegmentedEvictionPolicy` and the span types from `crate::engine` / `crate::cache` instead of `engine::model_runner::`, `engine::speculative::`, `engine::slot_pool::`, `cache::cache_span::`. Paths only; no behaviour change. Verified: `cargo check --all-targets` compiles, `scripts/clippy_gate.py` exits 0.

## 0.23.62 — model pull (ROADMAP F1)

### Added
`lightbulb-cli pull <owner/name[:QUANT]> [--models-dir DIR]` downloads one GGUF, or every shard of a complete split set, from the Hugging Face Hub into `LIGHTBULB_MODELS_DIR`, verified by the Hub's sha256 (or git blob sha1). The choice of file is `model_fuel/pull.rs` (`parse_spec`, `gguf_units`, `select_unit`): quant matched as a whole token (`Q4_K` does not match `Q4_K_M`), ambiguity and absence name the choices, an incomplete split set is an error, listed paths are refused if they would leave the directory. The revision is resolved once and every file fetched at that SHA; a verified file already present is not fetched again; a file that fails verification is removed. New dependency `mlmf-source-hub` 0.11.29 (its four additions that F1 waited on now exist). Verified: 9 unit tests incl. a localhost stub Hub (download, skip-present, tampered download removed); `cargo check --bins`; clippy gate exit 0. NOT verified against the real Hub; the admin route is still open (ROADMAP F1).

## 0.23.59 — docs

### Changed

- Docs only: an internal working record was updated.

## 0.23.58 — sharded GGUF refused up front; mlmf crates 0.11.29

### Changed
`mlmf-hf-layout` 0.7.26 -> 0.11.29 and new `mlmf-gguf` 0.11.29 (ROADMAP B5). A split GGUF (`<prefix>-00001-of-0000N.gguf`) given to either GGUF loader now fails immediately with an error naming the shard, the count and the missing siblings, instead of a late missing-tensor error. File names only (`model_fuel/gguf_shards.rs`, 4 unit tests incl. an on-disk case and a non-split control); no shard is opened or merged. Loading a shard set still needs Fuel to accept one: all its GGUF entry points take a single path (recorded in ROADMAP B5). The licence list is regenerated. Verified: `cargo test --lib gguf_shards` 4 passed.

## 0.23.57 — **BREAKING**: persistant-* 0.9.24 -> 0.17.1

### Changed
Every `persistant-*` pin moves from 0.9.24 to 0.17.1 (`persistant`, `persistant-sqlx`, `persistant-relational`; the lock also takes persistant-core 0.17.1, unisql-core 0.27.10 and the new capant 0.1.0). `ConnectOptions` is `#[non_exhaustive]` in 0.17, so `try_connect_once` (`src/api/mod.rs`) builds it with `ConnectOptions::default().with_tls(..).with_max_connections(16).with_acquire_timeout(..).with_application_name("lightbulb")` instead of a struct literal (the connection now identifies itself as `lightbulb`). `tests/persistant_migrate_tests.rs` drops a `Migrates` import that 0.17 no longer needs. No `Endpoint::Url` use in this repo. Verified: `cargo check --all-targets` compiles with no persistant deprecation warnings; Postgres-backed tests run in CI `postgres_integration`.

## 0.23.56 — CI repin

### Changed
The advisory `portfolio` job's reusable workflow is repinned from coderipper `4bcf55e4` (0.43.41) to `33cc3b7e4ab9305b5244092842fc7f6f6b686983` (coderipper#307, installs coderipper 0.43.49: ARC-009 is skipped when there is no release tag, reachability false positives fixed). CI only; no code change.

## 0.23.55

### Changed
Adopts the portfolio fragment-and-stamp flow: `tools/stamp-version.py`, `tools/check-fragment.py`, the `changelog-fragment` workflow and `changelog.d/README.md`. From here a PR carries one `changelog.d/<topic>.md` fragment and no version edit; the PM stamps the version at merge. CI/tooling only; no code change. Verified with `stamp-version.py 99.99.99 --dry-run` (lists Cargo.toml, Cargo.lock, CHANGELOG.md).

## 0.23.54

### Changed
Docs only. ROADMAP research-track item 4 records the serving-side findings for background-minds Phase 0 (prefix reuse, fork admission, per-request adapters, each with file:line and the gaps as rows); item 1's stale claim that prefix-sharing exploitation is unwired is replaced (it has been wired, off by default, since PR #224). No code change.

## 0.23.53

### Changed
The advisory `portfolio` job's reusable workflow is repinned from coderipper `ee9c3950` (0.9.24) to `4bcf55e4cd5c171a88f021c0c4e563e47ef4bb7d` (coderipper#303, which installs coderipper 0.43.41). CI only; no code change.

## 0.23.52

### Changed
`tests/load_stress_tests.rs` no longer simulates requests: each one is a real `POST /v1/chat/completions` (HTTPAnt client, new dev-dependency `httpant-client`) against the server at `LIGHTBULB_LOAD_TEST_URL` (optional `LIGHTBULB_LOAD_TEST_API_KEY`, `LIGHTBULB_LOAD_TEST_MODEL`; model defaults to the first of `GET /v1/models`). Tokens come from the response's `usage.completion_tokens`. With the URL unset `test_light_load` and `test_normal_load` FAIL naming the variable (not `#[ignore]`d); the hosted CI job skips them by name until a self-hosted job sets it. Heavy and 48 h soak runs keep their own `#[ignore]` opt-in. Run against a local stub server only (200 gave 0% errors; a stub answering 500 failed the test); not yet run against a real Lightbulb server.

## 0.23.51

### Fixed
The load-test `MemoryLeakDetector` (`tests/load_stress_tests.rs`) read process memory only on Linux and returned a dummy 0 elsewhere, so leak detection was a silent no-op on Windows and macOS. It now reads the process RSS through `sysinfo` (already a dependency) on every platform; new test `memory_detector_reads_real_rss_and_tracks_an_allocation` fails if the reading is 0 or does not follow a touched 64 MB allocation. ROADMAP C3: this leftover is done; `load_stress_tests` still simulates requests.

## 0.23.50

### Changed
The three database-backed tests that fell back to a hard-coded `postgresql://lightbulb:<password>@localhost:5432/lightbulb` when `LIGHTBULB_TEST_DATABASE_URL` was unset (`tests/api_integration_tests.rs`, `tests/persistant_migrate_tests.rs`, and `check_database_reports_unreachable_when_a_live_backend_goes_away` in `src/api/mod.rs`) now fail with a message naming the variable. No password is left in the source. The tests stay `#[ignore]` and still need a throwaway PostgreSQL.

## 0.23.49

### Added
Test `test_an_expired_api_key_is_rejected_and_a_future_expiry_is_accepted` (ROADMAP C3, API-key expiry; `#[ignore]`, needs PostgreSQL): a key past its `expires_at` gets 401, and the same key with a future expiry authenticates. Checked to fail when the `expires_at` clause is removed from the key lookup (401 became 403). No source change.

## 0.23.48

### Changed
ROADMAP A2 and A3 marked done (A3: `OutputContractSpec::Json` parsing shipped in 0.19.25, #236): the twelve `/v1/lightbulb/*` stub handlers were already replaced by one 501 handler on 2026-10-25; only the rows still said open. Docs only, no code change.

## 0.23.47

### Changed
Fuel crates 0.43.2 -> 0.46.2 (fuel#640: the first realize in a process no longer snapshots the topology before the CUDA kernels are installed). mlmf moved 0.5.x -> 0.7.26 transitively. No source change.

## 0.23.46

### Changed
- Fuel crates 0.36.7 -> 0.43.2 (the first release carrying GAP-359, Qwen3 plan-once). No source changes were needed. Measured on Qwen3-0.6B-Q8_0 (RTX 4070 Laptop, n=1 per arm): the served paged driver on CPU went from 169 s to 14 s for the 61-token prefill step and from 2.5 s to about 0.2 s per decode step. **CUDA is not fixed**: the served driver on cuda:0 ends its session after step 0 with no token emitted, and `examples/decode_step_bench.rs` panics on cuda:0 (`no backend supports write_slice on [F32, F32]`). Reported to Fuel.

## 0.23.45

### Changed
- ROADMAP rows B5 and F1 updated from mlmf's 2026-11-07 answers: the stale crate name `mlmf-source-hf` is `mlmf-source-hub`, and sharded GGUF needs mlmf's merged reader (the helpers in mlmf#187 cover only lightbulb's own shard handling, not Fuel's single-path weight load). Documentation only.

## 0.23.44

### Fixed
- `tests/gguf_serving_e2e.rs` (ignored; needs `LIGHTBULB_GGUF`) sent `model: "tinyllama"` to a server whose `default_model` was the config default, so it got the unknown-model 400 before any generation. It now sets `default_model` to the name it requests. Verified on CPU with TinyLlama-1.1B-Chat Q8_0: `a_gguf_is_served_with_its_own_template` passes (14 s).

## 0.23.43

### Fixed
- **A model whose runner thread has exited is no longer served forever.** A model that fails to load inside its runner thread (for example a preflight refusal) stayed registered and answered every request with the runner's error. `ModelManager::acquire` now notices the exited thread, unloads the entry and starts a fresh load, so the model works again once the cause (memory, a replaced file) is gone. A model that keeps failing is retried per request rather than wedged.

## 0.23.42

### Added
- **F2 P3: `lightbulb-cli list` and `lightbulb-cli run <model>`.** `list` prints the server's `GET /v1/models` (a `*` marks loaded models, with the weights size); it sends the API key only if one is given, so it works against a `--no-auth` server. `run <model>` is the existing chat REPL with `--model` set; the server loads the model on demand. With no subcommand the CLI behaves as before. There is deliberately no CLI-side weight loading (a second serving path).

## 0.23.41

### Added
- **F2: `POST /v1/lightbulb/admin/models/{name}/unload` unloads a model on request.** Admin-role only (it is merged into the admin routes). 200 with `runner_joined` and `device_memory_returned`; 404 if the model is not loaded; 409 if a request is running on it (the same never-evict-a-busy-model rule the LRU follows); 501 when the server has no model manager. `ModelManager::unload` is the call behind it. The next request for the model loads it again.

## 0.23.38

### Added
- **F2 P3: `/v1/models` lists every model a request can name.** With a model manager (a models directory is configured) the list is every servable `.gguf` file directly under `LIGHTBULB_MODELS_DIR` (readable, architecture `llama` or `qwen3`; hidden, unreadable and other-architecture files are omitted rather than listed to fail), sorted, each with a new `lightbulb_loaded` field (true when the model is in memory; a request for an unloaded one loads it). `GET /v1/models/{id}` answers 200 for any of them. Without a manager the list is unchanged (the loaded model only, `lightbulb_loaded: true`). `lightbulb_device` is now reported only for loaded models.

## 0.23.37

### Added
- **F2 P2b-2: a request's `model` now selects the model, loading it on demand.** `chat/completions` and `completions` resolve `request.model` through the `ModelManager` (`api::model_select::scope_to_model`): a model in `LIGHTBULB_MODELS_DIR` that is not loaded is loaded, evicting idle models (least recently used first, one at a time, free device memory re-read after each) if the device lacks room. The model is leased for the whole response, a stream included, so it cannot be evicted mid-answer. Answers: 400 for a name that is not a model here (unchanged), **503 + `Retry-After: 5`** when only busy models stand in the way, 500 when the load fails. A request-supplied name is a single path component under the models directory (no separators, `..` or leading dot).
- `api::fuel_loader`: the real `ModelLoader` and the one `start_into` that starts a runner and registers it, now also used by startup. `preflight::model_load_bytes` (weights + KV) is the size estimate.

### Changed
- The real server no longer registers a placeholder `test-model` entry; its registry holds only models that exist. With no models directory there is no manager and the old rule applies (the request must name the one loaded model).
- Split `scope_to_model` and `completions_scoped` into smaller functions (`answer`, `reject_unsupported`, `generation_error`) to meet the Codacy complexity and length limits; no behaviour change.

## 0.23.36

### Added
- **F2 P2b-1: `api::manager::ModelManager`**, load a model on demand and evict idle ones to make room. `acquire(name)` returns a `Lease` (in-flight count; a leased model is never evicted) and loads the model if needed, unloading least-recently-used idle models **one at a time, re-reading free device memory after each unload** (an unload can free less than the estimate: issue #298). Device access is behind `ModelLoader` and a free-memory closure, so it is tested without a GPU (10 tests, including a stuck-bytes case and its control). Not called by any handler yet, so serving is unchanged.

## 0.23.35

### Added
- **F2 P2a: the pieces of unloading a model** (no request path uses them yet, so serving is unchanged).
  - `engine::eviction::plan_eviction`: pure LRU planner (fits -> evict nothing; else oldest idle first, only as many as needed; never a model with a request in flight; a shortfall is reported, nothing is half-evicted).
  - `model_fuel::device_pool`: the ONE module that imports `baracuda-driver` (a stopgap; Fuel should own this). `init` makes a CUDA context and takes the default pool at device selection, before any model loads, and keeps them for the process lifetime. **Its context costs about 113 MiB of VRAM** (the no-hold baseline in the 2026-11-05 probe). `release_unused_device_memory` is `trim_to(0)`. No-op on CPU and without `fuel-cuda`.
  - `ModelEntry.join` (the runner thread's handle, from `start_with_handle`, now used at startup), `ModelRegistry::take`, and `api::registry::unload_model(registry, name, wait)`: remove the entry, drop its senders, wait for the thread, then release. A request still holding a sender keeps the thread alive; the call reports `joined: false` instead of blocking forever.
  - Measured (design note, "P2a measurements"): unloading one of two resident models freed 1598-1662 MiB for Qwen3-0.6B but only 278-310 MiB for TinyLlama-1.1B Q8_0 next to Qwen3, with no re-reserve slowdown on the survivor; so eviction must re-read free memory after each unload.
  - `examples/unload_two_models_bench.rs`: the two-model measurement harness that gates the P2 PR. `examples/vram_return_probe.rs` now goes through `device_pool` (the only baracuda importer rule).

## 0.23.34

### Changed
- Docs only: F2 design note, the P2 decision (who calls `trim_to(0)` after an unload: Lightbulb through `baracuda-driver` now, a Fuel call later; the unload sequence; what is not yet measured and gates the P2 code).

## 0.23.33

### Changed
- **F2 P1: a model registry in place of three `AppState` fields.** `AppState.inference_tx`, `cache_control` and `chat_template` are now one `ModelRegistry` (`src/api/registry.rs`): name -> `ModelEntry { inference_tx, cache_control, chat_template }`, read through `AppState::model()`. **No behaviour change:** the registry holds at most one entry, the handlers still refuse any request whose `model` is not `config.default_model`, and each piece stays independently optional as before. Request-name resolution, load on demand and eviction are later phases. `eos_monitor` and `cache_stats` stay in `AppState` (the runner takes `cache_stats` at start; they move with unload, P2). Public API: `lightbulb::api::{ModelRegistry, ModelEntry}` replace the three public `AppState` fields (a breaking change for anyone constructing `AppState` by hand; the in-repo integration tests did).

## 0.23.32

### Fixed
- **`LIGHTBULB_DEVICE` set explicitly can no longer quietly become the CPU.** `device::select()` (used by `main`'s memory probe and tests) logged an error and returned the CPU when the selector could not be honoured, so a run that asked for `cuda:0` could measure the CPU and look like a GPU result. It now panics with the reason; the four model loaders use `try_select()?` and propagate the error. `auto` (no variable) still falls back to the CPU, logged. Tests: `select_never_hides_a_failed_selection_behind_the_cpu` (goes red if the failure arm returns the CPU again; checked by restoring that arm) and `an_explicit_absent_device_is_refused_by_choose`. Before the change an env-based check (`LIGHTBULB_DEVICE=cuda:7`) showed `select()` returning `CpuBackendDevice`; it was reshaped into these unit tests to avoid `unsafe` env mutation.

### Added
- `/v1/models` reports `lightbulb_device` (`"cpu"` or `"cuda:<n>"`, from `device::chosen()`, set by the selection that the model load made) so a run can prove its device; omitted until a selection has happened. Not part of the OpenAI schema.
- Benches, not tests: `examples/decode_step_bench.rs` (Fuel `forward_with_kv_context_persistent` alone) and the ignored `bench_served_driver_steps` in `scheduler_driver_paged.rs` (the paged driver the server runs). Measured 2026-11-05 on Qwen3-0.6B Q8_0, RTX 4070 Laptop, release, 61-token prompt: forward alone 0.10 s/step on cuda:0 and 0.25 s on cpu after a one-off ~5 s first step; the paged driver 3.6-3.8 s/step on cuda:0 (prefill step 247 s) and 2.5 s on cpu (169 s). Fuel's source read attributes this to GAP-359 (the Qwen3 paged path re-plans every token); that is Fuel's reading of its source, not something these benches isolate.

## 0.23.31

### Fixed
- **A5 `response_format` attempts now share ONE `request_timeout_ms`.** Each of the 3 attempts used to get a fresh full timeout, so a slow model held the connection for up to 3x the configured timeout. Now the budget is one deadline: if a retry runs out of it after an earlier attempt answered without the format, the request is a 502 `FormatUnmet` (it states how many attempts completed); if the first attempt itself times out it stays a 504. Pinned by `response_format_attempts_share_one_deadline` (fails on the old code at 462 ms vs the 400 ms limit) and `response_format_first_attempt_timeout_is_a_504` (passes either way; it pins the unchanged case).

- `consistency_checking::tests::test_latency_requirement` (a 50 ms wall-clock assertion on ONE sample) failed once on a CI runner and passed on the identical code the push before. It now asserts on the median of 9 runs and prints them on failure. Same PR as the response_format fix; unrelated to it.

### Added
- `tests/response_format_live.rs` (`#[ignore]`, set `LIGHTBULB_GGUF`): `response_format` through the real router and runner with a real checkpoint; asserts a 200 with valid (schema-conforming) JSON and prints each outcome and its time. **Measured so far (CPU, 0.23.30):** SmolLM2-135M f16 debug build, `json_object` 502 after 3 attempts, `json_schema` 504; Qwen3-0.6B Q8_0 release build, plain 8-token baseline 45 s (about 5 s per token on this CPU), `json_object` 504 at the 300 s timeout. Qwen3-0.6B Q8_0 with `/no_think` appended to the prompt and `max_tokens` 256, binary built with `--features fuel-cuda`, run under `gpu-run.ps1` (device not logged, so GPU use is NOT confirmed; 77 s for the 8-token baseline is no faster than the CPU build): `json_object` 200 `{"city":"Paris","country":"France"}` in 262 s, `json_schema` 200 with the same content in 334 s (17 and 14 completion tokens); the test passed. Not shown: whether thinking left on, or the 96-token budget, would have failed; any model but this one; any run faster than minutes per reply.

## 0.23.30

### Changed
- **Dependency move:** every Fuel dependency (`fuel`, `fuel-cpu-backend`, `fuel-model-llama`, `fuel-transformers`, `fuel-loaders`, `fuel-ir`, `fuel-backend-contract`, `fuel-inference`, `fuel-hardware`, optional `fuel-cuda-backend`) from `0.36.4` to `0.36.7`, together. **Do not pin Fuel 0.36.4 with the `cuda` / `fuel-cuda` feature:** `fuel-dispatch 0.36.4` calls `fuel_quantized::dequant_ggml_bytes` (`baracuda_dispatch.rs:938`) without declaring the dependency, so the CUDA build fails with E0433. `fuel-dispatch 0.36.7` declares it (optional). Checked: `cargo build --release --example vram_return_probe --features fuel-cuda` builds on 0.36.7 and fails on 0.36.4 (same box, same command).
- `examples/vram_return_probe.rs`: `LB_TRIM=1` calls `MemoryPool::trim_to(0)` on the device's default pool after a RELEASE that returned nothing and reports the pool's used/reserved bytes. New optional dependency `baracuda-driver` (`0.1.0-alpha.80`, already in the tree through Fuel), pulled only by `fuel-cuda`.
- F2 note and ROADMAP F2: measured result, 6 of 6 trials returned to baseline after `trim_to(0)` (SmolLM2-135M, ctx 2048); not shown: a larger model, two resident models, a Fuel-side API (none; Fuel sets the pool release threshold to `u64::MAX`), a server process.

## 0.23.29

### Changed
- Docs only: F2 design note update (answer to one-runner-vs-swap and B9 per model; status; a source-read lead on why unload frees no VRAM, not yet measured).

## 0.23.28

### Added
- **A5 `response_format`** on `/v1/chat/completions`: `{"type": "json_object"}` and `{"type": "json_schema", "json_schema": {"name", "schema"}}` (`text` is the no-op default). Honoured by prompt and check, **not** constrained decoding: the model is told to answer with JSON only (and given the schema), the reply is parsed (prose and code fences around the JSON are stripped, the content returned is compact JSON) and, for `json_schema`, validated with the `jsonschema` crate. A reply that does not comply is regenerated up to 3 times, then the request fails with a 502 (at `temperature` 0 a regeneration repeats the reply, so retries only help sampled requests). A `length` cut-off JSON counts as not complying. `stream: true` is served as a buffered replay, as for `tools`. Unknown `type`, a missing or invalid schema, and `response_format` together with `tools` or `lightbulb.output_contract` are 400s. `strict` is accepted and ignored (the check is always applied). Works with `n`.
- Dependency `jsonschema 0.60` (no default features); `deny.toml` allows `MIT-0` for its transitive `borrow-or-share`. Licence list regenerated.

## 0.23.27

### Changed
- **Dependency move:** every Fuel dependency (`fuel`, `fuel-cpu-backend`, `fuel-model-llama`, `fuel-transformers`, `fuel-loaders`, `fuel-ir`, `fuel-backend-contract`, `fuel-inference`, `fuel-hardware`, optional `fuel-cuda-backend`) from `0.25.10` to `0.36.4`. They must move together: the old `fuel-cuda-backend` and the new one both pull a `baracuda-kernels-sys` with the same `links` key. Every published `fuel-quantized` below 0.36 was yanked on 2026-11-01 (board 307), so the old pins no longer resolve.
- **Behaviour change (from Fuel 0.36.0):** CPU quantized matmul uses the float route; Fuel measured single-row CPU decode on quantized weights 2 to 10 times slower than the removed integer route (agreement with a float64 reference about 500 times tighter). Lightbulb's CPU quantized speed numbers will move.
- **Checked:** `cargo check --all-targets --locked` exit 0, and with `--features vulkan`. **Not checked:** the `cuda` and `fuel-cuda` features, any test run, any GPU run.
- ROADMAP: the Fuel lane's note on this move (measured).

## 0.23.26

### Changed
- **Behaviour change:** A5, `n` from 2 to 8 on non-streaming `/v1/chat/completions` returns `n` choices (indices `0..n`, the runs execute concurrently) with `usage` summed, instead of a 400. `n` of 0 or above 8 is a 400; `n > 1` with `stream: true` is still a 400 (interleaved per-choice deltas are not implemented); `/v1/completions` still accepts only `n=1`. Each choice is a full generation: at `temperature` 0 they are identical, and sampled requests differ by the per-session seed. Applies with tools and `tool_choice` (each run is checked).

## 0.23.25

### Changed
- **Behaviour change:** A4, `tool_choice` `"required"` and a named function (`{"type":"function","function":{"name":N}}`) are accepted on `/v1/chat/completions` instead of returning a 400. `required` needs a non-empty `tools`; a named function must be in `tools` (else 400). Enforcement is by prompting and checking, not by constraining decoding (nothing in the serving path can mask tokens): the tool instruction tells the model it MUST call a tool (or the named one, which is then the only tool listed), and a reply that does not comply is regenerated up to 3 times, then refused with a 502 rather than returned as prose. At temperature 0 a regeneration repeats the same reply, so the retries help only sampled requests. Applies to streamed tool requests too (buffered replay, 0.23.24; whether Cherry Studio accepts a replayed tool stream is still unconfirmed, F9).

## 0.23.24

### Changed
- **Behaviour change:** A4, `tools` with `stream: true` on `/v1/chat/completions` is served instead of refused with a 400. The reply is generated in full, `<tool_call>` tags are parsed as on the non-streaming path, and the result is replayed as OpenAI-shaped chunks: a role/content delta, one `delta.tool_calls` entry per call (`index`, `id`, `type`, `function.name`, `function.arguments` as a JSON string), a finish chunk (`finish_reason: tool_calls` when calls were found), the `include_usage` chunk if asked, then `[DONE]`. There are no per-token deltas on this path: a tag cannot be recognised before it closes. Still refused: `tool_choice` `required`/named function, and a non-empty `stop` with `stream: true`.

## 0.23.23

### Added
- A5: `stream_options.include_usage` on `/v1/chat/completions`. When true, a streamed response ends with one extra chunk (`choices: []`, `usage` with the runner's prompt/completion/total token counts) after the `finish_reason` chunk and before `[DONE]`. Absent or false leaves the stream unchanged. `StreamItem::Done` now carries `prompt_tokens` and `completion_tokens`. Not done here: `/v1/completions` (no streaming path) and the sampling parameters (`top_p`, `seed`, penalties, `logprobs`), which need Fuel: its `SamplingStrategy` is only `Greedy`/`Temperature{temp, seed}`.

## 0.23.22

### Added
- F2 P1: `ModelRunner::start_with_handle`, `start_with_options` that also returns the serving thread's `JoinHandle`, so a multi-model registry can wait for a model's thread to exit after dropping its senders. `start_with_options` delegates to it; serving behaviour is unchanged. Not called by the server yet.

## 0.23.21

### Changed
- F10 L5: prefix sharing is refused for hybrid models. `LIGHTBULB_PREFIX_SHARING` stays an operator opt-in, but when the GGUF declares a hybrid architecture (`qwen35`) it is ignored with a warning, because splicing cached KV blocks cannot restore a recurrent layer's state at the prefix boundary and would produce wrong output silently. `model_fuel::memory_shape::{effective_prefix_sharing, gguf_is_hybrid, resolve_prefix_sharing}`. No served model is hybrid yet (the loader still refuses `qwen35`), so serving is unchanged today. SafeTensors hybrids are not detected; they have no loader either.

## 0.23.20

### Changed
- **Behaviour change:** F10 L3, the memory preflight now uses the listed total of the device actually chosen when the backend reports no free-bytes figure. Before, such a device was never checked; now a model whose weights plus KV cache exceed the card's total memory is refused on a GPU (or warned about on the CPU rule, unchanged) with the message `... the device reports N in total`. A device with a free-bytes figure behaves as before, and `LIGHTBULB_ALLOW_OVERSIZE_MODEL` still overrides. The hybrid fixed-state term is not in the figure yet; it arrives with the L4 wiring (Fuel rows 117/118).

## 0.23.19

### Added
- F10 (Qwen3.8-27B) L4: `model_fuel::memory_shape`, a loader-supplied `MemoryShape` (`bytes_per_kv_block`, `fixed_state_bytes_per_session`, `is_hybrid`) and the budget arithmetic over it as pure functions (`bytes_per_session`, `bytes_needed`, `max_sessions_that_fit`). For a hybrid, a session costs its KV blocks plus a fixed recurrent-state term that does not grow with context. Tests pin the 27B shape on one 24 GB P40 (two 32k sessions fit, three do not) and a non-hybrid case equal to the current KV-pool number. Not wired into the engine yet: the hybrid figures wait on Fuel rows 117/118, so serving behaviour is unchanged.

## 0.23.18

### Added
- F10 (Qwen3.8-27B) L2, CUDA arm: `LIGHTBULB_DEVICE` selects the serving device by `auto`, `cpu`, `cuda:<n>` or a case-insensitive part of the device name (`p40`), from Fuel's own device inventory (`fuel_hardware::probe`), with no OS or driver probe of ours. `auto` picks the card with the most total memory when there are several (lowest index on a tie) and logs the runners-up. `model_fuel::device::{DeviceInfo, Selector, choose, enumerate, try_select}`; `choose` is pure and unit-tested over fabricated device lists. Vulkan and ROCm devices are not listed yet (they wait on Fuel exposing free bytes and enumeration, ROADMAP F10).

### Changed
- **Behaviour change:** an explicit device selector that cannot be satisfied is now an error that stops the model load and lists the devices, where before everything fell back to the CPU. `LIGHTBULB_CUDA_DEVICE_INDEX` set to something that is not a whole number used to mean card 0; it is now an error. Setting both `LIGHTBULB_DEVICE` and `LIGHTBULB_CUDA_DEVICE_INDEX` is an error. Unset or `auto` behaves as before on a one-card or CPU-only box. `fuel-hardware` becomes an optional direct dependency, enabled by `fuel-cuda`.

## 0.23.17

### Added
- F10 (Qwen3.8-27B) L6: the real `qwen35` chat template (`Qwen/Qwen3.5-0.8B`'s `chat_template.jinja`, Apache-2.0, vendored byte for byte with its origin and sha256) renders through `ChatTemplate::render` exactly as the reference engine renders it: 7 render cases and 4 `raise_exception` refusals, answer key produced by Python `jinja2` 3.1.6 in `transformers`' dialect. This template uses `namespace`, a macro with `is iterable`/`is mapping`/`is string`, `loop.previtem`/`nextitem`, `[::-1]`, `|trim` and Python string methods, none exercised by another test here; all work with no change to `render`. Not covered because `render` does not pass them: `tools`, `enable_thinking` (undefined, so the prompt ends with an empty closed think block, non-thinking mode), `add_vision_id`, list content and assistant `tool_calls`. Tests only; no behaviour change.

## 0.23.16

### Added
- F10 (Qwen3.8-27B) L1: `model_fuel::qwen35_config::Qwen35Config` reads and validates a `qwen35` GGUF's geometry from its metadata (layers, heads, KV heads, key/value length, rope, `ssm.*`, `full_attention_interval`), with the per-layer Gated DeltaNet / full-attention split (24 layers at interval 4 give 18 + 6; 64 give 48 + 16). Every key is required and a layer count that is not a whole number of groups is refused. The engine's `qwen35` refusal now quotes the file's own geometry (or why it could not be read). No serving change: the architecture is still refused until Fuel provides the hybrid decode model. Tests use metadata built from the 0.8B header's key names and its `config.json` values; no real `qwen35` GGUF with tensors is in the corpus yet.

## 0.23.15

### Changed
- **Behaviour change: the GPU memory preflight now counts the KV cache, so it can refuse a load that used to pass.** The check compared only the weights to free VRAM, but the serving path allocates the KV pool at load (`max_batch_size` sessions x `context_length` tokens, rounded to 16-token blocks, K and V for every layer, f32). For `llama` and `qwen3` GGUFs (geometry from the file's metadata) and SafeTensors directories (`config.json`) the pool is added to the figure, and the refusal names both parts ("weights X + KV cache Y"). A model that fits only without its KV pool is now refused on a GPU unless `LIGHTBULB_ALLOW_OVERSIZE_MODEL=1`, or loads again with a smaller `LIGHTBULB_MODEL_CONTEXT_LENGTH` / batch size. CPU still only warns. Hybrid (`qwen35`) and unknown architectures, and any file whose geometry keys are missing, get no KV term (L4 covers the hybrid budget). Tests pin the same weights passing without and refused with the KV term, and passing again at a short context.

## 0.23.14

### Added
- Design note `docs/superpowers/specs/2026-10-30-l2-l4-l5-hybrid-device-design.md` (no code): L2 mixed-vendor device selection (`LIGHTBULB_DEVICE`, `auto` picks most free bytes that fit), L4 hybrid KV plus fixed-state budget and the missing KV term in preflight, L5 prefix sharing disabled for hybrid models, with test plans, sequencing against Fuel rows, and four questions for the PM.

## 0.23.13

### Changed
- B10: `InferenceCheckpoint::kv_cache_state` and `pipeline_state` are documented as always `None` today, with the reason (the KV cache lives inside Fuel, which exports no read/restore API; lightbulb has no pipeline state to capture) in place of the misleading `TODO: Implement` comments. A test pins that a saved checkpoint reports `has_kv_cache = false` and `has_pipeline_state = false`. ROADMAP B10 is marked blocked on a Fuel KV export API. No behaviour change.

## 0.23.12

### Added
- F10 (Qwen3.8-27B, priority one): the `qwen35` byte-level tokenizer rule is now verified and accepted. It was refused because no admissible reference existed; `Qwen/Qwen3.5-0.8B`'s own `tokenizer.json` is one (NFC; `[\p{L}\p{M}]+` where `qwen2` has `\p{L}+`). `gguf_bpe_tokenizer_fidelity` gates it against the real `unsloth/Qwen3.5-0.8B-GGUF` over 132 cases, now including combining marks that NFC cannot compose (Devanagari, Thai, Arabic): 0 disagreements across all 11 pairs, and with the `qwen2` rule in its place the gate fails 2 cases. A unit test pins that the two rules split a Devanagari word differently.
- `detect_architecture` recognises `general.architecture = "qwen35"` and the Fuel engine refuses it with a specific message (needs a hybrid decode model and quantized K-quants from Fuel) instead of the generic unsupported-architecture one.
- ROADMAP F10 records the real `qwen35` GGUF metadata keys and tensor names read from the 0.8B header; the superseded `qwen35` refusal notes are marked.

## 0.23.11

### Fixed
- B17: the GPU memory preflight compared a GGUF's on-disk size to free VRAM, but Fuel keeps only `Q4_0` quantized and dequantizes every other dtype to f32 at load, so a Q4_K_M file needs about 4x its size (a 4.9 GB 8B needs ~32 GB) and the preflight passed models that then failed to allocate. It now estimates resident bytes from the GGUF tensor directory (`Q4_0` as stored, everything else as f32). Fuel ROADMAP row 124 (K-quants stay quantized) supersedes this estimate; delete `gguf_resident_bytes` then. `/v1/models` `weights_bytes_on_disk` is unchanged.

## 0.23.10

### Added
- `docs/superpowers/specs/2026-10-30-qwen38-27b-plan.md`: plan (no code) for priority one, Qwen3.8-27B on CireSnave's desktop (single P40 first; no multi-GPU split needed; Windows and Linux differences listed): target config from the Hub, memory arithmetic, Lightbulb work L1-L8 and the Fuel dependency list D1-D6 (with Fuel's answers: GGUF K-quants are dequantized to f32 on load, so Fuel row 124 is first; ROADMAP B17 records the resulting B9 under-estimate). ROADMAP F5 is now "support all popular models" ordered by Hub downloads (method and table in the census), the installed-model signal is dropped, F6 (Vulkan) becomes a prerequisite, and F10 is the Qwen3.8-27B row. Docs only.

## 0.23.9

### Added
- `scripts/capture_openai_requests.py`: a stdlib stub OpenAI endpoint that logs what a client (Cherry Studio) sends, with `Authorization` redacted, and ROADMAP row F9 with the steps for CireSnave. It settles whether Cherry streams with `tools`, which `tool_choice` it uses and whether it calls `/v1/embeddings` (F3/F4), without any lane reading Cherry's config or database.

## 0.23.8

### Added
- `docs/superpowers/specs/2026-10-30-f2-multi-model-design.md`: design (no code) for ROADMAP F2, several models per server with load-on-demand and lazy LRU eviction under the B9 preflight (no timer; PM defaults 2026-10-30 recorded); and the measured result that dropping a runner does not return its VRAM (0 of 12 trials, positive control valid 12 of 12), with three options for P2. Docs only.

## 0.23.7

### Changed
- Census row 15 / ROADMAP F5 corrected: more architectures are blocked on Fuel implementing `PagedDecodeModel` for its quantized qwen2/phi3/qwen3_5 models (the serving seam implements it only for Llama and Qwen3 families), not on a lightbulb loader. Docs only.

## 0.23.6

### Changed

- Docs only: an internal working record was updated.

## 0.23.5

### Added
- `docs/OLLAMA-CHERRY-CENSUS.md`: evidence-based have/partial/missing table of what Lightbulb on Fuel still lacks to replace Ollama and Cherry Studio, and ROADMAP section F (F1-F8) with one row per gap (architecture breadth ranked first by the installed `ollama list` set; Cherry-side claims marked unverified where its docs are silent); ROADMAP A1 marked done (it was, in 0.19.21). Docs only.

## 0.23.3

### Changed
- ROADMAP section E, cluster 3 (docs and one source comment): the nine M6.5 acceptance ticks (✅ with no code behind them) are reset to ☐, the M5 "COMPLETE" item in the VERIFIED STATUS block and the `kv_compression` entry in `model_fuel/policies.rs` carry a "Superseded" note.

## 0.23.2

### Changed
- ROADMAP section E, cluster 2 (docs only): the speculative-decoding MVP, checkpoint-captures-KV-cache, Prometheus-"planned", CR.1.1 "infrastructure exists" and two "M5 KV cache compression (COMPLETE)" dependency lines now carry an inline "Superseded" note with the evidence.

## 0.23.1

### Changed
- ROADMAP section E, cluster 1 (docs only): eight lines that assert deleted or changed code (M3.3 fused kernels, chunk sizing, cache control tools, AWQ Phase 2 `marlin.rs`, M4.1 `src/loaders.rs`, PersistAnt 0.7.4, `set_priority` "not yet called", `enhanced_correctness_tests.rs`) now carry an inline "Superseded" note with the evidence.

## 0.23.0

### Added
- **Breaking** (new public field): `GET /v1/models` and `GET /v1/models/{model}` report `lightbulb_memory.weights_bytes_on_disk` for the loaded model (ROADMAP B9, second half), a lower bound on the weights' memory (`.gguf` file size, or the sum of the SafeTensors shards). It is a non-OpenAI field and is omitted when the files cannot be read. `ModelInfo` gains the field `lightbulb_memory: Option<ModelMemory>`, so code that builds `ModelInfo` by struct literal must add it.

## 0.22.1

### Changed
- When `LIGHTBULB_MAX_MEMORY_BYTES` is unset, the scheduler's `max_memory_bytes` now defaults to what the serving device reports available (Fuel `BackendRuntime::available_bytes`) instead of a fixed 8 GiB, falling back to 8 GiB when the device cannot say or reports 0 free. A set-but-unparseable `LIGHTBULB_MAX_MEMORY_BYTES` now logs a warning naming it instead of being ignored silently. The chosen value and its source are logged at startup. An explicit value always wins. `lightbulb::model_fuel::preflight` is now `pub` (`resolve_max_memory`, `device_available_bytes`, `BudgetSource`).

## 0.22.0

### Removed
- **Breaking** (ROADMAP B8): `lightbulb::engine::slot_monitor` (`SlotPoolMonitor`, `AdjustmentConfig`, `MemoryStatistics`, and the `engine::` re-exports), `SystemConfig::chunk_size` and `SystemConfig::enable_monitoring`, and the `chunk_size` parameter of `SystemConfig::custom`. The serving path's `SlotPool` is a mirror of Fuel's `PagedSessionScheduler` admissions (`scheduled_llama_engine.rs`), so resizing it changed bookkeeping and never capacity, and no prefill code read `chunk_size`: both looked live and did nothing. Migration: delete the monitor calls; drop the `chunk_size` argument from `SystemConfig::custom(hardware, model, slot_pool_size, dtype_bytes)`. Also removed: `tests/slot_adjustment_test.rs`, `examples/runtime_slot_adjustment.rs`; `examples/hardware_aware_init.rs` no longer shows a monitor or a chunk size. Real resize needs a Fuel-side hook (ROADMAP B8b).

## 0.21.2

### Added
- Pre-load memory check (ROADMAP B9, first half): before loading, the Fuel path asks the serving device (Fuel `BackendRuntime::would_fit`) whether the model's on-disk weight size fits. If the device says it will not, a GPU load is refused with a message naming both figures (VRAM is a hard limit); a CPU load only logs a warning and proceeds (free RAM is soft: page cache, swap, mmap'd weights). `LIGHTBULB_ALLOW_OVERSIZE_MODEL=1` (`ApiConfig::model_allow_oversize`, `EngineOptions::allow_oversize_model`) forces the GPU load too. `Tight` logs a warning; a backend that cannot measure (`Unknown`) never refuses. New direct dependency `fuel-backend-contract` (already in the tree via `fuel`). `/v1/models` memory reporting follows separately.

## 0.21.1

### Added
- `docs/superpowers/specs/2026-10-30-b8-b9-b10-wiring-design.md`: design (no code) for ROADMAP B8/B9/B10; B9 reads free memory from Fuel's `BackendRuntime`.

## 0.21.0

### Removed
- **Breaking:** the ten `debug-*` Cargo features (`debug-all`, `debug-prefill`, `debug-decode`, `debug-attention`, `debug-attention-scores`, `debug-cache`, `debug-rope`, `debug-mlp`, `debug-chunking`, `debug-engine`) and the `lightbulb::debug` module with its eight macros (ROADMAP B14). None had a call site; enabling a `debug-*` feature printed nothing. `docs/DEBUG.md` and `docs/DEBUG_IMPLEMENTATION.md` are removed with them. Use `tracing` / `RUST_LOG` instead.

### Added
- `SECURITY.md` now says to report vulnerabilities privately through GitHub private vulnerability reporting (enabled on the repository) and not to open a public issue.

## 0.20.4

### Added
- Sharded safetensors checkpoints (ROADMAP B5): both `model_fuel` loaders now read `model.safetensors.index.json` (parsed by the new `mlmf-hf-layout` 0.7.26 dependency) and map every listed shard; a single `model.safetensors` still wins. Shard names from the index are refused unless they are plain `*.safetensors` file names, so an index cannot point outside the model directory. Sharded GGUF is not covered.
- `SECURITY.md` with a "Supported versions" section: the latest release line receives security fixes; an older line gets a backport only when it is small; no support period is promised.

## 0.20.3

### Changed
- CI: `licence-list` is now a `needs` of the required `gates` job, which fails unless that job's result is `success` (and records a `licence` marker in its "every gate must have run" check). Before this, a stale `docs/THIRD_PARTY_LICENSES.tsv` failed only a non-required job.

## 0.20.2

### Added
- `docs/THIRD_PARTY_LICENSES.tsv`: the per-dependency licence list, generated from `Cargo.lock` by `cargo deny list` (ROADMAP D6), and a CI job `licence-list` that regenerates it and fails on any difference. `docs/THIRD_PARTY_NOTICES.md` section 3 describes it.

## 0.20.1

### Security
- The startup log line `Database: <url>` printed the whole `DATABASE_URL`, including the password. It now logs only `scheme://host:port/dbname` via `lightbulb::logging::redact_database_url` (userinfo, query string and fragment dropped; an unparseable value becomes `<redacted>`). `ApiConfig`'s `Debug` is now hand-written and redacts `database_url`, `jwt_secret` and `security_alert_email` (no call site printed it, but the derived `Debug` would have). Nothing was published: crates.io has only the `lightbulb 0.0.0` placeholder. To be handed to RedactAnt when it exists (ROADMAP B16).

## 0.20.0

### Fixed
- CodeRipper OPS-011 `cli-basics`: `lightbulb`, `lightbulb-cli` and `lightbulb-probe` answer `--version`/`-V`/`--help`/`-h` with exit 0 and output before any logging, configuration or database access; an unknown flag exits 2. The server now parses flags with clap (it scanned `env::args()` for `--no-auth` before). Log output carries no ANSI escapes unless stdout is a terminal and `NO_COLOR` is unset. Flags are parsed in a synchronous `main`, before the tokio runtime (and, for the probe, before the tracing subscriber) exists. New `tests/cli_basics.rs` runs all three binaries.

### Changed
- **Breaking (CLI):** `lightbulb` rejects flags other than `--no-auth`, `--help` and `--version` (exit 2); it used to ignore them.

## 0.19.41

### Changed
- Docs only: superseded banners on AWQ_PHASE_1_SUMMARY, PROGRESS_SUMMARY, IMPLEMENTATION_NEXT_STEPS, AWQ_KERNEL_SETUP, GLOSSARY and PRUNING_IMPLEMENTATION (ROADMAP D4).

## 0.19.40

### Removed
- **Breaking (schema):** migration V8 drops the unused `user_sessions` table and its four indexes (ROADMAP A9; nothing in `src/` ever read or wrote it). Irreversible; V3 is unchanged so existing databases converge.

## 0.19.39

### Changed

- Docs only: an internal working record was updated.

## 0.19.38

### Changed

- Docs only: an internal working record was updated.

## 0.19.37

### Added
- `.coderipper.toml`: SEC-002 waivers (reason, owner, removal condition) for 9 files whose commits hold placeholder tokens or SQL column names that gitleaks reads as keys; each hit read at its commit, none is a credential.

## 0.19.36

### Fixed
- `src/api/mod.rs` test helper: matching `tokio_postgres::config::Host` is refutable on cfg(unix) (E0005 under CodeRipper on Linux); now a `match` with a panic arm.

## 0.19.35

### Changed
- Every tracked `.rs` file (136) now starts with `// SPDX-License-Identifier: MIT OR Apache-2.0` (prepend only, no existing line changed). Licence files unchanged.

## 0.19.34

### Changed
- `ROADMAP.md` research track item 3: Cache-to-Cache (arXiv:2510.03215) added as prior art to read when the track opens.

## 0.19.33

### Changed

- Docs only: an internal working record was updated.

## 0.19.32

### Changed

- Docs only: an internal working record was updated.

## 0.19.31

### Changed
- Docs: superseded banner on 12 docs describing code removed in #195/#196 (`src/model/`, `kv_compression`, `multi_gpu` parallel modules, `tests/multi_gpu_validation.rs`). ROADMAP D4 partly done.

## 0.19.30

### Fixed
- README/QUICKSTART/DEMO: Fuel pin updated to 0.25.10, the removed `local-llama-gen` quickstart replaced with the server flow, the multi-GPU section replaced with what actually exists, QUICKSTART `--config`/`config.toml` replaced with the real env vars, DEMO `sessions` table name corrected to `user_sessions`. ROADMAP D3.

## 0.19.29

### Added
- `LIGHTBULB_CORS_ORIGINS` (comma-separated) restricts CORS to the listed origins; unset keeps allow-any. Responses now carry `x-request-id` (the caller's, else a minted UUID), exposed to browsers via CORS. ROADMAP A7 partly closed; audit-log retention remains open.

## 0.19.28

### Added
- `examples/prefix_sharing_bench.rs`: `LB_ON_FIRST=1` runs the prefix-sharing arm before the baseline arm, so a time-capped benchmark window still yields the arm under test. Output and the OFF/ON comparison are unchanged.

## 0.19.27

### Added
- ROADMAP slice 6: CPU re-measure with prefix sharing off vs on against local Fuel main `ab97c5c21` (sharer TTFT ~60 s -> 2.3 s, bit-identical, n=1 rep, two runs), the GPU windows that produced no numbers and why, and the Fuel lane's CUDA TTFT figure cited as theirs. Audit row B4 marked done (#234).

## 0.19.26

### Changed
- The request-body cap is now explicit: `MAX_REQUEST_BODY_BYTES` (2 MiB) applied with `DefaultBodyLimit::max` in `build_router`. This is the same figure axum 0.8 already applied to `Json`/`Bytes`/`String` extractors, so behaviour is unchanged; ROADMAP audit row A7 was wrong that there was "no limit". Tests pin both the cap and the axum default it matches.

## 0.19.25

### Fixed
- `OutputContractSpec::Json` now parses: `try_parse` returned `None` for every input, so a Json contract could never succeed. It accepts the whole text, a Markdown code fence body, or the first parseable `{..}`/`[..]` span, and yields `ContractOutput::Json { value }`. Bare scalars count only as the whole text. (ROADMAP A3)

## 0.19.24

### Removed
- `src/hub.rs` and the `hf-hub` dependency. The file was not declared in `lib.rs` (never compiled) and had no callers; the server takes local model paths only. Network fetch is a future `mlmf-source-hf` crate (PM ruling 2026-10-25, ROADMAP audit B13).

## 0.19.23

### Changed
- Serving now runs Fuel's `PagedSchedulePolicy::Priority` (was `AdmissionOrder`), so the `X-Lightbulb-Priority` header decides the ORDER sessions are served within each scheduler tick (prefill, then decode) and who gets pool blocks first under pressure; it was recorded and ignored before. It does not cap how many sessions advance per tick (`max_batch` only chunks the batched forward), so the effect under light load is small. Ties keep admission order, so equal-priority traffic is unchanged. New test `serving_policy_serves_a_later_higher_priority_session_first_within_a_tick` (with an `AdmissionOrder` contrast arm). PM ruling 2026-10-25 (ROADMAP audit B4).

## 0.19.22

### Fixed
- `GET /v1/models` now works (it was registered POST-only, so every OpenAI client got 405) and lists what is actually loaded: the runner's model (`default_model`) while one is loaded, an empty list otherwise. The hardcoded `lightbulb-default`/`lightbulb-7b`/`lightbulb-13b` roster is gone. `POST /v1/models` still answers the same way.

### Added
- `GET /v1/models/{model}`: the model object, or an OpenAI-shaped 404 (`model_not_found`). ROADMAP audit row A1.

## 0.19.21

### Fixed
- The twelve `/v1/lightbulb/{knowledge,reasoning,state,tools}/*` routes now answer `501 Not Implemented` with a typed error instead of a success body that did nothing (`knowledge/add` returned `success: true` and a random UUID and stored nothing). The ~300 lines of unused request/response types are gone. PM ruling 2026-10-25 (ROADMAP audit A2).
- `src/api/mod.rs` module doc no longer claims auth "via auth-framework" (not a dependency; auth is the `api_keys` table with SHA-256 hashes) or lists the reserved routes as working features (A10 doc line).

## 0.19.20

### Added
- ROADMAP: spec-to-roadmap audit section (rows A1-A12 serving/API, B1-B14 engine/Fuel, C1-C5 tests, D1-D5 docs/provenance, plus the existing ROADMAP lines that contradict the code). Docs only.

## 0.19.19

### Added
- `docs/THIRD_PARTY_NOTICES.md`: credits `src/backend/marlin_ffi.rs`'s origin (`guoqingbao/attention.rs`, MIT; CireSnave's 2026-08-20 interface ruling unchanged), records removed third-party material, and says plainly that a per-dependency licence list is not yet generated.

### Fixed
- README no longer says the licence files and third-party notices are missing (they exist / now exist). `PROVENANCE.md` notes `parallel_cache_builder.rs` is gone.

## 0.19.18

### Changed
- `ModelRunner::start`/`start_with_options` no longer ignore `dtype`: anything other than unset or `f32` (also `float32`/`fp32`) returns the typed `UnsupportedDtype` error (recover with `downcast_ref`) naming the request and why, instead of a log warning and silent f32. All in-repo callers already pass `"f32"`. BF16/F16 weights remain unwired (needs fuel#489, Fuel 0.25.13+, not yet on crates.io).

## 0.19.17

### Changed
- ROADMAP slice 6: Fuel-lane root cause of the TTFT (prefill re-plans per token; fix in Fuel, #227) and the GPU attempt 2026-10-25 (OFF arm only, no verdict).

## 0.19.16

### Fixed
- `BlockPrefixIndexFor::record` is now first-writer-wins. It used to re-point an already-indexed chain at the newest prompt's session, so when that session finished `forget_donor` dropped the chain and the still-live original donor was no longer found: with prefix sharing on, a live donor served exactly ONE sharer and every later request ran cold (measured 2026-10-24, CPU, `cache_stats.hits` 2 of 4). New test `a_finished_sharer_does_not_orphan_the_live_donor`.

### Added
- `examples/prefix_sharing_bench.rs`: prefix sharing OFF vs ON through the real `ModelRunner` (TTFT, decode tok/s, no-share control, greedy bit-identity OFF vs ON, host load at start/end). ROADMAP slice 6.

### Changed
- CI: re-pinned the advisory CodeRipper portfolio check to coderipper `ee9c395` (0.9.24).

## 0.19.15

### Changed
- Deps: `fuel`/`fuel-*` 0.24.0 -> 0.25.10 (all eight crates; latest on crates.io). Breaking in Fuel 0.25.0 (#477): `fuel_loaders::quantized::gguf_file::Content::read(&mut File)` is gone; the three call sites (`src/gguf/mod.rs`, `loader_gguf.rs`, `loader_gguf_qwen3.rs`) now use `Content::open(&Path)`. Fuel documents four malformed-input-only metadata differences vs `read` (duplicate keys first-wins, no trailing-NUL strip, non-0/1 Bool bytes accepted, non-UTF-8 keys rejected); Lightbulb uses Fuel's `Content` only to derive numeric config, strings come from its own parser.

### Fixed
- `tests/gguf_e2e_weight_load_census.rs`: `stories15M-q4_0`/`q8_0` now load (the `freq_base` gap is closed in Fuel), so `KNOWN_FAILURES` is empty and ROADMAP's GGUF corpus section says so.

## 0.19.13

### Added
- ROADMAP research-track item 1, slice 3: `ServingDriver` can now EXPLOIT a `BlockPrefixIndex` hit -- register the donor's blocks as a Fuel `PrefixId` and admit via `PagedSessionScheduler::add_session_sharing_prefix` -- instead of only detecting it. Off by default, so serving behavior is unchanged. Toggle: `ApiConfig::model_prefix_sharing` / `EngineOptions::prefix_sharing` (new `ModelRunner::start_with_options`; `start` is unchanged and uses the defaults), set from the `LIGHTBULB_PREFIX_SHARING` env var read only in `main.rs` (documented in README). Not to be enabled by default until a measured benchmark shows a win (ROADMAP row). A full-block-aligned repeat shares one block fewer (Fuel rejects a share with no suffix); registrations are keyed by exact `(donor, blocks)`; any Fuel refusal falls back to a cold admission.

## 0.19.12

### Fixed
- `src/quantization/mod.rs` module doctest imported the removed `candlelight` crate and the deleted Norm Tweaking types, so `cargo test --doc` failed to compile it. Example trimmed to the dequantize/requantize calls that still exist.

## 0.19.11

### Changed
- Deps: `fuel`/`fuel-*` 0.22.4 -> 0.24.0 (all eight crates; latest on crates.io per the standing dependencies rule). No source changes needed: `cargo check --all-targets --features fuel-engine` is clean.

## 0.19.10

### Changed
- CI: re-pinned the advisory CodeRipper portfolio check to coderipper `d14a22b` (installs 0.9.14; the old pin installed 0.9.6), per the coderipper lane's repin notice.

## 0.19.9

### Fixed
- **ROADMAP.md: corrected M2's cache-management and FlashAttention "✅ COMPLETE" claims,
  contradicted (not just unverified) by the Candle removal (#195).** StreamingLLM/H2O/
  voting/cache-span eviction all cite `ParallelCacheBuilder` as their integration point --
  removed 2026-10-22 (`src/engine/mod.rs:329`) -- and cite three demo files
  (`streaming_llm_demo.rs`, `h2o_integration_demo.rs`, `span_management_demo.rs`) that no
  longer exist. The underlying cache modules survive, but their would-be Fuel-era
  successor (`SpanBlockMap`/`EvictionPlan` in `src/model_fuel/policies.rs`) has zero callers
  outside its own file -- same "built, never wired into the live driver" pattern as
  `batched.rs` and pre-slice-3 `BlockPrefixIndex`. The "hash-and-reuse prefill KV ... TTFT
  reduction >15% ... measured" claim is specifically false: that mechanism
  (`BlockPrefixIndex`) has been detection-only to date; real wiring is a separate, in-flight
  ROADMAP slice, not yet merged as of this correction.
  FlashAttention (M3.4) is a feature-gated no-op stub (`pub fn available() -> bool { true
  }`) behind a `flash-attn` Cargo feature that no longer exists in `Cargo.toml`, and its two
  cited evidence files (`benchmark_flashattention.rs`, `flash_attention_tests.rs`) are both
  gone. Each claim marked `⚠️ CONTRADICTED` in place pointing to one evidence block, per the
  pattern in #218/#219.

## 0.19.8

### Fixed
- **ROADMAP.md: corrected 23 false "✅ INTEGRATED" claims for 10 crates that were dead
  workspace scaffolding, not removed features.** `dynctx`, `mocopr-server`, `mocopr-client`,
  `web-server-abstraction`, `infra-storage`, `infra-fingerprinting`, `infra-network`,
  `infra-consensus`, `auto-discovery`, `coalescent` are none of them dependencies of
  `lightbulb` today, and `git log -S` on `src/` finds zero commits ever referencing any of
  their module paths there. Traced to the repo's initial commit (`98acb6a`), which scaffolded
  a multi-crate workspace including these as local path members / unused version pins; the
  very next commit to touch `Cargo.toml` (`633122f`, the project's second commit) replaced
  the whole file with the flat single-package structure still in use today -- these crates
  existed for exactly one commit, before any of the "INTEGRATED" prose citing them was
  written. Full evidence in `ROADMAP.md`'s new "dead scaffold crates" section; each of the 23
  sites marked `⚠️ CONTRADICTED` in place rather than repeating the evidence.

## 0.19.7

### Fixed
- **ROADMAP.md: corrected 3 false "✅ INTEGRATED: `distributed-config` crate" claims.** The crate
  was a direct dependency from the initial commit until #213 (2026-10-23) dropped it as unused,
  but `git log --all -S"distributed_config" -- src/` finds zero commits ever referencing that
  identifier under `src/` -- it was never actually called from any code, at any point in the
  project's history, not just stale after removal. Flagged (not fixed) the same claim pattern for
  several other never-dependency crates (`mocopr-server`, `web-server-abstraction`, `infra-*`,
  `coalescent`, `dynctx`, `candle-cuda-vmm`) elsewhere in the document's far-future milestones, for
  a follow-up docs-only audit PR.

### Changed
- **Repin the advisory CodeRipper `portfolio` CI job** (`.github/workflows/ci.yml`) to
  `ciresnave/coderipper/.github/workflows/portfolio.yml@30e012b7d400b10d88c1e294bd485e49975afc1e`
  (PM notice, 2026-10-24: fixes the default-branch ratchet red and a concurrent-run install
  failure in that upstream workflow). Verified the SHA and the workflow file both exist at it
  via `gh api` before applying. CI-only; no code behavior changes.

## 0.19.6

### Added
- **Advisory, non-blocking CodeRipper portfolio CI check** (CireSnave, 2026-10-23: "Roll out
  advisory-only, non-blocking CodeRipper checks everywhere.") New `portfolio` job in
  `.github/workflows/ci.yml`, calling CodeRipper's own reusable `portfolio.yml` workflow (public
  repo, pinned by SHA like every other action in this file:
  `ciresnave/coderipper/.github/workflows/portfolio.yml@c665210ad0972cf3ddb7bc81bdd7800c3248a938`).
  Not a required branch-protection check and no rule is silenced -- the PM's own gate treats this
  job as informational; the PM separately tracks baseline findings as individual ROADMAP rows per
  failing rule, not as CI failures to fix in this PR.

## 0.19.5

### Removed
- **`BatchedPagedDecoder`/`src/model_fuel/batched.rs` (2,585 lines), ROADMAP "research track item
  1" slice 4 reconciliation (PM-tasked, priority over slice 3).** Zero callers anywhere outside
  its own file and its own tests -- never wired into `ServingDriverInner`, `ModelRunner::start`,
  or anything else live; `scheduler_driver_paged.rs`'s `FuelPagedSchedulerDriver` is the one
  actually driving production serving. Built to fill a gap its own doc comment named directly
  ("there is no batched paged decode in Fuel at the HEAD this was written against"), which Fuel
  has since closed itself: `PagedSessionScheduler::step_batched` (Fuel 0.22.4, already used by
  `FuelPagedSchedulerDriver::step`) is exactly that missing upstream primitive. Its own
  measurements independently argued against keeping it regardless: a real benchmark recorded in
  its module doc showed its hand-rolled batched paged decode (fresh graph every call, no
  plan-once `DecodeSession`) running 5.58x-11.11x slower per sequence-token than the contiguous
  baseline, non-amortizing with batch size. Full decision and evidence: `ROADMAP.md`'s slice 4
  entry; full removed content in git history (same precedent as `scheduler_driver.rs`'s own
  deletion in 0.19.0). Verified green before removal (`cargo test --lib model_fuel::batched`,
  12 passed/0 failed/2 ignored) and after (`cargo test --lib` 647/647).

## 0.19.4

### Added
- **`InferenceJob.priority` wired through to Fuel's `set_priority` (M4 slice 5.4c completion).**
  `SchedulerDriver` (`src/engine/scheduled_runner.rs`) gained a `set_priority(id, priority: i32)`
  method, default no-op (same pattern as `handle_control`) so every existing implementor needs no
  change unless it has a real priority concept. `run_scheduled_jobs`'s admission loop now reads
  `job.priority` (parsed from the `X-Lightbulb-Priority` header) and calls
  `driver.set_priority(id, priority as i32)` right after a successful `try_admit`, logging (never
  failing the admission over) an error. `FuelPagedSchedulerDriver` is the one real implementor,
  forwarding to `PagedSessionScheduler::set_priority`; `ServingDriver` forwards to whichever of its
  three concrete arms (`F32`/`QuantizedGguf`/`QuantizedGgufQwen3`) is active. Proven by a new test
  (`FakeDriver` records every `set_priority` call it receives) rather than by compiling alone.
  **No live ordering effect yet**: every `BatchedServeConfig::policy` still defaults to
  `PagedSchedulePolicy::AdmissionOrder` -- Fuel's own doc says `set_priority` is read only under
  `PagedSchedulePolicy::Priority` and otherwise ignored. The value is recorded correctly; switching
  the default policy is a separate, not-yet-made decision, out of scope here.

## 0.19.3

### Changed
- **`try_connect_once` now uses `PgBackend::connect_with` with an explicit `TlsPolicy`**, instead
  of hand-building a `sqlx::PgPoolOptions` pool. `connect_with`'s own default (`TlsPolicy::Require`)
  overrides whatever `sslmode` a `DATABASE_URL` carries, so swapping it in with defaults could have
  silently broken any currently-working non-`Require` connection -- a new `tls_policy_for` picks the
  policy from `DATABASE_URL` itself instead: loopback host (test/local Postgres, usually started
  without certs) -> `TlsPolicy::Disable`, regardless of any `sslmode` on the URL; non-loopback with
  an explicit `sslmode=...` -> honored as given (`allow` maps to the closest equivalent, `Prefer`);
  non-loopback with no `sslmode` at all -> `Require` (the one case this picks something stronger
  than sqlx's own implicit `Prefer` default -- a tightening, never a weakening). Checked against a
  local docker Postgres container over loopback (`Disable` path; the full Postgres-gated
  `persistant_migrate_tests`/`api_integration_tests` suites, 16/16 + 3/3, pass against it with a
  fresh, `initdb`-created container) and against a `sslmode`-free non-loopback URL by code
  inspection (not independently checked against a live non-loopback Postgres in this session).
  Direct `sqlx` dependency removed (unused after this change); new direct `url = "2.5"` dependency
  added to parse `sslmode` and the loopback host from `DATABASE_URL`.

### Fixed
- **Security: `tokio` 1.53.2 -> 1.54.1, fixing RUSTSEC-2026-0386** (`AsyncFd::new` and related safe
  constructors violate I/O safety, patched >=1.51.6,<1.52.0 or >=1.53.3; verified against the
  advisory text and crates.io directly). Found via this repo's own `cargo deny` gate (added in
  0.19.2) while finishing this PR -- `cargo update -p tokio` was the whole fix.

## 0.19.1

### Fixed
- **Security: `ctutils` 0.4.2 -> 0.4.5, fixing RUSTSEC-2026-0385** (non-constant-time mask
  generation / `u128` comparisons on `ctutils::Choice`, patched >= 0.4.4; verified against the
  advisory text and crates.io directly, not just the notice). Transitive dependency only -- no
  direct pin in `Cargo.toml`, so `cargo update -p ctutils` was the whole fix. `cargo test --lib`
  658/658, `cargo fmt --all --check` and `clippy_gate.py` clean.

## 0.19.2

### Fixed
- **Security: RUSTSEC-2026-0258 (h2 0.3.27, "unbounded empty DATA frames") removed by dropping
  `distributed-config`.** `cargo tree -i h2@0.3.27` traced the whole chain to one unused direct
  dependency: `distributed-config = "0.1"` (only version ever published) pulled `reqwest 0.11.27`
  (`hyper 0.14` -> `h2 0.3.27`) and `jsonschema 0.17.1` transitively, and a repo-wide grep found
  zero actual uses of `distributed_config` in `src/` or anywhere else -- dropping the dependency
  removes the whole chain (confirmed: `h2`/`jsonschema`/`reqwest 0.11.x`/`hyper-tls 0.5` are all
  gone from `Cargo.lock`; only the modern `h2 0.4.20` remains).

### Added
- **`cargo deny` CI gate** (portfolio rule: CI and branch protection everywhere,
  CIRESNAVE-EXPECTATIONS.md §6.5), mirroring coderipper's/UniSQL's `deny` job and pinned action
  version. New `deny.toml`: real vulnerabilities fail the job; `unmaintained = "none"` and
  `yanked = "warn"` mirror `cargo audit`'s own existing default treatment of this tree's 4
  current unmaintained crates and one yanked `chacha20` (all pre-existing, not independently
  actionable from this repo, already non-blocking under `cargo audit`) rather than introducing a
  stricter failure mode for them on day one. License allow-list adds `MPL-2.0` (file-level/weak
  copyleft) and `CC0-1.0` (public-domain-equivalent) beyond coderipper's/UniSQL's own list --
  lightbulb's real tree needs them (`cssparser`/`cssparser-macros`/`dtoa-short`/`option-ext`/
  `selectors` use MPL-2.0; `tiny-keccak` uses CC0-1.0), confirmed by running `cargo deny check
  licenses` against this repo, not copied blind.

## 0.19.0

### Changed
- **Dependencies: `fuel`/`fuel-*` 0.20.71 -> 0.22.4 (CireSnave's standing newest-deps rule;
  publish independently confirmed via crates.io API + sparse index). No code changes needed for
  the bump itself.
- **Paged-scheduler port, slice 2 (ROADMAP research-track item 1): all three serving arms swapped
  from `SessionScheduler` to `PagedSessionScheduler`.** New `src/model_fuel/
  scheduler_driver_paged.rs::FuelPagedSchedulerDriver` replaces the deleted `scheduler_driver.rs::
  FuelSchedulerDriver` for `ServingDriverInner::{F32,QuantizedGguf,QuantizedGgufQwen3}` alike --
  Fuel 0.22.4 implements `PagedDecodeModel` for all three concrete model types, not just the one
  slice 1 originally sized against. `set_priority` is exposed as a new non-trait method on the
  driver (not yet called from `try_admit` -- that wiring is separate, tracked in
  `docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md` entry #2).
  **Breaking for anything depending on admission backpressure shape:** `PagedSessionScheduler::
  add_session` is optimistic (no up-front capacity pre-check), so `try_admit` can no longer return
  `AdmitError::NoCapacity` -- a session that can't fit is admitted and fails in isolation during
  its first `step`, surfacing as `FinishOutcome::Failed` instead (proven by a real test, not just
  documented). `SchedulePolicy::Batched{max_batch}` became `step_batched(max_batch)`, called
  unconditionally every tick (`max_batch=1` degrades to serial, proven equivalent by test).
  Verified: `cargo test --lib` 658/658 (incl. two pre-existing `scheduled_llama_engine` tests now
  exercising the Paged path), 5 new tests in `scheduler_driver_paged.rs`, `cargo fmt --all --check`
  and `clippy_gate.py` clean.

## 0.18.5

### Changed
- **Dependencies: `persistant` 0.4.1 -> 0.9.24, `persistant-sqlx`/`persistant-relational` 0.7.4 ->
  0.9.24 (CireSnave's standing newest-deps rule).** No lightbulb code changes needed: `cargo check
  --tests` and `cargo test --lib` (657/657) pass unmodified, and the full Postgres-gated suite
  (`persistant_migrate_tests` + `api_integration_tests`, 19/19) passes against a real local
  Postgres container, so the three-crate API lightbulb actually touches (`PgBackend`,
  `RelationalBackend`/`RelationalTx`, `Value`/`Row`/`RelError`, `persistant::blocking::Store`)
  held stable across the jump.

## 0.18.4

### Added
- **Failures-only, strict per-IP brute-force limiter (issue #130).** A second,
  separate counter from `pre_auth_attempt_limiter_middleware`'s flood limiter
  (which counts every request, successful or not, and so must stay generous):
  `auth_middleware` now records a failure (new `auth_failure_counts` table,
  migration V7) only on a REAL authentication failure — missing/malformed
  header, or a hash matching no live key, never a 500 or a success — and
  escalates to `429` once `max_auth_failures_per_minute_per_ip` (default 10/min)
  is crossed within the window, instead of the ordinary `401`. The security
  alert hook (`security_event.rs`) now fires from THIS crossing, not the flood
  limiter's, per the PM's instruction on #127's review ("item 4's alert
  threshold must key off that, not off this flood limiter, so alerts are not
  noise") — the flood limiter still 429s on its own threshold but no longer
  dispatches a `SecurityEvent`. Fails open on a database error recording the
  failure (returns the ordinary 401): unlike the pre-auth flood limiter, this
  sits after a real authentication decision has already been made, so a
  counter-write failure here is an observability gap, not an unmetered-
  guessing hole. Three new Postgres-gated tests (`#[ignore]`, run by
  `postgres_integration`): threshold escalation, per-IP keying, and the core
  claim that successful requests never arm this counter — verified against a
  real local Postgres container, not just compiled.

## 0.18.3

### Changed
- **Paged-scheduler port slice 2 re-sized against Fuel's merged `#456` (PM-tasked, 2026-10-23).**
  `ROADMAP.md`: slice 1 (`LlamaPagedAdapter`) is moot — Fuel implements `PagedDecodeModel`
  directly on its own `Llama3Model`/`QuantizedLlama3Model`, confirmed by reading
  `fuel-model-llama`/`fuel-transformers` at Fuel's merge commit. That same reading narrows slice
  2's scope: only `ServingDriverInner::QuantizedGguf` can swap (the plain `fuel_model_llama::
  LlamaModel` the `F32` arm uses never gets the trait). Two blockers found and recorded:
  `PagedSessionScheduler` has no per-session incremental-token accessor (breaks streaming;
  Fuel-side fix targeted for 0.22.2, no scope-cut accepted), and its `new()` takes no
  `SchedulePolicy`, breaking the one-generic-`run_batched`-for-all-three-variants pattern (needs
  a parallel `run_batched_paged`). `set_priority` already exists on `PagedSessionScheduler`,
  closing the parked M4 5.4c priority-wiring gap with no further Fuel work once slice 2 lands.
  No lightbulb code changes — `step()` cannot compile without the missing accessor, and shipping
  the rest uncompiled/unverified was declined.

## 0.18.2

### Changed
- **Commit the AWQ independent-reference fixture; retract the AWQ loader-wiring slice plan
  (PM-tasked, 2026-10-23).** `scripts/awq_reference/` (a WSL2+autoawq 0.2.9 reference-generation
  harness) and its output (`tests/fixtures/awq_reference/v1/qwen3_0_6b_awq_greedy.json`, real GPU
  provenance) are committed per PM ruling (`docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md` entry #4): the
  fixture validates any AWQ implementation's correctness, not only the one it was originally
  built against. **No Rust-side comparison test is added**: `src/loaders/awq.rs` and
  `src/model/awq_qwen3.rs`, the code `ROADMAP.md`'s "AWQ loader wiring: slice plan" sized a
  three-slice plan against, were themselves deleted in the candlelight removal (#195, 0.16.0,
  2026-10-22) — one day after that plan was written, before its own slice 2 part 2 reference
  comparison ever ran. `ROADMAP.md` retracted that section in place (not just caveated) and added
  a new "AWQ validation — blocked on a verified Fuel-side path" row naming the three
  not-yet-checked candidates elsewhere in the portfolio (`fuel_transformers::quant_w4a16`,
  `baracuda`'s Marlin, `mlmf-awq`) that might eventually consume this fixture. Two other stale
  AWQ claims found while fixing the above (an M3 status-table cell, a "CPU-unusable" bail-site
  list naming the same deleted files) corrected in place for the same reason.

## 0.18.1

### Changed
- **`cache_clear` real implementation (board PM task, 2026-10-22).** Was a literal `TODO` stub
  that always returned `cleared_entries: 0`/`freed_bytes: 0` and touched nothing. Now sends a new
  `ControlMsg::ClearPrefixCache` to the serving thread over a new administrative control channel
  (`ControlSender`/`ControlMsg`, `src/engine/model_runner.rs`) -- `ModelRunner::start` now returns
  `(InferenceRequestSender, ControlSender)` instead of just the inference sender, and
  `AppState.cache_control: Option<ControlSender>` carries it. `engine::scheduled_runner::
  run_scheduled_jobs`'s loop polls `ctrl_rx` every iteration (including the idle-wait branch, now
  `recv_timeout(50ms)` instead of a blocking `recv()`, so a control message reaches the loop even
  with zero inference jobs in flight) and calls the new `SchedulerDriver::handle_control` (default
  no-op, so `FakeDriver` and every other existing implementor needed no change).
  `ServingDriver::handle_control`/`clear_prefix_cache` (`src/model_fuel/scheduled_llama_engine.rs`)
  rebuilds `BlockPrefixIndexFor` from scratch and zeroes `SharedCacheStats` to match -- the HTTP
  handler never writes `cache_stats` directly, only the serving thread does, so there is exactly
  one writer and no race between an admin clear and live detection. The response reports a
  snapshot taken BEFORE sending the clear signal (the clear itself is necessarily async).
  `layer_indices`/`older_than_seconds` stay honestly unsupported -- the index has no per-layer or
  per-age structure to select against.

## 0.18.0

### Changed (breaking)
- **`cache_stats`/`CACHE_METRICS_LIVE` real again (board PM task, 2026-10-22, ROADMAP research
  track item 1 / `docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md` entry #1).** `ServingDriver`
  (`src/model_fuel/scheduled_llama_engine.rs`) now carries a
  `BlockPrefixIndexFor<SessionId>` — the chain-hash prefix index
  `src/model_fuel/policies.rs`'s `BlockPrefixIndex` already built and proved correct for Fuel's
  block-pool `SessionHandle`, generalized (`BlockPrefixIndexFor<D>`, zero other callers so this
  is safe) so a caller with no live `KvBlockPool` session can still use it — and records/looks
  up every admitted prompt's token prefix on the live Fuel path, writing real
  `hits`/`misses`/`insertions`/`entries`/`evictions` into `SharedCacheStats`.
  **Detection only, not exploitation**: a detected hit is NOT spliced into the donor's KV blocks
  and does NOT skip prefill yet — that needs `fuel_inference::multi_session::
  PagedSessionScheduler` (`add_session_sharing_prefix`), a different scheduler than the
  currently-wired `SessionScheduler`, out of scope for this slice. `CacheStatsResponse` never
  surfaces a "tokens saved" figure, so nothing here claims one. `total_size_bytes` stays an
  honest `0`: the index stores hash chains, not KV bytes. **Breaking**: `/v1/lightbulb/admin/
  cache/stats` now reports `status: "live"` with real values instead of
  `unavailable_on_backend` — a behavior change on an existing endpoint's response shape.
  `src/api/admin.rs`'s cache-stats regression-guard tests rewritten to assert real values
  (idle-zero + primed-real), mirroring the `scheduler_stats`/`scheduler_queue` pattern #204 set.

## 0.17.3

### Changed
- **Fuel 0.20.71 published; bumped the dependency pin (all `fuel`/`fuel-*` crates, and
  `baracuda-*` alpha.140 -> alpha.147 transitively).** Two flips, both from HANDOFF.md:
  1. **`tests/gguf_e2e_weight_load_census.rs`'s `KNOWN_FAILURES`**: Fuel's `derive_config` now
     defaults `llama.attention.head_count_kv` for pre-GQA exports, closing that gap. Re-measured
     against 0.20.71: `stories15M-q4_0.gguf`/`stories15M-q8_0.gguf` still fail, now for a
     DIFFERENT, previously-masked key (`llama.rope.freq_base`, also not defaulted) — updated
     `KNOWN_FAILURES` to the new cause rather than removing the entries; still 9/11 weighted
     corpus files load end-to-end, unchanged.
  2. **`scheduler_stats`/`scheduler_queue` are live again.** `ServingDriver`
     (`src/model_fuel/scheduled_llama_engine.rs`) now mirrors every real admission/departure on
     the Fuel serving path into the shared `MemoryAwareScheduler` (`mirror_admission`/
     `mirror_departure`), rebuilding what the deleted candlelight `run_jobs` path used to do
     (M4 slices 5.4a/5.4b), against the live Fuel path instead. Split the old combined
     `SCHEDULER_AND_CACHE_METRICS_LIVE` flag into `SCHEDULER_METRICS_LIVE` (now `true`) and
     `CACHE_METRICS_LIVE` (**still `false`**): the cache-stats gap does NOT close the same way --
     the currently-wired `fuel_inference::multi_session::SessionScheduler` has no prefix-cache
     concept at all (no prefix sharing; that's research track item 1's unwired territory), so
     there is nothing real to report yet. Flipping it anyway would have reintroduced exactly the
     "never-written value passed off as real" defect #201 existed to stop, just with a fabricated
     non-zero instead of a zero. Updated `src/api/admin.rs`'s regression-guard tests to assert
     real values for the scheduler fields; `cache_stats`'s stay unchanged (still asserting
     `unavailable_on_backend`).

## 0.17.2

### Fixed
- **ROADMAP.md's M4 slice 5.4c still described plumbing into `admit_pending`/`run_jobs`**, the
  candlelight-era path deleted entirely in #195 — corrected in place: that plumbing target is
  gone regardless of API shape.
- **Found while fixing the above (Sourcery, this PR): two conflicting PM rulings on 5.4c's
  priority API shape.** `docs/API-EXTENSIONS.md` documents Option B (the `X-Lightbulb-Priority`
  header, already implemented) per a 2026-10-21 ruling; this PR's own first draft recorded
  Option A (a top-level `priority` body field) per a same-day 2026-10-22 ruling made without
  reading `docs/API-EXTENSIONS.md` first. **RESOLVED 2026-10-22: Option B stands, Option A
  withdrawn.** `docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md` entry #2 and `ROADMAP.md`'s 5.4c note now
  say so. Neither option is wired to the live Fuel path, so nothing shipped was ever wrong.
  Docs only, no code changed.

## 0.17.1

### Fixed
- **ROADMAP.md still described candlelight as the default shipping path in three places** —
  the top "Note on Candle-first" banner, the "What is actually true" status section's
  Candle→Fuel port paragraph and file-count table (found during Sourcery review of this PR,
  missed by the first pass), and the prefix-matching research-track section's own scope
  correction — all retracted in place 2026-10-22 (not just caveated): candlelight was removed
  entirely in PR #195, Fuel is the sole, unconditional serving path, `fuel-engine` is a no-op.
  The prefix-matching section's blast-radius claim is corrected to distinguish which slices
  actually change live serving behavior (2 and 3) from prep/decision/blocked ones (1, 4, 5) —
  not every slice there touches the only production path equally. Also fixed: the "fuel-engine
  arm of `ModelRunner::start`" phrasing, which implied a feature-gated dispatch that no longer
  exists; and an overbroad "predate" disclaimer that swept in post-port evidence it shouldn't
  have. Docs only, no code changed.

## 0.17.0

### Changed
- **BREAKING: `cache_stats`/`scheduler_stats`/`scheduler_queue` report a typed
  `{"status":"live"|"unavailable_on_backend","value"?}` for every field that depends on the
  shared `SharedCacheStats`/`SharedScheduler` handles, instead of a raw number/`null`.** Fuel's
  `ModelRunner::start` never writes either handle (`docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md` gaps
  #1/#2) — now that Fuel is the sole serving path (PR #195), those endpoints were reporting a
  permanently-stale construction-time zero as if it were a genuine idle reading, which the
  gaps doc itself flagged as worse than the state before candlelight's removal. Affected
  fields: `cache_stats`'s `total_entries`/`total_size_bytes`/`hit_rate`/`eviction_count`;
  `scheduler_queue`'s `pending_requests`/`running_requests`; `scheduler_stats`'s
  `active_slots`/`queued_requests`/`scheduler_memory_used_bytes`/`eviction_pressure`. All
  report `unavailable_on_backend` today. Gated on a single new constant,
  `model_runner::SCHEDULER_AND_CACHE_METRICS_LIVE` (currently `false`) — flip it, and wire the
  handles, once Fuel's own admission/cache-counter mechanisms publish (cache counters 0.20.64,
  scheduler stats 0.20.65) and this shape goes live without further endpoint changes.
  `memory_usage_bytes` (system memory, unrelated to either handle) is unaffected.

## 0.16.5

### Fixed
- **README.md still described candlelight as the default, shipping backend** — removed
  entirely in PR #195 (2026-10-22). Rewrote the "Backends" section: Fuel is now the sole
  engine, `fuel-engine` is a no-op flag, dependencies are pinned by crates.io version
  (`0.20.61`, PR #196) rather than git revision. Added a pointer to
  `docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md` for the two real capability gaps the removal opened.
  No code changed; version bumped per the standing convention.

## 0.16.4

### Fixed
- **Retracted two stale ROADMAP.md sections describing code deleted in PR #195 (candlelight
  removal) as though it still existed.** "M3.6 — Multi-GPU Inference" (two call sites: the
  top-of-file honesty-audit summary and the detailed M3.6 section) described `src/multi_gpu/
  {distributed_cache,pipeline_parallel,tensor_parallel}.rs`'s eight runtime-bail sites and
  `ParallelCacheBuilder` — every one of those files and that type were deleted entirely in the
  candlelight removal (zero external callers, confirmed before deletion). "M4 —
  MemoryAwareScheduler integration: slice plan" described `run_jobs`/`admit_pending`/
  `EngineModel`/`ParallelModelManager` and the real `SharedScheduler` wiring slices 5.4a/5.4b
  landed into `run_jobs` — all of it removed in the same PR, confirmed by that file's own
  pre-removal comment ("`run_jobs` itself survives only as the candlelight path's job loop").
  `cache_stats`/`scheduler_stats`/`scheduler_queue`/real priority admission are consequently
  back to reporting nothing real on the current (Fuel-only) path — the exact hole this whole
  M4 plan existed to fill — already tracked as a real, open capability gap in
  `docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md` entries #1/#2, not re-derived here. Added prominent
  `SUPERSEDED` banners at each site rather than deleting the detailed history, which records
  real work and real lessons (the `EngineModel::step_batch` batch-shape hazard in particular)
  that whoever rebuilds this against Fuel should read.

No code changed; `Cargo.toml`/`Cargo.lock` bumped per the versioning convention
(every pushed change bumps), verified with `cargo metadata --locked`.

## 0.16.3

### Added
- **Re-created the end-to-end GGUF weight-load census through Fuel's own loader**
  (`tests/gguf_e2e_weight_load_census.rs`), replacing `tests/gguf_serving_census.rs` (deleted
  in PR #195 along with its `ParallelModelManager::load_gguf` target). Calls `model_fuel::
  loader_gguf::load_quantized_llama_gguf`/`loader_gguf_qwen3::load_quantized_qwen3_gguf`
  directly — the real, live serving-path loaders — not just metadata acceptance.
  **Result: 9 of 11 weighted corpus files load end-to-end, including all three IQ-coded files**
  (`IQ3_XS`/`IQ4_XS`/`Q2_K`), confirming the IQ dtype-gap closure (0.16.2) holds at
  weight-decode time, not just metadata acceptance.
  **New gap found, routed to the Fuel lane, not fixed here**: `stories15M-q4_0.gguf`/
  `stories15M-q8_0.gguf` fail — Fuel's `derive_config` requires `llama.attention.head_count_kv`
  and does not default it. These are pre-GQA karpathy-era exports that never declared the key
  (kv heads == attention heads is implied by its absence, per llama.cpp's own convention); not
  malformed, not an IQ-dtype issue. Pinned as `KNOWN_FAILURES` in the new test so either
  direction (fixed upstream, or a new/different failure) is caught rather than silently passing.
  `ROADMAP.md`'s GGUF corpus section and `docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md`'s entry #11
  updated with the full writeup.

Verified clean: `cargo check --lib --tests --examples --benches --features fuel-engine`,
`cargo fmt --check`, `python scripts/clippy_gate.py`, `cargo metadata --locked`, `cargo doc
--no-deps --lib`, and `cargo test --test gguf_e2e_weight_load_census -- --ignored --nocapture`
against the real corpus.

## 0.16.2

### Fixed
- **Re-measured the IQ dtype gap on the real GGUF corpus — RESOLVED.** Was "3 of 13 weighted
  files refuse on an unrepresentable IQ/K-quant tensor dtype" (measured 2026-09-09, parked on
  the Fuel migration). After PR #195 (candlelight removed) and PR #196 (Fuel 0.20.61, GAP-211
  B1's widened `GgmlDType` table): **0 of 11 weighted corpus files refuse**, including the
  three carrying 180-210 tensors each of dtype 20/21/23 (IQ4_NL/IQ3_S/IQ4_XS). Updated
  `tests/gguf_dtype_census.rs`'s accepted-dtype table (`CANDLE_ACCEPTS` → `FUEL_ACCEPTS`,
  matching Fuel 0.20.61's real table) and rewrote its regression-guard test (`the_refused_
  number_is_a_dtype_code_and_not_a_tensor_index` → `the_iq_dtype_gap_stays_closed`) to assert
  zero refusals going forward rather than requiring at least one — the old test's own "both
  arms or nothing" guard correctly caught that its original scenario no longer has any subject
  matter in this corpus. `ROADMAP.md`'s entry updated with the dated re-measurement and its
  ref. Still open, not claimed here: end-to-end weight-loading verification through Fuel's own
  loader (`tests/gguf_serving_census.rs`, deleted in PR #195, not yet re-created) — this
  re-measurement is metadata/tensor-directory acceptance only.

Verified clean: `cargo check --lib --tests --examples --benches --features fuel-engine`,
`cargo fmt --check`, `python scripts/clippy_gate.py`, `cargo metadata --locked`, and
`cargo test --test gguf_dtype_census -- --ignored --nocapture` against the real corpus.

## 0.16.1

### Changed
- **Moved the `fuel` dependency family off the git source onto crates.io** (Fuel 0.20.61, all
  40 crates, published 2026-10-22; CireSnave's standing rule, CIRESNAVE-EXPECTATIONS §6.8: no
  cross-repo deps by relative path/git where crates.io has them). `fuel`/`fuel-cpu-backend`/
  `fuel-model-llama`/`fuel-transformers`/`fuel-loaders`/`fuel-ir`/`fuel-inference`/
  `fuel-cuda-backend` all pinned to `"0.20.61"` by version. The main crate publishes under the
  name `fuel` directly -- no `package = "fuel-core"` rename needed as it was for the git
  source; crates.io's own `fuel-core` (v0.48.x) is the unrelated Fuel blockchain client and was
  confirmed NOT accidentally pulled (checked `Cargo.lock`: no `fuel-core` entry anywhere).

### Fixed
- **Found and fixed a stale test while verifying the migration**:
  `tests/chat_template_render.rs`'s `a_gguf_with_an_unsupported_tensor_dtype_falls_through_
  and_says_why` pinned the OLD behavior -- a GGUF whose tensor directory names an unmodeled
  quantization used to make the whole file unreadable (metadata included). Fuel 0.20.61
  (GAP-211 B1) made `fuel_formats::gguf::Content::read` lenient: an unsupported tensor dtype is
  now recorded and skipped rather than aborting the read, so metadata (including
  `tokenizer.chat_template`) resolves normally regardless of what any individual tensor's dtype
  is. Verified this is unconditional (not dtype-specific) with a deliberately-invalid dtype code
  (`100`, never a valid GGML type). Renamed to
  `a_gguf_with_an_unsupported_tensor_dtype_still_resolves_its_metadata` and rewritten to assert
  the new (better) behavior. Also updated a stale comment in `src/gguf/mod.rs` asserting "the
  IQ codebook family is rejected by candle AND by fuel", which this exact migration made false.
  **Known follow-up, not done here**: GAP-211 also widened `GgmlDType::from_u32` to accept the
  entire IQ family (codes 16-23, 29), TQ (34, 35), and MXFP4/NVFP4 (39, 40) -- the "3 of 13
  weighted GGUF corpus files refuse on an unrepresentable dtype" figure in `HANDOFF.md`/
  `ROADMAP.md` is now stale and needs re-measuring against the real corpus
  (`tests/gguf_dtype_census.rs`), not assumed fixed.
- `cargo audit`: unchanged from pre-migration (`h2`/`chacha20`/etc. findings are pre-existing,
  confirmed by diffing `Cargo.lock` against `origin/main`'s, not introduced by this migration).

Verified clean: `cargo check --lib --tests --examples --benches --features fuel-engine`,
`cargo fmt --check`, `cargo test --tests` (CI's skip list), `cargo test --features fuel-engine
--tests --no-run`, `cargo doc --no-deps --lib`, `cargo metadata --locked`, `python
scripts/clippy_gate.py`.

## 0.16.0

### Breaking
- **Removed the `candlelight` dependency entirely** (CireSnave, 2026-10-22, verbatim: "I've
  got an easy solution for Lightbulb. Remove all dependencies on Candle and Candlelight and
  then start fixing the errors that leaves."). The default, non-opt-in serving path is now
  unconditionally Fuel-backed (`src/model_fuel/`) -- the `fuel-engine` feature flag that used
  to select it is now a no-op kept only so existing callers (including CI) don't break.
  Removed: `ParallelModelManager` and its 16 supporting `src/model/*.rs` files; `run_jobs`/
  `EngineModel` and ~10 helper functions in `src/engine/model_runner.rs` (confirmed dead by
  that file's own pre-removal comment: Fuel's path never called `run_jobs`); `AwqQwen3` +
  Marlin kernels (`src/backend/marlin.rs`) + the whole `src/loaders/` module (zero production
  callers -- `load_awq_llama` was never wired in); the `lora`, `pruning` (algorithm body --
  `name_mapping` survives) and `quantization::norm_tweaking` modules (zero callers); the
  Tensor-typed halves of `src/cache/{prefix_cache,tiered_storage}.rs` (the byte-level
  `DiskStore`/plain `PrefixCacheConfig`/`PrefixCacheStats` survive -- real Fuel dependencies);
  the entire `ParallelCacheBuilder`/`ParallelKvCache`/`kv_compression`/`tensor_codec` cluster
  (confirmed superseded, not a gap -- `tests/parallel_kv_cache.rs`'s own pre-removal doc
  comment already named Fuel's `kv_block_pool` as "a strict superset"); candlelight-typed
  multi-GPU tensor/pipeline parallelism (zero callers, never wired to the 8 known multi-GPU
  bail sites); `SpeculativeModel`/`SpeculativeDecoder` (zero callers; `SpeculativeConfig`/
  `SpeculativeStats` survive). `src/gguf/mod.rs`'s `Value`/`TensorInfo`/`Content` repointed to
  `fuel_loaders::quantized::gguf_file`'s API-compatible equivalents (confirmed field-for-field
  match against candle-core 0.10.2's shapes) rather than deleted, since this is genuinely live
  code (GGUF metadata introspection used throughout the test suite).
  Deleted (not ported -- real porting work, not a mechanical swap, tracked as follow-up in
  `docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md`): `tests/gguf_serving_census.rs`,
  `tests/enhanced_correctness_tests.rs`, `tests/flash_attention_tests.rs`,
  `tests/multi_gpu_validation.rs`, `tests/fused_rmsnorm_{perf,parity}.rs`, 30 of 34
  `examples/*.rs`, the sole `[[bench]]` target. Fixed two silu/sigmoid tests in
  `tests/kissref_differential.rs` that claimed to test "the real code path" -- true via
  candlelight, no longer true now that the real path is `fuel::lazy::Tensor::silu()`
  (`src/model_fuel/batched.rs:975`); kept the harness-self-test by swapping in plain f32 math.
  Found and fixed along the way: `ModelRunner::start`'s Fuel implementation was still
  `#[cfg(feature = "fuel-engine")]`-gated even though it is now the only implementation --
  `src/api/mod.rs` calls it unconditionally, so the default (non-`fuel-engine`) build no longer
  compiled until this was made unconditional too.
  **Real capability gaps opened** (candlelight provided these; Fuel's live path does not, and
  this is NOT a Lightbulb-side bug to fix -- see `docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md` for
  the full writeup and routing): the `cache_stats`/`scheduler_stats`/`scheduler_queue` admin
  endpoints silently go dark (M4 slices 5.4a-c's real admission/departure mirroring and
  prefix-cache stats had no Fuel-side equivalent to move to); f16/bf16 dtype selection for
  SafeTensors models (pre-existing Fuel limitation, no longer avoidable via the candlelight
  fallback). AWQ quantized inference is recorded as likely-superseded-but-unverified: three
  other portfolio projects (fuel, baracuda, mlmf) have their own quantization/Marlin code,
  parity not yet checked from this side. The WSL2 AWQ reference-fixture methodology
  (`scripts/awq_reference/`) is kept regardless -- it validates any AWQ implementation,
  including whichever one (if any) eventually replaces this.
  `cargo check --lib --tests --examples --benches --features fuel-engine`, `cargo fmt --check`,
  `cargo test --tests` (CI's skip list), `cargo test --features fuel-engine --tests --no-run`,
  `cargo doc --no-deps --lib`, `cargo metadata --locked`, and `python scripts/clippy_gate.py`
  (baseline updated: 610 -> 289 diagnostics, a real drop from deleting ~40 files, not a
  measurement artifact) are all clean.

## 0.15.0

### Fixed
- **AWQ slice 2 (part 1): `AwqQwen3` used the wrong `head_dim` for every real Qwen3 dense
  checkpoint.** `Qwen3RotaryEmbedding::new` and `Qwen3AwqAttention::new` both computed
  `head_dim = hidden_size / num_attention_heads` directly, but every Qwen3 dense model
  (confirmed on `Qwen/Qwen3-0.6B`'s and the AWQ slice-2 target `Orion-zhen/Qwen3-0.6B-AWQ`'s
  `config.json`, both of which set `hidden_size: 1024`, `num_attention_heads: 16` -- formula:
  64 -- and `head_dim: 128` explicitly) sets `head_dim` independently of that ratio, the same
  way `fuel_transformers`' GGUF Qwen3 reader already treats it (read from
  `qwen3.attention.key_length`, never derived). `AwqQwen3::new` sized `q_proj`/`k_proj`/
  `v_proj`/`o_proj` for the wrong shape and failed with a `qweight` shape mismatch on exactly
  this checkpoint -- the deeper reason slice 1's tied-embedding fix alone was not enough to
  load it. Fixed: `Qwen3Config` gains `head_dim: Option<usize>` (`#[serde(default)]`, matching
  HF's own optional field) and `effective_head_dim()`, which every call site now uses instead
  of recomputing the formula. Red-first, synthetic `VarBuilder` fixture (`head_dim: Some(256)`
  against a config whose formula gives 64, CPU-only, no GPU/corpus dependency): demonstrated
  failing against the pre-fix code (`"Failed to load q_proj: Failed to load qweight"`), passing
  after.
- AWQ checkpoint pinned for slice 2's end-to-end proof: `Orion-zhen/Qwen3-0.6B-AWQ` at commit
  `9f607bee5fca19cba0bd2b383ba804c89385ea18` (no tagged release; HEAD of `main` as of
  2026-10-22). Licence: the AWQ repo itself is `gpl-3.0`; its base model `Qwen/Qwen3-0.6B` is
  `apache-2.0`. Recorded in `src/test_models.rs` (`AWQ_MODEL_REPO`, `AWQ_BASE_MODEL_REPO`,
  `AWQ_PINNED_REVISION`) alongside a `LIGHTBULB_AWQ_MODEL_DIR`-resolving `awq_qwen3_dir()`,
  mirroring `tinyllama_dir`'s convention. The end-to-end GPU generation-vs-reference-
  implementation test itself is blocked on a Windows packaging gap in `autoawq` (no prebuilt
  wheel for this platform/Python combination; its `triton` dependency has no Windows wheel on
  PyPI either) -- not started; see the PM thread for the options.

### Breaking
- `Qwen3Config` (`src/model/awq_qwen3.rs`) gains a mandatory `head_dim: Option<usize>` field
  for direct struct construction (Rust struct literals don't honor `#[serde(default)]`; only
  `serde` deserialization does) -- same class of change, and reason, as 0.14.0's
  `tie_word_embeddings` bump.

## 0.14.0

### Added
- **AWQ slice 1: `AwqQwen3` now loads tied-embedding Qwen3 checkpoints (PM-tasked 2026-10-21).**
  Every Qwen3 dense model up to ~4B ships `tie_word_embeddings: true` -- `lm_head` is a
  shared-tensor alias to `embed_tokens.weight` (confirmed via a safetensors header range-fetch
  on `Orion-zhen/Qwen3-0.6B-AWQ`: `__metadata__` carries `{"lm_head.weight":
  "model.embed_tokens.weight"}`), never its own AWQ-quantized tensor set. `AwqQwen3::new`
  previously built an `AwqLinear` for `lm_head` unconditionally, failing on every such
  checkpoint. A new `LmHead` enum (`Quantized`/`Tied`) checks the tensor's actual presence
  first, the config flag only as a fallback. Red-first, with a synthetic in-memory
  `VarBuilder::from_tensors` fixture (no downloaded weights): demonstrated failing against the
  pre-fix code, passing after. `cargo test --lib`: 889 passed, 0 failed, 25 ignored.
- ROADMAP.md's AWQ slice plan corrected: this is now slice 1 (done); the previously-sized
  "prove correctness end-to-end against a real checkpoint" work moves to slice 2.

### Breaking
- `Qwen3Config` (`src/model/awq_qwen3.rs`) gains a mandatory `tie_word_embeddings: bool` field
  for direct struct construction (Rust struct literals don't honor `#[serde(default)]`; only
  `serde` deserialization does) -- same class of change as 5.4a/M4's priority field, hence the
  second-number bump pre-1.0.

## 0.13.5

### Added
- **Multi-GPU hardware limitation note + AWQ loader wiring slice plan (PM-tasked 2026-10-21).**
  (1) Recorded that this box has exactly one GPU, so the 8 known multi-GPU bail sites
  (`src/multi_gpu/*.rs`) are UNVERIFIED BY HARDWARE here -- design/unit review only, no
  multi-GPU work started. (2) ROADMAP's "Phase 3 IN PROGRESS: Model loader integration" claim
  for AWQ was wrong -- measured at 0% wired: `load_awq_llama` has zero callers anywhere, no
  `--awq` flag exists, and `ParallelModelManager::load`/`load_adaptive` both call
  `load_local_llama` unconditionally. Sized as a 2-slice plan: slice 1 proves the existing
  loader/model correct standalone against a real small AWQ checkpoint and a pinned reference
  (needs finding a small-enough model first); slice 2 wires it into the real batched serving
  engine (not sized yet -- `AwqQwen3`'s forward pass doesn't match the engine's batched
  interface, and which fix is right depends on slice 1's findings). Docs only, no code changed.

## 0.13.4

### Changed
- **Parked ROADMAP.md's "task A" (IQ3_XS/IQ4_XS/Q2_K dtype refusals) as blocked on the Fuel
  migration (PM-tasked 2026-10-21).** candlelight's vendored `candle-core` 0.10.2 (the shipping
  default path) is missing dequantization kernels for the entire IQ codebook family (dtype
  codes 16-29) -- 180-210 of 272 tensors in each of the 3 refusing files, not "one tensor."
  Fuel's own GAP-211 B2 already implemented this class of decode for Fuel's path (`0.20.14`);
  writing the same kernels into candlelight now, a fork lightbulb is migrating away from, would
  be throwaway work. Docs only, no code changed.

## 0.13.3

### Fixed
- **`stories15M-q4_0.gguf`'s "unexplained refusal" in `gguf_serving_census`, closed (PM-tasked
  2026-10-21).** Root cause: it is `LLAMA_SPM_VOCAB_SHA256`'s own oracle-verified 32000-token
  vocabulary with exactly one token (id 30143) corrupted by this file's own conversion, from
  `"\u{feff}"` (BOM) to `""` -- confirmed by a token-by-token diff against three independent
  sources (its own sibling `stories15M-q8_0.gguf`, `tinyllama-1.1b-chat-v1.0.Q4_0.gguf`,
  `ggml-vocab-llama-spm.gguf`), not a new or different vocabulary. Added
  `STORIES15M_Q4_VOCAB_SHA256` to `spm_derivation_warrant`'s allowlist, with the strongest
  warrant of the four weaker entries (an oracle-verified parent vocabulary, not "no oracle
  exists"). Red-first test:
  `stories15m_q4_0_shares_the_llama_vocabulary_minus_one_corrupted_token` -- demonstrated
  failing with the allowlist entry removed (`the allowlist entry for this digest is missing`),
  passing with it restored. `gguf_serving_census` (local corpus only, never hosted CI) goes
  from 9/13 to 10/13 weighted files loading, 0 "unexplained" refusals (was 1).

## 0.13.2

### Fixed
- **Retracted ROADMAP.md's stale "GGUF loads 1 model in 30" claim (PM-tasked
  2026-10-21).** It was never re-derived against this repo's own later-measured
  numbers (2026-09-09: 23/30 tokenizers rebuilt, 8/11 weighted files load) and
  pointed at a pre-tokenizer-rule avenue that is EXHAUSTED, not open -- every
  `tokenizer.ggml.pre` value in the local corpus already has a verified
  implementation or a documented permanent refusal. Replaced with today's
  re-measurement (`main` `f475ed8`, corpus `C:\Models`, 32 files, run only
  against a local `LIGHTBULB_GGUF_CORPUS` -- never hosted CI): 24/32 tokenizers
  rebuild, 13 weighted files (9 load, 3 refuse on an unrepresentable IQ/K-quant
  dtype, 1 refuses for a new, as-yet-unexplained reason -- tracked as its own
  follow-up PR, not fixed here). Docs only, no code changed.

### Added
- **PersistAnt adoption status, added to the Fuel-migration sizing doc (PM-asked 2026-10-21).**
  ROADMAP.md now records that PersistAnt adoption is already complete in shipped code
  (`persistant-sqlx`/`persistant-relational` 0.7.4, "Step 5") for lightbulb's Postgres-backed
  API keys, audit logs, sessions, rate-limit usage and auth-attempt-count storage --
  `tokio-postgres`/`refinery`/`postgres-types` remain only in `[dev-dependencies]`, deliberately,
  for upgrade-path and raw-schema tests. Nothing blocked.

### Fixed
- **RustSec lock-only update.** `cargo update` for the semver-compatible fixes:
  `rustls` 0.23.45 -> 0.23.46 (RUSTSEC-2026-0346/0347/0348/0349), `rustls-webpki` 0.103.15 ->
  0.103.16 (RUSTSEC-2026-0382), `webpki-root-certs` 1.0.9 -> 1.0.10 (RUSTSEC-2026-0383),
  `webpki-roots` 1.0.9 -> 1.0.10 (RUSTSEC-2026-0381; the OTHER `webpki-roots` line in the lock,
  0.26.11, pulled by `ureq` v2.12.1 via our own `hf-hub` v0.4.3 dependency, is **not** flagged by
  any advisory -- confirmed via `cargo audit`, not assumed), `h2` 0.4.15 -> 0.4.20 and
  `quinn-proto` 0.11.16 -> 0.11.19 (RUSTSEC-2026-0258/0338/0339/0340/0341/0342, found by the same
  audit pass though not in the PM's original list). `cargo check --bins` and `cargo test --lib`
  (886 passed) both green after the bump.
- **Not fixable from this repo, reported rather than attempted:** `zip` 7.2.0 (pulled by
  `candle-core` via `candlelight`) and `zip` 8.6.0 (pulled by `fuel-core` and others via `fuel`)
  both need >=9.0.0 (RUSTSEC-2026-0367/0368/0369) -- both are transitive pins one major version
  below the fix, owned by candlelight's and fuel's own `Cargo.toml`, not lightbulb's; `cargo
  update -p zip` cannot cross a major-version boundary a dependent itself declared. Likewise
  `h2` 0.3.27 (RUSTSEC-2026-0258, pulled by `distributed-config` v0.1.0's own `reqwest` v0.11
  dependency) has no newer `distributed-config` release to move to (checked crates.io: `0.1.0`
  is still the newest). Both need the owning upstream crate to bump its own dependency, not a
  lightbulb-side fix.

## 0.13.0

### Added
- **M4 slice 5.4c: real request priority, Option B (PM-ruled 2026-10-21).** `InferenceJob` gains
  a `priority: Priority` field, read from the `X-Lightbulb-Priority` HTTP header on
  `/v1/chat/completions` and `/v1/completions` (never the OpenAI-compatible JSON body -- see
  `docs/API-EXTENSIONS.md`), defaulting to `Normal` when the header is absent or unparseable.
  `admit_pending` now submits via `MemoryAwareScheduler::submit_priority_request` with the job's
  own priority instead of the plain `submit_request` (which always submitted `Normal`
  regardless) -- under eviction pressure, a `High`/`Critical` request is now queued rather than
  rejected where a `Low`/`Normal` one in the identical state is rejected outright. Red-first
  test: `admit_pending_honors_the_jobs_own_priority_not_always_normal`
  (`src/engine/model_runner.rs`), which fails against the pre-fix code (both priorities reject
  identically) and passes against the fix.

### Breaking
- `InferenceJob` (`src/engine/model_runner.rs`) gains a mandatory `priority: Priority` field --
  same class of change as 5.4a's `AppState.scheduler` type change (0.11.6 -> 0.12.0), hence the
  second-number bump pre-1.0. Every in-tree construction site is updated; an out-of-tree
  constructor would need to add the field.

## 0.12.4

### Added
- **Fuel dependency migration sizing (PM-tasked 2026-10-21).** ROADMAP.md gets a new section
  sizing the move from lightbulb's git-pinned Fuel rev to crates.io: `fuel` and its 12 companion
  crates are all published at `0.20.14` (checked live against the crates.io API), the pinned rev
  predates Fuel's GAP-348 `fuel-core` dissolution (so `Cargo.toml`'s `package = "fuel-core"`
  alias names a package that no longer exists upstream), and lightbulb's own exposure is lower
  than expected -- zero `fuel_core::` path references anywhere in `src/`, only nine
  `fuel::lazy::` facade-path usages across five files. Docs only, no dependency or code change;
  this is the sizing that must land before the migration itself, per the PM's ordering.

## 0.12.3

### Changed
- **M4 slice 5.5 verification finding: the `run_jobs` complexity refactor (ROADMAP.md slice plan
  item 6) appears already done**, as a side effect of extraction landed across slices 5.1-5.4b,
  not as dedicated 5.5 work. `run_jobs` is now 46 lines with the streaming/complete-mode branches
  already split into named helpers (`stream_job_step`, `finish_complete_job`,
  `demux_step_results`, `admit_pending`, `remove_cancelled_before_step`, `fail_whole_batch`);
  manual cyclomatic count on the remaining body is ~7, against item 6's cited limit of 12 (it was
  18 pre-extraction). All 10 `engine::model_runner::tests::*` unit tests pass. Flagged as a
  finding rather than closed outright: this is a manual estimate, not a read of Codacy's own
  number, since no PR in the slice plan touched `run_jobs` for its own sake to generate one. Docs
  only, no code changed.

## 0.12.2

### Added
- **M4 slice 5.4c deferred, with the real decision laid out.** Real `Priority` is blocked on how
  a caller specifies it, not on sizing: OpenAI's chat/completions schema has no priority field.
  ROADMAP.md now lays out the two real options (a non-standard top-level JSON field vs. a custom
  HTTP header) with their actual tradeoffs, a recommendation (the header, for an OpenAI-
  *compatible* API specifically), and an explicit answer to "does this need CireSnave" (no --
  single-project API extension, not a cross-portfolio or resource decision). Docs only, no code
  changed.

## 0.12.1

### Added
- **M4 slice 5.4b: `scheduler_stats`/`scheduler_queue` read the real shared scheduler**
  (`MemoryAwareScheduler::get_memory_stats()`), not `unavailable_reason`/`null` always. Real now:
  `scheduler_queue`'s `pending_requests`/`running_requests`; `scheduler_stats`'s new
  `active_slots`/`queued_requests`/`scheduler_memory_used_bytes`/`eviction_pressure` fields. Still
  unavailable, correctly: `queue` (the per-request list -- `priority_queue` has no enumeration
  API) and `scheduler_stats`'s `total_requests`/`completed_requests`/`failed_requests`/
  `average_latency_ms`/`throughput_tokens_per_sec` (`GET /metrics` is the right home, per the
  PM's 2026-10-16 ruling, not a duplicate counter here).
- **`cache_clear`'s `_scheduler` binding decided: left alone.** Calling `free_slot` on active
  admission slots from a "clear the prefix cache" endpoint would kill in-flight requests, not
  clear a cache -- the scheduler was never the right lever for this endpoint.
- **Corrected in place**, per the retraction rule: `scheduler_queue_reports_unavailable_not_zero`
  asserted "always null," which is now simply wrong on an idle scheduler (a real `0`). Renamed to
  `scheduler_queue_reports_real_zero_not_null_when_idle` with corrected assertions, plus two new
  tests (`..._reports_real_occupancy_once_a_request_is_admitted`, one per endpoint) priming the
  shared scheduler directly and reading the real occupancy back.
- `cargo test --lib`: 884 passed, 0 failed, 24 ignored (was 882/0/24 -- the +2 are the new
  occupancy tests). `scripts/clippy_gate.py`: clean. Both checkpoint-needing tests re-run by hand
  against real TinyLlama after this change: both still pass.

## 0.12.0

### Changed (breaking)
- **M4 slice 5.4a: `AppState.scheduler` is now `SharedScheduler` (`Arc<Mutex<MemoryAwareScheduler>>`),
  not `Arc<MemoryAwareScheduler>`** -- a public-field type change (pre-1.0, hence the 0.n bump).
  `check_admission`'s own `&self`-only design (slice 2) can't support `submit_request`/
  `allocate_pending_requests`/`free_slot`, which all need `&mut self`; interior mutability is what
  lets both the HTTP layer (reading) and `run_jobs` (writing, on its own thread) hold the same
  scheduler. `ApiServer::new`'s `scheduler` parameter and every `MemoryAwareScheduler` construction
  site across the tree (production and test fixtures) updated to match.
- `run_jobs` now mirrors real admission and departure into the shared scheduler's own `SlotPool`
  bookkeeping, not just its own `batch`/`modes`: `admit_pending` calls `submit_request` +
  `allocate_pending_requests` when a job joins (a chars/4 placeholder for `prompt_tokens`, the
  same heuristic `check_admission` already uses -- real tokenization hasn't happened yet at
  admission time); every removal site calls the new `release_scheduler_slot` helper,
  unconditionally (the scheduler mirror has no "the backend already freed it" case to skip,
  unlike `abandon_if_not_completed`). No real admission limit enforced yet -- still this sub-slice's
  scope, not 5.4a's.
- Red-first test `run_jobs_mirrors_real_admission_and_departure_into_the_shared_scheduler`: two
  concurrent jobs, the scheduler's tracked occupancy reaches 2 while both are in flight (impossible
  before -- nothing called `submit_request`/`free_slot` from `run_jobs` at all) and returns to 0
  once both complete.
- Re-verified both prior checkpoint tests (slice 5.1's cache-reuse-safety test, the cache-leak fix)
  against the real TinyLlama checkpoint after this change: both still pass.
- `cargo test --lib`: 882 passed, 0 failed, 24 ignored. `scripts/clippy_gate.py`: clean, no new or
  increased lints.

## 0.11.6

### Added
- **M4 slice 5.4 sub-plan.** Reading `MemoryAwareScheduler`/`SlotPool` before slicing found a real
  shape mismatch: `SlotPool` is its own independent bookkeeping state machine, not something that
  reads or drives `run_jobs`'s real stepping -- wiring it in means keeping a second, parallel
  bookkeeping structure in sync, not replacing the real one. Also: `AppState.scheduler` is
  `Arc<MemoryAwareScheduler>` (no interior mutability) today, but `submit_request`/`free_slot`
  need `&mut self`. ROADMAP.md now sizes 5.4 into 5.4a (make the scheduler mutably shareable, sync
  real admission/departure, red-first), 5.4b (wire `scheduler_stats`/`scheduler_queue` to the real
  shared scheduler), 5.4c (real `Priority`, sized but not designed -- the API-body shape is a real
  decision for whoever reviews it). Docs only, no code changed.

## 0.11.5

### Changed
- **M4 slice 5.3: `run_jobs` now steps every live request together, in one `step_batch` call per
  round** (`src/engine/model_runner.rs`), instead of one job running alone to completion before
  the next is even admitted (5.2's shape). New helpers: `admit_pending` (grows the active set,
  no cap yet -- that's slice 5.4's `SlotPool` job), `remove_cancelled_before_step` (the multi-job
  counterpart of the old `resp_tx.is_closed()` precheck for `Complete` mode), `demux_step_results`
  (routes each round's result to its own request's channel, using a per-job previous-token-count
  snapshot to detect a new token without depending on `step_batch`'s own unread/unreconciled
  return value), `fail_whole_batch` (a `step_batch` error aborts every active job together, per
  the trait's own doc -- no per-request granularity exists to do otherwise).
- Red-first test `run_jobs_steps_concurrent_requests_together_without_cross_contamination`: two
  jobs submitted together, `step_batch` observed with `batch.len() >= 2` while both are in
  flight, each still produces its own correct, uncontaminated output. Fails against pre-5.3 code
  (`batch.len()` was always 1); passes against this.
- **Corrected in place**, per the retraction rule: slice 5.2's acceptance test asserted "no
  interleaving between jobs" as its own stated temporary scope, not a permanent guarantee --
  interleaving is the entire point of 5.3, so that assertion is now simply wrong. Replaced with
  the real invariant (above), not merely annotated.
- Re-verified the slice-5.1-adjacent cache-leak fix (#179) against 5.3's new concurrent
  admission: still passes, and for a sound reason -- a cancelled job is removed in the same round
  it's stepped, before any other job can join it in the active batch.
- `cargo test --lib`: 881 passed, 0 failed, 24 ignored (fast suite) + the checkpoint-needing
  tests individually confirmed passing. `scripts/clippy_gate.py`: clean, no new or increased
  lints (one genuinely new `clippy::while_let_loop` finding on the admission loop's own
  `try_recv` drain, fixed by using `while let` directly, not suppressed).

## 0.11.4

### Fixed
- **Cache-slot leak on request cancellation -- a real, pre-existing DoS, found while designing
  M4 slice 5.3, not introduced by it.** `ParallelModelManager::release_cache_index` was only ever
  called from `forward_batch`'s own completion branch. `run_jobs`'s four cancellation/error exit
  paths (a closed `Complete` receiver, a closed `Streaming` receiver, and a `step_batch` error on
  either mode) all dropped `RequestContext` without a final call that would reach that branch --
  leaking the cache index permanently. With the production default `model_max_batch_size: 8`, 8
  such cancellations over the server's uptime (cumulative, not concurrent) exhausted the pool;
  the 9th request's prefill hit `allocate_cache_index().expect("No available cache indices in
  pool")` and panicked the model-runner thread, permanently killing inference with no clean
  recovery short of a process restart.
- **Reproduced live before fixing**, not just read: new test
  `a_cancelled_request_leaks_its_cache_slot_and_the_next_request_panics` (real TinyLlama,
  `max_batch_size: 1` -- one cancellation is enough to exhaust a one-slot pool, same mechanism,
  fewer repetitions) panicked against the pre-fix code exactly as described, then passed once
  fixed.
- **Fix:** new `EngineModel::abandon(&mut self, ctx: &RequestContext)` trait method (default
  no-op), called once by `run_jobs` per job whenever `ctx.cache_index.is_some() && ctx.state !=
  RequestState::Completed` -- i.e. a slot was allocated and the backend's own completion path
  never got to release it. `ParallelModelManager`'s impl calls the now-`pub(crate)`
  `release_cache_index`. Not published to crates.io (confirmed: crates.io returns 404 for
  `lightbulb`), so no GHSA/RustSec advisory applies.
- `cargo test --lib`: 881 passed, 0 failed, 24 ignored (the checkpoint-needing reproduction test
  is skipped by this count, same policy as slice 5.1's). `scripts/clippy_gate.py`: clean, no new
  or increased lints.

## 0.11.3

### Changed
- **M4 slice 5.2: `run_jobs`'s admission loop is non-blocking once a job is already in hand**,
  with no intended behavior change. Previously `while let Ok(job) = rx.recv()` blocked on the
  channel between every single job; now a `pending: VecDeque<InferenceJob>` drains everything
  already queued (`rx.try_recv()`) before each job is taken off the front, falling back to a
  blocking `recv()` only when `pending` is empty. Jobs still process one at a time, in submission
  order, each fully to completion -- this is pure plumbing for slice 5.3's real concurrent
  stepping, not a behavior change by itself.
- New test `run_jobs_processes_already_queued_jobs_one_at_a_time_in_submission_order`
  (`src/engine/model_runner.rs`): three jobs with different `max_new_tokens` (2, 3, 1), submitted
  before `run_jobs` is called so the channel already holds all three on entry -- exactly the
  "jobs already queued" case the drain touches. Confirmed green against the admission loop
  **before** the refactor (baseline) and **after** (unchanged): same processing order
  (`["j1","j1","j2","j2","j2","j3"]`, no interleaving), same per-job token counts and finish
  reasons.
- `cargo test --lib`: 881 passed, 0 failed, 24 ignored (was 880/0/24 -- the +1 is the new test;
  every pre-existing `run_jobs`-calling test in this module still passes unchanged).
  `scripts/clippy_gate.py`: clean, no new or increased lints.

## 0.11.2

### Added
- **M4 slice 5.1: measured, not just read, that cache-slot reuse is safe across unrelated
  requests.** New test `cache_index_reused_by_a_later_unrelated_request_is_not_corrupted`
  (`tests/parallel_model_manager_integration.rs`): request A runs to completion and frees its
  cache index, unrelated request B is admitted into a fresh batch and necessarily reuses that
  index (`max_batch_size: 1`); B's output is compared bit-for-bit against a control run of B
  alone on a separate model instance. Measured against a real TinyLlama checkpoint, CPU f32:
  passes -- identical tokens both ways. De-risks `EngineModel::step_batch`'s documented worry
  about a scheduler stepping a changing set of live requests corrupting cache state, before any
  of slice 5.2+ depends on the answer.
- **Deliberately not `#[ignore]`d**, per CireSnave's standing rule (EXPECTATIONS §5.1g/5.1h): a
  test that can run on the self-hosted runner runs there rather than being silently excluded via
  `#[ignore]`. The self-hosted job is being routed (PM); until it lands, `ci.yml`'s hosted `test`
  step skips this one test by name instead.
- ROADMAP.md's "Test coverage limits" section gets a self-hosted-runner debt inventory: every
  other `#[ignore]` in the tree, by file, categorized (Postgres-covered-already /
  checkpoint-needing / GPU-needing / mixed / not-yet-triaged) with counts from `grep -c`.

## 0.11.1

### Added
- **M4 slice 5 (continuous batching) sub-slice plan**, per the PM's "sub-sliced, each slice
  red-first" direction. ROADMAP.md now sizes it into 5.1-5.5: 5.1 verifies (doesn't assume) that
  `ParallelModelManager::forward_batch` already tolerates the variable-live-request-set call
  pattern continuous batching needs, before anything in `run_jobs` depends on it; 5.2 restructures
  `run_jobs`'s admission loop with no behavior change; 5.3 is the real concurrent-stepping change;
  5.4 wires `MemoryAwareScheduler`'s `SlotPool` in for real `scheduler_stats`/`scheduler_queue`/
  priority data (closing what slices 3/4 deferred here); 5.5 is the already-known `run_jobs`
  complexity refactor, sequenced last. Docs only, no code changed.

## 0.11.0

### Removed (breaking)
- **Deleted `src/engine/pipeline.rs` (`Pipeline`/`PipelineBuilder`/`PipelineConfig`/`Stage`/etc.),
  dead since it was added.** PM-directed decision (board follow-up on the 2026-10-14 Phase 4
  audit's "Pipeline execution driver" finding): decide wire-or-delete with evidence. Evidence for
  delete: zero callers anywhere outside the file and its own blanket re-export (`git grep` across
  `src/ tests/ examples/ benches/`); no concrete roadmap plan names it as an integration point
  (CR.1-CR.4 target `ModelRunner`'s inference loop directly; `docs/SCS_MODEL_SUPPORT.md`'s
  "pipeline" is an unrelated, separately-planned `ScsInferencePipeline`); and unlike its two
  siblings from the same origin commit (`KnowledgeBase`, `Decomposition`, both of which did get
  real callers), this module never found one across the project's whole history. Building a real
  async execution driver for it would be new feature work with no identified requester, not a
  gap-fill. `lightbulb::engine::{Pipeline, PipelineBuilder, PipelineConfig, PipelineError,
  PipelineId, PipelineStats, Stage, StageData, StageId, StageResult, StageState, StageType,
  CacheRef}` are no longer part of the public API -- hence the 0.n major bump, pre-1.0. See
  ROADMAP.md's "Pipeline execution driver" entry for the full evidence trail.

## 0.10.14

### Corrected
- **ROADMAP.md's M4 slice 1 was stale-marked open.** It shipped in #139:
  `src/api/admin.rs::cache_stats` reports the real, shared
  `AppState.cache_stats` handle (not the hardcoded-zero mock), proven by
  `cache_stats_reports_the_shared_handles_real_values_not_a_mock` -- both
  confirmed present and real at `origin/main` before writing this fix, not
  just the merged PR's title. Corrected the entry in place to match slice
  2's existing "DONE, lightbulb#NNN" format. Docs only, no code changed.

## 0.10.13

### Fixed
- **PM hold on PR#173, item 1 -- start-degraded behavior restored.**
  `ApiServer::new` now calls a new `connect_with_retry` helper instead of
  `PgBackend::connect` directly: 5 attempts, each capped at a 2s connect
  timeout, with 200ms-doubling-to-1600ms delays between tries -- at most
  ~13s of total patience. **Measured, not assumed:** a first version of
  this fix called `PgBackend::connect` directly in the retry loop and
  measured ~155s to exhaust 5 attempts (sqlx's own `acquire_timeout`
  defaults to 30s per attempt, and `connect()` gives no way to override
  it), nowhere near the "momentary blip" this retry is supposed to cost.
  Fixed by building the `sqlx::PgPool` directly with an explicit 2s
  `acquire_timeout`, then handing it to `PgBackend::from_pool` (the same
  public constructor `connect()` uses internally) -- see
  `try_connect_once`. `sqlx` is now a direct dependency for exactly this
  (PersistAnt already pulls in the identical version transitively; this
  does not reintroduce a separate Postgres driver).

  If the database is still unreachable once the retries are exhausted,
  the server now starts in the SAME degraded state it always has when
  `DATABASE_URL` is merely unset (`pg_backend: None`, auth/audit/
  rate-limiting disabled) instead of `ApiServer::new` itself returning an
  error. This restores the pre-Step-5 `deadpool_postgres` behavior
  (always lazy, so a bad connection string there also only ever surfaced
  as a readiness-check failure on first use) rather than introducing a
  new, stricter failure mode. Tradeoff stated explicitly: a genuinely
  misconfigured `DATABASE_URL` (a typo, not a blip) now starts
  successfully with auth silently disabled rather than failing fast at
  startup -- the same tradeoff this repo always had before Step 5's
  eager `connect()` briefly removed it. Proven end to end (not just by
  reading the code) by a new test,
  `api_server_new_starts_degraded_on_unreachable_database`: measured
  ~15s against a genuinely unreachable address, down from the ~155s the
  first version of this fix would have cost.
- **PM hold item 2 -- red-first test for `CheckStatus::Unreachable`.**
  Added `check_database_reports_unreachable_when_a_live_backend_goes_away`
  (`src/api/mod.rs`): a real throwaway Postgres behind a small local TCP
  proxy this test runs itself, so the initial connect and one `Ok` check
  succeed through it, then the proxy is severed (stops accepting AND
  drops every connection already open) and a second check must report
  `Unreachable`. Two simpler approaches were tried and measured NOT to
  work (both still in the test's own doc comment): `pg_terminate_backend`
  alone (sqlx's pool silently opens a fresh connection on the next query),
  and additionally revoking the role's `CONNECT` privilege (the test role
  is a superuser in both this repo's own Docker verification and CI's
  native `initdb`-created cluster -- confirmed directly against both --
  and superusers bypass `CONNECT` privilege checks entirely).
- **Found while verifying, not part of the PM's hold but blocking
  `postgres_integration` CI on the already-pushed commit:**
  `tests/persistant_migrate_tests.rs`'s `migrate_with_refinery` helper now
  resets the schema (`DROP SCHEMA public CASCADE; CREATE SCHEMA public;`)
  before running refinery. The CI job runs `api_integration_tests` and
  this file back to back against the SAME shared Postgres cluster within
  one job; once Step 5 made `api_integration_tests` (via `ApiServer::new`)
  migrate through `PgBackend::migrate()` instead of refinery, that run
  left behind the same tables/indexes this file's raw refinery run also
  tries to create -- none of the original `.sql` files' `CREATE INDEX`
  statements have `IF NOT EXISTS` (only `persistant_migrate`'s ported
  copies do), so refinery failed with "relation ... already exists".
  Confirmed in the real CI log for run 39058146345. Verified fixed by
  reproducing CI's exact sequence (`api_integration_tests` then
  `persistant_migrate_tests`, same cluster, same container) twice.

## 0.10.12

### Added
- **PersistAnt adoption complete.** Step 5 (docs/PERSISTANT_ADOPTION_DESIGN.md
  §5 item 5), the last step: `persistant_sqlx::PgBackend` is now the sole
  database path for the admin/auth Postgres surface. `ApiServer::new` builds
  only a `PgBackend` and runs `backend.migrate(...)` as the sole migration
  path; `deadpool_postgres`, `tokio_postgres` and `refinery` are gone from
  this repo's `[dependencies]` (kept as dev-dependencies only, scoped to
  `tests/persistant_migrate_tests.rs`'s own simulation of a pre-Step-5
  deployment -- see that file's `migrate_with_refinery` helper).
- Ported the `auth_attempt_counts` cleanup background task and
  `check_database` (the readiness-check helper) to `pg_backend`. Deleted
  `get_db_client` (admin.rs) -- dead code, zero callers after Steps 1-4.

### Fixed (finding)
- **`PgBackend::connect` is EAGER**, unlike the prior
  `deadpool_postgres::Pool::builder(...).build()`, which never touched the
  network until the first `.get()`. `connect()` opens a real connection and
  runs `SHOW server_version` before returning. This is a genuine behavior
  change: a momentarily-unreachable database now fails `ApiServer::new`
  itself (the server refuses to start) rather than starting and reporting
  `not_configured`/`unreachable` via `/health/ready` until the database
  comes up. Flagged for the PM's attention, not silently absorbed.
  `readiness_check_is_not_ready_when_database_is_unreachable` (a red test
  that injected a lazily-built pool pointed at an unreachable address) had
  no direct equivalent for the same reason -- replaced with
  `connecting_to_an_unreachable_database_fails`, which proves the same
  claim one layer lower (at `connect()` itself); `check_database`'s
  `CheckStatus::Unreachable` arm (connects fine, a later query fails) has
  no red test post-Step-5, a real coverage gap, noted rather than hidden.

### Corrected
- `docs/PERSISTANT_ADOPTION_DESIGN.md`'s §5 item 6 ("drop `user_sessions`
  as part of this work") and §7 Open Question 2 are corrected in place:
  the PM's actual answer -- *"carry user_sessions forward unchanged;
  dropping the dead table is its own later PR (irreversible = own
  decision)"* -- overrides the doc's original text, which was written
  before that answer. `user_sessions` (`V3`, dead schema) is unchanged by
  this PR; dropping it is deferred to its own future PR.

## 0.10.11

### Added
- PersistAnt adoption Step 4 (docs/PERSISTANT_ADOPTION_DESIGN.md §5): the
  last call-site step. `rotate_api_key`'s one transaction -- the row-locked
  `SELECT ... FOR UPDATE`, the replacement key's `INSERT ... RETURNING`,
  and the old key's `UPDATE ... SET revoked_at`, all inside one
  `backend.begin(Isolation::ReadCommitted)` / `PgTx` transaction -- ported
  to `AppState::pg_backend`. Only `src/api/mod.rs`'s pool construction
  itself (step 5) still uses `deadpool_postgres`.
- Two helpers, `lock_api_key_for_rotation` and `insert_rotated_key`,
  extracted from `rotate_api_key` proactively (every prior step needed a
  Codacy method-length fix; this one didn't).

### Verified
- A real throwaway Postgres (Docker): all 13 `tests/api_integration_tests.rs`
  tests pass, including `test_rotating_an_api_key_revokes_the_old_and_issues_a_live_new_one`
  -- a genuine behavioral check (the rotated-out token is confirmed
  `401`, the new one confirmed live), not just a status-code check, so
  the transaction's atomicity is directly exercised. All 3
  `tests/persistant_migrate_tests.rs` tests pass. fmt clean; clippy
  baseline unchanged (594 diagnostics, 50 lints, none new or increased).
- The design doc's own step 4 description was already accurate (one
  function, the transaction) -- no correction needed this time, unlike
  steps 2 and 3.

## 0.10.10

### Added
- PersistAnt adoption Step 3 (docs/PERSISTANT_ADOPTION_DESIGN.md §5): the
  5 single-statement writes -- `create_api_key`'s insert, `revoke_api_key`'s
  update (both `admin.rs`), `pre_auth_attempt_limiter_middleware`'s
  `auth_attempt_counts` upsert, `rate_limit_middleware`'s `api_key_usage`
  upsert, and `audit_middleware`'s best-effort `audit_logs` insert (all
  three `auth_middleware.rs`) -- now go through `AppState::pg_backend`.
  `rotate_api_key`'s one transaction is untouched (step 4).

### Fixed
- `client_ip`/`api_key_id` insert parameters bind through `Value::Text`
  with an explicit `::inet`/`::uuid` cast on the PARAMETER -- `Value` has
  no INET variant either (the same gap step 2 found for UUID columns), and
  these are inserts into typed columns, not lookups against a stored
  value, so the cast belongs on the bind side here, not a column.

### Corrected
- `docs/PERSISTANT_ADOPTION_DESIGN.md`'s step 3 description (§5 item 3)
  claimed this step was 3 call sites ("`create_api_key`'s insert,
  `revoke_api_key`'s update, the rate-limit counter's `ON CONFLICT ... DO
  UPDATE ... RETURNING`"). That undercounted: there are TWO
  rate-limit-shaped upsert counters, not one (the pre-auth attempt limiter
  and the per-key rate limiter are structurally identical and both single-
  statement writes), and `audit_middleware`'s plain insert was omitted
  entirely. The true scope is 5 call sites. Fixed directly in the doc, not
  just noted here, per the portfolio's retraction rule -- the §1 Scope
  section's own file-level totals (4 in `auth_middleware.rs`, 6 in
  `admin.rs`) were already correct and needed no change.

## 0.10.9

### Added
- PersistAnt adoption Step 2 (docs/PERSISTANT_ADOPTION_DESIGN.md §5): the
  2 genuinely read-only call sites -- `admin.rs`'s `revoke_api_key`
  self-lockout check and `auth_middleware.rs`'s bearer-hash lookup -- now
  read through `AppState::pg_backend` (`persistant_sqlx::PgBackend`,
  built alongside the existing `db_pool` rather than replacing it). Every
  other call site is unchanged.
- `AppState::pg_backend: Option<persistant_sqlx::PgBackend>`, constructed
  in `ApiServer::new` from the same `database_url` as `db_pool`, `None`
  under the same condition.

### Fixed
- **Found while porting**: `persistant-sqlx`'s row decoder has no case for
  Postgres's `UUID` column type at all (only
  `BOOL`/`INT2`/`INT4`/`INT8`/`FLOAT4`/`FLOAT8`/`TEXT`/`VARCHAR`/`NAME`/
  `BPCHAR`/`BYTEA`) -- selecting a raw `uuid` column through `PgBackend::
  query` errors with `RelError::Unsupported`. Both ported queries now
  cast the `id` column to `::text` in the SQL itself; it decodes as
  `Value::Text` and is parsed back to a `Uuid` in Rust.

### Corrected
- `docs/PERSISTANT_ADOPTION_DESIGN.md`'s step 2 description (§5 item 2,
  and the related row in §2's table) claimed "the 3 single-row lookups
  (`admin.rs:420,567,709`) plus `auth_middleware.rs`'s hash lookup" were
  this step's scope. That was wrong: `admin.rs:420` is `create_api_key`'s
  `INSERT ... RETURNING` (a write, Step 3), and `admin.rs:678`/`:709` are
  both inside `rotate_api_key`'s one transaction (Step 4), not read-only
  call sites at all. The true Step 2 scope is exactly 2 call sites:
  `admin.rs:567` and `auth_middleware.rs:209`. Fixed directly in the doc
  (not just noted here), per the portfolio's retraction rule.

## 0.10.8

### Added
- PersistAnt adoption Step 1 (docs/PERSISTANT_ADOPTION_DESIGN.md §5):
  `src/api/persistant_migrate.rs` ports the 6 `migrations/V{n}__*.sql`
  files to `persistant_relational::Migration`, run via
  `persistant_sqlx::PgBackend` ALONGSIDE (not instead of) the existing
  `refinery` runner -- nothing is wired into the startup path yet, that
  is step 5. Not committed to `[dependencies]` until now:
  `persistant-sqlx = "0.7.4"`, `persistant-relational = "0.7.4"`.
- A Uuid<->`Value` helper (`uuid_to_value`/`value_to_uuid`), per the
  design doc §7 Q3's answer: stringify through `Value::Text` rather
  than change the schema, keeping `UUID` columns identical to today.
- `tests/persistant_migrate_tests.rs` (3 new `#[ignore] // Requires
  PostgreSQL` tests): proves `PgBackend::migrate` applies cleanly on
  top of a database `refinery` already migrated (the design doc §7
  Q1's non-destructiveness requirement), that the resulting schema
  matches the original migrations table-by-table and index-by-index,
  and that a second `migrate()` run is a pure no-op via PersistAnt's
  own ledger.

### Fixed
- **A literal, byte-identical port of the 6 `.sql` files is NOT
  non-destructive against a database refinery already migrated.**
  None of their `CREATE INDEX` statements have `IF NOT EXISTS`, and
  V6's `ALTER TABLE ... ADD COLUMN` has no existence guard; PersistAnt's
  own migration ledger (`_sqlx_migrations`) is a different table from
  refinery's, so it starts empty on such a database and genuinely tries
  to run every statement fresh on first contact. Every `CREATE INDEX`
  in the ported migrations now has `IF NOT EXISTS`; V6's `ADD COLUMN`
  is wrapped in a guarded `DO` block. The migration SQL's literal text
  changed for idempotency; the resulting schema did not.

## 0.10.7

### Added
- `docs/PERSISTANT_ADOPTION_DESIGN.md`: design-first plan for swapping
  lightbulb's admin/auth Postgres path (src/api/auth_middleware.rs,
  src/api/admin.rs, 6 migration files) onto PersistAnt 0.7.4's
  persistant-sqlx::PgBackend, per the PM's instruction following the
  auth-framework/PersistAnt adoption-fit analysis. Covers the target
  API shape, the migration path, two staging options (recommends
  incremental-by-call-site over big-bang), a step order, and an
  explicit rollback plan including the one stage (the pool/ledger
  swap itself) a plain PR revert does not cover. Docs only -- no
  dependency added, no source code or migration touched.

### Corrected
- The 0.10.6 entry below stated the auth-framework/PersistAnt
  adoption-fit verdict as first written, which read both crates from
  stale local working-tree checkouts. `docs/AUTH_PERSISTANT_ADOPTION_FIT.md`
  itself was corrected in #167 (commit 6a55165) against current
  `origin/main` for both repos, but this CHANGELOG entry was not
  updated at the time -- a retraction that didn't reach as far as the
  original claim. Corrected verdict, current as of PersistAnt 0.7.4 /
  auth-framework 0.6.0-rc71: PersistAnt is **adoptable** (not blocked --
  its `persistant-sqlx::PgBackend` now has a certified relational
  contract covering every primitive lightbulb's persistence uses).
  auth-framework's hash-at-rest gap is **closed**; its no-per-key-role
  and no-atomic-rotation gaps are **still open**.

## 0.10.6

### Added
- `docs/AUTH_PERSISTANT_ADOPTION_FIT.md`: adoption-fit analysis for
  auth-framework and PersistAnt against lightbulb's current API-key
  auth and Postgres persistence (board 196, CIRESNAVE-EXPECTATIONS
  §6.14). Docs only, no code or dependency change.

## 0.10.5

### Updated
- system-analysis 0.2 -> 0.3.0 (pulls hardware-query 0.3.0 transitively,
  closing the gap where lightbulb could not take hardware-query 0.3.0
  directly: system-analysis 0.2.1's published `hardware-query = "^0.2.0"`
  did not admit it). build-linux (Docker) and gates (native Windows, all
  6 steps: fmt, lockfile, doc, test, featgate, clippy) both green; clippy
  baseline unchanged (593 diagnostics, 51 lints, none new or increased).

## 0.10.4

### Added
- A synthetic Llama-shaped checkpoint generator for the checkpoint/GGUF
  `#[ignore]` fixture plan (`docs/CHECKPOINT_FIXTURE_FEASIBILITY.md`):
  `tests/support/mod.rs` (reached from integration tests via
  `#[path = "support/mod.rs"] mod support;`, and from `#[cfg(test)]` unit
  tests under `src/` via `include!` from the new
  `src::test_models::synthetic_checkpoint` module -- one file, two reach
  paths, so there is exactly one copy to keep correct). Writes a tiny
  (few-KB) `config.json` + `tokenizer.json` + `model.safetensors` with
  random f32 weights, in the same HuggingFace directory layout the real
  loaders already read. Verified end to end by a new unconditional (no
  `#[ignore]`, no env var, no real checkpoint) unit test,
  `test_models::tests::synthetic_checkpoint_loads`, which writes the
  fixture and loads it through the real `load_llama_f32_from_dir`.
- Adds `safetensors` as a dev-dependency (already present transitively;
  this makes it a direct one for the generator to use).

### Known gap, corrected from the feasibility note
- The feasibility note characterized `model_fuel_golden.rs`'s 7 tests as
  "zero additional design work beyond having a fixture at all" -- true for
  loading a checkpoint, not true for this file's specific harness. Its
  golden fixture lives at one hardcoded path
  (`tests/fixtures/model_fuel_golden/v1/tinyllama_f32_greedy.json`);
  pointing `TINYLLAMA_DIR` at the synthetic checkpoint and running
  `capture_golden_fixture` would overwrite that real, human-reviewed
  artifact rather than create a separate one. Un-ignoring those 7 needs a
  parallel fixture path (and capture/compare functions) for the synthetic
  checkpoint, not a one-line env-var swap -- a real, if modest, follow-up,
  not a zero-effort one. Likewise `decoder.rs`'s
  `stepwise_logits_match_the_reference_loop_exactly` hardcodes TinyLlama
  token ids (e.g. `7483`) that exceed the synthetic checkpoint's smaller
  vocabulary -- each test needs its own check against the fixture's actual
  dimensions, not a blanket "any valid checkpoint works" assumption.
  Correcting this now, before it's acted on as if it were true.

## 0.10.3

### Added
- Feasibility note for a synthetic checkpoint/GGUF test fixture (HANDOFF
  item 2): classifies all 62 real checkpoint/GGUF-gated `#[ignore]` tests
  as needing real trained weights (15) vs. architecture/shape/contract only
  (43, synthetic-fixture candidates) vs. special-cased (4). Docs only, no
  implementation (`docs/CHECKPOINT_FIXTURE_FEASIBILITY.md`).

## 0.10.2

### Changed
- Takes `hardware-query` 0.2.2, which fixes a Linux compile bug in that
  crate (missing `use std::fs`, 3 undefined driver-version functions under
  `#[cfg(target_os = "linux")]`); `system-analysis` was already at its own
  latest (0.2.1).
- Adds an isolated `build-linux` CI job (`ubuntu-latest`, `cargo build
  --workspace`) now that the blocker is gone, replacing the long-standing
  `gates`-job comment explaining why Linux wasn't covered.

## 0.10.1

### Added
- Phase 4 config-management: 9 new environment variable overrides for values that were
  previously hardcoded with no override at all --
  `LIGHTBULB_RATE_LIMIT_PER_MINUTE`/`_MODEL_MAX_BATCH_SIZE`/`_MODEL_CONTEXT_LENGTH`/
  `_MODEL_MAX_QUEUE_DEPTH`/`_MAX_MEMORY_BYTES`/`_MEMORY_PER_SLOT_BASE`/`_MEMORY_PER_TOKEN`/
  `_EVICTION_PRESSURE_THRESHOLD`/`_MEMORY_SAFETY_MARGIN` (`main.rs`). Every one keeps the
  previous hardcoded value as its default, so an existing deployment that sets none of them
  is unaffected.
- Two new startup validations, closing the rest of this item: `validate_server_config`
  (`src/api/mod.rs`) refuses a `0` batch size/context length/queue depth/rate limit;
  `MemoryAwareConfig::validate` (`src/engine/memory_aware_scheduler.rs`) refuses a `0` memory
  value or an eviction-pressure/safety-margin fraction outside its valid range. Both run at
  startup, before the server (or scheduler) does anything with the value.

## 0.10.0

### Changed
- **Breaking:** `GET /v1/lightbulb/admin/scheduler/queue` and `/admin/scheduler/stats` no
  longer return `0`/`0.0`/`[]` for fields with no real backing -- a hardcoded-zero stub found
  while adding `/metrics` (0.9.4/0.9.5), which looked like a real (idle) reading and was not.
  Every such field is now `null`, and both responses gained a new `unavailable_reason` string
  explaining why, pointing to `GET /metrics` for request count/latency/throughput.
  `scheduler/stats.memory_usage_bytes` is the one field that stayed a real number (same
  `live_system` source `/admin/metrics` already reads); `scheduler/queue`'s
  `pending_requests`/`running_requests`/`queue` have no real backing at all and are `null`
  unconditionally -- the scheduler's priority queue is never populated by the live request
  path. A caller parsing these fields as plain numbers (rather than nullable) will break.

## 0.9.5

### Added
- Phase 4 observability: request latency, throughput and error-rate-by-endpoint, completing
  the `/metrics` item started in 0.9.4. `request_metrics_middleware` (`src/api/mod.rs`) is the
  outermost router layer -- times and counts EVERY request, `/health`/`/metrics` included.
  One histogram (`lightbulb_http_request_duration_seconds`, the exporter's default quantile
  summary, no hand-picked buckets) and one counter (`lightbulb_http_requests_total`, labeled
  `route`+`method`+`status`); throughput and error rate are both PromQL computations over that
  one counter, not separate metrics. `route` comes from `axum::extract::MatchedPath` -- the
  registered route PATTERN, never the resolved URI, which would be unbounded cardinality and
  would leak which specific ids/keys were requested to an unauthenticated `/metrics` caller.
  Added a periodic `run_upkeep()` background task (`ApiServer::new`): the first metric needing
  it, since `install_recorder`/`build_recorder` don't spawn one automatically and 0.9.4's plain
  gauges never recorded histogram/summary data that would need draining.

## 0.9.4

### Added
- Phase 4 observability, v1 slice: `GET /metrics` in Prometheus text format
  (`ApiConfig.enable_metrics_endpoint`, default `true`), unauthenticated same as
  `/health`/`/health/ready`. Two gauges, no labels: `lightbulb_memory_total_bytes`/
  `_used_bytes` (the same live `sysinfo` sampler the admin `metrics` endpoint already reads)
  and `lightbulb_queue_depth` (new `AppState.queue_depth`, an RAII counter via
  `engine::model_runner::QueueDepthGuard` spanning enqueue-to-response-delivered, not a raw
  channel length -- `std::sync::mpsc::sync_channel` exposes none). New dependencies `metrics`
  and `metrics-exporter-prometheus` (latest crates.io versions; the latter with
  `default-features = false` to keep its push-gateway/second-listener features, and the
  `aws-lc-rs` they'd pull in, out of the tree). Request latency/throughput/error-rate, queue
  depth by priority, and slot utilization are NOT in this slice -- see `V1_ROADMAP.md` for why
  each is deferred.

## 0.9.3

### Fixed
- Phase 4 audit's "Request cancellation support" was marked NOT DONE on a wrong premise ("the
  streaming handler has no logic reacting to a dropped client connection"). It does: both
  response modes already stop generation on client disconnect via channel-drop detection --
  Complete mode proactively (`resp_tx.is_closed()` before every step, #133), streaming
  reactively (`stream_tx.send(...).is_err()` after one token, the same mechanism #155's timeout
  path relies on). No behavioral change; added the missing regression-pin test for the
  streaming path (Complete mode already had one) and corrected the roadmap. No
  `CancellationToken` added -- nothing today needs that abstraction over a mechanism that
  already works.

## 0.9.2

### Added
- Phase 4 hardening (audit item): `GET /health/ready` for deep readiness, next to the existing
  bare-liveness `/health` (unchanged). Checks the database (a real `SELECT 1`, when one is
  configured) and the model runner (`inference_tx` vs. `config.models_dir`, so "never asked
  for a model" reads `not_configured` -- ready -- and "asked for one and it failed to start"
  reads `not_loaded` -- not ready) fresh on every call. `200` + JSON detail when ready, `503`
  + the same shape otherwise. Both routes stay outside the auth stack, same as before, so a
  load balancer with no bearer token can read either.

## 0.9.1

### Fixed
- `postgres_integration` CI job widened to run all 12 Postgres-gated tests in
  `tests/api_integration_tests.rs` (was 4, by name filter) -- CireSnave's "#[ignore] should be
  a last resort." Running the other 8 for the first time surfaced a real cross-test
  contamination risk: every test shared one hardcoded fake peer IP, and the pre-auth attempt
  limiter's attempt counter (`auth_attempt_counts`) persists in Postgres across a whole CI run,
  keyed by IP alone -- a test that deliberately saturates its bucket could leak into an
  unrelated test's result depending on run order, which `cargo test` does not guarantee.
  Fixed by giving each test its own fake IP and truncating that table at the top of
  `create_test_server`.
- `test_pre_auth_attempt_limiter_is_keyed_per_ip`'s "different peer" varied only the port, not
  the IP (127.0.0.1:9999 vs the shared 127.0.0.1:54321) -- since the limiter keys by IP alone,
  this never actually exercised per-IP keying. Mutation-checked against a live Postgres in CI:
  reverting to that shape makes the test fail (429 instead of 401), confirming the fixed
  version (a genuinely different IP) is what the test needs to mean what it claims.

## 0.9.0

### Changed
- **Breaking:** Phase 4 hardening -- "Timeout handling for long-running requests" from the
  Phase 4 audit (#148): `tokio::time::timeout` had zero uses anywhere in `src/`, and
  `resp_rx.await` in `openai::chat::run_inference_once` (the chokepoint every non-streaming
  completion and the n>1 retry loop shares) had no upper bound at all -- a stuck or
  pathologically slow generation held the HTTP connection open indefinitely.
  `/v1/chat/completions` (non-streaming) and `/v1/completions` now return `504` after
  `ApiConfig.request_timeout_ms` (default 300000ms / 5 minutes, env
  `LIGHTBULB_REQUEST_TIMEOUT_MS`) if the model runner hasn't answered. New response code where
  there was none before -- same shape as #103/#142's precedent for a new rejection path.
  No explicit cancellation mechanism exists (`CancellationToken` has zero uses in `src/`), but
  dropping the response channel on timeout closes it, and `model_runner::run_jobs`'s normal
  complete-mode loop checks whether that channel is closed before every generation step -- a
  timeout does stop generation there. A different runner implementation that doesn't make that
  check would keep running past the timeout regardless.
  - Sourcery review caught three further gaps before merge, all fixed in the same PR: the
    streaming path (`stream: true`) had no timeout at all -- a stalled runner left an SSE
    client waiting forever, the exact hang this item otherwise fixes. Added a per-chunk idle
    timeout on the streaming path: if no token arrives within `request_timeout_ms` of the
    previous one, the stream emits one `timeout_error` SSE frame and ends (followed by the
    usual `[DONE]`).
  - The contract-retry and fallback-contract paths started a fresh `request_timeout_ms` on
    every attempt, so a request retried 3 times could hold the HTTP connection open up to 3x
    the configured limit before returning. `execute_contract` now computes one deadline for
    the whole call and passes each attempt only the time remaining, so the total is bounded by
    `request_timeout_ms` regardless of attempt count.
  - `LIGHTBULB_REQUEST_TIMEOUT_MS=0` was accepted and meant every request timed out
    immediately (`tokio::time::timeout(0)` always expires). Rejected at startup now, with a
    named error.

## 0.8.11

### Added
- Phase 4 hardening item 4 (PM-tasked): `tracing-subscriber`'s `json` feature wasn't enabled,
  so "structured logging" couldn't be turned on without a dependency change first (found by
  the Phase 4 audit, #148). Investigated first: enabling just the Cargo feature alone has no
  observable effect by itself -- nothing called `.json()`. Enabled the feature and wired a
  runtime toggle: `LIGHTBULB_LOG_FORMAT=json` switches `main.rs`'s tracing subscriber to JSON
  output; any other value (including unset, the default) keeps today's plain-text format, so
  no existing deployment's logs change under it. Verified both formats by actually running the
  binary (not just compiling): plain-text unchanged, `LIGHTBULB_LOG_FORMAT=json` produces real
  structured JSON lines.

## 0.8.10

### Added
- Phase 4 hardening item 3 (PM-tasked): API keys could be created but never revoked or
  rotated -- the only way to disable one was deleting the row directly in the database,
  outside any API path. Added `DELETE /v1/lightbulb/admin/api-keys/{id}` (revoke) and
  `POST /v1/lightbulb/admin/api-keys/{id}/rotate` (issue a replacement with the same
  role/description, revoke the original). Purely additive: no existing key's behavior
  changes, so this is a feature addition, not a breaking bump.
  - `revoke_api_key` refuses to revoke the caller's own key unless another unexpired,
    unrevoked admin key exists -- otherwise it is the request that locks every admin out
    of every admin route, including the one that could undo it.
  - `rotate_api_key` inserts the replacement and revokes the original in one database
    transaction: a crash between the two halves can never leave both keys live or
    neither live.
  - Migration `V6__add_api_key_revocation.sql` adds `revoked_at`; the auth lookup in
    `auth_middleware.rs` now also requires `revoked_at IS NULL`. Stays one indexed read
    on the hot path (keyed on the already-unique, already-indexed `key_hash`); the new
    `revoked_at` index serves the cold paths (an admin listing, the lockout check) instead.
  - Extends the `postgres_integration` CI job (#153): the revoked-key-is-rejected behavior
    needed a test that actually runs, not an `#[ignore]`-only assertion. Runs three new
    tests by name filter, alongside #153's pre-auth-limiter regression test -- the
    remaining pre-existing `#[ignore]`d integration tests stay unexecuted in CI, unrelated
    to this item.

## 0.8.9

### Fixed
- **Critical, pre-existing bug:** every authenticated request returned 503 when a database
  was configured. `pre_auth_attempt_limiter_middleware` (security audit item 3, 2026-10-06)
  bound a `String` (the client IP's `.to_string()`) to a `$1::inet`-cast parameter in its
  rate-limiting query. `String`'s `ToSql` only covers TEXT-family OIDs, so encoding failed on
  *every* call, unconditionally -- not past-the-threshold, every single one -- and this
  middleware runs in front of every route whenever `database_url` is configured. Fixed by
  binding the already-in-scope `client_ip: std::net::IpAddr` directly; `IpAddr` has a native
  `ToSql` for `INET`.
  - Found via a new `postgres_integration` CI job, this repo's first CI job that actually
    runs any of this file's Postgres-gated tests against a real database -- none of the 8
    pre-existing `#[ignore]`d integration tests gated on Postgres have ever executed in CI
    before this. New regression test
    `test_pre_auth_attempt_limiter_does_not_503_an_ordinary_request` reproduces it with a
    single, ordinary, nowhere-near-the-rate-limit request.
  - Whether any real lightbulb deployment has ever actually run with `database_url`
    configured is not something this lane has visibility into -- noted here rather than
    assumed either way, since that determines whether this was a live-production outage or
    an always-broken, never-exercised configuration path.

## 0.8.8

### Fixed
- Phase 4 hardening item 2 (PM-tasked): the admin `metrics` endpoint
  (`/v1/lightbulb/admin/metrics`) reported a hardcoded `cpu_usage_percent: 0.0,
  memory_total_bytes: 0, memory_used_bytes: 0` behind a `// TODO` comment, never wired to
  anything. Added `sysinfo` as a direct dependency (`system` feature only) and a persistent
  `AppState.live_system` sampler (CPU usage is a diff between refreshes, so a fresh `System`
  per request would always read 0); `cpu_usage_percent`/`memory_total_bytes`/
  `memory_used_bytes` are now real. `gpu_metrics` stays an honest empty `Vec`: neither
  `sysinfo` nor `system-analysis` (already a dep) exposes live GPU utilization or
  temperature, only static capability (name, VRAM size, compute capability) -- that needs
  vendor-specific NVML bindings, tracked as a new ROADMAP item, not built here.

## 0.8.7

### Docs
- Phase 4 hardening item 1 (`PipelineConfig.timeout_ms`, PM-tasked): marked every
  `PipelineConfig` field as inert with a doc comment, rather than building an async execution
  driver nobody asked for. `Pipeline`/`PipelineBuilder` have zero callers anywhere and no
  `async fn execute` — there is no running path for a timeout (or any other field) to govern.
  Added a ROADMAP.md entry for the missing execution driver as its own, separately-prioritized
  feature. No behaviour change.

## 0.8.6

### Docs
- Audited V1_ROADMAP.md's Phase 4 ("Production Hardening") against real code, same method as
  the earlier Phase 2 audit: ~3/27 items fully done, 6/27 partial, ~18/27 genuinely missing.
  Unlike Phase 2 (mostly untested-but-working), several Phase 4 gaps are real defects wearing
  the shape of a feature: the admin metrics endpoint is a hardcoded-zero stub with a `// TODO`
  behind it; a `timeout_ms` config field exists but is never read anywhere (no request-timeout
  enforcement exists at all); API keys can be created but never revoked or rotated; and
  `tracing-subscriber`'s `json` feature isn't even enabled, so "structured logging" can't be
  turned on without a dependency change first. No code change.

## 0.8.5

### Docs
- **Corrects a mistake in #146 (0.8.4).** That PR's slice plan called `Op::PagedAttn`'s GPU
  execution path "a genuinely open risk, not yet resolved," having read only the problem
  statement at the top of `tests/gpu_paged_vs_contiguous.rs`'s doc comment and not far enough
  into the same file to find it already contains a real, `nsys`-traced, independently
  cross-checked measurement: no fused CUDA kernel, a host round-trip every token, ~10x the
  per-token cost of contiguous decode. Confirmed on this machine (real CUDA GPU present) by
  reading the existing result rather than re-running it. No code change.

## 0.8.4

### Docs
- Sizing/slice plan for research-track item 1 ("wire prefix-matching into the Fuel serving
  path"), PM-tasked. Found the real dependency chain is deeper than the original note described:
  two unwired primitives (`BlockPrefixIndex`, `BatchedPagedDecoder`), both built against Fuel's
  `PagedSessionScheduler` rather than the `SessionScheduler` actually in use; `PagedDecodeModel`
  has zero implementors anywhere (Fuel or lightbulb) today, though `fuel-model-llama` already has
  the matching inherent method, making a lightbulb-owned newtype wrapper the fix rather than new
  cross-repo engineering; Qwen3 has no equivalent yet; and `Op::PagedAttn`'s actual GPU execution
  path is an open, previously-contested question per `tests/gpu_paged_vs_contiguous.rs`. 5 slices
  proposed. **Not started** — sizing only, build begins once the PM confirms priority. No code
  change. Scope note: the default candlelight path is unaffected by any of this; `fuel-engine` is
  opt-in and not at parity.

## 0.8.3

### Docs
- Corrected ROADMAP.md's research-track item 2 (the `strftime_now` live-date rendering hazard):
  it was already fixed the same day as the review that surfaced it (#107, 2026-09-30) and the
  roadmap entry was never updated to say so. No code change.

## 0.8.2

### Docs / Tests
- `src/bin/lightbulb-cli.rs`'s network-facing functions (`non_stream_chat`, `stream_chat`) now
  have tests, run against a real local server (axum, already a dependency — no mocking library
  needed): success + usage parsing, error-message surfacing, and SSE delta concatenation down to
  the `[DONE]` sentinel. No code change to the binary itself. The three stdin-loop items (history,
  system prompt, env var loading) remain untested — harder to test without mocking stdin, left
  open in `V1_ROADMAP.md`.

## 0.8.1

### Docs
- Corrected ROADMAP.md's M4 slice plan: slice 2 (request admission) landed as a read-only dry-run
  check (`MemoryAwareScheduler::check_admission`), not the `submit_request`/
  `allocate_pending_requests` flow the plan originally described, so it does not make
  `AppState.scheduler`'s internal state live. Slice 3 (`scheduler_stats`/`scheduler_queue` wiring)
  and the priority field in slice 4 are deferred to slice 5 (continuous batching), which is what
  will actually give the scheduler concurrent state worth reporting. No code change.

## 0.8.0

### Changed
- **Breaking:** `/v1/chat/completions` and `/v1/completions` now reject a request with `503` if
  its own estimated cost (a `chars/4 + max_tokens` heuristic) alone exceeds the scheduler's
  configured memory budget, before dispatch. Board item M4 slice 2 — same shape and precedent as
  #103 (a new rejection path where there was none before). With the default 8 GB budget, no
  realistic request changes behavior; the breaking surface is the *possibility* of a new 503, not
  an observed regression in default configurations.

## 0.7.2

### Docs / CI
- CodeRipper portfolio-triage hygiene fixes (WSP-001, SUP-008, DOC-009), no behaviour change:
  - Added `.github/CODEOWNERS` (`* @ciresnave`).
  - Pinned `ci.yml`'s three `uses:` to full commit SHAs (`actions/checkout@...` v4.4.0,
    `Swatinem/rust-cache@...` v2.9.2, `actions/setup-python@...` v5.6.0), each with the version in
    a trailing comment. Added a top-level `permissions: contents: read` (the single `gates` job
    needs nothing more).
  - Added `GLOSSARY.md` (59 tracked doc pages clears the >=10-page DOC-009 threshold).
  - Verified before/after with a local build of `coderipper` 0.6.27 (`origin/main` 4375a87):
    before, WSP-001/DOC-009/SUP-008 = 1/1/5 findings, matching the triage doc exactly; after, all
    three clean.

## 0.7.1

### Docs
- Provenance audit of the repo's third-party-derived files (PM-tasked, per CireSnave's
  no-plagiarism rule, `PROVENANCE.md`): one real fork (`src/cache/parallel_cache_builder.rs`, from
  `huggingface/candle`'s `kv_cache.rs`) and two already-resolved items (the ABI-interface ruling in
  `src/backend/marlin_ffi.rs`, and the 2026-08-19 deletion of the unattributed `kernels/` CUDA
  sources). Comment-only fix: the fork's header asserted an unverifiable `Copyright (c) 2023
  Hugging Face` line (candle's own licence text names no holder); corrected to name the origin
  repository instead of an unverified legal holder. No code bytes changed.
  Follow-up: cloned `huggingface/candle` to resolve the two open gaps left by the initial audit
  (no commit pinned, no blob diff) — pinned the fork to `3b35cfca9` (date-bounded) and confirmed
  the derivation with a verbatim-matched comment plus struct/function-level comparison, not a
  naive whole-file diff (which would have measured 13x of unrelated growth instead of fork
  fidelity).

## 0.7.0

### Changed
- **Breaking:** `ModelRunner::start` gained a required `cache_stats: SharedCacheStats` parameter
  (both the candlelight and fuel-engine arms), same shape and reasoning as #134's
  `max_queue_depth` addition. Board item M4 slice 1: wires the `cache_stats` admin endpoint to
  the prefix cache's real, already-live stats instead of a hardcoded mock. `fuel-engine` accepts
  but never writes it — that path has no prefix-cache concept today.

## 0.6.2

### Fixed
- `/v1/chat/completions` streaming responses (both the real model-runner path and the no-model
  fallback) now send a literal `data: [DONE]` line as the final SSE frame, matching the OpenAI
  streaming contract. Found during the V1_ROADMAP Phase 2 test-coverage audit: the server never
  sent it at all (not a missing test, a missing behavior) — `lightbulb-cli` already parsed for it
  on the client side, so this closes a real client/server mismatch, not just adds coverage.

## 0.6.1

### Docs
- Audited V1_ROADMAP.md's Phase 2 manual-testing checklist against the real test suite: 5/24
  items genuinely covered (2 gated behind `#[ignore] // Requires PostgreSQL`), 19/24 not covered.
  Found the missing `data: [DONE]` SSE terminator is a real implementation gap, not a missing
  test (tracked as its own fix, next). Added a 5-slice plan for Phase 3 (MemoryAwareScheduler
  integration) to ROADMAP.md. No code changes.

## 0.6.0

### Changed
- **Breaking:** `/v1/chat/completions` now rejects `top_p` values other than `1.0` with a 400,
  instead of silently dropping the field (`ChatCompletionRequest` had no `top_p` field at all).
  Same pattern and precedent as #103's `n`/`stop`/completions'-`top_p` fix: a caller sending the
  spec default (`1.0`, or omitting the field) sees no change; a caller sending a meaningful
  `top_p` previously got a clean-but-wrong 200 and now gets an explicit 400 naming the value,
  since nucleus sampling is not wired into either decode path.

## 0.5.2

### Changed
- `kiss-ref-core`/`kiss-ops-vocab` dev-dependencies bumped 0.2.0 -> 0.4.0 (the actual crates.io
  latest; closes a roadmap-flagged drift). 0.4.0 is a breaking release upstream
  (`#[non_exhaustive]` on several enums, tightened NaN-quietness in `diff`, changed
  `reduce_var`/`reduce_std` form, bool comparison dtype) but none of those surfaces are exercised
  by `tests/kissref_differential.rs` -- verified by running the full differential and lib suites
  against the bumped version, not assumed from the changelog. Dev-dependency only, no lightbulb
  API change.

## 0.5.1

### Fixed
- A disconnecting client in Complete (non-streaming) mode previously ran its job to completion
  unnoticed: nothing checked whether the response channel was still alive until the final send
  silently failed. `run_jobs` now checks whether the response channel is closed before every
  generation step and stops as soon as the client is gone, instead of burning a full generation's
  worth of compute for a result nobody can read.

## 0.5.0 (2026-10-12)

### Changed
- **Breaking:** requests to the model runner queued without bound (`ModelRunner::start` used an
  unbounded `std::sync::mpsc::channel` for both the candlelight and fuel-engine backends), so a
  client that keeps submitting faster than the single-threaded runner can drain grows the queue
  without limit. `ModelRunner::start` now takes a `max_queue_depth` and creates a bounded
  `std::sync::mpsc::sync_channel` instead, returning a `SyncSender`. Callers enqueue with
  `try_send` and get `TrySendError::Full` back once the queue is at capacity; every HTTP entry
  point (`/v1/completions`, `/v1/chat/completions` non-streaming and streaming, the
  output-contract retry loop) maps that into a 503 via a new `QueueFullError`, distinct from a
  500 so a client knows this one is safe to retry. `ApiConfig` gains `model_max_queue_depth`
  (default 32); `main.rs` and the probe pass it through to `ModelRunner::start`.

## 0.4.2

### Changed
- The KV-cache disk tier (`cache::tiered_storage::FileDiskStore`) now writes atomically through
  `persistant` 0.4.1 (crates.io) instead of raw `std::fs` calls, and creates a sibling
  `<dir>.atomic-scratch` directory beside every `FileDiskStore` base directory — a new on-disk
  artifact, swept of any abandoned temp file at open. Reading files left behind by the old writer
  is unaffected: `FileDiskStore` still reads whatever plain file is at `base_dir/<key>`.
  - `base_dir` is resolved (symlinks and relative components, including a bare `.`) before the
    scratch sibling is derived from it, so the sibling stays outside the real root directory.
  - The sweep only runs once this `FileDiskStore` holds the scratch directory's lock file
    exclusively (a fresh `create_new`) — a scratch directory another live store still holds is
    left untouched rather than swept blind.
