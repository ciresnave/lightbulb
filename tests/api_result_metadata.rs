// SPDX-License-Identifier: MIT OR Apache-2.0
//! The API must report what the runner observed, not plausible constants.
//!
//! Goes through the real router and handler via `ServiceExt::oneshot`, so
//! routing, JSON, the channel and the runner are all exercised. Only the TCP
//! socket is skipped, and the socket is not what is at risk.
//!
//! Run: `cargo test --release --features fuel-engine --test api_result_metadata -- --ignored --nocapture --test-threads=1`
//!
//! `--test-threads=1` is load-bearing, not tidiness: every test here starts its
//! own runner and so loads its own ~2.2 GB copy of the checkpoint. Run in
//! parallel they exhaust host memory and the process dies with
//! `STATUS_STACK_BUFFER_OVERRUN` (or `memory allocation of N bytes failed`)
//! before any assertion is reached.
#![cfg(feature = "fuel-engine")]

use lightbulb::tokenizer_ext::TokenizerExt;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

use lightbulb::api::{ApiConfig, AppState};
use lightbulb::engine::{MemoryAwareConfig, MemoryAwareScheduler};
use lightbulb::model_fuel::model_runner::ModelRunner;

// The synthetic checkpoint generator (C1): the `constant_model_*` tests below need no real checkpoint.
#[path = "support/mod.rs"]
#[allow(dead_code)]
mod support;

/// Locate the checkpoint, preferring `TINYLLAMA_DIR`.
///
/// The hardcoded fallback is one developer's HuggingFace cache and exists
/// only so the common case needs no environment setup. It is deliberately
/// *not* the sole path, and its absence is never silent: every caller
/// `.expect()`s on the `None`, so on a machine without it these tests fail
/// loudly rather than passing by doing nothing. See `MISSING_CHECKPOINT`.
fn tinyllama_dir() -> Option<PathBuf> {
    // one locator, not twelve copies of an absolute path into one home directory
    lightbulb::test_models::tinyllama_dir()
}

/// Failure text for a missing checkpoint.
///
/// Names the variable to set. The previous message said only "no TinyLlama
/// snapshot", which is a true statement that leaves the reader no action —
/// the fallback path is another user's home directory, so on any other
/// machine this is the *expected* state, not an anomaly.
const MISSING_CHECKPOINT: &str = "no TinyLlama checkpoint. Set TINYLLAMA_DIR to a \
     directory containing model.safetensors and tokenizer.json. These tests assert \
     real API behaviour against a real model, so they fail rather than skipping.";

/// Count `text` with the **model's own** tokenizer, on the same checkpoint the
/// runner loaded.
///
/// This is the whole point of the `prompt_tokens` assertions: a word count is
/// the defect (`chat.rs` used `prompt.split_whitespace()`), and a word count
/// satisfies `> 0` just as happily as a real token count does, so only an
/// equality check against the tokenizer has any teeth.
///
/// `add_special_tokens` is a PARAMETER, not a constant, and must never be
/// traded for a fudge factor. It mirrors the single call the backend makes
/// during prefill — `model_fuel/engine_model.rs`'s
/// `encode(ctx.request.prompt, ctx.add_special_tokens)`, whose `ids.len()`
/// becomes `ctx.prompt_tokens` verbatim — and the backend's value now depends
/// on how the prompt was built:
///
/// - `/v1/completions` sends raw text, so `true`. For TinyLlama that prepends
///   BOS, which is why `"The capital of France is"` counts 6 (`<s> ▁The
///   ▁capital ▁of ▁France ▁is`) and not 5.
/// - `/v1/chat/completions` sends a prompt rendered through the chat template,
///   which already carries the checkpoint's special tokens, so `false`. Passing
///   `true` there is the BOS-doubling defect; see `chat.rs`'s `build_prompt`.
///
/// If a count here is ever off by one, the fix is this flag, never a `+ 1` at
/// the call site.
fn tokenizer_count(text: &str, add_special_tokens: bool) -> u64 {
    let dir = tinyllama_dir().expect(MISSING_CHECKPOINT);
    let tok = tokenizers::from_file(dir.join("tokenizer.json"))
        .expect("loading the checkpoint's tokenizer.json");
    tok.ids(text, add_special_tokens)
        .expect("tokenizing the prompt")
        .len() as u64
}

/// Resolve the checkpoint's chat template exactly as `ApiServer::new` does.
///
/// Mirroring startup is load-bearing rather than tidy. A harness that leaves
/// this `None` builds a state the server never builds — the assertions below
/// would then describe a prompt no client ever causes.
///
/// It is `chat_template::resolve_for_serving` itself, not a local re-
/// implementation of it: this was one of four copies of the same "resolve, keep
/// only if a tier fired" predicate, and each copy's doc comment explained the
/// drift hazard while being the mechanism for it.
fn chat_template_for(
    dir: &std::path::Path,
) -> Option<Arc<lightbulb::api::chat_template::ResolvedTemplate>> {
    lightbulb::api::chat_template::resolve_for_serving(dir)
}

/// Render `messages` the way the handler will, for tests that must count the
/// tokens the model actually saw.
fn rendered_prompt(messages: &[(&str, &str)]) -> String {
    let dir = tinyllama_dir().expect(MISSING_CHECKPOINT);
    let t = chat_template_for(&dir).expect("no chat template resolved for the checkpoint");
    let raw: Vec<_> = messages
        .iter()
        .map(
            |(role, content)| lightbulb::contracts::validation::RawMessage {
                role: (*role).to_string(),
                content: (*content).to_string(),
            },
        )
        .collect();
    t.render(&raw).expect("rendering the prompt")
}

/// Drive the real router with a real runner and collect the whole response
/// body. `to_bytes` awaits end-of-stream, so this works for an SSE response
/// too: the stream ends when the runner drops `stream_tx` at the end of its
/// `Streaming` arm.
async fn post_raw(path: &str, body: serde_json::Value) -> (StatusCode, Vec<u8>) {
    let dir = tinyllama_dir().expect(MISSING_CHECKPOINT);
    post_raw_in(&dir, path, body).await
}

/// [`post_raw`] against the checkpoint in `dir`.
async fn post_raw_in(
    dir: &std::path::Path,
    path: &str,
    body: serde_json::Value,
) -> (StatusCode, Vec<u8>) {
    let app = lightbulb::api::openai::routes().with_state(app_state_for(dir));
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(path)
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
    (status, bytes.to_vec())
}

/// The application state the server builds, with a real runner over the checkpoint in `dir`.
fn app_state_for(dir: &std::path::Path) -> AppState {
    let scheduler = Arc::new(std::sync::Mutex::new(MemoryAwareScheduler::new(
        MemoryAwareConfig::default(),
    )));
    let (tx, ctrl_tx) = ModelRunner::start(
        dir,
        1,
        512,
        Some("f32".to_string()),
        8,
        std::sync::Arc::new(std::sync::Mutex::new(
            lightbulb::cache::PrefixCacheStats::default(),
        )),
        scheduler.clone(),
    )
    .expect("starting the model runner");
    AppState {
        scheduler,
        config: ApiConfig::default(),
        pg_backend: None,
        manager: None,
        models: lightbulb::api::ModelRegistry::single(
            "test-model",
            lightbulb::api::ModelEntry {
                inference_tx: Some(tx),
                cache_control: Some(ctrl_tx),
                chat_template: chat_template_for(dir),
                ..Default::default()
            },
        ),
        // Default window (20): these harnesses make a handful of requests, so
        // the monitor never fills it and never logs. It is here because
        // `AppState` requires it, not as anything under test.
        eos_monitor: Default::default(),
        security_sinks: Vec::new(),
        cache_stats: std::sync::Arc::new(std::sync::Mutex::new(
            lightbulb::cache::PrefixCacheStats::default(),
        )),
        live_system: lightbulb::api::new_shared_system_metrics(),
        queue_depth: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    }
}

/// A freshly written constant-output checkpoint whose greedy output is always `token` (see
/// `support::write_constant_output_checkpoint`).
fn constant_model(token: u32) -> tempfile::TempDir {
    let tmp = tempfile::tempdir().expect("tempdir");
    support::write_constant_output_checkpoint(
        tmp.path(),
        &support::SyntheticArchitecture::default(),
        token,
    )
    .expect("writing the constant-output checkpoint");
    tmp
}

async fn post_json_in(
    dir: &std::path::Path,
    path: &str,
    body: serde_json::Value,
) -> serde_json::Value {
    let (status, bytes) = post_raw_in(dir, path, body).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    serde_json::from_slice(&bytes).expect("response was not JSON")
}

/// A generation that never produces the EOS runs to its cap, and says so: `finish_reason: "length"` on both
/// endpoints, `completion_tokens` exactly the cap, `total_tokens` the sum. A model that emits one fixed non-EOS
/// token makes this exact where a trained model's text is not (C1); the paired test below is the stop arm.
#[tokio::test]
async fn constant_model_a_capped_generation_reports_length_and_its_token_count() {
    let tmp = constant_model(7);
    let chat = post_json_in(
        tmp.path(),
        "/v1/chat/completions",
        serde_json::json!({
            "model": "lightbulb-default",
            "messages": [{"role": "user", "content": "tok5 tok6"}],
            "max_tokens": 6,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(chat["choices"][0]["finish_reason"], "length", "{chat}");
    assert_eq!(chat["usage"]["completion_tokens"], 6, "{chat}");
    let prompt = chat["usage"]["prompt_tokens"]
        .as_u64()
        .expect("prompt_tokens");
    assert!(prompt > 0, "{chat}");
    assert_eq!(
        chat["usage"]["total_tokens"].as_u64(),
        Some(prompt + 6),
        "{chat}"
    );

    let completion = post_json_in(
        tmp.path(),
        "/v1/completions",
        serde_json::json!({
            "model": "lightbulb-default",
            "prompt": "tok5 tok6",
            "max_tokens": 6,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(
        completion["choices"][0]["finish_reason"], "length",
        "{completion}"
    );
    assert_eq!(completion["usage"]["completion_tokens"], 6, "{completion}");
}

/// The stop arm: a model whose every token is the EOS stops on the first one, `finish_reason: "stop"`, and the
/// reported `completion_tokens` is what it produced (not the 32 it was allowed). With the length test above, a
/// handler that always said one or the other, or always reported the cap, fails one of the two.
#[tokio::test]
async fn constant_model_an_eos_stops_the_generation_and_reports_stop() {
    let tmp = constant_model(1); // the fixture's EOS id
    let v = post_json_in(
        tmp.path(),
        "/v1/chat/completions",
        serde_json::json!({
            "model": "lightbulb-default",
            "messages": [{"role": "user", "content": "tok5 tok6"}],
            "max_tokens": 32,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
    let completion = v["usage"]["completion_tokens"]
        .as_u64()
        .expect("completion_tokens");
    assert!(
        (1..32).contains(&completion),
        "stopped early, not at the cap: {v}"
    );
}

async fn post_json(path: &str, body: serde_json::Value) -> (StatusCode, serde_json::Value) {
    let (status, bytes) = post_raw(path, body).await;
    (
        status,
        serde_json::from_slice(&bytes).expect("response was not JSON"),
    )
}

/// Parse an SSE body into its `data:` payloads, decoded as JSON.
///
/// `Sse::new` at `chat.rs:156` is built without `keep_alive`, so no comment
/// frames interleave and every non-blank line is a `data:` line.
fn sse_chunks(body: &[u8]) -> Vec<serde_json::Value> {
    std::str::from_utf8(body)
        .expect("SSE body was not UTF-8")
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("SSE data payload was not JSON"))
        .collect()
}

/// A generation cut off by `max_tokens` must say so. Reporting "stop" here
/// tells a client the model finished when it was truncated, so the client does
/// not continue. This FAILS before the fix.
///
/// ## Prompt choice is load-bearing here
///
/// The original prompt, "Write a long essay about the sea.", did NOT
/// exercise this at all: at `temperature: 0.0` it made TinyLlama emit EOS
/// as its very first generated token (`completion_tokens: 1`, content
/// `"</s>"`), so the 6-token cap was never reached and `finish_reason:
/// "stop"` was the CORRECT answer for that generation — the test failed for
/// the wrong reason (an unrepresentative prompt), not because the fix was
/// broken. Confirmed independently on `usage_counts_real_tokens`'s prompt
/// below, which reliably ran to the cap (`completion_tokens: 6`,
/// non-EOS-looking text `"\n\n1. Answer:"`) across two separate runs and,
/// post-fix, correctly reported `"length"` there. This test reuses that
/// same proven-to-truncate prompt rather than gambling on an untested one.
///
/// **Both of those observations were made under the old
/// `"{role}: {content}"` join and are kept only as the record of why this
/// prompt was chosen.** Chat templating changed what the model generates, so
/// they no longer describe today's behaviour — see
/// `eos_terminated_generation_reports_stop`, where the essay prompt now runs
/// past its cap. Re-observed 2026-08-08 under the template: this request
/// still truncates, `completion_tokens: 6`, `prompt_tokens: 22`, content
/// `"The capital of France is Paris"` — the answer is 8 tokens long, so a
/// 6-token cap cuts it off and `"length"` remains the truthful answer, now
/// for a better reason than before.
///
/// `prompt_tokens` was 23 in the first template run and is 22 now. The one
/// token is the duplicated BOS: the prompt text was unchanged, but it was being
/// tokenized with `add_special_tokens = true`, so the tokenizer's
/// `TemplateProcessing` post_processor prepended `<s>` on top of whatever the
/// template emitted. Nothing else about the generation moved — same content,
/// same `completion_tokens`.
#[tokio::test]
#[ignore = "needs the TinyLlama checkpoint"]
async fn truncated_generation_reports_length() {
    let (status, v) = post_json(
        "/v1/chat/completions",
        serde_json::json!({
            "model": "tinyllama",
            "messages": [{"role": "user", "content": "Name the capital of France."}],
            "max_tokens": 6,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    eprintln!("truncated_generation_reports_length JSON: {v}");
    assert_eq!(
        v["choices"][0]["finish_reason"], "length",
        "a generation stopped by max_tokens reported {:?}",
        v["choices"][0]["finish_reason"]
    );
}

/// `usage` must describe the actual work. `completion_tokens` was hardcoded 0
/// and `prompt_tokens` was a whitespace word count.
#[tokio::test]
#[ignore = "needs the TinyLlama checkpoint"]
async fn usage_counts_real_tokens() {
    let (status, v) = post_json(
        "/v1/chat/completions",
        serde_json::json!({
            "model": "tinyllama",
            "messages": [{"role": "user", "content": "Name the capital of France."}],
            "max_tokens": 6,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    eprintln!("usage_counts_real_tokens JSON: {v}");

    let completion = v["usage"]["completion_tokens"]
        .as_u64()
        .expect("no completion_tokens");
    let prompt = v["usage"]["prompt_tokens"]
        .as_u64()
        .expect("no prompt_tokens");
    let total = v["usage"]["total_tokens"]
        .as_u64()
        .expect("no total_tokens");

    // Exact, not `> 0`: the request caps generation at 6, and a truncated
    // generation produces exactly that. `> 0` would pass on 1.
    //
    // Note this one alone does NOT close the "always report the cap" mutation
    // (`completion_tokens: batch[0].request.max_new_tokens`), because here the
    // right answer and the cap are the same number. `eos_terminated_generation_
    // reports_stop` below is what discriminates them: 8 against a cap of 32.
    // (This read "1 against a cap of 32", which described that test's PRE-
    // template prompt — the one that emitted EOS as its first token because it
    // was a base-model continuation prompt. It has been 8 since the template
    // landed.)
    assert_eq!(
        completion, 6,
        "completion_tokens should equal the tokens generated"
    );

    // The string the model saw is NOT the message content, and is no longer
    // the `"{role}: {content}"` join either. `create_chat_completion` now
    // renders through the checkpoint's chat template, so the expected count is
    // derived by rendering the same message list through the same code the
    // handler uses. Hardcoding a number here would re-break the moment the
    // resolved tier changes; counting the bare content would compare against a
    // prompt nothing ever tokenized.
    //
    // `false`, matching the flag the handler sends with a templated prompt. A
    // `true` here would count a BOS the backend does not add and this test
    // would then demand the very doubling it is supposed to exclude.
    let rendered = rendered_prompt(&[("user", "Name the capital of France.")]);
    let expected_prompt = tokenizer_count(&rendered, false);
    eprintln!("rendered prompt: {rendered:?}");
    eprintln!("tokenizer says prompt_tokens should be {expected_prompt}");

    // A check that IS sensitive to mis-rendering, unlike the `assert_ne!`
    // below. Proven: corrupting `chat_template.rs`'s `content => m.content`
    // into `content => format!("{} MUTANT MUTANT MUTANT", m.content)` left this
    // test GREEN — the expectation moved 23 -> 32 in lockstep with the
    // corrupted prompt (both figures measured before the tokenizer-flag fix
    // dropped the duplicated BOS, so today they would read 22 -> 31; the point
    // is that they moved together), because both sides go through the same
    // render. This
    // assertion is not derived through the render: the message content must
    // appear in the prompt immediately followed by the checkpoint's own EOS,
    // which is what every chat template promises and what anything injected
    // into `content` breaks.
    //
    // It claims nothing about marker PLACEMENT — that is
    // `tests/chat_template_render.rs::real_tinyllama_template_renders_exactly`,
    // which asserts the whole string.
    let eos = &chat_template_for(&tinyllama_dir().expect(MISSING_CHECKPOINT))
        .expect("no chat template resolved for the checkpoint")
        .tokens
        .eos;
    assert!(
        rendered.contains(&format!("Name the capital of France.{eos}")),
        "the rendered prompt does not carry the message content followed by \
         {eos:?} — something is being injected into or dropped from the \
         message: {rendered:?}"
    );

    // What this assertion actually does, stated honestly: it fails only if a
    // future template happens to render this message list to a string that
    // tokenizes to the same length as the legacy join. That is thin, and it is
    // deliberately not described as more.
    //
    // It does NOT detect "templating stopped reaching the handler and both
    // sides fell back together", which an earlier comment here claimed. That
    // state is unreachable: `rendered_prompt` calls
    // `.expect("no chat template resolved for the checkpoint")`, so an
    // unresolved template panics several lines above this. Nor does it detect
    // mis-rendering — the mutation above proved that, and the `contains` check
    // above is what covers it now.
    //
    // Kept rather than deleted because the one value it excludes is the
    // specific number this test used to report: 9, the legacy join's count.
    assert_ne!(
        expected_prompt,
        tokenizer_count("user: Name the capital of France.", true),
        "the expected count equals the legacy `role: content` join's — the \
         prompt is no longer being rendered through the chat template"
    );
    assert_eq!(
        prompt, expected_prompt,
        "prompt_tokens disagrees with the model's own tokenizer — \
         a word count of this prompt is 6, which is why `> 0` never caught it"
    );
    assert_eq!(
        total,
        prompt + completion,
        "total_tokens is not the sum of its parts"
    );
}

/// A generation that ends on EOS must say `"stop"` — the inverse of
/// `truncated_generation_reports_length`, and the only test in the suite that
/// exercises `stopped_on_eos == true` from a real backend.
///
/// ## Why the whole suite needed this
///
/// Every other integration test here asserts `"length"`, and the unit tests in
/// `model_runner.rs` set `stopped_on_eos` directly, so they exercise the
/// direction of `finish_reason_for`'s if/else and nothing that produces the
/// flag. Making the EOS check unconditionally false at all four completion
/// sites — `model/parallel_model_manager.rs` and `model_fuel/engine_model.rs`
/// — left the entire suite green: every EOS-terminated response would have
/// reported `"length"`. This test is what turns that mutation red.
///
/// ## Prompt choice was RE-GROUNDED when chat templating landed
///
/// This test used `"Write a long essay about the sea."`, chosen because at
/// `temperature: 0.0` it made TinyLlama emit EOS as its FIRST generated token
/// (`completion_tokens: 1`, content `"</s>"`).
///
/// **It only did that because the prompt was broken.** Under the old
/// `"{role}: {content}"` join the model received `"user: Write a long essay
/// about the sea."` — a base-model continuation prompt for a chat model — and
/// responded by terminating immediately. Once `create_chat_completion` began
/// rendering the checkpoint's own chat template, the model started doing what
/// was asked. Observed 2026-08-08, post-template, same request:
///
///   finish_reason "length", completion_tokens 32, prompt_tokens 26, content
///   "The sea is a vast and endless expanse of water that covers over 70% of
///    the Earth's surface. It is a natural wonder that"
///
/// That is a real behaviour change and the correct one — the essay runs past a
/// 32-token cap, so `"length"` is now the truthful answer for that prompt. The
/// old prompt therefore no longer exercises `stopped_on_eos == true` at all,
/// and keeping it would have left the suite with **no** coverage of the `true`
/// branch. The fix is a prompt the model genuinely finishes, not a weaker
/// assertion.
///
/// The replacement is `"Name the capital of France."`, observed 2026-08-08 at
/// `temperature: 0.0` under the template, twice, at caps of 64 and 32:
///
///   finish_reason "stop", completion_tokens 8, prompt_tokens 22, content
///   "The capital of France is Paris.</s>"
///
/// 8 against a cap of 32 means `"stop"` cannot have been reached by running out
/// of budget, which is what the `completion_tokens < 32` half of the assertion
/// pins down: `"stop"` alone would also pass if the run went the full 32 and
/// the reason were hardcoded.
///
/// The `prompt_tokens` figures in this doc that predate the tokenizer-flag fix
/// — this prompt's 23, and the essay prompt's 26 above — were each one higher
/// because the rendered prompt was tokenized with `add_special_tokens = true`
/// and picked up a BOS the template had not asked for. Re-measured after the
/// fix, this prompt is 22 and everything else about the generation is
/// byte-identical, which is the evidence that the extra token was the only
/// difference.
///
/// ## The trailing `"</s>"` in the content is a real, pre-existing wart
///
/// `choices[0].message.content` ends with the literal `"</s>"`. Both backends
/// push the sampled token and count it BEFORE testing it for EOS, and
/// `run_jobs` calls `decode_text(.., false)` — `skip_special = false` — so the
/// EOS token is decoded straight into the returned text. That is a real
/// pre-existing defect and deliberately NOT fixed here; it is out of this
/// pass's scope. It is recorded rather than asserted so that fixing it later
/// does not break this test, which is about `finish_reason`.
#[tokio::test]
#[ignore = "needs the TinyLlama checkpoint"]
async fn eos_terminated_generation_reports_stop() {
    let (status, v) = post_json(
        "/v1/chat/completions",
        serde_json::json!({
            "model": "tinyllama",
            "messages": [{"role": "user", "content": "Name the capital of France."}],
            "max_tokens": 32,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    eprintln!("eos_terminated_generation_reports_stop JSON: {v}");

    assert_eq!(
        v["choices"][0]["finish_reason"], "stop",
        "a generation that ended on EOS reported {:?}",
        v["choices"][0]["finish_reason"]
    );

    // The other half: `"stop"` is only meaningful if the run ended early. A
    // generation that reached the cap and still said "stop" is the bug.
    let completion = v["usage"]["completion_tokens"]
        .as_u64()
        .expect("no completion_tokens");
    assert!(
        completion < 32,
        "reported \"stop\" but generated {completion} of 32 tokens — \
         this ran to the cap, so \"stop\" is not an observed EOS"
    );
}

/// The streaming terminal chunk must carry the reason the runner observed.
///
/// ## Why this test exists at all
///
/// The plan for this task mandated shipping NO test here, on the stated
/// grounds that "asserting on SSE needs a streaming HTTP client this repo does
/// not set up". That premise was false, and a reviewer disproved it by
/// building a probe from the harness already in this file: `oneshot` +
/// `to_bytes` collects a complete SSE body, because `to_bytes` awaits
/// end-of-stream and the runner ends the stream by dropping `stream_tx`. This
/// test is the same cost and class as `truncated_generation_reports_length`
/// above — which the non-streaming half of this same fix already shipped.
///
/// ## Prompt choice is load-bearing, same as above
///
/// Reuses the prompt the two tests above proved runs to a 6-token cap rather
/// than emitting EOS early. `create_chat_stream` builds its prompt through the
/// SAME `build_prompt` as the non-streaming path — one function, called from
/// both — so the model sees the same text and truncates the same way. That
/// sharing is new: the two paths previously each carried their own copy of the
/// `"{role}: {content}"` join, and this test is what would catch them diverging
/// again.
#[tokio::test]
#[ignore = "needs the TinyLlama checkpoint"]
async fn streaming_terminal_chunk_reports_length() {
    let (status, body) = post_raw(
        "/v1/chat/completions",
        serde_json::json!({
            "model": "tinyllama",
            "messages": [{"role": "user", "content": "Name the capital of France."}],
            "max_tokens": 6,
            "temperature": 0.0,
            "stream": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let chunks = sse_chunks(&body);
    eprintln!("streaming_terminal_chunk_reports_length chunks: {chunks:#?}");
    assert!(!chunks.is_empty(), "the stream produced no data frames");

    // An inference failure mid-stream emits an `error` frame (`chat.rs:498`)
    // that carries no `choices` at all. Without this check the run still
    // fails, but on the terminal-count assertion below, whose message
    // ("got 0") says nothing about the actual cause. Surface the message.
    if let Some(err) = chunks.iter().find(|c| !c["error"].is_null()) {
        panic!("the stream carried an error frame: {}", err["error"]);
    }

    // Chunks must not carry `usage`. OpenAI reports token counts on a stream
    // only when `stream_options.include_usage` is set, which this server does
    // not implement. The four chunk sites in `chat.rs` are built from inline
    // `json!`, so nothing structurally prevents a future edit from adding the
    // field unconditionally; this fails that edit rather than letting it ship.
    for c in &chunks {
        assert!(
            c["usage"].is_null(),
            "no stream chunk may carry usage, got {}",
            c["usage"]
        );
    }

    // Exactly one chunk carries a finish_reason, and it is the last one.
    // Asserting on the count as well as the value catches a regression that
    // emits a terminal chunk per token, which a "last chunk" check alone
    // would pass.
    let terminal: Vec<_> = chunks
        .iter()
        .filter(|c| !c["choices"][0]["finish_reason"].is_null())
        .collect();
    assert_eq!(
        terminal.len(),
        1,
        "expected exactly one chunk with a finish_reason, got {}",
        terminal.len()
    );
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "length",
        "the terminal chunk did not report the observed reason"
    );
}

/// `/v1/completions` must reach the model. It returned a hardcoded placeholder
/// with HTTP 200, so status and shape assertions all passed against a stub —
/// which is why the provenance assertion below is the load-bearing one.
///
/// ## The `finish_reason` here rests on observation, not on the chat tests
///
/// The prompt choice cannot be borrowed from the two tests above.
/// `/v1/completions` applies NO chat template — deliberately, it is OpenAI's
/// raw-text endpoint — so the model sees the bare `"The capital of France is"`
/// rather than chat's rendered `"<|user|>\n…</s>\n<|assistant|>\n"` — a
/// different input, which could perfectly well emit EOS as its first token the
/// way `truncated_generation_reports_length`'s original prompt did. It does
/// not. Observed post-fix at `temperature: 0.0`, twice: `finish_reason:
/// "length"`, `prompt_tokens: 6`, `completion_tokens: 6`, text
/// `"Paris.\n\n2."` — no EOS, the 6-token cap is what stops it, so `"length"`
/// is the correct answer for this prompt and not merely the convenient one.
#[tokio::test]
#[ignore = "needs the TinyLlama checkpoint"]
async fn completions_endpoint_returns_model_output() {
    let (status, v) = post_json(
        "/v1/completions",
        serde_json::json!({
            "model": "tinyllama",
            "prompt": "The capital of France is",
            "max_tokens": 6,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    eprintln!("completions_endpoint_returns_model_output JSON: {v}");

    let text = v["choices"][0]["text"]
        .as_str()
        .expect("no choices[0].text");
    assert!(!text.trim().is_empty(), "the endpoint returned no text");
    assert!(
        !text.contains("placeholder completion"),
        "the endpoint is still returning its hardcoded placeholder: {text:?}"
    );
    assert_eq!(
        v["choices"][0]["finish_reason"], "length",
        "a 6-token cap should truncate this prompt"
    );

    // `usage` needs its own assertions here. `completions.rs` declares its OWN
    // `Usage` struct and writes its own sum, a code path `usage_counts_real_
    // tokens` never reaches, so chat's coverage buys this endpoint nothing.
    // The stub this replaced returned `prompt_tokens: 10, completion_tokens:
    // 15, total_tokens: 25` — internally consistent, so even a `total ==
    // prompt + completion` check passes against it. Only the two exact values
    // below rule it out.
    let completion = v["usage"]["completion_tokens"]
        .as_u64()
        .expect("no completion_tokens");
    let prompt = v["usage"]["prompt_tokens"]
        .as_u64()
        .expect("no prompt_tokens");
    let total = v["usage"]["total_tokens"]
        .as_u64()
        .expect("no total_tokens");

    assert_eq!(
        completion, 6,
        "completion_tokens should equal the tokens generated"
    );
    // NO chat template on this endpoint, so the model sees the prompt exactly
    // as sent — no `"user: "` prefix, unlike the chat tests above. `true`,
    // therefore: raw text carries no special tokens of its own, so the
    // tokenizer supplies BOS and `chat::BuiltPrompt::raw` asks it to. This is
    // the one call in this file that keeps the pre-change flag.
    let expected_prompt = tokenizer_count("The capital of France is", true);
    eprintln!("tokenizer says prompt_tokens should be {expected_prompt}");
    assert_eq!(
        prompt, expected_prompt,
        "prompt_tokens disagrees with the model's own tokenizer"
    );
    assert_eq!(
        total,
        prompt + completion,
        "total_tokens is not the sum of its parts"
    );
}

/// The stream's terminal chunk on a capped generation: exactly one chunk carries a `finish_reason`, it is the last,
/// it is `"length"`, no chunk carries `usage` (not asked for), and the content chunks add up to the cap's six
/// tokens (token 7 is `tok7`). The synthetic counterpart of `streaming_terminal_chunk_reports_length` (C1).
#[tokio::test]
async fn constant_model_a_capped_stream_ends_in_one_length_chunk() {
    let tmp = constant_model(7);
    let (status, body) = post_raw_in(
        tmp.path(),
        "/v1/chat/completions",
        serde_json::json!({
            "model": "lightbulb-default",
            "messages": [{"role": "user", "content": "tok5 tok6"}],
            "max_tokens": 6,
            "temperature": 0.0,
            "stream": true
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let chunks = sse_chunks(&body);
    assert!(!chunks.is_empty(), "the stream produced no data frames");
    assert!(chunks.iter().all(|c| c["error"].is_null()), "{chunks:?}");
    assert!(chunks.iter().all(|c| c["usage"].is_null()), "{chunks:?}");
    let terminal = chunks
        .iter()
        .filter(|c| !c["choices"][0]["finish_reason"].is_null())
        .count();
    assert_eq!(terminal, 1, "{chunks:?}");
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "length",
        "{chunks:?}"
    );
    let text: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, "tok7".repeat(6), "{chunks:?}");
}
