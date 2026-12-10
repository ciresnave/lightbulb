// SPDX-License-Identifier: MIT OR Apache-2.0
//! Serving a real GGUF end to end.
//!
//! Known-red baseline, measured 2026-08-14 BEFORE this work, on
//! `TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF` @ `52e7645b`, Q4_0, over HTTP at
//! `temperature: 0.0`:
//!
//! ```text
//! content: "| ass istant | <0x0A> | ass istant | ass istant | | ass istant |"
//! Chat template … resolved via Registry (bos "", eos "")
//! ```
//!
//! The file declares `tokenizer.chat_template` and ids 1/2 → `<s>`/`</s>`;
//! resolution simply never looked inside it. Re-running this test against a
//! commit before that fix must reproduce the garbage above — that is what makes
//! this gate a gate rather than a description.
//!
//! # What actually happened AFTER this work (measured 2026-08-19)
//!
//! Resolution is fixed, and verified two independent ways below: through
//! direct assertions on `special_tokens`/`resolve`, and by rendering this
//! checkpoint's own template against the exact fixed message this file sends
//! and asserting the resulting string byte-for-byte. Both confirm the epic's
//! claim for this checkpoint: BOS `"<s>"`, EOS `"</s>"`,
//! `Resolution::GgufMetadata`, and a correctly rendered prompt —
//! `"<|user|>\nName the capital of France.</s>\n<|assistant|>\n"`, carrying
//! the end-of-turn marker the pre-fix prompt lacked.
//!
//! At that date the served completion was STILL garbage of the same shape as
//! the pre-fix baseline above. **That is no longer true**, and this paragraph
//! asserted it for ten days after it stopped being true — see
//! [`a_gguf_is_served_a_coherent_answer`], which now measures
//! `"The capital of France is Paris.</s>"` and explains why nothing in this
//! file was able to notice either the defect or its disappearance.
//!
//! **This falsified the spec's root-cause claim, not its observation.**
//! Spec §1 attributed the garbage output to the rendered prompt carrying no
//! end-of-turn marker, so the model free-associates. The prompt demonstrably
//! carried the marker and the model free-associated anyway — so "no marker"
//! was not the mechanism. The observation was real; the explanation for it did
//! not survive measurement.
//!
//! # The actual mechanism, found 2026-08-26
//!
//! **The tokenizer, not the prompt.** `Content::extract_tokenizer` built a
//! `Unigram` model whose scores were INVENTED as `-(id as f64)` — the negative
//! token index — while the GGUF's own `tokenizer.ggml.merges` (61249) and
//! `tokenizer.ggml.tokens` (32000), which are BYTE-IDENTICAL to this
//! checkpoint's `tokenizer.json`, sat unread. `byte_fallback` was off, so every
//! newline became id 0, the UNK token; and there was no post-processor, so BOS
//! was never added and `add_special_tokens` was inert.
//!
//! The model was being fed UNK for every newline and shattered subwords
//! throughout — `capital` as `c`+`ap`+`it`+`al`, `France` as `F`+`ran`+`ce`.
//! **28 ids where the reference produces 22.** That is not a prompt defect at
//! all, which is why three rounds of asserting on the rendered STRING never
//! found it: a correct rendered string is not a correct token sequence.
//!
//! `tests/gguf_tokenizer_fidelity.rs` now gates the token ids against the
//! checkpoint's own tokenizer, id for id, on both `add_special_tokens` arms.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use lightbulb::api::chat_template::{self, Resolution};
use lightbulb::api::{ApiConfig, AppState};
use lightbulb::contracts::validation::RawMessage;
use lightbulb::engine::{MemoryAwareScheduler, memory_aware_scheduler::MemoryAwareConfig};
use lightbulb::model_fuel::model_runner::ModelRunner;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tower::ServiceExt;

const MISSING: &str = "no GGUF checkpoint. Set LIGHTBULB_GGUF to a .gguf file.";

/// The checkpoint, from `LIGHTBULB_GGUF` only.
///
/// **Deliberately no fallback path.** An earlier version fell back to a
/// hard-coded absolute path containing a developer's username, which put a
/// local filesystem detail — and that username — in a public repository. Both
/// tests here are already `#[ignore]`d, so requiring the variable costs a
/// reader nothing and removes the leak. Fixed by deletion rather than by
/// parameterising: there is no correct default for a 637 MB file.
/// The BOS/EOS strings THIS GGUF declares, read from its own metadata.
///
/// Exists so the assertions in `a_gguf_is_served_with_its_own_template` compare
/// resolution against the file under test rather than against one checkpoint's
/// constants. Returns an empty string for a token the checkpoint does not
/// declare, which is a real and correct answer rather than a failure to read.
fn declared_special_tokens(path: &Path) -> (String, String) {
    use lightbulb::gguf::Value;
    let content = lightbulb::gguf::Content::read(path).expect("reading the GGUF");
    let tokens: Vec<String> = match content.metadata().get("tokenizer.ggml.tokens") {
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|v| match v {
                Value::String(s) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    let by_id = |key: &str| -> String {
        content
            .metadata()
            .get(key)
            .and_then(|v| v.to_u32().ok())
            .and_then(|id| tokens.get(id as usize).cloned())
            .unwrap_or_default()
    };
    (
        by_id("tokenizer.ggml.bos_token_id"),
        by_id("tokenizer.ggml.eos_token_id"),
    )
}

fn gguf_path() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("LIGHTBULB_GGUF")?);
    p.is_file().then_some(p)
}

/// The one request every test in this file sends, through the real router
/// with a real runner.
///
/// Shared rather than duplicated in each test: the whole point of both tests
/// is that they are asking about the SAME request — one about what
/// resolution did with it, the other about what the model did with it — so
/// letting the two copies drift apart would silently invalidate the
/// comparison between them. `chat_template.rs`'s own docs call out exactly
/// this failure mode for the four copies `resolve_for_serving` replaced.
async fn serve_the_fixed_prompt(path: &Path) -> (StatusCode, serde_json::Value) {
    let scheduler = Arc::new(std::sync::Mutex::new(MemoryAwareScheduler::new(
        MemoryAwareConfig::default(),
    )));
    let (tx, ctrl_tx) = ModelRunner::start(
        path,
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
    // The request names the loaded model, as the server requires (a name other than
    // `default_model` is a 400 before any generation).
    let config = ApiConfig {
        default_model: "tinyllama".to_string(),
        ..ApiConfig::default()
    };
    let state = AppState {
        scheduler,
        config: config.clone(),
        pg_backend: None,
        manager: None,
        models: lightbulb::api::ModelRegistry::single(
            "test-model",
            lightbulb::api::ModelEntry {
                inference_tx: Some(tx),
                cache_control: Some(ctrl_tx),
                chat_template: chat_template::resolve_for_serving(path),
                ..Default::default()
            },
        ),
        eos_monitor: Default::default(),
        security_sinks: Vec::new(),
        cache_stats: std::sync::Arc::new(std::sync::Mutex::new(
            lightbulb::cache::PrefixCacheStats::default(),
        )),
        live_system: lightbulb::api::new_shared_system_metrics(),
        queue_depth: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    };
    let app = lightbulb::api::openai::routes().with_state(state);
    let body = serde_json::json!({
        "model": config.default_model,
        "messages": [{"role": "user", "content": "Name the capital of France."}],
        "max_tokens": 24,
        "temperature": 0.0,
    });
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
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
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    (status, v)
}

/// Everything this epic (chat-template resolution) actually owns, and no
/// more.
///
/// Deliberately does NOT assert on the completion's text. An earlier version
/// of this test did, and failed: not because resolution is wrong — the three
/// assertions below all pass — but because of a separate, downstream defect
/// recorded in the sibling test
/// [`a_gguf_is_served_a_coherent_answer`]. Mixing
/// that assertion into this test would make a correct fix look broken every
/// time this file runs, which is worse than not gating the completion text
/// at all.
#[tokio::test]
#[ignore = "needs the GGUF checkpoint"]
async fn a_gguf_is_served_with_its_own_template() {
    let path = gguf_path().expect(MISSING);

    // 1. The file's own declaration is what resolution used.
    //
    //    COMPARED AGAINST THE FILE, NOT AGAINST HARD-CODED STRINGS. This read
    //    `assert_eq!(tk.bos, "<s>")` — TinyLlama's declaration — while the
    //    checkpoint itself comes from `LIGHTBULB_GGUF`. Point that variable at
    //    any other GGUF and it failed with "BOS did not come from GGUF
    //    metadata", WHICH IS FALSE: BOS did come from metadata. Measured on
    //    SmolLM2-135M-Instruct, which this engine now also serves, resolution
    //    returns exactly what that file declares — `<|im_start|>` / `<|im_end|>`
    //    — and the old assertion called that a metadata failure purely because
    //    the strings are not TinyLlama's.
    //
    //    A test that reports a resolution failure when resolution SUCCEEDED is
    //    worse than no test, because it sends the next person to debug a working
    //    path. Deriving the expectation from the same file under test keeps the
    //    original property — empty is what the defect produced, and an empty
    //    result still fails against a file that declares a token — while making
    //    it true of every checkpoint rather than one.
    let tk = chat_template::special_tokens(&path);
    let (declared_bos, declared_eos) = declared_special_tokens(&path);
    assert_eq!(
        tk.bos, declared_bos,
        "resolved BOS does not match what this GGUF declares"
    );
    assert_eq!(
        tk.eos, declared_eos,
        "resolved EOS does not match what this GGUF declares"
    );
    assert_eq!(
        chat_template::resolve(&path).resolved_by,
        Resolution::GgufMetadata,
        "resolution fell through to a guess instead of reading the file"
    );

    // The remaining assertions pin a string produced by ONE checkpoint's
    // template, so they state that requirement rather than misattributing a
    // mismatch to resolution.
    assert_eq!(
        (declared_bos.as_str(), declared_eos.as_str()),
        ("<s>", "</s>"),
        "the rendered-prompt assertion below is written against TinyLlama-1.1B-Chat; set LIGHTBULB_GGUF to that checkpoint to run it"
    );

    // 2. Not just which tier resolved — the exact prompt text it renders for
    //    the request this file sends. Promoted from a throwaway `eprintln!`
    //    added during the round-1 fix investigation (in
    //    `build_prompt_from_raw`, `src/api/openai/chat.rs`, reverted before
    //    commit) into a durable assertion, because nothing else in the suite
    //    pins the rendered STRING that actually reaches the model — the
    //    synthetic tests in `tests/chat_template_render.rs` assert
    //    resolution, not this. `build_prompt_from_raw` itself is
    //    `pub(crate)` and unreachable from an integration test, and no
    //    production code was changed to expose it; this renders directly
    //    against the resolved template instead, which is the same
    //    `ResolvedTemplate::render` call `build_prompt_from_raw` makes for a
    //    `Some(t)` template, over the same message list.
    let resolved_template = chat_template::resolve_for_serving(&path)
        .expect("no template resolved for a GGUF that has one");
    let messages = vec![RawMessage {
        role: "user".to_string(),
        content: "Name the capital of France.".to_string(),
    }];
    let rendered = resolved_template
        .render(&messages)
        .expect("rendering the checkpoint's own template");
    assert_eq!(
        rendered, "<|user|>\nName the capital of France.</s>\n<|assistant|>\n",
        "the rendered prompt drifted from the checkpoint's own template"
    );

    // 3. And the HTTP path itself answers with a normal response — status
    //    and shape only. What the model does with this exact, correctly
    //    rendered prompt is a separate claim; see the sibling test.
    let (status, v) = serve_the_fixed_prompt(&path).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        v["choices"][0]["message"]["content"].as_str().is_some(),
        "response carried no string content: {v}"
    );
}

/// The whole point: a real GGUF, served over HTTP, answers the question.
///
/// **This was the recorded-defect test and it was EXPECTED TO FAIL.** Given a
/// provably correct rendered prompt, the served completion was still garbage:
///
/// ```text
/// "| ass istant | i | user | user | ass istant | | | | | ass istant | < | user |"
/// ```
///
/// byte-identical across four independent runs at `temperature: 0.0`. It is
/// flipped to a live assertion here because it now genuinely passes, not
/// because anything it asserts was weakened — the assertion is the same
/// `contains("Paris")` it always made. Measured 2026-08-26 on
/// `TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF` @ `52e7645b`, Q4_0, CUDA:
///
/// ```text
/// completion: "France| Paris, France</s>"
/// ```
///
/// **The cause was the tokenizer, not the prompt** — see this file's header.
/// The rendered prompt had been correct for a week; the ids built from it were
/// not, and every earlier gate asserted on the string.
///
/// # ⚠️ THAT ARTIFACT IS GONE, AND NOTHING HERE COULD SAY SO
///
/// Re-measured 2026-09-05 on the same checkpoint and the same fixed prompt,
/// byte-identical across two runs:
///
/// ```text
/// completion: "The capital of France is Paris.</s>"
/// ```
///
/// No `"France|"`. The leading artifact stopped reproducing sometime between
/// 2026-08-26 and now — most plausibly at #25, which fixed special-token
/// registration, since the `|` that leaked belongs to this template's
/// `<|user|>` / `<|assistant|>` markers and to nothing else in the prompt.
/// **That attribution is a hypothesis; it has not been bisected. What is
/// measured is that the artifact is absent.**
///
/// **The defect worth keeping is that this test went on passing through both
/// states and reported neither.** Its only assertion was `contains("Paris")`,
/// which is satisfied by `"France| Paris, France</s>"` exactly as well as by
/// the clean answer above — a check whose success output is indistinguishable
/// from its failure-to-check output. The artifact was recorded in prose, so
/// the only thing that could ever notice it was a human re-reading the prose.
///
/// The original reason for not asserting was sound and is preserved: pinning
/// today's exact bytes would make an unrelated sampling change look like a
/// regression. But the artifact's SIGNATURE is not its bytes. `|` occurs in
/// this checkpoint's template markers and in nothing a natural answer to this
/// prompt contains, so a `|` in the completion means prompt structure leaked
/// into the output — true regardless of what the model samples.
/// [`leaked_template_marker`] asserts that, and
/// [`the_marker_check_catches_the_recorded_artifact`] holds it born-red
/// against the exact string recorded on 2026-08-26.
#[tokio::test]
#[ignore = "needs the GGUF checkpoint (637 MB); set LIGHTBULB_GGUF"]
async fn a_gguf_is_served_a_coherent_answer() {
    let path = gguf_path().expect(MISSING);

    let (status, v) = serve_the_fixed_prompt(&path).await;
    assert_eq!(status, StatusCode::OK);
    let content = v["choices"][0]["message"]["content"]
        .as_str()
        .expect("response carried no string content");
    eprintln!("completion: {content:?}");

    assert!(
        content.contains("Paris"),
        "recorded defect, downstream of chat-template resolution (see this \
         test's doc comment): the model did not answer the question: {content:?}"
    );
    assert!(
        leaked_template_marker(content).is_none(),
        "a chat-template marker leaked into the completion. `|` belongs to this \
         checkpoint's <|user|>/<|assistant|> markers and to nothing in a natural \
         answer, so prompt structure reached the output. This is the 2026-08-26 \
         \"France|\" artifact, or something shaped like it: {content:?}"
    );
}

/// The artifact's signature, separated from the serving test so it can be
/// checked without a 637 MB checkpoint or a GPU.
///
/// Deliberately looks for `|` rather than for the literal `"France|"`: the
/// defect was prompt structure reaching the completion, and the token that
/// carries that structure is the marker character, not the word that happened
/// to precede it in one recorded run.
fn leaked_template_marker(completion: &str) -> Option<char> {
    completion.chars().find(|c| *c == '|')
}

/// Born-red against the REAL recorded string, not against a string invented to
/// fail. If this check had existed on 2026-08-26 it would have reddened then,
/// and the artifact would not have needed a human re-reading a doc comment to
/// be noticed.
#[test]
fn the_marker_check_catches_the_recorded_artifact() {
    assert_eq!(
        leaked_template_marker("France| Paris, France</s>"),
        Some('|'),
        "the check must fire on the completion measured 2026-08-26"
    );
    assert_eq!(
        leaked_template_marker("The capital of France is Paris.</s>"),
        None,
        "and must NOT fire on the completion measured 2026-09-05, or it is not \
         a detector, it is a permanent refusal"
    );
}
