// SPDX-License-Identifier: MIT OR Apache-2.0
use anyhow::Result;
use std::sync::mpsc::{Receiver, SyncSender};
use tokio::sync::{mpsc as async_mpsc, oneshot};

use crate::engine::{Request, RequestContext};

/// Why generation stopped, in OpenAI's vocabulary.
///
/// OpenAI also defines `content_filter`; nothing in Lightbulb produces it,
/// and an enum carrying a variant no code can construct is worse than one
/// that grows when a producer appears. `ToolCalls` is the one exception,
/// added together with its producer: `api::openai::chat::extract_tool_calls`
/// parsing Lightbulb's own injected `<tool_call>` tag out of the complete
/// generated text (see `docs/TOOL-CALLING-DESIGN-2026-09-25.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model emitted an end-of-sequence token.
    Stop,
    /// `max_new_tokens` was reached with no EOS. Continuing is meaningful,
    /// which is why a client needs to be able to tell this from `Stop`.
    Length,
    /// The response carries one or more `tool_calls` instead of (or ahead
    /// of) a normal answer. Set by the handler after parsing generated
    /// text, never by the runner: the runner has no notion of `tools`.
    ToolCalls,
}

impl FinishReason {
    /// The string used for `finish_reason` in OpenAI-style responses.
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::ToolCalls => "tool_calls",
        }
    }
}

/// Everything a completion response needs, reported by the runner rather than
/// guessed by the handler.
#[derive(Debug)]
pub struct CompletionResult {
    /// The generated text.
    pub text: String,
    /// Number of tokens in the prompt.
    pub prompt_tokens: usize,
    /// Number of tokens generated.
    pub completion_tokens: usize,
    /// Why generation stopped.
    pub finish_reason: FinishReason,
    /// One entry per generated token when the request asked for `logprobs`, else empty.
    pub logprobs: Vec<TokenLogprob>,
    /// One entry per prompt token when the request asked for them (`SamplingExtras::prompt_logprobs`), else empty.
    pub prompt_logprobs: Vec<PromptTokenLogprob>,
}

/// One prompt token's log-probability given the tokens before it. Fuel scores only the prompt's own token, so there
/// is no list of alternatives.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptTokenLogprob {
    /// The token, decoded on its own (a special token such as BOS shows as its text).
    pub token: String,
    /// Bytes this token adds to the prompt text with special tokens skipped (`0` for BOS and for a token that only
    /// begins a multi-byte character).
    pub text_len: usize,
    /// `None` for the first token (nothing precedes it) and for a token whose KV was reused from another session's
    /// prefix, which was never scored here.
    pub logprob: Option<f32>,
}

/// One generated token's log-probability under the model's own distribution (before temperature, filters and
/// penalties), with the `top` most probable alternatives, most probable first.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprob {
    /// The token, decoded on its own.
    pub token: String,
    /// Bytes this token adds to the decoded generated text (`0` for a token that only begins a multi-byte
    /// character, which the token completing it accounts for): `token` is decoded on its own and cannot say.
    pub text_len: usize,
    /// The generated token's log-probability.
    pub logprob: f32,
    /// The most probable tokens at this position with their log-probabilities.
    pub top: Vec<(String, f32)>,
}

/// One item on the streaming channel.
///
/// `Done` carries ONLY the finish reason. Adding `completion_tokens` for
/// symmetry with `CompletionResult` is deliberately rejected: OpenAI omits
/// `usage` from stream chunks, so nothing would consume it, and a field that
/// exists because it looked symmetrical is one the next reader has to work out
/// is unused.
#[derive(Debug)]
pub enum StreamItem {
    /// The log-probability entry of the token the NEXT `Token` item carries, sent first and only for a request
    /// that asked for logprobs (`SamplingExtras::logprobs`); a consumer that did not ask never sees one.
    Logprob(TokenLogprob),
    /// The next piece of generated text.
    Token(String),
    /// `prompt_tokens`/`completion_tokens` are the runner's own counts, the
    /// same ones a complete-mode reply reports, so a streaming client can
    /// be given `usage` (`stream_options.include_usage`).
    Done {
        /// Why generation stopped.
        finish_reason: FinishReason,
        /// Number of tokens in the prompt.
        prompt_tokens: usize,
        /// Number of tokens generated.
        completion_tokens: usize,
    },
}

/// Classify how a finished request ended.
///
/// Reads `ctx.stopped_on_eos` rather than `ctx.state`, because
/// `RequestState::Completed` cannot answer this question: every backend
/// completes a request on `is_eos || tokens_generated >= max_new_tokens`
/// (EOS-only completion would leave an ordinary budget-exhausted request
/// stuck in `Decoding` forever, leaking its KV cache), so by the time a
/// request reaches `Completed` the two exits are already indistinguishable
/// from `state` alone. `stopped_on_eos` is recorded by the backend at the
/// point where it still knows which condition fired, so there is no
/// ordering trap here to get wrong — unlike the old `state`-based version,
/// which had to check `Completed` before the token count precisely because
/// EOS landing on the final allowed token satisfies both at once.
///
/// A free function over `RequestContext` rather than a method, so it is
/// unit-testable without a model, a checkpoint, or a runner thread.
pub fn finish_reason_for(ctx: &RequestContext) -> FinishReason {
    if ctx.stopped_on_eos {
        FinishReason::Stop
    } else {
        FinishReason::Length
    }
}

/// Response mode for inference jobs
#[derive(Debug)]
pub enum ResponseMode {
    /// Complete response - send final text when done
    Complete(oneshot::Sender<anyhow::Result<CompletionResult>>),
    /// Streaming response - send tokens as they are generated
    Streaming(async_mpsc::UnboundedSender<Result<StreamItem>>),
}

/// Per-request sampling controls beyond `temperature` and `seed` (OpenAI `top_p`, `presence_penalty`,
/// `frequency_penalty`). `Default` is "none of them": the plain temperature/greedy path, byte-for-byte what a
/// request without these fields always got. It owns the `logit_bias` list, so it is `Clone` and not `Copy`.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingExtras {
    /// Nucleus mass in `(0, 1]`; `None` (or 1.0, normalised by the API layer) keeps the whole distribution.
    pub top_p: Option<f32>,
    /// Subtracted once from the logit of a token already in the history.
    pub presence_penalty: f32,
    /// Subtracted per occurrence of a token in the history.
    pub frequency_penalty: f32,
    /// Keep only the `k` most probable tokens (`>= 1`); `None` keeps all.
    pub top_k: Option<usize>,
    /// Minimum probability relative to the top token, in `(0, 1]`; `None` is off.
    pub min_p: Option<f32>,
    /// Multiplicative penalty on seen tokens; `1.0` is off (so `Default` cannot be derived).
    pub repetition_penalty: f32,
    /// Record each generated token's logprob and its `n` best alternatives (`Some(0)`: the chosen token only).
    pub logprobs: Option<usize>,
    /// Also score every prompt token (OpenAI completions `echo` with `logprobs`): the result carries one
    /// `PromptTokenLogprob` per prompt token. Fuel computes it during the prefill.
    pub prompt_logprobs: bool,
    /// OpenAI `logit_bias`: `(token id, bias)` pairs added to those tokens' logits before sampling. The API layer
    /// has checked the range `[-100, 100]`; the serving driver refuses an id outside the vocabulary at admission.
    pub logit_bias: Vec<(u32, f32)>,
}

impl Default for SamplingExtras {
    fn default() -> Self {
        Self {
            top_p: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            top_k: None,
            min_p: None,
            repetition_penalty: 1.0,
            logprobs: None,
            prompt_logprobs: false,
            logit_bias: Vec::new(),
        }
    }
}

impl SamplingExtras {
    /// True when no extra control is set, so the driver can take the plain path.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// The scheduler refused a request that can never be admitted (a `logit_bias` id outside the vocabulary, an empty
/// prompt, a zero budget). The API answers 400 on the non-streaming paths; a stream has already sent its headers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionRejected(pub String);

impl std::fmt::Display for AdmissionRejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AdmissionRejected {}

/// Job submitted to the model runner thread
pub struct InferenceJob {
    /// The request's identifier.
    pub id: String,
    /// The prompt text to prefill, with any chat template already applied.
    pub prompt: String,
    /// The most tokens to generate.
    pub max_new_tokens: usize,
    /// Sampling temperature; `0` or less is greedy.
    pub temperature: f64,
    /// Per-request sampling seed (OpenAI `seed`). `Some` makes a temperature > 0 request reproducible: the
    /// same seed, prompt and sampling settings give the same tokens on the same build and device. `None` takes
    /// the driver's own per-admission counter. Ignored at `temperature <= 0` (greedy has no randomness).
    pub seed: Option<u64>,
    /// `top_p` and the presence/frequency penalties; `Default` leaves them all off.
    pub extras: SamplingExtras,
    /// Whether the backend must ask its tokenizer to add special tokens when
    /// prefilling `prompt`.
    ///
    /// Deliberately **not** `#[serde(default)]`-shaped or `Option`: every
    /// construction site must state it, because the right answer depends on
    /// something only the prompt's builder knows — whether a chat template was
    /// applied. See [`crate::engine::RequestContext::add_special_tokens`] for
    /// what goes wrong when a templated prompt gets `true`.
    ///
    /// `true` for a raw prompt (`/v1/completions`, and the legacy
    /// `role: content` join used when no tier resolved a template); `false` for
    /// a prompt that came out of `ResolvedTemplate::render` — which now
    /// includes every contract-executor attempt.
    pub add_special_tokens: bool,
    /// M4 slice 5.4c (Option B): the priority this job was submitted with,
    /// read from the `X-Lightbulb-Priority` HTTP header (never the OpenAI-
    /// compatible JSON body -- see `docs/API-EXTENSIONS.md`), defaulting to
    /// `Priority::Normal` when the header is absent or unparseable.
    /// Reaches the shared scheduler via `admit_pending`'s
    /// `submit_priority_request` call, not `submit_request` (which always
    /// submits `Normal` regardless of what is passed to it).
    pub priority: crate::engine::Priority,
    /// Response mode (complete or streaming)
    pub response_mode: ResponseMode,
}

/// Sender type used by API handlers to enqueue inference jobs.
///
/// `SyncSender`, not the unbounded `Sender` — the channel `ModelRunner::start`
/// creates has a fixed capacity, and a caller that wants to enqueue without
/// blocking the async request-handling task uses `try_send`, which returns
/// [`std::sync::mpsc::TrySendError::Full`] once that capacity is reached
/// rather than queuing without bound.
pub type InferenceRequestSender = SyncSender<InferenceJob>;

/// An out-of-band command to the serving thread's `run_scheduled_jobs` loop —
/// separate from `InferenceJob` because these are administrative, not
/// inference work, and must reach the loop even while it is idle (see
/// `engine::scheduled_runner::run_scheduled_jobs`'s control-channel poll).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlMsg {
    /// Clear the real prefix-match index (`src/model_fuel/policies.rs`'s
    /// `BlockPrefixIndexFor`, wired into `ServingDriver`, #205) and zero
    /// `SharedCacheStats` -- the `cache_clear` admin endpoint's real
    /// implementation, board PM task 2026-10-22.
    ClearPrefixCache,
}

/// Unbounded on purpose, unlike [`InferenceRequestSender`]: control messages
/// are rare, administrative, and must never block the caller on backpressure
/// the way an inference job legitimately can.
pub type ControlSender = std::sync::mpsc::Sender<ControlMsg>;

/// Shared, cross-thread-readable snapshot of the prefix cache's stats — the
/// `cache_stats` admin endpoint's data source (board item M4 slice 1).
///
/// GAP since candlelight's removal (2026-10-22): the candlelight path's
/// `run_jobs` was the only writer; `ModelRunner::start`'s Fuel implementation
/// accepts this parameter for signature compatibility and never writes it,
/// so the admin endpoint now always reads the zero value it was constructed
/// with. See `docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md`.
pub type SharedCacheStats = std::sync::Arc<std::sync::Mutex<crate::cache::PrefixCacheStats>>;

/// Shared, lockable handle on the admission scheduler (M4 slice 5.4a).
///
/// Mirrored again (2026-10-22) by Fuel's own `ServingDriver` in
/// `src/model_fuel/scheduled_llama_engine.rs` -- the candlelight path's
/// `run_jobs` was the original writer (slices 5.4a/5.4b/5.4c) before #195
/// deleted it; this is a rebuild against the live Fuel path, not a
/// restoration of the deleted code. See `SCHEDULER_METRICS_LIVE` below.
pub type SharedScheduler = std::sync::Arc<std::sync::Mutex<crate::engine::MemoryAwareScheduler>>;

/// Whether the active serving engine actually mirrors real admission/
/// departure into `SharedScheduler` (board PM ruling, 2026-10-22, flipped
/// 2026-10-22 once Fuel 0.20.71 published; see
/// `src/model_fuel/scheduled_llama_engine.rs`'s `ServingDriver::
/// mirror_admission`/`mirror_departure`). The `scheduler_stats`/
/// `scheduler_queue` admin endpoints gate on this, not on the handle's own
/// zero value -- the exact defect the split from the old combined
/// `SCHEDULER_AND_CACHE_METRICS_LIVE` constant exists to keep preventing,
/// now that the two backends genuinely differ (see `CACHE_METRICS_LIVE`
/// below for why they aren't one flag anymore).
pub const SCHEDULER_METRICS_LIVE: bool = true;

/// Whether the active serving engine actually writes into `SharedCacheStats`
/// (board PM ruling, 2026-10-22; flipped 2026-10-22, board PM task, once
/// `ServingDriver` started recording real prefix detection). `hits`/
/// `misses`/`insertions`/`entries`/`evictions` are real:
/// `BlockPrefixIndexFor<SessionId>` (`src/model_fuel/scheduled_llama_engine.rs`)
/// chain-hashes every admitted prompt and looks each new one up against it
/// before recording it, exactly the algorithm `src/model_fuel/policies.rs`'s
/// `BlockPrefixIndex` already proved correct for Fuel's block-pool
/// `SessionHandle`, generalized off that type so this scheduler-level use
/// (no live `KvBlockPool` session to key by) can share it.
///
/// **This is detection only, not exploitation.** A detected hit is NOT
/// spliced into the donor's KV blocks and does NOT skip prefill. The
/// currently-wired `fuel_inference::multi_session::PagedSessionScheduler`
/// (as of the paged-scheduler port, 2026-10-23) DOES expose a splice
/// concept (`add_session_sharing_prefix`/`register_prefix`) — wiring a
/// detected hit into an actual splice is a separate, not-yet-done step, not
/// a scheduler-capability gap any more. `CacheStatsResponse` never surfaces a
/// "tokens saved" figure, so nothing here claims one — reporting a real hit
/// rate without a real compute saving is an honest "we see the repeat but
/// don't yet act on it," not the "never-written zero/fabricated non-zero
/// passed off as a real reading" defect this flag's history already fixed
/// twice.
pub const CACHE_METRICS_LIVE: bool = true;

/// Live count of inference jobs currently enqueued or in flight — the
/// `/metrics` endpoint's queue-depth gauge (Phase 4 observability). Plain
/// `Arc<AtomicUsize>` rather than threading a counter through the channel
/// itself: `std::sync::mpsc::sync_channel`'s `SyncSender`/`Receiver` expose
/// no `len()` at all, so there is nothing to read off the channel directly.
pub type SharedQueueDepth = std::sync::Arc<std::sync::atomic::AtomicUsize>;

/// RAII handle on one job's lifetime in `SharedQueueDepth`: increments on
/// construction, decrements on drop, covering every exit path (a completed
/// job, a job whose client disconnected, a job that errored, a job whose
/// `try_send` never actually reached the channel) without each call site
/// having to remember to decrement on its own way out.
pub struct QueueDepthGuard(SharedQueueDepth);

impl QueueDepthGuard {
    /// Count one more job in `counter` until the guard is dropped.
    pub fn new(counter: SharedQueueDepth) -> Self {
        counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self(counter)
    }
}

impl Drop for QueueDepthGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Returned by an enqueue attempt that found the inference queue at capacity.
///
/// A distinct type, rather than a bare `anyhow!(...)`, so a handler can tell
/// "the server is temporarily busy" (HTTP 503, safe to retry) apart from
/// every other enqueue failure (e.g. the runner thread died — HTTP 500,
/// retrying the identical request will fail identically forever) without
/// matching on the error's rendered text.
#[derive(Debug)]
pub struct QueueFullError;

impl std::fmt::Display for QueueFullError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "inference queue is full; try again shortly")
    }
}

impl std::error::Error for QueueFullError {}

/// Returned when an enqueued job's response didn't arrive within
/// `ApiConfig::request_timeout_ms`. A distinct type, same reasoning as
/// [`QueueFullError`]: a handler maps this to HTTP 504 (the request may
/// still be running server-side when the client gives up on it; retrying
/// is not obviously safe the way a 503 retry is) rather than folding it
/// into the generic 500 every other failure gets.
#[derive(Debug)]
pub struct RequestTimeoutError;

impl std::fmt::Display for RequestTimeoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "inference request timed out")
    }
}

impl std::error::Error for RequestTimeoutError {}

/// What the job loop needs from a model, and nothing more.
///
/// **Deliberately tensor-free.** No Fuel or candlelight type appears here, which
/// is what keeps `engine/` free of the tensor layer — the property the port
/// design names as the actual differentiator worth protecting.
///
/// Already batch-shaped, so adding real batching changes the job-draining loop
/// and the implementations, not this trait.

/// Engine behaviours for `ModelRunner::start_with_options`. Prefix sharing
/// defaults to ON and every other field to off/0; `ModelRunner::start` uses
/// the defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineOptions {
    /// Splice a live donor's KV blocks into a new request that shares a
    /// block-aligned prompt prefix with it, instead of prefilling the prefix
    /// again (ROADMAP research-track item 1, slice 3). Default `true`; hit
    /// DETECTION (`cache_stats`) runs either way.
    pub prefix_sharing: bool,
    /// Blocks of KV that finished prompts' prefixes may keep pinned for later requests (needs `prefix_sharing`;
    /// 0 = off). Bounded and LRU; evicted first when a live request needs the space.
    pub prefix_retention_blocks: usize,
    /// Proceed with a load the serving device says cannot fit, instead of
    /// refusing it. Without this, a GPU `WontFit` refuses (VRAM is a hard
    /// limit) and a CPU `WontFit` only warns (free RAM is soft: page cache,
    /// swap, mmap'd weights). See `model_fuel::preflight`.
    pub allow_oversize_model: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            prefix_sharing: true,
            prefix_retention_blocks: 0,
            allow_oversize_model: false,
        }
    }
}

/// `dtype` asked of `ModelRunner::start` that the Fuel serving path cannot
/// honour. Returned (wrapped in `anyhow`) instead of silently serving f32
/// (CireSnave, 2026-10-24: "dtype selection should not be ignored"); recover
/// it with `err.downcast_ref::<UnsupportedDtype>()`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "dtype {requested:?} is not supported by the Fuel serving path, which runs f32      activations with f32 weights; accepted: \"f32\" (or unset). BF16 weights are served by      starting the server with LIGHTBULB_SERVING_PRECISION=bf16 (SafeTensors directories only); a per-request dtype      is not wired, and F16 weights and BF16/F16 activations are not supported"
)]
pub struct UnsupportedDtype {
    /// The string the caller passed, verbatim.
    pub requested: String,
}

/// `Ok` for the one combination served today: unset or `f32` (case-insensitive,
/// also `float32`/`fp32`). Anything else is an [`UnsupportedDtype`].
pub(crate) fn check_dtype(dtype: Option<&str>) -> Result<(), UnsupportedDtype> {
    match dtype {
        None => Ok(()),
        Some(d) if matches!(d.to_ascii_lowercase().as_str(), "f32" | "float32" | "fp32") => Ok(()),
        Some(d) => Err(UnsupportedDtype {
            requested: d.to_string(),
        }),
    }
}

/// Answer every queued job with an error, then exit.
///
/// Shared by `ModelRunner::start`'s own load-failure path and
/// `scheduled_llama_engine::run_fuel_engine`'s: a load failure must not leave
/// clients blocked on a channel that will never produce.
pub(crate) fn drain_with_error(rx: Receiver<InferenceJob>, msg: &str) {
    while let Ok(job) = rx.recv() {
        match job.response_mode {
            ResponseMode::Complete(resp_tx) => {
                let _ = resp_tx.send(Err(anyhow::anyhow!("{}", msg)));
            }
            ResponseMode::Streaming(stream_tx) => {
                let _ = stream_tx.send(Err(anyhow::anyhow!("{}", msg)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Request, RequestContext};

    #[test]
    fn check_dtype_accepts_unset_and_f32_spellings() {
        for ok in [
            None,
            Some("f32"),
            Some("F32"),
            Some("float32"),
            Some("fp32"),
        ] {
            assert_eq!(check_dtype(ok), Ok(()), "{ok:?}");
        }
    }

    #[test]
    fn check_dtype_rejects_everything_else_naming_the_request() {
        for bad in ["bf16", "f16", "f64", "q4_0", "", "auto"] {
            let e = check_dtype(Some(bad)).unwrap_err();
            assert_eq!(e.requested, bad);
            assert!(e.to_string().contains(&format!("{bad:?}")), "{e}");
        }
    }

    #[test]
    fn queue_depth_guard_increments_on_construction_and_decrements_on_drop() {
        let counter: SharedQueueDepth = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let guard = QueueDepthGuard::new(counter.clone());
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 1);

        drop(guard);
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    /// Two overlapping jobs must both be counted -- not just that a single
    /// guard's own increment/decrement is paired correctly.
    #[test]
    fn queue_depth_guard_counts_multiple_overlapping_jobs() {
        let counter: SharedQueueDepth = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let first = QueueDepthGuard::new(counter.clone());
        let second = QueueDepthGuard::new(counter.clone());
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 2);

        drop(first);
        assert_eq!(
            counter.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "dropping one of two overlapping jobs must leave the other counted"
        );

        drop(second);
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    fn ctx_with(max_new: usize, generated: usize, stopped_on_eos: bool) -> RequestContext {
        let mut c = RequestContext::new(Request {
            id: "t".to_string(),
            prompt: "p".to_string(),
            max_new_tokens: max_new,
        });
        c.start_decoding();
        for _ in 0..generated {
            c.record_token();
        }
        c.stopped_on_eos = stopped_on_eos;
        c.complete();
        c
    }

    /// Hitting the cap without EOS must report Length. This is the original
    /// defect: both backends call `ctx.complete()` on `tokens_generated >=
    /// max_new_tokens` alone — EOS-only completion would leak a KV-cache
    /// session on every ordinary budget-exhausted request — so `state`
    /// becomes `Completed` here too, exactly like the EOS case. Only
    /// `stopped_on_eos` (false here) tells them apart; a `finish_reason_for`
    /// that read `state` instead would report `Stop` and fail this test.
    #[test]
    fn hitting_the_cap_without_eos_is_length() {
        let c = ctx_with(8, 8, false);
        assert_eq!(finish_reason_for(&c), FinishReason::Length);
    }

    /// EOS must report Stop. Guards the inverse error — an implementation that
    /// hardcoded Length would pass the test above and fail this one.
    ///
    /// **The old ordering trap dissolved rather than moving, which is why
    /// there is no separate "EOS on the final allowed token" case here.** A
    /// state-based classifier had to check `Completed` before the token count,
    /// because an EOS landing on the last allowed token satisfies both at
    /// once; get the order wrong and that generation reports Length.
    /// `finish_reason_for` reads exactly one field, so `ctx_with(8, 8, true)`
    /// and `ctx_with(8, 3, true)` differ only in fields it never looks at —
    /// the same test twice. The `tokens_generated == max_new_tokens && EOS`
    /// case is therefore covered by this one, not by omission.
    ///
    /// What this canNOT cover: `stopped_on_eos` is assigned directly above,
    /// the way a backend assigns it, so nothing here exercises a producer.
    /// `tests/api_result_metadata.rs::eos_terminated_generation_reports_stop`
    /// is what catches a backend that stops setting the flag.
    #[test]
    fn completing_before_the_cap_is_stop() {
        let c = ctx_with(8, 3, true);
        assert_eq!(finish_reason_for(&c), FinishReason::Stop);
    }
}
