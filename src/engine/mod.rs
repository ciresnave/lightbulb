// SPDX-License-Identifier: MIT OR Apache-2.0
//! Inference Engine Components
//!
//! This module contains the core scheduling and execution infrastructure
//! for continuous batching and request management.

/// Chooses context providers for a query from its analysis and their past performance.
pub mod adaptive_selection;
pub mod consistency_checking;
/// Text-level strategies for shrinking context while keeping the important parts.
pub mod context_compression;
/// Context providers that add material to a prompt, and the manager that runs them.
pub mod context_injection;
/// Multi-turn conversation storage with search, token budgeting and summarization.
pub mod conversation_history;
pub mod decomposition;
mod decomposition_branching;
pub mod eos_monitor;
pub mod eviction;
pub mod knowledge_base;
pub mod memory_aware_scheduler;
/// Routes requests using metadata derived from the query.
pub mod metadata_scheduling;
pub mod mixed_precision;
/// The interface between the scheduler and a model that generates tokens.
pub mod model_runner;
pub mod moe_router;
pub mod performance_optimization;
pub mod production_providers;
pub mod query_analysis;
pub mod reasoning_controls;
/// Composable retrieval strategies and the pipeline that chains them.
pub mod relevance_search;
pub(crate) mod scheduled_runner;
pub mod slot_pool;
pub mod speculative;
pub mod state_persistence;
/// Context that providers push while generation is in progress.
pub mod streaming_context;

mod exports_context;
mod exports_runtime;
pub use exports_context::*;
pub use exports_runtime::*;

// Legacy types for backward compatibility (will be migrated to SlotPool)
use anyhow::Result;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::Arc;

/// Legacy Request type (to be replaced by SlotPoolRequest)
#[derive(Debug, Clone)]
pub struct Request {
    /// Caller-chosen request identifier.
    pub id: String,
    /// The prompt text.
    pub prompt: String,
    /// Most tokens to generate.
    pub max_new_tokens: usize,
}

/// Legacy RequestState enum
#[derive(Debug, Clone)]
pub enum RequestState {
    /// Waiting to be scheduled.
    Pending,
    /// Generating tokens.
    Decoding,
    /// Finished.
    Completed,
}

impl PartialEq for RequestState {
    fn eq(&self, other: &Self) -> bool {
        // Compare variant discriminants only (ignore data fields)
        std::mem::discriminant(self) == std::mem::discriminant(other)
    }
}

impl Eq for RequestState {}

/// Legacy RequestContext (to be replaced by SlotPool's internal state)
#[derive(Debug, Clone)]
pub struct RequestContext {
    /// The request being served.
    pub request: Request,
    /// Where the request is in its lifecycle.
    pub state: RequestState,
    /// Tokens generated so far.
    pub tokens_generated: usize,
    /// Current sequence position; advances with each recorded token.
    pub position: usize,
    /// Cache slot assigned to the request, if any.
    pub cache_index: Option<usize>,
    /// Ids of the generated tokens.
    pub generated_tokens: Vec<u32>,
    /// Sampling temperature carried from the originating `InferenceJob`.
    /// `0.0` means greedy. Defaults to `0.0` so existing constructors are
    /// unchanged and deterministic.
    pub temperature: f64,
    /// How many tokens the model's own tokenizer produced for the prompt.
    ///
    /// Set by whichever backend tokenized during prefill. Defaults to 0 so
    /// existing constructors are unchanged; a handler must not substitute its
    /// own tokenizer, which is how this number drifts from what the model saw.
    pub prompt_tokens: usize,
    /// Whether the model emitted EOS, as opposed to generation hitting
    /// `max_new_tokens`.
    ///
    /// `RequestState::Completed` cannot carry this: both backends complete on
    /// `is_eos || tokens_generated >= max_new_tokens`, because EOS-only
    /// completion leaves an ordinary request in `Decoding` forever and leaks
    /// its KV cache. So the distinction is recorded here, at the point where
    /// it is known, rather than reconstructed later from state that has
    /// already merged the two cases.
    pub stopped_on_eos: bool,
    /// What to pass the tokenizer's `add_special_tokens` when prefilling this
    /// request's prompt.
    ///
    /// **Not a tuning knob — it is a property of the prompt.** A prompt
    /// rendered through a chat template already contains the checkpoint's BOS,
    /// because real templates interpolate `bos_token` into the text — Llama-3,
    /// Mistral and Gemma open with it, Llama-2 emits it once per user turn
    /// inside its loop; a tokenizer whose `post_processor` is
    /// `TemplateProcessing` then prepends BOS again, and the model receives
    /// `128000, 128000, 128006, …`, a pair it never saw in training. The render
    /// succeeds and nothing is logged, so this is exactly the silent-wrong-
    /// prompt class `api/chat_template.rs` exists to remove. HuggingFace
    /// tokenizes `apply_chat_template` output with `add_special_tokens=False`
    /// for the same reason.
    ///
    /// Defaults to `true`, which is right for every prompt that is NOT
    /// templated — the legacy `role: content` join and `/v1/completions`'s raw
    /// text both need the tokenizer to supply BOS. `run_jobs` overwrites it
    /// from the `InferenceJob`, which got it from the handler that built the
    /// prompt and therefore knows.
    pub add_special_tokens: bool,
}

impl RequestContext {
    /// Creates a pending context for `request`.
    pub fn new(request: Request) -> Self {
        Self {
            request,
            state: RequestState::Pending,
            tokens_generated: 0,
            position: 0,
            cache_index: None,
            generated_tokens: Vec::new(),
            temperature: 0.0,
            prompt_tokens: 0,
            stopped_on_eos: false,
            add_special_tokens: true,
        }
    }

    /// Sampling temperature for this request; `0.0` means greedy.
    pub fn request_temperature(&self) -> f64 {
        self.temperature
    }

    /// Records the cache slot assigned to the request.
    pub fn assign_cache_index(&mut self, index: usize) {
        self.cache_index = Some(index);
    }

    /// Moves the request to [`RequestState::Decoding`].
    pub fn start_decoding(&mut self) {
        self.state = RequestState::Decoding;
    }

    /// Counts one generated token and advances the position.
    pub fn record_token(&mut self) {
        self.tokens_generated += 1;
        self.position += 1;
    }

    /// Moves the request to [`RequestState::Completed`].
    pub fn complete(&mut self) {
        self.state = RequestState::Completed;
    }

    /// True while the request is decoding and under its `max_new_tokens`.
    pub fn should_continue(&self) -> bool {
        matches!(self.state, RequestState::Decoding)
            && self.tokens_generated < self.request.max_new_tokens
    }
}

/// Legacy RequestQueue
#[derive(Clone)]
pub struct RequestQueue {
    pending: Arc<Mutex<VecDeque<RequestContext>>>,
}

impl RequestQueue {
    /// Creates an empty queue.
    pub fn new() -> Self {
        Self {
            pending: Arc::new(Mutex::new(VecDeque::new())),
        }
    }

    /// Appends a request and returns its id. The current implementation never returns an error.
    pub fn submit(&self, req: Request) -> Result<String> {
        let id = req.id.clone();
        let ctx = RequestContext::new(req);
        self.pending.lock().push_back(ctx);
        Ok(id)
    }

    /// Removes and returns the oldest pending request.
    pub fn pop(&self) -> Option<RequestContext> {
        self.pending.lock().pop_front()
    }

    /// Number of pending requests.
    pub fn len(&self) -> usize {
        self.pending.lock().len()
    }

    /// True when nothing is pending.
    pub fn is_empty(&self) -> bool {
        self.pending.lock().is_empty()
    }
}

impl Default for RequestQueue {
    fn default() -> Self {
        Self::new()
    }
}

/// Legacy BatchConfig
#[derive(Debug, Clone, Copy)]
pub struct BatchConfig {
    /// Most requests in one batch.
    pub max_batch_size: usize,
    /// Cap on the sum of `max_new_tokens` across a batch.
    pub max_batch_tokens: usize,
}

impl BatchConfig {
    /// Creates a configuration from the two caps.
    pub fn new(max_batch_size: usize, max_batch_tokens: usize) -> Self {
        Self {
            max_batch_size,
            max_batch_tokens,
        }
    }
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 8,
            max_batch_tokens: 2048,
        }
    }
}

/// Legacy BatchAssembler
pub struct BatchAssembler {
    config: BatchConfig,
}

impl BatchAssembler {
    /// Creates an assembler that applies `config`.
    pub fn new(config: BatchConfig) -> Self {
        Self { config }
    }

    /// Takes requests from the front of `queue` until a cap is reached. A request that would exceed
    /// the token cap ends the batch and is resubmitted at the back of the queue.
    pub fn assemble_batch(&self, queue: &RequestQueue) -> Vec<RequestContext> {
        let mut batch = Vec::new();
        let mut total_tokens = 0;
        let mut overflow = Vec::new();

        while batch.len() < self.config.max_batch_size {
            let ctx = match queue.pop() {
                Some(ctx) => ctx,
                None => break,
            };

            let request_tokens = ctx.request.max_new_tokens;

            if total_tokens + request_tokens > self.config.max_batch_tokens {
                overflow.push(ctx);
                break;
            }

            total_tokens += request_tokens;
            batch.push(ctx);
        }

        for ctx in overflow {
            let req = ctx.request;
            let _ = queue.submit(req);
        }

        batch
    }
}

// `ParallelCacheBuilder`/`ParallelKvCache`/`IndicesAndMask` removed 2026-10-22
// (candlelight removal) -- see docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md.
