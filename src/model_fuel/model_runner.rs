// SPDX-License-Identifier: MIT OR Apache-2.0
//! [`ModelRunner`]: spawns the Fuel serving thread. It lives here, not in
//! `engine`, so that `engine` (the job and channel types) never names the
//! backend that serves them.

use anyhow::Result;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, SyncSender};

use super::scheduled_llama_engine::run_fuel_engine;
use crate::engine::model_runner::{
    ControlMsg, ControlSender, EngineOptions, InferenceJob, InferenceRequestSender,
    SharedCacheStats, SharedScheduler, check_dtype,
};

/// Lightweight model runner that owns the Fuel-backed model on a dedicated thread
/// and services incoming inference jobs.
///
/// Supports both SafeTensors (directory) and GGUF (single file) model formats,
/// auto-detected from the model path. The candlelight-backed implementation
/// (`ParallelModelManager`, `run_jobs`) was removed 2026-10-22; see
/// `docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md` for what that cost.
pub struct ModelRunner;

impl ModelRunner {
    /// Start the model runner thread, serving through the Fuel path.
    ///
    /// `dtype` must be unset or `f32`: this path serves f32 activations with
    /// f32 weights by construction. Any other value returns an
    /// [`UnsupportedDtype`](crate::engine::model_runner::UnsupportedDtype) error (nothing is spawned) rather than being
    /// ignored. Silently serving f32 for a "bf16" request would be a lie
    /// about numerics; honouring it needs Fuel's F32-activation x BF16/F16
    /// weight matmul (fuel#489, 0.25.13+), which is not wired here yet.
    ///
    /// `scheduler` is mirrored by `ServingDriver`'s real admission/departure
    /// (`src/model_fuel/scheduled_llama_engine.rs`, `SCHEDULER_METRICS_LIVE`).
    /// `cache_stats` is likewise mirrored now (2026-10-22, board PM task):
    /// `ServingDriver`'s `BlockPrefixIndexFor<SessionId>` records every
    /// admitted prompt's token prefix and detects repeats against it. See
    /// `CACHE_METRICS_LIVE`'s doc comment for exactly what is and is not
    /// real about that.
    ///
    /// Returns the inference-job sender AND a [`ControlSender`] (board PM
    /// task, 2026-10-22): the real `cache_clear` admin endpoint sends
    /// `ControlMsg::ClearPrefixCache` on it, which the serving thread's own
    /// loop (`engine::scheduled_runner::run_scheduled_jobs`) picks up and
    /// acts on -- clearing the live index from the HTTP handler's thread
    /// directly would race the serving thread's own writes to the same
    /// `SharedCacheStats` handle.
    pub fn start(
        model_path: impl Into<PathBuf>,
        max_batch_size: usize,
        context_length: usize,
        dtype: Option<String>,
        max_queue_depth: usize,
        cache_stats: SharedCacheStats,
        scheduler: SharedScheduler,
    ) -> Result<(InferenceRequestSender, ControlSender)> {
        Self::start_with_options(
            model_path,
            max_batch_size,
            context_length,
            dtype,
            max_queue_depth,
            cache_stats,
            scheduler,
            EngineOptions::default(),
        )
    }

    /// [`Self::start`] plus [`EngineOptions`]. `start` is this with the
    /// defaults (every option off), so existing callers are unchanged.
    #[allow(clippy::too_many_arguments)] // `start`'s seven plus `options`
    pub fn start_with_options(
        model_path: impl Into<PathBuf>,
        max_batch_size: usize,
        context_length: usize,
        dtype: Option<String>,
        max_queue_depth: usize,
        cache_stats: SharedCacheStats,
        scheduler: SharedScheduler,
        options: EngineOptions,
    ) -> Result<(InferenceRequestSender, ControlSender)> {
        let (tx, ctrl_tx, _thread) = Self::start_with_handle(
            model_path,
            max_batch_size,
            context_length,
            dtype,
            max_queue_depth,
            cache_stats,
            scheduler,
            options,
        )?;
        Ok((tx, ctrl_tx))
    }

    /// [`Self::start_with_options`] that also returns the serving thread's
    /// [`JoinHandle`](std::thread::JoinHandle), so a caller can wait for the
    /// thread to exit once it has dropped every [`InferenceRequestSender`]
    /// clone (F2 P1: the multi-model registry needs this to unload a model
    /// and know the thread is gone before it re-runs the memory preflight).
    #[allow(clippy::too_many_arguments)] // `start_with_options`'s eight
    pub fn start_with_handle(
        model_path: impl Into<PathBuf>,
        max_batch_size: usize,
        context_length: usize,
        dtype: Option<String>,
        max_queue_depth: usize,
        cache_stats: SharedCacheStats,
        scheduler: SharedScheduler,
        options: EngineOptions,
    ) -> Result<(
        InferenceRequestSender,
        ControlSender,
        std::thread::JoinHandle<()>,
    )> {
        let model_path = model_path.into();
        let (tx, rx): (SyncSender<InferenceJob>, Receiver<InferenceJob>) =
            std::sync::mpsc::sync_channel(max_queue_depth);
        let (ctrl_tx, ctrl_rx) = std::sync::mpsc::channel::<ControlMsg>();

        check_dtype(dtype.as_deref())?;

        let thread = std::thread::spawn(move || {
            // `scheduled_llama_engine::run_fuel_engine` (board item 97) loads
            // the checkpoint — dispatching on `.gguf` vs a SafeTensors
            // directory, same as before — and architecture (Llama vs Qwen3,
            // from `general.architecture`) — then drives it through the
            // batched `FuelSchedulerDriver`/`run_scheduled_jobs` path (the
            // multi-session scheduler). The old serial `FuelEngineModel`/
            // `run_jobs` fallback for multi-EOS checkpoints was deleted once
            // fuel#307 widened `eos_ids` to `Vec<u32>` (PR #122); `run_jobs`
            // itself (the candlelight `ParallelModelManager` path's job loop)
            // was removed entirely 2026-10-22 along with candlelight.
            // GGUF-quantized loading via `fuel::QuantizedLlama3Model::
            // from_gguf` landed 2026-09-24; see `src/model_fuel/
            // loader_gguf.rs` for the loader and
            // `docs/FUEL-PORT-STATUS-2026-09-24.md` §6 for how that was
            // scoped. RE-MEASURED 2026-09-26 against fuel's `main` `580540f`
            // (2026-09-25T22:46Z fuel#244) — fuel's dequant dispatch now
            // wires 14 of 15 `GgmlDType` variants, GGUF's `Q6_K`
            // (`GgmlDType::Q6K`) included. The remaining gaps: `Q8_1` (typed
            // error, GAP-125) and GGUF's IQ/TQ/MXFP4/NVFP4 families, which
            // `GgmlDType` doesn't model at all — per its own doc comment
            // (`fuel-ir/src/quantized.rs:14`), not a GAP number (`GAP-339`/
            // `fuel#247` is a different, unrelated sub-byte hazard; cited
            // wrongly here once and retracted). See
            // `docs/FUEL-CAPABILITY-AUDIT-2026-09-24.md`'s superseded-by
            // note for the full history of this claim.
            println!("Loading Fuel model from {}", model_path.display());
            run_fuel_engine(
                &model_path,
                max_batch_size,
                context_length,
                rx,
                ctrl_rx,
                scheduler,
                cache_stats,
                options,
            );
        });

        Ok((tx, ctrl_tx, thread))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::model_runner::UnsupportedDtype;

    #[test]
    fn start_refuses_a_non_f32_dtype_with_a_typed_error() {
        let stats = std::sync::Arc::new(std::sync::Mutex::new(
            crate::cache::PrefixCacheStats::default(),
        ));
        let sched = std::sync::Arc::new(std::sync::Mutex::new(
            crate::engine::MemoryAwareScheduler::new(Default::default()),
        ));
        // The model path is never touched: the check runs before the thread spawns.
        let err = ModelRunner::start(
            "does-not-exist.gguf",
            1,
            16,
            Some("bf16".into()),
            1,
            stats,
            sched,
        )
        .map(|_| ())
        .unwrap_err();
        let u = err.downcast_ref::<UnsupportedDtype>().expect("typed error");
        assert_eq!(u.requested, "bf16");
    }

    #[test]
    fn dropping_the_senders_ends_the_serving_thread() {
        let stats = std::sync::Arc::new(std::sync::Mutex::new(
            crate::cache::PrefixCacheStats::default(),
        ));
        let sched = std::sync::Arc::new(std::sync::Mutex::new(
            crate::engine::MemoryAwareScheduler::new(Default::default()),
        ));
        // The path does not exist, so the thread takes the load-failure
        // path, which blocks in `drain_with_error` until the senders go:
        // the same wait a loaded model's serving loop does.
        let (tx, ctrl, thread) = ModelRunner::start_with_handle(
            "does-not-exist.gguf",
            1,
            16,
            None,
            1,
            stats,
            sched,
            EngineOptions::default(),
        )
        .expect("spawn");
        // Positive control: while a sender is alive the thread is parked.
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(!thread.is_finished(), "thread exited with senders alive");
        drop(tx);
        drop(ctrl);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !thread.is_finished() {
            assert!(
                std::time::Instant::now() < deadline,
                "thread still running 30 s after the senders dropped"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        thread.join().expect("serving thread panicked");
    }
}
