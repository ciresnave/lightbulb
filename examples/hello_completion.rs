// SPDX-License-Identifier: MIT OR Apache-2.0
//! Hello world: complete one prompt on a local GGUF checkpoint, no server needed.
//!
//! ```text
//! cargo run --release --example hello_completion -- path/to/model.gguf "Once upon a time"
//! ```
//!
//! Prints the model's continuation (greedy, at most 32 tokens). The checkpoint must be a Llama-family or Qwen3 GGUF.

use lightbulb::engine::model_runner::{EngineOptions, InferenceJob, ModelRunner, ResponseMode};
use lightbulb::engine::{
    MemoryAwareScheduler, Priority, memory_aware_scheduler::MemoryAwareConfig,
};
use std::sync::{Arc, Mutex};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let model = args
        .next()
        .expect("usage: hello_completion <model.gguf> [prompt]");
    let prompt = args.next().unwrap_or_else(|| "Once upon a time".into());

    let scheduler = Arc::new(Mutex::new(MemoryAwareScheduler::new(
        MemoryAwareConfig::default(),
    )));
    let stats = Arc::new(Mutex::new(lightbulb::cache::PrefixCacheStats::default()));
    let (tx, _ctrl) = ModelRunner::start_with_options(
        &model,
        1,
        512,
        Some("f32".into()),
        4,
        stats,
        scheduler,
        EngineOptions::default(),
    )?;

    let (reply, done) = tokio::sync::oneshot::channel();
    tx.send(InferenceJob {
        id: "hello".into(),
        prompt,
        max_new_tokens: 32,
        temperature: 0.0,
        seed: None,
        extras: Default::default(),
        add_special_tokens: true,
        priority: Priority::Normal,
        response_mode: ResponseMode::Complete(reply),
    })?;
    println!("{}", done.blocking_recv()??.text);
    Ok(())
}
