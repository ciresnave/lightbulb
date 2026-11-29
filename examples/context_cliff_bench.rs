// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP context-cliff row: does repeatedly loading and unloading one model on CUDA make decoding slower?
//!
//! Hypothesis (Fuel, UNTESTED): baracuda's cuBLAS handle pool has 8 slots keyed by CUDA context; after 8 DISTINCT contexts
//! every further context takes a transient create/destroy path. Every `fuel_cuda_backend::CudaDevice::new` is a new
//! context, and Lightbulb opens TWO per chat-model load (the loader's device and the serving driver's), plus the
//! startup probes. So the contexts-ever-opened count passes 8 after a few load/unload cycles of ONE model.
//!
//! This harness loads the model, serves the SAME greedy prompt a few times, drops the runner (the unload), and repeats for
//! `LB_CYCLES` cycles. Per cycle it prints the contexts opened so far (`device::cuda_devices_opened`, Lightbulb's own
//! counter) and the median TTFT and decode tok/s of the repeats. The NUMBER is how those two move with the context
//! count; if they do not move, the cliff is a hypothesis that died, and the output must be read that way.
//!
//! NOT measured by this harness: baracuda's own pool occupancy (it prints "not exposed" until baracuda offers a read-only
//! call. The unload is dropping the runner's sender and JOINING the engine thread (`ModelRunner::start_with_handle`), so a
//! cycle only begins after the previous engine thread has exited; `LB_UNLOAD_WAIT_S` (default 0) adds a settle wait after
//! the join. What the join proves is that the thread is gone, not that the driver has returned the context's memory.
//!
//! GPU use goes through the machine-wide lock; compile OUTSIDE it, run under it, and keep the run bounded:
//!
//! ```text
//! cargo build --release --example context_cliff_bench --features fuel-cuda
//! LB_GGUF=C:/Models/gguf-corpus/quants/SmolLM2-135M-Instruct-Q8_0.gguf LIGHTBULB_DEVICE=cuda:0 \
//!   pwsh C:/Projects/tools/gpu-run/gpu-run.ps1 -Project lightbulb -- <path>/context_cliff_bench.exe
//! ```
//!
//! Knobs (env): `LB_GGUF` (required), `LB_CYCLES` (6), `LB_REPEATS` (3 timed requests per cycle), `LB_MAX_NEW` (48),
//! `LB_PROMPT_PARAS` (2), `LB_CTX` (512), `LB_UNLOAD_WAIT_S` (0). A device that is not CUDA makes the run say so and stop:
//! the CPU has no contexts to count.

use lightbulb::engine::model_runner::{
    EngineOptions, InferenceJob, ModelRunner, ResponseMode, StreamItem,
};
use lightbulb::engine::{
    MemoryAwareScheduler, Priority, memory_aware_scheduler::MemoryAwareConfig,
};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

type Sender = lightbulb::engine::model_runner::InferenceRequestSender;

fn env_usize(key: &str, default: usize) -> usize {
    match std::env::var(key) {
        Err(_) => default,
        Ok(v) => v
            .parse()
            .unwrap_or_else(|_| panic!("{key}={v:?} is not a non-negative integer")),
    }
}

fn prompt(paras: usize) -> String {
    (0..paras)
        .map(|i| {
            format!(
                "Section {i} of the report: the survey crew logged {} samples at station {} \
                 and recorded a drift of {} units before the inspection.\n",
                i * 37 + 5,
                (i * 5 + 3) % 97,
                i * 13 + 2
            )
        })
        .collect()
}

fn start_runner(path: &str, ctx: usize) -> (Sender, std::thread::JoinHandle<()>) {
    let scheduler = Arc::new(Mutex::new(MemoryAwareScheduler::new(
        MemoryAwareConfig::default(),
    )));
    let stats = Arc::new(Mutex::new(lightbulb::cache::PrefixCacheStats::default()));
    let (tx, _ctrl, handle) = ModelRunner::start_with_handle(
        path,
        2,
        ctx,
        Some("f32".into()),
        16,
        stats,
        scheduler,
        EngineOptions::default(),
    )
    .expect("starting runner");
    (tx, handle)
}

struct Timed {
    ttft: Duration,
    decode_tps: f64,
    tokens: usize,
}

fn one_request(tx: &Sender, text: &str, max_new: usize) -> (Timed, String) {
    let (stx, mut rx) = mpsc::unbounded_channel();
    let at = Instant::now();
    tx.send(InferenceJob {
        id: "cliff".into(),
        prompt: text.to_string(),
        max_new_tokens: max_new,
        temperature: 0.0,
        seed: None,
        extras: Default::default(),
        add_special_tokens: true,
        priority: Priority::Normal,
        response_mode: ResponseMode::Streaming(stx),
    })
    .expect("runner thread gone");
    let mut first: Option<Instant> = None;
    let mut n = 0usize;
    let mut out = String::new();
    loop {
        match rx.blocking_recv().expect("channel closed early") {
            Ok(StreamItem::Token(t)) => {
                n += 1;
                first.get_or_insert_with(Instant::now);
                out.push_str(&t);
            }
            Ok(StreamItem::Done { .. }) => break,
            Ok(StreamItem::Logprob(_)) => {}
            Err(e) => panic!("request failed: {e:#}"),
        }
    }
    let first = first.expect("no token streamed");
    let tail = first.elapsed().as_secs_f64();
    let timed = Timed {
        ttft: first - at,
        decode_tps: if n > 1 && tail > 0.0 {
            (n - 1) as f64 / tail
        } else {
            f64::NAN
        },
        tokens: n,
    };
    (timed, out)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

struct Cycle {
    opened_after_load: usize,
    ttft_ms: f64,
    decode_tps: f64,
    same_text: bool,
}

fn run_cycle(
    path: &str,
    text: &str,
    ctx: usize,
    repeats: usize,
    max_new: usize,
    reference: &mut Option<String>,
) -> Cycle {
    let (tx, handle) = start_runner(path, ctx);
    // A warm-up is NOT discarded: the first request after a load is the one a user would see, but its kernels may still be
    // compiling, so it is run and not timed, then `repeats` timed requests follow.
    let _ = one_request(&tx, text, max_new.min(8));
    let opened_after_load = lightbulb::model_fuel::device::cuda_devices_opened();
    let row = measure(&tx, text, repeats, max_new, reference, opened_after_load);
    drop(tx);
    handle.join().expect("the engine thread panicked");
    row
}

/// `repeats` timed requests on an already-running engine; the median TTFT and decode rate.
fn measure(
    tx: &Sender,
    text: &str,
    repeats: usize,
    max_new: usize,
    reference: &mut Option<String>,
    opened: usize,
) -> Cycle {
    let mut ttft = Vec::new();
    let mut tps = Vec::new();
    let mut same = true;
    for _ in 0..repeats {
        let (t, out) = one_request(tx, text, max_new);
        same &= reference.get_or_insert_with(|| out.clone()) == &out;
        assert!(t.tokens > 0);
        ttft.push(t.ttft.as_secs_f64() * 1e3);
        tps.push(t.decode_tps);
    }
    Cycle {
        opened_after_load: opened,
        ttft_ms: median(ttft),
        decode_tps: median(tps),
        same_text: same,
    }
}

/// A read-only `nvidia-smi` query (SM clock MHz, temperature C, power W), or why there is none. Printed per cycle so a
/// thermal or power throttle shows next to the latency it would explain.
fn gpu_state() -> String {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=clocks.sm,temperature.gpu,power.draw",
            "--format=csv,noheader",
        ])
        .output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        _ => "nvidia-smi unavailable".into(),
    }
}

/// CONTROL (`LB_SAME_ENGINE=1`): ONE load, then `batches` timed batches on the SAME engine, no unload or reload. The
/// pool sees one context, so a step here would point at heat or other load, not at the context count.
fn same_engine(
    path: &str,
    text: &str,
    ctx: usize,
    repeats: usize,
    max_new: usize,
    batches: usize,
    reference: &mut Option<String>,
) {
    let (tx, handle) = start_runner(path, ctx);
    let _ = one_request(&tx, text, max_new.min(8));
    for batch in 0..batches {
        let opened = lightbulb::model_fuel::device::cuda_devices_opened();
        let row = measure(&tx, text, repeats, max_new, reference, opened);
        println!(
            "  batch {batch}: device {}, contexts opened so far {}, TTFT {:.1} ms, decode {:.2} tok/s, text identical: {}",
            lightbulb::model_fuel::device::chosen().unwrap_or_else(|| "none".into()),
            row.opened_after_load,
            row.ttft_ms,
            row.decode_tps,
            row.same_text
        );
        println!("    gpu (sm MHz, C, W): {}", gpu_state());
    }
    drop(tx);
    handle.join().expect("the engine thread panicked");
}

fn main() {
    let path = std::env::var("LB_GGUF").expect("set LB_GGUF to a .gguf file");
    let cycles = env_usize("LB_CYCLES", 6);
    let repeats = env_usize("LB_REPEATS", 3);
    let max_new = env_usize("LB_MAX_NEW", 48);
    let ctx = env_usize("LB_CTX", 512);
    let wait = Duration::from_secs(env_usize("LB_UNLOAD_WAIT_S", 0) as u64);
    let text = prompt(env_usize("LB_PROMPT_PARAS", 2));
    println!(
        "model {path}\ncycles {cycles}, {repeats} timed requests each, {max_new} new tokens, ctx {ctx}, unload wait {wait:?}"
    );

    let mut reference = None;
    if env_usize("LB_SAME_ENGINE", 0) == 1 {
        return same_engine(&path, &text, ctx, repeats, max_new, cycles, &mut reference);
    }
    let mut rows = Vec::new();
    for cycle in 0..cycles {
        let row = run_cycle(&path, &text, ctx, repeats, max_new, &mut reference);
        let device = lightbulb::model_fuel::device::chosen().unwrap_or_else(|| "none".into());
        println!(
            "  cycle {cycle}: device {device}, contexts opened so far {}, TTFT {:.1} ms, decode {:.2} tok/s, text identical to cycle 0: {}",
            row.opened_after_load, row.ttft_ms, row.decode_tps, row.same_text
        );
        println!("    gpu (sm MHz, C, W): {}", gpu_state());
        if !device.starts_with("cuda") {
            println!(
                "device is {device}, not CUDA: there are no CUDA contexts to count; stopping (nothing measured)."
            );
            return;
        }
        rows.push(row);
        std::thread::sleep(wait);
    }
    println!("baracuda pool occupancy: not exposed (no read-only call yet)");
    let (a, b) = (rows.first().unwrap(), rows.last().unwrap());
    println!(
        "first -> last cycle: contexts {} -> {}, TTFT {:.1} -> {:.1} ms, decode {:.2} -> {:.2} tok/s (N = {cycles})",
        a.opened_after_load, b.opened_after_load, a.ttft_ms, b.ttft_ms, a.decode_tps, b.decode_tps
    );
}
