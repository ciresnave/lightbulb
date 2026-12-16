// SPDX-License-Identifier: MIT OR Apache-2.0
//! BENCH, not a test: which device a build serves on, and what one prefill and
//! each decode step cost, through the same loader and the same Fuel forward call
//! (`forward_with_kv_context_persistent`) the server uses, WITHOUT the paged
//! scheduler. Compare with the `bench_served_driver_steps` bench in
//! `model_fuel/scheduler_driver_paged.rs`, which drives the scheduler the server
//! uses. Measured 2026-11-05 (Qwen3-0.6B Q8_0, RTX 4070 Laptop): this path is
//! ~0.10 s/step on cuda:0 and ~0.25 s/step on cpu after a one-off ~5 s first step.
//!
//! ```text
//! LB_GGUF=<qwen3 .gguf> LIGHTBULB_DEVICE=cuda:0 //!   cargo run --release --features fuel-cuda --example decode_step_bench
//! ```
//! Knobs: `LB_GGUF` (required, a qwen3 GGUF), `LIGHTBULB_DEVICE`, `LB_PROMPT_REPS`
//! (6), `LB_STEPS` (6). GPU runs go through `fuel/scripts/gpu-run.ps1`.
//!
//! `LB_BENCH_HISTORY=<file>` appends this run to a local JSON-lines file and
//! prints the change since the last run of the same model file, device, prompt
//! length and step count. The model is recorded by file name, not by path.
use fuel::inference_context::{InferenceContext, KvCache};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

/// One run, as one line of the history file.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
struct Record {
    unix_secs: u64,
    version: String,
    commit: String,
    model: String,
    model_bytes: u64,
    device: String,
    prompt_tokens: usize,
    steps: usize,
    prefill_ms: f64,
    second_prefill_ms: f64,
    decode_ms_median: Option<f64>,
}

impl Record {
    /// Whether two runs measured the same work on the same device.
    fn comparable(&self, other: &Record) -> bool {
        self.model == other.model
            && self.model_bytes == other.model_bytes
            && self.device == other.device
            && self.prompt_tokens == other.prompt_tokens
            && self.steps == other.steps
    }
}

struct Timings {
    device: String,
    prompt_tokens: usize,
    prefill_ms: f64,
    second_prefill_ms: f64,
    decode_ms: Vec<f64>,
}

fn median(values: &[f64]) -> Option<f64> {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    match n {
        0 => None,
        _ if n % 2 == 1 => Some(v[n / 2]),
        _ => Some((v[n / 2 - 1] + v[n / 2]) / 2.0),
    }
}

/// The last comparable run in `history`, and how many lines did not parse.
fn previous(history: &str, now: &Record) -> (Option<Record>, usize) {
    let mut found = None;
    let mut unreadable = 0;
    for line in history.lines().filter(|l| !l.trim().is_empty()) {
        match serde_json::from_str::<Record>(line) {
            Ok(r) if r.comparable(now) => found = Some(r),
            Ok(_) => {}
            Err(_) => unreadable += 1,
        }
    }
    (found, unreadable)
}

fn change(name: &str, before: f64, after: f64) -> String {
    let pct = (after - before) / before * 100.0;
    format!("  {name}: {before:.1} ms -> {after:.1} ms ({pct:+.1}%)")
}

/// Append `now` to the file at `path` and print the change since the last
/// comparable run.
fn record(path: &Path, now: &Record) -> std::io::Result<()> {
    let history = match std::fs::read_to_string(path) {
        Ok(h) => h,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e),
    };
    let (before, unreadable) = previous(&history, now);
    if unreadable > 0 {
        println!("history: {unreadable} line(s) could not be read and were ignored");
    }
    print_change_since(before.as_ref(), now);
    append_line(path, &history, now)
}

/// Print how `now` differs from the earlier comparable run, if there is one.
fn print_change_since(before: Option<&Record>, now: &Record) {
    let Some(b) = before else {
        println!("history: no earlier run to compare with");
        return;
    };
    println!("history: since {} ({}):", b.commit, b.version);
    println!("{}", change("prefill", b.prefill_ms, now.prefill_ms));
    println!(
        "{}",
        change("second prefill", b.second_prefill_ms, now.second_prefill_ms)
    );
    if let (Some(x), Some(y)) = (b.decode_ms_median, now.decode_ms_median) {
        println!("{}", change("decode median", x, y));
    }
}

/// Append `now` as one JSON line, first ending a last line that was cut short.
fn append_line(path: &Path, history: &str, now: &Record) -> std::io::Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    // A last line cut short must not swallow the new one.
    if !history.is_empty() && !history.ends_with('\n') {
        writeln!(file)?;
    }
    writeln!(file, "{}", serde_json::to_string(now)?)
}

/// The commit of the checkout the bench runs in, marked when it has changes.
fn commit() -> String {
    std::process::Command::new("git")
        .args(["describe", "--always", "--dirty"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

fn env(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn main() {
    let path = std::env::var("LB_GGUF").expect("set LB_GGUF");
    report_device();
    let t = Instant::now();
    let loaded = lightbulb::model_fuel::loader_gguf_qwen3::load_quantized_qwen3_gguf(
        std::path::Path::new(&path),
    )
    .expect("load");
    println!(
        "load: {:?}  loaded.device = {:?}",
        t.elapsed(),
        loaded.device
    );
    let timings = time_prefill_and_steps(&loaded);
    if let Some(history) = std::env::var_os("LB_BENCH_HISTORY") {
        let model = Path::new(&path);
        let now = Record {
            unix_secs: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
            version: env!("CARGO_PKG_VERSION").into(),
            commit: commit(),
            model: model
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
            model_bytes: std::fs::metadata(model).map_or(0, |m| m.len()),
            device: timings.device,
            prompt_tokens: timings.prompt_tokens,
            steps: timings.decode_ms.len(),
            prefill_ms: timings.prefill_ms,
            second_prefill_ms: timings.second_prefill_ms,
            decode_ms_median: median(&timings.decode_ms),
        };
        record(Path::new(&history), &now).expect("bench history");
    }
}

/// Print what was asked for, what Fuel lists, and what `try_select` returns.
fn report_device() {
    let sel = std::env::var("LIGHTBULB_DEVICE").unwrap_or_else(|_| "(unset=auto)".into());
    println!("LIGHTBULB_DEVICE={sel}");
    println!(
        "devices fuel lists: {:?}",
        lightbulb::model_fuel::device::enumerate()
    );
    let chosen = lightbulb::model_fuel::device::try_select();
    println!(
        "try_select => {:?}",
        chosen.as_ref().map(|d| format!("{d:?}"))
    );
}

/// An empty KV cache for `capacity` positions on the model's device.
fn kv_cache(
    loaded: &lightbulb::model_fuel::loader_gguf_qwen3::LoadedQuantizedQwen3,
    capacity: usize,
) -> KvCache {
    let c = &loaded.config;
    KvCache::with_capacity(
        c.num_hidden_layers,
        c.num_key_value_heads,
        c.head_dim,
        capacity,
        fuel::DType::F32,
        &loaded.device,
    )
    .expect("kv cache")
}

/// Prefill `ids` again on a fresh cache in the same context and return how long it took.
fn time_second_prefill(
    loaded: &lightbulb::model_fuel::loader_gguf_qwen3::LoadedQuantizedQwen3,
    ids: &[u32],
    ctx: &mut InferenceContext,
) -> std::time::Duration {
    let mut cache = kv_cache(loaded, ids.len() + 2);
    let mut session = None;
    let t = Instant::now();
    loaded
        .model
        .forward_with_kv_context_persistent(ids, &mut cache, ctx, &mut session)
        .expect("second prefill");
    let took = t.elapsed();
    println!("second prefill {} tokens: {:?}", ids.len(), took);
    took
}

/// Time one prefill and each decode step through the persistent forward.
fn time_prefill_and_steps(
    loaded: &lightbulb::model_fuel::loader_gguf_qwen3::LoadedQuantizedQwen3,
) -> Timings {
    let text = "The quick brown fox jumps over the lazy dog. ".repeat(env("LB_PROMPT_REPS", 6));
    let ids: Vec<u32> = loaded
        .tokenizer
        .encode(text, false)
        .expect("encode")
        .get_ids()
        .to_vec();
    let steps = env("LB_STEPS", 6);
    let mut cache = kv_cache(loaded, ids.len() + steps + 2);
    let mut ctx = InferenceContext::new(loaded.device.clone());
    let mut session = None;

    let t = Instant::now();
    let mut logits = loaded
        .model
        .forward_with_kv_context_persistent(&ids, &mut cache, &mut ctx, &mut session)
        .expect("prefill");
    let prefill = t.elapsed();
    println!("prefill {} tokens: {:?}", ids.len(), prefill);
    // Same prompt again on an empty cache, same context: what is left after
    // one-time costs (weight upload, planning) is the per-token cost.
    let second_prefill = time_second_prefill(loaded, &ids, &mut ctx);
    let mut decode_ms = Vec::with_capacity(steps);
    for i in 0..steps {
        let next = lightbulb::model_fuel::generate::argmax(&logits);
        let t = Instant::now();
        logits = loaded
            .model
            .forward_with_kv_context_persistent(&[next], &mut cache, &mut ctx, &mut session)
            .expect("decode");
        let step = t.elapsed();
        println!("decode step {i}: {step:?}");
        decode_ms.push(step.as_secs_f64() * 1e3);
    }
    Timings {
        device: format!("{:?}", loaded.device),
        prompt_tokens: ids.len(),
        prefill_ms: prefill.as_secs_f64() * 1e3,
        second_prefill_ms: second_prefill.as_secs_f64() * 1e3,
        decode_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(device: &str, prefill_ms: f64) -> Record {
        Record {
            unix_secs: 1,
            version: "0.0.0".into(),
            commit: "abc".into(),
            model: "m.gguf".into(),
            model_bytes: 10,
            device: device.into(),
            prompt_tokens: 4,
            steps: 2,
            prefill_ms,
            second_prefill_ms: 1.0,
            decode_ms_median: Some(1.0),
        }
    }

    #[test]
    fn median_of_odd_even_and_none() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), Some(2.5));
        assert_eq!(median(&[]), None);
    }

    #[test]
    fn the_last_comparable_run_is_the_one_compared() {
        let history = [run("cpu", 1.0), run("cpu", 2.0), run("cuda:0", 3.0)]
            .iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect::<Vec<_>>()
            .join("\n");
        let (before, unreadable) = previous(&history, &run("cpu", 9.0));
        assert_eq!(before.map(|r| r.prefill_ms), Some(2.0));
        assert_eq!(unreadable, 0);
    }

    #[test]
    fn a_cut_line_is_counted_and_does_not_swallow_the_next_run() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("history.jsonl");
        std::fs::write(&path, "{\"unix_secs\":").unwrap();
        record(&path, &run("cpu", 5.0)).unwrap();
        let history = std::fs::read_to_string(&path).unwrap();
        let (before, unreadable) = previous(&history, &run("cpu", 9.0));
        assert_eq!(before, Some(run("cpu", 5.0)));
        assert_eq!(unreadable, 1);
    }
}
