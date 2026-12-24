// SPDX-License-Identifier: MIT OR Apache-2.0
//! BENCH, not a test: the per-step cost of the scheduler driver the server runs
//! (`FuelPagedSchedulerDriver::step()`), with none of the runner, queue or HTTP
//! layers. Compare with `decode_step_bench`, which times the same model through
//! `forward_with_kv_context_persistent` alone, without the paged scheduler.
//!
//! Measured 2026-11-05, Qwen3-0.6B Q8_0, RTX 4070 Laptop, release, 61-token prompt,
//! 6 new tokens: cuda:0 prefill step 247 s then ~3.7 s/decode step; cpu prefill
//! step 169 s then ~2.5 s/decode step. `decode_step_bench` on the same model is
//! ~0.10 s/step on cuda:0 and ~0.25 s/step on cpu.
//!
//! ```text
//! LB_GGUF=<qwen3 .gguf> LIGHTBULB_DEVICE=cuda:0 \
//!   cargo run --release --features fuel-cuda --example served_driver_bench
//! ```
//! GPU runs go through `pwsh C:/Projects/tools/gpu-run.ps1 -Project lightbulb -- <exe>`.
fn main() {
    let Some(path) = std::env::var_os("LB_GGUF") else {
        eprintln!("set LB_GGUF to a qwen3 GGUF; this bench has nothing to time without one");
        std::process::exit(2);
    };
    match lightbulb::model_fuel::scheduler_driver_paged::served_driver_step_timings(
        std::path::Path::new(&path),
    ) {
        Ok((device, steps)) => {
            println!("driver device = {device}");
            for (i, (took, emitted)) in steps.iter().enumerate() {
                println!("served step {i}: {took:?} emitted {emitted}");
            }
        }
        Err(e) => {
            eprintln!("served_driver_bench failed: {e:#}");
            std::process::exit(1);
        }
    }
}
