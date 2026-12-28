// SPDX-License-Identifier: MIT OR Apache-2.0
//! **bf16 contiguous decode (the FlashAttn arm) vs f32 contiguous decode, on a CUDA device (ROADMAP C2).**
//!
//! Fuel offers a CUDA `FlashAttn` decode arm only on the contiguous `KvCache` path, for bf16/f16 at `seq_q == 1`
//! (`fuel-model-llama` 0.101.1 `apply_layer_with_kv_writes`); the paged path builds `Op::PagedAttn` and never offers
//! it (Fuel ROADMAP row 106, NOT STARTED). So this test measures the contiguous path, the only one that can carry it.
//!
//! Two questions, kept apart because a numeric match alone cannot answer the first
//! (a decomposed arm passes the same comparison, and the f32 reference never reaches the flash arm):
//!
//! 1. **Was a FlashAttn node built?** The bf16 session's graph is searched for a `FlashAttn` node; the test FAILS if
//!    there is none. This shows the arm was OFFERED, not that its kernel ran: the optimizer's variant bake may keep
//!    the decomposed arm, and a dead flash node would still match. Execution needs a kernel-level observation
//!    (`nsys`, as in `gpu_paged_vs_contiguous.rs`); this test does not make one.
//! 2. **Does bf16 decode agree with f32?** The bf16 arm is TEACHER-FORCED with the f32 arm's greedy tokens, so one
//!    near-tie flip cannot cascade into a different continuation. Per step: top-1 agreement and the largest
//!    absolute logit difference. bf16 is too coarse for tight logit parity, so the assertion is on top-1 and on
//!    a loose logit bound, and the full table is printed.
//!
//! Needs a CUDA device and the TinyLlama snapshot; it FAILS (never skips) without them.
//! Run: `pwsh C:/Projects/tools/gpu-run/gpu-run.ps1 -Project lightbulb -- <exe> --nocapture`.
#![cfg(feature = "fuel-cuda")]

use fuel::inference_context::{InferenceContext, KvCache};
use fuel::lazy::{SamplingStrategy, sample_logits};
use fuel::{DType, Device};
use lightbulb::model_fuel::loader::{LoadedLlama, load_llama_from_dir};
use lightbulb::model_fuel::loader_f32::load_llama_f32_from_dir;

const N_STEPS: usize = 24;
/// Top-1 must agree on at least this fraction of steps (bf16 can flip a genuine near-tie).
const MIN_TOP1_AGREEMENT: f64 = 0.9;
/// Loose bound on `max |logit_bf16 - logit_f32|`; the table is printed so a tighter bound can be chosen from data.
const MAX_LOGIT_DIFF: f32 = 2.0;

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn cuda() -> Device {
    fuel_cuda_backend::CudaDevice::new(0)
        .expect("no CUDA device: this test measures a GPU arm, so absence is a failure")
        .into()
}

fn prompt() -> Vec<u32> {
    // Fixed ids inside any Llama vocabulary; the content does not matter, only that both arms see the same.
    (0..12u32).map(|i| 100 + 37 * i).collect()
}

/// Greedy decode with the f32 loader; returns (tokens fed at each decode step, logits after each step).
fn run_f32(loaded: &LoadedLlama, dev: &Device) -> (Vec<u32>, Vec<Vec<f32>>) {
    let cfg = &loaded.config;
    let p = prompt();
    let mut cache = KvCache::with_capacity(
        cfg.n_layers,
        cfg.n_kv_heads,
        cfg.head_dim,
        p.len() + N_STEPS + 1,
        DType::F32,
        dev,
    )
    .expect("f32 cache");
    let mut ctx = InferenceContext::new(dev.clone());
    let mut session = None;
    let mut rng = 0u64;
    let mut logits = loaded
        .model
        .forward_with_kv_context_persistent(&p, &mut cache, &mut ctx, &mut session)
        .expect("f32 prefill");
    let mut fed = Vec::new();
    let mut all = vec![logits.clone()];
    for _ in 0..N_STEPS {
        let t = sample_logits(&logits, SamplingStrategy::Greedy, &mut rng).expect("greedy");
        fed.push(t);
        logits = loaded
            .model
            .forward_with_kv_context_persistent(&[t], &mut cache, &mut ctx, &mut session)
            .expect("f32 decode step");
        all.push(logits.clone());
    }
    (fed, all)
}

/// bf16 decode fed `fed` (teacher forcing); returns the logits after the prefill and after each step, and
/// whether the decode session's graph holds a FlashAttn node.
fn run_bf16(loaded: &LoadedLlama, dev: &Device, fed: &[u32]) -> (Vec<Vec<f32>>, bool) {
    let cfg = &loaded.config;
    let p = prompt();
    let mut cache = KvCache::with_capacity(
        cfg.n_layers,
        cfg.n_kv_heads,
        cfg.head_dim,
        p.len() + fed.len() + 1,
        DType::BF16,
        dev,
    )
    .expect("bf16 cache");
    let mut ctx = InferenceContext::new(dev.clone());
    let mut session = None;
    let logits = loaded
        .model
        .forward_with_kv_context_persistent(&p, &mut cache, &mut ctx, &mut session)
        .expect("bf16 prefill");
    let mut all = vec![logits];
    let mut flash = false;
    for (i, &t) in fed.iter().enumerate() {
        let l = loaded
            .model
            .forward_with_kv_context_persistent(&[t], &mut cache, &mut ctx, &mut session)
            .expect("bf16 decode step");
        all.push(l);
        if i == 0 {
            // The first decode token builds the session (`seq_q == 1`); that graph is where the arm is offered.
            let s = session
                .as_ref()
                .expect("decode session built on the first decode token");
            let g = s.graph().read().unwrap();
            flash = format!("{:?}", &*g).contains("FlashAttn");
        }
    }
    (all, flash)
}

#[test]
fn bf16_contiguous_decode_builds_flashattn_and_agrees_with_f32() {
    let dir = lightbulb::test_models::tinyllama_dir()
        .expect("no TinyLlama snapshot: this test measures, so it fails rather than skipping");
    let dev = cuda();

    let f32_model = load_llama_f32_from_dir(&dir).expect("load f32");
    let (fed, f32_logits) = run_f32(&f32_model, &dev);
    drop(f32_model);

    let bf16_model = load_llama_from_dir(&dir).expect("load bf16 (checkpoint dtype)");
    let (bf_logits, flash) = run_bf16(&bf16_model, &dev, &fed);

    assert_eq!(f32_logits.len(), bf_logits.len());
    let mut agree = 0usize;
    let mut worst = 0f32;
    eprintln!("step  f32_top1 bf16_top1  max|dlogit|");
    for (i, (a, b)) in f32_logits.iter().zip(&bf_logits).enumerate() {
        assert_eq!(a.len(), b.len(), "vocab size differs at step {i}");
        let d = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let (ta, tb) = (argmax(a), argmax(b));
        eprintln!("{i:>4}  {ta:>8} {tb:>9}  {d:>10.4}");
        agree += usize::from(ta == tb);
        worst = worst.max(d);
    }
    let rate = agree as f64 / f32_logits.len() as f64;
    eprintln!(
        "top-1 agreement {agree}/{} ({rate:.3}); worst |dlogit| {worst:.4}; flashattn node in graph: {flash}",
        f32_logits.len()
    );

    assert!(
        flash,
        "no FlashAttn node in the bf16 decode session's graph: the arm was not offered, so this run says nothing about it"
    );
    assert!(
        rate >= MIN_TOP1_AGREEMENT,
        "top-1 agreement {rate:.3} < {MIN_TOP1_AGREEMENT}"
    );
    assert!(
        worst <= MAX_LOGIT_DIFF,
        "worst logit difference {worst} > {MAX_LOGIT_DIFF}"
    );
}
