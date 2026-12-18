// SPDX-License-Identifier: MIT OR Apache-2.0
//! F3 GPU acceptance: the nomic-embed-text-v1.5 encoder realized on CUDA through Fuel's `realize_f32_cuda`,
//! held to the same ONNX reference and the same cosine >= 0.999 bar as the CPU gate (`tests/nomic_reference.rs`).
//!
//! Run under the machine GPU lock, compiling OUTSIDE it:
//! `cargo test --features fuel-cuda --test nomic_gpu --no-run`, then
//! `pwsh C:/Projects/tools/gpu-run/gpu-run.ps1 -Project lightbulb -- <the test binary> --nocapture`.
//! The exe needs `cudnn64_9.dll` (`C:\Program Files\NVIDIA\CUDNN\v9.23\bin\13.3\x64`) and the CUDA toolkit
//! `bin\x64` on PATH, else it exits 0xC0000135, which gpu-run reports as 53 with no test output.
//! Like the other GPU harnesses this FAILS, never skips, on a missing device or checkpoint.
#![cfg(feature = "fuel-cuda")]

use lightbulb::api::openai::embeddings::{Pooling, finish};
use lightbulb::api::openai::nomic_embedder::{NomicEmbedder, pool};

mod nomic_support;

use nomic_support::{Fixture, cosine, model_dir, text_of_about};

/// One test at a time owns the card. Several of these tests read the card's memory (nvidia-smi) before and after a
/// request, and all of them load weights onto it; run concurrently (the default test runner) one test's upload shows
/// up as another's "CPU control touched the card". Every test takes this lock first, so the default run passes without
/// `--test-threads=1`. A test that panics while holding it poisons it; the next test takes it anyway.
static CARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn own_the_card() -> std::sync::MutexGuard<'static, ()> {
    CARD.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[test]
fn nomic_on_cuda_matches_onnxruntime_at_cosine_0_999() {
    let _card = own_the_card();
    let dir = model_dir();
    let emb =
        NomicEmbedder::load(&dir).unwrap_or_else(|e| panic!("loading {}: {e}", dir.display()));
    let cuda = fuel_cuda_backend::CudaDevice::new(0)
        .expect("no CUDA device: this gate measures the GPU, so absence is a failure");
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/nomic-embed-text-v1.5-reference.json"
    );
    let fx: Fixture = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(fx.rows.len(), 5);
    let dim = emb.spec().dim;
    for r in &fx.rows {
        let (hidden, seq) = emb.hidden_states_cuda(&r.text, &cuda).expect("GPU forward");
        let pooled = pool(&hidden, seq, dim, Pooling::Mean).unwrap();
        let c = cosine(&finish(pooled, emb.spec(), None), &r.embedding);
        // Control: the same hidden states pooled as CLS must fall below the bar, so a GPU vector that merely
        // resembles a unit vector cannot pass.
        let cls = cosine(
            &finish(
                pool(&hidden, seq, dim, Pooling::Cls).unwrap(),
                emb.spec(),
                None,
            ),
            &r.embedding,
        );
        eprintln!(
            "GPU cosine {c:.6} (cls control {cls:.4})  {seq} tokens  {:?}",
            r.text
        );
        assert!(c >= 0.999, "GPU cosine {c} < 0.999 for {:?}", r.text);
        assert!(
            cls < 0.99,
            "CLS control reached {cls}: the gate cannot discriminate"
        );
    }
}

/// Closes the gap the accuracy test leaves: a cosine of 1.0 would also come out of a silent CPU fallback. Here
/// the SAME forward is timed on CPU and on CUDA, short and at about the model's 2048-token training context.
/// Run with `nvidia-smi --query-gpu=utilization.gpu,memory.used -lms 200` sampling beside it. Prints timings;
/// asserts the two devices agree (cosine) and that the GPU run is not the CPU run (timing ratio printed, and the
/// sampled memory/utilisation is the device evidence).
#[test]
fn nomic_cuda_vs_cpu_timing_short_and_long() {
    let _card = own_the_card();
    let dir = model_dir();
    let emb =
        NomicEmbedder::load(&dir).unwrap_or_else(|e| panic!("loading {}: {e}", dir.display()));
    let cuda = fuel_cuda_backend::CudaDevice::new(0).expect("no CUDA device");
    let dim = emb.spec().dim;
    for (label, text) in [
        (
            "short",
            "search_query: what is the capital of France?".to_string(),
        ),
        ("long ", text_of_about(&emb, 2048)),
    ] {
        use lightbulb::api::openai::embeddings::Embedder;
        let toks = emb.count_tokens(&text).unwrap();
        let _warm = emb.hidden_states_cuda(&text, &cuda).unwrap();
        let t = std::time::Instant::now();
        let mut g = None;
        for _ in 0..3 {
            g = Some(emb.hidden_states_cuda(&text, &cuda).unwrap());
        }
        let gpu_ms = t.elapsed().as_secs_f64() * 1000.0 / 3.0;
        let t = std::time::Instant::now();
        let c = emb.hidden_states(&text).unwrap();
        let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;
        let (g, c) = (g.unwrap(), c);
        let cos = cosine(
            &pool(&g.0, g.1, dim, Pooling::Mean).unwrap(),
            &pool(&c.0, c.1, dim, Pooling::Mean).unwrap(),
        );
        eprintln!(
            "TIMING {label} {toks:5} tokens: cuda {gpu_ms:9.1} ms (mean of 3, warm)  cpu {cpu_ms:9.1} ms (1 run)  cuda/cpu cosine {cos:.6}"
        );
        assert!(cos >= 0.999, "{label}: CUDA and CPU disagree, cosine {cos}");
    }
}

/// F3 batching fact: the encoder takes ONE sequence per call (no padded batch in Fuel), so N sequences are N
/// calls. Measures tokens/s for 1, 8 and 32 short sequences on CUDA and CPU; if a batch were really amortised
/// the per-sequence time would fall with N, and it does not (printed, read it).
#[test]
fn nomic_one_vs_many_sequences_tokens_per_second() {
    let _card = own_the_card();
    use lightbulb::api::openai::embeddings::Embedder;
    let dir = model_dir();
    let emb =
        NomicEmbedder::load(&dir).unwrap_or_else(|e| panic!("loading {}: {e}", dir.display()));
    let cuda = fuel_cuda_backend::CudaDevice::new(0).expect("no CUDA device");
    let texts: Vec<String> = (0..32)
        .map(|i| format!("search_document: sentence number {i} about the weather in Paris today."))
        .collect();
    let toks: usize = texts.iter().map(|t| emb.count_tokens(t).unwrap()).sum();
    let _warm = emb.hidden_states_cuda(&texts[0], &cuda).unwrap();
    for n in [1usize, 8, 32] {
        let tok = toks * n / 32;
        let t = std::time::Instant::now();
        for s in &texts[..n] {
            emb.hidden_states_cuda(s, &cuda).unwrap();
        }
        let g = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        for s in &texts[..n] {
            emb.hidden_states(s).unwrap();
        }
        let c = t.elapsed().as_secs_f64();
        eprintln!(
            "BATCH n={n:2} (~{tok:4} tokens)  cuda {g:7.2} s = {:6.1} tok/s ({:6.0} ms/seq)  cpu {c:7.2} s = {:6.1} tok/s ({:6.0} ms/seq)",
            tok as f64 / g,
            g * 1000.0 / n as f64,
            tok as f64 / c,
            c * 1000.0 / n as f64
        );
    }
}

/// Weight residency through the production arm (`hidden_states`, what `Embedder::embed` and so the route call):
/// after the first request the weights are resident (`uploads` > 0), and a second request uploads nothing new
/// (`uploads` flat, `hits` up by the same count). The CPU encoder is the control: it reports no residency.
/// RED before the CUDA arm went through `InferenceContext`: `Tensor::realize_f32_cuda` leaves all counters at 0.
#[test]
fn second_request_hits_resident_weights_and_uploads_nothing() {
    let _card = own_the_card();
    use lightbulb::api::embedding_models::EmbeddingDevice;
    let dir = model_dir();
    let text = "search_query: what is the capital of France?";
    let cpu = NomicEmbedder::load_on(&dir, EmbeddingDevice::Cpu).unwrap();
    cpu.hidden_states(text).unwrap();
    assert_eq!(
        cpu.weight_residency(),
        None,
        "control: a CPU encoder has no device residency"
    );

    let gpu = NomicEmbedder::load_on(&dir, EmbeddingDevice::Cuda(0)).unwrap();
    let t = std::time::Instant::now();
    gpu.hidden_states(text).unwrap();
    let first_ms = t.elapsed().as_secs_f64() * 1e3;
    let (h1, u1, bytes) = gpu
        .weight_residency()
        .expect("cuda encoder reports residency");
    let t = std::time::Instant::now();
    gpu.hidden_states(text).unwrap();
    let second_ms = t.elapsed().as_secs_f64() * 1e3;
    let (h2, u2, _) = gpu.weight_residency().unwrap();
    eprintln!(
        "RESIDENCY after #1 hits {h1} uploads {u1} bytes {bytes} ({first_ms:.0} ms); after #2 hits {h2} uploads {u2} ({second_ms:.0} ms)"
    );
    assert!(
        u1 > 0 && bytes > 0,
        "the first request must leave the weights resident"
    );
    assert_eq!(u2, u1, "the second request re-uploaded weights");
    assert_eq!(
        h2 - h1,
        u1,
        "the second request must hit every resident weight"
    );
}

/// Dropping one encoder must not evict another loaded encoder's resident weights (Sourcery, #349): `B` keeps
/// its residency and uploads nothing when `A`, on the same card, is dropped.
#[test]
fn dropping_one_encoder_leaves_another_encoders_weights_resident() {
    let _card = own_the_card();
    use lightbulb::api::embedding_models::EmbeddingDevice;
    let dir = model_dir();
    let text = "search_query: what is the capital of France?";
    let a = NomicEmbedder::load_on(&dir, EmbeddingDevice::Cuda(0)).unwrap();
    let b = NomicEmbedder::load_on(&dir, EmbeddingDevice::Cuda(0)).unwrap();
    a.hidden_states(text).unwrap();
    b.hidden_states(text).unwrap();
    let before = b.weight_residency().unwrap();
    drop(a);
    b.hidden_states(text).unwrap();
    let after = b.weight_residency().unwrap();
    eprintln!("RESIDENCY B before A dropped {before:?}, after B's next request {after:?}");
    assert_eq!(
        after.1, before.1,
        "B re-uploaded weights after A was dropped"
    );
    assert!(
        after.0 > before.0,
        "B's next request must hit its resident weights"
    );
}
