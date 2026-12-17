// SPDX-License-Identifier: MIT OR Apache-2.0
//! F3 GPU acceptance, served path: the card-memory evidence that needs a process which has not touched the card.
//! Same run recipe as `tests/nomic_gpu.rs` (GPU lock, cuDNN and CUDA `bin\x64` on PATH). Fails, never skips.
#![cfg(feature = "fuel-cuda")]

mod nomic_support;

use lightbulb::api::openai::nomic_embedder::NomicEmbedder;
use nomic_support::{Fixture, model_dir, served, served_arm, text_of_about};

/// The request really runs on the card, and the same request configured for the CPU does not touch it. Device
/// evidence is `nvidia-smi` memory sampled across the request (the CUDA run must add the model's weights on
/// the device, the CPU control must add nothing like that), the encoder's own `device_label` via `/v1/models`,
/// and the cosine gate on the vector that came back over HTTP. Either arm alone could be satisfied by the wrong device.
///
/// This lives in its own test binary, so its process has not touched the card before it measures. Fuel's CUDA pool
/// keeps memory a finished test freed, so after another GPU test in the same process the card's baseline already
/// holds the weights and the +200 MiB bar cannot see this run's upload (observed: +42 MiB after the residency tests,
/// +1125 MiB alone). Cargo runs test binaries one after another, so the card is not shared with `nomic_gpu` either.
#[tokio::test]
async fn served_on_cuda_uses_the_card_and_matches_the_reference_and_cpu_does_not() {
    use lightbulb::api::embedding_models::EmbeddingDevice;
    let dir = model_dir();
    let name = dir.file_name().unwrap().to_string_lossy().into_owned();
    let parent = dir.parent().unwrap().to_path_buf();
    let fx: Fixture = serde_json::from_slice(
        &std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/nomic-embed-text-v1.5-reference.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let long = text_of_about(&NomicEmbedder::load(&dir).unwrap(), 300);

    let cuda_delta = served_arm(EmbeddingDevice::Cuda(0), &parent, &name, &fx, &long).await;
    let cpu_delta = served_arm(EmbeddingDevice::Cpu, &parent, &name, &fx, &long).await;
    assert!(
        cuda_delta >= 200,
        "CUDA run added only {cuda_delta} MiB of GPU memory: it did not run on the card"
    );
    assert!(
        cpu_delta < 100,
        "the CPU control added {cpu_delta} MiB of GPU memory: the control touched the card"
    );
}

/// A device that is not there is an error the caller sees, never a CPU answer.
#[tokio::test]
async fn an_unavailable_cuda_device_is_a_typed_error_not_a_cpu_run() {
    use lightbulb::api::embedding_models::EmbeddingDevice;
    let dir = model_dir();
    let name = dir.file_name().unwrap().to_string_lossy().into_owned();
    let state = served::state(dir.parent().unwrap(), EmbeddingDevice::Cuda(99));
    let (s, v) = served::call(
        &state,
        "POST",
        "/v1/embeddings",
        serde_json::json!({"model": name, "input": "x"}),
    )
    .await;
    eprintln!("unavailable device -> {s} {v}");
    assert_ne!(
        s, 200,
        "a missing card must not be answered from the CPU: {v}"
    );
    assert!(
        v.to_string().contains("99"),
        "the error must name the device: {v}"
    );
    // Startup-style check, the same refusal.
    let e = EmbeddingDevice::Cuda(99).check_available().unwrap_err();
    assert!(e.contains("99"), "{e}");
}
