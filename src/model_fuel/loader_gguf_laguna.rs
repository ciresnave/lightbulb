// SPDX-License-Identifier: MIT OR Apache-2.0
//! Loading a GGUF Laguna checkpoint (Poolside) into Fuel (ROADMAP I1).
//!
//! Fuel's `LagunaModel::from_gguf` reads the configuration and the weights from the file, so this is
//! read-and-build like `loader_gguf_qwen3.rs`; only the tokenizer and the end-of-sequence ids are read here.

use std::path::Path;

use anyhow::{Context, Result};

use fuel_transformers::models::lazy_laguna::LagunaModel;
use fuel_transformers::models::lazy_llama_full::LlamaEosToks;

use super::loader_gguf::bos_eos_from_metadata;

/// A loaded GGUF Laguna model, plus what a serving loop needs to drive it.
pub struct LoadedQuantizedLaguna {
    /// The model; its configuration is `model.config`.
    pub model: LagunaModel,
    /// Tokenizer for this checkpoint.
    pub tokenizer: tokenizers::Tokenizer,
    /// End-of-sequence token or tokens (`eos` and `eot`); `None` when the checkpoint declares none.
    pub eos: Option<LlamaEosToks>,
    /// The serving device.
    pub device: fuel::Device,
}

/// Load a GGUF Laguna checkpoint.
///
/// # Safety
///
/// The file is read through `crate::gguf::Content` and mapped by Fuel; mutating it while either is alive is
/// undefined behaviour, as for the other GGUF loaders.
pub fn load_quantized_laguna_gguf(path: &Path) -> Result<LoadedQuantizedLaguna> {
    let path = &super::gguf_shards::resolve_load_path(path)?;
    let content = crate::gguf::Content::read(path)
        .with_context(|| format!("reading GGUF metadata from {}", path.display()))?;
    let tokenizer = content
        .extract_tokenizer()
        .with_context(|| format!("extracting tokenizer from {}", path.display()))?;
    let (_bos, eos) = bos_eos_from_metadata(&content);
    if eos.is_none() {
        tracing::warn!(
            "GGUF file {} declares no tokenizer.ggml.eos_token_id; generation will stop only on max_new_tokens",
            path.display()
        );
    }
    let device = super::device::try_select()?;
    // Fuel refuses any `general.architecture` other than `laguna`.
    let model = LagunaModel::from_gguf(path)
        .map_err(|e| anyhow::anyhow!("building LagunaModel from {}: {e:?}", path.display()))?;
    Ok(LoadedQuantizedLaguna {
        model,
        tokenizer,
        eos,
        device,
    })
}
