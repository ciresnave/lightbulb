// SPDX-License-Identifier: MIT OR Apache-2.0
//! The opt-in bf16 serving precision for a SafeTensors-directory model (ROADMAP B19).
//!
//! `LIGHTBULB_SERVING_PRECISION` is `f32` (the default, and what every parity golden is captured on) or `bf16`.
//!
//! * `f32`: `loader_f32` widens every tensor to f32, so each matmul runs `[F32, F32, F32]` and the KV pool is f32.
//! * `bf16`: the stock `load_llama_from_dir` keeps a bf16 checkpoint's projection matrices bf16 (the embedding and
//!   the norm gains stay f32) and the KV pool is bf16. That halves the projections and the KV bytes, but it runs
//!   the "promoted regime": Fuel's dtype pass inserts an upcast at every mixed matmul (155 promoting casts per
//!   realize on TinyLlama-1.1B, measured by Fuel), and accumulation differs, so logits are not bit-equal to the f32
//!   path and the f32 goldens do not apply.
//!
//! It affects SafeTensors directories only. A `.gguf` keeps its own loader and an f32 KV pool.

use std::path::Path;

/// Environment variable naming the precision.
pub const ENV: &str = "LIGHTBULB_SERVING_PRECISION";

/// How a SafeTensors-directory model is held in memory while serving.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ServingPrecision {
    /// All-f32 weights and an f32 KV pool.
    #[default]
    F32,
    /// bf16 projections and a bf16 KV pool (opt-in).
    Bf16,
}

impl ServingPrecision {
    /// Parses the variable's value: unset or empty is `f32`; `f32` and `bf16` (any case) are themselves; anything
    /// else is an error naming the value, never a silent fallback.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim) {
            None | Some("") => Ok(Self::F32),
            Some(v) if v.eq_ignore_ascii_case("f32") => Ok(Self::F32),
            Some(v) if v.eq_ignore_ascii_case("bf16") => Ok(Self::Bf16),
            Some(v) => Err(format!("{ENV}={v:?} is not `f32` or `bf16`")),
        }
    }

    /// Reads [`ENV`].
    pub fn from_env() -> Result<Self, String> {
        Self::parse(std::env::var(ENV).ok().as_deref())
    }

    /// Bytes of one KV element in this precision.
    pub fn kv_element_bytes(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
        }
    }

    /// The dtype of the KV pool.
    pub fn kv_dtype(self) -> fuel::DType {
        match self {
            Self::F32 => fuel::DType::F32,
            Self::Bf16 => fuel::DType::BF16,
        }
    }

    /// The precision a model at `path` is served in: `bf16` only for a SafeTensors directory (a file, such as a
    /// `.gguf`, is always `f32`), and `f32` when [`ENV`] is unset or unreadable (the engine refuses a bad value
    /// before it loads, so this fallback never serves one).
    pub fn for_path(path: &Path) -> Self {
        if path.is_file() {
            return Self::F32;
        }
        Self::from_env().unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_f32_and_bf16_is_opt_in() {
        assert_eq!(ServingPrecision::parse(None), Ok(ServingPrecision::F32));
        assert_eq!(ServingPrecision::parse(Some("")), Ok(ServingPrecision::F32));
        assert_eq!(
            ServingPrecision::parse(Some("F32")),
            Ok(ServingPrecision::F32)
        );
        assert_eq!(
            ServingPrecision::parse(Some(" bf16 ")),
            Ok(ServingPrecision::Bf16)
        );
    }

    #[test]
    fn an_unknown_value_is_refused_by_name() {
        let e = ServingPrecision::parse(Some("fp16")).unwrap_err();
        assert!(e.contains("fp16") && e.contains(ENV), "{e}");
    }

    #[test]
    fn bf16_halves_the_kv_element_and_selects_the_bf16_pool() {
        assert_eq!(ServingPrecision::F32.kv_element_bytes(), 4);
        assert_eq!(ServingPrecision::Bf16.kv_element_bytes(), 2);
        assert_eq!(ServingPrecision::F32.kv_dtype(), fuel::DType::F32);
        assert_eq!(ServingPrecision::Bf16.kv_dtype(), fuel::DType::BF16);
    }
}
