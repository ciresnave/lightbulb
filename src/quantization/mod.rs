// SPDX-License-Identifier: MIT OR Apache-2.0
//! Quantization utilities for GGUF models and post-quantization optimizations
//!
//! This module names the GGUF quantization formats and converts between `f32`
//! values and two of them: [`dequantize_tensor`] and [`quantize_tensor`] handle
//! Q4_0 and Q8_0, and return an error for every other format.
//!
//! # Formats named by [`GgmlDType`]
//!
//! - **Q4_0**: 4-bit weights with single scale per block (32 values)
//! - **Q4_1**: 4-bit weights with scale + minimum per block
//! - **Q5_0**: 5-bit weights with single scale per block
//! - **Q5_1**: 5-bit weights with scale + minimum per block
//! - **Q8_0**: 8-bit weights with single scale per block
//! - **Q8_1**: 8-bit weights with scale + minimum per block
//! - **Q2K-Q6K**: K-quants (complex multi-level quantization)
//! - **Q8K**: 8-bit K-quants
//!
//! # Examples
//!
//! ```rust,no_run
//! use lightbulb::quantization::{dequantize_tensor, quantize_tensor, GgmlDType};
//! # fn main() -> anyhow::Result<()> {
//! # let quantized_data: &[u8] = &[];
//! // Dequantize Q4_0 weights to F32 (Q4_K is a typed error: ggml-quants 0.1.0 has `todo!()` for it). `elem_count` is required: a block-quantized
//! // buffer's length does not determine how many values it decodes to.
//! let elem_count = 4096;
//! let weights_f32 = dequantize_tensor(quantized_data, GgmlDType::Q4_0, elem_count)?;
//!
//! // Re-quantize to Q8_0 (higher quality)
//! let weights_q8 = quantize_tensor(&weights_f32, GgmlDType::Q8_0)?;
//! # let _ = weights_q8;
//! # Ok(())
//! # }
//! ```

pub mod gguf_ops;

// Re-export commonly used types from ggml-quants
pub use ggml_quants::{
    Q2K, Q3K, Q4_0, Q4_1, Q4K, Q5_0, Q5_1, Q5K, Q6K, Q8_0, Q8_1, Q8K, Quantize, QuantizeError,
    bf16, f16,
};

// Norm Tweaking removed 2026-10-22 (candlelight removal): Tensor-typed,
// zero external callers. See docs/FUEL-GAPS-FROM-CANDLE-REMOVAL.md.

use anyhow::Result;

/// GGML quantization data types (matches GGUF format)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlDType {
    /// 32-bit float, unquantized.
    F32 = 0,
    /// 16-bit float, unquantized.
    F16 = 1,
    /// 4-bit blocks of 32 values with one scale.
    Q4_0 = 2,
    /// 4-bit blocks of 32 values with a scale and a minimum.
    Q4_1 = 3,
    /// 5-bit blocks of 32 values with one scale.
    Q5_0 = 6,
    /// 5-bit blocks of 32 values with a scale and a minimum.
    Q5_1 = 7,
    /// 8-bit blocks of 32 values with one scale.
    Q8_0 = 8,
    /// 8-bit blocks of 32 values with a scale and a minimum.
    Q8_1 = 9,
    /// 2-bit K-quant, blocks of 256 values.
    Q2K = 10,
    /// 3-bit K-quant, blocks of 256 values.
    Q3K = 11,
    /// 4-bit K-quant, blocks of 256 values.
    Q4K = 12,
    /// 5-bit K-quant, blocks of 256 values.
    Q5K = 13,
    /// 6-bit K-quant, blocks of 256 values.
    Q6K = 14,
    /// 8-bit K-quant, blocks of 256 values.
    Q8K = 15,
}

impl GgmlDType {
    /// Convert from raw GGUF type value
    pub fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            15 => Some(Self::Q8K),
            _ => None,
        }
    }

    /// Get block size for this quantization type
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K => 256,
        }
    }

    /// Get type size in bytes for one block
    pub fn type_size(&self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q4_0 => 18, // 16 bytes (4-bit × 32) + 2 bytes (scale)
            Self::Q4_1 => 20, // 16 bytes + 2 bytes (scale) + 2 bytes (min)
            Self::Q5_0 => 22, // 20 bytes (5-bit × 32) + 2 bytes (scale)
            Self::Q5_1 => 24, // 20 bytes + 2 bytes (scale) + 2 bytes (min)
            Self::Q8_0 => 34, // 32 bytes (8-bit × 32) + 2 bytes (scale)
            Self::Q8_1 => 36, // 32 bytes + 2 bytes (scale) + 2 bytes (min)
            Self::Q2K => 82,  // Complex block structure
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
        }
    }

    /// Human-readable name
    pub fn name(&self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
        }
    }
}

/// Dequantize a tensor from GGML quantized format to F32
///
/// # Arguments
/// * `data` - Raw quantized bytes
/// * `dtype` - Quantization format
/// * `elem_count` - Expected number of F32 elements
///
/// # Returns
/// Vector of F32 values
pub fn dequantize_tensor(data: &[u8], dtype: GgmlDType, elem_count: usize) -> Result<Vec<f32>> {
    use ggml_quants::DataBlock; // Import trait for COUNT constant

    match dtype {
        GgmlDType::Q4_0 => {
            // Q4_0 has 32 elements per block
            let block_size = <Q4_0 as DataBlock>::COUNT;
            let num_blocks = elem_count.div_ceil(block_size);
            let expected_bytes = num_blocks.saturating_mul(std::mem::size_of::<Q4_0>());

            if data.len() < expected_bytes {
                anyhow::bail!(
                    "Insufficient data for Q4_0: got {} bytes, need {} bytes",
                    data.len(),
                    expected_bytes
                );
            }

            let mut result = Vec::with_capacity(elem_count);
            let blocks_ptr = data.as_ptr() as *const Q4_0;

            for i in 0..num_blocks {
                // SAFETY: `data` holds at least `num_blocks` whole blocks (checked
                // above), every bit pattern is a valid block, and `read_unaligned`
                // does not require `data` to be aligned.
                let block = unsafe { std::ptr::read_unaligned(blocks_ptr.add(i)) };
                let deq = block.dequantize();
                result.extend_from_slice(&deq[..block_size.min(elem_count - result.len())]);
            }

            result.truncate(elem_count);
            Ok(result)
        }
        GgmlDType::Q4K => anyhow::bail!(
            "Dequantization for Q4K is not available: ggml-quants 0.1.0 implements it as `todo!()`, which would panic"
        ),
        GgmlDType::Q8_0 => {
            let block_size = <Q8_0 as DataBlock>::COUNT;
            let num_blocks = elem_count.div_ceil(block_size);
            let expected_bytes = num_blocks.saturating_mul(std::mem::size_of::<Q8_0>());

            if data.len() < expected_bytes {
                anyhow::bail!(
                    "Insufficient data for Q8_0: got {} bytes, need {} bytes",
                    data.len(),
                    expected_bytes
                );
            }

            let mut result = Vec::with_capacity(elem_count);
            let blocks_ptr = data.as_ptr() as *const Q8_0;

            for i in 0..num_blocks {
                // SAFETY: `data` holds at least `num_blocks` whole blocks (checked
                // above), every bit pattern is a valid block, and `read_unaligned`
                // does not require `data` to be aligned.
                let block = unsafe { std::ptr::read_unaligned(blocks_ptr.add(i)) };
                let deq = block.dequantize();
                result.extend_from_slice(&deq[..block_size.min(elem_count - result.len())]);
            }

            result.truncate(elem_count);
            Ok(result)
        }
        _ => anyhow::bail!("Dequantization for {:?} not yet implemented", dtype),
    }
}

/// Quantize F32 tensor to GGML quantized format
///
/// # Arguments
/// * `data` - F32 values to quantize
/// * `dtype` - Target quantization format
///
/// # Returns
/// Vector of quantized bytes
pub fn quantize_tensor(data: &[f32], dtype: GgmlDType) -> Result<Vec<u8>> {
    use ggml_quants::DataBlock; // Import trait for COUNT constant

    match dtype {
        GgmlDType::Q4_0 => {
            let block_size = <Q4_0 as DataBlock>::COUNT;
            let num_blocks = (data.len() + block_size - 1) / block_size;
            let mut result = Vec::with_capacity(num_blocks * std::mem::size_of::<Q4_0>());

            for chunk in data.chunks(block_size) {
                // Pad chunk to block_size if needed
                let mut padded = [0.0f32; 32]; // Q4_0::COUNT
                padded[..chunk.len()].copy_from_slice(chunk);

                let block = Q4_0::quantize(&padded);
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        &block as *const Q4_0 as *const u8,
                        std::mem::size_of::<Q4_0>(),
                    )
                };
                result.extend_from_slice(bytes);
            }

            Ok(result)
        }
        GgmlDType::Q4K => anyhow::bail!(
            "Quantization for Q4K is not available: ggml-quants 0.1.0 implements it as `todo!()`, which would panic"
        ),
        GgmlDType::Q8_0 => {
            let block_size = <Q8_0 as DataBlock>::COUNT;
            let num_blocks = (data.len() + block_size - 1) / block_size;
            let mut result = Vec::with_capacity(num_blocks * std::mem::size_of::<Q8_0>());

            for chunk in data.chunks(block_size) {
                let mut padded = [0.0f32; 32]; // Q8_0::COUNT
                padded[..chunk.len()].copy_from_slice(chunk);

                let block = Q8_0::quantize(&padded);
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        &block as *const Q8_0 as *const u8,
                        std::mem::size_of::<Q8_0>(),
                    )
                };
                result.extend_from_slice(bytes);
            }

            Ok(result)
        }
        _ => anyhow::bail!("Quantization for {:?} not yet implemented", dtype),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_round_trip_q4_0() {
        let data: Vec<f32> = (0..256).map(|i| (i as f32) / 256.0).collect();
        let quantized = quantize_tensor(&data, GgmlDType::Q4_0).unwrap();
        let dequantized = dequantize_tensor(&quantized, GgmlDType::Q4_0, 256).unwrap();

        assert_eq!(data.len(), dequantized.len());

        // Check approximate equality (quantization loses precision)
        for (orig, deq) in data.iter().zip(dequantized.iter()) {
            let error = (orig - deq).abs();
            assert!(error < 0.1, "Error too large: {} vs {}", orig, deq);
        }
    }

    #[test]
    fn test_round_trip_q8_0() {
        let data: Vec<f32> = (0..256).map(|i| (i as f32) / 256.0).collect();
        let quantized = quantize_tensor(&data, GgmlDType::Q8_0).unwrap();
        let dequantized = dequantize_tensor(&quantized, GgmlDType::Q8_0, 256).unwrap();

        assert_eq!(data.len(), dequantized.len());

        // Q8_0 should have much better precision than Q4_0
        for (orig, deq) in data.iter().zip(dequantized.iter()) {
            let error = (orig - deq).abs();
            assert!(error < 0.01, "Error too large: {} vs {}", orig, deq);
        }
    }

    /// The input is plain bytes, so it may start at any address.
    #[test]
    fn dequantize_accepts_input_at_any_address() {
        let data: Vec<f32> = (0..64).map(|i| (i as f32) / 64.0).collect();
        for dtype in [GgmlDType::Q4_0, GgmlDType::Q8_0] {
            let quantized = quantize_tensor(&data, dtype).unwrap();
            let expected = dequantize_tensor(&quantized, dtype, 64).unwrap();

            let mut buf = vec![0u8; quantized.len() + 2];
            for start in [0, 1] {
                buf[start..start + quantized.len()].copy_from_slice(&quantized);
                let got = dequantize_tensor(&buf[start..start + quantized.len()], dtype, 64);
                assert_eq!(got.unwrap(), expected, "{dtype:?} at offset {start}");
            }
        }
    }

    /// An element count far past the data is an error, including one whose byte
    /// size does not fit in `usize`.
    #[test]
    fn dequantize_of_a_huge_element_count_is_an_error() {
        for dtype in [GgmlDType::Q4_0, GgmlDType::Q8_0] {
            for elem_count in [usize::MAX, usize::MAX - 31] {
                assert!(
                    dequantize_tensor(&[0u8; 64], dtype, elem_count).is_err(),
                    "{dtype:?} {elem_count}"
                );
            }
        }
    }

    #[test]
    fn test_dtype_properties() {
        assert_eq!(GgmlDType::Q4_0.block_size(), 32);
        assert_eq!(GgmlDType::Q4K.block_size(), 256);
        assert_eq!(GgmlDType::Q4_0.name(), "Q4_0");
        assert_eq!(GgmlDType::from_u32(12), Some(GgmlDType::Q4K));
    }

    /// Every dtype `dequantize_tensor` has no arm for (the hole at its `_` arm).
    const DEQUANT_HOLES: [GgmlDType; 12] = [
        GgmlDType::F32,
        GgmlDType::F16,
        GgmlDType::Q4_1,
        GgmlDType::Q5_0,
        GgmlDType::Q5_1,
        GgmlDType::Q8_1,
        GgmlDType::Q2K,
        GgmlDType::Q3K,
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
        GgmlDType::Q8K,
    ];

    /// The unsupported-dtype hole in `dequantize_tensor` is a typed error that names the dtype, for every
    /// dtype it has no arm for, and never a panic (the `todo!` it once was is gone: ROADMAP, 2026-09-02).
    #[test]
    fn dequantize_of_an_unsupported_dtype_is_an_error_naming_it() {
        for dtype in DEQUANT_HOLES {
            let err = dequantize_tensor(&[0u8; 512], dtype, 64)
                .expect_err("an unsupported dtype must be an error, not a value");
            let msg = err.to_string();
            assert!(msg.contains(&format!("{dtype:?}")), "{dtype:?}: {msg}");
            assert!(
                msg.contains("not yet implemented") || msg.contains("not available"),
                "{dtype:?}: {msg}"
            );
        }
    }

    /// The same for `quantize_tensor`.
    #[test]
    fn quantize_of_an_unsupported_dtype_is_an_error_naming_it() {
        for dtype in DEQUANT_HOLES {
            let err = quantize_tensor(&[0.5f32; 256], dtype)
                .expect_err("an unsupported dtype must be an error, not a value");
            let msg = err.to_string();
            assert!(msg.contains(&format!("{dtype:?}")), "{dtype:?}: {msg}");
        }
    }

    /// Positive control for the two tests above: the dtypes that DO have an arm succeed on the same inputs
    /// shape, so the errors are about the dtype and not about the input.
    #[test]
    fn the_supported_dtypes_are_not_in_the_hole_list() {
        for dtype in [GgmlDType::Q4_0, GgmlDType::Q8_0] {
            assert!(!DEQUANT_HOLES.contains(&dtype));
            let q = quantize_tensor(&[0.25f32; 256], dtype).expect("supported dtype quantizes");
            dequantize_tensor(&q, dtype, 256).expect("supported dtype dequantizes");
        }
    }
}
