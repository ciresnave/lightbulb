// SPDX-License-Identifier: MIT OR Apache-2.0
//! GGUF weight extraction and manipulation utilities
//!
//! This module provides low-level operations for reading and writing tensor weights
//! in GGUF format, with support for all quantization types.

use super::{GgmlDType, dequantize_tensor};
use crate::gguf::Content;
use anyhow::{Context, Result};

/// Element count and size in bytes of a tensor with these dimensions, or an error when either does not fit in
/// `usize`.
fn tensor_extent(name: &str, dtype: GgmlDType, dimensions: &[u64]) -> Result<(usize, usize)> {
    dimensions
        .iter()
        .try_fold(1u64, |count, &dim| count.checked_mul(dim))
        .and_then(|count| usize::try_from(count).ok())
        .and_then(|count| {
            let bytes = count
                .div_ceil(dtype.block_size())
                .checked_mul(dtype.type_size())?;
            Some((count, bytes))
        })
        .with_context(|| format!("Tensor {name} is too large: dimensions {dimensions:?}"))
}

/// Extract a tensor's raw bytes from GGUF
///
/// # Arguments
///
/// * `content` - GGUF content (memory-mapped)
/// * `tensor_name` - Name of tensor to extract
///
/// # Returns
///
/// Tuple of (quantized bytes, dtype, shape)
pub fn extract_tensor_bytes<'a>(
    content: &'a Content,
    tensor_name: &str,
) -> Result<(&'a [u8], GgmlDType, Vec<u64>)> {
    // Find tensor info
    let tensor_info = content
        .lightning_tensor_infos()?
        .iter()
        .find(|t| t.name == tensor_name)
        .with_context(|| format!("Tensor not found: {}", tensor_name))?;

    // Get dtype
    let dtype = GgmlDType::from_u32(tensor_info.tensor_type)
        .with_context(|| format!("Unknown quantization type: {}", tensor_info.tensor_type))?;

    let (_, tensor_size_bytes) = tensor_extent(tensor_name, dtype, &tensor_info.dimensions)?;

    // Extract bytes from mmap
    let mmap = content.raw_mmap();
    let data_offset = content.tensor_data_offset()?;
    let bytes = data_offset
        .checked_add(tensor_info.offset)
        .and_then(|start| usize::try_from(start).ok())
        .and_then(|start| mmap.get(start..start.checked_add(tensor_size_bytes)?))
        .with_context(|| {
            format!(
                "Tensor {} extends beyond file: data_offset={}, tensor_offset={}, size={}, file_size={}",
                tensor_name,
                data_offset,
                tensor_info.offset,
                tensor_size_bytes,
                mmap.len()
            )
        })?;

    Ok((bytes, dtype, tensor_info.dimensions.clone()))
}

/// Extract and dequantize a tensor to F32
///
/// # Arguments
///
/// * `content` - GGUF content (memory-mapped)
/// * `tensor_name` - Name of tensor to extract
///
/// # Returns
///
/// Tuple of (F32 weights, shape)
pub fn extract_tensor_f32(content: &Content, tensor_name: &str) -> Result<(Vec<f32>, Vec<u64>)> {
    let (bytes, dtype, shape) = extract_tensor_bytes(content, tensor_name)?;
    let (elem_count, _) = tensor_extent(tensor_name, dtype, &shape)?;

    let weights = dequantize_tensor(bytes, dtype, elem_count)
        .with_context(|| format!("Failed to dequantize tensor: {}", tensor_name))?;

    Ok((weights, shape))
}

/// Apply a mask to F32 weights (zero out pruned weights)
///
/// # Arguments
///
/// * `weights` - F32 weights (will be modified in-place)
/// * `mask` - Boolean mask (true = keep, false = prune)
///
/// # Returns
///
/// Number of weights pruned
pub fn apply_mask_inplace(weights: &mut [f32], mask: &[bool]) -> Result<usize> {
    if weights.len() != mask.len() {
        anyhow::bail!(
            "Weight and mask size mismatch: weights={}, mask={}",
            weights.len(),
            mask.len()
        );
    }

    let mut pruned_count = 0;
    for (weight, &keep) in weights.iter_mut().zip(mask.iter()) {
        if !keep {
            *weight = 0.0;
            pruned_count += 1;
        }
    }

    Ok(pruned_count)
}

/// Get list of all tensor names in GGUF
pub fn list_tensor_names(content: &Content) -> Result<Vec<String>> {
    Ok(content
        .lightning_tensor_infos()?
        .iter()
        .map(|t| t.name.clone())
        .collect())
}

/// Get total model size in bytes
pub fn calculate_model_size(content: &Content) -> Result<usize> {
    let mut total_bytes = 0usize;

    for tensor_info in content.lightning_tensor_infos()? {
        if let Some(dtype) = GgmlDType::from_u32(tensor_info.tensor_type) {
            let (_, bytes) = tensor_extent(&tensor_info.name, dtype, &tensor_info.dimensions)?;
            total_bytes = total_bytes
                .checked_add(bytes)
                .context("Total tensor size is too large")?;
        }
    }

    Ok(total_bytes)
}

/// Tensor metadata for inspection
#[derive(Debug, Clone)]
pub struct TensorMetadata {
    /// Tensor name.
    pub name: String,
    /// Storage type.
    pub dtype: GgmlDType,
    /// Dimensions, as listed in the file.
    pub shape: Vec<u64>,
    /// Number of elements.
    pub elem_count: usize,
    /// Size of the data in bytes, computed from the type and element count.
    pub size_bytes: usize,
}

/// Get metadata for all tensors in GGUF
///
/// Tensors with an unknown storage type are skipped.
pub fn get_all_tensor_metadata(content: &Content) -> Result<Vec<TensorMetadata>> {
    content
        .lightning_tensor_infos()?
        .iter()
        .filter_map(|tensor_info| {
            let dtype = GgmlDType::from_u32(tensor_info.tensor_type)?;
            Some(
                tensor_extent(&tensor_info.name, dtype, &tensor_info.dimensions).map(
                    |(elem_count, size_bytes)| TensorMetadata {
                        name: tensor_info.name.clone(),
                        dtype,
                        shape: tensor_info.dimensions.clone(),
                        elem_count,
                        size_bytes,
                    },
                ),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A GGUF with one F32 tensor `t` of these dimensions at this offset, followed by 64 bytes of data.
    fn one_tensor_file(dimensions: &[u64], offset: u64) -> (tempfile::NamedTempFile, Content) {
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes()); // version
        b.extend_from_slice(&1u64.to_le_bytes()); // tensor count
        b.extend_from_slice(&0u64.to_le_bytes()); // metadata count
        b.extend_from_slice(&1u64.to_le_bytes()); // name length
        b.push(b't');
        b.extend_from_slice(&(dimensions.len() as u32).to_le_bytes());
        for dim in dimensions {
            b.extend_from_slice(&dim.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&offset.to_le_bytes());
        b.resize(b.len().next_multiple_of(32) + 64, 0);

        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), b).unwrap();
        let content = Content::read(file.path()).unwrap();
        (file, content)
    }

    #[test]
    fn tensor_inside_the_file_is_extracted() {
        let (_file, content) = one_tensor_file(&[4, 4], 0);
        assert_eq!(extract_tensor_bytes(&content, "t").unwrap().0.len(), 64);
        assert_eq!(calculate_model_size(&content).unwrap(), 64);
        assert_eq!(get_all_tensor_metadata(&content).unwrap()[0].elem_count, 16);
    }

    #[test]
    fn tensor_too_large_to_count_is_an_error() {
        // The element count overflows; then the count fits and the byte size does not.
        for dimensions in [&[u64::MAX, 2][..], &[u64::MAX / 2][..]] {
            let (_file, content) = one_tensor_file(dimensions, 0);
            assert!(
                extract_tensor_bytes(&content, "t").is_err(),
                "{dimensions:?}"
            );
            assert!(calculate_model_size(&content).is_err(), "{dimensions:?}");
            assert!(get_all_tensor_metadata(&content).is_err(), "{dimensions:?}");
        }
    }

    #[test]
    fn tensor_past_the_end_of_the_file_is_an_error() {
        for offset in [64, u64::MAX, u64::MAX - 63] {
            let (_file, content) = one_tensor_file(&[4, 4], offset);
            assert!(extract_tensor_bytes(&content, "t").is_err(), "{offset}");
        }
    }

    #[test]
    fn test_mask_application() {
        let mut weights = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let mask = vec![true, false, true, false, true];

        let pruned = apply_mask_inplace(&mut weights, &mask).unwrap();

        assert_eq!(pruned, 2);
        assert_eq!(weights, vec![1.0, 0.0, 3.0, 0.0, 5.0]);
    }

    #[test]
    fn test_mask_mismatch() {
        let mut weights = vec![1.0, 2.0, 3.0];
        let mask = vec![true, false];

        let result = apply_mask_inplace(&mut weights, &mask);
        assert!(result.is_err());
    }
}
