// SPDX-License-Identifier: MIT OR Apache-2.0
//! Low-level GGUF format parsing from memory-mapped bytes
//!
//! This module implements direct parsing of GGUF v3 file format according to:
//! https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
//!
//! Key design decisions:
//! - Zero-copy: All parsing uses byte slices, no allocation until necessary
//! - Little-endian only: Models are little-endian by default (big-endian detection TBD)
//! - Every read goes through [`take`]; sizes taken from the file are limits to check, not facts

use anyhow::{Context, Result, bail};
use std::collections::HashMap;

/// GGUF magic number: "GGUF" at byte level (0x47 0x47 0x55 0x46)
const GGUF_MAGIC: u32 = 0x46554747;

/// The GGUF container versions this parser reads. A SET, not an equality.
///
/// **v2 and v3 share one layout**: counts, string lengths and array lengths are `u64`, tensor dimensions `u64`. v3 adds
/// big-endian support and changes nothing this code reads.
///
/// **v1 differs in widths only**: counts, string lengths, array lengths and tensor dimensions are `u32`; the tensor
/// offset is still `u64`, and the metadata value types are the same. Checked on the one v1 file in the local corpus,
/// `tinyllamas-stories-260k-f32.gguf` (48 tensors, 18 KV pairs, a 512-token vocabulary): the last tensor ends exactly
/// at the end of the file. The reader switches widths at each read site on `version >= 2` ([`Wide`]).
///
/// Reading a v1 header gives metadata and the tensor directory (so the tokenizer and counts are available). It does NOT
/// make the file servable: Fuel's loader does not read v1, so the tensors cannot be loaded.
const SUPPORTED_VERSIONS: &[u32] = &[1, 2, 3];

/// Whether a file's counts, lengths and dimensions are `u64` (v2, v3) rather than `u32` (v1).
#[derive(Clone, Copy)]
struct Wide(bool);

impl Wide {
    fn of(version: u32) -> Self {
        Wide(version >= 2)
    }
}

/// A count, string length, array length or dimension at this file's width.
fn read_len(data: &[u8], offset: &mut usize, wide: Wide) -> Result<u64> {
    if wide.0 {
        read_u64(data, offset)
    } else {
        read_u32(data, offset).map(u64::from)
    }
}

/// Default alignment (used if general.alignment not specified)
const DEFAULT_ALIGNMENT: u64 = 32;

/// How deeply metadata arrays may nest.
const MAX_ARRAY_DEPTH: usize = 8;

/// The most elements reserved up front for a list whose length comes from the file. Longer lists grow as they are read.
const MAX_RESERVE: usize = 4096;

fn reserve_for<T>(declared: u64) -> Vec<T> {
    Vec::with_capacity(usize::try_from(declared).map_or(MAX_RESERVE, |n| n.min(MAX_RESERVE)))
}

/// GGUF metadata value types (enum gguf_metadata_value_type)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum MetadataValueType {
    /// Unsigned 8-bit integer.
    UInt8 = 0,
    /// Signed 8-bit integer.
    Int8 = 1,
    /// Unsigned 16-bit integer.
    UInt16 = 2,
    /// Signed 16-bit integer.
    Int16 = 3,
    /// Unsigned 32-bit integer.
    UInt32 = 4,
    /// Signed 32-bit integer.
    Int32 = 5,
    /// 32-bit float.
    Float32 = 6,
    /// One byte, 0 or 1.
    Bool = 7,
    /// A length followed by that many bytes of UTF-8.
    String = 8,
    /// An element type, a length, then that many values of that type.
    Array = 9,
    /// Unsigned 64-bit integer.
    UInt64 = 10,
    /// Signed 64-bit integer.
    Int64 = 11,
    /// 64-bit float.
    Float64 = 12,
}

impl MetadataValueType {
    fn from_u32(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::UInt8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::UInt16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::UInt32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::UInt64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            _ => bail!("Invalid metadata value type: {}", value),
        }
    }
}

/// GGUF metadata value (simplified for our needs)
#[derive(Debug, Clone)]
pub enum MetadataValue {
    /// An unsigned 8-bit integer.
    UInt8(u8),
    /// A signed 8-bit integer.
    Int8(i8),
    /// An unsigned 16-bit integer.
    UInt16(u16),
    /// A signed 16-bit integer.
    Int16(i16),
    /// An unsigned 32-bit integer.
    UInt32(u32),
    /// A signed 32-bit integer.
    Int32(i32),
    /// A 32-bit float.
    Float32(f32),
    /// A boolean.
    Bool(bool),
    /// A UTF-8 string.
    String(String),
    /// An array. The parser reads every element with the type the array declares.
    Array(Vec<MetadataValue>),
    /// An unsigned 64-bit integer.
    UInt64(u64),
    /// A signed 64-bit integer.
    Int64(i64),
    /// A 64-bit float.
    Float64(f64),
}

/// GGUF tensor type (enum ggml_type)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
#[allow(dead_code)]
pub enum TensorType {
    /// 32-bit floats.
    F32 = 0,
    /// 16-bit floats.
    F16 = 1,
    /// 4-bit blocks with a scale per block.
    Q4_0 = 2,
    /// 4-bit blocks with a scale and a minimum per block.
    Q4_1 = 3,
    /// 5-bit blocks with a scale per block.
    Q5_0 = 6,
    /// 5-bit blocks with a scale and a minimum per block.
    Q5_1 = 7,
    /// 8-bit blocks with a scale per block.
    Q8_0 = 8,
    /// 8-bit blocks with extra per-block values beside the scale.
    Q8_1 = 9,
    /// `Q2_K`, a 2-bit k-quant.
    Q2K = 10,
    /// `Q3_K`, a 3-bit k-quant.
    Q3K = 11,
    /// `Q4_K`, a 4-bit k-quant.
    Q4K = 12,
    /// `Q5_K`, a 5-bit k-quant.
    Q5K = 13,
    /// `Q6_K`, a 6-bit k-quant.
    Q6K = 14,
    /// `Q8_K`, an 8-bit k-quant.
    Q8K = 15,
    // ... more quantization types (see spec for full list)
}

/// Parsed GGUF tensor information
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// The tensor's name, such as `token_embd.weight`.
    pub name: String,
    /// Dimension sizes in the order the file lists them.
    pub dimensions: Vec<u64>,
    /// The `ggml_type` number as read from the file; it need not be a type this parser has a name for.
    pub tensor_type: u32,
    /// Where the tensor's bytes start, counted from [`GGUFHeader::tensor_data_offset`].
    pub offset: u64,
}

/// Parsed GGUF header and metadata
#[derive(Debug)]
pub struct GGUFHeader {
    /// The container version: 1, 2 or 3.
    pub version: u32,
    /// How many tensors the file declares.
    pub tensor_count: u64,
    /// Metadata values by key. A repeated key keeps its last value.
    pub metadata: HashMap<String, MetadataValue>,
    /// The tensor directory, in file order.
    pub tensor_infos: Vec<TensorInfo>,
    /// Where tensor data starts, counted from the start of the file.
    pub tensor_data_offset: u64,
    /// `general.alignment` when it is a `u32` value, otherwise 32.
    pub alignment: u64,
}

/// Parse GGUF file from memory-mapped bytes
///
/// This is the main entry point. It parses the entire GGUF structure:
/// 1. Header (magic, version, counts)
/// 2. Metadata key-value pairs
/// 3. Tensor infos
/// 4. Computes tensor_data_offset with alignment
///
/// # Arguments
/// * `data` - Memory-mapped file bytes (entire GGUF file)
///
/// # Returns
/// GGUFHeader with all metadata and tensor offsets ready for zero-copy access
pub fn parse_gguf(data: &[u8]) -> Result<GGUFHeader> {
    let mut offset = 0;

    // Parse header
    let magic = read_u32(data, &mut offset)?;
    if magic != GGUF_MAGIC {
        bail!(
            "Invalid GGUF magic number: 0x{:08X} (expected 0x{:08X})",
            magic,
            GGUF_MAGIC
        );
    }

    let version = read_u32(data, &mut offset)?;
    if !SUPPORTED_VERSIONS.contains(&version) {
        // ⚠️ The message names what is ACCEPTED, derived from the constant. The
        // previous version read "(expected 3)" while the check accepted 2 or 3 —
        // stale from the moment v2 was added, and an error that misreports the
        // accepted set sends a reader to the wrong question.
        bail!(
            "Unsupported GGUF version: {version} (this parser reads {SUPPORTED_VERSIONS:?}). \
             This is a limit of this reader, not a statement that the file is malformed; see \
             SUPPORTED_VERSIONS."
        );
    }

    let wide = Wide::of(version);
    let tensor_count = read_len(data, &mut offset, wide)?;
    let metadata_kv_count = read_len(data, &mut offset, wide)?;

    // Parse metadata
    let mut metadata = HashMap::new();
    for _ in 0..metadata_kv_count {
        let key = read_string(data, &mut offset, wide)?;
        let value_type = MetadataValueType::from_u32(read_u32(data, &mut offset)?)?;
        let value = read_metadata_value(data, &mut offset, value_type, wide, 0)?;
        metadata.insert(key, value);
    }

    // Extract alignment from metadata (default 32)
    let alignment = metadata
        .get("general.alignment")
        .and_then(|v| match v {
            MetadataValue::UInt32(a) => Some(*a as u64),
            _ => None,
        })
        .unwrap_or(DEFAULT_ALIGNMENT);

    if alignment == 0 {
        bail!("general.alignment must not be 0");
    }

    // Parse tensor infos
    let mut tensor_infos = reserve_for(tensor_count);
    for _ in 0..tensor_count {
        let name = read_string(data, &mut offset, wide)?;
        let n_dimensions = read_u32(data, &mut offset)?;

        let mut dimensions = reserve_for(n_dimensions.into());
        for _ in 0..n_dimensions {
            dimensions.push(read_len(data, &mut offset, wide)?);
        }

        let tensor_type = read_u32(data, &mut offset)?;
        let tensor_offset = read_u64(data, &mut offset)?;

        tensor_infos.push(TensorInfo {
            name,
            dimensions,
            tensor_type,
            offset: tensor_offset,
        });
    }

    // Calculate tensor_data_offset with alignment
    // tensor_data starts after header + metadata + tensor_infos + padding
    let tensor_data_offset = align_offset(offset as u64, alignment);

    Ok(GGUFHeader {
        version,
        tensor_count,
        metadata,
        tensor_infos,
        tensor_data_offset,
        alignment,
    })
}

/// Align offset to next multiple of alignment
fn align_offset(offset: u64, alignment: u64) -> u64 {
    offset + (alignment - (offset % alignment)) % alignment
}

/// The next `len` bytes, advancing `offset`; an error if the data ends first.
fn take<'a>(data: &'a [u8], offset: &mut usize, len: usize, what: &str) -> Result<&'a [u8]> {
    let Some(bytes) = offset
        .checked_add(len)
        .and_then(|end| data.get(*offset..end))
    else {
        bail!("Unexpected EOF reading {what} at offset {}", *offset);
    };
    *offset += len;
    Ok(bytes)
}

/// The next `N` bytes as an array.
fn take_array<const N: usize>(data: &[u8], offset: &mut usize, what: &str) -> Result<[u8; N]> {
    let mut out = [0; N];
    out.copy_from_slice(take(data, offset, N, what)?);
    Ok(out)
}

/// Read u32 (little-endian)
fn read_u32(data: &[u8], offset: &mut usize) -> Result<u32> {
    take_array(data, offset, "u32").map(u32::from_le_bytes)
}

/// Read u64 (little-endian)
fn read_u64(data: &[u8], offset: &mut usize) -> Result<u64> {
    take_array(data, offset, "u64").map(u64::from_le_bytes)
}

/// Read f32 (little-endian)
fn read_f32(data: &[u8], offset: &mut usize) -> Result<f32> {
    take_array(data, offset, "f32").map(f32::from_le_bytes)
}

/// Read f64 (little-endian)
fn read_f64(data: &[u8], offset: &mut usize) -> Result<f64> {
    take_array(data, offset, "f64").map(f64::from_le_bytes)
}

/// Read string (length at the file's width + UTF-8 bytes)
fn read_string(data: &[u8], offset: &mut usize, wide: Wide) -> Result<String> {
    let len = usize::try_from(read_len(data, offset, wide)?).context("GGUF string length")?;
    let bytes = take(data, offset, len, "string")?;
    String::from_utf8(bytes.to_vec()).context("Invalid UTF-8 in GGUF string")
}

/// Read metadata value (recursive for arrays, `depth` arrays deep)
fn read_metadata_value(
    data: &[u8],
    offset: &mut usize,
    value_type: MetadataValueType,
    wide: Wide,
    depth: usize,
) -> Result<MetadataValue> {
    match value_type {
        MetadataValueType::UInt8 => {
            let [value] = take_array(data, offset, "UInt8")?;
            Ok(MetadataValue::UInt8(value))
        }
        MetadataValueType::Int8 => {
            take_array(data, offset, "Int8").map(|b| MetadataValue::Int8(i8::from_le_bytes(b)))
        }
        MetadataValueType::UInt16 => {
            take_array(data, offset, "UInt16").map(|b| MetadataValue::UInt16(u16::from_le_bytes(b)))
        }
        MetadataValueType::Int16 => {
            take_array(data, offset, "Int16").map(|b| MetadataValue::Int16(i16::from_le_bytes(b)))
        }
        MetadataValueType::UInt32 => Ok(MetadataValue::UInt32(read_u32(data, offset)?)),
        MetadataValueType::Int32 => {
            let value = read_u32(data, offset)?;
            Ok(MetadataValue::Int32(value as i32))
        }
        MetadataValueType::Float32 => Ok(MetadataValue::Float32(read_f32(data, offset)?)),
        MetadataValueType::Bool => {
            let [value] = take_array(data, offset, "Bool")?;
            if value > 1 {
                bail!("Invalid bool value: {} (must be 0 or 1)", value);
            }
            Ok(MetadataValue::Bool(value == 1))
        }
        MetadataValueType::String => Ok(MetadataValue::String(read_string(data, offset, wide)?)),
        MetadataValueType::Array => {
            if depth >= MAX_ARRAY_DEPTH {
                bail!("GGUF metadata arrays nest deeper than {MAX_ARRAY_DEPTH}");
            }
            let element_type = MetadataValueType::from_u32(read_u32(data, offset)?)?;
            let len = read_len(data, offset, wide)?;
            let mut array = reserve_for(len);
            for _ in 0..len {
                array.push(read_metadata_value(
                    data,
                    offset,
                    element_type,
                    wide,
                    depth + 1,
                )?);
            }
            Ok(MetadataValue::Array(array))
        }
        MetadataValueType::UInt64 => Ok(MetadataValue::UInt64(read_u64(data, offset)?)),
        MetadataValueType::Int64 => {
            let value = read_u64(data, offset)?;
            Ok(MetadataValue::Int64(value as i64))
        }
        MetadataValueType::Float64 => Ok(MetadataValue::Float64(read_f64(data, offset)?)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_align_offset() {
        assert_eq!(align_offset(0, 32), 0);
        assert_eq!(align_offset(1, 32), 32);
        assert_eq!(align_offset(31, 32), 32);
        assert_eq!(align_offset(32, 32), 32);
        assert_eq!(align_offset(33, 32), 64);
    }

    #[test]
    fn test_read_primitives() {
        let data = vec![
            0x12, 0x34, 0x56, 0x78, // u32: 0x78563412 (little-endian)
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, // u64
        ];

        let mut offset = 0;
        assert_eq!(read_u32(&data, &mut offset).unwrap(), 0x78563412);
        assert_eq!(offset, 4);

        assert_eq!(read_u64(&data, &mut offset).unwrap(), 0x0807060504030201u64);
        assert_eq!(offset, 12);
    }

    #[test]
    fn test_read_string() {
        let mut data = vec![
            0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // length = 5
        ];
        data.extend_from_slice(b"hello");

        let mut offset = 0;
        assert_eq!(
            read_string(&data, &mut offset, Wide(true)).unwrap(),
            "hello"
        );
        assert_eq!(offset, 8 + 5);
    }
}

#[cfg(test)]
mod version_gate_tests {
    use super::{SUPPORTED_VERSIONS, parse_gguf};

    fn header_declaring(version: u32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&version.to_le_bytes());
        // Zero tensors and zero KV pairs: enough for an ACCEPTED version to get
        // past the gate, so the test discriminates the gate from a parse failure.
        if version >= 2 {
            b.extend_from_slice(&0u64.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
        } else {
            b.extend_from_slice(&0u32.to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes());
        }
        b
    }

    /// ⚠️ THE MESSAGE MUST NAME THE ACCEPTED SET, AND MUST DERIVE IT.
    ///
    /// It previously read "(expected 3)" while the check accepted 2 or 3 — stale
    /// from the moment v2 was added, because the message named a constant that
    /// was no longer the rule. An error that misreports the accepted set sends a
    /// reader to the wrong question: they go looking for a corrupt file.
    #[test]
    fn a_refused_version_is_told_what_is_accepted() {
        let err = parse_gguf(&header_declaring(4))
            .expect_err("a version this parser does not know must be refused")
            .to_string();
        assert!(
            err.contains('4'),
            "the error must name the version it saw: {err}"
        );
        for v in SUPPORTED_VERSIONS {
            assert!(
                err.contains(&v.to_string()),
                "the error must name every accepted version, so it cannot go stale                  against the constant: {v} missing from {err}"
            );
        }
        // Asserted POSITIVELY. The first version of this was
        // `!err.contains("malformed")`, which FAILS on a message that uses the
        // word in a negation: the assertion's FORM did not match its intent, and
        // a substring check cannot see a "not".
        assert!(
            err.contains("limit of this reader"),
            "refusing a version is a limit of THIS READER, and the message must say \n             so -- three lanes called this same file 'unreadable' in one exchange, \n             which is how a 512-token vocabulary went uncounted: {err}"
        );
    }

    /// The control. Without it the assertion above is satisfied by a parser that
    /// refuses everything, and "v1 is refused" would carry no information.
    #[test]
    fn every_supported_version_gets_past_the_gate() {
        for v in SUPPORTED_VERSIONS {
            let parsed = parse_gguf(&header_declaring(*v));
            assert!(
                parsed.is_ok(),
                "version {v} is in SUPPORTED_VERSIONS and must not be refused: {:?}",
                parsed.err()
            );
        }
    }
}

#[cfg(test)]
mod v1_tests {
    use super::{MetadataValue, parse_gguf};

    /// A GGUF v1 file: counts, string lengths, array lengths and tensor dimensions are `u32` (the tensor offset stays
    /// `u64`). Layout verified on the corpus file `tinyllamas-stories-260k-f32.gguf` (its last tensor ends exactly at the
    /// end of the file): one string KV, one string-array KV, one `u32` KV, two tensors.
    fn v1_file() -> Vec<u8> {
        let s = |b: &mut Vec<u8>, t: &str| {
            b.extend_from_slice(&(t.len() as u32).to_le_bytes());
            b.extend_from_slice(t.as_bytes());
        };
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&2u32.to_le_bytes()); // tensors
        b.extend_from_slice(&3u32.to_le_bytes()); // kv pairs
        s(&mut b, "general.architecture");
        b.extend_from_slice(&8u32.to_le_bytes()); // string
        s(&mut b, "llama");
        s(&mut b, "tokenizer.ggml.tokens");
        b.extend_from_slice(&9u32.to_le_bytes()); // array
        b.extend_from_slice(&8u32.to_le_bytes()); // of strings
        b.extend_from_slice(&2u32.to_le_bytes()); // length (u32 in v1)
        s(&mut b, "<s>");
        s(&mut b, "hi");
        s(&mut b, "llama.block_count");
        b.extend_from_slice(&4u32.to_le_bytes()); // u32
        b.extend_from_slice(&5u32.to_le_bytes());
        for (name, dims, off) in [
            ("a.weight", vec![64u32, 8], 0u64),
            ("b.weight", vec![8u32], 2048),
        ] {
            s(&mut b, name);
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in &dims {
                b.extend_from_slice(&d.to_le_bytes()); // dims are u32 in v1
            }
            b.extend_from_slice(&0u32.to_le_bytes()); // F32
            b.extend_from_slice(&off.to_le_bytes()); // offset is u64
        }
        b
    }

    #[test]
    fn a_v1_header_reads_counts_strings_arrays_and_tensor_infos_at_u32_widths() {
        let h = parse_gguf(&v1_file()).expect("a v1 file must parse");
        assert_eq!(h.version, 1);
        assert_eq!(h.tensor_count, 2);
        assert!(matches!(
            h.metadata.get("general.architecture"),
            Some(MetadataValue::String(a)) if a == "llama"
        ));
        assert!(matches!(
            h.metadata.get("tokenizer.ggml.tokens"),
            Some(MetadataValue::Array(v)) if v.len() == 2
        ));
        assert!(matches!(
            h.metadata.get("llama.block_count"),
            Some(MetadataValue::UInt32(5))
        ));
        assert_eq!(h.tensor_infos[0].name, "a.weight");
        assert_eq!(h.tensor_infos[0].dimensions, vec![64, 8]);
        assert_eq!(h.tensor_infos[1].dimensions, vec![8]);
        assert_eq!(h.tensor_infos[1].offset, 2048);
        assert_eq!(h.tensor_data_offset % h.alignment, 0);
    }
}

#[cfg(test)]
mod limit_tests {
    use super::{MAX_ARRAY_DEPTH, parse_gguf};

    /// A v3 file with no tensors and one metadata pair `k` of type `value_type` followed by `payload`.
    fn one_pair(value_type: u32, payload: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // tensors
        b.extend_from_slice(&1u64.to_le_bytes()); // kv pairs
        b.extend_from_slice(&1u64.to_le_bytes());
        b.push(b'k');
        b.extend_from_slice(&value_type.to_le_bytes());
        b.extend_from_slice(payload);
        b
    }

    /// `levels` arrays, each holding the next; the innermost is an empty `u8` array.
    fn nested(levels: usize) -> Vec<u8> {
        let mut p = Vec::new();
        for _ in 1..levels {
            p.extend_from_slice(&9u32.to_le_bytes());
            p.extend_from_slice(&1u64.to_le_bytes());
        }
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&0u64.to_le_bytes());
        one_pair(9, &p)
    }

    #[test]
    fn every_value_type_needs_its_full_width() {
        // (type, width in bytes)
        for (ty, width) in [
            (0u32, 1usize),
            (1, 1),
            (2, 2),
            (3, 2),
            (4, 4),
            (5, 4),
            (6, 4),
            (7, 1),
            (10, 8),
            (11, 8),
            (12, 8),
        ] {
            assert!(parse_gguf(&one_pair(ty, &vec![0; width])).is_ok(), "{ty}");
            for short in 0..width {
                assert!(
                    parse_gguf(&one_pair(ty, &vec![0; short])).is_err(),
                    "type {ty} with {short} bytes"
                );
            }
        }
    }

    #[test]
    fn declared_lengths_longer_than_the_file_are_errors() {
        // A string length.
        assert!(parse_gguf(&one_pair(8, &u64::MAX.to_le_bytes())).is_err());
        // An array length.
        let mut p = 0u32.to_le_bytes().to_vec();
        p.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(parse_gguf(&one_pair(9, &p)).is_err());
        // A tensor count.
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&u64::MAX.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        assert!(parse_gguf(&b).is_err());
        // A dimension count.
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // empty name
        b.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_gguf(&b).is_err());
    }

    #[test]
    fn arrays_nest_up_to_the_limit() {
        assert!(parse_gguf(&nested(MAX_ARRAY_DEPTH)).is_ok());
        assert!(parse_gguf(&nested(MAX_ARRAY_DEPTH + 1)).is_err());
        assert!(parse_gguf(&nested(100_000)).is_err());
    }

    #[test]
    fn an_alignment_of_zero_is_an_error() {
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        let key = "general.alignment";
        b.extend_from_slice(&(key.len() as u64).to_le_bytes());
        b.extend_from_slice(key.as_bytes());
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        assert!(parse_gguf(&b).is_err());
    }
}
