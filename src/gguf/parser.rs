// SPDX-License-Identifier: MIT OR Apache-2.0
//! GGUF header, metadata and tensor directory, read by `mlmf-gguf` into this crate's own shapes.
//!
//! `mlmf-gguf` reads GGUF v2 and v3 and refuses every other version by name. What this module adds is the set of
//! conditions under which this crate refuses to use what was read:
//!
//! - the whole header, when a metadata value has a type the reader does not know (the keys after it cannot be found) or
//!   is a string that is not UTF-8;
//! - the tensor directory alone (metadata stays), when it cannot be read, when a tensor in it cannot be described (an
//!   unknown or ragged type), or when `general.alignment` is declared but unusable, so offsets would be guesses.

use anyhow::{Result, bail};
use mlmf_core::{
    DeclaredType, Encoding, MetaValue, MetadataSource, Report, TensorContainer, TensorDescriptor,
    UnrecognizedKind,
};
use mlmf_ggml::GgmlType;
use mlmf_gguf::cursor::Cursor;
use mlmf_gguf::{GgufMetadata, ValueType, parse_header};
use std::collections::{HashMap, HashSet};

/// The most metadata keys a file may declare. Real files declare a few dozen.
const MAX_METADATA_KEYS: u64 = 65_536;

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

/// Parsed GGUF tensor information
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// The tensor's name, such as `token_embd.weight`.
    pub name: String,
    /// Dimension sizes in the order the file lists them.
    pub dimensions: Vec<u64>,
    /// The `ggml_type` number the file declares.
    pub tensor_type: u32,
    /// Where the tensor's bytes start, counted from [`GGUFHeader::tensor_data_offset`].
    pub offset: u64,
}

/// Parsed GGUF header and metadata
#[derive(Debug)]
pub struct GGUFHeader {
    /// The container version: 2 or 3.
    pub version: u32,
    /// How many tensors the file declares.
    pub tensor_count: u64,
    /// Metadata values by key. A repeated key keeps its first value.
    pub metadata: HashMap<String, MetadataValue>,
    /// The tensor directory, in file order. A repeated tensor name keeps its first record.
    pub tensor_infos: Vec<TensorInfo>,
    /// Where tensor data starts, counted from the start of the file.
    pub tensor_data_offset: u64,
    /// `general.alignment` when it is a usable `u32`, otherwise 32.
    pub alignment: u64,
}

/// What [`parse_gguf`] read.
#[derive(Debug)]
pub struct Parsed {
    /// The header. Its tensor fields are empty when `tensor_refusal` is set.
    pub header: GGUFHeader,
    /// Why the tensor directory cannot be used.
    pub tensor_refusal: Option<String>,
    /// Whether a metadata key is declared more than once.
    pub repeated_keys: bool,
}

/// Read a GGUF file from its bytes.
///
/// # Errors
///
/// When the header or the metadata cannot be used. The error is an [`mlmf_gguf::GgufError`] when the reader refused the
/// file, so a caller can tell an unsupported version from a broken file.
pub fn parse_gguf(data: &[u8]) -> Result<Parsed> {
    let declared = parse_header(&mut Cursor::new(data))?.kv_count;
    if declared > MAX_METADATA_KEYS {
        bail!("{declared} metadata keys declared; at most {MAX_METADATA_KEYS} are read");
    }
    let (meta, report) = GgufMetadata::parse(data, "GGUF")?;
    if !meta.index_complete() {
        bail!("{}", unreadable_value(&report));
    }
    let header = *meta.header();
    let mut metadata = HashMap::new();
    for (key, value) in meta.entries() {
        metadata.insert(key.to_string(), convert(key, value)?);
    }
    let repeated_keys = metadata.len() as u64 != header.kv_count;

    let (tensor_infos, tensor_data_offset, tensor_refusal) = match directory(data, &meta) {
        Ok((infos, start)) => (infos, start, None),
        Err(why) => (Vec::new(), 0, Some(why.to_string())),
    };

    Ok(Parsed {
        header: GGUFHeader {
            version: header.version,
            tensor_count: header.tensor_count,
            metadata,
            tensor_infos,
            tensor_data_offset,
            alignment: meta.alignment(),
        },
        tensor_refusal,
        repeated_keys,
    })
}

/// The message for a metadata block the reader stopped in: it names the key and the type code.
fn unreadable_value(report: &Report) -> String {
    let found = report.entries().iter().find_map(|e| match &e.kind {
        UnrecognizedKind::MetadataKey {
            key,
            value: Some(MetaValue::U32(code)),
            reason: None,
        } if ValueType::from_code(*code).is_none() => Some(format!("`{key}` has type {code}")),
        _ => None,
    });
    format!(
        "Invalid metadata value type: {}",
        found.as_deref().unwrap_or("unknown")
    )
}

/// An unsigned integer in this crate's shape; `None` for any other kind.
fn unsigned(value: &MetaValue) -> Option<MetadataValue> {
    use MetadataValue as M;
    Some(match value {
        MetaValue::U8(x) => M::UInt8(*x),
        MetaValue::U16(x) => M::UInt16(*x),
        MetaValue::U32(x) => M::UInt32(*x),
        MetaValue::U64(x) => M::UInt64(*x),
        _ => return None,
    })
}

/// A signed integer in this crate's shape; `None` for any other kind.
fn signed(value: &MetaValue) -> Option<MetadataValue> {
    use MetadataValue as M;
    Some(match value {
        MetaValue::I8(x) => M::Int8(*x),
        MetaValue::I16(x) => M::Int16(*x),
        MetaValue::I32(x) => M::Int32(*x),
        MetaValue::I64(x) => M::Int64(*x),
        _ => return None,
    })
}

/// A float, bool or string in this crate's shape; `None` for any other kind.
fn plain(value: &MetaValue) -> Option<MetadataValue> {
    use MetadataValue as M;
    Some(match value {
        MetaValue::F32(x) => M::Float32(*x),
        MetaValue::F64(x) => M::Float64(*x),
        MetaValue::Bool(x) => M::Bool(*x),
        MetaValue::String(x) => M::String(x.clone()),
        _ => return None,
    })
}

/// One value in this crate's shape.
fn convert(key: &str, value: &MetaValue) -> Result<MetadataValue> {
    match value {
        MetaValue::Array(xs) => Ok(MetadataValue::Array(
            xs.iter().map(|x| convert(key, x)).collect::<Result<_>>()?,
        )),
        MetaValue::Bytes(_) => bail!("Invalid UTF-8 in GGUF string: `{key}`"),
        other => match unsigned(other)
            .or_else(|| signed(other))
            .or_else(|| plain(other))
        {
            Some(v) => Ok(v),
            None => bail!(
                "`{key}` has a value of kind {} this crate does not read",
                other.kind()
            ),
        },
    }
}

/// The tensor directory and where tensor data starts; an error naming why it cannot be used.
fn directory(data: &[u8], meta: &GgufMetadata<'_>) -> Result<(Vec<TensorInfo>, u64)> {
    match meta.get("general.alignment") {
        None => {}
        Some(MetaValue::U32(a)) if u64::from(*a) == meta.alignment() => {}
        Some(_) => bail!("general.alignment must be a uint32 power of two"),
    }
    let (tensors, report) = mlmf_gguf::parse_tensors(data, meta, "GGUF")?;
    if let Some(why) = omitted(&report, tensors.tensors()) {
        bail!("{why}");
    }
    let start = tensors.data_start();
    let infos = tensors
        .tensors()
        .iter()
        .map(|t| tensor_info(t, start))
        .collect::<Result<_>>()?;
    Ok((infos, start))
}

/// The first tensor the report says is missing from `kept`.
fn omitted(report: &Report, kept: &[TensorDescriptor]) -> Option<String> {
    let kept: HashSet<&str> = kept.iter().map(|t| t.name.as_str()).collect();
    report.entries().iter().find_map(|e| match &e.kind {
        UnrecognizedKind::TensorEncoding {
            name,
            declared: DeclaredType::Code(code),
            ..
        } => Some(format!(
            "tensor `{name}` has ggml type {code}, whose size cannot be computed for its shape"
        )),
        UnrecognizedKind::TensorDeclined { name, reason } if !kept.contains(name.as_str()) => {
            Some(format!("tensor `{name}`: {reason}"))
        }
        _ => None,
    })
}

fn tensor_info(t: &TensorDescriptor, data_start: u64) -> Result<TensorInfo> {
    let tensor_type = match t.encoding {
        Encoding::Blocked(spec) => spec.code,
        Encoding::Dense(_) => match GgmlType::ALL.iter().find(|g| g.encoding() == t.encoding) {
            Some(g) => g.code(),
            None => bail!("tensor `{}` has an encoding with no ggml type code", t.name),
        },
    };
    Ok(TensorInfo {
        name: t.name.clone(),
        dimensions: t.shape.dims().iter().map(|d| *d as u64).collect(),
        tensor_type,
        offset: t.bytes.start - data_start,
    })
}

#[cfg(test)]
mod tests {
    use super::{MetadataValue, parse_gguf};
    use mlmf_gguf::GgufError;

    fn string(b: &mut Vec<u8>, s: &str) {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    }

    /// A v3 file from encoded metadata pairs and `(name, dimensions, type code, offset)` tensor records.
    fn file(pairs: &[(&str, u32, Vec<u8>)], tensors: &[(&str, &[u64], u32, u64)]) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&(pairs.len() as u64).to_le_bytes());
        for (key, ty, payload) in pairs {
            string(&mut b, key);
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(payload);
        }
        for (name, dims, ty, offset) in tensors {
            string(&mut b, name);
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in *dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(&offset.to_le_bytes());
        }
        b.resize(b.len() + 4096, 0);
        b
    }

    fn u32_pair(key: &str, v: u32) -> (&str, u32, Vec<u8>) {
        (key, 4, v.to_le_bytes().to_vec())
    }

    #[test]
    fn tensor_records_keep_their_type_codes_dimensions_and_offsets() {
        // F32 (dense, 0), Q4_0 (blocked, 2) and BF16 (dense, 30).
        let p = parse_gguf(&file(
            &[u32_pair("llama.block_count", 5)],
            &[
                ("a", &[8, 2], 0, 0),
                ("b", &[64], 2, 64),
                ("c", &[4], 30, 128),
            ],
        ))
        .expect("parses");
        assert_eq!(p.tensor_refusal, None);
        assert!(!p.repeated_keys);
        let seen: Vec<_> = p
            .header
            .tensor_infos
            .iter()
            .map(|t| {
                (
                    t.name.as_str(),
                    t.dimensions.clone(),
                    t.tensor_type,
                    t.offset,
                )
            })
            .collect();
        assert_eq!(
            seen,
            [
                ("a", vec![8, 2], 0, 0),
                ("b", vec![64], 2, 64),
                ("c", vec![4], 30, 128)
            ]
        );
        assert_eq!(p.header.tensor_data_offset % p.header.alignment, 0);
        assert!(matches!(
            p.header.metadata.get("llama.block_count"),
            Some(MetadataValue::UInt32(5))
        ));
    }

    #[test]
    fn versions_other_than_2_and_3_are_refused_by_version() {
        for version in [1u32, 4] {
            let mut b = file(&[], &[]);
            b[4..8].copy_from_slice(&version.to_le_bytes());
            let e = parse_gguf(&b).expect_err("refused");
            assert_eq!(
                e.downcast_ref::<GgufError>(),
                Some(&GgufError::UnsupportedVersion { version })
            );
        }
        let mut v2 = file(&[], &[]);
        v2[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(parse_gguf(&v2).expect("v2 parses").header.version, 2);
    }

    #[test]
    fn a_tensor_of_unknown_type_costs_the_directory_and_not_the_metadata() {
        let p = parse_gguf(&file(
            &[u32_pair("k", 1)],
            &[("a", &[8], 0, 0), ("odd", &[8], 200, 64)],
        ))
        .expect("metadata parses");
        let why = p.tensor_refusal.expect("the directory is refused");
        assert!(why.contains("odd") && why.contains("200"), "{why}");
        assert!(p.header.tensor_infos.is_empty());
        assert!(p.header.metadata.contains_key("k"));
    }

    #[test]
    fn a_directory_longer_than_the_file_is_refused_and_the_metadata_kept() {
        let mut b = file(&[u32_pair("k", 1)], &[]);
        b[8..16].copy_from_slice(&1_000_000u64.to_le_bytes());
        let p = parse_gguf(&b).expect("metadata parses");
        assert!(p.tensor_refusal.is_some());
        assert!(p.header.metadata.contains_key("k"));
    }

    #[test]
    fn an_unusable_alignment_refuses_the_directory() {
        for bad in [0u32, 3] {
            let p = parse_gguf(&file(
                &[u32_pair("general.alignment", bad)],
                &[("a", &[8], 0, 0)],
            ))
            .expect("metadata parses");
            let why = p.tensor_refusal.expect("refused");
            assert!(why.contains("general.alignment"), "{why}");
        }
        let p = parse_gguf(&file(
            &[u32_pair("general.alignment", 64)],
            &[("a", &[8], 0, 0)],
        ))
        .expect("parses");
        assert_eq!(p.tensor_refusal, None);
        assert_eq!(p.header.alignment, 64);
    }

    #[test]
    fn a_repeated_key_keeps_the_first_value_and_is_reported() {
        let p = parse_gguf(&file(&[u32_pair("k", 1), u32_pair("k", 2)], &[])).expect("parses");
        assert!(p.repeated_keys);
        assert!(matches!(
            p.header.metadata.get("k"),
            Some(MetadataValue::UInt32(1))
        ));
    }

    #[test]
    fn more_metadata_keys_than_the_limit_are_refused_before_they_are_read() {
        let mut b = file(&[], &[]);
        b[16..24].copy_from_slice(&(super::MAX_METADATA_KEYS + 1).to_le_bytes());
        let e = parse_gguf(&b).expect_err("refused").to_string();
        assert!(e.contains("metadata keys"), "{e}");
    }

    #[test]
    fn a_value_of_unknown_type_is_refused_by_key_and_code() {
        let e = parse_gguf(&file(&[("k", 77, vec![0; 8])], &[]))
            .expect_err("refused")
            .to_string();
        assert!(e.contains("`k`") && e.contains("77"), "{e}");
    }

    #[test]
    fn a_string_that_is_not_utf8_is_refused_by_key() {
        let mut payload = 1u64.to_le_bytes().to_vec();
        payload.push(0xFF);
        let e = parse_gguf(&file(&[("k", 8, payload)], &[]))
            .expect_err("refused")
            .to_string();
        assert!(e.contains("UTF-8") && e.contains("`k`"), "{e}");
    }
}
