//! GGUF (llama.cpp): a header, metadata key-value pairs, tensor descriptions,
//! padding to the alignment, then tensor data. Layout from the GGUF spec in
//! the ggml repository (docs/gguf.md).

use attunellm_core::{TensorInfo, WeightError};
use attunellm_quant::NumberFormat;

use crate::index::TensorIndex;
use crate::reader::{ByteReader, to_usize};

const MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;

// Metadata value types from the GGUF spec.
const TYPE_UINT8: u32 = 0;
const TYPE_INT8: u32 = 1;
const TYPE_UINT16: u32 = 2;
const TYPE_INT16: u32 = 3;
const TYPE_UINT32: u32 = 4;
const TYPE_INT32: u32 = 5;
const TYPE_FLOAT32: u32 = 6;
const TYPE_BOOL: u32 = 7;
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;
const TYPE_UINT64: u32 = 10;
const TYPE_INT64: u32 = 11;
const TYPE_FLOAT64: u32 = 12;

/// Maps a ggml tensor type number (`enum ggml_type` in ggml.h) to a format.
fn format_of(ggml_type: u32) -> Option<NumberFormat> {
    match ggml_type {
        0 => Some(NumberFormat::F32),
        1 => Some(NumberFormat::F16),
        2 => Some(NumberFormat::Q4_0),
        3 => Some(NumberFormat::Q4_1),
        6 => Some(NumberFormat::Q5_0),
        7 => Some(NumberFormat::Q5_1),
        8 => Some(NumberFormat::Q8_0),
        10 => Some(NumberFormat::Q2_K),
        11 => Some(NumberFormat::Q3_K),
        12 => Some(NumberFormat::Q4_K),
        13 => Some(NumberFormat::Q5_K),
        14 => Some(NumberFormat::Q6_K),
        16 => Some(NumberFormat::IQ2_XXS),
        17 => Some(NumberFormat::IQ2_XS),
        18 => Some(NumberFormat::IQ3_XXS),
        20 => Some(NumberFormat::IQ4_NL),
        21 => Some(NumberFormat::IQ3_S),
        22 => Some(NumberFormat::IQ2_S),
        23 => Some(NumberFormat::IQ4_XS),
        30 => Some(NumberFormat::Bf16),
        39 => Some(NumberFormat::Mxfp4),
        40 => Some(NumberFormat::Nvfp4),
        _ => None,
    }
}

/// Real GGUF files nest arrays one level deep. A limit stops a hostile file
/// from recursing until the stack overflows and the engine crashes.
const MAX_NESTING: u32 = 8;

/// Reads past one metadata value of type `value_type` without keeping it.
/// `depth` counts how many arrays this value sits inside.
fn skip_value(reader: &mut ByteReader, value_type: u32, depth: u32) -> Result<(), WeightError> {
    match value_type {
        TYPE_UINT8 | TYPE_INT8 | TYPE_BOOL => {
            reader.take(1)?;
        }
        TYPE_UINT16 | TYPE_INT16 => {
            reader.take(2)?;
        }
        TYPE_UINT32 | TYPE_INT32 | TYPE_FLOAT32 => {
            reader.take(4)?;
        }
        TYPE_UINT64 | TYPE_INT64 | TYPE_FLOAT64 => {
            reader.take(8)?;
        }
        TYPE_STRING => {
            reader.string()?;
        }
        TYPE_ARRAY => {
            if depth >= MAX_NESTING {
                return Err(WeightError::Malformed(
                    "metadata arrays are nested too deeply".to_string(),
                ));
            }
            let element_type = reader.u32()?;
            let count = reader.u64()?;
            for _ in 0..count {
                skip_value(reader, element_type, depth + 1)?;
            }
        }
        other => {
            return Err(WeightError::Malformed(format!(
                "unknown metadata value type {other}"
            )));
        }
    }
    Ok(())
}

/// Reads one metadata value of type `value_type` as JSON (numbers, booleans,
/// strings, arrays). `depth` counts how many arrays this value sits inside.
fn read_value(
    reader: &mut ByteReader,
    value_type: u32,
    depth: u32,
) -> Result<serde_json::Value, WeightError> {
    use serde_json::Value;
    let mut bytes = |n: usize| -> Result<[u8; 8], WeightError> {
        let mut b = [0u8; 8];
        b[..n].copy_from_slice(reader.take(n)?);
        Ok(b)
    };
    Ok(match value_type {
        TYPE_UINT8 => Value::from(bytes(1)?[0]),
        TYPE_INT8 => Value::from(bytes(1)?[0] as i8),
        TYPE_BOOL => Value::from(bytes(1)?[0] != 0),
        TYPE_UINT16 => {
            let b = bytes(2)?;
            Value::from(u16::from_le_bytes([b[0], b[1]]))
        }
        TYPE_INT16 => {
            let b = bytes(2)?;
            Value::from(i16::from_le_bytes([b[0], b[1]]))
        }
        TYPE_UINT32 => {
            let b = bytes(4)?;
            Value::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        TYPE_INT32 => {
            let b = bytes(4)?;
            Value::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        TYPE_FLOAT32 => {
            let b = bytes(4)?;
            Value::from(f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
        }
        TYPE_UINT64 => Value::from(u64::from_le_bytes(bytes(8)?)),
        TYPE_INT64 => Value::from(i64::from_le_bytes(bytes(8)?)),
        TYPE_FLOAT64 => Value::from(f64::from_le_bytes(bytes(8)?)),
        TYPE_STRING => Value::from(reader.string()?),
        TYPE_ARRAY => {
            if depth >= MAX_NESTING {
                return Err(WeightError::Malformed(
                    "metadata arrays are nested too deeply".to_string(),
                ));
            }
            let element_type = reader.u32()?;
            let count = reader.u64()?;
            let mut items = Vec::new();
            for _ in 0..count {
                items.push(read_value(reader, element_type, depth + 1)?);
            }
            Value::Array(items)
        }
        other => {
            return Err(WeightError::Malformed(format!(
                "unknown metadata value type {other}"
            )));
        }
    })
}

/// Rounds `offset` up to the next multiple of `alignment`.
fn align_up(offset: usize, alignment: usize) -> usize {
    offset.div_ceil(alignment) * alignment
}

/// Reads `kv_count` metadata pairs: the alignment (32 if the file sets
/// none) and every pair as a JSON object (`keep`), or none of them.
fn read_metadata(
    reader: &mut ByteReader,
    kv_count: u64,
    keep: bool,
) -> Result<(usize, serde_json::Map<String, serde_json::Value>), WeightError> {
    let mut alignment = DEFAULT_ALIGNMENT;
    let mut all = serde_json::Map::new();
    for _ in 0..kv_count {
        let key = reader.string()?;
        let value_type = reader.u32()?;
        if key == "general.alignment" && value_type == TYPE_UINT32 {
            alignment = reader.u32()? as usize;
            all.insert(key.to_string(), alignment.into());
        } else if keep {
            all.insert(key.to_string(), read_value(reader, value_type, 0)?);
        } else {
            skip_value(reader, value_type, 0)?;
        }
    }
    if alignment == 0 || !alignment.is_multiple_of(8) {
        return Err(WeightError::Malformed(format!(
            "alignment {alignment} is not a positive multiple of 8"
        )));
    }
    Ok((alignment, all))
}

/// Reads the header and tensor descriptions of a GGUF file and indexes every tensor.
pub fn parse(bytes: &[u8]) -> Result<TensorIndex, WeightError> {
    Ok(parse_with(bytes, false)?.0)
}

/// `parse`, and the file's metadata as a JSON object (`general.architecture`,
/// the model's numbers, `tokenizer.ggml.*`, ...).
pub fn parse_with_metadata(bytes: &[u8]) -> Result<(TensorIndex, serde_json::Value), WeightError> {
    let (index, metadata) = parse_with(bytes, true)?;
    Ok((index, serde_json::Value::Object(metadata)))
}

fn parse_with(
    bytes: &[u8],
    keep: bool,
) -> Result<(TensorIndex, serde_json::Map<String, serde_json::Value>), WeightError> {
    let mut reader = ByteReader::new(bytes);
    if reader.take(4)? != MAGIC {
        return Err(WeightError::Malformed("missing GGUF magic".to_string()));
    }
    let version = reader.u32()?;
    if version != 2 && version != 3 {
        return Err(WeightError::Malformed(format!(
            "GGUF version {version} is not supported"
        )));
    }
    let tensor_count = reader.u64()?;
    let kv_count = reader.u64()?;
    let (alignment, metadata) = read_metadata(&mut reader, kv_count, keep)?;

    // Untrusted counts are never used to pre-allocate: a bad file runs out of
    // bytes and errors instead of exhausting memory.
    let mut described = Vec::new();
    for _ in 0..tensor_count {
        let name = reader.string()?.to_string();
        let n_dims = reader.u32()?;
        let mut dims = Vec::new();
        for _ in 0..n_dims {
            dims.push(to_usize(reader.u64()?)?);
        }
        // GGUF lists the innermost dimension first; the engine uses PyTorch order.
        dims.reverse();
        let ggml_type = reader.u32()?;
        let offset = to_usize(reader.u64()?)?;
        let format = format_of(ggml_type).ok_or_else(|| WeightError::Unsupported {
            tensor: name.clone(),
            kind: format!("ggml type {ggml_type}"),
        })?;
        if !offset.is_multiple_of(alignment) {
            return Err(WeightError::Malformed(format!(
                "tensor `{name}` starts at offset {offset}, not a multiple of {alignment}"
            )));
        }
        described.push((
            TensorInfo {
                name,
                format,
                shape: dims,
            },
            offset,
        ));
    }

    let data_start = align_up(reader.position(), alignment);
    let mut index = TensorIndex::new();
    for (info, offset) in described {
        let len = info.format.bytes_for(info.n_values()).ok_or_else(|| {
            WeightError::Malformed(format!(
                "tensor `{}` is not a whole number of {:?} blocks",
                info.name, info.format
            ))
        })?;
        let start = data_start.saturating_add(offset);
        index.push(info, start..start.saturating_add(len), bytes.len())?;
    }
    Ok((index, metadata))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    /// A GGUF file with the given metadata bytes and one F32 tensor `t` of
    /// shape `[2, 3]` (stored as dims `[3, 2]`) at offset 0.
    fn file(kv_count: u64, metadata: &[u8], alignment: usize) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());
        out.extend_from_slice(metadata);
        string(&mut out, "t");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&3u64.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // F32
        out.extend_from_slice(&0u64.to_le_bytes());
        out.resize(align_up(out.len(), alignment), 0);
        out.extend_from_slice(&[0; 24]); // 6 f32 values
        out
    }

    #[test]
    fn align_up_rounds_to_the_next_multiple() {
        assert_eq!(align_up(0, 32), 0);
        assert_eq!(align_up(1, 32), 32);
        assert_eq!(align_up(32, 32), 32);
        assert_eq!(align_up(416, 32), 416);
        assert_eq!(align_up(417, 32), 448);
    }

    #[test]
    fn reverses_dimensions_and_finds_the_data() {
        let bytes = file(0, &[], 32);
        let index = parse(&bytes).unwrap();
        let (info, range) = index.get("t").unwrap();
        assert_eq!(info.shape, vec![2, 3]);
        assert_eq!(info.format, NumberFormat::F32);
        assert_eq!(range.start % 32, 0);
        assert_eq!(range.len(), 24);
        assert_eq!(range.end, bytes.len());
    }

    /// One metadata pair whose value is a u32.
    fn u32_pair(out: &mut Vec<u8>, key: &str, value: u32) {
        string(out, key);
        out.extend_from_slice(&TYPE_UINT32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn metadata_skips_every_kind_of_value() {
        let mut meta = Vec::new();
        string(&mut meta, "a.u8");
        meta.extend_from_slice(&TYPE_UINT8.to_le_bytes());
        meta.push(7);
        string(&mut meta, "a.f64");
        meta.extend_from_slice(&TYPE_FLOAT64.to_le_bytes());
        meta.extend_from_slice(&1.5f64.to_le_bytes());
        string(&mut meta, "a.name");
        meta.extend_from_slice(&TYPE_STRING.to_le_bytes());
        string(&mut meta, "llama");
        string(&mut meta, "a.tokens");
        meta.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
        meta.extend_from_slice(&TYPE_STRING.to_le_bytes());
        meta.extend_from_slice(&2u64.to_le_bytes());
        string(&mut meta, "hi");
        string(&mut meta, "there");
        let mut reader = ByteReader::new(&meta);
        assert_eq!(read_metadata(&mut reader, 4, false).unwrap().0, 32);
        assert_eq!(reader.position(), meta.len());
        // Kept, as JSON.
        let mut reader = ByteReader::new(&meta);
        let (_, all) = read_metadata(&mut reader, 4, true).unwrap();
        assert_eq!(reader.position(), meta.len());
        assert_eq!(all["a.u8"], 7);
        assert_eq!(all["a.f64"], 1.5);
        assert_eq!(all["a.name"], "llama");
        assert_eq!(all["a.tokens"], serde_json::json!(["hi", "there"]));
    }

    #[test]
    fn metadata_reads_a_custom_alignment() {
        let mut meta = Vec::new();
        u32_pair(&mut meta, "llama.block_count", 30);
        u32_pair(&mut meta, "general.alignment", 64);
        let mut reader = ByteReader::new(&meta);
        assert_eq!(read_metadata(&mut reader, 2, true).unwrap().0, 64);
    }

    #[test]
    fn metadata_rejects_a_bad_alignment() {
        let mut meta = Vec::new();
        u32_pair(&mut meta, "general.alignment", 12);
        let mut reader = ByteReader::new(&meta);
        assert!(matches!(
            read_metadata(&mut reader, 1, false),
            Err(WeightError::Malformed(_))
        ));
    }

    #[test]
    fn metadata_rejects_arrays_nested_too_deeply() {
        let mut meta = Vec::new();
        string(&mut meta, "a.deep");
        meta.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
        // 99 arrays, each holding one array...
        for _ in 0..99 {
            meta.extend_from_slice(&TYPE_ARRAY.to_le_bytes());
            meta.extend_from_slice(&1u64.to_le_bytes());
        }
        // ...and the innermost holds zero bytes, so the file is otherwise valid.
        meta.extend_from_slice(&TYPE_UINT8.to_le_bytes());
        meta.extend_from_slice(&0u64.to_le_bytes());
        let mut reader = ByteReader::new(&meta);
        assert!(matches!(
            read_metadata(&mut reader, 1, false),
            Err(WeightError::Malformed(_))
        ));
    }

    #[test]
    fn metadata_rejects_an_unknown_value_type() {
        let mut meta = Vec::new();
        string(&mut meta, "a.odd");
        meta.extend_from_slice(&99u32.to_le_bytes());
        let mut reader = ByteReader::new(&meta);
        assert!(matches!(
            read_metadata(&mut reader, 1, false),
            Err(WeightError::Malformed(_))
        ));
    }

    #[test]
    fn honours_a_custom_alignment() {
        let mut meta = Vec::new();
        string(&mut meta, "general.alignment");
        meta.extend_from_slice(&TYPE_UINT32.to_le_bytes());
        meta.extend_from_slice(&64u32.to_le_bytes());
        let bytes = file(1, &meta, 64);
        let (_, range) = parse(&bytes).unwrap().get("t").unwrap();
        assert_eq!(range.start % 64, 0);
        assert_eq!(range.end, bytes.len());
    }

    #[test]
    fn a_wrong_magic_is_malformed() {
        let mut bytes = file(0, &[], 32);
        bytes[0] = b'X';
        assert!(matches!(parse(&bytes), Err(WeightError::Malformed(_))));
    }

    #[test]
    fn an_unknown_tensor_type_is_unsupported() {
        let mut bytes = file(0, &[], 32);
        // The tensor's type field sits 12 bytes before the end of its description.
        let type_at = 4 + 4 + 8 + 8 + (8 + 1) + 4 + 16;
        bytes[type_at..type_at + 4].copy_from_slice(&19u32.to_le_bytes()); // IQ1_S
        assert!(matches!(
            parse(&bytes),
            Err(WeightError::Unsupported { kind, .. }) if kind == "ggml type 19"
        ));
    }

    #[test]
    fn a_truncated_file_is_malformed() {
        let bytes = file(0, &[], 32);
        assert!(matches!(
            parse(&bytes[..30]),
            Err(WeightError::Malformed(_))
        ));
    }
}
