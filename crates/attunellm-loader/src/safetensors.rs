//! Safetensors: an 8-byte little-endian header length N, then N bytes of JSON
//! describing each tensor, then the tensor data. Offsets in the JSON count
//! from the start of the data, not the start of the file.

use std::collections::BTreeMap;

use attunellm_core::{TensorInfo, WeightError};
use attunellm_quant::NumberFormat;
use serde::Deserialize;

use crate::index::TensorIndex;
use crate::reader::{ByteReader, to_usize};

/// One tensor's entry in the JSON header.
#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Maps a safetensors dtype name to a number format.
fn format_of(dtype: &str) -> Option<NumberFormat> {
    match dtype {
        "F32" => Some(NumberFormat::F32),
        "F16" => Some(NumberFormat::F16),
        "BF16" => Some(NumberFormat::Bf16),
        _ => None,
    }
}

/// Reads the header of a safetensors file and indexes every tensor.
pub fn parse(bytes: &[u8]) -> Result<TensorIndex, WeightError> {
    let mut reader = ByteReader::new(bytes);
    let header_len = to_usize(reader.u64()?)?;
    let header = reader.take(header_len)?;
    let data_start = reader.position();

    let mut json: BTreeMap<String, serde_json::Value> = serde_json::from_slice(header)
        .map_err(|e| WeightError::Malformed(format!("bad safetensors header: {e}")))?;
    json.remove("__metadata__");

    let mut entries = Vec::new();
    for (name, value) in json {
        let entry: Entry = serde_json::from_value(value)
            .map_err(|e| WeightError::Malformed(format!("bad entry for `{name}`: {e}")))?;
        entries.push((name, entry));
    }
    // Index tensors in the order their data appears in the file.
    entries.sort_by_key(|(_, entry)| entry.data_offsets[0]);

    let mut index = TensorIndex::new();
    for (name, entry) in entries {
        // A tensor of another type (an I64 buffer of position ids, say) is
        // skipped: reading it is an error, reading the others is not.
        let [begin, end] = entry.data_offsets;
        let range = data_start.saturating_add(begin)..data_start.saturating_add(end);
        let Some(format) = format_of(&entry.dtype) else {
            if range.start > range.end || range.end > bytes.len() {
                return Err(WeightError::Malformed(format!(
                    "tensor `{name}` lies outside the file"
                )));
            }
            index.skip(name, entry.dtype, range, entry.shape);
            continue;
        };
        let info = TensorInfo {
            name,
            format,
            shape: entry.shape,
        };
        index.push(info, range, bytes.len())?;
    }
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a safetensors file from a JSON header and a data section.
    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        bytes
    }

    #[test]
    fn indexes_tensors_in_data_order() {
        let header = r#"{"__metadata__":{"format":"pt"},
            "b":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]},
            "a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let bytes = file(header, &[0; 12]);
        let index = parse(&bytes).unwrap();
        let names: Vec<&str> = index.infos().iter().map(|i| i.name.as_str()).collect();
        assert_eq!(names, ["a", "b"]);
        let data_start = 8 + header.len();
        assert_eq!(index.get("b").unwrap().1, data_start + 8..data_start + 12);
        assert_eq!(index.get("b").unwrap().0.format, NumberFormat::Bf16);
    }

    #[test]
    fn an_unknown_dtype_is_unsupported_only_when_read() {
        let bytes = file(
            r#"{"a":{"dtype":"I64","shape":[1],"data_offsets":[0,8]},
                "b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}"#,
            &[0; 12],
        );
        let index = parse(&bytes).unwrap();
        assert!(index.get("b").is_ok());
        assert!(matches!(
            index.get("a"),
            Err(WeightError::Unsupported { tensor, kind }) if tensor == "a" && kind == "I64"
        ));
    }

    #[test]
    fn a_header_longer_than_the_file_is_malformed() {
        let mut bytes = 1000u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        assert!(matches!(parse(&bytes), Err(WeightError::Malformed(_))));
    }

    #[test]
    fn a_header_that_is_not_json_is_malformed() {
        let bytes = file("not json", &[]);
        assert!(matches!(parse(&bytes), Err(WeightError::Malformed(_))));
    }

    #[test]
    fn data_past_the_end_of_the_file_is_malformed() {
        let bytes = file(
            r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
            &[0; 8],
        );
        assert!(matches!(parse(&bytes), Err(WeightError::Malformed(_))));
    }
}
