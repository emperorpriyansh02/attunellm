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
    todo!("step 5: dtype name to format")
}

/// Reads the header of a safetensors file and indexes every tensor.
pub fn parse(bytes: &[u8]) -> Result<TensorIndex, WeightError> {
    todo!("step 5: header to index")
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
    fn an_unknown_dtype_is_unsupported() {
        let bytes = file(
            r#"{"a":{"dtype":"I64","shape":[1],"data_offsets":[0,8]}}"#,
            &[0; 8],
        );
        assert!(matches!(
            parse(&bytes),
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
