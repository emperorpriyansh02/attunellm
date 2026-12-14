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
    todo!("step 7: ggml type to format")
}

/// Reads past one metadata value of type `value_type` without keeping it.
fn skip_value(reader: &mut ByteReader, value_type: u32) -> Result<(), WeightError> {
    todo!("step 6: skip one metadata value")
}

/// Rounds `offset` up to the next multiple of `alignment`.
fn align_up(offset: usize, alignment: usize) -> usize {
    todo!("step 6: round up to alignment")
}

/// Reads `kv_count` metadata pairs, keeping only `general.alignment`.
/// Returns the alignment, 32 if the file does not set one.
fn read_metadata(reader: &mut ByteReader, kv_count: u64) -> Result<usize, WeightError> {
    todo!("step 6: metadata, keep alignment")
}

/// Reads the header and tensor descriptions of a GGUF file and indexes every tensor.
pub fn parse(bytes: &[u8]) -> Result<TensorIndex, WeightError> {
    todo!("step 7: header and tensors to index")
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
        assert_eq!(read_metadata(&mut reader, 4).unwrap(), 32);
        assert_eq!(reader.position(), meta.len());
    }

    #[test]
    fn metadata_reads_a_custom_alignment() {
        let mut meta = Vec::new();
        u32_pair(&mut meta, "llama.block_count", 30);
        u32_pair(&mut meta, "general.alignment", 64);
        let mut reader = ByteReader::new(&meta);
        assert_eq!(read_metadata(&mut reader, 2).unwrap(), 64);
    }

    #[test]
    fn metadata_rejects_a_bad_alignment() {
        let mut meta = Vec::new();
        u32_pair(&mut meta, "general.alignment", 12);
        let mut reader = ByteReader::new(&meta);
        assert!(matches!(
            read_metadata(&mut reader, 1),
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
            read_metadata(&mut reader, 1),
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
        bytes[type_at..type_at + 4].copy_from_slice(&12u32.to_le_bytes()); // Q4_K
        assert!(matches!(
            parse(&bytes),
            Err(WeightError::Unsupported { kind, .. }) if kind == "ggml type 12"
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
