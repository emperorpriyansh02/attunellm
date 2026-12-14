//! `WeightFile`: an opened weight file of either container, served through the
//! core's `WeightSource` port. Opening detects the container from the bytes.

use std::path::Path;

use attunellm_core::{TensorInfo, WeightError, WeightSource};

use crate::index::TensorIndex;
use crate::storage::Storage;
use crate::{gguf, safetensors};

/// The kind of file a model came in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Container {
    Safetensors,
    Gguf,
}

impl Container {
    /// GGUF files start with the bytes `GGUF`; anything else is treated as
    /// safetensors, whose parser rejects it if the header is not valid.
    pub fn detect(bytes: &[u8]) -> Container {
        todo!("step 8: GGUF magic or safetensors")
    }
}

pub struct WeightFile {
    storage: Storage,
    index: TensorIndex,
    container: Container,
}

impl WeightFile {
    /// Memory-maps and indexes a weight file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WeightError> {
        todo!("step 8: map then index")
    }

    /// Indexes a weight file already held in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, WeightError> {
        todo!("step 8: owned bytes then index")
    }

    fn from_storage(storage: Storage) -> Result<Self, WeightError> {
        todo!("step 8: detect, parse, build")
    }

    pub fn container(&self) -> Container {
        todo!("step 8: which container")
    }
}

impl WeightSource for WeightFile {
    fn tensors(&self) -> &[TensorInfo] {
        todo!("step 8: all infos")
    }

    fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightError> {
        todo!("step 8: slice of the storage")
    }

    fn tensor_info(&self, name: &str) -> Result<&TensorInfo, WeightError> {
        todo!("step 8: index lookup")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_the_container_from_the_first_bytes() {
        assert_eq!(Container::detect(b"GGUF\x03\x00\x00\x00"), Container::Gguf);
        assert_eq!(Container::detect(&[16, 0, 0, 0]), Container::Safetensors);
        assert_eq!(Container::detect(&[]), Container::Safetensors);
    }

    #[test]
    fn serves_the_bytes_of_a_tensor() {
        let header = r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
        bytes.extend_from_slice(&2.0f32.to_le_bytes());
        let file = WeightFile::from_bytes(bytes).unwrap();
        assert_eq!(file.container(), Container::Safetensors);
        assert_eq!(file.tensors().len(), 1);
        assert_eq!(
            file.tensor_bytes("w").unwrap(),
            &[0, 0, 0x80, 0x3F, 0, 0, 0, 0x40]
        );
        assert!(matches!(
            file.tensor_bytes("x"),
            Err(WeightError::NotFound(_))
        ));
    }

    #[test]
    fn opening_a_missing_file_is_an_io_error() {
        assert!(matches!(
            WeightFile::open("no/such/model.safetensors"),
            Err(WeightError::Io(_))
        ));
    }
}
