//! `WeightFile`: an opened weight file of either container, served through the
//! core's `WeightSource` port. Opening detects the container from the bytes.

use std::path::Path;

use attunellm_core::{RawTensor, SharedBytes, TensorInfo, WeightError, WeightSource};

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
        if bytes.starts_with(b"GGUF") {
            Container::Gguf
        } else {
            Container::Safetensors
        }
    }
}

pub struct WeightFile {
    storage: Storage,
    index: TensorIndex,
    container: Container,
    /// A GGUF file's metadata, as a JSON object.
    metadata: Option<serde_json::Value>,
}

impl WeightFile {
    /// Memory-maps and indexes a weight file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WeightError> {
        Self::from_storage(Storage::map(path.as_ref())?)
    }

    /// Indexes a weight file already held in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, WeightError> {
        Self::from_storage(Storage::owned(bytes))
    }

    fn from_storage(storage: Storage) -> Result<Self, WeightError> {
        let container = Container::detect(&storage);
        let (index, metadata) = match container {
            Container::Gguf => {
                let (index, metadata) = gguf::parse_with_metadata(&storage)?;
                (index, Some(metadata))
            }
            Container::Safetensors => (safetensors::parse(&storage)?, None),
        };
        Ok(Self {
            storage,
            index,
            container,
            metadata,
        })
    }

    pub fn container(&self) -> Container {
        self.container
    }

    /// A GGUF file's metadata (`None` for safetensors), as a JSON object.
    pub fn gguf_metadata(&self) -> Option<&serde_json::Value> {
        self.metadata.as_ref()
    }

    /// The tensors of types not decoded as weights (see `raw_tensor`).
    pub fn raw_names(&self) -> impl Iterator<Item = &str> {
        self.index.skipped_names()
    }
}

impl WeightSource for WeightFile {
    fn tensors(&self) -> &[TensorInfo] {
        self.index.infos()
    }

    fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightError> {
        let (_, range) = self.index.get(name)?;
        Ok(&self.storage[range])
    }

    fn tensor_info(&self, name: &str) -> Result<&TensorInfo, WeightError> {
        Ok(self.index.get(name)?.0)
    }

    fn int_tensor(&self, name: &str) -> Result<Vec<i64>, WeightError> {
        let Some((kind, range, shape)) = self.index.skipped(name) else {
            return match self.index.get(name) {
                Ok(_) => Err(WeightError::Unsupported {
                    tensor: name.to_string(),
                    kind: "a float tensor".to_string(),
                }),
                Err(e) => Err(e),
            };
        };
        let bytes = &self.storage[range];
        let n: usize = shape.iter().product();
        let values: Vec<i64> = match kind {
            "I64" if bytes.len() == 8 * n => bytes
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes(b.try_into().expect("8 bytes")))
                .collect(),
            "I32" if bytes.len() == 4 * n => bytes
                .chunks_exact(4)
                .map(|b| i64::from(i32::from_le_bytes(b.try_into().expect("4 bytes"))))
                .collect(),
            _ => {
                return Err(WeightError::Unsupported {
                    tensor: name.to_string(),
                    kind: kind.to_string(),
                });
            }
        };
        Ok(values)
    }

    fn shared_bytes(&self, name: &str) -> Result<SharedBytes, WeightError> {
        let range = match self.index.skipped(name) {
            Some((_, range, _)) => range,
            None => self.index.get(name)?.1,
        };
        self.storage.share(range)
    }

    fn raw_tensor(&self, name: &str) -> Result<RawTensor<'_>, WeightError> {
        let (kind, range, shape) = self
            .index
            .skipped(name)
            .ok_or_else(|| WeightError::NotFound(name.to_string()))?;
        Ok(RawTensor {
            kind,
            shape,
            bytes: &self.storage[range],
        })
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

    /// Integer tensors are not weights, but can be read as integers.
    #[test]
    fn reads_an_integer_tensor() {
        let header = r#"{"ids":{"dtype":"I64","shape":[3],"data_offsets":[0,24]},
            "small":{"dtype":"I32","shape":[2],"data_offsets":[24,32]},
            "w":{"dtype":"F32","shape":[1],"data_offsets":[32,36]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        for v in [7i64, 262_143, -1] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in [5i32, -2] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(&1.0f32.to_le_bytes());
        let file = WeightFile::from_bytes(bytes).unwrap();
        assert_eq!(file.int_tensor("ids").unwrap(), [7, 262_143, -1]);
        assert_eq!(file.int_tensor("small").unwrap(), [5, -2]);
        assert!(file.int_tensor("w").is_err()); // a float tensor
        assert!(file.int_tensor("none").is_err());
        assert!(file.tensor_bytes("ids").is_err()); // not as weights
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
