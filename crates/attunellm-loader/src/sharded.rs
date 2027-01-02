//! A model whose weights are split over several safetensors files, as
//! Hugging Face saves anything over a few GB: `model.safetensors.index.json`
//! maps every tensor to its file (`model-00001-of-00003.safetensors`, …).
//! Each shard is memory-mapped like a single file; the source answers for
//! all of them.

use std::collections::HashMap;
use std::path::Path;

use attunellm_core::{RawTensor, SharedBytes, TensorInfo, WeightError, WeightSource};

use crate::file::WeightFile;

/// The index's name for a sharded checkpoint, and a single file's.
pub const INDEX: &str = "model.safetensors.index.json";
pub const SINGLE: &str = "model.safetensors";

/// A link to the folder of a model in Mistral's format, in the one made for it.
pub const NATIVE: &str = "mistral-format";

pub struct ShardedWeights {
    shards: Vec<WeightFile>,
    infos: Vec<TensorInfo>,
    /// Which shard holds each tensor.
    owner: HashMap<String, usize>,
}

impl ShardedWeights {
    /// Opens every shard the index in `dir` names. A tensor named in two
    /// shards, or one the index names but its shard lacks, is an error.
    pub fn open(dir: &Path) -> Result<Self, WeightError> {
        Self::open_index(dir, INDEX)
    }

    /// `open`, by the index called `named`.
    pub(crate) fn open_index(dir: &Path, named: &str) -> Result<Self, WeightError> {
        let text = std::fs::read_to_string(dir.join(named))?;
        let index: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| WeightError::Malformed(format!("{named}: {e}")))?;
        let map = index["weight_map"]
            .as_object()
            .ok_or_else(|| WeightError::Malformed(format!("{named} has no weight_map")))?;
        let mut files: Vec<&str> = map.values().filter_map(|v| v.as_str()).collect();
        files.sort_unstable();
        files.dedup();
        let mut shards = Vec::with_capacity(files.len());
        let mut infos = Vec::new();
        let mut owner = HashMap::new();
        for (k, file) in files.iter().enumerate() {
            if file.contains('/') || file.contains("..") {
                return Err(WeightError::Malformed(format!(
                    "shard name `{file}` leaves the folder"
                )));
            }
            let shard = WeightFile::open(dir.join(file))?;
            for info in shard.tensors() {
                if owner.insert(info.name.clone(), k).is_some() {
                    return Err(WeightError::Malformed(format!(
                        "tensor `{}` is in two shards",
                        info.name
                    )));
                }
                infos.push(info.clone());
            }
            // Packed integers and 8-bit floats (a quantized checkpoint's).
            for name in shard.raw_names() {
                if owner.insert(name.to_string(), k).is_some() {
                    return Err(WeightError::Malformed(format!(
                        "tensor `{name}` is in two shards"
                    )));
                }
            }
            shards.push(shard);
        }
        for name in map.keys() {
            if !owner.contains_key(name) {
                return Err(WeightError::Malformed(format!(
                    "{named} names `{name}`, which its shard does not hold"
                )));
            }
        }
        Ok(Self {
            shards,
            infos,
            owner,
        })
    }

    /// Every tensor's name.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.owner.keys().map(String::as_str)
    }

    pub fn shards(&self) -> usize {
        self.shards.len()
    }
}

impl WeightSource for ShardedWeights {
    fn tensors(&self) -> &[TensorInfo] {
        &self.infos
    }

    fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightError> {
        let k = self
            .owner
            .get(name)
            .ok_or_else(|| WeightError::NotFound(name.to_string()))?;
        self.shards[*k].tensor_bytes(name)
    }

    fn tensor_info(&self, name: &str) -> Result<&TensorInfo, WeightError> {
        let k = self
            .owner
            .get(name)
            .ok_or_else(|| WeightError::NotFound(name.to_string()))?;
        self.shards[*k].tensor_info(name)
    }

    fn int_tensor(&self, name: &str) -> Result<Vec<i64>, WeightError> {
        let k = self
            .owner
            .get(name)
            .ok_or_else(|| WeightError::NotFound(name.to_string()))?;
        self.shards[*k].int_tensor(name)
    }

    fn shared_bytes(&self, name: &str) -> Result<SharedBytes, WeightError> {
        let k = self
            .owner
            .get(name)
            .ok_or_else(|| WeightError::NotFound(name.to_string()))?;
        self.shards[*k].shared_bytes(name)
    }

    fn raw_tensor(&self, name: &str) -> Result<RawTensor<'_>, WeightError> {
        let k = self
            .owner
            .get(name)
            .ok_or_else(|| WeightError::NotFound(name.to_string()))?;
        self.shards[*k].raw_tensor(name)
    }
}

/// A model folder's weights: sharded if it has an index, else one file.
pub fn open_model_weights(dir: &Path) -> Result<Box<dyn WeightSource>, WeightError> {
    // A GGUF model, as `gguf_folder` (attunellm-cli) lays it out.
    // One file, or the first of several (`gguf_parts`).
    let first = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .find(|n| n == "model.gguf" || (n.starts_with("model-00001-of-") && n.ends_with(".gguf")));
    if let Some(first) = first {
        return Ok(Box::new(crate::GgufWeights::open(dir.join(first))?));
    }
    // A model in Mistral's format, as `native_folder` lays it out, or as it is.
    let native = dir.join(NATIVE);
    if native.exists() {
        return Ok(Box::new(crate::MistralWeights::open(&native)?));
    }
    if crate::is_native(dir) {
        return Ok(Box::new(crate::MistralWeights::open(dir)?));
    }
    if dir.join(INDEX).exists() {
        Ok(Box::new(ShardedWeights::open(dir)?))
    } else {
        Ok(Box::new(WeightFile::open(dir.join(SINGLE))?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A safetensors file of one-value f32 tensors.
    fn safetensors(names: &[&str]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        for (i, n) in names.iter().enumerate() {
            header.insert(
                n.to_string(),
                serde_json::json!({"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]}),
            );
        }
        let header = serde_json::Value::Object(header).to_string();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        for i in 0..names.len() {
            out.extend_from_slice(&(i as f32 + 1.0).to_le_bytes());
        }
        out
    }

    fn folder(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("attunellm-shards-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn every_tensor_comes_from_its_own_shard() {
        let dir = folder("ok");
        std::fs::write(dir.join("a.safetensors"), safetensors(&["x", "y"])).unwrap();
        std::fs::write(dir.join("b.safetensors"), safetensors(&["z"])).unwrap();
        std::fs::write(
            dir.join(INDEX),
            r#"{"metadata": {}, "weight_map": {"x": "a.safetensors", "y": "a.safetensors", "z": "b.safetensors"}}"#,
        )
        .unwrap();
        let w = open_model_weights(&dir).unwrap();
        assert_eq!(w.tensors().len(), 3);
        assert_eq!(w.tensor_bytes("y").unwrap(), 2.0f32.to_le_bytes());
        assert_eq!(w.tensor_bytes("z").unwrap(), 1.0f32.to_le_bytes());
        assert_eq!(w.tensor_info("z").unwrap().shape, vec![1]);
        assert!(matches!(w.tensor_bytes("w"), Err(WeightError::NotFound(_))));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_broken_index_is_an_error() {
        let dir = folder("bad");
        std::fs::write(dir.join("a.safetensors"), safetensors(&["x"])).unwrap();
        std::fs::write(dir.join("b.safetensors"), safetensors(&["x"])).unwrap();
        std::fs::write(
            dir.join(INDEX),
            r#"{"weight_map": {"x": "a.safetensors", "q": "b.safetensors"}}"#,
        )
        .unwrap();
        assert!(ShardedWeights::open(&dir).is_err()); // x in two shards
        std::fs::write(
            dir.join(INDEX),
            r#"{"weight_map": {"x": "a.safetensors", "q": "a.safetensors"}}"#,
        )
        .unwrap();
        assert!(ShardedWeights::open(&dir).is_err()); // q missing
        std::fs::write(
            dir.join(INDEX),
            r#"{"weight_map": {"x": "../a.safetensors"}}"#,
        )
        .unwrap();
        assert!(ShardedWeights::open(&dir).is_err()); // outside the folder
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn without_an_index_the_single_file_is_used() {
        let dir = folder("single");
        std::fs::write(dir.join(SINGLE), safetensors(&["only"])).unwrap();
        let w = open_model_weights(&dir).unwrap();
        assert_eq!(w.tensors().len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
