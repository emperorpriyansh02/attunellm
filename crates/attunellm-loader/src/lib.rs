//! Weight-file adapters for AttuneLLM.
//!
//! Two containers, safetensors and GGUF, are parsed into one `TensorIndex`
//! and served through the core's `WeightSource` port by `WeightFile`.
//! The engine never needs to know which container a model came in.

pub mod file;
pub mod gguf;
pub mod gguf_model;
pub mod index;
pub mod mistral_model;
pub mod mmproj;
pub mod reader;
pub mod safetensors;
pub mod sharded;
pub mod storage;

pub use file::{Container, WeightFile};
pub use gguf_model::{GgufWeights, HfFiles, gguf_parts, hf_files};
pub use index::TensorIndex;
pub use mistral_model::{
    MistralWeights, NativeFiles, TekkenFiles, is_native, native_files, tekken_files,
};
pub use mmproj::{MmprojWeights, find_mmproj, is_mmproj};
pub use sharded::{ShardedWeights, open_model_weights};
