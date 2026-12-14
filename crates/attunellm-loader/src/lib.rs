//! Weight-file adapters for AttuneLLM.
//!
//! Two containers, safetensors and GGUF, are parsed into one `TensorIndex`
//! and served through the core's `WeightSource` port by `WeightFile`.
//! The engine never needs to know which container a model came in.

// Slice 2 skeleton: delete this comment and the next line once every todo!() is filled in.
#![allow(unused)]

pub mod file;
pub mod gguf;
pub mod index;
pub mod reader;
pub mod safetensors;
pub mod storage;

pub use file::{Container, WeightFile};
pub use index::TensorIndex;
