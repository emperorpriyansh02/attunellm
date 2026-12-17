//! The core of AttuneLLM: the engine's ports (traits that adapters implement)
//! and the use cases built on them.
//!
//! Nothing here opens a file, touches a GPU or talks to a network. Adapters
//! in other crates do that, and the core only ever sees them through ports.

// Slice 4 skeleton: delete this comment and the next line once every todo!() is filled in.
#![allow(unused)]

pub mod backend;
pub mod generate;
pub mod tokenizer;
pub mod weights;

pub use backend::{AttentionParams, Backend, BackendError, DeviceBuffer};
pub use generate::{GenerateError, LanguageModel, argmax, generate};
pub use tokenizer::{TextTokenizer, TokenizerError};
pub use weights::{TensorInfo, WeightError, WeightSource, load_f32};
