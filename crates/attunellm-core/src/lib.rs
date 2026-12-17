//! The core of AttuneLLM: the engine's ports (traits that adapters implement)
//! and the use cases built on them.
//!
//! Nothing here opens a file, touches a GPU or talks to a network. Adapters
//! in other crates do that, and the core only ever sees them through ports.

pub mod weights;

pub use weights::{TensorInfo, WeightError, WeightSource, load_f32};
