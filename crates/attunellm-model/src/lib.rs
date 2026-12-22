//! Model architectures for AttuneLLM. Slice 3 has one: Llama (SmolLM2,
//! Llama 2 and 3, Qwen2-style models without biases share this layout).
//!
//! A model reads its config, loads its weights through the core's
//! `WeightSource` port, and implements the core's `LanguageModel` port.
//! The arithmetic runs on a `Backend` (the core's compute port): the CPU
//! kernels of `attunellm-cpu`, or CUDA kernels on a GPU.

pub mod cache;
pub mod config;
pub mod encoder;
pub mod error;
pub mod llama;
pub mod weights;

pub use cache::{DEFAULT_STEP_TOKENS, KvLayout, PagedKvCache};
pub use config::{Architecture, LayerKind, LlamaConfig};
pub use encoder::{Encoder, EncoderConfig, EncoderKind, EncoderMlp, EncoderWeights};
pub use error::ModelError;
pub use llama::{Llama, SCRATCH_ROWS};
pub use weights::{AttentionWeights, LayerWeights, LinearWeights, LlamaWeights, Mixer, TensorKind};
