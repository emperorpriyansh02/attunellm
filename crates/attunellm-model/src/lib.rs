//! Model architectures for AttuneLLM: Llama-style decoders (SmolLM2, Llama,
//! Qwen2, Qwen3, Qwen3.5), encoders for embeddings (BERT, XLM-R, NomicBERT)
//! and Whisper for speech.
//!
//! A model reads its config, loads its weights through the core's
//! `WeightSource` port, and implements the core's `LanguageModel` port.
//! The arithmetic runs on a `Backend` (the core's compute port): the CPU
//! kernels of `attunellm-cpu`, or CUDA kernels on a GPU.

pub mod assistant;
pub mod audio_encoder;
pub mod cache;
pub mod config;
mod conv2d;
pub mod drafter;
pub mod eagle;
pub mod encoder;
pub mod error;
pub mod fastconformer;
pub mod gemma3n_sight;
pub mod gemma4_sight;
pub mod gemma_audio;
pub mod hima;
pub mod llama;
pub mod matrix;
pub mod media;
pub mod mobilenet;
pub mod ngram;
pub mod pixtral;
pub mod qwen3_asr;
pub mod qwen_eye;
pub mod siglip;
mod stacked;
mod stored;
mod streams;
pub mod transducer;
pub mod voxtral;
pub mod voxtral_realtime;
pub mod wav2vec2;
pub mod weights;
pub mod whisper;

pub use assistant::{AssistantConfig, AssistantWeights};
pub use cache::{DEFAULT_STEP_TOKENS, Fit, KvLayout, PagedKvCache};
pub use config::{
    Architecture, Diffusion, HyperConnections, LayerKind, LlamaConfig, MlpActivation, MoeConfig,
    SourceConfig,
};
pub use drafter::Drafter;
pub use eagle::{HeadConfig, HeadWeights};
pub use encoder::{Encoder, EncoderConfig, EncoderKind, EncoderMlp, EncoderWeights};
pub use error::ModelError;
pub use fastconformer::{FastConformer, FastConformerConfig, FastConformerWeights, ctc_greedy};
pub use gemma_audio::{Ear, EarShape, EarWeights};
pub use gemma3n_sight::{Gemma3nSight, Gemma3nSightConfig, Gemma3nSightWeights};
pub use gemma4_sight::{Gemma4Sight, Gemma4SightConfig, Gemma4SightWeights};
pub use hima::{HIMA_LANGUAGES, HimaConfig, HimaWeights};
pub use llama::{Injection, Llama, PLE_ON_HOST, SCRATCH_ROWS, TABLE_ON_HOST};
pub use matrix::{CheckpointQuant, Matrix, load_matrix, load_stack, table_dtype, upload_matrix};
pub use media::{MediaTower, Sees, Tower, TowerWeights};
pub use ngram::{NgramConfig, NgramTable};
pub use pixtral::{Pixtral, PixtralConfig, PixtralWeights};
pub use qwen_eye::{QwenEye, QwenEyeConfig, QwenEyeWeights};
pub use qwen3_asr::{
    AudioTowerConfig, AudioTowerWeights, ProjectorWeights, Qwen3Asr, Qwen3AsrConfig,
};
pub use siglip::{Siglip, SiglipConfig, SiglipWeights, VisionProjector};
pub use transducer::{Transducer, TransducerConfig, TransducerWeights};
pub use voxtral::{VoxtralConfig, VoxtralEar, VoxtralEarWeights};
pub use voxtral_realtime::{VoxtralRealtime, VoxtralRealtimeConfig, VoxtralRealtimeWeights};
pub use wav2vec2::{Wav2Vec2, Wav2Vec2Config, Wav2Vec2Weights, normalize_samples};
pub use weights::{
    AttentionWeights, Conditioning, CrossWeights, Held, HyperWeights, IndexWeights, LayerWeights,
    LazyLlamaWeights, LinearWeights, LlamaWeightSet, LlamaWeights, LoadedLayer, Mixer, Mlp,
    MoeNorms, MoeWeights, NgramWeights, Part, TensorKind, WithHead, embedding_projection,
};
pub use whisper::{
    EncoderShape, Task, Whisper, WhisperConfig, WhisperEncoderWeights, WhisperGeneration,
    WhisperLayout, WhisperWeights,
};
