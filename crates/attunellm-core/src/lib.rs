//! The core of AttuneLLM: the engine's ports (traits that adapters implement)
//! and the use cases built on them.
//!
//! Nothing here opens a file, touches a GPU or talks to a network. Adapters
//! in other crates do that, and the core only ever sees them through ports.

// Slice 6 skeleton: delete this comment and the next line once every todo!() is filled in.
#![allow(unused)]

pub mod backend;
pub mod batch;
pub mod calibrate;
pub mod generate;
pub mod kv;
pub mod sampling;
pub mod scheduler;
pub mod serve;
pub mod tokenizer;
pub mod weights;

pub use backend::{
    Backend, BackendError, DeviceBuffer, DeviceIndices, HostIndices, PagedAttention,
};
pub use batch::{BatchLanguageModel, SeqChunk, generate_batch};
pub use calibrate::{LineFit, StepModel, fit_line, measure_steps};
pub use generate::{GenerateError, LanguageModel, argmax, generate};
pub use kv::{PagePool, SeqPages};
pub use sampling::{Rng, Sampler, SamplingParams};
pub use scheduler::{Event, Request, Scheduler, SchedulerConfig};
pub use serve::{
    Arrival, Clock, LoadReport, Percentiles, RequestStats, SystemClock, percentile,
    poisson_arrivals, serve,
};
pub use tokenizer::{TextTokenizer, TokenizerError};
pub use weights::{TensorInfo, WeightError, WeightSource, load_f32};
