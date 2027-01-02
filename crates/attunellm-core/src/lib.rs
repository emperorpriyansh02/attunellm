//! The core of AttuneLLM: the engine's ports (traits that adapters implement)
//! and the use cases built on them.
//!
//! Nothing here opens a file, touches a GPU or talks to a network. Adapters
//! in other crates do that, and the core only ever sees them through ports.

pub mod backend;
pub mod batch;
pub mod blocks;
pub mod calibrate;
pub mod clip;
pub mod constraint;
pub mod draft;
pub mod embed;
pub mod generate;
pub mod half;
pub mod kv;
pub mod kv_int8;
pub mod latent;
pub mod live;
pub mod moe;
pub mod precision;
pub mod prefix;
pub mod quant;
pub mod rank;
pub mod sampling;
pub mod scheduler;
pub mod serve;
mod step_time;
pub mod streams;
pub mod thought;
pub mod tokenizer;
pub mod tune;
pub mod weights;

pub use attunellm_quant::{IQ_FORMATS, IQ_RUN, IqBlock, NumberFormat, iq_value};
pub use backend::{
    Activation, AttentionKernel, Backend, BackendError, Conv1d, Conv2d, DeltaNet, DeviceBuffer,
    DeviceIndices, HostIndices, MAX_MIX, PagedAttention, QkvLayout, QkvPrep, RelPosAttention,
    RgLru, RgLruWeights, RopeAxes, RowMix, SPAN, ScoreRules, TENSOR_PREFILL_ROWS, attention_tiles,
    cache_bytes, cache_code_bytes, cache_scale_bytes, check_mix_rows,
};
pub use batch::{
    BatchLanguageModel, BlockAsk, HeadAsk, Media, NearLayout, Piece, PieceKind, SeqChunk,
    generate_batch, is_media_token, media_token,
};
pub use blocks::{BlockIndex, PICK_ROWS, TOUCH, best_blocks, touched_blocks};
pub use calibrate::{LineFit, StepModel, fit_line, measure_steps};
pub use clip::{ClipModel, serve_clip_live, transcribe_all};
pub use constraint::{Constraint, SharedConstraint, keep_allowed};
pub use draft::{Store, SuffixAutomaton};
pub use embed::{
    Dense, DenseActivation, EmbedSpec, EmbeddingModel, Pooling, Projected, cosine, embed_all,
    normalize, pool,
};
pub use generate::{GenerateError, LanguageModel, argmax, generate};
pub use half::{Dtype, Precision, f16_to_f32, f32_to_f16, round_to_f16};
pub use kv::{NearPages, PagePool, PageSource, SeqPages};
pub use kv_int8::{
    INT4_GROUP, int8_cache_fits, round_head_to_int4, round_head_to_int8, spread_head,
};
pub use latent::{HeadMatmul, LatentPlace};
pub use live::{Command, LiveIo, serve_live};
pub use moe::{EXPERT_TILE, ExpertPicks, MAX_TOP_K, MoeRoute, TILE_FIELDS};
pub use precision::{MIN_AGREEMENT, PrecisionCheck, compare_logits, logits_along};
pub use prefix::{CacheStats, PageMove, PrefixCache, StateHit};
pub use quant::{I8_GROUP, QuantCode, QuantMatrix, f4e2m1_to_f32, f8e4m3_to_f32, round_to_i8};
pub use rank::{
    Candidate, LISTED, LogitEdit, NO_MASK, RankAsk, RankHead, RankPlan, Ranked, mask_words,
    rank_row,
};
pub use sampling::{
    Rng, Sampler, SamplingParams, TokenLogprobs, cut_loop, loop_length, token_logprobs,
};
pub use scheduler::{
    DraftStats, Drafts, Event, LPM_WINDOW, Policy, Request, Scheduler, SchedulerConfig,
    StatePlaces, StepCosts,
};
pub use serve::{
    Arrival, Clock, LoadReport, Percentiles, RequestStats, SystemClock, percentile,
    poisson_arrivals, serve,
};
pub use streams::{CausalConv, MAX_STREAMS, Streams};
pub use tokenizer::{TextTokenizer, TokenText, TokenizerError};
pub use tune::{
    AttentionPlan, KernelCheck, KernelResult, LAYER_LIMIT, SMALL_DECODE, TuneReport, TuneSpec,
    tune_attention, worst_head,
};
pub use weights::{
    ByteStore, RawTensor, SharedBytes, TensorInfo, WeightError, WeightSource, load_f32,
};
