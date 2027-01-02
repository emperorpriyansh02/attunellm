//! A decoder model's shape, read from its Hugging Face `config.json`.
//!
//! Three architectures share the Llama layout (RMSNorm, rotary positions,
//! grouped-query attention, a SwiGLU feed-forward) and differ in a few
//! switches:
//!
//! | `model_type` | Models | Differences from Llama |
//! |---|---|---|
//! | `llama` | Llama 2 and 3, SmolLM2 | none |
//! | `qwen2` | Qwen1.5, Qwen2, Qwen2.5 (and Coder, Math) | biases on q, k and v |
//! | `qwen3` | Qwen3 (and 2507) | RMSNorm on each query and key head (QK-norm); `head_dim` set apart from `hidden_size / heads` |
//! | `qwen3_5` | Qwen3.5 (its text model) | three of every four layers are Gated DeltaNet (linear attention with a recurrent state); the others are QK-normed attention with an output gate and rotary over a quarter of each head; every RMSNorm but the DeltaNet's scales by `1 + w` |
//! | `qwen3_next` | Qwen3-Next, Qwen3-Coder-Next | Qwen3.5's mixture of experts with a DeltaNet's projections interleaved by key head |
//! | `qwen4_moe`, `qwen4_exp`, `qwen4` | Qwen4 (its text model), Qwen3.8-Flash-Next | Qwen3.5's two kinds of layers with four residual streams joined by hyper-connections in place of the norms, attention to the blocks of the text that an indexer picks, a sigmoid for the DeltaNet's output gate, and hashed n-gram embeddings added before one layer (`ngram.rs`) |
//! | `mistral` | Mistral 7B v0.1 to v0.3, Ministral 8B 2410 | `sliding_window`, when set, on every layer (as transformers' Mistral) |
//! | `ministral` | Ministral (transformers' own class) | sliding window on the layers `layer_types` names |
//! | `ministral3` | Ministral 3 (the text model of `mistral3`) | YaRN RoPE (inverse frequencies blended between theta's and theta's interpolated by `factor`); queries scaled by `1 + β·ln(1 + ⌊pos / original⌋)` (Llama 4's attention temperature) |
//! | `gemma` | Gemma 1 (2B, 7B) | embeddings scaled by √hidden; GELU (tanh) gates the feed-forward; every RMSNorm scales by `1 + w`; head of 256 (2B: one KV head) |
//! | `gemma2` | Gemma 2 (2B, 9B) | Gemma 1's, plus a norm after attention and after the feed-forward as well as before each; every other layer attends within a sliding window; attention scores and the final logits soft-capped (`cap · tanh(x / cap)`); queries scaled by `query_pre_attn_scalar^-1/2` |
//! | `recurrent_gemma` | RecurrentGemma (2B, 9B) | Gemma 1's layers with biases, two of every three with an RG-LRU (a causal convolution and a leaky sum of each channel, `RgLru`) beside a gate in place of attention, which slides and turns half of each head; the final logits are soft-capped |
//! | `vaultgemma` | VaultGemma (1B) | Gemma 2's, with Gemma 1's two norms a layer |
//! | `gemma3_text` | Gemma 3 (its text model; 270M is Hima's writer; 4B's language model) | Gemma 2's norms, plus QK-norm; five of every six layers slide, with their own RoPE theta; no soft-capping |
//! | `embedding_gemma2_text` | EmbeddingGemma 2 (its language model) | Gemma 4's layers with attention both ways, per-layer inputs without token tables, and a projection of the vectors |
//! | `gemma3n_text` | Gemma 3n E2B and E4B (their language model) | Gemma 4's plain norms, value norm, unscaled q·k, KV sharing and per-layer inputs (from a table that may have fewer rows than the vocabulary: other ids read row 0), plus AltUp (four streams of the hidden state, predicted and corrected around each layer, the per-layer inputs added to streams 1-3), LAuReL (a low-rank residual beside attention), activation sparsity in the first layers' feed-forwards, and feed-forward widths per layer; heads of one size, plain rotary |
//! | `gemma4_text` | Gemma 4 (its language model): E2B, E4B, 12B (`gemma4_unified_text`), 31B and the 26B-A4B mixture | Gemma 3's layout with plain RMSNorm weights (`x̂ · w`); the full-attention layers have heads of their own size (512) and proportional rotary (a quarter of the pairs turn, at frequencies over the whole head); an RMSNorm without weights on each value head; `q · k` unscaled; the last layers reuse the keys and values of the last earlier layer of their type, with feed-forwards twice as wide (E2B); per-layer inputs (a token table and a projection of the embeddings, added to each layer's output through a gate); each layer's output multiplied by a scalar; final soft-capping. The larger ones have fewer key heads in the full-attention layers, whose values are their keys; 26B-A4B adds experts beside each feed-forward, chosen from the layer's own norm of the residual, each side normed before they join |
//!
//! The mixture-of-experts models of these families (`qwen2_moe`,
//! `qwen3_moe`, `qwen3_5_moe`, `qwen4_moe`, `mixtral`: Mistral's decoder) are the same
//! decoders with experts for a feed-forward (`MoeConfig`): a router's softmax
//! picks a few a token, whose outputs are summed by weight, with a gated
//! expert for every token besides in Qwen2's and Qwen3.5's.
//!
//! Sliding windows, soft-capped scores and a query scale of a model's own
//! are `ScoreRules` of the attention kernels (only some kernels have them;
//! the plan picks among those).
//!
//! Qwen3.5's `config.json` nests the text model's numbers in `text_config`
//! (beside a vision tower this engine does not run); `tie_word_embeddings`
//! is read from the top.
//!
//! Two layouts exist: files written by transformers 4.x put RoPE's theta at
//! the top (`"rope_theta"`); transformers 5.x nests it (`"rope_parameters"`).
//! Both are accepted. Anything that would change the arithmetic and is not
//! implemented (RoPE scalings other than YaRN, Qwen2's `use_sliding_window`,
//! biases elsewhere, another activation) is refused.

use attunellm_core::{BlockIndex, CausalConv, DeltaNet, MoeRoute, RgLru, RopeAxes, Streams};
use serde::Deserialize;

use crate::error::ModelError;
use crate::matrix::CheckpointQuant;
use crate::ngram::{NgramConfig, NgramSpec};

/// Which variant of the Llama layout a model uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Llama,
    Qwen2,
    Qwen3,
    Qwen35,
    Qwen4,
    Gemma,
    Gemma2,
    Gemma3,
    Mistral,
    Ministral3,
    Mistral4,
    Gemma3n,
    Gemma4,
    VaultGemma,
    RecurrentGemma,
}

/// Gemma 3n's AltUp: `inputs` streams of the hidden state; stream 0 goes
/// through each layer, the others follow it through learned predictions
/// and corrections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AltUp {
    pub inputs: usize,
    /// Whether the corrected stream 0 is scaled per channel
    /// (`correct_output_scale`) before it feeds the per-layer input.
    pub correct_scale: bool,
}

impl Architecture {
    pub fn name(self) -> &'static str {
        match self {
            Architecture::Llama => "llama",
            Architecture::Qwen2 => "qwen2",
            Architecture::Qwen3 => "qwen3",
            Architecture::Qwen35 => "qwen3_5",
            Architecture::Qwen4 => "qwen4",
            Architecture::Gemma => "gemma",
            Architecture::Gemma2 => "gemma2",
            Architecture::Gemma3 => "gemma3",
            Architecture::Mistral => "mistral",
            Architecture::Ministral3 => "ministral3",
            Architecture::Mistral4 => "mistral4",
            Architecture::Gemma3n => "gemma3n",
            Architecture::Gemma4 => "gemma4",
            Architecture::VaultGemma => "vaultgemma",
            Architecture::RecurrentGemma => "recurrent_gemma",
        }
    }
}

/// Qwen4's hyper-connections: `streams` residual streams, which a block of a
/// layer reads through gates of a low `rank` and adds to by gains of their own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HyperConnections {
    pub streams: usize,
    pub rank: usize,
}

/// The activation that gates the feed-forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlpActivation {
    /// SwiGLU: `silu(gate) · up`.
    Silu,
    /// GeGLU: `gelu_tanh(gate) · up` (Gemma).
    GeluTanh,
}

/// YaRN's RoPE (Ministral 3): each pair's inverse frequency blends theta's
/// (extrapolation) with theta's divided by `factor` (interpolation) along a
/// ramp between the dimensions that turn `beta_fast` and `beta_slow` times
/// in `original_max` positions; cos and sin are multiplied by
/// `attention_factor`. As transformers' `_compute_yarn_parameters`.
#[derive(Clone, Debug, PartialEq)]
pub struct Yarn {
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub original_max: usize,
    pub attention_factor: f32,
    pub truncate: bool,
}

impl Yarn {
    /// The inverse frequencies of the `rotary / 2` pairs.
    pub fn inv_freq(&self, theta: f32, rotary: usize) -> Vec<f32> {
        let dim = rotary;
        let correction = |rotations: f64| {
            (dim as f64
                * (self.original_max as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln())
                / (2.0 * f64::from(theta).ln())
        };
        let (mut low, mut high) = (
            correction(f64::from(self.beta_fast)),
            correction(f64::from(self.beta_slow)),
        );
        if self.truncate {
            low = low.floor();
            high = high.ceil();
        }
        let (low, mut high) = (low.max(0.0) as f32, high.min(dim as f64 - 1.0) as f32);
        if low == high {
            high += 0.001;
        }
        (0..dim / 2)
            .map(|i| {
                let pos_freq = theta.powf((2 * i) as f32 / dim as f32);
                let extrapolation = 1.0 / pos_freq;
                let interpolation = 1.0 / (self.factor * pos_freq);
                let ramp = ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
                let keep = 1.0 - ramp;
                interpolation * (1.0 - keep) + extrapolation * keep
            })
            .collect()
    }
}

/// YaRN's `mscale`: `0.1 · m · ln(scale) + 1`, 1 for a scale up to 1.
fn yarn_mscale(scale: f32, m: f32) -> f32 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * m * scale.ln() + 1.0
    }
}

/// What mixes tokens in a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Softmax attention over the paged KV cache.
    Attention,
    /// A Gated DeltaNet: a recurrent state per sequence, no KV cache.
    Linear,
    /// An RG-LRU beside a gate: a recurrent state too (RecurrentGemma).
    Recurrence,
}

/// Latent attention (Mistral Small 4, as DeepSeek V3): the matrices that
/// queries, keys and values are made with are products of two, the first of
/// which gives few values. `LlamaConfig`'s heads are those the cache has: one
/// key head of `turned + latent` values for all the queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatentAttention {
    /// The values queries are made of (`None`: of the hidden state itself).
    pub query: Option<usize>,
    /// The values a token's keys and values are made of.
    pub latent: usize,
    /// The values of a query and a key that rotary turns, and the others.
    pub turned: usize,
    pub still: usize,
    /// The values of a value head.
    pub value: usize,
}

/// A model's mixture-of-experts layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeConfig {
    pub route: MoeRoute,
    /// An expert's feed-forward width.
    pub intermediate: usize,
    /// The width of an expert every token goes to besides, gated by a
    /// sigmoid (Qwen2 MoE, Qwen3.5 MoE) if `gated`.
    pub shared: Option<usize>,
    pub gated: bool,
    /// The router and the experts read norms of their own, and the experts'
    /// sum and the shared feed-forward are normed and added (Gemma 4).
    pub normed: bool,
}

/// The numbers that fix a model's shape (Llama and the variants in the
/// table above).
#[derive(Clone, Debug, PartialEq)]
pub struct LlamaConfig {
    pub architecture: Architecture,
    /// How the checkpoint stores its weight matrices.
    pub quant: CheckpointQuant,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    /// Biases on the query, key and value projections (Qwen2 always).
    pub attention_bias: bool,
    /// RMSNorm over each query and key head before rotary (Qwen3).
    pub qk_norm: bool,
    /// Each layer's token mixer, `n_layers` of them.
    pub layer_kinds: Vec<LayerKind>,
    /// The leading values of each head that rotary turns (`head_dim` but for
    /// Qwen3.5).
    pub rotary_dim: usize,
    /// The attention output multiplied by `sigmoid(gate)`, the gate a second
    /// half of each query head's projection (Qwen3.5).
    pub attn_output_gate: bool,
    /// The Gated DeltaNet layers' shape, when there are any.
    pub delta_net: Option<DeltaNet>,
    /// The RG-LRU layers', likewise.
    pub rg_lru: Option<RgLru>,
    /// Biases on what a layer's two halves give, and on its feed-forward's
    /// gate (RecurrentGemma).
    pub layer_biases: bool,
    /// RMSNorm weights stored as offsets from 1 (`x̂ · (1 + w)`, Qwen3.5,
    /// Gemma); the loader adds the 1.
    pub zero_centered_norms: bool,
    pub mlp_activation: MlpActivation,
    /// The window of the sliding-window layers (Mistral, Gemma 3).
    pub sliding_window: Option<usize>,
    /// Whether a token sees later ones too, as an embedder's do: all of its
    /// text, and in the layers that slide `sliding_window / 2` on each side.
    pub both_ways: bool,
    /// How many tokens before and after itself one of those sees in the layers
    /// that slide, where that is not half the window on each side; for the
    /// encoder of a T5Gemma alone.
    pub reach: Option<[usize; 2]>,
    /// The encoder whose states of the prompt the layers attend to as well, and
    /// how (T5Gemma).
    pub source: Option<Box<SourceConfig>>,
    /// The token whose row of the table is a vector of its own (T5Gemma 2's
    /// end of a picture).
    pub own_row: Option<usize>,
    /// How it writes its text, if that is a block of tokens at a time and not
    /// one after another (DiffusionGemma).
    pub diffusion: Option<Diffusion>,
    /// Which layers attend within the window, `n_layers` of them.
    pub sliding_layers: Vec<bool>,
    /// RoPE's theta in the sliding-window layers, when it differs.
    pub rope_theta_local: Option<f32>,
    /// Token embeddings multiplied by this when looked up (√hidden in
    /// Gemma); the tied output layer uses them as stored.
    pub embed_scale: Option<f32>,
    /// A norm on the attention output and on the feed-forward output before
    /// each joins the residual (Gemma's post-attention and post-feedforward
    /// norms), beside the usual ones before them.
    pub sandwich_norms: bool,
    /// YaRN's RoPE, when the model uses it (Ministral 3).
    pub yarn: Option<Yarn>,
    /// Queries scaled by `1 + beta · ln(1 + ⌊pos / original⌋)` (Ministral
    /// 3): `(beta, original)`.
    pub query_scale: Option<(f32, f32)>,
    /// Attention scores soft-capped to `cap · tanh(s / cap)` (Gemma 2).
    pub attn_softcap: Option<f32>,
    /// The final logits soft-capped the same way (Gemma 2).
    pub final_softcap: Option<f32>,
    /// The scale of `q · k` when it is not `head_dim^-1/2`
    /// (`query_pre_attn_scalar^-1/2`; Gemma 4: 1).
    pub attn_scale: Option<f32>,
    /// The heads of the full-attention layers when their size differs
    /// (Gemma 4: 512).
    pub global_head_dim: Option<usize>,
    /// The full-attention layers' key and value heads, when they have a
    /// number of their own (Gemma 4 26B-A4B and 31B: 2 and 4).
    pub global_kv_heads: Option<usize>,
    /// The full-attention layers have no value projection: their values are
    /// their keys (Gemma 4 26B-A4B and 31B).
    pub global_values_are_keys: bool,
    /// Gemma 4's proportional rotary on the full-attention layers: how many
    /// of a head's pairs turn (a quarter), at frequencies over the whole head.
    pub global_rope_pairs: Option<usize>,
    /// An RMSNorm without weights over each value head (Gemma 4).
    pub v_norm: bool,
    /// Linear RoPE scaling (every frequency divided by this) in the
    /// full-attention layers: Gemma 3 4B's 8; every layer of a model
    /// without sliding ones.
    pub global_rope_factor: Option<f32>,
    /// Per layer, the layer whose keys and values it reads instead of
    /// computing its own (Gemma 4's KV sharing), `n_layers` of them.
    pub kv_shared_from: Vec<Option<usize>>,
    /// Per layer, the feed-forward's width (`intermediate_size`, but twice
    /// that in Gemma 4 E2B's layers that share keys and values).
    pub layer_intermediate: Vec<usize>,
    /// Gemma 4's per-layer inputs: their width in each layer.
    pub per_layer_input: Option<usize>,
    /// Each layer's output multiplied by a scalar of its own (Gemma 4).
    pub layer_scalars: bool,
    /// Whether the per-layer inputs also have a table of their own for the
    /// tokens (not EmbeddingGemma 2's).
    pub per_layer_tables: bool,
    /// The length of an embedder's vectors, if a matrix of the model's own
    /// makes them from the last hidden states.
    pub embedding_dim: Option<usize>,
    /// Gemma 3n's AltUp streams.
    pub altup: Option<AltUp>,
    /// Gemma 3n's LAuReL: the rank of its low-rank residual.
    pub laurel_rank: Option<usize>,
    /// Per layer, Gemma 3n's activation sparsity: the share of each row's
    /// gate values cut (0: none), `n_layers` of them.
    pub activation_sparsity: Vec<f32>,
    /// Rows of the per-layer token table when fewer than the vocabulary
    /// (Gemma 3n: ids past it read row 0).
    pub ple_vocab: Option<usize>,
    /// Qwen4's residual streams.
    pub hyper: Option<HyperConnections>,
    /// The indexer that picks what the attention layers see (Qwen4).
    pub index: Option<BlockIndex>,
    /// The layers whose input takes n-gram embeddings (Qwen4).
    pub ngrams: Vec<NgramConfig>,
    /// Mixture-of-experts layers, when there are any...
    pub moe: Option<MoeConfig>,
    pub latent: Option<LatentAttention>,
    /// The checkpoint's query and key projections have the two values rotary
    /// turns together in rows beside each other, and not half a head apart.
    pub interleaved_rotary: bool,
    /// Which of its three positions each pair of a token turns by, for a model
    /// whose pictures take places (Qwen's `mrope`).
    pub axes: Option<RopeAxes>,
    /// Every layer slides and the caller gives a sequence the same pages again
    /// once they are out of every window, so that its text may be longer than
    /// the cache (an encoder of sound).
    pub ring: bool,
    /// ...and which layers are, `n_layers` of them. In one, the feed-forward
    /// width is that of the shared expert (0: none).
    pub moe_layers: Vec<bool>,
}

/// `intermediate_size`: one width, or one per layer (Gemma 3n).
#[derive(Deserialize, Clone)]
#[serde(untagged)]
enum Widths {
    One(usize),
    PerLayer(Vec<usize>),
}

/// The JSON file as written, before checks. Unknown keys are ignored.
#[derive(Deserialize)]
struct RawConfig {
    model_type: String,
    canvas_length: Option<usize>,
    vocab_size: usize,
    hidden_size: usize,
    /// Absent when every layer is a mixture of experts (Qwen3.5 MoE).
    intermediate_size: Option<Widths>,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    rms_norm_eps: f32,
    max_position_embeddings: usize,
    hidden_act: Option<String>,
    hidden_activation: Option<String>,
    tie_word_embeddings: Option<bool>,
    attention_bias: Option<bool>,
    #[serde(default)]
    use_sliding_window: bool,
    layer_types: Option<Vec<String>>,
    /// Gemma 3 without `layer_types` (older configs): every this many'th
    /// layer is global, the others slide (transformers' default is 6).
    sliding_window_pattern: Option<usize>,
    #[serde(rename = "_sliding_window_pattern")]
    sliding_window_pattern_saved: Option<usize>,
    #[serde(default)]
    mlp_bias: bool,
    rope_theta: Option<f32>,
    rope_scaling: Option<serde_json::Value>,
    rope_parameters: Option<serde_json::Value>,
    rope_local_base_freq: Option<f32>,
    sliding_window: Option<usize>,
    query_pre_attn_scalar: Option<f32>,
    final_logit_softcapping: Option<f32>,
    /// A GGUF model's norms, stored with the 1 a zero-centred norm adds.
    #[serde(default)]
    gguf_norms_offset: bool,
    /// Query and key rows in the order of Mistral's own format.
    #[serde(default)]
    interleaved_rotary: bool,
    /// A GGUF model's value heads, in llama.cpp's order: `DeltaNet::tiled`.
    #[serde(default)]
    gguf_tiled_value_heads: bool,
    attn_logit_softcapping: Option<f32>,
    linear_conv_kernel_dim: Option<usize>,
    linear_key_head_dim: Option<usize>,
    linear_value_head_dim: Option<usize>,
    linear_num_key_heads: Option<usize>,
    linear_num_value_heads: Option<usize>,
    global_head_dim: Option<usize>,
    per_layer_config: Option<serde_json::Value>,
    num_global_key_value_heads: Option<usize>,
    num_kv_shared_layers: Option<usize>,
    #[serde(default)]
    use_double_wide_mlp: bool,
    hidden_size_per_layer_input: Option<usize>,
    embedding_dim: Option<usize>,
    vocab_size_per_layer_input: Option<usize>,
    #[serde(default)]
    attention_k_eq_v: bool,
    #[serde(default)]
    enable_moe_block: bool,
    use_bidirectional_attention: Option<serde_json::Value>,
    altup_num_inputs: Option<usize>,
    altup_active_idx: Option<usize>,
    altup_correct_scale: Option<bool>,
    laurel_rank: Option<usize>,
    activation_sparsity_pattern: Option<Vec<f32>>,
    num_experts: Option<usize>,
    /// transformers 5's name for it.
    num_local_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    /// Gemma 4's name for it.
    top_k_experts: Option<usize>,
    moe_intermediate_size: Option<usize>,
    shared_expert_intermediate_size: Option<usize>,
    /// Mistral 4's and DeepSeek's names.
    first_k_dense_replace: Option<usize>,
    q_lora_rank: Option<usize>,
    kv_lora_rank: Option<usize>,
    qk_rope_head_dim: Option<usize>,
    qk_nope_head_dim: Option<usize>,
    v_head_dim: Option<usize>,
    norm_topk_prob: Option<bool>,
    decoder_sparse_step: Option<usize>,
    mlp_only_layers: Option<Vec<usize>>,
    /// Qwen4's.
    output_gate_type: Option<String>,
    full_attention_interval: Option<usize>,
    /// RecurrentGemma's.
    lru_width: Option<usize>,
    conv1d_width: Option<usize>,
    partial_rotary_factor: Option<f32>,
    hc_count: Option<usize>,
    hc_lowrank: Option<usize>,
    indexer_n_heads: Option<usize>,
    indexer_kv_heads: Option<usize>,
    indexer_head_dim: Option<usize>,
    indexer_budget: Option<usize>,
    indexer_compress_ratio: Option<usize>,
    ple_layer_ids: Option<Vec<usize>>,
    ple_embed_dim: Option<usize>,
    ple_conv_kernel_size: Option<usize>,
    ngram_size: Option<usize>,
    heads_per_ngram: Option<usize>,
    ngram_vocab_size_base: Option<u64>,
    make_ngram_vocab_size_divisible_by: Option<u64>,
    seed: Option<u64>,
    eos_token_id: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct RopeParameters {
    rope_theta: Option<f32>,
    rope_type: Option<String>,
    /// transformers 4's name for rope_type.
    #[serde(rename = "type")]
    kind: Option<String>,
    partial_rotary_factor: Option<f32>,
    factor: Option<f32>,
    beta_fast: Option<f32>,
    beta_slow: Option<f32>,
    original_max_position_embeddings: Option<usize>,
    attention_factor: Option<f32>,
    mscale: Option<f32>,
    mscale_all_dim: Option<f32>,
    truncate: Option<bool>,
    llama_4_scaling_beta: Option<f32>,
    /// Qwen's: the pairs that turn by time, down and across, one section after
    /// another or in turns.
    mrope_section: Option<[usize; 3]>,
    mrope_interleaved: Option<bool>,
}

impl RopeParameters {
    fn rope_type(&self) -> &str {
        self.rope_type
            .as_deref()
            .or(self.kind.as_deref())
            .unwrap_or("default")
    }

    /// YaRN's settings, as transformers fills them in.
    fn yarn(&self, max_position_embeddings: usize) -> Result<Yarn, ModelError> {
        let original = self.original_max_position_embeddings.ok_or_else(|| {
            ModelError::Config("YaRN without original_max_position_embeddings".to_string())
        })?;
        let factor = self
            .factor
            .unwrap_or(max_position_embeddings as f32 / original as f32);
        let attention_factor = match (self.attention_factor, self.mscale, self.mscale_all_dim) {
            (Some(a), _, _) => a,
            (None, Some(m), Some(all)) if m != 0.0 && all != 0.0 => {
                yarn_mscale(factor, m) / yarn_mscale(factor, all)
            }
            _ => yarn_mscale(factor, 1.0),
        };
        Ok(Yarn {
            factor,
            beta_fast: self.beta_fast.filter(|&b| b != 0.0).unwrap_or(32.0),
            beta_slow: self.beta_slow.filter(|&b| b != 0.0).unwrap_or(1.0),
            original_max: original,
            attention_factor,
            truncate: self.truncate.unwrap_or(true),
        })
    }
}

/// The bfloat16 nearest to `x`.
fn to_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    let up = (bits & 0x8000) != 0 && (bits & 0x1_7fff) != 0;
    f32::from_bits((bits & 0xffff_0000) + (u32::from(up) << 16))
}

/// What transformers takes for a Mistral whose config leaves it out, as the
/// first Pixtral's does.
fn fill_mistral(text: &mut serde_json::Value) {
    let all = serde_json::json!({
        "vocab_size": 32_000, "hidden_size": 4096, "intermediate_size": 14_336,
        "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8,
        "max_position_embeddings": 131_072, "rms_norm_eps": 1e-6,
    });
    fill(text, all);
}

/// Mistral 4's config in the words of the others. Its heads become those of
/// the cache (`LatentAttention`).
fn fill_mistral4(text: &mut serde_json::Value) -> Result<(), ModelError> {
    let number = |name: &str| text[name].as_u64();
    for (name, one) in [
        ("n_group", 1.0),
        ("topk_group", 1.0),
        ("routed_scaling_factor", 1.0),
    ] {
        if text[name].as_f64().is_some_and(|v| v != one) {
            return Err(ModelError::Unsupported(format!("{name} {}", text[name])));
        }
    }
    let missing = |name: &str| ModelError::Config(format!("`{name}` is missing"));
    let turned = number("qk_rope_head_dim").ok_or_else(|| missing("qk_rope_head_dim"))?;
    let latent = number("kv_lora_rank").ok_or_else(|| missing("kv_lora_rank"))?;
    let each = number("moe_intermediate_size").ok_or_else(|| missing("moe_intermediate_size"))?;
    let shared = number("n_shared_experts").unwrap_or(0) * each;
    let experts = number("n_routed_experts").or(number("num_local_experts"));
    text["head_dim"] = (turned + latent).into();
    text["num_key_value_heads"] = 1.into();
    text["num_experts"] = experts.into();
    text["shared_expert_intermediate_size"] = shared.into();
    Ok(())
}

fn latent_attention(raw: &RawConfig) -> Result<LatentAttention, ModelError> {
    let need = |v: Option<usize>, name: &str| {
        v.filter(|&v| v > 0)
            .ok_or_else(|| ModelError::Config(format!("`{name}` is missing")))
    };
    Ok(LatentAttention {
        query: raw.q_lora_rank,
        latent: need(raw.kv_lora_rank, "kv_lora_rank")?,
        turned: need(raw.qk_rope_head_dim, "qk_rope_head_dim")?,
        still: need(raw.qk_nope_head_dim, "qk_nope_head_dim")?,
        value: need(raw.v_head_dim, "v_head_dim")?,
    })
}

/// Puts into `text` what `all` has and it lacks.
fn fill(text: &mut serde_json::Value, all: serde_json::Value) {
    if let (Some(text), serde_json::Value::Object(all)) = (text.as_object_mut(), all) {
        for (key, value) in all {
            text.entry(key).or_insert(value);
        }
    }
}

/// What transformers' Gemma and Gemma 2 configs say by themselves, where
/// PaliGemma's `text_config` does not.
fn fill_gemma(text: &mut serde_json::Value) {
    let mut all = serde_json::json!({
        "rms_norm_eps": 1e-6, "max_position_embeddings": 8192, "head_dim": 256,
        "rope_theta": 10000.0, "hidden_activation": "gelu_pytorch_tanh",
    });
    if text["model_type"] == "gemma2" {
        let more = serde_json::json!({
            "query_pre_attn_scalar": 256, "sliding_window": 4096,
            "attn_logit_softcapping": 50.0, "final_logit_softcapping": 30.0,
        });
        if let (Some(all), serde_json::Value::Object(more)) = (all.as_object_mut(), more) {
            all.extend(more);
        }
    }
    fill(text, all);
}

/// A RecurrentGemma's config in the words of the others, with what
/// transformers fills in.
fn fill_recurrent_gemma(config: &mut serde_json::Value) {
    fill_gemma(config);
    let n = config["num_hidden_layers"].as_u64().unwrap_or(0) as usize;
    let usual = ["recurrent", "recurrent", "attention"].map(String::from);
    let blocks = config["block_types"].as_array().map(|all| {
        let names = all.iter().filter_map(|t| t.as_str());
        names.map(String::from).collect::<Vec<_>>()
    });
    let blocks = blocks.unwrap_or(usual.to_vec());
    let of = |t: &String| match t.as_str() {
        "recurrent" => "recurrent".to_string(),
        "attention" => "sliding_attention".to_string(),
        other => other.to_string(),
    };
    let types: Vec<String> = blocks.iter().map(of).cycle().take(n).collect();
    config["layer_types"] = types.into();
    for (here, there) in [
        ("sliding_window", "attention_window_size"),
        ("final_logit_softcapping", "logits_soft_cap"),
    ] {
        if config[here].is_null() {
            config[here] = config[there].take();
        }
    }
    // Half of it for the gate.
    if let Some(both) = config["intermediate_size"].as_u64() {
        config["intermediate_size"] = (both / 2).into();
    }
}

impl LlamaConfig {
    /// A T5Gemma: a decoder of Gemma 2's layers, or of Gemma 3's for the second,
    /// and an encoder of the same.
    fn t5_gemma(json: &serde_json::Value) -> Result<Self, ModelError> {
        let second = json["model_type"] == "t5gemma2";
        if json["tie_word_embeddings"] == false {
            return Err(ModelError::Unsupported(
                "a T5Gemma with an output layer of its own".to_string(),
            ));
        }
        let part = |name: &str| -> Result<Self, ModelError> {
            let whole = &json[name];
            let mut part = match &whole["text_config"] {
                text if text.is_object() => text.clone(),
                _ => whole.clone(),
            };
            if !part.is_object() {
                return Err(ModelError::Config(format!("a T5Gemma without its {name}")));
            }
            part["model_type"] = if second { "gemma3_text" } else { "gemma2" }.into();
            part["tie_word_embeddings"] = true.into();
            part["quantization_config"] = json["quantization_config"].clone();
            if !second {
                fill_gemma(&mut part);
            }
            Self::from_json(&part.to_string())
        };
        let (mut encoder, mut decoder) = (part("encoder")?, part("decoder")?);
        let window = encoder.sliding_window.unwrap_or(0);
        encoder.both_ways = true;
        // As each one's mask in transformers has it.
        encoder.reach = Some(match second {
            true => [window.div_ceil(2).saturating_sub(1), window / 2],
            false => [window; 2],
        });
        let token = |v: &serde_json::Value| v.as_u64().map(|t| t as usize);
        encoder.own_row = token(&json["eoi_token_index"])
            .or(token(&json["encoder"]["eoi_token_index"]))
            .filter(|&t| second && t < encoder.vocab_size);
        if second && encoder.hidden_size != decoder.hidden_size {
            return Err(ModelError::Config(format!(
                "an encoder {} wide for a decoder {} wide that reads its states as its own",
                encoder.hidden_size, decoder.hidden_size
            )));
        }
        let start = token(&json["decoder_start_token_id"]);
        let start = start.or(token(&json["decoder"]["bos_token_id"]));
        decoder.source = Some(Box::new(SourceConfig {
            encoder,
            merged: second,
            start: start.unwrap_or(2) as u32,
        }));
        Ok(decoder)
    }

    /// Parses and checks a `config.json`.
    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let config = |e: serde_json::Error| ModelError::Config(e.to_string());
        let mut json: serde_json::Value = serde_json::from_str(text).map_err(config)?;
        if matches!(json["model_type"].as_str(), Some("t5gemma" | "t5gemma2")) {
            return Self::t5_gemma(&json);
        }
        // How the checkpoint stores its matrices sits at the top.
        let quant = CheckpointQuant::from_config(&json)?;
        // A model with a vision tower keeps its text model's numbers apart.
        let tie_on_top = json["tie_word_embeddings"].as_bool();
        let pali = json["model_type"] == "paligemma";
        let block = json["canvas_length"].clone();
        if let Some(text_config) = json.get_mut("text_config").map(serde_json::Value::take) {
            json = text_config;
        }
        if pali {
            // To later tokens in its prompts alone, as their media says
            // (`whole_prompt`).
            json["use_bidirectional_attention"] = false.into();
            fill_gemma(&mut json);
        }
        if json["model_type"] == "diffusion_gemma_text" {
            // Gemma 4 26B-A4B's layers.
            json["model_type"] = "gemma4_text".into();
            json["enable_moe_block"] = json["num_experts"].as_u64().is_some_and(|n| n > 0).into();
            json["attention_k_eq_v"] = true.into();
            json["canvas_length"] = block.clone();
        }
        if json["model_type"] == "recurrent_gemma" {
            fill_recurrent_gemma(&mut json);
        }
        // The Qwens that see are those that read text, with an eye.
        let plain = match json["model_type"].as_str() {
            Some("qwen2_vl" | "qwen2_vl_text" | "qwen2_5_vl" | "qwen2_5_vl_text") => "qwen2",
            Some("qwen3_vl_text") => "qwen3",
            Some("qwen3_vl_moe_text") => "qwen3_moe",
            _ => "",
        };
        if plain == "qwen3_moe" {
            // Whatever its config says of it.
            json["norm_topk_prob"] = true.into();
        }
        if !plain.is_empty() {
            json["model_type"] = plain.into();
        }
        if json["model_type"] == "mistral" {
            fill_mistral(&mut json);
        }
        if json["model_type"] == "mistral4" {
            fill_mistral4(&mut json)?;
        }
        let mut raw: RawConfig = serde_json::from_value(json).map_err(config)?;
        if let Some(tie) = tie_on_top {
            raw.tie_word_embeddings = Some(tie);
        }
        let architecture = match raw.model_type.as_str() {
            "llama" => Architecture::Llama,
            // A mixture of experts is its family's decoder with another
            // feed-forward.
            "qwen2" | "qwen2_moe" => Architecture::Qwen2,
            "qwen3" | "qwen3_moe" => Architecture::Qwen3,
            "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text" | "qwen3_next" => {
                Architecture::Qwen35
            }
            "qwen4" | "qwen4_text" | "qwen4_moe" | "qwen4_moe_text" | "qwen4_exp"
            | "qwen4_exp_text" => Architecture::Qwen4,
            "gemma" => Architecture::Gemma,
            "gemma2" => Architecture::Gemma2,
            "vaultgemma" => Architecture::VaultGemma,
            "gemma3_text" => Architecture::Gemma3,
            "mistral" | "ministral" | "mixtral" => Architecture::Mistral,
            "ministral3" => Architecture::Ministral3,
            "mistral4" => Architecture::Mistral4,
            "gemma4_text" | "gemma4_unified_text" | "embedding_gemma2_text" => Architecture::Gemma4,
            "gemma3n_text" => Architecture::Gemma3n,
            "recurrent_gemma" => Architecture::RecurrentGemma,
            other => {
                return Err(ModelError::Unsupported(format!("model_type `{other}`")));
            }
        };
        let gemma = matches!(
            architecture,
            Architecture::Gemma
                | Architecture::Gemma2
                | Architecture::Gemma3
                | Architecture::Gemma3n
                | Architecture::Gemma4
                | Architecture::VaultGemma
                | Architecture::RecurrentGemma
        );
        let griffin = architecture == Architecture::RecurrentGemma;
        let gemma3 = architecture == Architecture::Gemma3;
        let gemma3n = architecture == Architecture::Gemma3n;
        let gemma4 = architecture == Architecture::Gemma4;
        let embedder = raw.model_type == "embedding_gemma2_text";
        // What Gemma 3n shares with Gemma 4: plain norms, the value norm,
        // unscaled q·k, KV sharing, per-layer inputs.
        let gemma_late = gemma3n || gemma4;
        let n = raw.num_hidden_layers;
        let (moe, moe_layers) = mixture(&raw)?;
        let mut layer_intermediate = match &raw.intermediate_size {
            None if n > 0 && moe_layers.iter().all(|&m| m) => vec![0; n],
            None => {
                return Err(ModelError::Config(
                    "`intermediate_size` is missing".to_string(),
                ));
            }
            Some(Widths::One(w)) => vec![*w; n],
            Some(Widths::PerLayer(w)) if w.len() == n => w.clone(),
            Some(Widths::PerLayer(w)) => {
                return Err(ModelError::Config(format!(
                    "{} feed-forward widths for {n} layers",
                    w.len()
                )));
            }
        };
        if let Some(m) = moe {
            for (width, _) in layer_intermediate
                .iter_mut()
                .zip(&moe_layers)
                .filter(|(_, moe)| **moe)
            {
                *width = m.shared.unwrap_or(0);
            }
        }
        let intermediate_size = layer_intermediate.iter().copied().max().unwrap_or(0);
        let activation_sparsity = match (&raw.activation_sparsity_pattern, gemma3n) {
            (Some(p), true) if p.len() == n => p.clone(),
            (Some(p), true) => {
                return Err(ModelError::Config(format!(
                    "{} sparsity values for {n} layers",
                    p.len()
                )));
            }
            _ => vec![0.0; n],
        };
        if activation_sparsity
            .iter()
            .any(|&s| !(0.0..1.0).contains(&s))
        {
            return Err(ModelError::Config(format!(
                "activation sparsity {activation_sparsity:?}"
            )));
        }
        let altup = match (gemma3n, raw.altup_num_inputs) {
            (true, Some(k)) if (1..=attunellm_core::MAX_MIX).contains(&k) => {
                if raw.altup_active_idx.unwrap_or(0) != 0 {
                    return Err(ModelError::Unsupported(
                        "an AltUp stream other than 0 through the layers".to_string(),
                    ));
                }
                Some(AltUp {
                    inputs: k,
                    correct_scale: raw.altup_correct_scale.unwrap_or(true),
                })
            }
            (true, Some(k)) => {
                return Err(ModelError::Unsupported(format!("{k} AltUp streams")));
            }
            _ => None,
        };
        // An embedder's tokens see later ones too; with "vision" only those of
        // a picture do.
        let both_ways = embedder
            || (raw.use_bidirectional_attention.as_ref())
                .is_some_and(|v| !v.is_null() && v != "vision" && v != false);
        if both_ways && !gemma3 && !embedder {
            return Err(ModelError::Unsupported(format!(
                "attention to later tokens in `{}`",
                raw.model_type
            )));
        }
        // Without per-layer inputs their vocabulary says nothing: 0 in
        // Google's own 4-bit 12B.
        let per_layer_inputs = raw.hidden_size_per_layer_input.is_some_and(|d| d > 0);
        let of_its_own = (raw.vocab_size_per_layer_input).is_some_and(|v| v != raw.vocab_size);
        if gemma4 && per_layer_inputs && of_its_own {
            return Err(ModelError::Unsupported(
                "Gemma 4 per-layer inputs over a vocabulary of their own".to_string(),
            ));
        }
        let activation = raw
            .hidden_activation
            .clone()
            .or(raw.hidden_act.clone())
            .unwrap_or_else(|| "silu".to_string());
        let mlp_activation = match activation.as_str() {
            "silu" => MlpActivation::Silu,
            "gelu_pytorch_tanh" | "gelu_new" if gemma => MlpActivation::GeluTanh,
            // Gemma 1's configs say "gelu"; transformers runs the tanh form.
            "gelu" if architecture == Architecture::Gemma => MlpActivation::GeluTanh,
            other => {
                return Err(ModelError::Unsupported(format!("activation `{other}`")));
            }
        };
        if !gemma && (raw.final_logit_softcapping.is_some() || raw.attn_logit_softcapping.is_some())
        {
            return Err(ModelError::Unsupported("logit softcapping".to_string()));
        }
        // Qwen2's q, k and v always have biases (its config has no switch);
        // the others say so in `attention_bias`. o_proj never has one here:
        // Llama ties it to the same switch, which this engine does not do.
        let attention_bias = match architecture {
            Architecture::Qwen2 => true,
            _ => raw.attention_bias.unwrap_or(false),
        };
        if attention_bias && architecture != Architecture::Qwen2 {
            return Err(ModelError::Unsupported(
                "attention biases outside Qwen2 (Llama's include o_proj)".to_string(),
            ));
        }
        if raw.mlp_bias {
            return Err(ModelError::Unsupported("feed-forward biases".to_string()));
        }
        let qwen4 = architecture == Architecture::Qwen4;
        let hybrid = architecture == Architecture::Qwen35 || qwen4;
        // transformers' Mistral and Ministral 3 put `sliding_window`, when
        // set, on every layer whatever `layer_types` says (Ministral 8B
        // 2410's config has both); its Ministral class follows the types.
        let window_everywhere = ["mistral", "ministral3", "mixtral"]
            .contains(&raw.model_type.as_str())
            && raw.sliding_window.is_some();
        let per_type_windows = gemma || raw.model_type == "ministral";
        let mut sliding_layers = vec![window_everywhere; raw.num_hidden_layers];
        // As transformers fills them in for a Gemma 3 config without them.
        let derived: Vec<String>;
        let sliding_by_default = matches!(
            architecture,
            Architecture::Gemma2
                | Architecture::VaultGemma
                | Architecture::Gemma3
                | Architecture::Gemma3n
                | Architecture::Gemma4
        );
        let layer_types = match (&raw.layer_types, sliding_by_default) {
            (None, true) => {
                // Gemma 2: every other layer slides; Gemma 3: five of six.
                let default = match architecture {
                    Architecture::Gemma2 | Architecture::VaultGemma => 2,
                    _ => 6,
                };
                let pattern = raw
                    .sliding_window_pattern
                    .or(raw.sliding_window_pattern_saved)
                    .unwrap_or(default)
                    .max(1);
                derived = (0..raw.num_hidden_layers)
                    .map(|i| {
                        if (i + 1) % pattern == 0 {
                            "full_attention".to_string()
                        } else {
                            "sliding_attention".to_string()
                        }
                    })
                    .collect();
                Some(&derived)
            }
            (None, _) if hybrid => {
                let every = raw.full_attention_interval.unwrap_or(4).max(1);
                derived = (0..raw.num_hidden_layers)
                    .map(|i| match (i + 1) % every {
                        0 => "full_attention".to_string(),
                        _ => "linear_attention".to_string(),
                    })
                    .collect();
                Some(&derived)
            }
            (types, _) => types.as_ref(),
        };
        let layer_types = if window_everywhere { None } else { layer_types };
        let layer_kinds = match layer_types {
            None => vec![LayerKind::Attention; raw.num_hidden_layers],
            Some(types) => types
                .iter()
                .enumerate()
                .map(|(i, t)| match t.as_str() {
                    "full_attention" => Ok(LayerKind::Attention),
                    // transformers' name for Qwen4's.
                    "indexed_attention" if qwen4 => Ok(LayerKind::Attention),
                    "linear_attention" if hybrid => Ok(LayerKind::Linear),
                    "recurrent" if griffin => Ok(LayerKind::Recurrence),
                    "sliding_attention" if per_type_windows => {
                        if let Some(s) = sliding_layers.get_mut(i) {
                            *s = true;
                        }
                        Ok(LayerKind::Attention)
                    }
                    "sliding_attention" => Err(ModelError::Unsupported(
                        "sliding-window attention".to_string(),
                    )),
                    other => Err(ModelError::Unsupported(format!("layer type `{other}`"))),
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        let sliding_window = if sliding_layers.contains(&true) {
            let window = raw.sliding_window.ok_or_else(|| {
                ModelError::Config("sliding layers without `sliding_window`".to_string())
            })?;
            // EmbeddingGemma 2 says how many tokens on each side.
            Some(if embedder { 2 * window } else { window })
        } else {
            None
        };
        if layer_kinds.len() != raw.num_hidden_layers {
            return Err(ModelError::Config(format!(
                "{} layer types for {} layers",
                layer_kinds.len(),
                raw.num_hidden_layers
            )));
        }
        if raw.use_sliding_window {
            return Err(ModelError::Unsupported(
                "sliding-window attention".to_string(),
            ));
        }
        // transformers 4 keeps scaling apart (`rope_scaling`) from theta at
        // the top; transformers 5 nests both in `rope_parameters`. Linear
        // scaling there is for the global layers (Gemma 3 4B's).
        let mut global_rope_factor = None;
        let mut rope_parameters = raw.rope_parameters.clone();
        if let Some(scaling) = raw.rope_scaling.as_ref().filter(|v| !v.is_null()) {
            let kind = scaling.get("rope_type").or(scaling.get("type"));
            if kind.and_then(|t| t.as_str()) == Some("linear") {
                match scaling["factor"].as_f64() {
                    Some(f) if f > 0.0 => global_rope_factor = Some(f as f32),
                    _ => {
                        return Err(ModelError::Unsupported(format!("RoPE scaling {scaling}")));
                    }
                }
            } else {
                if rope_parameters.is_some() {
                    return Err(ModelError::Config(
                        "both rope_scaling and rope_parameters".to_string(),
                    ));
                }
                let mut merged = scaling.clone();
                if let Some(theta) = raw.rope_theta {
                    merged["rope_theta"] = theta.into();
                }
                rope_parameters = Some(merged);
            }
        }
        let rope = |v: &serde_json::Value| -> Result<RopeParameters, ModelError> {
            let p: RopeParameters = serde_json::from_value(v.clone()).map_err(config)?;
            match p.rope_type() {
                "yarn" => Ok(p),
                "linear" if !p.factor.is_some_and(|f| f > 0.0) => Err(ModelError::Config(
                    "linear RoPE scaling without a factor".to_string(),
                )),
                "linear" => Ok(p),
                // Qwen's `mrope` is the usual one for texts.
                kind if ["default", "mrope"].contains(&kind)
                    || (kind == "proportional" && gemma4) =>
                {
                    if p.factor.is_some_and(|f| f != 1.0) {
                        return Err(ModelError::Unsupported("RoPE scaling".to_string()));
                    }
                    Ok(p)
                }
                other => Err(ModelError::Unsupported(format!("RoPE type `{other}`"))),
            }
        };
        let theta_of = |p: &RopeParameters| {
            p.rope_theta
                .or(raw.rope_theta)
                .ok_or_else(|| ModelError::Config("rope_parameters without rope_theta".to_string()))
        };
        // Unsaid, a quarter of each head turns in the hybrids, and else all.
        // (half in RecurrentGemma).
        let rotary_default = match (hybrid, griffin) {
            (true, _) => raw.partial_rotary_factor.unwrap_or(0.25),
            (_, true) => raw.partial_rotary_factor.unwrap_or(0.5),
            _ => 1.0,
        };
        let mut yarn = None;
        let mut axes = None;
        let mut query_scale = None;
        // transformers 5 nests RoPE per layer type when the types differ
        // (Gemma 3); the sliding layers' theta is its own.
        // Gemma 4's global layers' proportional rotary: the share of their
        // pairs that turn.
        let mut global_rotary_factor = None;
        let (rope_theta, rotary_factor, rope_theta_local) = match &rope_parameters {
            Some(v) if v.get("full_attention").is_some() => {
                let full = rope(&v["full_attention"])?;
                let local = match v.get("sliding_attention") {
                    Some(l) => {
                        let l = rope(l)?;
                        if l.partial_rotary_factor.is_some_and(|f| f != 1.0)
                            || l.rope_type() != "default"
                        {
                            return Err(ModelError::Unsupported(
                                "partial rotary or RoPE scaling in the sliding layers".to_string(),
                            ));
                        }
                        Some(theta_of(&l)?)
                    }
                    None => None,
                };
                if full.rope_type() != "default" {
                    global_rope_factor = full.factor;
                }
                if full.rope_type() == "proportional" {
                    global_rotary_factor = Some(full.partial_rotary_factor.unwrap_or(1.0));
                    (theta_of(&full)?, 1.0, local)
                } else {
                    let share = full.partial_rotary_factor.unwrap_or(1.0);
                    // Their heads may be larger than the sliding layers',
                    // and turn whole too (EmbeddingGemma 2's).
                    if gemma4 && share == 1.0 {
                        global_rotary_factor = Some(1.0);
                    }
                    (theta_of(&full)?, share, local)
                }
            }
            // Qwen3.5's mrope sections matter for images only: text has
            // the same position on every axis, which is plain rotary.
            Some(v) => {
                let p = rope(v)?;
                axes = p.mrope_section.map(|sections| RopeAxes {
                    sections,
                    interleaved: p.mrope_interleaved.unwrap_or(false),
                });
                if p.rope_type() == "linear" {
                    global_rope_factor = p.factor;
                }
                if p.rope_type() == "yarn" {
                    yarn = Some(p.yarn(raw.max_position_embeddings)?);
                }
                if matches!(
                    architecture,
                    Architecture::Ministral3 | Architecture::Mistral4
                ) {
                    let beta = p.llama_4_scaling_beta.ok_or_else(|| {
                        ModelError::Config("ministral3 without llama_4_scaling_beta".to_string())
                    })?;
                    let original = p.original_max_position_embeddings.ok_or_else(|| {
                        ModelError::Config(
                            "ministral3 without original_max_position_embeddings".to_string(),
                        )
                    })?;
                    query_scale = Some((beta, original as f32));
                }
                (
                    theta_of(&p)?,
                    p.partial_rotary_factor.unwrap_or(rotary_default),
                    None,
                )
            }
            // Unset, Gemma 3's bases are transformers' defaults: 1e6 for the
            // global layers, 1e4 for the sliding ones.
            None if gemma3 || gemma_late => (
                raw.rope_theta.unwrap_or(1_000_000.0),
                1.0,
                Some(raw.rope_local_base_freq.unwrap_or(10_000.0)),
            ),
            None => (
                raw.rope_theta.unwrap_or(10_000.0),
                rotary_default,
                raw.rope_local_base_freq,
            ),
        };
        // Linear scaling leaves the sliding layers alone (Gemma 3's rule); a
        // model that slides everywhere would lose it unseen.
        if window_everywhere && global_rope_factor.is_some() {
            return Err(ModelError::Unsupported(
                "linear RoPE scaling with a sliding window on every layer".to_string(),
            ));
        }
        let n_heads = raw.num_attention_heads;
        let n_kv_heads = raw.num_key_value_heads.unwrap_or(n_heads);
        if n_heads == 0 || n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(ModelError::Config(format!(
                "{n_heads} query heads cannot be shared evenly by {n_kv_heads} key/value heads"
            )));
        }
        let head_dim = raw.head_dim.unwrap_or(raw.hidden_size / n_heads);
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(ModelError::Config(format!(
                "head_dim {head_dim} must be even"
            )));
        }
        // Gemma scales queries by query_pre_attn_scalar^-1/2: the kernels'
        // own head_dim^-1/2 unless the two differ. Gemma 4 does not scale.
        let attn_scale = match raw.query_pre_attn_scalar {
            _ if gemma_late => Some(1.0),
            Some(q) if q <= 0.0 => {
                return Err(ModelError::Config(format!("query_pre_attn_scalar {q}")));
            }
            Some(q) if q != head_dim as f32 => Some(1.0 / q.sqrt()),
            _ => None,
        };
        let latent = match architecture {
            Architecture::Mistral4 => Some(latent_attention(&raw)?),
            _ => None,
        };
        // DeepSeek scales every score, and not only what rotary turns.
        let attn_scale = match latent {
            Some(l) => {
                let all = rope_parameters.as_ref().and_then(|p| {
                    let of = |name: &str| p[name].as_f64().map(|v| v as f32);
                    let yarn = p["rope_type"] == "yarn" || p["type"] == "yarn";
                    let m = of("mscale_all_dim").filter(|&m| yarn && m != 0.0)?;
                    Some(yarn_mscale(of("factor").unwrap_or(1.0), m))
                });
                Some(all.unwrap_or(1.0).powi(2) / ((l.turned + l.still) as f32).sqrt())
            }
            None => attn_scale,
        };
        let cap = |c: Option<f32>| c.filter(|&v| v > 0.0);
        let rotary_dim = match latent {
            Some(l) => l.turned,
            None => (head_dim as f32 * rotary_factor) as usize,
        };
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
            return Err(ModelError::Config(format!(
                "rotary over {rotary_dim} of a head of {head_dim}"
            )));
        }
        let delta_net = if layer_kinds.contains(&LayerKind::Linear) {
            let need = |v: Option<usize>, name: &str| {
                v.ok_or_else(|| ModelError::Config(format!("`{name}` is missing")))
            };
            let net = DeltaNet {
                n_k_heads: need(raw.linear_num_key_heads, "linear_num_key_heads")?,
                n_v_heads: need(raw.linear_num_value_heads, "linear_num_value_heads")?,
                k_dim: need(raw.linear_key_head_dim, "linear_key_head_dim")?,
                v_dim: need(raw.linear_value_head_dim, "linear_value_head_dim")?,
                conv_kernel: need(raw.linear_conv_kernel_dim, "linear_conv_kernel_dim")?,
                tiled: raw.gguf_tiled_value_heads,
                half_state: false,
                sigmoid_gate: match raw.output_gate_type.as_deref() {
                    None | Some("silu" | "swish") => false,
                    Some("sigmoid") => true,
                    Some(other) => {
                        return Err(ModelError::Unsupported(format!(
                            "a DeltaNet output gate of `{other}`"
                        )));
                    }
                },
            };
            if !net.valid() {
                return Err(ModelError::Unsupported(format!(
                    "Gated DeltaNet shape {net:?}"
                )));
            }
            Some(net)
        } else {
            None
        };
        let rg_lru = match layer_kinds.contains(&LayerKind::Recurrence) {
            true => {
                let lru = RgLru {
                    width: raw.lru_width.unwrap_or(raw.hidden_size),
                    blocks: n_heads,
                    taps: raw.conv1d_width.unwrap_or(4),
                };
                if !lru.valid() {
                    return Err(ModelError::Unsupported(format!("{lru:?}")));
                }
                Some(lru)
            }
            false => None,
        };
        let (hyper, index, ngrams) = match qwen4 {
            true => qwen4_parts(&raw, &layer_kinds, rotary_dim)?,
            false => (None, None, Vec::new()),
        };
        let gemma4_parts = if gemma4 {
            gemma4_layers(
                &raw,
                &sliding_layers,
                head_dim,
                global_rotary_factor,
                &layer_intermediate,
            )?
        } else {
            Gemma4Layers {
                global_head_dim: None,
                global_kv_heads: None,
                global_rope_pairs: None,
                kv_shared_from: if gemma3n {
                    kv_sharing(raw.num_kv_shared_layers.unwrap_or(0), &sliding_layers)?
                } else {
                    vec![None; n]
                },
                layer_intermediate: layer_intermediate.clone(),
            }
        };
        let ple_vocab = match raw.vocab_size_per_layer_input {
            Some(v) if gemma3n && v < raw.vocab_size && v > 0 => Some(v),
            Some(v) if gemma3n && v > raw.vocab_size => {
                return Err(ModelError::Config(format!(
                    "a per-layer table of {v} rows for {} tokens",
                    raw.vocab_size
                )));
            }
            _ => None,
        };
        let diffusion = match raw.canvas_length {
            Some(0) => return Err(ModelError::Config("blocks of no tokens".to_string())),
            block => block.map(Diffusion::usual),
        };
        Ok(Self {
            reach: None,
            source: None,
            own_row: None,
            diffusion,
            global_head_dim: gemma4_parts.global_head_dim,
            global_kv_heads: gemma4_parts.global_kv_heads,
            global_values_are_keys: gemma4 && raw.attention_k_eq_v,
            global_rope_pairs: gemma4_parts.global_rope_pairs,
            v_norm: gemma_late,
            global_rope_factor,
            kv_shared_from: gemma4_parts.kv_shared_from,
            layer_intermediate: gemma4_parts.layer_intermediate,
            per_layer_input: if gemma_late {
                raw.hidden_size_per_layer_input.filter(|&p| p > 0)
            } else {
                None
            },
            layer_scalars: gemma4,
            per_layer_tables: !embedder,
            embedding_dim: raw.embedding_dim.filter(|_| embedder),
            altup,
            laurel_rank: raw.laurel_rank.filter(|&r| gemma3n && r > 0),
            activation_sparsity,
            ple_vocab,
            hyper,
            index,
            ngrams,
            moe,
            moe_layers,
            latent,
            interleaved_rotary: raw.interleaved_rotary,
            axes,
            ring: false,
            architecture,
            quant,
            attention_bias,
            qk_norm: matches!(
                architecture,
                Architecture::Qwen3
                    | Architecture::Qwen35
                    | Architecture::Qwen4
                    | Architecture::Gemma3
                    | Architecture::Gemma3n
                    | Architecture::Gemma4
            ),
            attn_softcap: cap(raw.attn_logit_softcapping),
            final_softcap: cap(raw.final_logit_softcapping),
            attn_scale,
            layer_kinds,
            rotary_dim,
            attn_output_gate: hybrid,
            delta_net,
            rg_lru,
            layer_biases: griffin,
            // Gemma 4's norms scale by their weights as stored; GGUF files
            // already hold Gemma's 1 + w.
            zero_centered_norms: (hybrid || (gemma && !gemma_late)) && !raw.gguf_norms_offset,
            mlp_activation,
            sliding_window,
            both_ways,
            sliding_layers,
            rope_theta_local: if gemma3 || gemma_late {
                rope_theta_local
            } else {
                None
            },
            embed_scale: gemma.then(|| {
                let root = (raw.hidden_size as f32).sqrt();
                // In RecurrentGemma a bfloat16 whatever the rest is.
                if griffin { to_bf16(root) } else { root }
            }),
            sandwich_norms: gemma
                && !matches!(
                    architecture,
                    Architecture::Gemma | Architecture::VaultGemma | Architecture::RecurrentGemma
                ),
            yarn,
            query_scale,
            vocab_size: raw.vocab_size,
            hidden_size: raw.hidden_size,
            intermediate_size,
            n_layers: raw.num_hidden_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta,
            max_position_embeddings: raw.max_position_embeddings,
            // Gemma's configs leave it out: transformers' default is tied.
            tie_word_embeddings: raw.tie_word_embeddings.unwrap_or(gemma),
        })
    }

    /// The longest sequence this engine runs: the model's positions (the
    /// kernels the plan picks for a model with sliding layers have windows).
    pub fn context_limit(&self) -> usize {
        self.max_position_embeddings
    }

    /// The score rules of every layer together, for choosing kernels: the
    /// sliding window if any layer slides, the soft-cap and the scale.
    pub fn score_rules(&self) -> attunellm_core::ScoreRules {
        attunellm_core::ScoreRules {
            window: match self.both_ways || self.source.is_some() {
                true => 0,
                false => self.sliding_window.unwrap_or(0),
            },
            ranged: self.source.is_some() || (self.both_ways && self.sliding_window.is_some()),
            softcap: self.attn_softcap.unwrap_or(0.0),
            scale: self.attn_scale.unwrap_or(0.0),
        }
    }

    /// Layer `l`'s score rules: the window (or range) only if it slides.
    pub fn layer_rules(&self, l: usize) -> attunellm_core::ScoreRules {
        let rules = self.score_rules();
        if self.slides(l) || self.source.is_some() {
            return rules;
        }
        attunellm_core::ScoreRules {
            window: 0,
            ranged: false,
            ..rules
        }
    }

    /// Whether layer `l` sees only the tokens near each.
    pub fn slides(&self, l: usize) -> bool {
        self.sliding_layers.get(l).copied().unwrap_or(false)
    }

    /// RoPE's theta in layer `l`.
    pub fn theta(&self, l: usize) -> f32 {
        match (self.sliding_layers.get(l), self.rope_theta_local) {
            (Some(true), Some(local)) => local,
            _ => self.rope_theta,
        }
    }

    /// Values per token in one layer's key (or value) cache.
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Values per token in the queries (and the attention output).
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Whether layer `l` attends to every position (not within a window).
    pub fn is_global(&self, l: usize) -> bool {
        !self.sliding_layers.get(l).copied().unwrap_or(false)
    }

    /// Layer `l`'s head size: Gemma 4's full-attention layers have their own.
    pub fn head_dim_of(&self, l: usize) -> usize {
        match self.global_head_dim {
            Some(g) if self.is_global(l) => g,
            _ => self.head_dim,
        }
    }

    /// Layer `l`'s key (or value) heads: the larger Gemma 4s'
    /// full-attention layers have fewer.
    pub fn kv_heads_of(&self, l: usize) -> usize {
        match self.global_kv_heads {
            Some(g) if self.is_global(l) => g,
            _ => self.n_kv_heads,
        }
    }

    /// Whether layer `l` has no value projection: its values are its keys,
    /// before the keys' norm and rotary.
    pub fn values_are_keys(&self, l: usize) -> bool {
        self.global_values_are_keys && self.is_global(l)
    }

    /// Layer `l`'s query values per token.
    pub fn q_dim_of(&self, l: usize) -> usize {
        self.n_heads * self.head_dim_of(l)
    }

    /// Layer `l`'s key (or value) values per token.
    pub fn kv_dim_of(&self, l: usize) -> usize {
        self.kv_heads_of(l) * self.head_dim_of(l)
    }

    /// The largest head, queries, keys and feed-forward of any layer: the
    /// sizes of a step's scratch.
    pub fn max_head_dim(&self) -> usize {
        self.head_dim.max(self.global_head_dim.unwrap_or(0))
    }

    /// The values the output projection of layer `l` reads.
    pub fn mixed_dim_of(&self, l: usize) -> usize {
        match self.latent {
            Some(latent) => self.n_heads * latent.value,
            None => self.q_dim_of(l),
        }
    }

    pub fn max_q_dim(&self) -> usize {
        self.n_heads * self.max_head_dim()
    }

    pub fn max_kv_dim(&self) -> usize {
        let global = self.global_kv_heads.unwrap_or(self.n_kv_heads);
        self.kv_dim()
            .max(global * self.global_head_dim.unwrap_or(self.head_dim))
    }

    pub fn max_intermediate(&self) -> usize {
        self.layer_intermediate
            .iter()
            .copied()
            .max()
            .unwrap_or(self.intermediate_size)
    }

    /// Layer `l`'s feed-forward width.
    pub fn intermediate_of(&self, l: usize) -> usize {
        self.layer_intermediate
            .get(l)
            .copied()
            .unwrap_or(self.intermediate_size)
    }

    /// Layer `l`'s mixture of experts, if it is one.
    pub fn moe_of(&self, l: usize) -> Option<MoeConfig> {
        self.moe
            .filter(|_| self.moe_layers.get(l).copied().unwrap_or(false))
    }

    /// Layer `l`'s linear RoPE scaling: the divisor of its frequencies (0:
    /// none).
    pub fn rope_factor_of(&self, l: usize) -> f32 {
        match self.global_rope_factor {
            Some(f) if self.is_global(l) => f,
            _ => 0.0,
        }
    }

    /// Layer `l`'s rotary: the leading values of each head it turns (0: the
    /// whole head) and how many of their pairs turn (0: all).
    pub fn rotary_of(&self, l: usize) -> (usize, usize) {
        match self.global_rope_pairs {
            Some(pairs) if self.is_global(l) => (0, pairs),
            _ if self.rotary_dim == self.head_dim_of(l) => (0, 0),
            _ => (self.rotary_dim, 0),
        }
    }

    /// Layers with softmax attention: the ones with a KV cache.
    pub fn attention_layers(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|&&k| k == LayerKind::Attention)
            .count()
    }

    /// The shape of a row of the residual: Qwen4's streams, or one.
    pub fn streams(&self) -> Streams {
        Streams {
            count: self.hyper.map_or(1, |h| h.streams),
            width: self.hidden_size,
        }
    }

    /// The convolution over a layer's n-gram embeddings.
    pub fn ngram_conv(&self, n: &NgramConfig) -> CausalConv {
        CausalConv {
            channels: self.streams().values(),
            kernel: n.conv_kernel,
            dilation: n.order,
        }
    }

    /// Whether any layer keeps a recurrent state per sequence.
    pub fn recurrent(&self) -> bool {
        self.delta_net.is_some()
            || self.rg_lru.is_some()
            || self.index.is_some()
            || !self.ngrams.is_empty()
    }
}

/// What Qwen4 has beside Qwen3.5: its residual streams, its attention's
/// indexer, and the layers that take n-gram embeddings.
type Qwen4Parts = (
    Option<HyperConnections>,
    Option<BlockIndex>,
    Vec<NgramConfig>,
);

/// `Qwen4Parts` as transformers' Qwen4ExpTextConfig and its families read them.
fn qwen4_parts(
    raw: &RawConfig,
    kinds: &[LayerKind],
    rotary: usize,
) -> Result<Qwen4Parts, ModelError> {
    let hyper = HyperConnections {
        streams: raw.hc_count.unwrap_or(4),
        rank: raw.hc_lowrank.unwrap_or(320),
    };
    if !(2..=attunellm_core::MAX_STREAMS).contains(&hyper.streams) || hyper.rank == 0 {
        return Err(ModelError::Unsupported(format!("{hyper:?}")));
    }
    let index = if kinds.contains(&LayerKind::Attention) {
        let need = |v: Option<usize>, name: &str| {
            v.ok_or_else(|| ModelError::Config(format!("`{name}` is missing")))
        };
        let index = BlockIndex {
            heads: need(raw.indexer_n_heads, "indexer_n_heads")?,
            dim: need(raw.indexer_head_dim, "indexer_head_dim")?,
            rotary,
            block: need(raw.indexer_compress_ratio, "indexer_compress_ratio")?,
            budget: need(raw.indexer_budget, "indexer_budget")?,
        };
        if !index.valid() || raw.indexer_kv_heads.unwrap_or(1) != 1 {
            return Err(ModelError::Unsupported(format!(
                "{index:?} with {:?} key heads",
                raw.indexer_kv_heads
            )));
        }
        Some(index)
    } else {
        None
    };
    let mut layers = raw.ple_layer_ids.clone().unwrap_or_default();
    layers.sort_unstable();
    layers.dedup();
    let spec = NgramSpec {
        vocab: raw.vocab_size,
        seed: raw.seed.unwrap_or(1234),
        base: raw.ngram_vocab_size_base.unwrap_or(20_000_000),
        multiple: raw.make_ngram_vocab_size_divisible_by.unwrap_or(128),
    };
    let ngrams = layers
        .iter()
        .enumerate()
        .map(|(i, &layer)| {
            // Counted from 1, and among the linear layers, as transformers
            // has it.
            let of = layer
                .checked_sub(1)
                .filter(|&l| kinds.get(l) == Some(&LayerKind::Linear));
            let of = of
                .ok_or_else(|| ModelError::Config(format!("n-gram embeddings at layer {layer}")))?;
            let eos = match &raw.eos_token_id {
                Some(serde_json::Value::Array(all)) => all.first().and_then(|v| v.as_u64()),
                Some(one) => one.as_u64(),
                None => None,
            };
            let eos = eos.and_then(|v| u32::try_from(v).ok()).ok_or_else(|| {
                ModelError::Config("n-gram embeddings without eos_token_id".to_string())
            })?;
            NgramConfig::new(
                [i, of],
                raw.ple_embed_dim.unwrap_or(raw.hidden_size),
                raw.ple_conv_kernel_size.unwrap_or(4),
                [
                    raw.ngram_size.unwrap_or(3),
                    raw.heads_per_ngram.unwrap_or(8),
                ],
                eos,
                &spec,
            )
        })
        .collect::<Result<_, _>>()?;
    Ok((Some(hyper), index, ngrams))
}

/// Gemma 4's per-layer shapes, from its config.
/// What a decoder reads beside its own text: what an encoder makes of the
/// prompt, in which every token sees all the others.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceConfig {
    pub encoder: LlamaConfig,
    /// The layers attend to their own text and the encoder's at once, with the
    /// same projections (T5Gemma 2), not to one after the other.
    pub merged: bool,
    /// The token an answer begins after.
    pub start: u32,
}

/// How a model that writes a block of tokens at a time makes it from noise:
/// pass after pass it keeps the tokens it is sure of and draws the others
/// anew. As transformers' `DiffusionGemmaGenerationConfig` has it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Diffusion {
    /// Tokens of a block.
    pub block: usize,
    /// The most passes over one.
    pub steps: usize,
    /// A pass keeps its surest tokens as long as those before have no more
    /// entropy together, in nats.
    pub entropy_bound: f32,
    /// What the logits are divided by: the second before the first pass,
    /// less for each, down to just above the first at the last.
    pub temperatures: [f32; 2],
    /// A block is done once its likeliest tokens are those of so many passes
    /// before, and their mean entropy is less than `confidence`.
    pub stable: usize,
    pub confidence: f32,
}

impl Diffusion {
    /// Blocks of `block` tokens, and for the rest what DiffusionGemma's
    /// `generation_config.json` says.
    pub fn usual(block: usize) -> Self {
        Self {
            block,
            steps: 48,
            entropy_bound: 0.1,
            temperatures: [0.4, 0.8],
            stable: 1,
            confidence: 0.005,
        }
    }

    /// With what `generation_config.json` says.
    pub fn with_settings(mut self, text: &str) -> Result<Self, ModelError> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        let real = |v: &serde_json::Value, usual: f32| v.as_f64().map_or(usual, |v| v as f32);
        let whole = |key: &str, usual| v[key].as_u64().map_or(usual, |n| n as usize);
        self.steps = whole("max_denoising_steps", self.steps);
        self.stable = whole("stability_threshold", self.stable);
        self.confidence = real(&v["confidence_threshold"], self.confidence);
        let [low, high] = self.temperatures;
        self.temperatures = [real(&v["t_min"], low), real(&v["t_max"], high)];
        self.entropy_bound = real(&v["sampler_config"]["entropy_bound"], self.entropy_bound);
        let kind = &v["sampler_config"]["_cls_name"];
        if !(kind.is_null() || kind == "EntropyBoundSamplerConfig") {
            return Err(ModelError::Unsupported(format!("blocks made by {kind}")));
        }
        let [low, high] = self.temperatures;
        if self.steps == 0 || low.min(high) < 0.0 || low.max(high) <= 0.0 {
            return Err(ModelError::Config(format!(
                "{} passes over a block, at temperatures {low} to {high}",
                self.steps
            )));
        }
        Ok(self)
    }

    /// The temperature of a pass, `left` of them to go with itself.
    pub fn temperature(&self, left: usize) -> f32 {
        let [low, high] = self.temperatures;
        low + (high - low) * (left as f32 / self.steps as f32)
    }
}

struct Gemma4Layers {
    global_head_dim: Option<usize>,
    global_kv_heads: Option<usize>,
    global_rope_pairs: Option<usize>,
    kv_shared_from: Vec<Option<usize>>,
    layer_intermediate: Vec<usize>,
}

/// The mixture-of-experts layers a config asks for, as its family's
/// transformers model reads it: their shape and which layers they are.
fn mixture(raw: &RawConfig) -> Result<(Option<MoeConfig>, Vec<bool>), ModelError> {
    let n = raw.num_hidden_layers;
    let kind = raw.model_type.as_str();
    // Whether the kept probabilities are normalized when the config does not
    // say, and whether a shared expert joins.
    let (normalize, shared) = match kind {
        "mixtral" => (true, false),
        "qwen3_moe" => (raw.norm_topk_prob.unwrap_or(false), false),
        "qwen2_moe" => (raw.norm_topk_prob.unwrap_or(false), true),
        "qwen3_5_moe" | "qwen3_5_moe_text" => (true, true),
        "qwen3_next" => (raw.norm_topk_prob.unwrap_or(true), true),
        "qwen4_moe" | "qwen4_moe_text" | "qwen4_exp" | "qwen4_exp_text" => {
            (raw.norm_topk_prob.unwrap_or(true), true)
        }
        // Its shared feed-forward is the layer's own, `intermediate_size`.
        "gemma4_text" if raw.enable_moe_block => (true, true),
        "mistral4" => (
            raw.norm_topk_prob.unwrap_or(true),
            raw.shared_expert_intermediate_size != Some(0),
        ),
        _ => return Ok((None, vec![false; n])),
    };
    let need = |v: Option<usize>, name: &str| {
        v.filter(|&v| v > 0)
            .ok_or_else(|| ModelError::Config(format!("`{name}` is missing")))
    };
    let normed = kind == "gemma4_text";
    // Mixtral's experts and Gemma 4's shared feed-forward have the config's
    // one width.
    let one = match &raw.intermediate_size {
        Some(Widths::One(w)) => Some(*w),
        _ => None,
    };
    let route = MoeRoute {
        experts: need(raw.num_experts.or(raw.num_local_experts), "num_experts")?,
        top_k: need(
            raw.num_experts_per_tok.or(raw.top_k_experts),
            "num_experts_per_tok",
        )?,
        normalize,
    };
    route
        .check()
        .map_err(|e| ModelError::Unsupported(e.to_string()))?;
    let moe = MoeConfig {
        route,
        intermediate: need(
            raw.moe_intermediate_size
                .or(one.filter(|_| kind == "mixtral")),
            "moe_intermediate_size",
        )?,
        shared: if shared {
            Some(need(
                raw.shared_expert_intermediate_size
                    .or(one.filter(|_| normed)),
                "shared_expert_intermediate_size",
            )?)
        } else {
            None
        },
        gated: shared && !normed && kind != "mistral4",
        normed,
    };
    // Some Qwen layers may stay dense.
    let step = raw.decoder_sparse_step.unwrap_or(1).max(1);
    let dense = raw.mlp_only_layers.as_deref().unwrap_or_default();
    let by_step = matches!(kind, "qwen2_moe" | "qwen3_moe" | "qwen3_next");
    let layers = (0..n)
        .map(|i| !by_step || (!dense.contains(&i) && (i + 1).is_multiple_of(step)))
        .enumerate()
        .map(|(i, mixture)| mixture && i >= raw.first_k_dense_replace.unwrap_or(0))
        .collect();
    Ok((Some(moe), layers))
}

/// As transformers' Gemma4TextConfig works them out: the full-attention
/// layers' heads (`per_layer_config`'s, else `global_head_dim`, 512 by
/// default), their proportional rotary's turning pairs
/// (`int(factor · head_dim / 2)`), which layers reuse which layer's keys and
/// values (from `num_hidden_layers - num_kv_shared_layers` on, each the last
/// earlier unshared layer of its type), and the feed-forwards doubled in
/// those layers (`use_double_wide_mlp`).
fn gemma4_layers(
    raw: &RawConfig,
    sliding: &[bool],
    head_dim: usize,
    rotary_factor: Option<f32>,
    widths: &[usize],
) -> Result<Gemma4Layers, ModelError> {
    let n = raw.num_hidden_layers;
    let mut global = None;
    let mut kv_heads = raw.num_global_key_value_heads;
    match &raw.per_layer_config {
        Some(serde_json::Value::Object(layers)) => {
            for (key, layer) in layers {
                let l: usize = key
                    .parse()
                    .map_err(|_| ModelError::Config(format!("per_layer_config key {key}")))?;
                if sliding.get(l).copied().unwrap_or(true) {
                    return Err(ModelError::Unsupported(format!(
                        "per_layer_config for layer {l}, not a full-attention layer"
                    )));
                }
                let own = layer["num_key_value_heads"].as_u64().map(|h| h as usize);
                match (kv_heads, own) {
                    (_, None) => {}
                    (None, Some(_)) => kv_heads = own,
                    (Some(g), Some(h)) if g == h => {}
                    _ => {
                        return Err(ModelError::Unsupported(
                            "full-attention layers with different numbers of key heads".to_string(),
                        ));
                    }
                }
                let d = layer["head_dim"].as_u64().map(|d| d as usize);
                match (global, d) {
                    (_, None) => {}
                    (None, Some(d)) => global = Some(d),
                    (Some(g), Some(d)) if g == d => {}
                    _ => {
                        return Err(ModelError::Unsupported(
                            "full-attention layers with heads of different sizes".to_string(),
                        ));
                    }
                }
            }
        }
        _ => global = Some(raw.global_head_dim.unwrap_or(512)),
    }
    let global = global.filter(|&g| g != head_dim);
    if global.is_some_and(|g| g == 0 || !g.is_multiple_of(2)) {
        return Err(ModelError::Config(format!("global head_dim {global:?}")));
    }
    let kv_heads = kv_heads.filter(|&h| Some(h) != raw.num_key_value_heads);
    if kv_heads.is_some_and(|h| h == 0 || !raw.num_attention_heads.is_multiple_of(h)) {
        return Err(ModelError::Config(format!(
            "{} query heads over {kv_heads:?} key heads",
            raw.num_attention_heads
        )));
    }
    let full_dim = global.unwrap_or(head_dim);
    let global_rope_pairs = rotary_factor.map(|f| (f * full_dim as f32 / 2.0) as usize);
    let kv_shared_from = kv_sharing(raw.num_kv_shared_layers.unwrap_or(0), sliding)?;
    let layer_intermediate = (0..n)
        .map(|l| {
            if raw.use_double_wide_mlp && kv_shared_from[l].is_some() {
                2 * widths[l]
            } else {
                widths[l]
            }
        })
        .collect();
    Ok(Gemma4Layers {
        global_head_dim: global,
        global_kv_heads: kv_heads,
        global_rope_pairs,
        kv_shared_from,
        layer_intermediate,
    })
}

/// Gemma 3n's and 4's KV sharing, as transformers works it out: from layer
/// `n - shared` on, each layer reads the keys and values of the last
/// earlier unshared layer of its type (sliding or full).
fn kv_sharing(shared: usize, sliding: &[bool]) -> Result<Vec<Option<usize>>, ModelError> {
    let n = sliding.len();
    if shared >= n && shared > 0 {
        return Err(ModelError::Unsupported(
            "every layer sharing keys and values".to_string(),
        ));
    }
    let first_shared = n - shared;
    let mut from = vec![None; n];
    for (l, f) in from.iter_mut().enumerate().skip(first_shared) {
        let source = (0..first_shared).rev().find(|&s| sliding[s] == sliding[l]);
        *f = Some(source.ok_or_else(|| {
            ModelError::Config(format!(
                "layer {l} shares keys and values with no earlier layer of its type"
            ))
        })?);
    }
    Ok(from)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Mistral-shaped text config with `extra` fields added or replaced.
    fn mistral(model_type: &str, extra: serde_json::Value) -> Result<LlamaConfig, ModelError> {
        let mut v = serde_json::json!({
            "model_type": model_type, "vocab_size": 32768, "hidden_size": 4096,
            "intermediate_size": 14336, "num_hidden_layers": 4, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-5,
            "rope_theta": 1e6, "max_position_embeddings": 32768, "tie_word_embeddings": false,
            "hidden_act": "silu", "sliding_window": null
        });
        for (k, x) in extra.as_object().unwrap() {
            v[k] = x.clone();
        }
        LlamaConfig::from_json(&v.to_string())
    }

    #[test]
    fn the_first_pixtral_s_text_has_transformers_defaults() {
        let text = r#"{"model_type": "llava", "text_config": {"model_type": "mistral",
            "hidden_size": 5120, "head_dim": 128, "num_hidden_layers": 40, "rms_norm_eps": 1e-05,
            "rope_theta": 1e9, "sliding_window": null, "vocab_size": 131072}}"#;
        let c = LlamaConfig::from_json(text).unwrap();
        assert_eq!((c.n_heads, c.n_kv_heads, c.head_dim), (32, 8, 128));
        assert_eq!((c.n_layers, c.intermediate_size), (40, 14_336));
    }

    #[test]
    fn mistral_puts_its_window_on_every_layer_whatever_the_layer_types() {
        // Mistral 7B v0.1.
        let c = mistral("mistral", serde_json::json!({"sliding_window": 4096})).unwrap();
        assert_eq!(c.architecture, Architecture::Mistral);
        assert_eq!(c.sliding_layers, [true; 4]);
        // v0.2 and v0.3: none.
        let c = mistral("mistral", serde_json::json!({})).unwrap();
        assert_eq!(c.sliding_layers, [false; 4]);
        assert_eq!(c.sliding_window, None);
        // Ministral 8B 2410: model_type mistral with alternating layer types,
        // which transformers' Mistral ignores.
        let types = [
            "full_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
        ];
        let c = mistral(
            "mistral",
            serde_json::json!({"sliding_window": 32768, "layer_types": types}),
        )
        .unwrap();
        assert_eq!(c.sliding_layers, [true; 4]);
        // transformers' Ministral class follows the types.
        let c = mistral(
            "ministral",
            serde_json::json!({"sliding_window": 32768, "layer_types": types}),
        )
        .unwrap();
        assert_eq!(c.sliding_layers, [false, true, false, true]);
    }

    #[test]
    fn ministral3_s_yarn_matches_transformers() {
        let rope = serde_json::json!({
            "beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0, "llama_4_scaling_beta": 0.1,
            "mscale": 1.0, "mscale_all_dim": 1.0, "original_max_position_embeddings": 16384,
            "rope_theta": 1e6, "rope_type": "yarn", "type": "yarn"
        });
        let text = serde_json::json!({"rope_parameters": rope, "max_position_embeddings": 262144});
        let c = mistral("ministral3", text).unwrap();
        assert_eq!(c.architecture, Architecture::Ministral3);
        assert_eq!(c.query_scale, Some((0.1, 16384.0)));
        let y = c.yarn.clone().unwrap();
        assert_eq!(y.attention_factor, 1.0);
        // transformers 5.27.1's inverse frequencies for Ministral 3 3B.
        let f = y.inv_freq(c.rope_theta, c.rotary_dim);
        assert_eq!(f.len(), 64);
        for (i, want) in [
            (0, 1.0),
            (10, 0.115_478_2),
            (20, 0.013_335_215),
            (30, 6.907_023e-4),
            (40, 1.111_424_6e-5),
            (63, 7.755_861e-8),
        ] {
            assert!((f[i] - want).abs() <= want * 1e-5, "{i}: {} {want}", f[i]);
        }
        // The same in transformers 4's form: rope_scaling beside rope_theta.
        let mut legacy = rope.clone();
        legacy.as_object_mut().unwrap().remove("rope_theta");
        let old = mistral(
            "ministral3",
            serde_json::json!({"rope_scaling": legacy, "max_position_embeddings": 262144}),
        )
        .unwrap();
        assert_eq!((old.yarn, old.query_scale), (c.yarn, c.query_scale));
    }

    #[test]
    fn yarn_s_attention_factor_follows_mscale() {
        let rope = |extra: serde_json::Value| {
            let mut r = serde_json::json!({"rope_type": "yarn", "factor": 4.0, "rope_theta": 1e4,
                                           "original_max_position_embeddings": 4096});
            for (k, x) in extra.as_object().unwrap() {
                r[k] = x.clone();
            }
            mistral("mistral", serde_json::json!({"rope_parameters": r}))
                .unwrap()
                .yarn
                .unwrap()
                .attention_factor
        };
        assert!((rope(serde_json::json!({})) - (0.1 * 4f32.ln() + 1.0)).abs() < 1e-6);
        assert_eq!(rope(serde_json::json!({"attention_factor": 0.5})), 0.5);
        let both = rope(serde_json::json!({"mscale": 2.0, "mscale_all_dim": 1.0}));
        assert!((both - (0.2 * 4f32.ln() + 1.0) / (0.1 * 4f32.ln() + 1.0)).abs() < 1e-6);
    }

    #[test]
    fn other_rope_scalings_are_refused() {
        let scaled = |extra: serde_json::Value| mistral("mistral", extra);
        for kind in ["llama3", "dynamic", "longrope"] {
            let c = scaled(serde_json::json!({"rope_scaling": {"type": kind, "factor": 2.0}}));
            assert!(matches!(c, Err(ModelError::Unsupported(_))), "{kind}");
        }
        // Linear scaling applies to layers that do not slide.
        let linear = serde_json::json!({"type": "linear", "factor": 2.0});
        let c = scaled(serde_json::json!({"rope_scaling": linear, "sliding_window": null}));
        assert_eq!(c.unwrap().rope_factor_of(0), 2.0);
        let c = scaled(serde_json::json!({"rope_scaling": linear, "sliding_window": 16}));
        assert!(matches!(c, Err(ModelError::Unsupported(_))));
    }

    /// SmolLM2-135M's config.json, as on the Hugging Face Hub (transformers 4.x layout).
    const SMOLLM2: &str = r#"{"architectures": ["LlamaForCausalLM"], "attention_bias": false,
        "attention_dropout": 0.0, "bos_token_id": 0, "eos_token_id": 0, "hidden_act": "silu",
        "hidden_size": 576, "initializer_range": 0.041666666666666664, "intermediate_size": 1536,
        "is_llama_config": true, "max_position_embeddings": 8192, "model_type": "llama",
        "num_attention_heads": 9, "num_hidden_layers": 30, "num_key_value_heads": 3,
        "pretraining_tp": 1, "rms_norm_eps": 1e-05, "rope_interleaved": false,
        "rope_scaling": null, "rope_theta": 100000, "tie_word_embeddings": true,
        "torch_dtype": "bfloat16", "transformers_version": "4.40.1", "use_cache": true,
        "vocab_size": 49152}"#;

    #[test]
    fn reads_smollm2() {
        let c = LlamaConfig::from_json(SMOLLM2).unwrap();
        assert_eq!(
            (c.n_layers, c.hidden_size, c.intermediate_size),
            (30, 576, 1536)
        );
        assert_eq!((c.n_heads, c.n_kv_heads, c.head_dim), (9, 3, 64));
        assert_eq!((c.vocab_size, c.max_position_embeddings), (49152, 8192));
        assert_eq!((c.rope_theta, c.rms_norm_eps), (100_000.0, 1e-5));
        assert!(c.tie_word_embeddings);
        assert_eq!((c.q_dim(), c.kv_dim()), (576, 192));
    }

    #[test]
    fn reads_the_transformers_5_layout() {
        let text = include_str!("../tests/fixtures/tiny_llama/config.json");
        let c = LlamaConfig::from_json(text).unwrap();
        assert_eq!((c.n_heads, c.n_kv_heads, c.head_dim), (4, 2, 8));
        assert_eq!(c.rope_theta, 10_000.0);
        assert!(c.tie_word_embeddings);
    }

    /// Qwen2.5-0.5B-Instruct's config.json (transformers 4.x layout).
    const QWEN25: &str = r#"{"architectures": ["Qwen2ForCausalLM"], "attention_dropout": 0.0,
        "bos_token_id": 151643, "eos_token_id": 151645, "hidden_act": "silu", "hidden_size": 896,
        "initializer_range": 0.02, "intermediate_size": 4864, "max_position_embeddings": 32768,
        "max_window_layers": 21, "model_type": "qwen2", "num_attention_heads": 14,
        "num_hidden_layers": 24, "num_key_value_heads": 2, "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0, "sliding_window": 32768, "tie_word_embeddings": true,
        "torch_dtype": "bfloat16", "transformers_version": "4.43.1", "use_cache": true,
        "use_sliding_window": false, "vocab_size": 151936}"#;

    /// Qwen3-0.6B's config.json (transformers 4.x layout).
    const QWEN3: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "attention_bias": false,
        "attention_dropout": 0.0, "bos_token_id": 151643, "eos_token_id": 151645, "head_dim": 128,
        "hidden_act": "silu", "hidden_size": 1024, "initializer_range": 0.02,
        "intermediate_size": 3072, "max_position_embeddings": 40960, "max_window_layers": 28,
        "model_type": "qwen3", "num_attention_heads": 16, "num_hidden_layers": 28,
        "num_key_value_heads": 8, "rms_norm_eps": 1e-06, "rope_scaling": null,
        "rope_theta": 1000000, "sliding_window": null, "tie_word_embeddings": true,
        "torch_dtype": "bfloat16", "transformers_version": "4.51.0", "use_cache": true,
        "use_sliding_window": false, "vocab_size": 151936}"#;

    #[test]
    fn reads_qwen2_with_its_biases() {
        let c = LlamaConfig::from_json(QWEN25).unwrap();
        assert_eq!(c.architecture, Architecture::Qwen2);
        assert!(c.attention_bias && !c.qk_norm);
        assert_eq!((c.n_heads, c.n_kv_heads, c.head_dim), (14, 2, 64));
        assert_eq!((c.rope_theta, c.vocab_size), (1_000_000.0, 151_936));
        let tiny = LlamaConfig::from_json(include_str!("../tests/fixtures/tiny_qwen2/config.json"))
            .unwrap();
        assert!(tiny.attention_bias && !tiny.tie_word_embeddings);
    }

    #[test]
    fn reads_qwen3_with_qk_norm_and_its_own_head_size() {
        let c = LlamaConfig::from_json(QWEN3).unwrap();
        assert_eq!(c.architecture, Architecture::Qwen3);
        assert!(c.qk_norm && !c.attention_bias);
        // 16 heads of 128 make 2048 query values for a hidden size of 1024.
        assert_eq!(
            (c.n_heads, c.head_dim, c.q_dim(), c.kv_dim()),
            (16, 128, 2048, 1024)
        );
        let tiny = LlamaConfig::from_json(include_str!("../tests/fixtures/tiny_qwen3/config.json"))
            .unwrap();
        assert_eq!((tiny.head_dim, tiny.hidden_size), (64, 64));
    }

    #[test]
    fn refuses_sliding_windows_and_stray_biases() {
        let sliding = QWEN25.replace(
            r#""use_sliding_window": false"#,
            r#""use_sliding_window": true"#,
        );
        assert!(matches!(
            LlamaConfig::from_json(&sliding),
            Err(ModelError::Unsupported(_))
        ));
        let types = QWEN3.replace(
            r#""use_cache": true"#,
            r#""use_cache": true, "layer_types": ["full_attention", "sliding_attention"]"#,
        );
        assert!(matches!(
            LlamaConfig::from_json(&types),
            Err(ModelError::Unsupported(_))
        ));
        let llama_bias = SMOLLM2.replace(r#""attention_bias": false"#, r#""attention_bias": true"#);
        assert!(matches!(
            LlamaConfig::from_json(&llama_bias),
            Err(ModelError::Unsupported(_))
        ));
    }

    /// An older Gemma 3 config names no layer types: transformers makes
    /// every sixth layer (or every `sliding_window_pattern`th) global.
    #[test]
    fn gemma3_without_layer_types_takes_its_pattern() {
        let text = include_str!("../tests/fixtures/tiny_gemma3/config.json");
        let full = LlamaConfig::from_json(text).unwrap();
        let mut raw: serde_json::Value = serde_json::from_str(text).unwrap();
        raw.as_object_mut().unwrap().remove("layer_types");
        let derived = LlamaConfig::from_json(&raw.to_string()).unwrap();
        assert_eq!(derived.sliding_layers, full.sliding_layers);
        assert_eq!(full.sliding_layers, [true, true, true, true, true, false]);
        raw.as_object_mut()
            .unwrap()
            .remove("_sliding_window_pattern");
        raw["sliding_window_pattern"] = 2.into();
        let every_other = LlamaConfig::from_json(&raw.to_string()).unwrap();
        assert_eq!(
            every_other.sliding_layers,
            [true, false, true, false, true, false]
        );
        assert_eq!(every_other.theta(0), 10_000.0);
        assert_eq!(every_other.theta(1), 1_000_000.0);
    }

    #[test]
    fn paligemma_leaves_out_what_gemma_s_config_says_by_itself() {
        let c = LlamaConfig::from_json(
            r#"{"model_type": "paligemma", "image_token_index": 257152, "projection_dim": 2048,
            "text_config": {"hidden_size": 2048, "intermediate_size": 16384, "model_type": "gemma",
            "num_attention_heads": 8, "num_hidden_layers": 18, "num_key_value_heads": 1,
            "vocab_size": 257216}, "vision_config": {"hidden_size": 1152}}"#,
        )
        .unwrap();
        assert_eq!((c.head_dim, c.max_position_embeddings), (256, 8192));
        assert_eq!((c.rms_norm_eps, c.rope_theta), (1e-6, 10000.0));
        assert!(c.tie_word_embeddings && !c.both_ways);
    }

    #[test]
    fn reads_qwen35_from_its_text_config() {
        let c = LlamaConfig::from_json(include_str!("../tests/fixtures/tiny_qwen35/config.json"))
            .unwrap();
        assert_eq!(c.architecture, Architecture::Qwen35);
        assert_eq!(
            c.layer_kinds,
            [
                LayerKind::Linear,
                LayerKind::Linear,
                LayerKind::Linear,
                LayerKind::Attention
            ]
        );
        assert_eq!(c.attention_layers(), 1);
        assert!(c.recurrent() && c.attn_output_gate && c.zero_centered_norms && c.qk_norm);
        assert_eq!((c.head_dim, c.rotary_dim), (32, 8)); // a quarter
        assert!(c.tie_word_embeddings); // from the top, not text_config
        let net = c.delta_net.unwrap();
        assert_eq!(
            (net.n_k_heads, net.n_v_heads, net.k_dim, net.v_dim),
            (2, 4, 16, 16)
        );
        assert_eq!((net.conv_dim(), net.in_width()), (128, 128 + 64 + 8));
        // Plain models: every layer attends, over the whole head.
        let q = LlamaConfig::from_json(QWEN3).unwrap();
        assert_eq!(q.attention_layers(), q.n_layers);
        assert_eq!(q.rotary_dim, q.head_dim);
        assert!(!q.recurrent() && !q.attn_output_gate);
    }

    #[test]
    fn refuses_rope_scaling_but_linear() {
        let with = |scaling: &str| {
            LlamaConfig::from_json(&SMOLLM2.replace(r#""rope_scaling": null"#, scaling))
        };
        assert!(matches!(
            with(r#""rope_scaling": {"type": "linear"}"#),
            Err(ModelError::Unsupported(_))
        ));
        assert!(matches!(
            with(r#""rope_scaling": {"rope_type": "llama3", "factor": 8.0}"#),
            Err(ModelError::Unsupported(_))
        ));
        let linear = with(r#""rope_scaling": {"rope_type": "linear", "factor": 4.0}"#).unwrap();
        assert_eq!(linear.rope_factor_of(0), 4.0);
    }

    #[test]
    fn refuses_another_architecture() {
        let text = SMOLLM2.replace(r#""model_type": "llama""#, r#""model_type": "gpt2""#);
        assert!(matches!(
            LlamaConfig::from_json(&text),
            Err(ModelError::Unsupported(_))
        ));
    }

    #[test]
    fn refuses_heads_that_do_not_group_evenly() {
        let text = SMOLLM2.replace(r#""num_key_value_heads": 3"#, r#""num_key_value_heads": 4"#);
        assert!(matches!(
            LlamaConfig::from_json(&text),
            Err(ModelError::Config(_))
        ));
    }

    #[test]
    fn a_missing_field_is_a_config_error() {
        let text = SMOLLM2.replace(r#""hidden_size": 576,"#, "");
        assert!(matches!(
            LlamaConfig::from_json(&text),
            Err(ModelError::Config(_))
        ));
    }
}
