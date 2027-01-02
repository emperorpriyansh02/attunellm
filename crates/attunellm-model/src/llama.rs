//! The Llama forward pass on any `Backend`, for a batch of sequences at once
//! over a paged KV cache.
//!
//! One `step` feeds a chunk of tokens for each sequence: one for a sequence
//! that is generating, many for a prompt read in chunks. Every token is one
//! row: it has its own position, its own KV slot, and its own row of the page
//! table (its sequence's pages) with its own length, so the paged attention of
//! slice 5 makes each token attend to the tokens before it, including the
//! ones earlier in its own chunk. Only each chunk's last row goes on to the
//! logits.
//!
//! Every buffer is allocated once in `new`, sized for `max_tokens` rows; a
//! step allocates nothing on the device. The single-sequence `forward` of
//! slices 3 and 4 is a chunk of one token whose pages are 0, 1, 2, ….
//!
//! Slice 9 makes steps cheaper without changing what they compute:
//! - weights and KV cache can be stored as `f16` (`Precision`), halving what
//!   a decoding step reads; the arithmetic stays `f32`;
//! - each residual add and the norm after it are one kernel (`add_rms_norm`);
//! - a decode step whose batch size has been seen before is recorded once as
//!   a device graph and then replayed with a single launch, so the CPU no
//!   longer pays a few microseconds for each of the ~15 kernels per layer.
//!   Every buffer is allocated once, so a recorded step's addresses stay
//!   valid; only the indices change between steps, and they are written to
//!   the same device buffers before the replay.

mod assistant;
mod blocks;
mod head;
mod latent;
mod source;

use std::collections::HashMap;
use std::sync::Arc;

use attunellm_core::{
    AttentionKernel, AttentionPlan, Backend, BatchLanguageModel, BlockAsk, BlockIndex, DeltaNet,
    DeviceBuffer, DeviceIndices, Dtype, EmbedSpec, EmbeddingModel, ExpertPicks, GenerateError,
    HeadAsk, KernelCheck, LanguageModel, NearLayout, PageMove, PagedAttention, Pooling, Precision,
    QkvLayout, QkvPrep, RankPlan, Ranked, RgLruWeights, RowMix, SPAN, ScoreRules, SeqChunk,
    TENSOR_PREFILL_ROWS, WeightSource, attention_tiles, int8_cache_fits, is_media_token, pool,
    worst_head,
};
use attunellm_quant::DequantRegistry;

use crate::cache::{Fit, KvLayout, PagedKvCache};
use crate::config::LayerKind;
use crate::config::{LlamaConfig, MlpActivation, MoeConfig};
use crate::drafter::Drafter;
use crate::error::ModelError;
use crate::matrix::{Matrix, table_dtype, upload_expert, upload_matrix, upload_values};
use crate::media::{Sees, Tower};
use crate::ngram::NgramTable;
use assistant::DeviceAssistant;
use blocks::{BlockRoom, Blocks, DeviceConditioning};
use head::{DeviceHead, HeadRoom};
use latent::{DeviceLatent, LatentScratch};
use source::{Scratch, Source, SourceSteps, source_len};

use crate::stacked::Stacked;
use crate::streams::{DeviceHyper, DeviceIndex, DeviceNgram, StreamScratch};
use crate::weights::{
    LayerBiases, LlamaWeightSet, LlamaWeights, Mixer, Mlp, MoeNorms, PleTables, PleWeights,
    RecurrenceWeights,
};

/// One layer on the device, with the matrices one step reads together
/// stacked: gate and up in one.
struct DeviceLayer<T> {
    attn_norm: T,
    mixer: DeviceMixer<T>,
    /// Gemma's norms on the mixer's and the feed-forward's outputs.
    post_attn_norm: Option<T>,
    mlp_norm: T,
    mlp: Option<DeviceMlp<T>>,
    moe: Option<DeviceMoe<T>>,
    post_mlp_norm: Option<T>,
    /// Gemma 4's per-layer input: gate, projection and the norm after it.
    ple: Option<DeviceLayerPle<T>>,
    /// Gemma 4's scalar on the layer's output.
    scalar: Option<f32>,
    /// Gemma 3n's AltUp router and coefficients, LAuReL, and its
    /// activation sparsity's multiplier of the standard deviation.
    altup: Option<DeviceAltUp<T>>,
    laurel: Option<DeviceLaurel<T>>,
    sparsity: Option<f32>,
    /// Qwen4's hyper-connections before the mixer and the feed-forward, whose
    /// norms are `attn_norm` and `mlp_norm`, and its n-gram embeddings.
    hyper: Option<[DeviceHyper<T>; 2]>,
    ngram: Option<DeviceNgram<T>>,
    biases: Option<LayerBiases<T>>,
}

/// A feed-forward's gate and up in one matrix, and its down.
struct DeviceMlp<T> {
    gate_up: Stacked<T>,
    down: T,
}

/// The same with gate and up in one buffer: every expert's of a mixture, as
/// `upload_experts` keeps them, and a drafting head's.
struct FusedMlp<T> {
    gate_up: T,
    down: T,
}

struct DeviceMoe<T> {
    config: MoeConfig,
    router: T,
    shared_gate: Option<T>,
    norms: Option<MoeNorms<T>>,
    /// Loaded last.
    experts: Option<FusedMlp<T>>,
}

struct DeviceAltUp<T> {
    router_norm: T,
    /// The router, scaled by 1 / hidden as transformers scales its input.
    router: T,
    prediction: T,
    correction: T,
}

struct DeviceLaurel<T> {
    left: T,
    right: T,
    norm: T,
}

struct DeviceLayerPle<T> {
    gate: T,
    proj: T,
    norm: T,
}

/// Gemma 4's per-layer inputs on the device: for layer `l`,
/// `norm(projections[l] · x) + table_l[token]`, with the scales of
/// transformers' `(norm(W x / √hidden) + table[token] · √dim) / √2` folded
/// into the weights.
struct DevicePle<T> {
    projections: Vec<T>,
    norm: T,
    tables: PleStore<T>,
}

/// Where the per-layer token tables are looked up.
enum PleStore<T> {
    /// On the device, one table per layer (scaled).
    Device(Vec<T>),
    /// On the host, each step's rows written to the device in `prepare`:
    /// E4B's tables (5.6 GB in f16) and the rest do not fit a 16 GB GPU
    /// together.
    Host(Arc<PleTables>),
    /// The model has none: its per-layer inputs are of the embeddings alone.
    None,
}

/// A layer's token mixer on the device.
enum DeviceMixer<T> {
    /// Softmax attention: Q, K and V in one matrix (`QkvLayout` rows).
    Attention {
        /// The KV cache layer it writes and reads (another layer's, which
        /// it only reads, under Gemma 4's KV sharing).
        cache_layer: usize,
        /// Its heads; without key and value heads when it reads another
        /// layer's keys and values.
        layout: QkvLayout,
        wqkv: Stacked<T>,
        wo: T,
        /// Qwen2's q, k and v biases, stacked like `wqkv`'s rows.
        bqkv: Option<T>,
        /// Qwen3's QK-norm weights.
        q_norm: Option<T>,
        k_norm: Option<T>,
        /// Qwen3.5's output gate projection.
        w_out_gate: Option<T>,
        /// What picks the blocks a token sees (Qwen4).
        index: Option<DeviceIndex<T>>,
        /// What makes queries, keys and values in `wqkv`'s place (Mistral 4).
        latent: Option<DeviceLatent<T>>,
    },
    /// A Gated DeltaNet: its input projections stacked into one matrix
    /// (`DeltaNet::in_width` rows: q, k and v, z, b, a).
    Linear {
        /// Its state buffers among the linear layers'.
        state: usize,
        w_in: Stacked<T>,
        conv: T,
        a_log: T,
        dt_bias: T,
        norm: T,
        w_out: T,
    },
    /// An RG-LRU and the gate beside it (RecurrentGemma).
    Recurrence {
        /// As `Linear`'s.
        state: usize,
        w: Box<RecurrenceWeights<T>>,
    },
}

impl<T: DeviceBuffer> DeviceMixer<T> {
    /// Whether every matmul of its input takes f16 activations.
    fn takes_halves<B: Backend<Buffer = T>>(&self, b: &B, rows: usize) -> bool {
        match self {
            DeviceMixer::Attention {
                latent: Some(w), ..
            } => w.takes_halves(b, rows),
            DeviceMixer::Attention {
                wqkv, w_out_gate, ..
            } => {
                let gate = w_out_gate.as_ref();
                wqkv.takes_halves(b, rows) && gate.is_none_or(|w| b.matmul_takes_halves(w, rows))
            }
            DeviceMixer::Linear { w_in, .. } => w_in.takes_halves(b, rows),
            DeviceMixer::Recurrence { w, .. } => {
                let mut both = [&w.w_x, &w.w_y].into_iter();
                both.all(|w| b.matmul_takes_halves(w, rows))
            }
        }
    }
}

/// Scratch for the Gated DeltaNet layers, one row per token, or for the
/// RG-LRU ones.
struct LinearScratch<T> {
    /// The stacked input projections; the unit's input.
    input: T,
    /// The convolution's output: q, k and v; the gate beside the unit.
    conv: T,
    /// The delta rule's output, then its gated norm; the unit's own scratch,
    /// then its output.
    core: T,
    normed: T,
}

/// The weights as a step uses them.
struct DeviceWeights<T> {
    embed: T,
    layers: Vec<DeviceLayer<T>>,
    final_norm: T,
    /// The output layer; `None` when it is the embedding table itself (tied,
    /// and stored as `f32` like the table, or as the weights are for Gemma).
    output: Option<T>,
    /// Gemma's scale of the rows looked up from a table it shares with the
    /// output layer.
    embed_scale: Option<f32>,
    ple: Option<DevicePle<T>>,
    /// Gemma 3n: the embeddings into AltUp streams 1 to k - 1, and back.
    altup_in: Vec<T>,
    altup_out: Vec<T>,
    /// Qwen4: what mixes the streams for the output layer, its norm
    /// `final_norm`; and the n-gram embeddings' tables, in their file.
    mixer: Option<DeviceHyper<T>>,
    ngrams: Vec<Arc<NgramTable>>,
    /// DiffusionGemma's.
    conditioning: Option<DeviceConditioning<T>>,
}

/// Gemma 3n's AltUp scratch: the streams, their predictions, the router's
/// outputs and the coefficients, LAuReL's, and a row of (1, -1) per row.
struct AltUpScratch<T> {
    streams: Vec<T>,
    preds: Vec<T>,
    modal: T,
    coefs: T,
    laurel_rank: T,
    laurel: T,
    plus_minus: T,
}

/// Scratch for the mixture-of-experts layers: one row per token, or per
/// token-expert pair.
struct MoeScratch<T, I> {
    scores: T,
    picks: ExpertPicks<T, I>,
    /// Each pair's token's normed hidden state, then its expert's fused
    /// projections, their product and its output.
    pair_in: T,
    pair_gate_up: T,
    pair_ffn: T,
    pair_out: T,
    /// The shared expert's output and its gate, when there is one.
    shared: Option<(T, T)>,
}

fn upload_mlp<B: Backend>(
    b: &B,
    m: &Mlp<Matrix>,
    wd: Dtype,
    hidden: usize,
) -> Result<DeviceMlp<B::Buffer>, ModelError> {
    Ok(DeviceMlp {
        gate_up: Stacked::upload(b, &[&m.gate, &m.up], wd, hidden)?,
        down: upload_matrix(b, &[&m.down], wd, m.down.len() / hidden)?,
    })
}

/// The device's memory kept free of experts: for what the kernels allocate
/// as they first run, and for a layer's experts on their way in.
const EXPERT_MARGIN: usize = 512 << 20;

/// How many of a layer's `experts`, `bytes` all together, to keep on the
/// device, when `layers` mixtures, this one included, share the `free` bytes.
fn expert_slots(free: Option<usize>, bytes: usize, experts: usize, layers: usize) -> usize {
    match free {
        None => experts,
        Some(free) => {
            let share = free.saturating_sub(EXPERT_MARGIN.max(bytes)) / layers.max(1);
            (share / bytes.div_ceil(experts.max(1)).max(1)).clamp(1, experts)
        }
    }
}

/// What the KV cache may use of `free` bytes when all the experts would take
/// `experts` of them: what they leave, or, when they do not fit anyway, room
/// for `one` sequence and at least an eighth.
fn kv_room(free: usize, experts: usize, one: usize) -> usize {
    let least = (free / 8).max(one + EXPERT_MARGIN).min(free / 2);
    free.saturating_sub(experts).max(least)
}

/// One layer's experts, `slots` of them on the device at a time (`None`: as
/// many as `layers` such layers have room for).
fn upload_moe_experts<B: Backend>(
    b: &B,
    experts: &[Mlp<Matrix>],
    (wd, hidden): (Dtype, usize),
    slots: Option<usize>,
    layers: usize,
) -> Result<(FusedMlp<B::Buffer>, usize), ModelError> {
    let free = b.free_memory();
    let gate_up = experts
        .iter()
        .map(|m| upload_expert(b, &[&m.gate, &m.up], wd, hidden))
        .collect::<Result<Vec<_>, _>>()?;
    let down = |m: &Mlp<Matrix>| upload_expert(b, &[&m.down], wd, m.down.len() / hidden);
    let mut both = gate_up.iter().map(DeviceBuffer::bytes).sum::<usize>();
    if let Some(first) = experts.first() {
        both += down(first)?.bytes() * experts.len();
    }
    let slots = slots.unwrap_or_else(|| expert_slots(free, both, experts.len(), layers));
    let gate_up = b.upload_experts(gate_up, slots)?;
    let down = experts.iter().map(down).collect::<Result<Vec<_>, _>>()?;
    let down = b.upload_experts(down, slots)?;
    Ok((FusedMlp { gate_up, down }, slots))
}

/// Matrices in PyTorch's `[out, in]` layout, stacked along `out`: one matmul
/// with the result gives their outputs side by side in each row.
fn stack(parts: &[&Vec<f32>]) -> Vec<f32> {
    let mut all = Vec::with_capacity(parts.iter().map(|p| p.len()).sum());
    for p in parts {
        all.extend_from_slice(p);
    }
    all
}

/// The most decode graphs one model keeps: one per batch size and kernel.
const MAX_GRAPHS: usize = 1024;

/// A decode step's shape: its batch size and attention kernel. Steps with the
/// same shape launch the same kernels with the same arguments.
type GraphKey = (usize, AttentionKernel, usize);

/// What is known about recording one decode shape.
enum Recording<G> {
    /// Ran once without a graph: the next step of this shape is recorded.
    /// The first run also lets lazily grown device scratch reach its size,
    /// which must not happen while recording.
    Seen,
    /// Recorded; replayed from now on.
    Ready(G),
    /// Recording failed; this shape always runs kernel by kernel.
    Failed,
}

/// Host-side copies of one step's indices, reused every step.
#[derive(Default)]
pub(crate) struct HostSteps {
    pub(crate) ids: Vec<u32>,
    positions: Vec<u32>,
    places: Vec<u32>,
    slots: Vec<u32>,
    table: Vec<u32>,
    /// Slots and table of the layers whose pages are apart.
    near_slots: Vec<u32>,
    near_table: Vec<u32>,
    lens: Vec<u32>,
    /// The same for the layers that slide, in a step with ranges
    /// (`ScoreRules::ranged`), and where each row's begins.
    near_lens: Vec<u32>,
    /// The step's rows that come from a tower.
    from_tower: Vec<u32>,
    starts: Vec<u32>,
    last_rows: Vec<u32>,
    pub(crate) tiles: Vec<u32>,
    spans: Vec<u32>,
    /// Every row's final hidden state, and the pooled vectors (embeddings).
    hidden: Vec<f32>,
    embedded: Vec<f32>,
    /// Which state slots this step's chunks use (recurrent models).
    slot_used: Vec<bool>,
    next: Vec<u32>,
    logits: Vec<f32>,
    /// One layer's per-layer token rows, looked up on the host.
    ple: Vec<f32>,
    ple_ids: Vec<u32>,
    /// Qwen4: for each layer with n-grams, every state slot's last tokens;
    /// a step's rows of a table and what they hold; and the blocks it
    /// touches.
    pub(crate) contexts: Vec<Vec<u32>>,
    pub(crate) ngram_rows: Vec<u64>,
    pub(crate) ngrams: Vec<f32>,
    pub(crate) touches: Vec<u32>,
    pub(crate) entries: Vec<u32>,
    pub(crate) repeat: Vec<u32>,
    /// For a decoder with an encoder.
    source: SourceSteps,
}

/// The one sequence of the single-sequence API.
struct Solo {
    pages: Vec<u32>,
    len: usize,
}

/// Rows to put in place of some tokens' embeddings in a step: row `i` of
/// `rows` replaces the embedding of the step's row `at[i]` (audio in place of
/// its placeholder tokens).
pub struct Injection<'a, B: Backend> {
    pub rows: &'a B::Buffer,
    pub at: &'a B::Indices,
}

impl<B: Backend> Clone for Injection<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for Injection<'_, B> {}

pub struct Llama<B: Backend> {
    backend: B,
    /// What reads the pictures and sound in a prompt, if anything does.
    tower: Option<Tower<B>>,
    config: LlamaConfig,
    precision: Precision,
    weights: DeviceWeights<B::Buffer>,
    cache: PagedKvCache<B>,
    /// The fewest experts a mixture's layer keeps on the device.
    expert_slots: Option<usize>,
    /// For a model that writes blocks: what those take (`blocks` is away
    /// while it writes some).
    block_room: Option<BlockRoom>,
    blocks: Option<Blocks<B>>,
    /// The encoder whose states the layers attend to.
    source: Option<Source<B>>,
    max_batch: usize,
    /// Places for snapshots after the slots of `conv_states` and `rec_states`.
    state_places: usize,
    max_tokens: usize,
    max_context: usize,
    max_pages: usize,
    /// The entries a row of this step's page tables has: see `table_width`.
    width: usize,
    // Scratch buffers on the backend: one row per token...
    x: B::Buffer,
    xb: B::Buffer,
    /// Fused query, key and value projections, `QkvLayout` rows.
    qkv: B::Buffer,
    /// The rotated queries.
    q: B::Buffer,
    att: B::Buffer,
    scores: B::Buffer,
    /// Fused gate and up projections: each row's gate, then its up.
    gate_up: B::Buffer,
    ffn: B::Buffer,
    /// The attention and feed-forward outputs, before they join the residual.
    proj: B::Buffer,
    /// An output after its norm, before it joins the residual (Gemma).
    post: Option<B::Buffer>,
    /// The attention output gate, `q_dim` per row (Qwen3.5).
    gate: Option<B::Buffer>,
    /// YaRN's inverse frequencies, one per rotated pair (Ministral 3).
    inv_freq: Option<B::Buffer>,
    /// Gated DeltaNet scratch (Qwen3.5).
    linear: Option<LinearScratch<B::Buffer>>,
    latent: Option<LatentScratch<B::Buffer>>,
    /// What the first layers add to a picture's tokens, a row for every token
    /// of a step (zeros for the others'), the zeros, and whether this step has
    /// any (Qwen3-VL).
    deep: Vec<B::Buffer>,
    nothing: Option<B::Buffer>,
    deepened: bool,
    /// What is added to each row's embedding, where a step brings that
    /// (`add_to_embeddings`).
    added: Option<B::Buffer>,
    /// Gemma 4: each layer's per-layer inputs for this step, and scratch
    /// of one per-layer input per row.
    ple_in: Vec<B::Buffer>,
    ple_tmp: Option<B::Buffer>,
    ple_gate: Option<B::Buffer>,
    /// The step's ids into a per-layer table shorter than the vocabulary
    /// (Gemma 3n's: other ids read row 0).
    ple_ids: Option<B::Indices>,
    altup: Option<AltUpScratch<B::Buffer>>,
    /// Qwen4's streams, the blocks it picks and its n-grams.
    streams: Option<StreamScratch<B>>,
    moe: Option<MoeScratch<B::Buffer, B::Indices>>,
    /// Per linear layer, every slot's convolution state and recurrent state.
    conv_states: Vec<B::Buffer>,
    rec_states: Vec<B::Buffer>,
    /// Qwen4's, for every slot too: per attention layer the sum of an
    /// unfinished block's keys, and per layer with n-grams its convolution's
    /// rows.
    block_sums: Vec<B::Buffer>,
    ngram_states: Vec<B::Buffer>,
    // ...and one row per chunk, for its last token.
    last: B::Buffer,
    last_normed: B::Buffer,
    logits: B::Buffer,
    /// A row of them on its way to the host, once one was asked for.
    one_row: Option<B::Buffer>,
    // One step's indices on the backend.
    ids: B::Indices,
    positions: B::Indices,
    /// Three positions a row, for steps with tokens of a picture that takes
    /// places (`config.axes`); whether this step is one.
    axis_positions: Option<B::Indices>,
    placed: bool,
    slots: B::Indices,
    table: B::Indices,
    lens: B::Indices,
    /// `near_lens` and then `starts`, for a step with ranges.
    ranges: B::Indices,
    last_rows: B::Indices,
    /// (first row, rows) pairs for the tiled attention kernels.
    tiles: B::Indices,
    /// The attention of the step's first rows when they are short chunks and
    /// the step's own kernel takes tiles: such a chunk would fill a tile
    /// alone, at the cost of a full one. Their rows of `table` and
    /// `lens` stand in `alone_table` and `alone_lens`.
    alone: Option<PagedAttention>,
    /// See `PagedAttention::short_chunk`.
    short_chunk: usize,
    alone_table: B::Indices,
    alone_lens: B::Indices,
    /// The layers with a sliding window have pages of their own, if not all
    /// pages fitted.
    near: Option<NearIndices<B>>,
    /// Each chunk's first row, rows, state slot and whether it starts its
    /// sequence (`SPAN` values), for the linear layers.
    spans: B::Indices,
    /// Which attention kernel runs decode steps and which runs prefill steps.
    plan: AttentionPlan,
    next: B::Indices,
    host: HostSteps,
    solo: Solo,
    /// Whether decode steps are recorded and replayed as graphs.
    use_graphs: bool,
    /// Set while `compare_attention` runs a step: the kernels to compare.
    comparing: Option<Comparison<B>>,
    /// How `embed` turns hidden states into a vector.
    embed_spec: EmbedSpec,
    /// The EAGLE-3 head that drafts for it, if one was loaded.
    head: Option<Drafting<B>>,
    graphs: HashMap<GraphKey, Recording<B::Graph>>,
}

/// What a model keeps when its KV cache and buffers are laid out anew.
struct Loaded<B: Backend> {
    backend: B,
    config: LlamaConfig,
    weights: DeviceWeights<B::Buffer>,
    source: Option<Source<B>>,
}

/// What the chunks of a step are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reads {
    /// Any part of any text.
    Text,
    /// Whole texts, for their hidden states.
    Prompt,
    /// Blocks on their way to becoming text, which are read with all they
    /// follow (`blocks.rs`).
    Block,
}

/// What of the weights the rest of a model goes by.
struct Shape {
    /// Each KV cache layer's heads and values a head, without the head's.
    kv_heads: Vec<(usize, usize)>,
    /// The longest window each is read through, if every reader's slides.
    windows: Vec<Option<usize>>,
    n_linear: usize,
    /// What a mixture's experts will take.
    expert_bytes: usize,
    head: Option<Drafter>,
    /// The KV cache layer of each layer that has or reads one.
    cache_of: Vec<usize>,
}

/// What drafts for the model, on the device.
enum Drafting<B: Backend> {
    Eagle(Box<DeviceHead<B>>),
    Assistant(Box<DeviceAssistant<B>>),
}

impl<B: Backend> Drafting<B> {
    /// `DeviceHead::read_state`: an assistant reads none on the way.
    fn read_state(
        &mut self,
        b: &B,
        layer: usize,
        x: &B::Buffer,
        rows: usize,
        scratch: &mut B::Buffer,
    ) -> Result<(), ModelError> {
        match self {
            Self::Eagle(head) => head.read_state(b, layer, x, rows, scratch),
            Self::Assistant(_) => Ok(()),
        }
    }

    /// The last step had so many rows.
    fn stepped(&mut self, rows: usize) {
        if let Self::Eagle(head) = self {
            head.stepped(rows);
        }
    }
}

/// `slots`, `table` and `alone_table` for the layers whose pages are apart.
struct NearIndices<B: Backend> {
    layout: NearLayout,
    slots: B::Indices,
    table: B::Indices,
    alone_table: B::Indices,
}

/// Attention kernels being compared with the reference in one step.
struct Comparison<B: Backend> {
    /// Each kernel's attention in this step, as `fit_kernel` gives it, with
    /// the tiles it takes.
    kernels: Vec<(PagedAttention, B::Indices)>,
    checks: Vec<KernelCheck>,
    out: B::Buffer,
    /// The reference's output and a kernel's, on the host.
    want: Vec<f32>,
    got: Vec<f32>,
}

impl<B: Backend> Llama<B> {
    /// Uploads the weights to `backend`, allocates the paged KV cache and
    /// every buffer for `layout.max_tokens` tokens in `layout.max_batch`
    /// chunks.
    pub fn new(
        backend: B,
        config: LlamaConfig,
        weights: &dyn LlamaWeightSet,
        layout: KvLayout,
    ) -> Result<Self, ModelError> {
        Self::with_precision(backend, config, weights, layout, Precision::default())
    }

    /// `new`, storing the weight matrices and the KV cache as `precision`
    /// says. The backend must support both storage types. Weights are read
    /// from `weights` a layer at a time (from the file itself with
    /// `LazyLlamaWeights`), uploaded, then dropped.
    pub fn with_precision(
        backend: B,
        config: LlamaConfig,
        weights: &dyn LlamaWeightSet,
        layout: KvLayout,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        Self::with_expert_slots(backend, config, weights, layout, precision, None)
    }

    /// `with_precision`, a mixture keeping `slots` of each layer's experts
    /// on the device (`None`: as many as fit).
    pub fn with_expert_slots(
        backend: B,
        config: LlamaConfig,
        weights: &dyn LlamaWeightSet,
        layout: KvLayout,
        precision: Precision,
        slots: Option<usize>,
    ) -> Result<Self, ModelError> {
        let mut model = Self::without_experts(backend, config, weights, layout, precision)?;
        let of = |i: &usize| model.config.moe_of(*i).is_some();
        let mixtures: Vec<usize> = (0..model.weights.layers.len()).filter(of).collect();
        let stored = (precision.weights, model.config.hidden_size);
        for (done, &i) in mixtures.iter().enumerate() {
            let (b, left) = (&model.backend, mixtures.len() - done);
            let experts = weights.experts(i)?;
            let (experts, slots) = upload_moe_experts(b, &experts, stored, slots, left)?;
            if let Some(moe) = &mut model.weights.layers[i].moe {
                moe.experts = Some(experts);
            }
            let fewest = model.expert_slots.unwrap_or(slots);
            model.expert_slots = Some(fewest.min(slots));
        }
        Ok(model)
    }

    /// Of a mixture, the experts a layer keeps on the device (the fewest of
    /// any layer) and how many it has.
    pub fn expert_slots(&self) -> Option<(usize, usize)> {
        let all = self.config.moe?.route.experts;
        Some((self.expert_slots?, all))
    }

    fn without_experts(
        backend: B,
        config: LlamaConfig,
        weights: &dyn LlamaWeightSet,
        layout: KvLayout,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        if precision.kv_cache.has_codes()
            && let Some(dim) = (0..config.n_layers)
                .map(|l| config.head_dim_of(l))
                .find(|&dim| !int8_cache_fits(dim))
        {
            return Err(ModelError::Unsupported(format!(
                "an {} KV cache with heads of {dim} values: it needs a power of two",
                precision.kv_cache.name()
            )));
        }
        let supported = backend.dtypes();
        for dtype in [precision.weights, precision.kv_cache] {
            if !supported.contains(&dtype) {
                return Err(ModelError::Unsupported(format!(
                    "{} storage on the {} backend",
                    dtype.name(),
                    backend.name()
                )));
            }
        }
        if layout.page_size == 0 || layout.max_batch == 0 || layout.pages == 0 {
            return Err(ModelError::Batch(format!(
                "{layout:?} has an empty dimension"
            )));
        }
        if layout.max_tokens < layout.max_batch {
            return Err(ModelError::Batch(format!(
                "{layout:?}: a step must hold at least one token per sequence"
            )));
        }
        let c = &config;
        let b = &backend;
        let wd = precision.weights;
        let mut layers = Vec::with_capacity(weights.layer_count());
        let mut n_linear = 0;
        // The KV cache layers: one per attention layer with its own keys
        // and values, each its own heads and values a head.
        let hidden = c.hidden_size;
        let mut kv_heads = Vec::new();
        // The longest window each is read through; `None` once a layer that
        // does not slide reads it.
        let mut windows: Vec<Option<usize>> = Vec::new();
        let mut cache_of = vec![0; weights.layer_count()];
        for i in 0..weights.layer_count() {
            let l = weights.layer(i)?;
            let mixer = match &l.mixer {
                Mixer::Attention(a) => {
                    let own = c.kv_shared_from.get(i).copied().flatten();
                    cache_of[i] = match own {
                        Some(from) => cache_of[from],
                        None => {
                            kv_heads.push((c.kv_heads_of(i), c.head_dim_of(i)));
                            windows.push(Some(0));
                            kv_heads.len() - 1
                        }
                    };
                    let longest = &mut windows[cache_of[i]];
                    *longest = match c.layer_rules(i).window {
                        0 => None,
                        window => longest.map(|w| w.max(window)),
                    };
                    DeviceMixer::Attention {
                        cache_layer: cache_of[i],
                        layout: QkvLayout {
                            n_heads: c.n_heads,
                            n_kv_heads: if own.is_some() { 0 } else { c.kv_heads_of(i) },
                            head_dim: c.head_dim_of(i),
                        },
                        // A layer that reads another's keys and values
                        // projects queries alone.
                        wqkv: if a.latent.is_some() {
                            Stacked::none()
                        } else if own.is_some() {
                            Stacked::upload(b, &[&a.wq], wd, hidden)?
                        } else {
                            Stacked::upload(b, &[&a.wq, &a.wk, &a.wv], wd, hidden)?
                        },
                        wo: upload_matrix(b, &[&a.wo], wd, a.wo.len() / hidden)?,
                        bqkv: match (&a.bq, &a.bk, &a.bv) {
                            (Some(q), Some(k), Some(v)) => Some(b.upload(&stack(&[q, k, v]))?),
                            _ => None,
                        },
                        q_norm: a.q_norm.as_ref().map(|w| b.upload(w)).transpose()?,
                        k_norm: a.k_norm.as_ref().map(|w| b.upload(w)).transpose()?,
                        w_out_gate: a
                            .w_out_gate
                            .as_ref()
                            .map(|w| upload_matrix(b, &[w], wd, hidden))
                            .transpose()?,
                        index: match &a.index {
                            Some(i) => Some(DeviceIndex::upload(b, i, wd, hidden)?),
                            None => None,
                        },
                        latent: DeviceLatent::upload(b, c, a, wd)?,
                    }
                }
                Mixer::Linear(w) => {
                    n_linear += 1;
                    DeviceMixer::Linear {
                        state: n_linear - 1,
                        w_in: Stacked::upload(b, &[&w.w_qkv, &w.w_z, &w.w_b, &w.w_a], wd, hidden)?,
                        conv: b.upload(&w.conv)?,
                        a_log: b.upload(&w.a_log)?,
                        dt_bias: b.upload(&w.dt_bias)?,
                        norm: b.upload(&w.norm)?,
                        w_out: upload_matrix(b, &[&w.w_out], wd, w.w_out.len() / hidden)?,
                    }
                }
                Mixer::Recurrence(w) => {
                    n_linear += 1;
                    DeviceMixer::Recurrence {
                        state: n_linear - 1,
                        w: Box::new(RecurrenceWeights {
                            w_x: upload_matrix(b, &[&w.w_x], wd, hidden)?,
                            w_y: upload_matrix(b, &[&w.w_y], wd, hidden)?,
                            b_x: b.upload(&w.b_x)?,
                            b_y: b.upload(&w.b_y)?,
                            conv: b.upload(&w.conv)?,
                            conv_bias: b.upload(&w.conv_bias)?,
                            gates: b.upload(&w.gates)?,
                            gate_bias: b.upload(&w.gate_bias)?,
                            decay: b.upload(&w.decay)?,
                            w_out: upload_matrix(b, &[&w.w_out], wd, w.w_out.len() / hidden)?,
                        }),
                    }
                }
            };
            layers.push(DeviceLayer {
                biases: match &l.biases {
                    Some(l) => Some(LayerBiases {
                        mixed: b.upload(&l.mixed)?,
                        down: b.upload(&l.down)?,
                        gate_up: b.upload(&l.gate_up)?,
                    }),
                    None => None,
                },
                attn_norm: b.upload(&l.attn_norm)?,
                mixer,
                post_attn_norm: l.post_attn_norm.as_ref().map(|w| b.upload(w)).transpose()?,
                mlp_norm: b.upload(&l.mlp_norm)?,
                mlp: match &l.mlp {
                    Some(m) => Some(upload_mlp(b, m, wd, hidden)?),
                    None => None,
                },
                moe: match (&l.moe, c.moe_of(i)) {
                    (Some(m), Some(config)) => Some(DeviceMoe {
                        config,
                        router: b.upload(&m.router)?,
                        shared_gate: m.shared_gate.as_ref().map(|w| b.upload(w)).transpose()?,
                        norms: match &m.norms {
                            Some(n) => Some(MoeNorms {
                                router: b.upload(&n.router)?,
                                input: b.upload(&n.input)?,
                                beside: b.upload(&n.beside)?,
                                sum: b.upload(&n.sum)?,
                                scale: b.upload(&n.scale)?,
                            }),
                            None => None,
                        },
                        experts: None,
                    }),
                    _ => None,
                },
                post_mlp_norm: l.post_mlp_norm.as_ref().map(|w| b.upload(w)).transpose()?,
                ple: match &l.ple {
                    Some(p) => Some(DeviceLayerPle {
                        // Gemma 3n scales the corrected stream per channel
                        // before this gate: the scale goes into its columns.
                        gate: match (&l.altup, c.altup) {
                            (Some(a), Some(cfg)) if cfg.correct_scale => {
                                let d = c.hidden_size;
                                let folded: Vec<f32> = p
                                    .gate
                                    .clone()
                                    .into_dense()
                                    .iter()
                                    .enumerate()
                                    .map(|(i, w)| w * a.output_scale[i % d])
                                    .collect();
                                upload_values(b, &folded, wd, hidden)?
                            }
                            _ => upload_matrix(b, &[&p.gate], wd, hidden)?,
                        },
                        proj: upload_matrix(b, &[&p.proj], wd, p.proj.len() / hidden)?,
                        norm: b.upload(&p.norm)?,
                    }),
                    None => None,
                },
                scalar: l.scalar.as_ref().and_then(|s| s.first().copied()),
                altup: match &l.altup {
                    Some(a) => {
                        let inv = 1.0 / c.hidden_size as f32;
                        let router: Vec<f32> = a.router.iter().map(|v| v * inv).collect();
                        Some(DeviceAltUp {
                            router_norm: b.upload(&a.router_norm)?,
                            router: b.upload(&router)?,
                            prediction: b.upload(&a.prediction)?,
                            correction: b.upload(&a.correction)?,
                        })
                    }
                    None => None,
                },
                laurel: match &l.laurel {
                    Some(a) => Some(DeviceLaurel {
                        left: upload_matrix(b, &[&a.left], wd, hidden)?,
                        right: upload_matrix(b, &[&a.right], wd, a.right.len() / hidden)?,
                        norm: b.upload(&a.norm)?,
                    }),
                    None => None,
                },
                sparsity: c
                    .activation_sparsity
                    .get(i)
                    .copied()
                    .filter(|&p| p > 0.0)
                    .map(|p| normal_quantile(f64::from(p)) as f32),
                hyper: match &l.hyper {
                    Some([mixer, mlp]) => Some([
                        DeviceHyper::upload(b, mixer, wd, c.streams())?,
                        DeviceHyper::upload(b, mlp, wd, c.streams())?,
                    ]),
                    None => None,
                },
                ngram: match (&l.ngram, c.ngrams.iter().position(|n| n.layer == i)) {
                    (Some(n), Some(at)) => {
                        Some(DeviceNgram::upload(b, n, wd, at, (c, &c.ngrams[at]))?)
                    }
                    _ => None,
                },
            });
        }
        // A tied output layer reads the whole table every step, so with int8
        // weights it gets a copy stored so. The table, read a row per token,
        // is stored f16 then (an 8B model's is 2.5 GB in f32). With f32 or
        // f16 weights one table serves both. Gemma scales the table when it
        // looks tokens up, not when the output layer reads it: a step then
        // scales the rows it looks up (in f32, as a scaled copy would: the
        // same values). A table quantized in the checkpoint stays as it is
        // where the backend stores it smaller than f16 and looks tokens up in
        // it, or at least as a tied output layer: Gemma 4 12B's was 2 GB of
        // f16, and took a sixth of a decode step.
        let lm_head = weights.lm_head()?;
        let tied = lm_head.is_none();
        let small = |m: &B::Buffer| m.bytes() < c.vocab_size * hidden * 3 / 2;
        // (One that writes blocks takes means of the table's rows too.)
        let quantized = match weights.quantized_table()? {
            Some(table) if wd != Dtype::F32 && c.diffusion.is_none() => {
                let m = upload_matrix(b, &[&table], wd, hidden)?;
                Some(m).filter(|m| small(m) && (tied || b.looks_up(m)))
            }
            _ => None,
        };
        let looks_up = quantized.as_ref().is_some_and(|m| b.looks_up(m));
        let scales_rows = c.embed_scale.is_some() && (tied || looks_up);
        let shared = tied && table_dtype(wd) == wd;
        let mut embed = None;
        let mut crowded = false;
        let output = match (lm_head, quantized) {
            (Some(head), table) => {
                let output = upload_matrix(b, &[&head], wd, hidden)?;
                crowded = (table.as_ref()).is_some_and(|t| crowds(t.bytes(), b.free_memory()));
                embed = table.filter(|_| !crowded);
                Some(output)
            }
            (None, Some(table)) if looks_up => {
                embed = Some(table);
                None
            }
            (None, Some(table)) => Some(table),
            (None, None) if shared => None,
            (None, None) => Some(upload_values(b, &weights.embed()?, wd, hidden)?),
        };
        let embed = match embed {
            Some(table) => table,
            None => {
                let table = weights.embed()?;
                let scaled = match (c.embed_scale, scales_rows) {
                    (Some(scale), false) => {
                        Some(table.iter().map(|v| v * scale).collect::<Vec<f32>>())
                    }
                    _ => None,
                };
                let table: &[f32] = scaled.as_deref().unwrap_or(&table);
                let bytes = table.len() * table_dtype(wd).bytes();
                if shared {
                    b.upload_matrix(table, hidden, table_dtype(wd))?
                } else if c.diffusion.is_none()
                    && (crowded || table_on_host(bytes, b.free_memory()))
                {
                    b.upload_host_table(table, table_dtype(wd))?
                } else {
                    b.upload_as(table, table_dtype(wd))?
                }
            }
        };
        let ple = match (weights.ple()?, c.per_layer_input) {
            (Some(p), Some(dim)) => Some(upload_ple(b, &p, c, dim, wd)?),
            _ => None,
        };
        let (altup_in, altup_out) = weights.altup()?;
        // All the experts, as the first mixture's are stored: they are
        // loaded last, and the KV cache leaves them room.
        let mixtures: Vec<usize> = (0..layers.len())
            .filter(|&i| c.moe_of(i).is_some())
            .collect();
        let expert_bytes = match (mixtures.first(), b.free_memory()) {
            (Some(&i), Some(_)) => {
                let mut bytes = 0;
                for m in &weights.experts(i)? {
                    let m = upload_mlp(b, m, wd, hidden)?;
                    bytes += m.gate_up.bytes() + m.down.bytes();
                }
                bytes * mixtures.len()
            }
            _ => 0,
        };
        let head = weights.head()?;
        let on_device = DeviceWeights {
            mixer: match weights.stream_mixer()? {
                Some(m) => Some(DeviceHyper::upload(b, &m, wd, c.streams())?),
                None => None,
            },
            ngrams: weights.ngram_tables()?,
            conditioning: match weights.conditioning()? {
                Some(w) => Some(DeviceConditioning::upload(b, &w, wd)?),
                None => None,
            },
            embed,
            embed_scale: c.embed_scale.filter(|_| scales_rows),
            altup_in: altup_in
                .iter()
                .map(|w| b.upload_as(w, wd))
                .collect::<Result<Vec<_>, _>>()?,
            altup_out: altup_out
                .iter()
                .map(|w| b.upload_as(w, wd))
                .collect::<Result<Vec<_>, _>>()?,
            layers,
            final_norm: b.upload(&weights.final_norm()?)?,
            output,
            ple,
        };
        let shape = Shape {
            kv_heads,
            windows,
            n_linear,
            expert_bytes,
            head,
            cache_of,
        };
        let fit = layout.fit;
        let layouts = fit.map(|fit| layouts_to_fit(b, c, &shape, layout, precision, fit));
        let source = match &config.source {
            Some(s) => Some(Source::load(
                &backend, &config, s, weights, layout, precision,
            )?),
            None => None,
        };
        let mut loaded = Some(Loaded {
            backend,
            config,
            weights: on_device,
            source,
        });
        let Some(layouts) = layouts else {
            return Self::assemble(&mut loaded, &shape, layout, precision);
        };
        let asked = fit.and_then(|f| f.most);
        if let Some(asked) = asked {
            let layout = KvLayout {
                max_context: asked,
                fit: None,
                ..layout
            };
            match Self::assemble(&mut loaded, &shape, layout, precision) {
                Ok(model) if model.max_context >= asked.min(model.config.context_limit()) => {
                    return Ok(model);
                }
                Ok(model) => loaded = Some(Self::unload(model)),
                Err(_) => {}
            }
        }
        // The weights stay where they are; the rest is laid out anew until
        // it holds the longest text the model reads, or hardly more than the
        // layout before.
        let mut best: Option<(usize, (KvLayout, Precision))> = None;
        let mut last = Err(ModelError::Batch("no layout to try".to_string()));
        for (layout, precision) in layouts {
            if let Ok(model) = last {
                loaded = Some(Self::unload(model));
            }
            last = Self::assemble(&mut loaded, &shape, layout, precision);
            let context = last.as_ref().map_or(0, |m| m.max_context);
            let before = best.map_or(0, |(context, _)| context);
            let whole = context >= layout.max_context;
            let gains = context * 10 >= before * FIT_GAIN || (whole && asked.is_some());
            if gains && context > before {
                best = Some((context, (layout, precision)));
            } else if before > 0 && asked.is_none() {
                break;
            }
            if whole {
                break;
            }
        }
        match (best, last) {
            (Some((context, _)), Ok(model)) if model.max_context == context => Ok(model),
            (Some((_, (layout, precision))), last) => {
                if let Ok(model) = last {
                    loaded = Some(Self::unload(model));
                }
                Self::assemble(&mut loaded, &shape, layout, precision)
            }
            (None, last) => last,
        }
    }

    /// The model's weights; the memory of all the rest is given back.
    fn unload(self) -> Loaded<B> {
        Loaded {
            backend: self.backend,
            config: self.config,
            weights: self.weights,
            source: self.source,
        }
    }

    /// The model of `loaded`'s weights with a KV cache, recurrent state and
    /// every buffer for steps as `layout` has them. If there is no room for
    /// those, `loaded` keeps the weights.
    fn assemble(
        loaded: &mut Option<Loaded<B>>,
        shape: &Shape,
        mut layout: KvLayout,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let gone = || ModelError::Batch("the weights are gone".to_string());
        let Loaded {
            backend: b,
            config: c,
            ..
        } = loaded.as_ref().ok_or_else(gone)?;
        let config = c;
        let (n_linear, expert_bytes) = (shape.n_linear, shape.expert_bytes);
        let (mut kv_heads, mut windows) = (shape.kv_heads.clone(), shape.windows.clone());
        let wd = precision.weights;
        let max_context = layout
            .max_context
            .min(config.context_limit())
            .min(match config.ring {
                true => usize::MAX,
                false => layout.pages * layout.page_size,
            });
        let max_pages = max_context.div_ceil(layout.page_size);
        let limited = row_limited(config, layout.page_size, max_pages, precision.kv_cache);
        if limited {
            // Some layer's heads (Gemma 4's 512) have only kernels whose
            // scratch grows with the rows: steps of at most SCRATCH_ROWS.
            layout.max_batch = layout.max_batch.min(SCRATCH_ROWS);
            layout.max_tokens = layout.max_tokens.min(SCRATCH_ROWS);
        }
        let (n, rows) = (layout.max_batch, layout.max_tokens);
        // A model that writes blocks reads one past the end of its text, and
        // has logits for more of its rows.
        let blocks = match c.diffusion {
            Some(d) => Some(BlockRoom::new(d, [n, rows], layout.page_size)?),
            None => None,
        };
        let (block, spare) = blocks.map_or((0, 0), |b| (b.shape.block, b.spare));
        let max_pages = (max_context + block).div_ceil(layout.page_size);
        layout.pages += spare;
        let results = match c.reach {
            Some(_) => 1, // an encoder's states go to no output layer
            None => blocks.map_or(n, |b| b.rows.max(n)),
        };
        // An EAGLE-3 head's keys and values are one more layer.
        let head = shape.head.as_ref();
        if matches!(head, Some(Drafter::Eagle(..)))
            && (c.recurrent()
                || c.hyper.is_some()
                || c.altup.is_some()
                || c.embed_scale.is_some()
                || c.yarn.is_some())
        {
            return Err(ModelError::Unsupported(
                "an EAGLE-3 head for this family of models".to_string(),
            ));
        }
        let head_room = head.map(HeadRoom::of);
        if let Some(heads) = head_room.as_ref().and_then(|room| room.kv_heads) {
            kv_heads.push(heads);
            windows.push(None);
        }
        let drafting = match head {
            Some(Drafter::Eagle(h, w)) => {
                let stored = (wd, precision.kv_cache);
                let layer = kv_heads.len() - 1;
                let head = DeviceHead::new(b, h.clone(), w, layer, rows, stored)?;
                Some(Drafting::Eagle(Box::new(head)))
            }
            Some(Drafter::Assistant(both)) => {
                let (config, w) = both.as_ref();
                let of = &shape.cache_of;
                let assistant = DeviceAssistant::new(b, config.clone(), w, n, wd, of)?;
                Some(Drafting::Assistant(Box::new(assistant)))
            }
            None => None,
        };
        let n_attention = kv_heads.len();
        let net = match (c.delta_net, n_linear) {
            (_, 0) => None,
            (Some(net), _) => Some(stored_as(net, wd)),
            (None, _) if c.rg_lru.is_some() => None,
            (None, _) => {
                return Err(ModelError::Config(
                    "linear layers without a Gated DeltaNet shape".to_string(),
                ));
            }
        };
        let x = b.alloc(rows * c.streams().values())?;
        let xb = b.alloc(rows * c.hidden_size)?;
        let with_head =
            |own: usize, of: fn(&HeadRoom) -> usize| own.max(head_room.as_ref().map_or(0, of));
        let q_dim = with_head(c.max_q_dim(), |h| h.q);
        let widest_ff = with_head(c.max_intermediate(), |h| h.ff);
        // A layer's attention or linear mixer, its feed-forward block with the
        // experts, and what mixes Qwen4's streams for both take turns, each
        // with buffers that hold nothing for another. (Not in an EAGLE-3
        // head, whose attention has a sum in the other's.)
        let mixes = [
            with_head(c.max_q_dim() + 2 * c.max_kv_dim(), |h| h.qkv),
            q_dim,
            q_dim,
            if c.attn_output_gate { c.q_dim() } else { 0 },
        ];
        let linear = match (net, c.rg_lru) {
            (Some(net), _) => {
                let value = net.value_dim();
                [net.in_width(), net.conv_dim(), value, value]
            }
            (None, Some(lru)) => [lru.width, lru.width, lru.scratch(1), lru.width],
            (None, None) => [0; 4],
        };
        let feeds = [2 * widest_ff, widest_ff];
        let experts = c.moe.map_or([0; 7], |m| {
            let (each, d) = (m.route.top_k, c.hidden_size);
            let shared = if m.shared.is_some() { [d, 1] } else { [0; 2] };
            let pairs = [d, 2 * m.intermediate, m.intermediate, d].map(|v| each * v);
            let [x, gate_up, ffn, out] = pairs;
            [m.route.experts, x, gate_up, ffn, out, shared[0], shared[1]]
        });
        let feeds = [&feeds[..], &experts].concat();
        let streams = StreamScratch::<B>::in_turns(c);
        let parts = [&mixes[..], &linear, &feeds, &streams];
        let parts: Vec<Vec<usize>> = match head {
            Some(_) => vec![parts.concat()],
            None => parts.map(<[usize]>::to_vec).into(),
        };
        let of_rows = |part: Vec<usize>| part.into_iter().map(|v| rows * v).collect();
        let parts: Vec<_> = parts.into_iter().map(of_rows).collect();
        let mut parts = b.alloc_in_turns(&parts)?.into_iter().flatten();
        let mut part = || {
            parts
                .next()
                .ok_or_else(|| ModelError::Batch("a buffer is missing".to_string()))
        };
        let (qkv, q, att, gate) = (part()?, part()?, part()?, part()?);
        let linear = LinearScratch {
            input: part()?,
            conv: part()?,
            core: part()?,
            normed: part()?,
        };
        let (gate_up, ffn) = (part()?, part()?);
        let (scores, pair_in, pair_gate_up) = (part()?, part()?, part()?);
        let (pair_ffn, pair_out, shared) = (part()?, part()?, (part()?, part()?));
        let moe = match c.moe {
            Some(m) => Some(MoeScratch {
                scores,
                picks: ExpertPicks::new(b, m.route, rows)?,
                pair_in,
                pair_gate_up,
                pair_ffn,
                pair_out,
                shared: m.shared.map(|_| shared),
            }),
            None => None,
        };
        let streams = match c.hyper {
            Some(_) => Some(StreamScratch::new(b, c, rows, [part()?, part()?, part()?])?),
            None => None,
        };
        let linear = (n_linear > 0).then_some(linear);
        let latent = LatentScratch::new(b, c, rows)?;
        let gate = c.attn_output_gate.then_some(gate);
        let room = ScratchRoom {
            page_size: layout.page_size,
            max_pages,
            rows,
            batch: n,
            limited,
            kv_dtype: precision.kv_cache,
        };
        let scores = attention_scratch(config, room);
        let scores = scores.max(head.map_or(0, |h| HeadRoom::scratch(h, room)));
        let scores = scores.max(match &c.index {
            // Its scores of the blocks, and attention to those it picks.
            Some(i) => {
                let picked = picked_shapes(c, i, precision.kv_cache, layout.page_size)
                    .find_map(|p| p.scratch(rows));
                let picks = i.scratch(max_pages * layout.page_size, rows);
                picks.max(picked.unwrap_or(0))
            }
            None => 0,
        });
        let scores = b.alloc(scores)?;
        let (ple_in, ple_tmp, ple_gate) = match c.per_layer_input {
            Some(dim) => (
                (0..c.n_layers)
                    .map(|_| b.alloc(rows * dim))
                    .collect::<Result<Vec<_>, _>>()?,
                Some(b.alloc(rows * dim)?),
                Some(b.alloc(rows * dim)?),
            ),
            None => (Vec::new(), None, None),
        };
        let altup = match c.altup {
            Some(a) => {
                let k = a.inputs;
                let per_row: Vec<f32> = (0..rows).flat_map(|_| [1.0, -1.0]).collect();
                Some(AltUpScratch {
                    streams: (0..k)
                        .map(|_| b.alloc(rows * c.hidden_size))
                        .collect::<Result<Vec<_>, _>>()?,
                    preds: (0..k)
                        .map(|_| b.alloc(rows * c.hidden_size))
                        .collect::<Result<Vec<_>, _>>()?,
                    modal: b.alloc(rows * k)?,
                    coefs: b.alloc(rows * k * k)?,
                    laurel_rank: b.alloc(rows * c.laurel_rank.unwrap_or(1))?,
                    laurel: b.alloc(rows * c.hidden_size)?,
                    plus_minus: b.upload(&per_row)?,
                })
            }
            None => None,
        };
        let proj = b.alloc(rows * c.hidden_size)?;
        let post = if c.sandwich_norms {
            Some(b.alloc(rows * c.hidden_size)?)
        } else {
            None
        };
        let last = b.alloc(results * c.hidden_size)?;
        let last_normed = b.alloc(results * c.hidden_size)?;
        let logits = b.alloc(results * c.vocab_size)?;
        let inv_freq = match &c.yarn {
            Some(y) => Some(b.upload(&y.inv_freq(c.rope_theta, c.rotary_dim))?),
            None => None,
        };
        // What the kernels would otherwise allocate at the first full step,
        // when the KV cache has taken the rest: the widest matrix product's
        // inputs, and a step's keys and values on their way to a quantized
        // cache.
        let widest = [
            c.hidden_size,
            c.max_intermediate(),
            c.max_q_dim(),
            net.map_or(0, |net| net.value_dim()),
            c.streams().values(),
            c.ngrams.iter().map(|n| n.dim).max().unwrap_or(0),
        ];
        let pairs = c.moe.map_or(0, |m| {
            m.route.pairs(rows) * c.hidden_size.max(m.intermediate)
        });
        let inputs = (rows * widest.into_iter().max().unwrap_or(0)).max(pairs);
        let cached = match precision.kv_cache {
            Dtype::I8 | Dtype::I4 => 2 * rows * c.max_kv_dim(),
            _ => 0,
        };
        // (And the shares of the tokens in a block.)
        let inputs = inputs.max(blocks.map_or(0, |b| b.rows * c.vocab_size));
        let halves = wd != Dtype::F32;
        b.reserve_scratch(if halves { inputs } else { 0 }, cached)?;
        let kept = match layout.fit {
            Some(_) => reserve_to_fit,
            None => reserve,
        };
        // Recurrent state for as many sequences as fit in half of what is
        // left; the KV cache takes the rest. A sequence's: for each linear
        // layer its convolution's and its matrices; and Qwen4's sums of
        // unfinished blocks and its n-gram embeddings' convolutions.
        let state_lens = {
            let (conv, rec) = match (net, c.rg_lru) {
                (Some(net), _) => (net.conv_state(), b.recurrent_state_len(net)),
                (None, Some(lru)) => (lru.conv_state(), lru.width),
                (None, None) => (0, 0),
            };
            let sums = c.index.map_or(0, |i| i.dim);
            let own = [
                vec![conv; n_linear],
                vec![rec; n_linear],
                vec![sums; n_attention],
            ];
            let ngrams = c.ngrams.iter().map(|n| c.ngram_conv(n).state()).collect();
            [own.to_vec(), vec![ngrams]].concat()
        };
        let slot_bytes = 4 * state_lens.iter().flatten().sum::<usize>();
        let (slots, places) = if c.recurrent() {
            let slots = slots_that_fit(n, slot_bytes, b.free_memory(), kept);
            if slots == 0 {
                return Err(ModelError::Batch(format!(
                    "no room on the device for one sequence's state of {slot_bytes} bytes"
                )));
            }
            let left = b
                .free_memory()
                .map(|free| free.saturating_sub(slots * slot_bytes));
            // A chat that is to be as long as can be has its last turns'
            // snapshots, and leaves the rest to the KV cache.
            let most = layout.fit.map_or(usize::MAX, |_| 2 + 2 * n);
            (slots, places_that_fit(n, slot_bytes, left, kept).min(most))
        } else {
            (n, 0)
        };
        let mut states = state_lens
            .iter()
            .map(|lens| {
                (lens.iter().filter(|&&len| len > 0))
                    .map(|len| b.alloc((slots + places) * len))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?
            .into_iter();
        let mut state = || states.next().unwrap_or_default();
        let (conv_states, rec_states) = (state(), state());
        let (block_sums, ngram_states) = (state(), state());
        // The cache last, in what memory is left: the attention layers only.
        let page_bytes =
            PagedKvCache::<B>::page_bytes(&kv_heads, layout.page_size, precision.kv_cache)
                + c.index.map_or(0, |i| {
                    let of = PagedKvCache::<B>::block_bytes;
                    n_attention * of(&i, layout.page_size, precision.kv_cache)
                });
        let free = b.free_memory().map(|free| match expert_bytes {
            0 => free,
            bytes => kv_room(free, bytes, max_pages * page_bytes),
        });
        // The sequences that are to have the longest text at the same time.
        let at_once = match layout.fit {
            Some(Fit { most: None, .. }) => slots.max(1),
            _ => 1,
        };
        // A step's page tables, two entries a row for each page of a
        // sequence, come after it: with long texts they are not small.
        let entries = match layout.fit {
            Some(_) => (2 * rows * size_of::<u32>()).div_ceil(at_once),
            None => 0,
        };
        let near: Vec<bool> = windows.iter().map(Option::is_some).collect();
        let split = {
            let of = |apart: bool| {
                let heads: Vec<_> = (kv_heads.iter().zip(&near))
                    .filter(|(_, n)| **n == apart)
                    .map(|(h, _)| *h)
                    .collect();
                PagedKvCache::<B>::page_bytes(&heads, layout.page_size, precision.kv_cache)
            };
            let window = windows.iter().flatten().copied().max();
            let window = window.filter(|&w| {
                w < max_context
                    && !c.ring
                    && !c.recurrent()
                    && c.source.is_none()
                    && c.reach.is_none()
            });
            // The host's memory has whole pages only.
            window
                .filter(|_| layout.host_bytes == 0)
                .and_then(|window| {
                    let shape = NearLayout { pages: 0, window };
                    let need = spare + shape.for_batch(n, rows, layout.page_size);
                    let least = spare + shape.for_batch(1, rows, layout.page_size);
                    let room = free.map(|free| free.saturating_sub(kept(free)));
                    let [pages, near] = match layout.near_pages {
                        Some(near) => [layout.pages, near.max(least)],
                        None => split_pages(
                            layout.pages,
                            [of(false) + entries, of(true)],
                            [least, need],
                            room?,
                        )?,
                    };
                    Some((
                        pages,
                        NearLayout {
                            pages: near,
                            window,
                        },
                    ))
                })
        };
        let pages = match split {
            Some((pages, _)) => pages,
            None => pages_that_fit(layout.pages, page_bytes + entries, free, kept),
        };
        if pages <= spare {
            return Err(ModelError::Batch(format!(
                "no room on the device for even one KV page of {page_bytes} bytes"
            )));
        }
        let apart = split.map(|(_, near)| near);
        let cache = PagedKvCache::with_near(
            b,
            &kv_heads,
            &match apart {
                Some(_) => near,
                None => vec![false; kv_heads.len()],
            },
            layout.page_size,
            [pages, apart.map_or(0, |a| a.pages)],
            precision.kv_cache,
        )?
        .with_host_pages(b, &kv_heads, layout.host_bytes / page_bytes.max(1))?;
        let cache = match &c.index {
            Some(index) => cache.with_blocks(b, index)?,
            None => cache,
        };
        debug_assert!(n_attention == kv_heads.len());
        // A smaller cache may hold fewer tokens than one sequence wanted.
        let max_context = match config.ring {
            true => max_context,
            false => max_context.min((pages - spare) / at_once * layout.page_size),
        };
        let max_pages = (max_context + block).div_ceil(layout.page_size);
        let ids = b.alloc_indices(rows)?;
        let positions = b.alloc_indices(rows)?;
        let axis_positions = match config.axes {
            Some(_) => Some(b.alloc_indices(3 * rows)?),
            None => None,
        };
        let table = b.alloc_indices(rows * max_pages)?;
        let lens = b.alloc_indices(rows)?;
        let ranged = config.both_ways || blocks.is_some() || config.source.is_some();
        let ranges = b.alloc_indices(if ranged { 2 * rows } else { 0 })?;
        let last_rows = b.alloc_indices(results)?;
        let tiles = b.alloc_indices(2 * rows)?;
        let alone_table = b.alloc_indices(n * max_pages)?;
        let alone_lens = b.alloc_indices(n)?;
        let spans = b.alloc_indices(SPAN * n)?;
        let next = b.alloc_indices(n)?;
        let ple_ids = if c.ple_vocab.is_some() {
            Some(b.alloc_indices(rows)?)
        } else {
            None
        };
        let near_indices = match apart {
            Some(layout) => Some(NearIndices {
                layout,
                slots: b.alloc_indices(rows)?,
                table: b.alloc_indices(rows * max_pages)?,
                alone_table: b.alloc_indices(n * max_pages)?,
            }),
            None => None,
        };
        let block_room = blocks;
        let blocks = match blocks {
            Some(room) => {
                let all = [pages, apart.map_or(0, |a| a.pages)];
                Some(Blocks::new(b, room, c.hidden_size, all)?)
            }
            None => None,
        };
        let slots_of_rows = b.alloc_indices(rows)?;
        let ple_values = rows * c.per_layer_input.unwrap_or(0);
        let logit_values = if c.reach.is_some() {
            0
        } else {
            n * c.vocab_size
        };
        if let Some(Loaded {
            backend,
            source: Some(source),
            ..
        }) = loaded
        {
            source.make_room(backend, rows)?;
        }
        // Nothing after this fails: the weights move into the model.
        let Loaded {
            backend,
            config,
            weights,
            source,
        } = loaded.take().ok_or_else(gone)?;
        let mut model = Self {
            weights,
            cache,
            x,
            xb,
            qkv,
            q,
            att,
            scores,
            gate_up,
            ffn,
            proj,
            post,
            gate,
            inv_freq,
            latent,
            added: None,
            deep: Vec::new(),
            nothing: None,
            deepened: false,
            linear,
            ple_in,
            ple_tmp,
            ple_gate,
            ple_ids,
            altup,
            streams,
            moe,
            conv_states,
            rec_states,
            block_sums,
            ngram_states,
            last,
            last_normed,
            one_row: None,
            logits,
            ids,
            positions,
            axis_positions,
            placed: false,
            slots: slots_of_rows,
            table,
            lens,
            ranges,
            last_rows,
            tiles,
            alone: None,
            short_chunk: 1,
            alone_table,
            alone_lens,
            near: near_indices,
            spans,
            plan: AttentionPlan::default(),
            comparing: None,
            next,
            host: HostSteps {
                logits: vec![0.0; logit_values],
                next: vec![0; n],
                slot_used: vec![false; slots],
                ple: vec![0.0; ple_values],
                contexts: (config.ngrams.iter())
                    .map(|n| vec![n.eos; (slots + places) * n.context()])
                    .collect(),
                ..HostSteps::default()
            },
            solo: Solo {
                pages: (0..max_pages as u32).collect(),
                len: 0,
            },
            expert_slots: None,
            tower: None,
            block_room,
            blocks,
            source,
            max_batch: slots,
            state_places: places,
            max_tokens: rows,
            max_context,
            max_pages,
            width: max_pages,
            use_graphs: true,
            embed_spec: EmbedSpec {
                pooling: Pooling::LastToken,
                normalize: true,
            },
            head: drafting,
            graphs: HashMap::new(),
            precision,
            config,
            backend,
        };
        model.short_chunk = model.attention(AttentionKernel::Reference).short_chunk();
        if model.source.is_some() {
            model.plan = model.default_attention_plan(); // no step to time others on
        }
        Ok(model)
    }

    /// Loads the weights through the port, then builds the model on `backend`.
    pub fn load(
        backend: B,
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        config: LlamaConfig,
        layout: KvLayout,
    ) -> Result<Self, ModelError> {
        let weights = LlamaWeights::load(source, registry, &config)?;
        Self::new(backend, config, &weights, layout)
    }

    /// How the weights and the KV cache are stored.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Up to how many tokens a chunk goes through the decode attention kernel.
    pub fn set_short_chunk(&mut self, tokens: usize) {
        self.short_chunk = tokens.max(1);
    }

    /// Turns the recording of decode steps as graphs on or off. Off drops
    /// every recorded graph. Backends without graphs ignore it.
    pub fn set_graphs(&mut self, on: bool) {
        self.use_graphs = on;
        if !on {
            self.graphs.clear();
        }
    }

    pub fn graphs_enabled(&self) -> bool {
        self.use_graphs
    }

    /// How many decode shapes are replayed from a recorded graph.
    pub fn recorded_graphs(&self) -> usize {
        self.graphs
            .values()
            .filter(|r| matches!(r, Recording::Ready(_)))
            .count()
    }

    pub fn config(&self) -> &LlamaConfig {
        &self.config
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Checks the chunks, chooses the step's attention kernel (the prefill
    /// one unless they are text, then by the step) and writes one row of indices per
    /// token, plus each chunk's last row and the kernel's tiles, to the
    /// backend. Returns the number of rows and the attention, and sets
    /// `alone`.
    fn prepare(
        &mut self,
        chunks: &[SeqChunk<'_>],
        reads: Reads,
    ) -> Result<(usize, PagedAttention), ModelError> {
        if chunks.is_empty() || chunks.len() > self.max_batch {
            return Err(ModelError::Batch(format!(
                "{} chunks in a step, between 1 and {} allowed",
                chunks.len(),
                self.max_batch
            )));
        }
        let rows: usize = chunks.iter().map(|c| c.tokens.len()).sum();
        if rows > self.max_tokens {
            return Err(ModelError::Batch(format!(
                "{rows} tokens in a step, at most {} allowed",
                self.max_tokens
            )));
        }
        let outs: usize = chunks.iter().map(|c| c.outs).sum();
        if outs > self.max_batch {
            return Err(ModelError::Batch(format!(
                "{outs} results of a step, at most {} allowed",
                self.max_batch
            )));
        }
        // The short chunks at the front, and their rows.
        let (mut short, mut leading) = (0, 0);
        for c in chunks {
            let end = leading + c.tokens.len();
            if c.tokens.len() > self.short_chunk || end > self.max_batch {
                break;
            }
            (short, leading) = (short + 1, end);
        }
        let decode = reads == Reads::Text && short == chunks.len();
        self.width = table_width(chunks.iter().map(|c| c.pages.len()), self.max_pages);
        let longest = self.width * self.cache.page_size();
        let both_ways = self.config.both_ways;
        let window = self.config.sliding_window.unwrap_or(0);
        let tower = self.tower.as_ref();
        // Layers that slide see a range of tokens, not the last so many, in
        // a step with a picture whose tokens see later ones.
        let whole = |c: &SeqChunk<'_>| {
            let to = c.pos + c.tokens.len();
            c.media.is_some_and(|m| {
                let mut pieces = m.pieces.iter().filter(|p| p.meets(c.pos, to));
                m.whole_prompt
                    || pieces.any(|p| tower.is_some_and(|t| t.sees(p.kind) != Sees::Before))
            })
        };
        let slides = self.config.sliding_layers.contains(&true);
        let block = reads == Reads::Block;
        let longest_text = self.max_context
            + (self.block_room)
                .filter(|_| block)
                .map_or(0, |room| room.shape.block);
        let source = self.config.source.as_ref().map(|s| s.merged);
        let [before, after] = self.config.reach.unwrap_or([window / 2; 2]);
        let ranged = both_ways || block || source.is_some() || (slides && chunks.iter().any(whole));
        let wanted = self.plan.kernel_for(rows, decode, longest);
        let attn = self.fit_kernel(wanted, rows, ranged)?;
        self.alone = if both_ways || block || source.is_some() {
            None // its rows' ranges are the whole step's
        } else if attn.kernel.takes_tiles() && (1..chunks.len()).contains(&short) {
            let wanted = self.plan.kernel_for(leading, true, longest);
            let own = self.fit_kernel(wanted, leading, false)?;
            (!own.kernel.takes_tiles()).then_some(own)
        } else {
            None
        };
        let ps = self.cache.page_size();
        let vocab = self.config.vocab_size;
        let width = self.width;
        let recurrent = self.config.recurrent();
        let h = &mut self.host;
        h.ids.clear();
        h.positions.clear();
        h.slots.clear();
        h.table.clear();
        h.near_slots.clear();
        h.near_table.clear();
        h.lens.clear();
        h.near_lens.clear();
        h.from_tower.clear();
        h.starts.clear();
        h.source.whole_lens.clear();
        h.source.whole_starts.clear();
        h.source.ring.clear();
        h.last_rows.clear();
        h.spans.clear();
        h.slot_used.fill(false);
        for c in chunks {
            if c.tokens.is_empty() {
                return Err(ModelError::Batch("an empty chunk".to_string()));
            }
            if c.slot >= self.max_batch || (recurrent && h.slot_used[c.slot]) {
                return Err(ModelError::Batch(format!(
                    "state slot {} twice in a step, or not below {}",
                    c.slot, self.max_batch
                )));
            }
            if recurrent {
                h.slot_used[c.slot] = true;
            }
            h.spans.extend([
                h.ids.len() as u32,
                c.tokens.len() as u32,
                c.slot as u32,
                u32::from(c.pos == 0),
            ]);
            let end = c.pos + c.tokens.len();
            let answer = c.pos.saturating_sub(source_len(c));
            if source == Some(true) && c.tokens.len() > 1 && answer + c.tokens.len() > window {
                return Err(ModelError::Batch(
                    "many tokens at once of an answer longer than the window".to_string(),
                ));
            }
            if both_ways && c.pos > 0 {
                return Err(ModelError::Batch(
                    "a model that sees later tokens reads each text whole".to_string(),
                ));
            }
            if end > longest_text {
                return Err(ModelError::ContextFull { max: longest_text });
            }
            if c.pages.len() <= (end - 1) / ps || c.pages.len() > self.max_pages {
                return Err(ModelError::Batch(format!(
                    "{} pages for positions up to {}, need {} to {}",
                    c.pages.len(),
                    end - 1,
                    (end - 1) / ps + 1,
                    self.max_pages
                )));
            }
            if let Some(near) = &self.near {
                let spare = self.block_room.map_or(0, |room| room.spare);
                let total = (near.layout.pages - spare) as u32;
                if c.near
                    .is_some_and(|n| n.len() <= (end - 1) / ps || n.len() > self.max_pages)
                {
                    return Err(ModelError::Batch(format!(
                        "near pages do not cover position {}",
                        end - 1
                    )));
                }
                // One row's entries, then the same for the chunk's others.
                let first = h.near_table.len();
                match c.near {
                    Some(pages) => h.near_table.extend_from_slice(pages),
                    None => h.near_table.extend(c.pages.iter().map(|p| p % total)),
                }
                h.near_table.resize(first + width, 0);
                for _ in 1..c.tokens.len() {
                    h.near_table.extend_from_within(first..first + width);
                }
                h.near_slots.extend(
                    (c.pos..end)
                        .map(|pos| h.near_table[first + pos / ps] * ps as u32 + (pos % ps) as u32),
                );
            }
            let mut pieces = c.media.map_or(&[][..], |m| &m.pieces).iter().peekable();
            let prompt = match c.media {
                Some(m) if m.whole_prompt => c.prompt_len,
                _ => 0,
            };
            if prompt > end {
                return Err(ModelError::Batch(format!(
                    "{end} tokens of a prompt of {prompt} that is read whole"
                )));
            }
            for (i, &token) in c.tokens.iter().enumerate() {
                let pos = c.pos + i;
                // The tokens it sees: those before it and itself, or all of
                // its picture's too.
                let mut sees = prompt.max(pos + 1);
                let mut near = sees;
                if is_media_token(token) {
                    while pieces.next_if(|p| p.end() <= pos).is_some() {}
                    // One whose tokens see only those before may go on in the
                    // next step.
                    let piece = pieces.peek().filter(|p| {
                        let parts = tower.is_some_and(|t| t.sees(p.kind) == Sees::Before);
                        p.at <= pos && (p.end() <= end || parts)
                    });
                    let (Some(piece), Some(tower)) = (piece, tower) else {
                        return Err(ModelError::Batch(
                            match tower {
                                Some(_) => "part of a picture or clip, or one without its media",
                                None => "a picture or clip for a model that reads text",
                            }
                            .to_string(),
                        ));
                    };
                    match tower.sees(piece.kind) {
                        Sees::Before => {}
                        Sees::Whole => {
                            sees = sees.max(piece.end());
                            near = near.max(piece.end());
                        }
                        Sees::WholeWhereItSlides => near = near.max(piece.end()),
                    }
                    h.from_tower.push(h.ids.len() as u32);
                    h.ids.push(0); // its row's embedding is the tower's
                } else if token as usize >= vocab {
                    return Err(ModelError::TokenOutOfRange { token, vocab });
                } else {
                    h.ids.push(token);
                }
                let source_at = source.map(|merged| (source_len(c), merged));
                h.positions
                    .push((pos - source_at.map_or(0, |s| s.0)) as u32);
                h.slots
                    .push(c.pages[pos / ps] * ps as u32 + (pos % ps) as u32);
                h.table.extend_from_slice(c.pages);
                h.table.resize(h.table.len() + width - c.pages.len(), 0);
                if let Some((from, merged)) = source_at {
                    // The answer, and the prompt by itself or with it.
                    let first = (pos + 1).saturating_sub(window);
                    h.lens.push(from as u32);
                    h.source.whole_lens.push(pos as u32 + 1);
                    h.source
                        .whole_starts
                        .push(if merged { 0 } else { from as u32 });
                    let turn = from + (pos - from) % window.max(1);
                    h.source
                        .ring
                        .push(c.pages[turn / ps] * ps as u32 + (turn % ps) as u32);
                    let (to, start) = match merged {
                        true => (from + (pos - from + 1).min(window), 0),
                        false => (pos + 1, first.max(from)),
                    };
                    h.near_lens.push(to as u32);
                    h.starts.push(start as u32);
                    continue;
                }
                if block {
                    // All of it, and as much of the text before as its first
                    // token sees.
                    h.lens.push(end as u32);
                    h.near_lens.push(end as u32);
                    h.starts.push((c.pos + 1).saturating_sub(window) as u32);
                    continue;
                }
                if both_ways {
                    h.lens.push(end as u32);
                    h.near_lens.push(end.min(pos + after + 1) as u32);
                    h.starts.push(pos.saturating_sub(before) as u32);
                    continue;
                }
                h.lens.push(sees as u32);
                if ranged {
                    h.near_lens.push(near as u32);
                    // No window within a prompt that is read whole.
                    let from = if pos < prompt {
                        0
                    } else {
                        (pos + 1).saturating_sub(window)
                    };
                    h.starts.push(from as u32);
                }
            }
            let none = reads != Reads::Text || self.block_room.is_some();
            if (c.outs == 0 && !none) || c.outs > c.tokens.len() {
                return Err(ModelError::Batch(format!(
                    "{} results of a chunk of {} tokens",
                    c.outs,
                    c.tokens.len()
                )));
            }
            let end = h.ids.len() as u32;
            h.last_rows.extend(end - c.outs as u32..end);
        }
        let b = &self.backend;
        self.placed = false;
        let places = |c: &SeqChunk<'_>| c.media.is_some_and(|m| m.places > 0);
        if let Some(places) = self
            .axis_positions
            .as_mut()
            .filter(|_| chunks.iter().any(places))
        {
            h.places.clear();
            for c in chunks {
                let end = c.pos + c.tokens.len();
                match c.media {
                    Some(m) => self.placed |= m.place(c.pos, end, &mut h.places),
                    None => h.places.extend((c.pos..end).flat_map(|p| [p as u32; 3])),
                }
            }
            let time = h.places.iter().step_by(3);
            h.positions.iter_mut().zip(time).for_each(|(p, t)| *p = *t);
            if self.placed {
                b.write_indices(&h.places, longest_text as u32, places)?;
            }
        }
        b.write_indices(&h.ids, vocab as u32, &mut self.ids)?;
        b.write_indices(&h.positions, longest_text as u32, &mut self.positions)?;
        b.write_indices(&h.slots, self.cache.slots() as u32, &mut self.slots)?;
        b.write_indices(&h.table, self.cache.pages() as u32, &mut self.table)?;
        if let Some(near) = &mut self.near {
            let pages = near.layout.pages as u32;
            b.write_indices(&h.near_slots, pages * ps as u32, &mut near.slots)?;
            b.write_indices(&h.near_table, pages, &mut near.table)?;
        }
        let max_len = (width * ps) as u32;
        b.write_indices(&h.lens, max_len + 1, &mut self.lens)?;
        if ranged {
            h.near_lens.append(&mut h.starts);
            b.write_indices(&h.near_lens, max_len + 1, &mut self.ranges)?;
        }
        if let Some(source) = &mut self.source {
            let slots = self.cache.slots() as u32;
            source.write(b, &mut h.source, max_len, slots)?;
        }
        b.write_indices(&h.last_rows, rows as u32, &mut self.last_rows)?;
        attention_tiles(
            chunks.iter().map(|c| c.tokens.len()),
            tiles_for(&attn),
            &mut h.tiles,
        );
        // Rows with a kernel of their own come first.
        let own = self.alone.map_or(0, |_| leading);
        let own_tiles = h.tiles.iter().step_by(2).take_while(|&&t| t < own as u32);
        let own_tiles = own_tiles.count();
        b.write_indices(&h.tiles[2 * own_tiles..], rows as u32 + 1, &mut self.tiles)?;
        if own > 0 {
            let table = &h.table[..own * width];
            b.write_indices(table, self.cache.pages() as u32, &mut self.alone_table)?;
            b.write_indices(&h.lens[..own], max_len + 1, &mut self.alone_lens)?;
            if let Some(near) = &mut self.near {
                let table = &h.near_table[..own * width];
                b.write_indices(table, near.layout.pages as u32, &mut near.alone_table)?;
            }
        }
        let span_limit = self.max_tokens.max(self.max_batch) as u32 + 1;
        b.write_indices(&h.spans, span_limit, &mut self.spans)?;
        // Gemma 3n's ids into its per-layer table: past it, row 0.
        if let (Some(rows_in), Some(ple_ids)) = (self.config.ple_vocab, &mut self.ple_ids) {
            h.ple_ids.clear();
            h.ple_ids.extend(
                h.ids
                    .iter()
                    .map(|&id| if (id as usize) < rows_in { id } else { 0 }),
            );
            b.write_indices(&h.ple_ids, rows_in as u32, ple_ids)?;
        }
        // Gemma 4's per-layer token rows, when its tables stay on the host.
        if let Some(DevicePle {
            tables: PleStore::Host(tables),
            ..
        }) = &self.weights.ple
        {
            let dim = tables.dim;
            let scale = (dim as f32).sqrt() * std::f32::consts::FRAC_1_SQRT_2;
            let out = &mut h.ple[..rows * dim];
            let ids = if self.config.ple_vocab.is_some() {
                &h.ple_ids
            } else {
                &h.ids
            };
            for (table, dst) in tables.layers.iter().zip(&mut self.ple_in) {
                for (row, &id) in out.chunks_exact_mut(dim).zip(ids) {
                    table.rows_into(id as usize, dim, scale, row);
                }
                b.write(out, dst)?;
            }
        }
        if let Some(streams) = &mut self.streams {
            let slots = self.max_batch + self.state_places;
            streams.prepare(b, chunks, [ps, self.cache.pages(), slots], h)?;
            streams.look_up(b, &self.config, &self.weights.ngrams, chunks, h)?;
        }
        Ok((rows, attn))
    }

    /// Runs one step for `chunks`, leaving the logits after each chunk's last
    /// token (its last `outs` tokens) on the backend. Returns their number.
    fn run(
        &mut self,
        chunks: &[SeqChunk<'_>],
        inject: Option<Injection<'_, B>>,
    ) -> Result<usize, ModelError> {
        if self.source.is_some() {
            self.read_sources(chunks)?;
            // What is left is the answers'.
            let own: Vec<_> = (chunks.iter())
                .map(|c| {
                    let read = source_len(c).saturating_sub(c.pos);
                    SeqChunk {
                        tokens: &c.tokens[read..],
                        pos: c.pos + read,
                        media: None,
                        ..*c
                    }
                })
                .collect();
            return self.run_rows(&own, inject);
        }
        self.run_rows(chunks, inject)
    }

    /// The rest of `run`: a step of the decoder alone.
    fn run_rows(
        &mut self,
        chunks: &[SeqChunk<'_>],
        inject: Option<Injection<'_, B>>,
    ) -> Result<usize, ModelError> {
        let (rows, attn) = self.prepare(chunks, Reads::Text)?;
        if !self.host.from_tower.is_empty() {
            // The tower's own while the decoder runs.
            let mut tower = self.tower.take();
            let ran = match &mut tower {
                Some(t) => self.run_with_tower(t, chunks, rows, &attn),
                None => Err(ModelError::Batch("no tower".to_string())),
            };
            self.tower = tower;
            return ran;
        }
        if let Some(head) = &mut self.head {
            head.stepped(rows);
        }
        let outs = self.host.last_rows.len();
        // Every chunk is one token, with a result.
        let decode = rows == chunks.len() && outs == rows;
        if decode
            && inject.is_none()
            && self.use_graphs
            && self.replay((rows, attn.kernel, attn.max_pages), &attn)?
        {
            return Ok(outs);
        }
        self.compute(rows, outs, &attn, inject)?;
        Ok(outs)
    }

    /// The rest of `run` for a step with pictures or sound in it.
    fn run_with_tower(
        &mut self,
        tower: &mut Tower<B>,
        chunks: &[SeqChunk<'_>],
        rows: usize,
        attn: &PagedAttention,
    ) -> Result<usize, ModelError> {
        tower.encode(&self.backend, chunks, &self.host.from_tower, rows)?;
        if let Some(head) = &mut self.head {
            head.stepped(rows);
        }
        let outs = self.host.last_rows.len();
        let inject = Injection {
            rows: tower.rows(),
            at: tower.at(),
        };
        let (b, d) = (&self.backend, self.config.hidden_size);
        for (from, to) in tower.deep().iter().zip(&mut self.deep) {
            if let Some(nothing) = &self.nothing {
                b.copy(nothing, 0, to, 0, rows * d)?;
            }
            b.scatter_rows(from, d, tower.at(), to)?;
        }
        self.deepened = !self.deep.is_empty();
        let ran = self.compute(rows, outs, attn, Some(inject));
        self.deepened = false;
        ran?;
        Ok(outs)
    }

    /// Runs a decode step of shape `key` from its graph, recording the graph
    /// first if this shape has run before. Returns false, having run
    /// nothing, when the step must run kernel by kernel.
    fn replay(&mut self, key: GraphKey, attn: &PagedAttention) -> Result<bool, ModelError> {
        match self.graphs.get(&key) {
            Some(Recording::Ready(graph)) => {
                self.backend.launch_graph(graph)?;
                return Ok(true);
            }
            Some(Recording::Failed) => return Ok(false),
            Some(Recording::Seen) => {}
            None => {
                if self.graphs.len() < MAX_GRAPHS {
                    self.graphs.insert(key, Recording::Seen);
                }
                return Ok(false);
            }
        }
        if !self.backend.begin_capture()? {
            // This backend has no graphs: stop asking.
            self.use_graphs = false;
            self.graphs.clear();
            return Ok(false);
        }
        // Recording launches nothing, so a failure leaves no partial step.
        let recorded = self.compute(key.0, key.0, attn, None);
        let graph = self.backend.end_capture();
        match (recorded, graph) {
            (Ok(()), Ok(graph)) => {
                self.backend.launch_graph(&graph)?;
                self.graphs.insert(key, Recording::Ready(graph));
                Ok(true)
            }
            _ => {
                self.graphs.insert(key, Recording::Failed);
                Ok(false)
            }
        }
    }

    /// Every kernel of one step over `rows` prepared rows, of which `outs`
    /// go on to the logits.
    fn compute(
        &mut self,
        n: usize,
        outs: usize,
        attn: &PagedAttention,
        inject: Option<Injection<'_, B>>,
    ) -> Result<(), ModelError> {
        self.embed_rows(n, inject)?;
        self.layers(n, attn)?;
        if outs == 0 {
            return Ok(());
        }
        self.results(outs)
    }

    /// From the rows of `x` that `last_rows` has, `outs` of them, to their
    /// logits.
    fn results(&mut self, outs: usize) -> Result<(), ModelError> {
        let (d, eps) = (self.config.hidden_size, self.config.rms_norm_eps);
        let b = &self.backend;
        let norm = &self.weights.final_norm;
        // Only the rows a result is wanted of go on to the logits.
        if let (Some(s), Some(mixer)) = (&mut self.streams, &self.weights.mixer) {
            b.gather_rows(&self.x, s.shape.values(), &self.last_rows, &mut s.gate)?;
            b.stream_norm(&s.gate, s.shape, norm, eps, outs, &mut s.normed)?;
            s.mix(b, mixer, outs, &mut self.last_normed)?;
        } else {
            b.gather_rows(&self.x, d, &self.last_rows, &mut self.last)?;
            b.rms_norm(&self.last, norm, eps, outs, &mut self.last_normed)?;
        }
        if let Some(Drafting::Assistant(a)) = &mut self.head {
            a.read_states(b, &self.last_normed, outs)?;
        }
        let output = self.weights.output.as_ref().unwrap_or(&self.weights.embed);
        b.matmul(output, &self.last_normed, outs, d, &mut self.logits)?;
        if let Some(cap) = self.config.final_softcap {
            b.softcap(&mut self.logits, outs * self.config.vocab_size, cap)?;
        }
        Ok(())
    }

    /// The embeddings of `n` prepared rows, into `x`.
    fn embed_rows(&mut self, n: usize, inject: Option<Injection<'_, B>>) -> Result<(), ModelError> {
        let (b, d) = (&self.backend, self.config.hidden_size);
        let into = match self.streams {
            Some(_) => &mut self.proj,
            None => &mut self.x,
        };
        b.gather_rows(&self.weights.embed, d, &self.ids, into)?;
        if let Some(scale) = self.weights.embed_scale {
            b.scale(into, n * d, scale)?;
        }
        if let Some(i) = inject {
            b.scatter_rows(i.rows, d, i.at, into)?;
        }
        if let Some(added) = &self.added {
            b.add_in_place(into, added, n * d)?;
        }
        Ok(())
    }

    /// Every layer over `n` prepared rows, whose embeddings are in `x`: there
    /// the residual stream ends, before the final norm.
    fn layers(&mut self, n: usize, attn: &PagedAttention) -> Result<(), ModelError> {
        let c = &self.config;
        let d = c.hidden_size;
        let eps = c.rms_norm_eps;
        let kv_dtype = self.precision.kv_cache;
        let net = (c.delta_net).map(|net| stored_as(net, self.precision.weights));

        let b = &self.backend;
        let layers = &self.weights.layers;
        if let Some(s) = &self.streams {
            // Every stream starts as the embedding.
            b.gather_rows(&self.proj, d, &s.repeat, &mut self.x)?;
        }
        // Gemma 4's per-layer inputs, from the embeddings and the tokens.
        if let (Some(ple), Some(dim), Some(tmp), Some(normed)) = (
            &self.weights.ple,
            c.per_layer_input,
            &mut self.ple_tmp,
            &mut self.ple_gate,
        ) {
            for (l, input) in self.ple_in.iter_mut().enumerate() {
                if let PleStore::Device(tables) = &ple.tables {
                    let ids = self.ple_ids.as_ref().unwrap_or(&self.ids);
                    b.gather_rows(&tables[l], dim, ids, input)?;
                }
                b.matmul(&ple.projections[l], &self.x, n, d, tmp)?;
                if let PleStore::None = ple.tables {
                    b.rms_norm(tmp, &ple.norm, eps, n, input)?;
                    continue;
                }
                b.rms_norm(tmp, &ple.norm, eps, n, normed)?;
                b.add_in_place(input, normed, n * dim)?;
            }
        }
        let max_room = self.scores.len();
        let index = (self.streams.as_ref()).and_then(|s| s.picks_for(attn));
        let seen = match index {
            Some(index) => {
                let own = self.plan.kernel_for(n, true, index.whole());
                Some(fit_picked(c, &index, attn, own, n, max_room)?)
            }
            None => None,
        };
        // Gemma 3n: stream 0 is the embeddings, the others projections of
        // them at the same magnitude.
        if let Some(alt) = &mut self.altup {
            b.copy(&self.x, 0, &mut alt.streams[0], 0, n * d)?;
            for (w, stream) in self.weights.altup_in.iter().zip(&mut alt.streams[1..]) {
                b.matmul(w, &self.x, n, d, stream)?;
                b.match_magnitude(stream, &self.x, n, d, MAGNITUDE_FLOOR)?;
            }
        } else if let Some(first) = layers.first().filter(|_| self.streams.is_none()) {
            b.rms_norm(&self.x, &first.attn_norm, eps, n, &mut self.xb)?;
        }
        // Activations that go straight into a matmul of f16 are written as
        // f16 where the backend can; each buffer is back to f32 once read.
        let halves = |yes| if yes { Dtype::F16 } else { Dtype::F32 };
        for scratch in [&mut self.xb, &mut self.gate_up, &mut self.ffn] {
            b.store_as(scratch, Dtype::F32)?; // after a step that failed
        }
        for (l, layer) in layers.iter().enumerate() {
            if let Some(head) = &mut self.head {
                head.read_state(b, l, &self.x, n, &mut self.proj)?;
            }
            // Qwen4: the n-gram embeddings, then a gated mean of the streams.
            // (The layer before normed them, if there is one and no n-grams.)
            if let (Some(s), Some([mixer, _])) = (&mut self.streams, &layer.hyper) {
                if let Some(w) = &layer.ngram {
                    let state = &mut self.ngram_states[w.table];
                    s.add_ngrams(
                        b,
                        w,
                        &self.spans,
                        eps,
                        n,
                        state,
                        &mut self.proj,
                        &mut self.x,
                    )?;
                }
                if l == 0 || layer.ngram.is_some() {
                    let norm = &layer.attn_norm;
                    b.stream_norm(&self.x, s.shape, norm, eps, n, &mut s.normed)?;
                }
                s.mix(b, mixer, n, &mut self.xb)?;
            }
            // Gemma 3n: predict every stream, then run the layer on stream
            // 0's prediction, with LAuReL beside it.
            if let (Some(alt), Some(a)) = (&mut self.altup, &layer.altup) {
                let k = alt.streams.len();
                b.rms_norm(&alt.streams[0], &a.router_norm, eps, n, &mut self.xb)?;
                b.matmul(&a.router, &self.xb, n, d, &mut alt.modal)?;
                b.softcap(&mut alt.modal, n * k, 1.0)?; // tanh
                b.matmul(&a.prediction, &alt.modal, n, k, &mut alt.coefs)?;
                // The k streams, without allocating (k <= MAX_MIX).
                let all: [&B::Buffer; attunellm_core::MAX_MIX] =
                    std::array::from_fn(|i| &alt.streams[i.min(k - 1)]);
                let sources = &all[..k];
                for (j, pred) in alt.preds.iter_mut().enumerate() {
                    let mix = RowMix {
                        rows: n,
                        width: d,
                        stride: k * k,
                        at: j * k,
                        add: 0.0,
                    };
                    b.mix_rows(sources, &alt.coefs, mix, Some(&alt.streams[j]), pred)?;
                }
                b.rms_norm(&alt.preds[0], &layer.attn_norm, eps, n, &mut self.xb)?;
                if let (Some(lr), Some(rank)) = (&layer.laurel, c.laurel_rank) {
                    b.matmul(&lr.left, &self.xb, n, d, &mut alt.laurel_rank)?;
                    b.matmul(&lr.right, &alt.laurel_rank, n, rank, &mut self.proj)?;
                    b.rms_norm(&self.proj, &lr.norm, eps, n, &mut alt.laurel)?;
                    b.add_in_place(&mut alt.laurel, &self.xb, n * d)?;
                }
            }
            // The token mixer; `xb` holds the normed input. Its output goes
            // to `proj`.
            match &layer.mixer {
                DeviceMixer::Attention {
                    cache_layer,
                    layout,
                    wqkv,
                    wo,
                    bqkv,
                    q_norm,
                    k_norm,
                    w_out_gate,
                    index,
                    latent,
                } => {
                    let layout = *layout;
                    let q_dim = layout.q_dim();
                    let (rotary_dim, rope_pairs) = c.rotary_of(l);
                    // Q, K and V in one matmul; then rotary on Q and K and the
                    // cache write in one kernel.
                    match (latent, &mut self.latent) {
                        (Some(w), Some(s)) => w.project(b, &self.xb, n, s, &mut self.qkv)?,
                        _ => wqkv.matmul(b, &self.xb, n, d, &mut self.qkv)?,
                    }
                    if let (Some(w), Some(gate)) = (w_out_gate, &mut self.gate) {
                        b.matmul(w, &self.xb, n, d, gate)?;
                    }
                    let picking = match (index, &mut self.streams) {
                        (Some(w), Some(s)) => {
                            w.qk.matmul(b, &self.xb, n, d, &mut s.qk)?;
                            let Some(cache) = self.cache.blocks_mut(*cache_layer) else {
                                return Err(ModelError::Config(
                                    "an indexer without its keys".to_string(),
                                ));
                            };
                            let sums = &mut self.block_sums[*cache_layer];
                            s.index(b, w, eps, c.theta(l), &self.positions, sums, cache)?;
                            seen.map(|seen| (w, s, seen))
                        }
                        _ => None,
                    };
                    b.store_as(&mut self.xb, Dtype::F32)?;
                    let near = (self.near.as_ref()).filter(|_| self.cache.is_near(*cache_layer));
                    let (slots, table, alone_table) = match near {
                        Some(n) => (&n.slots, &n.table, &n.alone_table),
                        None => (&self.slots, &self.table, &self.alone_table),
                    };
                    let ring = match &self.source {
                        Some(s) if c.slides(l) => s.ring()?,
                        _ => None,
                    };
                    let slots = ring.unwrap_or(slots);
                    let (k_cache, v_cache) = self.cache.layer_mut(*cache_layer);
                    let prep = QkvPrep {
                        bias: bqkv.as_ref(),
                        q_norm: q_norm.as_ref(),
                        k_norm: k_norm.as_ref(),
                        norm_eps: eps,
                        rotary_dim,
                        inv_freq: self.inv_freq.as_ref(),
                        rope_scale: c.yarn.as_ref().map_or(1.0, |y| y.attention_factor),
                        query_scale: c.query_scale,
                        rope_pairs,
                        v_norm: c.v_norm && layout.n_kv_heads > 0,
                        rope_factor: c.rope_factor_of(l),
                        axes: c.axes.filter(|_| self.placed),
                    };
                    let positions = match (&self.axis_positions, self.placed) {
                        (Some(places), true) => places,
                        _ => &self.positions,
                    };
                    b.rope_write_kv(
                        &self.qkv,
                        layout,
                        prep,
                        positions,
                        c.theta(l),
                        slots,
                        &mut self.q,
                        k_cache,
                        v_cache,
                        kv_dtype,
                    )?;
                    let (k_cache, v_cache) = self.cache.layer(*cache_layer);
                    // This layer's heads and window, on the step's kernel if
                    // it runs them.
                    let picked = picking.is_some();
                    if let Some((w, s, seen)) = picking {
                        // The blocks each row sees, then attention to them as
                        // to the pages of a short text.
                        let keys = self.cache.blocks(*cache_layer);
                        s.pick(
                            b,
                            w,
                            (eps, c.theta(l)),
                            attn,
                            &self.positions,
                            [&self.table, &self.lens],
                            keys,
                            &mut self.scores,
                        )?;
                        b.paged_attention(
                            &self.q,
                            k_cache,
                            v_cache,
                            &seen,
                            &s.table,
                            &s.lens,
                            &self.tiles,
                            &mut self.scores,
                            &mut self.att,
                        )?;
                    }
                    let layer_attn = fit_layer(c, attn, l, n, max_room)?;
                    let lens = match (&self.source, layer_attn.rules.ranged) {
                        (Some(s), _) if !c.slides(l) => s.whole()?,
                        (_, true) => &self.ranges,
                        (_, false) => &self.lens,
                    };
                    if let Some(own) = self
                        .alone
                        .filter(|_| !picked && layer_attn.kernel.takes_tiles())
                    {
                        let rows = self.alone_lens.count();
                        b.paged_attention(
                            &self.q,
                            k_cache,
                            v_cache,
                            &fit_layer(c, &own, l, rows, max_room)?,
                            alone_table,
                            &self.alone_lens,
                            &self.tiles,
                            &mut self.scores,
                            &mut self.att,
                        )?;
                    }
                    if !picked {
                        b.paged_attention(
                            &self.q,
                            k_cache,
                            v_cache,
                            &layer_attn,
                            table,
                            lens,
                            &self.tiles,
                            &mut self.scores,
                            &mut self.att,
                        )?;
                    }
                    if let Some(cmp) = self.comparing.as_mut().filter(|_| !picked) {
                        let values = n * q_dim;
                        cmp.want.resize(values, 0.0);
                        cmp.got.resize(values, 0.0);
                        b.download(&self.att, &mut cmp.want)?;
                        for ((step, tiles), check) in cmp.kernels.iter().zip(&mut cmp.checks) {
                            // The kernel this layer runs in such a step.
                            let p = fit_layer(c, step, l, n, max_room)?;
                            if !check.passed() || p.kernel == AttentionKernel::Reference {
                                continue;
                            }
                            let ran = b.paged_attention(
                                &self.q,
                                k_cache,
                                v_cache,
                                &p,
                                table,
                                lens,
                                tiles,
                                &mut self.scores,
                                &mut cmp.out,
                            );
                            let found = match ran {
                                Ok(()) => {
                                    b.download(&cmp.out, &mut cmp.got)?;
                                    let (heads, dim) = (p.n_heads, p.head_dim);
                                    KernelCheck {
                                        diff: Some(worst_head(&cmp.got, &cmp.want, heads, dim)),
                                        error: None,
                                    }
                                }
                                Err(e) => KernelCheck {
                                    diff: None,
                                    error: Some(e.to_string()),
                                },
                            };
                            *check = std::mem::take(check).worse(found);
                        }
                    }
                    if let (Some(_), Some(gate)) = (w_out_gate, &self.gate) {
                        b.sigmoid_mul(&mut self.att, gate, n * q_dim)?;
                    }
                    let mixed = match (latent, &mut self.latent) {
                        (Some(w), Some(s)) => w.values(b, &self.att, n, s)?,
                        _ => &self.att,
                    };
                    b.matmul(wo, mixed, n, c.mixed_dim_of(l), &mut self.proj)?;
                }
                DeviceMixer::Linear {
                    state,
                    w_in,
                    conv,
                    a_log,
                    dt_bias,
                    norm,
                    w_out,
                } => {
                    let (Some(net), Some(s)) = (net, &mut self.linear) else {
                        return Err(ModelError::Config(
                            "a linear layer without its scratch".to_string(),
                        ));
                    };
                    w_in.matmul(b, &self.xb, n, d, &mut s.input)?;
                    b.store_as(&mut self.xb, Dtype::F32)?;
                    b.conv1d_silu(
                        &s.input,
                        net,
                        conv,
                        &self.spans,
                        n,
                        &mut self.conv_states[*state],
                        &mut s.conv,
                    )?;
                    b.gated_delta_rule(
                        &s.conv,
                        &s.input,
                        net,
                        a_log,
                        dt_bias,
                        &self.spans,
                        n,
                        &mut self.rec_states[*state],
                        &mut s.core,
                    )?;
                    b.gated_rms_norm(&s.core, &s.input, net, norm, eps, n, &mut s.normed)?;
                    b.matmul(w_out, &s.normed, n, net.value_dim(), &mut self.proj)?;
                }
                DeviceMixer::Recurrence { state, w } => {
                    let (Some(lru), Some(s)) = (c.rg_lru, &mut self.linear) else {
                        return Err(ModelError::Config(
                            "a recurrent layer without its scratch".to_string(),
                        ));
                    };
                    b.matmul(&w.w_x, &self.xb, n, d, &mut s.input)?;
                    b.bias_add(&mut s.input, &w.b_x, n)?;
                    b.matmul(&w.w_y, &self.xb, n, d, &mut s.conv)?;
                    b.store_as(&mut self.xb, Dtype::F32)?;
                    b.bias_add(&mut s.conv, &w.b_y, n)?;
                    b.gelu(&mut s.conv, n * lru.width, true)?;
                    let unit = RgLruWeights {
                        conv: &w.conv,
                        conv_bias: &w.conv_bias,
                        gates: &w.gates,
                        gate_bias: &w.gate_bias,
                        decay: &w.decay,
                    };
                    b.rg_lru(
                        &s.input,
                        lru,
                        unit,
                        &self.spans,
                        n,
                        &mut self.conv_states[*state],
                        &mut self.rec_states[*state],
                        &mut s.core,
                        &mut s.normed,
                    )?;
                    b.mul(&mut s.normed, &s.conv, n * lru.width)?;
                    b.matmul(&w.w_out, &s.normed, n, lru.width, &mut self.proj)?;
                }
            }
            if let Some(biases) = &layer.biases {
                b.bias_add(&mut self.proj, &biases.mixed, n)?;
            }
            // Gemma norms the mixer's output before it joins the residual.
            let out = match (&layer.post_attn_norm, &mut self.post) {
                (Some(w), Some(post)) => {
                    b.rms_norm(&self.proj, w, eps, n, post)?;
                    &*post
                }
                _ => &self.proj,
            };
            if let Some(alt) = &self.altup {
                // Gemma 3n: x = (prediction + attention + LAuReL) / √2.
                b.copy(&alt.preds[0], 0, &mut self.x, 0, n * d)?;
                b.add_in_place(&mut self.x, out, n * d)?;
                if layer.laurel.is_some() {
                    b.add_in_place(&mut self.x, &alt.laurel, n * d)?;
                    b.scale(&mut self.x, n * d, std::f32::consts::FRAC_1_SQRT_2)?;
                }
                b.rms_norm(&self.x, &layer.mlp_norm, eps, n, &mut self.xb)?;
            } else if let (Some(s), Some([_, mlp])) = (&mut self.streams, &layer.hyper) {
                s.add(b, out, Some(&layer.mlp_norm), eps, n, &mut self.x)?;
                s.mix(b, mlp, n, &mut self.xb)?;
            } else if let (Some(source), DeviceMixer::Attention { cache_layer, .. }) =
                (self.source.as_ref().filter(|s| s.is_apart()), &layer.mixer)
            {
                // T5Gemma: attention to its encoder's states comes between.
                b.add_in_place(&mut self.x, out, n * d)?;
                let on = Scratch {
                    x: &mut self.x,
                    xb: &mut self.xb,
                    q: &mut self.q,
                    scores: &mut self.scores,
                    att: &mut self.att,
                    proj: &mut self.proj,
                };
                let rows = [&self.table, &self.lens, &self.tiles];
                source.attend(b, c, (l, *cache_layer), n, attn, &self.cache, rows, on)?;
                b.rms_norm(&self.x, &layer.mlp_norm, eps, n, &mut self.xb)?;
            } else {
                // x += attention; xb = norm(x), in one kernel.
                let only_mlp = layer.mlp.as_ref().filter(|_| layer.moe.is_none());
                let takes = only_mlp.is_some_and(|m| m.gate_up.takes_halves(b, n));
                b.store_as(&mut self.xb, halves(takes))?;
                b.add_rms_norm(&mut self.x, out, &layer.mlp_norm, eps, n, &mut self.xb)?;
            }
            // Feed-forward block: SwiGLU, or GeGLU (Gemma); its output goes
            // to `proj`.
            let act = |gate_up: &B::Buffer, ff, rows, out: &mut B::Buffer| match c.mlp_activation {
                MlpActivation::Silu => b.swiglu(gate_up, ff, rows, out),
                MlpActivation::GeluTanh => b.geglu(gate_up, ff, rows, out),
            };
            if let Some(mlp) = &layer.mlp {
                let ff = c.intermediate_of(l);
                // Gemma's values can be too large for f16.
                let plain = c.mlp_activation == MlpActivation::Silu && layer.sparsity.is_none();
                let gives = plain && mlp.gate_up.gives_halves(b, n);
                b.store_as(&mut self.gate_up, halves(gives))?;
                b.store_as(&mut self.ffn, halves(b.matmul_takes_halves(&mlp.down, n)))?;
                mlp.gate_up.matmul(b, &self.xb, n, d, &mut self.gate_up)?;
                if layer.moe.is_none() {
                    b.store_as(&mut self.xb, Dtype::F32)?;
                }
                if let Some(multiplier) = layer.sparsity {
                    // Gemma 3n: each row's gate cut at mean + multiplier · std.
                    b.gaussian_topk(&mut self.gate_up, n, ff, 2 * ff, multiplier)?;
                }
                if let Some(biases) = &layer.biases {
                    b.bias_add(&mut self.gate_up, &biases.gate_up, n)?;
                }
                act(&self.gate_up, ff, n, &mut self.ffn)?;
                // A shared expert's waits for the others'.
                let out = match self.moe.as_mut().and_then(|s| s.shared.as_mut()) {
                    Some((shared, _)) if layer.moe.is_some() => shared,
                    _ => &mut self.proj,
                };
                b.matmul(&mlp.down, &self.ffn, n, ff, out)?;
                if let Some(biases) = &layer.biases {
                    b.bias_add(out, &biases.down, n)?;
                }
            }
            if let (Some(m), Some(s)) = (&layer.moe, &mut self.moe) {
                let (route, ff) = (m.config.route, m.config.intermediate);
                let pairs = route.pairs(n);
                if let Some(norms) = &m.norms {
                    b.rms_norm(&self.x, &norms.router, eps, n, &mut self.xb)?;
                }
                b.matmul(&m.router, &self.xb, n, d, &mut s.scores)?;
                let scale = m.norms.as_ref().map(|n| &n.scale);
                b.route_experts(&s.scores, n, route, scale, &mut s.picks)?;
                if let Some(norms) = &m.norms {
                    b.rms_norm(&self.x, &norms.input, eps, n, &mut self.xb)?;
                }
                b.gather_rows(&self.xb, d, &s.picks.row_of, &mut s.pair_in)?;
                let w = m.experts.as_ref().ok_or_else(|| {
                    ModelError::Config(format!("layer {l}'s experts were not loaded"))
                })?;
                let e = route.experts;
                b.matmul_experts(&w.gate_up, e, &s.pair_in, &s.picks, d, &mut s.pair_gate_up)?;
                act(&s.pair_gate_up, ff, pairs, &mut s.pair_ffn)?;
                b.matmul_experts(&w.down, e, &s.pair_ffn, &s.picks, ff, &mut s.pair_out)?;
                let shared = match (&m.shared_gate, &mut s.shared) {
                    (Some(w), Some((out, gate))) => {
                        b.matmul(w, &self.xb, n, d, gate)?;
                        Some((&*out, &*gate))
                    }
                    _ => None,
                };
                b.combine_experts(
                    &s.pair_out,
                    d,
                    n,
                    route.top_k,
                    &s.picks,
                    shared,
                    &mut self.proj,
                )?;
                if let (false, None, Some((beside, _))) = (m.config.gated, &m.norms, &s.shared) {
                    b.add_in_place(&mut self.proj, beside, n * d)?;
                }
                if let (Some(norms), Some((beside, _))) = (&m.norms, &s.shared) {
                    b.rms_norm(&self.proj, &norms.sum, eps, n, &mut self.xb)?;
                    b.rms_norm(beside, &norms.beside, eps, n, &mut self.proj)?;
                    b.add_in_place(&mut self.proj, &self.xb, n * d)?;
                }
            }
            if let Some(more) = self.deep.get(l).filter(|_| self.deepened) {
                b.add_in_place(&mut self.proj, more, n * d)?;
            }
            let out = match (&layer.post_mlp_norm, &mut self.post) {
                (Some(w), Some(post)) => {
                    b.rms_norm(&self.proj, w, eps, n, post)?;
                    &*post
                }
                _ => &self.proj,
            };
            if let Some(s) = &mut self.streams {
                let next = layers.get(l + 1).filter(|next| next.ngram.is_none());
                let norm = next.map(|next| &next.attn_norm);
                s.add(b, out, norm, eps, n, &mut self.x)?;
                continue;
            }
            // Gemma 3n: correct every stream from stream 0's result, and add
            // the per-layer input to streams 1 to k - 1.
            if let (Some(alt), Some(a)) = (&mut self.altup, &layer.altup) {
                let k = alt.streams.len();
                b.add_in_place(&mut self.x, out, n * d)?;
                b.rms_norm(&self.x, &a.router_norm, eps, n, &mut self.xb)?;
                b.matmul(&a.router, &self.xb, n, d, &mut alt.modal)?;
                b.softcap(&mut alt.modal, n * k, 1.0)?;
                b.matmul(&a.correction, &alt.modal, n, k, &mut alt.coefs)?;
                // The innovation, x - prediction 0, in `laurel`'s place.
                let diff = RowMix {
                    rows: n,
                    width: d,
                    stride: 2,
                    at: 0,
                    add: 0.0,
                };
                b.mix_rows(
                    &[&self.x, &alt.preds[0]],
                    &alt.plus_minus,
                    diff,
                    None,
                    &mut alt.laurel,
                )?;
                for (j, stream) in alt.streams.iter_mut().enumerate() {
                    let mix = RowMix {
                        rows: n,
                        width: d,
                        stride: k,
                        at: j,
                        add: 1.0,
                    };
                    b.mix_rows(&[&alt.laurel], &alt.coefs, mix, Some(&alt.preds[j]), stream)?;
                }
                if let (Some(p), Some(dim), Some(g), Some(post)) = (
                    &layer.ple,
                    c.per_layer_input,
                    &mut self.ple_gate,
                    &mut self.post,
                ) {
                    b.matmul(&p.gate, &alt.streams[0], n, d, g)?;
                    b.gelu(g, n * dim, true)?;
                    b.mul(g, &self.ple_in[l], n * dim)?;
                    b.matmul(&p.proj, g, n, dim, &mut self.proj)?;
                    b.rms_norm(&self.proj, &p.norm, eps, n, post)?;
                    for stream in &mut alt.streams[1..] {
                        b.add_in_place(stream, post, n * d)?;
                    }
                }
                continue;
            }
            // x += feed-forward, normed for the next layer when there is one.
            if layer.ple.is_none() && layer.scalar.is_none() {
                match layers.get(l + 1) {
                    Some(next) => {
                        b.store_as(&mut self.xb, halves(next.mixer.takes_halves(b, n)))?;
                        b.add_rms_norm(&mut self.x, out, &next.attn_norm, eps, n, &mut self.xb)?
                    }
                    None => b.add_in_place(&mut self.x, out, n * d)?,
                }
                continue;
            }
            b.add_in_place(&mut self.x, out, n * d)?;
            // Gemma 4: x += norm(proj(gelu(gate · x) · per-layer input)),
            // then x *= the layer's scalar.
            if let (Some(p), Some(dim), Some(g), Some(post)) = (
                &layer.ple,
                c.per_layer_input,
                &mut self.ple_gate,
                &mut self.post,
            ) {
                b.matmul(&p.gate, &self.x, n, d, g)?;
                b.gelu(g, n * dim, true)?;
                b.mul(g, &self.ple_in[l], n * dim)?;
                b.matmul(&p.proj, g, n, dim, &mut self.proj)?;
                b.rms_norm(&self.proj, &p.norm, eps, n, post)?;
                b.add_in_place(&mut self.x, post, n * d)?;
            }
            if let Some(s) = layer.scalar {
                b.scale(&mut self.x, n * d, s)?;
            }
            if let Some(next) = layers.get(l + 1) {
                b.rms_norm(&self.x, &next.attn_norm, eps, n, &mut self.xb)?;
            }
        }
        if let Some(head) = &mut self.head {
            head.read_state(b, layers.len(), &self.x, n, &mut self.proj)?;
        }
        // Gemma 3n: streams 1 to k - 1 projected back at stream 0's
        // magnitude, and the mean of all k in `x`.
        if let Some(alt) = &mut self.altup {
            let k = alt.streams.len();
            b.copy(&alt.streams[0], 0, &mut self.x, 0, n * d)?;
            for ((w, stream), back) in self
                .weights
                .altup_out
                .iter()
                .zip(&alt.streams[1..])
                .zip(&mut alt.preds[1..])
            {
                b.matmul(w, stream, n, d, back)?;
                b.match_magnitude(back, &alt.streams[0], n, d, MAGNITUDE_FLOOR)?;
                b.add_in_place(&mut self.x, back, n * d)?;
            }
            b.scale(&mut self.x, n * d, 1.0 / k as f32)?;
        }
        Ok(())
    }

    /// Every token's hidden state after the final norm, for `chunks` (each a
    /// whole input from position 0): an embedding model's last hidden state.
    pub fn hidden_rows(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], ModelError> {
        let (rows, attn) = self.prepare(chunks, Reads::Prompt)?;
        self.embed_rows(rows, None)?;
        self.layers(rows, &attn)?;
        let (d, eps) = (self.config.hidden_size, self.config.rms_norm_eps);
        let (b, norm) = (&self.backend, &self.weights.final_norm);
        match (&mut self.streams, &self.weights.mixer) {
            (Some(s), Some(mixer)) => {
                b.stream_norm(&self.x, s.shape, norm, eps, rows, &mut s.normed)?;
                s.mix(b, mixer, rows, &mut self.xb)?;
            }
            _ => b.rms_norm(&self.x, norm, eps, rows, &mut self.xb)?,
        }
        self.host.hidden.resize(rows * d, 0.0);
        self.backend.download(&self.xb, &mut self.host.hidden)?;
        Ok(&self.host.hidden)
    }

    /// From now on adds rows to the embeddings of every step: those
    /// `write_additions` wrote before it.
    pub(crate) fn add_to_embeddings(&mut self) -> Result<(), ModelError> {
        let values = self.max_tokens * self.config.hidden_size;
        self.added = Some(self.backend.alloc(values)?);
        self.graphs.clear();
        Ok(())
    }

    pub(crate) fn write_additions(&mut self, rows: &[f32]) -> Result<(), ModelError> {
        let added = self.added.as_mut();
        let added =
            added.ok_or_else(|| ModelError::Batch("nothing is added to tokens".to_string()))?;
        Ok(self.backend.write(rows, added)?)
    }

    /// The final hidden states, normed, of a part of a sequence whose
    /// embeddings are `rows`.
    pub(crate) fn encode_rows(
        &mut self,
        chunk: &SeqChunk<'_>,
        rows: &B::Buffer,
    ) -> Result<&B::Buffer, ModelError> {
        let (n, attn) = self.prepare(std::slice::from_ref(chunk), Reads::Text)?;
        let (d, eps) = (self.config.hidden_size, self.config.rms_norm_eps);
        self.backend.copy(rows, 0, &mut self.x, 0, n * d)?;
        self.layers(n, &attn)?;
        let (b, norm) = (&self.backend, &self.weights.final_norm);
        b.rms_norm(&self.x, norm, eps, n, &mut self.xb)?;
        Ok(&self.xb)
    }

    /// Has `tower` read the pictures and sound in prompts from now on.
    pub fn set_tower(&mut self, tower: Tower<B>) -> Result<(), ModelError> {
        if let Some(source) = &mut self.source {
            return source.set_tower(tower); // the prompt is its encoder's
        }
        if self.ranges.capacity() < 2 * self.max_tokens {
            self.ranges = self.backend.alloc_indices(2 * self.max_tokens)?;
        }
        if !tower.deep().is_empty() {
            let values = self.max_tokens * self.config.hidden_size;
            let alloc = |_: &B::Buffer| self.backend.alloc(values);
            self.deep = tower.deep().iter().map(alloc).collect::<Result<_, _>>()?;
            self.nothing = Some(self.backend.upload(&vec![0.0; values])?);
        }
        self.tower = Some(tower);
        Ok(())
    }

    /// What reads the pictures and sound in prompts.
    pub fn tower(&self) -> Option<&Tower<B>> {
        self.tower.as_ref()
    }

    /// How `embed` pools and scales its vectors (last token, unit length by
    /// default).
    pub fn set_embed_spec(&mut self, spec: EmbedSpec) {
        self.embed_spec = spec;
    }

    pub fn embed_spec(&self) -> EmbedSpec {
        self.embed_spec
    }

    /// Runs `chunks` as a step with the reference attention and, at every
    /// attention layer, each of `kernels` on the same inputs; returns how far
    /// each was from the reference (`worst_head`, the worst of all layers).
    pub fn compare_attention(
        &mut self,
        chunks: &[SeqChunk<'_>],
        kernels: &[AttentionKernel],
    ) -> Result<Vec<KernelCheck>, ModelError> {
        let plan = std::mem::replace(
            &mut self.plan,
            AttentionPlan::only(AttentionKernel::Reference),
        );
        let ran = self.compare_step(chunks, kernels);
        self.plan = plan;
        self.comparing = None;
        ran
    }

    fn compare_step(
        &mut self,
        chunks: &[SeqChunk<'_>],
        kernels: &[AttentionKernel],
    ) -> Result<Vec<KernelCheck>, ModelError> {
        let (rows, attn) = self.prepare(chunks, Reads::Text)?;
        if attn.kernel != AttentionKernel::Reference {
            return Err(ModelError::Batch(format!(
                "the reference attention has no room for {rows} rows"
            )));
        }
        let mut step = Vec::with_capacity(kernels.len());
        for &kernel in kernels {
            let p = self.fit_kernel(kernel, rows, self.config.both_ways)?;
            let mut tiles = Vec::new();
            attention_tiles(
                chunks.iter().map(|c| c.tokens.len()),
                tiles_for(&p),
                &mut tiles,
            );
            let mut on_device = self.backend.alloc_indices(tiles.len())?;
            self.backend
                .write_indices(&tiles, rows as u32 + 1, &mut on_device)?;
            step.push((p, on_device));
        }
        self.comparing = Some(Comparison {
            checks: vec![KernelCheck::default(); step.len()],
            kernels: step,
            out: self.backend.alloc(rows * self.config.max_q_dim())?,
            want: Vec::new(),
            got: Vec::new(),
        });
        self.embed_rows(rows, None)?;
        self.layers(rows, &attn)?;
        // A kernel no layer runs (each fell back to the reference) is right.
        Ok(self.comparing.take().map_or_else(Vec::new, |cmp| {
            cmp.checks
                .into_iter()
                .map(|check| KernelCheck {
                    diff: check.diff.or(check.passed().then_some(0.0)),
                    ..check
                })
                .collect()
        }))
    }

    /// The longest window of the layers whose attention slides.
    pub fn attention_window(&self) -> Option<usize> {
        (0..self.config.n_layers)
            .map(|l| self.config.layer_rules(l).window)
            .filter(|&w| w > 0)
            .max()
    }

    /// The attention for a step of `rows` rows (`ranged`: of which some see
    /// later ones within a window): the planned kernel if it can
    /// run this shape within the scratch, else the first of `FALLBACKS` that
    /// can.
    fn fit_kernel(
        &self,
        wanted: AttentionKernel,
        rows: usize,
        ranged: bool,
    ) -> Result<PagedAttention, ModelError> {
        let room = self.scores.len();
        let ranges = |rules| ScoreRules {
            window: 0,
            ranged: true,
            ..rules
        };
        std::iter::once(wanted)
            .chain(FALLBACKS)
            .map(|k| self.attention(k))
            .map(|p| PagedAttention {
                rules: if ranged { ranges(p.rules) } else { p.rules },
                ..p
            })
            .find(|p| p.supported() && p.scratch(rows).is_some_and(|need| need <= room))
            .ok_or_else(|| {
                ModelError::Batch(format!(
                    "no attention kernel fits a step of {rows} rows in {room} scratch values"
                ))
            })
    }

    /// This model's attention shape, run with `kernel`.
    fn attention(&self, kernel: AttentionKernel) -> PagedAttention {
        let c = &self.config;
        PagedAttention {
            n_heads: c.n_heads,
            n_kv_heads: c.n_kv_heads,
            head_dim: c.head_dim,
            page_size: self.cache.page_size(),
            max_pages: self.width,
            kernel,
            kv_dtype: self.precision.kv_cache,
            // Every layer's rules together, so that the kernel can run them all.
            rules: c.score_rules(),
        }
    }

    /// Chooses the attention kernels. A kernel that cannot run this model's
    /// shape is replaced by the reference when a step runs.
    pub fn set_attention_plan(&mut self, plan: AttentionPlan) {
        self.plan = plan;
    }

    pub fn attention_plan(&self) -> AttentionPlan {
        self.plan
    }

    /// The kernels built for each kind of step, of those the backend offers
    /// and that run this model's attention.
    pub fn default_attention_plan(&self) -> AttentionPlan {
        let kernels = BatchLanguageModel::attention_kernels(self);
        AttentionPlan::default_for(&kernels, &self.attention(AttentionKernel::Reference))
    }

    /// One step: each chunk's greedy next token, in order. Only the tokens
    /// cross back to the host.
    pub fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], ModelError> {
        self.step_with(chunks, None)
    }

    /// `step` with some rows' embeddings replaced (another modality's input,
    /// such as audio, in place of its placeholder tokens).
    pub fn step_with(
        &mut self,
        chunks: &[SeqChunk<'_>],
        inject: Option<Injection<'_, B>>,
    ) -> Result<&[u32], ModelError> {
        let n = self.run(chunks, inject)?;
        let vocab = self.config.vocab_size;
        self.backend
            .argmax_rows(&self.logits, vocab, n, &mut self.next)?;
        self.backend
            .read_indices(&self.next, &mut self.host.next[..n])?;
        Ok(&self.host.next[..n])
    }

    /// One step: each chunk's logits, one row of `vocab` each.
    pub fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], ModelError> {
        self.step_logits_with(chunks, None)
    }

    /// `step_logits` with some rows' embeddings replaced, as `step_with`.
    pub fn step_logits_with(
        &mut self,
        chunks: &[SeqChunk<'_>],
        inject: Option<Injection<'_, B>>,
    ) -> Result<&[f32], ModelError> {
        let n = self.run(chunks, inject)?;
        self.download_logits(n)
    }

    /// One step: what `plan` asks of each chunk's logits.
    pub fn step_ranked(
        &mut self,
        chunks: &[SeqChunk<'_>],
        plan: &RankPlan,
        out: &mut Ranked,
    ) -> Result<(), ModelError> {
        let n = self.run(chunks, None)?;
        if plan.asks.len() != n {
            return Err(ModelError::Batch(format!(
                "{} asks of {n}",
                plan.asks.len()
            )));
        }
        self.backend
            .rank_rows(&mut self.logits, self.config.vocab_size, plan, out)?;
        Ok(())
    }

    /// Row `row` of the last step's logits, with any edits made in them.
    pub fn row_logits(&mut self, row: usize) -> Result<&[f32], ModelError> {
        let vocab = self.config.vocab_size;
        let one = match &mut self.one_row {
            Some(one) => one,
            none => none.insert(self.backend.alloc(vocab)?),
        };
        self.backend
            .copy(&self.logits, row * vocab, one, 0, vocab)?;
        self.backend.download(one, &mut self.host.logits[..vocab])?;
        Ok(&self.host.logits[..vocab])
    }

    fn download_logits(&mut self, n: usize) -> Result<&[f32], ModelError> {
        let len = n * self.config.vocab_size;
        self.backend
            .download(&self.logits, &mut self.host.logits[..len])?;
        Ok(&self.host.logits[..len])
    }

    /// Feeds one token of the single sequence and returns its logits.
    /// Positions must come in order from 0.
    pub fn forward(&mut self, token: u32, pos: usize) -> Result<&[f32], ModelError> {
        if pos >= self.max_context {
            return Err(ModelError::ContextFull {
                max: self.max_context,
            });
        }
        if pos != self.solo.len {
            return Err(ModelError::OutOfOrder {
                pos,
                expected: self.solo.len,
            });
        }
        // The pages are borrowed by the step and the step borrows `self`, so
        // they are moved out for the call and put back whatever happens.
        let pages = std::mem::take(&mut self.solo.pages);
        let used = pos / self.cache.page_size() + 1;
        let result = self.run(
            &[SeqChunk {
                tokens: &[token],
                pos,
                pages: &pages[..used],
                near: None,
                slot: 0,
                media: None,
                prompt_len: 0,
                outs: 1,
            }],
            None,
        );
        self.solo.pages = pages;
        let n = result?;
        self.solo.len = pos + 1;
        self.download_logits(n)
    }

    /// The first chunk's hidden state after the final norm in the last step,
    /// copied to the host. Useful to tell a layer bug from an output bug.
    pub fn final_hidden(&self) -> Result<Vec<f32>, ModelError> {
        let mut out = vec![0.0; self.config.hidden_size];
        self.backend.download(&self.last_normed, &mut out)?;
        Ok(out)
    }
}

/// A layout that costs speed or exactness is taken if it holds this many
/// tenths of what the one before it holds.
const FIT_GAIN: usize = 11;

/// The fewest tokens a step is cut to, to make room for a longer context.
const FIT_STEP: usize = 512;

/// `layout` in the ways `fit` allows it to change, the best first: as it is,
/// with an int8 KV cache in place of an f16 one, and then with smaller steps,
/// whose buffers are smaller.
fn layouts_to_fit<B: Backend>(
    b: &B,
    c: &LlamaConfig,
    shape: &Shape,
    layout: KvLayout,
    precision: Precision,
    fit: Fit,
) -> Vec<(KvLayout, Precision)> {
    let context = c.context_limit().min(fit.most.unwrap_or(usize::MAX));
    let layout = KvLayout {
        max_context: context,
        pages: layout.max_batch * context.div_ceil(layout.page_size),
        ..layout
    };
    let mut all = vec![(layout, precision)];
    let head = (shape.head.iter()).filter_map(|h| HeadRoom::of(h).kv_heads);
    let codes = fit.cache
        && precision.kv_cache == Dtype::F16
        && b.dtypes().contains(&Dtype::I8)
        && (shape.kv_heads.iter().copied().chain(head)).all(|(_, dim)| int8_cache_fits(dim));
    let precision = match codes {
        true => Precision {
            kv_cache: Dtype::I8,
            ..precision
        },
        false => precision,
    };
    all.extend(codes.then_some((layout, precision)));
    let steps = std::iter::successors(Some(layout.max_tokens / 2), |n| Some(n / 2));
    let least = FIT_STEP.max(layout.max_batch);
    all.extend(
        steps
            .take_while(|&n| fit.steps && n >= least)
            .map(|max_tokens| {
                (
                    KvLayout {
                        max_tokens,
                        ..layout
                    },
                    precision,
                )
            }),
    );
    all
}

/// The device memory kept free beside the KV cache, for cuBLAS, recorded
/// graphs, the half-precision scratch and fragmentation: a tenth of what is
/// free, and at least 512 MiB.
pub(crate) fn reserve(free: usize) -> usize {
    (free / 10).max(512 << 20)
}

/// The same for a context that is to be as long as can be, whose page tables
/// are counted apart: a sixteenth, and at least 320 MiB. An L4 had 860 MiB
/// left of its memory after a chat that filled the 27B's 127,056 tokens.
fn reserve_to_fit(free: usize) -> usize {
    (free / 16).max(320 << 20)
}

/// KV pages to allocate: as many as asked, or as many as fit in the device's
/// free memory after what is to be `kept` of it, if the backend knows it.
fn pages_that_fit(
    asked: usize,
    page_bytes: usize,
    free: Option<usize>,
    kept: fn(usize) -> usize,
) -> usize {
    match free {
        None => asked,
        Some(free) => asked.min(free.saturating_sub(kept(free)) / page_bytes.max(1)),
    }
}

/// Pages for the layers that attend to everything and for those with a
/// sliding window (`bytes` each) in `room` bytes, if two kinds of page hold
/// longer texts than one. `None` if every page asked for fits in both kinds:
/// then nothing is won, and any start stays cached; or if there is less than
/// `least` for the second kind, what one sequence needs.
///
/// The second kind has enough for a whole batch (`need`) and half as much
/// again for the starts of finished sequences; the first what was asked for,
/// or what is left. Memory that neither needs stays free: Gemma 4 12B with
/// four chats of 128K took 9.4 GB of it for windows that need 1.1.
fn split_pages(
    asked: usize,
    [whole, near]: [usize; 2],
    [least, need]: [usize; 2],
    room: usize,
) -> Option<[usize; 2]> {
    let together = room / (whole + near).max(1);
    if near == 0 || together >= asked {
        return None;
    }
    // At most half the room for more than a batch needs, or for the batch.
    let half = room / 2 / near;
    let kept = (need + need / 2).min(half.max(need)).min(room / near);
    let pages = asked.min((room - kept * near) / whole.max(1));
    if kept < least || pages <= together {
        return None;
    }
    Some([pages, kept.min(asked)])
}

/// Sequences whose recurrent state (`slot_bytes` each) to keep: as many as
/// asked, or as many as fit in half of what is free after the reserve (the
/// KV cache takes the other half), if the backend knows.
fn slots_that_fit(
    asked: usize,
    slot_bytes: usize,
    free: Option<usize>,
    kept: fn(usize) -> usize,
) -> usize {
    match free {
        None => asked,
        Some(free) => asked.min(free.saturating_sub(kept(free)) / 2 / slot_bytes.max(1)),
    }
}

/// Places for snapshots of a sequence's recurrent state: a quarter of the
/// sequences asked for, 8 to 64, in at most an eighth of what is `free` after
/// the running sequences' own.
fn places_that_fit(
    asked: usize,
    slot_bytes: usize,
    free: Option<usize>,
    kept: fn(usize) -> usize,
) -> usize {
    let want = (asked / 4).clamp(8, 64);
    match free {
        None => want,
        Some(free) => want.min(free.saturating_sub(kept(free)) / 8 / slot_bytes.max(1)),
    }
}

/// The most rows a step gives the attention kernels whose scratch holds a
/// value per row and position (reference, grouped, split-KV). A bigger step
/// (a 2,048-token prompt chunk, 256 sequences decoding) runs on a kernel
/// whose scratch does not grow that way; see `Llama::fit_kernel`.
pub const SCRATCH_ROWS: usize = 256;

/// The kernels to try, in order, when the planned one cannot run a step.
const FALLBACKS: [AttentionKernel; 4] = [
    AttentionKernel::Tiled,
    AttentionKernel::BatchDecode,
    AttentionKernel::FlashDecode,
    AttentionKernel::Reference,
];

/// The kernels a layer whose heads the step's kernel cannot run falls back
/// to, in order (Gemma 4's full-attention layers, heads of 512). Of those
/// with tiles only tensor-prefill, for steps split-KV has no room for: it
/// takes the step's, whatever kernel they were written for (`tiles_for`).
const LAYER_FALLBACKS: [AttentionKernel; 6] = [
    AttentionKernel::BatchDecode,
    AttentionKernel::FlashDecode,
    AttentionKernel::SplitKv,
    AttentionKernel::TensorPrefill,
    AttentionKernel::Grouped,
    AttentionKernel::Reference,
];

/// Rows per tile in a step that runs `p`: its own, or tensor-prefill's for a
/// layer that falls back to it.
fn tiles_for(p: &PagedAttention) -> usize {
    match p.kernel.takes_tiles() {
        true => p.tile_rows(),
        false => TENSOR_PREFILL_ROWS,
    }
}

/// The entries a row of a step's page tables gets, of at most `max`: room for
/// its longest sequence, in powers of two so that few recorded graphs do for
/// a growing one. A server for texts of 128K tokens would otherwise send
/// 8,192 entries a row, and start kernels for as many, whatever it is asked.
fn table_width(pages: impl Iterator<Item = usize>, max: usize) -> usize {
    let longest = pages.max().unwrap_or(1);
    longest.next_power_of_two().max(64).min(max)
}

/// The kernels whose scratch does not grow with a step's rows.
const ROW_FREE: [AttentionKernel; 5] = [
    AttentionKernel::Tiled,
    AttentionKernel::BatchDecode,
    AttentionKernel::FlashDecode,
    AttentionKernel::TensorDecode,
    AttentionKernel::TensorPrefill,
];

/// Layer `l`'s attention in a step of `rows` rows that runs `step`: its own
/// heads and window, on the step's kernel if that runs them within `room`
/// scratch values, else on the first of `LAYER_FALLBACKS` that does.
fn fit_layer(
    c: &LlamaConfig,
    step: &PagedAttention,
    l: usize,
    rows: usize,
    room: usize,
) -> Result<PagedAttention, ModelError> {
    let mut rules = c.layer_rules(l);
    if step.rules.ranged && rules.window > 0 {
        (rules.window, rules.ranged) = (0, true); // the step's ranges hold it
    }
    let shape = |kernel| PagedAttention {
        n_kv_heads: c.kv_heads_of(l),
        head_dim: c.head_dim_of(l),
        rules,
        kernel,
        ..*step
    };
    std::iter::once(step.kernel)
        .chain(LAYER_FALLBACKS)
        .map(shape)
        .find(|p| p.supported() && p.scratch(rows).is_some_and(|need| need <= room))
        .ok_or_else(|| {
            ModelError::Batch(format!(
                "no attention kernel runs layer {l} in a step of {rows} rows within {room} scratch values"
            ))
        })
}

/// The kernels for attention to picked blocks, whose rows share no pages and
/// so go in no tiles: the best first, the leanest but one last.
const PICKED_KERNELS: [AttentionKernel; 5] = [
    AttentionKernel::TensorDecode,
    AttentionKernel::BatchDecode,
    AttentionKernel::FlashDecode,
    AttentionKernel::SplitKv,
    AttentionKernel::Reference,
];

/// Attention to the blocks `index` picks on each kernel that runs it.
fn picked_shapes(
    c: &LlamaConfig,
    index: &BlockIndex,
    kv_dtype: Dtype,
    page_size: usize,
) -> impl Iterator<Item = PagedAttention> {
    let p = PagedAttention {
        n_heads: c.n_heads,
        n_kv_heads: c.n_kv_heads,
        head_dim: c.head_dim,
        page_size,
        max_pages: 1,
        kernel: AttentionKernel::Reference,
        kv_dtype,
        rules: c.score_rules(),
    };
    let p = index.over_picks(&p);
    (PICKED_KERNELS.into_iter())
        .map(move |kernel| PagedAttention { kernel, ..p })
        .filter(PagedAttention::supported)
}

/// The same for a step of `rows` rows whose attention is `step`, on kernel
/// `own` if that runs it within `room` scratch values, or another.
fn fit_picked(
    c: &LlamaConfig,
    index: &BlockIndex,
    step: &PagedAttention,
    own: AttentionKernel,
    rows: usize,
    room: usize,
) -> Result<PagedAttention, ModelError> {
    let all = || picked_shapes(c, index, step.kv_dtype, step.page_size);
    all()
        .filter(|p| p.kernel == own)
        .chain(all())
        .find(|p| p.scratch(rows).is_some_and(|need| need <= room))
        .ok_or_else(|| {
            ModelError::Batch(format!(
                "no attention kernel sees picked blocks in {rows} rows within {room} scratch values"
            ))
        })
}

/// Whether some attention layer has only kernels whose scratch grows with
/// the rows, so that steps must stay within `SCRATCH_ROWS` rows.
fn row_limited(c: &LlamaConfig, page_size: usize, max_pages: usize, kv_dtype: Dtype) -> bool {
    (0..c.n_layers)
        .filter(|&l| c.layer_kinds.get(l) == Some(&LayerKind::Attention))
        .any(|l| {
            !ROW_FREE.into_iter().any(|kernel| {
                PagedAttention {
                    n_heads: c.n_heads,
                    n_kv_heads: c.kv_heads_of(l),
                    head_dim: c.head_dim_of(l),
                    page_size,
                    max_pages,
                    kernel,
                    kv_dtype,
                    rules: c.layer_rules(l),
                }
                .supported()
            })
        })
}

/// Gemma 4's per-layer inputs on the device: each layer's rows of the
/// projection (times hidden^-1/2), the norm (times 2^-1/2) and the token
/// tables (times √dim · 2^-1/2), the tables kept on the host when they and
/// a margin do not fit in what is free.
fn upload_ple<B: Backend>(
    b: &B,
    p: &PleWeights,
    c: &LlamaConfig,
    dim: usize,
    wd: Dtype,
) -> Result<DevicePle<B::Buffer>, ModelError> {
    let d = c.hidden_size;
    let proj_scale = 1.0 / (d as f32).sqrt();
    let projections = p
        .projection
        .chunks_exact(dim * d)
        .map(|rows| {
            let scaled: Vec<f32> = rows.iter().map(|v| v * proj_scale).collect();
            b.upload_as(&scaled, wd)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let Some(all) = &p.tables else {
        return Ok(DevicePle {
            projections,
            norm: b.upload(&p.norm)?,
            tables: PleStore::None,
        });
    };
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let norm: Vec<f32> = p.norm.iter().map(|v| v * half).collect();
    let table_scale = (dim as f32).sqrt() * half;
    // Looked up a row at a time: f32, or f16 with f16 or int8 weights.
    let td = table_dtype(wd);
    let bytes = all.values() * td.bytes();
    let fits = match std::env::var(PLE_ON_HOST).as_deref() {
        Ok("1") => false,
        Ok("0") => true,
        _ => b
            .free_memory()
            .is_none_or(|free| bytes + PLE_MARGIN <= free),
    };
    let tables = if fits {
        let uploaded = (all.layers.iter()).map(|t| b.upload_as(&t.to_f32(table_scale), td));
        PleStore::Device(uploaded.collect::<Result<Vec<_>, _>>()?)
    } else {
        PleStore::Host(Arc::clone(all))
    };
    Ok(DevicePle {
        projections,
        norm: b.upload(&norm)?,
        tables,
    })
}

/// Gemma 3n's floor on a stream's mean square when its magnitude is matched
/// (transformers' `clamp(min=1e-5)`).
const MAGNITUDE_FLOOR: f32 = 1e-5;

/// The standard normal distribution's quantile at `p` (0 < p < 1): Peter
/// Acklam's rational approximation, relative error below 1.2e-9 (Gemma 3n's
/// activation sparsity of 0.95 cuts at 1.6448536).
fn normal_quantile(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.38357751867269e2,
        -3.066479806614716e1,
        2.506628277459239,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416,
    ];
    let tail = |q: f64| {
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    if p < 0.02425 {
        tail((-2.0 * p.ln()).sqrt())
    } else if p > 1.0 - 0.02425 {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    }
}

/// `net` with its recurrent matrices in f16 unless the weights are f32.
fn stored_as(net: DeltaNet, weights: Dtype) -> DeltaNet {
    DeltaNet {
        half_state: weights != Dtype::F32,
        ..net
    }
}

/// Whether an embedding table of `bytes` that only looks tokens up goes to
/// the host's memory: when it would take more than a quarter of what the
/// other weights leave `free` on the device (Qwen3.6 27B's 2.5 GB beside
/// 19 GB of NVFP4 on a 24 GB card), which is the KV cache's. A step reads a
/// row a token, 10 KB of 27B's.
fn table_on_host(bytes: usize, free: Option<usize>) -> bool {
    match std::env::var(TABLE_ON_HOST).as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => free.is_some_and(|free| 4 * bytes > free),
    }
}

/// Whether a quantized table of `bytes` on the device, which only looks tokens
/// up, leaves too little `free` for the KV cache: more than a sixteenth of
/// that. Then the table goes to the host's memory as f16, as llama.cpp keeps
/// it there (0.7 GB of a 27B's Q4_K_M).
fn crowds(bytes: usize, free: Option<usize>) -> bool {
    match std::env::var(TABLE_ON_HOST).as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => free.is_some_and(|free| 16 * bytes > free),
    }
}

/// Set to 1 or 0 to keep an embedding table that only looks tokens up in the
/// host's memory or on the device, whatever is free.
pub const TABLE_ON_HOST: &str = "ATTUNELLM_TABLE_ON_HOST";

/// What Gemma 4's per-layer token tables leave free on the device for the
/// KV cache and scratch when they go there.
const PLE_MARGIN: usize = 3 << 30;

/// Set to 1 to keep Gemma 4's per-layer token tables on the host whatever
/// fits, or 0 to put them on the device; otherwise they go where they fit.
pub const PLE_ON_HOST: &str = "ATTUNELLM_PLE_ON_HOST";

/// The longest sequences the kernels whose scratch grows with rows and
/// positions have room for in a step of `SCRATCH_ROWS`, where other kernels
/// can run longer ones: at 128K tokens they would take gigabytes.
const SCRATCH_TOKENS: usize = 8192;

/// What the attention's scratch must have room for.
#[derive(Clone, Copy)]
struct ScratchRoom {
    page_size: usize,
    max_pages: usize,
    /// The most tokens and sequences in a step.
    rows: usize,
    batch: usize,
    /// See `row_limited`: no other kernel runs every layer.
    limited: bool,
    kv_dtype: Dtype,
}

/// Scratch values for steps of up to `rows` rows: every kernel's need, with
/// the row-hungry ones counted for at most `SCRATCH_ROWS` rows and
/// `SCRATCH_TOKENS` positions. But if no other decodes for some heads
/// (Gemma 4's of 512), split-KV has room for a whole batch of the longest.
fn attention_scratch(c: &LlamaConfig, room: ScratchRoom) -> usize {
    let heads = [
        (c.n_kv_heads, c.head_dim),
        (
            c.global_kv_heads.unwrap_or(c.n_kv_heads),
            c.global_head_dim.unwrap_or(c.head_dim),
        ),
    ];
    scratch_of(c.n_heads, &heads, room)
}

/// The same for query heads and the kinds of key and value heads they read.
fn scratch_of(n_heads: usize, heads: &[(usize, usize)], room: ScratchRoom) -> usize {
    use AttentionKernel::{BatchDecode, FlashDecode, Grouped, Reference, SplitKv, TensorDecode};
    let rows = room.rows;
    AttentionKernel::ALL
        .into_iter()
        .flat_map(|kernel| heads.iter().map(move |&h| (kernel, h)))
        .filter_map(|(kernel, (n_kv_heads, head_dim))| {
            let p = |kernel, max_pages| PagedAttention {
                n_heads,
                n_kv_heads,
                head_dim,
                page_size: room.page_size,
                max_pages,
                kernel,
                kv_dtype: room.kv_dtype,
                rules: Default::default(),
            };
            let whole = p(kernel, room.max_pages);
            if !matches!(kernel, Reference | Grouped | SplitKv) {
                return whole.scratch(rows);
            }
            if room.limited {
                return whole.scratch(rows.min(SCRATCH_ROWS));
            }
            // Split-KV decodes; the others are compared with, prompts too.
            let some = if kernel == SplitKv { room.batch } else { rows };
            let some = some.min(SCRATCH_ROWS);
            let short = room.max_pages.min(SCRATCH_TOKENS / room.page_size);
            let need = p(kernel, short).scratch(some)?;
            let decodes = |k| p(k, room.max_pages).supported();
            let alone = ![BatchDecode, FlashDecode, TensorDecode]
                .into_iter()
                .any(decodes);
            let last = if decodes(SplitKv) { SplitKv } else { Reference };
            if alone && kernel == last {
                return Some(need.max(whole.scratch(room.batch)?));
            }
            Some(need)
        })
        .max()
        .unwrap_or(0)
}

impl<B: Backend> LanguageModel for Llama<B> {
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn max_context(&self) -> usize {
        self.max_context
    }

    fn reset(&mut self) {
        self.solo.len = 0;
    }

    fn forward(&mut self, token: u32, pos: usize) -> Result<&[f32], GenerateError> {
        Ok(Llama::forward(self, token, pos)?)
    }
}

/// A decoder as an embedding model (Qwen3-Embedding, gte-Qwen2): each
/// input runs whole from position 0, in a slot and pages of its own.
impl<B: Backend> EmbeddingModel for Llama<B> {
    fn dim(&self) -> usize {
        self.config.hidden_size
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    fn max_context(&self) -> usize {
        self.max_context
    }

    fn embed(&mut self, inputs: &[&[u32]]) -> Result<&[f32], GenerateError> {
        let ps = self.cache.page_size();
        let mut pages = Vec::with_capacity(inputs.len());
        let mut next = 0u32;
        for input in inputs {
            let n = input.len().div_ceil(ps) as u32;
            pages.push((next..next + n).collect::<Vec<u32>>());
            next += n;
        }
        if next as usize > self.cache.pages() {
            return Err(GenerateError::Model(format!(
                "{} KV pages for one call, the cache has {}",
                next,
                self.cache.pages()
            )));
        }
        let chunks: Vec<SeqChunk<'_>> = inputs
            .iter()
            .zip(&pages)
            .enumerate()
            .map(|(slot, (tokens, pages))| SeqChunk {
                tokens,
                pos: 0,
                pages,
                near: None,
                slot,
                media: None,
                prompt_len: 0,
                outs: 1,
            })
            .collect();
        self.hidden_rows(&chunks)?;
        let d = self.config.hidden_size;
        let spec = self.embed_spec;
        let h = &mut self.host;
        h.embedded.resize(inputs.len() * d, 0.0);
        let mut first = 0;
        for (input, out) in inputs.iter().zip(h.embedded.chunks_exact_mut(d)) {
            pool(
                &h.hidden[first * d..(first + input.len()) * d],
                d,
                spec,
                out,
            );
            first += input.len();
        }
        Ok(&self.host.embedded)
    }
}

impl<B: Backend> BatchLanguageModel for Llama<B> {
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn page_size(&self) -> usize {
        self.cache.page_size()
    }

    fn total_pages(&self) -> usize {
        let pages = self.cache.pages();
        self.blocks.as_ref().map_or(pages, |b| b.for_texts(false))
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    fn max_context(&self) -> usize {
        // The token an answer begins after is not the caller's.
        self.max_context - usize::from(self.source.is_some())
    }

    fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], GenerateError> {
        Ok(Llama::step(self, chunks)?)
    }

    fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], GenerateError> {
        Ok(Llama::step_logits(self, chunks)?)
    }

    fn step_ranked(
        &mut self,
        chunks: &[SeqChunk<'_>],
        plan: &RankPlan,
        out: &mut Ranked,
    ) -> Result<bool, GenerateError> {
        Llama::step_ranked(self, chunks, plan, out)?;
        Ok(true)
    }

    fn row_logits(&mut self, row: usize) -> Result<&[f32], GenerateError> {
        Ok(Llama::row_logits(self, row)?)
    }

    fn recurrent(&self) -> bool {
        self.config.recurrent()
    }

    fn starts_answer(&self) -> Option<u32> {
        self.config.source.as_ref().map(|s| s.start)
    }

    fn checks_drafts(&self) -> bool {
        !self.config.recurrent() && self.source.is_none()
    }

    fn has_head(&self) -> bool {
        Llama::has_head(self)
    }

    fn draft_ahead(
        &mut self,
        asks: &[HeadAsk<'_>],
        out: &mut Vec<u32>,
    ) -> Result<(), GenerateError> {
        Ok(self.draft(asks, out)?)
    }

    fn copies_pages(&self) -> bool {
        !self.config.recurrent()
    }

    fn state_places(&self) -> usize {
        self.state_places
    }

    fn copy_states(&mut self, pairs: &[(usize, usize)]) -> Result<(), GenerateError> {
        let slots = self.max_batch + self.state_places;
        for &(from, to) in pairs {
            if from >= slots || to >= slots {
                return Err(ModelError::Batch(format!(
                    "a state copied from {from} to {to}, of {slots}"
                ))
                .into());
            }
            for (c, n) in self.host.contexts.iter_mut().zip(&self.config.ngrams) {
                let n = n.context();
                c.copy_within(from * n..(from + 1) * n, to * n);
            }
            let states = self.conv_states.iter_mut().chain(&mut self.rec_states);
            let states = states
                .chain(&mut self.block_sums)
                .chain(&mut self.ngram_states);
            for state in states {
                let len = state.len() / slots;
                self.backend
                    .copy_within(state, from * len, to * len, len)
                    .map_err(ModelError::from)?;
            }
        }
        Ok(())
    }

    fn host_pages(&self) -> usize {
        self.cache.host_pages()
    }

    fn move_pages(&mut self, moves: &[PageMove]) -> Result<(), GenerateError> {
        for &m in moves {
            self.cache
                .move_page(&self.backend, m)
                .map_err(ModelError::from)?;
        }
        Ok(())
    }

    fn near_pages(&self) -> Option<NearLayout> {
        self.near_for_texts()
    }

    fn writes_blocks(&self) -> bool {
        self.blocks.is_some()
    }

    fn step_blocks(
        &mut self,
        chunks: &[SeqChunk<'_>],
        asks: &[Option<BlockAsk>],
        out: &mut Vec<Vec<u32>>,
    ) -> Result<(), GenerateError> {
        Ok(Llama::step_blocks(self, chunks, asks, out)?)
    }

    fn copy_near_pages(&mut self, pairs: &[(u32, u32)]) -> Result<(), GenerateError> {
        for &(from, to) in pairs {
            self.cache
                .copy_near_page(&self.backend, from, to)
                .map_err(ModelError::from)?;
        }
        Ok(())
    }

    fn copy_pages(&mut self, pairs: &[(u32, u32)]) -> Result<(), GenerateError> {
        for &(from, to) in pairs {
            self.cache
                .copy_page(&self.backend, from, to)
                .map_err(ModelError::from)?;
        }
        Ok(())
    }

    /// The backend's kernels that can run this model's attention (with its
    /// windows, soft-cap and scale), so that the tuner only picks those.
    fn attention_kernels(&self) -> Vec<AttentionKernel> {
        self.backend
            .attention_kernels()
            .into_iter()
            .filter(|&k| self.attention(k).supported())
            .collect()
    }

    fn set_attention_plan(&mut self, plan: AttentionPlan) {
        Llama::set_attention_plan(self, plan);
    }

    fn attention_plan(&self) -> AttentionPlan {
        self.plan
    }

    fn default_attention_plan(&self) -> AttentionPlan {
        Llama::default_attention_plan(self)
    }

    fn attention_window(&self) -> Option<usize> {
        Llama::attention_window(self)
    }

    fn compare_attention(
        &mut self,
        chunks: &[SeqChunk<'_>],
        kernels: &[AttentionKernel],
    ) -> Result<Option<Vec<KernelCheck>>, GenerateError> {
        Ok(Some(Llama::compare_attention(self, chunks, kernels)?))
    }

    fn precision(&self) -> Precision {
        self.precision
    }

    fn set_graphs(&mut self, on: bool) {
        Llama::set_graphs(self, on);
    }

    fn graphs_enabled(&self) -> bool {
        self.use_graphs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_leaves_a_device_it_would_crowd() {
        let gb = 1_000_000_000;
        assert!(table_on_host(5 * gb / 2, Some(5 * gb)));
        assert!(!table_on_host(gb, Some(18 * gb)));
        assert!(!table_on_host(5 * gb / 2, None)); // the CPU's memory is the host's
        // A 27B's Q4_K table, 0.7 GB: beside 6 GB for the cache, or 30.
        assert!(crowds(7 * gb / 10, Some(6 * gb)));
        assert!(!crowds(7 * gb / 10, Some(30 * gb)));
        assert!(!crowds(7 * gb / 10, None));
    }

    #[test]
    fn normal_quantiles() {
        // scipy.stats.norm.ppf: 0.95, 0.5, 0.01.
        assert!((normal_quantile(0.95) - 1.644_853_626_951_472).abs() < 1e-8);
        assert!(normal_quantile(0.5).abs() < 1e-12);
        assert!((normal_quantile(0.01) + 2.326_347_874_040_841).abs() < 1e-8);
    }

    /// A 30B mixture on a 16 GB card: 48 layers of 128 experts, 3 MB each.
    #[test]
    fn experts_share_the_memory_that_is_left() {
        let gib = 1usize << 30;
        let layer = 128 * (3 << 20);
        let load = |mut free: usize| -> Vec<usize> {
            (0..48)
                .map(|done| {
                    let slots = expert_slots(Some(free), layer, 128, 48 - done);
                    free -= slots * (3 << 20);
                    slots
                })
                .collect()
        };
        let slots = load(12 * gib);
        assert!(slots.iter().all(|&s| (80..=82).contains(&s)), "{slots:?}");
        // All of them, with the margin to spare, or without a GPU's limit.
        assert_eq!(load(48 * layer + EXPERT_MARGIN), [128; 48]);
        assert_eq!(expert_slots(None, layer, 128, 48), 128);
        // Never none.
        assert_eq!(expert_slots(Some(gib / 4), layer, 128, 48), 1);
    }

    #[test]
    fn experts_leave_the_cache_room() {
        let gib = 1usize << 30;
        // They fit: the cache has the rest.
        assert_eq!(kv_room(12 * gib, 4 * gib, gib / 4), 8 * gib);
        // They do not: a sequence and the margin, or an eighth.
        assert_eq!(
            kv_room(12 * gib, 18 * gib, 2 * gib),
            2 * gib + EXPERT_MARGIN
        );
        assert_eq!(kv_room(12 * gib, 18 * gib, gib / 8), 12 * gib / 8);
        // Never more than half for one long sequence.
        assert_eq!(kv_room(12 * gib, 18 * gib, 20 * gib), 6 * gib);
    }

    #[test]
    fn the_cache_takes_what_is_asked_or_what_fits() {
        let gib = 1usize << 30;
        assert_eq!(pages_that_fit(100, 1 << 20, None, reserve), 100);
        // 8 GiB free: 0.8 GiB kept, 7.2 GiB for pages of 1 MiB.
        assert_eq!(
            pages_that_fit(100_000, 1 << 20, Some(8 * gib), reserve),
            (8 * gib - 8 * gib / 10) >> 20
        );
        assert_eq!(pages_that_fit(100, 1 << 20, Some(8 * gib), reserve), 100);
        // 600 MiB free: 512 MiB kept.
        assert_eq!(pages_that_fit(1000, 1 << 20, Some(600 << 20), reserve), 88);
        assert_eq!(pages_that_fit(1000, 1 << 20, Some(100 << 20), reserve), 0);
    }

    #[test]
    fn tables_are_as_wide_as_a_step_needs() {
        let width = |pages: &[usize], max| table_width(pages.iter().copied(), max);
        assert_eq!(width(&[1, 3], 8192), 64);
        assert_eq!(width(&[65, 3], 8192), 128);
        assert_eq!(width(&[128], 8192), 128);
        assert_eq!(width(&[5000], 6000), 6000);
        assert_eq!(width(&[1], 16), 16);
    }

    #[test]
    fn scratch_stays_small_for_long_contexts() {
        // Gemma 4 12B's heads, 4 sequences of up to 128K tokens.
        let heads = [(8, 256), (1, 512)];
        let room = |tokens: usize, batch| ScratchRoom {
            page_size: 16,
            max_pages: tokens / 16,
            rows: 256,
            batch,
            limited: false,
            kv_dtype: Dtype::I8,
        };
        let long = scratch_of(16, &heads, room(131_072, 4));
        assert!(long < 40 << 20, "{long} values");
        // Its layers of heads of 512 decode, a whole batch of the longest.
        let split = PagedAttention {
            n_heads: 16,
            n_kv_heads: 1,
            head_dim: 512,
            page_size: 16,
            max_pages: 8192,
            kernel: AttentionKernel::SplitKv,
            kv_dtype: Dtype::I8,
            rules: Default::default(),
        };
        assert!(split.supported() && long >= split.scratch(4).unwrap());
        // As before for contexts up to 8K.
        let reference = 256 * 16 * 8192;
        assert!(scratch_of(16, &heads, room(8192, 4)) >= reference);
    }

    #[test]
    fn two_kinds_of_page_hold_longer_texts_than_one() {
        // Gemma 4 12B in f16 with pages of 16: 256 KiB for its 8 full layers,
        // 5 MiB for the 40 that slide, over 1,024 tokens.
        let bytes = [256 << 10, 5 << 20];
        let shape = NearLayout {
            pages: 0,
            window: 1024,
        };
        let split = |batch: usize, context: usize, gib: usize| {
            let needs = [1, batch].map(|n| shape.for_batch(n, 256, 16));
            split_pages(batch * context / 16, bytes, needs, gib << 30)
        };
        // 4 of 128K tokens in 13 GiB, where one kind held 40K tokens in all.
        let [pages, near] = split(4, 131_072, 13).unwrap();
        assert_eq!(pages, 4 * 8192);
        assert!((13 << 30) >= pages * bytes[0] + near * bytes[1]);
        assert!(near > shape.for_batch(4, 256, 16), "{near}");
        // Less room: shorter texts, still enough for four windows.
        let [pages, near] = split(4, 131_072, 6).unwrap();
        assert!(pages > 3 * 4096 && pages < 4 * 8192, "{pages}");
        assert!(near >= shape.for_batch(4, 256, 16), "{near}");
        // Everything fits, or not even one window does.
        assert_eq!(split(4, 2048, 13), None);
        assert_eq!(split_pages(1000, bytes, [82, 300], 80 * (5 << 20)), None);
    }

    #[test]
    fn recurrent_state_takes_at_most_half_of_what_is_left() {
        let gib = 1usize << 30;
        assert_eq!(slots_that_fit(256, 48 << 20, None, reserve), 256);
        // 10 GiB free: 1 GiB kept, 4.5 GiB for states of 48 MiB.
        assert_eq!(slots_that_fit(256, 48 << 20, Some(10 * gib), reserve), 96);
        assert_eq!(slots_that_fit(8, 48 << 20, Some(10 * gib), reserve), 8);
        assert_eq!(slots_that_fit(8, 1 << 30, Some(gib), reserve), 0);
    }
}
