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

use std::collections::HashMap;

use attunellm_core::{
    AttentionKernel, AttentionPlan, Backend, BatchLanguageModel, DeltaNet, DeviceBuffer, Dtype,
    EmbedSpec, EmbeddingModel, GenerateError, LanguageModel, PagedAttention, Pooling, Precision,
    QkvLayout, QkvPrep, SPAN, SeqChunk, WeightSource, attention_tiles, pool,
};
use attunellm_quant::DequantRegistry;

use crate::cache::{KvLayout, PagedKvCache};
use crate::config::{LlamaConfig, MlpActivation};
use crate::error::ModelError;
use crate::matrix::{table_dtype, upload_matrix};
use crate::weights::{LlamaWeightSet, LlamaWeights, Mixer};

/// One layer on the device, with the matrices one step reads together
/// stacked: gate and up in one.
struct DeviceLayer<T> {
    attn_norm: T,
    mixer: DeviceMixer<T>,
    /// Gemma's norms on the mixer's and the feed-forward's outputs.
    post_attn_norm: Option<T>,
    mlp_norm: T,
    w_gate_up: T,
    w_down: T,
    post_mlp_norm: Option<T>,
}

/// A layer's token mixer on the device.
enum DeviceMixer<T> {
    /// Softmax attention: Q, K and V in one matrix (`QkvLayout` rows).
    Attention {
        /// The KV cache layer it writes and reads.
        cache_layer: usize,
        wqkv: T,
        wo: T,
        /// Qwen2's q, k and v biases, stacked like `wqkv`'s rows.
        bqkv: Option<T>,
        /// Qwen3's QK-norm weights.
        q_norm: Option<T>,
        k_norm: Option<T>,
        /// Qwen3.5's output gate projection.
        w_out_gate: Option<T>,
    },
    /// A Gated DeltaNet: its input projections stacked into one matrix
    /// (`DeltaNet::in_width` rows: q, k and v, z, b, a).
    Linear {
        /// Its state buffers among the linear layers'.
        state: usize,
        w_in: T,
        conv: T,
        a_log: T,
        dt_bias: T,
        norm: T,
        w_out: T,
    },
}

/// Scratch for the Gated DeltaNet layers, one row per token.
struct LinearScratch<T> {
    /// The stacked input projections.
    input: T,
    /// The convolution's output: q, k and v.
    conv: T,
    /// The delta rule's output, then its gated norm.
    core: T,
    normed: T,
}

/// The weights as a step uses them.
struct DeviceWeights<T> {
    embed: T,
    layers: Vec<DeviceLayer<T>>,
    final_norm: T,
    /// The output layer; `None` when it is the embedding table itself (tied,
    /// and stored as `f32` like the table).
    output: Option<T>,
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
type GraphKey = (usize, AttentionKernel);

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
struct HostSteps {
    ids: Vec<u32>,
    positions: Vec<u32>,
    slots: Vec<u32>,
    table: Vec<u32>,
    lens: Vec<u32>,
    last_rows: Vec<u32>,
    tiles: Vec<u32>,
    spans: Vec<u32>,
    /// Every row's final hidden state, and the pooled vectors (embeddings).
    hidden: Vec<f32>,
    embedded: Vec<f32>,
    /// Which state slots this step's chunks use (recurrent models).
    slot_used: Vec<bool>,
    next: Vec<u32>,
    logits: Vec<f32>,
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
    config: LlamaConfig,
    precision: Precision,
    weights: DeviceWeights<B::Buffer>,
    cache: PagedKvCache<B>,
    max_batch: usize,
    max_tokens: usize,
    max_context: usize,
    max_pages: usize,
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
    /// Per linear layer, every slot's convolution state and recurrent state.
    conv_states: Vec<B::Buffer>,
    rec_states: Vec<B::Buffer>,
    // ...and one row per chunk, for its last token.
    last: B::Buffer,
    last_normed: B::Buffer,
    logits: B::Buffer,
    // One step's indices on the backend.
    ids: B::Indices,
    positions: B::Indices,
    slots: B::Indices,
    table: B::Indices,
    lens: B::Indices,
    last_rows: B::Indices,
    /// (first row, rows) pairs for the tiled attention kernel.
    tiles: B::Indices,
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
    /// How `embed` turns hidden states into a vector.
    embed_spec: EmbedSpec,
    graphs: HashMap<GraphKey, Recording<B::Graph>>,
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
        if precision.kv_cache == Dtype::I8 {
            return Err(ModelError::Unsupported(
                "an int8 KV cache: int8 is for weights only".to_string(),
            ));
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
        let max_context = layout
            .max_context
            .min(config.context_limit())
            .min(layout.pages * layout.page_size);
        let max_pages = max_context.div_ceil(layout.page_size);
        let c = &config;
        let b = &backend;
        let (n, rows) = (layout.max_batch, layout.max_tokens);
        let wd = precision.weights;
        let mut layers = Vec::with_capacity(weights.layer_count());
        let (mut n_attention, mut n_linear) = (0, 0);
        for i in 0..weights.layer_count() {
            let l = weights.layer(i)?;
            let mixer = match &l.mixer {
                Mixer::Attention(a) => {
                    n_attention += 1;
                    DeviceMixer::Attention {
                        cache_layer: n_attention - 1,
                        wqkv: upload_matrix(b, &[&a.wq, &a.wk, &a.wv], wd)?,
                        wo: upload_matrix(b, &[&a.wo], wd)?,
                        bqkv: match (&a.bq, &a.bk, &a.bv) {
                            (Some(q), Some(k), Some(v)) => Some(b.upload(&stack(&[q, k, v]))?),
                            _ => None,
                        },
                        q_norm: a.q_norm.as_ref().map(|w| b.upload(w)).transpose()?,
                        k_norm: a.k_norm.as_ref().map(|w| b.upload(w)).transpose()?,
                        w_out_gate: a
                            .w_out_gate
                            .as_ref()
                            .map(|w| upload_matrix(b, &[w], wd))
                            .transpose()?,
                    }
                }
                Mixer::Linear(w) => {
                    n_linear += 1;
                    DeviceMixer::Linear {
                        state: n_linear - 1,
                        w_in: upload_matrix(b, &[&w.w_qkv, &w.w_z, &w.w_b, &w.w_a], wd)?,
                        conv: b.upload(&w.conv)?,
                        a_log: b.upload(&w.a_log)?,
                        dt_bias: b.upload(&w.dt_bias)?,
                        norm: b.upload(&w.norm)?,
                        w_out: upload_matrix(b, &[&w.w_out], wd)?,
                    }
                }
            };
            layers.push(DeviceLayer {
                attn_norm: b.upload(&l.attn_norm)?,
                mixer,
                post_attn_norm: l.post_attn_norm.as_ref().map(|w| b.upload(w)).transpose()?,
                mlp_norm: b.upload(&l.mlp_norm)?,
                w_gate_up: upload_matrix(b, &[&l.w_gate, &l.w_up], wd)?,
                w_down: upload_matrix(b, &[&l.w_down], wd)?,
                post_mlp_norm: l.post_mlp_norm.as_ref().map(|w| b.upload(w)).transpose()?,
            });
        }
        let net = match (c.delta_net, n_linear) {
            (_, 0) => None,
            (Some(net), _) => Some(net),
            (None, _) => {
                return Err(ModelError::Config(
                    "linear layers without a Gated DeltaNet shape".to_string(),
                ));
            }
        };
        // A tied output layer reads the whole table every step, so with f16
        // or int8 weights it gets a copy stored so. The table, read a row per
        // token, is stored f16 then (an 8B model's is 2.5 GB in f32).
        // Gemma scales the table when it looks tokens up, not when the tied
        // output layer reads it: the two then differ.
        let output = match weights.lm_head()? {
            Some(head) => Some(upload_matrix(b, &[&head], wd)?),
            None if wd != Dtype::F32 || c.embed_scale.is_some() => {
                Some(b.upload_as(&weights.embed()?, wd)?)
            }
            None => None,
        };
        let embed = {
            let table = weights.embed()?;
            let scaled = c
                .embed_scale
                .map(|scale| table.iter().map(|v| v * scale).collect::<Vec<f32>>());
            let table: &[f32] = scaled.as_deref().unwrap_or(&table);
            b.upload_as(table, table_dtype(wd))?
        };
        let weights = DeviceWeights {
            embed,
            layers,
            final_norm: b.upload(&weights.final_norm()?)?,
            output,
        };
        let x = b.alloc(rows * c.hidden_size)?;
        let xb = b.alloc(rows * c.hidden_size)?;
        let qkv = b.alloc(rows * (c.q_dim() + 2 * c.kv_dim()))?;
        let q = b.alloc(rows * c.q_dim())?;
        let att = b.alloc(rows * c.q_dim())?;
        let scores = b.alloc(attention_scratch(
            &config,
            layout.page_size,
            max_pages,
            rows,
        ))?;
        let gate_up = b.alloc(rows * 2 * c.intermediate_size)?;
        let ffn = b.alloc(rows * c.intermediate_size)?;
        let proj = b.alloc(rows * c.hidden_size)?;
        let post = if c.sandwich_norms {
            Some(b.alloc(rows * c.hidden_size)?)
        } else {
            None
        };
        let last = b.alloc(n * c.hidden_size)?;
        let last_normed = b.alloc(n * c.hidden_size)?;
        let logits = b.alloc(n * c.vocab_size)?;
        let gate = if c.attn_output_gate {
            Some(b.alloc(rows * c.q_dim())?)
        } else {
            None
        };
        let inv_freq = match &c.yarn {
            Some(y) => Some(b.upload(&y.inv_freq(c.rope_theta, c.rotary_dim))?),
            None => None,
        };
        let linear = match net {
            Some(net) => Some(LinearScratch {
                input: b.alloc(rows * net.in_width())?,
                conv: b.alloc(rows * net.conv_dim())?,
                core: b.alloc(rows * net.value_dim())?,
                normed: b.alloc(rows * net.value_dim())?,
            }),
            None => None,
        };
        // Recurrent state for as many sequences as fit in half of what is
        // left; the KV cache takes the rest.
        let (slots, conv_states, rec_states) = match net {
            Some(net) => {
                let slot_bytes = n_linear * (net.conv_state() + net.recurrent_state()) * 4;
                let slots = slots_that_fit(n, slot_bytes, b.free_memory());
                if slots == 0 {
                    return Err(ModelError::Batch(format!(
                        "no room on the device for one sequence's state of {slot_bytes} bytes"
                    )));
                }
                let mut conv_states = Vec::with_capacity(n_linear);
                let mut rec_states = Vec::with_capacity(n_linear);
                for _ in 0..n_linear {
                    conv_states.push(b.alloc(slots * net.conv_state())?);
                    rec_states.push(b.alloc(slots * net.recurrent_state())?);
                }
                (slots, conv_states, rec_states)
            }
            None => (n, Vec::new(), Vec::new()),
        };
        // The cache last, in what memory is left: the attention layers only.
        let page_bytes =
            2 * n_attention * layout.page_size * c.kv_dim() * precision.kv_cache.bytes();
        let pages = pages_that_fit(layout.pages, page_bytes, b.free_memory());
        if pages == 0 {
            return Err(ModelError::Batch(format!(
                "no room on the device for even one KV page of {page_bytes} bytes"
            )));
        }
        let cache = PagedKvCache::new_as(
            b,
            n_attention,
            c.kv_dim(),
            layout.page_size,
            pages,
            precision.kv_cache,
        )?;
        // A smaller cache may hold fewer tokens than one sequence wanted.
        let max_context = max_context.min(pages * layout.page_size);
        let max_pages = max_context.div_ceil(layout.page_size);
        Ok(Self {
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
            linear,
            conv_states,
            rec_states,
            last,
            last_normed,
            logits,
            ids: b.alloc_indices(rows)?,
            positions: b.alloc_indices(rows)?,
            slots: b.alloc_indices(rows)?,
            table: b.alloc_indices(rows * max_pages)?,
            lens: b.alloc_indices(rows)?,
            last_rows: b.alloc_indices(n)?,
            tiles: b.alloc_indices(2 * rows)?,
            spans: b.alloc_indices(SPAN * n)?,
            plan: AttentionPlan::default(),
            next: b.alloc_indices(n)?,
            host: HostSteps {
                logits: vec![0.0; n * c.vocab_size],
                next: vec![0; n],
                slot_used: vec![false; slots],
                ..HostSteps::default()
            },
            solo: Solo {
                pages: (0..max_pages as u32).collect(),
                len: 0,
            },
            max_batch: slots,
            max_tokens: rows,
            max_context,
            max_pages,
            use_graphs: true,
            embed_spec: EmbedSpec {
                pooling: Pooling::LastToken,
                normalize: true,
            },
            graphs: HashMap::new(),
            precision,
            config,
            backend,
        })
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
    /// one if `prefill`, else by the step) and writes one row of indices per
    /// token, plus each chunk's last row and the kernel's tiles, to the
    /// backend. Returns the number of rows and the attention.
    fn prepare(
        &mut self,
        chunks: &[SeqChunk<'_>],
        prefill: bool,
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
        let decode = !prefill && rows == chunks.len(); // every chunk is one token
        let attn = self.fit_kernel(self.plan.kernel_for(rows, decode), rows)?;
        let ps = self.cache.page_size();
        let vocab = self.config.vocab_size;
        let tile = attn.tile_rows();
        let recurrent = self.config.recurrent();
        let h = &mut self.host;
        h.ids.clear();
        h.positions.clear();
        h.slots.clear();
        h.table.clear();
        h.lens.clear();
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
            if end > self.max_context {
                return Err(ModelError::ContextFull {
                    max: self.max_context,
                });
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
            for (i, &token) in c.tokens.iter().enumerate() {
                if token as usize >= vocab {
                    return Err(ModelError::TokenOutOfRange { token, vocab });
                }
                let pos = c.pos + i;
                h.ids.push(token);
                h.positions.push(pos as u32);
                h.slots
                    .push(c.pages[pos / ps] * ps as u32 + (pos % ps) as u32);
                h.table.extend_from_slice(c.pages);
                h.table
                    .resize(h.table.len() + self.max_pages - c.pages.len(), 0);
                h.lens.push(pos as u32 + 1);
            }
            h.last_rows.push(h.ids.len() as u32 - 1);
        }
        let b = &self.backend;
        b.write_indices(&h.ids, vocab as u32, &mut self.ids)?;
        b.write_indices(&h.positions, self.max_context as u32, &mut self.positions)?;
        b.write_indices(&h.slots, self.cache.slots() as u32, &mut self.slots)?;
        b.write_indices(&h.table, self.cache.pages() as u32, &mut self.table)?;
        let max_len = (self.max_pages * ps) as u32;
        b.write_indices(&h.lens, max_len + 1, &mut self.lens)?;
        b.write_indices(&h.last_rows, rows as u32, &mut self.last_rows)?;
        attention_tiles(chunks.iter().map(|c| c.tokens.len()), tile, &mut h.tiles);
        b.write_indices(&h.tiles, rows as u32 + 1, &mut self.tiles)?;
        let span_limit = self.max_tokens.max(self.max_batch) as u32 + 1;
        b.write_indices(&h.spans, span_limit, &mut self.spans)?;
        Ok((rows, attn))
    }

    /// Runs one step for `chunks`, leaving each chunk's logits on the
    /// backend. Returns the number of chunks.
    fn run(
        &mut self,
        chunks: &[SeqChunk<'_>],
        inject: Option<Injection<'_, B>>,
    ) -> Result<usize, ModelError> {
        let (rows, attn) = self.prepare(chunks, false)?;
        let outs = chunks.len();
        let decode = rows == outs; // every chunk is one token
        if decode
            && inject.is_none()
            && self.use_graphs
            && self.replay((rows, attn.kernel), &attn)?
        {
            return Ok(outs);
        }
        self.compute(rows, outs, &attn, inject)?;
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
        self.layers(n, attn, inject)?;
        let (d, eps) = (self.config.hidden_size, self.config.rms_norm_eps);
        let b = &self.backend;
        // Only each chunk's last token goes on to the logits.
        b.gather_rows(&self.x, d, &self.last_rows, &mut self.last)?;
        b.rms_norm(
            &self.last,
            &self.weights.final_norm,
            eps,
            outs,
            &mut self.last_normed,
        )?;
        let output = self.weights.output.as_ref().unwrap_or(&self.weights.embed);
        b.matmul(output, &self.last_normed, outs, d, &mut self.logits)?;
        if let Some(cap) = self.config.final_softcap {
            b.softcap(&mut self.logits, outs * self.config.vocab_size, cap)?;
        }
        Ok(())
    }

    /// The embedding lookup and every layer over `n` prepared rows: the
    /// residual stream ends in `x`, before the final norm.
    fn layers(
        &mut self,
        n: usize,
        attn: &PagedAttention,
        inject: Option<Injection<'_, B>>,
    ) -> Result<(), ModelError> {
        let c = &self.config;
        let (d, ff, hd) = (c.hidden_size, c.intermediate_size, c.head_dim);
        let eps = c.rms_norm_eps;
        let q_dim = c.q_dim();
        let layout = QkvLayout {
            n_heads: c.n_heads,
            n_kv_heads: c.n_kv_heads,
            head_dim: hd,
        };
        let kv_dtype = self.precision.kv_cache;
        let net: Option<DeltaNet> = c.delta_net;
        // 0 asks rope_write_kv to turn the whole head.
        let rotary_dim = if c.rotary_dim == hd { 0 } else { c.rotary_dim };

        let b = &self.backend;
        let layers = &self.weights.layers;
        b.gather_rows(&self.weights.embed, d, &self.ids, &mut self.x)?;
        if let Some(i) = inject {
            b.scatter_rows(i.rows, d, i.at, &mut self.x)?;
        }
        if let Some(first) = layers.first() {
            b.rms_norm(&self.x, &first.attn_norm, eps, n, &mut self.xb)?;
        }
        for (l, layer) in layers.iter().enumerate() {
            // The token mixer; `xb` holds the normed input. Its output goes
            // to `proj`.
            match &layer.mixer {
                DeviceMixer::Attention {
                    cache_layer,
                    wqkv,
                    wo,
                    bqkv,
                    q_norm,
                    k_norm,
                    w_out_gate,
                } => {
                    // Q, K and V in one matmul; then rotary on Q and K and the
                    // cache write in one kernel.
                    b.matmul(wqkv, &self.xb, n, d, &mut self.qkv)?;
                    if let (Some(w), Some(gate)) = (w_out_gate, &mut self.gate) {
                        b.matmul(w, &self.xb, n, d, gate)?;
                    }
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
                    };
                    b.rope_write_kv(
                        &self.qkv,
                        layout,
                        prep,
                        &self.positions,
                        c.theta(l),
                        &self.slots,
                        &mut self.q,
                        k_cache,
                        v_cache,
                        kv_dtype,
                    )?;
                    let (k_cache, v_cache) = self.cache.layer(*cache_layer);
                    // This layer's window (none unless it slides).
                    let layer_attn = PagedAttention {
                        rules: c.layer_rules(l),
                        ..*attn
                    };
                    b.paged_attention(
                        &self.q,
                        k_cache,
                        v_cache,
                        &layer_attn,
                        &self.table,
                        &self.lens,
                        &self.tiles,
                        &mut self.scores,
                        &mut self.att,
                    )?;
                    if let (Some(_), Some(gate)) = (w_out_gate, &self.gate) {
                        b.sigmoid_mul(&mut self.att, gate, n * q_dim)?;
                    }
                    b.matmul(wo, &self.att, n, q_dim, &mut self.proj)?;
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
                    b.matmul(w_in, &self.xb, n, d, &mut s.input)?;
                    b.conv1d_silu(
                        &s.input,
                        net,
                        conv,
                        &self.spans,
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
                        &mut self.rec_states[*state],
                        &mut s.core,
                    )?;
                    b.gated_rms_norm(&s.core, &s.input, net, norm, eps, n, &mut s.normed)?;
                    b.matmul(w_out, &s.normed, n, net.value_dim(), &mut self.proj)?;
                }
            }
            // Gemma norms the mixer's output before it joins the residual.
            let out = match (&layer.post_attn_norm, &mut self.post) {
                (Some(w), Some(post)) => {
                    b.rms_norm(&self.proj, w, eps, n, post)?;
                    &*post
                }
                _ => &self.proj,
            };
            // x += attention; xb = norm(x), in one kernel.
            b.add_rms_norm(&mut self.x, out, &layer.mlp_norm, eps, n, &mut self.xb)?;
            // Feed-forward block: SwiGLU, or GeGLU (Gemma).
            b.matmul(&layer.w_gate_up, &self.xb, n, d, &mut self.gate_up)?;
            match c.mlp_activation {
                MlpActivation::Silu => b.swiglu(&self.gate_up, ff, n, &mut self.ffn)?,
                MlpActivation::GeluTanh => b.geglu(&self.gate_up, ff, n, &mut self.ffn)?,
            }
            b.matmul(&layer.w_down, &self.ffn, n, ff, &mut self.proj)?;
            let out = match (&layer.post_mlp_norm, &mut self.post) {
                (Some(w), Some(post)) => {
                    b.rms_norm(&self.proj, w, eps, n, post)?;
                    &*post
                }
                _ => &self.proj,
            };
            // x += feed-forward, normed for the next layer when there is one.
            match layers.get(l + 1) {
                Some(next) => {
                    b.add_rms_norm(&mut self.x, out, &next.attn_norm, eps, n, &mut self.xb)?
                }
                None => b.add_in_place(&mut self.x, out, n * d)?,
            }
        }
        Ok(())
    }

    /// Every token's hidden state after the final norm, for `chunks` (each a
    /// whole input from position 0): an embedding model's last hidden state.
    pub fn hidden_rows(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], ModelError> {
        let (rows, attn) = self.prepare(chunks, true)?;
        self.layers(rows, &attn, None)?;
        let (d, eps) = (self.config.hidden_size, self.config.rms_norm_eps);
        self.backend
            .rms_norm(&self.x, &self.weights.final_norm, eps, rows, &mut self.xb)?;
        self.host.hidden.resize(rows * d, 0.0);
        self.backend.download(&self.xb, &mut self.host.hidden)?;
        Ok(&self.host.hidden)
    }

    /// How `embed` pools and scales its vectors (last token, unit length by
    /// default).
    pub fn set_embed_spec(&mut self, spec: EmbedSpec) {
        self.embed_spec = spec;
    }

    pub fn embed_spec(&self) -> EmbedSpec {
        self.embed_spec
    }

    /// The attention for a step of `rows` rows: the planned kernel if it can
    /// run this shape within the scratch, else the first of `FALLBACKS` that
    /// can.
    fn fit_kernel(
        &self,
        wanted: AttentionKernel,
        rows: usize,
    ) -> Result<PagedAttention, ModelError> {
        let room = self.scores.len();
        std::iter::once(wanted)
            .chain(FALLBACKS)
            .map(|k| self.attention(k))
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
            max_pages: self.max_pages,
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
                slot: 0,
                media: None,
                prompt_len: 0,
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

/// The device memory kept free beside the KV cache, for cuBLAS, recorded
/// graphs, the half-precision scratch and fragmentation: a tenth of what is
/// free, and at least 512 MiB.
pub(crate) fn reserve(free: usize) -> usize {
    (free / 10).max(512 << 20)
}

/// KV pages to allocate: as many as asked, or as many as fit in the device's
/// free memory after the reserve, if the backend knows it.
fn pages_that_fit(asked: usize, page_bytes: usize, free: Option<usize>) -> usize {
    match free {
        None => asked,
        Some(free) => asked.min(free.saturating_sub(reserve(free)) / page_bytes.max(1)),
    }
}

/// Sequences whose recurrent state (`slot_bytes` each) to keep: as many as
/// asked, or as many as fit in half of what is free after the reserve (the
/// KV cache takes the other half), if the backend knows.
fn slots_that_fit(asked: usize, slot_bytes: usize, free: Option<usize>) -> usize {
    match free {
        None => asked,
        Some(free) => asked.min(free.saturating_sub(reserve(free)) / 2 / slot_bytes.max(1)),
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

/// Scratch values for steps of up to `rows` rows: every kernel's need, with
/// the row-hungry ones counted for at most `SCRATCH_ROWS` rows.
fn attention_scratch(c: &LlamaConfig, page_size: usize, max_pages: usize, rows: usize) -> usize {
    AttentionKernel::ALL
        .into_iter()
        .filter_map(|kernel| {
            let p = PagedAttention {
                n_heads: c.n_heads,
                n_kv_heads: c.n_kv_heads,
                head_dim: c.head_dim,
                page_size,
                max_pages,
                kernel,
                kv_dtype: Dtype::F32,
                rules: Default::default(),
            };
            match kernel {
                AttentionKernel::Reference
                | AttentionKernel::Grouped
                | AttentionKernel::SplitKv => p.scratch(rows.min(SCRATCH_ROWS)),
                _ => p.scratch(rows),
            }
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
                slot,
                media: None,
                prompt_len: 0,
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
        self.cache.pages()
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

    fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], GenerateError> {
        Ok(Llama::step(self, chunks)?)
    }

    fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], GenerateError> {
        Ok(Llama::step_logits(self, chunks)?)
    }

    fn recurrent(&self) -> bool {
        self.config.recurrent()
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
    fn the_cache_takes_what_is_asked_or_what_fits() {
        let gib = 1usize << 30;
        assert_eq!(pages_that_fit(100, 1 << 20, None), 100);
        // 8 GiB free: 0.8 GiB kept, 7.2 GiB for pages of 1 MiB.
        assert_eq!(
            pages_that_fit(100_000, 1 << 20, Some(8 * gib)),
            (8 * gib - 8 * gib / 10) >> 20
        );
        assert_eq!(pages_that_fit(100, 1 << 20, Some(8 * gib)), 100);
        // 600 MiB free: 512 MiB kept.
        assert_eq!(pages_that_fit(1000, 1 << 20, Some(600 << 20)), 88);
        assert_eq!(pages_that_fit(1000, 1 << 20, Some(100 << 20)), 0);
    }

    #[test]
    fn recurrent_state_takes_at_most_half_of_what_is_left() {
        let gib = 1usize << 30;
        assert_eq!(slots_that_fit(256, 48 << 20, None), 256);
        // 10 GiB free: 1 GiB kept, 4.5 GiB for states of 48 MiB.
        assert_eq!(slots_that_fit(256, 48 << 20, Some(10 * gib)), 96);
        assert_eq!(slots_that_fit(8, 48 << 20, Some(10 * gib)), 8);
        assert_eq!(slots_that_fit(8, 1 << 30, Some(gib)), 0);
    }
}
