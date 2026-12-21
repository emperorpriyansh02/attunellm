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
    AttentionKernel, AttentionPlan, Backend, BatchLanguageModel, DeviceBuffer, Dtype,
    GenerateError, LanguageModel, PagedAttention, Precision, QkvLayout, QkvPrep, SeqChunk,
    WeightSource, attention_tiles,
};
use attunellm_quant::DequantRegistry;

use crate::cache::{KvLayout, PagedKvCache};
use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::weights::LlamaWeights;

/// One layer on the device, with the matrices one step reads together
/// stacked: Q, K and V in one (`QkvLayout` rows), gate and up in another.
struct DeviceLayer<T> {
    attn_norm: T,
    wqkv: T,
    wo: T,
    mlp_norm: T,
    w_gate_up: T,
    w_down: T,
    /// Qwen2's q, k and v biases, stacked like `wqkv`'s rows.
    bqkv: Option<T>,
    /// Qwen3's QK-norm weights.
    q_norm: Option<T>,
    k_norm: Option<T>,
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
    next: Vec<u32>,
    logits: Vec<f32>,
}

/// The one sequence of the single-sequence API.
struct Solo {
    pages: Vec<u32>,
    len: usize,
}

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
    /// Which attention kernel runs decode steps and which runs prefill steps.
    plan: AttentionPlan,
    next: B::Indices,
    host: HostSteps,
    solo: Solo,
    /// Whether decode steps are recorded and replayed as graphs.
    use_graphs: bool,
    graphs: HashMap<GraphKey, Recording<B::Graph>>,
}

impl<B: Backend> Llama<B> {
    /// Uploads the weights to `backend`, allocates the paged KV cache and
    /// every buffer for `layout.max_tokens` tokens in `layout.max_batch`
    /// chunks.
    pub fn new(
        backend: B,
        config: LlamaConfig,
        weights: &LlamaWeights,
        layout: KvLayout,
    ) -> Result<Self, ModelError> {
        Self::with_precision(backend, config, weights, layout, Precision::default())
    }

    /// `new`, storing the weight matrices and the KV cache as `precision`
    /// says. The backend must support both storage types.
    pub fn with_precision(
        backend: B,
        config: LlamaConfig,
        weights: &LlamaWeights,
        layout: KvLayout,
        precision: Precision,
    ) -> Result<Self, ModelError> {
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
            .min(config.max_position_embeddings)
            .min(layout.pages * layout.page_size);
        let max_pages = max_context.div_ceil(layout.page_size);
        let c = &config;
        let b = &backend;
        let (n, rows) = (layout.max_batch, layout.max_tokens);
        let wd = precision.weights;
        let mut layers = Vec::with_capacity(weights.layers.len());
        for l in &weights.layers {
            layers.push(DeviceLayer {
                attn_norm: b.upload(&l.attn_norm)?,
                wqkv: b.upload_as(&stack(&[&l.wq, &l.wk, &l.wv]), wd)?,
                wo: b.upload_as(&l.wo, wd)?,
                mlp_norm: b.upload(&l.mlp_norm)?,
                w_gate_up: b.upload_as(&stack(&[&l.w_gate, &l.w_up]), wd)?,
                w_down: b.upload_as(&l.w_down, wd)?,
                bqkv: match (&l.bq, &l.bk, &l.bv) {
                    (Some(q), Some(k), Some(v)) => Some(b.upload(&stack(&[q, k, v]))?),
                    _ => None,
                },
                q_norm: l.q_norm.as_ref().map(|w| b.upload(w)).transpose()?,
                k_norm: l.k_norm.as_ref().map(|w| b.upload(w)).transpose()?,
            });
        }
        // A tied output layer reads the whole table every step, so with f16
        // weights it gets an f16 copy; the table itself stays f32.
        let output = match (&weights.lm_head, wd) {
            (Some(head), _) => Some(b.upload_as(head, wd)?),
            (None, Dtype::F16) => Some(b.upload_as(&weights.embed, wd)?),
            (None, _) => None,
        };
        let weights = DeviceWeights {
            embed: b.upload(&weights.embed)?,
            layers,
            final_norm: b.upload(&weights.final_norm)?,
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
        let last = b.alloc(n * c.hidden_size)?;
        let last_normed = b.alloc(n * c.hidden_size)?;
        let logits = b.alloc(n * c.vocab_size)?;
        // The cache last, in what memory is left.
        let page_bytes =
            2 * c.n_layers * layout.page_size * c.kv_dim() * precision.kv_cache.bytes();
        let pages = pages_that_fit(layout.pages, page_bytes, b.free_memory());
        if pages == 0 {
            return Err(ModelError::Batch(format!(
                "no room on the device for even one KV page of {page_bytes} bytes"
            )));
        }
        let cache = PagedKvCache::new_as(
            b,
            c.n_layers,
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
            plan: AttentionPlan::default(),
            next: b.alloc_indices(n)?,
            host: HostSteps {
                logits: vec![0.0; n * c.vocab_size],
                next: vec![0; n],
                ..HostSteps::default()
            },
            solo: Solo {
                pages: (0..max_pages as u32).collect(),
                len: 0,
            },
            max_batch: n,
            max_tokens: rows,
            max_context,
            max_pages,
            use_graphs: true,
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

    /// Checks the chunks and writes one row of indices per token, plus each
    /// chunk's last row, to the backend. Returns the number of rows.
    fn prepare(&mut self, chunks: &[SeqChunk<'_>]) -> Result<usize, ModelError> {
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
        let ps = self.cache.page_size();
        let vocab = self.config.vocab_size;
        let tile = self.attention(AttentionKernel::Tiled).tile_rows();
        let h = &mut self.host;
        h.ids.clear();
        h.positions.clear();
        h.slots.clear();
        h.table.clear();
        h.lens.clear();
        h.last_rows.clear();
        for c in chunks {
            if c.tokens.is_empty() {
                return Err(ModelError::Batch("an empty chunk".to_string()));
            }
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
        Ok(rows)
    }

    /// Runs one step for `chunks`, leaving each chunk's logits on the
    /// backend. Returns the number of chunks.
    fn run(&mut self, chunks: &[SeqChunk<'_>]) -> Result<usize, ModelError> {
        let rows = self.prepare(chunks)?;
        let outs = chunks.len();
        let decode = rows == outs; // every chunk is one token
        let attn = self.fit_kernel(self.plan.kernel_for(rows, decode), rows)?;
        if decode && self.use_graphs && self.replay((rows, attn.kernel), &attn)? {
            return Ok(outs);
        }
        self.compute(rows, outs, &attn)?;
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
        let recorded = self.compute(key.0, key.0, attn);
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
    fn compute(&mut self, n: usize, outs: usize, attn: &PagedAttention) -> Result<(), ModelError> {
        let c = &self.config;
        let (d, ff, hd) = (c.hidden_size, c.intermediate_size, c.head_dim);
        let (eps, theta) = (c.rms_norm_eps, c.rope_theta);
        let q_dim = c.q_dim();
        let layout = QkvLayout {
            n_heads: c.n_heads,
            n_kv_heads: c.n_kv_heads,
            head_dim: hd,
        };
        let kv_dtype = self.precision.kv_cache;

        let b = &self.backend;
        let layers = &self.weights.layers;
        b.gather_rows(&self.weights.embed, d, &self.ids, &mut self.x)?;
        if let Some(first) = layers.first() {
            b.rms_norm(&self.x, &first.attn_norm, eps, n, &mut self.xb)?;
        }
        for (l, layer) in layers.iter().enumerate() {
            // Attention block; `xb` holds the normed input.
            // Q, K and V in one matmul; then rotary on Q and K and the cache
            // write in one kernel.
            b.matmul(&layer.wqkv, &self.xb, n, d, &mut self.qkv)?;
            let (k_cache, v_cache) = self.cache.layer_mut(l);
            let prep = QkvPrep {
                bias: layer.bqkv.as_ref(),
                q_norm: layer.q_norm.as_ref(),
                k_norm: layer.k_norm.as_ref(),
                norm_eps: eps,
            };
            b.rope_write_kv(
                &self.qkv,
                layout,
                prep,
                &self.positions,
                theta,
                &self.slots,
                &mut self.q,
                k_cache,
                v_cache,
                kv_dtype,
            )?;
            let (k_cache, v_cache) = self.cache.layer(l);
            b.paged_attention(
                &self.q,
                k_cache,
                v_cache,
                attn,
                &self.table,
                &self.lens,
                &self.tiles,
                &mut self.scores,
                &mut self.att,
            )?;
            b.matmul(&layer.wo, &self.att, n, q_dim, &mut self.proj)?;
            // x += attention; xb = norm(x), in one kernel.
            b.add_rms_norm(
                &mut self.x,
                &self.proj,
                &layer.mlp_norm,
                eps,
                n,
                &mut self.xb,
            )?;
            // Feed-forward block (SwiGLU).
            b.matmul(&layer.w_gate_up, &self.xb, n, d, &mut self.gate_up)?;
            b.swiglu(&self.gate_up, ff, n, &mut self.ffn)?;
            b.matmul(&layer.w_down, &self.ffn, n, ff, &mut self.proj)?;
            // x += feed-forward, normed for the next layer when there is one.
            match layers.get(l + 1) {
                Some(next) => b.add_rms_norm(
                    &mut self.x,
                    &self.proj,
                    &next.attn_norm,
                    eps,
                    n,
                    &mut self.xb,
                )?,
                None => b.add_in_place(&mut self.x, &self.proj, n * d)?,
            }
        }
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
        Ok(())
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
        let n = self.run(chunks)?;
        let vocab = self.config.vocab_size;
        self.backend
            .argmax_rows(&self.logits, vocab, n, &mut self.next)?;
        self.backend
            .read_indices(&self.next, &mut self.host.next[..n])?;
        Ok(&self.host.next[..n])
    }

    /// One step: each chunk's logits, one row of `vocab` each.
    pub fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], ModelError> {
        let n = self.run(chunks)?;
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
        let result = self.run(&[SeqChunk {
            tokens: &[token],
            pos,
            pages: &pages[..used],
        }]);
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
fn reserve(free: usize) -> usize {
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

    fn attention_kernels(&self) -> Vec<AttentionKernel> {
        self.backend.attention_kernels()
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
}
