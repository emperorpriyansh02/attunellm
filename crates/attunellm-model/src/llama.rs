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

use attunellm_core::{
    AttentionKernel, AttentionPlan, Backend, BatchLanguageModel, GenerateError, LanguageModel,
    PagedAttention, SeqChunk, WeightSource, attention_tiles,
};
use attunellm_quant::DequantRegistry;

use crate::cache::{KvLayout, PagedKvCache};
use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::weights::LlamaWeights;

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
    weights: LlamaWeights<B::Buffer>,
    cache: PagedKvCache<B>,
    max_batch: usize,
    max_tokens: usize,
    max_context: usize,
    max_pages: usize,
    // Scratch buffers on the backend: one row per token...
    x: B::Buffer,
    xb: B::Buffer,
    q: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    att: B::Buffer,
    scores: B::Buffer,
    gate: B::Buffer,
    up: B::Buffer,
    ffn: B::Buffer,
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
        Ok(Self {
            weights: weights.map(|t| b.upload(t))?,
            cache: PagedKvCache::new(b, c.n_layers, c.kv_dim(), layout.page_size, layout.pages)?,
            x: b.alloc(rows * c.hidden_size)?,
            xb: b.alloc(rows * c.hidden_size)?,
            q: b.alloc(rows * c.q_dim())?,
            k: b.alloc(rows * c.kv_dim())?,
            v: b.alloc(rows * c.kv_dim())?,
            att: b.alloc(rows * c.q_dim())?,
            scores: b.alloc(attention_scratch(
                &config,
                layout.page_size,
                max_pages,
                rows,
            ))?,
            gate: b.alloc(rows * c.intermediate_size)?,
            up: b.alloc(rows * c.intermediate_size)?,
            ffn: b.alloc(rows * c.intermediate_size)?,
            last: b.alloc(n * c.hidden_size)?,
            last_normed: b.alloc(n * c.hidden_size)?,
            logits: b.alloc(n * c.vocab_size)?,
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
        let n = self.prepare(chunks)?;
        let c = &self.config;
        let (d, ff, hd) = (c.hidden_size, c.intermediate_size, c.head_dim);
        let (eps, theta) = (c.rms_norm_eps, c.rope_theta);
        let (n_heads, n_kv, q_dim, kv_dim) = (c.n_heads, c.n_kv_heads, c.q_dim(), c.kv_dim());
        let decode = chunks.iter().all(|c| c.tokens.len() == 1);
        let mut attn = self.attention(if decode {
            self.plan.decode
        } else {
            self.plan.prefill
        });
        if !attn.supported() {
            attn.kernel = AttentionKernel::Reference;
        }

        let b = &self.backend;
        b.gather_rows(&self.weights.embed, d, &self.ids, &mut self.x)?;
        for (l, layer) in self.weights.layers.iter().enumerate() {
            // Attention block.
            b.rms_norm(&self.x, &layer.attn_norm, eps, n, &mut self.xb)?;
            b.matmul(&layer.wq, &self.xb, n, d, &mut self.q)?;
            b.matmul(&layer.wk, &self.xb, n, d, &mut self.k)?;
            b.matmul(&layer.wv, &self.xb, n, d, &mut self.v)?;
            b.rope(&mut self.q, n_heads, hd, &self.positions, theta)?;
            b.rope(&mut self.k, n_kv, hd, &self.positions, theta)?;
            let (k_cache, v_cache) = self.cache.layer_mut(l);
            b.write_kv(&self.k, &self.v, kv_dim, &self.slots, k_cache, v_cache)?;
            let (k_cache, v_cache) = self.cache.layer(l);
            b.paged_attention(
                &self.q,
                k_cache,
                v_cache,
                &attn,
                &self.table,
                &self.lens,
                &self.tiles,
                &mut self.scores,
                &mut self.att,
            )?;
            b.matmul(&layer.wo, &self.att, n, q_dim, &mut self.xb)?;
            b.add_in_place(&mut self.x, &self.xb, n * d)?;
            // Feed-forward block (SwiGLU).
            b.rms_norm(&self.x, &layer.mlp_norm, eps, n, &mut self.xb)?;
            b.matmul(&layer.w_gate, &self.xb, n, d, &mut self.gate)?;
            b.matmul(&layer.w_up, &self.xb, n, d, &mut self.up)?;
            b.silu_mul(&self.gate, &self.up, n * ff, &mut self.ffn)?;
            b.matmul(&layer.w_down, &self.ffn, n, ff, &mut self.xb)?;
            b.add_in_place(&mut self.x, &self.xb, n * d)?;
        }
        // Only each chunk's last token goes on to the logits.
        let outs = chunks.len();
        b.gather_rows(&self.x, d, &self.last_rows, &mut self.last)?;
        b.rms_norm(
            &self.last,
            &self.weights.final_norm,
            eps,
            outs,
            &mut self.last_normed,
        )?;
        b.matmul(
            self.weights.output(),
            &self.last_normed,
            outs,
            d,
            &mut self.logits,
        )?;
        Ok(outs)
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

/// Scratch values for `rows` rows, enough for every attention kernel.
fn attention_scratch(c: &LlamaConfig, page_size: usize, max_pages: usize, rows: usize) -> usize {
    AttentionKernel::ALL
        .into_iter()
        .filter_map(|kernel| {
            PagedAttention {
                n_heads: c.n_heads,
                n_kv_heads: c.n_kv_heads,
                head_dim: c.head_dim,
                page_size,
                max_pages,
                kernel,
            }
            .scratch(rows)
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
}
