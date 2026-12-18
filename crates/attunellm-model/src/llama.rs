//! The Llama forward pass on any `Backend`, for a batch of sequences at once
//! over a paged KV cache.
//!
//! One `step` feeds one token for each sequence in the batch and returns each
//! one's next-token logits (or greedy token). Every buffer is allocated once
//! in `new`, sized for the largest batch; a step allocates nothing on the
//! device. The single-sequence `forward` of slices 3 and 4 is a batch of one
//! whose pages are simply 0, 1, 2, ….

use attunellm_core::{
    Backend, BatchLanguageModel, GenerateError, LanguageModel, PagedAttention, SeqStep,
    WeightSource,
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
    max_context: usize,
    max_pages: usize,
    // Scratch buffers on the backend, sized for `max_batch` rows.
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
    logits: B::Buffer,
    // One step's indices on the backend.
    ids: B::Indices,
    positions: B::Indices,
    slots: B::Indices,
    table: B::Indices,
    lens: B::Indices,
    next: B::Indices,
    host: HostSteps,
    solo: Solo,
}

impl<B: Backend> Llama<B> {
    /// Uploads the weights to `backend`, allocates the paged KV cache and
    /// every buffer for `layout.max_batch` sequences.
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
        let max_context = layout
            .max_context
            .min(config.max_position_embeddings)
            .min(layout.pages * layout.page_size);
        let max_pages = max_context.div_ceil(layout.page_size);
        let c = &config;
        let b = &backend;
        let n = layout.max_batch;
        Ok(Self {
            weights: weights.map(|t| b.upload(t))?,
            cache: PagedKvCache::new(b, c.n_layers, c.kv_dim(), layout.page_size, layout.pages)?,
            x: b.alloc(n * c.hidden_size)?,
            xb: b.alloc(n * c.hidden_size)?,
            q: b.alloc(n * c.q_dim())?,
            k: b.alloc(n * c.kv_dim())?,
            v: b.alloc(n * c.kv_dim())?,
            att: b.alloc(n * c.q_dim())?,
            scores: b.alloc(n * c.n_heads * max_pages * layout.page_size)?,
            gate: b.alloc(n * c.intermediate_size)?,
            up: b.alloc(n * c.intermediate_size)?,
            ffn: b.alloc(n * c.intermediate_size)?,
            logits: b.alloc(n * c.vocab_size)?,
            ids: b.alloc_indices(n)?,
            positions: b.alloc_indices(n)?,
            slots: b.alloc_indices(n)?,
            table: b.alloc_indices(n * max_pages)?,
            lens: b.alloc_indices(n)?,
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

    /// Checks the batch and writes its indices to the backend.
    fn prepare(&mut self, batch: &[SeqStep<'_>]) -> Result<(), ModelError> {
        if batch.is_empty() || batch.len() > self.max_batch {
            return Err(ModelError::Batch(format!(
                "{} sequences in a step, between 1 and {} allowed",
                batch.len(),
                self.max_batch
            )));
        }
        let ps = self.cache.page_size();
        let vocab = self.config.vocab_size;
        let h = &mut self.host;
        h.ids.clear();
        h.positions.clear();
        h.slots.clear();
        h.table.clear();
        h.lens.clear();
        for s in batch {
            if s.token as usize >= vocab {
                return Err(ModelError::TokenOutOfRange {
                    token: s.token,
                    vocab,
                });
            }
            if s.pos >= self.max_context {
                return Err(ModelError::ContextFull {
                    max: self.max_context,
                });
            }
            if s.pages.len() <= s.pos / ps || s.pages.len() > self.max_pages {
                return Err(ModelError::Batch(format!(
                    "{} pages for position {}, need {} to {}",
                    s.pages.len(),
                    s.pos,
                    s.pos / ps + 1,
                    self.max_pages
                )));
            }
            h.ids.push(s.token);
            h.positions.push(s.pos as u32);
            h.slots
                .push(s.pages[s.pos / ps] * ps as u32 + (s.pos % ps) as u32);
            h.table.extend_from_slice(s.pages);
            h.table
                .resize(h.table.len() + self.max_pages - s.pages.len(), 0);
            h.lens.push(s.pos as u32 + 1);
        }
        let b = &self.backend;
        b.write_indices(&h.ids, vocab as u32, &mut self.ids)?;
        b.write_indices(&h.positions, self.max_context as u32, &mut self.positions)?;
        b.write_indices(&h.slots, self.cache.slots() as u32, &mut self.slots)?;
        b.write_indices(&h.table, self.cache.pages() as u32, &mut self.table)?;
        let max_len = (self.max_pages * ps) as u32;
        b.write_indices(&h.lens, max_len + 1, &mut self.lens)?;
        Ok(())
    }

    /// Runs one step for `batch`, leaving the logits on the backend.
    fn run(&mut self, batch: &[SeqStep<'_>]) -> Result<usize, ModelError> {
        self.prepare(batch)?;
        let n = batch.len();
        let c = &self.config;
        let (d, ff, hd) = (c.hidden_size, c.intermediate_size, c.head_dim);
        let (eps, theta) = (c.rms_norm_eps, c.rope_theta);
        let (n_heads, n_kv, q_dim, kv_dim) = (c.n_heads, c.n_kv_heads, c.q_dim(), c.kv_dim());
        let attn = PagedAttention {
            n_heads,
            n_kv_heads: n_kv,
            head_dim: hd,
            page_size: self.cache.page_size(),
            max_pages: self.max_pages,
        };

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
        b.rms_norm(&self.x, &self.weights.final_norm, eps, n, &mut self.xb)?;
        b.matmul(self.weights.output(), &self.xb, n, d, &mut self.logits)?;
        Ok(n)
    }

    /// One step: each sequence's greedy next token, in batch order. Only the
    /// tokens cross back to the host.
    pub fn step(&mut self, batch: &[SeqStep<'_>]) -> Result<&[u32], ModelError> {
        let n = self.run(batch)?;
        let vocab = self.config.vocab_size;
        self.backend
            .argmax_rows(&self.logits, vocab, n, &mut self.next)?;
        self.backend
            .read_indices(&self.next, &mut self.host.next[..n])?;
        Ok(&self.host.next[..n])
    }

    /// One step: every sequence's logits, one row of `vocab` each.
    pub fn step_logits(&mut self, batch: &[SeqStep<'_>]) -> Result<&[f32], ModelError> {
        let n = self.run(batch)?;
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
        let result = self.run(&[SeqStep {
            token,
            pos,
            pages: &pages[..used],
        }]);
        self.solo.pages = pages;
        let n = result?;
        self.solo.len = pos + 1;
        self.download_logits(n)
    }

    /// The first sequence's hidden state after the final norm in the last
    /// step, copied to the host. Useful to tell a layer bug from an output bug.
    pub fn final_hidden(&self) -> Result<Vec<f32>, ModelError> {
        let mut out = vec![0.0; self.config.hidden_size];
        self.backend.download(&self.xb, &mut out)?;
        Ok(out)
    }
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

    fn max_context(&self) -> usize {
        self.max_context
    }

    fn step(&mut self, batch: &[SeqStep<'_>]) -> Result<&[u32], GenerateError> {
        Ok(Llama::step(self, batch)?)
    }
}
