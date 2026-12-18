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
    Backend, BatchLanguageModel, GenerateError, LanguageModel, PagedAttention, SeqChunk,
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
    last_rows: Vec<u32>,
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
        todo!("step 10: buffers for max_tokens rows and max_batch chunks")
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
        todo!("step 10: check the chunks, one row of indices per token")
    }

    /// Runs one step for `chunks`, leaving each chunk's logits on the
    /// backend. Returns the number of chunks.
    fn run(&mut self, chunks: &[SeqChunk<'_>]) -> Result<usize, ModelError> {
        todo!("step 11: every layer on every row, then each chunk's last row to the logits")
    }

    /// One step: each chunk's greedy next token, in order. Only the tokens
    /// cross back to the host.
    pub fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], ModelError> {
        todo!("step 11: argmax of each chunk's logits")
    }

    /// One step: each chunk's logits, one row of `vocab` each.
    pub fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], ModelError> {
        todo!("step 11")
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
        todo!("step 11: one chunk of one token")
    }

    /// The first chunk's hidden state after the final norm in the last step,
    /// copied to the host. Useful to tell a layer bug from an output bug.
    pub fn final_hidden(&self) -> Result<Vec<f32>, ModelError> {
        todo!("step 11: download the first row of last_normed")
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
}
