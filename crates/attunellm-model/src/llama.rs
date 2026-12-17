//! The Llama forward pass, one token at a time, on any `Backend`.
//!
//! Every buffer is allocated once in `new`; `forward` allocates nothing. The
//! weights, the KV cache and every intermediate vector live on the backend;
//! only the logits are copied back to the host, once per token.

use attunellm_core::{
    AttentionParams, Backend, DeviceBuffer, GenerateError, LanguageModel, WeightSource,
};
use attunellm_quant::DequantRegistry;

use crate::cache::KvCache;
use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::weights::LlamaWeights;

pub struct Llama<B: Backend> {
    backend: B,
    config: LlamaConfig,
    weights: LlamaWeights<B::Buffer>,
    cache: KvCache<B>,
    // Scratch buffers on the backend, reused for every token.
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
    // The logits on the host, returned by `forward`.
    host_logits: Vec<f32>,
}

impl<B: Backend> Llama<B> {
    /// Uploads the weights to `backend` and builds a model holding at most
    /// `max_context` tokens (capped at the config's maximum).
    pub fn new(
        backend: B,
        config: LlamaConfig,
        weights: &LlamaWeights,
        max_context: usize,
    ) -> Result<Self, ModelError> {
        todo!("step 5: upload the weights, allocate every buffer on the backend")
    }

    /// Loads the weights through the port, then builds the model on `backend`.
    pub fn load(
        backend: B,
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        config: LlamaConfig,
        max_context: usize,
    ) -> Result<Self, ModelError> {
        todo!("step 5: load on the host, then new")
    }

    pub fn config(&self) -> &LlamaConfig {
        &self.config
    }

    pub fn backend(&self) -> &B {
        todo!("step 5")
    }

    /// Runs one token at position `pos` through every layer and returns the
    /// logits for the next token. Positions must come in order from 0.
    pub fn forward(&mut self, token: u32, pos: usize) -> Result<&[f32], ModelError> {
        todo!("step 5: one token through every layer, on the backend")
    }

    /// The last token's hidden state after the final norm, copied to the host.
    /// Useful to tell a layer bug from an output bug.
    pub fn final_hidden(&self) -> Result<Vec<f32>, ModelError> {
        todo!("step 5: download xb")
    }
}

impl<B: Backend> LanguageModel for Llama<B> {
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn max_context(&self) -> usize {
        self.cache.capacity()
    }

    fn reset(&mut self) {
        self.cache.clear();
    }

    fn forward(&mut self, token: u32, pos: usize) -> Result<&[f32], GenerateError> {
        Ok(Llama::forward(self, token, pos)?)
    }
}
