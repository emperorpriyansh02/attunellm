//! The Llama forward pass, one token at a time.
//!
//! Every buffer is allocated once in `new`; `forward` allocates nothing.

use attunellm_core::{GenerateError, LanguageModel, WeightSource};
use attunellm_cpu::{add_in_place, attention, matvec, rms_norm, rope, silu_mul};
use attunellm_quant::DequantRegistry;

use crate::cache::KvCache;
use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::weights::LlamaWeights;

pub struct Llama {
    config: LlamaConfig,
    weights: LlamaWeights,
    cache: KvCache,
    // Scratch buffers, reused for every token.
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    scores: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    ffn: Vec<f32>,
    logits: Vec<f32>,
}

impl Llama {
    /// Builds a model holding at most `max_context` tokens (capped at the
    /// config's maximum).
    pub fn new(config: LlamaConfig, weights: LlamaWeights, max_context: usize) -> Self {
        let capacity = max_context.min(config.max_position_embeddings);
        let c = &config;
        Self {
            cache: KvCache::new(c.n_layers, capacity, c.kv_dim()),
            x: vec![0.0; c.hidden_size],
            xb: vec![0.0; c.hidden_size],
            q: vec![0.0; c.q_dim()],
            k: vec![0.0; c.kv_dim()],
            v: vec![0.0; c.kv_dim()],
            att: vec![0.0; c.q_dim()],
            scores: vec![0.0; capacity],
            gate: vec![0.0; c.intermediate_size],
            up: vec![0.0; c.intermediate_size],
            ffn: vec![0.0; c.intermediate_size],
            logits: vec![0.0; c.vocab_size],
            config,
            weights,
        }
    }

    /// Loads the weights through the port and builds the model.
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        config: LlamaConfig,
        max_context: usize,
    ) -> Result<Self, ModelError> {
        let weights = LlamaWeights::load(source, registry, &config)?;
        Ok(Self::new(config, weights, max_context))
    }

    pub fn config(&self) -> &LlamaConfig {
        &self.config
    }

    /// Runs one token at position `pos` through every layer and returns the
    /// logits for the next token. Positions must come in order from 0.
    pub fn forward(&mut self, token: u32, pos: usize) -> Result<&[f32], ModelError> {
        let c = &self.config;
        if token as usize >= c.vocab_size {
            return Err(ModelError::TokenOutOfRange {
                token,
                vocab: c.vocab_size,
            });
        }
        if pos >= self.cache.capacity() {
            return Err(ModelError::ContextFull {
                max: self.cache.capacity(),
            });
        }
        if pos != self.cache.len() {
            return Err(ModelError::OutOfOrder {
                pos,
                expected: self.cache.len(),
            });
        }
        let d = c.hidden_size;
        let (eps, theta, hd) = (c.rms_norm_eps, c.rope_theta, c.head_dim);
        let (n_heads, n_kv) = (c.n_heads, c.n_kv_heads);

        let row = token as usize * d;
        self.x.copy_from_slice(&self.weights.embed[row..row + d]);
        for (l, layer) in self.weights.layers.iter().enumerate() {
            // Attention block.
            rms_norm(&self.x, &layer.attn_norm, eps, &mut self.xb);
            matvec(&layer.wq, &self.xb, &mut self.q);
            matvec(&layer.wk, &self.xb, &mut self.k);
            matvec(&layer.wv, &self.xb, &mut self.v);
            rope(&mut self.q, n_heads, hd, pos, theta);
            rope(&mut self.k, n_kv, hd, pos, theta);
            self.cache.store(l, pos, &self.k, &self.v);
            attention(
                &self.q,
                self.cache.keys(l),
                self.cache.values(l),
                n_heads,
                n_kv,
                hd,
                pos + 1,
                &mut self.scores,
                &mut self.att,
            );
            matvec(&layer.wo, &self.att, &mut self.xb);
            add_in_place(&mut self.x, &self.xb);
            // Feed-forward block (SwiGLU).
            rms_norm(&self.x, &layer.mlp_norm, eps, &mut self.xb);
            matvec(&layer.w_gate, &self.xb, &mut self.gate);
            matvec(&layer.w_up, &self.xb, &mut self.up);
            silu_mul(&self.gate, &self.up, &mut self.ffn);
            matvec(&layer.w_down, &self.ffn, &mut self.xb);
            add_in_place(&mut self.x, &self.xb);
        }
        rms_norm(&self.x, &self.weights.final_norm, eps, &mut self.xb);
        matvec(self.weights.output(), &self.xb, &mut self.logits);
        self.cache.set_len(pos + 1);
        Ok(&self.logits)
    }

    /// The last token's hidden state after the final norm, which is what the
    /// output layer reads. Useful to tell a layer bug from an output bug.
    pub fn final_hidden(&self) -> &[f32] {
        &self.xb
    }
}

impl LanguageModel for Llama {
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
