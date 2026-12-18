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
        let capacity = max_context.min(config.max_position_embeddings);
        let c = &config;
        let b = &backend;
        Ok(Self {
            weights: weights.map(|t| b.upload(t))?,
            cache: KvCache::new(b, c.n_layers, capacity, c.kv_dim())?,
            x: b.alloc(c.hidden_size)?,
            xb: b.alloc(c.hidden_size)?,
            q: b.alloc(c.q_dim())?,
            k: b.alloc(c.kv_dim())?,
            v: b.alloc(c.kv_dim())?,
            att: b.alloc(c.q_dim())?,
            scores: b.alloc(c.n_heads * capacity)?,
            gate: b.alloc(c.intermediate_size)?,
            up: b.alloc(c.intermediate_size)?,
            ffn: b.alloc(c.intermediate_size)?,
            logits: b.alloc(c.vocab_size)?,
            host_logits: vec![0.0; c.vocab_size],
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
        max_context: usize,
    ) -> Result<Self, ModelError> {
        let weights = LlamaWeights::load(source, registry, &config)?;
        Self::new(backend, config, &weights, max_context)
    }

    pub fn config(&self) -> &LlamaConfig {
        &self.config
    }

    pub fn backend(&self) -> &B {
        &self.backend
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
        let attn = AttentionParams {
            n_heads,
            n_kv_heads: n_kv,
            head_dim: hd,
            seq_len: pos + 1,
        };

        let b = &self.backend;
        b.copy(&self.weights.embed, token as usize * d, &mut self.x, 0, d)?;
        for (l, layer) in self.weights.layers.iter().enumerate() {
            // Attention block.
            b.rms_norm(&self.x, &layer.attn_norm, eps, &mut self.xb)?;
            b.matvec(&layer.wq, &self.xb, &mut self.q)?;
            b.matvec(&layer.wk, &self.xb, &mut self.k)?;
            b.matvec(&layer.wv, &self.xb, &mut self.v)?;
            b.rope(&mut self.q, n_heads, hd, pos, theta)?;
            b.rope(&mut self.k, n_kv, hd, pos, theta)?;
            self.cache.store(b, l, pos, &self.k, &self.v)?;
            b.attention(
                &self.q,
                self.cache.keys(l),
                self.cache.values(l),
                &attn,
                &mut self.scores,
                &mut self.att,
            )?;
            b.matvec(&layer.wo, &self.att, &mut self.xb)?;
            b.add_in_place(&mut self.x, &self.xb)?;
            // Feed-forward block (SwiGLU).
            b.rms_norm(&self.x, &layer.mlp_norm, eps, &mut self.xb)?;
            b.matvec(&layer.w_gate, &self.xb, &mut self.gate)?;
            b.matvec(&layer.w_up, &self.xb, &mut self.up)?;
            b.silu_mul(&self.gate, &self.up, &mut self.ffn)?;
            b.matvec(&layer.w_down, &self.ffn, &mut self.xb)?;
            b.add_in_place(&mut self.x, &self.xb)?;
        }
        b.rms_norm(&self.x, &self.weights.final_norm, eps, &mut self.xb)?;
        b.matvec(self.weights.output(), &self.xb, &mut self.logits)?;
        b.download(&self.logits, &mut self.host_logits)?;
        self.cache.set_len(pos + 1);
        Ok(&self.host_logits)
    }

    /// The last token's hidden state after the final norm, copied to the host.
    /// Useful to tell a layer bug from an output bug.
    pub fn final_hidden(&self) -> Result<Vec<f32>, ModelError> {
        let mut out = vec![0.0; self.xb.len()];
        self.backend.download(&self.xb, &mut out)?;
        Ok(out)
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
