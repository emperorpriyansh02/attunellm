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
        todo!("step 9: size every buffer once")
    }

    /// Loads the weights through the port and builds the model.
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        config: LlamaConfig,
        max_context: usize,
    ) -> Result<Self, ModelError> {
        todo!("step 9: load the weights, then new")
    }

    pub fn config(&self) -> &LlamaConfig {
        todo!("step 9")
    }

    /// Runs one token at position `pos` through every layer and returns the
    /// logits for the next token. Positions must come in order from 0.
    pub fn forward(&mut self, token: u32, pos: usize) -> Result<&[f32], ModelError> {
        todo!("step 9: one token through every layer")
    }

    /// The last token's hidden state after the final norm, which is what the
    /// output layer reads. Useful to tell a layer bug from an output bug.
    pub fn final_hidden(&self) -> &[f32] {
        todo!("step 9")
    }
}

impl LanguageModel for Llama {
    fn vocab_size(&self) -> usize {
        todo!("step 9")
    }

    fn max_context(&self) -> usize {
        todo!("step 9")
    }

    fn reset(&mut self) {
        todo!("step 9")
    }

    fn forward(&mut self, token: u32, pos: usize) -> Result<&[f32], GenerateError> {
        todo!("step 9: one token through every layer")
    }
}
