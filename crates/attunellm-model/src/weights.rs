//! A Llama model's weights, read through the `WeightSource` port and decoded
//! to `f32` once at load. Every tensor's shape is checked against the config,
//! so a mismatched file fails at load, not halfway through a forward pass.

use attunellm_core::{WeightSource, load_f32};
use attunellm_quant::DequantRegistry;

use crate::config::LlamaConfig;
use crate::error::ModelError;

/// One transformer layer. Matrices keep PyTorch's `[out, in]` layout.
pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub mlp_norm: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

pub struct LlamaWeights {
    pub embed: Vec<f32>,
    pub layers: Vec<LayerWeights>,
    pub final_norm: Vec<f32>,
    /// `None` when the output layer shares the embedding table (tied).
    pub lm_head: Option<Vec<f32>>,
}

/// Loads one tensor after checking its shape.
fn tensor(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>, ModelError> {
    todo!("step 8: check the shape, then load_f32")
}

impl LlamaWeights {
    /// Reads every tensor a Llama model needs, using Hugging Face's names.
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &LlamaConfig,
    ) -> Result<Self, ModelError> {
        todo!("step 8: read every tensor by its Hugging Face name")
    }

    /// The output layer: its own matrix, or the embedding table when tied.
    pub fn output(&self) -> &[f32] {
        todo!("step 8: lm_head, or the embedding table when tied")
    }
}
