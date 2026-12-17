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
    let info = source.tensor_info(name)?;
    if info.shape != shape {
        return Err(ModelError::Shape {
            name: name.to_string(),
            expected: shape.to_vec(),
            got: info.shape.clone(),
        });
    }
    Ok(load_f32(source, registry, name)?)
}

impl LlamaWeights {
    /// Reads every tensor a Llama model needs, using Hugging Face's names.
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &LlamaConfig,
    ) -> Result<Self, ModelError> {
        let (d, q, kv, ff) = (c.hidden_size, c.q_dim(), c.kv_dim(), c.intermediate_size);
        let mut layers = Vec::with_capacity(c.n_layers);
        for i in 0..c.n_layers {
            let p = format!("model.layers.{i}");
            layers.push(LayerWeights {
                attn_norm: tensor(
                    source,
                    registry,
                    &format!("{p}.input_layernorm.weight"),
                    &[d],
                )?,
                wq: tensor(
                    source,
                    registry,
                    &format!("{p}.self_attn.q_proj.weight"),
                    &[q, d],
                )?,
                wk: tensor(
                    source,
                    registry,
                    &format!("{p}.self_attn.k_proj.weight"),
                    &[kv, d],
                )?,
                wv: tensor(
                    source,
                    registry,
                    &format!("{p}.self_attn.v_proj.weight"),
                    &[kv, d],
                )?,
                wo: tensor(
                    source,
                    registry,
                    &format!("{p}.self_attn.o_proj.weight"),
                    &[d, q],
                )?,
                mlp_norm: tensor(
                    source,
                    registry,
                    &format!("{p}.post_attention_layernorm.weight"),
                    &[d],
                )?,
                w_gate: tensor(
                    source,
                    registry,
                    &format!("{p}.mlp.gate_proj.weight"),
                    &[ff, d],
                )?,
                w_up: tensor(
                    source,
                    registry,
                    &format!("{p}.mlp.up_proj.weight"),
                    &[ff, d],
                )?,
                w_down: tensor(
                    source,
                    registry,
                    &format!("{p}.mlp.down_proj.weight"),
                    &[d, ff],
                )?,
            });
        }
        let lm_head = if c.tie_word_embeddings {
            None
        } else {
            Some(tensor(
                source,
                registry,
                "lm_head.weight",
                &[c.vocab_size, d],
            )?)
        };
        Ok(Self {
            embed: tensor(
                source,
                registry,
                "model.embed_tokens.weight",
                &[c.vocab_size, d],
            )?,
            layers,
            final_norm: tensor(source, registry, "model.norm.weight", &[d])?,
            lm_head,
        })
    }

    /// The output layer: its own matrix, or the embedding table when tied.
    pub fn output(&self) -> &[f32] {
        self.lm_head.as_deref().unwrap_or(&self.embed)
    }
}
