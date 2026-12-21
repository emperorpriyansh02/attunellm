//! A Llama-layout model's weights (Llama, Qwen2, Qwen3), read through the `WeightSource` port and decoded
//! to `f32` once at load. Every tensor's shape is checked against the config,
//! so a mismatched file fails at load, not halfway through a forward pass.
//!
//! The structs are generic over what holds a tensor: `Vec<f32>` on the host
//! after loading, a backend's buffer once `map` has uploaded them.

use attunellm_core::{WeightSource, load_f32};
use attunellm_quant::DequantRegistry;

use crate::config::LlamaConfig;
use crate::error::ModelError;

/// One transformer layer. Matrices keep PyTorch's `[out, in]` layout.
pub struct LayerWeights<T = Vec<f32>> {
    pub attn_norm: T,
    pub wq: T,
    pub wk: T,
    pub wv: T,
    pub wo: T,
    pub mlp_norm: T,
    pub w_gate: T,
    pub w_up: T,
    pub w_down: T,
    /// Qwen2's biases on q, k and v.
    pub bq: Option<T>,
    pub bk: Option<T>,
    pub bv: Option<T>,
    /// Qwen3's RMSNorm weights over each query and key head (`head_dim`).
    pub q_norm: Option<T>,
    pub k_norm: Option<T>,
}

pub struct LlamaWeights<T = Vec<f32>> {
    pub embed: T,
    pub layers: Vec<LayerWeights<T>>,
    pub final_norm: T,
    /// `None` when the output layer shares the embedding table (tied).
    pub lm_head: Option<T>,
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

/// `load()` when `wanted`, else nothing.
fn optional<T>(
    wanted: bool,
    load: impl FnOnce() -> Result<T, ModelError>,
) -> Result<Option<T>, ModelError> {
    if wanted { load().map(Some) } else { Ok(None) }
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
                bq: optional(c.attention_bias, || {
                    tensor(
                        source,
                        registry,
                        &format!("{p}.self_attn.q_proj.bias"),
                        &[q],
                    )
                })?,
                bk: optional(c.attention_bias, || {
                    tensor(
                        source,
                        registry,
                        &format!("{p}.self_attn.k_proj.bias"),
                        &[kv],
                    )
                })?,
                bv: optional(c.attention_bias, || {
                    tensor(
                        source,
                        registry,
                        &format!("{p}.self_attn.v_proj.bias"),
                        &[kv],
                    )
                })?,
                q_norm: optional(c.qk_norm, || {
                    tensor(
                        source,
                        registry,
                        &format!("{p}.self_attn.q_norm.weight"),
                        &[c.head_dim],
                    )
                })?,
                k_norm: optional(c.qk_norm, || {
                    tensor(
                        source,
                        registry,
                        &format!("{p}.self_attn.k_norm.weight"),
                        &[c.head_dim],
                    )
                })?,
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
}

/// What a tensor is used for, which decides how it may be stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorKind {
    /// A weight matrix a matmul reads whole: projections, feed-forward and
    /// the output layer.
    Matrix,
    /// A norm's weights: one value per hidden unit (or per head value).
    Norm,
    /// A projection's bias.
    Bias,
    /// The embedding table, read one row per token.
    Embedding,
}

impl LlamaWeights {
    /// Every weight value, all tensors together: the model's size in values.
    pub fn values(&self) -> usize {
        let sizes = self
            .map(|t| Ok::<usize, ()>(t.len()))
            .unwrap_or_else(|()| unreachable!());
        let layer = |l: &LayerWeights<usize>| {
            [
                l.attn_norm,
                l.wq,
                l.wk,
                l.wv,
                l.wo,
                l.mlp_norm,
                l.w_gate,
                l.w_up,
                l.w_down,
            ]
            .iter()
            .sum::<usize>()
                + [l.bq, l.bk, l.bv, l.q_norm, l.k_norm]
                    .iter()
                    .flatten()
                    .sum::<usize>()
        };
        sizes.embed
            + sizes.final_norm
            + sizes.lm_head.unwrap_or(0)
            + sizes.layers.iter().map(layer).sum::<usize>()
    }
}

impl<T> LlamaWeights<T> {
    /// The output layer: its own matrix, or the embedding table when tied.
    pub fn output(&self) -> &T {
        self.lm_head.as_ref().unwrap_or(&self.embed)
    }

    /// Applies `f` to every tensor and keeps the structure. This is how host
    /// weights become device buffers: `weights.map(|t| backend.upload(t))`.
    pub fn map<U, E>(&self, mut f: impl FnMut(&T) -> Result<U, E>) -> Result<LlamaWeights<U>, E> {
        self.map_kinds(|t, _| f(t))
    }

    /// `map`, also telling `f` what each tensor is, so matrices can be stored
    /// differently from norms and the embedding table.
    pub fn map_kinds<U, E>(
        &self,
        mut f: impl FnMut(&T, TensorKind) -> Result<U, E>,
    ) -> Result<LlamaWeights<U>, E> {
        use TensorKind::{Bias, Embedding, Matrix, Norm};
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let mut opt = |t: &Option<T>, kind| t.as_ref().map(|t| f(t, kind)).transpose();
            let (bq, bk, bv) = (opt(&l.bq, Bias)?, opt(&l.bk, Bias)?, opt(&l.bv, Bias)?);
            let (q_norm, k_norm) = (opt(&l.q_norm, Norm)?, opt(&l.k_norm, Norm)?);
            layers.push(LayerWeights {
                attn_norm: f(&l.attn_norm, Norm)?,
                wq: f(&l.wq, Matrix)?,
                wk: f(&l.wk, Matrix)?,
                wv: f(&l.wv, Matrix)?,
                wo: f(&l.wo, Matrix)?,
                mlp_norm: f(&l.mlp_norm, Norm)?,
                w_gate: f(&l.w_gate, Matrix)?,
                w_up: f(&l.w_up, Matrix)?,
                w_down: f(&l.w_down, Matrix)?,
                bq,
                bk,
                bv,
                q_norm,
                k_norm,
            });
        }
        let lm_head = match &self.lm_head {
            Some(t) => Some(f(t, Matrix)?),
            None => None,
        };
        Ok(LlamaWeights {
            embed: f(&self.embed, Embedding)?,
            layers,
            final_norm: f(&self.final_norm, Norm)?,
            lm_head,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(v: f32) -> LayerWeights {
        let t = vec![v];
        LayerWeights {
            attn_norm: t.clone(),
            wq: t.clone(),
            wk: t.clone(),
            wv: t.clone(),
            wo: t.clone(),
            mlp_norm: t.clone(),
            w_gate: t.clone(),
            w_up: t.clone(),
            w_down: t.clone(),
            bq: Some(t.clone()),
            bk: Some(t.clone()),
            bv: Some(t.clone()),
            q_norm: Some(t.clone()),
            k_norm: Some(t),
        }
    }

    #[test]
    fn map_keeps_the_structure_and_tied_output() {
        let w = LlamaWeights {
            embed: vec![1.0, 2.0, 3.0],
            layers: vec![layer(4.0), layer(5.0)],
            final_norm: vec![6.0],
            lm_head: None,
        };
        let sums = w.map(|t| Ok::<f32, ()>(t.iter().sum())).unwrap();
        assert_eq!(sums.embed, 6.0);
        assert_eq!((sums.layers[0].wq, sums.layers[1].w_down), (4.0, 5.0));
        assert_eq!(*sums.output(), 6.0); // tied: the embedding
        assert_eq!(w.map(|_| Err::<f32, &str>("full")).err(), Some("full"));
    }

    #[test]
    fn values_count_every_tensor_once() {
        let w = LlamaWeights {
            embed: vec![1.0; 10],
            layers: vec![layer(1.0), layer(2.0)],
            final_norm: vec![1.0; 2],
            lm_head: None,
        };
        // Each test layer has 14 one-value tensors.
        assert_eq!(w.values(), 10 + 2 + 2 * 14);
    }

    #[test]
    fn map_kinds_tells_matrices_from_norms_and_the_table() {
        let w = LlamaWeights {
            embed: vec![1.0],
            layers: vec![layer(2.0)],
            final_norm: vec![3.0],
            lm_head: Some(vec![4.0]),
        };
        let kinds = w.map_kinds(|_, kind| Ok::<_, ()>(kind)).unwrap();
        assert_eq!(kinds.embed, TensorKind::Embedding);
        assert_eq!(kinds.final_norm, TensorKind::Norm);
        assert_eq!(kinds.layers[0].attn_norm, TensorKind::Norm);
        assert_eq!(kinds.layers[0].mlp_norm, TensorKind::Norm);
        assert_eq!(kinds.layers[0].wq, TensorKind::Matrix);
        assert_eq!(kinds.layers[0].w_down, TensorKind::Matrix);
        assert_eq!(kinds.lm_head, Some(TensorKind::Matrix));
        assert_eq!(kinds.layers[0].bq, Some(TensorKind::Bias));
        assert_eq!(kinds.layers[0].k_norm, Some(TensorKind::Norm));
    }
}
