//! A Llama-layout model's weights (Llama, Qwen2, Qwen3, Qwen3.5's text
//! model), read through the `WeightSource` port and decoded to `f32` once at
//! load. Every tensor's shape is checked against the config, so a mismatched
//! file fails at load, not halfway through a forward pass.
//!
//! The structs are generic over what holds a tensor: `Vec<f32>` on the host
//! after loading, anything else (a size, a kind) through `map_kinds`.

use attunellm_core::{WeightSource, load_f32};
use attunellm_quant::DequantRegistry;

use crate::config::{Architecture, LayerKind, LlamaConfig};
use crate::error::ModelError;

/// Softmax attention's weights. Matrices keep PyTorch's `[out, in]` layout.
pub struct AttentionWeights<T = Vec<f32>> {
    pub wq: T,
    pub wk: T,
    pub wv: T,
    pub wo: T,
    /// Qwen2's biases on q, k and v.
    pub bq: Option<T>,
    pub bk: Option<T>,
    pub bv: Option<T>,
    /// Qwen3's RMSNorm weights over each query and key head (`head_dim`).
    pub q_norm: Option<T>,
    pub k_norm: Option<T>,
    /// Qwen3.5's output gate projection (`q_dim × hidden`): the second half
    /// of each head's rows in its `q_proj`.
    pub w_out_gate: Option<T>,
}

/// A Gated DeltaNet's weights (Qwen3.5's linear attention).
pub struct LinearWeights<T = Vec<f32>> {
    /// Queries, keys and values for the convolution: `conv_dim × hidden`.
    pub w_qkv: T,
    /// The output gate: `value_dim × hidden`.
    pub w_z: T,
    /// β and the decay's input: `n_v_heads × hidden` each.
    pub w_b: T,
    pub w_a: T,
    /// The depthwise convolution: `conv_dim × conv_kernel`.
    pub conv: T,
    /// Per value head: the decay rate's log, and the bias added to `a`.
    pub a_log: T,
    pub dt_bias: T,
    /// The gated RMSNorm's weights (`v_dim`, plain, not offsets from 1).
    pub norm: T,
    /// The output projection: `hidden × value_dim`.
    pub w_out: T,
}

/// What mixes tokens in one layer.
pub enum Mixer<T = Vec<f32>> {
    Attention(AttentionWeights<T>),
    Linear(LinearWeights<T>),
}

/// One layer: its token mixer, then the SwiGLU feed-forward.
pub struct LayerWeights<T = Vec<f32>> {
    pub attn_norm: T,
    pub mixer: Mixer<T>,
    /// The norm on the mixer's output before it joins the residual (Gemma).
    pub post_attn_norm: Option<T>,
    pub mlp_norm: T,
    pub w_gate: T,
    pub w_up: T,
    pub w_down: T,
    /// The norm on the feed-forward's output before it joins the residual
    /// (Gemma).
    pub post_mlp_norm: Option<T>,
}

pub struct LlamaWeights<T = Vec<f32>> {
    pub embed: T,
    pub layers: Vec<LayerWeights<T>>,
    pub final_norm: T,
    /// `None` when the output layer shares the embedding table (tied).
    pub lm_head: Option<T>,
}

/// Loads one tensor after checking its shape.
pub(crate) fn tensor(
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

/// Reads tensors by Hugging Face's names under one prefix.
struct Reader<'a> {
    source: &'a dyn WeightSource,
    registry: &'a DequantRegistry,
    /// `model.` for text models; `model.language_model.` for Qwen3.5, whose
    /// file also holds a vision tower.
    prefix: &'static str,
    /// RMSNorm weights stored as offsets from 1.
    zero_centered: bool,
}

impl Reader<'_> {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ModelError> {
        tensor(
            self.source,
            self.registry,
            &format!("{}{name}", self.prefix),
            shape,
        )
    }

    /// An RMSNorm's weights, as the plain scale `x̂ · w` uses.
    fn norm(&self, name: &str, len: usize) -> Result<Vec<f32>, ModelError> {
        let mut w = self.get(name, &[len])?;
        if self.zero_centered {
            w.iter_mut().for_each(|v| *v += 1.0);
        }
        Ok(w)
    }
}

/// Qwen3.5's `q_proj` rows hold, for each head, its query rows and then its
/// gate rows: they are split into the two matrices.
fn split_query_gate(
    both: &[f32],
    n_heads: usize,
    head_dim: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>) {
    let head = head_dim * d;
    let (mut q, mut gate) = (
        Vec::with_capacity(n_heads * head),
        Vec::with_capacity(n_heads * head),
    );
    for h in both.chunks_exact(2 * head) {
        q.extend_from_slice(&h[..head]);
        gate.extend_from_slice(&h[head..]);
    }
    (q, gate)
}

impl LlamaWeights {
    /// Reads every tensor the model needs, using Hugging Face's names.
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &LlamaConfig,
    ) -> Result<Self, ModelError> {
        // A model saved whole has `model.`; one inside a model with another
        // modality has `model.language_model.` (Qwen3.5, Qwen3-ASR),
        // `language_model.model.` (Voxtral, its output layer then
        // `language_model.lm_head`) or `language_model.` (Hima, as
        // converted); a bare decoder (Qwen3Model, as sentence-transformers
        // saves Qwen3-Embedding) has none.
        let prefix = [
            "model.",
            "model.language_model.",
            "language_model.model.",
            "text_decoder.model.",
            "language_model.",
            "",
        ]
        .into_iter()
        .find(|p| {
            source
                .tensor_info(&format!("{p}embed_tokens.weight"))
                .is_ok()
        })
        .unwrap_or(if c.architecture == Architecture::Qwen35 {
            "model.language_model."
        } else {
            "model."
        });
        let r = Reader {
            source,
            registry,
            prefix,
            zero_centered: c.zero_centered_norms,
        };
        let (d, ff) = (c.hidden_size, c.intermediate_size);
        let mut layers = Vec::with_capacity(c.n_layers);
        for (i, kind) in c.layer_kinds.iter().enumerate() {
            let p = format!("layers.{i}");
            let mixer = match kind {
                LayerKind::Attention => Mixer::Attention(attention(&r, c, &p)?),
                LayerKind::Linear => Mixer::Linear(linear(&r, c, &p)?),
            };
            // Gemma's post_attention_layernorm is the norm after attention;
            // its pre_feedforward_layernorm is the usual one before the MLP.
            let norm = |n: &str| r.norm(&format!("{p}.{n}.weight"), d);
            let (post_attn_norm, mlp_norm, post_mlp_norm) = if c.sandwich_norms {
                (
                    Some(norm("post_attention_layernorm")?),
                    norm("pre_feedforward_layernorm")?,
                    Some(norm("post_feedforward_layernorm")?),
                )
            } else {
                (None, norm("post_attention_layernorm")?, None)
            };
            layers.push(LayerWeights {
                attn_norm: norm("input_layernorm")?,
                mixer,
                post_attn_norm,
                mlp_norm,
                w_gate: r.get(&format!("{p}.mlp.gate_proj.weight"), &[ff, d])?,
                w_up: r.get(&format!("{p}.mlp.up_proj.weight"), &[ff, d])?,
                w_down: r.get(&format!("{p}.mlp.down_proj.weight"), &[d, ff])?,
                post_mlp_norm,
            });
        }
        let lm_head = if c.tie_word_embeddings {
            None
        } else {
            let name = if prefix == "language_model.model." {
                "language_model.lm_head.weight"
            } else {
                "lm_head.weight"
            };
            Some(tensor(source, registry, name, &[c.vocab_size, d])?)
        };
        Ok(Self {
            embed: r.get("embed_tokens.weight", &[c.vocab_size, d])?,
            layers,
            final_norm: r.norm("norm.weight", d)?,
            lm_head,
        })
    }
}

fn attention(r: &Reader<'_>, c: &LlamaConfig, p: &str) -> Result<AttentionWeights, ModelError> {
    let (d, q, kv, hd) = (c.hidden_size, c.q_dim(), c.kv_dim(), c.head_dim);
    let name = |t: &str| format!("{p}.self_attn.{t}");
    let (wq, w_out_gate) = if c.attn_output_gate {
        let both = r.get(&name("q_proj.weight"), &[2 * q, d])?;
        let (wq, gate) = split_query_gate(&both, c.n_heads, hd, d);
        (wq, Some(gate))
    } else {
        (r.get(&name("q_proj.weight"), &[q, d])?, None)
    };
    let bias = c.attention_bias;
    Ok(AttentionWeights {
        wq,
        wk: r.get(&name("k_proj.weight"), &[kv, d])?,
        wv: r.get(&name("v_proj.weight"), &[kv, d])?,
        wo: r.get(&name("o_proj.weight"), &[d, q])?,
        bq: optional(bias, || r.get(&name("q_proj.bias"), &[q]))?,
        bk: optional(bias, || r.get(&name("k_proj.bias"), &[kv]))?,
        bv: optional(bias, || r.get(&name("v_proj.bias"), &[kv]))?,
        q_norm: optional(c.qk_norm, || r.norm(&name("q_norm.weight"), hd))?,
        k_norm: optional(c.qk_norm, || r.norm(&name("k_norm.weight"), hd))?,
        w_out_gate,
    })
}

fn linear(r: &Reader<'_>, c: &LlamaConfig, p: &str) -> Result<LinearWeights, ModelError> {
    let net = c
        .delta_net
        .ok_or_else(|| ModelError::Config("a linear layer without its shape".to_string()))?;
    let d = c.hidden_size;
    let (conv, value, nv) = (net.conv_dim(), net.value_dim(), net.n_v_heads);
    let name = |t: &str| format!("{p}.linear_attn.{t}");
    Ok(LinearWeights {
        w_qkv: r.get(&name("in_proj_qkv.weight"), &[conv, d])?,
        w_z: r.get(&name("in_proj_z.weight"), &[value, d])?,
        w_b: r.get(&name("in_proj_b.weight"), &[nv, d])?,
        w_a: r.get(&name("in_proj_a.weight"), &[nv, d])?,
        conv: r.get(&name("conv1d.weight"), &[conv, 1, net.conv_kernel])?,
        a_log: r.get(&name("A_log"), &[nv])?,
        dt_bias: r.get(&name("dt_bias"), &[nv])?,
        norm: r.get(&name("norm.weight"), &[net.v_dim])?,
        w_out: r.get(&name("out_proj.weight"), &[d, value])?,
    })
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
    /// A small per-channel or per-head parameter read in f32: a
    /// convolution's taps, a decay rate.
    Small,
}

impl LlamaWeights {
    /// Every weight value, all tensors together: the model's size in values.
    pub fn values(&self) -> usize {
        let mut total = 0;
        self.map_kinds(|t, _| {
            total += t.len();
            Ok::<(), ()>(())
        })
        .unwrap_or_else(|()| unreachable!());
        total
    }
}

impl<T> LlamaWeights<T> {
    /// The output layer: its own matrix, or the embedding table when tied.
    pub fn output(&self) -> &T {
        self.lm_head.as_ref().unwrap_or(&self.embed)
    }

    /// Applies `f` to every tensor and keeps the structure.
    pub fn map<U, E>(&self, mut f: impl FnMut(&T) -> Result<U, E>) -> Result<LlamaWeights<U>, E> {
        self.map_kinds(|t, _| f(t))
    }

    /// `map`, also telling `f` what each tensor is, so matrices can be stored
    /// differently from norms and the embedding table.
    pub fn map_kinds<U, E>(
        &self,
        mut f: impl FnMut(&T, TensorKind) -> Result<U, E>,
    ) -> Result<LlamaWeights<U>, E> {
        use TensorKind::{Bias, Embedding, Matrix, Norm, Small};
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let mixer = match &l.mixer {
                Mixer::Attention(a) => {
                    let mut opt = |t: &Option<T>, kind| t.as_ref().map(|t| f(t, kind)).transpose();
                    let (bq, bk, bv) = (opt(&a.bq, Bias)?, opt(&a.bk, Bias)?, opt(&a.bv, Bias)?);
                    let (q_norm, k_norm) = (opt(&a.q_norm, Norm)?, opt(&a.k_norm, Norm)?);
                    let w_out_gate = opt(&a.w_out_gate, Matrix)?;
                    Mixer::Attention(AttentionWeights {
                        wq: f(&a.wq, Matrix)?,
                        wk: f(&a.wk, Matrix)?,
                        wv: f(&a.wv, Matrix)?,
                        wo: f(&a.wo, Matrix)?,
                        bq,
                        bk,
                        bv,
                        q_norm,
                        k_norm,
                        w_out_gate,
                    })
                }
                Mixer::Linear(w) => Mixer::Linear(LinearWeights {
                    w_qkv: f(&w.w_qkv, Matrix)?,
                    w_z: f(&w.w_z, Matrix)?,
                    w_b: f(&w.w_b, Matrix)?,
                    w_a: f(&w.w_a, Matrix)?,
                    conv: f(&w.conv, Small)?,
                    a_log: f(&w.a_log, Small)?,
                    dt_bias: f(&w.dt_bias, Small)?,
                    norm: f(&w.norm, Norm)?,
                    w_out: f(&w.w_out, Matrix)?,
                }),
            };
            let post_attn_norm = match &l.post_attn_norm {
                Some(t) => Some(f(t, Norm)?),
                None => None,
            };
            let post_mlp_norm = match &l.post_mlp_norm {
                Some(t) => Some(f(t, Norm)?),
                None => None,
            };
            layers.push(LayerWeights {
                attn_norm: f(&l.attn_norm, Norm)?,
                mixer,
                post_attn_norm,
                mlp_norm: f(&l.mlp_norm, Norm)?,
                w_gate: f(&l.w_gate, Matrix)?,
                w_up: f(&l.w_up, Matrix)?,
                w_down: f(&l.w_down, Matrix)?,
                post_mlp_norm,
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
            mixer: Mixer::Attention(AttentionWeights {
                wq: t.clone(),
                wk: t.clone(),
                wv: t.clone(),
                wo: t.clone(),
                bq: Some(t.clone()),
                bk: Some(t.clone()),
                bv: Some(t.clone()),
                q_norm: Some(t.clone()),
                k_norm: Some(t.clone()),
                w_out_gate: None,
            }),
            post_attn_norm: None,
            mlp_norm: t.clone(),
            w_gate: t.clone(),
            w_up: t.clone(),
            w_down: t,
            post_mlp_norm: None,
        }
    }

    fn linear_layer(v: f32) -> LayerWeights {
        let t = vec![v];
        LayerWeights {
            attn_norm: t.clone(),
            mixer: Mixer::Linear(LinearWeights {
                w_qkv: t.clone(),
                w_z: t.clone(),
                w_b: t.clone(),
                w_a: t.clone(),
                conv: t.clone(),
                a_log: t.clone(),
                dt_bias: t.clone(),
                norm: t.clone(),
                w_out: t.clone(),
            }),
            post_attn_norm: None,
            mlp_norm: t.clone(),
            w_gate: t.clone(),
            w_up: t.clone(),
            w_down: t,
            post_mlp_norm: None,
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
        let Mixer::Attention(a) = &sums.layers[0].mixer else {
            panic!("an attention layer")
        };
        assert_eq!((a.wq, sums.layers[1].w_down), (4.0, 5.0));
        assert_eq!(*sums.output(), 6.0); // tied: the embedding
        assert_eq!(w.map(|_| Err::<f32, &str>("full")).err(), Some("full"));
    }

    #[test]
    fn values_count_every_tensor_once() {
        let w = LlamaWeights {
            embed: vec![1.0; 10],
            layers: vec![layer(1.0), layer(2.0), linear_layer(3.0)],
            final_norm: vec![1.0; 2],
            lm_head: None,
        };
        // An attention test layer has 14 one-value tensors, a linear one 14.
        assert_eq!(w.values(), 10 + 2 + 3 * 14);
    }

    #[test]
    fn map_kinds_tells_matrices_from_norms_and_the_table() {
        let w = LlamaWeights {
            embed: vec![1.0],
            layers: vec![layer(2.0), linear_layer(3.0)],
            final_norm: vec![3.0],
            lm_head: Some(vec![4.0]),
        };
        let kinds = w.map_kinds(|_, kind| Ok::<_, ()>(kind)).unwrap();
        assert_eq!(kinds.embed, TensorKind::Embedding);
        assert_eq!(kinds.final_norm, TensorKind::Norm);
        assert_eq!(kinds.layers[0].attn_norm, TensorKind::Norm);
        assert_eq!(kinds.layers[0].mlp_norm, TensorKind::Norm);
        let Mixer::Attention(a) = &kinds.layers[0].mixer else {
            panic!("an attention layer")
        };
        assert_eq!(a.wq, TensorKind::Matrix);
        assert_eq!(a.bq, Some(TensorKind::Bias));
        assert_eq!(a.k_norm, Some(TensorKind::Norm));
        let Mixer::Linear(l) = &kinds.layers[1].mixer else {
            panic!("a linear layer")
        };
        assert_eq!(
            (l.w_qkv, l.conv, l.a_log),
            (TensorKind::Matrix, TensorKind::Small, TensorKind::Small)
        );
        assert_eq!(kinds.layers[0].w_down, TensorKind::Matrix);
        assert_eq!(kinds.lm_head, Some(TensorKind::Matrix));
    }

    #[test]
    fn a_query_gate_projection_splits_by_head() {
        // 2 heads of 2 values, hidden 1: rows q0 q0 g0 g0 q1 q1 g1 g1.
        let both = [1.0, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0];
        let (q, g) = split_query_gate(&both, 2, 2, 1);
        assert_eq!(q, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(g, [10.0, 20.0, 30.0, 40.0]);
    }
}
