//! A Llama-layout model's weights (Llama, Qwen2, Qwen3, Qwen3.5's text
//! model), read through the `WeightSource` port and decoded to `f32` once at
//! load. Every tensor's shape is checked against the config, so a mismatched
//! file fails at load, not halfway through a forward pass.
//!
//! The structs are generic over what holds a tensor: `Vec<f32>` on the host
//! after loading, anything else (a size, a kind) through `map_kinds`; and
//! over what holds a weight matrix (`M`): the same, or a `Matrix`, dense or
//! as a quantized checkpoint stores it.

use std::sync::Arc;

use attunellm_core::{WeightSource, f16_to_f32, f32_to_f16, load_f32};
use attunellm_quant::{DequantRegistry, NumberFormat};

use crate::config::{
    Architecture, LatentAttention, LayerKind, LlamaConfig, MoeConfig, SourceConfig,
};
use crate::drafter::Drafter;
use crate::error::ModelError;
use crate::matrix::{CheckpointQuant, Matrix, load_matrix, load_stack, load_turned_stack, raw};
use crate::ngram::{NgramConfig, NgramTable};

/// A layer as `LlamaWeightSet` hands it over: matrices dense or quantized.
pub type LoadedLayer = LayerWeights<Vec<f32>, Matrix>;

/// Softmax attention's weights. Matrices keep PyTorch's `[out, in]` layout.
#[derive(Clone)]
pub struct AttentionWeights<T = Vec<f32>, M = T> {
    pub wq: M,
    /// Empty in a layer that reads another layer's keys and values (Gemma
    /// 3n's and 4's KV sharing).
    pub wk: M,
    pub wv: M,
    pub wo: M,
    /// Qwen2's biases on q, k and v.
    pub bq: Option<T>,
    pub bk: Option<T>,
    pub bv: Option<T>,
    /// Qwen3's RMSNorm weights over each query and key head (`head_dim`).
    pub q_norm: Option<T>,
    pub k_norm: Option<T>,
    /// Qwen3.5's output gate projection (`q_dim × hidden`): the second half
    /// of each head's rows in its `q_proj`.
    pub w_out_gate: Option<M>,
    /// The indexer that picks what a token sees (Qwen4).
    pub index: Option<IndexWeights<T, M>>,
    /// The other halves of latent attention's projections (Mistral 4).
    pub latent: Option<LatentWeights<T, M>>,
}

/// Latent attention's weights beside `AttentionWeights`', whose `wq` then
/// makes the queries of `query`'s values, whose `wk` makes the values rotary
/// turns and the latent, and whose `wv` is empty.
#[derive(Clone)]
pub struct LatentWeights<T = Vec<f32>, M = T> {
    /// What makes the values queries are made of, and their norm.
    pub query: Option<(M, T)>,
    /// The latents' norm.
    pub norm: T,
    /// Each head's matrix of keys and of values, `HeadMatmul`'s: a query's
    /// still values to a latent's, and a latent's to a value's.
    pub keys: T,
    pub values: T,
}

/// The indexer of a layer's sparse attention (`BlockIndex`).
#[derive(Clone)]
pub struct IndexWeights<T = Vec<f32>, M = T> {
    /// The query heads' projections and the key's, one above another in one
    /// matrix or two: `(heads + 1)·dim × hidden`.
    pub qk: Vec<M>,
    /// RMSNorm weights over a query head and over a block's key (`dim`).
    pub q_norm: T,
    pub k_norm: T,
}

/// A hyper-connection in front of a block of a Qwen4 layer: the gates its
/// input is mixed with, and the gains its output joins the streams by. Its
/// norm, a value for each of a row's `streams · hidden`, is the block's
/// (`attn_norm`, `mlp_norm`, and the model's `final_norm`).
#[derive(Clone)]
pub struct HyperWeights<M = Vec<f32>> {
    /// To the low rank, and below it the gains (none before the output
    /// layer), in one matrix or two: `rank + streams` rows.
    pub down: Vec<M>,
    /// And back: `streams·hidden × rank`.
    pub up: M,
}

/// A Qwen4 layer's n-gram embeddings: how much of a token's each stream takes.
#[derive(Clone)]
pub struct NgramWeights<T = Vec<f32>, M = T> {
    /// `streams·hidden × dim` and `hidden × dim`.
    pub key: M,
    pub value: M,
    /// RMSNorms over each stream, of the keys, the residual and the gated
    /// values.
    pub key_norm: T,
    pub query_norm: T,
    pub conv_norm: T,
    /// The convolution's taps: `streams·hidden × kernel`.
    pub conv: T,
}

/// A Gated DeltaNet's weights (Qwen3.5's linear attention).
#[derive(Clone)]
pub struct LinearWeights<T = Vec<f32>, M = T> {
    /// Queries, keys and values for the convolution: `conv_dim × hidden`.
    pub w_qkv: M,
    /// The output gate: `value_dim × hidden`.
    pub w_z: M,
    /// β and the decay's input: `n_v_heads × hidden` each.
    pub w_b: M,
    pub w_a: M,
    /// The depthwise convolution: `conv_dim × conv_kernel`.
    pub conv: T,
    /// Per value head: the decay rate's log, and the bias added to `a`.
    pub a_log: T,
    pub dt_bias: T,
    /// The gated RMSNorm's weights (`v_dim`, plain, not offsets from 1).
    pub norm: T,
    /// The output projection: `hidden × value_dim`.
    pub w_out: M,
}

/// An RG-LRU layer's weights (RecurrentGemma): `w_out · (lru(x) · gelu(y))`.
#[derive(Clone)]
pub struct RecurrenceWeights<T = Vec<f32>, M = T> {
    /// What goes through the unit, and what gates it: `width × hidden` each,
    /// and their biases.
    pub w_x: M,
    pub w_y: M,
    pub b_x: T,
    pub b_y: T,
    /// `RgLruWeights`.
    pub conv: T,
    pub conv_bias: T,
    pub gates: T,
    pub gate_bias: T,
    pub decay: T,
    /// `hidden × width`.
    pub w_out: M,
}

/// What mixes tokens in one layer.
#[derive(Clone)]
pub enum Mixer<T = Vec<f32>, M = T> {
    Attention(AttentionWeights<T, M>),
    Linear(LinearWeights<T, M>),
    Recurrence(RecurrenceWeights<T, M>),
}

/// Biases on what a layer's halves give, and on its feed-forward's inner
/// values (RecurrentGemma).
#[derive(Clone)]
pub struct LayerBiases<T = Vec<f32>> {
    /// On the mixer's output, and the feed-forward's.
    pub mixed: T,
    pub down: T,
    /// On the gate's values, then the others'.
    pub gate_up: T,
}

/// A gated feed-forward (SwiGLU, or GeGLU): `down · (act(gate · x) · up · x)`.
#[derive(Clone, Debug)]
pub struct Mlp<M> {
    pub gate: M,
    pub up: M,
    pub down: M,
}

impl<M> Mlp<M> {
    fn map<N, E>(self, mut f: impl FnMut(M) -> Result<N, E>) -> Result<Mlp<N>, E> {
        Ok(Mlp {
            gate: f(self.gate)?,
            up: f(self.up)?,
            down: f(self.down)?,
        })
    }

    fn as_ref(&self) -> Mlp<&M> {
        Mlp {
            gate: &self.gate,
            up: &self.up,
            down: &self.down,
        }
    }
}

/// A layer's mixture of experts.
#[derive(Clone)]
pub struct MoeWeights<T = Vec<f32>, M = T> {
    /// A score an expert: `experts × hidden`.
    pub router: T,
    /// Empty in a `LlamaWeightSet`'s layer: they come from its `experts`.
    pub experts: Vec<Mlp<M>>,
    /// The gate of the expert every token goes to (the layer's `mlp`):
    /// `1 × hidden`.
    pub shared_gate: Option<T>,
    pub norms: Option<MoeNorms<T>>,
}

/// The norms around a Gemma 4 layer's experts: RMSNorm weights of `hidden`
/// values, but for `scale`.
#[derive(Clone)]
pub struct MoeNorms<T = Vec<f32>> {
    /// On the router's input: its learned scale over √hidden.
    pub router: T,
    /// On the experts' input.
    pub input: T,
    /// On the feed-forward beside them, and on the experts' sum.
    pub beside: T,
    pub sum: T,
    /// What each expert's normalized weight is multiplied by.
    pub scale: T,
}

/// One layer: its token mixer, then its feed-forward.
#[derive(Clone)]
pub struct LayerWeights<T = Vec<f32>, M = T> {
    pub attn_norm: T,
    pub mixer: Mixer<T, M>,
    /// The norm on the mixer's output before it joins the residual (Gemma).
    pub post_attn_norm: Option<T>,
    pub mlp_norm: T,
    /// The feed-forward every token goes through (in a mixture of experts,
    /// the shared expert, if it has one).
    pub mlp: Option<Mlp<M>>,
    pub moe: Option<MoeWeights<T, M>>,
    /// The norm on the feed-forward's output before it joins the residual
    /// (Gemma).
    pub post_mlp_norm: Option<T>,
    /// Gemma 3n's and 4's per-layer input, added after the feed-forward.
    pub ple: Option<LayerPle<T, M>>,
    /// Gemma 4's scalar on the layer's output (one value).
    pub scalar: Option<T>,
    /// Gemma 3n's AltUp around the layer.
    pub altup: Option<LayerAltUp<T>>,
    /// Gemma 3n's LAuReL beside attention.
    pub laurel: Option<Laurel<T, M>>,
    /// Qwen4's hyper-connections before the mixer and the feed-forward.
    pub hyper: Option<[HyperWeights<M>; 2]>,
    /// Qwen4's n-gram embeddings, before both.
    pub ngram: Option<NgramWeights<T, M>>,
    pub biases: Option<LayerBiases<T>>,
}

impl<M> HyperWeights<M> {
    fn map<N, E>(self, mut f: impl FnMut(M) -> Result<N, E>) -> Result<HyperWeights<N>, E> {
        Ok(HyperWeights {
            down: (self.down.into_iter())
                .map(&mut f)
                .collect::<Result<_, _>>()?,
            up: f(self.up)?,
        })
    }

    fn as_ref(&self) -> HyperWeights<&M> {
        HyperWeights {
            down: self.down.iter().collect(),
            up: &self.up,
        }
    }
}

/// Gemma 3n's and 4's per-layer input in one layer: `x += norm(proj(gelu(gate
/// · x) · input))`, the input being the layer's slice of the per-layer
/// inputs.
#[derive(Clone)]
pub struct LayerPle<T = Vec<f32>, M = T> {
    /// `dim × hidden`.
    pub gate: M,
    /// `hidden × dim`.
    pub proj: M,
    /// The RMSNorm after the projection (`hidden`).
    pub norm: T,
}

/// Gemma 3n's AltUp in one layer, over `k` streams.
#[derive(Clone)]
pub struct LayerAltUp<T = Vec<f32>> {
    /// The router's RMSNorm (`hidden`) and projection (`k × hidden`).
    pub router_norm: T,
    pub router: T,
    /// Prediction coefficients from the router's `k` outputs: `k² × k`.
    pub prediction: T,
    /// Correction coefficients: `k × k`.
    pub correction: T,
    /// The corrected stream 0's per-channel scale before the per-layer
    /// input (`hidden`).
    pub output_scale: T,
}

/// Gemma 3n's LAuReL: `x + norm(right · left · x)`.
#[derive(Clone)]
pub struct Laurel<T = Vec<f32>, M = T> {
    /// `rank × hidden`, `hidden × rank`, and the norm (`hidden`).
    pub left: M,
    pub right: M,
    pub norm: T,
}

impl<T, M> LayerWeights<T, M> {
    /// The same layer with each weight matrix replaced by `f` of it.
    pub fn map_matrices<N, E>(
        self,
        mut f: impl FnMut(M) -> Result<N, E>,
    ) -> Result<LayerWeights<T, N>, E> {
        let mixer = match self.mixer {
            Mixer::Attention(a) => Mixer::Attention(AttentionWeights {
                wq: f(a.wq)?,
                wk: f(a.wk)?,
                wv: f(a.wv)?,
                wo: f(a.wo)?,
                bq: a.bq,
                bk: a.bk,
                bv: a.bv,
                q_norm: a.q_norm,
                k_norm: a.k_norm,
                w_out_gate: a.w_out_gate.map(&mut f).transpose()?,
                index: match a.index {
                    Some(i) => Some(IndexWeights {
                        qk: i.qk.into_iter().map(&mut f).collect::<Result<_, _>>()?,
                        q_norm: i.q_norm,
                        k_norm: i.k_norm,
                    }),
                    None => None,
                },
                latent: match a.latent {
                    Some(l) => Some(LatentWeights {
                        query: match l.query {
                            Some((w, norm)) => Some((f(w)?, norm)),
                            None => None,
                        },
                        norm: l.norm,
                        keys: l.keys,
                        values: l.values,
                    }),
                    None => None,
                },
            }),
            Mixer::Linear(w) => Mixer::Linear(LinearWeights {
                w_qkv: f(w.w_qkv)?,
                w_z: f(w.w_z)?,
                w_b: f(w.w_b)?,
                w_a: f(w.w_a)?,
                conv: w.conv,
                a_log: w.a_log,
                dt_bias: w.dt_bias,
                norm: w.norm,
                w_out: f(w.w_out)?,
            }),
            Mixer::Recurrence(w) => Mixer::Recurrence(RecurrenceWeights {
                w_x: f(w.w_x)?,
                w_y: f(w.w_y)?,
                b_x: w.b_x,
                b_y: w.b_y,
                conv: w.conv,
                conv_bias: w.conv_bias,
                gates: w.gates,
                gate_bias: w.gate_bias,
                decay: w.decay,
                w_out: f(w.w_out)?,
            }),
        };
        Ok(LayerWeights {
            biases: self.biases,
            attn_norm: self.attn_norm,
            mixer,
            post_attn_norm: self.post_attn_norm,
            mlp_norm: self.mlp_norm,
            mlp: self.mlp.map(|m| m.map(&mut f)).transpose()?,
            moe: match self.moe {
                Some(m) => Some(MoeWeights {
                    router: m.router,
                    experts: m
                        .experts
                        .into_iter()
                        .map(|e| e.map(&mut f))
                        .collect::<Result<_, _>>()?,
                    shared_gate: m.shared_gate,
                    norms: m.norms,
                }),
                None => None,
            },
            post_mlp_norm: self.post_mlp_norm,
            ple: match self.ple {
                Some(p) => Some(LayerPle {
                    gate: f(p.gate)?,
                    proj: f(p.proj)?,
                    norm: p.norm,
                }),
                None => None,
            },
            scalar: self.scalar,
            altup: self.altup,
            laurel: match self.laurel {
                Some(l) => Some(Laurel {
                    left: f(l.left)?,
                    right: f(l.right)?,
                    norm: l.norm,
                }),
                None => None,
            },
            hyper: match self.hyper {
                Some([mixer, mlp]) => Some([mixer.map(&mut f)?, mlp.map(&mut f)?]),
                None => None,
            },
            ngram: match self.ngram {
                Some(n) => Some(NgramWeights {
                    key: f(n.key)?,
                    value: f(n.value)?,
                    key_norm: n.key_norm,
                    query_norm: n.query_norm,
                    conv_norm: n.conv_norm,
                    conv: n.conv,
                }),
                None => None,
            },
        })
    }
}

/// Gemma 3n's and 4's per-layer inputs, before the layers: for each layer,
/// `(norm(projection_l · x / √hidden) + table_l[token] · √dim) / √2`.
#[derive(Clone)]
pub struct PleWeights<T = Vec<f32>> {
    /// `(layers × dim) × hidden`: layer `l`'s projection is rows
    /// `l·dim..(l+1)·dim`.
    pub projection: T,
    /// The RMSNorm over each layer's `dim` values.
    pub norm: T,
    /// The token tables, as stored, if the model has them.
    pub tables: Option<Arc<PleTables>>,
}

/// Gemma 4's per-layer token tables: for each layer, `vocab` rows of `dim`
/// values. Kept in half precision when the file holds halves or bfloat16
/// (which becomes f16 exactly within f16's range): E4B's 2.8 billion
/// values would take 11 GB of host memory as f32.
pub struct PleTables {
    pub vocab: usize,
    pub dim: usize,
    pub layers: Vec<TableData>,
}

/// One table's values.
pub enum TableData {
    F32(Vec<f32>),
    /// f16 bits.
    F16(Vec<u16>),
}

impl TableData {
    pub fn len(&self) -> usize {
        match self {
            TableData::F32(v) => v.len(),
            TableData::F16(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Value `i` as f32.
    pub fn get(&self, i: usize) -> f32 {
        match self {
            TableData::F32(v) => v[i],
            TableData::F16(v) => f16_to_f32(v[i]),
        }
    }

    /// Rows `start..start + n` of `dim` values as f32, times `scale`, into `out`.
    pub fn rows_into(&self, row: usize, dim: usize, scale: f32, out: &mut [f32]) {
        let at = row * dim;
        match self {
            TableData::F32(v) => {
                for (o, x) in out.iter_mut().zip(&v[at..at + dim]) {
                    *o = x * scale;
                }
            }
            TableData::F16(v) => {
                for (o, &x) in out.iter_mut().zip(&v[at..at + dim]) {
                    *o = f16_to_f32(x) * scale;
                }
            }
        }
    }

    /// Every value as f32, times `scale` (for an upload).
    pub fn to_f32(&self, scale: f32) -> Vec<f32> {
        match self {
            TableData::F32(v) => v.iter().map(|x| x * scale).collect(),
            TableData::F16(v) => v.iter().map(|&x| f16_to_f32(x) * scale).collect(),
        }
    }
}

impl PleTables {
    /// Every value in every table.
    pub fn values(&self) -> usize {
        self.layers.iter().map(TableData::len).sum()
    }

    /// Reads `[vocab, layers × dim]` and splits it into one table per layer:
    /// straight from the file's bytes when they are f32, f16 or bf16; any
    /// other format (a quantized file's) through the registry's decoder, as
    /// every other tensor is read.
    fn read(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        name: &str,
        vocab: usize,
        layers: usize,
        dim: usize,
    ) -> Result<Self, ModelError> {
        let info = source.tensor_info(name)?;
        let width = layers * dim;
        if info.shape != [vocab, width] {
            return Err(ModelError::Shape {
                name: name.to_string(),
                expected: vec![vocab, width],
                got: info.shape.clone(),
            });
        }
        let format = info.format;
        let bytes = source.tensor_bytes(name)?;
        let size = match format {
            NumberFormat::F32 => 4,
            NumberFormat::F16 | NumberFormat::Bf16 => 2,
            _ => {
                let all = load_f32(source, registry, name)?;
                let tables = (0..layers)
                    .map(|l| {
                        TableData::F16(
                            all.chunks_exact(width)
                                .flat_map(|row| &row[l * dim..(l + 1) * dim])
                                .map(|&v| f32_to_f16(v))
                                .collect(),
                        )
                    })
                    .collect();
                return Ok(Self {
                    vocab,
                    dim,
                    layers: tables,
                });
            }
        };
        if bytes.len() != vocab * width * size {
            return Err(ModelError::Config(format!(
                "{name}: {} bytes for {vocab} × {width} values",
                bytes.len()
            )));
        }
        let value = |i: usize| -> [u8; 4] {
            let mut b = [0u8; 4];
            b[..size].copy_from_slice(&bytes[i * size..(i + 1) * size]);
            b
        };
        let tables = (0..layers)
            .map(|l| {
                let at = |v: usize, j: usize| v * width + l * dim + j;
                match format {
                    NumberFormat::F32 => TableData::F32(
                        (0..vocab * dim)
                            .map(|i| f32::from_le_bytes(value(at(i / dim, i % dim))))
                            .collect(),
                    ),
                    NumberFormat::F16 => TableData::F16(
                        (0..vocab * dim)
                            .map(|i| {
                                let b = value(at(i / dim, i % dim));
                                u16::from_le_bytes([b[0], b[1]])
                            })
                            .collect(),
                    ),
                    _ => TableData::F16(
                        (0..vocab * dim)
                            .map(|i| {
                                let b = value(at(i / dim, i % dim));
                                let bits = u32::from(u16::from_le_bytes([b[0], b[1]])) << 16;
                                f32_to_f16(f32::from_bits(bits))
                            })
                            .collect(),
                    ),
                }
            })
            .collect();
        Ok(Self {
            vocab,
            dim,
            layers: tables,
        })
    }
}

/// What a model that writes blocks makes of its last guess at one: a norm
/// and a feed-forward over the mean of the embeddings it thinks likely.
#[derive(Clone, Debug)]
pub struct Conditioning {
    pub norm: Vec<f32>,
    pub mlp: Mlp<Matrix>,
}

/// A decoder's attention to an encoder's states, between its attention to its
/// own text and its feed-forward (the first T5Gemma): the norms before and
/// after it, and its projections, keys and values from the encoder's width.
#[derive(Clone, Debug)]
pub struct CrossWeights {
    pub norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub wq: Matrix,
    pub wk: Matrix,
    pub wv: Matrix,
    pub wo: Matrix,
}

pub struct LlamaWeights<T = Vec<f32>> {
    pub embed: T,
    pub layers: Vec<LayerWeights<T>>,
    pub final_norm: T,
    /// `None` when the output layer shares the embedding table (tied).
    pub lm_head: Option<T>,
    /// Gemma 3n's and 4's per-layer inputs.
    pub ple: Option<PleWeights<T>>,
    /// Gemma 3n: the projections of the embeddings into AltUp streams 1 to
    /// k - 1, and of those streams back at the end (`hidden × hidden`).
    pub altup_in: Vec<T>,
    pub altup_out: Vec<T>,
    /// Qwen4: what mixes the streams for the output layer.
    pub mixer: Option<HyperWeights<T>>,
    /// Qwen4: the table of each of the config's `ngrams`.
    pub ngrams: Vec<Arc<NgramTable>>,
    /// DiffusionGemma's.
    pub conditioning: Option<Conditioning>,
    /// T5Gemma's encoder, and each layer's attention to it where that is apart.
    pub encoder: Option<Arc<LlamaWeights>>,
    pub cross: Vec<CrossWeights>,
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
    /// How the checkpoint stores its matrices.
    quant: CheckpointQuant,
    /// What the checkpoint calls parts of names, for what the others do.
    names: &'static [(&'static str, &'static str)],
}

impl Reader<'_> {
    /// The weight matrix `{name}.weight`, `[out, in]`, as the checkpoint
    /// stores it.
    fn matrix(&self, name: &str, shape: [usize; 2]) -> Result<Matrix, ModelError> {
        load_matrix(
            self.source,
            self.registry,
            &self.quant,
            &self.full(name),
            shape,
        )
    }

    /// The checkpoint's name for the decoder's tensor `name`.
    fn full(&self, name: &str) -> String {
        let parts = self.names.iter();
        let name = parts.fold(name.to_string(), |n, (of, own)| n.replace(of, own));
        format!("{}{name}", self.prefix)
    }

    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ModelError> {
        tensor(self.source, self.registry, &self.full(name), shape)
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

/// The rows of `m` (`cols` values each) in `ranges`, one range after another:
/// as `m` is stored, or as values where a block of it has rows of two.
fn pick_rows(m: &Matrix, ranges: &[std::ops::Range<usize>], cols: usize) -> Matrix {
    let picked = match m {
        Matrix::Quantized(q) => q.select_rows(ranges.iter().cloned()),
        Matrix::Dense(_) => None,
    };
    if let Some(q) = picked {
        return Matrix::Quantized(q);
    }
    let of = |all: &[f32]| {
        let rows = ranges.iter().map(|r| &all[r.start * cols..r.end * cols]);
        rows.collect::<Vec<_>>().concat()
    };
    Matrix::Dense(match m {
        Matrix::Dense(all) => of(all),
        Matrix::Quantized(q) => of(&q.dequantize()),
    })
}

/// Rows that each of `heads` heads has the same parts of, one head after
/// another: `parts[which]` rows of every head.
fn part_of_heads(heads: usize, parts: &[usize], which: usize) -> Vec<std::ops::Range<usize>> {
    let (each, before): (usize, usize) = (parts.iter().sum(), parts[..which].iter().sum());
    (0..heads)
        .map(|h| h * each + before..h * each + before + parts[which])
        .collect()
}

/// Whether the checkpoint was converted by MLX, whose convolutions have their
/// channels last and whose RMSNorms have no 1 of their own.
fn from_mlx(source: &dyn WeightSource, prefix: &str, c: &LlamaConfig) -> bool {
    let first = c.layer_kinds.iter().position(|k| *k == LayerKind::Linear);
    first.is_some_and(|i| {
        let name = format!("{prefix}layers.{i}.linear_attn.conv1d.weight");
        source
            .tensor_info(&name)
            .is_ok_and(|t| matches!(t.shape[..], [_, taps, 1] if taps > 1))
    })
}

/// RecurrentGemma's names of a layer's parts for the others'.
/// T5Gemma's names for a layer's norms before and after its attention.
const T5_GEMMA: [(&str, &str); 2] = [
    ("input_layernorm", "pre_self_attn_layernorm"),
    ("post_attention_layernorm", "post_self_attn_layernorm"),
];

const RECURRENT_GEMMA: [(&str, &str); 4] = [
    ("input_layernorm", "temporal_pre_norm"),
    ("post_attention_layernorm", "channel_pre_norm"),
    (".self_attn.", ".temporal_block."),
    (".mlp.", ".mlp_block."),
];

/// Reads `c`'s decoder from `source`.
fn reader<'a>(
    source: &'a dyn WeightSource,
    registry: &'a DequantRegistry,
    c: &LlamaConfig,
) -> Reader<'a> {
    let prefix = decoder_prefix(source, c);
    Reader {
        source,
        registry,
        prefix,
        zero_centered: c.zero_centered_norms && !from_mlx(source, prefix, c),
        quant: c.quant.clone(),
        names: match c.architecture {
            _ if c.source.is_some() || c.reach.is_some() => &T5_GEMMA,
            Architecture::RecurrentGemma => &RECURRENT_GEMMA,
            _ => &[],
        },
    }
}

/// The prefix a decoder's tensors sit under in `source`.
fn decoder_prefix(source: &dyn WeightSource, c: &LlamaConfig) -> &'static str {
    // T5Gemma's two parts. (The second's decoder has no table of its own.)
    let parts: &[&str] = match (&c.source, c.reach) {
        (Some(_), _) => &["model.decoder.", "decoder."],
        (None, Some(_)) => &[
            "model.encoder.text_model.",
            "model.encoder.",
            "encoder.text_model.",
            "encoder.",
        ],
        _ => &[],
    };
    if let Some(&first) = parts.first() {
        let norm = |p: &str| format!("{p}layers.0.pre_self_attn_layernorm.weight");
        let found = parts.iter().find(|p| has_tensor(source, &norm(p)));
        return found.copied().unwrap_or(first);
    }
    // A model saved whole has `model.`; one inside a model with another
    // modality has `model.language_model.` (Qwen3.5, Qwen3-ASR),
    // `language_model.model.` (Voxtral, its output layer then
    // `language_model.lm_head`; ShieldGemma 2 has a `model.` more in front of
    // both) or `language_model.` (Hima, as
    // converted); a bare decoder (Qwen3Model, as sentence-transformers
    // saves Qwen3-Embedding) has none.
    [
        "model.",
        "model.language_model.model.",
        "model.language_model.",
        "language_model.model.",
        "text_decoder.model.",
        "model.decoder.",
        "language_model.",
        "",
    ]
    .into_iter()
    .find(|p| has_tensor(source, &format!("{p}embed_tokens.weight")))
    .unwrap_or(
        if matches!(c.architecture, Architecture::Qwen35 | Architecture::Qwen4) {
            "model.language_model."
        } else {
            "model."
        },
    )
}

/// Layer `i`'s weights, by Hugging Face's names.
fn load_layer(r: &Reader<'_>, c: &LlamaConfig, i: usize) -> Result<LoadedLayer, ModelError> {
    let d = c.hidden_size;
    let ff = c.intermediate_of(i);
    let p = format!("layers.{i}");
    let kind = c
        .layer_kinds
        .get(i)
        .ok_or_else(|| ModelError::Config(format!("no layer {i}")))?;
    let mixer = match kind {
        LayerKind::Attention => Mixer::Attention(attention(r, c, &p, i)?),
        LayerKind::Linear => Mixer::Linear(linear(r, c, &p)?),
        LayerKind::Recurrence => Mixer::Recurrence(recurrence(r, c, &p)?),
    };
    // Gemma's post_attention_layernorm is the norm after attention;
    // its pre_feedforward_layernorm is the usual one before the MLP.
    let norm = |n: &str| r.norm(&format!("{p}.{n}.weight"), d);
    let hyper = |n: &str| load_hyper(r, c, &format!("{p}.{n}"), true);
    let ([before_mixer, before_mlp], hyper) = match c.hyper {
        Some(_) => {
            let (attn_norm, mixer) = hyper("attn_hyper_connection")?;
            let (mlp_norm, mlp) = hyper("mlp_hyper_connection")?;
            ([Some(attn_norm), Some(mlp_norm)], Some([mixer, mlp]))
        }
        None => ([None, None], None),
    };
    let (post_attn_norm, mlp_norm, post_mlp_norm) = if let Some(norm) = before_mlp {
        (None, norm, None)
    } else if c.sandwich_norms {
        (
            Some(norm("post_attention_layernorm")?),
            norm("pre_feedforward_layernorm")?,
            Some(norm("post_feedforward_layernorm")?),
        )
    } else {
        let before_mlp = match c.architecture {
            Architecture::VaultGemma => "pre_feedforward_layernorm",
            _ => "post_attention_layernorm",
        };
        (None, norm(before_mlp)?, None)
    };
    let bias = |name: &str, n| r.get(&format!("{p}.{name}.bias"), &[n]);
    Ok(LayerWeights {
        biases: optional(c.layer_biases, || {
            let mixed = match kind {
                LayerKind::Recurrence => "self_attn.linear_out",
                _ => "self_attn.o_proj",
            };
            Ok(LayerBiases {
                mixed: bias(mixed, d)?,
                down: bias("mlp.down_proj", d)?,
                gate_up: [bias("mlp.gate_proj", ff)?, bias("mlp.up_proj", ff)?].concat(),
            })
        })?,
        attn_norm: match before_mixer {
            Some(norm) => norm,
            None => norm("input_layernorm")?,
        },
        mixer,
        post_attn_norm,
        mlp_norm,
        mlp: match c.moe_of(i) {
            None => Some(load_mlp(r, &format!("{p}.mlp"), QWEN_MLP, ff, d)?),
            Some(m) => match m.shared {
                Some(ff) if m.normed => Some(load_mlp(r, &format!("{p}.mlp"), QWEN_MLP, ff, d)?),
                Some(ff) => Some(load_mlp(
                    r,
                    &format!("{p}.mlp.{}", shared_experts(c)),
                    QWEN_MLP,
                    ff,
                    d,
                )?),
                None => None,
            },
        },
        moe: match c.moe_of(i) {
            Some(m) => Some(load_router(r, &p, m, d)?),
            None => None,
        },
        post_mlp_norm,
        ple: match c.per_layer_input {
            Some(dim) => {
                let name = |t: &str| match c.per_layer_tables {
                    true => format!("{p}.{t}"),
                    false => format!("{p}.ple_block.{t}"),
                };
                Some(LayerPle {
                    gate: r.matrix(&name("per_layer_input_gate"), [dim, d])?,
                    proj: r.matrix(&name("per_layer_projection"), [d, dim])?,
                    norm: r.norm(&name("post_per_layer_input_norm.weight"), d)?,
                })
            }
            None => None,
        },
        scalar: optional(c.layer_scalars, || {
            r.get(&format!("{p}.layer_scalar"), &[1])
        })?,
        altup: match c.altup {
            Some(a) => {
                let k = a.inputs;
                let name = |t: &str| format!("{p}.altup.{t}");
                Some(LayerAltUp {
                    router_norm: r.norm(&name("router_norm.weight"), d)?,
                    router: r.get(&name("modality_router.weight"), &[k, d])?,
                    prediction: r.get(&name("prediction_coefs.weight"), &[k * k, k])?,
                    correction: r.get(&name("correction_coefs.weight"), &[k, k])?,
                    output_scale: r.get(&name("correct_output_scale"), &[d])?,
                })
            }
            None => None,
        },
        laurel: match c.laurel_rank {
            Some(rank) => Some(Laurel {
                left: r.matrix(&format!("{p}.laurel.linear_left"), [rank, d])?,
                right: r.matrix(&format!("{p}.laurel.linear_right"), [d, rank])?,
                norm: r.norm(&format!("{p}.laurel.post_laurel_norm.weight"), d)?,
            }),
            None => None,
        },
        hyper,
        ngram: match c.ngrams.iter().find(|n| n.layer == i) {
            Some(n) => Some(load_ngram(r, c, n, &format!("{p}.ple"))?),
            None => None,
        },
    })
}

/// The hyper-connection `at`: its norm, and its matrices.
fn load_hyper(
    r: &Reader<'_>,
    c: &LlamaConfig,
    at: &str,
    gains: bool,
) -> Result<(Vec<f32>, HyperWeights<Matrix>), ModelError> {
    let Some(h) = c.hyper else {
        return Err(ModelError::Config(format!("`{at}` in a model without")));
    };
    let values = c.streams().values();
    let both = format!("{at}.down_inject"); // llama.cpp's, one above the other
    let mut down = Vec::with_capacity(2);
    if gains && has(r, &format!("{both}.weight")) {
        down.push(r.matrix(&both, [h.rank + h.streams, values])?);
    } else {
        down.push(r.matrix(&format!("{at}.input_mix_weight_down"), [h.rank, values])?);
        if gains {
            down.push(r.matrix(&format!("{at}.block_inject_weight"), [h.streams, values])?);
        }
    }
    let up = r.matrix(&format!("{at}.input_mix_weight_up"), [values, h.rank])?;
    let norm = r.norm(&format!("{at}.hc_norm.weight"), values)?;
    Ok((norm, HyperWeights { down, up }))
}

/// A layer's n-gram embeddings without their table.
fn load_ngram(
    r: &Reader<'_>,
    c: &LlamaConfig,
    n: &NgramConfig,
    at: &str,
) -> Result<NgramWeights<Vec<f32>, Matrix>, ModelError> {
    let values = c.streams().values();
    let norm = |name: &str| r.norm(&format!("{at}.{name}.weight"), values);
    let (taps, conv) = (n.conv_kernel, format!("{at}.conv1d.weight"));
    Ok(NgramWeights {
        key: r.matrix(&format!("{at}.key_proj"), [values, n.dim])?,
        value: r.matrix(&format!("{at}.value_proj"), [c.hidden_size, n.dim])?,
        key_norm: norm("norm_key")?,
        query_norm: norm("norm_query")?,
        conv_norm: norm("norm_conv")?,
        conv: r
            .get(&conv, &[values, 1, taps])
            .or_else(|_| r.get(&conv, &[values, taps, 1]))?, // MLX's
    })
}

/// The table of each layer with n-gram embeddings, left in its file.
fn load_ngram_tables(r: &Reader<'_>, c: &LlamaConfig) -> Result<Vec<Arc<NgramTable>>, ModelError> {
    (c.ngrams.iter())
        .map(|n| {
            let at = format!("{}layers.{}.ple.ple_embedding", r.prefix, n.layer);
            let table = NgramTable::open(r.source, &format!("{at}.ngram_embedding"), n)?;
            Ok(Arc::new(table))
        })
        .collect()
}

/// The norm before the output layer, and what mixes Qwen4's streams there.
fn load_final(
    r: &Reader<'_>,
    c: &LlamaConfig,
) -> Result<(Vec<f32>, Option<HyperWeights<Matrix>>), ModelError> {
    match c.hyper {
        Some(_) => {
            let (norm, mixer) = load_hyper(r, c, "hyper_connection_mixer", false)?;
            Ok((norm, Some(mixer)))
        }
        None => {
            let name = match c.architecture {
                Architecture::RecurrentGemma => "final_norm.weight",
                _ => "norm.weight",
            };
            Ok((r.norm(name, c.hidden_size)?, None))
        }
    }
}

/// A feed-forward's matrices' names: gate, up and down.
const QWEN_MLP: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];
/// Mixtral's names for them.
const MIXTRAL_MLP: [&str; 3] = ["w1", "w3", "w2"];

fn load_mlp(
    r: &Reader<'_>,
    at: &str,
    [gate, up, down]: [&str; 3],
    ff: usize,
    d: usize,
) -> Result<Mlp<Matrix>, ModelError> {
    Ok(Mlp {
        gate: r.matrix(&format!("{at}.{gate}"), [ff, d])?,
        up: r.matrix(&format!("{at}.{up}"), [ff, d])?,
        down: r.matrix(&format!("{at}.{down}"), [d, ff])?,
    })
}

/// The embedding table: a decoder's own, or its encoder's where the checkpoint
/// has one for both.
fn load_table(r: &Reader<'_>, c: &LlamaConfig) -> Result<Vec<f32>, ModelError> {
    let shape = [c.vocab_size, c.hidden_size];
    if let Some(s) = c
        .source
        .as_deref()
        .filter(|_| !has_matrix(r, "embed_tokens"))
    {
        let encoder = reader(r.source, r.registry, &s.encoder);
        return Ok(encoder.matrix("embed_tokens", shape)?.into_dense());
    }
    let mut table = r.matrix("embed_tokens", shape)?.into_dense();
    // A row of its own in place of the table's, which is scaled when it is
    // looked up and this one is not.
    if let Some(row) = c.own_row
        && has(r, "embed_tokens.eoi_embedding")
    {
        let own = r.get("embed_tokens.eoi_embedding", &[c.hidden_size])?;
        let scale = c.embed_scale.unwrap_or(1.0);
        let at = &mut table[row * c.hidden_size..][..c.hidden_size];
        at.iter_mut().zip(own).for_each(|(t, v)| *t = v / scale);
    }
    Ok(table)
}

/// Layer `i`'s attention to an encoder's states, where that is apart.
fn load_cross(
    r: &Reader<'_>,
    c: &LlamaConfig,
    i: usize,
) -> Result<Option<CrossWeights>, ModelError> {
    let Some(source) = c.source.as_deref().filter(|s| !s.merged) else {
        return Ok(None);
    };
    let (d, from) = (c.hidden_size, source.encoder.hidden_size);
    let (q, kv) = (c.q_dim(), c.kv_dim());
    let name = |part: &str| format!("layers.{i}.cross_attn.{part}");
    Ok(Some(CrossWeights {
        norm: r.norm(&format!("layers.{i}.pre_cross_attn_layernorm.weight"), d)?,
        post_norm: r.norm(&format!("layers.{i}.post_cross_attn_layernorm.weight"), d)?,
        wq: r.matrix(&name("q_proj"), [q, d])?,
        wk: r.matrix(&name("k_proj"), [kv, from])?,
        wv: r.matrix(&name("v_proj"), [kv, from])?,
        wo: r.matrix(&name("o_proj"), [d, q])?,
    }))
}

/// What a model that writes blocks has beside its layers. Its layers read
/// text and blocks with the same weights, which the checkpoint has once but
/// for the scales of their outputs: two of them, which must be the same too.
fn load_conditioning(r: &Reader<'_>, c: &LlamaConfig) -> Result<Option<Conditioning>, ModelError> {
    if c.diffusion.is_none() {
        return Ok(None);
    }
    for i in 0..c.n_layers {
        let [name, text] =
            ["", "model.encoder.language_model."].map(|at| format!("{at}layers.{i}.layer_scalar"));
        if !has_tensor(r.source, &text) {
            continue;
        }
        let text = tensor(r.source, r.registry, &text, &[1])?;
        if text != r.get(&name, &[1])? {
            return Err(ModelError::Unsupported(format!(
                "layer {i} has other scales for text than for blocks"
            )));
        }
    }
    let parts = ["gate_proj", "up_proj", "down_proj"];
    Ok(Some(Conditioning {
        norm: r.norm("self_conditioning.pre_norm.weight", c.hidden_size)?,
        mlp: load_mlp(
            r,
            "self_conditioning",
            parts,
            c.intermediate_size,
            c.hidden_size,
        )?,
    }))
}

/// Whether the checkpoint has the tensor `name` of the decoder.
fn has(r: &Reader<'_>, name: &str) -> bool {
    r.source.tensor_info(&r.full(name)).is_ok()
}

/// Whether the checkpoint has the decoder's matrix `name`, in any form.
fn has_matrix(r: &Reader<'_>, name: &str) -> bool {
    let name = r.full(name);
    has_tensor(r.source, &format!("{name}.weight"))
        || ["qweight", "weight_packed"]
            .iter()
            .any(|of| r.source.raw_tensor(&format!("{name}.{of}")).is_ok())
}

/// Whether `source` has the tensor `name`, of values or of another type.
pub(crate) fn has_tensor(source: &dyn WeightSource, name: &str) -> bool {
    source.tensor_info(name).is_ok() || source.raw_tensor(name).is_ok()
}

/// Where a layer's mixture is, and what its experts' matrices are called.
fn moe_names(r: &Reader<'_>, layer: &str) -> (String, [&'static str; 3]) {
    if has(r, &format!("{layer}.block_sparse_moe.gate.weight")) {
        (format!("{layer}.block_sparse_moe"), MIXTRAL_MLP)
    } else if has(r, &format!("{layer}.router.proj.weight")) {
        (layer.to_string(), QWEN_MLP)
    } else {
        (format!("{layer}.mlp"), QWEN_MLP)
    }
}

/// What the checkpoint calls the expert every token goes to.
fn shared_experts(c: &LlamaConfig) -> &'static str {
    match c.architecture {
        Architecture::Mistral4 => "shared_experts",
        _ => "shared_expert",
    }
}

/// A layer's mixture without its experts.
fn load_router(
    r: &Reader<'_>,
    layer: &str,
    m: MoeConfig,
    d: usize,
) -> Result<MoeWeights<Vec<f32>, Matrix>, ModelError> {
    let (at, _) = moe_names(r, layer);
    let experts = m.route.experts;
    if m.normed {
        let norm = |n: &str| r.norm(&format!("{layer}.{n}.weight"), d);
        let mut router = r.get(&format!("{at}.router.scale"), &[d])?;
        router.iter_mut().for_each(|w| *w /= (d as f32).sqrt());
        return Ok(MoeWeights {
            router: r.get(&format!("{at}.router.proj.weight"), &[experts, d])?,
            experts: Vec::new(),
            shared_gate: None,
            norms: Some(MoeNorms {
                router,
                input: norm("pre_feedforward_layernorm_2")?,
                beside: norm("post_feedforward_layernorm_1")?,
                sum: norm("post_feedforward_layernorm_2")?,
                scale: r.get(&format!("{at}.router.per_expert_scale"), &[experts])?,
            }),
        });
    }
    Ok(MoeWeights {
        norms: None,
        router: r.get(&format!("{at}.gate.weight"), &[experts, d])?,
        experts: Vec::new(),
        shared_gate: optional(m.shared.is_some() && m.gated, || {
            let name = format!("{at}.shared_expert_gate.weight");
            // GGUF drops dimensions of 1.
            let flat = r
                .source
                .tensor_info(&format!("{}{name}", r.prefix))
                .is_ok_and(|t| t.shape == [d]);
            if flat {
                r.get(&name, &[d])
            } else {
                r.get(&name, &[1, d])
            }
        })?,
    })
}

/// The shape of a stack of matrices, decoded or not.
fn shape_of(source: &dyn WeightSource, name: &str) -> Option<[usize; 3]> {
    match (source.tensor_info(name), raw(source, name)) {
        (Ok(t), _) => t.shape[..].try_into().ok(),
        (_, Some(t)) => t.shape.try_into().ok(),
        _ => None,
    }
}

/// A layer's experts (none in a dense layer), however the checkpoint stores
/// them: a matrix each, or all of a kind in one tensor (`[experts, out, in]`),
/// gate and up fused (transformers 5) or apart (GGUF).
fn load_experts(r: &Reader<'_>, c: &LlamaConfig, i: usize) -> Result<Vec<Mlp<Matrix>>, ModelError> {
    let Some(m) = c.moe_of(i) else {
        return Ok(Vec::new());
    };
    let (n, ff, d) = (m.route.experts, m.intermediate, c.hidden_size);
    let (at, names) = moe_names(r, &format!("layers.{i}"));
    // `parts` matrices of each of the `n`.
    let stack = |name: &str, [parts, rows, cols]: [usize; 3]| {
        let name = format!("{}{at}.experts.{name}", r.prefix);
        // As transformers: on their sides where they fit in no other way.
        match shape_of(r.source, &name) == Some([n, cols, parts * rows]) && parts * rows != cols {
            true => load_turned_stack(r.source, r.registry, &name, [n, parts, rows, cols]),
            false => load_stack(r.source, r.registry, &name, [n * parts, rows, cols]),
        }
    };
    let zip = |gate: Vec<Matrix>, up: Vec<Matrix>, down: Vec<Matrix>| {
        gate.into_iter()
            .zip(up)
            .zip(down)
            .map(|((gate, up), down)| Mlp { gate, up, down })
            .collect()
    };
    // transformers names a stack without `.weight`, GGUF's adapter with it.
    let named = |kind: &str| {
        [kind.to_string(), format!("{kind}.weight")]
            .into_iter()
            .find(|n| {
                let name = format!("{at}.experts.{n}");
                has(r, &name) || raw(r.source, &r.full(&name)).is_some()
            })
    };
    let down = || match named("down_proj") {
        Some(name) => stack(&name, [1, d, ff]),
        None => Err(ModelError::Config(format!(
            "`{at}` has no down projections"
        ))),
    };
    if let Some(fused) = named("gate_up_proj") {
        let (mut gate, mut up) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for (i, half) in stack(&fused, [2, ff, d])?.into_iter().enumerate() {
            if i % 2 == 0 { &mut gate } else { &mut up }.push(half);
        }
        Ok(zip(gate, up, down()?))
    } else if has(r, &format!("{at}.experts.gate_proj.weight")) {
        Ok(zip(
            stack("gate_proj.weight", [1, ff, d])?,
            stack("up_proj.weight", [1, ff, d])?,
            down()?,
        ))
    } else {
        (0..n)
            .map(|e| load_mlp(r, &format!("{at}.experts.{e}"), names, ff, d))
            .collect()
    }
}

/// Gemma 3n's and 4's per-layer inputs: the projection, its norm and the
/// token tables (`None` for other models).
fn load_ple(r: &Reader<'_>, c: &LlamaConfig) -> Result<Option<PleWeights>, ModelError> {
    let Some(dim) = c.per_layer_input else {
        return Ok(None);
    };
    let d = c.hidden_size;
    let name = |t: &str| match c.per_layer_tables {
        true => t.to_string(),
        false => format!("ple.{t}"),
    };
    let tables = optional(c.per_layer_tables, || {
        let table = format!("{}embed_tokens_per_layer.weight", r.prefix);
        let vocab = c.ple_vocab.unwrap_or(c.vocab_size);
        PleTables::read(r.source, r.registry, &table, vocab, c.n_layers, dim)
    })?;
    Ok(Some(PleWeights {
        projection: r.get(
            &name("per_layer_model_projection.weight"),
            &[c.n_layers * dim, d],
        )?,
        norm: r.norm(&name("per_layer_projection_norm.weight"), dim)?,
        tables: tables.map(Arc::new),
    }))
}

/// The matrix that makes an embedder's vectors from its last hidden states,
/// `c.embedding_dim` rows of `c.hidden_size` (`None` for a model without).
pub fn embedding_projection(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    c: &LlamaConfig,
) -> Result<Option<Vec<f32>>, ModelError> {
    let Some(dim) = c.embedding_dim else {
        return Ok(None);
    };
    let r = reader(source, registry, c);
    let weight = r.get("embedding_projection.weight", &[dim, c.hidden_size])?;
    Ok(Some(weight))
}

/// Gemma 3n's projections into its AltUp streams 1 to k - 1 and back.
type AltUpProjections = (Vec<Vec<f32>>, Vec<Vec<f32>>);

fn load_altup(r: &Reader<'_>, c: &LlamaConfig) -> Result<AltUpProjections, ModelError> {
    let d = c.hidden_size;
    let streams = c.altup.map_or(0, |a| a.inputs.saturating_sub(1));
    let read = |name: &str| {
        (0..streams)
            .map(|i| r.get(&format!("{name}.{i}.weight"), &[d, d]))
            .collect::<Result<Vec<_>, _>>()
    };
    Ok((
        read("altup_projections")?,
        read("altup_unembed_projections")?,
    ))
}

/// The output layer's own matrix (`None` when tied to the table).
fn load_lm_head(r: &Reader<'_>, c: &LlamaConfig) -> Result<Option<Matrix>, ModelError> {
    if c.tie_word_embeddings {
        return Ok(None);
    }
    let name = if r.prefix == "language_model.model." {
        "language_model.lm_head"
    } else {
        "lm_head"
    };
    Ok(Some(load_matrix(
        r.source,
        r.registry,
        &r.quant,
        name,
        [c.vocab_size, c.hidden_size],
    )?))
}

impl LlamaWeights {
    /// Reads every tensor the model needs, using Hugging Face's names.
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &LlamaConfig,
    ) -> Result<Self, ModelError> {
        let r = reader(source, registry, c);
        let layers = (0..c.layer_kinds.len())
            .map(|i| {
                let mut layer = load_layer(&r, c, i)?;
                if let Some(moe) = &mut layer.moe {
                    moe.experts = load_experts(&r, c, i)?;
                }
                layer.map_matrices(|m| Ok(m.into_dense()))
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        let (altup_in, altup_out) = load_altup(&r, c)?;
        let (final_norm, mixer) = load_final(&r, c)?;
        let dense = |m: Matrix| Ok::<_, ModelError>(m.into_dense());
        Ok(Self {
            embed: load_table(&r, c)?,
            layers,
            final_norm,
            mixer: mixer.map(|m| m.map(dense)).transpose()?,
            ngrams: load_ngram_tables(&r, c)?,
            conditioning: load_conditioning(&r, c)?,
            encoder: match &c.source {
                Some(s) => Some(Arc::new(Self::load(source, registry, &s.encoder)?)),
                None => None,
            },
            cross: (0..c.n_layers)
                .filter_map(|i| load_cross(&r, c, i).transpose())
                .collect::<Result<_, _>>()?,
            lm_head: load_lm_head(&r, c)?.map(Matrix::into_dense),
            ple: load_ple(&r, c)?,
            altup_in,
            altup_out,
        })
    }
}

/// A value either borrowed from weights in memory or read just now.
pub enum Held<'a, T: ?Sized + ToOwned> {
    Borrowed(&'a T),
    Read(<T as ToOwned>::Owned),
}

impl<T: ?Sized + ToOwned> std::ops::Deref for Held<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        match self {
            Held::Borrowed(t) => t,
            Held::Read(t) => std::borrow::Borrow::borrow(t),
        }
    }
}

/// Where a model's constructor reads its weights from while it uploads
/// them: all in memory (`LlamaWeights`), or a file read a layer at a time
/// (`LazyLlamaWeights`), so a model bigger in f32 than the host's memory
/// (an 8B model is 33 GB) still loads, one layer in memory at a time.
pub trait LlamaWeightSet {
    fn layer_count(&self) -> usize;
    /// Layer `i`, a mixture's without its experts.
    fn layer(&self, i: usize) -> Result<LoadedLayer, ModelError>;
    /// The experts of layer `i`, one after another (none in a dense layer):
    /// most of a mixture's weights, loaded last, into what memory is left.
    fn experts(&self, i: usize) -> Result<Vec<Mlp<Matrix>>, ModelError>;
    fn embed(&self) -> Result<Held<'_, [f32]>, ModelError>;
    fn final_norm(&self) -> Result<Held<'_, [f32]>, ModelError>;
    /// The output layer's own matrix, `None` when tied to the table.
    fn lm_head(&self) -> Result<Option<Matrix>, ModelError>;
    /// The embedding table as the checkpoint has it, if that is quantized.
    fn quantized_table(&self) -> Result<Option<Matrix>, ModelError> {
        Ok(None)
    }
    /// Every weight value, all tensors together: the model's size in values.
    fn values(&self) -> usize;
    /// Gemma 3n's and 4's per-layer inputs.
    fn ple(&self) -> Result<Option<PleWeights>, ModelError> {
        Ok(None)
    }
    /// Gemma 3n's AltUp projections, into its streams and back.
    fn altup(&self) -> Result<AltUpProjections, ModelError> {
        Ok((Vec::new(), Vec::new()))
    }
    /// What mixes Qwen4's streams for the output layer.
    fn stream_mixer(&self) -> Result<Option<HyperWeights<Matrix>>, ModelError> {
        Ok(None)
    }
    /// The table of each of the config's `ngrams`.
    fn ngram_tables(&self) -> Result<Vec<Arc<NgramTable>>, ModelError> {
        Ok(Vec::new())
    }
    /// The encoder whose states the layers attend to, by the config's `source`.
    fn encoder(&self) -> Result<Option<Part<'_>>, ModelError> {
        Ok(None)
    }
    /// Layer `i`'s attention to them, where that is apart from its own.
    fn cross(&self, _i: usize) -> Result<Option<CrossWeights>, ModelError> {
        Ok(None)
    }
    /// For a model that writes blocks.
    fn conditioning(&self) -> Result<Option<Conditioning>, ModelError> {
        Ok(None)
    }
    /// What drafts for the model, to load beside it (`WithHead`).
    fn head(&self) -> Result<Option<Drafter>, ModelError> {
        Ok(None)
    }
}

/// The weights of a model inside another.
pub enum Part<'a> {
    Held(&'a dyn LlamaWeightSet),
    Read(Box<dyn LlamaWeightSet + 'a>),
}

impl Part<'_> {
    pub fn set(&self) -> &dyn LlamaWeightSet {
        match self {
            Self::Held(w) => *w,
            Self::Read(w) => w.as_ref(),
        }
    }
}

/// A model's weights with those of what drafts for it.
pub struct WithHead<'a> {
    pub model: &'a dyn LlamaWeightSet,
    pub head: Drafter,
}

impl LlamaWeightSet for WithHead<'_> {
    fn layer_count(&self) -> usize {
        self.model.layer_count()
    }
    fn layer(&self, i: usize) -> Result<LoadedLayer, ModelError> {
        self.model.layer(i)
    }
    fn experts(&self, i: usize) -> Result<Vec<Mlp<Matrix>>, ModelError> {
        self.model.experts(i)
    }
    fn embed(&self) -> Result<Held<'_, [f32]>, ModelError> {
        self.model.embed()
    }
    fn final_norm(&self) -> Result<Held<'_, [f32]>, ModelError> {
        self.model.final_norm()
    }
    fn lm_head(&self) -> Result<Option<Matrix>, ModelError> {
        self.model.lm_head()
    }
    fn quantized_table(&self) -> Result<Option<Matrix>, ModelError> {
        self.model.quantized_table()
    }
    fn values(&self) -> usize {
        self.model.values()
    }
    fn ple(&self) -> Result<Option<PleWeights>, ModelError> {
        self.model.ple()
    }
    fn altup(&self) -> Result<AltUpProjections, ModelError> {
        self.model.altup()
    }
    fn stream_mixer(&self) -> Result<Option<HyperWeights<Matrix>>, ModelError> {
        self.model.stream_mixer()
    }
    fn ngram_tables(&self) -> Result<Vec<Arc<NgramTable>>, ModelError> {
        self.model.ngram_tables()
    }
    fn conditioning(&self) -> Result<Option<Conditioning>, ModelError> {
        self.model.conditioning()
    }
    fn encoder(&self) -> Result<Option<Part<'_>>, ModelError> {
        self.model.encoder()
    }
    fn cross(&self, i: usize) -> Result<Option<CrossWeights>, ModelError> {
        self.model.cross(i)
    }
    fn head(&self) -> Result<Option<Drafter>, ModelError> {
        Ok(Some(self.head.clone()))
    }
}

impl LlamaWeightSet for LlamaWeights {
    fn layer_count(&self) -> usize {
        self.layers.len()
    }
    fn layer(&self, i: usize) -> Result<LoadedLayer, ModelError> {
        let l = self
            .layers
            .get(i)
            .ok_or_else(|| ModelError::Config(format!("no layer {i}")))?;
        let mut l = l.clone();
        if let Some(moe) = &mut l.moe {
            moe.experts.clear();
        }
        l.map_matrices(|m| Ok(Matrix::Dense(m)))
    }
    fn experts(&self, i: usize) -> Result<Vec<Mlp<Matrix>>, ModelError> {
        let moe = self.layers.get(i).and_then(|l| l.moe.as_ref());
        let dense = |m: &Mlp<Vec<f32>>| Mlp {
            gate: Matrix::Dense(m.gate.clone()),
            up: Matrix::Dense(m.up.clone()),
            down: Matrix::Dense(m.down.clone()),
        };
        Ok(moe.map_or(Vec::new(), |m| m.experts.iter().map(dense).collect()))
    }
    fn embed(&self) -> Result<Held<'_, [f32]>, ModelError> {
        Ok(Held::Borrowed(&self.embed))
    }
    fn final_norm(&self) -> Result<Held<'_, [f32]>, ModelError> {
        Ok(Held::Borrowed(&self.final_norm))
    }
    fn lm_head(&self) -> Result<Option<Matrix>, ModelError> {
        Ok(self.lm_head.clone().map(Matrix::Dense))
    }
    fn conditioning(&self) -> Result<Option<Conditioning>, ModelError> {
        Ok(self.conditioning.clone())
    }
    fn encoder(&self) -> Result<Option<Part<'_>>, ModelError> {
        Ok(self.encoder.as_deref().map(|w| Part::Held(w)))
    }
    fn cross(&self, i: usize) -> Result<Option<CrossWeights>, ModelError> {
        Ok(self.cross.get(i).cloned())
    }
    fn values(&self) -> usize {
        LlamaWeights::values(self)
    }
    fn ple(&self) -> Result<Option<PleWeights>, ModelError> {
        Ok(self.ple.clone())
    }
    fn altup(&self) -> Result<AltUpProjections, ModelError> {
        Ok((self.altup_in.clone(), self.altup_out.clone()))
    }
    fn stream_mixer(&self) -> Result<Option<HyperWeights<Matrix>>, ModelError> {
        let dense = |m: Vec<f32>| Ok(Matrix::Dense(m));
        self.mixer.clone().map(|m| m.map(dense)).transpose()
    }
    fn ngram_tables(&self) -> Result<Vec<Arc<NgramTable>>, ModelError> {
        Ok(self.ngrams.clone())
    }
}

/// A decoder's weights read from `source` only when the constructor asks
/// for them.
pub struct LazyLlamaWeights<'a> {
    reader: Reader<'a>,
    config: LlamaConfig,
}

impl<'a> LazyLlamaWeights<'a> {
    pub fn new(
        source: &'a dyn WeightSource,
        registry: &'a DequantRegistry,
        c: &LlamaConfig,
    ) -> Self {
        Self {
            reader: reader(source, registry, c),
            config: c.clone(),
        }
    }
}

impl LlamaWeightSet for LazyLlamaWeights<'_> {
    fn layer_count(&self) -> usize {
        self.config.layer_kinds.len()
    }
    fn layer(&self, i: usize) -> Result<LoadedLayer, ModelError> {
        load_layer(&self.reader, &self.config, i)
    }
    fn experts(&self, i: usize) -> Result<Vec<Mlp<Matrix>>, ModelError> {
        load_experts(&self.reader, &self.config, i)
    }
    fn embed(&self) -> Result<Held<'_, [f32]>, ModelError> {
        Ok(Held::Read(load_table(&self.reader, &self.config)?))
    }
    fn final_norm(&self) -> Result<Held<'_, [f32]>, ModelError> {
        Ok(Held::Read(load_final(&self.reader, &self.config)?.0))
    }
    fn lm_head(&self) -> Result<Option<Matrix>, ModelError> {
        load_lm_head(&self.reader, &self.config)
    }
    fn quantized_table(&self) -> Result<Option<Matrix>, ModelError> {
        // A table with a row of its own, or its encoder's: `embed` has those.
        let c = &self.config;
        if c.own_row.is_some() || (c.source.is_some() && !has_matrix(&self.reader, "embed_tokens"))
        {
            return Ok(None);
        }
        let shape = [c.vocab_size, c.hidden_size];
        let table = self.reader.matrix("embed_tokens", shape)?;
        Ok(Some(table).filter(|t| matches!(t, Matrix::Quantized(_))))
    }
    fn values(&self) -> usize {
        // The decoder's tensors and its own output layer (a vision tower or
        // audio encoder in the same file is not counted).
        let prefix = self.reader.prefix;
        let own: usize = self
            .reader
            .source
            .tensors()
            .iter()
            .filter(|t| t.name.starts_with(prefix) || t.name.ends_with("lm_head.weight"))
            .map(|t| t.n_values())
            .sum();
        let encoder = self.encoder().ok().flatten();
        own + encoder.map_or(0, |e| e.set().values())
    }
    fn ple(&self) -> Result<Option<PleWeights>, ModelError> {
        load_ple(&self.reader, &self.config)
    }
    fn altup(&self) -> Result<AltUpProjections, ModelError> {
        load_altup(&self.reader, &self.config)
    }
    fn stream_mixer(&self) -> Result<Option<HyperWeights<Matrix>>, ModelError> {
        Ok(load_final(&self.reader, &self.config)?.1)
    }
    fn ngram_tables(&self) -> Result<Vec<Arc<NgramTable>>, ModelError> {
        load_ngram_tables(&self.reader, &self.config)
    }
    fn conditioning(&self) -> Result<Option<Conditioning>, ModelError> {
        load_conditioning(&self.reader, &self.config)
    }
    fn encoder(&self) -> Result<Option<Part<'_>>, ModelError> {
        let r = &self.reader;
        let of = |s: &SourceConfig| LazyLlamaWeights::new(r.source, r.registry, &s.encoder);
        let encoder = self.config.source.as_deref().map(of);
        Ok(encoder.map(|w| Part::Read(Box::new(w))))
    }
    fn cross(&self, i: usize) -> Result<Option<CrossWeights>, ModelError> {
        load_cross(&self.reader, &self.config, i)
    }
}

/// `rows` rows, of heads of `each`: of every head the rows 0, 2, 4, … and
/// then the others, as two rows side by side are a pair that rotary turns in
/// one order and two half a head apart in the other.
fn evens_then_odds(rows: usize, each: usize) -> Vec<std::ops::Range<usize>> {
    let half = (each / 2).max(1);
    (0..rows)
        .map(|i| i / each * each + i % each % half * 2 + i % each / half)
        .map(|i| i..i + 1)
        .collect()
}

/// Matrices of `rows × cols` one after another, each turned over.
fn each_turned(all: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let turn = |m: &[f32]| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| m[i % rows * cols + i / rows])
            .collect()
    };
    all.chunks_exact((rows * cols).max(1))
        .flat_map(turn)
        .collect()
}

/// Latent attention's weights. A head's values that rotary turns go in front
/// of the others, and the first of each pair in front of the second.
fn latent_attention(
    r: &Reader<'_>,
    c: &LlamaConfig,
    p: &str,
    a: LatentAttention,
) -> Result<AttentionWeights<Vec<f32>, Matrix>, ModelError> {
    let (d, heads) = (c.hidden_size, c.n_heads);
    let name = |t: &str| format!("{p}.self_attn.{t}");
    let turned = |at: usize| {
        let both = evens_then_odds(a.turned, a.turned).into_iter();
        both.map(|i| at + i.start..at + i.end).collect::<Vec<_>>()
    };
    let each = a.still + a.turned;
    let (q, width) = match a.query {
        Some(rank) => (name("q_b_proj"), rank),
        None => (name("q_proj"), d),
    };
    let wq = r.matrix(&q, [heads * each, width])?;
    let by_head = (0..heads).flat_map(|h| {
        let still = std::iter::once(h * each..h * each + a.still);
        turned(h * each + a.still).into_iter().chain(still)
    });
    let wk = r.matrix(&name("kv_a_proj_with_mqa"), [a.latent + a.turned, d])?;
    let key: Vec<_> = turned(a.latent)
        .into_iter()
        .chain(std::iter::once(0..a.latent))
        .collect();
    let (split, k, v) = (name("k_b_proj.weight"), a.still, a.value);
    let (keys, values) = if has(r, &split) {
        // llama.cpp: a tensor of keys, [latent][key] a head, and one of values.
        let turned = r.get(&split, &[heads, a.latent, k])?;
        let values = r.get(&name("v_b_proj.weight"), &[heads, v, a.latent])?;
        (
            each_turned(&turned, a.latent, k),
            each_turned(&values, v, a.latent),
        )
    } else {
        // [a head's keys, then its values][latent].
        let both = r.matrix(&name("kv_b_proj"), [heads * (k + v), a.latent])?;
        let (mut keys, mut values) = (Vec::new(), Vec::new());
        for head in both.into_dense().chunks_exact((k + v) * a.latent) {
            let (k, v) = head.split_at(k * a.latent);
            keys.extend_from_slice(k);
            values.extend_from_slice(v);
        }
        (keys, each_turned(&values, v, a.latent))
    };
    Ok(AttentionWeights {
        wq: pick_rows(&wq, &by_head.collect::<Vec<_>>(), width),
        wk: pick_rows(&wk, &key, d),
        wv: Matrix::Dense(Vec::new()),
        wo: r.matrix(&name("o_proj"), [d, heads * a.value])?,
        bq: None,
        bk: None,
        bv: None,
        q_norm: None,
        k_norm: None,
        w_out_gate: None,
        index: None,
        latent: Some(LatentWeights {
            query: match a.query {
                Some(rank) => Some((
                    r.matrix(&name("q_a_proj"), [rank, d])?,
                    r.norm(&name("q_a_layernorm.weight"), rank)?,
                )),
                None => None,
            },
            norm: r.norm(&name("kv_a_layernorm.weight"), a.latent)?,
            keys,
            values,
        }),
    })
}

fn attention(
    r: &Reader<'_>,
    c: &LlamaConfig,
    p: &str,
    l: usize,
) -> Result<AttentionWeights<Vec<f32>, Matrix>, ModelError> {
    if let Some(a) = c.latent {
        return latent_attention(r, c, p, a);
    }
    let (d, q, kv, hd) = (
        c.hidden_size,
        c.q_dim_of(l),
        c.kv_dim_of(l),
        c.head_dim_of(l),
    );
    // A layer that reads another's keys and values has none of its own
    // (Gemma 4's files still hold unused ones).
    let own_kv = c.kv_shared_from.get(l).is_none_or(Option::is_none);
    let name = |t: &str| format!("{p}.self_attn.{t}");
    let (wq, w_out_gate) = if c.attn_output_gate {
        // Each head's queries, then its gate.
        let both = r.matrix(&name("q_proj"), [2 * q, d])?;
        let part = |which| pick_rows(&both, &part_of_heads(c.n_heads, &[hd, hd], which), d);
        (part(0), Some(part(1)))
    } else {
        (r.matrix(&name("q_proj"), [q, d])?, None)
    };
    let halves = |m: Matrix| match c.interleaved_rotary {
        true => pick_rows(&m, &evens_then_odds(m.len() / d, hd), d),
        false => m,
    };
    let bias = c.attention_bias;
    Ok(AttentionWeights {
        wq: halves(wq),
        wk: if own_kv {
            halves(r.matrix(&name("k_proj"), [kv, d])?)
        } else {
            Matrix::Dense(Vec::new())
        },
        wv: if own_kv {
            let from = if c.values_are_keys(l) {
                "k_proj"
            } else {
                "v_proj"
            };
            r.matrix(&name(from), [kv, d])?
        } else {
            Matrix::Dense(Vec::new())
        },
        wo: r.matrix(&name("o_proj"), [d, q])?,
        bq: optional(bias, || r.get(&name("q_proj.bias"), &[q]))?,
        bk: optional(bias, || r.get(&name("k_proj.bias"), &[kv]))?,
        bv: optional(bias, || r.get(&name("v_proj.bias"), &[kv]))?,
        q_norm: optional(c.qk_norm, || r.norm(&name("q_norm.weight"), hd))?,
        k_norm: optional(c.qk_norm && own_kv, || r.norm(&name("k_norm.weight"), hd))?,
        w_out_gate,
        index: match c.index {
            Some(i) => {
                let name = |t: &str| format!("{p}.self_attn.indexer.{t}");
                let both = name("index_qk_proj");
                Some(IndexWeights {
                    // llama.cpp keeps the queries and the key apart.
                    qk: match has(r, &format!("{}.weight", name("q_proj"))) {
                        true => vec![
                            r.matrix(&name("q_proj"), [i.heads * i.dim, d])?,
                            r.matrix(&name("k_proj"), [i.dim, d])?,
                        ],
                        false => vec![r.matrix(&both, [i.width(), d])?],
                    },
                    q_norm: r.norm(&name("q_layernorm.weight"), i.dim)?,
                    k_norm: r.norm(&name("k_layernorm.weight"), i.dim)?,
                })
            }
            None => None,
        },
        latent: None,
    })
}

fn linear(
    r: &Reader<'_>,
    c: &LlamaConfig,
    p: &str,
) -> Result<LinearWeights<Vec<f32>, Matrix>, ModelError> {
    let net = c
        .delta_net
        .ok_or_else(|| ModelError::Config("a linear layer without its shape".to_string()))?;
    let d = c.hidden_size;
    let (conv, value, nv) = (net.conv_dim(), net.value_dim(), net.n_v_heads);
    let name = |t: &str| format!("{p}.linear_attn.{t}");
    // Qwen3-Next has a key head's q, k, v and z together, and its b and a
    // (llama.cpp those alone).
    let (nk, share) = (net.n_k_heads, nv / net.n_k_heads);
    let (w_qkv, w_z) = if has_matrix(r, &name("in_proj_qkvz")) {
        let all = r.matrix(&name("in_proj_qkvz"), [conv + value, d])?;
        let parts = [net.k_dim, net.k_dim, share * net.v_dim, share * net.v_dim];
        let part = |which| part_of_heads(nk, &parts, which);
        let qkv = [part(0), part(1), part(2)].concat();
        (pick_rows(&all, &qkv, d), pick_rows(&all, &part(3), d))
    } else {
        (
            r.matrix(&name("in_proj_qkv"), [conv, d])?,
            r.matrix(&name("in_proj_z"), [value, d])?,
        )
    };
    let (w_b, w_a) = if has_matrix(r, &name("in_proj_ba")) {
        let both = r.matrix(&name("in_proj_ba"), [2 * nv, d])?;
        let part = |which| pick_rows(&both, &part_of_heads(nk, &[share, share], which), d);
        (part(0), part(1))
    } else {
        (
            r.matrix(&name("in_proj_b"), [nv, d])?,
            r.matrix(&name("in_proj_a"), [nv, d])?,
        )
    };
    Ok(LinearWeights {
        w_qkv,
        w_z,
        w_b,
        w_a,
        conv: {
            let (name, taps) = (name("conv1d.weight"), net.conv_kernel);
            r.get(&name, &[conv, 1, taps])
                .or_else(|_| r.get(&name, &[conv, taps, 1]))? // MLX's
        },
        a_log: r.get(&name("A_log"), &[nv])?,
        dt_bias: r.get(&name("dt_bias"), &[nv])?,
        norm: r.get(&name("norm.weight"), &[net.v_dim])?,
        w_out: r.matrix(&name("out_proj"), [d, value])?,
    })
}

fn recurrence(
    r: &Reader<'_>,
    c: &LlamaConfig,
    p: &str,
) -> Result<RecurrenceWeights<Vec<f32>, Matrix>, ModelError> {
    let lru = (c.rg_lru)
        .ok_or_else(|| ModelError::Config("a recurrent layer without its shape".to_string()))?;
    let (d, w, block) = (c.hidden_size, lru.width, lru.block());
    let name = |t: &str| format!("{p}.self_attn.{t}");
    let gate = |of: &str| {
        let weights = r.get(
            &name(&format!("rg_lru.{of}_gate_weight")),
            &[lru.blocks, block, block],
        )?;
        let bias = r.get(
            &name(&format!("rg_lru.{of}_gate_bias")),
            &[lru.blocks, block],
        )?;
        Ok::<_, ModelError>((weights, bias))
    };
    let (input, leak) = (gate("input")?, gate("recurrent")?);
    let decay = r.get(&name("rg_lru.recurrent_param"), &[w])?;
    let softplus = |a: f32| f64::from(a).exp().ln_1p() as f32;
    Ok(RecurrenceWeights {
        w_x: r.matrix(&name("linear_x"), [w, d])?,
        w_y: r.matrix(&name("linear_y"), [w, d])?,
        b_x: r.get(&name("linear_x.bias"), &[w])?,
        b_y: r.get(&name("linear_y.bias"), &[w])?,
        conv: r.get(&name("conv_1d.weight"), &[w, 1, lru.taps])?,
        conv_bias: r.get(&name("conv_1d.bias"), &[w])?,
        gates: [input.0, leak.0].concat(),
        gate_bias: [input.1, leak.1].concat(),
        decay: decay.into_iter().map(|a| -8.0 * softplus(a)).collect(),
        w_out: r.matrix(&name("linear_out"), [d, w])?,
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
            + self
                .ple
                .as_ref()
                .map_or(0, |p| p.tables.as_ref().map_or(0, |t| t.values()))
            + self.ngrams.iter().map(|t| t.values()).sum::<usize>()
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
                        index: match &a.index {
                            Some(i) => Some(IndexWeights {
                                qk: (i.qk.iter())
                                    .map(|t| f(t, Matrix))
                                    .collect::<Result<_, _>>()?,
                                q_norm: f(&i.q_norm, Norm)?,
                                k_norm: f(&i.k_norm, Norm)?,
                            }),
                            None => None,
                        },
                        latent: match &a.latent {
                            Some(l) => Some(LatentWeights {
                                query: match &l.query {
                                    Some((w, norm)) => Some((f(w, Matrix)?, f(norm, Norm)?)),
                                    None => None,
                                },
                                norm: f(&l.norm, Norm)?,
                                keys: f(&l.keys, Small)?,
                                values: f(&l.values, Small)?,
                            }),
                            None => None,
                        },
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
                Mixer::Recurrence(w) => Mixer::Recurrence(RecurrenceWeights {
                    w_x: f(&w.w_x, Matrix)?,
                    w_y: f(&w.w_y, Matrix)?,
                    b_x: f(&w.b_x, Bias)?,
                    b_y: f(&w.b_y, Bias)?,
                    conv: f(&w.conv, Small)?,
                    conv_bias: f(&w.conv_bias, Bias)?,
                    gates: f(&w.gates, Small)?,
                    gate_bias: f(&w.gate_bias, Bias)?,
                    decay: f(&w.decay, Small)?,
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
            let ple = match &l.ple {
                Some(p) => Some(LayerPle {
                    gate: f(&p.gate, Matrix)?,
                    proj: f(&p.proj, Matrix)?,
                    norm: f(&p.norm, Norm)?,
                }),
                None => None,
            };
            let scalar = match &l.scalar {
                Some(t) => Some(f(t, Small)?),
                None => None,
            };
            let altup = match &l.altup {
                Some(a) => Some(LayerAltUp {
                    router_norm: f(&a.router_norm, Norm)?,
                    router: f(&a.router, Matrix)?,
                    prediction: f(&a.prediction, Small)?,
                    correction: f(&a.correction, Small)?,
                    output_scale: f(&a.output_scale, Small)?,
                }),
                None => None,
            };
            let laurel = match &l.laurel {
                Some(a) => Some(Laurel {
                    left: f(&a.left, Matrix)?,
                    right: f(&a.right, Matrix)?,
                    norm: f(&a.norm, Norm)?,
                }),
                None => None,
            };
            let mut hyper_of = |h: &HyperWeights<T>| h.as_ref().map(|t| f(t, Matrix));
            let hyper = match &l.hyper {
                Some([mixer, mlp]) => Some([hyper_of(mixer)?, hyper_of(mlp)?]),
                None => None,
            };
            let ngram = match &l.ngram {
                Some(n) => Some(NgramWeights {
                    key: f(&n.key, Matrix)?,
                    value: f(&n.value, Matrix)?,
                    key_norm: f(&n.key_norm, Norm)?,
                    query_norm: f(&n.query_norm, Norm)?,
                    conv_norm: f(&n.conv_norm, Norm)?,
                    conv: f(&n.conv, Small)?,
                }),
                None => None,
            };
            let mut mlp_of = |m: &Mlp<T>| m.as_ref().map(|t| f(t, Matrix));
            let mlp = l.mlp.as_ref().map(&mut mlp_of).transpose()?;
            let experts = l.moe.as_ref().map(|m| {
                m.experts
                    .iter()
                    .map(&mut mlp_of)
                    .collect::<Result<Vec<_>, _>>()
            });
            let moe = match (&l.moe, experts) {
                (Some(m), Some(experts)) => Some(MoeWeights {
                    router: f(&m.router, Small)?,
                    experts: experts?,
                    shared_gate: match &m.shared_gate {
                        Some(t) => Some(f(t, Small)?),
                        None => None,
                    },
                    norms: match &m.norms {
                        Some(n) => Some(MoeNorms {
                            router: f(&n.router, Norm)?,
                            input: f(&n.input, Norm)?,
                            beside: f(&n.beside, Norm)?,
                            sum: f(&n.sum, Norm)?,
                            scale: f(&n.scale, Small)?,
                        }),
                        None => None,
                    },
                }),
                _ => None,
            };
            let biases = match &l.biases {
                Some(b) => Some(LayerBiases {
                    mixed: f(&b.mixed, Bias)?,
                    down: f(&b.down, Bias)?,
                    gate_up: f(&b.gate_up, Bias)?,
                }),
                None => None,
            };
            layers.push(LayerWeights {
                biases,
                attn_norm: f(&l.attn_norm, Norm)?,
                mixer,
                post_attn_norm,
                mlp_norm: f(&l.mlp_norm, Norm)?,
                mlp,
                moe,
                post_mlp_norm,
                ple,
                scalar,
                altup,
                laurel,
                hyper,
                ngram,
            });
        }
        let lm_head = match &self.lm_head {
            Some(t) => Some(f(t, Matrix)?),
            None => None,
        };
        let ple = match &self.ple {
            Some(p) => Some(PleWeights {
                projection: f(&p.projection, Matrix)?,
                norm: f(&p.norm, Norm)?,
                tables: p.tables.clone(),
            }),
            None => None,
        };
        let altup_in = self
            .altup_in
            .iter()
            .map(|t| f(t, Matrix))
            .collect::<Result<Vec<_>, _>>()?;
        let altup_out = self
            .altup_out
            .iter()
            .map(|t| f(t, Matrix))
            .collect::<Result<Vec<_>, _>>()?;
        let mixer = match &self.mixer {
            Some(m) => Some(m.as_ref().map(|t| f(t, Matrix))?),
            None => None,
        };
        Ok(LlamaWeights {
            mixer,
            ngrams: self.ngrams.clone(),
            conditioning: self.conditioning.clone(),
            encoder: self.encoder.clone(),
            cross: self.cross.clone(),
            embed: f(&self.embed, Embedding)?,
            layers,
            final_norm: f(&self.final_norm, Norm)?,
            lm_head,
            ple,
            altup_in,
            altup_out,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(v: f32) -> LayerWeights {
        let t = vec![v];
        LayerWeights {
            biases: None,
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
                index: None,
                latent: None,
            }),
            post_attn_norm: None,
            mlp_norm: t.clone(),
            mlp: Some(Mlp {
                gate: t.clone(),
                up: t.clone(),
                down: t,
            }),
            moe: None,
            post_mlp_norm: None,
            ple: None,
            scalar: None,
            altup: None,
            laurel: None,
            hyper: None,
            ngram: None,
        }
    }

    fn linear_layer(v: f32) -> LayerWeights {
        let t = vec![v];
        LayerWeights {
            biases: None,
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
            mlp: Some(Mlp {
                gate: t.clone(),
                up: t.clone(),
                down: t,
            }),
            moe: None,
            post_mlp_norm: None,
            ple: None,
            scalar: None,
            altup: None,
            laurel: None,
            hyper: None,
            ngram: None,
        }
    }

    #[test]
    fn map_keeps_the_structure_and_tied_output() {
        let w = LlamaWeights {
            embed: vec![1.0, 2.0, 3.0],
            layers: vec![layer(4.0), layer(5.0)],
            final_norm: vec![6.0],
            lm_head: None,
            ple: None,
            altup_in: Vec::new(),
            altup_out: Vec::new(),
            mixer: None,
            ngrams: Vec::new(),
            conditioning: None,
            encoder: None,
            cross: Vec::new(),
        };
        let sums = w.map(|t| Ok::<f32, ()>(t.iter().sum())).unwrap();
        assert_eq!(sums.embed, 6.0);
        let Mixer::Attention(a) = &sums.layers[0].mixer else {
            panic!("an attention layer")
        };
        assert_eq!(
            (a.wq, sums.layers[1].mlp.as_ref().unwrap().down),
            (4.0, 5.0)
        );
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
            ple: None,
            altup_in: Vec::new(),
            altup_out: Vec::new(),
            mixer: None,
            ngrams: Vec::new(),
            conditioning: None,
            encoder: None,
            cross: Vec::new(),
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
            ple: None,
            altup_in: Vec::new(),
            altup_out: Vec::new(),
            mixer: None,
            ngrams: Vec::new(),
            conditioning: None,
            encoder: None,
            cross: Vec::new(),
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
        assert_eq!(
            kinds.layers[0].mlp.as_ref().unwrap().down,
            TensorKind::Matrix
        );
        assert_eq!(kinds.lm_head, Some(TensorKind::Matrix));
    }

    #[test]
    fn rows_are_picked_by_head() {
        // 2 heads with 2 rows of queries and 1 of a gate, 2 values a row.
        let all: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let parts = [2, 1];
        let (q, gate) = (part_of_heads(2, &parts, 0), part_of_heads(2, &parts, 1));
        assert_eq!(
            (q.clone(), gate.clone()),
            (vec![0..2, 3..5], vec![2..3, 5..6])
        );
        let m = Matrix::Dense(all);
        let picked = |ranges: &[_]| pick_rows(&m, ranges, 2).into_dense();
        assert_eq!(picked(&q), [0.0, 1.0, 2.0, 3.0, 6.0, 7.0, 8.0, 9.0]);
        assert_eq!(picked(&gate), [4.0, 5.0, 10.0, 11.0]);
    }
}
