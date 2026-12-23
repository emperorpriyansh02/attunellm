//! Encoder models for embeddings: BERT, RoBERTa and XLM-RoBERTa (BGE, E5,
//! all-MiniLM, Snowflake Arctic, bge-m3), and NomicBERT (nomic-embed-text).
//!
//! An encoder reads a whole sequence at once and every token attends to
//! every other (no causal mask), then the hidden states are pooled into one
//! vector (see `attunellm_core::embed`). It runs on the same `Backend` as the
//! decoders: attention is the paged attention of slice 5 with each row's
//! length set to its whole sequence, over a cache that lives for one call.
//!
//! | `model_type` | Layout |
//! |---|---|
//! | `bert` | learned positions, post-norm LayerNorm, GELU, biases everywhere |
//! | `roberta`, `xlm-roberta` | as BERT, positions counted from `pad_token_id + 1` |
//! | `nomic_bert` | rotary positions, post-norm, SwiGLU (or GELU), biases as configured |

use attunellm_core::{
    AttentionKernel, Backend, DeviceBuffer, Dtype, EmbedSpec, EmbeddingModel, GenerateError,
    PagedAttention, Precision, QkvLayout, QkvPrep, WeightSource, attention_tiles, load_f32, pool,
};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::error::ModelError;

/// The encoder families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderKind {
    Bert,
    /// RoBERTa and XLM-RoBERTa: BERT with positions from `pad + 1`.
    Roberta,
    NomicBert,
}

/// The feed-forward's activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderMlp {
    /// `gelu(x W1 + b1) W2 + b2`; `tanh` for `gelu_new` and its kin.
    Gelu { tanh: bool },
    /// `(x W_up) · silu(x W_gate)`, then `W2` (Nomic's `fc11`, `fc12`).
    SwiGlu,
}

/// An encoder's shape, from its `config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderConfig {
    pub kind: EncoderKind,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub layer_norm_eps: f32,
    pub mlp: EncoderMlp,
    /// Learned position embeddings: the row of position 0 (2 for XLM-R).
    pub position_offset: usize,
    /// Rotary positions instead of learned ones: theta and the values of a
    /// head it turns.
    pub rotary: Option<(f32, usize)>,
    /// The most tokens a sequence may hold.
    pub max_positions: usize,
    /// Token-type embeddings (every token is type 0).
    pub type_vocab_size: usize,
    /// Biases on Wqkv and the attention output (always for BERT).
    pub attn_bias: bool,
    /// Biases on the feed-forward's two matrices.
    pub mlp_bias: bool,
}

fn num(v: &Value, key: &str) -> Option<usize> {
    v[key].as_u64().map(|n| n as usize)
}

fn need(v: &Value, key: &str) -> Result<usize, ModelError> {
    num(v, key).ok_or_else(|| ModelError::Config(format!("`{key}` is missing")))
}

impl EncoderConfig {
    /// Whether `model_type` is an encoder this module runs.
    pub fn is_encoder(config_json: &str) -> bool {
        serde_json::from_str::<Value>(config_json).is_ok_and(|v| {
            matches!(
                v["model_type"].as_str(),
                Some("bert" | "roberta" | "xlm-roberta" | "nomic_bert")
            )
        })
    }

    /// Parses and checks a `config.json`.
    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        let model_type = v["model_type"].as_str().unwrap_or_default();
        let unsupported = |what: String| Err(ModelError::Unsupported(what));
        match model_type {
            "bert" | "roberta" | "xlm-roberta" => {
                let kind = if model_type == "bert" {
                    EncoderKind::Bert
                } else {
                    EncoderKind::Roberta
                };
                let act = v["hidden_act"].as_str().unwrap_or("gelu");
                let mlp = match act {
                    "gelu" => EncoderMlp::Gelu { tanh: false },
                    "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" => {
                        EncoderMlp::Gelu { tanh: true }
                    }
                    other => return unsupported(format!("activation `{other}`")),
                };
                if v["position_embedding_type"]
                    .as_str()
                    .is_some_and(|p| p != "absolute")
                {
                    return unsupported(format!(
                        "position embeddings {}",
                        v["position_embedding_type"]
                    ));
                }
                let hidden = need(&v, "hidden_size")?;
                let heads = need(&v, "num_attention_heads")?;
                let offset = match kind {
                    EncoderKind::Roberta => num(&v, "pad_token_id").unwrap_or(1) + 1,
                    _ => 0,
                };
                let max = need(&v, "max_position_embeddings")?;
                Ok(Self {
                    kind,
                    vocab_size: need(&v, "vocab_size")?,
                    hidden_size: hidden,
                    intermediate_size: need(&v, "intermediate_size")?,
                    n_layers: need(&v, "num_hidden_layers")?,
                    n_heads: heads,
                    head_dim: hidden / heads.max(1),
                    layer_norm_eps: v["layer_norm_eps"].as_f64().unwrap_or(1e-12) as f32,
                    mlp,
                    position_offset: offset,
                    rotary: None,
                    max_positions: max.saturating_sub(offset),
                    type_vocab_size: num(&v, "type_vocab_size").unwrap_or(0),
                    attn_bias: true,
                    mlp_bias: true,
                })
            }
            "nomic_bert" => {
                if v["prenorm"].as_bool() == Some(true) || v["use_rms_norm"].as_bool() == Some(true)
                {
                    return unsupported("a pre-norm or RMSNorm NomicBERT".to_string());
                }
                if v["rotary_emb_interleaved"].as_bool() == Some(true) {
                    return unsupported("interleaved rotary".to_string());
                }
                // Dynamic NTK rotary changes the frequencies only for inputs
                // longer than max_trained_positions: up to there it is plain
                // rotary, so inputs are cut there.
                let ntk_limit = if v["rotary_scaling_factor"].is_null() {
                    None
                } else {
                    Some(num(&v, "max_trained_positions").unwrap_or(2048))
                };
                if v["parallel_block"].as_bool() == Some(true) {
                    return unsupported("parallel blocks".to_string());
                }
                let hidden = need(&v, "n_embd")?;
                let heads = need(&v, "n_head")?;
                let head_dim = hidden / heads.max(1);
                let fraction = v["rotary_emb_fraction"].as_f64().unwrap_or(0.0);
                if fraction <= 0.0 {
                    return unsupported("NomicBERT without rotary positions".to_string());
                }
                let rotary_dim = (head_dim as f64 * fraction) as usize;
                let theta = v["rotary_emb_base"].as_f64().unwrap_or(10_000.0) as f32;
                let mlp = match v["activation_function"].as_str().unwrap_or("gelu") {
                    "swiglu" => EncoderMlp::SwiGlu,
                    "gelu" => EncoderMlp::Gelu { tanh: false },
                    "gelu_new" | "gelu_fast" | "gelu_pytorch_tanh" => {
                        EncoderMlp::Gelu { tanh: true }
                    }
                    other => return unsupported(format!("activation `{other}`")),
                };
                // A gated MLP rounds its width up to a multiple of 256.
                let inner = num(&v, "n_inner").unwrap_or(4 * hidden);
                let inner = match mlp {
                    EncoderMlp::SwiGlu => inner.div_ceil(256) * 256,
                    _ => inner,
                };
                let multiple = num(&v, "pad_vocab_size_multiple").unwrap_or(1).max(1);
                Ok(Self {
                    kind: EncoderKind::NomicBert,
                    vocab_size: need(&v, "vocab_size")?.div_ceil(multiple) * multiple,
                    hidden_size: hidden,
                    intermediate_size: inner,
                    n_layers: need(&v, "n_layer")?,
                    n_heads: heads,
                    head_dim,
                    layer_norm_eps: v["layer_norm_epsilon"].as_f64().unwrap_or(1e-12) as f32,
                    mlp,
                    position_offset: 0,
                    rotary: Some((theta, rotary_dim)),
                    max_positions: num(&v, "n_positions")
                        .unwrap_or(2048)
                        .min(ntk_limit.unwrap_or(usize::MAX)),
                    type_vocab_size: num(&v, "type_vocab_size").unwrap_or(0),
                    attn_bias: v["qkv_proj_bias"].as_bool().unwrap_or(true),
                    mlp_bias: v["mlp_fc1_bias"].as_bool().unwrap_or(true),
                })
            }
            other => unsupported(format!("encoder model_type `{other}`")),
        }
    }
}

/// One encoder layer. Matrices keep PyTorch's `[out, in]` layout.
pub struct EncoderLayer<T = Vec<f32>> {
    /// Q, K and V stacked.
    pub wqkv: T,
    pub bqkv: Option<T>,
    pub wo: T,
    pub bo: Option<T>,
    pub ln1: (T, T),
    /// GELU: W1 (`ff × d`). SwiGLU: gate then up, stacked (`2ff × d`).
    pub w_up: T,
    pub b_up: Option<T>,
    pub w_down: T,
    pub b_down: Option<T>,
    pub ln2: (T, T),
}

pub struct EncoderWeights<T = Vec<f32>> {
    pub word: T,
    /// Learned positions from position 0, with token type 0 added in.
    pub position: Option<T>,
    /// Token type 0's row, when there are no learned positions to fold it into.
    pub type_row: Option<T>,
    pub emb_ln: (T, T),
    pub layers: Vec<EncoderLayer<T>>,
}

/// Reads tensors under the first prefix the file uses.
struct Reader<'a> {
    source: &'a dyn WeightSource,
    registry: &'a DequantRegistry,
    prefix: String,
}

impl Reader<'_> {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ModelError> {
        let full = format!("{}{name}", self.prefix);
        let info = self.source.tensor_info(&full)?;
        if info.shape != shape {
            return Err(ModelError::Shape {
                name: full,
                expected: shape.to_vec(),
                got: info.shape.clone(),
            });
        }
        Ok(load_f32(self.source, self.registry, &full)?)
    }

    fn opt(
        &self,
        wanted: bool,
        name: &str,
        shape: &[usize],
    ) -> Result<Option<Vec<f32>>, ModelError> {
        if wanted {
            self.get(name, shape).map(Some)
        } else {
            Ok(None)
        }
    }

    fn ln(&self, name: &str, d: usize) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        Ok((
            self.get(&format!("{name}.weight"), &[d])?,
            self.get(&format!("{name}.bias"), &[d])?,
        ))
    }
}

fn stack(parts: &[Vec<f32>]) -> Vec<f32> {
    parts.concat()
}

impl EncoderWeights {
    /// Reads every tensor, under whichever prefix the file uses (none, as
    /// sentence-transformers saves them, or `bert.`, `roberta.`, `model.`).
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &EncoderConfig,
    ) -> Result<Self, ModelError> {
        let word = "embeddings.word_embeddings.weight";
        let prefix = ["", "bert.", "roberta.", "model.", "encoder."]
            .into_iter()
            .find(|p| source.tensor_info(&format!("{p}{word}")).is_ok())
            .ok_or_else(|| ModelError::Config(format!("no `{word}` in the file")))?;
        let r = Reader {
            source,
            registry,
            prefix: prefix.to_string(),
        };
        let (d, ff) = (c.hidden_size, c.intermediate_size);
        let word = r.get(word, &[c.vocab_size, d])?;
        let type_row = if c.type_vocab_size > 0 {
            let t = r.get(
                "embeddings.token_type_embeddings.weight",
                &[c.type_vocab_size, d],
            )?;
            Some(t[..d].to_vec())
        } else {
            None
        };
        let (position, type_row) = if c.rotary.is_none() {
            let rows = c.max_positions + c.position_offset;
            let all = r.get("embeddings.position_embeddings.weight", &[rows, d])?;
            let mut pos = all[c.position_offset * d..].to_vec();
            if let Some(t) = &type_row {
                for row in pos.chunks_exact_mut(d) {
                    row.iter_mut().zip(t).for_each(|(p, t)| *p += t);
                }
            }
            (Some(pos), None)
        } else {
            (None, type_row)
        };
        let mut layers = Vec::with_capacity(c.n_layers);
        for i in 0..c.n_layers {
            layers.push(match c.kind {
                EncoderKind::Bert | EncoderKind::Roberta => {
                    let p = format!("encoder.layer.{i}");
                    let a = format!("{p}.attention");
                    let w = |n: &str, s: &[usize]| r.get(&format!("{a}.self.{n}"), s);
                    EncoderLayer {
                        wqkv: stack(&[
                            w("query.weight", &[d, d])?,
                            w("key.weight", &[d, d])?,
                            w("value.weight", &[d, d])?,
                        ]),
                        bqkv: Some(stack(&[
                            w("query.bias", &[d])?,
                            w("key.bias", &[d])?,
                            w("value.bias", &[d])?,
                        ])),
                        wo: r.get(&format!("{a}.output.dense.weight"), &[d, d])?,
                        bo: Some(r.get(&format!("{a}.output.dense.bias"), &[d])?),
                        ln1: r.ln(&format!("{a}.output.LayerNorm"), d)?,
                        w_up: r.get(&format!("{p}.intermediate.dense.weight"), &[ff, d])?,
                        b_up: Some(r.get(&format!("{p}.intermediate.dense.bias"), &[ff])?),
                        w_down: r.get(&format!("{p}.output.dense.weight"), &[d, ff])?,
                        b_down: Some(r.get(&format!("{p}.output.dense.bias"), &[d])?),
                        ln2: r.ln(&format!("{p}.output.LayerNorm"), d)?,
                    }
                }
                EncoderKind::NomicBert => {
                    let p = format!("encoder.layers.{i}");
                    let (bias, mlp_bias) = (c.attn_bias, c.mlp_bias);
                    let (w_up, b_up) = match c.mlp {
                        EncoderMlp::SwiGlu => (
                            // swiglu's gate (fc12) first, then its up (fc11).
                            stack(&[
                                r.get(&format!("{p}.mlp.fc12.weight"), &[ff, d])?,
                                r.get(&format!("{p}.mlp.fc11.weight"), &[ff, d])?,
                            ]),
                            if mlp_bias {
                                Some(stack(&[
                                    r.get(&format!("{p}.mlp.fc12.bias"), &[ff])?,
                                    r.get(&format!("{p}.mlp.fc11.bias"), &[ff])?,
                                ]))
                            } else {
                                None
                            },
                        ),
                        EncoderMlp::Gelu { .. } => (
                            r.get(&format!("{p}.mlp.fc1.weight"), &[ff, d])?,
                            r.opt(mlp_bias, &format!("{p}.mlp.fc1.bias"), &[ff])?,
                        ),
                    };
                    EncoderLayer {
                        wqkv: r.get(&format!("{p}.attn.Wqkv.weight"), &[3 * d, d])?,
                        bqkv: r.opt(bias, &format!("{p}.attn.Wqkv.bias"), &[3 * d])?,
                        wo: r.get(&format!("{p}.attn.out_proj.weight"), &[d, d])?,
                        bo: r.opt(bias, &format!("{p}.attn.out_proj.bias"), &[d])?,
                        ln1: r.ln(&format!("{p}.norm1"), d)?,
                        w_up,
                        b_up,
                        w_down: r.get(&format!("{p}.mlp.fc2.weight"), &[d, ff])?,
                        b_down: r.opt(c.mlp_bias, &format!("{p}.mlp.fc2.bias"), &[d])?,
                        ln2: r.ln(&format!("{p}.norm2"), d)?,
                    }
                }
            });
        }
        let emb_ln = match c.kind {
            EncoderKind::NomicBert => r.ln("emb_ln", d)?,
            _ => r.ln("embeddings.LayerNorm", d)?,
        };
        Ok(Self {
            word,
            position,
            type_row,
            emb_ln,
            layers,
        })
    }

    /// Every weight value: the model's size in values.
    pub fn values(&self) -> usize {
        let opt = |t: &Option<Vec<f32>>| t.as_ref().map_or(0, Vec::len);
        let layers: usize = self
            .layers
            .iter()
            .map(|l| {
                l.wqkv.len()
                    + l.wo.len()
                    + l.w_up.len()
                    + l.w_down.len()
                    + opt(&l.bqkv)
                    + opt(&l.bo)
                    + opt(&l.b_up)
                    + opt(&l.b_down)
                    + 2 * (l.ln1.0.len() + l.ln2.0.len())
            })
            .sum();
        self.word.len()
            + opt(&self.position)
            + opt(&self.type_row)
            + 2 * self.emb_ln.0.len()
            + layers
    }
}

/// A layer on the device.
struct DeviceLayer<T> {
    wqkv: T,
    bqkv: Option<T>,
    wo: T,
    bo: Option<T>,
    ln1: (T, T),
    w_up: T,
    b_up: Option<T>,
    w_down: T,
    b_down: Option<T>,
    ln2: (T, T),
}

/// Tokens per page of the per-call cache.
const PAGE: usize = 16;

/// The encoder on a `Backend`, for batches of whole sequences.
pub struct Encoder<B: Backend> {
    backend: B,
    config: EncoderConfig,
    spec: EmbedSpec,
    precision: Precision,
    word: B::Buffer,
    position: Option<B::Buffer>,
    type_row: Option<B::Buffer>,
    emb_ln: (B::Buffer, B::Buffer),
    layers: Vec<DeviceLayer<B::Buffer>>,
    attn: PagedAttention,
    max_batch: usize,
    max_tokens: usize,
    max_context: usize,
    // One row per token.
    h: B::Buffer,
    tmp: B::Buffer,
    qkv: B::Buffer,
    q: B::Buffer,
    att: B::Buffer,
    proj: B::Buffer,
    up: B::Buffer,
    ffn: B::Buffer,
    scores: B::Buffer,
    k_cache: B::Buffer,
    v_cache: B::Buffer,
    // One step's indices.
    ids: B::Indices,
    positions: B::Indices,
    zeros: B::Indices,
    slots: B::Indices,
    table: B::Indices,
    lens: B::Indices,
    tiles: B::Indices,
    host: Host,
}

#[derive(Default)]
struct Host {
    ids: Vec<u32>,
    positions: Vec<u32>,
    zeros: Vec<u32>,
    slots: Vec<u32>,
    table: Vec<u32>,
    lens: Vec<u32>,
    tiles: Vec<u32>,
    hidden: Vec<f32>,
    out: Vec<f32>,
}

impl<B: Backend> Encoder<B> {
    /// Uploads the weights (matrices as `precision.weights`; embedding tables,
    /// norms and biases in f32) and allocates every buffer for `max_tokens`
    /// tokens in up to `max_batch` sequences of up to `max_context`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        backend: B,
        config: EncoderConfig,
        weights: &EncoderWeights,
        spec: EmbedSpec,
        precision: Precision,
        max_batch: usize,
        max_tokens: usize,
        max_context: usize,
    ) -> Result<Self, ModelError> {
        if !backend.dtypes().contains(&precision.weights) {
            return Err(ModelError::Unsupported(format!(
                "{} weights on the {} backend",
                precision.weights.name(),
                backend.name()
            )));
        }
        let c = &config;
        let b = &backend;
        let wd = precision.weights;
        let max_context = max_context.min(c.max_positions).min(max_tokens).max(1);
        let (max_batch, rows) = (max_batch.max(1), max_tokens.max(1));
        let up = |t: &Vec<f32>| b.upload(t);
        let opt = |t: &Option<Vec<f32>>| t.as_ref().map(|t| b.upload(t)).transpose();
        let mut layers = Vec::with_capacity(weights.layers.len());
        for l in &weights.layers {
            layers.push(DeviceLayer {
                wqkv: b.upload_as(&l.wqkv, wd)?,
                bqkv: opt(&l.bqkv)?,
                wo: b.upload_as(&l.wo, wd)?,
                bo: opt(&l.bo)?,
                ln1: (up(&l.ln1.0)?, up(&l.ln1.1)?),
                w_up: b.upload_as(&l.w_up, wd)?,
                b_up: opt(&l.b_up)?,
                w_down: b.upload_as(&l.w_down, wd)?,
                b_down: opt(&l.b_down)?,
                ln2: (up(&l.ln2.0)?, up(&l.ln2.1)?),
            });
        }
        let d = c.hidden_size;
        let up_width = match c.mlp {
            EncoderMlp::SwiGlu => 2 * c.intermediate_size,
            EncoderMlp::Gelu { .. } => c.intermediate_size,
        };
        // The per-call cache: each sequence starts on a page of its own.
        let pages = rows / PAGE + max_batch + 1;
        let max_pages = max_context.div_ceil(PAGE);
        let mut attn = PagedAttention {
            n_heads: c.n_heads,
            n_kv_heads: c.n_heads,
            head_dim: c.head_dim,
            page_size: PAGE,
            max_pages,
            kernel: AttentionKernel::FlashDecode,
            kv_dtype: Dtype::F32,
            rules: Default::default(),
        };
        if !b.attention_kernels().contains(&attn.kernel) || !attn.supported() {
            attn.kernel = AttentionKernel::Reference;
        }
        let scratch = attn.scratch(rows).unwrap_or(0).max(1);
        Ok(Self {
            word: up(&weights.word)?,
            position: opt(&weights.position)?,
            type_row: opt(&weights.type_row)?,
            emb_ln: (up(&weights.emb_ln.0)?, up(&weights.emb_ln.1)?),
            layers,
            attn,
            max_batch,
            max_tokens: rows,
            max_context,
            h: b.alloc(rows * d)?,
            tmp: b.alloc(rows * d)?,
            qkv: b.alloc(rows * 3 * d)?,
            q: b.alloc(rows * d)?,
            att: b.alloc(rows * d)?,
            proj: b.alloc(rows * d)?,
            up: b.alloc(rows * up_width)?,
            ffn: b.alloc(rows * c.intermediate_size)?,
            scores: b.alloc(scratch)?,
            k_cache: b.alloc(pages * PAGE * d)?,
            v_cache: b.alloc(pages * PAGE * d)?,
            ids: b.alloc_indices(rows)?,
            positions: b.alloc_indices(rows)?,
            zeros: b.alloc_indices(rows)?,
            slots: b.alloc_indices(rows)?,
            table: b.alloc_indices(rows * max_pages)?,
            lens: b.alloc_indices(rows)?,
            tiles: b.alloc_indices(2 * rows)?,
            host: Host::default(),
            spec,
            precision,
            config,
            backend,
        })
    }

    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }

    pub fn spec(&self) -> EmbedSpec {
        self.spec
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    pub fn attention_kernel(&self) -> AttentionKernel {
        self.attn.kernel
    }

    /// Runs `inputs` through every layer and returns the last hidden states:
    /// one row of `hidden_size` per token, input after input.
    pub fn hidden(&mut self, inputs: &[&[u32]]) -> Result<&[f32], ModelError> {
        let n = self.prepare(inputs)?;
        self.compute(n)?;
        let len = n * self.config.hidden_size;
        self.host.hidden.resize(len, 0.0);
        self.backend.download(&self.h, &mut self.host.hidden)?;
        Ok(&self.host.hidden)
    }

    /// Checks the inputs and writes one row of indices per token.
    fn prepare(&mut self, inputs: &[&[u32]]) -> Result<usize, ModelError> {
        if inputs.is_empty() || inputs.len() > self.max_batch {
            return Err(ModelError::Batch(format!(
                "{} inputs in a call, between 1 and {} allowed",
                inputs.len(),
                self.max_batch
            )));
        }
        let rows: usize = inputs.iter().map(|i| i.len()).sum();
        if rows > self.max_tokens {
            return Err(ModelError::Batch(format!(
                "{rows} tokens in a call, at most {} allowed",
                self.max_tokens
            )));
        }
        let vocab = self.config.vocab_size;
        let max_pages = self.attn.max_pages;
        let h = &mut self.host;
        for v in [
            &mut h.ids,
            &mut h.positions,
            &mut h.zeros,
            &mut h.slots,
            &mut h.table,
            &mut h.lens,
        ] {
            v.clear();
        }
        let mut page = 0usize;
        for input in inputs {
            let n = input.len();
            if n == 0 || n > self.max_context {
                return Err(ModelError::Batch(format!(
                    "an input of {n} tokens; 1 to {} allowed",
                    self.max_context
                )));
            }
            let pages: Vec<u32> = (page..page + n.div_ceil(PAGE)).map(|p| p as u32).collect();
            for (t, &token) in input.iter().enumerate() {
                if token as usize >= vocab {
                    return Err(ModelError::TokenOutOfRange { token, vocab });
                }
                h.ids.push(token);
                h.positions.push(t as u32);
                h.zeros.push(0);
                h.slots.push(((page + t / PAGE) * PAGE + t % PAGE) as u32);
                h.table.extend_from_slice(&pages);
                h.table.resize(h.table.len() + max_pages - pages.len(), 0);
                // Every token sees the whole sequence.
                h.lens.push(n as u32);
            }
            page += n.div_ceil(PAGE);
        }
        let b = &self.backend;
        let total_pages = (self.k_cache.len() / (PAGE * self.config.hidden_size)) as u32;
        b.write_indices(&h.ids, vocab as u32, &mut self.ids)?;
        b.write_indices(&h.positions, self.max_context as u32, &mut self.positions)?;
        b.write_indices(&h.zeros, 1, &mut self.zeros)?;
        b.write_indices(&h.slots, total_pages * PAGE as u32, &mut self.slots)?;
        b.write_indices(&h.table, total_pages, &mut self.table)?;
        b.write_indices(&h.lens, (max_pages * PAGE) as u32 + 1, &mut self.lens)?;
        attention_tiles(
            inputs.iter().map(|i| i.len()),
            self.attn.tile_rows(),
            &mut h.tiles,
        );
        b.write_indices(&h.tiles, rows as u32 + 1, &mut self.tiles)?;
        Ok(rows)
    }

    /// Every kernel of one call over `n` prepared rows; the last hidden
    /// states end in `h`.
    fn compute(&mut self, n: usize) -> Result<(), ModelError> {
        let c = &self.config;
        let (d, ff, eps) = (c.hidden_size, c.intermediate_size, c.layer_norm_eps);
        let b = &self.backend;
        // Embeddings: word, plus position (with token type 0 folded in) or
        // the token type row, then LayerNorm.
        b.gather_rows(&self.word, d, &self.ids, &mut self.tmp)?;
        if let Some(pos) = &self.position {
            b.gather_rows(pos, d, &self.positions, &mut self.proj)?;
            b.add_in_place(&mut self.tmp, &self.proj, n * d)?;
        }
        if let Some(t) = &self.type_row {
            b.bias_add(&mut self.tmp, t, n)?;
        }
        b.layer_norm(
            &self.tmp,
            &self.emb_ln.0,
            &self.emb_ln.1,
            eps,
            n,
            &mut self.h,
        )?;
        let layout = QkvLayout {
            n_heads: c.n_heads,
            n_kv_heads: c.n_heads,
            head_dim: c.head_dim,
        };
        // Rotary turns by each token's position; without it, position 0
        // turns by nothing and the call only adds the bias and writes K, V.
        let (theta, rotary_dim, positions) = match c.rotary {
            Some((theta, dim)) => (
                theta,
                if dim == c.head_dim { 0 } else { dim },
                &self.positions,
            ),
            None => (10_000.0, 0, &self.zeros),
        };
        for l in &self.layers {
            b.matmul(&l.wqkv, &self.h, n, d, &mut self.qkv)?;
            let prep = QkvPrep {
                bias: l.bqkv.as_ref(),
                q_norm: None,
                k_norm: None,
                norm_eps: 0.0,
                rotary_dim,
                rope_pairs: 0,
                v_norm: false,
                rope_factor: 0.0,
            };
            b.rope_write_kv(
                &self.qkv,
                layout,
                prep,
                positions,
                theta,
                &self.slots,
                &mut self.q,
                &mut self.k_cache,
                &mut self.v_cache,
                Dtype::F32,
            )?;
            b.paged_attention(
                &self.q,
                &self.k_cache,
                &self.v_cache,
                &self.attn,
                &self.table,
                &self.lens,
                &self.tiles,
                &mut self.scores,
                &mut self.att,
            )?;
            b.matmul(&l.wo, &self.att, n, d, &mut self.proj)?;
            if let Some(bo) = &l.bo {
                b.bias_add(&mut self.proj, bo, n)?;
            }
            b.add_layer_norm(&mut self.h, &self.proj, &l.ln1.0, &l.ln1.1, eps, n)?;
            b.matmul(&l.w_up, &self.h, n, d, &mut self.up)?;
            if let Some(bu) = &l.b_up {
                b.bias_add(&mut self.up, bu, n)?;
            }
            let inner = match c.mlp {
                EncoderMlp::Gelu { tanh } => {
                    b.gelu(&mut self.up, n * ff, tanh)?;
                    &self.up
                }
                EncoderMlp::SwiGlu => {
                    b.swiglu(&self.up, ff, n, &mut self.ffn)?;
                    &self.ffn
                }
            };
            b.matmul(&l.w_down, inner, n, ff, &mut self.proj)?;
            if let Some(bd) = &l.b_down {
                b.bias_add(&mut self.proj, bd, n)?;
            }
            b.add_layer_norm(&mut self.h, &self.proj, &l.ln2.0, &l.ln2.1, eps, n)?;
        }
        Ok(())
    }
}

impl<B: Backend> EmbeddingModel for Encoder<B> {
    fn dim(&self) -> usize {
        self.config.hidden_size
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

    fn embed(&mut self, inputs: &[&[u32]]) -> Result<&[f32], GenerateError> {
        self.hidden(inputs)?;
        let d = self.config.hidden_size;
        let h = &mut self.host;
        h.out.resize(inputs.len() * d, 0.0);
        let mut first = 0;
        for (input, out) in inputs.iter().zip(h.out.chunks_exact_mut(d)) {
            let rows = &h.hidden[first * d..(first + input.len()) * d];
            pool(rows, d, self.spec, out);
            first += input.len();
        }
        Ok(&self.host.out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_three_families() {
        let fixture = |name: &str| {
            std::fs::read_to_string(format!(
                "{}/tests/fixtures/{name}/config.json",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap()
        };
        let bert = EncoderConfig::from_json(&fixture("tiny_bert")).unwrap();
        assert_eq!(
            (bert.kind, bert.position_offset, bert.head_dim),
            (EncoderKind::Bert, 0, 32)
        );
        assert_eq!(bert.mlp, EncoderMlp::Gelu { tanh: false });
        let xlmr = EncoderConfig::from_json(&fixture("tiny_xlmr")).unwrap();
        // 66 rows, positions from pad_token_id + 1 = 2: 64 usable.
        assert_eq!(
            (xlmr.kind, xlmr.position_offset, xlmr.max_positions),
            (EncoderKind::Roberta, 2, 64)
        );
        let nomic = EncoderConfig::from_json(&fixture("tiny_nomic")).unwrap();
        assert_eq!(nomic.rotary, Some((1000.0, 32)));
        assert_eq!(
            (nomic.mlp, nomic.attn_bias, nomic.intermediate_size),
            (EncoderMlp::SwiGlu, false, 256)
        );
        assert!(EncoderConfig::is_encoder(&fixture("tiny_bert")));
        assert!(!EncoderConfig::is_encoder(&fixture("tiny_qwen3")));
    }
}
