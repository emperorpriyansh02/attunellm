//! Whisper (OpenAI's speech recognizer, as Hugging Face's
//! `WhisperForConditionalGeneration` stores it): every Whisper size, the
//! `.en` models, large-v3 and its turbo, distil-whisper and fine-tunes.
//!
//! The encoder reads a window of log-mel frames (30 s: 3,000 frames): two
//! convolutions with GELU (the second halves the frames), stored positions,
//! then pre-norm Transformer layers with every frame attending to every
//! other. The decoder is a pre-norm Transformer over text tokens with learned
//! positions; each layer attends to its own past (the paged KV cache) and
//! then to the encoder's output (cross-attention). LayerNorm and GELU
//! throughout; the key projections have no bias; the output layer is the
//! token table.
//!
//! The encoder runs once per sequence, in the step that brings the
//! sequence's first chunk and its media. Each decoder layer's cross-attention
//! keys and values are kept for the sequence's slot from then on, in a cache
//! of their own.

use std::collections::BTreeMap;

use attunellm_core::{
    AttentionKernel, AttentionPlan, Backend, BatchLanguageModel, Conv1d, DeviceBuffer, Dtype,
    GenerateError, Media, PagedAttention, Precision, QkvLayout, QkvPrep, SeqChunk, WeightSource,
    attention_tiles, load_f32,
};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::cache::PagedKvCache;
use crate::error::ModelError;
use crate::llama::{SCRATCH_ROWS, reserve};

/// Tokens per page of the encoder's per-step cache and of the
/// cross-attention cache.
const PAGE: usize = 16;

/// The kernels to try, in order, when the planned one cannot run a step.
const FALLBACKS: [AttentionKernel; 4] = [
    AttentionKernel::Tiled,
    AttentionKernel::BatchDecode,
    AttentionKernel::FlashDecode,
    AttentionKernel::Reference,
];

/// A Whisper model's shape (its `config.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct WhisperConfig {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub encoder_heads: usize,
    pub decoder_heads: usize,
    pub encoder_ffn: usize,
    pub decoder_ffn: usize,
    /// Mel bins of the input (80; 128 for large-v3).
    pub n_mels: usize,
    /// Encoder positions: half the frames of a window (1,500 for 30 s).
    pub source_positions: usize,
    /// The longest decoder sequence (448).
    pub target_positions: usize,
    pub vocab_size: usize,
    pub layer_norm_eps: f32,
}

fn num(v: &Value, key: &str) -> Option<usize> {
    v[key].as_u64().map(|n| n as usize)
}

fn need(v: &Value, key: &str) -> Result<usize, ModelError> {
    num(v, key).ok_or_else(|| ModelError::Config(format!("`{key}` missing")))
}

impl WhisperConfig {
    /// Whether a `config.json` describes a Whisper model.
    pub fn is_whisper(config_json: &str) -> bool {
        serde_json::from_str::<Value>(config_json)
            .is_ok_and(|v| v["model_type"].as_str() == Some("whisper"))
    }

    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        if v["model_type"].as_str() != Some("whisper") {
            return Err(ModelError::Config(format!(
                "model_type {} is not whisper",
                v["model_type"]
            )));
        }
        let activation = v["activation_function"].as_str().unwrap_or("gelu");
        if activation != "gelu" {
            return Err(ModelError::Unsupported(format!("activation {activation}")));
        }
        if v["scale_embedding"].as_bool() == Some(true) {
            return Err(ModelError::Unsupported("scaled embeddings".to_string()));
        }
        let c = Self {
            d_model: need(&v, "d_model")?,
            encoder_layers: need(&v, "encoder_layers")?,
            decoder_layers: need(&v, "decoder_layers")?,
            encoder_heads: need(&v, "encoder_attention_heads")?,
            decoder_heads: need(&v, "decoder_attention_heads")?,
            encoder_ffn: need(&v, "encoder_ffn_dim")?,
            decoder_ffn: need(&v, "decoder_ffn_dim")?,
            n_mels: num(&v, "num_mel_bins").unwrap_or(80),
            source_positions: num(&v, "max_source_positions").unwrap_or(1500),
            target_positions: num(&v, "max_target_positions").unwrap_or(448),
            vocab_size: need(&v, "vocab_size")?,
            // nn.LayerNorm's default; Whisper's config does not say.
            layer_norm_eps: 1e-5,
        };
        for heads in [c.encoder_heads, c.decoder_heads] {
            if heads == 0 || !c.d_model.is_multiple_of(heads) {
                return Err(ModelError::Config(format!(
                    "d_model {} over {heads} heads",
                    c.d_model
                )));
            }
        }
        if c.decoder_layers == 0 || c.encoder_layers == 0 || c.source_positions == 0 {
            return Err(ModelError::Config(
                "an empty encoder or decoder".to_string(),
            ));
        }
        Ok(c)
    }

    /// Mel frames in one window: twice the encoder positions.
    pub fn frames(&self) -> usize {
        2 * self.source_positions
    }

    fn encoder_head_dim(&self) -> usize {
        self.d_model / self.encoder_heads
    }

    fn decoder_head_dim(&self) -> usize {
        self.d_model / self.decoder_heads
    }
}

/// Whether to write down what was said or to translate it into English.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Task {
    #[default]
    Transcribe,
    Translate,
}

/// How Whisper decodes (its `generation_config.json`): the tokens that start
/// a transcript, the languages it knows, and the tokens it never writes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WhisperGeneration {
    pub decoder_start: u32,
    pub eos: u32,
    /// Never generated.
    pub suppress: Vec<u32>,
    /// Not generated as the first token after the prompt.
    pub begin_suppress: Vec<u32>,
    pub no_timestamps: Option<u32>,
    /// Language code ("en") to its token.
    pub languages: BTreeMap<String, u32>,
    /// "transcribe" and "translate" to their tokens.
    pub tasks: BTreeMap<String, u32>,
    pub multilingual: bool,
}

fn ids(v: &Value) -> Vec<u32> {
    match v {
        Value::Array(a) => a
            .iter()
            .filter_map(|x| x.as_u64())
            .map(|x| x as u32)
            .collect(),
        Value::Number(n) => n.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
        _ => Vec::new(),
    }
}

impl WhisperGeneration {
    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        let first = |key: &str| {
            ids(&v[key])
                .first()
                .copied()
                .ok_or_else(|| ModelError::Config(format!("`{key}` missing")))
        };
        let map = |key: &str, strip: bool| -> BTreeMap<String, u32> {
            v[key]
                .as_object()
                .map(|m| {
                    m.iter()
                        .filter_map(|(k, id)| {
                            let name = if strip {
                                k.trim_start_matches("<|").trim_end_matches("|>")
                            } else {
                                k.as_str()
                            };
                            Some((name.to_string(), id.as_u64()? as u32))
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        let languages = map("lang_to_id", true);
        Ok(Self {
            decoder_start: first("decoder_start_token_id")?,
            eos: first("eos_token_id")?,
            suppress: ids(&v["suppress_tokens"]),
            begin_suppress: ids(&v["begin_suppress_tokens"]),
            no_timestamps: ids(&v["no_timestamps_token_id"]).first().copied(),
            multilingual: v["is_multilingual"]
                .as_bool()
                .unwrap_or(!languages.is_empty()),
            languages,
            tasks: map("task_to_id", false),
        })
    }

    /// The decoder prompt, as transformers builds it: the start token, then
    /// (multilingual models) the language and the task, then "no
    /// timestamps". English-only models take neither language nor task.
    pub fn prompt(&self, language: Option<&str>, task: Task) -> Result<Vec<u32>, ModelError> {
        let mut out = vec![self.decoder_start];
        if self.multilingual {
            let lang = language.unwrap_or("en");
            let id = self.languages.get(lang).ok_or_else(|| {
                ModelError::Config(format!(
                    "language `{lang}` is not one of the model's {} ({})",
                    self.languages.len(),
                    self.languages
                        .keys()
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })?;
            out.push(*id);
            let name = match task {
                Task::Transcribe => "transcribe",
                Task::Translate => "translate",
            };
            let id = self
                .tasks
                .get(name)
                .ok_or_else(|| ModelError::Config(format!("no `{name}` task")))?;
            out.push(*id);
        } else {
            if language.is_some_and(|l| l != "en") {
                return Err(ModelError::Config(
                    "this model knows English only".to_string(),
                ));
            }
            if task == Task::Translate {
                return Err(ModelError::Config(
                    "an English-only model does not translate".to_string(),
                ));
            }
        }
        out.extend(self.no_timestamps);
        Ok(out)
    }
}

/// One encoder layer's weights (`T` = host vectors or device buffers).
#[derive(Clone, Debug)]
pub struct EncoderLayer<T> {
    pub ln1: (T, T),
    /// Query, key and value projections stacked, [3·d][d].
    pub wqkv: T,
    /// Their biases; the key's is zero.
    pub bqkv: T,
    pub wo: T,
    pub bo: T,
    pub ln2: (T, T),
    pub fc1: T,
    pub b1: T,
    pub fc2: T,
    pub b2: T,
}

/// One decoder layer's weights.
#[derive(Clone, Debug)]
pub struct DecoderLayer<T> {
    pub ln1: (T, T),
    pub wqkv: T,
    pub bqkv: T,
    pub wo: T,
    pub bo: T,
    /// Cross-attention: its norm, query, key and value (from the encoder's
    /// output) and output projections.
    pub ln_cross: (T, T),
    pub wq_cross: T,
    pub bq_cross: T,
    pub wk_cross: T,
    pub bk_cross: T,
    pub wv_cross: T,
    pub bv_cross: T,
    pub wo_cross: T,
    pub bo_cross: T,
    pub ln2: (T, T),
    pub fc1: T,
    pub b1: T,
    pub fc2: T,
    pub b2: T,
}

/// Every weight of a Whisper model, in f32 on the host.
#[derive(Clone, Debug)]
pub struct WhisperWeights {
    /// The stem's convolutions, laid out [out][kernel][in] for im2col.
    pub conv1: (Vec<f32>, Vec<f32>),
    pub conv2: (Vec<f32>, Vec<f32>),
    /// [source positions][d].
    pub encoder_positions: Vec<f32>,
    pub encoder: Vec<EncoderLayer<Vec<f32>>>,
    pub encoder_ln: (Vec<f32>, Vec<f32>),
    /// The token table, also the output layer: [vocab][d].
    pub embed: Vec<f32>,
    /// [target positions][d].
    pub decoder_positions: Vec<f32>,
    pub decoder: Vec<DecoderLayer<Vec<f32>>>,
    pub decoder_ln: (Vec<f32>, Vec<f32>),
}

/// Reads tensors under a prefix.
struct Reader<'a> {
    source: &'a dyn WeightSource,
    registry: &'a DequantRegistry,
    prefix: &'static str,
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

    /// A bias that may be absent (Whisper's key projections have none).
    fn bias_or_zero(&self, name: &str, d: usize) -> Result<Vec<f32>, ModelError> {
        if self
            .source
            .tensor_info(&format!("{}{name}", self.prefix))
            .is_ok()
        {
            self.get(name, &[d])
        } else {
            Ok(vec![0.0; d])
        }
    }

    fn ln(&self, name: &str, d: usize) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        Ok((
            self.get(&format!("{name}.weight"), &[d])?,
            self.get(&format!("{name}.bias"), &[d])?,
        ))
    }

    fn linear(
        &self,
        name: &str,
        out: usize,
        inp: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        Ok((
            self.get(&format!("{name}.weight"), &[out, inp])?,
            self.bias_or_zero(&format!("{name}.bias"), out)?,
        ))
    }

    /// Query, key and value of an attention block, stacked.
    fn qkv(&self, base: &str, d: usize) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let (wq, bq) = self.linear(&format!("{base}.q_proj"), d, d)?;
        let (wk, bk) = self.linear(&format!("{base}.k_proj"), d, d)?;
        let (wv, bv) = self.linear(&format!("{base}.v_proj"), d, d)?;
        Ok(([wq, wk, wv].concat(), [bq, bk, bv].concat()))
    }

    /// A convolution's weights, [out][in][kernel] in the file, turned to
    /// [out][kernel][in].
    fn conv(&self, name: &str, out: usize, inp: usize) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let k = 3;
        let w = self.get(&format!("{name}.weight"), &[out, inp, k])?;
        let mut t = vec![0.0; w.len()];
        for o in 0..out {
            for i in 0..inp {
                for j in 0..k {
                    t[(o * k + j) * inp + i] = w[(o * inp + i) * k + j];
                }
            }
        }
        Ok((t, self.get(&format!("{name}.bias"), &[out])?))
    }
}

impl WhisperWeights {
    /// Reads every tensor, with or without the `model.` prefix.
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &WhisperConfig,
    ) -> Result<Self, ModelError> {
        let probe = "encoder.conv1.weight";
        let prefix = ["model.", ""]
            .into_iter()
            .find(|p| source.tensor_info(&format!("{p}{probe}")).is_ok())
            .ok_or_else(|| ModelError::Config(format!("no `{probe}` in the file")))?;
        let r = Reader {
            source,
            registry,
            prefix,
        };
        let d = c.d_model;
        let mut encoder = Vec::with_capacity(c.encoder_layers);
        for i in 0..c.encoder_layers {
            let p = format!("encoder.layers.{i}");
            let (wqkv, bqkv) = r.qkv(&format!("{p}.self_attn"), d)?;
            let (wo, bo) = r.linear(&format!("{p}.self_attn.out_proj"), d, d)?;
            let (fc1, b1) = r.linear(&format!("{p}.fc1"), c.encoder_ffn, d)?;
            let (fc2, b2) = r.linear(&format!("{p}.fc2"), d, c.encoder_ffn)?;
            encoder.push(EncoderLayer {
                ln1: r.ln(&format!("{p}.self_attn_layer_norm"), d)?,
                wqkv,
                bqkv,
                wo,
                bo,
                ln2: r.ln(&format!("{p}.final_layer_norm"), d)?,
                fc1,
                b1,
                fc2,
                b2,
            });
        }
        let mut decoder = Vec::with_capacity(c.decoder_layers);
        for i in 0..c.decoder_layers {
            let p = format!("decoder.layers.{i}");
            let (wqkv, bqkv) = r.qkv(&format!("{p}.self_attn"), d)?;
            let (wo, bo) = r.linear(&format!("{p}.self_attn.out_proj"), d, d)?;
            let (wq_cross, bq_cross) = r.linear(&format!("{p}.encoder_attn.q_proj"), d, d)?;
            let (wk_cross, bk_cross) = r.linear(&format!("{p}.encoder_attn.k_proj"), d, d)?;
            let (wv_cross, bv_cross) = r.linear(&format!("{p}.encoder_attn.v_proj"), d, d)?;
            let (wo_cross, bo_cross) = r.linear(&format!("{p}.encoder_attn.out_proj"), d, d)?;
            let (fc1, b1) = r.linear(&format!("{p}.fc1"), c.decoder_ffn, d)?;
            let (fc2, b2) = r.linear(&format!("{p}.fc2"), d, c.decoder_ffn)?;
            decoder.push(DecoderLayer {
                ln1: r.ln(&format!("{p}.self_attn_layer_norm"), d)?,
                wqkv,
                bqkv,
                wo,
                bo,
                ln_cross: r.ln(&format!("{p}.encoder_attn_layer_norm"), d)?,
                wq_cross,
                bq_cross,
                wk_cross,
                bk_cross,
                wv_cross,
                bv_cross,
                wo_cross,
                bo_cross,
                ln2: r.ln(&format!("{p}.final_layer_norm"), d)?,
                fc1,
                b1,
                fc2,
                b2,
            });
        }
        Ok(Self {
            conv1: r.conv("encoder.conv1", d, c.n_mels)?,
            conv2: r.conv("encoder.conv2", d, d)?,
            encoder_positions: r.get("encoder.embed_positions.weight", &[c.source_positions, d])?,
            encoder,
            encoder_ln: r.ln("encoder.layer_norm", d)?,
            embed: r.get("decoder.embed_tokens.weight", &[c.vocab_size, d])?,
            decoder_positions: r.get("decoder.embed_positions.weight", &[c.target_positions, d])?,
            decoder,
            decoder_ln: r.ln("decoder.layer_norm", d)?,
        })
    }
}

/// How the model is sized: its steps and how many sequences it keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WhisperLayout {
    /// Tokens per page of the decoder's KV cache.
    pub page_size: usize,
    /// Sequences to keep (each with its cross-attention keys and values);
    /// fewer if the device has no room.
    pub max_batch: usize,
    /// Decoder tokens in one step, all sequences together.
    pub max_tokens: usize,
    /// Audio windows the encoder reads in one step.
    pub max_media: usize,
}

impl Default for WhisperLayout {
    fn default() -> Self {
        Self {
            page_size: 16,
            max_batch: 64,
            max_tokens: 512,
            max_media: 4,
        }
    }
}

/// The encoder's buffers, for `max_media` windows.
struct EncoderScratch<B: Backend> {
    mel: B::Buffer,
    cols: B::Buffer,
    conv: B::Buffer,
    h: B::Buffer,
    xb: B::Buffer,
    qkv: B::Buffer,
    q: B::Buffer,
    att: B::Buffer,
    proj: B::Buffer,
    up: B::Buffer,
    scores: B::Buffer,
    k_cache: B::Buffer,
    v_cache: B::Buffer,
    zeros: B::Indices,
    slots: B::Indices,
    table: B::Indices,
    lens: B::Indices,
    tiles: B::Indices,
    /// Each encoder row's place in the cross-attention cache.
    cross_slots: B::Indices,
}

#[derive(Default)]
struct Host {
    ids: Vec<u32>,
    positions: Vec<u32>,
    zeros: Vec<u32>,
    slots: Vec<u32>,
    table: Vec<u32>,
    lens: Vec<u32>,
    cross_table: Vec<u32>,
    cross_lens: Vec<u32>,
    last_rows: Vec<u32>,
    bias_rows: Vec<u32>,
    tiles: Vec<u32>,
    /// This step's windows: (chunk, slot).
    media: Vec<(usize, usize)>,
    mel: Vec<f32>,
    enc_zeros: Vec<u32>,
    enc_slots: Vec<u32>,
    enc_table: Vec<u32>,
    enc_lens: Vec<u32>,
    enc_tiles: Vec<u32>,
    cross_slots: Vec<u32>,
    slot_used: Vec<bool>,
    next: Vec<u32>,
    logits: Vec<f32>,
    out: Vec<f32>,
}

/// Whisper on a `Backend`, for batches of sequences with their audio.
pub struct Whisper<B: Backend> {
    backend: B,
    config: WhisperConfig,
    precision: Precision,
    conv1: (B::Buffer, B::Buffer),
    conv2: (B::Buffer, B::Buffer),
    encoder_positions: B::Buffer,
    encoder: Vec<EncoderLayer<B::Buffer>>,
    encoder_ln: (B::Buffer, B::Buffer),
    /// The token table in f32 (lookups), and in the weights' type for the
    /// output layer when that differs.
    embed: B::Buffer,
    output: Option<B::Buffer>,
    decoder_positions: B::Buffer,
    decoder: Vec<DecoderLayer<B::Buffer>>,
    decoder_ln: (B::Buffer, B::Buffer),
    /// Rows of logit biases: 0 for every generated token (the suppressed
    /// ones at minus infinity), 1 for the first one after the prompt.
    bias_table: Option<B::Buffer>,
    cache: PagedKvCache<B>,
    cross: PagedKvCache<B>,
    /// Cross-attention pages per sequence; slot `s` owns pages
    /// `s·cross_pages..(s + 1)·cross_pages`.
    cross_pages: usize,
    max_batch: usize,
    max_tokens: usize,
    max_media: usize,
    max_context: usize,
    max_pages: usize,
    e: EncoderScratch<B>,
    x: B::Buffer,
    xb: B::Buffer,
    qkv: B::Buffer,
    q: B::Buffer,
    att: B::Buffer,
    proj: B::Buffer,
    up: B::Buffer,
    scores: B::Buffer,
    last: B::Buffer,
    last_normed: B::Buffer,
    logits: B::Buffer,
    biases: B::Buffer,
    ids: B::Indices,
    positions: B::Indices,
    zeros: B::Indices,
    slots: B::Indices,
    table: B::Indices,
    lens: B::Indices,
    cross_table: B::Indices,
    cross_lens: B::Indices,
    last_rows: B::Indices,
    bias_rows: B::Indices,
    tiles: B::Indices,
    next: B::Indices,
    plan: AttentionPlan,
    /// Which slots hold their sequence's cross-attention keys and values.
    ready: Vec<bool>,
    host: Host,
}

/// Attention scratch for steps of up to `rows` rows over sequences of up to
/// `max_pages` pages: every kernel's need, the row-hungry ones counted for
/// at most `SCRATCH_ROWS` rows.
fn scratch(
    heads: usize,
    head_dim: usize,
    page_size: usize,
    max_pages: usize,
    rows: usize,
) -> usize {
    AttentionKernel::ALL
        .into_iter()
        .filter_map(|kernel| {
            let p = PagedAttention {
                n_heads: heads,
                n_kv_heads: heads,
                head_dim,
                page_size,
                max_pages,
                kernel,
                kv_dtype: Dtype::F32,
            };
            match kernel {
                AttentionKernel::Reference
                | AttentionKernel::Grouped
                | AttentionKernel::SplitKv => p.scratch(rows.min(SCRATCH_ROWS)),
                _ => p.scratch(rows),
            }
        })
        .max()
        .unwrap_or(0)
        .max(1)
}

/// `shape` run with `wanted` if that kernel can run it for `rows` rows within
/// `room` scratch values, else with the first of `FALLBACKS` that can.
fn fit(
    shape: PagedAttention,
    wanted: AttentionKernel,
    rows: usize,
    room: usize,
) -> Result<PagedAttention, ModelError> {
    std::iter::once(wanted)
        .chain(FALLBACKS)
        .map(|kernel| PagedAttention { kernel, ..shape })
        .find(|p| p.supported() && p.scratch(rows).is_some_and(|need| need <= room))
        .ok_or_else(|| {
            ModelError::Batch(format!(
                "no attention kernel fits {rows} rows in {room} scratch values"
            ))
        })
}

impl<B: Backend> Whisper<B> {
    /// Uploads the weights (matrices as `precision.weights`; tables, norms
    /// and biases in f32), allocates the encoder's and the decoder's buffers,
    /// then as many sequences' caches as `layout.max_batch` asks and fit.
    pub fn new(
        backend: B,
        config: WhisperConfig,
        weights: &WhisperWeights,
        layout: WhisperLayout,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let supported = backend.dtypes();
        for dtype in [precision.weights, precision.kv_cache] {
            if !supported.contains(&dtype) {
                return Err(ModelError::Unsupported(format!(
                    "{} storage on the {} backend",
                    dtype.name(),
                    backend.name()
                )));
            }
        }
        let l = layout;
        if l.page_size == 0 || l.max_batch == 0 || l.max_media == 0 || l.max_tokens < l.max_batch {
            return Err(ModelError::Batch(format!("{layout:?} cannot run")));
        }
        let c = &config;
        let b = &backend;
        let wd = precision.weights;
        let d = c.d_model;
        let up = |t: &Vec<f32>| b.upload(t);
        let mat = |t: &Vec<f32>| b.upload_as(t, wd);
        let ln = |t: &(Vec<f32>, Vec<f32>)| -> Result<_, ModelError> { Ok((up(&t.0)?, up(&t.1)?)) };
        let mut encoder = Vec::with_capacity(weights.encoder.len());
        for w in &weights.encoder {
            encoder.push(EncoderLayer {
                ln1: ln(&w.ln1)?,
                wqkv: mat(&w.wqkv)?,
                bqkv: up(&w.bqkv)?,
                wo: mat(&w.wo)?,
                bo: up(&w.bo)?,
                ln2: ln(&w.ln2)?,
                fc1: mat(&w.fc1)?,
                b1: up(&w.b1)?,
                fc2: mat(&w.fc2)?,
                b2: up(&w.b2)?,
            });
        }
        let mut decoder = Vec::with_capacity(weights.decoder.len());
        for w in &weights.decoder {
            decoder.push(DecoderLayer {
                ln1: ln(&w.ln1)?,
                wqkv: mat(&w.wqkv)?,
                bqkv: up(&w.bqkv)?,
                wo: mat(&w.wo)?,
                bo: up(&w.bo)?,
                ln_cross: ln(&w.ln_cross)?,
                wq_cross: mat(&w.wq_cross)?,
                bq_cross: up(&w.bq_cross)?,
                wk_cross: mat(&w.wk_cross)?,
                bk_cross: up(&w.bk_cross)?,
                wv_cross: mat(&w.wv_cross)?,
                bv_cross: up(&w.bv_cross)?,
                wo_cross: mat(&w.wo_cross)?,
                bo_cross: up(&w.bo_cross)?,
                ln2: ln(&w.ln2)?,
                fc1: mat(&w.fc1)?,
                b1: up(&w.b1)?,
                fc2: mat(&w.fc2)?,
                b2: up(&w.b2)?,
            });
        }
        let output = if wd == Dtype::F32 {
            None
        } else {
            Some(mat(&weights.embed)?)
        };

        // The encoder's buffers, for max_media windows.
        let m = l.max_media;
        let (frames, sp) = (c.frames(), c.source_positions);
        let enc_rows = m * sp;
        let enc_pages = sp.div_ceil(PAGE);
        let enc_shape = PagedAttention {
            n_heads: c.encoder_heads,
            n_kv_heads: c.encoder_heads,
            head_dim: c.encoder_head_dim(),
            page_size: PAGE,
            max_pages: enc_pages,
            kernel: AttentionKernel::Tiled,
            kv_dtype: Dtype::F32,
        };
        let e = EncoderScratch {
            mel: b.alloc(m * frames * c.n_mels)?,
            cols: b.alloc((m * frames * 3 * c.n_mels).max(enc_rows * 3 * d))?,
            conv: b.alloc(m * frames * d)?,
            h: b.alloc(enc_rows * d)?,
            xb: b.alloc(enc_rows * d)?,
            qkv: b.alloc(enc_rows * 3 * d)?,
            q: b.alloc(enc_rows * d)?,
            att: b.alloc(enc_rows * d)?,
            proj: b.alloc(enc_rows * d)?,
            up: b.alloc(enc_rows * c.encoder_ffn)?,
            scores: b.alloc(scratch(
                enc_shape.n_heads,
                enc_shape.head_dim,
                PAGE,
                enc_pages,
                enc_rows,
            ))?,
            k_cache: b.alloc(m * enc_pages * PAGE * d)?,
            v_cache: b.alloc(m * enc_pages * PAGE * d)?,
            zeros: b.alloc_indices(enc_rows)?,
            slots: b.alloc_indices(enc_rows)?,
            table: b.alloc_indices(enc_rows * enc_pages)?,
            lens: b.alloc_indices(enc_rows)?,
            tiles: b.alloc_indices(2 * enc_rows)?,
            cross_slots: b.alloc_indices(enc_rows)?,
        };

        // The decoder's buffers, for max_tokens rows in up to max_batch
        // chunks.
        let max_context = c.target_positions;
        let max_pages = max_context.div_ceil(l.page_size);
        let (rows, n) = (l.max_tokens, l.max_batch);
        let hd = c.decoder_head_dim();
        let dec_scratch = scratch(c.decoder_heads, hd, l.page_size, max_pages, rows).max(scratch(
            c.decoder_heads,
            hd,
            PAGE,
            enc_pages,
            rows,
        ));
        let x = b.alloc(rows * d)?;
        let xb = b.alloc(rows * d)?;
        let qkv = b.alloc(rows * 3 * d)?;
        let q = b.alloc(rows * d)?;
        let att = b.alloc(rows * d)?;
        let proj = b.alloc(rows * d)?;
        let up_buf = b.alloc(rows * c.decoder_ffn)?;
        let scores = b.alloc(dec_scratch)?;
        let last = b.alloc(n * d)?;
        let last_normed = b.alloc(n * d)?;
        let logits = b.alloc(n * c.vocab_size)?;
        let biases = b.alloc(n * c.vocab_size)?;

        // Then the sequences: each keeps its cross-attention keys and values
        // (every encoder position) and its own pages of the decoder's cache.
        let kv = precision.kv_cache.bytes();
        let per_seq = 2 * c.decoder_layers * d * kv * (enc_pages * PAGE + max_pages * l.page_size);
        let slots = match b.free_memory() {
            None => n,
            Some(free) => n.min(free.saturating_sub(reserve(free)) / per_seq.max(1)),
        };
        if slots == 0 {
            return Err(ModelError::Batch(format!(
                "no room on the device for one sequence's caches of {per_seq} bytes"
            )));
        }
        let cross = PagedKvCache::new_as(
            b,
            c.decoder_layers,
            d,
            PAGE,
            slots * enc_pages,
            precision.kv_cache,
        )?;
        let cache = PagedKvCache::new_as(
            b,
            c.decoder_layers,
            d,
            l.page_size,
            slots * max_pages,
            precision.kv_cache,
        )?;
        Ok(Self {
            conv1: (mat(&weights.conv1.0)?, up(&weights.conv1.1)?),
            conv2: (mat(&weights.conv2.0)?, up(&weights.conv2.1)?),
            encoder_positions: up(&weights.encoder_positions)?,
            encoder,
            encoder_ln: ln(&weights.encoder_ln)?,
            embed: up(&weights.embed)?,
            output,
            decoder_positions: up(&weights.decoder_positions)?,
            decoder,
            decoder_ln: ln(&weights.decoder_ln)?,
            bias_table: None,
            cache,
            cross,
            cross_pages: enc_pages,
            max_batch: slots,
            max_tokens: rows,
            max_media: m,
            max_context,
            max_pages,
            e,
            x,
            xb,
            qkv,
            q,
            att,
            proj,
            up: up_buf,
            scores,
            last,
            last_normed,
            logits,
            biases,
            ids: b.alloc_indices(rows)?,
            positions: b.alloc_indices(rows)?,
            zeros: b.alloc_indices(rows)?,
            slots: b.alloc_indices(rows)?,
            table: b.alloc_indices(rows * max_pages)?,
            lens: b.alloc_indices(rows)?,
            cross_table: b.alloc_indices(rows * enc_pages)?,
            cross_lens: b.alloc_indices(rows)?,
            last_rows: b.alloc_indices(n)?,
            bias_rows: b.alloc_indices(n)?,
            tiles: b.alloc_indices(2 * rows)?,
            next: b.alloc_indices(n)?,
            plan: AttentionPlan::default(),
            ready: vec![false; slots],
            host: Host {
                slot_used: vec![false; slots],
                next: vec![0; n],
                logits: vec![0.0; n * c.vocab_size],
                ..Host::default()
            },
            precision,
            config,
            backend,
        })
    }

    pub fn config(&self) -> &WhisperConfig {
        &self.config
    }

    /// Never writes the `suppress` tokens, nor the `begin` ones as the first
    /// token after a prompt (generation_config's `suppress_tokens` and
    /// `begin_suppress_tokens`).
    pub fn set_suppression(&mut self, suppress: &[u32], begin: &[u32]) -> Result<(), ModelError> {
        let vocab = self.config.vocab_size;
        if suppress.is_empty() && begin.is_empty() {
            self.bias_table = None;
            return Ok(());
        }
        let mut table = vec![0.0f32; 2 * vocab];
        for &t in suppress {
            let t = t as usize;
            if t < vocab {
                table[t] = f32::NEG_INFINITY;
                table[vocab + t] = f32::NEG_INFINITY;
            }
        }
        for &t in begin {
            if (t as usize) < vocab {
                table[vocab + t as usize] = f32::NEG_INFINITY;
            }
        }
        self.bias_table = Some(self.backend.upload(&table)?);
        Ok(())
    }

    /// Runs the encoder on `media` (at most `max_media` windows) and returns
    /// its output: `source_positions` rows of `d_model` per window.
    pub fn encode(&mut self, media: &[&Media]) -> Result<&[f32], ModelError> {
        let rows = self.run_encoder(media)?;
        self.host.out.resize(rows * self.config.d_model, 0.0);
        self.backend.download(&self.e.xb, &mut self.host.out)?;
        Ok(&self.host.out)
    }

    /// The encoder over `media`, its output (after the final norm) left in
    /// `e.xb`. Returns its rows.
    fn run_encoder(&mut self, media: &[&Media]) -> Result<usize, ModelError> {
        let c = &self.config;
        let (frames, sp, d, ffn, eps) = (
            c.frames(),
            c.source_positions,
            c.d_model,
            c.encoder_ffn,
            c.layer_norm_eps,
        );
        let m = media.len();
        if m == 0 || m > self.max_media {
            return Err(ModelError::Batch(format!(
                "{m} windows for the encoder, between 1 and {} allowed",
                self.max_media
            )));
        }
        let h = &mut self.host;
        h.mel.clear();
        for w in media {
            if w.frames != frames || w.bins != c.n_mels || w.features.len() != frames * c.n_mels {
                return Err(ModelError::Batch(format!(
                    "a window of {} frames of {} bins ({} values); the model reads {frames} of {}",
                    w.frames,
                    w.bins,
                    w.features.len(),
                    c.n_mels
                )));
            }
            h.mel.extend_from_slice(&w.features);
        }
        // Each window on pages of its own in the per-step cache; every row
        // sees its whole window.
        let pages = sp.div_ceil(PAGE);
        for v in [
            &mut h.enc_zeros,
            &mut h.enc_slots,
            &mut h.enc_table,
            &mut h.enc_lens,
        ] {
            v.clear();
        }
        for w in 0..m {
            let first = w * pages;
            for t in 0..sp {
                h.enc_zeros.push(0);
                h.enc_slots
                    .push(((first + t / PAGE) * PAGE + t % PAGE) as u32);
                h.enc_table.extend((first..first + pages).map(|p| p as u32));
                h.enc_lens.push(sp as u32);
            }
        }
        let rows = m * sp;
        let shape = PagedAttention {
            n_heads: c.encoder_heads,
            n_kv_heads: c.encoder_heads,
            head_dim: c.encoder_head_dim(),
            page_size: PAGE,
            max_pages: pages,
            kernel: AttentionKernel::Tiled,
            kv_dtype: Dtype::F32,
        };
        let attn = fit(shape, self.plan.prefill, rows, self.e.scores.len())?;
        attention_tiles(
            std::iter::repeat_n(sp, m),
            attn.tile_rows(),
            &mut h.enc_tiles,
        );
        let b = &self.backend;
        let e = &mut self.e;
        let total_pages = (self.max_media * pages) as u32;
        b.write(&h.mel, &mut e.mel)?;
        b.write_indices(&h.enc_zeros, 1, &mut e.zeros)?;
        b.write_indices(&h.enc_slots, total_pages * PAGE as u32, &mut e.slots)?;
        b.write_indices(&h.enc_table, total_pages, &mut e.table)?;
        b.write_indices(&h.enc_lens, (pages * PAGE) as u32 + 1, &mut e.lens)?;
        b.write_indices(&h.enc_tiles, rows as u32 + 1, &mut e.tiles)?;

        // The stem: two convolutions with GELU, the second halving the
        // frames, then the stored positions.
        let conv1 = Conv1d {
            rows: frames,
            channels: c.n_mels,
            kernel: 3,
            stride: 1,
            pad: 1,
        };
        b.im2col(&e.mel, conv1, m, &mut e.cols)?;
        b.matmul(
            &self.conv1.0,
            &e.cols,
            m * frames,
            conv1.width(),
            &mut e.conv,
        )?;
        b.bias_add(&mut e.conv, &self.conv1.1, m * frames)?;
        b.gelu(&mut e.conv, m * frames * d, false)?;
        let conv2 = Conv1d {
            rows: frames,
            channels: d,
            kernel: 3,
            stride: 2,
            pad: 1,
        };
        if conv2.out_rows() != Some(sp) {
            return Err(ModelError::Config(format!(
                "{frames} frames do not halve to {sp} positions"
            )));
        }
        b.im2col(&e.conv, conv2, m, &mut e.cols)?;
        b.matmul(&self.conv2.0, &e.cols, rows, conv2.width(), &mut e.h)?;
        b.bias_add(&mut e.h, &self.conv2.1, rows)?;
        b.gelu(&mut e.h, rows * d, false)?;
        b.bias_add(&mut e.h, &self.encoder_positions, m)?;

        let layout = QkvLayout {
            n_heads: c.encoder_heads,
            n_kv_heads: c.encoder_heads,
            head_dim: c.encoder_head_dim(),
        };
        for w in &self.encoder {
            b.layer_norm(&e.h, &w.ln1.0, &w.ln1.1, eps, rows, &mut e.xb)?;
            b.matmul(&w.wqkv, &e.xb, rows, d, &mut e.qkv)?;
            // Position 0 turns by nothing: the call adds the biases and
            // writes the keys and values.
            let prep = QkvPrep {
                bias: Some(&w.bqkv),
                q_norm: None,
                k_norm: None,
                norm_eps: 0.0,
                rotary_dim: 0,
            };
            b.rope_write_kv(
                &e.qkv,
                layout,
                prep,
                &e.zeros,
                10_000.0,
                &e.slots,
                &mut e.q,
                &mut e.k_cache,
                &mut e.v_cache,
                Dtype::F32,
            )?;
            b.paged_attention(
                &e.q,
                &e.k_cache,
                &e.v_cache,
                &attn,
                &e.table,
                &e.lens,
                &e.tiles,
                &mut e.scores,
                &mut e.att,
            )?;
            b.matmul(&w.wo, &e.att, rows, d, &mut e.proj)?;
            b.bias_add(&mut e.proj, &w.bo, rows)?;
            b.add_in_place(&mut e.h, &e.proj, rows * d)?;
            b.layer_norm(&e.h, &w.ln2.0, &w.ln2.1, eps, rows, &mut e.xb)?;
            b.matmul(&w.fc1, &e.xb, rows, d, &mut e.up)?;
            b.bias_add(&mut e.up, &w.b1, rows)?;
            b.gelu(&mut e.up, rows * ffn, false)?;
            b.matmul(&w.fc2, &e.up, rows, ffn, &mut e.proj)?;
            b.bias_add(&mut e.proj, &w.b2, rows)?;
            b.add_in_place(&mut e.h, &e.proj, rows * d)?;
        }
        b.layer_norm(
            &e.h,
            &self.encoder_ln.0,
            &self.encoder_ln.1,
            eps,
            rows,
            &mut e.xb,
        )?;
        Ok(rows)
    }

    /// Runs the encoder on this step's windows and stores every decoder
    /// layer's cross-attention keys and values in their sequences' slots.
    fn encode_into_slots(&mut self, chunks: &[SeqChunk<'_>]) -> Result<(), ModelError> {
        let media: Vec<&Media> = self
            .host
            .media
            .iter()
            .filter_map(|&(k, _)| chunks[k].media)
            .collect();
        let rows = self.run_encoder(&media)?;
        let (sp, d) = (self.config.source_positions, self.config.d_model);
        let h = &mut self.host;
        h.cross_slots.clear();
        for &(_, slot) in &h.media {
            let first = slot * self.cross_pages;
            for t in 0..sp {
                h.cross_slots
                    .push(((first + t / PAGE) * PAGE + t % PAGE) as u32);
            }
        }
        let b = &self.backend;
        let e = &mut self.e;
        b.write_indices(
            &h.cross_slots,
            (self.cross.pages() * PAGE) as u32,
            &mut e.cross_slots,
        )?;
        let kv_dtype = self.precision.kv_cache;
        for (l, w) in self.decoder.iter().enumerate() {
            b.matmul(&w.wk_cross, &e.xb, rows, d, &mut e.q)?;
            b.bias_add(&mut e.q, &w.bk_cross, rows)?;
            b.matmul(&w.wv_cross, &e.xb, rows, d, &mut e.att)?;
            b.bias_add(&mut e.att, &w.bv_cross, rows)?;
            let (k_cache, v_cache) = self.cross.layer_mut(l);
            b.write_kv(&e.q, &e.att, d, &e.cross_slots, k_cache, v_cache, kv_dtype)?;
        }
        for &(_, slot) in &self.host.media {
            self.ready[slot] = true;
        }
        Ok(())
    }

    /// Checks the chunks and writes one row of indices per token, plus each
    /// chunk's last row and its logit bias row. Returns the number of rows.
    fn prepare(&mut self, chunks: &[SeqChunk<'_>]) -> Result<usize, ModelError> {
        if chunks.is_empty() || chunks.len() > self.max_batch {
            return Err(ModelError::Batch(format!(
                "{} chunks in a step, between 1 and {} allowed",
                chunks.len(),
                self.max_batch
            )));
        }
        let rows: usize = chunks.iter().map(|c| c.tokens.len()).sum();
        if rows > self.max_tokens {
            return Err(ModelError::Batch(format!(
                "{rows} tokens in a step, at most {} allowed",
                self.max_tokens
            )));
        }
        let ps = self.cache.page_size();
        let vocab = self.config.vocab_size;
        let sp = self.config.source_positions;
        let tile = self.self_attention(AttentionKernel::Tiled).tile_rows();
        let h = &mut self.host;
        for v in [
            &mut h.ids,
            &mut h.positions,
            &mut h.zeros,
            &mut h.slots,
            &mut h.table,
            &mut h.lens,
            &mut h.cross_table,
            &mut h.cross_lens,
            &mut h.last_rows,
            &mut h.bias_rows,
        ] {
            v.clear();
        }
        h.media.clear();
        h.slot_used.fill(false);
        for (k, c) in chunks.iter().enumerate() {
            if c.tokens.is_empty() {
                return Err(ModelError::Batch("an empty chunk".to_string()));
            }
            if c.slot >= self.max_batch || h.slot_used[c.slot] {
                return Err(ModelError::Batch(format!(
                    "slot {} twice in a step, or not below {}",
                    c.slot, self.max_batch
                )));
            }
            h.slot_used[c.slot] = true;
            match (c.pos, c.media) {
                (0, Some(_)) => h.media.push((k, c.slot)),
                (0, None) => {
                    return Err(ModelError::Batch(
                        "a Whisper sequence starts with its audio".to_string(),
                    ));
                }
                (_, Some(_)) => {
                    return Err(ModelError::Batch(
                        "audio comes with a sequence's first chunk".to_string(),
                    ));
                }
                (_, None) if !self.ready[c.slot] => {
                    return Err(ModelError::Batch(format!("slot {} holds no audio", c.slot)));
                }
                _ => {}
            }
            let end = c.pos + c.tokens.len();
            if end > self.max_context {
                return Err(ModelError::ContextFull {
                    max: self.max_context,
                });
            }
            if c.pages.len() <= (end - 1) / ps || c.pages.len() > self.max_pages {
                return Err(ModelError::Batch(format!(
                    "{} pages for positions up to {}, need {} to {}",
                    c.pages.len(),
                    end - 1,
                    (end - 1) / ps + 1,
                    self.max_pages
                )));
            }
            let cross_first = c.slot * self.cross_pages;
            for (i, &token) in c.tokens.iter().enumerate() {
                if token as usize >= vocab {
                    return Err(ModelError::TokenOutOfRange { token, vocab });
                }
                let pos = c.pos + i;
                h.ids.push(token);
                h.positions.push(pos as u32);
                h.zeros.push(0);
                h.slots
                    .push(c.pages[pos / ps] * ps as u32 + (pos % ps) as u32);
                h.table.extend_from_slice(c.pages);
                h.table
                    .resize(h.table.len() + self.max_pages - c.pages.len(), 0);
                h.lens.push(pos as u32 + 1);
                h.cross_table
                    .extend((cross_first..cross_first + self.cross_pages).map(|p| p as u32));
                h.cross_lens.push(sp as u32);
            }
            h.last_rows.push(h.ids.len() as u32 - 1);
            // The row before the first generated token gets the begin bias.
            h.bias_rows
                .push(u32::from(c.prompt_len > 0 && end == c.prompt_len));
        }
        if h.media.len() > self.max_media {
            return Err(ModelError::Batch(format!(
                "{} sequences start in a step, at most {} allowed",
                h.media.len(),
                self.max_media
            )));
        }
        attention_tiles(chunks.iter().map(|c| c.tokens.len()), tile, &mut h.tiles);
        let b = &self.backend;
        b.write_indices(&h.ids, vocab as u32, &mut self.ids)?;
        b.write_indices(
            &h.positions,
            self.config.target_positions as u32,
            &mut self.positions,
        )?;
        b.write_indices(&h.zeros, 1, &mut self.zeros)?;
        b.write_indices(&h.slots, self.cache.slots() as u32, &mut self.slots)?;
        b.write_indices(&h.table, self.cache.pages() as u32, &mut self.table)?;
        b.write_indices(&h.lens, (self.max_pages * ps) as u32 + 1, &mut self.lens)?;
        b.write_indices(
            &h.cross_table,
            self.cross.pages() as u32,
            &mut self.cross_table,
        )?;
        b.write_indices(
            &h.cross_lens,
            (self.cross_pages * PAGE) as u32 + 1,
            &mut self.cross_lens,
        )?;
        b.write_indices(&h.last_rows, rows as u32, &mut self.last_rows)?;
        b.write_indices(&h.bias_rows, 2, &mut self.bias_rows)?;
        b.write_indices(&h.tiles, rows as u32 + 1, &mut self.tiles)?;
        Ok(rows)
    }

    fn self_attention(&self, kernel: AttentionKernel) -> PagedAttention {
        PagedAttention {
            n_heads: self.config.decoder_heads,
            n_kv_heads: self.config.decoder_heads,
            head_dim: self.config.decoder_head_dim(),
            page_size: self.cache.page_size(),
            max_pages: self.max_pages,
            kernel,
            kv_dtype: self.precision.kv_cache,
        }
    }

    fn cross_attention(&self, kernel: AttentionKernel) -> PagedAttention {
        PagedAttention {
            page_size: PAGE,
            max_pages: self.cross_pages,
            ..self.self_attention(kernel)
        }
    }

    /// One step: the encoder for the chunks that bring audio, then the
    /// decoder; each chunk's logits are left on the backend.
    fn run(&mut self, chunks: &[SeqChunk<'_>]) -> Result<usize, ModelError> {
        let rows = self.prepare(chunks)?;
        if !self.host.media.is_empty() {
            self.encode_into_slots(chunks)?;
        }
        let outs = chunks.len();
        let wanted = self.plan.kernel_for(rows, rows == outs);
        let room = self.scores.len();
        let own = fit(self.self_attention(wanted), wanted, rows, room)?;
        let cross = fit(self.cross_attention(wanted), wanted, rows, room)?;
        self.decode(rows, outs, &own, &cross)?;
        Ok(outs)
    }

    /// The decoder over `n` prepared rows, then the logits of each chunk's
    /// last row.
    fn decode(
        &mut self,
        n: usize,
        outs: usize,
        own: &PagedAttention,
        cross: &PagedAttention,
    ) -> Result<(), ModelError> {
        let c = &self.config;
        let (d, ffn, eps, vocab) = (c.d_model, c.decoder_ffn, c.layer_norm_eps, c.vocab_size);
        let layout = QkvLayout {
            n_heads: c.decoder_heads,
            n_kv_heads: c.decoder_heads,
            head_dim: c.decoder_head_dim(),
        };
        let kv_dtype = self.precision.kv_cache;
        let b = &self.backend;
        b.gather_rows(&self.embed, d, &self.ids, &mut self.x)?;
        b.gather_rows(&self.decoder_positions, d, &self.positions, &mut self.proj)?;
        b.add_in_place(&mut self.x, &self.proj, n * d)?;
        for (l, w) in self.decoder.iter().enumerate() {
            // Self-attention over the sequence so far.
            b.layer_norm(&self.x, &w.ln1.0, &w.ln1.1, eps, n, &mut self.xb)?;
            b.matmul(&w.wqkv, &self.xb, n, d, &mut self.qkv)?;
            let prep = QkvPrep {
                bias: Some(&w.bqkv),
                q_norm: None,
                k_norm: None,
                norm_eps: 0.0,
                rotary_dim: 0,
            };
            let (k_cache, v_cache) = self.cache.layer_mut(l);
            b.rope_write_kv(
                &self.qkv,
                layout,
                prep,
                &self.zeros,
                10_000.0,
                &self.slots,
                &mut self.q,
                k_cache,
                v_cache,
                kv_dtype,
            )?;
            let (k_cache, v_cache) = self.cache.layer(l);
            b.paged_attention(
                &self.q,
                k_cache,
                v_cache,
                own,
                &self.table,
                &self.lens,
                &self.tiles,
                &mut self.scores,
                &mut self.att,
            )?;
            b.matmul(&w.wo, &self.att, n, d, &mut self.proj)?;
            b.bias_add(&mut self.proj, &w.bo, n)?;
            b.add_in_place(&mut self.x, &self.proj, n * d)?;
            // Cross-attention over the sequence's audio.
            b.layer_norm(&self.x, &w.ln_cross.0, &w.ln_cross.1, eps, n, &mut self.xb)?;
            b.matmul(&w.wq_cross, &self.xb, n, d, &mut self.q)?;
            b.bias_add(&mut self.q, &w.bq_cross, n)?;
            let (k_cache, v_cache) = self.cross.layer(l);
            b.paged_attention(
                &self.q,
                k_cache,
                v_cache,
                cross,
                &self.cross_table,
                &self.cross_lens,
                &self.tiles,
                &mut self.scores,
                &mut self.att,
            )?;
            b.matmul(&w.wo_cross, &self.att, n, d, &mut self.proj)?;
            b.bias_add(&mut self.proj, &w.bo_cross, n)?;
            b.add_in_place(&mut self.x, &self.proj, n * d)?;
            // Feed-forward.
            b.layer_norm(&self.x, &w.ln2.0, &w.ln2.1, eps, n, &mut self.xb)?;
            b.matmul(&w.fc1, &self.xb, n, d, &mut self.up)?;
            b.bias_add(&mut self.up, &w.b1, n)?;
            b.gelu(&mut self.up, n * ffn, false)?;
            b.matmul(&w.fc2, &self.up, n, ffn, &mut self.proj)?;
            b.bias_add(&mut self.proj, &w.b2, n)?;
            b.add_in_place(&mut self.x, &self.proj, n * d)?;
        }
        b.gather_rows(&self.x, d, &self.last_rows, &mut self.last)?;
        b.layer_norm(
            &self.last,
            &self.decoder_ln.0,
            &self.decoder_ln.1,
            eps,
            outs,
            &mut self.last_normed,
        )?;
        let output = self.output.as_ref().unwrap_or(&self.embed);
        b.matmul(output, &self.last_normed, outs, d, &mut self.logits)?;
        if let Some(table) = &self.bias_table {
            b.gather_rows(table, vocab, &self.bias_rows, &mut self.biases)?;
            b.add_in_place(&mut self.logits, &self.biases, outs * vocab)?;
        }
        Ok(())
    }

    /// One step: each chunk's greedy next token. Only the tokens cross back
    /// to the host.
    pub fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], ModelError> {
        let n = self.run(chunks)?;
        let vocab = self.config.vocab_size;
        self.backend
            .argmax_rows(&self.logits, vocab, n, &mut self.next)?;
        self.backend
            .read_indices(&self.next, &mut self.host.next[..n])?;
        Ok(&self.host.next[..n])
    }

    /// One step: each chunk's logits, one row of `vocab_size` each.
    pub fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], ModelError> {
        let n = self.run(chunks)?;
        let len = n * self.config.vocab_size;
        self.backend
            .download(&self.logits, &mut self.host.logits[..len])?;
        Ok(&self.host.logits[..len])
    }
}

impl<B: Backend> BatchLanguageModel for Whisper<B> {
    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn page_size(&self) -> usize {
        self.cache.page_size()
    }

    fn total_pages(&self) -> usize {
        self.cache.pages()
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

    fn max_media(&self) -> usize {
        self.max_media
    }

    fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], GenerateError> {
        Ok(Whisper::step(self, chunks)?)
    }

    fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], GenerateError> {
        Ok(Whisper::step_logits(self, chunks)?)
    }

    fn attention_kernels(&self) -> Vec<AttentionKernel> {
        self.backend.attention_kernels()
    }

    fn set_attention_plan(&mut self, plan: AttentionPlan) {
        self.plan = plan;
    }

    fn attention_plan(&self) -> AttentionPlan {
        self.plan
    }

    fn precision(&self) -> Precision {
        self.precision
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GENERATION: &str = r#"{
        "decoder_start_token_id": 50258, "eos_token_id": 50257,
        "suppress_tokens": [1, 2, 7], "begin_suppress_tokens": [220, 50257],
        "no_timestamps_token_id": 50363, "is_multilingual": true,
        "lang_to_id": {"<|en|>": 50259, "<|hi|>": 50276},
        "task_to_id": {"transcribe": 50359, "translate": 50358}
    }"#;

    #[test]
    fn the_prompt_names_language_task_and_no_timestamps() {
        let g = WhisperGeneration::from_json(GENERATION).unwrap();
        assert_eq!(
            g.prompt(None, Task::Transcribe).unwrap(),
            [50258, 50259, 50359, 50363]
        );
        assert_eq!(
            g.prompt(Some("hi"), Task::Translate).unwrap(),
            [50258, 50276, 50358, 50363]
        );
        assert!(g.prompt(Some("xx"), Task::Transcribe).is_err());
        assert_eq!((g.suppress.len(), g.begin_suppress.len()), (3, 2));
    }

    #[test]
    fn an_english_only_model_has_neither_language_nor_task() {
        let g = WhisperGeneration::from_json(
            r#"{"decoder_start_token_id": 50257, "eos_token_id": 50256,
                "no_timestamps_token_id": 50362, "is_multilingual": false}"#,
        )
        .unwrap();
        assert_eq!(g.prompt(None, Task::Transcribe).unwrap(), [50257, 50362]);
        assert!(g.prompt(Some("hi"), Task::Transcribe).is_err());
        assert!(g.prompt(None, Task::Translate).is_err());
    }

    #[test]
    fn reads_a_whisper_config() {
        let text = r#"{"model_type": "whisper", "d_model": 384, "encoder_layers": 4,
            "decoder_layers": 4, "encoder_attention_heads": 6, "decoder_attention_heads": 6,
            "encoder_ffn_dim": 1536, "decoder_ffn_dim": 1536, "num_mel_bins": 80,
            "max_source_positions": 1500, "max_target_positions": 448, "vocab_size": 51865,
            "activation_function": "gelu"}"#;
        assert!(WhisperConfig::is_whisper(text));
        let c = WhisperConfig::from_json(text).unwrap();
        assert_eq!((c.frames(), c.decoder_head_dim()), (3000, 64));
        assert!(!WhisperConfig::is_whisper(r#"{"model_type": "bert"}"#));
        let relu = text.replace("\"gelu\"", "\"relu\"");
        assert!(matches!(
            WhisperConfig::from_json(&relu),
            Err(ModelError::Unsupported(_))
        ));
    }
}
