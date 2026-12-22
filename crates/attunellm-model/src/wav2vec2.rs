//! wav2vec2 with a CTC head (transformers' `Wav2Vec2ForCTC`): facebook's
//! wav2vec2 and MMS, and the many fine-tunes on them (AI4Bharat's
//! IndicWav2Vec among them).
//!
//! - The feature encoder: strided convolutions over the raw waveform, each
//!   followed by GELU; the first with a GroupNorm of a group per channel
//!   (`feat_extract_norm` "group"), or every one with a LayerNorm ("layer").
//! - The projection: LayerNorm, then a linear to the model's width.
//! - The encoder: a grouped convolution over the rows (weight-normalized,
//!   `same` length) added as positions, then Transformer layers with
//!   bidirectional attention over the clip: post-norm (base models), or
//!   pre-norm with a final LayerNorm ("stable", large models and MMS, whose
//!   layers may carry a language adapter).
//! - CTC: a linear to the characters; greedy, the padding id as the blank.
//!
//! A clip's input is its samples, normalized to zero mean and unit variance
//! when the feature extractor says so. Clips run as one batch of rows, each
//! within its own bounds; the convolutions run clip by clip.

use attunellm_core::{
    Activation, AttentionKernel, AttentionPlan, Backend, ClipModel, Conv1d, Media, PagedAttention,
    Precision, WeightSource,
};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::audio_encoder::{LayerBuffers, PAGE};
use crate::error::ModelError;
use crate::fastconformer::ctc_greedy;

/// Clips in one call (each its own attention window).
const MAX_CLIPS: usize = 64;
use crate::weights::tensor;

/// A `Wav2Vec2ForCTC` model's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Wav2Vec2Config {
    /// Each convolution's output channels, kernel and stride.
    pub convs: Vec<(usize, usize, usize)>,
    pub conv_bias: bool,
    /// A LayerNorm after every convolution; otherwise a GroupNorm of a group
    /// per channel after the first only.
    pub layer_norm_convs: bool,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    pub pos_kernel: usize,
    pub pos_groups: usize,
    /// Pre-norm layers and a final LayerNorm.
    pub stable: bool,
    pub eps: f32,
    pub vocab: usize,
    pub blank: u32,
    /// The width of each layer's language adapter (MMS), if any.
    pub adapter: Option<usize>,
}

impl Wav2Vec2Config {
    pub fn is_wav2vec2(config_json: &str) -> bool {
        serde_json::from_str::<Value>(config_json).is_ok_and(|v| {
            v["model_type"].as_str() == Some("wav2vec2")
                && v["architectures"]
                    .as_array()
                    .is_none_or(|a| a.iter().any(|x| x.as_str() == Some("Wav2Vec2ForCTC")))
        })
    }

    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        if v["model_type"].as_str() != Some("wav2vec2") {
            return Err(ModelError::Config(format!(
                "model_type {:?} is not wav2vec2",
                v["model_type"]
            )));
        }
        let list = |key: &str| -> Result<Vec<usize>, ModelError> {
            v[key]
                .as_array()
                .and_then(|a| a.iter().map(|x| x.as_u64().map(|n| n as usize)).collect())
                .ok_or_else(|| ModelError::Config(format!("`{key}` missing")))
        };
        let (dims, kernels, strides) = (
            list("conv_dim")?,
            list("conv_kernel")?,
            list("conv_stride")?,
        );
        if dims.is_empty() || dims.len() != kernels.len() || dims.len() != strides.len() {
            return Err(ModelError::Config(
                "conv_dim, conv_kernel and conv_stride differ in length".to_string(),
            ));
        }
        let num = |key: &str, default: u64| v[key].as_u64().unwrap_or(default) as usize;
        for (key, want) in [("feat_extract_activation", "gelu"), ("hidden_act", "gelu")] {
            let got = v[key].as_str().unwrap_or("gelu");
            if got != want {
                return Err(ModelError::Config(format!(
                    "{key} {got} is not supported (only {want})"
                )));
            }
        }
        if v["add_adapter"].as_bool() == Some(true) {
            return Err(ModelError::Config(
                "wav2vec2 with a convolutional adapter (add_adapter) is not supported".to_string(),
            ));
        }
        let layer_norm_convs = match v["feat_extract_norm"].as_str().unwrap_or("group") {
            "group" => false,
            "layer" => true,
            other => {
                return Err(ModelError::Config(format!(
                    "feat_extract_norm {other} is not supported"
                )));
            }
        };
        let hidden = num("hidden_size", 768);
        let heads = num("num_attention_heads", 12);
        let pos_groups = num("num_conv_pos_embedding_groups", 16);
        if hidden % heads != 0 || hidden % pos_groups != 0 {
            return Err(ModelError::Config(format!(
                "{hidden} wide in {heads} heads and {pos_groups} position groups"
            )));
        }
        let vocab = num("vocab_size", 32);
        let blank = num("pad_token_id", 0);
        if blank >= vocab {
            return Err(ModelError::Config(format!(
                "the blank {blank} is not one of {vocab} characters"
            )));
        }
        Ok(Self {
            convs: dims
                .into_iter()
                .zip(kernels)
                .zip(strides)
                .map(|((d, k), s)| (d, k, s))
                .collect(),
            conv_bias: v["conv_bias"].as_bool().unwrap_or(false),
            layer_norm_convs,
            hidden,
            layers: num("num_hidden_layers", 12),
            heads,
            ffn: num("intermediate_size", 3072),
            pos_kernel: num("num_conv_pos_embeddings", 128),
            pos_groups,
            stable: v["do_stable_layer_norm"].as_bool().unwrap_or(false),
            eps: v["layer_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            vocab,
            blank: blank as u32,
            adapter: v["adapter_attn_dim"].as_u64().map(|n| n as usize),
        })
    }

    /// The convolutions' shapes for a clip of `samples` samples.
    fn conv_shapes(&self, samples: usize) -> Vec<Conv1d> {
        let mut rows = samples;
        let mut channels = 1;
        self.convs
            .iter()
            .map(|&(out, kernel, stride)| {
                let conv = Conv1d {
                    rows,
                    channels,
                    kernel,
                    stride,
                    pad: 0,
                };
                rows = conv.out_rows().unwrap_or(0);
                channels = out;
                conv
            })
            .collect()
    }

    /// Encoder rows for a clip of `samples` samples (0 if too short).
    pub fn rows(&self, samples: usize) -> usize {
        let shapes = self.conv_shapes(samples);
        shapes
            .last()
            .and_then(|c| c.out_rows())
            .filter(|_| shapes.iter().all(|c| c.out_rows().is_some()))
            .unwrap_or(0)
    }

    fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }
}

/// A weight and a bias (or a norm's scale and shift).
pub type Pair<T> = (T, T);

/// A language adapter (MMS): LayerNorm, down, ReLU, up.
pub type Adapter<T> = (Pair<T>, Pair<T>, Pair<T>);

/// A feature-encoder convolution: weights [out][kernel][in], bias (zeros
/// without one), and the norm after it, if any.
pub type ConvLayer<T> = (T, T, Option<Pair<T>>);

/// One encoder layer's weights (`T` = host vectors or device buffers).
#[derive(Clone, Debug)]
pub struct Wav2Vec2Layer<T> {
    pub wqkv: T,
    pub bqkv: T,
    pub wo: T,
    pub bo: T,
    /// Before attention (stable) or after it (post-norm).
    pub ln1: (T, T),
    pub ff1: (T, T),
    pub ff2: (T, T),
    pub ln2: (T, T),
    /// The language adapter: LayerNorm, down, ReLU, up.
    pub adapter: Option<Adapter<T>>,
}

/// A `Wav2Vec2ForCTC` model's weights, on the host.
pub struct Wav2Vec2Weights {
    pub convs: Vec<ConvLayer<Vec<f32>>>,
    pub projection_ln: (Vec<f32>, Vec<f32>),
    pub projection: (Vec<f32>, Vec<f32>),
    /// The positional convolution, weight norm applied: [hidden][hidden /
    /// groups][kernel].
    pub pos_conv: (Vec<f32>, Vec<f32>),
    pub encoder_ln: (Vec<f32>, Vec<f32>),
    pub layers: Vec<Wav2Vec2Layer<Vec<f32>>>,
    pub lm_head: (Vec<f32>, Vec<f32>),
}

impl Wav2Vec2Weights {
    /// The weights under `wav2vec2.`; `adapter`, if given, is a source for
    /// the language adapters and output layer (MMS's `adapter.<lang>.safetensors`).
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &Wav2Vec2Config,
        adapter: Option<&dyn WeightSource>,
    ) -> Result<Self, ModelError> {
        let get = |name: &str, shape: &[usize]| tensor(source, registry, name, shape);
        let has = |name: &str| source.tensor_info(name).is_ok();
        let p = "wav2vec2";
        let (h, ff) = (c.hidden, c.ffn);
        let mut convs = Vec::with_capacity(c.convs.len());
        let mut cin = 1;
        for (i, &(out, k, _)) in c.convs.iter().enumerate() {
            let q = format!("{p}.feature_extractor.conv_layers.{i}");
            let w = get(&format!("{q}.conv.weight"), &[out, cin, k])?;
            // [out][in][tap] → [out][tap][in], as im2col lays each row out.
            let mut t = vec![0.0; w.len()];
            for o in 0..out {
                for i_in in 0..cin {
                    for j in 0..k {
                        t[(o * k + j) * cin + i_in] = w[(o * cin + i_in) * k + j];
                    }
                }
            }
            let b = if c.conv_bias {
                get(&format!("{q}.conv.bias"), &[out])?
            } else {
                vec![0.0; out]
            };
            let norm = if c.layer_norm_convs || i == 0 {
                Some((
                    get(&format!("{q}.layer_norm.weight"), &[out])?,
                    get(&format!("{q}.layer_norm.bias"), &[out])?,
                ))
            } else {
                None
            };
            convs.push((t, b, norm));
            cin = out;
        }
        let last = cin;
        let pair = |name: &str, n: usize| {
            Ok::<_, ModelError>((
                get(&format!("{name}.weight"), &[n])?,
                get(&format!("{name}.bias"), &[n])?,
            ))
        };
        let linear = |name: &str, rows: usize, cols: usize| {
            Ok::<_, ModelError>((
                get(&format!("{name}.weight"), &[rows, cols])?,
                get(&format!("{name}.bias"), &[rows])?,
            ))
        };
        // The positional convolution: weight norm over every dimension but
        // the taps (PyTorch's dim=2), unless saved already applied.
        let pc = format!("{p}.encoder.pos_conv_embed.conv");
        let (n, k) = (h / c.pos_groups, c.pos_kernel);
        let pos_w = if has(&format!("{pc}.weight")) {
            get(&format!("{pc}.weight"), &[h, n, k])?
        } else {
            let (gname, vname) = if has(&format!("{pc}.weight_g")) {
                (format!("{pc}.weight_g"), format!("{pc}.weight_v"))
            } else {
                (
                    format!("{pc}.parametrizations.weight.original0"),
                    format!("{pc}.parametrizations.weight.original1"),
                )
            };
            let g = get(&gname, &[1, 1, k])?;
            let mut v = get(&vname, &[h, n, k])?;
            for j in 0..k {
                let norm = (0..h * n)
                    .map(|r| f64::from(v[r * k + j]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let scale = (f64::from(g[j]) / norm) as f32;
                (0..h * n).for_each(|r| v[r * k + j] *= scale);
            }
            v
        };
        let pos_conv = (pos_w, get(&format!("{pc}.bias"), &[h])?);

        let adapter_source = adapter.unwrap_or(source);
        let aget = |name: &str, shape: &[usize]| tensor(adapter_source, registry, name, shape);
        let layers = (0..c.layers)
            .map(|l| {
                let q = format!("{p}.encoder.layers.{l}");
                let mut wqkv = Vec::with_capacity(3 * h * h);
                let mut bqkv = Vec::with_capacity(3 * h);
                for name in ["q_proj", "k_proj", "v_proj"] {
                    wqkv.extend(get(&format!("{q}.attention.{name}.weight"), &[h, h])?);
                    bqkv.extend(get(&format!("{q}.attention.{name}.bias"), &[h])?);
                }
                let (wo, bo) = linear(&format!("{q}.attention.out_proj"), h, h)?;
                let adapter = match c.adapter {
                    None => None,
                    Some(a) => {
                        let r = format!("{q}.adapter_layer");
                        Some((
                            (
                                aget(&format!("{r}.norm.weight"), &[h])?,
                                aget(&format!("{r}.norm.bias"), &[h])?,
                            ),
                            (
                                aget(&format!("{r}.linear_1.weight"), &[a, h])?,
                                aget(&format!("{r}.linear_1.bias"), &[a])?,
                            ),
                            (
                                aget(&format!("{r}.linear_2.weight"), &[h, a])?,
                                aget(&format!("{r}.linear_2.bias"), &[h])?,
                            ),
                        ))
                    }
                };
                Ok(Wav2Vec2Layer {
                    wqkv,
                    bqkv,
                    wo,
                    bo,
                    ln1: pair(&format!("{q}.layer_norm"), h)?,
                    ff1: linear(&format!("{q}.feed_forward.intermediate_dense"), ff, h)?,
                    ff2: linear(&format!("{q}.feed_forward.output_dense"), h, ff)?,
                    ln2: pair(&format!("{q}.final_layer_norm"), h)?,
                    adapter,
                })
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        let lm_head = (
            aget("lm_head.weight", &[c.vocab, h])?,
            aget("lm_head.bias", &[c.vocab])?,
        );
        Ok(Self {
            convs,
            projection_ln: pair(&format!("{p}.feature_projection.layer_norm"), last)?,
            projection: linear(&format!("{p}.feature_projection.projection"), h, last)?,
            pos_conv,
            encoder_ln: pair(&format!("{p}.encoder.layer_norm"), h)?,
            layers,
            lm_head,
        })
    }
}

/// A clip's samples normalized to zero mean and unit variance, as
/// Wav2Vec2FeatureExtractor does (`do_normalize`).
pub fn normalize_samples(samples: &[f32]) -> Vec<f32> {
    let n = samples.len().max(1) as f64;
    let mean = samples.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let var = samples
        .iter()
        .map(|&x| (f64::from(x) - mean).powi(2))
        .sum::<f64>()
        / n;
    let inv = 1.0 / (var + 1e-7).sqrt();
    samples
        .iter()
        .map(|&x| ((f64::from(x) - mean) * inv) as f32)
        .collect()
}

struct Buffers<B: Backend> {
    /// One clip's convolutions: its samples, unfolded taps, and two stages.
    samples: B::Buffer,
    cols: B::Buffer,
    a: B::Buffer,
    b: B::Buffer,
    /// The joined rows of every clip, and scratch of the same rows.
    x: B::Buffer,
    h: B::Buffer,
    qkv: B::Buffer,
    attn: B::Buffer,
    wide: B::Buffer,
    /// Attention over each clip's rows: the keys and values in a cache that
    /// lives for one call, run by the encoders' attention kernels.
    enc: LayerBuffers<B>,
    logits: B::Buffer,
    bounds: B::Indices,
    ids: B::Indices,
}

/// A wav2vec2 CTC model on a backend.
pub struct Wav2Vec2<B: Backend> {
    backend: B,
    pub config: Wav2Vec2Config,
    convs: Vec<ConvLayer<B::Buffer>>,
    projection_ln: (B::Buffer, B::Buffer),
    projection: (B::Buffer, B::Buffer),
    pos_conv: (B::Buffer, B::Buffer),
    encoder_ln: (B::Buffer, B::Buffer),
    layers: Vec<Wav2Vec2Layer<B::Buffer>>,
    lm_head: (B::Buffer, B::Buffer),
    buffers: Buffers<B>,
    prefill: AttentionKernel,
    max_samples: usize,
    max_rows: usize,
}

impl<B: Backend> Wav2Vec2<B> {
    /// Room for clips of up to `max_samples` samples, and `max_rows`
    /// encoder rows in all at once.
    pub fn new(
        backend: B,
        config: Wav2Vec2Config,
        w: &Wav2Vec2Weights,
        precision: Precision,
        max_samples: usize,
        max_rows: usize,
    ) -> Result<Self, ModelError> {
        let b = &backend;
        let wd = precision.weights;
        let up = |x: &Vec<f32>| b.upload(x);
        let mat = |x: &Vec<f32>| b.upload_as(x, wd);
        let pair = |p: &(Vec<f32>, Vec<f32>)| {
            Ok::<_, attunellm_core::BackendError>((up(&p.0)?, up(&p.1)?))
        };
        let lin = |p: &(Vec<f32>, Vec<f32>)| {
            Ok::<_, attunellm_core::BackendError>((mat(&p.0)?, up(&p.1)?))
        };
        let convs = w
            .convs
            .iter()
            .map(|(cw, cb, norm)| {
                Ok::<_, attunellm_core::BackendError>((
                    mat(cw)?,
                    up(cb)?,
                    match norm {
                        Some(n) => Some(pair(n)?),
                        None => None,
                    },
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let layers = w
            .layers
            .iter()
            .map(|l| {
                Ok::<_, attunellm_core::BackendError>(Wav2Vec2Layer {
                    wqkv: mat(&l.wqkv)?,
                    bqkv: up(&l.bqkv)?,
                    wo: mat(&l.wo)?,
                    bo: up(&l.bo)?,
                    ln1: pair(&l.ln1)?,
                    ff1: lin(&l.ff1)?,
                    ff2: lin(&l.ff2)?,
                    ln2: pair(&l.ln2)?,
                    adapter: match &l.adapter {
                        Some((n, a1, a2)) => Some((pair(n)?, lin(a1)?, lin(a2)?)),
                        None => None,
                    },
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let c = &config;
        let max_samples = max_samples.max(1);
        let max_rows = max_rows.max(1);
        let shapes = c.conv_shapes(max_samples);
        let unfolded = shapes
            .iter()
            .filter_map(|s| s.out_rows().map(|r| r * s.width()))
            .max()
            .unwrap_or(1);
        let stage = shapes
            .iter()
            .zip(&c.convs)
            .filter_map(|(s, &(out, _, _))| s.out_rows().map(|r| r * out))
            .max()
            .unwrap_or(1);
        let h = c.hidden;
        let width = c.adapter.unwrap_or(0).max(c.ffn).max(h);
        let per_clip = c.rows(max_samples).max(1);
        // Tensor-core attention where the backend has it for this shape.
        let prefill = AttentionPlan::default_for(
            &b.attention_kernels(),
            &PagedAttention {
                n_heads: c.heads,
                n_kv_heads: c.heads,
                head_dim: c.head_dim(),
                page_size: PAGE,
                max_pages: per_clip.div_ceil(PAGE),
                kernel: AttentionKernel::Reference,
                kv_dtype: precision.kv_cache,
                rules: Default::default(),
            },
        )
        .prefill;
        let buffers = Buffers {
            samples: b.alloc(max_samples)?,
            cols: b.alloc(unfolded)?,
            a: b.alloc(stage)?,
            b: b.alloc(stage)?,
            x: b.alloc(max_rows * h)?,
            h: b.alloc(max_rows * h)?,
            qkv: b.alloc(max_rows * 3 * h)?,
            attn: b.alloc(max_rows * h)?,
            wide: b.alloc(max_rows * width)?,
            enc: LayerBuffers::new(
                b,
                max_rows,
                MAX_CLIPS,
                per_clip,
                h,
                c.heads,
                1,
                precision.kv_cache,
            )?,
            logits: b.alloc(max_rows * c.vocab)?,
            bounds: b.alloc_indices(2 * max_rows)?,
            ids: b.alloc_indices(max_rows)?,
        };
        Ok(Self {
            convs,
            projection_ln: pair(&w.projection_ln)?,
            projection: lin(&w.projection)?,
            pos_conv: (up(&w.pos_conv.0)?, up(&w.pos_conv.1)?),
            encoder_ln: pair(&w.encoder_ln)?,
            layers,
            lm_head: lin(&w.lm_head)?,
            buffers,
            prefill,
            max_samples,
            max_rows,
            backend,
            config,
        })
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// One clip's samples through the feature encoder and projection, into
    /// rows `at..` of the joined buffer; returns its rows.
    fn features(&mut self, samples: &[f32], at: usize) -> Result<usize, ModelError> {
        let (b, c, s) = (&self.backend, &self.config, &mut self.buffers);
        b.write(samples, &mut s.samples)?;
        let shapes = c.conv_shapes(samples.len());
        let mut rows = 0;
        for (i, (conv, (w, bias, norm))) in shapes.iter().zip(&self.convs).enumerate() {
            let input = if i == 0 { &s.samples } else { &s.a };
            b.im2col(input, *conv, 1, &mut s.cols)?;
            rows = conv.out_rows().unwrap_or(0);
            let out = c.convs[i].0;
            b.matmul(w, &s.cols, rows, conv.width(), &mut s.b)?;
            b.bias_add(&mut s.b, bias, rows)?;
            match norm {
                Some((nw, nb)) if c.layer_norm_convs => {
                    b.layer_norm(&s.b, nw, nb, 1e-5, rows, &mut s.a)?;
                }
                Some((nw, nb)) => b.channel_norm(&s.b, rows, out, nw, nb, 1e-5, &mut s.a)?,
                None => std::mem::swap(&mut s.a, &mut s.b),
            }
            b.gelu(&mut s.a, rows * out, false)?;
        }
        let h = c.hidden;
        b.layer_norm(
            &s.a,
            &self.projection_ln.0,
            &self.projection_ln.1,
            c.eps,
            rows,
            &mut s.b,
        )?;
        b.matmul(
            &self.projection.0,
            &s.b,
            rows,
            c.convs.last().map_or(1, |x| x.0),
            &mut s.h,
        )?;
        b.bias_add(&mut s.h, &self.projection.1, rows)?;
        b.copy(&s.h, 0, &mut s.x, at * h, rows * h)?;
        Ok(rows)
    }

    /// The pieces of each clip (normalized samples), greedy CTC.
    pub fn transcribe(&mut self, clips: &[&[f32]]) -> Result<Vec<Vec<u32>>, ModelError> {
        let (rows, counts) = self.encode(clips)?;
        let mut ids = vec![0u32; rows];
        self.backend.read_indices(&self.buffers.ids, &mut ids)?;
        let mut out = Vec::with_capacity(clips.len());
        let mut at = 0;
        for n in counts {
            out.push(ctc_greedy(&ids[at..at + n], self.config.blank));
            at += n;
        }
        Ok(out)
    }

    /// The CTC logits of every row of every clip, clip after clip.
    pub fn logits(&mut self, clips: &[&[f32]]) -> Result<Vec<f32>, ModelError> {
        let (rows, _) = self.encode(clips)?;
        let mut out = vec![0.0; rows * self.config.vocab];
        self.backend.download(&self.buffers.logits, &mut out)?;
        Ok(out)
    }

    fn encode(&mut self, clips: &[&[f32]]) -> Result<(usize, Vec<usize>), ModelError> {
        let c = self.config.clone();
        let mut counts = Vec::with_capacity(clips.len());
        for clip in clips {
            let rows = c.rows(clip.len());
            if rows == 0 || clip.len() > self.max_samples {
                return Err(ModelError::Config(format!(
                    "a clip of {} samples for room of {} (at least {} make a row)",
                    clip.len(),
                    self.max_samples,
                    c.convs.iter().map(|x| x.1).sum::<usize>()
                )));
            }
            counts.push(rows);
        }
        let total: usize = counts.iter().sum();
        if total > self.max_rows {
            return Err(ModelError::Config(format!(
                "{total} rows for room of {}",
                self.max_rows
            )));
        }
        let mut at = 0;
        for clip in clips {
            at += self.features(clip, at)?;
        }
        let mut bounds = Vec::with_capacity(2 * total);
        let mut first = 0u32;
        for &n in &counts {
            for _ in 0..n {
                bounds.extend([first, first + n as u32]);
            }
            first += n as u32;
        }
        let (b, s) = (&self.backend, &mut self.buffers);
        b.write_indices(&bounds, total as u32 + 1, &mut s.bounds)?;
        let (h, ff, rows) = (c.hidden, c.ffn, total);
        let (_, attn) = s.enc.set_windows(b, &counts, self.prefill)?;
        // Positions: the grouped convolution, GELU, added.
        b.grouped_conv1d(
            &s.x,
            &self.pos_conv.0,
            &self.pos_conv.1,
            rows,
            h,
            c.pos_groups,
            c.pos_kernel,
            &s.bounds,
            &mut s.h,
        )?;
        b.gelu(&mut s.h, rows * h, false)?;
        b.add_in_place(&mut s.x, &s.h, rows * h)?;
        if !c.stable {
            b.layer_norm(
                &s.x,
                &self.encoder_ln.0,
                &self.encoder_ln.1,
                c.eps,
                rows,
                &mut s.h,
            )?;
            std::mem::swap(&mut s.x, &mut s.h);
        }
        for l in &self.layers {
            let input = if c.stable {
                b.layer_norm(&s.x, &l.ln1.0, &l.ln1.1, c.eps, rows, &mut s.h)?;
                &s.h
            } else {
                &s.x
            };
            b.matmul(&l.wqkv, input, rows, h, &mut s.qkv)?;
            s.enc.attend(b, &s.qkv, &l.bqkv, &attn, &mut s.attn)?;
            b.matmul(&l.wo, &s.attn, rows, h, &mut s.h)?;
            b.bias_add(&mut s.h, &l.bo, rows)?;
            if c.stable {
                b.add_in_place(&mut s.x, &s.h, rows * h)?;
                b.layer_norm(&s.x, &l.ln2.0, &l.ln2.1, c.eps, rows, &mut s.h)?;
                Self::feed_forward(b, l, &s.h, rows, h, ff, &mut s.wide, &mut s.attn)?;
                b.add_in_place(&mut s.x, &s.attn, rows * h)?;
                if let Some((n, a1, a2)) = &l.adapter {
                    let a = c.adapter.unwrap_or(0);
                    b.layer_norm(&s.x, &n.0, &n.1, 1e-5, rows, &mut s.h)?;
                    b.matmul(&a1.0, &s.h, rows, h, &mut s.wide)?;
                    b.bias_add(&mut s.wide, &a1.1, rows)?;
                    b.activate(&mut s.wide, rows * a, Activation::Relu)?;
                    b.matmul(&a2.0, &s.wide, rows, a, &mut s.attn)?;
                    b.bias_add(&mut s.attn, &a2.1, rows)?;
                    b.add_in_place(&mut s.x, &s.attn, rows * h)?;
                }
            } else {
                b.add_layer_norm(&mut s.x, &s.h, &l.ln1.0, &l.ln1.1, c.eps, rows)?;
                Self::feed_forward(b, l, &s.x, rows, h, ff, &mut s.wide, &mut s.attn)?;
                b.add_layer_norm(&mut s.x, &s.attn, &l.ln2.0, &l.ln2.1, c.eps, rows)?;
            }
        }
        if c.stable {
            b.layer_norm(
                &s.x,
                &self.encoder_ln.0,
                &self.encoder_ln.1,
                c.eps,
                rows,
                &mut s.h,
            )?;
            std::mem::swap(&mut s.x, &mut s.h);
        }
        b.matmul(&self.lm_head.0, &s.x, rows, h, &mut s.logits)?;
        b.bias_add(&mut s.logits, &self.lm_head.1, rows)?;
        b.argmax_rows(&s.logits, c.vocab, rows, &mut s.ids)?;
        Ok((rows, counts))
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_forward(
        b: &B,
        l: &Wav2Vec2Layer<B::Buffer>,
        x: &B::Buffer,
        rows: usize,
        h: usize,
        ff: usize,
        wide: &mut B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<(), ModelError> {
        b.matmul(&l.ff1.0, x, rows, h, wide)?;
        b.bias_add(wide, &l.ff1.1, rows)?;
        b.gelu(wide, rows * ff, false)?;
        b.matmul(&l.ff2.0, wide, rows, ff, out)?;
        b.bias_add(out, &l.ff2.1, rows)?;
        Ok(())
    }
}

impl<B: Backend> ClipModel for Wav2Vec2<B> {
    fn max_frames(&self) -> usize {
        self.max_samples
    }

    fn max_rows(&self) -> usize {
        self.max_rows
    }

    fn max_clips(&self) -> usize {
        MAX_CLIPS
    }

    fn rows(&self, frames: usize) -> usize {
        self.config.rows(frames)
    }

    fn transcribe(&mut self, clips: &[&Media]) -> Result<Vec<Vec<u32>>, String> {
        if let Some(m) = clips.iter().find(|m| m.bins != 1) {
            return Err(format!("{} values a frame; wav2vec2 reads samples", m.bins));
        }
        let clips: Vec<&[f32]> = clips.iter().map(|m| &m.features[..m.frames]).collect();
        Wav2Vec2::transcribe(self, &clips).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_follow_the_strided_convolutions() {
        let c = Wav2Vec2Config::from_json(
            r#"{"model_type":"wav2vec2","conv_dim":[512,512,512,512,512,512,512],
                "conv_kernel":[10,3,3,3,3,2,2],"conv_stride":[5,2,2,2,2,2,2],
                "vocab_size":32,"pad_token_id":0}"#,
        )
        .unwrap();
        // One second at 16 kHz: 49 rows; 400 samples are the least for one.
        assert_eq!((c.rows(16_000), c.rows(400), c.rows(399)), (49, 1, 0));
    }

    #[test]
    fn samples_are_normalized_as_the_feature_extractor_does() {
        let x = normalize_samples(&[1.0, 3.0]);
        assert!((x[0] + 1.0).abs() < 1e-6 && (x[1] - 1.0).abs() < 1e-6);
    }
}
