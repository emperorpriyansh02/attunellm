//! FastConformer with a CTC head (NVIDIA's Parakeet CTC, transformers'
//! `ParakeetForCTC`; AI4Bharat's IndicConformer is the same network).
//!
//! - Subsampling, 8× over time and frequency: a 3×3 convolution with stride
//!   2, then twice a depthwise 3×3 with stride 2 and a pointwise one, each
//!   followed by ReLU; each time row's channels and bands, then a linear
//!   (×√d when `scale_input`, folded into it).
//! - Macaron Conformer blocks: half a feed-forward, self-attention with
//!   Transformer-XL's relative positions, a convolution module (pointwise,
//!   GLU, depthwise, BatchNorm, SiLU, pointwise), half a feed-forward, and a
//!   LayerNorm. The halves, the BatchNorm and the √d are folded into the
//!   weights when they are read.
//! - CTC: a linear to the pieces and the blank; greedy decoding takes the
//!   most likely of each row, merges repeats and drops blanks.
//!
//! Clips are not cut into windows: every row of a clip attends to every row
//! of it, and the depthwise convolution stops at its ends. Several clips run
//! as one batch of rows, each within its own bounds. A clip's features are
//! only its real frames, which equals transformers' masking of a clip that
//! is not padded.

use attunellm_core::{
    Activation, Backend, ClipModel, Conv2d, Media, Precision, RelPosAttention, WeightSource,
};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::error::ModelError;
use crate::weights::tensor;

/// A Parakeet CTC model's settings (`parakeet_ctc`, with its
/// `encoder_config`).
#[derive(Clone, Debug, PartialEq)]
pub struct FastConformerConfig {
    pub d_model: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    /// Taps of the convolution module's depthwise convolution (odd).
    pub conv_kernel: usize,
    /// Channels of the subsampling convolutions.
    pub channels: usize,
    /// Stride-2 convolutions in the subsampling (3 for 8×).
    pub stages: usize,
    pub n_mels: usize,
    pub scale_input: bool,
    /// Pieces plus the blank.
    pub vocab: usize,
    pub blank: u32,
    /// A CTC head (`parakeet_ctc`); otherwise a transducer's decoder reads
    /// the encoder (`parakeet_tdt`, `parakeet_rnnt`).
    pub ctc: bool,
    /// Biases on the attention and feed-forward linears, and on the
    /// convolution module's convolutions (parakeet-tdt-0.6b-v3 has neither:
    /// they are zeros then).
    pub attention_bias: bool,
    pub convolution_bias: bool,
    /// The feed-forwards' activation is SiLU, and the subsampling's ReLU.
    pub eps: f32,
}

impl FastConformerConfig {
    /// A Parakeet with a CTC head.
    pub fn is_fastconformer(config_json: &str) -> bool {
        serde_json::from_str::<Value>(config_json)
            .is_ok_and(|v| v["model_type"].as_str() == Some("parakeet_ctc"))
    }

    /// A Parakeet transducer (TDT or RNN-T).
    pub fn is_transducer(config_json: &str) -> bool {
        serde_json::from_str::<Value>(config_json).is_ok_and(|v| {
            matches!(
                v["model_type"].as_str(),
                Some("parakeet_tdt") | Some("parakeet_rnnt")
            )
        })
    }

    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        let ctc = match v["model_type"].as_str() {
            Some("parakeet_ctc") => true,
            Some("parakeet_tdt") | Some("parakeet_rnnt") => false,
            other => {
                return Err(ModelError::Config(format!(
                    "model_type {other:?} is not a Parakeet"
                )));
            }
        };
        let e = &v["encoder_config"];
        let num = |x: &Value, key: &str, default: Option<u64>| {
            x[key]
                .as_u64()
                .or(default)
                .map(|n| n as usize)
                .ok_or_else(|| ModelError::Config(format!("`{key}` missing")))
        };
        let need = |key: &str, want: &str, default: &str| {
            let got = e[key].as_str().unwrap_or(default);
            if got == want {
                Ok(())
            } else {
                Err(ModelError::Config(format!(
                    "{key} {got} is not supported (only {want})"
                )))
            }
        };
        need("hidden_act", "silu", "silu")?;
        need("subsampler_hidden_act", "relu", "relu")?;
        let factor = num(e, "subsampling_factor", Some(8))?;
        if !factor.is_power_of_two() || factor < 2 {
            return Err(ModelError::Config(format!(
                "a subsampling factor of {factor} is not a power of 2"
            )));
        }
        if num(e, "subsampling_conv_kernel_size", Some(3))? != 3
            || num(e, "subsampling_conv_stride", Some(2))? != 2
        {
            return Err(ModelError::Config(
                "only 3×3 subsampling convolutions with stride 2 are supported".to_string(),
            ));
        }
        let heads = num(e, "num_attention_heads", Some(8))?;
        if num(e, "num_key_value_heads", Some(heads as u64))? != heads {
            return Err(ModelError::Config(
                "grouped key and value heads are not supported".to_string(),
            ));
        }
        let d_model = num(e, "hidden_size", Some(1024))?;
        let conv_kernel = num(e, "conv_kernel_size", Some(9))?;
        if d_model % heads != 0 || conv_kernel % 2 == 0 {
            return Err(ModelError::Config(format!(
                "{d_model} wide in {heads} heads, or an even kernel of {conv_kernel}"
            )));
        }
        let vocab = num(&v, "vocab_size", Some(1025))?;
        let blank_key = if ctc {
            "pad_token_id"
        } else {
            "blank_token_id"
        };
        let blank = num(&v, blank_key, Some(vocab as u64 - 1))?;
        if blank >= vocab {
            return Err(ModelError::Config(format!(
                "the blank {blank} is not one of {vocab} pieces"
            )));
        }
        Ok(Self {
            d_model,
            layers: num(e, "num_hidden_layers", Some(24))?,
            heads,
            ffn: num(e, "intermediate_size", Some(4096))?,
            conv_kernel,
            channels: num(e, "subsampling_conv_channels", Some(256))?,
            stages: factor.trailing_zeros() as usize,
            n_mels: num(e, "num_mel_bins", Some(80))?,
            scale_input: e["scale_input"].as_bool().unwrap_or(true),
            vocab,
            blank: blank as u32,
            ctc,
            attention_bias: e["attention_bias"].as_bool().unwrap_or(true),
            convolution_bias: e["convolution_bias"].as_bool().unwrap_or(true),
            eps: 1e-5,
        })
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.heads
    }

    /// One stride-2 stage: n rows (or bands) to ⌈n / 2⌉ (3 taps, pad 1).
    fn halve(n: usize) -> usize {
        (n + 2 - 3) / 2 + 1
    }

    /// Encoder rows for a clip of `frames` real frames.
    pub fn rows(&self, frames: usize) -> usize {
        (0..self.stages).fold(frames, |n, _| if n == 0 { 0 } else { Self::halve(n) })
    }

    /// Bands left after the subsampling.
    pub fn bands(&self) -> usize {
        (0..self.stages).fold(self.n_mels, |n, _| Self::halve(n))
    }

    /// The subsampling convolutions' shapes for a clip of `frames` frames.
    fn convs(&self, frames: usize) -> Vec<Conv2d> {
        let (mut rows, mut cols) = (frames, self.n_mels);
        (0..self.stages)
            .map(|k| {
                let conv = Conv2d {
                    rows,
                    cols,
                    channels: if k == 0 { 1 } else { self.channels },
                    kernel: 3,
                    stride: 2,
                    pad: [[1, 1]; 2],
                };
                (rows, cols) = (Self::halve(rows), Self::halve(cols));
                conv
            })
            .collect()
    }
}

/// One Conformer block's weights (`T` = host vectors or device buffers).
#[derive(Clone, Debug)]
pub struct ConformerLayer<T> {
    pub ff1_ln: (T, T),
    /// The first feed-forward: linear1 (w, b), linear2 (w, b) halved.
    pub ff1: (T, T, T, T),
    pub attn_ln: (T, T),
    /// Query, key and value projections stacked, [3·d][d], and biases.
    pub wqkv: T,
    pub bqkv: T,
    pub wo: T,
    pub bo: T,
    /// The position projection (no bias), and the content and position
    /// biases, [heads][head_dim].
    pub wpos: T,
    pub bias_u: T,
    pub bias_v: T,
    pub conv_ln: (T, T),
    /// The GLU's halves: values (w, b) and gates (w, b).
    pub glu: (T, T, T, T),
    /// Depthwise taps [d][kernel] and bias, with the BatchNorm folded in.
    pub depthwise: (T, T),
    pub pw2: (T, T),
    pub ff2_ln: (T, T),
    pub ff2: (T, T, T, T),
    pub out_ln: (T, T),
}

impl<T> ConformerLayer<T> {
    /// Each value through `f`; its flag is `true` for a matrix (stored at
    /// the weights' precision), `false` for a norm, bias or tap.
    fn map<U, E>(
        &self,
        mut f: impl FnMut(&T, bool) -> Result<U, E>,
    ) -> Result<ConformerLayer<U>, E> {
        let mut four = |x: &(T, T, T, T)| -> Result<(U, U, U, U), E> {
            Ok((
                f(&x.0, true)?,
                f(&x.1, false)?,
                f(&x.2, true)?,
                f(&x.3, false)?,
            ))
        };
        let (ff1, ff2, glu) = (four(&self.ff1)?, four(&self.ff2)?, four(&self.glu)?);
        let mut two = |x: &(T, T), matrix: bool| -> Result<(U, U), E> {
            Ok((f(&x.0, matrix)?, f(&x.1, false)?))
        };
        let (ff1_ln, attn_ln, conv_ln) = (
            two(&self.ff1_ln, false)?,
            two(&self.attn_ln, false)?,
            two(&self.conv_ln, false)?,
        );
        let (depthwise, pw2, ff2_ln, out_ln) = (
            two(&self.depthwise, false)?,
            two(&self.pw2, true)?,
            two(&self.ff2_ln, false)?,
            two(&self.out_ln, false)?,
        );
        Ok(ConformerLayer {
            ff1_ln,
            ff1,
            attn_ln,
            wqkv: f(&self.wqkv, true)?,
            bqkv: f(&self.bqkv, false)?,
            wo: f(&self.wo, true)?,
            bo: f(&self.bo, false)?,
            wpos: f(&self.wpos, true)?,
            bias_u: f(&self.bias_u, false)?,
            bias_v: f(&self.bias_v, false)?,
            conv_ln,
            glu,
            depthwise,
            pw2,
            ff2_ln,
            ff2,
            out_ln,
        })
    }
}

/// The subsampling's weights: the first convolution [channels][9] (one
/// input channel), then per later stage a depthwise [channels][9] and a
/// pointwise [channels][channels], each with a bias; then the linear with
/// its columns in band-major order (band, then channel), ×√d if scaled.
#[derive(Clone, Debug)]
pub struct Subsampling<T> {
    pub first: (T, T),
    pub stages: Vec<((T, T), (T, T))>,
    pub linear: (T, T),
}

/// A Parakeet CTC model's weights, read and folded on the host.
pub struct FastConformerWeights {
    pub subsampling: Subsampling<Vec<f32>>,
    pub layers: Vec<ConformerLayer<Vec<f32>>>,
    /// The CTC head, when the model has one.
    pub ctc: Option<(Vec<f32>, Vec<f32>)>,
}

impl FastConformerWeights {
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &FastConformerConfig,
    ) -> Result<Self, ModelError> {
        let get = |name: &str, shape: &[usize]| tensor(source, registry, name, shape);
        // A bias the config leaves out is zeros.
        let bias = |name: &str, n: usize, present: bool| {
            if present {
                get(name, &[n])
            } else {
                Ok(vec![0.0; n])
            }
        };
        let (ab, cb) = (c.attention_bias, c.convolution_bias);
        let (d, ch, ff, k) = (c.d_model, c.channels, c.ffn, c.conv_kernel);
        let s = "encoder.subsampling.layers";
        let first = (
            get(&format!("{s}.0.weight"), &[ch, 1, 3, 3])?,
            get(&format!("{s}.0.bias"), &[ch])?,
        );
        // Layers: 0 conv, 1 ReLU, then per stage depthwise, pointwise, ReLU.
        let stages = (1..c.stages)
            .map(|n| {
                let (dw, pw) = (3 * n - 1, 3 * n);
                Ok::<_, ModelError>((
                    (
                        get(&format!("{s}.{dw}.weight"), &[ch, 1, 3, 3])?,
                        get(&format!("{s}.{dw}.bias"), &[ch])?,
                    ),
                    (
                        get(&format!("{s}.{pw}.weight"), &[ch, ch, 1, 1])?,
                        get(&format!("{s}.{pw}.bias"), &[ch])?,
                    ),
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bands = c.bands();
        let w = get("encoder.subsampling.linear.weight", &[d, ch * bands])?;
        let mut b = get("encoder.subsampling.linear.bias", &[d])?;
        let scale = if c.scale_input {
            (d as f32).sqrt()
        } else {
            1.0
        };
        // [d][channel][band] → [d][band][channel], ×√d.
        let mut linear = vec![0.0; w.len()];
        for o in 0..d {
            for cc in 0..ch {
                for f in 0..bands {
                    linear[(o * bands + f) * ch + cc] = w[(o * ch + cc) * bands + f] * scale;
                }
            }
        }
        b.iter_mut().for_each(|x| *x *= scale);

        let layers = (0..c.layers)
            .map(|n| {
                let p = format!("encoder.layers.{n}");
                let ln = |name: &str| {
                    Ok::<_, ModelError>((
                        get(&format!("{p}.{name}.weight"), &[d])?,
                        get(&format!("{p}.{name}.bias"), &[d])?,
                    ))
                };
                let feed_forward = |name: &str| {
                    let mut w2 = get(&format!("{p}.{name}.linear2.weight"), &[d, ff])?;
                    let mut b2 = bias(&format!("{p}.{name}.linear2.bias"), d, ab)?;
                    w2.iter_mut().chain(b2.iter_mut()).for_each(|x| *x *= 0.5);
                    Ok::<_, ModelError>((
                        get(&format!("{p}.{name}.linear1.weight"), &[ff, d])?,
                        bias(&format!("{p}.{name}.linear1.bias"), ff, ab)?,
                        w2,
                        b2,
                    ))
                };
                let a = format!("{p}.self_attn");
                let mut wqkv = Vec::with_capacity(3 * d * d);
                let mut bqkv = Vec::with_capacity(3 * d);
                for name in ["q_proj", "k_proj", "v_proj"] {
                    wqkv.extend(get(&format!("{a}.{name}.weight"), &[d, d])?);
                    bqkv.extend(bias(&format!("{a}.{name}.bias"), d, ab)?);
                }
                let cv = format!("{p}.conv");
                let pw1 = get(&format!("{cv}.pointwise_conv1.weight"), &[2 * d, d, 1])?;
                let pb1 = bias(&format!("{cv}.pointwise_conv1.bias"), 2 * d, cb)?;
                // BatchNorm (running statistics) folded into the depthwise.
                let mut dw = get(&format!("{cv}.depthwise_conv.weight"), &[d, 1, k])?;
                let mut db = bias(&format!("{cv}.depthwise_conv.bias"), d, cb)?;
                let gamma = get(&format!("{cv}.norm.weight"), &[d])?;
                let beta = get(&format!("{cv}.norm.bias"), &[d])?;
                let mean = get(&format!("{cv}.norm.running_mean"), &[d])?;
                let var = get(&format!("{cv}.norm.running_var"), &[d])?;
                for o in 0..d {
                    let s = gamma[o] / (var[o] + 1e-5).sqrt();
                    dw[o * k..(o + 1) * k].iter_mut().for_each(|x| *x *= s);
                    db[o] = (db[o] - mean[o]) * s + beta[o];
                }
                Ok(ConformerLayer {
                    ff1_ln: ln("norm_feed_forward1")?,
                    ff1: feed_forward("feed_forward1")?,
                    attn_ln: ln("norm_self_att")?,
                    wqkv,
                    bqkv,
                    wo: get(&format!("{a}.o_proj.weight"), &[d, d])?,
                    bo: bias(&format!("{a}.o_proj.bias"), d, ab)?,
                    wpos: get(&format!("{a}.relative_k_proj.weight"), &[d, d])?,
                    bias_u: get(&format!("{a}.bias_u"), &[c.heads, c.head_dim()])?,
                    bias_v: get(&format!("{a}.bias_v"), &[c.heads, c.head_dim()])?,
                    conv_ln: ln("norm_conv")?,
                    glu: (
                        pw1[..d * d].to_vec(),
                        pb1[..d].to_vec(),
                        pw1[d * d..].to_vec(),
                        pb1[d..].to_vec(),
                    ),
                    depthwise: (dw, db),
                    pw2: (
                        get(&format!("{cv}.pointwise_conv2.weight"), &[d, d, 1])?,
                        bias(&format!("{cv}.pointwise_conv2.bias"), d, cb)?,
                    ),
                    ff2_ln: ln("norm_feed_forward2")?,
                    ff2: feed_forward("feed_forward2")?,
                    out_ln: ln("norm_out")?,
                })
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        Ok(Self {
            subsampling: Subsampling {
                first,
                stages,
                linear: (linear, b),
            },
            layers,
            ctc: if c.ctc {
                Some((
                    get("ctc_head.weight", &[c.vocab, d, 1])?,
                    get("ctc_head.bias", &[c.vocab])?,
                ))
            } else {
                None
            },
        })
    }
}

/// Transformer-XL's sinusoids for positions `centre` down to `−centre`,
/// sine and cosine interleaved: row `centre − r` is distance r.
pub fn relative_positions(centre: usize, d: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity((2 * centre + 1) * d);
    for k in 0..=2 * centre {
        let p = centre as f32 - k as f32;
        for i in (0..d).step_by(2) {
            let inv = 1.0 / 10_000f32.powf(i as f32 / d as f32);
            let a = p * inv;
            out.push(a.sin());
            out.push(a.cos());
        }
    }
    out
}

/// Greedy CTC: the most likely piece of each row, repeats merged, blanks
/// dropped.
pub fn ctc_greedy(ids: &[u32], blank: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut last = None;
    for &id in ids {
        if Some(id) != last && id != blank {
            out.push(id);
        }
        last = Some(id);
    }
    out
}

struct Buffers<B: Backend> {
    /// One clip's subsampling: its frames, unfolded taps, and two stages.
    frames: B::Buffer,
    cols: B::Buffer,
    stage_a: B::Buffer,
    stage_b: B::Buffer,
    /// The joined rows of every clip, and scratch of the same rows.
    x: B::Buffer,
    h: B::Buffer,
    qkv: B::Buffer,
    attn: B::Buffer,
    gate: B::Buffer,
    wide: B::Buffer,
    /// The position table and its projection.
    table: B::Buffer,
    p: B::Buffer,
    logits: B::Buffer,
    bounds: B::Indices,
    ids: B::Indices,
}

/// A FastConformer CTC model on a backend.
pub struct FastConformer<B: Backend> {
    backend: B,
    pub config: FastConformerConfig,
    sub: Subsampling<B::Buffer>,
    layers: Vec<ConformerLayer<B::Buffer>>,
    ctc: Option<(B::Buffer, B::Buffer)>,
    buffers: Buffers<B>,
    max_rows: usize,
    max_frames: usize,
}

impl<B: Backend> FastConformer<B> {
    /// Room for clips of up to `max_frames` frames each, and `max_rows`
    /// encoder rows in all at once.
    pub fn new(
        backend: B,
        config: FastConformerConfig,
        w: &FastConformerWeights,
        precision: Precision,
        max_frames: usize,
        max_rows: usize,
    ) -> Result<Self, ModelError> {
        let b = &backend;
        let wd = precision.weights;
        let up = |x: &Vec<f32>| b.upload(x);
        let sub = Subsampling {
            first: (up(&w.subsampling.first.0)?, up(&w.subsampling.first.1)?),
            stages: w
                .subsampling
                .stages
                .iter()
                .map(|(dw, pw)| {
                    Ok((
                        (up(&dw.0)?, up(&dw.1)?),
                        (b.upload_as(&pw.0, wd)?, up(&pw.1)?),
                    ))
                })
                .collect::<Result<Vec<_>, attunellm_core::BackendError>>()?,
            linear: (
                b.upload_as(&w.subsampling.linear.0, wd)?,
                up(&w.subsampling.linear.1)?,
            ),
        };
        let layers = w
            .layers
            .iter()
            .map(|l| {
                l.map(|x, matrix| {
                    if matrix {
                        b.upload_as(x, wd)
                    } else {
                        b.upload(x)
                    }
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ctc = match &w.ctc {
            Some((cw, cb)) => Some((b.upload_as(cw, wd)?, up(cb)?)),
            None => None,
        };

        let c = &config;
        let (d, ch) = (c.d_model, c.channels);
        // The largest stage of one clip: the first convolution's output.
        let convs = c.convs(max_frames.max(1));
        let (r1, q1) = convs[0].out_shape().unwrap_or((1, 1));
        let unfolded = convs
            .iter()
            .filter_map(|cv| {
                cv.out_shape()
                    .map(|(r, q)| r * q * cv.kernel * cv.kernel * cv.channels)
            })
            .max()
            .unwrap_or(1);
        let max_rows = max_rows.max(1);
        let positions = 2 * max_rows - 1;
        let buffers = Buffers {
            frames: b.alloc(max_frames.max(1) * c.n_mels)?,
            cols: b.alloc(unfolded)?,
            stage_a: b.alloc(r1 * q1 * ch)?,
            stage_b: b.alloc(r1 * q1 * ch)?,
            x: b.alloc(max_rows * d)?,
            h: b.alloc(max_rows * d)?,
            qkv: b.alloc(max_rows * 3 * d)?,
            attn: b.alloc(max_rows * d)?,
            gate: b.alloc(max_rows * d)?,
            wide: b.alloc(max_rows * c.ffn.max(d))?,
            table: b.alloc(positions * d)?,
            p: b.alloc(positions * d)?,
            logits: b.alloc(if c.ctc { max_rows * c.vocab } else { 1 })?,
            bounds: b.alloc_indices(2 * max_rows)?,
            ids: b.alloc_indices(max_rows)?,
        };
        Ok(Self {
            backend,
            config,
            sub,
            layers,
            ctc,
            buffers,
            max_rows,
            max_frames,
        })
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn max_frames(&self) -> usize {
        self.max_frames
    }

    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    fn needs_ctc(&self) -> Result<(), ModelError> {
        if self.ctc.is_none() {
            return Err(ModelError::Config(
                "this FastConformer has no CTC head (a transducer decodes it)".to_string(),
            ));
        }
        Ok(())
    }

    /// Subsamples one clip (`frames` × `n_mels`, frame-major) into rows
    /// `at..` of the joined buffer; returns its rows.
    fn subsample(&mut self, clip: &[f32], frames: usize, at: usize) -> Result<usize, ModelError> {
        let (b, c, s) = (&self.backend, &self.config, &mut self.buffers);
        let ch = c.channels;
        b.write(clip, &mut s.frames)?;
        let convs = c.convs(frames);
        // The first convolution: 1 channel to `ch`, as a matmul of taps.
        b.im2col_2d(&s.frames, convs[0], 1, &mut s.cols)?;
        let (mut r, mut q) = convs[0].out_shape().unwrap_or((0, 0));
        b.matmul(&self.sub.first.0, &s.cols, r * q, 9, &mut s.stage_a)?;
        b.bias_add(&mut s.stage_a, &self.sub.first.1, r * q)?;
        b.activate(&mut s.stage_a, r * q * ch, Activation::Relu)?;
        for (conv, (dw, pw)) in convs[1..].iter().zip(&self.sub.stages) {
            b.depthwise_conv2d(&s.stage_a, &dw.0, &dw.1, *conv, 1, &mut s.stage_b)?;
            (r, q) = conv.out_shape().unwrap_or((0, 0));
            b.matmul(&pw.0, &s.stage_b, r * q, ch, &mut s.stage_a)?;
            b.bias_add(&mut s.stage_a, &pw.1, r * q)?;
            b.activate(&mut s.stage_a, r * q * ch, Activation::Relu)?;
        }
        // Each time row: its bands' channels, to d_model.
        b.matmul(&self.sub.linear.0, &s.stage_a, r, q * ch, &mut s.h)?;
        b.bias_add(&mut s.h, &self.sub.linear.1, r)?;
        let d = c.d_model;
        b.copy(&s.h, 0, &mut s.x, at * d, r * d)?;
        Ok(r)
    }

    /// The CTC pieces of each clip (`clips`: features frame-major and real
    /// frames), most likely row by row, repeats merged and blanks dropped.
    pub fn transcribe(&mut self, clips: &[(&[f32], usize)]) -> Result<Vec<Vec<u32>>, ModelError> {
        self.needs_ctc()?;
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
    pub fn logits(&mut self, clips: &[(&[f32], usize)]) -> Result<Vec<f32>, ModelError> {
        self.needs_ctc()?;
        let (rows, _) = self.encode(clips)?;
        let mut out = vec![0.0; rows * self.config.vocab];
        self.backend.download(&self.buffers.logits, &mut out)?;
        Ok(out)
    }

    /// The encoder's output rows (after `encode`), clip after clip.
    pub(crate) fn encoded(&self) -> &B::Buffer {
        &self.buffers.x
    }

    /// Runs the encoder, then the CTC head if there is one; returns the rows
    /// in all and each clip's rows. The logits and their argmax stay on the
    /// device.
    pub(crate) fn encode(
        &mut self,
        clips: &[(&[f32], usize)],
    ) -> Result<(usize, Vec<usize>), ModelError> {
        let c = self.config.clone();
        let n_mels = c.n_mels;
        let mut counts = Vec::with_capacity(clips.len());
        for (features, frames) in clips {
            if *frames == 0 || *frames > self.max_frames || features.len() < frames * n_mels {
                return Err(ModelError::Config(format!(
                    "a clip of {frames} frames ({} values) for room of {} frames",
                    features.len(),
                    self.max_frames
                )));
            }
            counts.push(c.rows(*frames));
        }
        let total: usize = counts.iter().sum();
        if total > self.max_rows {
            return Err(ModelError::Config(format!(
                "{total} rows for room of {}",
                self.max_rows
            )));
        }
        let mut at = 0;
        for (features, frames) in clips {
            at += self.subsample(&features[..frames * n_mels], *frames, at)?;
        }
        // Each row's window: its clip.
        let mut bounds = Vec::with_capacity(2 * total);
        let mut first = 0u32;
        for &n in &counts {
            let end = first + n as u32;
            for _ in 0..n {
                bounds.extend([first, end]);
            }
            first = end;
        }
        let longest = counts.iter().copied().max().unwrap_or(1);
        let centre = longest - 1;
        let positions = 2 * centre + 1;
        let (b, s) = (&self.backend, &mut self.buffers);
        b.write_indices(&bounds, total as u32 + 1, &mut s.bounds)?;
        b.write(&relative_positions(centre, c.d_model), &mut s.table)?;

        let (d, ff, rows) = (c.d_model, c.ffn, total);
        let shape = RelPosAttention {
            rows,
            heads: c.heads,
            head_dim: c.head_dim(),
            positions,
            cap: 0.0,
        };
        for l in &self.layers {
            // Half a feed-forward (the half is in linear2).
            b.layer_norm(&s.x, &l.ff1_ln.0, &l.ff1_ln.1, c.eps, rows, &mut s.h)?;
            Self::feed_forward(b, &l.ff1, &s.h, rows, d, ff, &mut s.wide, &mut s.attn)?;
            b.add_in_place(&mut s.x, &s.attn, rows * d)?;
            // Self-attention with relative positions.
            b.layer_norm(&s.x, &l.attn_ln.0, &l.attn_ln.1, c.eps, rows, &mut s.h)?;
            b.matmul(&l.wqkv, &s.h, rows, d, &mut s.qkv)?;
            b.bias_add(&mut s.qkv, &l.bqkv, rows)?;
            b.matmul(&l.wpos, &s.table, positions, d, &mut s.p)?;
            b.rel_pos_attention(
                &s.qkv,
                &s.p,
                &l.bias_u,
                &l.bias_v,
                shape,
                &s.bounds,
                &mut s.attn,
            )?;
            b.matmul(&l.wo, &s.attn, rows, d, &mut s.h)?;
            b.bias_add(&mut s.h, &l.bo, rows)?;
            b.add_in_place(&mut s.x, &s.h, rows * d)?;
            // The convolution module.
            b.layer_norm(&s.x, &l.conv_ln.0, &l.conv_ln.1, c.eps, rows, &mut s.h)?;
            b.matmul(&l.glu.0, &s.h, rows, d, &mut s.attn)?;
            b.bias_add(&mut s.attn, &l.glu.1, rows)?;
            b.matmul(&l.glu.2, &s.h, rows, d, &mut s.gate)?;
            b.bias_add(&mut s.gate, &l.glu.3, rows)?;
            b.sigmoid_mul(&mut s.attn, &s.gate, rows * d)?;
            b.depthwise_conv1d(
                &s.attn,
                &l.depthwise.0,
                &l.depthwise.1,
                rows,
                d,
                c.conv_kernel,
                &s.bounds,
                &mut s.gate,
            )?;
            b.activate(&mut s.gate, rows * d, Activation::Silu)?;
            b.matmul(&l.pw2.0, &s.gate, rows, d, &mut s.h)?;
            b.bias_add(&mut s.h, &l.pw2.1, rows)?;
            b.add_in_place(&mut s.x, &s.h, rows * d)?;
            // The other half feed-forward, then the block's norm.
            b.layer_norm(&s.x, &l.ff2_ln.0, &l.ff2_ln.1, c.eps, rows, &mut s.h)?;
            Self::feed_forward(b, &l.ff2, &s.h, rows, d, ff, &mut s.wide, &mut s.attn)?;
            b.add_in_place(&mut s.x, &s.attn, rows * d)?;
            b.layer_norm(&s.x, &l.out_ln.0, &l.out_ln.1, c.eps, rows, &mut s.h)?;
            std::mem::swap(&mut s.x, &mut s.h);
        }
        if let Some((w, bias)) = &self.ctc {
            b.matmul(w, &s.x, rows, d, &mut s.logits)?;
            b.bias_add(&mut s.logits, bias, rows)?;
            b.argmax_rows(&s.logits, c.vocab, rows, &mut s.ids)?;
        }
        Ok((rows, counts))
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_forward(
        b: &B,
        w: &(B::Buffer, B::Buffer, B::Buffer, B::Buffer),
        x: &B::Buffer,
        rows: usize,
        d: usize,
        ff: usize,
        wide: &mut B::Buffer,
        out: &mut B::Buffer,
    ) -> Result<(), ModelError> {
        b.matmul(&w.0, x, rows, d, wide)?;
        b.bias_add(wide, &w.1, rows)?;
        b.activate(wide, rows * ff, Activation::Silu)?;
        b.matmul(&w.2, wide, rows, ff, out)?;
        b.bias_add(out, &w.3, rows)?;
        Ok(())
    }
}

impl<B: Backend> ClipModel for FastConformer<B> {
    fn max_frames(&self) -> usize {
        self.max_frames
    }

    fn max_rows(&self) -> usize {
        self.max_rows
    }

    fn rows(&self, frames: usize) -> usize {
        self.config.rows(frames)
    }

    fn transcribe(&mut self, clips: &[&Media]) -> Result<Vec<Vec<u32>>, String> {
        let n_mels = self.config.n_mels;
        if let Some(m) = clips.iter().find(|m| m.bins != n_mels) {
            return Err(format!(
                "features of {} bins for a model of {n_mels}",
                m.bins
            ));
        }
        let clips: Vec<(&[f32], usize)> = clips
            .iter()
            .map(|m| (m.features.as_slice(), m.frames))
            .collect();
        FastConformer::transcribe(self, &clips).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_merges_repeats_and_drops_blanks() {
        assert_eq!(ctc_greedy(&[5, 5, 9, 5, 9, 9, 3, 3, 9], 9), [5, 5, 3]);
        assert_eq!(ctc_greedy(&[9, 9], 9), Vec::<u32>::new());
    }

    #[test]
    fn positions_run_from_centre_down_with_sine_and_cosine() {
        let t = relative_positions(2, 4);
        assert_eq!(t.len(), 5 * 4);
        // Row 2 is distance 0: sin 0, cos 0, sin 0, cos 0.
        assert_eq!(&t[8..12], &[0.0, 1.0, 0.0, 1.0]);
        // Row 0 is position 2: sin 2, cos 2 at the first frequency.
        assert!((t[0] - 2f32.sin()).abs() < 1e-6 && (t[1] - 2f32.cos()).abs() < 1e-6);
        assert!((t[2] - (2.0f32 / 100.0).sin()).abs() < 1e-6);
    }

    #[test]
    fn rows_follow_the_three_halvings() {
        let c = FastConformerConfig::from_json(
            r#"{"model_type":"parakeet_ctc","vocab_size":40,"pad_token_id":39,
                "encoder_config":{"hidden_size":48,"num_attention_heads":4,"num_mel_bins":80,
                "subsampling_factor":8,"subsampling_conv_channels":16}}"#,
        )
        .unwrap();
        assert_eq!((c.rows(250), c.rows(130), c.rows(1)), (32, 17, 1));
        assert_eq!(c.bands(), 10);
        assert_eq!(c.blank, 39);
    }
}
