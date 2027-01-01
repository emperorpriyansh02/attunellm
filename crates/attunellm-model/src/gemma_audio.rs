//! How Gemma 4's E2B and E4B (and EmbeddingGemma 2), and Gemma 3n before them,
//! hear: a conformer after Google's Universal Speech Model over log-mel frames
//! of 10 ms. Two convolutions make a row of every four frames; each layer then
//! has half a feed-forward, attention to the last dozen rows with relative
//! positions and capped scores, a convolution over the last five rows, and the
//! other half. Gemma 3n norms what the convolutions make by all that came
//! before it, and keeps every fourth row at the end.

use attunellm_core::{Activation, Backend, Conv2d, Precision, RelPosAttention, WeightSource};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::conv2d::{UNFOLDED, Unfold, channels_last, slices};
use crate::error::ModelError;
use crate::gemma4_sight::{Bounded, Bounds, bounded, same_input};
use crate::weights::tensor;

/// Taps of the first convolutions, both ways, and how far they step.
const TAPS: usize = 3;
const STEP: usize = 2;
/// Rows the convolutions make at a time.
const SLICE: usize = 32;
/// The eps of norms that are given none.
const EPS: f32 = 1e-6;

/// The tower's shape.
#[derive(Clone, Debug, PartialEq)]
pub struct EarShape {
    pub hidden_size: usize,
    pub layers: usize,
    pub heads: usize,
    /// Mel bins of a frame.
    pub bins: usize,
    /// Channels after each of the two first convolutions.
    pub channels: [usize; 2],
    /// Rows attention sees: a row itself and those before it.
    pub sees: usize,
    /// Rows the table of positions goes back.
    pub back: usize,
    pub cap: f32,
    /// What half a feed-forward counts for.
    pub residual: f32,
    /// Rows a layer's convolution reads.
    pub kernel: usize,
    /// The width of what comes out.
    pub out: usize,
    pub clipped: bool,
    /// Of the norms, and of those after the first convolutions.
    pub eps: f32,
    pub stem_eps: f32,
    /// Of Gemma 3n: a norm over all rows so far after the first convolutions,
    /// and no matrix at the end.
    pub older: bool,
    /// The rows from one that is kept at the end to the next.
    pub keep: usize,
}

/// Gemma 3n's names of a layer's parts for Gemma 4's.
const OLDER: [(&str, &str); 13] = [
    ("layers.", "conformer."),
    ("feed_forward1", "ffw_layer_start"),
    ("feed_forward2", "ffw_layer_end"),
    ("norm_pre_attn", "attention.pre_attn_norm"),
    ("norm_post_attn", "attention.post_norm"),
    ("self_attn.post", "attention.post"),
    (
        "self_attn.relative_k_proj",
        "attention.attn.relative_position_embedding.pos_proj",
    ),
    ("self_attn", "attention.attn"),
    ("norm_out", "norm"),
    ("projection.layer0", "projection.conv_0"),
    ("projection.layer1", "projection.conv_1"),
    (".linear.", "."),
    ("input_proj.", "input_proj_linear."),
];

impl EarShape {
    /// From `audio_config`; None for one of another kind.
    pub fn from_json(a: &Value) -> Result<Option<Self>, ModelError> {
        match a["model_type"].as_str() {
            Some("gemma4_audio") => {}
            Some("gemma3n_audio") => return Self::older(a).map(Some),
            _ => return Ok(None),
        }
        let get = |key: &str, default: usize| a[key].as_u64().map_or(default, |n| n as usize);
        let real = |key: &str, default: f64| a[key].as_f64().unwrap_or(default) as f32;
        let channel = |i: usize, default: usize| {
            let n = a["subsampling_conv_channels"][i].as_u64();
            n.map_or(default, |n| n as usize)
        };
        let back = get("attention_context_left", 13).saturating_sub(1);
        let shape = Self {
            hidden_size: get("hidden_size", 1024),
            layers: get("num_hidden_layers", 12),
            heads: get("num_attention_heads", 8).max(1),
            bins: 128,
            channels: [channel(0, 128), channel(1, 32)],
            sees: back,
            back,
            cap: real("attention_logit_cap", 50.0),
            residual: real("residual_weight", 0.5),
            kernel: get("conv_kernel_size", 5),
            out: get("output_proj_dims", 1536),
            clipped: a["use_clipped_linears"] != false,
            eps: real("rms_norm_eps", 1e-6),
            stem_eps: real("rms_norm_eps", 1e-6),
            older: false,
            keep: 1,
        };
        if !shape.fits()
            || get("attention_context_right", 0) != 0
            || !matches!(a["hidden_act"].as_str(), None | Some("silu"))
        {
            return Err(ModelError::Unsupported(format!("an audio tower of {a}")));
        }
        // Scores go by the chunk in transformers, whose table of positions is
        // half as long as a chunk and its past.
        let chunk = get("attention_chunk_size", 12);
        if (chunk + back) / 2 < back.saturating_sub(1) {
            return Err(ModelError::Unsupported(format!(
                "{back} rows back in chunks of {chunk}"
            )));
        }
        Ok(Some(shape))
    }

    fn fits(&self) -> bool {
        self.hidden_size.is_multiple_of(self.heads) && self.back > 0 && self.kernel > 0
    }

    /// Gemma 3n's.
    fn older(a: &Value) -> Result<Self, ModelError> {
        let get = |key: &str, default: usize| a[key].as_u64().map_or(default, |n| n as usize);
        let real = |key: &str, default: f64| a[key].as_f64().unwrap_or(default) as f32;
        let channel = |i: usize, default: usize| {
            let n = a["sscp_conv_channel_size"][i].as_u64();
            n.map_or(default, |n| n as usize)
        };
        let back = get("conf_attention_context_left", 13).saturating_sub(1);
        let d = get("hidden_size", 1536);
        let shape = Self {
            hidden_size: d,
            layers: get("conf_num_hidden_layers", 12),
            heads: get("conf_num_attention_heads", 8).max(1),
            bins: get("input_feat_size", 128),
            channels: [channel(0, 128), channel(1, 32)],
            // A row sees itself besides, as Gemma 4's does not count.
            sees: back + 1,
            back,
            cap: real("conf_attention_logit_cap", 50.0),
            residual: real("conf_residual_weight", 0.5),
            kernel: get("conf_conv_kernel_size", 5),
            out: d,
            clipped: false,
            eps: real("rms_norm_eps", 1e-6),
            stem_eps: real("sscp_conv_group_norm_eps", 1e-3),
            older: true,
            keep: get("conf_reduction_factor", 4).max(1),
        };
        let usual = |key: &str, n: usize| {
            let all = a[key]
                .as_array()
                .into_iter()
                .flatten()
                .flat_map(Value::as_array);
            all.flatten().all(|v| v.as_u64() == Some(n as u64))
        };
        if !shape.fits()
            || get("conf_attention_context_right", 0) != 0
            || !usual("sscp_conv_kernel_size", TAPS)
            || !usual("sscp_conv_stride_size", STEP)
        {
            return Err(ModelError::Unsupported(format!("an audio tower of {a}")));
        }
        Ok(shape)
    }

    /// What the file calls the tensor Gemma 4's calls `name`.
    fn named(&self, name: &str) -> String {
        match self.older {
            true => OLDER
                .iter()
                .fold(name.to_string(), |n, (now, then)| n.replace(now, then)),
            false => name.to_string(),
        }
    }

    fn head_dim(&self) -> usize {
        self.hidden_size / self.heads
    }

    /// Mel bins left after each convolution.
    fn columns(&self) -> [usize; 2] {
        let first = self.bins.div_ceil(STEP);
        [first, first.div_ceil(STEP)]
    }

    /// Rows of `frames` frames within the tower.
    fn inner_rows(&self, frames: usize) -> usize {
        frames.div_ceil(STEP).div_ceil(STEP)
    }

    /// Rows it makes of `frames` frames.
    pub fn rows(&self, frames: usize) -> usize {
        self.inner_rows(frames).div_ceil(self.keep)
    }
}

/// Half a feed-forward: a norm, out to four times the width and back, a norm.
#[derive(Clone, Debug)]
pub struct HalfStep<T> {
    pub before: T,
    pub up: Bounded<T>,
    pub down: Bounded<T>,
    pub after: T,
}

/// A conformer layer.
#[derive(Clone, Debug)]
pub struct EarLayer<T> {
    pub first: HalfStep<T>,
    pub before_attention: T,
    /// Queries, keys and values, [3 · d][d], and the bounds of each.
    pub qkv: T,
    pub qkv_bounds: Option<[Bounds; 3]>,
    /// What each column of them is multiplied by.
    pub qkv_scale: T,
    /// The keys of positions: row `back − r` for `r` rows back, zeros after.
    pub positions: T,
    pub post: Bounded<T>,
    pub after_attention: T,
    pub before_conv: T,
    /// The gated half and its gates, [d][d] each, with the same bounds.
    pub start: Bounded<T>,
    pub gates: T,
    /// [d][2 · kernel − 1]: the taps, then as many zeros less one.
    pub taps: T,
    pub conv_norm: T,
    pub end: Bounded<T>,
    pub second: HalfStep<T>,
    pub last: T,
}

/// The tower's weights on the host.
#[derive(Clone, Debug)]
pub struct EarWeights {
    /// [out][taps · taps · in] of each first convolution, and its norm.
    pub convs: [(Vec<f32>, Vec<f32>); 2],
    /// [d][channels · columns].
    pub input: Vec<f32>,
    pub layers: Vec<EarLayer<Vec<f32>>>,
    /// [out][d] and [out], if there is a matrix at the end.
    pub output: Option<(Vec<f32>, Vec<f32>)>,
}

/// `ln(1 + e^x)`.
fn softplus(x: f32) -> f32 {
    f64::from(x).exp().ln_1p() as f32
}

/// The sines, then the cosines, of `row` at frequencies from 1 to 1e-4.
fn sinusoid(row: usize, d: usize) -> Vec<f32> {
    let n = d / 2;
    let step = 10_000f64.ln() / (n.max(2) - 1) as f64;
    let angle = |i: usize| row as f64 * (-(i as f64) * step).exp();
    let sines = (0..n).map(|i| angle(i).sin() as f32);
    sines.chain((0..n).map(|i| angle(i).cos() as f32)).collect()
}

impl EarWeights {
    /// Under `prefix` (`model.audio_tower.`).
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        prefix: &str,
        e: &EarShape,
    ) -> Result<Self, ModelError> {
        let get = |name: &str, shape: &[usize]| {
            tensor(
                source,
                registry,
                &format!("{prefix}{}", e.named(name)),
                shape,
            )
        };
        let d = e.hidden_size;
        let stem = |i: usize, from: usize, to: usize| {
            let name = format!("subsample_conv_projection.layer{i}");
            let w = get(&format!("{name}.conv.weight"), &[to, from, TAPS, TAPS])?;
            let norm = get(&format!("{name}.norm.weight"), &[to])?;
            Ok::<_, ModelError>((channels_last(&w, from, TAPS), norm))
        };
        let [a, b] = e.channels;
        let layers = (0..e.layers).map(|i| load_layer(source, registry, prefix, e, i));
        Ok(Self {
            convs: [stem(0, 1, a)?, stem(1, a, b)?],
            input: get(
                "subsample_conv_projection.input_proj_linear.weight",
                &[d, b * e.columns()[1]],
            )?,
            layers: layers.collect::<Result<_, _>>()?,
            output: match e.older {
                true => None,
                false => Some((
                    get("output_proj.weight", &[e.out, d])?,
                    get("output_proj.bias", &[e.out])?,
                )),
            },
        })
    }

    /// How many values they are.
    pub fn values(&self) -> usize {
        let layer = |l: &EarLayer<Vec<f32>>| {
            let steps = [&l.first, &l.second].map(|s| s.up.w.len() + s.down.w.len());
            let conv = l.start.w.len() + l.gates.len() + l.end.w.len();
            steps.iter().sum::<usize>() + l.qkv.len() + l.post.w.len() + conv
        };
        self.layers.iter().map(layer).sum::<usize>()
            + self.input.len()
            + self.output.as_ref().map_or(0, |o| o.0.len())
            + self.convs.iter().map(|c| c.0.len()).sum::<usize>()
    }
}

fn load_layer(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    prefix: &str,
    e: &EarShape,
    i: usize,
) -> Result<EarLayer<Vec<f32>>, ModelError> {
    let d = e.hidden_size;
    let named = |name: &str| format!("{prefix}{}", e.named(&format!("layers.{i}.{name}")));
    let p = named("");
    let norm = |name: &str| tensor(source, registry, &named(&format!("{name}.weight")), &[d]);
    let matrix = |name: &str, shape: [usize; 2]| match e.older {
        true => Ok::<_, ModelError>(Bounded {
            w: tensor(source, registry, &named(&format!("{name}.weight")), &shape)?,
            bounds: None,
        }),
        false => bounded(source, registry, &named(name), shape, e.clipped),
    };
    let half = |name: &str| {
        Ok::<_, ModelError>(HalfStep {
            before: norm(&format!("{name}.pre_layer_norm"))?,
            up: matrix(&format!("{name}.ffw_layer_1"), [4 * d, d])?,
            down: matrix(&format!("{name}.ffw_layer_2"), [d, 4 * d])?,
            after: norm(&format!("{name}.post_layer_norm"))?,
        })
    };
    let [q, k, v] =
        ["q_proj", "k_proj", "v_proj"].map(|n| matrix(&format!("self_attn.{n}"), [d, d]));
    let (q, k, v) = (q?, k?, v?);
    same_input(&p, &[&q, &k, &v])?;
    let qkv_bounds = match (q.bounds, k.bounds, v.bounds) {
        (Some(q), Some(k), Some(v)) => Some([q, k, v]),
        _ => None,
    };
    // The kernel divides by √head_dim, which these queries do already.
    let per_dim = named("self_attn.per_dim_scale");
    let per_dim = tensor(source, registry, &per_dim, &[e.head_dim()])?;
    let ln2 = std::f32::consts::LN_2;
    let queries = per_dim.iter().map(|&s| softplus(s) / ln2);
    let queries: Vec<f32> = queries.collect::<Vec<f32>>().repeat(e.heads);
    let keys = if e.older { 1.0 } else { softplus(1.0) / ln2 };
    let qkv_scale = [queries, vec![keys; d], vec![1.0; d]].concat();
    let name = named("self_attn.relative_k_proj.weight");
    let w = tensor(source, registry, &name, &[d, d])?;
    let mut positions = vec![0.0; (2 * e.back + 1) * d];
    for (back, row) in (0..=e.back).rev().zip(positions.chunks_exact_mut(d)) {
        let sines = sinusoid(back, d);
        for (to, w) in row.iter_mut().zip(w.chunks_exact(d)) {
            *to = w.iter().zip(&sines).map(|(w, s)| w * s).sum();
        }
    }
    let start = matrix("lconv1d.linear_start", [2 * d, d])?;
    let (gated, gates) = start.w.split_at(d * d);
    let name = named("lconv1d.depthwise_conv1d.weight");
    let conv = tensor(source, registry, &name, &[d, 1, e.kernel])?;
    let taps = conv.chunks_exact(e.kernel).flat_map(|w| {
        let after = vec![0.0; e.kernel - 1];
        [w, &after].concat()
    });
    Ok(EarLayer {
        first: half("feed_forward1")?,
        before_attention: norm("norm_pre_attn")?,
        qkv: [q.w, k.w, v.w].concat(),
        qkv_bounds,
        qkv_scale,
        positions,
        post: matrix("self_attn.post", [d, d])?,
        after_attention: norm("norm_post_attn")?,
        before_conv: norm("lconv1d.pre_layer_norm")?,
        gates: gates.to_vec(),
        start: Bounded {
            w: gated.to_vec(),
            bounds: start.bounds,
        },
        taps: taps.collect(),
        conv_norm: norm("lconv1d.conv_norm")?,
        end: matrix("lconv1d.linear_end", [d, d])?,
        second: half("feed_forward2")?,
        last: norm("norm_out")?,
    })
}

/// The tower on a backend, a clip of up to `rows` rows at a time.
pub struct Ear<B: Backend> {
    shape: EarShape,
    /// Each of the first convolutions: its matrix, its norm, and zeros for the
    /// norm's bias.
    convs: [[B::Buffer; 3]; 2],
    input: B::Buffer,
    layers: Vec<EarLayer<B::Buffer>>,
    output: Option<(B::Buffer, B::Buffer)>,
    rows: usize,
    zeros: B::Buffer,
    /// Frames of a slice, and what each convolution reads and makes of them.
    frames: B::Buffer,
    unfolded: [B::Buffer; 2],
    made: [B::Buffer; 2],
    normed: B::Buffer,
    h: B::Buffer,
    x: B::Buffer,
    y: B::Buffer,
    wide: B::Buffer,
    qkv: B::Buffer,
    gates: B::Buffer,
    near: B::Indices,
    clip: B::Indices,
    /// Where a norm looks back.
    back: Option<LooksBack<B>>,
    /// The rows that are kept.
    kept: B::Indices,
}

/// Room for the first convolutions of a clip whose norms look back.
struct LooksBack<B: Backend> {
    unfold: Unfold<B>,
    /// What one makes of a slice.
    made: B::Buffer,
    /// A whole clip's frames, and what each makes of them.
    clip: [B::Buffer; 3],
    stats: B::Buffer,
}

/// The convolutions of a norm that looks back: zeros after the last frame
/// only, and on both sides of the mel bins.
fn back_convs(e: &EarShape, frames: usize) -> [Conv2d; 2] {
    let conv = |rows, cols, channels| Conv2d {
        rows,
        cols,
        channels,
        kernel: TAPS,
        stride: STEP,
        pad: [[0, TAPS - 1], [1, 1]],
    };
    let first = conv(frames, e.bins, 1);
    [
        first,
        conv(frames.div_ceil(STEP), e.columns()[0], e.channels[0]),
    ]
}

impl<B: Backend> Ear<B> {
    /// For clips of up to `rows` rows.
    pub fn new(
        b: &B,
        shape: EarShape,
        w: &EarWeights,
        rows: usize,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let e = &shape;
        let d = e.hidden_size;
        let wd = precision.weights;
        let matrix = |m: &Bounded<Vec<f32>>| {
            Ok::<_, ModelError>(Bounded {
                w: b.upload_as(&m.w, wd)?,
                bounds: m.bounds,
            })
        };
        let half = |s: &HalfStep<Vec<f32>>| {
            Ok::<_, ModelError>(HalfStep {
                before: b.upload(&s.before)?,
                up: matrix(&s.up)?,
                down: matrix(&s.down)?,
                after: b.upload(&s.after)?,
            })
        };
        let layer = |l: &EarLayer<Vec<f32>>| {
            Ok::<_, ModelError>(EarLayer {
                first: half(&l.first)?,
                before_attention: b.upload(&l.before_attention)?,
                qkv: b.upload_as(&l.qkv, wd)?,
                qkv_bounds: l.qkv_bounds,
                qkv_scale: b.upload(&l.qkv_scale)?,
                positions: b.upload(&l.positions)?,
                post: matrix(&l.post)?,
                after_attention: b.upload(&l.after_attention)?,
                before_conv: b.upload(&l.before_conv)?,
                start: matrix(&l.start)?,
                gates: b.upload_as(&l.gates, wd)?,
                taps: b.upload(&l.taps)?,
                conv_norm: b.upload(&l.conv_norm)?,
                end: matrix(&l.end)?,
                second: half(&l.second)?,
                last: b.upload(&l.last)?,
            })
        };
        let ([c0, c1], [f0, f1]) = (e.channels, e.columns());
        let back = match e.older {
            true => {
                let frames = rows * STEP * STEP;
                let convs = back_convs(e, frames);
                let most = |c: Conv2d, channels: usize| {
                    let cols = c.out_shape().map_or(0, |o| o.1);
                    let rows = slices(c, UNFOLDED).iter().map(|s| s.rows).max();
                    rows.unwrap_or(0) * cols * channels
                };
                Some(LooksBack {
                    unfold: Unfold::new(b, convs)?,
                    made: b.alloc(most(convs[0], c0).max(most(convs[1], c1)))?,
                    clip: [
                        b.alloc(frames * e.bins)?,
                        b.alloc(frames / STEP * f0 * c0)?,
                        b.alloc(rows * f1 * c1)?,
                    ],
                    stats: b.alloc(2 * (frames / STEP).max(rows))?,
                })
            }
            false => None,
        };
        // A slice has a row before its own.
        let (r1, r0) = (SLICE + 1, STEP * (SLICE + 1));
        let conv = |(w, norm): &(Vec<f32>, Vec<f32>)| {
            Ok::<_, ModelError>([
                b.upload_as(w, wd)?,
                b.upload(norm)?,
                b.upload(&vec![0.0; norm.len()])?,
            ])
        };
        Ok(Self {
            convs: [conv(&w.convs[0])?, conv(&w.convs[1])?],
            input: b.upload_as(&w.input, wd)?,
            layers: w.layers.iter().map(layer).collect::<Result<_, _>>()?,
            output: match &w.output {
                Some((w, bias)) => Some((b.upload_as(w, wd)?, b.upload(bias)?)),
                None => None,
            },
            rows,
            zeros: b.upload(&vec![0.0; d])?,
            frames: b.alloc(STEP * r0 * e.bins)?,
            unfolded: [
                b.alloc(r0 * f0 * TAPS * TAPS)?,
                b.alloc(r1 * f1 * TAPS * TAPS * c0)?,
            ],
            made: [b.alloc(r0 * f0 * c0)?, b.alloc(r1 * f1 * c1)?],
            normed: b.alloc((r0 * f0 * c0).max(r1 * f1 * c1))?,
            h: b.alloc((rows + r1) * d)?,
            x: b.alloc((rows + r1) * d)?,
            y: b.alloc(rows * d)?,
            wide: b.alloc(rows * 4 * d)?,
            qkv: b.alloc(rows * 3 * d)?,
            gates: b.alloc(rows * d)?,
            near: b.alloc_indices(2 * rows)?,
            clip: b.alloc_indices(2 * rows)?,
            kept: b.alloc_indices(rows)?,
            back,
            shape,
        })
    }

    /// The same where a norm looks back: each convolution over the whole clip,
    /// some rows at a time, then its norm.
    fn stem_back(&mut self, b: &B, features: &[f32]) -> Result<(), ModelError> {
        let e = &self.shape;
        let Some(t) = &mut self.back else {
            return Err(ModelError::Config("a stem of another kind".to_string()));
        };
        let convs = back_convs(e, features.len() / e.bins);
        b.write(features, &mut t.clip[0])?;
        let mut shape = (0, 0);
        for (i, (conv, [w, norm, _])) in convs.into_iter().zip(&self.convs).enumerate() {
            let channels = e.channels[i];
            let (rows, cols) = conv.out_shape().unwrap_or((0, 0));
            shape = (rows, cols * channels);
            let [before, out] = &mut t.clip[i..=i + 1] else {
                break;
            };
            for s in slices(conv, UNFOLDED) {
                let n = s.rows * cols;
                let read = t.unfold.run(b, before, &s)?;
                b.matmul(w, read, n, s.conv.width(), &mut t.made)?;
                b.copy(&t.made, 0, out, s.first * shape.1, n * channels)?;
            }
            b.cumulative_norm(out, norm, rows, shape.1, e.stem_eps, &mut t.stats)?;
            b.activate(out, rows * shape.1, Activation::Relu)?;
        }
        b.matmul(&self.input, &t.clip[2], shape.0, shape.1, &mut self.h)?;
        Ok(())
    }

    /// The convolutions, over `frames` of mel bins: `rows` rows in `h`.
    fn stem(&mut self, b: &B, features: &[f32], rows: usize) -> Result<(), ModelError> {
        let e = &self.shape;
        let (d, bins) = (e.hidden_size, e.bins);
        let ([c0, c1], [f0, f1]) = (e.channels, e.columns());
        let frames = features.len() / bins;
        for first in (0..rows).step_by(SLICE) {
            let n = SLICE.min(rows - first);
            // The first row of a slice lacks what came before it: one more.
            let lead = usize::from(first > 0);
            let from = STEP * STEP * (first - lead);
            let to = frames.min(STEP * STEP * (first + n));
            b.write(&features[from * bins..to * bins], &mut self.frames)?;
            let conv = |rows, cols, channels| Conv2d {
                rows,
                cols,
                channels,
                kernel: TAPS,
                stride: STEP,
                pad: [[1, 1]; 2],
            };
            let (r0, r1) = ((to - from).div_ceil(STEP), n + lead);
            let taps = TAPS * TAPS;
            let [u0, u1] = &mut self.unfolded;
            let [m0, m1] = &mut self.made;
            let normed = &mut self.normed;
            let [w, norm, none] = &self.convs[0];
            b.im2col_2d(&self.frames, conv(to - from, bins, 1), 1, u0)?;
            b.matmul(w, u0, r0 * f0, taps, m0)?;
            b.layer_norm(m0, norm, none, e.eps, r0 * f0, normed)?;
            b.activate(normed, r0 * f0 * c0, Activation::Relu)?;
            let [w, norm, none] = &self.convs[1];
            b.im2col_2d(normed, conv(r0, f0, c0), 1, u1)?;
            b.matmul(w, u1, r1 * f1, taps * c0, m1)?;
            b.layer_norm(m1, norm, none, e.eps, r1 * f1, normed)?;
            b.activate(normed, r1 * f1 * c1, Activation::Relu)?;
            b.matmul(&self.input, &self.normed, r1, f1 * c1, &mut self.x)?;
            b.copy(&self.x, lead * d, &mut self.h, first * d, n * d)?;
        }
        Ok(())
    }

    /// What the tower makes of a clip's `features` (mel frames): a row of
    /// `out` values for each four frames (of those, for each `keep`), in
    /// `out`. Returns how many.
    pub fn hear(
        &mut self,
        b: &B,
        features: &[f32],
        out: &mut B::Buffer,
    ) -> Result<usize, ModelError> {
        let rows = self.shape.inner_rows(features.len() / self.shape.bins);
        if rows == 0 || rows > self.rows {
            return Err(ModelError::Batch(format!(
                "a clip of {rows} rows, between 1 and {} allowed",
                self.rows
            )));
        }
        match self.back {
            Some(_) => self.stem_back(b, features)?,
            None => self.stem(b, features, rows)?,
        }
        let e = &self.shape;
        let d = e.hidden_size;
        let near = (0..rows).flat_map(|i| [(i + 1).saturating_sub(e.sees) as u32, i as u32 + 1]);
        let near: Vec<u32> = near.collect();
        b.write_indices(&near, rows as u32 + 1, &mut self.near)?;
        let whole: Vec<u32> = (0..rows).flat_map(|_| [0, rows as u32]).collect();
        b.write_indices(&whole, rows as u32 + 1, &mut self.clip)?;
        let shape = RelPosAttention {
            rows,
            heads: e.heads,
            head_dim: e.head_dim(),
            positions: 2 * e.back + 1,
            cap: e.cap,
        };
        let (h, x, y) = (&mut self.h, &mut self.x, &mut self.y);
        for l in &self.layers {
            half_step(b, &l.first, e, rows, h, x, &mut self.wide, y)?;
            b.rms_norm(h, &l.before_attention, EPS, rows, x)?;
            if let Some([q, ..]) = l.qkv_bounds {
                b.clamp(x, rows, d, 0..d, q.input)?;
            }
            b.matmul(&l.qkv, x, rows, d, &mut self.qkv)?;
            for (i, bounds) in l.qkv_bounds.iter().flatten().enumerate() {
                let cols = i * d..(i + 1) * d;
                b.clamp(&mut self.qkv, rows, 3 * d, cols, bounds.output)?;
            }
            b.scale_columns(&mut self.qkv, &l.qkv_scale, rows)?;
            let none = &self.zeros;
            b.rel_pos_attention(&self.qkv, &l.positions, none, none, shape, &self.near, x)?;
            l.post.run(b, x, rows, [d, d], y)?;
            b.rms_norm(y, &l.after_attention, EPS, rows, x)?;
            b.add_in_place(h, x, rows * d)?;

            b.rms_norm(h, &l.before_conv, e.eps, rows, x)?;
            l.start.run(b, x, rows, [d, d], y)?;
            b.matmul(&l.gates, x, rows, d, &mut self.gates)?;
            if let Some(bounds) = l.start.bounds {
                b.clamp(&mut self.gates, rows, d, 0..d, bounds.output)?;
            }
            b.sigmoid_mul(y, &self.gates, rows * d)?;
            let taps = 2 * e.kernel - 1;
            b.depthwise_conv1d(y, &l.taps, none, rows, d, taps, &self.clip, x)?;
            b.rms_norm(x, &l.conv_norm, e.eps, rows, y)?;
            b.activate(y, rows * d, Activation::Silu)?;
            l.end.run(b, y, rows, [d, d], x)?;
            b.add_in_place(h, x, rows * d)?;

            half_step(b, &l.second, e, rows, h, x, &mut self.wide, y)?;
            b.rms_norm(h, &l.last, EPS, rows, x)?;
            std::mem::swap(h, x);
        }
        let Some((w, bias)) = &self.output else {
            let kept: Vec<u32> = (0..rows as u32).step_by(e.keep).collect();
            b.write_indices(&kept, rows as u32, &mut self.kept)?;
            b.gather_rows(h, d, &self.kept, out)?;
            return Ok(kept.len());
        };
        b.matmul(w, h, rows, d, out)?;
        b.bias_add(out, bias, rows)?;
        Ok(rows)
    }
}

/// Half a feed-forward, added to `h`.
#[allow(clippy::too_many_arguments)]
fn half_step<B: Backend>(
    b: &B,
    s: &HalfStep<B::Buffer>,
    e: &EarShape,
    rows: usize,
    h: &mut B::Buffer,
    x: &mut B::Buffer,
    wide: &mut B::Buffer,
    y: &mut B::Buffer,
) -> Result<(), ModelError> {
    let d = e.hidden_size;
    b.rms_norm(h, &s.before, EPS, rows, x)?;
    s.up.run(b, x, rows, [d, 4 * d], wide)?;
    b.activate(wide, rows * 4 * d, Activation::Silu)?;
    s.down.run(b, wide, rows, [4 * d, d], y)?;
    b.rms_norm(y, &s.after, EPS, rows, x)?;
    b.scale(x, rows * d, e.residual)?;
    b.add_in_place(h, x, rows * d)?;
    Ok(())
}
