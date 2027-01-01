//! How Gemma 4's E2B and E4B (and EmbeddingGemma 2) hear: a conformer after
//! Google's Universal Speech Model over log-mel frames of 10 ms. Two
//! convolutions make a row of every four frames; each layer then has half a
//! feed-forward, attention to the last dozen rows with relative positions and
//! capped scores, a convolution over the last five rows, and the other half.

use attunellm_core::{Activation, Backend, Conv2d, Precision, RelPosAttention, WeightSource};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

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
    pub eps: f32,
}

impl EarShape {
    /// From `audio_config`; None for one of another kind.
    pub fn from_json(a: &Value) -> Result<Option<Self>, ModelError> {
        if a["model_type"] != "gemma4_audio" {
            return Ok(None);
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
        };
        let fits = shape.hidden_size.is_multiple_of(shape.heads) && back > 0 && shape.kernel > 0;
        if !fits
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

    fn head_dim(&self) -> usize {
        self.hidden_size / self.heads
    }

    /// Mel bins left after each convolution.
    fn columns(&self) -> [usize; 2] {
        let first = self.bins.div_ceil(STEP);
        [first, first.div_ceil(STEP)]
    }

    /// Rows of `frames` frames.
    pub fn rows(&self, frames: usize) -> usize {
        frames.div_ceil(STEP).div_ceil(STEP)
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
    /// [out][d] and [out].
    pub output: (Vec<f32>, Vec<f32>),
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
            tensor(source, registry, &format!("{prefix}{name}"), shape)
        };
        let d = e.hidden_size;
        let stem = |i: usize, from: usize, to: usize| {
            let name = format!("subsample_conv_projection.layer{i}");
            let w = get(&format!("{name}.conv.weight"), &[to, from, TAPS, TAPS])?;
            let norm = get(&format!("{name}.norm.weight"), &[to])?;
            Ok::<_, ModelError>((channels_last(&w, from), norm))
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
            output: (
                get("output_proj.weight", &[e.out, d])?,
                get("output_proj.bias", &[e.out])?,
            ),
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
            + self.output.0.len()
            + self.convs.iter().map(|c| c.0.len()).sum::<usize>()
    }
}

/// A convolution's weights, [out][in][taps][taps] in the file, with the
/// channels last: [out][taps][taps][in].
fn channels_last(w: &[f32], from: usize) -> Vec<f32> {
    let taps = TAPS * TAPS;
    w.chunks_exact(from * taps)
        .flat_map(|filter| {
            let value = |i: usize| filter[i % from * taps + i / from];
            (0..filter.len()).map(value).collect::<Vec<f32>>()
        })
        .collect()
}

fn load_layer(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    prefix: &str,
    e: &EarShape,
    i: usize,
) -> Result<EarLayer<Vec<f32>>, ModelError> {
    let p = format!("{prefix}layers.{i}");
    let d = e.hidden_size;
    let norm = |name: &str| tensor(source, registry, &format!("{p}.{name}.weight"), &[d]);
    let matrix =
        |name: &str, shape| bounded(source, registry, &format!("{p}.{name}"), shape, e.clipped);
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
    let per_dim = format!("{p}.self_attn.per_dim_scale");
    let per_dim = tensor(source, registry, &per_dim, &[e.head_dim()])?;
    let ln2 = std::f32::consts::LN_2;
    let queries = per_dim.iter().map(|&s| softplus(s) / ln2);
    let queries: Vec<f32> = queries.collect::<Vec<f32>>().repeat(e.heads);
    let keys = softplus(1.0) / ln2;
    let qkv_scale = [queries, vec![keys; d], vec![1.0; d]].concat();
    let name = format!("{p}.self_attn.relative_k_proj.weight");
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
    let name = format!("{p}.lconv1d.depthwise_conv1d.weight");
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
    output: (B::Buffer, B::Buffer),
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
            output: (b.upload_as(&w.output.0, wd)?, b.upload(&w.output.1)?),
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
            shape,
        })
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
                pad: 1,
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
    /// `out` values for each four frames, in `out`. Returns how many.
    pub fn hear(
        &mut self,
        b: &B,
        features: &[f32],
        out: &mut B::Buffer,
    ) -> Result<usize, ModelError> {
        let rows = self.shape.rows(features.len() / self.shape.bins);
        if rows == 0 || rows > self.rows {
            return Err(ModelError::Batch(format!(
                "a clip of {rows} rows, between 1 and {} allowed",
                self.rows
            )));
        }
        self.stem(b, features, rows)?;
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
        b.matmul(&self.output.0, h, rows, d, out)?;
        b.bias_add(out, &self.output.1, rows)?;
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
