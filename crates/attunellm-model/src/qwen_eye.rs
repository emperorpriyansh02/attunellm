//! The eyes of Qwen: that of Qwen3-VL, 3.5, 3.6 and 3.8 (`Qwen3VLVisionModel`),
//! and the one before, of Qwen2.5-VL. Both cut a picture of any shape into
//! patches, turn queries and keys by a patch's line and column, and make a
//! token of every square of 2 × 2 patches.
//!
//! | | Qwen3-VL and later | Qwen2.5-VL |
//! |---|---|---|
//! | place | a learned table too, stretched to the picture | rotary alone |
//! | layers | LayerNorm, GELU | RMSNorm, SwiGLU |
//! | a patch sees | the whole picture | its window of 8 × 8, the whole in a few layers |
//!
//! Qwen3-VL also gives what its eye has after some of its layers to the first
//! layers of the decoder (deepstack): `MediaTower::deep`.

use attunellm_core::{AttentionKernel, Backend, Piece, PieceKind, Precision, WeightSource};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::audio_encoder::LayerBuffers;
use crate::error::ModelError;
use crate::media::{MediaTower, Sees};
use crate::pixtral::CHANNELS;
use crate::siglip::{by_squares, encoder_attention};
use crate::weights::{has_tensor, tensor};

/// Every norm's.
const EPS: f32 = 1e-6;
/// Rotary's base.
const THETA: f32 = 10_000.0;
/// The most patches of a picture, whatever the model's settings allow: two
/// million pixels at 16 a side, 2,048 tokens. A larger one is made smaller.
pub const MOST_PATCHES: usize = 8192;
/// Rows of a feed-forward at a time.
const PART: usize = 1024;

/// The shape of a Qwen's eye (its `config.json`'s `vision_config`).
#[derive(Clone, Debug, PartialEq)]
pub struct QwenEyeConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub patch: usize,
    /// Patches on the side of a token's square.
    pub pool: usize,
    /// The decoder's width.
    pub out: usize,
    /// The side of the table of places.
    pub table: Option<usize>,
    /// The layers after which the decoder gets what the eye has.
    pub deep: Vec<usize>,
    /// Squares on a window's side, and the layers without windows.
    pub windows: Option<(usize, Vec<usize>)>,
}

impl QwenEyeConfig {
    /// None for a model without one.
    pub fn from_json(text: &str) -> Result<Option<Self>, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        let c = &v["vision_config"];
        let old = match v["model_type"].as_str() {
            Some("qwen3_vl" | "qwen3_vl_moe" | "qwen3_5" | "qwen3_5_moe") => false,
            Some("qwen2_5_vl") => true,
            _ => return Ok(None),
        };
        if !c.is_object() {
            return Ok(None);
        }
        let get = |key: &str| {
            let n = c[key].as_u64().filter(|&n| n > 0).map(|n| n as usize);
            n.ok_or_else(|| ModelError::Config(format!("vision_config has no `{key}`")))
        };
        let act =
            c["hidden_act"]
                .as_str()
                .unwrap_or(if old { "silu" } else { "gelu_pytorch_tanh" });
        let wanted = if old { "silu" } else { "gelu_pytorch_tanh" };
        if act != wanted {
            return Err(ModelError::Unsupported(format!("a Qwen eye with `{act}`")));
        }
        let all = |key: &str| -> Vec<usize> {
            let list = c[key].as_array().into_iter().flatten();
            list.filter_map(|v| v.as_u64().map(|n| n as usize))
                .collect()
        };
        let (patch, pool) = (get("patch_size")?, get("spatial_merge_size")?);
        let config = Self {
            hidden: get("hidden_size")?,
            layers: get("depth")?,
            heads: get("num_heads")?,
            intermediate: get("intermediate_size")?,
            patch,
            pool,
            out: get("out_hidden_size")?,
            table: match old {
                true => None,
                false => Some(get("num_position_embeddings")?.isqrt()),
            },
            deep: if old {
                Vec::new()
            } else {
                all("deepstack_visual_indexes")
            },
            windows: match old {
                true => Some((
                    (get("window_size")? / patch / pool).max(1),
                    all("fullatt_block_indexes"),
                )),
                false => None,
            },
        };
        let dim = config.head_dim();
        if dim * config.heads != config.hidden || dim == 0 || !dim.is_multiple_of(4) {
            return Err(ModelError::Config(format!(
                "{} heads of {dim} values cannot turn about two axes",
                config.heads
            )));
        }
        Ok(Some(config))
    }

    fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }

    fn patch_values(&self) -> usize {
        CHANNELS * self.patch * self.patch
    }

    /// A place's angles: half a head's pairs by the line, half by the column.
    fn angles(&self, down: usize, across: usize, all: &mut Vec<f32>) {
        let quarter = self.head_dim() / 4;
        let rate = |i: usize| THETA.powf(-(i as f32) / quarter as f32);
        for at in [down, across] {
            all.extend((0..quarter).map(|i| at as f32 * rate(i)));
        }
    }

    /// The order of the squares of a picture of `wide` × `high` of them, window
    /// by window, and how many each window has.
    fn by_windows(side: usize, wide: usize, high: usize) -> (Vec<usize>, Vec<usize>) {
        let (mut order, mut sizes) = (Vec::with_capacity(wide * high), Vec::new());
        for top in (0..high).step_by(side) {
            for left in (0..wide).step_by(side) {
                let before = order.len();
                for y in top..(top + side).min(high) {
                    order.extend((left..(left + side).min(wide)).map(|x| y * wide + x));
                }
                sizes.push(order.len() - before);
            }
        }
        (order, sizes)
    }
}

/// A matrix and its bias (`T`: host vectors or device buffers).
#[derive(Clone, Debug)]
pub struct Biased<T>(pub T, pub Option<T>);

/// A norm's weights and, of a LayerNorm, its biases.
pub type Norm<T> = Biased<T>;

#[derive(Clone, Debug)]
pub struct QwenEyeLayer<T> {
    pub norms: [Norm<T>; 2],
    pub qkv: [Biased<T>; 3],
    pub o: Biased<T>,
    /// What widens a row: the gate's rows and then the other matrix's in the
    /// older eye.
    pub up: Biased<T>,
    pub down: Biased<T>,
}

/// What makes a token of a square's patches.
#[derive(Clone, Debug)]
pub struct Merger<T> {
    pub norm: Norm<T>,
    /// The norm is over the square, and not over each patch.
    pub over_square: bool,
    pub into: Biased<T>,
    pub onto: Biased<T>,
}

#[derive(Clone, Debug)]
pub struct QwenEyeWeights<T = Vec<f32>> {
    /// [hidden][patch values], for patches as `attunellm_image` cuts them.
    pub patch: Biased<T>,
    /// The table of places, which stays on the host.
    pub places: Vec<f32>,
    pub layers: Vec<QwenEyeLayer<T>>,
    pub merger: Merger<T>,
    pub deep: Vec<Merger<T>>,
}

fn prefix(source: &dyn WeightSource) -> Option<&'static str> {
    ["model.visual.", "visual."]
        .into_iter()
        .find(|p| has_tensor(source, &format!("{p}patch_embed.proj.weight")))
}

impl QwenEyeWeights {
    /// Whether `source` has them.
    pub fn there(source: &dyn WeightSource) -> bool {
        prefix(source).is_some()
    }

    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &QwenEyeConfig,
    ) -> Result<Self, ModelError> {
        let p = prefix(source)
            .ok_or_else(|| ModelError::Config("no vision tower in the weights".to_string()))?;
        let get =
            |name: String, shape: &[usize]| tensor(source, registry, &format!("{p}{name}"), shape);
        let both = |name: &str, [outs, ins]: [usize; 2]| {
            Ok::<_, ModelError>(Biased(
                get(format!("{name}.weight"), &[outs, ins])?,
                Some(get(format!("{name}.bias"), &[outs])?),
            ))
        };
        let old = c.windows.is_some();
        let norm = |name: &str, n: usize| {
            let bias = match old {
                true => None,
                false => Some(get(format!("{name}.bias"), &[n])?),
            };
            Ok::<_, ModelError>(Biased(get(format!("{name}.weight"), &[n])?, bias))
        };
        let (d, ffn, side) = (c.hidden, c.intermediate, c.patch);
        // [hidden][colour][frame][line][column]: a picture is two frames alike,
        // so their taps add up; a patch has each pixel's colours together.
        let taps = get(
            "patch_embed.proj.weight".to_string(),
            &[d, CHANNELS, 2, side, side],
        )?;
        let area = side * side;
        let patch = taps.chunks_exact(CHANNELS * 2 * area).flat_map(|f| {
            (0..area).flat_map(move |i| {
                (0..CHANNELS).map(move |k| f[2 * k * area + i] + f[(2 * k + 1) * area + i])
            })
        });
        let patch = Biased(
            patch.collect(),
            match old {
                true => None,
                false => Some(get("patch_embed.proj.bias".to_string(), &[d])?),
            },
        );
        let layer = |i: usize| {
            let at = |name: &str| format!("blocks.{i}.{name}");
            let Biased(w, b) = both(&at("attn.qkv"), [3 * d, d])?;
            let b = b.unwrap_or_default();
            let third = |k: usize| {
                Biased(
                    w[k * d * d..(k + 1) * d * d].to_vec(),
                    Some(b[k * d..(k + 1) * d].to_vec()),
                )
            };
            let up = match old {
                true => {
                    let (gate, more) = (
                        both(&at("mlp.gate_proj"), [ffn, d])?,
                        both(&at("mlp.up_proj"), [ffn, d])?,
                    );
                    let bias = [gate.1.unwrap_or_default(), more.1.unwrap_or_default()];
                    Biased([gate.0, more.0].concat(), Some(bias.concat()))
                }
                false => both(&at("mlp.linear_fc1"), [ffn, d])?,
            };
            let down = if old {
                "mlp.down_proj"
            } else {
                "mlp.linear_fc2"
            };
            Ok::<_, ModelError>(QwenEyeLayer {
                norms: [norm(&at("norm1"), d)?, norm(&at("norm2"), d)?],
                qkv: [third(0), third(1), third(2)],
                o: both(&at("attn.proj"), [d, d])?,
                up,
                down: both(&at(down), [d, ffn])?,
            })
        };
        let wide = c.pool * c.pool * d;
        let merger = |name: &str, over_square: bool| {
            let (first, into, onto) = match old {
                true => ("ln_q", "mlp.0", "mlp.2"),
                false => ("norm", "linear_fc1", "linear_fc2"),
            };
            let over = if over_square { wide } else { d };
            Ok::<_, ModelError>(Merger {
                norm: norm(&format!("{name}.{first}"), over)?,
                over_square,
                into: both(&format!("{name}.{into}"), [wide, wide])?,
                onto: both(&format!("{name}.{onto}"), [c.out, wide])?,
            })
        };
        Ok(Self {
            patch,
            places: match c.table {
                Some(side) => get("pos_embed.weight".to_string(), &[side * side, d])?,
                None => Vec::new(),
            },
            layers: (0..c.layers).map(layer).collect::<Result<_, _>>()?,
            merger: merger("merger", false)?,
            deep: (0..c.deep.len())
                .map(|i| merger(&format!("deepstack_merger_list.{i}"), true))
                .collect::<Result<_, _>>()?,
        })
    }

    /// How many values they are.
    pub fn values(&self) -> usize {
        let of = |b: &Biased<Vec<f32>>| b.0.len() + b.1.as_ref().map_or(0, Vec::len);
        let merger = |m: &Merger<Vec<f32>>| of(&m.norm) + of(&m.into) + of(&m.onto);
        let layer = |l: &QwenEyeLayer<Vec<f32>>| {
            let more = [&l.o, &l.up, &l.down].map(of);
            let parts = l.norms.iter().chain(&l.qkv).map(of).sum::<usize>();
            parts + more.iter().sum::<usize>()
        };
        of(&self.patch)
            + self.places.len()
            + self.layers.iter().map(layer).sum::<usize>()
            + merger(&self.merger)
            + self.deep.iter().map(merger).sum::<usize>()
    }

    fn upload<B: Backend>(
        &self,
        b: &B,
        precision: Precision,
    ) -> Result<QwenEyeWeights<B::Buffer>, ModelError> {
        let matrix = |m: &Biased<Vec<f32>>| {
            Ok::<_, ModelError>(Biased(
                b.upload_as(&m.0, precision.weights)?,
                m.1.as_ref().map(|v| b.upload(v)).transpose()?,
            ))
        };
        let norm = |m: &Norm<Vec<f32>>| {
            let bias = m.1.as_ref().map(|v| b.upload(v)).transpose()?;
            Ok::<_, ModelError>(Biased(b.upload(&m.0)?, bias))
        };
        let merger = |m: &Merger<Vec<f32>>| {
            Ok::<_, ModelError>(Merger {
                norm: norm(&m.norm)?,
                over_square: m.over_square,
                into: matrix(&m.into)?,
                onto: matrix(&m.onto)?,
            })
        };
        let layer = |l: &QwenEyeLayer<Vec<f32>>| {
            Ok::<_, ModelError>(QwenEyeLayer {
                norms: [norm(&l.norms[0])?, norm(&l.norms[1])?],
                qkv: [matrix(&l.qkv[0])?, matrix(&l.qkv[1])?, matrix(&l.qkv[2])?],
                o: matrix(&l.o)?,
                up: matrix(&l.up)?,
                down: matrix(&l.down)?,
            })
        };
        Ok(QwenEyeWeights {
            patch: matrix(&self.patch)?,
            places: self.places.clone(),
            layers: self.layers.iter().map(layer).collect::<Result<_, _>>()?,
            merger: merger(&self.merger)?,
            deep: self.deep.iter().map(merger).collect::<Result<_, _>>()?,
        })
    }
}

/// `out` = each row of `x`, of `from` values, by `w`.
fn through<B: Backend>(
    b: &B,
    w: &Biased<B::Buffer>,
    x: &B::Buffer,
    rows: usize,
    from: usize,
    out: &mut B::Buffer,
) -> Result<(), ModelError> {
    b.matmul(&w.0, x, rows, from, out)?;
    if let Some(bias) = &w.1 {
        b.bias_add(out, bias, rows)?;
    }
    Ok(())
}

fn normed<B: Backend>(
    b: &B,
    w: &Norm<B::Buffer>,
    x: &B::Buffer,
    rows: usize,
    out: &mut B::Buffer,
) -> Result<(), ModelError> {
    match &w.1 {
        Some(bias) => b.layer_norm(x, &w.0, bias, EPS, rows, out)?,
        None => b.rms_norm(x, &w.0, EPS, rows, out)?,
    }
    Ok(())
}

/// A Qwen's eye on a backend, a picture at a time.
pub struct QwenEye<B: Backend> {
    config: QwenEyeConfig,
    w: QwenEyeWeights<B::Buffer>,
    rows: usize,
    features: B::Buffer,
    angles: B::Buffer,
    places: B::Buffer,
    order: B::Indices,
    back: B::Indices,
    k: B::Buffer,
    v: B::Buffer,
    part: [B::Buffer; 4],
    /// A square's patches beside each other, normed and widened.
    square: [B::Buffer; 2],
    made: B::Buffer,
    out: B::Buffer,
    deep: Vec<B::Buffer>,
    buffers: LayerBuffers<B>,
    kernel: AttentionKernel,
    host: Vec<f32>,
}

impl<B: Backend> QwenEye<B> {
    pub fn new(
        b: &B,
        config: QwenEyeConfig,
        w: &QwenEyeWeights,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let c = &config;
        let (rows, d, dim) = (MOST_PATCHES, c.hidden, c.head_dim());
        let squares = c.pool * c.pool;
        let (tokens, part) = (rows / squares, rows.min(PART));
        let (kernel, kv) = encoder_attention(b, c.heads, dim, rows, precision);
        // A picture's windows are whole but along two of its sides.
        let windows = match &c.windows {
            Some((side, _)) => 2 * tokens.div_ceil(side * side) + 2 * tokens.div_ceil(*side),
            None => 1,
        };
        let wide = if c.windows.is_some() { 2 } else { 1 } * c.intermediate;
        Ok(Self {
            w: w.upload(b, precision)?,
            rows,
            features: b.alloc(rows * c.patch_values())?,
            angles: b.alloc(rows * (dim / 2))?,
            places: b.alloc(if c.table.is_some() { rows * d } else { 0 })?,
            order: b.alloc_indices(rows)?,
            back: b.alloc_indices(tokens)?,
            k: b.alloc(rows * d)?,
            v: b.alloc(rows * d)?,
            part: [
                b.alloc(part * d)?,
                b.alloc(part * wide)?,
                b.alloc(part * c.intermediate)?,
                b.alloc(part * d)?,
            ],
            square: [b.alloc(rows * d)?, b.alloc(rows * d)?],
            made: b.alloc(tokens * c.out)?,
            out: b.alloc(tokens * c.out)?,
            deep: (0..c.deep.len())
                .map(|_| b.alloc(tokens * c.out))
                .collect::<Result<_, _>>()?,
            buffers: LayerBuffers::apart_in(b, [rows, windows], d, [c.heads, dim], 1, kv)?,
            kernel,
            host: Vec::new(),
            config,
        })
    }

    /// The table of places stretched to `wide` × `high` patches, row by row:
    /// of every patch the mean of the four entries around its place, by how
    /// near they are, the corners on the corners.
    fn stretch(&mut self, wide: usize, high: usize) {
        let (Some(side), d) = (self.config.table, self.config.hidden) else {
            return;
        };
        let at = |i: usize, n: usize| {
            let x = match n {
                0 | 1 => 0.0,
                n => i as f32 * (side - 1) as f32 / (n - 1) as f32,
            };
            let low = (x as usize).min(side - 1);
            (low, (low + 1).min(side - 1), x - low as f32)
        };
        let table = &self.w.places;
        let row = |y: usize, x: usize| &table[(y * side + x) * d..][..d];
        self.host.clear();
        for y in 0..high {
            let (y0, y1, down) = at(y, high);
            for x in 0..wide {
                let (x0, x1, across) = at(x, wide);
                let four = [
                    (row(y0, x0), (1.0 - down) * (1.0 - across)),
                    (row(y0, x1), (1.0 - down) * across),
                    (row(y1, x0), down * (1.0 - across)),
                    (row(y1, x1), down * across),
                ];
                self.host
                    .extend((0..d).map(|i| four.iter().map(|(v, w)| v[i] * w).sum::<f32>()));
            }
        }
    }

    /// The patches of `features` through the eye, to `out` and `deep`.
    fn see(&mut self, b: &B, wide: usize, high: usize, features: &[f32]) -> Result<(), ModelError> {
        let (rows, d) = (wide * high, self.config.hidden);
        self.stretch(wide, high);
        let c = &self.config;
        let (dim, squares) = (c.head_dim(), c.pool * c.pool);
        let tokens = rows / squares;
        // The patches of a token together, and the tokens of a window.
        let mut order = by_squares(wide, high, c.pool);
        let mut windows = vec![rows];
        let mut back = Vec::new();
        if let Some((side, _)) = &c.windows {
            let (tokens_by, sizes) = QwenEyeConfig::by_windows(*side, wide / c.pool, high / c.pool);
            let of = |t: &usize| order[t * squares..(t + 1) * squares].to_vec();
            order = tokens_by.iter().flat_map(of).collect();
            windows = sizes.iter().map(|n| n * squares).collect();
            back = vec![0u32; tokens];
            for (to, from) in tokens_by.iter().enumerate() {
                back[*from] = to as u32;
            }
        }
        b.write(features, &mut self.features)?;
        let l = &mut self.buffers;
        let values = c.patch_values();
        through(b, &self.w.patch, &self.features, rows, values, &mut l.proj)?;
        if c.table.is_some() {
            b.write(&self.host, &mut self.places)?;
            b.add_in_place(&mut l.proj, &self.places, rows * d)?;
        }
        b.write_indices(&order, rows as u32, &mut self.order)?;
        b.gather_rows(&l.proj, d, &self.order, &mut l.h)?;
        self.host.clear();
        for &i in &order {
            c.angles(i as usize / wide, i as usize % wide, &mut self.host);
        }
        b.write(&self.host, &mut self.angles)?;
        let (mut attn, mut whole) = (l.set_windows(b, &windows, self.kernel)?.1, true);
        if c.windows.is_some() {
            whole = false;
        }
        for (i, w) in self.w.layers.iter().enumerate() {
            if let Some((_, full)) = &c.windows
                && whole != full.contains(&i)
            {
                whole = !whole;
                let all = [rows];
                let now = if whole { &all[..] } else { &windows };
                attn = l.set_windows(b, now, self.kernel)?.1;
            }
            normed(b, &w.norms[0], &l.h, rows, &mut l.xb)?;
            through(b, &w.qkv[0], &l.xb, rows, d, &mut l.q)?;
            through(b, &w.qkv[1], &l.xb, rows, d, &mut self.k)?;
            through(b, &w.qkv[2], &l.xb, rows, d, &mut self.v)?;
            b.rope_by(&mut l.q, c.heads, dim, rows, &self.angles)?;
            b.rope_by(&mut self.k, c.heads, dim, rows, &self.angles)?;
            l.attend_apart(b, &self.k, &self.v, &attn)?;
            through(b, &w.o, &l.att, rows, d, &mut l.proj)?;
            b.add_in_place(&mut l.h, &l.proj, rows * d)?;
            normed(b, &w.norms[1], &l.h, rows, &mut l.xb)?;
            let ffn = c.intermediate;
            let [before, wide, fused, after] = &mut self.part;
            for from in (0..rows).step_by(PART) {
                let n = PART.min(rows - from);
                b.copy(&l.xb, from * d, before, 0, n * d)?;
                through(b, &w.up, before, n, d, wide)?;
                if c.windows.is_some() {
                    b.swiglu(wide, ffn, n, fused)?;
                    through(b, &w.down, fused, n, ffn, after)?;
                } else {
                    b.gelu(wide, n * ffn, true)?;
                    through(b, &w.down, wide, n, ffn, after)?;
                }
                b.copy(after, 0, &mut l.proj, from * d, n * d)?;
            }
            b.add_in_place(&mut l.h, &l.proj, rows * d)?;
            if let Some(k) = c.deep.iter().position(|&at| at == i) {
                let (m, out) = (&self.w.deep[k], &mut self.deep[k]);
                merge(b, m, &l.h, [rows, d, squares], &mut self.square, out)?;
            }
        }
        let (shape, square) = ([rows, d, squares], &mut self.square);
        if back.is_empty() {
            merge(b, &self.w.merger, &l.h, shape, square, &mut self.out)?;
        } else {
            merge(b, &self.w.merger, &l.h, shape, square, &mut self.made)?;
            b.write_indices(&back, tokens as u32, &mut self.back)?;
            b.gather_rows(&self.made, c.out, &self.back, &mut self.out)?;
        }
        Ok(())
    }
}

/// A token of each `squares` rows of `h`, of `rows` of `d` values.
fn merge<B: Backend>(
    b: &B,
    m: &Merger<B::Buffer>,
    h: &B::Buffer,
    [rows, d, squares]: [usize; 3],
    [first, second]: &mut [B::Buffer; 2],
    out: &mut B::Buffer,
) -> Result<(), ModelError> {
    let (tokens, wide) = (rows / squares, squares * d);
    let over = if m.over_square { tokens } else { rows };
    normed(b, &m.norm, h, over, first)?;
    through(b, &m.into, first, tokens, wide, second)?;
    b.gelu(second, tokens * wide, false)?;
    through(b, &m.onto, second, tokens, wide, out)
}

impl<B: Backend> MediaTower<B> for QwenEye<B> {
    fn encode(&mut self, b: &B, piece: &Piece, features: &[f32]) -> Result<&B::Buffer, ModelError> {
        let pool = self.config.pool;
        let PieceKind::Picture { wide, high } = piece.kind else {
            return Err(ModelError::Batch("this model reads no sound".to_string()));
        };
        let good = wide.is_multiple_of(pool)
            && high.is_multiple_of(pool)
            && wide * high == piece.rows
            && (1..=self.rows).contains(&piece.rows)
            && piece.width == self.config.patch_values()
            && piece.tokens == piece.rows / (pool * pool);
        if !good {
            return Err(ModelError::Batch(format!(
                "{piece:?}: pictures of at most {} patches in squares of {pool} × {pool}",
                self.rows
            )));
        }
        self.see(b, wide, high, features)?;
        Ok(&self.out)
    }

    fn made(&self) -> Option<&B::Buffer> {
        Some(&self.out)
    }

    fn deep(&self) -> &[B::Buffer] {
        &self.deep
    }

    fn sees(&self, _: PieceKind) -> Sees {
        Sees::Before
    }

    fn name(&self) -> String {
        let pixels = self.rows * self.config.patch * self.config.patch;
        format!(
            "pictures of up to {:.1} million pixels",
            pixels as f64 / 1e6
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_are_read_one_after_another() {
        // 3 × 2 squares in windows of two a side.
        let (order, sizes) = QwenEyeConfig::by_windows(2, 3, 2);
        assert_eq!(order, [0, 1, 3, 4, 2, 5]);
        assert_eq!(sizes, [4, 2]);
    }
}
