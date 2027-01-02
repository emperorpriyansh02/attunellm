//! How Mistral's models see (Pixtral, Mistral Small 3.1 and later, Ministral
//! 3, Magistral, Devstral, Mistral Medium 3.5): a tower of RMS norms, heads
//! that turn by a patch's place down and across, and a gated SiLU
//! feed-forward, over pictures of their own shape. A token is a square of
//! patches, merged by one matrix (in the first Pixtral: a patch), and two more
//! matrices lead to the decoder's width.
//!
//! In a prompt a picture stands line by line, each line of tokens closed by
//! one of the text's own: `[IMG_BREAK]`, and `[IMG_END]` after the last.

use attunellm_core::{
    AttentionKernel, Backend, DeviceBuffer, Piece, PieceKind, Precision, WeightSource,
};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::audio_encoder::LayerBuffers;
use crate::error::ModelError;
use crate::media::{MediaTower, Sees};
use crate::siglip::{by_squares, encoder_attention};
use crate::weights::{has_tensor, tensor};

/// The colours of a pixel.
pub(crate) const CHANNELS: usize = 3;
/// The tower's own norms'.
const EPS: f32 = 1e-5;
/// Rows that go through the feed-forward at a time: it is wide, and a large
/// picture has 12,100 patches.
const PART: usize = 1024;

/// The shape of a Pixtral tower and of what leads from it to the decoder.
#[derive(Clone, Debug, PartialEq)]
pub struct PixtralConfig {
    pub hidden_size: usize,
    pub layers: usize,
    pub heads: usize,
    pub intermediate_size: usize,
    /// Pixels on a patch's side, and patches on a token's.
    pub patch_size: usize,
    pub pool: usize,
    /// The most pixels on a picture's side.
    pub image_size: usize,
    pub theta: f32,
    /// Whether the rows are normed and merged before the projector (all but
    /// the first Pixtral), and that norm's epsilon.
    pub merges: bool,
    pub eps: f32,
    pub bias: bool,
    /// The decoder's width.
    pub out: usize,
}

impl PixtralConfig {
    /// From a `config.json`; None if its model has no such tower.
    pub fn from_json(text: &str) -> Result<Option<Self>, ModelError> {
        let wrong = |e: String| ModelError::Config(e);
        let v: Value = serde_json::from_str(text).map_err(|e| wrong(e.to_string()))?;
        let c = &v["vision_config"];
        if c["model_type"] != "pixtral" {
            return Ok(None);
        }
        let get = |key: &str, default: usize| c[key].as_u64().map_or(default, |n| n as usize);
        let size = |v: &Value| v["hidden_size"].as_u64().map(|n| n as usize);
        let Some(out) = size(&v["text_config"]).or_else(|| size(&v)) else {
            return Err(wrong("text_config has no hidden_size".to_string()));
        };
        let merges = v["model_type"] != "llava";
        let layer = v["vision_feature_layer"].as_i64().unwrap_or(-1);
        let layers = get("num_hidden_layers", 24);
        if layer != -1 && layer != layers as i64 {
            return Err(ModelError::Unsupported(format!(
                "a Pixtral tower read at layer {layer}"
            )));
        }
        let act = |v: &Value, default: &str| v.as_str().unwrap_or(default).to_string();
        let projector = act(&v["projector_hidden_act"], "gelu");
        let hidden = act(&c["hidden_act"], "gelu");
        if projector != "gelu" || hidden != "silu" {
            return Err(ModelError::Unsupported(format!(
                "a Pixtral tower with `{hidden}` and `{projector}`"
            )));
        }
        let config = Self {
            hidden_size: get("hidden_size", 1024),
            layers,
            heads: get("num_attention_heads", 16).max(1),
            intermediate_size: get("intermediate_size", 4096),
            patch_size: get("patch_size", 16).max(1),
            pool: match merges {
                true => v["spatial_merge_size"].as_u64().unwrap_or(2).max(1) as usize,
                false => 1,
            },
            image_size: get("image_size", 1024),
            theta: (c["rope_parameters"]["rope_theta"].as_f64())
                .or(c["rope_theta"].as_f64())
                .unwrap_or(10_000.0) as f32,
            merges,
            eps: v["text_config"]["rms_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
            bias: v["multimodal_projector_bias"].as_bool().unwrap_or(!merges),
            out,
        };
        let dim = config.head_dim();
        if dim * config.heads != config.hidden_size || dim == 0 || !dim.is_multiple_of(4) {
            return Err(wrong(format!(
                "{} heads of {dim} values cannot turn about two axes",
                config.heads
            )));
        }
        Ok(Some(config))
    }

    fn head_dim(&self) -> usize {
        self.hidden_size / self.heads
    }

    fn patch_values(&self) -> usize {
        CHANNELS * self.patch_size * self.patch_size
    }

    /// The most patches of a picture.
    fn most_patches(&self) -> usize {
        let side = self.image_size.div_ceil(self.patch_size * self.pool) * self.pool;
        side * side
    }

    /// The tokens of a picture of so many patches, with those that close its
    /// lines, and how many a line has.
    pub fn tokens(&self, wide: usize, high: usize) -> (usize, usize) {
        let line = wide / self.pool + 1;
        (line * (high / self.pool), line)
    }

    /// The angles by which each pair of a head turns at a place: the first
    /// half by its line at the even frequencies, the others by its column at
    /// the odd ones.
    fn angles(&self, down: usize, across: usize, all: &mut Vec<f32>) {
        let dim = self.head_dim();
        let rate = |i: usize| self.theta.powf(-((2 * i) as f32) / dim as f32);
        all.extend((0..dim / 4).map(|j| down as f32 * rate(2 * j)));
        all.extend((0..dim / 4).map(|j| across as f32 * rate(2 * j + 1)));
    }
}

/// One of the tower's layers (`T`: host vectors or device buffers).
#[derive(Clone, Debug)]
pub struct PixtralLayer<T> {
    pub norms: [T; 2],
    pub q: T,
    pub k: T,
    pub v: T,
    pub o: T,
    /// The gate's rows, then the other matrix's.
    pub gate_up: T,
    pub down: T,
}

/// A matrix, and a bias if the model has one.
#[derive(Clone, Debug)]
pub struct Linear<T> {
    pub w: T,
    pub bias: Option<T>,
}

/// The weights of a Pixtral tower and its projector.
#[derive(Clone, Debug)]
pub struct PixtralWeights<T = Vec<f32>> {
    /// [hidden][patch values], for patches as `attunellm_image` cuts them.
    pub patch: T,
    pub first_norm: T,
    pub layers: Vec<PixtralLayer<T>>,
    /// The norm before the merging matrix, and that: [hidden][pool² · hidden],
    /// for a token's patches one after another.
    pub merge: Option<(T, T)>,
    pub into: Linear<T>,
    pub onto: Linear<T>,
}

/// What stands in front of the tower's and of the projector's names.
fn prefixes(source: &dyn WeightSource) -> Option<&'static str> {
    ["", "model."]
        .into_iter()
        .find(|p| has_tensor(source, &format!("{p}vision_tower.patch_conv.weight")))
}

impl PixtralWeights {
    /// Whether `source` has them.
    pub fn there(source: &dyn WeightSource) -> bool {
        prefixes(source).is_some()
    }

    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &PixtralConfig,
    ) -> Result<Self, ModelError> {
        let p = prefixes(source)
            .ok_or_else(|| ModelError::Config("no vision tower in the weights".to_string()))?;
        let get =
            |name: String, shape: &[usize]| tensor(source, registry, &format!("{p}{name}"), shape);
        let (d, ffn, side) = (c.hidden_size, c.intermediate_size, c.patch_size);
        let taps = get(
            "vision_tower.patch_conv.weight".to_string(),
            &[d, CHANNELS, side, side],
        )?;
        // A filter's values by colour first; a patch has each pixel's together.
        let colour = side * side;
        let patch = taps.chunks_exact(CHANNELS * colour).flat_map(|f| {
            (0..colour).flat_map(move |i| (0..CHANNELS).map(move |k| f[k * colour + i]))
        });
        let layer = |i: usize| {
            let part = |name: &str, shape: &[usize]| {
                get(
                    format!("vision_tower.transformer.layers.{i}.{name}.weight"),
                    shape,
                )
            };
            Ok::<_, ModelError>(PixtralLayer {
                norms: [part("attention_norm", &[d])?, part("ffn_norm", &[d])?],
                q: part("attention.q_proj", &[d, d])?,
                k: part("attention.k_proj", &[d, d])?,
                v: part("attention.v_proj", &[d, d])?,
                o: part("attention.o_proj", &[d, d])?,
                gate_up: [
                    part("feed_forward.gate_proj", &[ffn, d])?,
                    part("feed_forward.up_proj", &[ffn, d])?,
                ]
                .concat(),
                down: part("feed_forward.down_proj", &[d, ffn])?,
            })
        };
        let projector = |name: &str, shape: [usize; 2]| {
            let name = format!("multi_modal_projector.{name}");
            Ok::<_, ModelError>(Linear {
                w: get(format!("{name}.weight"), &shape)?,
                bias: match c.bias {
                    true => Some(get(format!("{name}.bias"), &shape[..1])?),
                    false => None,
                },
            })
        };
        let squares = c.pool * c.pool;
        let merge = match c.merges {
            true => {
                let name = "multi_modal_projector.patch_merger.merging_layer.weight".to_string();
                let w = get(name, &[d, squares * d])?;
                // The file's rows have each value of all patches together.
                let by_patch = w.chunks_exact(squares * d).flat_map(|row| {
                    (0..squares).flat_map(move |p| (0..d).map(move |i| row[i * squares + p]))
                });
                let by_patch = by_patch.collect();
                let norm = get("multi_modal_projector.norm.weight".to_string(), &[d])?;
                Some((norm, by_patch))
            }
            false => None,
        };
        Ok(Self {
            patch: patch.collect(),
            first_norm: get("vision_tower.ln_pre.weight".to_string(), &[d])?,
            layers: (0..c.layers).map(layer).collect::<Result<_, _>>()?,
            merge,
            into: projector("linear_1", [c.out, d])?,
            onto: projector("linear_2", [c.out, c.out])?,
        })
    }

    /// How many values they are.
    pub fn values(&self) -> usize {
        let layer = |l: &PixtralLayer<Vec<f32>>| {
            [&l.q, &l.k, &l.v, &l.o, &l.gate_up, &l.down]
                .iter()
                .map(|m| m.len())
                .sum::<usize>()
        };
        self.patch.len()
            + self.layers.iter().map(layer).sum::<usize>()
            + self.merge.as_ref().map_or(0, |m| m.1.len())
            + self.into.w.len()
            + self.onto.w.len()
    }

    fn upload<B: Backend>(
        &self,
        b: &B,
        precision: Precision,
    ) -> Result<PixtralWeights<B::Buffer>, ModelError> {
        let matrix = |m: &Vec<f32>| b.upload_as(m, precision.weights);
        let linear = |l: &Linear<Vec<f32>>| {
            Ok::<_, ModelError>(Linear {
                w: matrix(&l.w)?,
                bias: l.bias.as_ref().map(|v| b.upload(v)).transpose()?,
            })
        };
        let layer = |l: &PixtralLayer<Vec<f32>>| {
            Ok::<_, ModelError>(PixtralLayer {
                norms: [b.upload(&l.norms[0])?, b.upload(&l.norms[1])?],
                q: matrix(&l.q)?,
                k: matrix(&l.k)?,
                v: matrix(&l.v)?,
                o: matrix(&l.o)?,
                gate_up: matrix(&l.gate_up)?,
                down: matrix(&l.down)?,
            })
        };
        Ok(PixtralWeights {
            patch: matrix(&self.patch)?,
            first_norm: b.upload(&self.first_norm)?,
            layers: self.layers.iter().map(layer).collect::<Result<_, _>>()?,
            merge: match &self.merge {
                Some((norm, w)) => Some((b.upload(norm)?, matrix(w)?)),
                None => None,
            },
            into: linear(&self.into)?,
            onto: linear(&self.onto)?,
        })
    }
}

/// A Pixtral tower on a backend, a picture at a time.
pub struct Pixtral<B: Backend> {
    config: PixtralConfig,
    w: PixtralWeights<B::Buffer>,
    features: B::Buffer,
    angles: B::Buffer,
    order: B::Indices,
    k: B::Buffer,
    v: B::Buffer,
    /// A part's rows before the feed-forward, its two halves, their product,
    /// and the rows after it.
    part: [B::Buffer; 4],
    /// A token's rows on their way to the decoder's width.
    wide: B::Buffer,
    out: B::Buffer,
    buffers: LayerBuffers<B>,
    kernel: AttentionKernel,
    turns: Vec<f32>,
}

impl<B: Backend> Pixtral<B> {
    pub fn new(
        b: &B,
        config: PixtralConfig,
        w: &PixtralWeights,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let c = &config;
        let (rows, d, dim) = (c.most_patches(), c.hidden_size, c.head_dim());
        let tokens = rows / (c.pool * c.pool);
        let part = rows.min(PART);
        let (kernel, kv) = encoder_attention(b, c.heads, dim, rows, precision);
        Ok(Self {
            w: w.upload(b, precision)?,
            features: b.alloc(rows * c.patch_values())?,
            angles: b.alloc(rows * (dim / 2))?,
            order: b.alloc_indices(rows)?,
            k: b.alloc(rows * d)?,
            v: b.alloc(rows * d)?,
            part: [
                b.alloc(part * d)?,
                b.alloc(part * 2 * c.intermediate_size)?,
                b.alloc(part * c.intermediate_size)?,
                b.alloc(part * d)?,
            ],
            wide: b.alloc(tokens * c.out.max(d))?,
            out: b.alloc(tokens * c.out)?,
            buffers: LayerBuffers::apart(b, rows, d, [c.heads, dim], 1, kv)?,
            kernel,
            turns: Vec::new(),
            config,
        })
    }

    /// The patches of `features` through the tower; they end in the layers'
    /// `h`, those of a token together.
    fn see(&mut self, b: &B, wide: usize, high: usize, features: &[f32]) -> Result<(), ModelError> {
        let c = &self.config;
        let (rows, d, ffn) = (wide * high, c.hidden_size, c.intermediate_size);
        let order = by_squares(wide, high, c.pool);
        self.turns.clear();
        for &i in &order {
            c.angles(i as usize / wide, i as usize % wide, &mut self.turns);
        }
        b.write(features, &mut self.features)?;
        b.write(&self.turns, &mut self.angles)?;
        b.write_indices(&order, rows as u32, &mut self.order)?;
        let l = &mut self.buffers;
        b.matmul(
            &self.w.patch,
            &self.features,
            rows,
            c.patch_values(),
            &mut l.proj,
        )?;
        b.gather_rows(&l.proj, d, &self.order, &mut l.xb)?;
        b.rms_norm(&l.xb, &self.w.first_norm, EPS, rows, &mut l.h)?;
        let (_, attn) = l.set_windows(b, &[rows], self.kernel)?;
        for w in &self.w.layers {
            b.rms_norm(&l.h, &w.norms[0], EPS, rows, &mut l.xb)?;
            b.matmul(&w.q, &l.xb, rows, d, &mut l.q)?;
            b.matmul(&w.k, &l.xb, rows, d, &mut self.k)?;
            b.matmul(&w.v, &l.xb, rows, d, &mut self.v)?;
            b.rope_by(&mut l.q, c.heads, d / c.heads, rows, &self.angles)?;
            b.rope_by(&mut self.k, c.heads, d / c.heads, rows, &self.angles)?;
            l.attend_apart(b, &self.k, &self.v, &attn)?;
            b.matmul(&w.o, &l.att, rows, d, &mut l.proj)?;
            b.add_in_place(&mut l.h, &l.proj, rows * d)?;
            b.rms_norm(&l.h, &w.norms[1], EPS, rows, &mut l.xb)?;
            let [before, both, fused, after] = &mut self.part;
            for from in (0..rows).step_by(PART) {
                let n = PART.min(rows - from);
                b.copy(&l.xb, from * d, before, 0, n * d)?;
                b.matmul(&w.gate_up, before, n, d, both)?;
                b.swiglu(both, ffn, n, fused)?;
                b.matmul(&w.down, fused, n, ffn, after)?;
                b.copy(after, 0, &mut l.proj, from * d, n * d)?;
            }
            b.add_in_place(&mut l.h, &l.proj, rows * d)?;
        }
        Ok(())
    }
}

/// `out` = `l` times each row of `x`, of `from` values.
fn through<B: Backend>(
    b: &B,
    l: &Linear<B::Buffer>,
    x: &B::Buffer,
    rows: usize,
    from: usize,
    out: &mut B::Buffer,
) -> Result<(), ModelError> {
    b.matmul(&l.w, x, rows, from, out)?;
    if let Some(bias) = &l.bias {
        b.bias_add(out, bias, rows)?;
    }
    Ok(())
}

impl<B: Backend> MediaTower<B> for Pixtral<B> {
    fn encode(&mut self, b: &B, piece: &Piece, features: &[f32]) -> Result<&B::Buffer, ModelError> {
        let c = &self.config;
        let (pool, d, out) = (c.pool, c.hidden_size, c.out);
        let squares = pool * pool;
        let good = match piece.kind {
            PieceKind::Picture { wide, high } => {
                wide.is_multiple_of(pool)
                    && high.is_multiple_of(pool)
                    && wide * high == piece.rows
                    && piece.rows > 0
                    && piece.rows <= self.order_limit()
                    && piece.width == c.patch_values()
                    && piece.tokens == c.tokens(wide, high).0
            }
            PieceKind::Sound => false,
        };
        let PieceKind::Picture { wide, high } = piece.kind else {
            return Err(ModelError::Batch("this model reads no sound".to_string()));
        };
        if !good {
            return Err(ModelError::Batch(format!(
                "{piece:?}: pictures of at most {} patches in squares of {pool} × {pool}",
                self.order_limit()
            )));
        }
        self.see(b, wide, high, features)?;
        let (rows, tokens) = (piece.rows, piece.rows / squares);
        let l = &mut self.buffers;
        let seen = match &self.w.merge {
            Some((norm, w)) => {
                b.rms_norm(&l.h, norm, self.config.eps, rows, &mut l.xb)?;
                b.matmul(w, &l.xb, tokens, squares * d, &mut l.proj)?;
                &l.proj
            }
            None => &l.h,
        };
        through(b, &self.w.into, seen, tokens, d, &mut self.wide)?;
        b.gelu(&mut self.wide, tokens * out, false)?;
        through(b, &self.w.onto, &self.wide, tokens, out, &mut self.out)?;
        Ok(&self.out)
    }

    fn made(&self) -> Option<&B::Buffer> {
        Some(&self.out)
    }

    fn line(&self, piece: &Piece) -> usize {
        match piece.kind {
            PieceKind::Picture { wide, high } => self.config.tokens(wide, high).1,
            PieceKind::Sound => 0,
        }
    }

    fn sees(&self, _: PieceKind) -> Sees {
        Sees::Before
    }

    fn name(&self) -> String {
        format!("pictures of up to {} pixels a side", self.config.image_size)
    }
}

impl<B: Backend> Pixtral<B> {
    fn order_limit(&self) -> usize {
        self.features.len() / self.config.patch_values()
    }
}
