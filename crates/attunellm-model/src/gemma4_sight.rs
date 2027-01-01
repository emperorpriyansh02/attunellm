//! How Gemma 4 sees: a vision tower of its own (E2B, E4B, 26B-A4B, 31B, and
//! EmbeddingGemma 2), or none at all (the 12B, which reads patches of 48 × 48
//! pixels through one matrix, and sound as its samples).
//!
//! The tower's layers are the decoder's: norms on both sides of attention
//! and feed-forward, query, key and value norms, an unscaled product, a GELU
//! gate. Its rotary has two axes: half of each head turns by a patch's place
//! across, half by its place down. The mean of every 3 × 3 patches becomes a
//! token. E2B and E4B also hear, with a conformer (`gemma_audio`).

use attunellm_core::{
    AttentionKernel, Backend, DeviceBuffer, Piece, PieceKind, Precision, WeightSource,
};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::audio_encoder::LayerBuffers;
use crate::error::ModelError;
use crate::gemma_audio::{Ear, EarShape, EarWeights};
use crate::media::{MediaTower, Sees};
use crate::siglip::{by_squares, encoder_attention};
use crate::weights::{has_tensor, tensor};

/// The colours of a pixel.
const CHANNELS: usize = 3;
/// PyTorch's for a LayerNorm.
const LN_EPS: f32 = 1e-5;

/// What a Gemma 4 sees and hears with.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4SightConfig {
    pub eye: Eye,
    /// The decoder's width (or, of EmbeddingGemma 2, its tower's too).
    pub out: usize,
    /// What a picture's tokens see of it: all in the layers that slide in the
    /// larger Gemma 4s, and in every layer in DiffusionGemma.
    pub sees: Sees,
    /// The most tokens of a picture.
    pub most: usize,
    pub ear: Option<Hearing>,
    pub eps: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Eye {
    Tower(EyeShape),
    /// Patches of `patch` pixels a side, each a token, `hidden` values wide
    /// on the way.
    Patches {
        patch: usize,
        hidden: usize,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Hearing {
    /// So many samples a token, as they are.
    Samples(usize),
    Tower(EarShape),
}

impl Hearing {
    /// Values of a row of features, and of a row before the projection.
    fn widths(&self) -> [usize; 2] {
        match self {
            Self::Samples(n) => [*n, *n],
            Self::Tower(e) => [e.bins, e.out],
        }
    }
}

/// The vision tower's shape.
#[derive(Clone, Debug, PartialEq)]
pub struct EyeShape {
    pub hidden_size: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    /// Pixels on a patch's side, and patches on a token's.
    pub patch_size: usize,
    pub pool: usize,
    pub theta: f32,
    /// The pooled rows have a mean taken off and are scaled, by column.
    pub standardize: bool,
    /// Every matrix keeps what it reads and gives within bounds.
    pub clipped: bool,
}

impl Gemma4SightConfig {
    /// From a `config.json`; None if it is no Gemma 4 that sees.
    pub fn from_json(text: &str) -> Result<Option<Self>, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        let kind = v["model_type"].as_str().unwrap_or_default();
        if !matches!(
            kind,
            "gemma4" | "gemma4_unified" | "embedding_gemma2" | "diffusion_gemma"
        ) {
            return Ok(None);
        }
        let c = &v["vision_config"];
        if !c.is_object() {
            return Ok(None);
        }
        let get = |key: &str, default: usize| c[key].as_u64().map_or(default, |n| n as usize);
        let text = &v["text_config"];
        let Some(out) = text["hidden_size"].as_u64() else {
            return Err(ModelError::Config(
                "text_config has no hidden_size".to_string(),
            ));
        };
        let most = v["vision_soft_tokens_per_image"]
            .as_u64()
            .or(c["num_soft_tokens"].as_u64())
            .unwrap_or(280) as usize;
        let eye = if c["model_type"] == "gemma4_unified_vision" {
            Eye::Patches {
                patch: get(
                    "model_patch_size",
                    get("patch_size", 16) * get("pooling_kernel_size", 3),
                ),
                hidden: get("mm_embed_dim", 3840),
            }
        } else {
            let (d, heads) = (
                get("hidden_size", 768),
                get("num_attention_heads", 12).max(1),
            );
            if get("num_key_value_heads", heads) != heads {
                return Err(ModelError::Unsupported(
                    "a Gemma 4 vision tower with fewer key heads than query heads".to_string(),
                ));
            }
            let rope = &c["rope_parameters"];
            Eye::Tower(EyeShape {
                hidden_size: d,
                layers: get("num_hidden_layers", 16),
                heads,
                head_dim: get("head_dim", d / heads),
                intermediate_size: get("intermediate_size", 3072),
                patch_size: get("patch_size", 16),
                pool: get("pooling_kernel_size", 3).max(1),
                theta: rope["rope_theta"].as_f64().unwrap_or(100.0) as f32,
                standardize: c["standardize"] == true,
                clipped: c["use_clipped_linears"] == true,
            })
        };
        if let Eye::Tower(e) = &eye
            && (!e.head_dim.is_multiple_of(4) || e.head_dim == 0)
        {
            return Err(ModelError::Config(format!(
                "heads of {} values cannot turn about two axes",
                e.head_dim
            )));
        }
        let a = &v["audio_config"];
        let ear = match a["model_type"].as_str() {
            Some("gemma4_unified_audio") => {
                let n = a["audio_embed_dim"].as_u64().or(a["hidden_size"].as_u64());
                Some(Hearing::Samples(n.unwrap_or(640).max(1) as usize))
            }
            _ => EarShape::from_json(a)?.map(Hearing::Tower),
        };
        Ok(Some(Self {
            eye,
            out: out as usize,
            sees: match text["use_bidirectional_attention"] == "vision" {
                true if kind == "diffusion_gemma" => Sees::Whole,
                true => Sees::WholeWhereItSlides,
                false => Sees::Before,
            },
            most,
            ear,
            eps: c["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
        }))
    }

    /// Pixels on a patch's side, and patches on the side of a token.
    pub fn patch(&self) -> (usize, usize) {
        match &self.eye {
            Eye::Tower(e) => (e.patch_size, e.pool),
            Eye::Patches { patch, .. } => (*patch, 1),
        }
    }

    fn patch_values(&self) -> usize {
        let (side, _) = self.patch();
        CHANNELS * side * side
    }

    /// The most patches of a picture.
    fn most_patches(&self) -> usize {
        let (_, pool) = self.patch();
        self.most * pool * pool
    }

    /// The most patches on a picture's side: all in one row of tokens.
    fn longest_side(&self) -> usize {
        self.most * self.patch().1
    }
}

/// What a matrix may read and give: the least and the most of each.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub input: [f32; 2],
    pub output: [f32; 2],
}

/// A matrix, and its bounds if the model has them.
#[derive(Clone, Debug)]
pub struct Bounded<T> {
    pub w: T,
    pub bounds: Option<Bounds>,
}

impl<T> Bounded<T> {
    /// `out` = the matrix times each row of `x` (`from` values), which is
    /// kept within its bounds.
    pub(crate) fn run<B: Backend<Buffer = T>>(
        &self,
        b: &B,
        x: &mut T,
        rows: usize,
        [from, to]: [usize; 2],
        out: &mut T,
    ) -> Result<(), ModelError> {
        if let Some(bounds) = self.bounds {
            b.clamp(x, rows, from, 0..from, bounds.input)?;
        }
        b.matmul(&self.w, x, rows, from, out)?;
        if let Some(bounds) = self.bounds {
            b.clamp(out, rows, to, 0..to, bounds.output)?;
        }
        Ok(())
    }
}

/// One of the tower's layers (`T`: host vectors or device buffers).
#[derive(Clone, Debug)]
pub struct EyeLayer<T> {
    /// Before and after attention, before and after the feed-forward.
    pub norms: [T; 4],
    pub q: Bounded<T>,
    pub k: Bounded<T>,
    pub v: Bounded<T>,
    pub o: Bounded<T>,
    pub q_norm: T,
    pub k_norm: T,
    pub gate: Bounded<T>,
    pub up: Bounded<T>,
    pub down: Bounded<T>,
}

/// The 12B's way from a patch to a row: a LayerNorm, a matrix, a LayerNorm,
/// the place, a LayerNorm.
#[derive(Clone, Debug)]
pub struct PatchPath<T> {
    pub first: (T, T),
    pub dense: (T, T),
    pub second: (T, T),
    pub last: (T, T),
}

#[derive(Clone, Debug)]
pub enum EyeWeights {
    Tower {
        /// [hidden][patch values].
        patch: Vec<f32>,
        layers: Vec<EyeLayer<Vec<f32>>>,
        /// What is added to each column of the pooled rows, and then
        /// multiplied in.
        standard: Option<(Vec<f32>, Vec<f32>)>,
    },
    Patches(Box<PatchPath<Vec<f32>>>),
}

/// The weights of what a Gemma 4 sees (and the 12B hears) with.
#[derive(Clone, Debug)]
pub struct Gemma4SightWeights {
    pub eye: EyeWeights,
    /// The places across, then those down: as many rows of each as a picture
    /// can have patches on a side.
    pub places: Vec<f32>,
    /// [out][hidden].
    pub projection: Vec<f32>,
    /// The audio tower, and [out][values of its rows] (or of a token's
    /// samples).
    pub ear: Option<EarWeights>,
    pub sound: Option<Vec<f32>>,
}

/// The part of `source` with a model's towers: `model.` in front of their
/// names (DiffusionGemma: `model.encoder.`), or nothing (EmbeddingGemma 2).
fn prefix(source: &dyn WeightSource) -> Option<&'static str> {
    ["model.", "model.encoder.", ""].into_iter().find(|p| {
        has_tensor(
            source,
            &format!("{p}embed_vision.embedding_projection.weight"),
        )
    })
}

impl Gemma4SightWeights {
    /// Whether `source` has them.
    pub fn there(source: &dyn WeightSource) -> bool {
        prefix(source).is_some()
    }

    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &Gemma4SightConfig,
    ) -> Result<Self, ModelError> {
        let p = prefix(source)
            .ok_or_else(|| ModelError::Config("no vision tower in the weights".to_string()))?;
        let get =
            |name: &str, shape: &[usize]| tensor(source, registry, &format!("{p}{name}"), shape);
        let side = c.longest_side();
        let (eye, places, hidden) = match &c.eye {
            Eye::Tower(e) => {
                let d = e.hidden_size;
                let all = get_table(source, registry, p, d)?;
                let rows = all.len() / (2 * d);
                if rows < side {
                    return Err(ModelError::Config(format!(
                        "{rows} places for pictures of {side} patches a side"
                    )));
                }
                let places = [&all[..side * d], &all[rows * d..(rows + side) * d]].concat();
                let standard = match e.standardize {
                    true => {
                        let mean = get("vision_tower.std_bias", &[d])?;
                        Some((
                            mean.iter().map(|m| -m).collect(),
                            get("vision_tower.std_scale", &[d])?,
                        ))
                    }
                    false => None,
                };
                let layers = (0..e.layers).map(|i| load_layer(source, registry, p, e, i));
                let eye = EyeWeights::Tower {
                    patch: get(
                        "vision_tower.patch_embedder.input_proj.weight",
                        &[d, c.patch_values()],
                    )?,
                    layers: layers.collect::<Result<_, _>>()?,
                    standard,
                };
                (eye, places, d)
            }
            Eye::Patches { hidden, .. } => {
                let (d, values) = (*hidden, c.patch_values());
                let pair = |name: &str, shape: &[usize]| {
                    Ok::<_, ModelError>((
                        get(&format!("vision_embedder.{name}.weight"), shape)?,
                        get(&format!("vision_embedder.{name}.bias"), &shape[..1])?,
                    ))
                };
                let name = format!("{p}vision_embedder.pos_embedding");
                let rows = source.tensor_info(&name)?.shape.first().copied();
                let rows = rows.unwrap_or(0);
                if rows < side {
                    return Err(ModelError::Config(format!(
                        "{rows} places for pictures of {side} patches a side"
                    )));
                }
                // [place][axis][hidden] in the file.
                let all = get("vision_embedder.pos_embedding", &[rows, 2, d])?;
                let axis = |a: usize| {
                    let rows = all.chunks_exact(d).skip(a).step_by(2).take(side);
                    rows.flatten().copied().collect::<Vec<f32>>()
                };
                let eye = EyeWeights::Patches(Box::new(PatchPath {
                    first: pair("patch_ln1", &[values])?,
                    dense: pair("patch_dense", &[d, values])?,
                    second: pair("patch_ln2", &[d])?,
                    last: pair("pos_norm", &[d])?,
                }));
                (eye, [axis(0), axis(1)].concat(), d)
            }
        };
        let projection = get("embed_vision.embedding_projection.weight", &[c.out, hidden])?;
        let sound = match &c.ear {
            Some(ear) => {
                let shape = [c.out, ear.widths()[1]];
                Some(get("embed_audio.embedding_projection.weight", &shape)?)
            }
            None => None,
        };
        let ear = match &c.ear {
            Some(Hearing::Tower(e)) => {
                let prefix = format!("{p}audio_tower.");
                Some(EarWeights::load(source, registry, &prefix, e)?)
            }
            _ => None,
        };
        Ok(Self {
            eye,
            places,
            projection,
            ear,
            sound,
        })
    }

    /// How many values they are.
    pub fn values(&self) -> usize {
        let eye = match &self.eye {
            EyeWeights::Tower { patch, layers, .. } => {
                let layer = |l: &EyeLayer<Vec<f32>>| {
                    [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down]
                        .iter()
                        .map(|m| m.w.len())
                        .sum::<usize>()
                };
                patch.len() + layers.iter().map(layer).sum::<usize>()
            }
            EyeWeights::Patches(p) => p.dense.0.len(),
        };
        let sound = self.sound.as_ref().map_or(0, Vec::len);
        let sound = sound + self.ear.as_ref().map_or(0, EarWeights::values);
        eye + self.places.len() + self.projection.len() + sound
    }
}

/// The tower's table of places, [2][rows][d].
fn get_table(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    p: &str,
    d: usize,
) -> Result<Vec<f32>, ModelError> {
    let name = format!("{p}vision_tower.patch_embedder.position_embedding_table");
    let rows = source.tensor_info(&name)?.shape.get(1).copied();
    tensor(source, registry, &name, &[2, rows.unwrap_or(0), d])
}

/// A matrix with its bounds, by the name before `.linear.weight`.
pub(crate) fn bounded(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    name: &str,
    shape: [usize; 2],
    clipped: bool,
) -> Result<Bounded<Vec<f32>>, ModelError> {
    let one = |what: &str| -> Result<f32, ModelError> {
        let name = format!("{name}.{what}");
        let info = source.tensor_info(&name)?;
        let value = tensor(source, registry, &name, &info.shape.clone())?;
        (value.first().copied()).ok_or_else(|| ModelError::Config(format!("{name} is empty")))
    };
    Ok(Bounded {
        w: tensor(source, registry, &format!("{name}.linear.weight"), &shape)?,
        bounds: match clipped {
            true => Some(Bounds {
                input: [one("input_min")?, one("input_max")?],
                output: [one("output_min")?, one("output_max")?],
            }),
            false => None,
        },
    })
}

/// Whether matrices that read the same rows keep them within the same bounds,
/// as they must here: the rows are kept within them in place.
pub(crate) fn same_input(name: &str, of: &[&Bounded<Vec<f32>>]) -> Result<(), ModelError> {
    let input = |m: &Bounded<Vec<f32>>| m.bounds.map(|b| b.input);
    if of.windows(2).any(|w| input(w[0]) != input(w[1])) {
        return Err(ModelError::Unsupported(format!(
            "{name}: matrices that read the same rows within different bounds"
        )));
    }
    Ok(())
}

fn load_layer(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    p: &str,
    e: &EyeShape,
    i: usize,
) -> Result<EyeLayer<Vec<f32>>, ModelError> {
    let p = format!("{p}vision_tower.encoder.layers.{i}");
    let (d, heads, ffn) = (e.hidden_size, e.heads * e.head_dim, e.intermediate_size);
    let norm = |name: &str, len| tensor(source, registry, &format!("{p}.{name}.weight"), &[len]);
    let matrix =
        |name: &str, shape| bounded(source, registry, &format!("{p}.{name}"), shape, e.clipped);
    let layer = EyeLayer {
        norms: [
            norm("input_layernorm", d)?,
            norm("post_attention_layernorm", d)?,
            norm("pre_feedforward_layernorm", d)?,
            norm("post_feedforward_layernorm", d)?,
        ],
        q: matrix("self_attn.q_proj", [heads, d])?,
        k: matrix("self_attn.k_proj", [heads, d])?,
        v: matrix("self_attn.v_proj", [heads, d])?,
        o: matrix("self_attn.o_proj", [d, heads])?,
        q_norm: norm("self_attn.q_norm", e.head_dim)?,
        k_norm: norm("self_attn.k_norm", e.head_dim)?,
        gate: matrix("mlp.gate_proj", [ffn, d])?,
        up: matrix("mlp.up_proj", [ffn, d])?,
        down: matrix("mlp.down_proj", [d, ffn])?,
    };
    same_input(&p, &[&layer.q, &layer.k, &layer.v])?;
    same_input(&p, &[&layer.gate, &layer.up])?;
    Ok(layer)
}

/// The tower on a backend, with its scratch.
struct DeviceTower<B: Backend> {
    shape: EyeShape,
    patch: B::Buffer,
    layers: Vec<EyeLayer<B::Buffer>>,
    standard: Option<(B::Buffer, B::Buffer)>,
    /// Ones, for norms without weights of their own.
    head_ones: B::Buffer,
    k: B::Buffer,
    v: B::Buffer,
    gate: B::Buffer,
    /// A patch's place within `places`, across and down, and both again for
    /// each head.
    across: B::Indices,
    down: B::Indices,
    turns: B::Indices,
    order: B::Indices,
    buffers: LayerBuffers<B>,
    kernel: AttentionKernel,
}

struct DevicePatches<B: Backend> {
    path: PatchPath<B::Buffer>,
    across: B::Indices,
    down: B::Indices,
    mid: B::Buffer,
    first: B::Buffer,
}

enum DeviceEye<B: Backend> {
    Tower(Box<DeviceTower<B>>),
    Patches(Box<DevicePatches<B>>),
}

/// What a Gemma 4 sees (and the 12B hears) with, on a backend, a picture or
/// clip at a time.
pub struct Gemma4Sight<B: Backend> {
    config: Gemma4SightConfig,
    eye: DeviceEye<B>,
    places: B::Buffer,
    projection: B::Buffer,
    ear: Option<Ear<B>>,
    sound: Option<B::Buffer>,
    /// As wide as the rows before the projection, and as the sound's.
    ones: B::Buffer,
    sound_ones: B::Buffer,
    features: B::Buffer,
    /// A picture's rows before the projection, and normed.
    pooled: B::Buffer,
    normed: B::Buffer,
    out: B::Buffer,
    host: [Vec<u32>; 4],
}

fn upload_bounded<B: Backend>(
    b: &B,
    m: &Bounded<Vec<f32>>,
    precision: Precision,
) -> Result<Bounded<B::Buffer>, ModelError> {
    Ok(Bounded {
        w: b.upload_as(&m.w, precision.weights)?,
        bounds: m.bounds,
    })
}

impl<B: Backend> Gemma4Sight<B> {
    pub fn new(
        b: &B,
        config: Gemma4SightConfig,
        w: &Gemma4SightWeights,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let c = &config;
        let rows = c.most_patches();
        let indices = |n: usize| b.alloc_indices(n);
        let (eye, hidden) = match (&c.eye, &w.eye) {
            (
                Eye::Tower(e),
                EyeWeights::Tower {
                    patch,
                    layers,
                    standard,
                },
            ) => {
                let (d, dim) = (e.hidden_size, e.head_dim);
                let (heads, root) = (e.heads * dim, (dim as f32).sqrt());
                let (kernel, kv) = encoder_attention(b, e.heads, dim, rows, precision);
                let buffers =
                    LayerBuffers::apart(b, rows, d, [e.heads, dim], e.intermediate_size, kv)?;
                let layer = |l: &EyeLayer<Vec<f32>>| {
                    let matrix = |m| upload_bounded(b, m, precision);
                    let [n0, n1, n2, n3] = &l.norms;
                    Ok::<_, ModelError>(EyeLayer {
                        norms: [b.upload(n0)?, b.upload(n1)?, b.upload(n2)?, b.upload(n3)?],
                        q: matrix(&l.q)?,
                        k: matrix(&l.k)?,
                        v: matrix(&l.v)?,
                        o: matrix(&l.o)?,
                        // The kernels divide scores by √dim, this tower does
                        // not: its queries come longer.
                        q_norm: b.upload(&l.q_norm.iter().map(|w| w * root).collect::<Vec<_>>())?,
                        k_norm: b.upload(&l.k_norm)?,
                        gate: matrix(&l.gate)?,
                        up: matrix(&l.up)?,
                        down: matrix(&l.down)?,
                    })
                };
                let tower = DeviceTower {
                    patch: b.upload_as(patch, precision.weights)?,
                    layers: layers.iter().map(layer).collect::<Result<_, _>>()?,
                    standard: match standard {
                        Some((mean, scale)) => Some((b.upload(mean)?, b.upload(scale)?)),
                        None => None,
                    },
                    head_ones: b.upload(&vec![1.0; dim])?,
                    k: b.alloc(rows * heads)?,
                    v: b.alloc(rows * heads)?,
                    gate: b.alloc(rows * e.intermediate_size)?,
                    across: indices(rows)?,
                    down: indices(rows)?,
                    turns: indices(rows * e.heads * 2)?,
                    order: indices(rows)?,
                    buffers,
                    kernel,
                    shape: e.clone(),
                };
                (DeviceEye::Tower(Box::new(tower)), d)
            }
            (Eye::Patches { hidden, .. }, EyeWeights::Patches(p)) => {
                let pair = |p: &(Vec<f32>, Vec<f32>)| {
                    Ok::<_, ModelError>((b.upload(&p.0)?, b.upload(&p.1)?))
                };
                let path = PatchPath {
                    first: pair(&p.first)?,
                    dense: (
                        b.upload_as(&p.dense.0, precision.weights)?,
                        b.upload(&p.dense.1)?,
                    ),
                    second: pair(&p.second)?,
                    last: pair(&p.last)?,
                };
                let patches = DevicePatches {
                    path,
                    across: indices(rows)?,
                    down: indices(rows)?,
                    mid: b.alloc(rows * hidden)?,
                    first: b.alloc(rows * c.patch_values())?,
                };
                (DeviceEye::Patches(Box::new(patches)), *hidden)
            }
            _ => {
                return Err(ModelError::Config(
                    "a vision tower of another kind than its weights".to_string(),
                ));
            }
        };
        // As long as a picture's tokens, or 30 s of sound.
        let (sound_rows, width) = match &c.ear {
            Some(ear) => (MOST_SOUND, ear.widths()[1]),
            None => (0, 1),
        };
        let tokens = c.most.max(sound_rows);
        let values = (rows * c.patch_values()).max(sound_rows * width);
        let ear = match (&c.ear, &w.ear) {
            (Some(Hearing::Tower(e)), Some(w)) => {
                Some(Ear::new(b, e.clone(), w, MOST_SOUND, precision)?)
            }
            _ => None,
        };
        Ok(Self {
            places: b.upload_as(&w.places, crate::table_dtype(precision.weights))?,
            projection: b.upload_as(&w.projection, precision.weights)?,
            sound: (w.sound.as_ref())
                .map(|m| b.upload_as(m, precision.weights))
                .transpose()?,
            ones: b.upload(&vec![1.0; hidden])?,
            ear,
            sound_ones: b.upload(&vec![1.0; width])?,
            features: b.alloc(values)?,
            pooled: b.alloc(c.most * hidden)?,
            normed: b.alloc((c.most * hidden).max(sound_rows * width))?,
            out: b.alloc(tokens * c.out)?,
            host: Default::default(),
            eye,
            config,
        })
    }

    /// A picture's rows before the norm and the projection, in `pooled`.
    fn see(&mut self, b: &B, wide: usize, high: usize, features: &[f32]) -> Result<(), ModelError> {
        let c = &self.config;
        let (_, pool) = c.patch();
        let (rows, side) = (wide * high, c.longest_side());
        let values = c.patch_values();
        b.write(features, &mut self.features)?;
        let [order, across, down, turns] = &mut self.host;
        // The patches of each token together, where there is a mean to take.
        *order = by_squares(wide, high, pool);
        for v in [&mut *across, &mut *down, &mut *turns] {
            v.clear();
        }
        across.extend(order.iter().map(|&i| i % wide as u32));
        down.extend(order.iter().map(|&i| side as u32 + i / wide as u32));
        let limit = 2 * side as u32;
        match &mut self.eye {
            DeviceEye::Tower(t) => {
                for (x, y) in across.iter().zip(&*down) {
                    let both = [*x, *y - side as u32];
                    (0..t.shape.heads).for_each(|_| turns.extend(both));
                }
                b.write_indices(order, rows as u32, &mut t.order)?;
                b.write_indices(across, limit, &mut t.across)?;
                b.write_indices(down, limit, &mut t.down)?;
                b.write_indices(turns, side as u32, &mut t.turns)?;
                t.run(b, &self.features, &self.places, rows, c.eps)?;
                let (d, tokens) = (t.shape.hidden_size, rows / (pool * pool));
                let h = &t.buffers.h;
                b.mean_rows(h, d, pool * pool, tokens, &mut self.pooled)?;
                b.scale(&mut self.pooled, tokens * d, (d as f32).sqrt())?;
                if let Some((mean, scale)) = &t.standard {
                    b.bias_add(&mut self.pooled, mean, tokens)?;
                    b.scale_columns(&mut self.pooled, scale, tokens)?;
                }
            }
            DeviceEye::Patches(p) => {
                let d = self.ones.len();
                b.write_indices(across, limit, &mut p.across)?;
                b.write_indices(down, limit, &mut p.down)?;
                let w = &p.path;
                let (first, last) = (&w.first, &w.last);
                b.layer_norm(
                    &self.features,
                    &first.0,
                    &first.1,
                    LN_EPS,
                    rows,
                    &mut p.first,
                )?;
                b.matmul(&w.dense.0, &p.first, rows, values, &mut p.mid)?;
                b.bias_add(&mut p.mid, &w.dense.1, rows)?;
                let pooled = &mut self.pooled;
                b.layer_norm(&p.mid, &w.second.0, &w.second.1, LN_EPS, rows, pooled)?;
                for places in [&p.across, &p.down] {
                    b.gather_rows(&self.places, d, places, &mut p.mid)?;
                    b.add_in_place(pooled, &p.mid, rows * d)?;
                }
                b.layer_norm(pooled, &last.0, &last.1, LN_EPS, rows, &mut p.mid)?;
                b.copy(&p.mid, 0, pooled, 0, rows * d)?;
            }
        }
        Ok(())
    }
}

/// Tokens of the longest clip: 30 s.
pub const MOST_SOUND: usize = 750;

impl<B: Backend> DeviceTower<B> {
    /// The patches of `features` through the tower; they end in the layers'
    /// `h`.
    fn run(
        &mut self,
        b: &B,
        features: &B::Buffer,
        places: &B::Buffer,
        rows: usize,
        eps: f32,
    ) -> Result<(), ModelError> {
        let e = &self.shape;
        let (d, dim, ffn) = (e.hidden_size, e.head_dim, e.intermediate_size);
        let (heads, by_head) = (e.heads * dim, rows * e.heads);
        let values = CHANNELS * e.patch_size * e.patch_size;
        let l = &mut self.buffers;
        b.matmul(&self.patch, features, rows, values, &mut l.xb)?;
        b.gather_rows(&l.xb, d, &self.order, &mut l.h)?;
        for places_of in [&self.across, &self.down] {
            b.gather_rows(places, d, places_of, &mut l.xb)?;
            b.add_in_place(&mut l.h, &l.xb, rows * d)?;
        }
        let (_, attn) = l.set_windows(b, &[rows], self.kernel)?;
        for w in &self.layers {
            b.rms_norm(&l.h, &w.norms[0], eps, rows, &mut l.xb)?;
            // Each half of each head turns as a row of its own.
            let into = [d, heads];
            w.q.run(b, &mut l.xb, rows, into, &mut l.qkv)?;
            b.rms_norm(&l.qkv, &w.q_norm, eps, by_head, &mut l.q)?;
            b.rope(&mut l.q, 1, dim / 2, &self.turns, e.theta)?;
            w.k.run(b, &mut l.xb, rows, into, &mut l.qkv)?;
            b.rms_norm(&l.qkv, &w.k_norm, eps, by_head, &mut self.k)?;
            b.rope(&mut self.k, 1, dim / 2, &self.turns, e.theta)?;
            w.v.run(b, &mut l.xb, rows, into, &mut l.qkv)?;
            b.rms_norm(&l.qkv, &self.head_ones, eps, by_head, &mut self.v)?;
            l.attend_apart(b, &self.k, &self.v, &attn)?;
            w.o.run(b, &mut l.att, rows, [heads, d], &mut l.proj)?;
            b.rms_norm(&l.proj, &w.norms[1], eps, rows, &mut l.xb)?;
            b.add_in_place(&mut l.h, &l.xb, rows * d)?;
            b.rms_norm(&l.h, &w.norms[2], eps, rows, &mut l.xb)?;
            w.gate.run(b, &mut l.xb, rows, [d, ffn], &mut self.gate)?;
            w.up.run(b, &mut l.xb, rows, [d, ffn], &mut l.up)?;
            b.gelu(&mut self.gate, rows * ffn, true)?;
            b.mul(&mut self.gate, &l.up, rows * ffn)?;
            w.down.run(b, &mut self.gate, rows, [ffn, d], &mut l.proj)?;
            b.rms_norm(&l.proj, &w.norms[3], eps, rows, &mut l.xb)?;
            b.add_in_place(&mut l.h, &l.xb, rows * d)?;
        }
        Ok(())
    }
}

impl<B: Backend> MediaTower<B> for Gemma4Sight<B> {
    fn encode(&mut self, b: &B, piece: &Piece, features: &[f32]) -> Result<&B::Buffer, ModelError> {
        let wrong = |why: String| Err(ModelError::Batch(format!("{piece:?}: {why}")));
        let c = &self.config;
        let eps = c.eps;
        let tokens = piece.tokens;
        match piece.kind {
            PieceKind::Picture { wide, high } => {
                let (_, pool) = c.patch();
                let whole = wide.is_multiple_of(pool) && high.is_multiple_of(pool);
                if !whole
                    || wide * high != piece.rows
                    || piece.rows != tokens * pool * pool
                    || tokens == 0
                    || tokens > c.most
                    || piece.width != c.patch_values()
                {
                    return wrong(format!(
                        "at most {} tokens of {pool} × {pool} patches",
                        c.most
                    ));
                }
                self.see(b, wide, high, features)?;
                b.rms_norm(&self.pooled, &self.ones, eps, tokens, &mut self.normed)?;
                let d = self.ones.len();
                b.matmul(&self.projection, &self.normed, tokens, d, &mut self.out)?;
            }
            PieceKind::Sound => {
                let (Some(w), Some(ear)) = (&self.sound, &c.ear) else {
                    return wrong("this model reads no sound".to_string());
                };
                let [values, width] = ear.widths();
                let rows = match ear {
                    Hearing::Samples(_) => piece.rows,
                    Hearing::Tower(e) => e.rows(piece.rows),
                };
                if rows != tokens || piece.width != values || tokens > MOST_SOUND {
                    return wrong(format!(
                        "{rows} tokens, at most {MOST_SOUND}, of {values} values"
                    ));
                }
                match &mut self.ear {
                    Some(ear) => {
                        ear.hear(b, features, &mut self.features)?;
                    }
                    None => b.write(features, &mut self.features)?,
                }
                b.rms_norm(
                    &self.features,
                    &self.sound_ones,
                    eps,
                    tokens,
                    &mut self.normed,
                )?;
                b.matmul(w, &self.normed, tokens, width, &mut self.out)?;
            }
        }
        Ok(&self.out)
    }

    fn sees(&self, kind: PieceKind) -> Sees {
        match kind {
            PieceKind::Picture { .. } => self.config.sees,
            PieceKind::Sound => Sees::Before,
        }
    }

    fn name(&self) -> String {
        let sound = self.sound.as_ref().map_or("", |_| ", and sound");
        format!("pictures of up to {} tokens{sound}", self.config.most)
    }
}
