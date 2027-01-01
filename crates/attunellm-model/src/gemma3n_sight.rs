//! How Gemma 3n sees and hears: a MobileNetV5 (`mobilenet`) makes 256 tokens of
//! a picture of 768 pixels a side, and a conformer (`gemma_audio`) up to 188 of
//! a clip, which are filled up to 188 with the row of a token that says so.
//! Each of the two has an embedder: a norm, a matrix to the decoder's width,
//! and a norm without weights.
//!
//! The tokens that close a picture or a clip are in the embedders' tables, not
//! the decoder's. So a piece's rows here end with its closing token's.

use attunellm_core::{Backend, Piece, PieceKind, Precision, WeightSource};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::error::ModelError;
use crate::gemma_audio::{Ear, EarShape, EarWeights};
use crate::gemma4_sight::MOST_SOUND;
use crate::media::{MediaTower, Sees};
use crate::mobilenet::{MobileNet, MobileNetWeights};
use crate::weights::{has_tensor, tensor};

const EYE: &str = "model.vision_tower.timm_model.";
const EAR: &str = "model.audio_tower.";

/// What a Gemma 3n sees and hears with.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma3nSightConfig {
    /// The decoder's width.
    pub out: usize,
    /// Pixels on a picture's side, and the tokens of a picture.
    pub side: usize,
    pub tokens: usize,
    /// Channels the vision network gives a token.
    pub channels: usize,
    pub ear: EarShape,
    /// The tokens of a clip, however long.
    pub clip: usize,
    /// Rows of each embedder's table, and in it the closing token's.
    tables: [Table; 2],
    /// The row of the sound's that fills up a clip.
    fill: usize,
    eps: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Table {
    rows: usize,
    end: usize,
}

impl Gemma3nSightConfig {
    /// Tokens of a picture and of a clip, each with the one that closes it.
    pub fn piece_tokens(&self) -> [usize; 2] {
        [self.tokens + 1, self.clip + 1]
    }

    /// From a model's `config.json`; None for other models and for one without
    /// towers.
    pub fn from_json(text: &str) -> Result<Option<Self>, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        let (eye, sound) = (&v["vision_config"], &v["audio_config"]);
        if v["model_type"] != "gemma3n" || !eye.is_object() || !sound.is_object() {
            return Ok(None);
        }
        let name = eye["architecture"]
            .as_str()
            .unwrap_or("mobilenetv5_300m_enc");
        let Some(ear) = EarShape::from_json(sound)?.filter(|_| name.starts_with("mobilenetv5"))
        else {
            return Err(ModelError::Unsupported(format!("a Gemma 3n with {name}")));
        };
        let get =
            |v: &Value, key: &str, default: usize| v[key].as_u64().map_or(default, |n| n as usize);
        let table = |tower: &Value, offset: usize, end: &str| {
            let first = get(tower, "vocab_offset", offset);
            Table {
                rows: get(tower, "vocab_size", 128),
                end: get(&v, end, first).saturating_sub(first),
            }
        };
        let out = v["text_config"]["hidden_size"].as_u64();
        let config = Self {
            out: out.ok_or_else(|| ModelError::Config("no text_config.hidden_size".into()))?
                as usize,
            // As timm has it, which the file does not say.
            side: get(eye, "image_size", 768),
            tokens: get(&v, "vision_soft_tokens_per_image", 256),
            channels: get(eye, "hidden_size", 2048),
            clip: get(&v, "audio_soft_tokens_per_image", 188),
            tables: [
                table(eye, 262_144, "eoi_token_id"),
                table(sound, 262_272, "eoa_token_id"),
            ],
            fill: get(sound, "vocab_size", 128).saturating_sub(1),
            eps: eye["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            ear,
        };
        let root = config.tokens.isqrt();
        if root * root != config.tokens || config.tables.iter().any(|t| t.end >= t.rows) {
            return Err(ModelError::Unsupported(format!(
                "pictures of {} tokens, closed by {:?}",
                config.tokens, config.tables
            )));
        }
        Ok(Some(config))
    }
}

/// What makes a tower's rows the decoder's (`T`: host vectors or device
/// buffers).
#[derive(Clone, Debug)]
pub struct Embedder<T> {
    norm: T,
    /// [out][channels].
    matrix: T,
    /// Rows of the decoder's that are always the same: those a clip is filled
    /// up with, one fewer than its tokens, then the closing token's; of a
    /// picture, that alone.
    fixed: T,
}

/// The towers' weights on the host.
#[derive(Clone, Debug)]
pub struct Gemma3nSightWeights {
    eye: MobileNetWeights<Vec<f32>>,
    picture: Embedder<Vec<f32>>,
    ear: EarWeights,
    sound: Embedder<Vec<f32>>,
}

/// `x` by its root mean square, times `w`.
fn rms_norm(x: &[f32], w: impl Fn(usize) -> f32, eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32;
    let inv = (mean + eps).sqrt().recip();
    x.iter().enumerate().map(|(i, v)| v * inv * w(i)).collect()
}

/// The embedder at `p`, whose fixed rows are `fixed` of its table.
fn load_embedder(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    p: &str,
    [out, channels, rows]: [usize; 3],
    fixed: &[usize],
    eps: f32,
) -> Result<Embedder<Vec<f32>>, ModelError> {
    let get =
        |name: &str, shape: &[usize]| tensor(source, registry, &format!("{p}{name}.weight"), shape);
    let matrix = get("embedding_projection", &[out, channels])?;
    let table = get("embedding", &[rows, channels])?;
    let norm = get("hard_embedding_norm", &[channels])?;
    let row = |&i: &usize| {
        let x = rms_norm(&table[i * channels..][..channels], |i| norm[i], eps);
        let y = matrix.chunks_exact(channels).map(|w| {
            let products = w.iter().zip(&x).map(|(w, x)| f64::from(w * x));
            products.sum::<f64>() as f32
        });
        rms_norm(&y.collect::<Vec<f32>>(), |_| 1.0, eps)
    };
    let (fill, end) = fixed.split_at(fixed.len().saturating_sub(1));
    let first = fill.first().map(row).unwrap_or_default();
    Ok(Embedder {
        norm: get("soft_embedding_norm", &[channels])?,
        fixed: [first.repeat(fill.len()), end.iter().flat_map(row).collect()].concat(),
        matrix,
    })
}

impl Gemma3nSightWeights {
    /// Whether `source` has them: a text-only copy keeps its config.
    pub fn there(source: &dyn WeightSource) -> bool {
        has_tensor(source, &format!("{EYE}conv_stem.conv.weight"))
    }

    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &Gemma3nSightConfig,
    ) -> Result<Self, ModelError> {
        let [eye, ear] = c.tables;
        let embedder = |name: &str, channels, rows, fixed: &[usize]| {
            let p = format!("model.embed_{name}.");
            load_embedder(source, registry, &p, [c.out, channels, rows], fixed, c.eps)
        };
        let mut clip = vec![c.fill; c.clip];
        clip.push(ear.end);
        Ok(Self {
            eye: MobileNetWeights::load(source, registry, EYE, c.channels)?,
            picture: embedder("vision", c.channels, eye.rows, &[eye.end])?,
            ear: EarWeights::load(source, registry, EAR, &c.ear)?,
            sound: embedder("audio", c.ear.out, ear.rows, &clip)?,
        })
    }

    /// How many values they are.
    pub fn values(&self) -> usize {
        let matrices = self.picture.matrix.len() + self.sound.matrix.len();
        self.eye.values() + self.ear.values() + matrices
    }
}

/// The towers on a backend, a picture or clip at a time.
pub struct Gemma3nSight<B: Backend> {
    config: Gemma3nSightConfig,
    eye: MobileNet<B>,
    picture: Embedder<B::Buffer>,
    ear: Ear<B>,
    sound: Embedder<B::Buffer>,
    /// A clip's rows, and a piece's normed and in the decoder's width.
    heard: B::Buffer,
    normed: B::Buffer,
    wide: B::Buffer,
    ones: B::Buffer,
    out: B::Buffer,
}

impl<B: Backend> Gemma3nSight<B> {
    pub fn new(
        b: &B,
        config: Gemma3nSightConfig,
        w: &Gemma3nSightWeights,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let c = &config;
        let embedder = |e: &Embedder<Vec<f32>>| {
            Ok::<_, ModelError>(Embedder {
                norm: b.upload(&e.norm)?,
                matrix: b.upload_as(&e.matrix, precision.weights)?,
                fixed: b.upload(&e.fixed)?,
            })
        };
        let heard = c.ear.out * MOST_SOUND.div_ceil(c.ear.keep);
        let rows = c.tokens.max(c.clip).max(MOST_SOUND.div_ceil(c.ear.keep));
        Ok(Self {
            eye: MobileNet::new(b, &w.eye, c.side, c.tokens.isqrt(), precision)?,
            picture: embedder(&w.picture)?,
            ear: Ear::new(b, c.ear.clone(), &w.ear, MOST_SOUND, precision)?,
            sound: embedder(&w.sound)?,
            normed: b.alloc((c.tokens * c.channels).max(heard))?,
            heard: b.alloc(heard)?,
            wide: b.alloc(rows * c.out)?,
            ones: b.upload(&vec![1.0; c.out])?,
            out: b.alloc((rows + 1) * c.out)?,
            config,
        })
    }
}

impl<B: Backend> MediaTower<B> for Gemma3nSight<B> {
    fn encode(&mut self, b: &B, piece: &Piece, features: &[f32]) -> Result<&B::Buffer, ModelError> {
        let c = &self.config;
        let wrong = |why: String| Err(ModelError::Batch(format!("{piece:?}: {why}")));
        // The tower's rows, normed; how many; and how many the piece has in
        // all.
        let (e, rows, channels, tokens) = match piece.kind {
            PieceKind::Picture { wide, high } => {
                let fits = [wide, high] == [c.side; 2]
                    && piece.width == 3
                    && piece.rows == wide * high
                    && piece.tokens == c.tokens + 1;
                if !fits {
                    return wrong(format!("pictures here have {} pixels a side", c.side));
                }
                let rows = self.eye.see(b, features)?;
                let root = (c.channels as f32).sqrt();
                b.scale(rows, c.tokens * c.channels, root)?;
                b.rms_norm(rows, &self.picture.norm, c.eps, c.tokens, &mut self.normed)?;
                (&self.picture, c.tokens, c.channels, c.tokens + 1)
            }
            PieceKind::Sound => {
                let rows = c.ear.rows(piece.rows);
                let fits = (1..=c.clip).contains(&rows)
                    && piece.width == c.ear.bins
                    && piece.tokens == c.clip + 1;
                if !fits {
                    return wrong(format!("clips here have up to {} tokens", c.clip));
                }
                self.ear.hear(b, features, &mut self.heard)?;
                b.rms_norm(&self.heard, &self.sound.norm, c.eps, rows, &mut self.normed)?;
                (&self.sound, rows, c.ear.out, c.clip + 1)
            }
        };
        b.matmul(&e.matrix, &self.normed, rows, channels, &mut self.wide)?;
        b.rms_norm(&self.wide, &self.ones, c.eps, rows, &mut self.out)?;
        let fixed = tokens - rows;
        // Counted from the end: a longer clip leaves fewer to fill.
        let all = match piece.kind {
            PieceKind::Picture { .. } => 1,
            PieceKind::Sound => c.clip + 1,
        };
        let d = c.out;
        b.copy(
            &e.fixed,
            (all - fixed) * d,
            &mut self.out,
            rows * d,
            fixed * d,
        )?;
        Ok(&self.out)
    }

    fn sees(&self, _: PieceKind) -> Sees {
        Sees::Before
    }

    fn name(&self) -> String {
        format!("pictures of {} tokens, and sound", self.config.tokens)
    }
}
