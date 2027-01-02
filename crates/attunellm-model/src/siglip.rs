//! How Gemma 3 and PaliGemma see: SigLIP's vision tower (a picture cut into
//! square patches, each a row: a projection and a learned embedding of its
//! place, then pre-norm layers in which every patch sees every other), and a
//! projector to the decoder's width. Gemma 3 first takes the mean of every
//! 4 × 4 patches and normalizes it: 4,096 patches become 256 tokens.

use attunellm_core::{
    AttentionKernel, AttentionPlan, Backend, Dtype, PagedAttention, Piece, PieceKind, Precision,
    WeightSource,
};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::audio_encoder::{EncoderLayer, LayerBuffers, PAGE, upload_layer};
use crate::error::ModelError;
use crate::media::{MediaTower, Sees};
use crate::whisper::Reader;

/// The colours of a pixel.
const CHANNELS: usize = 3;

/// A vision tower's shape and its projector's.
#[derive(Clone, Debug, PartialEq)]
pub struct SiglipConfig {
    pub hidden_size: usize,
    pub layers: usize,
    pub heads: usize,
    pub intermediate_size: usize,
    /// A picture's pixels on each side, and a patch's.
    pub image_size: usize,
    pub patch_size: usize,
    pub eps: f32,
    /// Patches on each side of the square whose mean is a token.
    pub pool: usize,
    /// Gemma 3's projector normalizes and has no bias.
    pub normed: bool,
    /// The decoder's width.
    pub out: usize,
    /// The whole prompt sees itself, not only the picture (PaliGemma, and what
    /// T5Gemma 2's encoder reads).
    pub whole_prompt: bool,
}

impl SiglipConfig {
    /// The tower of a `config.json`; None if it has none that is SigLIP's.
    pub fn from_json(text: &str) -> Result<Option<Self>, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        let second_t5 = v["model_type"] == "t5gemma2"; // its encoder sees
        let v = if second_t5 { &v["encoder"] } else { &v };
        let (gemma3, pali) = match v["model_type"].as_str() {
            _ if second_t5 => (true, false),
            Some("gemma3" | "shieldgemma2") => (true, false),
            Some("paligemma") => (false, true),
            _ => return Ok(None),
        };
        let c = &v["vision_config"];
        if !c.is_object() {
            return Ok(None);
        }
        let get = |key: &str, default: usize| c[key].as_u64().map_or(default, |n| n as usize);
        let out = v["text_config"]["hidden_size"]
            .as_u64()
            .ok_or_else(|| ModelError::Config("text_config has no hidden_size".to_string()))?;
        match c["hidden_act"].as_str() {
            None | Some("gelu_pytorch_tanh") => {}
            Some(other) => {
                return Err(ModelError::Unsupported(format!(
                    "a vision tower's activation `{other}`"
                )));
            }
        }
        let mut config = Self {
            hidden_size: get("hidden_size", 768),
            layers: get("num_hidden_layers", 12),
            heads: get("num_attention_heads", 12),
            intermediate_size: get("intermediate_size", 3072),
            image_size: get("image_size", 224),
            patch_size: get("patch_size", 16),
            eps: c["layer_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            pool: 1,
            normed: gemma3,
            out: out as usize,
            whole_prompt: pali || second_t5,
        };
        let side = config.image_size / config.patch_size.max(1);
        if gemma3 {
            let tokens = v["mm_tokens_per_image"].as_u64().unwrap_or(256) as usize;
            config.pool = side / tokens.isqrt().max(1);
        }
        if side == 0
            || config.heads == 0
            || config.pool == 0
            || !side.is_multiple_of(config.pool)
            || !config.hidden_size.is_multiple_of(config.heads)
        {
            return Err(ModelError::Config(format!(
                "a vision tower of {side} patches a side, {} heads of {} values",
                config.heads, config.hidden_size
            )));
        }
        Ok(Some(config))
    }

    /// Patches on each side of a picture.
    pub fn side(&self) -> usize {
        self.image_size / self.patch_size
    }

    pub fn patches(&self) -> usize {
        self.side() * self.side()
    }

    /// Values of a patch: every colour of every pixel.
    pub fn patch_values(&self) -> usize {
        CHANNELS * self.patch_size * self.patch_size
    }

    /// A picture's tokens.
    pub fn tokens(&self) -> usize {
        self.patches() / (self.pool * self.pool)
    }
}

/// The projector's weights.
#[derive(Clone, Debug)]
pub struct VisionProjector {
    /// [out][hidden].
    pub matrix: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub norm: Option<Vec<f32>>,
}

/// The tower's weights on the host.
#[derive(Clone, Debug)]
pub struct SiglipWeights {
    /// [hidden][patch values], a patch's values as the features hold them:
    /// row by row, each pixel's colours together.
    pub patch: (Vec<f32>, Vec<f32>),
    /// [patches][hidden].
    pub positions: Vec<f32>,
    pub layers: Vec<EncoderLayer<Vec<f32>>>,
    pub last: (Vec<f32>, Vec<f32>),
    pub projector: VisionProjector,
}

impl SiglipWeights {
    /// What stands before the names of the model's parts and the tower's.
    fn prefixes(source: &dyn WeightSource) -> Option<(&'static str, String)> {
        let has = |p: &str| {
            let name = format!("{p}embeddings.patch_embedding.weight");
            source.tensor_info(&name).is_ok()
        };
        let all = ["", "model.", "model.encoder.", "encoder."].map(|m| {
            ["vision_tower.vision_model.", "vision_tower."].map(|t| (m, format!("{m}{t}")))
        });
        all.into_iter().flatten().find(|(_, p)| has(p))
    }

    /// Whether `source` has such a tower.
    pub fn there(source: &dyn WeightSource) -> bool {
        Self::prefixes(source).is_some()
    }

    /// How many values they are.
    pub fn values(&self) -> usize {
        let layer = |l: &EncoderLayer<Vec<f32>>| {
            [&l.wqkv, &l.wo, &l.fc1, &l.fc2]
                .iter()
                .map(|m| m.len())
                .sum::<usize>()
        };
        self.patch.0.len()
            + self.positions.len()
            + self.layers.iter().map(layer).sum::<usize>()
            + self.projector.matrix.len()
    }

    /// By Hugging Face's names, with or without the `model.` in front and
    /// the `vision_model.` inside that came and went with its versions.
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &SiglipConfig,
    ) -> Result<Self, ModelError> {
        let d = c.hidden_size;
        let (model, tower) = Self::prefixes(source)
            .ok_or_else(|| ModelError::Config("no vision tower in the weights".to_string()))?;
        let reader = |prefix| Reader {
            source,
            registry,
            prefix,
        };
        let r = reader(&tower);
        let mut layers = Vec::with_capacity(c.layers);
        for i in 0..c.layers {
            let p = format!("encoder.layers.{i}");
            let (wqkv, bqkv) = r.qkv(&format!("{p}.self_attn"), d)?;
            let (wo, bo) = r.linear(&format!("{p}.self_attn.out_proj"), d, d)?;
            let (fc1, b1) = r.linear(&format!("{p}.mlp.fc1"), c.intermediate_size, d)?;
            let (fc2, b2) = r.linear(&format!("{p}.mlp.fc2"), d, c.intermediate_size)?;
            layers.push(EncoderLayer {
                ln1: r.ln(&format!("{p}.layer_norm1"), d)?,
                wqkv,
                bqkv,
                wo,
                bo,
                ln2: r.ln(&format!("{p}.layer_norm2"), d)?,
                fc1,
                b1,
                fc2,
                b2,
            });
        }
        let side = c.patch_size;
        let conv = r.get(
            "embeddings.patch_embedding.weight",
            &[d, CHANNELS, side, side],
        )?;
        let prefix = format!("{model}multi_modal_projector.");
        let projector = reader(&prefix);
        let projector = if c.normed {
            let w = projector.get("mm_input_projection_weight", &[d, c.out])?;
            let mut norm = projector.get("mm_soft_emb_norm.weight", &[d])?;
            norm.iter_mut().for_each(|v| *v += 1.0); // Gemma's from 0
            VisionProjector {
                matrix: turned(&w, c.out),
                bias: None,
                norm: Some(norm),
            }
        } else {
            let (matrix, bias) = projector.linear("linear", c.out, d)?;
            VisionProjector {
                matrix,
                bias: Some(bias),
                norm: None,
            }
        };
        Ok(Self {
            patch: (
                colours_last(&conv, side * side),
                r.get("embeddings.patch_embedding.bias", &[d])?,
            ),
            positions: r.get("embeddings.position_embedding.weight", &[c.patches(), d])?,
            layers,
            last: r.ln("post_layernorm", d)?,
            projector,
        })
    }
}

/// A matrix with its rows, of `cols` values each, as columns.
pub(crate) fn turned(w: &[f32], cols: usize) -> Vec<f32> {
    let rows = w.len() / cols;
    let value = |i: usize| w[i % rows * cols + i / rows];
    (0..w.len()).map(value).collect()
}

/// A patch convolution's filters, each colour's `pixels` weights together in
/// the file, with each pixel's colours together.
pub(crate) fn colours_last(conv: &[f32], pixels: usize) -> Vec<f32> {
    conv.chunks_exact(CHANNELS * pixels)
        .flat_map(|filter| turned(filter, pixels))
        .collect()
}

/// The places of a picture's patches, row by row, with those of each
/// `pool` × `pool` square one after another.
pub fn by_squares(wide: usize, high: usize, pool: usize) -> Vec<u32> {
    let mut order = Vec::with_capacity(wide * high);
    for top in (0..high).step_by(pool) {
        for left in (0..wide).step_by(pool) {
            for y in top..(top + pool).min(high) {
                order.extend((left..(left + pool).min(wide)).map(|x| (y * wide + x) as u32));
            }
        }
    }
    order
}

/// The attention kernel for an encoder's windows of up to `rows` rows, and
/// what it stores keys and values as.
pub(crate) fn encoder_attention<B: Backend>(
    b: &B,
    heads: usize,
    head_dim: usize,
    rows: usize,
    precision: Precision,
) -> (AttentionKernel, Dtype) {
    let kv_dtype = match precision.kv_cache {
        Dtype::F32 => Dtype::F32,
        _ => Dtype::F16,
    };
    let shape = PagedAttention {
        n_heads: heads,
        n_kv_heads: heads,
        head_dim,
        page_size: PAGE,
        max_pages: rows.div_ceil(PAGE),
        kernel: AttentionKernel::Reference,
        kv_dtype,
        rules: Default::default(),
    };
    let plan = AttentionPlan::default_for(&b.attention_kernels(), &shape);
    (plan.prefill, kv_dtype)
}

struct DeviceProjector<T> {
    matrix: T,
    bias: Option<T>,
    norm: Option<T>,
}

/// The tower and its projector on a backend, a picture at a time.
pub struct Siglip<B: Backend> {
    config: SiglipConfig,
    patch: (B::Buffer, B::Buffer),
    positions: B::Buffer,
    layers: Vec<EncoderLayer<B::Buffer>>,
    last: (B::Buffer, B::Buffer),
    projector: DeviceProjector<B::Buffer>,
    /// The patches of each square together, where there is a mean to take.
    order: Option<B::Indices>,
    features: B::Buffer,
    pooled: B::Buffer,
    out: B::Buffer,
    buffers: LayerBuffers<B>,
    kernel: AttentionKernel,
}

impl<B: Backend> Siglip<B> {
    pub fn new(
        b: &B,
        config: SiglipConfig,
        w: &SiglipWeights,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let c = &config;
        let (d, rows, tokens) = (c.hidden_size, c.patches(), c.tokens());
        let wd = precision.weights;
        let (kernel, kv) = encoder_attention(b, c.heads, d / c.heads, rows, precision);
        let order = match c.pool {
            1 => None,
            pool => {
                let mut order = b.alloc_indices(rows)?;
                let places = by_squares(c.side(), c.side(), pool);
                b.write_indices(&places, rows as u32, &mut order)?;
                Some(order)
            }
        };
        let upload = |v: &Option<Vec<f32>>| v.as_ref().map(|v| b.upload(v)).transpose();
        Ok(Self {
            patch: (b.upload_as(&w.patch.0, wd)?, b.upload(&w.patch.1)?),
            positions: b.upload(&w.positions)?,
            layers: (w.layers.iter().map(|l| upload_layer(b, l, wd))).collect::<Result<_, _>>()?,
            last: (b.upload(&w.last.0)?, b.upload(&w.last.1)?),
            projector: DeviceProjector {
                matrix: b.upload_as(&w.projector.matrix, wd)?,
                bias: upload(&w.projector.bias)?,
                norm: upload(&w.projector.norm)?,
            },
            order,
            features: b.alloc(rows * c.patch_values())?,
            pooled: b.alloc(tokens * d)?,
            out: b.alloc(tokens * c.out)?,
            buffers: LayerBuffers::new(b, rows, 1, rows, d, c.heads, c.intermediate_size, kv)?,
            kernel,
            config,
        })
    }
}

impl<B: Backend> MediaTower<B> for Siglip<B> {
    fn encode(&mut self, b: &B, piece: &Piece, features: &[f32]) -> Result<&B::Buffer, ModelError> {
        let c = &self.config;
        let (d, rows, tokens) = (c.hidden_size, c.patches(), c.tokens());
        let square = PieceKind::Picture {
            wide: c.side(),
            high: c.side(),
        };
        if piece.kind != square
            || [piece.rows, piece.width, piece.tokens] != [rows, c.patch_values(), tokens]
        {
            return Err(ModelError::Batch(format!(
                "{piece:?}; the model reads pictures of {0} × {0} patches as {tokens} tokens",
                c.side()
            )));
        }
        let l = &mut self.buffers;
        b.write(features, &mut self.features)?;
        let (w, bias) = &self.patch;
        let first = if self.order.is_some() {
            &mut l.xb
        } else {
            &mut l.h
        };
        b.matmul(w, &self.features, rows, c.patch_values(), first)?;
        b.bias_add(first, bias, rows)?;
        b.add_in_place(first, &self.positions, rows * d)?;
        if let Some(order) = &self.order {
            b.gather_rows(&l.xb, d, order, &mut l.h)?;
        }
        let (_, attn) = l.set_windows(b, &[rows], self.kernel)?;
        l.run(b, &self.layers, &self.last, rows, &attn, c.eps, true)?;
        let p = &self.projector;
        let mut seen = &l.xb;
        if c.pool > 1 {
            b.mean_rows(seen, d, c.pool * c.pool, tokens, &mut self.pooled)?;
            seen = &self.pooled;
        }
        if let Some(norm) = &p.norm {
            b.rms_norm(seen, norm, c.eps, tokens, &mut l.h)?;
            seen = &l.h;
        }
        b.matmul(&p.matrix, seen, tokens, d, &mut self.out)?;
        if let Some(bias) = &p.bias {
            b.bias_add(&mut self.out, bias, tokens)?;
        }
        Ok(&self.out)
    }

    fn sees(&self, _: PieceKind) -> Sees {
        Sees::Whole
    }

    fn name(&self) -> String {
        let c = &self.config;
        format!(
            "pictures of {0} × {0} as {1} tokens",
            c.image_size,
            c.tokens()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squares_and_turns() {
        // 4 × 2 patches, 2 × 2 together.
        assert_eq!(by_squares(4, 2, 2), [0, 1, 4, 5, 2, 3, 6, 7]);
        assert_eq!(by_squares(3, 1, 1), [0, 1, 2]);
        assert_eq!(
            turned(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3),
            [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
        // A filter's red, green and blue weights of two pixels.
        assert_eq!(
            colours_last(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2),
            [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
        );
    }

    #[test]
    fn reads_the_towers_of_gemma_3_and_paligemma() {
        let gemma = r#"{"model_type": "gemma3", "mm_tokens_per_image": 256,
            "text_config": {"hidden_size": 2560}, "vision_config": {"hidden_size": 1152,
            "image_size": 896, "intermediate_size": 4304, "num_attention_heads": 16,
            "num_hidden_layers": 27, "patch_size": 14}}"#;
        let c = SiglipConfig::from_json(gemma).unwrap().unwrap();
        assert_eq!((c.side(), c.pool, c.tokens(), c.out), (64, 4, 256, 2560));
        assert!(c.normed && !c.whole_prompt);
        let pali = r#"{"model_type": "paligemma", "text_config": {"hidden_size": 2304},
            "vision_config": {"hidden_size": 1152, "image_size": 448, "patch_size": 14,
            "intermediate_size": 4304, "num_attention_heads": 16, "num_hidden_layers": 27}}"#;
        let c = SiglipConfig::from_json(pali).unwrap().unwrap();
        assert_eq!((c.side(), c.pool, c.tokens()), (32, 1, 1024));
        assert!(!c.normed && c.whole_prompt);
        let text = r#"{"model_type": "gemma3_text", "hidden_size": 640}"#;
        assert_eq!(SiglipConfig::from_json(text).unwrap(), None);
    }
}
