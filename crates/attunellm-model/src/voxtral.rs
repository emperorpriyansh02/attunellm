//! Voxtral (Mistral's speech models, as Hugging Face's
//! `VoxtralForConditionalGeneration` stores them): Whisper large-v3's
//! encoder over 30 s windows; a projector that reads every `group` (4)
//! encoder rows side by side as one row (linear, GELU, linear, no biases);
//! and a Llama-family decoder (Ministral 3B in Voxtral Mini) whose audio
//! tokens take the projected rows. A clip of n windows has 375 n audio
//! tokens. The encoder and the projector are the decoder's tower here
//! (`media`), for chats and for writing down what is said alike.

use attunellm_core::{
    AttentionKernel, AttentionPlan, Backend, PagedAttention, Piece, PieceKind, Precision,
    WeightSource,
};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::media::{MediaTower, Sees};
use crate::weights::tensor;
use crate::whisper::{EncoderShape, WhisperEncoder, WhisperEncoderWeights};

/// A Voxtral model's shape (its `config.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct VoxtralConfig {
    pub encoder: EncoderShape,
    pub text: LlamaConfig,
    /// The prompt token the projected rows take the place of.
    pub audio_token: u32,
    /// Encoder rows each audio token reads side by side.
    pub group: usize,
}

fn num(v: &Value, keys: &[&str]) -> Option<usize> {
    keys.iter().find_map(|k| v[*k].as_u64()).map(|n| n as usize)
}

impl VoxtralConfig {
    pub fn is_voxtral(config_json: &str) -> bool {
        serde_json::from_str::<Value>(config_json)
            .is_ok_and(|v| v["model_type"].as_str() == Some("voxtral"))
    }

    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        if v["model_type"].as_str() != Some("voxtral") {
            return Err(ModelError::Config(format!(
                "model_type {} is not voxtral",
                v["model_type"]
            )));
        }
        let a = &v["audio_config"];
        let need = |keys: &[&str]| {
            num(a, keys)
                .ok_or_else(|| ModelError::Config(format!("audio_config has no `{}`", keys[0])))
        };
        for (key, want) in [
            ("activation_function", &a["activation_function"]),
            ("projector_hidden_act", &v["projector_hidden_act"]),
        ] {
            if !matches!(want.as_str(), None | Some("gelu")) {
                return Err(ModelError::Unsupported(format!("{key} {want}")));
            }
        }
        let d = need(&["hidden_size", "d_model"])?;
        // The projector reads `intermediate_size` values: that many / d rows.
        let width = need(&["intermediate_size", "encoder_ffn_dim"])?;
        let encoder = EncoderShape {
            n_mels: num(a, &["num_mel_bins"]).unwrap_or(128),
            d_model: d,
            layers: need(&["num_hidden_layers", "encoder_layers"])?,
            heads: need(&["num_attention_heads", "encoder_attention_heads"])?,
            ffn: width,
            source_positions: num(a, &["max_source_positions"]).unwrap_or(1500),
            eps: 1e-5,
        };
        if d == 0 || !width.is_multiple_of(d) || !encoder.source_positions.is_multiple_of(width / d)
        {
            return Err(ModelError::Config(format!(
                "a projector of {width} values over encoder rows of {d}"
            )));
        }
        Ok(Self {
            group: width / d,
            audio_token: v["audio_token_id"].as_u64().unwrap_or(24) as u32,
            text: LlamaConfig::from_json(text)?,
            encoder,
        })
    }

    /// Audio tokens for one 30 s window.
    pub fn tokens_per_window(&self) -> usize {
        self.encoder.source_positions / self.group
    }
}

/// Windows the encoder reads at a time.
const AT_ONCE: usize = 2;

/// The weights of the encoder and the projector.
pub struct VoxtralEarWeights {
    pub encoder: WhisperEncoderWeights,
    /// [hidden][group · d] and [hidden][hidden].
    pub linear_1: Vec<f32>,
    pub linear_2: Vec<f32>,
}

/// What stands in front of `audio_tower.` and `multi_modal_projector.` in the
/// hub's files, or in a model saved whole.
fn prefix(source: &dyn WeightSource) -> Option<&'static str> {
    let has = |p: &&str| {
        let first = format!("{p}audio_tower.conv1.weight");
        source.tensor_info(&first).is_ok()
    };
    ["", "model."].into_iter().find(has)
}

impl VoxtralEarWeights {
    /// Whether the file has them.
    pub fn there(source: &dyn WeightSource) -> bool {
        prefix(source).is_some()
    }

    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &VoxtralConfig,
    ) -> Result<Self, ModelError> {
        let p = prefix(source)
            .ok_or_else(|| ModelError::Config("no audio tower in the weights".to_string()))?;
        let hidden = c.text.hidden_size;
        let linear = |name: &str, ins: usize| {
            let name = format!("{p}multi_modal_projector.{name}.weight");
            tensor(source, registry, &name, &[hidden, ins])
        };
        let tower = match p {
            "" => "audio_tower.",
            _ => "model.audio_tower.",
        };
        Ok(Self {
            encoder: WhisperEncoderWeights::load(source, registry, &c.encoder, tower)?,
            linear_1: linear("linear_1", c.group * c.encoder.d_model)?,
            linear_2: linear("linear_2", hidden)?,
        })
    }

    /// How many values they are.
    pub fn values(&self) -> usize {
        self.encoder.values() + self.linear_1.len() + self.linear_2.len()
    }
}

/// The encoder and the projector on a backend.
pub struct VoxtralEar<B: Backend> {
    config: VoxtralConfig,
    encoder: WhisperEncoder<B>,
    linear_1: B::Buffer,
    linear_2: B::Buffer,
    /// The rows of the windows read at once, between the projections and after.
    mid: B::Buffer,
    part: B::Buffer,
    /// The rows of the whole clip, as long as the longest so far.
    rows: B::Buffer,
    room: usize,
    kernel: AttentionKernel,
}

impl<B: Backend> VoxtralEar<B> {
    pub fn new(
        b: &B,
        config: VoxtralConfig,
        weights: &VoxtralEarWeights,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let hidden = config.text.hidden_size;
        let tokens = AT_ONCE * config.tokens_per_window();
        let e = &config.encoder;
        let encoder = WhisperEncoder::new(b, &weights.encoder, *e, AT_ONCE, precision)?;
        // The kernel built for prompts, for windows all of whose rows see all.
        let kernel = AttentionPlan::default_for(
            &b.attention_kernels(),
            &PagedAttention {
                n_heads: e.heads,
                n_kv_heads: e.heads,
                head_dim: e.d_model / e.heads,
                page_size: crate::audio_encoder::PAGE,
                max_pages: e.source_positions.div_ceil(crate::audio_encoder::PAGE),
                kernel: AttentionKernel::Reference,
                kv_dtype: precision.kv_cache,
                rules: Default::default(),
            },
        )
        .prefill;
        Ok(Self {
            encoder,
            linear_1: b.upload_as(&weights.linear_1, precision.weights)?,
            linear_2: b.upload_as(&weights.linear_2, precision.weights)?,
            mid: b.alloc(tokens * hidden)?,
            part: b.alloc(tokens * hidden)?,
            rows: b.alloc(tokens * hidden)?,
            room: tokens,
            config,
            kernel,
        })
    }
}

impl<B: Backend> MediaTower<B> for VoxtralEar<B> {
    /// A clip of whole windows, frame by frame.
    fn encode(&mut self, b: &B, piece: &Piece, features: &[f32]) -> Result<&B::Buffer, ModelError> {
        let c = &self.config;
        let (frames, bins) = (c.encoder.frames(), c.encoder.n_mels);
        let (group, hidden) = (c.group, c.text.hidden_size);
        let windows: Vec<&[f32]> = features.chunks_exact((frames * bins).max(1)).collect();
        let tokens = windows.len() * c.tokens_per_window();
        if piece.kind != PieceKind::Sound
            || piece.width != bins
            || piece.rows != windows.len() * frames
            || piece.tokens != tokens
            || tokens == 0
        {
            return Err(ModelError::Batch(format!(
                "a clip of {} frames of {} bins for {} tokens; the model reads whole windows of \
                 {frames} of {bins}",
                piece.rows, piece.width, piece.tokens
            )));
        }
        if tokens > self.room {
            self.rows = b.alloc(tokens * hidden)?;
            self.room = tokens;
        }
        let mut made = 0;
        for windows in windows.chunks(AT_ONCE) {
            let rows = self.encoder.run(b, windows, self.kernel)?;
            // The encoder's rows, `group` side by side, are the projector's.
            let n = rows / group;
            let wide = group * c.encoder.d_model;
            let heard = &self.encoder.buffers.xb;
            b.matmul(&self.linear_1, heard, n, wide, &mut self.mid)?;
            b.gelu(&mut self.mid, n * hidden, false)?;
            b.matmul(&self.linear_2, &self.mid, n, hidden, &mut self.part)?;
            b.copy(&self.part, 0, &mut self.rows, made * hidden, n * hidden)?;
            made += n;
        }
        Ok(&self.rows)
    }

    fn made(&self) -> Option<&B::Buffer> {
        Some(&self.rows)
    }

    fn sees(&self, _: PieceKind) -> Sees {
        Sees::Before
    }

    fn name(&self) -> String {
        let e = &self.config.encoder;
        format!(
            "hears sound (Whisper, {} layers of {})",
            e.layers, e.d_model
        )
    }
}
