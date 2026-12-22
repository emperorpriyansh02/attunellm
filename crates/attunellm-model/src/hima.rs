//! Hima (github.com/Prahaladha-Reddy/hima): Qwen3-ASR's audio tower (its
//! "ears"), a bridge (linear, GELU, linear, LayerNorm) and a Gemma 3
//! writer, read from a folder `tools/convert_hima.py` writes. The writer
//! reads `[bos]`, the bridged rows and a learned "now write" row, then
//! writes greedily: at most `pieces_per_frame` pieces a row plus 8, and it
//! stops when the text ends in a loop, keeping one copy
//! (`attunellm_core::cut_loop`).
//!
//! It runs as a `Qwen3Asr` whose projector is the bridge and whose audio
//! rows are followed by the "now write" row.

use attunellm_core::{WeightSource, load_f32};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::qwen3_asr::{AudioTowerConfig, AudioTowerWeights, ProjectorWeights, Qwen3AsrConfig};
use crate::weights::LlamaWeights;

/// A converted Hima folder's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct HimaConfig {
    pub tower: AudioTowerConfig,
    pub text: LlamaConfig,
    /// The prompt token the bridged rows (and "now write") take the place of.
    pub audio_token: u32,
    pub bos: u32,
    pub eos: u32,
    pub bridge_hidden: usize,
    pub pieces_per_frame: f32,
    pub most_pieces: usize,
}

impl HimaConfig {
    pub fn is_hima(config_json: &str) -> bool {
        serde_json::from_str::<Value>(config_json)
            .is_ok_and(|v| v["model_type"].as_str() == Some("hima"))
    }

    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        if v["model_type"].as_str() != Some("hima") {
            return Err(ModelError::Config(format!(
                "model_type {} is not hima",
                v["model_type"]
            )));
        }
        let text_config = LlamaConfig::from_json(text)?;
        let mut tower = AudioTowerConfig::from_value(&v["audio_config"])?;
        // The bridge, not Qwen3-ASR's projector, feeds the writer.
        tower.output_dim = text_config.hidden_size;
        let id = |key: &str| {
            v[key]
                .as_u64()
                .map(|x| x as u32)
                .ok_or_else(|| ModelError::Config(format!("`{key}` missing")))
        };
        Ok(Self {
            audio_token: id("audio_token_id")?,
            bos: id("bos_token_id")?,
            eos: id("eos_token_id")?,
            bridge_hidden: v["bridge_hidden"].as_u64().unwrap_or(1024) as usize,
            pieces_per_frame: v["pieces_per_frame"].as_f64().unwrap_or(1.5) as f32,
            most_pieces: v["most_pieces"].as_u64().unwrap_or(512) as usize,
            tower,
            text: text_config,
        })
    }

    /// The `Qwen3Asr` shape it runs as.
    pub fn as_qwen3_asr(&self) -> Qwen3AsrConfig {
        Qwen3AsrConfig {
            tower: self.tower.clone(),
            text: self.text.clone(),
            audio_token: self.audio_token,
            eos: vec![self.eos],
        }
    }

    /// The most pieces Hima writes for a clip of `rows` rows.
    pub fn limit(&self, rows: usize) -> usize {
        self.most_pieces
            .min((self.pieces_per_frame * rows as f32) as usize + 8)
    }

    /// The prompt for a clip of `rows` rows: `[bos]`, then a placeholder for
    /// each bridged row and for "now write".
    pub fn prompt(&self, rows: usize) -> Vec<u32> {
        std::iter::once(self.bos)
            .chain(std::iter::repeat_n(self.audio_token, rows + 1))
            .collect()
    }
}

/// A converted Hima folder's weights.
pub struct HimaWeights {
    pub tower: AudioTowerWeights,
    pub bridge: ProjectorWeights,
    pub now_write: Vec<f32>,
    pub decoder: LlamaWeights,
}

impl HimaWeights {
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &HimaConfig,
    ) -> Result<Self, ModelError> {
        let hidden = c.text.hidden_size;
        let info = source.tensor_info("now_write")?;
        if info.shape != [hidden] {
            return Err(ModelError::Shape {
                name: "now_write".to_string(),
                expected: vec![hidden],
                got: info.shape.clone(),
            });
        }
        Ok(Self {
            tower: AudioTowerWeights::load(source, registry, &c.tower, "audio_tower.")?,
            bridge: ProjectorWeights::load_bridge(
                source,
                registry,
                "bridge.",
                c.tower.d_model,
                c.bridge_hidden,
                hidden,
            )?,
            now_write: load_f32(source, registry, "now_write")?,
            decoder: LlamaWeights::load(source, registry, &c.text)?,
        })
    }
}
