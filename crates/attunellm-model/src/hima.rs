//! Hima (huggingface.co/Prahaladha/hima): Qwen3-ASR's audio encoder, a
//! projector, and a Gemma 3 writer. The writer reads `[bos]`, the projected
//! rows and a learned "start of text" row (then, if a language is given,
//! its label such as `<hindi native>`), and writes greedily: at most
//! `pieces_per_frame` pieces a row plus 8, stopping when the text ends in a
//! loop (`attunellm_core::cut_loop` keeps one copy).
//!
//! Two forms are read:
//! - the release (`model_type` `hima_asr`): `audio_encoder.`, a projector of
//!   three linears (the last two, with nothing between them, are folded into
//!   one here), `start_of_text`, and a writer whose piece table is trimmed:
//!   its rows are the tokenizer ids in `keep_ids`, so prompts are mapped to
//!   rows and the written rows back to ids;
//! - a folder from `tools/convert_hima.py` (`model_type` `hima`, the
//!   training checkpoints before the release): a bridge with a LayerNorm.
//!
//! It runs as a `Qwen3Asr` whose projector is Hima's and whose audio rows
//! are followed by the "start of text" row.

use attunellm_core::{WeightSource, load_f32};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::qwen3_asr::{AudioTowerConfig, AudioTowerWeights, ProjectorWeights, Qwen3AsrConfig};
use crate::weights::{LlamaWeights, tensor};

/// The language labels of the release: code and the name its label uses.
pub const HIMA_LANGUAGES: [(&str, &str); 12] = [
    ("as", "assamese"),
    ("bn", "bengali"),
    ("en", "english"),
    ("gu", "gujarati"),
    ("hi", "hindi"),
    ("kn", "kannada"),
    ("ml", "malayalam"),
    ("mr", "marathi"),
    ("or", "odia"),
    ("pa", "punjabi"),
    ("ta", "tamil"),
    ("te", "telugu"),
];

/// A Hima folder's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct HimaConfig {
    pub tower: AudioTowerConfig,
    pub text: LlamaConfig,
    /// The prompt token the projected rows (and "start of text") take the
    /// place of, as a tokenizer id (a row when the table is trimmed).
    pub audio_token: u32,
    pub bos: u32,
    pub eos: u32,
    pub bridge_hidden: usize,
    pub pieces_per_frame: f32,
    pub most_pieces: usize,
    /// The release: the projector has no LayerNorm and the table is trimmed.
    pub release: bool,
    /// The tokenizer id of each row of a trimmed table (`keep_ids`), once
    /// the weights are read (`set_keep_ids`).
    pub keep_ids: Option<Vec<u32>>,
}

impl HimaConfig {
    pub fn is_hima(config_json: &str) -> bool {
        serde_json::from_str::<Value>(config_json)
            .is_ok_and(|v| matches!(v["model_type"].as_str(), Some("hima") | Some("hima_asr")))
    }

    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        let release = match v["model_type"].as_str() {
            Some("hima_asr") => true,
            Some("hima") => false,
            other => {
                return Err(ModelError::Config(format!(
                    "model_type {other:?} is not hima"
                )));
            }
        };
        let (text_config, tower_value) = if release {
            // The writer is Gemma 3 (a config saved without its type says so).
            let mut writer = v["text_decoder_config"].clone();
            if writer["model_type"].is_null() {
                writer["model_type"] = "gemma3_text".into();
            }
            (
                LlamaConfig::from_json(&writer.to_string())?,
                &v["audio_encoder_config"],
            )
        } else {
            (LlamaConfig::from_json(text)?, &v["audio_config"])
        };
        let mut tower = AudioTowerConfig::from_value(tower_value)?;
        // The projector, not Qwen3-ASR's, feeds the writer.
        tower.output_dim = text_config.hidden_size;
        let td = &v["text_decoder_config"];
        let id = |key: &str| {
            v[key]
                .as_u64()
                .or_else(|| td[key].as_u64())
                .map(|x| x as u32)
                .ok_or_else(|| ModelError::Config(format!("`{key}` missing")))
        };
        let (audio_token, bridge_hidden) = if release {
            (0, tower.d_model)
        } else {
            (
                id("audio_token_id")?,
                v["bridge_hidden"].as_u64().unwrap_or(1024) as usize,
            )
        };
        Ok(Self {
            audio_token,
            bos: id("bos_token_id")?,
            eos: id("eos_token_id")?,
            bridge_hidden,
            pieces_per_frame: v["pieces_per_frame"].as_f64().unwrap_or(1.5) as f32,
            most_pieces: v["most_pieces"].as_u64().unwrap_or(512) as usize,
            tower,
            text: text_config,
            release,
            keep_ids: None,
        })
    }

    /// The trimmed table's tokenizer ids, one per row (from the weights).
    pub fn set_keep_ids(&mut self, keep: Option<Vec<u32>>) -> Result<(), ModelError> {
        if let Some(k) = &keep
            && (k.len() != self.text.vocab_size || !k.contains(&self.eos) || !k.contains(&self.bos))
        {
            return Err(ModelError::Config(format!(
                "keep_ids of {} rows for a table of {}, without the start or end piece",
                k.len(),
                self.text.vocab_size
            )));
        }
        self.keep_ids = keep;
        Ok(())
    }

    /// The row of tokenizer id `id`: itself, or in a trimmed table its row
    /// (an id outside the table takes the end row, as Hima's `rows` does).
    pub fn row_of(&self, id: u32) -> u32 {
        match &self.keep_ids {
            None => id,
            Some(k) => k
                .iter()
                .position(|&x| x == id)
                .or_else(|| k.iter().position(|&x| x == self.eos))
                .unwrap_or(0) as u32,
        }
    }

    /// The tokenizer id of row `row`.
    pub fn id_of(&self, row: u32) -> u32 {
        match &self.keep_ids {
            None => row,
            Some(k) => k.get(row as usize).copied().unwrap_or(self.eos),
        }
    }

    /// The decoder's token for the placeholders: in a trimmed table the end
    /// row, which never stands in a prompt.
    pub fn placeholder(&self) -> u32 {
        if self.keep_ids.is_some() {
            self.row_of(self.eos)
        } else {
            self.audio_token
        }
    }

    /// The `Qwen3Asr` shape it runs as (in the decoder's rows).
    pub fn as_qwen3_asr(&self) -> Qwen3AsrConfig {
        Qwen3AsrConfig {
            tower: self.tower.clone(),
            text: self.text.clone(),
            audio_token: self.placeholder(),
            eos: vec![self.row_of(self.eos)],
        }
    }

    /// The most pieces Hima writes for a clip of `rows` rows.
    pub fn limit(&self, rows: usize) -> usize {
        self.most_pieces
            .min((self.pieces_per_frame * rows as f32) as usize + 8)
    }

    /// The prompt for a clip of `rows` rows, in the decoder's rows: `[bos]`,
    /// a placeholder for each projected row and for "start of text", then
    /// the label's pieces (tokenizer ids).
    pub fn prompt(&self, rows: usize, label: &[u32]) -> Vec<u32> {
        std::iter::once(self.row_of(self.bos))
            .chain(std::iter::repeat_n(self.placeholder(), rows + 1))
            .chain(label.iter().map(|&id| self.row_of(id)))
            .collect()
    }

    /// The label text of a language code (`hi` → `<hindi native>`).
    pub fn label(code: &str) -> Option<String> {
        HIMA_LANGUAGES
            .iter()
            .find(|(c, _)| *c == code)
            .map(|(_, name)| format!("<{name} native>"))
    }
}

/// A Hima folder's weights.
pub struct HimaWeights {
    pub tower: AudioTowerWeights,
    pub bridge: ProjectorWeights,
    pub now_write: Vec<f32>,
    pub decoder: LlamaWeights,
    pub keep_ids: Option<Vec<u32>>,
}

impl HimaWeights {
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &HimaConfig,
    ) -> Result<Self, ModelError> {
        let hidden = c.text.hidden_size;
        let d = c.tower.d_model;
        if !c.release {
            return Ok(Self {
                tower: AudioTowerWeights::load(source, registry, &c.tower, "audio_tower.")?,
                bridge: ProjectorWeights::load_bridge(
                    source,
                    registry,
                    "bridge.",
                    d,
                    c.bridge_hidden,
                    hidden,
                )?,
                now_write: tensor(source, registry, "now_write", &[hidden])?,
                decoder: LlamaWeights::load(source, registry, &c.text)?,
                keep_ids: None,
            });
        }
        // linear_1, GELU, then linear_2 and map with nothing between them:
        // one linear, W = map · linear_2, b = map · b_2 + b_map.
        let mid = source.tensor_info("projector.linear_2.weight")?.shape[0];
        let l1 = (
            tensor(source, registry, "projector.linear_1.weight", &[d, d])?,
            tensor(source, registry, "projector.linear_1.bias", &[d])?,
        );
        let w2 = tensor(source, registry, "projector.linear_2.weight", &[mid, d])?;
        let b2 = tensor(source, registry, "projector.linear_2.bias", &[mid])?;
        let wm = tensor(source, registry, "projector.map.weight", &[hidden, mid])?;
        let bm = load_f32(source, registry, "projector.map.bias")?;
        let mut w = vec![0.0f32; hidden * d];
        let mut b = bm.clone();
        for o in 0..hidden {
            let row = &wm[o * mid..(o + 1) * mid];
            let out = &mut w[o * d..(o + 1) * d];
            for (k, &m) in row.iter().enumerate() {
                b[o] += m * b2[k];
                for (x, &y) in out.iter_mut().zip(&w2[k * d..(k + 1) * d]) {
                    *x += m * y;
                }
            }
        }
        let keep = source
            .int_tensor("keep_ids")
            .ok()
            .map(|k| k.into_iter().map(|x| x as u32).collect());
        Ok(Self {
            tower: AudioTowerWeights::load(source, registry, &c.tower, "audio_encoder.")?,
            bridge: ProjectorWeights {
                l1,
                l2: (w, b),
                ln: None,
            },
            now_write: tensor(source, registry, "start_of_text", &[hidden])?,
            decoder: LlamaWeights::load(source, registry, &c.text)?,
            keep_ids: keep,
        })
    }
}
