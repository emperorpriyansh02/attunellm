//! The `Engine`: one object that opens a model folder (config, weights,
//! tokenizer) and turns a prompt into text. It wires the adapters to the
//! core's use cases; the `attunellm` command and the tests drive it.

// Slice 3 skeleton: delete this comment and the next line once every todo!() is filled in.
#![allow(unused)]

use std::path::Path;
use std::time::Instant;

use attunellm_core::{GenerateError, TextTokenizer, TokenizerError, WeightError, generate};
use attunellm_loader::WeightFile;
use attunellm_model::{Llama, LlamaConfig, ModelError};
use attunellm_quant::DequantRegistry;
use attunellm_tokenizer::HfTokenizer;

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("cannot read {path}: {source}")]
    Read {
        path: String,
        source: std::io::Error,
    },
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error(transparent)]
    Weights(#[from] WeightError),
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
    #[error(transparent)]
    Generate(#[from] GenerateError),
}

/// The result of one prompt.
pub struct Completion {
    pub prompt_ids: Vec<u32>,
    pub ids: Vec<u32>,
    pub text: String,
    pub seconds: f64,
}

pub struct Engine {
    tokenizer: HfTokenizer,
    model: Llama,
    stop: Vec<u32>,
}

/// The end-of-sequence ids in a config: a single number or a list.
fn stop_tokens(config: &serde_json::Value) -> Vec<u32> {
    match &config["eos_token_id"] {
        serde_json::Value::Number(n) => n.as_u64().map(|v| vec![v as u32]).unwrap_or_default(),
        serde_json::Value::Array(list) => list
            .iter()
            .filter_map(|v| v.as_u64())
            .map(|v| v as u32)
            .collect(),
        _ => Vec::new(),
    }
}

fn read(path: &Path) -> Result<String, EngineError> {
    std::fs::read_to_string(path).map_err(|source| EngineError::Read {
        path: path.display().to_string(),
        source,
    })
}

impl Engine {
    /// Opens a Hugging Face model folder: `config.json`, `model.safetensors`
    /// and `tokenizer.json`. Holds at most `max_context` tokens.
    pub fn open(dir: impl AsRef<Path>, max_context: usize) -> Result<Self, EngineError> {
        let dir = dir.as_ref();
        let config_text = read(&dir.join("config.json"))?;
        let config = LlamaConfig::from_json(&config_text)?;
        let raw: serde_json::Value =
            serde_json::from_str(&config_text).map_err(|e| ModelError::Config(e.to_string()))?;
        let file = WeightFile::open(dir.join("model.safetensors"))?;
        let model = Llama::load(
            &file,
            &DequantRegistry::with_defaults(),
            config,
            max_context,
        )?;
        let tokenizer = HfTokenizer::from_file(dir.join("tokenizer.json"))?;
        Ok(Self {
            tokenizer,
            model,
            stop: stop_tokens(&raw),
        })
    }

    /// Encodes the prompt, generates up to `max_new` tokens greedily and decodes them.
    pub fn complete(&mut self, prompt: &str, max_new: usize) -> Result<Completion, EngineError> {
        let prompt_ids = self.tokenizer.encode(prompt)?;
        let start = Instant::now();
        let ids = generate(&mut self.model, &prompt_ids, max_new, &self.stop)?;
        let seconds = start.elapsed().as_secs_f64();
        let text = self.tokenizer.decode(&ids)?;
        Ok(Completion {
            prompt_ids,
            ids,
            text,
            seconds,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_one_or_many_stop_tokens() {
        assert_eq!(
            stop_tokens(&serde_json::json!({"eos_token_id": 0})),
            vec![0]
        );
        assert_eq!(
            stop_tokens(&serde_json::json!({"eos_token_id": [2, 7]})),
            vec![2, 7]
        );
        assert!(stop_tokens(&serde_json::json!({})).is_empty());
    }

    #[test]
    fn a_missing_folder_is_a_read_error() {
        assert!(matches!(
            Engine::open("no/such/model", 64),
            Err(EngineError::Read { .. })
        ));
    }
}
