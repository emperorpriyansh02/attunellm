//! The `Engine`: one object that opens a model folder (config, weights,
//! tokenizer) and turns a prompt into text on a chosen device. It wires the
//! adapters to the core's use cases; the `attunellm` command and the tests
//! drive it.

// Slice 4 skeleton: delete this comment and the next line once every todo!() is filled in.
#![allow(unused)]

use std::path::Path;
use std::time::Instant;

use attunellm_core::{
    Backend, BackendError, GenerateError, LanguageModel, TextTokenizer, TokenizerError,
    WeightError, generate,
};
use attunellm_cpu::CpuBackend;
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
    #[error(transparent)]
    Backend(#[from] BackendError),
    #[error("unknown device `{0}`: use cpu or cuda")]
    UnknownDevice(String),
    #[error("this build has no CUDA support: rebuild with `--features cuda`")]
    NoCuda,
}

/// Where the model runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda,
}

impl std::str::FromStr for Device {
    type Err = EngineError;

    fn from_str(s: &str) -> Result<Self, EngineError> {
        match s {
            "cpu" => Ok(Device::Cpu),
            "cuda" => Ok(Device::Cuda),
            other => Err(EngineError::UnknownDevice(other.to_string())),
        }
    }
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
    model: Box<dyn LanguageModel>,
    device: String,
    stop: Vec<u32>,
}

/// Loads the weights onto `backend`. Generic over the backend, boxed behind
/// the `LanguageModel` port so the engine holds any of them.
fn load_on<B: Backend + 'static>(
    backend: B,
    file: &WeightFile,
    config: LlamaConfig,
    max_context: usize,
) -> Result<(Box<dyn LanguageModel>, String), EngineError> {
    let name = backend.name();
    let registry = DequantRegistry::with_defaults();
    let model = Llama::load(backend, file, &registry, config, max_context)?;
    Ok((Box::new(model), name))
}

#[cfg(feature = "cuda")]
fn load_on_cuda(
    file: &WeightFile,
    config: LlamaConfig,
    max_context: usize,
) -> Result<(Box<dyn LanguageModel>, String), EngineError> {
    load_on(
        attunellm_cuda::CudaBackend::new()?,
        file,
        config,
        max_context,
    )
}

#[cfg(not(feature = "cuda"))]
fn load_on_cuda(
    _: &WeightFile,
    _: LlamaConfig,
    _: usize,
) -> Result<(Box<dyn LanguageModel>, String), EngineError> {
    Err(EngineError::NoCuda)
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
    /// and `tokenizer.json`, on `device`. Holds at most `max_context` tokens.
    pub fn open(
        dir: impl AsRef<Path>,
        max_context: usize,
        device: Device,
    ) -> Result<Self, EngineError> {
        let dir = dir.as_ref();
        let config_text = read(&dir.join("config.json"))?;
        let config = LlamaConfig::from_json(&config_text)?;
        let raw: serde_json::Value =
            serde_json::from_str(&config_text).map_err(|e| ModelError::Config(e.to_string()))?;
        let file = WeightFile::open(dir.join("model.safetensors"))?;
        let (model, device) = match device {
            Device::Cpu => load_on(CpuBackend, &file, config, max_context)?,
            Device::Cuda => load_on_cuda(&file, config, max_context)?,
        };
        let tokenizer = HfTokenizer::from_file(dir.join("tokenizer.json"))?;
        Ok(Self {
            tokenizer,
            model,
            device,
            stop: stop_tokens(&raw),
        })
    }

    /// The device the model runs on, as its backend names it.
    pub fn device(&self) -> &str {
        &self.device
    }

    /// Encodes the prompt, generates up to `max_new` tokens greedily and decodes them.
    pub fn complete(&mut self, prompt: &str, max_new: usize) -> Result<Completion, EngineError> {
        let prompt_ids = self.tokenizer.encode(prompt)?;
        let start = Instant::now();
        let ids = generate(self.model.as_mut(), &prompt_ids, max_new, &self.stop)?;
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
    fn reads_a_device_name() {
        assert_eq!("cpu".parse::<Device>().unwrap(), Device::Cpu);
        assert_eq!("cuda".parse::<Device>().unwrap(), Device::Cuda);
        assert!(matches!(
            "tpu".parse::<Device>(),
            Err(EngineError::UnknownDevice(d)) if d == "tpu"
        ));
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cuda_without_the_feature_is_a_clear_error() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../attunellm-model/tests/fixtures/tiny_llama"
        );
        let config_and_weights_only = Engine::open(dir, 64, Device::Cuda);
        assert!(matches!(config_and_weights_only, Err(EngineError::NoCuda)));
    }

    #[test]
    fn a_missing_folder_is_a_read_error() {
        assert!(matches!(
            Engine::open("no/such/model", 64, Device::Cpu),
            Err(EngineError::Read { .. })
        ));
    }
}
