//! Speech recognition: a Whisper model folder on the CPU or a GPU, with its
//! front end (audio file to log-mel windows, each a request with its
//! prompt) and its text end (tokens to a transcript).
//!
//! Audio longer than one window (30 s) is cut into windows that are
//! transcribed side by side and joined.

use std::path::Path;
use std::sync::Arc;

use attunellm_audio::{LogMel, decode, resample};
use attunellm_core::{
    Backend, BatchLanguageModel, Dtype, Event, Media, Precision, Request, SamplingParams,
    Scheduler, SchedulerConfig,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::open_model_weights;
use attunellm_model::{
    ModelError, Task, Whisper, WhisperConfig, WhisperGeneration, WhisperLayout, WhisperWeights,
};
use attunellm_quant::DequantRegistry;
use attunellm_tokenizer::HfTokenizer;

use crate::{Device, EngineError, PrecisionChoice, read};

/// Whether `dir` holds a speech model (Whisper).
pub fn is_speech_model(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json")).is_ok_and(|t| WhisperConfig::is_whisper(&t))
}

fn audio_error(e: impl std::fmt::Display) -> EngineError {
    EngineError::Model(ModelError::Config(format!("audio: {e}")))
}

/// Everything of a speech model but its weights: what turns audio into
/// requests and tokens into text. The HTTP handlers share one.
pub struct SpeechFront {
    pub generation: WhisperGeneration,
    pub mel: LogMel,
    tokenizer: HfTokenizer,
    max_context: usize,
}

impl SpeechFront {
    pub fn open(dir: &Path) -> Result<Self, EngineError> {
        let config = WhisperConfig::from_json(&read(&dir.join("config.json"))?)?;
        let generation = WhisperGeneration::from_json(&read(&dir.join("generation_config.json"))?)?;
        let mel = match std::fs::read_to_string(dir.join("preprocessor_config.json")) {
            Ok(text) => LogMel::from_preprocessor_json(&text).map_err(audio_error)?,
            Err(_) => LogMel::whisper(config.n_mels, 30),
        };
        if mel.n_mels != config.n_mels || mel.frames() != config.frames() {
            return Err(audio_error(format!(
                "the preprocessor makes {} frames of {} bins; the model reads {} of {}",
                mel.frames(),
                mel.n_mels,
                config.frames(),
                config.n_mels
            )));
        }
        Ok(Self {
            generation,
            mel,
            tokenizer: HfTokenizer::from_file(dir.join("tokenizer.json"))?,
            max_context: config.target_positions,
        })
    }

    /// A file's audio (WAV, FLAC, MP3, Ogg) as mono samples at the model's
    /// rate.
    pub fn load_audio(&self, bytes: &[u8]) -> Result<Vec<f32>, EngineError> {
        let pcm = decode(bytes).map_err(audio_error)?;
        Ok(resample(&pcm.samples, pcm.rate, self.mel.rate))
    }

    /// Seconds of audio in `samples`.
    pub fn seconds(&self, samples: &[f32]) -> f64 {
        samples.len() as f64 / f64::from(self.mel.rate)
    }

    /// One request per window of `samples`, in order, with ids from
    /// `next_id`: the window's features and the decoder prompt.
    pub fn requests(
        &self,
        samples: &[f32],
        language: Option<&str>,
        task: Task,
        sampling: SamplingParams,
        mut next_id: impl FnMut() -> usize,
    ) -> Result<Vec<Request>, EngineError> {
        let prompt = self.generation.prompt(language, task)?;
        let max_new = self.max_context.saturating_sub(prompt.len()).max(1);
        let windows: Vec<&[f32]> = if samples.is_empty() {
            vec![samples]
        } else {
            self.mel.windows(samples).collect()
        };
        Ok(windows
            .into_iter()
            .map(|w| Request {
                id: next_id(),
                prompt: prompt.clone(),
                max_new,
                stop: vec![self.generation.eos],
                sampling,
                media: Some(Arc::new(Media {
                    features: self.mel.features(w),
                    frames: self.mel.frames(),
                    bins: self.mel.n_mels,
                })),
            })
            .collect())
    }

    /// A window's text: its tokens without the special ones.
    pub fn text(&self, tokens: &[u32]) -> Result<String, EngineError> {
        Ok(self.tokenizer.decode_text(tokens)?)
    }
}

fn build<B: Backend + 'static>(
    backend: B,
    config: WhisperConfig,
    weights: &WhisperWeights,
    layout: WhisperLayout,
    precision: Precision,
    generation: &WhisperGeneration,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    let name = backend.name();
    let mut model = Whisper::new(backend, config, weights, layout, precision)?;
    model.set_suppression(&generation.suppress, &generation.begin_suppress)?;
    Ok((Box::new(model), name))
}

#[cfg(feature = "cuda")]
fn build_cuda(
    config: WhisperConfig,
    weights: &WhisperWeights,
    layout: WhisperLayout,
    precision: Precision,
    generation: &WhisperGeneration,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    let backend = attunellm_cuda::CudaBackend::new()?;
    build(backend, config, weights, layout, precision, generation)
}

#[cfg(not(feature = "cuda"))]
fn build_cuda(
    _: WhisperConfig,
    _: &WhisperWeights,
    _: WhisperLayout,
    _: Precision,
    _: &WhisperGeneration,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    Err(EngineError::NoCuda)
}

/// Opens the model of `dir` on `device` (f16 on a GPU, f32 on the CPU unless
/// told otherwise), its suppressed tokens set. Returns it with a line that
/// describes it.
pub fn open_model(
    dir: &Path,
    device: Device,
    precision: PrecisionChoice,
    layout: WhisperLayout,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    let config = WhisperConfig::from_json(&read(&dir.join("config.json"))?)?;
    let generation = WhisperGeneration::from_json(&read(&dir.join("generation_config.json"))?)?;
    let precision = match (precision, device) {
        (PrecisionChoice::Fixed(p), _) => p,
        (PrecisionChoice::Auto, Device::Cuda) => Precision::all(Dtype::F16),
        (PrecisionChoice::Auto, Device::Cpu) => Precision::default(),
    };
    if device == Device::Cuda && !cfg!(feature = "cuda") {
        return Err(EngineError::NoCuda);
    }
    let file = open_model_weights(dir)?;
    let weights = WhisperWeights::load(file.as_ref(), &DequantRegistry::with_defaults(), &config)?;
    let shape = format!(
        "Whisper ({} + {} layers, d_model {}, {} mel bins{})",
        config.encoder_layers,
        config.decoder_layers,
        config.d_model,
        config.n_mels,
        if generation.multilingual {
            ", multilingual"
        } else {
            ", English only"
        }
    );
    let (model, on) = match device {
        Device::Cpu => build(CpuBackend, config, &weights, layout, precision, &generation)?,
        Device::Cuda => build_cuda(config, &weights, layout, precision, &generation)?,
    };
    let description = format!(
        "{shape} on {on}, {} weights, {} KV cache, up to {} sequences, {} windows a step",
        precision.weights.name(),
        precision.kv_cache.name(),
        model.max_batch(),
        model.max_media(),
    );
    Ok((model, description))
}

/// Transcribes (or translates) every audio, all at once through the
/// scheduler, and returns each one's text.
pub fn transcribe(
    model: &mut dyn BatchLanguageModel,
    front: &SpeechFront,
    audios: &[Vec<f32>],
    language: Option<&str>,
    task: Task,
    sampling: SamplingParams,
) -> Result<Vec<String>, EngineError> {
    let mut scheduler = Scheduler::new(SchedulerConfig::for_model(model));
    let mut owner = Vec::new();
    for (k, samples) in audios.iter().enumerate() {
        let mut next = owner.len();
        let requests = front.requests(samples, language, task, sampling, || {
            next += 1;
            next - 1
        })?;
        for r in requests {
            owner.push(k);
            scheduler.submit(r)?;
        }
    }
    let mut tokens = vec![Vec::new(); owner.len()];
    while !scheduler.is_idle() {
        for e in scheduler.step(model)? {
            if let Event::Finished { id, tokens: t, .. } = e {
                tokens[*id] = t.clone();
            }
        }
    }
    let mut texts = vec![String::new(); audios.len()];
    for (id, t) in tokens.iter().enumerate() {
        texts[owner[id]].push_str(&front.text(t)?);
    }
    Ok(texts.into_iter().map(|t| t.trim().to_string()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn tiny() -> PathBuf {
        [
            env!("CARGO_MANIFEST_DIR"),
            "..",
            "attunellm-model",
            "tests",
            "fixtures",
            "tiny_whisper",
        ]
        .iter()
        .collect()
    }

    #[test]
    fn a_whisper_folder_is_a_speech_model() {
        assert!(is_speech_model(&tiny()));
        assert!(!is_speech_model(Path::new("no/such/folder")));
    }
}
