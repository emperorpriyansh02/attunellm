//! Speech recognition: a Whisper or Qwen3-ASR model folder on the CPU or a
//! GPU, with its front end (audio file to log-mel windows, each a request
//! with its prompt) and its text end (tokens to a transcript).
//!
//! Audio longer than one window (30 s) is cut into windows that are
//! transcribed side by side and joined.

use std::path::Path;
use std::sync::Arc;

use attunellm_audio::{LogMel, decode, resample};
use attunellm_core::TextTokenizer;
use attunellm_core::{
    Backend, BatchLanguageModel, Dtype, Event, Media, Precision, Request, SamplingParams,
    Scheduler, SchedulerConfig,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::open_model_weights;
use attunellm_model::{
    AudioTowerConfig, AudioTowerWeights, KvLayout, LlamaWeights, ModelError, ProjectorWeights,
    Qwen3Asr, Qwen3AsrConfig, Task, Whisper, WhisperConfig, WhisperGeneration, WhisperLayout,
    WhisperWeights,
};

use crate::server::chat::ChatTemplate;
use attunellm_quant::DequantRegistry;
use attunellm_tokenizer::HfTokenizer;

use crate::{Device, EngineError, PrecisionChoice, read};

/// Whether `dir` holds a speech model (Whisper or Qwen3-ASR).
pub fn is_speech_model(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .is_ok_and(|t| WhisperConfig::is_whisper(&t) || Qwen3AsrConfig::is_qwen3_asr(&t))
}

/// Seconds in a window: longer audio is cut into windows this long.
pub const WINDOW_SECONDS: usize = 30;

/// Qwen3-ASR's least samples a clip is padded to (half a second).
const QWEN3_ASR_MIN_SAMPLES: usize = 8000;

/// The languages Qwen3-ASR names in its forced prefix, by code (as
/// transformers' processor has them).
const QWEN3_ASR_LANGUAGES: [(&str, &str); 30] = [
    ("ar", "Arabic"),
    ("yue", "Cantonese"),
    ("zh", "Chinese"),
    ("cs", "Czech"),
    ("da", "Danish"),
    ("nl", "Dutch"),
    ("en", "English"),
    ("fil", "Filipino"),
    ("fi", "Finnish"),
    ("fr", "French"),
    ("de", "German"),
    ("el", "Greek"),
    ("hi", "Hindi"),
    ("hu", "Hungarian"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("mk", "Macedonian"),
    ("ms", "Malay"),
    ("fa", "Persian"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("ro", "Romanian"),
    ("ru", "Russian"),
    ("es", "Spanish"),
    ("sv", "Swedish"),
    ("th", "Thai"),
    ("tr", "Turkish"),
    ("vi", "Vietnamese"),
];

/// The prompt of a Qwen3-ASR request: its chat template for one user turn
/// holding the audio, then (when the language is given) the forced prefix
/// `language <Name><asr_text>`, tokenized, with its one audio token
/// repeated once per audio row.
pub fn qwen3_asr_prompt(
    template: &ChatTemplate,
    tokenizer: &dyn TextTokenizer,
    audio_token: u32,
    language: Option<&str>,
    rows: usize,
) -> Result<Vec<u32>, EngineError> {
    let messages = serde_json::json!([
        {"role": "user", "content": [{"type": "audio", "audio": ""}]},
    ]);
    let mut text = template
        .render_json(&messages)
        .map_err(EngineError::Server)?;
    if let Some(code) = language {
        let name = QWEN3_ASR_LANGUAGES
            .iter()
            .find(|(c, n)| *c == code || n.eq_ignore_ascii_case(code))
            .map(|(_, n)| *n)
            .ok_or_else(|| {
                audio_error(format!(
                    "language `{code}` is not one of Qwen3-ASR's: {}",
                    QWEN3_ASR_LANGUAGES
                        .iter()
                        .map(|(c, _)| *c)
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })?;
        text.push_str(&format!("language {name}<asr_text>"));
    }
    let ids = tokenizer.encode(&text)?;
    let at = ids
        .iter()
        .position(|&t| t == audio_token)
        .ok_or_else(|| audio_error("the chat template made no audio token"))?;
    let mut out = Vec::with_capacity(ids.len() + rows);
    out.extend_from_slice(&ids[..at]);
    out.extend(std::iter::repeat_n(audio_token, rows));
    out.extend_from_slice(&ids[at + 1..]);
    Ok(out)
}

/// Qwen3-ASR's text: what follows `<asr_text>` (the detected language is
/// before it), without the special tokens.
pub fn qwen3_asr_text(raw: &str) -> String {
    let text = raw.rsplit("<asr_text>").next().unwrap_or(raw);
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<|") {
        out.push_str(&rest[..start]);
        match rest[start..].find("|>") {
            Some(end) => rest = &rest[start + end + 2..],
            None => {
                rest = &rest[start..];
                break;
            }
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

fn audio_error(e: impl std::fmt::Display) -> EngineError {
    EngineError::Model(ModelError::Config(format!("audio: {e}")))
}

/// What differs between the families on the front end.
enum Family {
    Whisper {
        generation: WhisperGeneration,
        max_context: usize,
    },
    Qwen3Asr {
        template: Box<ChatTemplate>,
        tower: AudioTowerConfig,
        audio_token: u32,
        eos: Vec<u32>,
        max_new: usize,
    },
}

/// Everything of a speech model but its weights: what turns audio into
/// requests and tokens into text. The HTTP handlers share one.
pub struct SpeechFront {
    family: Family,
    pub mel: LogMel,
    tokenizer: HfTokenizer,
}

impl SpeechFront {
    pub fn open(dir: &Path) -> Result<Self, EngineError> {
        let text = read(&dir.join("config.json"))?;
        if Qwen3AsrConfig::is_qwen3_asr(&text) {
            let config = Qwen3AsrConfig::from_json(&text)?;
            let generation: serde_json::Value =
                std::fs::read_to_string(dir.join("generation_config.json"))
                    .ok()
                    .and_then(|t| serde_json::from_str(&t).ok())
                    .unwrap_or_default();
            return Ok(Self {
                family: Family::Qwen3Asr {
                    template: Box::new(ChatTemplate::from_dir(dir).map_err(EngineError::Server)?),
                    audio_token: config.audio_token,
                    eos: config.eos.clone(),
                    max_new: generation["max_new_tokens"].as_u64().unwrap_or(512) as usize,
                    tower: config.tower.clone(),
                },
                mel: LogMel::whisper(config.tower.n_mels, WINDOW_SECONDS),
                tokenizer: HfTokenizer::from_file(dir.join("tokenizer.json"))?,
            });
        }
        let config = WhisperConfig::from_json(&text)?;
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
            family: Family::Whisper {
                generation,
                max_context: config.target_positions,
            },
            mel,
            tokenizer: HfTokenizer::from_file(dir.join("tokenizer.json"))?,
        })
    }

    /// Whether the model translates (only Whisper's multilingual models).
    pub fn translates(&self) -> bool {
        match &self.family {
            Family::Whisper { generation, .. } => generation.tasks.contains_key("translate"),
            Family::Qwen3Asr { .. } => false,
        }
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
        let windows: Vec<&[f32]> = if samples.is_empty() {
            vec![samples]
        } else {
            self.mel.windows(samples).collect()
        };
        match &self.family {
            Family::Whisper {
                generation,
                max_context,
            } => {
                let prompt = generation.prompt(language, task)?;
                let max_new = max_context.saturating_sub(prompt.len()).max(1);
                Ok(windows
                    .into_iter()
                    .map(|w| Request {
                        id: next_id(),
                        prompt: prompt.clone(),
                        max_new,
                        stop: vec![generation.eos],
                        sampling,
                        media: Some(Arc::new(Media {
                            features: self.mel.features(w),
                            frames: self.mel.frames(),
                            bins: self.mel.n_mels,
                        })),
                    })
                    .collect())
            }
            Family::Qwen3Asr {
                template,
                tower,
                audio_token,
                eos,
                max_new,
            } => {
                if task == Task::Translate {
                    return Err(audio_error("Qwen3-ASR does not translate"));
                }
                windows
                    .into_iter()
                    .map(|w| {
                        let (features, frames) =
                            self.mel.features_whole(w, QWEN3_ASR_MIN_SAMPLES, 1);
                        let prompt = qwen3_asr_prompt(
                            template,
                            &self.tokenizer,
                            *audio_token,
                            language,
                            tower.rows(frames),
                        )?;
                        Ok(Request {
                            id: next_id(),
                            prompt,
                            max_new: *max_new,
                            stop: eos.clone(),
                            sampling,
                            media: Some(Arc::new(Media {
                                features,
                                frames,
                                bins: self.mel.n_mels,
                            })),
                        })
                    })
                    .collect()
            }
        }
    }

    /// A window's text: its tokens without the special ones (and, for
    /// Qwen3-ASR, without the language it names first).
    pub fn text(&self, tokens: &[u32]) -> Result<String, EngineError> {
        match self.family {
            Family::Whisper { .. } => Ok(self.tokenizer.decode_text(tokens)?),
            Family::Qwen3Asr { .. } => Ok(qwen3_asr_text(&self.tokenizer.decode(tokens)?)),
        }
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
    let text = read(&dir.join("config.json"))?;
    let precision = match (precision, device) {
        (PrecisionChoice::Fixed(p), _) => p,
        (PrecisionChoice::Auto, Device::Cuda) => Precision::all(Dtype::F16),
        (PrecisionChoice::Auto, Device::Cpu) => Precision::default(),
    };
    if device == Device::Cuda && !cfg!(feature = "cuda") {
        return Err(EngineError::NoCuda);
    }
    if Qwen3AsrConfig::is_qwen3_asr(&text) {
        return open_qwen3_asr(dir, &text, device, precision, layout);
    }
    let config = WhisperConfig::from_json(&text)?;
    let generation = WhisperGeneration::from_json(&read(&dir.join("generation_config.json"))?)?;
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

/// The most tokens a Qwen3-ASR sequence holds: a 30 s window's 390 audio
/// rows, the prompt around them, and the transcript.
const QWEN3_ASR_CONTEXT: usize = 2048;

/// Qwen3-ASR's parts, read from a folder.
struct Qwen3AsrParts {
    config: Qwen3AsrConfig,
    tower: AudioTowerWeights,
    projector: ProjectorWeights,
    decoder: LlamaWeights,
}

fn build_qwen3_asr<B: Backend + 'static>(
    backend: B,
    p: Qwen3AsrParts,
    layout: WhisperLayout,
    precision: Precision,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    let name = backend.name();
    let kv = KvLayout {
        max_tokens: layout.max_tokens.max(QWEN3_ASR_CONTEXT),
        ..KvLayout::for_batch(layout.max_batch, QWEN3_ASR_CONTEXT, layout.page_size)
    };
    let model = Qwen3Asr::new(
        backend,
        p.config,
        &p.tower,
        &p.projector,
        &p.decoder,
        kv,
        precision,
        layout.max_media,
        WINDOW_SECONDS,
    )?;
    Ok((Box::new(model), name))
}

#[cfg(feature = "cuda")]
fn build_qwen3_asr_cuda(
    p: Qwen3AsrParts,
    layout: WhisperLayout,
    precision: Precision,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    build_qwen3_asr(attunellm_cuda::CudaBackend::new()?, p, layout, precision)
}

#[cfg(not(feature = "cuda"))]
fn build_qwen3_asr_cuda(
    _: Qwen3AsrParts,
    _: WhisperLayout,
    _: Precision,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    Err(EngineError::NoCuda)
}

fn open_qwen3_asr(
    dir: &Path,
    text: &str,
    device: Device,
    precision: Precision,
    layout: WhisperLayout,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    let config = Qwen3AsrConfig::from_json(text)?;
    let file = open_model_weights(dir)?;
    let registry = DequantRegistry::with_defaults();
    let tower = AudioTowerWeights::load(
        file.as_ref(),
        &registry,
        &config.tower,
        "model.audio_tower.",
    )?;
    let projector = ProjectorWeights::load(
        file.as_ref(),
        &registry,
        &config.tower,
        "model.multi_modal_projector.",
    )?;
    let decoder = LlamaWeights::load(file.as_ref(), &registry, &config.text)?;
    let shape = format!(
        "Qwen3-ASR (audio tower {} layers, d_model {}; decoder {} layers, hidden {})",
        config.tower.layers, config.tower.d_model, config.text.n_layers, config.text.hidden_size
    );
    let parts = Qwen3AsrParts {
        config,
        tower,
        projector,
        decoder,
    };
    let (model, on) = match device {
        Device::Cpu => build_qwen3_asr(CpuBackend, parts, layout, precision)?,
        Device::Cuda => build_qwen3_asr_cuda(parts, layout, precision)?,
    };
    let description = format!(
        "{shape} on {on}, {} weights, {} KV cache, up to {} sequences, {} clips a step",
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
