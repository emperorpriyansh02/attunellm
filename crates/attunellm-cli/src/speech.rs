//! Speech recognition: a Whisper, Qwen3-ASR or Hima model folder on the CPU
//! or a GPU, with its front end (audio file to log-mel windows, each a request
//! with its prompt) and its text end (tokens to a transcript).
//!
//! Audio longer than one window (30 s) is cut into windows that are
//! transcribed side by side and joined.

use std::path::Path;
use std::sync::Arc;

use attunellm_audio::{LogMel, NemoMel, decode, resample};
use attunellm_core::TextTokenizer;
use attunellm_core::{
    Backend, BatchLanguageModel, ClipModel, Dtype, Event, Media, Piece, PieceKind, Precision,
    Request, SamplingParams, Scheduler, SchedulerConfig, media_token, transcribe_all,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::open_model_weights;
use attunellm_model::{
    AudioTowerConfig, AudioTowerWeights, FastConformer, FastConformerConfig, FastConformerWeights,
    HimaConfig, HimaWeights, KvLayout, Llama, LlamaWeights, ModelError, ProjectorWeights, Qwen3Asr,
    Qwen3AsrConfig, Task, TowerWeights, Transducer, TransducerConfig, TransducerWeights,
    VoxtralConfig, VoxtralRealtime, VoxtralRealtimeConfig, VoxtralRealtimeWeights, Wav2Vec2,
    Wav2Vec2Config, Wav2Vec2Weights, Whisper, WhisperConfig, WhisperGeneration, WhisperLayout,
    WhisperWeights, normalize_samples,
};

use crate::server::chat::ChatTemplate;
use attunellm_quant::DequantRegistry;
use attunellm_tokenizer::{CtcVocab, HfTokenizer};

use crate::{Device, EngineError, PrecisionChoice, read};

/// Whether `dir` holds a speech model (Whisper, Qwen3-ASR, Voxtral, or a
/// Hima folder from tools/convert_hima.py).
pub fn is_speech_model(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json")).is_ok_and(|t| {
        WhisperConfig::is_whisper(&t)
            || Qwen3AsrConfig::is_qwen3_asr(&t)
            || HimaConfig::is_hima(&t)
            || VoxtralConfig::is_voxtral(&t)
            || VoxtralRealtimeConfig::is_realtime(&t)
            || FastConformerConfig::is_fastconformer(&t)
            || FastConformerConfig::is_transducer(&t)
            || Wav2Vec2Config::is_wav2vec2(&t)
    })
}

/// Whether the speech model in `dir` chats as well: a Voxtral.
pub fn chats(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json")).is_ok_and(|t| VoxtralConfig::is_voxtral(&t))
}

/// Seconds of audio in one CTC request: longer audio is cut into pieces of
/// this length, each its own request, and their texts joined.
pub const CTC_SECONDS: usize = 120;

/// Seconds of audio in one wav2vec2 request: its convolutions run on the
/// samples themselves, so its pieces are shorter.
pub const WAV2VEC2_SECONDS: usize = 40;

/// Pieces of `CTC_SECONDS` a CTC model holds at once.
const CTC_PIECES: usize = 4;

/// A speech model: one that writes token by token through the scheduler,
/// or a CTC model that gives a clip's pieces in one pass.
pub enum SpeechModel {
    Generative(Box<dyn BatchLanguageModel>),
    Clip(Box<dyn ClipModel>),
}

impl SpeechModel {
    /// The most tokens a request may hold (no limit for CTC: its pieces
    /// come with its audio).
    pub fn max_context(&self) -> usize {
        match self {
            SpeechModel::Generative(m) => m.max_context(),
            SpeechModel::Clip(_) => usize::MAX,
        }
    }
}

/// Windows of 30 s in one Voxtral prompt: longer audio is cut into pieces
/// of this many windows, each its own request.
pub const VOXTRAL_WINDOWS: usize = 2;

/// Voxtral's context here: two windows of audio (750 tokens) and the text.
const VOXTRAL_CONTEXT: usize = 2048;

/// The special tokens of a Voxtral transcription prompt, as `mistral_common`
/// writes it: `<s>[INST][BEGIN_AUDIO]`, the audio tokens, `[/INST]`, then
/// `lang:xx` if the language is given, and `[TRANSCRIBE]`.
#[derive(Clone, Copy, Debug)]
struct VoxtralTokens {
    bos: u32,
    inst: u32,
    end_inst: u32,
    begin_audio: u32,
    audio: u32,
    transcribe: u32,
    eos: u32,
}

impl VoxtralTokens {
    fn find(tokenizer: &HfTokenizer, config: &VoxtralConfig) -> Result<Self, EngineError> {
        let id = |name: &str| {
            tokenizer
                .token_id(name)
                .ok_or_else(|| audio_error(format!("the tokenizer has no `{name}`")))
        };
        let t = Self {
            bos: id("<s>")?,
            inst: id("[INST]")?,
            end_inst: id("[/INST]")?,
            begin_audio: id("[BEGIN_AUDIO]")?,
            audio: id("[AUDIO]")?,
            transcribe: id("[TRANSCRIBE]")?,
            eos: id("</s>")?,
        };
        if t.audio != config.audio_token {
            return Err(audio_error(format!(
                "the tokenizer's [AUDIO] is {}, the model's audio_token_id {}",
                t.audio, config.audio_token
            )));
        }
        Ok(t)
    }
}

/// Seconds of sound in one request to Voxtral Realtime: longer audio is cut.
const REALTIME_SECONDS: usize = 600;
/// Its context here: a token for each 80 ms of those, and the padding.
const REALTIME_CONTEXT: usize = 8192;
/// Tokens of silence after the sound beyond the delay and the first token, for
/// a long last word (mistral-common's `OFFLINE_STREAMING_BUFFER_TOKENS`).
const LAST_WORD: usize = 10;

/// How mistral-common gives Voxtral Realtime a clip: `<s>` and one
/// `[STREAMING_PAD]` for each token of silence before the sound and of the
/// delay, and the sound with that silence before it and some after it.
#[derive(Clone, Copy, Debug)]
struct RealtimePrompt {
    bos: u32,
    pad: u32,
    eos: u32,
    /// Tokens of silence in front.
    before: usize,
    after: usize,
    delay: usize,
    /// Samples a token stands for.
    each: usize,
}

impl RealtimePrompt {
    fn find(
        dir: &Path,
        tokenizer: &HfTokenizer,
        config: &VoxtralRealtimeConfig,
        hop: usize,
    ) -> Result<Self, EngineError> {
        let id = |name: &str| {
            let id = tokenizer.token_id(name);
            id.ok_or_else(|| audio_error(format!("the tokenizer has no `{name}`")))
        };
        // The model's own word on the silence, if its tekken.json is there.
        let tekken = std::fs::read_to_string(dir.join("tekken.json")).ok();
        let tekken: serde_json::Value = tekken
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        let before = tekken["audio"]["streaming_n_left_pad_tokens"].as_u64();
        Ok(Self {
            bos: id("<s>")?,
            pad: id("[STREAMING_PAD]")?,
            eos: id("</s>")?,
            before: before.unwrap_or(32) as usize,
            after: config.delay + 1 + LAST_WORD,
            delay: config.delay,
            each: config.frames_per_token * hop,
        })
    }

    /// The tokens of the prompt, and the sound with its silences.
    fn of(&self, samples: &[f32]) -> (Vec<u32>, Vec<f32>) {
        let mut ids = vec![self.pad; 1 + self.before + self.delay];
        ids[0] = self.bos;
        let whole = samples.len().div_ceil(self.each) + self.after;
        let mut sound = vec![0.0; self.before * self.each];
        sound.extend_from_slice(samples);
        sound.resize((self.before + whole) * self.each, 0.0);
        (ids, sound)
    }
}

/// Hima's Malayalam step: a consonant of ണ ന ര ല ള ക with a virama (and a
/// joiner) and no Malayalam letter after, nor a virama before, is the
/// chillu letter (ൺ ൻ ർ ൽ ൾ ൿ).
fn malayalam_chillu(text: &[char]) -> Vec<char> {
    let chillu = |c: char| match c {
        'ണ' => Some('ൺ'),
        'ന' => Some('ൻ'),
        'ര' => Some('ർ'),
        'ല' => Some('ൽ'),
        'ള' => Some('ൾ'),
        'ക' => Some('ൿ'),
        _ => None,
    };
    let (virama, joiner) = ('\u{0d4d}', '\u{200d}');
    let malayalam = |c: char| ('\u{0d00}'..='\u{0d7f}').contains(&c);
    let mut out = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        let c = text[i];
        if let Some(ch) = chillu(c)
            && text.get(i + 1) == Some(&virama)
            && (i == 0 || text[i - 1] != virama)
        {
            let mut end = i + 2;
            if text.get(end) == Some(&joiner) {
                end += 1;
            }
            // Python's regex backtracks past an optional joiner that a
            // Malayalam letter follows: try without it too.
            let after_ok = |at: usize| text.get(at).is_none_or(|&n| !malayalam(n));
            if after_ok(end) {
                out.push(ch);
                i = end;
                continue;
            } else if end == i + 3 && after_ok(i + 2) {
                out.push(ch);
                i += 2;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Hima's one form of text (its `clean_text`): NFC; tags such as `<noise>`
/// or `[laugh]` out; letters, marks, digits and the two joiners of Indian
/// scripts kept, and an apostrophe between letters; everything else a
/// space; lower case; single spaces.
pub fn hima_clean_text(text: &str) -> String {
    use unicode_general_category::{GeneralCategory as G, get_general_category};
    use unicode_normalization::UnicodeNormalization;
    let text: Vec<char> = malayalam_chillu(&text.nfc().collect::<Vec<char>>());
    // Tags: `<` to the next `>`, `[` to the next `]`.
    let mut untagged = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        let close = match text[i] {
            '<' => Some('>'),
            '[' => Some(']'),
            _ => None,
        };
        if let Some(close) = close
            && let Some(len) = text[i + 1..].iter().position(|&c| c == close)
        {
            untagged.push(' ');
            i += len + 2;
            continue;
        }
        untagged.push(text[i]);
        i += 1;
    }
    let letter = |c: char| {
        matches!(
            get_general_category(c),
            G::UppercaseLetter
                | G::LowercaseLetter
                | G::TitlecaseLetter
                | G::ModifierLetter
                | G::OtherLetter
        )
    };
    let kept = |c: char| {
        letter(c)
            || matches!(
                get_general_category(c),
                G::NonspacingMark
                    | G::SpacingMark
                    | G::EnclosingMark
                    | G::DecimalNumber
                    | G::LetterNumber
                    | G::OtherNumber
            )
    };
    let n = untagged.len();
    let out: String = untagged
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            if c == '\u{200c}' || c == '\u{200d}' {
                c
            } else if (c == '\'' || c == '\u{2019}')
                && i > 0
                && i + 1 < n
                && letter(untagged[i - 1])
                && letter(untagged[i + 1])
            {
                '\''
            } else if kept(c) {
                c
            } else {
                ' '
            }
        })
        .collect();
    out.to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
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

/// A folder's feature-extractor settings: `preprocessor_config.json`, or the
/// `feature_extractor` of `processor_config.json` (parakeet-tdt-0.6b-v3 has
/// only the latter).
fn feature_config(dir: &Path) -> Result<String, EngineError> {
    if let Ok(text) = std::fs::read_to_string(dir.join("preprocessor_config.json")) {
        return Ok(text);
    }
    let text = read(&dir.join("processor_config.json"))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(audio_error)?;
    if v["feature_extractor"].is_object() {
        Ok(v["feature_extractor"].to_string())
    } else {
        Err(audio_error(
            "neither preprocessor_config.json nor a processor_config.json with a feature_extractor",
        ))
    }
}

fn audio_error(e: impl std::fmt::Display) -> EngineError {
    EngineError::Model(ModelError::Config(format!("audio: {e}")))
}

/// What differs between the families on the front end.
enum Family {
    /// A model that gives a clip's pieces in one pass: FastConformer
    /// (Parakeet: CTC or a transducer) on NeMo's features, or wav2vec2 on
    /// the samples; no prompt.
    Clip {
        input: ClipInput,
        /// wav2vec2's characters (its `vocab.json`), when it has no
        /// tokenizer.json.
        chars: Option<CtcVocab>,
    },
    Whisper {
        generation: WhisperGeneration,
        max_context: usize,
    },
    Hima {
        config: Box<HimaConfig>,
    },
    Realtime(RealtimePrompt),
    Voxtral {
        config: Box<VoxtralConfig>,
        tokens: VoxtralTokens,
    },
    Qwen3Asr {
        template: Box<ChatTemplate>,
        tower: AudioTowerConfig,
        audio_token: u32,
        eos: Vec<u32>,
        max_new: usize,
    },
}

/// What a clip model reads.
enum ClipInput {
    Nemo(Box<NemoMel>),
    /// The samples, zero mean and unit variance if `normalize`.
    Samples {
        normalize: bool,
    },
}

/// Everything of a speech model but its weights: what turns audio into
/// requests and tokens into text. The HTTP handlers share one.
pub struct SpeechFront {
    family: Family,
    /// Whisper's log-mel windows (a CTC model's features are its own; this
    /// then only gives the rate).
    pub mel: LogMel,
    /// The tokenizer (none for wav2vec2, whose characters are its own).
    tokenizer: Option<HfTokenizer>,
}

impl SpeechFront {
    pub fn open(dir: &Path) -> Result<Self, EngineError> {
        Self::open_with_language(dir, None)
    }

    fn tok(&self) -> Result<&HfTokenizer, EngineError> {
        self.tokenizer
            .as_ref()
            .ok_or_else(|| audio_error("this model has no tokenizer.json"))
    }

    /// `language` picks MMS's vocabulary (its default is English).
    pub fn open_with_language(dir: &Path, language: Option<&str>) -> Result<Self, EngineError> {
        let text = read(&dir.join("config.json"))?;
        if Wav2Vec2Config::is_wav2vec2(&text) {
            let fe: serde_json::Value =
                serde_json::from_str(&feature_config(dir)?).map_err(audio_error)?;
            let rate = fe["sampling_rate"].as_u64().unwrap_or(16_000) as u32;
            let chars = CtcVocab::from_json(
                &read(&dir.join("vocab.json"))?,
                std::fs::read_to_string(dir.join("tokenizer_config.json"))
                    .ok()
                    .as_deref(),
                language.map(mms_language),
            )
            .map_err(|e| audio_error(e.0))?;
            return Ok(Self {
                mel: LogMel::new(80, 400, 160, rate, 30 * rate as usize, 8000.0),
                family: Family::Clip {
                    input: ClipInput::Samples {
                        normalize: fe["do_normalize"].as_bool().unwrap_or(true),
                    },
                    chars: Some(chars),
                },
                tokenizer: None,
            });
        }
        if FastConformerConfig::is_fastconformer(&text) || FastConformerConfig::is_transducer(&text)
        {
            let config = FastConformerConfig::from_json(&text)?;
            let features =
                NemoMel::from_preprocessor_json(&feature_config(dir)?).map_err(audio_error)?;
            if features.n_mels != config.n_mels {
                return Err(audio_error(format!(
                    "the preprocessor makes {} bins; the model reads {}",
                    features.n_mels, config.n_mels
                )));
            }
            return Ok(Self {
                mel: LogMel::new(
                    config.n_mels,
                    400,
                    160,
                    features.rate,
                    30 * features.rate as usize,
                    8000.0,
                ),
                family: Family::Clip {
                    input: ClipInput::Nemo(Box::new(features)),
                    chars: None,
                },
                tokenizer: Some(HfTokenizer::from_file(dir.join("tokenizer.json"))?),
            });
        }
        if VoxtralRealtimeConfig::is_realtime(&text) {
            let config = VoxtralRealtimeConfig::from_json(&text)?;
            let tokenizer =
                HfTokenizer::from_file(crate::tokenizer_dir(dir).join("tokenizer.json"))?;
            let mut mel = LogMel::whisper(config.n_mels, WINDOW_SECONDS);
            let said: serde_json::Value =
                serde_json::from_str(&feature_config(dir)?).map_err(audio_error)?;
            mel.highest = Some(said["global_log_mel_max"].as_f64().unwrap_or(1.5) as f32);
            return Ok(Self {
                family: Family::Realtime(RealtimePrompt::find(dir, &tokenizer, &config, mel.hop)?),
                mel,
                tokenizer: Some(tokenizer),
            });
        }
        if VoxtralConfig::is_voxtral(&text) {
            let config = VoxtralConfig::from_json(&text)?;
            let tokenizer =
                HfTokenizer::from_file(crate::tokenizer_dir(dir).join("tokenizer.json"))?;
            return Ok(Self {
                mel: LogMel::whisper(config.encoder.n_mels, WINDOW_SECONDS),
                family: Family::Voxtral {
                    tokens: VoxtralTokens::find(&tokenizer, &config)?,
                    config: Box::new(config),
                },
                tokenizer: Some(tokenizer),
            });
        }
        if HimaConfig::is_hima(&text) {
            let mut config = HimaConfig::from_json(&text)?;
            if config.release {
                // The trimmed table's ids, to write prompts in its rows.
                let file = open_model_weights(dir)?;
                let keep = file.int_tensor("keep_ids").ok();
                config.set_keep_ids(keep.map(|k| k.into_iter().map(|x| x as u32).collect()))?;
            }
            return Ok(Self {
                mel: LogMel::whisper(config.tower.n_mels, WINDOW_SECONDS),
                family: Family::Hima {
                    config: Box::new(config),
                },
                tokenizer: Some(HfTokenizer::from_file(dir.join("tokenizer.json"))?),
            });
        }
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
                tokenizer: Some(HfTokenizer::from_file(dir.join("tokenizer.json"))?),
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
            tokenizer: Some(HfTokenizer::from_file(dir.join("tokenizer.json"))?),
        })
    }

    /// Whether the model translates (only Whisper's multilingual models).
    pub fn translates(&self) -> bool {
        match &self.family {
            Family::Whisper { generation, .. } => generation.tasks.contains_key("translate"),
            Family::Qwen3Asr { .. }
            | Family::Hima { .. }
            | Family::Voxtral { .. }
            | Family::Realtime(..)
            | Family::Clip { .. } => false,
        }
    }

    /// Whether windows' texts are joined with a space (Hima's text has none
    /// at its start; Whisper's and Qwen3-ASR's tokens carry their own).
    pub fn spaces_windows(&self) -> bool {
        matches!(
            self.family,
            Family::Hima { .. }
                | Family::Voxtral { .. }
                | Family::Realtime(..)
                | Family::Clip { .. }
        )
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
        if let Family::Clip { input, .. } = &self.family {
            if task == Task::Translate {
                return Err(audio_error(
                    "a CTC model transcribes; it does not translate",
                ));
            }
            let features = match input {
                ClipInput::Nemo(f) => f,
                ClipInput::Samples { normalize } => {
                    // wav2vec2: the samples, in pieces; at least 400 make a row.
                    let piece = WAV2VEC2_SECONDS * self.mel.rate as usize;
                    let pieces: Vec<&[f32]> = if samples.is_empty() {
                        vec![samples]
                    } else {
                        samples.chunks(piece).collect()
                    };
                    return Ok(pieces
                        .into_iter()
                        .map(|x| {
                            let mut f = if *normalize {
                                normalize_samples(x)
                            } else {
                                x.to_vec()
                            };
                            if f.len() < 400 {
                                f.resize(400, 0.0);
                            }
                            let frames = f.len();
                            Request {
                                id: next_id(),
                                prompt: Vec::new(),
                                max_new: 0,
                                stop: Vec::new(),
                                sampling: sampling.clone(),
                                media: Some(Arc::new(Media {
                                    features: f,
                                    frames,
                                    bins: 1,
                                    pieces: Vec::new(),
                                    whole_prompt: false,
                                    splits: false,
                                    places: 0,
                                })),
                            }
                        })
                        .collect());
                }
            };
            let piece = CTC_SECONDS * features.rate as usize;
            let pieces: Vec<&[f32]> = if samples.is_empty() {
                vec![samples]
            } else {
                samples.chunks(piece).collect()
            };
            return Ok(pieces
                .into_iter()
                .map(|x| {
                    let (mut f, real) = features.features(x);
                    let frames = real.max(1).min(f.len() / features.n_mels);
                    f.truncate(frames * features.n_mels);
                    Request {
                        id: next_id(),
                        prompt: Vec::new(),
                        max_new: 0,
                        stop: Vec::new(),
                        sampling: sampling.clone(),
                        media: Some(Arc::new(Media {
                            features: f,
                            frames,
                            bins: features.n_mels,
                            pieces: Vec::new(),
                            whole_prompt: false,
                            splits: false,
                            places: 0,
                        })),
                    }
                })
                .collect());
        }
        let windows: Vec<&[f32]> = if samples.is_empty() {
            vec![samples]
        } else {
            self.mel.windows(samples).collect()
        };
        match &self.family {
            Family::Clip { .. } => unreachable!("a clip model's requests are made above"),
            Family::Realtime(prompt) => {
                if task == Task::Translate {
                    return Err(audio_error(
                        "Voxtral Realtime transcribes; it does not translate",
                    ));
                }
                let pieces = samples.chunks(REALTIME_SECONDS * self.mel.rate as usize);
                let none: [&[f32]; 1] = [&[]];
                let pieces: Vec<&[f32]> = match samples.is_empty() {
                    true => none.to_vec(),
                    false => pieces.collect(),
                };
                let ask = |piece: &[f32]| {
                    let (ids, sound) = prompt.of(piece);
                    let (features, frames) = self.mel.features_whole(&sound, 0, 1);
                    Request {
                        id: next_id(),
                        // A token for each of the sound that is left.
                        max_new: (sound.len() / prompt.each).saturating_sub(ids.len()).max(1),
                        prompt: ids,
                        stop: vec![prompt.eos],
                        sampling: sampling.clone(),
                        media: Some(Arc::new(Media {
                            features,
                            frames,
                            bins: self.mel.n_mels,
                            ..Media::default()
                        })),
                    }
                };
                Ok(pieces.into_iter().map(ask).collect())
            }
            Family::Voxtral { config, tokens } => {
                if task == Task::Translate {
                    return Err(audio_error(
                        "Voxtral transcribes; it does not translate here",
                    ));
                }
                let lang = match language {
                    Some(l) => self.tok()?.encode_plain(&format!("lang:{l}"))?,
                    None => Vec::new(),
                };
                let window = self.mel.window_samples;
                let piece = VOXTRAL_WINDOWS * window;
                let pieces: Vec<&[f32]> = if samples.is_empty() {
                    vec![samples]
                } else {
                    samples.chunks(piece).collect()
                };
                let mut out = Vec::with_capacity(pieces.len());
                for p in pieces {
                    // Zeros up to whole windows, then the spectrogram of all
                    // of it at once, as Voxtral's processor makes it.
                    let mut x = p.to_vec();
                    x.resize(p.len().div_ceil(window).max(1) * window, 0.0);
                    let (features, frames) = self.mel.features_whole(&x, 0, 1);
                    let n = frames / self.mel.frames() * config.tokens_per_window();
                    let mut prompt = vec![tokens.bos, tokens.inst, tokens.begin_audio];
                    let key = crate::sight::content_key(&x);
                    let piece = Piece {
                        kind: PieceKind::Sound,
                        from: 0,
                        rows: frames,
                        width: self.mel.n_mels,
                        at: prompt.len(),
                        tokens: n,
                        key,
                    };
                    prompt.extend((0..n).map(|i| media_token(key, i)));
                    prompt.push(tokens.end_inst);
                    prompt.extend_from_slice(&lang);
                    prompt.push(tokens.transcribe);
                    out.push(Request {
                        id: next_id(),
                        max_new: VOXTRAL_CONTEXT.saturating_sub(prompt.len()).max(1),
                        prompt,
                        stop: vec![tokens.eos],
                        sampling: sampling.clone(),
                        media: Some(Arc::new(Media {
                            features,
                            pieces: vec![piece],
                            splits: true,
                            ..Media::default()
                        })),
                    });
                }
                Ok(out)
            }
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
                        sampling: sampling.clone(),
                        media: Some(Arc::new(Media {
                            features: self.mel.features(w),
                            frames: self.mel.frames(),
                            bins: self.mel.n_mels,
                            pieces: Vec::new(),
                            whole_prompt: false,
                            splits: false,
                            places: 0,
                        })),
                    })
                    .collect())
            }
            Family::Hima { config } => {
                if task == Task::Translate {
                    return Err(audio_error("Hima does not translate"));
                }
                let context = config.text.context_limit();
                // The release's language label (`<hindi native>`), if given.
                let label = match language {
                    Some(code) if config.release => {
                        let text = HimaConfig::label(code).ok_or_else(|| {
                            audio_error(format!(
                                "Hima knows the languages {}",
                                attunellm_model::HIMA_LANGUAGES.map(|(c, _)| c).join(", ")
                            ))
                        })?;
                        self.tok()?.encode_plain(&text)?
                    }
                    _ => Vec::new(),
                };
                Ok(windows
                    .into_iter()
                    .map(|w| {
                        let (features, frames) =
                            self.mel.features_whole(w, QWEN3_ASR_MIN_SAMPLES, 1);
                        let rows = config.tower.rows(frames);
                        let prompt = config.prompt(rows, &label);
                        let room = context.saturating_sub(prompt.len()).max(1);
                        Request {
                            id: next_id(),
                            max_new: config.limit(rows).min(room),
                            prompt,
                            stop: vec![config.row_of(config.eos)],
                            sampling: SamplingParams {
                                stop_loops: true,
                                ..sampling.clone()
                            },
                            media: Some(Arc::new(Media {
                                features,
                                frames,
                                bins: self.mel.n_mels,
                                pieces: Vec::new(),
                                whole_prompt: false,
                                splits: false,
                                places: 0,
                            })),
                        }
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
                            self.tok()?,
                            *audio_token,
                            language,
                            tower.rows(frames),
                        )?;
                        Ok(Request {
                            id: next_id(),
                            prompt,
                            max_new: *max_new,
                            stop: eos.clone(),
                            sampling: sampling.clone(),
                            media: Some(Arc::new(Media {
                                features,
                                frames,
                                bins: self.mel.n_mels,
                                pieces: Vec::new(),
                                whole_prompt: false,
                                splits: false,
                                places: 0,
                            })),
                        })
                    })
                    .collect()
            }
        }
    }

    /// A window's text from the tokens its request (of `max_new`) wrote:
    /// without the special ones; for Qwen3-ASR without the language it names
    /// first; for Hima as its `write` keeps them (a loop cut to one copy
    /// unless the length stopped it) in its form of text.
    pub fn text(&self, tokens: &[u32], max_new: usize) -> Result<String, EngineError> {
        match &self.family {
            Family::Clip {
                chars: Some(chars), ..
            } => Ok(chars.decode(tokens)),
            Family::Clip { .. } => Ok(self.tok()?.decode_text(tokens)?.trim().to_string()),
            Family::Whisper { .. } => Ok(self.tok()?.decode_text(tokens)?),
            Family::Voxtral { .. } | Family::Realtime(..) => {
                Ok(self.tok()?.decode_text(tokens)?.trim().to_string())
            }
            Family::Qwen3Asr { .. } => Ok(qwen3_asr_text(&self.tok()?.decode(tokens)?)),
            Family::Hima { config } => {
                let end = config.row_of(config.eos);
                let rows = match tokens.split_last() {
                    Some((&last, rest)) if last == end => rest,
                    _ if tokens.len() < max_new => attunellm_core::cut_loop(tokens),
                    _ => tokens,
                };
                let pieces: Vec<u32> = rows.iter().map(|&r| config.id_of(r)).collect();
                Ok(hima_clean_text(&self.tok()?.decode_text(&pieces)?))
            }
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
/// told otherwise), Whisper's suppressed tokens set. Returns it with a line
/// that describes it.
pub fn open_model(
    dir: &Path,
    device: Device,
    precision: PrecisionChoice,
    layout: WhisperLayout,
) -> Result<(SpeechModel, String), EngineError> {
    open_model_with_language(dir, device, precision, layout, None)
}

/// MMS's language codes are ISO 639-3 ("eng", "hin"); the common two-letter
/// ones map to them.
fn mms_language(code: &str) -> &str {
    match code {
        "en" => "eng",
        "hi" => "hin",
        "bn" => "ben",
        "ta" => "tam",
        "te" => "tel",
        "mr" => "mar",
        "gu" => "guj",
        "kn" => "kan",
        "ml" => "mal",
        "pa" => "pan",
        "or" => "ory",
        "ur" => "urd",
        "fr" => "fra",
        "de" => "deu",
        "es" => "spa",
        other => other,
    }
}

/// As `open_model`; `language` picks MMS's adapter (English if none).
pub fn open_model_with_language(
    dir: &Path,
    device: Device,
    precision: PrecisionChoice,
    layout: WhisperLayout,
    language: Option<&str>,
) -> Result<(SpeechModel, String), EngineError> {
    let text = read(&dir.join("config.json"))?;
    let precision = match (precision, device) {
        (PrecisionChoice::Fixed(p), _) => p,
        (PrecisionChoice::Auto, Device::Cuda) => Precision::all(Dtype::F16),
        (PrecisionChoice::Auto, Device::Cpu) => Precision::default(),
    };
    if device == Device::Cuda && !cfg!(feature = "cuda") {
        return Err(EngineError::NoCuda);
    }
    if FastConformerConfig::is_fastconformer(&text)
        || FastConformerConfig::is_transducer(&text)
        || Wav2Vec2Config::is_wav2vec2(&text)
    {
        let (model, description) = open_clip_model(dir, &text, device, precision, language)?;
        return Ok((SpeechModel::Clip(model), description));
    }
    let (model, description) = open_generative(dir, &text, device, precision, layout)?;
    Ok((SpeechModel::Generative(model), description))
}

/// A FastConformer's parts: with a CTC head, or a transducer's networks.
enum ClipParts {
    Ctc(FastConformerConfig, Box<FastConformerWeights>),
    Wav2Vec2(Wav2Vec2Config, Box<Wav2Vec2Weights>),
    Transducer(TransducerConfig, Box<TransducerWeights>),
}

/// Clips a transducer decodes in one call.
const TRANSDUCER_CLIPS: usize = 256;

fn build_clip<B: Backend + 'static>(
    backend: B,
    parts: ClipParts,
    precision: Precision,
    max_frames: usize,
    max_rows: usize,
) -> Result<(Box<dyn ClipModel>, String), EngineError> {
    let name = backend.name();
    let model: Box<dyn ClipModel> = match parts {
        ClipParts::Ctc(c, w) => Box::new(FastConformer::new(
            backend, c, &w, precision, max_frames, max_rows,
        )?),
        ClipParts::Wav2Vec2(c, w) => Box::new(Wav2Vec2::new(
            backend, c, &w, precision, max_frames, max_rows,
        )?),
        ClipParts::Transducer(c, w) => Box::new(Transducer::new(
            backend,
            c,
            &w,
            precision,
            max_frames,
            max_rows,
            TRANSDUCER_CLIPS,
        )?),
    };
    Ok((model, name))
}

#[cfg(feature = "cuda")]
fn build_clip_cuda(
    parts: ClipParts,
    precision: Precision,
    max_frames: usize,
    max_rows: usize,
) -> Result<(Box<dyn ClipModel>, String), EngineError> {
    let backend = attunellm_cuda::CudaBackend::new()?;
    build_clip(backend, parts, precision, max_frames, max_rows)
}

#[cfg(not(feature = "cuda"))]
fn build_clip_cuda(
    _: ClipParts,
    _: Precision,
    _: usize,
    _: usize,
) -> Result<(Box<dyn ClipModel>, String), EngineError> {
    Err(EngineError::NoCuda)
}

/// A FastConformer with a CTC head or a transducer (TDT, RNN-T), with room
/// for `CTC_PIECES` pieces of `CTC_SECONDS` at once.
fn open_clip_model(
    dir: &Path,
    text: &str,
    device: Device,
    precision: Precision,
    language: Option<&str>,
) -> Result<(Box<dyn ClipModel>, String), EngineError> {
    if Wav2Vec2Config::is_wav2vec2(text) {
        return open_wav2vec2(dir, text, device, precision, language);
    }
    let features = NemoMel::from_preprocessor_json(&feature_config(dir)?).map_err(audio_error)?;
    let file = open_model_weights(dir)?;
    let registry = DequantRegistry::with_defaults();
    let (encoder, parts, kind) = if FastConformerConfig::is_transducer(text) {
        let generation = std::fs::read_to_string(dir.join("generation_config.json")).ok();
        let c = TransducerConfig::from_json(text, generation.as_deref())?;
        let w = TransducerWeights::load(file.as_ref(), &registry, &c)?;
        let kind = if c.durations.is_empty() {
            "RNN-T".to_string()
        } else {
            format!("TDT, durations {:?}", c.durations)
        };
        (
            c.encoder.clone(),
            ClipParts::Transducer(c, Box::new(w)),
            kind,
        )
    } else {
        let c = FastConformerConfig::from_json(text)?;
        let w = FastConformerWeights::load(file.as_ref(), &registry, &c)?;
        (c.clone(), ClipParts::Ctc(c, Box::new(w)), "CTC".to_string())
    };
    let max_frames = features.frames_for(CTC_SECONDS * features.rate as usize);
    let max_rows = CTC_PIECES * encoder.rows(max_frames);
    let shape = format!(
        "FastConformer {kind} ({} layers, d_model {}, {} mel bins, {} pieces)",
        encoder.layers, encoder.d_model, encoder.n_mels, encoder.vocab
    );
    let (model, on) = match device {
        Device::Cpu => build_clip(CpuBackend, parts, precision, max_frames, max_rows)?,
        Device::Cuda => build_clip_cuda(parts, precision, max_frames, max_rows)?,
    };
    let description = format!(
        "{shape} on {on}, {} weights, up to {max_rows} encoder rows at once ({CTC_SECONDS} s pieces)",
        precision.weights.name(),
    );
    Ok((model, description))
}

/// A wav2vec2 CTC model, with room for `CTC_PIECES` pieces of
/// `WAV2VEC2_SECONDS`; MMS's adapter for `language` (English if none) from
/// `adapter.<lang>.safetensors` beside the model.
fn open_wav2vec2(
    dir: &Path,
    text: &str,
    device: Device,
    precision: Precision,
    language: Option<&str>,
) -> Result<(Box<dyn ClipModel>, String), EngineError> {
    let mut config = Wav2Vec2Config::from_json(text)?;
    let fe: serde_json::Value = serde_json::from_str(&feature_config(dir)?).map_err(audio_error)?;
    let rate = fe["sampling_rate"].as_u64().unwrap_or(16_000) as usize;
    let file = open_model_weights(dir)?;
    let registry = DequantRegistry::with_defaults();
    let (adapter, lang) = match config.adapter {
        Some(_) => {
            // English's adapter is in the model's own weights (mms-1b-all);
            // the others in adapter.<lang>.safetensors beside them.
            let lang = mms_language(language.unwrap_or("eng")).to_string();
            let path = dir.join(format!("adapter.{lang}.safetensors"));
            let a = if path.exists() {
                Some(attunellm_loader::WeightFile::open(&path).map_err(|e| {
                    audio_error(format!("the adapter for {lang} ({}): {e}", path.display()))
                })?)
            } else if lang == "eng" {
                None
            } else {
                return Err(audio_error(format!(
                    "no adapter for {lang}: {} is missing",
                    path.display()
                )));
            };
            (a, Some(lang))
        }
        None => (None, None),
    };
    // A language's adapter brings its own output layer, as wide as that
    // language's characters (mms-1b-all's Hindi: 127; the config gives
    // English's 154).
    if let Some(a) = &adapter {
        use attunellm_core::WeightSource;
        if let Ok(info) = a.tensor_info("lm_head.weight") {
            config.vocab = info.shape[0];
        }
    }
    let weights = Wav2Vec2Weights::load(
        file.as_ref(),
        &registry,
        &config,
        adapter
            .as_ref()
            .map(|a| a as &dyn attunellm_core::WeightSource),
    )?;
    let max_samples = WAV2VEC2_SECONDS * rate;
    let max_rows = CTC_PIECES * config.rows(max_samples);
    let shape = format!(
        "wav2vec2 CTC ({} layers, hidden {}, {} characters{}{})",
        config.layers,
        config.hidden,
        config.vocab,
        if config.stable { ", pre-norm" } else { "" },
        lang.map(|l| format!(", adapter {l}")).unwrap_or_default()
    );
    let parts = ClipParts::Wav2Vec2(config, Box::new(weights));
    let (model, on) = match device {
        Device::Cpu => build_clip(CpuBackend, parts, precision, max_samples, max_rows)?,
        Device::Cuda => build_clip_cuda(parts, precision, max_samples, max_rows)?,
    };
    let description = format!(
        "{shape} on {on}, {} weights, up to {max_rows} encoder rows at once ({WAV2VEC2_SECONDS} s pieces)",
        precision.weights.name(),
    );
    Ok((model, description))
}

fn open_generative(
    dir: &Path,
    text: &str,
    device: Device,
    precision: Precision,
    layout: WhisperLayout,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    if Qwen3AsrConfig::is_qwen3_asr(text) || HimaConfig::is_hima(text) {
        return open_qwen3_asr(dir, text, device, precision, layout);
    }
    if VoxtralConfig::is_voxtral(text) {
        return open_voxtral(dir, text, device, precision, layout);
    }
    if VoxtralRealtimeConfig::is_realtime(text) {
        return open_realtime(dir, text, device, precision, layout);
    }
    let config = WhisperConfig::from_json(text)?;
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

/// Qwen3-ASR's parts, read from a folder (or Hima's: its bridge as the
/// projector, and its "now write" row after the audio).
struct Qwen3AsrParts {
    config: Qwen3AsrConfig,
    tower: AudioTowerWeights,
    projector: ProjectorWeights,
    decoder: LlamaWeights,
    trailing: Option<Vec<f32>>,
}

fn build_qwen3_asr<B: Backend + 'static>(
    backend: B,
    p: Qwen3AsrParts,
    layout: WhisperLayout,
    precision: Precision,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    let name = backend.name();
    let context = QWEN3_ASR_CONTEXT.min(p.config.text.context_limit());
    let kv = KvLayout {
        max_tokens: layout.max_tokens.max(context),
        ..KvLayout::for_batch(layout.max_batch, context, layout.page_size)
    };
    let mut model = Qwen3Asr::new(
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
    if let Some(row) = &p.trailing {
        model.set_trailing_row(row)?;
    }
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
    let file = open_model_weights(dir)?;
    let registry = DequantRegistry::with_defaults();
    let (parts, family) = if HimaConfig::is_hima(text) {
        let mut hima = HimaConfig::from_json(text)?;
        let w = HimaWeights::load(file.as_ref(), &registry, &hima)?;
        hima.set_keep_ids(w.keep_ids.clone())?;
        let parts = Qwen3AsrParts {
            config: hima.as_qwen3_asr(),
            tower: w.tower,
            projector: w.bridge,
            decoder: w.decoder,
            trailing: Some(w.now_write),
        };
        (parts, "Hima")
    } else {
        let config = Qwen3AsrConfig::from_json(text)?;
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
        let parts = Qwen3AsrParts {
            config,
            tower,
            projector,
            decoder,
            trailing: None,
        };
        (parts, "Qwen3-ASR")
    };
    let shape = format!(
        "{family} (audio tower {} layers, d_model {}; {} decoder {} layers, hidden {})",
        parts.config.tower.layers,
        parts.config.tower.d_model,
        parts.config.text.architecture.name(),
        parts.config.text.n_layers,
        parts.config.text.hidden_size
    );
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

/// Voxtral Realtime's parts, read from a folder.
struct RealtimeParts {
    config: VoxtralRealtimeConfig,
    weights: VoxtralRealtimeWeights,
}

fn build_realtime<B: Backend + 'static>(
    backend: B,
    p: RealtimeParts,
    layout: WhisperLayout,
    precision: Precision,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    let name = backend.name();
    // Room for as many clips of two minutes, or for one of the longest.
    let usual = KvLayout::for_batch(layout.max_batch, 2048, layout.page_size);
    let kv = KvLayout {
        max_tokens: layout.max_tokens.max(layout.max_batch),
        max_context: REALTIME_CONTEXT,
        pages: usual.pages.max(REALTIME_CONTEXT.div_ceil(layout.page_size)),
        ..usual
    };
    let model = VoxtralRealtime::new(
        backend,
        p.config,
        &p.weights,
        kv,
        precision,
        layout.max_media,
    )?;
    Ok((Box::new(model), name))
}

#[cfg(feature = "cuda")]
fn build_realtime_cuda(
    p: RealtimeParts,
    layout: WhisperLayout,
    precision: Precision,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    build_realtime(attunellm_cuda::CudaBackend::new()?, p, layout, precision)
}

#[cfg(not(feature = "cuda"))]
fn build_realtime_cuda(
    _: RealtimeParts,
    _: WhisperLayout,
    _: Precision,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    Err(EngineError::NoCuda)
}

fn open_realtime(
    dir: &Path,
    text: &str,
    device: Device,
    precision: Precision,
    layout: WhisperLayout,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    let config = VoxtralRealtimeConfig::from_json(text)?;
    let file = open_model_weights(dir)?;
    let registry = DequantRegistry::with_defaults();
    let weights = VoxtralRealtimeWeights::load(file.as_ref(), &registry, &config)?;
    let shape = format!(
        "Voxtral Realtime (encoder {} layers of {}, decoder {} layers of {}, {} ms behind)",
        config.encoder.n_layers,
        config.encoder.hidden_size,
        config.text.n_layers,
        config.text.hidden_size,
        config.delay * 80
    );
    let parts = RealtimeParts { config, weights };
    let (model, on) = match device {
        Device::Cpu => build_realtime(CpuBackend, parts, layout, precision)?,
        Device::Cuda => build_realtime_cuda(parts, layout, precision)?,
    };
    let description = format!(
        "{shape} on {on}, {} weights, {} KV cache, up to {} sequences, clips of up to {} s",
        precision.weights.name(),
        precision.kv_cache.name(),
        model.max_batch(),
        REALTIME_SECONDS,
    );
    Ok((model, description))
}

/// Voxtral's parts, read from a folder.
struct VoxtralParts {
    config: VoxtralConfig,
    weights: LlamaWeights,
    ear: TowerWeights,
}

fn build_voxtral<B: Backend + 'static>(
    backend: B,
    p: VoxtralParts,
    layout: WhisperLayout,
    precision: Precision,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    let name = backend.name();
    let kv = KvLayout {
        max_tokens: layout.max_tokens.max(VOXTRAL_CONTEXT),
        ..KvLayout::for_batch(layout.max_batch, VOXTRAL_CONTEXT, layout.page_size)
    };
    let ear = p.ear.build(&backend, precision, kv.max_tokens)?;
    let mut model = Llama::with_precision(backend, p.config.text, &p.weights, kv, precision)?;
    let plan = model.default_attention_plan();
    model.set_attention_plan(plan);
    model.set_tower(ear)?;
    Ok((Box::new(model), name))
}

#[cfg(feature = "cuda")]
fn build_voxtral_cuda(
    p: VoxtralParts,
    layout: WhisperLayout,
    precision: Precision,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    build_voxtral(attunellm_cuda::CudaBackend::new()?, p, layout, precision)
}

#[cfg(not(feature = "cuda"))]
fn build_voxtral_cuda(
    _: VoxtralParts,
    _: WhisperLayout,
    _: Precision,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    Err(EngineError::NoCuda)
}

fn open_voxtral(
    dir: &Path,
    text: &str,
    device: Device,
    precision: Precision,
    layout: WhisperLayout,
) -> Result<(Box<dyn BatchLanguageModel>, String), EngineError> {
    let config = VoxtralConfig::from_json(text)?;
    let file = open_model_weights(dir)?;
    let registry = DequantRegistry::with_defaults();
    let ear = TowerWeights::load(file.as_ref(), &registry, text)?
        .ok_or_else(|| audio_error("a Voxtral without its audio tower"))?;
    let weights = LlamaWeights::load(file.as_ref(), &registry, &config.text)?;
    let shape = format!(
        "Voxtral (encoder {} layers, d_model {}, {} mel bins; {} decoder {} layers, hidden {})",
        config.encoder.layers,
        config.encoder.d_model,
        config.encoder.n_mels,
        config.text.architecture.name(),
        config.text.n_layers,
        config.text.hidden_size
    );
    let parts = VoxtralParts {
        config,
        weights,
        ear,
    };
    let (model, on) = match device {
        Device::Cpu => build_voxtral(CpuBackend, parts, layout, precision)?,
        Device::Cuda => build_voxtral_cuda(parts, layout, precision)?,
    };
    let description = format!(
        "{shape} on {on}, {} weights, {} KV cache, up to {} sequences, clips of up to {} s",
        precision.weights.name(),
        precision.kv_cache.name(),
        model.max_batch(),
        VOXTRAL_WINDOWS * WINDOW_SECONDS,
    );
    Ok((model, description))
}

/// Transcribes (or translates) every audio, all at once through the
/// scheduler, and returns each one's text.
pub fn transcribe(
    model: &mut SpeechModel,
    front: &SpeechFront,
    audios: &[Vec<f32>],
    language: Option<&str>,
    task: Task,
    sampling: SamplingParams,
) -> Result<Vec<String>, EngineError> {
    let model = match model {
        SpeechModel::Generative(m) => m.as_mut(),
        SpeechModel::Clip(m) => {
            let mut owner = Vec::new();
            let mut requests = Vec::new();
            for (k, samples) in audios.iter().enumerate() {
                let mut next = requests.len();
                for r in front.requests(samples, language, task, sampling.clone(), || {
                    next += 1;
                    next - 1
                })? {
                    owner.push(k);
                    requests.push(r);
                }
            }
            let pieces = transcribe_all(m.as_mut(), &requests)?;
            let mut texts = vec![String::new(); audios.len()];
            for (k, p) in owner.into_iter().zip(pieces) {
                let piece = front.text(&p, 0)?;
                if !texts[k].is_empty() && !piece.is_empty() {
                    texts[k].push(' ');
                }
                texts[k].push_str(&piece);
            }
            return Ok(texts);
        }
    };
    let mut scheduler = Scheduler::new(SchedulerConfig::for_model(model));
    let mut owner = Vec::new();
    let mut limits = Vec::new();
    for (k, samples) in audios.iter().enumerate() {
        let mut next = owner.len();
        let requests = front.requests(samples, language, task, sampling.clone(), || {
            next += 1;
            next - 1
        })?;
        for r in requests {
            owner.push(k);
            limits.push(r.max_new);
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
        let piece = front.text(t, limits[id])?;
        if front.spaces_windows() && !texts[owner[id]].is_empty() {
            texts[owner[id]].push(' ');
        }
        texts[owner[id]].push_str(&piece);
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

    /// As Hima's clean_text: tags out, marks and joiners kept, apostrophes
    /// only inside words, lower case, single spaces.
    #[test]
    fn hima_s_form_of_text() {
        assert_eq!(hima_clean_text("Namaste, ji! [laugh]"), "namaste ji");
        assert_eq!(
            hima_clean_text("<noise> Don't STOP 'now' 42"),
            "don't stop now 42"
        );
        // Devanagari's vowel signs and virama (marks) stay, as does a joiner.
        assert_eq!(hima_clean_text("नमस्ते।  दुनिया"), "नमस्ते दुनिया");
        assert_eq!(hima_clean_text("क\u{200d}ष"), "क\u{200d}ष");
        // A tag that never closes is not a tag.
        assert_eq!(hima_clean_text("a < b"), "a b");
        // Malayalam: ന് at a word's end is ൻ; inside a word it stays.
        assert_eq!(hima_clean_text("അവന്"), "അവൻ");
        assert_eq!(hima_clean_text("അവന്‍ പോയി"), "അവൻ പോയി");
        assert_eq!(hima_clean_text("ന്ന"), "ന്ന");
        assert_eq!(hima_clean_text("ന്\u{200d}ന"), "ൻ\u{200d}ന");
    }

    #[test]
    fn a_whisper_folder_is_a_speech_model() {
        assert!(is_speech_model(&tiny()));
        assert!(!is_speech_model(Path::new("no/such/folder")));
    }
}
