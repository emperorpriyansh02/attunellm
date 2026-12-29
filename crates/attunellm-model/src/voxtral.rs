//! Voxtral (Mistral's speech models, as Hugging Face's
//! `VoxtralForConditionalGeneration` stores them): Whisper large-v3's
//! encoder over 30 s windows; a projector that reads every `group` (4)
//! encoder rows side by side as one row (linear, GELU, linear, no biases);
//! and a Llama-family decoder (Ministral 3B in Voxtral Mini) whose audio
//! tokens take the projected rows. A clip of n windows has 375 n audio
//! tokens, in one prompt.

use attunellm_core::{
    AttentionKernel, AttentionPlan, Backend, BatchLanguageModel, GenerateError, KernelCheck, Media,
    NearLayout, PagedAttention, Precision, SeqChunk, WeightSource,
};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::cache::KvLayout;
use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::llama::{Injection, Llama};
use crate::weights::{LlamaWeights, tensor};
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

/// A Voxtral checkpoint's weights.
pub struct VoxtralWeights {
    pub encoder: WhisperEncoderWeights,
    /// [hidden][group · d] and [hidden][hidden].
    pub linear_1: Vec<f32>,
    pub linear_2: Vec<f32>,
    pub decoder: LlamaWeights,
}

impl VoxtralWeights {
    /// The hub's layout (`audio_tower.`, `multi_modal_projector.`,
    /// `language_model.model.`), or with a `model.` in front of the first two.
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &VoxtralConfig,
    ) -> Result<Self, ModelError> {
        let (tower, projector) = if source.tensor_info("audio_tower.conv1.weight").is_ok() {
            ("audio_tower.", "multi_modal_projector.")
        } else {
            ("model.audio_tower.", "model.multi_modal_projector.")
        };
        let hidden = c.text.hidden_size;
        let input = c.group * c.encoder.d_model;
        Ok(Self {
            encoder: WhisperEncoderWeights::load(source, registry, &c.encoder, tower)?,
            linear_1: tensor(
                source,
                registry,
                &format!("{projector}linear_1.weight"),
                &[hidden, input],
            )?,
            linear_2: tensor(
                source,
                registry,
                &format!("{projector}linear_2.weight"),
                &[hidden, hidden],
            )?,
            decoder: LlamaWeights::load(source, registry, &c.text)?,
        })
    }
}

#[derive(Default)]
struct Host {
    at: Vec<u32>,
    out: Vec<f32>,
}

/// Voxtral on a backend: the encoder and the projector run in the step that
/// brings a sequence's prompt with its audio, and their rows take the place
/// of the prompt's audio tokens.
pub struct Voxtral<B: Backend> {
    llm: Llama<B>,
    config: VoxtralConfig,
    encoder: WhisperEncoder<B>,
    linear_1: B::Buffer,
    linear_2: B::Buffer,
    mid: B::Buffer,
    audio: B::Buffer,
    at: B::Indices,
    max_media: usize,
    max_windows: usize,
    plan: AttentionKernel,
    host: Host,
}

impl<B: Backend> Voxtral<B> {
    /// Builds the encoder and the projector (for `max_media` clips of up to
    /// `windows_per_clip` windows a step) first, then the decoder with
    /// `layout` in what memory is left.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        backend: B,
        config: VoxtralConfig,
        weights: &VoxtralWeights,
        layout: KvLayout,
        precision: Precision,
        max_media: usize,
        windows_per_clip: usize,
    ) -> Result<Self, ModelError> {
        if max_media == 0 || windows_per_clip == 0 {
            return Err(ModelError::Batch(
                "a Voxtral model needs room for one window a step".to_string(),
            ));
        }
        let b = &backend;
        let max_windows = max_media * windows_per_clip;
        let tokens = max_windows * config.tokens_per_window();
        let hidden = config.text.hidden_size;
        let wd = precision.weights;
        let encoder =
            WhisperEncoder::new(b, &weights.encoder, config.encoder, max_windows, precision)?;
        let linear_1 = b.upload_as(&weights.linear_1, wd)?;
        let linear_2 = b.upload_as(&weights.linear_2, wd)?;
        let mid = b.alloc(tokens * hidden)?;
        let audio = b.alloc(tokens * hidden)?;
        let at = b.alloc_indices(tokens)?;
        let mut llm = Llama::with_precision(
            backend,
            config.text.clone(),
            &weights.decoder,
            layout,
            precision,
        )?;
        // Untuned, each kind of step takes the kernel built for it: the
        // decoder's, and the prefill kernel for the encoder's windows.
        let kernels = llm.backend().attention_kernels();
        let text = &config.text;
        llm.set_attention_plan(AttentionPlan::default_for(
            &kernels,
            &PagedAttention {
                n_heads: text.n_heads,
                n_kv_heads: text.n_kv_heads,
                head_dim: text.head_dim,
                page_size: layout.page_size,
                max_pages: layout.max_context.div_ceil(layout.page_size),
                kernel: AttentionKernel::Reference,
                kv_dtype: precision.kv_cache,
                rules: Default::default(),
            },
        ));
        let e = &config.encoder;
        let plan = AttentionPlan::default_for(
            &kernels,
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
            llm,
            config,
            encoder,
            linear_1,
            linear_2,
            mid,
            audio,
            at,
            max_media,
            max_windows,
            plan,
            host: Host::default(),
        })
    }

    pub fn config(&self) -> &VoxtralConfig {
        &self.config
    }

    pub fn decoder(&self) -> &Llama<B> {
        &self.llm
    }

    /// Every window of `media` (each a whole number of 30 s windows) through
    /// the encoder and the projector; the rows end in `audio`. Returns how
    /// many: one per audio token.
    fn run_audio(&mut self, media: &[&Media]) -> Result<usize, ModelError> {
        let c = &self.config;
        let (frames, bins) = (c.encoder.frames(), c.encoder.n_mels);
        let mut windows: Vec<&[f32]> = Vec::new();
        for m in media {
            if m.bins != bins
                || m.frames == 0
                || m.frames % frames != 0
                || m.features.len() != m.frames * bins
            {
                return Err(ModelError::Batch(format!(
                    "a clip of {} frames of {} bins; the model reads whole windows of {frames} of {bins}",
                    m.frames, m.bins
                )));
            }
            windows.extend(m.features.chunks_exact(frames * bins));
        }
        if windows.len() > self.max_windows {
            return Err(ModelError::Batch(format!(
                "{} windows of audio in a step, at most {}",
                windows.len(),
                self.max_windows
            )));
        }
        let b = self.llm.backend();
        let rows = self.encoder.run(b, &windows, self.plan)?;
        // The encoder's rows, `group` side by side, are the projector's.
        let (group, hidden) = (c.group, c.text.hidden_size);
        let tokens = rows / group;
        b.matmul(
            &self.linear_1,
            &self.encoder.buffers.xb,
            tokens,
            group * c.encoder.d_model,
            &mut self.mid,
        )?;
        b.gelu(&mut self.mid, tokens * hidden, false)?;
        b.matmul(&self.linear_2, &self.mid, tokens, hidden, &mut self.audio)?;
        Ok(tokens)
    }

    /// The projected rows of `media`, one per audio token, clip after clip.
    pub fn audio_rows(&mut self, media: &[&Media]) -> Result<&[f32], ModelError> {
        let tokens = self.run_audio(media)?;
        self.host
            .out
            .resize(tokens * self.config.text.hidden_size, 0.0);
        self.llm
            .backend()
            .download(&self.audio, &mut self.host.out)?;
        Ok(&self.host.out)
    }

    /// Runs the audio of the chunks that bring it and writes where its rows
    /// go. Returns whether any did.
    fn place_audio(&mut self, chunks: &[SeqChunk<'_>]) -> Result<bool, ModelError> {
        let token = self.config.audio_token;
        let without =
            |c: &SeqChunk<'_>| c.media.is_none() && c.pos == 0 && c.tokens.contains(&token);
        if chunks.iter().any(without) {
            return Err(ModelError::Batch(
                "audio tokens in a prompt without audio".to_string(),
            ));
        }
        let media: Vec<&Media> = chunks.iter().filter_map(|c| c.media).collect();
        if media.is_empty() {
            return Ok(false);
        }
        let rows = self.run_audio(&media)?;
        let per_window = self.config.tokens_per_window();
        let frames = self.config.encoder.frames();
        let h = &mut self.host;
        h.at.clear();
        let mut first = 0;
        for c in chunks {
            if let Some(m) = c.media {
                let before = h.at.len();
                h.at.extend(
                    c.tokens
                        .iter()
                        .enumerate()
                        .filter(|&(_, &t)| t == token)
                        .map(|(i, _)| (first + i) as u32),
                );
                let want = m.frames / frames * per_window;
                if h.at.len() - before != want {
                    return Err(ModelError::Batch(format!(
                        "a prompt with {} audio tokens for a clip of {want} rows",
                        h.at.len() - before
                    )));
                }
            }
            first += c.tokens.len();
        }
        debug_assert_eq!(h.at.len(), rows);
        self.llm
            .backend()
            .write_indices(&h.at, first as u32, &mut self.at)?;
        Ok(true)
    }

    pub fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], ModelError> {
        if self.place_audio(chunks)? {
            let inject = Injection {
                rows: &self.audio,
                at: &self.at,
            };
            self.llm.step_with(chunks, Some(inject))
        } else {
            self.llm.step(chunks)
        }
    }

    pub fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], ModelError> {
        if self.place_audio(chunks)? {
            let inject = Injection {
                rows: &self.audio,
                at: &self.at,
            };
            self.llm.step_logits_with(chunks, Some(inject))
        } else {
            self.llm.step_logits(chunks)
        }
    }
}

impl<B: Backend> BatchLanguageModel for Voxtral<B> {
    fn vocab_size(&self) -> usize {
        BatchLanguageModel::vocab_size(&self.llm)
    }

    fn page_size(&self) -> usize {
        self.llm.page_size()
    }

    fn total_pages(&self) -> usize {
        self.llm.total_pages()
    }

    fn max_batch(&self) -> usize {
        BatchLanguageModel::max_batch(&self.llm)
    }

    fn max_tokens(&self) -> usize {
        BatchLanguageModel::max_tokens(&self.llm)
    }

    fn max_context(&self) -> usize {
        BatchLanguageModel::max_context(&self.llm)
    }

    fn max_media(&self) -> usize {
        self.max_media
    }

    fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], GenerateError> {
        Ok(Voxtral::step(self, chunks)?)
    }

    fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], GenerateError> {
        Ok(Voxtral::step_logits(self, chunks)?)
    }

    fn attention_kernels(&self) -> Vec<AttentionKernel> {
        BatchLanguageModel::attention_kernels(&self.llm)
    }

    fn default_attention_plan(&self) -> AttentionPlan {
        BatchLanguageModel::default_attention_plan(&self.llm)
    }

    fn attention_window(&self) -> Option<usize> {
        BatchLanguageModel::attention_window(&self.llm)
    }

    fn near_pages(&self) -> Option<NearLayout> {
        self.llm.near_pages()
    }

    fn copy_near_pages(&mut self, pairs: &[(u32, u32)]) -> Result<(), GenerateError> {
        self.llm.copy_near_pages(pairs)
    }

    fn compare_attention(
        &mut self,
        chunks: &[SeqChunk<'_>],
        kernels: &[AttentionKernel],
    ) -> Result<Option<Vec<KernelCheck>>, GenerateError> {
        BatchLanguageModel::compare_attention(&mut self.llm, chunks, kernels)
    }

    fn set_attention_plan(&mut self, plan: AttentionPlan) {
        self.plan = plan.prefill;
        self.llm.set_attention_plan(plan);
    }

    fn attention_plan(&self) -> AttentionPlan {
        self.llm.attention_plan()
    }

    fn precision(&self) -> Precision {
        self.llm.precision()
    }

    fn set_graphs(&mut self, on: bool) {
        self.llm.set_graphs(on);
    }

    fn graphs_enabled(&self) -> bool {
        self.llm.graphs_enabled()
    }
}
