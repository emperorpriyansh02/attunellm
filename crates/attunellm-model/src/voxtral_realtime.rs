//! Voxtral Realtime (Mistral's model that writes down speech while it is
//! spoken, as Hugging Face's `VoxtralRealtimeForConditionalGeneration` stores
//! it). Unlike Voxtral, it has no audio tokens in its prompt: every token, of
//! the prompt and of the answer, stands for 80 ms of sound, whose row is added
//! to the token's embedding. So it writes one token for each 80 ms, a sign for
//! "nothing yet" among them, a fixed delay behind the speaker.
//!
//! - The encoder is causal: two convolutions that see the past alone, then
//!   layers like a decoder's (rotary, RMSNorm, SwiGLU) in which a row sees the
//!   15 s before it. It runs as a `Llama` of its own, its cache a ring of
//!   pages, so a clip is read a part at a time in the same memory.
//! - The delay is told to every decoder layer by a factor on the norm before
//!   its feed-forward, a function of the delay alone: it goes into the norm's
//!   weights as they are loaded.

use attunellm_core::{
    AttentionKernel, AttentionPlan, Backend, BatchLanguageModel, Conv1d, Dtype, GenerateError,
    KernelCheck, Media, NearLayout, Precision, SeqChunk, WeightSource,
};
use attunellm_quant::DequantRegistry;
use serde_json::{Value, json};

use crate::cache::KvLayout;
use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::llama::Llama;
use crate::weights::{
    AttentionWeights, LayerBiases, LayerWeights, LlamaWeights, Mixer, Mlp, tensor,
};

/// The width between the two matrices that make a layer's factor.
const DELAY_RANK: usize = 32;
/// Mel frames the encoder reads at a time, and the earlier ones its
/// convolutions need to go on.
const FRAMES: usize = 2048;
const LEAD: usize = 4;
/// Rows a page of the encoder's cache holds.
const PAGE: usize = 128;
/// The longest clip, in the encoder's rows: 10 minutes and the padding.
const MOST_ROWS: usize = 256 * PAGE;

#[derive(Clone, Debug, PartialEq)]
pub struct VoxtralRealtimeConfig {
    /// The encoder's layers, as a decoder's that reads no tokens.
    pub encoder: LlamaConfig,
    pub n_mels: usize,
    pub text: LlamaConfig,
    /// Encoder rows, and mel frames, a token stands for.
    pub group: usize,
    pub frames_per_token: usize,
    /// Tokens the text is behind the sound.
    pub delay: usize,
}

impl VoxtralRealtimeConfig {
    pub fn is_realtime(config_json: &str) -> bool {
        serde_json::from_str::<Value>(config_json)
            .is_ok_and(|v| v["model_type"].as_str() == Some("voxtral_realtime"))
    }

    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        let a = &v["audio_config"];
        let number = |v: &Value, name: &str| {
            let n = v[name].as_u64().filter(|&n| n > 0);
            n.map(|n| n as usize)
                .ok_or_else(|| ModelError::Config(format!("`{name}` is missing")))
        };
        for (name, said) in [
            ("activation_function", &a["activation_function"]),
            ("projector_hidden_act", &v["projector_hidden_act"]),
        ] {
            if !matches!(said.as_str(), None | Some("gelu")) {
                return Err(ModelError::Unsupported(format!("{name} {said}")));
            }
        }
        // A Mistral with biases and a table of one token, which none reads.
        let mut shape = json!({"model_type": "mistral", "vocab_size": 1, "tie_word_embeddings": true,
            "max_position_embeddings": MOST_ROWS});
        for name in [
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "rms_norm_eps",
            "hidden_act",
            "sliding_window",
            "rope_parameters",
        ] {
            shape[name] = a[name].clone();
        }
        let mut encoder = LlamaConfig::from_json(&shape.to_string())?;
        encoder.attention_bias = true;
        encoder.layer_biases = true;
        encoder.ring = encoder.sliding_window.is_some();
        let mut said = v["text_config"].clone();
        said["model_type"] = "mistral".into();
        said["quantization_config"] = v["quantization_config"].clone();
        if said["quantization_config"].is_null() {
            said.as_object_mut()
                .map(|s| s.remove("quantization_config"));
        }
        let text = LlamaConfig::from_json(&said.to_string())?;
        let c = Self {
            encoder,
            n_mels: number(a, "num_mel_bins")?,
            text,
            group: number(&v, "downsample_factor")?,
            frames_per_token: number(&v, "audio_length_per_tok")?,
            delay: number(&v, "default_num_delay_tokens")?,
        };
        // The second convolution halves the frames.
        if c.frames_per_token != 2 * c.group || !FRAMES.is_multiple_of(c.frames_per_token) {
            return Err(ModelError::Config(format!(
                "{} frames a token from {} rows of two",
                c.frames_per_token, c.group
            )));
        }
        Ok(c)
    }
}

pub struct VoxtralRealtimeWeights {
    /// The convolutions' taps, [out][taps · in], and biases.
    pub conv1: (Vec<f32>, Vec<f32>),
    pub conv2: (Vec<f32>, Vec<f32>),
    pub encoder: LlamaWeights,
    pub linear_1: Vec<f32>,
    pub linear_2: Vec<f32>,
    pub text: LlamaWeights,
}

/// What a delay of so many tokens is told as: cosines, then sines.
fn told(delay: usize, width: usize) -> Vec<f32> {
    let half = width / 2;
    let angle = |i: usize| delay as f32 * (-(10_000f32.ln()) * i as f32 / half as f32).exp();
    let cosines = (0..half).map(|i| angle(i).cos());
    cosines.chain((0..half).map(|i| angle(i).sin())).collect()
}

/// `w · x` for `w` of rows as long as `x`.
fn times(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

/// GELU in its exact form, `x · Φ(x)`.
fn gelu(x: f32) -> f32 {
    let x = f64::from(x);
    (0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))) as f32
}

/// The error function: its series, and far out its asymptotic one.
fn erf(x: f64) -> f64 {
    let root = std::f64::consts::PI.sqrt();
    if x.abs() < 3.0 {
        let (mut term, mut sum) = (x, x);
        for n in 1..60 {
            term *= -x * x / f64::from(n);
            sum += term / f64::from(2 * n + 1);
        }
        return 2.0 / root * sum;
    }
    let y = 1.0 / (2.0 * x * x);
    let rest = (-x * x).exp() / (x * root) * (1.0 - y + 3.0 * y * y - 15.0 * y * y * y);
    x.signum() - rest
}

impl VoxtralRealtimeWeights {
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &VoxtralRealtimeConfig,
    ) -> Result<Self, ModelError> {
        let get = |name: String, shape: &[usize]| tensor(source, registry, &name, shape);
        let (e, d) = (&c.encoder, c.encoder.hidden_size);
        // [out][in][taps] in the file.
        let conv = |name: &str, channels: usize| {
            let at = format!("audio_tower.embedder.{name}");
            let w = get(format!("{at}.weight"), &[d, channels, 3])?;
            let taps = w
                .chunks_exact(3 * channels)
                .flat_map(|f| (0..3).flat_map(move |t| (0..channels).map(move |i| f[3 * i + t])))
                .collect();
            Ok::<_, ModelError>((taps, get(format!("{at}.bias"), &[d])?))
        };
        let (q, kv, ffn) = (e.q_dim(), e.kv_dim(), e.intermediate_size);
        let layer = |i: usize| {
            let at = format!("audio_tower.layers.{i}");
            let get = |name: &str, shape: &[usize]| get(format!("{at}.{name}"), shape);
            Ok::<_, ModelError>(LayerWeights {
                attn_norm: get("self_attn_layer_norm.weight", &[d])?,
                mixer: Mixer::Attention(AttentionWeights {
                    wq: get("self_attn.q_proj.weight", &[q, d])?,
                    wk: get("self_attn.k_proj.weight", &[kv, d])?,
                    wv: get("self_attn.v_proj.weight", &[kv, d])?,
                    wo: get("self_attn.o_proj.weight", &[d, q])?,
                    bq: Some(get("self_attn.q_proj.bias", &[q])?),
                    bk: Some(vec![0.0; kv]),
                    bv: Some(get("self_attn.v_proj.bias", &[kv])?),
                    q_norm: None,
                    k_norm: None,
                    w_out_gate: None,
                    index: None,
                    latent: None,
                }),
                post_attn_norm: None,
                mlp_norm: get("final_layer_norm.weight", &[d])?,
                mlp: Some(Mlp {
                    gate: get("mlp.gate_proj.weight", &[ffn, d])?,
                    up: get("mlp.up_proj.weight", &[ffn, d])?,
                    down: get("mlp.down_proj.weight", &[d, ffn])?,
                }),
                biases: Some(LayerBiases {
                    mixed: get("self_attn.o_proj.bias", &[d])?,
                    down: get("mlp.down_proj.bias", &[d])?,
                    gate_up: vec![0.0; 2 * ffn],
                }),
                moe: None,
                post_mlp_norm: None,
                ple: None,
                scalar: None,
                altup: None,
                laurel: None,
                hyper: None,
                ngram: None,
            })
        };
        let hidden = c.text.hidden_size;
        let mut text = LlamaWeights::load(source, registry, &c.text)?;
        let delay = told(c.delay, hidden);
        let prefix = ["language_model.model.", "language_model."]
            .into_iter()
            .find(|p| {
                let name = format!("{p}layers.0.ada_rms_norm.linear1.weight");
                source.tensor_info(&name).is_ok()
            })
            .ok_or_else(|| ModelError::Config("no `ada_rms_norm` in the weights".to_string()))?;
        for (i, layer) in text.layers.iter_mut().enumerate() {
            let at = format!("{prefix}layers.{i}.ada_rms_norm");
            let first = get(format!("{at}.linear1.weight"), &[DELAY_RANK, hidden])?;
            let second = get(format!("{at}.linear2.weight"), &[hidden, DELAY_RANK])?;
            let low: Vec<f32> = times(&first, &delay).into_iter().map(gelu).collect();
            for (w, f) in layer.mlp_norm.iter_mut().zip(times(&second, &low)) {
                *w *= 1.0 + f;
            }
        }
        let linear = |name: &str, ins: usize| {
            get(
                format!("multi_modal_projector.{name}.weight"),
                &[hidden, ins],
            )
        };
        Ok(Self {
            conv1: conv("conv1", c.n_mels)?,
            conv2: conv("conv2", d)?,
            encoder: LlamaWeights {
                embed: vec![0.0; d],
                layers: (0..e.n_layers).map(layer).collect::<Result<_, _>>()?,
                final_norm: get("audio_tower.norm.weight".to_string(), &[d])?,
                lm_head: None,
                ple: None,
                altup_in: Vec::new(),
                altup_out: Vec::new(),
                mixer: None,
                ngrams: Vec::new(),
                conditioning: None,
                encoder: None,
                cross: Vec::new(),
            },
            linear_1: linear("linear_1", c.group * d)?,
            linear_2: linear("linear_2", hidden)?,
            text,
        })
    }
}

/// The encoder and the projector on a backend.
struct Ear<B: Backend> {
    conv1: (B::Buffer, B::Buffer),
    conv2: (B::Buffer, B::Buffer),
    layers: Llama<B>,
    linear_1: B::Buffer,
    linear_2: B::Buffer,
    mel: B::Buffer,
    cols: B::Buffer,
    conv: B::Buffer,
    stem: B::Buffer,
    rows: B::Buffer,
    mid: B::Buffer,
    out: B::Buffer,
    /// The pages of the cache's ring.
    ring: usize,
    host: Vec<f32>,
}

impl<B: Backend> Ear<B> {
    fn new(
        b: &B,
        c: &VoxtralRealtimeConfig,
        w: &VoxtralRealtimeWeights,
        precision: Precision,
    ) -> Result<Self, ModelError> {
        let (d, hidden) = (c.encoder.hidden_size, c.text.hidden_size);
        let (frames, rows) = (FRAMES + LEAD, (FRAMES + LEAD) / 2);
        let window = c.encoder.sliding_window.unwrap_or(MOST_ROWS);
        let ring = ((window + rows).div_ceil(PAGE) + 1).min(MOST_ROWS / PAGE);
        let layout = KvLayout {
            page_size: PAGE,
            pages: ring,
            max_batch: 1,
            max_tokens: rows,
            max_context: MOST_ROWS,
            host_bytes: 0,
            near_pages: None,
            fit: None,
        };
        // An encoder's cache holds seconds: no codes for it.
        let own = Precision {
            kv_cache: match precision.kv_cache {
                Dtype::F32 => Dtype::F32,
                _ => Dtype::F16,
            },
            ..precision
        };
        let mut layers =
            Llama::with_precision(b.clone(), c.encoder.clone(), &w.encoder, layout, own)?;
        let plan = layers.default_attention_plan();
        layers.set_attention_plan(plan);
        let (wd, tokens) = (precision.weights, rows / c.group);
        let conv = |w: &(Vec<f32>, Vec<f32>)| {
            Ok::<_, ModelError>((b.upload_as(&w.0, wd)?, b.upload(&w.1)?))
        };
        Ok(Self {
            conv1: conv(&w.conv1)?,
            conv2: conv(&w.conv2)?,
            layers,
            linear_1: b.upload_as(&w.linear_1, wd)?,
            linear_2: b.upload_as(&w.linear_2, wd)?,
            mel: b.alloc(frames * c.n_mels)?,
            // The first one's rows are two more, past the end.
            cols: b.alloc(((frames + 2) * 3 * c.n_mels).max(rows * 3 * d))?,
            conv: b.alloc(frames * d)?,
            stem: b.alloc(rows * d)?,
            rows: b.alloc(rows * d)?,
            mid: b.alloc(tokens * hidden)?,
            out: b.alloc(tokens * hidden)?,
            ring,
            host: Vec::new(),
        })
    }

    /// The rows of a clip: one of the decoder's width for each token.
    fn hear(
        &mut self,
        b: &B,
        c: &VoxtralRealtimeConfig,
        media: &Media,
    ) -> Result<Vec<f32>, ModelError> {
        let (bins, d, hidden) = (c.n_mels, c.encoder.hidden_size, c.text.hidden_size);
        let whole = media.frames.is_multiple_of(c.frames_per_token);
        if media.bins != bins || !whole || media.features.len() != media.frames * bins {
            return Err(ModelError::Batch(format!(
                "a clip of {} frames of {} bins; the model reads whole tokens of {} frames of {bins}",
                media.frames, media.bins, c.frames_per_token
            )));
        }
        if media.frames / 2 > MOST_ROWS {
            return Err(ModelError::Batch(format!(
                "a clip of {} frames, at most {}",
                media.frames,
                2 * MOST_ROWS
            )));
        }
        let mut heard = Vec::with_capacity(media.frames / c.frames_per_token * hidden);
        for from in (0..media.frames).step_by(FRAMES) {
            let lead = from.min(LEAD);
            let frames = (media.frames - from).min(FRAMES) + lead;
            let part = &media.features[(from - lead) * bins..][..frames * bins];
            self.host.clear();
            self.host.extend_from_slice(part);
            b.write(&self.host, &mut self.mel)?;
            // Two rows of nothing in front of each, as it sees the past alone;
            // those its zeros behind make are left.
            let first = Conv1d {
                rows: frames,
                channels: bins,
                kernel: 3,
                stride: 1,
                pad: 2,
            };
            b.im2col(&self.mel, first, 1, &mut self.cols)?;
            b.matmul(
                &self.conv1.0,
                &self.cols,
                frames,
                first.width(),
                &mut self.conv,
            )?;
            b.bias_add(&mut self.conv, &self.conv1.1, frames)?;
            b.gelu(&mut self.conv, frames * d, false)?;
            // One row of nothing in front; an even number leaves none behind.
            let second = Conv1d {
                rows: frames,
                channels: d,
                kernel: 3,
                stride: 2,
                pad: 1,
            };
            let all = frames / 2;
            b.im2col(&self.conv, second, 1, &mut self.cols)?;
            b.matmul(
                &self.conv2.0,
                &self.cols,
                all,
                second.width(),
                &mut self.stem,
            )?;
            b.bias_add(&mut self.stem, &self.conv2.1, all)?;
            b.gelu(&mut self.stem, all * d, false)?;
            let (skip, rows) = (lead / 2, all - lead / 2);
            b.copy(&self.stem, skip * d, &mut self.rows, 0, rows * d)?;
            let pos = from / 2;
            let pages: Vec<u32> = (0..(pos + rows).div_ceil(PAGE))
                .map(|p| (p % self.ring) as u32)
                .collect();
            let tokens = vec![0; rows];
            let chunk = SeqChunk {
                tokens: &tokens,
                pos,
                pages: &pages,
                near: None,
                slot: 0,
                media: None,
                prompt_len: 0,
                outs: 1,
            };
            let made = self.layers.encode_rows(&chunk, &self.rows)?;
            let n = rows / c.group;
            b.matmul(&self.linear_1, made, n, c.group * d, &mut self.mid)?;
            b.gelu(&mut self.mid, n * hidden, false)?;
            b.matmul(&self.linear_2, &self.mid, n, hidden, &mut self.out)?;
            let at = heard.len();
            heard.resize(at + n * hidden, 0.0);
            b.download(&self.out, &mut heard[at..])?;
        }
        Ok(heard)
    }
}

/// Voxtral Realtime on a backend, for clips that are there whole.
pub struct VoxtralRealtime<B: Backend> {
    config: VoxtralRealtimeConfig,
    llm: Llama<B>,
    ear: Ear<B>,
    /// Each slot's clip, a row a token.
    heard: Vec<Vec<f32>>,
    /// The rows of a step.
    step: Vec<f32>,
    max_media: usize,
}

impl<B: Backend> VoxtralRealtime<B> {
    pub fn new(
        backend: B,
        config: VoxtralRealtimeConfig,
        weights: &VoxtralRealtimeWeights,
        layout: KvLayout,
        precision: Precision,
        max_media: usize,
    ) -> Result<Self, ModelError> {
        let ear = Ear::new(&backend, &config, weights, precision)?;
        let text = config.text.clone();
        let mut llm = Llama::with_precision(backend, text, &weights.text, layout, precision)?;
        llm.add_to_embeddings()?;
        let plan = llm.default_attention_plan();
        llm.set_attention_plan(plan);
        Ok(Self {
            heard: vec![Vec::new(); BatchLanguageModel::max_batch(&llm)],
            config,
            llm,
            ear,
            step: Vec::new(),
            max_media: max_media.max(1),
        })
    }

    pub fn config(&self) -> &VoxtralRealtimeConfig {
        &self.config
    }

    /// The rows of a clip, one a token (for tests).
    pub fn rows(&mut self, media: &Media) -> Result<Vec<f32>, ModelError> {
        self.ear.hear(self.llm.backend(), &self.config, media)
    }

    /// Listens to the clips that come with `chunks`, and puts each token's row
    /// where the decoder adds it.
    fn listen(&mut self, chunks: &[SeqChunk<'_>]) -> Result<(), ModelError> {
        let d = self.config.text.hidden_size;
        for c in chunks {
            if let Some(media) = c.media.filter(|_| c.pos == 0) {
                let rows = self.ear.hear(self.llm.backend(), &self.config, media)?;
                let slots = self.heard.len();
                *self
                    .heard
                    .get_mut(c.slot)
                    .ok_or_else(|| ModelError::Batch(format!("slot {} of {slots}", c.slot)))? =
                    rows;
            }
        }
        self.step.clear();
        for c in chunks {
            let heard = self.heard.get(c.slot);
            let rows = heard.and_then(|h| h.get(c.pos * d..(c.pos + c.tokens.len()) * d));
            self.step.extend_from_slice(rows.ok_or_else(|| {
                ModelError::Batch(format!(
                    "tokens {} to {} of a clip that has no more sound",
                    c.pos,
                    c.pos + c.tokens.len()
                ))
            })?);
        }
        self.llm.write_additions(&self.step)
    }
}

impl<B: Backend> BatchLanguageModel for VoxtralRealtime<B> {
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
        self.listen(chunks)?;
        Ok(self.llm.step(chunks)?)
    }

    fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], GenerateError> {
        self.listen(chunks)?;
        Ok(self.llm.step_logits(chunks)?)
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
