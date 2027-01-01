//! Qwen3-ASR (Qwen's speech recognizer, as transformers'
//! `Qwen3ASRForConditionalGeneration` stores it: the `-hf` checkpoints), and
//! its audio tower, which Hima's ears start from.
//!
//! The audio tower reads a clip's log-mel frames in chunks of `2·n_window`
//! frames (1 s): three 3×3 convolutions with stride 2 and GELU over time ×
//! frequency (13 positions a chunk), a linear layer over each position's
//! bands and channels, sinusoidal positions that restart every chunk, then
//! pre-norm layers that attend within windows (`n_window_infer` frames'
//! worth of positions), and a LayerNorm. The projector (linear, GELU,
//! linear) turns each position into a row of the decoder's width, and those
//! rows take the place of the prompt's audio tokens in a Qwen3 decoder.

use attunellm_core::{
    AttentionKernel, AttentionPlan, Backend, BatchLanguageModel, Conv2d, DeviceBuffer,
    GenerateError, KernelCheck, Media, NearLayout, PagedAttention, Precision, SeqChunk,
    WeightSource, load_f32,
};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::audio_encoder::{EncoderLayer, LayerBuffers, PAGE, upload_layer};
use crate::cache::KvLayout;
use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::llama::{Injection, Llama};
use crate::weights::LlamaWeights;

/// Chunks the convolutions read at once.
const GROUP: usize = 8;

/// Positions the convolutions leave from `n` frames or bands: three times
/// (n − 1) / 2 + 1, and none from none.
pub fn conv_len(n: usize) -> usize {
    (0..3).fold(n, |n, _| if n == 0 { 0 } else { (n - 1) / 2 + 1 })
}

/// The audio tower's shape (`audio_config`).
#[derive(Clone, Debug, PartialEq)]
pub struct AudioTowerConfig {
    pub n_mels: usize,
    pub d_model: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    /// Half the frames of a chunk.
    pub n_window: usize,
    /// Frames whose positions share an attention window.
    pub n_window_infer: usize,
    /// The convolutions' channels (`downsample_hidden_size`).
    pub channels: usize,
    /// The projector's output: the decoder's width.
    pub output_dim: usize,
}

fn num(v: &Value, key: &str) -> Option<usize> {
    v[key].as_u64().map(|n| n as usize)
}

impl AudioTowerConfig {
    pub fn from_value(v: &Value) -> Result<Self, ModelError> {
        let c = Self {
            n_mels: num(v, "num_mel_bins").unwrap_or(128),
            d_model: num(v, "d_model").unwrap_or(1024),
            layers: num(v, "encoder_layers").unwrap_or(24),
            heads: num(v, "encoder_attention_heads").unwrap_or(16),
            ffn: num(v, "encoder_ffn_dim").unwrap_or(4096),
            n_window: num(v, "n_window").unwrap_or(50),
            n_window_infer: num(v, "n_window_infer").unwrap_or(800),
            channels: num(v, "downsample_hidden_size").unwrap_or(480),
            output_dim: num(v, "output_dim").unwrap_or(3584),
        };
        let activation = v["activation_function"].as_str().unwrap_or("gelu");
        if activation != "gelu" {
            return Err(ModelError::Unsupported(format!("activation {activation}")));
        }
        if c.heads == 0 || !c.d_model.is_multiple_of(c.heads) || c.n_window == 0 {
            return Err(ModelError::Config(format!("audio tower {c:?}")));
        }
        if !c.n_window_infer.is_multiple_of(c.chunk_frames()) || c.n_window_infer == 0 {
            return Err(ModelError::Config(format!(
                "n_window_infer {} is not a whole number of {}-frame chunks",
                c.n_window_infer,
                c.chunk_frames()
            )));
        }
        Ok(c)
    }

    /// Frames in a chunk.
    pub fn chunk_frames(&self) -> usize {
        2 * self.n_window
    }

    /// Positions a whole chunk gives (13 for 100 frames).
    pub fn chunk_positions(&self) -> usize {
        conv_len(self.chunk_frames())
    }

    /// Frequency bands the convolutions leave (16 for 128 bins).
    pub fn bands(&self) -> usize {
        conv_len(self.n_mels)
    }

    /// Positions in an attention window.
    pub fn window_rows(&self) -> usize {
        self.chunk_positions() * (self.n_window_infer / self.chunk_frames())
    }

    /// The rows a clip of `frames` frames gives: 13 a whole chunk, and what
    /// the convolutions leave of the last part.
    pub fn rows(&self, frames: usize) -> usize {
        let chunk = self.chunk_frames();
        frames / chunk * self.chunk_positions() + conv_len(frames % chunk)
    }
}

/// A Qwen3-ASR model's shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3AsrConfig {
    pub tower: AudioTowerConfig,
    pub text: LlamaConfig,
    /// The prompt token each audio row takes the place of.
    pub audio_token: u32,
    pub eos: Vec<u32>,
}

impl Qwen3AsrConfig {
    pub fn is_qwen3_asr(config_json: &str) -> bool {
        serde_json::from_str::<Value>(config_json)
            .is_ok_and(|v| v["model_type"].as_str() == Some("qwen3_asr"))
    }

    pub fn from_json(text: &str) -> Result<Self, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        if v["model_type"].as_str() != Some("qwen3_asr") {
            return Err(ModelError::Config(format!(
                "model_type {} is not qwen3_asr",
                v["model_type"]
            )));
        }
        let tower = AudioTowerConfig::from_value(&v["audio_config"])?;
        let text_config = LlamaConfig::from_json(text)?;
        if tower.output_dim != text_config.hidden_size {
            return Err(ModelError::Config(format!(
                "the projector gives {} values a row, the decoder reads {}",
                tower.output_dim, text_config.hidden_size
            )));
        }
        let eos = match &v["eos_token_id"] {
            Value::Array(a) => a
                .iter()
                .filter_map(|x| x.as_u64())
                .map(|x| x as u32)
                .collect(),
            Value::Number(n) => n.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
            _ => vec![151643, 151645],
        };
        Ok(Self {
            tower,
            text: text_config,
            audio_token: num(&v, "audio_token_id").unwrap_or(151676) as u32,
            eos,
        })
    }
}

/// The audio tower's weights in f32, laid out for the backend's ops.
#[derive(Clone, Debug)]
pub struct AudioTowerWeights {
    /// The three convolutions, [out][time tap][band tap][in], with biases.
    pub convs: Vec<(Vec<f32>, Vec<f32>)>,
    /// [d][band][channel].
    pub conv_out: Vec<f32>,
    pub layers: Vec<EncoderLayer<Vec<f32>>>,
    pub ln_post: (Vec<f32>, Vec<f32>),
}

/// The projector into the decoder: linear, GELU, linear, and (Hima's
/// bridge) a LayerNorm.
#[derive(Clone, Debug)]
pub struct ProjectorWeights {
    pub l1: (Vec<f32>, Vec<f32>),
    pub l2: (Vec<f32>, Vec<f32>),
    pub ln: Option<(Vec<f32>, Vec<f32>)>,
}

struct Reader<'a> {
    source: &'a dyn WeightSource,
    registry: &'a DequantRegistry,
    prefix: String,
}

impl Reader<'_> {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ModelError> {
        let full = format!("{}{name}", self.prefix);
        let info = self.source.tensor_info(&full)?;
        if info.shape != shape {
            return Err(ModelError::Shape {
                name: full,
                expected: shape.to_vec(),
                got: info.shape.clone(),
            });
        }
        Ok(load_f32(self.source, self.registry, &full)?)
    }

    fn linear(
        &self,
        name: &str,
        out: usize,
        inp: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        Ok((
            self.get(&format!("{name}.weight"), &[out, inp])?,
            self.get(&format!("{name}.bias"), &[out])?,
        ))
    }

    fn ln(&self, name: &str, d: usize) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        Ok((
            self.get(&format!("{name}.weight"), &[d])?,
            self.get(&format!("{name}.bias"), &[d])?,
        ))
    }
}

impl AudioTowerWeights {
    /// Reads the tower under `prefix` (`model.audio_tower.` in Qwen3-ASR).
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &AudioTowerConfig,
        prefix: &str,
    ) -> Result<Self, ModelError> {
        let r = Reader {
            source,
            registry,
            prefix: prefix.to_string(),
        };
        let (d, ch) = (c.d_model, c.channels);
        let mut convs = Vec::with_capacity(3);
        for (k, cin) in [(1, 1), (2, ch), (3, ch)] {
            let w = r.get(&format!("conv2d{k}.weight"), &[ch, cin, 3, 3])?;
            let mut t = vec![0.0; w.len()];
            // [out][in][band tap j][time tap i] → [out][i][j][in].
            for o in 0..ch {
                for i_in in 0..cin {
                    for j in 0..3 {
                        for i in 0..3 {
                            t[(o * 9 + i * 3 + j) * cin + i_in] =
                                w[((o * cin + i_in) * 3 + j) * 3 + i];
                        }
                    }
                }
            }
            convs.push((t, r.get(&format!("conv2d{k}.bias"), &[ch])?));
        }
        let bands = c.bands();
        let w = r.get("conv_out.weight", &[d, ch * bands])?;
        // [d][channel][band] → [d][band][channel].
        let mut conv_out = vec![0.0; w.len()];
        for o in 0..d {
            for c_ in 0..ch {
                for f in 0..bands {
                    conv_out[o * ch * bands + f * ch + c_] = w[o * ch * bands + c_ * bands + f];
                }
            }
        }
        let mut layers = Vec::with_capacity(c.layers);
        for i in 0..c.layers {
            let p = format!("layers.{i}");
            let (wq, bq) = r.linear(&format!("{p}.self_attn.q_proj"), d, d)?;
            let (wk, bk) = r.linear(&format!("{p}.self_attn.k_proj"), d, d)?;
            let (wv, bv) = r.linear(&format!("{p}.self_attn.v_proj"), d, d)?;
            let (wo, bo) = r.linear(&format!("{p}.self_attn.out_proj"), d, d)?;
            let (fc1, b1) = r.linear(&format!("{p}.fc1"), c.ffn, d)?;
            let (fc2, b2) = r.linear(&format!("{p}.fc2"), d, c.ffn)?;
            layers.push(EncoderLayer {
                ln1: r.ln(&format!("{p}.self_attn_layer_norm"), d)?,
                wqkv: [wq, wk, wv].concat(),
                bqkv: [bq, bk, bv].concat(),
                wo,
                bo,
                ln2: r.ln(&format!("{p}.final_layer_norm"), d)?,
                fc1,
                b1,
                fc2,
                b2,
            });
        }
        Ok(Self {
            convs,
            conv_out,
            layers,
            ln_post: r.ln("ln_post", d)?,
        })
    }
}

impl ProjectorWeights {
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &AudioTowerConfig,
        prefix: &str,
    ) -> Result<Self, ModelError> {
        let r = Reader {
            source,
            registry,
            prefix: prefix.to_string(),
        };
        Ok(Self {
            l1: r.linear("linear_1", c.d_model, c.d_model)?,
            l2: r.linear("linear_2", c.output_dim, c.d_model)?,
            ln: None,
        })
    }

    /// Hima's bridge under `prefix`: `d_model` to `hidden` to `out`, then a
    /// LayerNorm.
    pub fn load_bridge(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        prefix: &str,
        d_model: usize,
        hidden: usize,
        out: usize,
    ) -> Result<Self, ModelError> {
        let r = Reader {
            source,
            registry,
            prefix: prefix.to_string(),
        };
        Ok(Self {
            l1: r.linear("linear_1", hidden, d_model)?,
            l2: r.linear("linear_2", out, hidden)?,
            ln: Some(r.ln("norm", out)?),
        })
    }

    /// The width between the two linear layers.
    pub fn hidden(&self) -> usize {
        self.l1.1.len()
    }
}

/// Sinusoidal positions, [length][channels]: sines, then cosines, as
/// transformers computes them in f32.
pub fn sinusoids(length: usize, channels: usize) -> Vec<f32> {
    let half = channels / 2;
    let step = (10_000f64.ln() / (half.saturating_sub(1).max(1)) as f64) as f32;
    let inv: Vec<f32> = (0..half).map(|k| (-step * k as f32).exp()).collect();
    let mut out = vec![0.0; length * channels];
    for t in 0..length {
        for (k, &f) in inv.iter().enumerate() {
            let x = t as f32 * f;
            out[t * channels + k] = x.sin();
            out[t * channels + half + k] = x.cos();
        }
    }
    out
}

/// The audio tower and the projector on a backend.
struct DeviceTower<T> {
    convs: Vec<(T, T)>,
    conv_out: T,
    positions: T,
    layers: Vec<EncoderLayer<T>>,
    ln_post: (T, T),
    l1: (T, T),
    l2: (T, T),
    ln: Option<(T, T)>,
    /// A learned row put after each clip's rows (Hima's "now write").
    trailing: Option<T>,
}

/// The tower's buffers, for `max_chunks` chunks a step.
struct TowerScratch<B: Backend> {
    mel: B::Buffer,
    group: B::Buffer,
    cols: B::Buffer,
    c1: B::Buffer,
    c2: B::Buffer,
    c3: B::Buffer,
    piece: B::Buffer,
    conv_rows: B::Buffer,
    layers: LayerBuffers<B>,
    valid: B::Indices,
    mid: B::Buffer,
    /// The projector's output before its LayerNorm, when it has one.
    pre: Option<B::Buffer>,
    audio: B::Buffer,
    /// Each clip's rows and its trailing row, when there is one.
    joined: Option<B::Buffer>,
    at: B::Indices,
}

#[derive(Default)]
struct Host {
    mel: Vec<f32>,
    valid: Vec<u32>,
    windows: Vec<usize>,
    at: Vec<u32>,
    out: Vec<f32>,
}

/// Qwen3-ASR on a backend: the audio tower runs in the step that brings a
/// sequence's prompt with its audio, and its rows take the place of the
/// prompt's audio tokens.
pub struct Qwen3Asr<B: Backend> {
    llm: Llama<B>,
    config: Qwen3AsrConfig,
    tower: DeviceTower<B::Buffer>,
    s: TowerScratch<B>,
    max_media: usize,
    max_chunks: usize,
    plan: AttentionKernel,
    host: Host,
}

/// The shapes of the three convolutions of one chunk.
fn conv_shapes(c: &AudioTowerConfig) -> [Conv2d; 3] {
    let mut rows = c.chunk_frames();
    let mut cols = c.n_mels;
    let mut out = [Conv2d {
        rows: 0,
        cols: 0,
        channels: 1,
        kernel: 3,
        stride: 2,
        pad: [[1, 1]; 2],
    }; 3];
    for (k, conv) in out.iter_mut().enumerate() {
        *conv = Conv2d {
            rows,
            cols,
            channels: if k == 0 { 1 } else { c.channels },
            kernel: 3,
            stride: 2,
            pad: [[1, 1]; 2],
        };
        rows = conv_len_once(rows);
        cols = conv_len_once(cols);
    }
    out
}

fn conv_len_once(n: usize) -> usize {
    if n == 0 { 0 } else { (n - 1) / 2 + 1 }
}

impl<B: Backend> Qwen3Asr<B> {
    /// Builds the audio tower (for `max_media` clips of up to `max_seconds`
    /// chunks a step) first, then the decoder with `layout` in what memory
    /// is left.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        backend: B,
        config: Qwen3AsrConfig,
        tower: &AudioTowerWeights,
        projector: &ProjectorWeights,
        decoder: &LlamaWeights,
        layout: KvLayout,
        precision: Precision,
        max_media: usize,
        max_seconds: usize,
    ) -> Result<Self, ModelError> {
        let c = &config.tower;
        let b = &backend;
        let wd = precision.weights;
        let (d, ch) = (c.d_model, c.channels);
        let max_media = max_media.max(1);
        let max_chunks = max_media * max_seconds.max(1);
        let per_chunk = c.chunk_positions();
        let max_rows = max_chunks * per_chunk;
        let shapes = conv_shapes(c);
        let g = GROUP.min(max_chunks);
        let cols = shapes
            .iter()
            .map(|s| {
                let (r, q) = s.out_shape().unwrap_or((0, 0));
                r * q * s.width()
            })
            .max()
            .unwrap_or(0);
        let out_positions = |k: usize| {
            let (r, q) = shapes[k].out_shape().unwrap_or((0, 0));
            r * q
        };
        let up = |v: &Vec<f32>| b.upload(v);
        let tower_device = DeviceTower {
            convs: tower
                .convs
                .iter()
                .map(|(w, bias)| Ok((b.upload_as(w, wd)?, up(bias)?)))
                .collect::<Result<Vec<_>, ModelError>>()?,
            conv_out: b.upload_as(&tower.conv_out, wd)?,
            positions: up(&sinusoids(per_chunk, d))?,
            layers: tower
                .layers
                .iter()
                .map(|w| upload_layer(b, w, wd))
                .collect::<Result<Vec<_>, _>>()?,
            ln_post: (up(&tower.ln_post.0)?, up(&tower.ln_post.1)?),
            l1: (b.upload_as(&projector.l1.0, wd)?, up(&projector.l1.1)?),
            l2: (b.upload_as(&projector.l2.0, wd)?, up(&projector.l2.1)?),
            ln: projector
                .ln
                .as_ref()
                .map(|(w, bias)| Ok::<_, ModelError>((up(w)?, up(bias)?)))
                .transpose()?,
            trailing: None,
        };
        let window = c.window_rows();
        let windows = max_rows.div_ceil(window) + max_media;
        let s = TowerScratch {
            mel: b.alloc(max_chunks * c.chunk_frames() * c.n_mels)?,
            group: b.alloc(g * c.chunk_frames() * c.n_mels)?,
            cols: b.alloc(g * cols)?,
            c1: b.alloc(g * out_positions(0) * ch)?,
            c2: b.alloc(g * out_positions(1) * ch)?,
            c3: b.alloc(g * out_positions(2) * ch)?,
            piece: b.alloc(g * per_chunk * d)?,
            conv_rows: b.alloc(max_rows * d)?,
            layers: LayerBuffers::new(
                b,
                max_rows,
                windows,
                window,
                d,
                c.heads,
                c.ffn,
                precision.kv_cache,
            )?,
            valid: b.alloc_indices(max_rows)?,
            mid: b.alloc(max_rows * projector.hidden())?,
            pre: if projector.ln.is_some() {
                Some(b.alloc(max_rows * c.output_dim)?)
            } else {
                None
            },
            audio: b.alloc(max_rows * c.output_dim)?,
            joined: None,
            at: b.alloc_indices(max_rows + max_media)?,
        };
        let mut llm =
            Llama::with_precision(backend, config.text.clone(), decoder, layout, precision)?;
        // Untuned, each kind of step takes the kernel built for it: the
        // decoder's, and the tower's prefill kernel for its windows.
        let kernels = llm.backend().attention_kernels();
        let text = &config.text;
        let decoder_plan = AttentionPlan::default_for(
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
        );
        let tower_plan = AttentionPlan::default_for(
            &kernels,
            &PagedAttention {
                n_heads: c.heads,
                n_kv_heads: c.heads,
                head_dim: c.d_model / c.heads,
                page_size: PAGE,
                max_pages: window.div_ceil(PAGE),
                kernel: AttentionKernel::Reference,
                kv_dtype: precision.kv_cache,
                rules: Default::default(),
            },
        );
        llm.set_attention_plan(decoder_plan);
        Ok(Self {
            llm,
            tower: tower_device,
            s,
            max_media,
            max_chunks,
            plan: tower_plan.prefill,
            host: Host::default(),
            config,
        })
    }

    pub fn config(&self) -> &Qwen3AsrConfig {
        &self.config
    }

    /// The decoder.
    pub fn decoder(&mut self) -> &mut Llama<B> {
        &mut self.llm
    }

    /// The audio rows of `media` (clips of real frames, frame-major, as many
    /// as `config.tower.rows` says each), one clip after another: after the
    /// tower, or after the projector too.
    pub fn audio_rows(&mut self, media: &[&Media], projected: bool) -> Result<&[f32], ModelError> {
        let rows = self.run_tower(media)?;
        let c = &self.config.tower;
        let (width, buf) = if projected {
            (c.output_dim, &self.s.audio)
        } else {
            (c.d_model, &self.s.layers.xb)
        };
        self.host.out.resize(rows * width, 0.0);
        self.llm.backend().download(buf, &mut self.host.out)?;
        Ok(&self.host.out)
    }

    /// The tower and the projector over `media`; the rows end in `s.audio`.
    /// Returns how many.
    fn run_tower(&mut self, media: &[&Media]) -> Result<usize, ModelError> {
        let c = self.config.tower.clone();
        let (d, chunk, per_chunk) = (c.d_model, c.chunk_frames(), c.chunk_positions());
        if media.is_empty() || media.len() > self.max_media {
            return Err(ModelError::Batch(format!(
                "{} clips for the audio tower, between 1 and {} allowed",
                media.len(),
                self.max_media
            )));
        }
        // Every clip's frames, zero-padded to whole chunks; which positions
        // are real; and each clip's attention windows.
        let h = &mut self.host;
        h.mel.clear();
        h.valid.clear();
        h.windows.clear();
        let mut chunks = 0;
        for m in media {
            if m.bins != c.n_mels || m.features.len() != m.frames * m.bins || m.frames == 0 {
                return Err(ModelError::Batch(format!(
                    "a clip of {} frames of {} bins; the tower reads {} bins",
                    m.frames, m.bins, c.n_mels
                )));
            }
            let n = m.frames.div_ceil(chunk);
            if chunks + n > self.max_chunks {
                return Err(ModelError::Batch(format!(
                    "{} s of audio in a step, at most {}",
                    chunks + n,
                    self.max_chunks
                )));
            }
            h.mel.extend_from_slice(&m.features);
            h.mel.resize((chunks + n) * chunk * c.n_mels, 0.0);
            for k in 0..n {
                let real = (m.frames - k * chunk).min(chunk);
                let first = (chunks + k) * per_chunk;
                h.valid
                    .extend((first..first + conv_len(real)).map(|r| r as u32));
            }
            let rows = c.rows(m.frames);
            let w = c.window_rows();
            h.windows.extend(std::iter::repeat_n(w, rows / w));
            if !rows.is_multiple_of(w) {
                h.windows.push(rows % w);
            }
            chunks += n;
        }
        let b = self.llm.backend();
        let s = &mut self.s;
        let t = &self.tower;
        b.write(&h.mel, &mut s.mel)?;
        // The convolutions, a group of chunks at a time.
        let shapes = conv_shapes(&c);
        let frame_values = chunk * c.n_mels;
        let mut done = 0;
        while done < chunks {
            let g = GROUP.min(chunks - done);
            b.copy(
                &s.mel,
                done * frame_values,
                &mut s.group,
                0,
                g * frame_values,
            )?;
            b.im2col_2d(&s.group, shapes[0], g, &mut s.cols)?;
            Self::conv(b, &t.convs[0], &s.cols, shapes[0], g, &mut s.c1)?;
            b.im2col_2d(&s.c1, shapes[1], g, &mut s.cols)?;
            Self::conv(b, &t.convs[1], &s.cols, shapes[1], g, &mut s.c2)?;
            b.im2col_2d(&s.c2, shapes[2], g, &mut s.cols)?;
            Self::conv(b, &t.convs[2], &s.cols, shapes[2], g, &mut s.c3)?;
            // Each position's bands and channels to d_model, then the
            // positions of its chunk.
            let bands_values = c.bands() * c.channels;
            b.matmul(
                &t.conv_out,
                &s.c3,
                g * per_chunk,
                bands_values,
                &mut s.piece,
            )?;
            b.bias_add(&mut s.piece, &t.positions, g)?;
            b.copy(
                &s.piece,
                0,
                &mut s.conv_rows,
                done * per_chunk * d,
                g * per_chunk * d,
            )?;
            done += g;
        }
        let rows = h.valid.len();
        b.write_indices(&h.valid, (chunks * per_chunk) as u32, &mut s.valid)?;
        let l = &mut s.layers;
        b.gather_rows(&s.conv_rows, d, &s.valid, &mut l.h)?;
        let (n, attn) = l.set_windows(b, &h.windows, self.plan)?;
        debug_assert_eq!(n, rows);
        l.run(b, &t.layers, &t.ln_post, rows, &attn, 1e-5, false)?;
        // The projector: linear, GELU, linear, and its LayerNorm if any.
        let hidden = t.l1.1.len();
        b.matmul(&t.l1.0, &l.xb, rows, d, &mut s.mid)?;
        b.bias_add(&mut s.mid, &t.l1.1, rows)?;
        b.gelu(&mut s.mid, rows * hidden, false)?;
        match (&t.ln, &mut s.pre) {
            (Some((w, bias)), Some(pre)) => {
                b.matmul(&t.l2.0, &s.mid, rows, hidden, pre)?;
                b.bias_add(pre, &t.l2.1, rows)?;
                b.layer_norm(pre, w, bias, 1e-5, rows, &mut s.audio)?;
            }
            _ => {
                b.matmul(&t.l2.0, &s.mid, rows, hidden, &mut s.audio)?;
                b.bias_add(&mut s.audio, &t.l2.1, rows)?;
            }
        }
        Ok(rows)
    }

    /// One convolution of `g` chunks from its unfolded input: matmul, bias,
    /// GELU.
    fn conv(
        b: &B,
        w: &(B::Buffer, B::Buffer),
        cols: &B::Buffer,
        shape: Conv2d,
        g: usize,
        out: &mut B::Buffer,
    ) -> Result<(), ModelError> {
        let (r, q) = shape.out_shape().unwrap_or((0, 0));
        let positions = g * r * q;
        b.matmul(&w.0, cols, positions, shape.width(), out)?;
        b.bias_add(out, &w.1, positions)?;
        let channels = w.1.len();
        b.gelu(out, positions * channels, false)?;
        Ok(())
    }

    /// Runs the tower for the chunks that bring audio, and writes where its
    /// rows go: the audio tokens of those chunks, in order. Returns false if
    /// no chunk brings audio.
    fn place_audio(&mut self, chunks: &[SeqChunk<'_>]) -> Result<bool, ModelError> {
        let token = self.config.audio_token;
        let media: Vec<&Media> = chunks.iter().filter_map(|c| c.media).collect();
        if media.is_empty() {
            // Only a sequence's first chunk can hold its audio tokens.
            if chunks
                .iter()
                .any(|c| c.pos == 0 && c.tokens.contains(&token))
            {
                return Err(ModelError::Batch(
                    "audio tokens in a prompt without audio".to_string(),
                ));
            }
            return Ok(false);
        }
        let rows = self.run_tower(&media)?;
        let trailing = usize::from(self.tower.trailing.is_some());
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
                let want = self.config.tower.rows(m.frames) + trailing;
                if h.at.len() - before != want {
                    return Err(ModelError::Batch(format!(
                        "a prompt with {} audio tokens for a clip of {want} rows",
                        h.at.len() - before
                    )));
                }
            } else if c.pos == 0 && c.tokens.contains(&token) {
                return Err(ModelError::Batch(
                    "audio tokens in a prompt without audio".to_string(),
                ));
            }
            first += c.tokens.len();
        }
        debug_assert_eq!(h.at.len(), rows + trailing * media.len());
        let b = self.llm.backend();
        b.write_indices(&h.at, first as u32, &mut self.s.at)?;
        // Each clip's rows, then the trailing row, in the prompt's order.
        if let (Some(row), Some(joined)) = (&self.tower.trailing, &mut self.s.joined) {
            let w = self.config.tower.output_dim;
            let (mut from, mut to) = (0, 0);
            for m in &media {
                let n = self.config.tower.rows(m.frames);
                b.copy(&self.s.audio, from * w, joined, to * w, n * w)?;
                b.copy(row, 0, joined, (to + n) * w, w)?;
                from += n;
                to += n + 1;
            }
        }
        Ok(true)
    }

    /// Puts `row` after each clip's rows (Hima's learned "now write"
    /// vector), where the prompt has one more audio token.
    pub fn set_trailing_row(&mut self, row: &[f32]) -> Result<(), ModelError> {
        let c = &self.config.tower;
        if row.len() != c.output_dim {
            return Err(ModelError::Config(format!(
                "a trailing row of {} values; the decoder reads {}",
                row.len(),
                c.output_dim
            )));
        }
        let b = self.llm.backend();
        let rows = self.max_chunks * c.chunk_positions() + self.max_media;
        self.s.joined = Some(b.alloc(rows * c.output_dim)?);
        self.tower.trailing = Some(b.upload(row)?);
        Ok(())
    }

    pub fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], ModelError> {
        if self.place_audio(chunks)? {
            let rows = self.s.joined.as_ref().unwrap_or(&self.s.audio);
            let inject = Injection {
                rows,
                at: &self.s.at,
            };
            self.llm.step_with(chunks, Some(inject))
        } else {
            self.llm.step(chunks)
        }
    }

    pub fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], ModelError> {
        if self.place_audio(chunks)? {
            let rows = self.s.joined.as_ref().unwrap_or(&self.s.audio);
            let inject = Injection {
                rows,
                at: &self.s.at,
            };
            self.llm.step_logits_with(chunks, Some(inject))
        } else {
            self.llm.step_logits(chunks)
        }
    }
}

impl<B: Backend> BatchLanguageModel for Qwen3Asr<B> {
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
        Ok(Qwen3Asr::step(self, chunks)?)
    }

    fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], GenerateError> {
        Ok(Qwen3Asr::step_logits(self, chunks)?)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_follow_the_convolutions() {
        let c = AudioTowerConfig::from_value(&serde_json::json!({
            "num_mel_bins": 128, "d_model": 1024, "n_window": 50, "n_window_infer": 800,
        }))
        .unwrap();
        assert_eq!(
            (c.chunk_positions(), c.bands(), c.window_rows()),
            (13, 16, 104)
        );
        // As transformers' _get_feat_extract_output_lengths.
        for (frames, rows) in [(100, 13), (250, 33), (430, 56), (1, 1), (3000, 390)] {
            assert_eq!(c.rows(frames), rows, "{frames}");
        }
        assert_eq!(conv_len(0), 0);
    }

    #[test]
    fn sinusoids_start_with_sine_then_cosine() {
        let s = sinusoids(13, 8);
        assert_eq!(&s[..8], &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
        assert!((s[8] - 1f32.sin()).abs() < 1e-7);
    }
}
