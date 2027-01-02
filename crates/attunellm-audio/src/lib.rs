//! Audio for AttuneLLM's speech models: an adapter beside the core, which
//! knows nothing about file formats.
//!
//! - `decode`: any WAV, FLAC, MP3 or Ogg Vorbis file to mono `f32` samples;
//! - `resample`: to the rate a model wants (windowed sinc);
//! - `LogMel`: the log-mel spectrogram Whisper reads, computed as Hugging
//!   Face's `WhisperFeatureExtractor` computes it (centred STFT with reflect
//!   padding, periodic Hann window, Slaney mel filters, log10, floored at
//!   the maximum minus 8, then `(x + 4) / 4`), in windows of
//!   `chunk_length` seconds;
//! - `NemoMel`: NeMo's (Parakeet, FastConformer), as Hugging Face's
//!   `ParakeetFeatureExtractor` computes it.

use std::f64::consts::PI;
use std::io::Cursor;
use std::sync::Arc;

use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("cannot decode the audio: {0}")]
    Decode(String),
    #[error("the audio holds no samples")]
    Empty,
    #[error("feature settings: {0}")]
    Config(String),
}

/// Mono samples in [-1, 1] at `rate` per second.
#[derive(Clone, Debug, PartialEq)]
pub struct Pcm {
    pub samples: Vec<f32>,
    pub rate: u32,
}

impl Pcm {
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / f64::from(self.rate.max(1))
    }
}

/// Decodes a whole audio file (WAV, FLAC, MP3, Ogg Vorbis) and averages its
/// channels to mono.
pub fn decode(bytes: &[u8]) -> Result<Pcm, AudioError> {
    let err = |e: SymphoniaError| AudioError::Decode(e.to_string());
    let stream = MediaSourceStream::new(Box::new(Cursor::new(bytes.to_vec())), Default::default());
    let probed = symphonia::default::get_probe()
        .format(
            &Hint::new(),
            stream,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(err)?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| AudioError::Decode("no audio track".to_string()))?;
    let track_id = track.id;
    let rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| AudioError::Decode("no sample rate".to_string()))?;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(err)?;
    let mut samples = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(SymphoniaError::ResetRequired) => break,
            Err(e) => return Err(err(e)),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue, // a damaged packet
            Err(e) => return Err(err(e)),
        };
        let channels = decoded.spec().channels.count().max(1);
        let mut buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, *decoded.spec());
        buf.copy_interleaved_ref(decoded);
        for frame in buf.samples().chunks_exact(channels) {
            samples.push(frame.iter().sum::<f32>() / channels as f32);
        }
    }
    if samples.is_empty() {
        return Err(AudioError::Empty);
    }
    Ok(Pcm { samples, rate })
}

/// Resamples `samples` from `from` to `to` per second with a Hann-windowed
/// sinc of 32 zero crossings, low-passed below the lower Nyquist frequency.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = f64::from(to) / f64::from(from);
    let cutoff = ratio.min(1.0);
    let half = (16.0 / cutoff).ceil() as i64; // input taps on each side
    let n_out = (samples.len() as f64 * ratio).round() as usize;
    let mut out = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let p = i as f64 / ratio; // position in the input
        let centre = p.floor() as i64;
        let mut acc = 0.0f64;
        for j in centre - half + 1..=centre + half {
            if j < 0 || j as usize >= samples.len() {
                continue;
            }
            let x = p - j as f64;
            let w = 0.5 + 0.5 * (PI * x / half as f64).cos(); // Hann
            let s = if x.abs() < 1e-12 {
                cutoff
            } else {
                (PI * cutoff * x).sin() / (PI * x)
            };
            acc += f64::from(samples[j as usize]) * s * w;
        }
        out.push(acc as f32);
    }
    out
}

/// Hertz to mels on the Slaney scale (linear below 1 kHz, log above).
fn hz_to_mel(f: f64) -> f64 {
    if f >= 1000.0 {
        15.0 + (f / 1000.0).ln() * 27.0 / 6.4f64.ln()
    } else {
        3.0 * f / 200.0
    }
}

fn mel_to_hz(m: f64) -> f64 {
    if m >= 15.0 {
        1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp()
    } else {
        200.0 * m / 3.0
    }
}

/// Slaney-normalized triangular mel filters, `n_bins × n_mels` (bin-major),
/// as `transformers.audio_utils.mel_filter_bank(norm="slaney",
/// mel_scale="slaney")`: triangles in hertz, computed in f64, stored in f32.
pub fn mel_filters(n_bins: usize, n_mels: usize, rate: u32, f_min: f64, f_max: f64) -> Vec<f32> {
    let (m_lo, m_hi) = (hz_to_mel(f_min), hz_to_mel(f_max));
    let filter_hz: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(m_lo + (m_hi - m_lo) * i as f64 / (n_mels + 1) as f64))
        .collect();
    let nyquist = f64::from(rate / 2);
    let fft_hz: Vec<f64> = (0..n_bins)
        .map(|k| nyquist * k as f64 / (n_bins - 1) as f64)
        .collect();
    let mut out = vec![0.0f32; n_bins * n_mels];
    for (k, &f) in fft_hz.iter().enumerate() {
        for m in 0..n_mels {
            let down = -(filter_hz[m] - f) / (filter_hz[m + 1] - filter_hz[m]);
            let up = (filter_hz[m + 2] - f) / (filter_hz[m + 2] - filter_hz[m + 1]);
            let tri = down.min(up).max(0.0) as f32;
            let enorm = 2.0 / (filter_hz[m + 2] - filter_hz[m]);
            out[k * n_mels + m] = (f64::from(tri) * enorm) as f32;
        }
    }
    out
}

/// Triangular mel filters on HTK's scale without normalization, `n_bins ×
/// n_mels` (bin-major), as `mel_filter_bank(norm=None, mel_scale="htk")`.
pub fn htk_filters(n_bins: usize, n_mels: usize, rate: u32, f_min: f64, f_max: f64) -> Vec<f32> {
    let to_mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
    let (low, high) = (to_mel(f_min), to_mel(f_max));
    let point = |i: usize| {
        let mel = low + (high - low) * i as f64 / (n_mels + 1) as f64;
        700.0 * (10f64.powf(mel / 2595.0) - 1.0)
    };
    let points: Vec<f64> = (0..n_mels + 2).map(point).collect();
    let nyquist = f64::from(rate) / 2.0;
    let mut out = Vec::with_capacity(n_bins * n_mels);
    for k in 0..n_bins {
        let f = nyquist * k as f64 / (n_bins - 1) as f64;
        out.extend(points.windows(3).map(|p| {
            let (up, down) = ((f - p[0]) / (p[1] - p[0]), (p[2] - f) / (p[2] - p[1]));
            up.min(down).max(0.0) as f32
        }));
    }
    out
}

/// A log-mel spectrogram's settings (Whisper's `preprocessor_config.json`).
#[derive(Clone)]
pub struct LogMel {
    pub n_mels: usize,
    pub n_fft: usize,
    pub hop: usize,
    pub rate: u32,
    /// Samples in one window (30 s for Whisper); audio is cut or padded to it.
    pub window_samples: usize,
    /// What the log of every clip counts as its highest: the clip's own if
    /// none. A model that hears a clip as it is spoken cannot know that.
    pub highest: Option<f32>,
    /// Each mel filter's first FFT bin and its weights from there: the
    /// triangles' nonzero part, so a frame costs hundreds of multiplies
    /// instead of bins × mels.
    filters: Vec<(usize, Vec<f32>)>,
    hann: Vec<f32>,
    fft: Arc<dyn Fft<f32>>,
}

impl std::fmt::Debug for LogMel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogMel")
            .field("n_mels", &self.n_mels)
            .field("n_fft", &self.n_fft)
            .field("hop", &self.hop)
            .field("rate", &self.rate)
            .field("window_samples", &self.window_samples)
            .finish()
    }
}

impl LogMel {
    /// Whisper's features: `n_mels` bins, 400-point FFT, hop 160, 16 kHz,
    /// windows of `chunk_seconds`.
    pub fn whisper(n_mels: usize, chunk_seconds: usize) -> Self {
        Self::new(n_mels, 400, 160, 16_000, chunk_seconds * 16_000, 8000.0)
    }

    pub fn new(
        n_mels: usize,
        n_fft: usize,
        hop: usize,
        rate: u32,
        window_samples: usize,
        f_max: f64,
    ) -> Self {
        let n_bins = n_fft / 2 + 1;
        let hann = (0..n_fft)
            .map(|n| (0.5 - 0.5 * (2.0 * PI * n as f64 / n_fft as f64).cos()) as f32)
            .collect();
        let dense = mel_filters(n_bins, n_mels, rate, 0.0, f_max);
        let filters = sparse_filters(&dense, n_bins, n_mels);
        Self {
            n_mels,
            n_fft,
            hop,
            rate,
            window_samples,
            highest: None,
            filters,
            hann,
            fft: FftPlanner::new().plan_fft_forward(n_fft),
        }
    }

    /// Reads a Whisper `preprocessor_config.json`.
    pub fn from_preprocessor_json(text: &str) -> Result<Self, AudioError> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| AudioError::Config(e.to_string()))?;
        let num = |k: &str, d: u64| v[k].as_u64().unwrap_or(d) as usize;
        let rate = num("sampling_rate", 16_000) as u32;
        let n_fft = num("n_fft", 400);
        let samples = match v["n_samples"].as_u64() {
            Some(n) => n as usize,
            None => num("chunk_length", 30) * rate as usize,
        };
        if v["feature_extractor_type"]
            .as_str()
            .is_some_and(|t| t != "WhisperFeatureExtractor")
        {
            return Err(AudioError::Config(format!(
                "feature extractor {}",
                v["feature_extractor_type"]
            )));
        }
        Ok(Self::new(
            num("feature_size", 80),
            n_fft,
            num("hop_length", 160),
            rate,
            samples,
            f64::from(rate / 2).min(8000.0),
        ))
    }

    /// Frames in one window.
    pub fn frames(&self) -> usize {
        self.window_samples / self.hop
    }

    /// Splits `samples` into the windows the model reads: `window_samples`
    /// each, the last one shorter (it is padded with silence).
    pub fn windows<'a>(&self, samples: &'a [f32]) -> impl Iterator<Item = &'a [f32]> {
        samples.chunks(self.window_samples.max(1))
    }

    /// The log-mel spectrogram of one window (padded with zeros or cut to
    /// `window_samples`): `frames() × n_mels` values, frame-major.
    pub fn features(&self, samples: &[f32]) -> Vec<f32> {
        let n = self.window_samples;
        let mut x = vec![0.0f32; n];
        let take = samples.len().min(n);
        x[..take].copy_from_slice(&samples[..take]);
        self.log_mel(&x, self.frames())
    }

    /// The log-mel spectrogram of a whole clip, as Qwen3-ASR's feature
    /// extractor makes it: the clip zero-padded to `min_samples` if shorter,
    /// one frame per hop (`len / hop`), then zero frames up to a multiple of
    /// `multiple`. Returns the features (frame-major) and the real frames.
    pub fn features_whole(
        &self,
        samples: &[f32],
        min_samples: usize,
        multiple: usize,
    ) -> (Vec<f32>, usize) {
        let mut x = samples.to_vec();
        if x.len() < min_samples {
            x.resize(min_samples, 0.0);
        }
        let frames = x.len() / self.hop;
        let mut out = self.log_mel(&x, frames);
        let padded = frames.div_ceil(multiple.max(1)) * multiple.max(1);
        out.resize(padded * self.n_mels, 0.0);
        (out, frames)
    }

    /// `frames` frames of `x`, reflect-padded at both ends as
    /// torch.stft(center=True) does, then mel, log10, floored at the maximum
    /// minus 8, and `(x + 4) / 4`.
    fn log_mel(&self, x: &[f32], frames: usize) -> Vec<f32> {
        let pad = self.n_fft / 2;
        let len = x.len() as isize;
        let at = |i: isize| -> f32 {
            let j = if i < 0 {
                -i
            } else if i >= len {
                2 * (len - 1) - i
            } else {
                i
            };
            x[j.clamp(0, len - 1) as usize]
        };
        let bins = self.n_fft / 2 + 1;
        let mut out = vec![0.0f32; frames * self.n_mels];
        let mut buf = vec![Complex32::new(0.0, 0.0); self.n_fft];
        let mut power = vec![0.0f32; bins];
        let mut max = f32::NEG_INFINITY;
        for t in 0..frames {
            let start = (t * self.hop) as isize - pad as isize;
            for (i, b) in buf.iter_mut().enumerate() {
                *b = Complex32::new(at(start + i as isize) * self.hann[i], 0.0);
            }
            self.fft.process(&mut buf);
            for (k, p) in power.iter_mut().enumerate() {
                *p = buf[k].norm_sqr();
            }
            let row = &mut out[t * self.n_mels..(t + 1) * self.n_mels];
            for (r, (first, w)) in row.iter_mut().zip(&self.filters) {
                let mut acc = 0.0f32;
                for (wk, p) in w.iter().zip(&power[*first..]) {
                    acc += wk * p;
                }
                *r = acc.max(1e-10).log10();
                max = max.max(*r);
            }
        }
        let max = self.highest.unwrap_or(max);
        for v in out.iter_mut() {
            *v = (v.max(max - 8.0) + 4.0) / 4.0;
        }
        out
    }
}

/// Each mel filter's nonzero weights and the first frequency bin they start
/// at, from `[n_bins][n_mels]` dense filters.
fn sparse_filters(dense: &[f32], n_bins: usize, n_mels: usize) -> Vec<(usize, Vec<f32>)> {
    (0..n_mels)
        .map(|m| {
            let w: Vec<f32> = (0..n_bins).map(|k| dense[k * n_mels + m]).collect();
            let first = w.iter().position(|&v| v != 0.0).unwrap_or(0);
            let last = w.iter().rposition(|&v| v != 0.0).map_or(first, |k| k + 1);
            (first, w[first..last].to_vec())
        })
        .collect()
}

/// The log-mel front end of Google's Universal Speech Model, as Gemma 4's and
/// Gemma 3n's feature extractors compute it: frames of a whole number of
/// milliseconds under a periodic Hann window, zero-padded to a power of two;
/// magnitudes; HTK mel filters; the natural log.
pub struct UsmMel {
    pub n_mels: usize,
    pub rate: u32,
    frame: usize,
    hop: usize,
    n_fft: usize,
    /// Zeros before the clip: half a frame, so that the first is centred on
    /// its start.
    lead: usize,
    /// The clip is filled up with zeros to a multiple of this.
    multiple: usize,
    preemphasis: f32,
    /// What the log never goes below: added to every energy, or its least.
    floor: f32,
    floor_added: bool,
    window: Vec<f32>,
    filters: Vec<(usize, Vec<f32>)>,
    fft: Arc<dyn Fft<f32>>,
}

impl std::fmt::Debug for UsmMel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UsmMel")
            .field("n_mels", &self.n_mels)
            .field("rate", &self.rate)
            .field("frame", &self.frame)
            .field("hop", &self.hop)
            .field("n_fft", &self.n_fft)
            .finish()
    }
}

impl UsmMel {
    /// From a `preprocessor_config.json` (or the `feature_extractor` of a
    /// `processor_config.json`) of a `Gemma4AudioFeatureExtractor` or a
    /// `Gemma3nAudioFeatureExtractor`.
    pub fn from_json(text: &str) -> Result<Self, AudioError> {
        let config = |e: String| AudioError::Config(e);
        let mut v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| config(e.to_string()))?;
        if v["feature_extractor"].is_object() {
            v = v["feature_extractor"].take();
        }
        // A `preprocessor_config.json` shared with the pictures' settings names
        // only the processor.
        let older = v["feature_extractor_type"] == "Gemma3nAudioFeatureExtractor"
            || v["processor_class"] == "Gemma3nProcessor";
        let real = |key: &str, default: f64| v[key].as_f64().unwrap_or(default);
        let num = |key: &str, default: usize| v[key].as_u64().map_or(default, |n| n as usize);
        let scaled = |key: &str| v[key].as_array().is_some_and(|a| !a.is_empty());
        if scaled("per_bin_mean")
            || scaled("per_bin_stddev")
            || real("input_scale_factor", 1.0) != 1.0
            || v["preemphasis_htk_flavor"] == false
        {
            return Err(config("a scaled log-mel front end".to_string()));
        }
        let rate = num("sampling_rate", 16_000) as u32;
        let samples = |key: &str, ms: &str, default: f64| {
            let of = f64::from(rate) * real(ms, default) / 1000.0;
            num(key, of.round() as usize).max(1)
        };
        let frame = samples(
            "frame_length",
            "frame_length_ms",
            if older { 32.0 } else { 20.0 },
        );
        let hop = samples("hop_length", "hop_length_ms", 10.0);
        let twice = v["fft_overdrive"].as_bool().unwrap_or(older);
        let n_fft = frame.next_power_of_two() << usize::from(twice);
        let n_mels = num("feature_size", 128);
        let (low, high) = if older {
            (125.0, 7600.0)
        } else {
            (0.0, 8000.0)
        };
        let (low, high) = (real("min_frequency", low), real("max_frequency", high));
        let bins = n_fft / 2 + 1;
        let window = (0..frame).map(|n| {
            let phase = 2.0 * PI * n as f64 / frame as f64;
            (0.5 - 0.5 * phase.cos()) as f32
        });
        let filters = htk_filters(bins, n_mels, rate, low, high);
        Ok(Self {
            n_mels,
            rate,
            frame,
            hop,
            n_fft,
            lead: if older { 0 } else { frame / 2 },
            multiple: if older { 128 } else { 1 },
            preemphasis: real("preemphasis", if older { 0.97 } else { 0.0 }) as f32,
            floor: real("mel_floor", if older { 1e-5 } else { 1e-3 }) as f32,
            floor_added: !older,
            window: window.collect(),
            filters: sparse_filters(&filters, bins, n_mels),
            fft: FftPlanner::new().plan_fft_forward(n_fft),
        })
    }

    /// The frames of a clip of `samples` samples: those that end within it.
    pub fn frames(&self, samples: usize) -> usize {
        let len = samples.next_multiple_of(self.multiple) + self.lead;
        // A frame is cut with one sample more, for the preemphasis.
        match len.checked_sub(self.frame + 1) {
            Some(rest) => rest / self.hop + 1,
            None => 0,
        }
    }

    /// The log-mel spectrogram of a clip, frame-major.
    pub fn features(&self, samples: &[f32]) -> Vec<f32> {
        let at = |i: usize| {
            let i = i.checked_sub(self.lead);
            i.and_then(|i| samples.get(i)).copied().unwrap_or(0.0)
        };
        let k = self.preemphasis;
        let mut out = Vec::with_capacity(self.frames(samples.len()) * self.n_mels);
        let mut buf = vec![Complex32::new(0.0, 0.0); self.n_fft];
        let mut magnitude = vec![0.0f32; self.n_fft / 2 + 1];
        for first in (0..self.frames(samples.len())).map(|t| t * self.hop) {
            buf.fill(Complex32::new(0.0, 0.0));
            for (i, (b, w)) in buf.iter_mut().zip(&self.window).enumerate() {
                let x = match i {
                    0 => at(first) * (1.0 - k),
                    _ => at(first + i) - k * at(first + i - 1),
                };
                *b = Complex32::new(x * w, 0.0);
            }
            self.fft.process(&mut buf);
            for (m, b) in magnitude.iter_mut().zip(&buf) {
                *m = b.norm();
            }
            out.extend(self.filters.iter().map(|(first, w)| {
                let energy: f32 = w.iter().zip(&magnitude[*first..]).map(|(a, b)| a * b).sum();
                match self.floor_added {
                    true => (energy + self.floor).ln(),
                    false => energy.max(self.floor).ln(),
                }
            }));
        }
        out
    }
}

/// NeMo's log-mel front end, as `ParakeetFeatureExtractor` computes it:
/// preemphasis; a centred STFT with zero padding and a symmetric Hann window
/// of `win` samples in the middle of `n_fft`; power; Slaney mel filters; the
/// natural log of the energy plus 2⁻²⁴; then each mel bin normalized over
/// the clip's real frames (mean, and the sample standard deviation plus
/// 1e-5). The STFT makes one frame more than the clip's real ones (`len /
/// hop`): it stays, at zero.
pub struct NemoMel {
    pub n_mels: usize,
    pub rate: u32,
    n_fft: usize,
    hop: usize,
    preemphasis: f32,
    /// The Hann window, zero-padded to `n_fft`.
    window: Vec<f32>,
    filters: Vec<(usize, Vec<f32>)>,
    fft: Arc<dyn Fft<f32>>,
}

impl std::fmt::Debug for NemoMel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NemoMel")
            .field("n_mels", &self.n_mels)
            .field("rate", &self.rate)
            .field("n_fft", &self.n_fft)
            .field("hop", &self.hop)
            .field("preemphasis", &self.preemphasis)
            .finish()
    }
}

impl NemoMel {
    pub fn new(
        n_mels: usize,
        n_fft: usize,
        win: usize,
        hop: usize,
        rate: u32,
        preemphasis: f32,
    ) -> Self {
        let win = win.min(n_fft);
        let left = (n_fft - win) / 2;
        let mut window = vec![0.0f32; n_fft];
        for n in 0..win {
            let phase = if win > 1 {
                2.0 * PI * n as f64 / (win - 1) as f64
            } else {
                0.0
            };
            window[left + n] = (0.5 - 0.5 * phase.cos()) as f32;
        }
        let n_bins = n_fft / 2 + 1;
        let dense = mel_filters(n_bins, n_mels, rate, 0.0, f64::from(rate) / 2.0);
        Self {
            n_mels,
            rate,
            n_fft,
            hop,
            preemphasis,
            window,
            filters: sparse_filters(&dense, n_bins, n_mels),
            fft: FftPlanner::new().plan_fft_forward(n_fft),
        }
    }

    /// From a `preprocessor_config.json` of a `ParakeetFeatureExtractor`.
    pub fn from_preprocessor_json(text: &str) -> Result<Self, AudioError> {
        let v: serde_json::Value =
            serde_json::from_str(text).map_err(|e| AudioError::Config(e.to_string()))?;
        let num = |key: &str, default: u64| v[key].as_u64().unwrap_or(default) as usize;
        Ok(Self::new(
            num("feature_size", 80),
            num("n_fft", 512),
            num("win_length", 400),
            num("hop_length", 160),
            num("sampling_rate", 16_000) as u32,
            v["preemphasis"].as_f64().unwrap_or(0.97) as f32,
        ))
    }

    /// The frames the STFT makes for `samples` samples: one more than the
    /// real ones.
    pub fn frames_for(&self, samples: usize) -> usize {
        1 + samples / self.hop
    }

    /// The normalized log-mel spectrogram of a clip, frame-major
    /// (`frames_for(len) × n_mels`, the frames past the real ones at zero),
    /// and the number of real frames.
    pub fn features(&self, samples: &[f32]) -> (Vec<f32>, usize) {
        let len = samples.len();
        let mut x = Vec::with_capacity(len);
        for (i, &s) in samples.iter().enumerate() {
            x.push(if i == 0 {
                s
            } else {
                s - self.preemphasis * samples[i - 1]
            });
        }
        let frames = self.frames_for(len);
        let real = (len + self.n_fft / 2 * 2).saturating_sub(self.n_fft) / self.hop;
        let pad = (self.n_fft / 2) as isize;
        let at = |i: isize| -> f32 {
            if i < 0 || i >= len as isize {
                0.0
            } else {
                x[i as usize]
            }
        };
        let bins = self.n_fft / 2 + 1;
        let mut out = vec![0.0f32; frames * self.n_mels];
        let mut buf = vec![Complex32::new(0.0, 0.0); self.n_fft];
        let mut power = vec![0.0f32; bins];
        let guard = 2f32.powi(-24);
        for t in 0..frames {
            let start = (t * self.hop) as isize - pad;
            for (i, b) in buf.iter_mut().enumerate() {
                *b = Complex32::new(at(start + i as isize) * self.window[i], 0.0);
            }
            self.fft.process(&mut buf);
            for (k, p) in power.iter_mut().enumerate() {
                *p = buf[k].norm_sqr();
            }
            let row = &mut out[t * self.n_mels..(t + 1) * self.n_mels];
            for (r, (first, w)) in row.iter_mut().zip(&self.filters) {
                let acc: f32 = w.iter().zip(&power[*first..]).map(|(a, b)| a * b).sum();
                *r = (acc + guard).ln();
            }
        }
        // Each bin over the real frames: zero mean, unit (sample) deviation.
        let real = real.min(frames);
        for m in 0..self.n_mels {
            let column = || (0..real).map(|t| out[t * self.n_mels + m]);
            let n = real.max(1) as f64;
            let mean = column().map(f64::from).sum::<f64>() / n;
            let var = column().map(|v| (f64::from(v) - mean).powi(2)).sum::<f64>()
                / (real.saturating_sub(1).max(1)) as f64;
            let (mean, std) = (mean as f32, var.sqrt() as f32);
            for t in 0..frames {
                let v = &mut out[t * self.n_mels + m];
                *v = if t < real {
                    (*v - mean) / (std + 1e-5)
                } else {
                    0.0
                };
            }
        }
        (out, real)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 16-bit mono WAV file of `samples` at `rate`.
    pub fn wav(samples: &[f32], rate: u32) -> Vec<u8> {
        let data: Vec<u8> = samples
            .iter()
            .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
            .collect();
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&1u16.to_le_bytes()); // mono
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);
        out
    }

    fn sine(freq: f32, rate: u32, seconds: f32) -> Vec<f32> {
        (0..(rate as f32 * seconds) as usize)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * freq * i as f32 / rate as f32).sin())
            .collect()
    }

    #[test]
    fn a_wav_file_decodes_to_its_samples() {
        let s = sine(440.0, 8000, 0.25);
        let pcm = decode(&wav(&s, 8000)).unwrap();
        assert_eq!((pcm.rate, pcm.samples.len()), (8000, s.len()));
        let worst = pcm
            .samples
            .iter()
            .zip(&s)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(worst < 1e-4, "{worst}");
        assert!(decode(b"not audio").is_err());
    }

    #[test]
    fn resampling_keeps_a_tone_at_its_frequency() {
        let s = sine(440.0, 8000, 0.5);
        let up = resample(&s, 8000, 16_000);
        assert_eq!(up.len(), 8000);
        let want = sine(440.0, 16_000, 0.5);
        // Away from the edges the two agree closely.
        let worst = up[400..7600]
            .iter()
            .zip(&want[400..7600])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(worst < 5e-3, "{worst}");
    }

    #[test]
    fn mel_filters_are_slaney_triangles() {
        let f = mel_filters(201, 80, 16_000, 0.0, 8000.0);
        // Every filter has weight somewhere, and none is negative.
        for m in 0..80 {
            let col: Vec<f32> = (0..201).map(|k| f[k * 80 + m]).collect();
            assert!(
                col.iter().all(|&v| v >= 0.0) && col.iter().any(|&v| v > 0.0),
                "filter {m}"
            );
        }
        // The Slaney scale is linear below 1 kHz: 15 mels there.
        assert!((hz_to_mel(1000.0) - 15.0).abs() < 1e-12);
        assert!((mel_to_hz(hz_to_mel(5123.0)) - 5123.0).abs() < 1e-9);
    }

    #[test]
    fn a_tone_lights_the_mel_bin_of_its_frequency() {
        let lm = LogMel::whisper(80, 1);
        let f = lm.features(&sine(1000.0, 16_000, 1.0));
        assert_eq!(f.len(), 100 * 80);
        let row = &f[50 * 80..51 * 80];
        let peak = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let filters = mel_filters(201, 80, 16_000, 0.0, 8000.0);
        let k = 1000 / 40; // the FFT bin of 1 kHz
        let best = (0..80)
            .max_by(|&a, &b| filters[k * 80 + a].total_cmp(&filters[k * 80 + b]))
            .unwrap();
        assert_eq!(peak, best);
    }
}
