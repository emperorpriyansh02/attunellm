//! Parakeet transducers (transformers' `ParakeetForTDT` and
//! `ParakeetForRNNT`; NVIDIA's parakeet-tdt-0.6b): the FastConformer encoder,
//! an LSTM prediction network over the pieces written so far, and a joint
//! network over one encoder row and the prediction: ReLU of their sum, then
//! a linear to the pieces (and, for TDT, to the durations).
//!
//! Greedy decoding, as NeMo's and transformers' `generate`, clip by clip but
//! every clip of a call in one batch a step:
//! - the prediction network starts from the start piece (the blank) and
//!   steps only when a piece that is not the blank is written;
//! - TDT: the piece is the most likely of the pieces, the duration the most
//!   likely of the durations; the frame moves on by the duration, at least
//!   one when the piece is the blank;
//! - RNN-T: the blank moves to the next frame; `max_symbols` pieces at one
//!   frame move on too;
//! - TDT with `max_symbols_per_frame` (NeMo's greedy, as a converted NeMo
//!   model's config asks): `max_symbols` steps at one frame move on by one
//!   more frame, after the last step's duration;
//! - a clip ends past its last frame, or (transformers' rule) after
//!   `max_symbols × frames − 1` steps.
//!
//! The encoder and the networks run on the backend; each step brings the
//! joint's logits (pieces and durations of the clips still writing) to the
//! host, where the choices are made.

use attunellm_core::{Activation, Backend, ClipModel, Media, Precision, WeightSource};
use attunellm_quant::DequantRegistry;
use serde_json::Value;

use crate::error::ModelError;
use crate::fastconformer::{FastConformer, FastConformerConfig, FastConformerWeights};
use crate::weights::tensor;

/// A Parakeet transducer's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct TransducerConfig {
    pub encoder: FastConformerConfig,
    /// The prediction and joint networks' width.
    pub hidden: usize,
    pub lstm_layers: usize,
    /// TDT's durations, in frames (empty for RNN-T).
    pub durations: Vec<usize>,
    pub max_symbols: usize,
    /// TDT as NeMo decodes it: at most `max_symbols` steps at one frame, and
    /// no limit on the steps in all (`max_symbols_per_frame` in the config,
    /// which tools/convert_nemo.py writes; transformers' configs have none).
    pub per_frame: bool,
    /// The piece the prediction network starts from.
    pub start: u32,
}

impl TransducerConfig {
    /// From `config.json` and, if the folder has one,
    /// `generation_config.json` (its `decoder_start_token_id`; the blank
    /// otherwise).
    pub fn from_json(text: &str, generation: Option<&str>) -> Result<Self, ModelError> {
        let v: Value = serde_json::from_str(text).map_err(|e| ModelError::Config(e.to_string()))?;
        let encoder = FastConformerConfig::from_json(text)?;
        if encoder.ctc {
            return Err(ModelError::Config(
                "a CTC model is not a transducer".to_string(),
            ));
        }
        if v["hidden_act"].as_str().unwrap_or("relu") != "relu" {
            return Err(ModelError::Config(format!(
                "a joint activation of {} is not supported (only relu)",
                v["hidden_act"]
            )));
        }
        let durations: Vec<usize> = if v["model_type"].as_str() == Some("parakeet_tdt") {
            match v["durations"].as_array() {
                Some(d) => d
                    .iter()
                    .map(|x| x.as_u64().map(|n| n as usize))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| ModelError::Config("bad durations".to_string()))?,
                None => vec![0, 1, 2, 3, 4],
            }
        } else {
            Vec::new()
        };
        let start = generation
            .and_then(|g| serde_json::from_str::<Value>(g).ok())
            .and_then(|g| g["decoder_start_token_id"].as_u64())
            .map_or(encoder.blank, |s| s as u32);
        if start as usize >= encoder.vocab {
            return Err(ModelError::Config(format!(
                "the start piece {start} is not one of {} pieces",
                encoder.vocab
            )));
        }
        Ok(Self {
            hidden: v["decoder_hidden_size"].as_u64().unwrap_or(640) as usize,
            lstm_layers: v["num_decoder_layers"].as_u64().unwrap_or(2) as usize,
            durations,
            max_symbols: v["max_symbols_per_step"].as_u64().unwrap_or(10).max(1) as usize,
            per_frame: v["max_symbols_per_frame"].as_bool().unwrap_or(false),
            start,
            encoder,
        })
    }

    /// The joint's outputs: the pieces, then the durations.
    pub fn outputs(&self) -> usize {
        self.encoder.vocab + self.durations.len()
    }
}

/// One LSTM layer: input and hidden weights [4·hidden][hidden] (PyTorch's
/// i, f, g, o order) and their biases summed.
#[derive(Clone, Debug)]
pub struct LstmLayer<T> {
    pub w_ih: T,
    pub w_hh: T,
    pub bias: T,
}

/// A transducer's weights, read on the host.
pub struct TransducerWeights {
    pub encoder: FastConformerWeights,
    pub encoder_projector: (Vec<f32>, Vec<f32>),
    pub embedding: Vec<f32>,
    pub lstm: Vec<LstmLayer<Vec<f32>>>,
    pub decoder_projector: (Vec<f32>, Vec<f32>),
    pub head: (Vec<f32>, Vec<f32>),
}

impl TransducerWeights {
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        c: &TransducerConfig,
    ) -> Result<Self, ModelError> {
        let get = |name: &str, shape: &[usize]| tensor(source, registry, name, shape);
        let (h, d, v) = (c.hidden, c.encoder.d_model, c.encoder.vocab);
        let lstm = (0..c.lstm_layers)
            .map(|l| {
                let p = "decoder.lstm";
                let mut bias = get(&format!("{p}.bias_ih_l{l}"), &[4 * h])?;
                let bh = get(&format!("{p}.bias_hh_l{l}"), &[4 * h])?;
                bias.iter_mut().zip(&bh).for_each(|(a, b)| *a += b);
                Ok(LstmLayer {
                    w_ih: get(&format!("{p}.weight_ih_l{l}"), &[4 * h, h])?,
                    w_hh: get(&format!("{p}.weight_hh_l{l}"), &[4 * h, h])?,
                    bias,
                })
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        Ok(Self {
            encoder: FastConformerWeights::load(source, registry, &c.encoder)?,
            encoder_projector: (
                get("encoder_projector.weight", &[h, d])?,
                get("encoder_projector.bias", &[h])?,
            ),
            embedding: get("decoder.embedding.weight", &[v, h])?,
            lstm,
            decoder_projector: (
                get("decoder.decoder_projector.weight", &[h, h])?,
                get("decoder.decoder_projector.bias", &[h])?,
            ),
            head: (
                get("joint.head.weight", &[c.outputs(), h])?,
                get("joint.head.bias", &[c.outputs()])?,
            ),
        })
    }
}

/// The decoder's buffers: per clip, each layer's state and the prediction;
/// per step, rows of the clips it touches.
struct Buffers<B: Backend> {
    /// The encoder's rows through the encoder projector.
    frames: B::Buffer,
    /// Per layer, every clip's hidden and cell state.
    h: Vec<B::Buffer>,
    c: Vec<B::Buffer>,
    /// Every clip's prediction (the decoder projector's output).
    prediction: B::Buffer,
    /// Per step rows.
    x: B::Buffer,
    hs: B::Buffer,
    cs: B::Buffer,
    gates: B::Buffer,
    other: B::Buffer,
    joint: B::Buffer,
    logits: B::Buffer,
    tokens: B::Indices,
    clips: B::Indices,
    rows: B::Indices,
}

struct Network<T> {
    encoder_projector: (T, T),
    embedding: T,
    lstm: Vec<LstmLayer<T>>,
    decoder_projector: (T, T),
    head: (T, T),
}

/// A Parakeet transducer on a backend.
pub struct Transducer<B: Backend> {
    encoder: FastConformer<B>,
    pub config: TransducerConfig,
    net: Network<B::Buffer>,
    buffers: Buffers<B>,
    max_clips: usize,
}

/// One clip's place in the greedy search.
#[derive(Clone, Debug)]
struct Search {
    /// Its first encoder row, and its rows.
    first: usize,
    rows: usize,
    frame: usize,
    steps: usize,
    at_frame: usize,
    pieces: Vec<u32>,
}

impl Search {
    fn writing(&self, limit: usize) -> bool {
        self.frame < self.rows && self.steps < limit
    }
}

impl<B: Backend> Transducer<B> {
    /// Room for clips of up to `max_frames` frames, `max_rows` encoder rows
    /// and `max_clips` clips in a call.
    pub fn new(
        backend: B,
        config: TransducerConfig,
        w: &TransducerWeights,
        precision: Precision,
        max_frames: usize,
        max_rows: usize,
        max_clips: usize,
    ) -> Result<Self, ModelError> {
        let wd = precision.weights;
        let net = {
            let b = &backend;
            let pair = |p: &(Vec<f32>, Vec<f32>)| {
                Ok::<_, ModelError>((b.upload_as(&p.0, wd)?, b.upload(&p.1)?))
            };
            Network {
                encoder_projector: pair(&w.encoder_projector)?,
                embedding: b.upload(&w.embedding)?,
                lstm: w
                    .lstm
                    .iter()
                    .map(|l| {
                        Ok::<_, ModelError>(LstmLayer {
                            w_ih: b.upload_as(&l.w_ih, wd)?,
                            w_hh: b.upload_as(&l.w_hh, wd)?,
                            bias: b.upload(&l.bias)?,
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                decoder_projector: pair(&w.decoder_projector)?,
                head: pair(&w.head)?,
            }
        };
        let (h, n) = (config.hidden, max_clips.max(1));
        let b = &backend;
        let state = || {
            (0..config.lstm_layers)
                .map(|_| b.alloc(n * h))
                .collect::<Result<Vec<_>, _>>()
        };
        let buffers = Buffers {
            frames: b.alloc(max_rows.max(1) * h)?,
            h: state()?,
            c: state()?,
            prediction: b.alloc(n * h)?,
            x: b.alloc(n * h)?,
            hs: b.alloc(n * h)?,
            cs: b.alloc(n * h)?,
            gates: b.alloc(n * 4 * h)?,
            other: b.alloc(n * 4 * h)?,
            joint: b.alloc(n * h)?,
            logits: b.alloc(n * config.outputs())?,
            tokens: b.alloc_indices(n)?,
            clips: b.alloc_indices(n)?,
            rows: b.alloc_indices(n)?,
        };
        let encoder = FastConformer::new(
            backend,
            config.encoder.clone(),
            &w.encoder,
            precision,
            max_frames,
            max_rows,
        )?;
        Ok(Self {
            encoder,
            config,
            net,
            buffers,
            max_clips: n,
        })
    }

    /// Steps the prediction network of clips `clips` on pieces `tokens`.
    fn predict(&mut self, clips: &[u32], tokens: &[u32]) -> Result<(), ModelError> {
        let n = clips.len();
        if n == 0 {
            return Ok(());
        }
        let h = self.config.hidden;
        let (b, s, net) = (self.encoder.backend(), &mut self.buffers, &self.net);
        b.write_indices(tokens, self.config.encoder.vocab as u32, &mut s.tokens)?;
        b.write_indices(clips, self.max_clips as u32, &mut s.clips)?;
        b.gather_rows(&net.embedding, h, &s.tokens, &mut s.x)?;
        for (l, layer) in net.lstm.iter().enumerate() {
            b.gather_rows(&s.h[l], h, &s.clips, &mut s.hs)?;
            b.gather_rows(&s.c[l], h, &s.clips, &mut s.cs)?;
            b.matmul(&layer.w_ih, &s.x, n, h, &mut s.gates)?;
            b.matmul(&layer.w_hh, &s.hs, n, h, &mut s.other)?;
            b.add_in_place(&mut s.gates, &s.other, n * 4 * h)?;
            b.bias_add(&mut s.gates, &layer.bias, n)?;
            b.lstm_cell(&s.gates, n, h, &mut s.cs, &mut s.hs)?;
            b.scatter_rows(&s.hs, h, &s.clips, &mut s.h[l])?;
            b.scatter_rows(&s.cs, h, &s.clips, &mut s.c[l])?;
            b.copy(&s.hs, 0, &mut s.x, 0, n * h)?;
        }
        b.matmul(&net.decoder_projector.0, &s.x, n, h, &mut s.joint)?;
        b.bias_add(&mut s.joint, &net.decoder_projector.1, n)?;
        b.scatter_rows(&s.joint, h, &s.clips, &mut s.prediction)?;
        Ok(())
    }

    /// The joint's logits for clips `clips` at encoder rows `rows`, on the
    /// host, `outputs()` each.
    fn joint(&mut self, clips: &[u32], rows: &[u32], total: usize) -> Result<Vec<f32>, ModelError> {
        let (n, h, out) = (clips.len(), self.config.hidden, self.config.outputs());
        let (b, s, net) = (self.encoder.backend(), &mut self.buffers, &self.net);
        b.write_indices(clips, self.max_clips as u32, &mut s.clips)?;
        b.write_indices(rows, total as u32, &mut s.rows)?;
        b.gather_rows(&s.frames, h, &s.rows, &mut s.joint)?;
        b.gather_rows(&s.prediction, h, &s.clips, &mut s.hs)?;
        b.add_in_place(&mut s.joint, &s.hs, n * h)?;
        b.activate(&mut s.joint, n * h, Activation::Relu)?;
        b.matmul(&net.head.0, &s.joint, n, h, &mut s.logits)?;
        b.bias_add(&mut s.logits, &net.head.1, n)?;
        let mut logits = vec![0.0; n * out];
        b.download(&s.logits, &mut logits)?;
        Ok(logits)
    }

    /// The pieces of each clip (features frame-major and real frames),
    /// without blanks.
    pub fn transcribe(&mut self, clips: &[(&[f32], usize)]) -> Result<Vec<Vec<u32>>, ModelError> {
        if clips.len() > self.max_clips {
            return Err(ModelError::Config(format!(
                "{} clips for room of {}",
                clips.len(),
                self.max_clips
            )));
        }
        let (total, counts) = self.encoder.encode(clips)?;
        let (h, d) = (self.config.hidden, self.config.encoder.d_model);
        {
            let b = self.encoder.backend();
            let x = self.encoder.encoded();
            let s = &mut self.buffers;
            b.matmul(&self.net.encoder_projector.0, x, total, d, &mut s.frames)?;
            b.bias_add(&mut s.frames, &self.net.encoder_projector.1, total)?;
            // Every clip's prediction network from zeros.
            let zeros = vec![0.0; clips.len() * h];
            for l in 0..self.config.lstm_layers {
                b.write(&zeros, &mut s.h[l])?;
                b.write(&zeros, &mut s.c[l])?;
            }
        }
        let mut first = 0;
        let mut search: Vec<Search> = counts
            .iter()
            .map(|&rows| {
                let s = Search {
                    first,
                    rows,
                    frame: 0,
                    steps: 0,
                    at_frame: 0,
                    pieces: Vec::new(),
                };
                first += rows;
                s
            })
            .collect();
        let all: Vec<u32> = (0..clips.len() as u32).collect();
        self.predict(&all, &vec![self.config.start; clips.len()])?;

        let (vocab, blank) = (self.config.encoder.vocab, self.config.encoder.blank);
        let (out, max_symbols) = (self.config.outputs(), self.config.max_symbols);
        let durations = self.config.durations.clone();
        let per_frame = self.config.per_frame;
        loop {
            let active: Vec<u32> = (0..search.len() as u32)
                .filter(|&i| {
                    let s = &search[i as usize];
                    s.writing(if per_frame {
                        usize::MAX
                    } else {
                        max_symbols * s.rows - 1
                    })
                })
                .collect();
            if active.is_empty() {
                break;
            }
            let rows: Vec<u32> = active
                .iter()
                .map(|&i| (search[i as usize].first + search[i as usize].frame) as u32)
                .collect();
            let logits = self.joint(&active, &rows, total)?;
            let (mut wrote, mut pieces) = (Vec::new(), Vec::new());
            for (k, &i) in active.iter().enumerate() {
                let row = &logits[k * out..(k + 1) * out];
                let piece = argmax(&row[..vocab]) as u32;
                let s = &mut search[i as usize];
                s.steps += 1;
                if durations.is_empty() {
                    // RNN-T: the blank, or too many pieces at one frame,
                    // moves to the next.
                    if piece == blank {
                        s.frame += 1;
                        s.at_frame = 0;
                    } else {
                        s.at_frame += 1;
                        if s.at_frame >= max_symbols {
                            s.frame += 1;
                            s.at_frame = 0;
                        }
                    }
                } else {
                    let step = durations[argmax(&row[vocab..])];
                    if piece == blank && step == 0 {
                        // The same blank again at this frame until it moves on.
                        s.frame += 1;
                        s.at_frame = 0;
                    } else if per_frame {
                        s.frame += step;
                        s.at_frame += 1;
                        if step > 0 || s.at_frame == max_symbols {
                            if s.at_frame == max_symbols {
                                s.frame += 1;
                            }
                            s.at_frame = 0;
                        }
                    } else {
                        s.frame += step;
                    }
                }
                if piece != blank {
                    s.pieces.push(piece);
                    wrote.push(i);
                    pieces.push(piece);
                }
            }
            self.predict(&wrote, &pieces)?;
        }
        Ok(search.into_iter().map(|s| s.pieces).collect())
    }
}

/// The first index of the largest value.
fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best
}

impl<B: Backend> ClipModel for Transducer<B> {
    fn max_frames(&self) -> usize {
        self.encoder.max_frames()
    }

    fn max_rows(&self) -> usize {
        self.encoder.max_rows()
    }

    fn max_clips(&self) -> usize {
        self.max_clips
    }

    fn rows(&self, frames: usize) -> usize {
        self.config.encoder.rows(frames)
    }

    fn transcribe(&mut self, clips: &[&Media]) -> Result<Vec<Vec<u32>>, String> {
        let n_mels = self.config.encoder.n_mels;
        if let Some(m) = clips.iter().find(|m| m.bins != n_mels) {
            return Err(format!(
                "features of {} bins for a model of {n_mels}",
                m.bins
            ));
        }
        let clips: Vec<(&[f32], usize)> = clips
            .iter()
            .map(|m| (m.features.as_slice(), m.frames))
            .collect();
        Transducer::transcribe(self, &clips).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_takes_the_first_of_equals() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[5.0]), 0);
    }

    #[test]
    fn reads_tdt_and_rnnt_configs() {
        let tdt = TransducerConfig::from_json(
            r#"{"model_type":"parakeet_tdt","vocab_size":40,"blank_token_id":39,
                "decoder_hidden_size":32,"num_decoder_layers":2,"max_symbols_per_step":3,
                "encoder_config":{"hidden_size":48,"num_attention_heads":4}}"#,
            Some(r#"{"decoder_start_token_id":39}"#),
        )
        .unwrap();
        assert_eq!((tdt.durations.len(), tdt.outputs(), tdt.start), (5, 45, 39));
        let rnnt = TransducerConfig::from_json(
            r#"{"model_type":"parakeet_rnnt","vocab_size":40,"blank_token_id":39,
                "encoder_config":{"hidden_size":48,"num_attention_heads":4}}"#,
            None,
        )
        .unwrap();
        assert!(rnnt.durations.is_empty());
        assert_eq!((rnnt.outputs(), rnnt.start, rnnt.max_symbols), (40, 39, 10));
    }
}
