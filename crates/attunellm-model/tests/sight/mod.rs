//! Tiny models that see (`fixtures/make_gemma_vision_fixtures.py`) on any
//! backend, with their prompts and transformers' answers: for this crate's
//! tests and the GPU's (attunellm-cuda's `tests/sight.rs`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use attunellm_core::{
    Backend, Event, Media, Piece, PieceKind, Precision, Request, SamplingParams, Scheduler,
    SeqChunk, load_f32, media_token,
};
use attunellm_loader::WeightFile;
use attunellm_model::{
    KvLayout, Llama, LlamaConfig, LlamaWeights, Siglip, SiglipConfig, SiglipWeights, Tower,
};
use attunellm_quant::DequantRegistry;

pub const NAMES: [&str; 3] = ["gemma3_vision", "paligemma", "paligemma2"];
pub const STEP: usize = 80;

pub fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../attunellm-model/tests/fixtures")
        .join(name)
}

pub struct Tiny<B: Backend> {
    pub model: Llama<B>,
    pub sight: SiglipConfig,
    pub patches: Vec<f32>,
    pub refs: WeightFile,
    pub json: serde_json::Value,
}

/// The model on `b`, stored as `precision` says.
pub fn open<B: Backend + 'static>(b: B, name: &str, precision: Precision) -> Tiny<B> {
    let dir = fixture(&format!("tiny_{name}"));
    let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let config = LlamaConfig::from_json(&text).unwrap();
    let sight = SiglipConfig::from_json(&text).unwrap().unwrap();
    let registry = DequantRegistry::with_defaults();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &registry, &config).unwrap();
    let eye = SiglipWeights::load(&file, &registry, &sight).unwrap();
    let layout = KvLayout {
        pages: 40,
        max_tokens: STEP,
        ..KvLayout::for_batch(2, 128, 8)
    };
    let eye = Siglip::new(&b, sight.clone(), &eye, precision).unwrap();
    let tower = Tower::new(&b, Box::new(eye), STEP, config.hidden_size).unwrap();
    let mut model = Llama::with_precision(b, config, &weights, layout, precision).unwrap();
    model.set_tower(tower).unwrap();
    let refs = WeightFile::open(fixture(&format!("tiny_{name}_ref.safetensors"))).unwrap();
    let json = std::fs::read_to_string(fixture(&format!("tiny_{name}_ref.json"))).unwrap();
    Tiny {
        model,
        sight,
        patches: load_f32(&refs, &registry, "patches").unwrap(),
        refs,
        json: serde_json::from_str(&json).unwrap(),
    }
}

impl<B: Backend> Tiny<B> {
    pub fn values(&self, name: &str) -> Vec<f32> {
        load_f32(&self.refs, &DequantRegistry::with_defaults(), name).unwrap()
    }

    pub fn picture(&self, k: usize) -> &[f32] {
        let n = self.sight.patches() * self.sight.patch_values();
        &self.patches[k * n..(k + 1) * n]
    }

    pub fn piece(&self, from: usize, at: usize) -> Piece {
        let side = self.sight.side();
        Piece {
            kind: PieceKind::Picture {
                wide: side,
                high: side,
            },
            from,
            rows: self.sight.patches(),
            width: self.sight.patch_values(),
            at,
            tokens: self.sight.tokens(),
        }
    }

    /// Prompt `i`: its tokens, a picture's by its content, and its media.
    pub fn prompt(&self, i: usize) -> (Vec<u32>, Option<Media>) {
        let list = |v: &serde_json::Value| -> Vec<u32> {
            let all = v.as_array().unwrap().iter();
            all.map(|n| n.as_u64().unwrap() as u32).collect()
        };
        let image = self.json["image_token"].as_u64().unwrap() as u32;
        let p = &self.json["prompts"][i];
        let (mut ids, pictures) = (list(&p["ids"]), list(&p["pictures"]));
        let mut media = Media {
            whole_prompt: self.sight.whole_prompt,
            ..Media::default()
        };
        let mut at = 0;
        for &k in &pictures {
            at += ids[at..].iter().position(|&t| t == image).unwrap();
            let piece = self.piece(media.features.len(), at);
            media.features.extend_from_slice(self.picture(k as usize));
            for j in 0..piece.tokens {
                ids[at + j] = media_token(u64::from(k), j);
            }
            at = piece.end();
            media.pieces.push(piece);
        }
        (ids, (!pictures.is_empty()).then_some(media))
    }

    pub fn prompts(&self) -> usize {
        self.json["prompts"].as_array().unwrap().len()
    }

    pub fn answer(&self, i: usize) -> Vec<u32> {
        let all = self.json["answers"][i].as_array().unwrap().iter();
        all.map(|n| n.as_u64().unwrap() as u32).collect()
    }

    /// The logits after prompt `i`, read in one step, or in two with the
    /// second from `split`.
    pub fn logits(&mut self, i: usize, split: usize) -> Vec<f32> {
        let (ids, media) = self.prompt(i);
        let pages: Vec<u32> = (0..ids.len().div_ceil(8) as u32).collect();
        let chunk = |from: usize, to: usize| SeqChunk {
            tokens: &ids[from..to],
            pos: from,
            pages: &pages,
            near: None,
            slot: 0,
            media: media.as_ref().filter(|m| {
                let mut met = m.pieces.iter().filter(|p| p.meets(from, to));
                met.next().is_some()
            }),
            prompt_len: ids.len(),
            outs: 1,
        };
        if split > 0 {
            self.model.step_logits(&[chunk(0, split)]).unwrap();
        }
        self.model
            .step_logits(&[chunk(split, ids.len())])
            .unwrap()
            .to_vec()
    }

    /// What the model answers to every prompt at once, and how many of each
    /// prompt's tokens came from the cache.
    pub fn answers(&mut self, s: &mut Scheduler) -> Vec<(Vec<u32>, usize)> {
        let mut answers = vec![(Vec::new(), 0); self.prompts()];
        for i in 0..self.prompts() {
            let (prompt, media) = self.prompt(i);
            let request = Request {
                id: i,
                prompt,
                max_new: 8,
                stop: Vec::new(),
                sampling: SamplingParams::default(),
                media: media.map(Arc::new),
            };
            s.submit(request).unwrap();
        }
        while !s.is_idle() {
            for e in s.step(&mut self.model).unwrap() {
                match e {
                    Event::Token { id, token, .. } => answers[*id].0.push(*token),
                    Event::Finished {
                        id, cached_tokens, ..
                    } => answers[*id].1 = *cached_tokens,
                }
            }
        }
        answers
    }
}

pub fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let pairs = a.iter().zip(b);
    pairs.map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}
