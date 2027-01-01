//! Tiny models that see and hear (`fixtures/make_gemma_vision_fixtures.py`,
//! `fixtures/make_gemma4_sight_fixtures.py`) on any backend, with their
//! prompts and transformers' answers: for this crate's tests and the GPU's
//! (attunellm-cuda's `tests/sight.rs`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use attunellm_core::{
    Backend, Event, Media, Piece, PieceKind, Precision, Request, SamplingParams, Scheduler,
    SeqChunk, WeightSource, load_f32, media_token,
};
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig, LlamaWeights, TowerWeights};
use attunellm_quant::DequantRegistry;

pub const NAMES: [&str; 6] = [
    "gemma3_vision",
    "paligemma",
    "paligemma2",
    "gemma4_vision",
    "gemma4_small",
    "gemma4_unified",
];
pub const STEP: usize = 80;

pub fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../attunellm-model/tests/fixtures")
        .join(name)
}

pub struct Tiny<B: Backend> {
    pub model: Llama<B>,
    /// Its whole prompts see themselves (PaliGemma).
    pub whole_prompt: bool,
    pub refs: WeightFile,
    pub json: serde_json::Value,
}

/// The weights of a tiny model's tower.
pub fn tower(name: &str) -> TowerWeights {
    let dir = fixture(&format!("tiny_{name}"));
    let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let registry = DequantRegistry::with_defaults();
    TowerWeights::load(&file, &registry, &text)
        .unwrap()
        .unwrap()
}

/// The model on `b`, stored as `precision` says.
pub fn open<B: Backend + 'static>(b: B, name: &str, precision: Precision) -> Tiny<B> {
    let dir = fixture(&format!("tiny_{name}"));
    let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let config = LlamaConfig::from_json(&text).unwrap();
    let registry = DequantRegistry::with_defaults();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &registry, &config).unwrap();
    let layout = KvLayout {
        pages: 40,
        max_tokens: STEP,
        ..KvLayout::for_batch(2, 128, 8)
    };
    let tower = tower(name).build(&b, precision, STEP).unwrap();
    let mut model = Llama::with_precision(b, config, &weights, layout, precision).unwrap();
    model.set_tower(tower).unwrap();
    let json = std::fs::read_to_string(fixture(&format!("tiny_{name}_ref.json"))).unwrap();
    Tiny {
        model,
        whole_prompt: name.starts_with("paligemma"),
        refs: WeightFile::open(fixture(&format!("tiny_{name}_ref.safetensors"))).unwrap(),
        json: serde_json::from_str(&json).unwrap(),
    }
}

impl<B: Backend> Tiny<B> {
    pub fn values(&self, name: &str) -> Vec<f32> {
        load_f32(&self.refs, &DequantRegistry::with_defaults(), name).unwrap()
    }

    pub fn pieces(&self) -> usize {
        self.json["pieces"].as_array().unwrap().len()
    }

    /// Picture or clip `k`, its features at `from` of a media's and its tokens
    /// at `at` of a prompt.
    pub fn piece(&self, k: usize, from: usize, at: usize) -> Piece {
        let shape = |name: &str| self.refs.tensor_info(name).unwrap().shape.clone();
        let features = shape(&format!("piece_{k}"));
        let p = &self.json["pieces"][k];
        let side = |i: usize| p["picture"][i].as_u64().unwrap() as usize;
        Piece {
            kind: match p["sound"] == true {
                true => PieceKind::Sound,
                false => PieceKind::Picture {
                    wide: side(0),
                    high: side(1),
                },
            },
            from,
            rows: features[0],
            width: features[1],
            at,
            tokens: shape(&format!("rows_{k}"))[0],
        }
    }

    /// Prompt `i`: its tokens, a picture's or clip's by its content, and its
    /// media.
    pub fn prompt(&self, i: usize) -> (Vec<u32>, Option<Media>) {
        let list = |v: &serde_json::Value| -> Vec<u32> {
            let all = v.as_array().unwrap().iter();
            all.map(|n| n.as_u64().unwrap() as u32).collect()
        };
        let p = &self.json["prompts"][i];
        let (mut ids, of) = (list(&p["ids"]), list(&p["pieces"]));
        let mut media = Media {
            whole_prompt: self.whole_prompt,
            ..Media::default()
        };
        let mut at = 0;
        for &k in &of {
            let kind = match self.json["pieces"][k as usize]["sound"] == true {
                true => "sound",
                false => "image",
            };
            let token = self.json["tokens"][kind].as_u64().unwrap() as u32;
            at += ids[at..].iter().position(|&t| t == token).unwrap();
            let piece = self.piece(k as usize, media.features.len(), at);
            media.features.extend(self.values(&format!("piece_{k}")));
            for j in 0..piece.tokens {
                ids[at + j] = media_token(u64::from(k), j);
            }
            at = piece.end();
            media.pieces.push(piece);
        }
        (ids, (!of.is_empty()).then_some(media))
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
