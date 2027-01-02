//! Tiny models that see and hear (`fixtures/make_gemma_vision_fixtures.py`,
//! `fixtures/make_gemma4_sight_fixtures.py`,
//! `fixtures/make_gemma3n_sight_fixtures.py`,
//! `fixtures/make_pixtral_fixtures.py`, `fixtures/make_qwen_sight_fixtures.py`) on any backend, with their
//! prompts and transformers' answers: for this crate's tests and the GPU's
//! (attunellm-cuda's `tests/sight.rs`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use attunellm_core::{
    Backend, DeviceBuffer, Event, Media, Piece, PieceKind, Precision, Request, SamplingParams,
    Scheduler, SeqChunk, WeightSource, load_f32, media_token,
};
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig, LlamaWeights, TowerWeights};
use attunellm_quant::DequantRegistry;

pub const NAMES: [&str; 15] = [
    "gemma3_vision",
    "paligemma",
    "paligemma2",
    "gemma4_vision",
    "gemma4_small",
    "gemma4_unified",
    "gemma3n_sight",
    "mistral3_sight",
    "mistral3_sight_fp8",
    "pixtral",
    "qwen35_sight",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen3_vl_moe_fp8",
    "qwen25_vl",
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

/// Picture or clip `k` of a file of references: its features at `from` of a
/// media's and its tokens at `at` of a prompt.
fn piece_of(
    refs: &WeightFile,
    json: &serde_json::Value,
    k: usize,
    from: usize,
    at: usize,
) -> Piece {
    let shape = |name: &str| refs.tensor_info(name).unwrap().shape.clone();
    let features = shape(&format!("piece_{k}"));
    let p = &json["pieces"][k];
    let side = |i: usize| p["picture"][i].as_u64().unwrap() as usize;
    let tokens = shape(&format!("rows_{k}"))[0];
    // One of the text's ends each line of a Mistral's picture.
    let ends = p["line"].as_u64().map_or(0, |l| tokens / (l as usize - 1));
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
        tokens: tokens + ends,
        key: k as u64,
    }
}

/// What the towers in a folder of `tools/real_towers.py` make of its pieces on
/// `b`: how far from transformers', and the largest value there.
pub fn published<B: Backend + 'static>(b: &B, dir: &Path, precision: Precision) -> Vec<(f32, f32)> {
    let text = |name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
    let registry = DequantRegistry::with_defaults();
    let weights = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let refs = WeightFile::open(dir.join("ref.safetensors")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text("ref.json")).unwrap();
    let tower = TowerWeights::load(&weights, &registry, &text("config.json"));
    let mut tower = tower.unwrap().unwrap().build(b, precision, STEP).unwrap();
    (0..json["pieces"].as_array().unwrap().len())
        .map(|k| {
            let read = |name: String| load_f32(&refs, &registry, &name).unwrap();
            let piece = piece_of(&refs, &json, k, 0, 0);
            let want = read(format!("rows_{k}"));
            let start = std::time::Instant::now();
            let made = tower.make(b, &piece, &read(format!("piece_{k}"))).unwrap();
            let mut got = vec![0.0; made.len()];
            b.download(made, &mut got).unwrap();
            println!("{} tokens in {:.1?}", piece.tokens, start.elapsed());
            let size = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            (largest_difference(&got[..want.len()], &want), size)
        })
        .collect()
}

impl<B: Backend> Tiny<B> {
    pub fn values(&self, name: &str) -> Vec<f32> {
        load_f32(&self.refs, &DequantRegistry::with_defaults(), name).unwrap()
    }

    /// Whether its pictures may be read in parts.
    pub fn splits(&self) -> bool {
        self.json["pieces"][0]["line"].is_u64() || self.json["places"].is_u64()
    }

    pub fn pieces(&self) -> usize {
        self.json["pieces"].as_array().unwrap().len()
    }

    /// Picture or clip `k`, its features at `from` of a media's and its tokens
    /// at `at` of a prompt.
    pub fn piece(&self, k: usize, from: usize, at: usize) -> Piece {
        piece_of(&self.refs, &self.json, k, from, at)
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
            splits: self.splits(),
            places: self.json["places"].as_u64().unwrap_or(0) as usize,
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
            for (j, id) in ids[at..at + piece.tokens].iter_mut().enumerate() {
                // What ends a line is the text's.
                if *id == token || !self.splits() {
                    *id = media_token(u64::from(k), j);
                }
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
    /// second from `split`; in as many as it takes where a picture may be read
    /// in parts.
    pub fn logits(&mut self, i: usize, split: usize) -> Vec<f32> {
        let (ids, media) = self.prompt(i);
        let pages: Vec<u32> = (0..ids.len().div_ceil(8) as u32).collect();
        let chunk = |from: usize, to: usize| SeqChunk {
            tokens: &ids[from..to],
            pos: from,
            pages: &pages,
            near: None,
            slot: 0,
            media: media
                .as_ref()
                .filter(|m| m.places > 0 || m.pieces.iter().any(|p| p.meets(from, to))),
            prompt_len: ids.len(),
            outs: 1,
        };
        let most = if self.splits() { STEP } else { usize::MAX };
        let mut from = 0;
        loop {
            // A picture longer than a step takes several.
            let end = if from < split { split } else { ids.len() };
            let to = end.min(from.saturating_add(most));
            let logits = self.model.step_logits(&[chunk(from, to)]).unwrap();
            if to == ids.len() {
                return logits.to_vec();
            }
            from = to;
        }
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
