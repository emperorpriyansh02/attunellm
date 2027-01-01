//! Models of the Gemma family that see, against transformers
//! (`fixtures/make_gemma_vision_fixtures.py`): what the tower makes of a
//! picture, every position's logits, and greedy answers through the
//! scheduler.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use attunellm_core::{
    BatchLanguageModel, Event, Media, Piece, PieceKind, Precision, Request, SamplingParams,
    Scheduler, SchedulerConfig, SeqChunk, load_f32, media_token,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{
    KvLayout, Llama, LlamaConfig, LlamaWeights, MediaTower, Siglip, SiglipConfig, SiglipWeights,
    Tower,
};
use attunellm_quant::DequantRegistry;

const NAMES: [&str; 3] = ["gemma3_vision", "paligemma", "paligemma2"];
const TOLERANCE: f32 = 2e-4;
const STEP: usize = 80;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

struct Tiny {
    model: Llama<CpuBackend>,
    sight: SiglipConfig,
    patches: Vec<f32>,
    refs: WeightFile,
    json: serde_json::Value,
}

fn open(name: &str) -> Tiny {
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
    let b = CpuBackend;
    let eye = Siglip::new(&b, sight.clone(), &eye, Precision::default()).unwrap();
    let tower = Tower::new(&b, Box::new(eye), STEP, config.hidden_size).unwrap();
    let mut model =
        Llama::with_precision(b, config, &weights, layout, Precision::default()).unwrap();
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

impl Tiny {
    fn values(&self, name: &str) -> Vec<f32> {
        load_f32(&self.refs, &DequantRegistry::with_defaults(), name).unwrap()
    }

    fn picture(&self, k: usize) -> &[f32] {
        let n = self.sight.patches() * self.sight.patch_values();
        &self.patches[k * n..(k + 1) * n]
    }

    fn piece(&self, from: usize, at: usize) -> Piece {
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
    fn prompt(&self, i: usize) -> (Vec<u32>, Option<Media>) {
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

    fn prompts(&self) -> usize {
        self.json["prompts"].as_array().unwrap().len()
    }

    fn answer(&self, i: usize) -> Vec<u32> {
        let all = self.json["answers"][i].as_array().unwrap().iter();
        all.map(|n| n.as_u64().unwrap() as u32).collect()
    }
}

fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let pairs = a.iter().zip(b);
    pairs.map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn a_tower_sees_what_transformers_does() {
    for name in NAMES {
        let t = open(name);
        let dir = fixture(&format!("tiny_{name}"));
        let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
        let registry = DequantRegistry::with_defaults();
        let weights = SiglipWeights::load(&file, &registry, &t.sight).unwrap();
        let b = CpuBackend;
        let mut eye = Siglip::new(&b, t.sight.clone(), &weights, Precision::default()).unwrap();
        let want = t.values("features");
        let n = t.sight.tokens() * t.sight.out;
        for (k, want) in want.chunks_exact(n).enumerate() {
            let piece = t.piece(0, 0);
            let got = eye.encode(&b, &piece, t.picture(k)).unwrap();
            let off = largest_difference(&got[..n], want);
            assert!(off < TOLERANCE, "{name}, picture {k}: {off}");
        }
        // One of another size is refused.
        let half = Piece {
            rows: 8,
            ..t.piece(0, 0)
        };
        assert!(eye.encode(&b, &half, t.picture(0)).is_err());
    }
}

/// The logits after each of the last `outs` tokens of a prompt read in one
/// step, or in two with the second from `split`.
fn logits(t: &mut Tiny, i: usize, split: usize) -> Vec<f32> {
    let (ids, media) = t.prompt(i);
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
        t.model.step_logits(&[chunk(0, split)]).unwrap();
    }
    t.model
        .step_logits(&[chunk(split, ids.len())])
        .unwrap()
        .to_vec()
}

#[test]
fn prompts_with_pictures_give_transformers_logits() {
    for name in NAMES {
        let mut t = open(name);
        for i in 0..t.prompts() {
            let (ids, media) = t.prompt(i);
            let all = t.values(&format!("logits_{i}"));
            let want = &all[all.len() - 96..];
            // Whole, then the same text from two places its pictures allow.
            let mut splits = vec![0];
            if !t.sight.whole_prompt {
                let fits = |n: &usize| match &media {
                    Some(m) => m.unsplit(0, *n) == *n,
                    None => true,
                };
                splits.extend([3, ids.len() - 2].iter().filter(|n| fits(n)));
            }
            for split in splits {
                let got = logits(&mut t, i, split);
                let off = largest_difference(&got, want);
                assert!(off < TOLERANCE, "{name}, prompt {i} from {split}: {off}");
            }
        }
    }
}

#[test]
fn answers_to_pictures_are_transformers_cached_or_not() {
    for name in NAMES {
        let mut t = open(name);
        let mut s = Scheduler::new(SchedulerConfig::for_model(&t.model));
        // Twice: the second time from cached pages, a picture's among them.
        for round in 0..2 {
            let mut answers = vec![Vec::new(); t.prompts()];
            let mut cached = vec![0; t.prompts()];
            for i in 0..t.prompts() {
                let (prompt, media) = t.prompt(i);
                s.submit(Request {
                    id: i,
                    prompt,
                    max_new: 8,
                    stop: Vec::new(),
                    sampling: SamplingParams::default(),
                    media: media.map(Arc::new),
                })
                .unwrap();
            }
            while !s.is_idle() {
                for e in s.step(&mut t.model).unwrap() {
                    match e {
                        Event::Token { id, token, .. } => answers[*id].push(*token),
                        Event::Finished {
                            id, cached_tokens, ..
                        } => cached[*id] = *cached_tokens,
                    }
                }
            }
            for (i, answer) in answers.iter().enumerate() {
                assert_eq!(*answer, t.answer(i), "{name}, round {round}, prompt {i}");
                // More than a page; a page or less may come from the prompts
                // before it in either round.
                let reads = round == 1 && !t.sight.whole_prompt;
                assert_eq!(cached[i] > 8, reads, "{name}, round {round}, prompt {i}");
            }
        }
    }
}

#[test]
fn a_prompt_s_pictures_must_fit_its_tokens() {
    let mut t = open("gemma3_vision");
    let (ids, media) = t.prompt(0);
    let pages: Vec<u32> = (0..5).collect();
    let chunk = |to: usize, media| SeqChunk {
        tokens: &ids[..to],
        pos: 0,
        pages: &pages,
        near: None,
        slot: 0,
        media,
        prompt_len: ids.len(),
        outs: 1,
    };
    // Without its media, and only part of a picture.
    assert!(t.model.step(&[chunk(ids.len(), None)]).is_err());
    assert!(t.model.step(&[chunk(10, media.as_ref())]).is_err());
    assert!(t.model.step(&[chunk(ids.len(), media.as_ref())]).is_ok());
    assert_eq!(BatchLanguageModel::max_media(&t.model), usize::MAX);
}
