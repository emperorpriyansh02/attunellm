//! Models of the Gemma family that see, against transformers
//! (`fixtures/make_gemma_vision_fixtures.py`): what the tower makes of a
//! picture, every position's logits, and greedy answers through the
//! scheduler.

mod sight;

use attunellm_core::{BatchLanguageModel, Piece, Precision, Scheduler, SchedulerConfig, SeqChunk};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{MediaTower, Siglip, SiglipWeights};
use attunellm_quant::DequantRegistry;
use sight::{NAMES, Tiny, fixture, largest_difference};

const TOLERANCE: f32 = 2e-4;

fn open(name: &str) -> Tiny<CpuBackend> {
    sight::open(CpuBackend, name, Precision::default())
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
                let got = t.logits(i, split);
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
            for (i, (answer, cached)) in t.answers(&mut s).into_iter().enumerate() {
                assert_eq!(answer, t.answer(i), "{name}, round {round}, prompt {i}");
                // More than a page; a page or less may come from the prompts
                // before it in either round.
                let reads = round == 1 && !t.sight.whole_prompt;
                assert_eq!(cached > 8, reads, "{name}, round {round}, prompt {i}");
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
