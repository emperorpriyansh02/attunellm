//! Models of the Gemma family that see and hear, against transformers
//! (`fixtures/make_gemma_vision_fixtures.py`, `make_gemma4_sight_fixtures.py`):
//! what the tower makes of a picture or clip, the logits after prompts with
//! them, and greedy answers through the scheduler.

mod sight;

use attunellm_core::{BatchLanguageModel, Piece, Precision, Scheduler, SchedulerConfig, SeqChunk};
use attunellm_cpu::CpuBackend;
use sight::{NAMES, STEP, Tiny, largest_difference};

const TOLERANCE: f32 = 2e-4;

fn open(name: &str) -> Tiny<CpuBackend> {
    sight::open(CpuBackend, name, Precision::default())
}

#[test]
fn a_tower_makes_what_transformers_does_of_pictures_and_sound() {
    for name in NAMES {
        let t = open(name);
        let b = CpuBackend;
        let pieces: Vec<Piece> = (0..t.pieces()).map(|k| t.piece(k, 0, 0)).collect();
        let tower = sight::tower(name);
        let mut made = tower.build(&b, Precision::default(), STEP).unwrap();
        for (k, piece) in pieces.iter().enumerate() {
            let features = t.values(&format!("piece_{k}"));
            let want = t.values(&format!("rows_{k}"));
            let got = made.make(&b, piece, &features).unwrap();
            let off = largest_difference(&got[..want.len()], &want);
            assert!(off < TOLERANCE, "{name}, {k}: {off}");
            // One whose tokens do not fit its size is refused.
            let odd = Piece {
                tokens: piece.tokens + 1,
                ..*piece
            };
            assert!(made.make(&b, &odd, &features).is_err(), "{name}, {k}");
        }
    }
}

/// The towers of a published model that `tools/real_towers.py` fetched.
#[test]
#[ignore = "needs ATTUNELLM_TOWER, a folder of tools/real_towers.py's"]
fn a_published_tower_makes_what_transformers_does() {
    let dir = std::path::PathBuf::from(std::env::var("ATTUNELLM_TOWER").unwrap());
    let b = CpuBackend;
    for (k, (off, size)) in sight::published(&b, &dir, Precision::default())
        .into_iter()
        .enumerate()
    {
        println!(
            "{}, piece {k}: off by {off:.2e} of {size:.2}",
            dir.display()
        );
        assert!(off < 2e-3 * size, "piece {k}: {off} of {size}");
    }
}

#[test]
fn prompts_with_pictures_give_transformers_logits() {
    for name in NAMES {
        let mut t = open(name);
        for i in 0..t.prompts() {
            let (ids, media) = t.prompt(i);
            let all = t.values(&format!("logits_{i}"));
            let want = &all[all.len() - t.model.config().vocab_size..];
            // Whole, then the same text from two places its pictures allow.
            let mut splits = vec![0];
            if !t.whole_prompt {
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
                let long = t.prompt(i).0.len() > 16;
                // A recurrent state is kept every 64 tokens, more than these.
                let reads = round == 1 && !t.whole_prompt && !name.starts_with("qwen35");
                assert!(
                    !long || (cached > 8) == reads,
                    "{name}, round {round}, prompt {i}"
                );
            }
        }
    }
}

/// Mistral's and Qwen's pictures are longer than a step may be: read in parts, anywhere,
/// they say the same, and the tower makes a picture's rows once.
#[test]
fn a_picture_read_in_parts_says_the_same() {
    for name in ["mistral3_sight", "pixtral", "qwen3_vl", "qwen25_vl"] {
        let mut t = open(name);
        let (ids, media) = t.prompt(0);
        assert!(media.unwrap().splits);
        let all = t.values("logits_0");
        let want = &all[all.len() - t.model.config().vocab_size..];
        for split in 1..ids.len() {
            let got = t.logits(0, split);
            let off = largest_difference(&got, want);
            assert!(off < TOLERANCE, "{name}, from {split}: {off}");
        }
        // And by a scheduler whose steps hold 7 tokens.
        let mut c = SchedulerConfig::for_model(&t.model);
        (c.max_tokens, c.max_batch) = (7, 2);
        let mut s = Scheduler::new(c);
        for (i, (answer, _)) in t.answers(&mut s).into_iter().enumerate() {
            assert_eq!(answer, t.answer(i), "{name}, prompt {i}");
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
