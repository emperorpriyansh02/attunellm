//! Gemma 4's assistants against transformers' generator of their drafts
//! (`fixtures/make_assistant_fixtures.py`).

mod assisted;

use assisted::{GUESSES, KINDS, ask, chunk, drafts_right, layout, reference, tiny};
use attunellm_core::{
    BatchLanguageModel, Drafts, Dtype, Event, HeadAsk, Precision, Request, SamplingParams,
    Scheduler, SchedulerConfig, SeqChunk,
};
use attunellm_cpu::CpuBackend;
use attunellm_model::{AssistantConfig, KvLayout, Llama, LlamaConfig, ModelError};

fn open(kind: &str) -> Llama<CpuBackend> {
    tiny(CpuBackend, kind, true, layout(), Precision::default())
}

/// A token at a time, in chunks, and beside another sequence at another place.
#[test]
fn drafts_are_transformers() {
    for kind in KINDS {
        let (text, want) = reference(kind);
        let (right, all) = drafts_right(&mut open(kind), kind);
        assert_eq!((right, all), (80, 80), "{kind}");
        let mut model = open(kind);
        let mut out = Vec::new();
        for ((a, b), (c, d)) in [((0, 7), (0, 2)), ((7, 8), (2, 13)), ((8, 20), (13, 14))] {
            let chunks = [chunk(&text, a, b, 0), chunk(&text, c, d, 1)];
            model.step(&chunks).unwrap();
            // The first wants fewer: it leaves the rounds early.
            let mut asks = [ask(&text, 0, a, b, 0), ask(&text, b - a, c, d, 1)];
            asks[0].guesses = 2;
            model.draft(&asks, &mut out).unwrap();
            assert_eq!(out[..2], want[b - 1][..2], "{kind}, up to {b}");
            assert_eq!(out[2..], want[d - 1], "{kind}, up to {d} beside it");
            // One that is only to read asks for nothing.
            asks[0].guesses = 0;
            model.draft(&asks, &mut out).unwrap();
            assert_eq!(out, want[d - 1], "{kind}");
        }
    }
}

/// A draft the model checks has results on several rows: it goes on from the
/// last that stands, as if the others had never been.
#[test]
fn a_failed_draft_leaves_nothing_behind() {
    for kind in KINDS {
        let (text, want) = reference(kind);
        let mut model = open(kind);
        let mut out = Vec::new();
        model.step(&[chunk(&text, 0, 6, 0)]).unwrap();
        let tokens = [text[6], text[7], 91, 90];
        let drafted = SeqChunk {
            tokens: &tokens,
            outs: 4,
            ..chunk(&text, 6, 7, 0)
        };
        model.step(&[drafted]).unwrap();
        model.draft(&[ask(&text, 0, 6, 8, 0)], &mut out).unwrap();
        assert_eq!(out, want[7], "{kind}");
        model.step(&[chunk(&text, 8, 12, 0)]).unwrap();
        model.draft(&[ask(&text, 0, 8, 12, 0)], &mut out).unwrap();
        assert_eq!(out, want[11], "{kind}");
    }
}

/// Whatever it drafts, the answers are the model's own; here its drafts are
/// right where the model repeats them, and others are thrown away.
#[test]
fn answers_are_those_without_it() {
    let (text, _) = reference("small");
    let cases = [
        (Dtype::F32, None),
        (Dtype::I8, None),
        (Dtype::F32, Some(30)),
    ];
    for kind in KINDS {
        for (cache, near_pages) in cases {
            let precision = Precision {
                kv_cache: cache,
                ..Precision::default()
            };
            let mut answers = Vec::new();
            for with in [false, true] {
                // The layers that slide, on pages of their own in the last.
                let layout = KvLayout {
                    near_pages,
                    max_tokens: 32,
                    ..KvLayout::for_batch(3, 96, 4)
                };
                let mut m = tiny(CpuBackend, kind, with, layout, precision);
                assert_eq!(m.near_pages().map(|n| n.pages), near_pages);
                let mut config = SchedulerConfig::for_model(&m);
                config.drafts = with.then(Drafts::default);
                let mut s = Scheduler::new(config);
                for id in 0..3 {
                    let request = Request {
                        id,
                        prompt: text[..6 + 5 * id].to_vec(),
                        max_new: 40,
                        stop: Vec::new(),
                        sampling: SamplingParams::default(),
                        media: None,
                    };
                    s.submit(request).unwrap();
                }
                let mut got = vec![Vec::new(); 3];
                while !s.is_idle() {
                    for e in s.step(&mut m).unwrap() {
                        if let Event::Token { id, token, .. } = e {
                            got[*id].push(*token);
                        }
                    }
                }
                assert!(got.iter().all(|a| a.len() == 40));
                answers.push(got);
            }
            assert_eq!(answers[0], answers[1], "{kind}, {cache:?}, {near_pages:?}");
        }
    }
}

/// The same drafts where the layers that slide have pages of their own, which
/// hold only what the window reaches.
#[test]
fn drafts_are_the_same_from_near_pages() {
    for kind in KINDS {
        let (text, want) = reference(kind);
        let layout = KvLayout {
            near_pages: Some(13),
            max_tokens: 8,
            ..KvLayout::for_batch(1, 32, 4)
        };
        let mut model = tiny(CpuBackend, kind, true, layout, Precision::default());
        assert!(model.near_pages().is_some());
        // Near pages by the sequence's own, a few of them, one after another.
        let pages: Vec<u32> = (0..6).collect();
        let near: Vec<u32> = (0..6).map(|p| (p + 5) % 13).collect();
        let mut out = Vec::new();
        for (t, want) in want.iter().enumerate() {
            let step = SeqChunk {
                pages: &pages,
                near: Some(&near),
                ..chunk(&text, t, t + 1, 0)
            };
            model.step(&[step]).unwrap();
            let asked = HeadAsk {
                pages: &pages,
                near: Some(&near),
                ..ask(&text, 0, t, t + 1, 0)
            };
            model.draft(&[asked], &mut out).unwrap();
            assert_eq!(out, *want, "{kind}, after token {t}");
        }
    }
}

#[test]
fn what_cannot_be_is_refused() {
    let (text, _) = reference("small");
    let mut model = open("small");
    let mut out = Vec::new();
    model.step(&[chunk(&text, 0, 6, 0)]).unwrap();
    // A row that has no result; and past the pages.
    assert!(model.draft(&[ask(&text, 0, 0, 5, 0)], &mut out).is_err());
    let past = HeadAsk {
        pages: &[3],
        guesses: GUESSES,
        ..ask(&text, 0, 0, 6, 0)
    };
    assert!(model.draft(&[past], &mut out).is_err());
    // Another model's.
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let read = |name: &str| std::fs::read_to_string(format!("{dir}/{name}/config.json")).unwrap();
    let assistant = read("tiny_assistant_small");
    assert!(AssistantConfig::is_one(&assistant));
    assert!(!AssistantConfig::is_one(&read("tiny_eagle")));
    for other in ["tiny_assisted_large", "tiny_gemma4_moe", "tiny_llama"] {
        let model = LlamaConfig::from_json(&read(other)).unwrap();
        let refused = AssistantConfig::from_json(&assistant, &model);
        let expected = matches!(
            refused,
            Err(ModelError::Config(_) | ModelError::Unsupported(_))
        );
        assert!(expected, "{other}: {refused:?}");
    }
}
