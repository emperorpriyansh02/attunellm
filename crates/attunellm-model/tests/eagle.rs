//! An EAGLE-3 head against plain PyTorch: `tests/fixtures/tiny_eagle/` is a
//! random head for the tiny Llama, `tiny_eagle_ref.json` what it drafts at
//! each place of a text (see `tests/fixtures/make_eagle_fixtures.py`).

use std::path::PathBuf;

use attunellm_core::{
    Drafts, Dtype, Event, HeadAsk, Precision, Request, SamplingParams, Scheduler, SchedulerConfig,
    SeqChunk,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{
    Drafter, HeadConfig, HeadWeights, KvLayout, Llama, LlamaConfig, LlamaWeights, ModelError,
    WithHead,
};
use attunellm_quant::DequantRegistry;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn tiny(norm_before_residual: bool, precision: Precision) -> Llama<CpuBackend> {
    let registry = DequantRegistry::with_defaults();
    let read = |name| std::fs::read_to_string(fixture(name)).unwrap();
    let config = LlamaConfig::from_json(&read("tiny_llama/config.json")).unwrap();
    let file = WeightFile::open(fixture("tiny_llama/model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &registry, &config).unwrap();
    let text = read("tiny_eagle/config.json");
    let mut head = HeadConfig::from_json(&text, config.n_layers, config.hidden_size).unwrap();
    head.norm_before_residual = norm_before_residual;
    let file = WeightFile::open(fixture("tiny_eagle/model.safetensors")).unwrap();
    let with = WithHead {
        model: &weights,
        head: Drafter::Eagle(
            head.clone(),
            Box::new(HeadWeights::load(&file, &registry, &head).unwrap()),
        ),
    };
    let layout = KvLayout::for_batch(4, 32, 4);
    Llama::with_precision(CpuBackend, config, &with, layout, precision).unwrap()
}

fn reference(key: &str) -> (Vec<u32>, Vec<Vec<u32>>) {
    let text = std::fs::read_to_string(fixture("tiny_eagle_ref.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        let all = v.as_array().unwrap().iter();
        all.map(|v| v.as_u64().unwrap() as u32).collect()
    };
    let drafts = json[key].as_array().unwrap().iter().map(ids).collect();
    (ids(&json["text"]), drafts)
}

const PAGES: [&[u32]; 2] = [&[3, 1, 6, 2, 9, 8, 10], &[0, 4, 5, 7, 11, 12, 13]];

fn chunk<'a>(text: &'a [u32], from: usize, to: usize, slot: usize) -> SeqChunk<'a> {
    SeqChunk {
        tokens: &text[from..to],
        pos: from,
        pages: PAGES[slot],
        near: None,
        slot,
        media: None,
        prompt_len: 0,
        outs: 1,
    }
}

fn ask<'a>(text: &'a [u32], row: usize, from: usize, to: usize, slot: usize) -> HeadAsk<'a> {
    HeadAsk {
        row,
        next: &text[from + 1..to + 1],
        pos: from,
        pages: PAGES[slot],
        near: None,
        guesses: 4,
    }
}

/// The text read a token at a time, in chunks, and beside another sequence at
/// another place: PyTorch's drafts everywhere.
#[test]
fn drafts_match_pytorch() {
    for (key, before) in [("drafts", false), ("drafts_norm_before_residual", true)] {
        let (text, want) = reference(key);
        let mut model = tiny(before, Precision::default());
        let mut out = Vec::new();
        for (t, want) in want.iter().enumerate() {
            model.step(&[chunk(&text, t, t + 1, 0)]).unwrap();
            model
                .draft(&[ask(&text, 0, t, t + 1, 0)], &mut out)
                .unwrap();
            assert_eq!(out, *want, "{key}, after token {t}");
        }
        let mut model = tiny(before, Precision::default());
        let steps = [((0, 7), (0, 2)), ((7, 8), (2, 13)), ((8, 20), (13, 14))];
        for ((a, b), (c, d)) in steps {
            let chunks = [chunk(&text, a, b, 0), chunk(&text, c, d, 1)];
            model.step(&chunks).unwrap();
            let mut asks = [ask(&text, 0, a, b, 0), ask(&text, b - a, c, d, 1)];
            asks[0].guesses = 2;
            model.draft(&asks, &mut out).unwrap();
            assert_eq!(out[..2], want[b - 1][..2], "{key}, up to {b}");
            assert_eq!(out[2..], want[d - 1], "{key}, up to {d} beside it");
        }
    }
}

/// A failed draft's rows are written over: the head then goes on as if they
/// had never been, and its states never change what the model says.
#[test]
fn a_failed_draft_leaves_nothing_behind() {
    let (text, want) = reference("drafts");
    let mut model = tiny(false, Precision::default());
    let mut out = Vec::new();
    model.step(&[chunk(&text, 0, 6, 0)]).unwrap();
    model.draft(&[ask(&text, 0, 0, 6, 0)], &mut out).unwrap();
    // The model checks a wrong draft after token 6: its rows are 6, 7 and 8.
    let wrong = [text[6], 90, 91];
    let drafted = SeqChunk {
        tokens: &wrong,
        outs: 3,
        ..chunk(&text, 6, 7, 0)
    };
    model.step(&[drafted]).unwrap();
    // Only the first row stands.
    model.draft(&[ask(&text, 0, 6, 7, 0)], &mut out).unwrap();
    assert_eq!(out, want[6]);
    model.step(&[chunk(&text, 7, 12, 0)]).unwrap();
    model.draft(&[ask(&text, 0, 7, 12, 0)], &mut out).unwrap();
    assert_eq!(out, want[11]);
}

#[test]
fn an_ask_that_cannot_be_is_refused() {
    let (text, _) = reference("drafts");
    let mut model = tiny(false, Precision::default());
    let mut out = Vec::new();
    model.step(&[chunk(&text, 0, 6, 0)]).unwrap();
    // More rows than the step had; guesses past the pages.
    let past = HeadAsk {
        guesses: 24,
        ..ask(&text, 0, 0, 6, 0)
    };
    for a in [ask(&text, 1, 1, 7, 0), past] {
        assert!(matches!(
            model.draft(&[a], &mut out),
            Err(ModelError::Batch(_))
        ));
    }
    // Reading alone gives no guesses.
    let read = HeadAsk {
        guesses: 0,
        ..ask(&text, 0, 0, 6, 0)
    };
    model.draft(&[read], &mut out).unwrap();
    assert!(out.is_empty());
}

/// f16 weights and cache round a little; most guesses stay.
#[test]
fn f16_drafts_are_nearly_the_same() {
    let (text, want) = reference("drafts");
    let mut model = tiny(false, Precision::all(Dtype::F16));
    let (mut out, mut same) = (Vec::new(), 0);
    for (t, want) in want.iter().enumerate() {
        model.step(&[chunk(&text, t, t + 1, 0)]).unwrap();
        model
            .draft(&[ask(&text, 0, t, t + 1, 0)], &mut out)
            .unwrap();
        same += usize::from(out == *want);
    }
    assert!(same + 2 >= want.len(), "{same} of {}", want.len());
}

/// Served by the scheduler, prompts in chunks and pages shared: with the head
/// every answer is what it is without.
#[test]
fn a_head_leaves_the_models_answers_as_they_are() {
    let run = |drafts| {
        let mut model = tiny(false, Precision::default());
        assert!(model.has_head());
        let config = SchedulerConfig {
            drafts,
            max_tokens: 9,
            ..SchedulerConfig::for_model(&model)
        };
        let mut s = Scheduler::new(config);
        for id in 0..6 {
            s.submit(Request {
                id,
                prompt: (0..4 + id as u32)
                    .map(|j| (j * 7 + id as u32 % 2) % 96)
                    .collect(),
                max_new: 20,
                stop: vec![],
                sampling: SamplingParams {
                    temperature: if id == 2 { 0.3 } else { 0.0 },
                    ..SamplingParams::default()
                },
                media: None,
            })
            .unwrap();
        }
        let mut out = vec![Vec::new(); 6];
        while !s.is_idle() {
            for e in s.step(&mut model).unwrap() {
                if let Event::Finished { id, tokens, .. } = e {
                    out[*id] = tokens.clone();
                }
            }
        }
        (out, s.draft_stats())
    };
    let (plain, _) = run(None);
    let (got, stats) = run(Some(Drafts {
        min_match: 90,
        shared: 0,
        step_cost: 1000,
        measure: false,
        ..Drafts::default()
    }));
    assert_eq!(got, plain);
    assert!(stats.tokens > 20, "the head drafted: {stats:?}");
}
