//! T5Gemma, both of them, against Hugging Face transformers: the tiny random
//! ones of make_t5gemma_fixtures.py. Their encoder reads the prompt, each token
//! seeing all the others, and their layers slide over 8 tokens, fewer than a
//! prompt and than an answer.

use std::path::PathBuf;

use attunellm_core::{
    Dtype, Event, Precision, Request, SamplingParams, Scheduler, SchedulerConfig, SeqChunk,
    load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{
    Architecture, KvLayout, LazyLlamaWeights, Llama, LlamaConfig, LlamaWeightSet, LlamaWeights,
};
use attunellm_quant::DequantRegistry;

const NAMES: [&str; 2] = ["t5gemma", "t5gemma2"];
const TOLERANCE: f32 = 2e-5;
const VOCAB: usize = 96;
const NEW: usize = 24;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn config(name: &str) -> LlamaConfig {
    let text = std::fs::read_to_string(fixture(&format!("tiny_{name}/config.json"))).unwrap();
    LlamaConfig::from_json(&text).unwrap()
}

fn file(name: &str) -> WeightFile {
    WeightFile::open(fixture(&format!("tiny_{name}/model.safetensors"))).unwrap()
}

/// Sequences of up to 64 tokens in pages of 8.
fn layout(n: usize, tokens: usize) -> KvLayout {
    KvLayout {
        max_tokens: tokens,
        ..KvLayout::for_batch(n, 64, 8)
    }
}

fn model(name: &str, layout: KvLayout) -> Llama<CpuBackend> {
    let (c, file, registry) = (config(name), file(name), DequantRegistry::with_defaults());
    let weights = LazyLlamaWeights::new(&file, &registry, &c);
    Llama::with_precision(
        CpuBackend,
        c.clone(),
        &weights,
        layout,
        Precision::default(),
    )
    .unwrap()
}

/// The prompts, and transformers' answers of `name` to them.
fn reference(name: &str) -> [Vec<Vec<u32>>; 2] {
    let text = std::fs::read_to_string(fixture("tiny_t5gemma_ref.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    ["prompts", name].map(|key| serde_json::from_value(json[key].clone()).unwrap())
}

fn made(what: &str) -> Vec<f32> {
    let file = WeightFile::open(fixture("tiny_t5gemma_ref.safetensors")).unwrap();
    load_f32(&file, &DequantRegistry::with_defaults(), what).unwrap()
}

fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let pairs = a.iter().zip(b);
    pairs.map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn request(id: usize, prompt: &[u32]) -> Request {
    Request {
        id,
        prompt: prompt.to_vec(),
        max_new: NEW,
        stop: Vec::new(),
        sampling: SamplingParams::default(),
        media: None,
    }
}

/// Every prompt's answer, asked for together.
fn answers(m: &mut Llama<CpuBackend>, prompts: &[Vec<u32>]) -> Vec<Vec<u32>> {
    let mut scheduler = Scheduler::new(SchedulerConfig::for_model(m));
    for (id, prompt) in prompts.iter().enumerate() {
        scheduler.submit(request(id, prompt)).unwrap();
    }
    let mut found = vec![Vec::new(); prompts.len()];
    while !scheduler.is_idle() {
        for event in scheduler.step(m).unwrap() {
            if let Event::Finished {
                id,
                tokens,
                preemptions,
                ..
            } = event
            {
                assert_eq!(*preemptions, 0, "a prompt is not read twice");
                found[*id] = tokens.clone();
            }
        }
    }
    found
}

#[test]
fn reads_both_configs() {
    let c = config("t5gemma");
    let source = c.source.as_deref().unwrap();
    assert_eq!(c.architecture, Architecture::Gemma2);
    assert_eq!((c.hidden_size, source.encoder.hidden_size), (48, 32));
    assert!(!source.merged && !c.both_ways && source.encoder.both_ways);
    assert_eq!((source.start, source.encoder.reach), (2, Some([8, 8])));
    assert_eq!((c.attn_softcap, c.final_softcap), (Some(5.0), Some(3.0)));
    let c = config("t5gemma2");
    let source = c.source.as_deref().unwrap();
    assert_eq!(c.architecture, Architecture::Gemma3);
    assert!(source.merged && source.encoder.both_ways && c.qk_norm);
    assert_eq!(source.encoder.reach, Some([3, 4]));
    assert_eq!((source.encoder.own_row, c.own_row), (Some(92), None));
    // An output layer of its own, and half a model.
    let text = std::fs::read_to_string(fixture("tiny_t5gemma/config.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    for (key, value) in [
        ("tie_word_embeddings", false.into()),
        ("encoder", serde_json::Value::Null),
    ] {
        let mut bad = json.clone();
        bad[key] = value;
        assert!(LlamaConfig::from_json(&bad.to_string()).is_err(), "{key}");
    }
}

#[test]
fn the_encoder_s_states_are_transformers() {
    for name in NAMES {
        let (c, file, registry) = (config(name), file(name), DequantRegistry::with_defaults());
        let weights = LazyLlamaWeights::new(&file, &registry, &c);
        let (part, encoder) = (
            weights.encoder().unwrap().unwrap(),
            c.source.unwrap().encoder,
        );
        let precision = Precision::default();
        let mut m =
            Llama::with_precision(CpuBackend, encoder, part.set(), layout(1, 64), precision)
                .unwrap();
        for (i, prompt) in reference(name)[0].iter().enumerate() {
            let pages: Vec<u32> = (0..8).collect();
            let chunk = SeqChunk {
                tokens: prompt,
                pos: 0,
                pages: &pages,
                near: None,
                slot: 0,
                media: None,
                prompt_len: 0,
                outs: 1,
            };
            let got = m.hidden_rows(&[chunk]).unwrap();
            let far = largest_difference(got, &made(&format!("{name}_states_{i}")));
            assert!(far < TOLERANCE, "{name}, prompt {i}: {far}");
        }
    }
}

#[test]
fn every_token_s_logits_are_transformers() {
    for name in NAMES {
        let [prompts, want] = reference(name);
        let mut worst = 0.0f32;
        for (i, (prompt, answer)) in prompts.iter().zip(&want).enumerate() {
            let mut m = model(name, layout(1, 64));
            let logits = made(&format!("{name}_logits_{i}"));
            // The prompt with the token the answer begins after, then a token
            // a step.
            let mut text = prompt.clone();
            text.push(2);
            let begun = text.len();
            text.extend(&answer[..NEW - 1]);
            let pages: Vec<u32> = (0..8).collect();
            for (k, want) in logits.chunks(VOCAB).enumerate() {
                let (from, to) = (if k == 0 { 0 } else { begun + k - 1 }, begun + k);
                let chunk = SeqChunk {
                    tokens: &text[from..to],
                    pos: from,
                    pages: &pages,
                    near: None,
                    slot: 0,
                    media: None,
                    prompt_len: begun,
                    outs: 1,
                };
                worst = worst.max(largest_difference(m.step_logits(&[chunk]).unwrap(), want));
            }
        }
        println!("{name}: logits off by {worst:.1e} at most");
        assert!(worst < TOLERANCE, "{name}: {worst}");
    }
}

#[test]
fn answers_are_transformers_token_for_token() {
    for name in NAMES {
        let [prompts, want] = reference(name);
        // Alone, side by side, one place for two and three, and with room for
        // one of them at a time.
        for (n, tokens, pages) in [(1, 64, 8), (3, 64, 24), (2, 40, 16), (3, 64, 9)] {
            let layout = KvLayout {
                pages,
                ..layout(n, tokens)
            };
            let found = answers(&mut model(name, layout), &prompts);
            assert_eq!(found, want, "{name}, {n} at once, {pages} pages");
        }
    }
}

#[test]
fn weights_in_memory_and_half_precision_answer_too() {
    for name in NAMES {
        let [prompts, want] = reference(name);
        let (c, file) = (config(name), file(name));
        let held = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
        let half = Precision::all(Dtype::F16);
        for precision in [Precision::default(), half] {
            let mut m =
                Llama::with_precision(CpuBackend, c.clone(), &held, layout(3, 64), precision)
                    .unwrap();
            if precision == half {
                // Rounded weights may change a close choice: the logits after
                // each prompt, then.
                for (i, prompt) in prompts.iter().enumerate() {
                    let text = [&prompt[..], &[2]].concat();
                    let pages: Vec<u32> = (0..8).collect();
                    let chunk = SeqChunk {
                        tokens: &text,
                        pos: 0,
                        pages: &pages,
                        near: None,
                        slot: 0,
                        media: None,
                        prompt_len: text.len(),
                        outs: 1,
                    };
                    let got = m.step_logits(&[chunk]).unwrap();
                    let want = &made(&format!("{name}_logits_{i}"))[..VOCAB];
                    let far = largest_difference(got, want);
                    assert!(far < 1e-2, "{name}, prompt {i}: {far}");
                }
            } else {
                assert_eq!(answers(&mut m, &prompts), want, "{name}");
            }
        }
        let codes = Precision {
            kv_cache: Dtype::I8,
            ..half
        };
        let refused = Llama::with_precision(CpuBackend, c, &held, layout(3, 64), codes);
        let error = refused.err().expect("an error").to_string();
        assert!(error.contains("encoder"), "{error}");
    }
}

/// A server lets an answer go on to the end of the context unless told
/// otherwise: the token it begins after must not be one too many.
#[test]
fn an_answer_may_fill_the_context() {
    for name in NAMES {
        let [prompts, want] = reference(name);
        let mut m = model(name, layout(1, 64));
        let c = SchedulerConfig::for_model(&m);
        assert_eq!(c.max_context, 63);
        let mut scheduler = Scheduler::new(c);
        let mut r = request(0, &prompts[1]);
        r.max_new = c.max_context - prompts[1].len();
        scheduler.submit(r.clone()).unwrap();
        let mut found = Vec::new();
        while !scheduler.is_idle() {
            for event in scheduler.step(&mut m).unwrap() {
                if let Event::Finished { tokens, .. } = event {
                    found = tokens.clone();
                }
            }
        }
        assert_eq!(found.len(), 63 - prompts[1].len());
        assert_eq!(found[..NEW], want[1], "{name}");
        r.max_new += 1;
        assert!(scheduler.submit(r).is_err());
    }
}

#[test]
fn a_prompt_is_read_whole_or_not_at_all() {
    for name in NAMES {
        let mut m = model(name, layout(1, 20));
        let mut scheduler = Scheduler::new(SchedulerConfig::for_model(&m));
        let long: Vec<u32> = (0..30).map(|i| i % 80 + 4).collect();
        let error = scheduler.submit(request(0, &long)).unwrap_err().to_string();
        assert!(error.contains("whole prompt"), "{error}");
        // Without its first token an answer has no place to begin.
        let pages = [0, 1];
        let chunk = |tokens, prompt_len| SeqChunk {
            tokens,
            pos: 0,
            pages: &pages,
            near: None,
            slot: 0,
            media: None,
            prompt_len,
            outs: 1,
        };
        assert!(m.step(&[chunk(&[5, 6, 7], 0)]).is_err());
        assert!(m.step(&[chunk(&[5, 6, 7], 9)]).is_err());
        assert!(m.step(&[chunk(&[5, 6, 2], 3)]).is_ok());
    }
}
