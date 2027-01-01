//! DiffusionGemma against Hugging Face transformers: the tiny random one of
//! make_diffusiongemma_fixtures.py, which writes blocks of 12 tokens, layers
//! with experts in them and a window of 64.

use std::path::PathBuf;
use std::sync::Arc;

use attunellm_core::{
    Event, Precision, Request, SamplingParams, Scheduler, SchedulerConfig, thought::ThoughtLimit,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Architecture, Diffusion, KvLayout, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn read(name: &str) -> String {
    std::fs::read_to_string(fixture(name)).unwrap()
}

fn config() -> LlamaConfig {
    let mut c = LlamaConfig::from_json(&read("tiny_diffusiongemma/config.json")).unwrap();
    let settings = read("tiny_diffusiongemma/generation_config.json");
    c.diffusion = (c.diffusion).map(|d| d.with_settings(&settings).unwrap());
    c
}

fn model(layout: KvLayout) -> Llama<CpuBackend> {
    let c = config();
    let file = WeightFile::open(fixture("tiny_diffusiongemma/model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    Llama::with_precision(CpuBackend, c, &weights, layout, Precision::default()).unwrap()
}

/// The prompts, and transformers' answers up to the token that ends them.
fn reference() -> [Vec<Vec<u32>>; 2] {
    let json: serde_json::Value =
        serde_json::from_str(&read("tiny_diffusiongemma_ref.json")).unwrap();
    let [prompts, mut answers] = ["prompts", "answers"]
        .map(|key| -> Vec<Vec<u32>> { serde_json::from_value(json[key].clone()).unwrap() });
    for a in &mut answers {
        if let Some(end) = a.iter().position(|&t| t == 1) {
            a.truncate(end + 1);
        }
    }
    [prompts, answers]
}

fn request(id: usize, prompt: &[u32], max_new: usize) -> Request {
    Request {
        id,
        prompt: prompt.to_vec(),
        max_new,
        stop: vec![1],
        sampling: SamplingParams {
            seed: 100 + id as u64,
            ..SamplingParams::default()
        },
        media: None,
    }
}

#[test]
fn reads_its_config() {
    let c = config();
    assert_eq!(c.architecture, Architecture::Gemma4);
    let d = c.diffusion.unwrap();
    assert_eq!((d.block, d.steps, d.stable), (12, 12, 1));
    assert_eq!((d.entropy_bound, d.temperatures), (30.0, [0.05, 0.3]));
    assert!(c.global_values_are_keys && !c.both_ways && c.moe.is_some());
    // The published one's numbers are those it has by itself.
    let text = r#"{"confidence_threshold": 0.005, "max_denoising_steps": 48, "t_max": 0.8,
        "t_min": 0.4, "stability_threshold": 1, "sampler_config":
        {"_cls_name": "EntropyBoundSamplerConfig", "entropy_bound": 0.1}}"#;
    let usual = Diffusion::usual(256);
    assert_eq!(usual.with_settings(text).unwrap(), usual);
    assert_eq!(usual.with_settings("{}").unwrap(), usual);
    for bad in [
        r#"{"max_denoising_steps": 0}"#,
        r#"{"t_min": -1.0}"#,
        r#"{"sampler_config": {"_cls_name": "AnotherSamplerConfig"}}"#,
    ] {
        assert!(usual.with_settings(bad).is_err(), "{bad}");
    }
}

/// `n` chats of up to 128 tokens in pages of 8, `tokens` in a step.
fn layout(n: usize, tokens: usize) -> KvLayout {
    KvLayout {
        max_tokens: tokens,
        ..KvLayout::for_batch(n, 128, 8)
    }
}

/// Every request's answer, the steps they took, and how often one had to go
/// for another.
fn run(
    m: &mut Llama<CpuBackend>,
    c: SchedulerConfig,
    all: Vec<Request>,
) -> (Vec<Vec<u32>>, usize, usize) {
    let mut answers = vec![Vec::new(); all.len()];
    let mut scheduler = Scheduler::new(c);
    for r in all {
        scheduler.submit(r).unwrap();
    }
    let (mut steps, mut gone) = (0, 0);
    while !scheduler.is_idle() {
        steps += 1;
        for event in scheduler.step(m).unwrap() {
            if let Event::Finished {
                id,
                tokens,
                preemptions,
                ..
            } = event
            {
                answers[*id] = tokens.clone();
                gone += preemptions;
            }
        }
    }
    (answers, steps, gone)
}

#[test]
fn answers_are_transformers_token_for_token() {
    let [prompts, answers] = reference();
    for (i, prompt) in prompts.iter().enumerate() {
        // Alone, in steps of one block or more.
        for tokens in [12, 40] {
            let mut m = model(layout(1, tokens));
            let c = SchedulerConfig::for_model(&m);
            let mut r = request(i, prompt, 24);
            r.id = 0;
            let (found, steps, _) = run(&mut m, c, vec![r]);
            assert_eq!(found[0], answers[i], "prompt {i}, steps of {tokens}");
            // The prompt and a block; that one's tokens and another block; and
            // what is left of it.
            if tokens == 40 {
                assert!(steps <= prompt.len().div_ceil(40) + 2, "{steps} steps");
            }
        }
    }
}

/// The three prompts at once: each answer as if alone.
fn together(m: &mut Llama<CpuBackend>, c: SchedulerConfig, why: &str) -> usize {
    let [prompts, answers] = reference();
    let all = prompts.iter().enumerate();
    let all = all.map(|(i, p)| request(i, p, 24)).collect();
    let (found, _, gone) = run(m, c, all);
    for (i, want) in answers.iter().enumerate() {
        assert_eq!(&found[i], want, "{why}, prompt {i}");
    }
    gone
}

#[test]
fn chats_side_by_side_do_not_disturb_each_other() {
    // In passes of one block, two and three; each in turn when there is less
    // room for the tokens that are known.
    for tokens in [12, 30, 64] {
        let mut m = model(layout(3, tokens));
        let c = SchedulerConfig::for_model(&m);
        together(&mut m, c, &format!("steps of {tokens}"));
        // And again, from what the prefix cache has.
        together(&mut m, c, &format!("steps of {tokens}, again"));
    }
    // With so few pages that one has to go and come back: to the block it had
    // begun, not to another.
    let mut m = model(KvLayout {
        pages: 16,
        ..layout(3, 40)
    });
    let c = SchedulerConfig::for_model(&m);
    assert_eq!(c.total_pages, 16, "the spare pages are the model's own");
    let c = SchedulerConfig {
        room_to_grow: 0,
        ..c
    };
    assert!(together(&mut m, c, "few pages") > 0);
}

#[test]
fn layers_with_a_window_have_pages_of_their_own() {
    let mut m = model(KvLayout {
        near_pages: Some(48),
        ..layout(3, 40)
    });
    let c = SchedulerConfig::for_model(&m);
    let near = c.near.expect("near pages");
    assert!((32..48).contains(&near.pages), "{near:?}");
    together(&mut m, c, "near pages");
}

#[test]
fn drawn_tokens_follow_their_seed() {
    let [prompts, answers] = reference();
    let of = |seed: u64, i: usize| Request {
        sampling: SamplingParams {
            seed,
            temperature: 1.0,
            ..SamplingParams::default()
        },
        ..request(i, &prompts[1], 24)
    };
    let mut m = model(layout(3, 40));
    let c = SchedulerConfig::for_model(&m);
    let (found, ..) = run(&mut m, c, vec![of(1, 0), of(1, 1), of(2, 2)]);
    assert_eq!(found[0], found[1]);
    assert_ne!(found[0], found[2]);
    assert_ne!(found[0], answers[1]);
}

/// A thought that is cut short ends in the middle of a block, whose rest goes:
/// what follows is as if the text had always been so.
#[test]
fn a_thought_that_ends_early_begins_another_block() {
    let [prompts, answers] = reference();
    let mut r = request(0, &prompts[0], 20);
    r.sampling.thought = Some(Arc::new(ThoughtLimit {
        most: 5,
        open: 91,
        close: 94,
        inside: true,
        end: vec![60, 94],
    }));
    let mut m = model(layout(1, 40));
    let c = SchedulerConfig::for_model(&m);
    let (found, ..) = run(&mut m, c, vec![r]);
    let start = [&answers[0][..5], &[60, 94]].concat();
    assert_eq!(found[0][..7], start);
    let after = request(0, &[&prompts[0][..], &start].concat(), 13);
    let (rest, ..) = run(&mut m, c, vec![after]);
    assert_eq!(found[0][7..], rest[0]);
}

#[test]
fn what_a_block_cannot_have_is_refused() {
    let m = model(layout(1, 40));
    let mut scheduler = Scheduler::new(SchedulerConfig::for_model(&m));
    let mut r = request(0, &[2, 5], 4);
    r.sampling.logprobs = Some(1);
    let error = scheduler.submit(r).unwrap_err().to_string();
    assert!(error.contains("blocks"), "{error}");
    // A step must hold a block.
    let c = config();
    let file = WeightFile::open(fixture("tiny_diffusiongemma/model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    let small = Llama::with_precision(CpuBackend, c, &weights, layout(1, 11), Precision::default());
    let error = small.err().expect("an error").to_string();
    assert!(error.contains("read whole"), "{error}");
}
