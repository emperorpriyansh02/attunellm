//! The real model against Hugging Face transformers, token for token.
//!
//! `tests/fixtures/smollm2_ref.json` holds the prompt ids and 32 greedy
//! tokens that transformers produced for SmolLM2-135M in float32 (see
//! attunellm-model's make_fixtures.py). Run with a downloaded model folder:
//! `ATTUNELLM_MODEL_DIR=/path/to/SmolLM2-135M cargo test --release -p attunellm-cli -- --ignored`
//! On a GPU, add `--features cuda` to run the CUDA test too.
//!
//! The exact tests store the model in f32, as transformers ran it. The f16
//! test checks what auto precision chooses on a GPU, and how close it stays.

use attunellm_cli::{Device, Engine, GenOptions, Limits, PrecisionChoice};
use attunellm_core::{Dtype, Precision};

/// Exactly what transformers ran.
const F32: PrecisionChoice = PrecisionChoice::Fixed(Precision {
    weights: Dtype::F32,
    kv_cache: Dtype::F32,
});

#[test]
#[ignore = "needs SmolLM2-135M in ATTUNELLM_MODEL_DIR"]
fn smollm2_greedy_matches_transformers() {
    check(Device::Cpu);
}

#[test]
#[ignore = "needs SmolLM2-135M in ATTUNELLM_MODEL_DIR"]
fn smollm2_batched_matches_transformers() {
    check_batch(Device::Cpu);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs SmolLM2-135M in ATTUNELLM_MODEL_DIR and a CUDA GPU"]
fn smollm2_on_cuda_matches_transformers() {
    check(Device::Cuda);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs SmolLM2-135M in ATTUNELLM_MODEL_DIR and a CUDA GPU"]
fn smollm2_batched_on_cuda_matches_transformers() {
    check_batch(Device::Cuda);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs SmolLM2-135M in ATTUNELLM_MODEL_DIR and a CUDA GPU"]
fn smollm2_auto_precision_on_cuda_is_a_checked_f16() {
    let reference = reference();
    let mut engine = Engine::open(model_dir(), Limits::default(), Device::Cuda).unwrap();
    let check = *engine.precision_check().expect("auto checks f16 on a GPU");
    println!(
        "f16 vs f32: {:.1}% of {} positions agree, worst logit {:.3}% off",
        check.agreement() * 100.0,
        check.positions,
        check.worst_relative * 100.0
    );
    assert!(check.passes());
    assert_eq!(engine.precision(), Precision::all(Dtype::F16));
    assert!(engine.graphs_enabled());
    // Free generation: a near tie can flip a token and everything after it,
    // so this counts the tokens before the first difference.
    let (mut same, mut total) = (0, 0);
    for item in reference["items"].as_array().unwrap() {
        let prompt = item["prompt"].as_str().unwrap();
        let expected = ids(&item["generated_ids"]);
        let c = engine.complete(prompt, 32).unwrap();
        let prefix = c
            .ids
            .iter()
            .zip(&expected)
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "{prompt:?} -> {:?}: {prefix} of {} tokens as transformers",
            c.text,
            expected.len()
        );
        assert!(prefix > 0, "the first token differs for {prompt:?}");
        same += prefix;
        total += expected.len();
    }
    println!("f16: {same} of {total} tokens before the first difference");
}

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn reference() -> serde_json::Value {
    serde_json::from_str(include_str!("fixtures/smollm2_ref.json")).unwrap()
}

fn model_dir() -> String {
    std::env::var("ATTUNELLM_MODEL_DIR").expect("set ATTUNELLM_MODEL_DIR")
}

/// Every reference prompt at once, three times over, at most four in a step,
/// in chunks, with too few KV pages: the batch fills, shrinks, refills,
/// preempts and reuses cached prefix pages, and every request must still get
/// exactly transformers' tokens.
fn check_batch(device: Device) {
    let reference = reference();
    let items = reference["items"].as_array().unwrap();
    let prompts: Vec<String> = (0..3)
        .flat_map(|_| {
            items
                .iter()
                .map(|i| i["prompt"].as_str().unwrap().to_string())
        })
        .collect();
    // Steps of 8 tokens, so the 11-token prompt is read in chunks; 24 pages
    // of 4 tokens, while 4 requests of up to 43 tokens need 44, so some are
    // preempted and computed again.
    let limits = Limits {
        max_context: 64,
        max_batch: 4,
        max_tokens: 8,
        page_size: 4,
        kv_pages: Some(24),
        precision: F32,
        ..Limits::default()
    };
    let mut engine = Engine::open(model_dir(), limits, device).unwrap();
    let options = GenOptions {
        max_new: 32,
        ..GenOptions::default()
    };
    let done = engine.complete_batch(&prompts, &options).unwrap();
    println!(
        "{} requests: {:.1} tokens/s on {}, {} preemptions, {} of {} prompt tokens from the cache",
        prompts.len(),
        done.report.tokens_per_second,
        engine.device(),
        done.report.preemptions,
        done.report.cached_tokens,
        done.report.prompt_tokens
    );
    assert!(done.report.preemptions > 0);
    // Each prompt comes 3 times; with pages of 4, the repeats reuse cached pages.
    assert!(done.report.cached_tokens > 0);
    for (n, c) in done.completions.iter().enumerate() {
        let item = &items[n % items.len()];
        assert_eq!(c.ids, ids(&item["generated_ids"]), "request {n}");
    }
}

fn check(device: Device) {
    let reference = reference();
    let limits = Limits {
        precision: F32,
        ..Limits::default()
    };
    let mut engine = Engine::open(model_dir(), limits, device).unwrap();
    for item in reference["items"].as_array().unwrap() {
        let prompt = item["prompt"].as_str().unwrap();
        let c = engine.complete(prompt, 32).unwrap();
        println!(
            "{prompt:?} -> {:?} ({:.1} tokens/s on {})",
            c.text,
            c.ids.len() as f64 / c.seconds,
            engine.device()
        );
        assert_eq!(
            c.prompt_ids,
            ids(&item["prompt_ids"]),
            "prompt ids for {prompt:?}"
        );
        assert_eq!(
            c.ids,
            ids(&item["generated_ids"]),
            "generated ids for {prompt:?}"
        );
    }
}
