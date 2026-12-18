//! The real model against Hugging Face transformers, token for token.
//!
//! `tests/fixtures/smollm2_ref.json` holds the prompt ids and 32 greedy
//! tokens that transformers produced for SmolLM2-135M in float32 (see
//! attunellm-model's make_fixtures.py). Run with a downloaded model folder:
//! `ATTUNELLM_MODEL_DIR=/path/to/SmolLM2-135M cargo test --release -p attunellm-cli -- --ignored`
//! On a GPU, add `--features cuda` to run the CUDA test too.

use attunellm_cli::{Device, Engine, Limits};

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

/// Every reference prompt at once, three times over, at most four in a step:
/// the batch fills, shrinks and refills, and every request must still get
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
    let limits = Limits {
        max_context: 256,
        max_batch: 4,
        page_size: 16,
    };
    let mut engine = Engine::open(model_dir(), limits, device).unwrap();
    let done = engine.complete_batch(&prompts, 32, false).unwrap();
    println!(
        "{} requests: {:.1} tokens/s on {}",
        prompts.len(),
        done.tokens() as f64 / done.seconds,
        engine.device()
    );
    for (n, c) in done.completions.iter().enumerate() {
        let item = &items[n % items.len()];
        assert_eq!(c.ids, ids(&item["generated_ids"]), "request {n}");
    }
}

fn check(device: Device) {
    let reference = reference();
    let mut engine = Engine::open(model_dir(), Limits::default(), device).unwrap();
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
