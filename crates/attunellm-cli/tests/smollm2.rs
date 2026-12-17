//! The real model against Hugging Face transformers, token for token.
//!
//! `tests/fixtures/smollm2_ref.json` holds the prompt ids and 32 greedy
//! tokens that transformers produced for SmolLM2-135M in float32 (see
//! attunellm-model's make_fixtures.py). Run with a downloaded model folder:
//! `ATTUNELLM_MODEL_DIR=/path/to/SmolLM2-135M cargo test --release -p attunellm-cli -- --ignored`
//! On a GPU, add `--features cuda` to run the CUDA test too.

use attunellm_cli::{Device, Engine};

#[test]
#[ignore = "needs SmolLM2-135M in ATTUNELLM_MODEL_DIR"]
fn smollm2_greedy_matches_transformers() {
    check(Device::Cpu);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs SmolLM2-135M in ATTUNELLM_MODEL_DIR and a CUDA GPU"]
fn smollm2_on_cuda_matches_transformers() {
    check(Device::Cuda);
}

fn check(device: Device) {
    let dir = std::env::var("ATTUNELLM_MODEL_DIR").expect("set ATTUNELLM_MODEL_DIR");
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/smollm2_ref.json")).unwrap();
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    };
    let mut engine = Engine::open(&dir, 2048, device).unwrap();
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
