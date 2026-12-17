//! The tiny Llama on the GPU against Hugging Face transformers, with the same
//! fixtures and tolerance as the CPU test in attunellm-model.
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use attunellm_core::{generate, load_f32};
use attunellm_cuda::CudaBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Llama, LlamaConfig};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;

fn fixture(name: &str) -> PathBuf {
    [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "attunellm-model",
        "tests",
        "fixtures",
        name,
    ]
    .iter()
    .collect()
}

fn tiny() -> Llama<CudaBackend> {
    let config = LlamaConfig::from_json(
        &std::fs::read_to_string(fixture("tiny_llama/config.json")).unwrap(),
    )
    .unwrap();
    let file = WeightFile::open(fixture("tiny_llama/model.safetensors")).unwrap();
    let backend = CudaBackend::new().expect("a CUDA GPU");
    Llama::load(
        backend,
        &file,
        &DequantRegistry::with_defaults(),
        config,
        64,
    )
    .unwrap()
}

fn reference() -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_llama_ref.json")).unwrap())
            .unwrap();
    let ids = |key: &str| -> Vec<u32> {
        json[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect()
    };
    let file = WeightFile::open(fixture("tiny_llama_ref.safetensors")).unwrap();
    let logits = load_f32(&file, &DequantRegistry::with_defaults(), "logits").unwrap();
    (ids("input_ids"), ids("greedy_16"), logits)
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn logits_on_the_gpu_match_transformers() {
    let (input_ids, _, logits) = reference();
    let mut model = tiny();
    for (pos, &token) in input_ids.iter().enumerate() {
        let got = model.forward(token, pos).unwrap();
        let expected = &logits[pos * 96..(pos + 1) * 96];
        let diff = got
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            diff < TOLERANCE,
            "position {pos}: largest difference {diff}"
        );
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn greedy_generation_on_the_gpu_matches_transformers() {
    let (input_ids, greedy, _) = reference();
    let mut model = tiny();
    assert_eq!(generate(&mut model, &input_ids, 16, &[]).unwrap(), greedy);
}
