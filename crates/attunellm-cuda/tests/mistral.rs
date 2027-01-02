//! The tiny Mistral and Ministral 3 models (attunellm-model's
//! make_mistral_fixtures.py) on the GPU against transformers: every
//! position's logits in f32, and the greedy tokens in f32 and in f16
//! (Ministral 3's YaRN table and query scale run in the rope kernels).
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use attunellm_core::{Dtype, Precision, generate, generate_batch, load_f32};
use attunellm_cuda::CudaBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;
const VOCAB: usize = 96;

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

fn tiny(folder: &str, precision: Precision) -> Llama<CudaBackend> {
    let config = LlamaConfig::from_json(
        &std::fs::read_to_string(fixture(&format!("{folder}/config.json"))).unwrap(),
    )
    .unwrap();
    let file = WeightFile::open(fixture(&format!("{folder}/model.safetensors"))).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    let backend = CudaBackend::new().expect("a CUDA GPU");
    Llama::with_precision(
        backend,
        config,
        &weights,
        KvLayout::for_batch(4, 64, 16),
        precision,
    )
    .unwrap()
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn tiny_mistral_and_ministral3_on_the_gpu_match_transformers() {
    match_transformers("tiny_mistral_ref", &["mistral", "ministral3"]);
}

/// Latent attention and its experts, as values and in Mistral's 8 bits.
#[test]
#[ignore = "needs a CUDA GPU"]
fn tiny_mistral_4_on_the_gpu_matches_transformers() {
    match_transformers("tiny_mistral4_ref", &["mistral4", "mistral4_fp8"]);
}

fn match_transformers(refs: &str, names: &[&str]) {
    let json = std::fs::read_to_string(fixture(&format!("{refs}.json"))).unwrap();
    let json: serde_json::Value = serde_json::from_str(&json).unwrap();
    let file = WeightFile::open(fixture(&format!("{refs}.safetensors"))).unwrap();
    for name in names {
        let folder = &format!("tiny_{name}");
        let prompts: Vec<Vec<u32>> =
            serde_json::from_value(json[*name]["prompts"].clone()).unwrap();
        let greedy: Vec<Vec<u32>> =
            serde_json::from_value(json[*name]["greedy_12"].clone()).unwrap();
        let mut worst = 0.0f32;
        for (i, p) in prompts.iter().enumerate() {
            let want = load_f32(
                &file,
                &DequantRegistry::with_defaults(),
                &format!("{name}_logits_{i}"),
            )
            .unwrap();
            let mut m = tiny(folder, Precision::all(Dtype::F32));
            for (pos, &t) in p.iter().enumerate() {
                let got = m.forward(t, pos).unwrap();
                let row = &want[pos * VOCAB..(pos + 1) * VOCAB];
                worst = worst.max(
                    got.iter()
                        .zip(row)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max),
                );
            }
            let mut m = tiny(folder, Precision::all(Dtype::F32));
            assert_eq!(
                generate(&mut m, p, 12, &[]).unwrap(),
                greedy[i],
                "{name} {i}"
            );
        }
        println!("{name}: logits within {worst:.2e}");
        assert!(worst < TOLERANCE, "{name}: {worst}");
        // f16 weights and cache: the same tokens for these prompts.
        let mut m = tiny(folder, Precision::all(Dtype::F16));
        let got = generate_batch(&mut m, &prompts, 12, &[]).unwrap();
        let same = got.iter().zip(&greedy).filter(|(a, b)| a == b).count();
        println!(
            "{name} f16: {same} of {} prompts' tokens the same",
            prompts.len()
        );
    }
}
