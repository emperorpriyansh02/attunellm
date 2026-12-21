//! The Qwen variants of the forward pass against Hugging Face transformers.
//!
//! `tests/fixtures/tiny_qwen2/` is a 2-layer random Qwen2 (biases on q, k
//! and v; an untied output layer) and `tiny_qwen3/` a 2-layer random Qwen3
//! (QK-norm, head_dim 64 apart from hidden_size / heads), both saved by
//! transformers with their logits and greedy tokens for a fixed input
//! (`tests/fixtures/make_qwen_fixtures.py`). AttuneLLM must reproduce them.

use std::path::PathBuf;

use attunellm_core::{
    AttentionKernel, AttentionPlan, Dtype, Precision, generate, generate_batch, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Architecture, KvLayout, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;
const MODELS: [&str; 2] = ["qwen2", "qwen3"];

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn config(name: &str) -> LlamaConfig {
    LlamaConfig::from_json(
        &std::fs::read_to_string(fixture(&format!("tiny_{name}/config.json"))).unwrap(),
    )
    .unwrap()
}

fn tiny(name: &str, layout: KvLayout, precision: Precision) -> Llama<CpuBackend> {
    let config = config(name);
    let file = WeightFile::open(fixture(&format!("tiny_{name}/model.safetensors"))).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    Llama::with_precision(CpuBackend, config, &weights, layout, precision).unwrap()
}

/// (input ids, 16 greedy tokens, logits [8 × 96]) from transformers.
fn reference(name: &str) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("tiny_{name}_ref.json"))).unwrap(),
    )
    .unwrap();
    let ids = |key: &str| -> Vec<u32> {
        json[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect()
    };
    let file = WeightFile::open(fixture(&format!("tiny_{name}_ref.safetensors"))).unwrap();
    let logits = load_f32(&file, &DequantRegistry::with_defaults(), "logits").unwrap();
    (ids("input_ids"), ids("greedy_16"), logits)
}

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn the_fixtures_are_the_variants_they_claim() {
    let q2 = config("qwen2");
    assert_eq!(q2.architecture, Architecture::Qwen2);
    assert!(q2.attention_bias && !q2.qk_norm && !q2.tie_word_embeddings);
    let q3 = config("qwen3");
    assert_eq!(q3.architecture, Architecture::Qwen3);
    assert!(q3.qk_norm && !q3.attention_bias);
    assert_ne!(q3.head_dim, q3.hidden_size / q3.n_heads);
}

#[test]
fn logits_match_transformers_at_every_position() {
    for name in MODELS {
        let (input, _, logits) = reference(name);
        let mut model = tiny(name, KvLayout::for_batch(1, 64, 4), Precision::default());
        for (pos, &token) in input.iter().enumerate() {
            let got = model.forward(token, pos).unwrap();
            let diff = max_difference(got, &logits[pos * 96..(pos + 1) * 96]);
            assert!(
                diff < TOLERANCE,
                "{name}, position {pos}: largest difference {diff}"
            );
        }
    }
}

#[test]
fn greedy_generation_matches_transformers() {
    for name in MODELS {
        let (input, greedy, _) = reference(name);
        let mut model = tiny(name, KvLayout::for_batch(1, 64, 4), Precision::default());
        assert_eq!(
            generate(&mut model, &input, 16, &[]).unwrap(),
            greedy,
            "{name}"
        );
    }
}

#[test]
fn batches_prompt_chunks_and_every_attention_plan_give_the_same_tokens() {
    let prompts: Vec<Vec<u32>> = vec![
        vec![1, 5, 9, 13, 17, 21],
        vec![2, 4],
        vec![90],
        vec![7, 7, 7],
    ];
    for name in MODELS {
        let mut one = tiny(name, KvLayout::for_batch(1, 32, 4), Precision::default());
        let expected: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| generate(&mut one, p, 8, &[]).unwrap())
            .collect();
        for kernel in AttentionKernel::ALL {
            let mut batched = tiny(name, KvLayout::for_batch(3, 32, 4), Precision::default());
            batched.set_attention_plan(AttentionPlan::only(kernel));
            let got = generate_batch(&mut batched, &prompts, 8, &[]).unwrap();
            assert_eq!(got, expected, "{name}, {kernel:?}");
        }
    }
}

#[test]
fn f16_storage_stays_close_to_transformers() {
    for name in MODELS {
        let (input, _, logits) = reference(name);
        let mut model = tiny(
            name,
            KvLayout::for_batch(1, 64, 4),
            Precision::all(Dtype::F16),
        );
        for (pos, &token) in input.iter().enumerate() {
            let got = model.forward(token, pos).unwrap();
            let diff = max_difference(got, &logits[pos * 96..(pos + 1) * 96]);
            assert!(
                diff < 5e-2,
                "{name}, position {pos}: largest difference {diff}"
            );
        }
    }
}
