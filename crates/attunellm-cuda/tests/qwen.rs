//! The tiny Qwen2 and Qwen3 models on the GPU against transformers and the
//! CPU, with the fixtures of attunellm-model's tests (see its
//! make_qwen_fixtures.py).
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use attunellm_core::{
    AttentionKernel, AttentionPlan, Backend, Dtype, Precision, generate, generate_batch, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_cuda::CudaBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;

/// f16 on the GPU against f16 on the CPU. Both store the same halves and sum
/// in f32, but in a different order: a key or value the GPU computes a few
/// f32 ulps away can land on the other side of a half rounding boundary and
/// be stored one half ulp (about 1e-3 relative) apart, which then moves the
/// logits by up to about 1e-4 of their size (Qwen2 on a T4: 1.9e-4 with
/// logits up to 8.3). A real bug moves them by about 1.
const F16_TOLERANCE: f32 = 1e-3;
const MODELS: [&str; 2] = ["qwen2", "qwen3"];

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

fn tiny<B: Backend>(backend: B, name: &str, layout: KvLayout, precision: Precision) -> Llama<B> {
    let config = LlamaConfig::from_json(
        &std::fs::read_to_string(fixture(&format!("tiny_{name}/config.json"))).unwrap(),
    )
    .unwrap();
    let file = WeightFile::open(fixture(&format!("tiny_{name}/model.safetensors"))).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    Llama::with_precision(backend, config, &weights, layout, precision).unwrap()
}

fn gpu() -> CudaBackend {
    CudaBackend::new().expect("a CUDA GPU")
}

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
#[ignore = "needs a CUDA GPU"]
fn qwen_logits_and_tokens_on_the_gpu_match_transformers() {
    for name in MODELS {
        let (input, greedy, logits) = reference(name);
        let mut model = tiny(
            gpu(),
            name,
            KvLayout::for_batch(1, 64, 4),
            Precision::default(),
        );
        for (pos, &token) in input.iter().enumerate() {
            let diff = max_difference(
                model.forward(token, pos).unwrap(),
                &logits[pos * 96..(pos + 1) * 96],
            );
            assert!(
                diff < TOLERANCE,
                "{name}, position {pos}: largest difference {diff}"
            );
        }
        let mut model = tiny(
            gpu(),
            name,
            KvLayout::for_batch(1, 64, 4),
            Precision::default(),
        );
        assert_eq!(
            generate(&mut model, &input, 16, &[]).unwrap(),
            greedy,
            "{name}"
        );
        println!("{name}: transformers' logits and tokens on the GPU");
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn every_attention_kernel_gives_the_cpu_tokens_for_qwen() {
    let prompts: Vec<Vec<u32>> = (0..7u32)
        .map(|i| (0..(i % 4 + 2)).map(|j| (i * 13 + j * 5) % 96).collect())
        .collect();
    for name in MODELS {
        let mut cpu = tiny(
            CpuBackend,
            name,
            KvLayout::for_batch(3, 32, 4),
            Precision::default(),
        );
        let expected = generate_batch(&mut cpu, &prompts, 10, &[]).unwrap();
        for kernel in AttentionKernel::ALL {
            let mut model = tiny(
                gpu(),
                name,
                KvLayout::for_batch(3, 32, 4),
                Precision::default(),
            );
            model.set_attention_plan(AttentionPlan::only(kernel));
            let got = generate_batch(&mut model, &prompts, 10, &[]).unwrap();
            assert_eq!(got, expected, "{name}, {kernel:?}");
        }
        println!("{name}: every kernel gives the CPU's tokens");
    }
}

/// The int8 and int4 caches on the GPU against the CPU's: a value a few ulps
/// from the middle of two codes may round the other way, a step of 1/127 in
/// one value of a head (its keys; the int4 values are the same on both).
#[test]
#[ignore = "needs a CUDA GPU"]
fn qwen_with_an_int8_or_int4_cache_matches_the_cpu() {
    for kv_cache in [Dtype::I8, Dtype::I4] {
        let precision = Precision {
            weights: Dtype::F32,
            kv_cache,
        };
        let name = "qwen3"; // heads of 64
        let (input, _, _) = reference(name);
        let mut on_cpu = tiny(CpuBackend, name, KvLayout::for_batch(1, 64, 4), precision);
        let expected: Vec<Vec<f32>> = (input.iter().enumerate())
            .map(|(pos, &token)| on_cpu.forward(token, pos).unwrap().to_vec())
            .collect();
        for kernel in AttentionKernel::ALL {
            let mut on_gpu = tiny(gpu(), name, KvLayout::for_batch(1, 64, 4), precision);
            on_gpu.set_attention_plan(AttentionPlan::only(kernel));
            for (pos, &token) in input.iter().enumerate() {
                let diff = max_difference(on_gpu.forward(token, pos).unwrap(), &expected[pos]);
                assert!(
                    diff < 1e-2,
                    "{kv_cache:?}, {kernel:?}, position {pos}: {diff}"
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn qwen_f16_on_the_gpu_matches_f16_on_the_cpu() {
    let half = Precision::all(Dtype::F16);
    for name in MODELS {
        let (input, _, _) = reference(name);
        let mut on_gpu = tiny(gpu(), name, KvLayout::for_batch(1, 64, 4), half);
        let mut on_cpu = tiny(CpuBackend, name, KvLayout::for_batch(1, 64, 4), half);
        for (pos, &token) in input.iter().enumerate() {
            let expected = on_cpu.forward(token, pos).unwrap().to_vec();
            let diff = max_difference(on_gpu.forward(token, pos).unwrap(), &expected);
            assert!(
                diff < F16_TOLERANCE,
                "{name}, position {pos}: largest difference {diff}"
            );
        }
    }
}
