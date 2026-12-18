//! The tiny Llama on the GPU against Hugging Face transformers, with the same
//! fixtures and tolerance as the CPU test in attunellm-model, one sequence at
//! a time and in batches.
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use attunellm_core::{SeqStep, generate, generate_batch, load_f32};
use attunellm_cpu::CpuBackend;
use attunellm_cuda::CudaBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig};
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

fn tiny<B: attunellm_core::Backend>(backend: B, layout: KvLayout) -> Llama<B> {
    let config = LlamaConfig::from_json(
        &std::fs::read_to_string(fixture("tiny_llama/config.json")).unwrap(),
    )
    .unwrap();
    let file = WeightFile::open(fixture("tiny_llama/model.safetensors")).unwrap();
    Llama::load(
        backend,
        &file,
        &DequantRegistry::with_defaults(),
        config,
        layout,
    )
    .unwrap()
}

fn gpu(layout: KvLayout) -> Llama<CudaBackend> {
    tiny(CudaBackend::new().expect("a CUDA GPU"), layout)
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

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn logits_on_the_gpu_match_transformers() {
    let (input_ids, _, logits) = reference();
    let mut model = gpu(KvLayout::for_batch(1, 64, 4));
    for (pos, &token) in input_ids.iter().enumerate() {
        let got = model.forward(token, pos).unwrap();
        let diff = max_difference(got, &logits[pos * 96..(pos + 1) * 96]);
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
    let mut model = gpu(KvLayout::for_batch(1, 64, 4));
    assert_eq!(generate(&mut model, &input_ids, 16, &[]).unwrap(), greedy);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_batch_on_the_gpu_matches_the_cpu() {
    // Three sequences of different lengths on scattered pages, so the batch
    // shrinks as the short ones end; cuBLAS runs while two or more are left.
    let prompts: [&[u32]; 3] = [
        &[1, 5, 9, 13, 17, 21, 25, 29, 33, 37],
        &[2, 4, 6],
        &[90, 80, 70, 60, 50, 40],
    ];
    let pages: [&[u32]; 3] = [&[7, 2, 11], &[0], &[5, 9]];
    let layout = KvLayout {
        page_size: 4,
        pages: 12,
        max_batch: 3,
        max_context: 64,
    };
    let mut on_gpu = gpu(layout);
    let mut on_cpu = tiny(CpuBackend, layout);
    for pos in 0..10 {
        let batch: Vec<SeqStep> = (0..3)
            .filter(|&s| pos < prompts[s].len())
            .map(|s| SeqStep {
                token: prompts[s][pos],
                pos,
                pages: pages[s],
            })
            .collect();
        let expected = on_cpu.step_logits(&batch).unwrap().to_vec();
        let diff = max_difference(on_gpu.step_logits(&batch).unwrap(), &expected);
        assert!(
            diff < TOLERANCE,
            "position {pos}: largest difference {diff}"
        );
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn batched_generation_on_the_gpu_matches_the_cpu() {
    let prompts: Vec<Vec<u32>> = (0..9u32)
        .map(|i| (0..(i % 4 + 1)).map(|j| (i * 7 + j * 3) % 96).collect())
        .collect();
    let mut on_cpu = tiny(CpuBackend, KvLayout::for_batch(4, 32, 4));
    let expected = generate_batch(&mut on_cpu, &prompts, 12, &[]).unwrap();
    let mut on_gpu = gpu(KvLayout::for_batch(4, 32, 4));
    assert_eq!(
        generate_batch(&mut on_gpu, &prompts, 12, &[]).unwrap(),
        expected
    );
}
