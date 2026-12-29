//! Gemma 3 against Hugging Face transformers: the tiny random model of
//! make_gemma3_fixtures.py (5 sliding-window layers and 1 global, a window
//! of 64) on the CPU in f32, every sequence inside the window.

use std::path::PathBuf;

use attunellm_core::{Dtype, Precision, SeqChunk, generate_batch, load_f32};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Architecture, KvLayout, Llama, LlamaConfig, LlamaWeights, MlpActivation};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;
const VOCAB: usize = 96;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn config() -> LlamaConfig {
    LlamaConfig::from_json(
        &std::fs::read_to_string(fixture("tiny_gemma3").join("config.json")).unwrap(),
    )
    .unwrap()
}

fn model() -> Llama<CpuBackend> {
    let c = config();
    let file = WeightFile::open(fixture("tiny_gemma3").join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    let layout = KvLayout::for_batch(4, 64, 16);
    Llama::with_precision(CpuBackend, c, &weights, layout, Precision::all(Dtype::F32)).unwrap()
}

#[test]
fn reads_gemma3_s_config() {
    let c = config();
    assert_eq!(c.architecture, Architecture::Gemma3);
    assert_eq!(c.mlp_activation, MlpActivation::GeluTanh);
    assert_eq!(c.sliding_window, Some(64));
    assert_eq!(c.sliding_layers, [true, true, true, true, true, false]);
    assert_eq!((c.theta(0), c.theta(5)), (10_000.0, 1_000_000.0));
    assert_eq!(c.embed_scale, Some(8.0));
    assert!(c.sandwich_norms && c.zero_centered_norms && c.qk_norm);
    // The kernels have windows: sequences up to the model's positions, the
    // sliding layers within 64 of them.
    assert_eq!(c.context_limit(), c.max_position_embeddings);
    assert_eq!((c.layer_rules(0).window, c.layer_rules(5).window), (64, 0));
}

#[test]
fn every_position_s_logits_match_transformers() {
    let file = WeightFile::open(fixture("tiny_gemma3_ref.safetensors")).unwrap();
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_gemma3_ref.json")).unwrap())
            .unwrap();
    let prompts: Vec<Vec<u32>> = serde_json::from_value(json["prompts"].clone()).unwrap();
    let mut m = model();
    let mut worst = 0.0f32;
    for (i, p) in prompts.iter().enumerate() {
        let want = load_f32(
            &file,
            &DequantRegistry::with_defaults(),
            &format!("logits_{i}"),
        )
        .unwrap();
        let pages = [i as u32];
        for (k, t) in p.iter().enumerate() {
            let got = m
                .step_logits(&[SeqChunk {
                    tokens: std::slice::from_ref(t),
                    pos: k,
                    pages: &pages,
                    near: None,
                    slot: 0,
                    media: None,
                    prompt_len: 0,
                    outs: 1,
                }])
                .unwrap()
                .to_vec();
            let row = &want[k * VOCAB..(k + 1) * VOCAB];
            worst = worst.max(
                got.iter()
                    .zip(row)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max),
            );
        }
    }
    println!("largest difference {worst:.2e}");
    assert!(worst < TOLERANCE, "{worst}");
}

#[test]
fn greedy_tokens_match_transformers() {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_gemma3_ref.json")).unwrap())
            .unwrap();
    let prompts: Vec<Vec<u32>> = serde_json::from_value(json["prompts"].clone()).unwrap();
    let want: Vec<Vec<u32>> = serde_json::from_value(json["greedy_12"].clone()).unwrap();
    let mut m = model();
    assert_eq!(generate_batch(&mut m, &prompts, 12, &[]).unwrap(), want);
}
