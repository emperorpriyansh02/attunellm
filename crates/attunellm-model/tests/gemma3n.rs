//! Gemma 3n against Hugging Face transformers: the tiny random
//! Gemma3nForCausalLM of make_gemma3n_fixtures.py on the CPU in f32: AltUp
//! over four streams, LAuReL, activation sparsity, feed-forward widths per
//! layer, KV sharing, per-layer inputs from a table shorter than the
//! vocabulary, a sliding window of 8 and final soft-capping; prompts up to
//! three times the window.

use std::path::PathBuf;

use attunellm_core::{Dtype, Precision, SeqChunk, generate_batch, load_f32};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Architecture, KvLayout, Llama, LlamaConfig, LlamaWeights};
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
        &std::fs::read_to_string(fixture("tiny_gemma3n").join("config.json")).unwrap(),
    )
    .unwrap()
}

fn model(precision: Precision) -> Llama<CpuBackend> {
    let c = config();
    let file = WeightFile::open(fixture("tiny_gemma3n").join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    Llama::with_precision(
        CpuBackend,
        c,
        &weights,
        KvLayout::for_batch(4, 64, 16),
        precision,
    )
    .unwrap()
}

#[test]
fn reads_gemma3n_s_config() {
    let c = config();
    assert_eq!(c.architecture, Architecture::Gemma3n);
    assert_eq!(
        c.altup.map(|a| (a.inputs, a.correct_scale)),
        Some((4, true))
    );
    assert_eq!(c.laurel_rank, Some(8));
    assert_eq!(c.activation_sparsity, [0.95, 0.95, 0.95, 0.0, 0.0, 0.0]);
    assert_eq!(c.layer_intermediate, [96, 96, 128, 128, 96, 64]);
    assert_eq!(c.kv_shared_from, [None, None, None, None, Some(3), Some(2)]);
    assert_eq!((c.per_layer_input, c.ple_vocab), (Some(16), Some(90)));
    assert!(c.v_norm && !c.layer_scalars && !c.zero_centered_norms);
    assert_eq!((c.attn_scale, c.final_softcap), (Some(1.0), Some(3.0)));
}

#[test]
fn every_position_s_logits_match_transformers() {
    let file = WeightFile::open(fixture("tiny_gemma3n_ref.safetensors")).unwrap();
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_gemma3n_ref.json")).unwrap())
            .unwrap();
    let prompts: Vec<Vec<u32>> = serde_json::from_value(json["prompts"].clone()).unwrap();
    let mut m = model(Precision::all(Dtype::F32));
    let mut worst = 0.0f32;
    for (i, p) in prompts.iter().enumerate() {
        let want = load_f32(
            &file,
            &DequantRegistry::with_defaults(),
            &format!("logits_{i}"),
        )
        .unwrap();
        let pages = [2 * i as u32, 2 * i as u32 + 1];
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
fn greedy_tokens_match_transformers_prompts_together() {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_gemma3n_ref.json")).unwrap())
            .unwrap();
    let prompts: Vec<Vec<u32>> = serde_json::from_value(json["prompts"].clone()).unwrap();
    let want: Vec<Vec<u32>> = serde_json::from_value(json["greedy_12"].clone()).unwrap();
    let mut m = model(Precision::all(Dtype::F32));
    assert_eq!(generate_batch(&mut m, &prompts, 12, &[]).unwrap(), want);
}
