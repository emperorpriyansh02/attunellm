//! Gemma 4 against Hugging Face transformers: the tiny random
//! Gemma4ForConditionalGeneration of make_gemma4_fixtures.py (its language
//! model) on the CPU in f32: heads of their own size and proportional
//! rotary in the full-attention layers, KV sharing with double-wide
//! feed-forwards, per-layer inputs, layer scalars, a sliding window of 8 and
//! final soft-capping; prompts up to three times the window.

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
        &std::fs::read_to_string(fixture("tiny_gemma4").join("config.json")).unwrap(),
    )
    .unwrap()
}

fn model(precision: Precision) -> Llama<CpuBackend> {
    let c = config();
    let file = WeightFile::open(fixture("tiny_gemma4").join("model.safetensors")).unwrap();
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
fn reads_gemma4_s_config() {
    let c = config();
    assert_eq!(c.architecture, Architecture::Gemma4);
    assert_eq!(c.sliding_layers, [true, true, false, true, true, false]);
    assert_eq!((c.head_dim_of(0), c.head_dim_of(2)), (32, 64));
    // A quarter of the full layers' 32 pairs turn.
    assert_eq!((c.rotary_of(0), c.rotary_of(2)), ((0, 0), (0, 8)));
    assert_eq!(
        c.kv_shared_from,
        [None, None, None, Some(1), Some(1), Some(2)]
    );
    assert_eq!(c.layer_intermediate, [96, 96, 96, 192, 192, 192]);
    assert_eq!(c.per_layer_input, Some(16));
    assert!(c.v_norm && c.layer_scalars && c.qk_norm && c.sandwich_norms);
    assert!(!c.zero_centered_norms);
    assert_eq!((c.attn_scale, c.final_softcap), (Some(1.0), Some(3.0)));
    assert_eq!((c.theta(0), c.theta(2)), (10_000.0, 1_000_000.0));
    assert_eq!((c.layer_rules(0).window, c.layer_rules(2).window), (8, 0));
}

/// Gemma 4 12B's text model has a name of its own for the same layers.
#[test]
fn the_unified_text_model_is_the_same_one() {
    let path = fixture("tiny_gemma4").join("config.json");
    let mut json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    json["text_config"]["model_type"] = "gemma4_unified_text".into();
    assert_eq!(LlamaConfig::from_json(&json.to_string()).unwrap(), config());
}

#[test]
fn every_position_s_logits_match_transformers() {
    let file = WeightFile::open(fixture("tiny_gemma4_ref.safetensors")).unwrap();
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_gemma4_ref.json")).unwrap())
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
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_gemma4_ref.json")).unwrap())
            .unwrap();
    let prompts: Vec<Vec<u32>> = serde_json::from_value(json["prompts"].clone()).unwrap();
    let want: Vec<Vec<u32>> = serde_json::from_value(json["greedy_12"].clone()).unwrap();
    let mut m = model(Precision::all(Dtype::F32));
    assert_eq!(generate_batch(&mut m, &prompts, 12, &[]).unwrap(), want);
}
