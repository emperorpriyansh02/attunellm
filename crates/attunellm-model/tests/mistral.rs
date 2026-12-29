//! Mistral against Hugging Face transformers: the tiny random models of
//! make_mistral_fixtures.py on the CPU in f32 — Mistral (a sliding window of
//! 16 on every layer, sequences up to 52 long) and Ministral 3 (YaRN RoPE and
//! Llama 4's query scale, both acting within the prompts) under its
//! Mistral 3 (image and text) layout.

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

fn config(folder: &str) -> LlamaConfig {
    LlamaConfig::from_json(&std::fs::read_to_string(fixture(folder).join("config.json")).unwrap())
        .unwrap()
}

fn model(folder: &str) -> Llama<CpuBackend> {
    let c = config(folder);
    let file = WeightFile::open(fixture(folder).join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    let layout = KvLayout::for_batch(4, 64, 16);
    Llama::with_precision(CpuBackend, c, &weights, layout, Precision::all(Dtype::F32)).unwrap()
}

fn reference(name: &str) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_mistral_ref.json")).unwrap())
            .unwrap();
    (
        serde_json::from_value(json[name]["prompts"].clone()).unwrap(),
        serde_json::from_value(json[name]["greedy_12"].clone()).unwrap(),
    )
}

/// Every position's logits, one token a step, against transformers'.
fn logits_match(folder: &str, name: &str) {
    let file = WeightFile::open(fixture("tiny_mistral_ref.safetensors")).unwrap();
    let (prompts, _) = reference(name);
    let mut m = model(folder);
    let mut worst = 0.0f32;
    for (i, p) in prompts.iter().enumerate() {
        let want = load_f32(
            &file,
            &DequantRegistry::with_defaults(),
            &format!("{name}_logits_{i}"),
        )
        .unwrap();
        let pages = [4 * i as u32, 4 * i as u32 + 1, 4 * i as u32 + 2];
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
    println!("{name}: largest difference {worst:.2e}");
    assert!(worst < TOLERANCE, "{worst}");
}

#[test]
fn reads_mistral_s_config() {
    let c = config("tiny_mistral");
    assert_eq!(c.architecture, Architecture::Mistral);
    assert_eq!(c.sliding_window, Some(16));
    assert_eq!(c.sliding_layers, [true, true, true]);
    assert_eq!((c.layer_rules(0).window, c.context_limit()), (16, 256));
    assert!(c.yarn.is_none() && c.query_scale.is_none());
}

#[test]
fn reads_ministral3_s_config_from_its_text_config() {
    let c = config("tiny_ministral3");
    assert_eq!(c.architecture, Architecture::Ministral3);
    assert!(c.sliding_window.is_none() && c.tie_word_embeddings);
    let y = c.yarn.clone().unwrap();
    assert_eq!(
        (y.factor, y.original_max, y.attention_factor),
        (4.0, 8, 1.0)
    );
    assert_eq!(c.query_scale, Some((0.1, 8.0)));
    // The fast pairs keep theta's frequencies, the slow ones are divided by
    // the factor.
    let f = y.inv_freq(c.rope_theta, c.rotary_dim);
    assert_eq!(f[0], 1.0);
    let last = 1.0 / 10_000f32.powf(14.0 / 16.0);
    assert!((f[7] - last / 4.0).abs() < 1e-9, "{} {}", f[7], last / 4.0);
}

#[test]
fn mistral_s_logits_match_transformers() {
    logits_match("tiny_mistral", "mistral");
}

#[test]
fn ministral3_s_logits_match_transformers() {
    logits_match("tiny_ministral3", "ministral3");
}

#[test]
fn greedy_tokens_match_transformers() {
    for (folder, name) in [
        ("tiny_mistral", "mistral"),
        ("tiny_ministral3", "ministral3"),
    ] {
        let (prompts, want) = reference(name);
        let mut m = model(folder);
        assert_eq!(
            generate_batch(&mut m, &prompts, 12, &[]).unwrap(),
            want,
            "{name}"
        );
    }
}
