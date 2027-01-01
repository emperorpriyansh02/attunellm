//! Gemma 1, 2 and 3 against Hugging Face transformers: the tiny random models
//! of make_gemma_family_fixtures.py on the CPU in f32, with prompts longer
//! than their sliding windows of 8 (and Gemma 3 with linear RoPE scaling):
//! every position's logits, and 12 greedy
//! tokens per prompt, prompts run together.

use std::path::PathBuf;

use attunellm_core::{Dtype, Precision, SeqChunk, generate_batch, load_f32};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Architecture, KvLayout, Llama, LlamaConfig, LlamaWeights, MlpActivation};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;
const VOCAB: usize = 96;
const MODELS: [&str; 6] = [
    "tiny_gemma",
    "tiny_gemma2",
    "tiny_vaultgemma",
    "tiny_gemma3_long",
    "tiny_gemma3_scaled",
    "tiny_gemma3_vlm",
];

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn config(name: &str) -> LlamaConfig {
    LlamaConfig::from_json(&std::fs::read_to_string(fixture(name).join("config.json")).unwrap())
        .unwrap()
}

fn model(name: &str) -> Llama<CpuBackend> {
    let c = config(name);
    let file = WeightFile::open(fixture(name).join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    let layout = KvLayout::for_batch(4, 64, 16);
    Llama::with_precision(CpuBackend, c, &weights, layout, Precision::all(Dtype::F32)).unwrap()
}

fn reference() -> (WeightFile, serde_json::Value) {
    (
        WeightFile::open(fixture("tiny_gemma_family_ref.safetensors")).unwrap(),
        serde_json::from_str(
            &std::fs::read_to_string(fixture("tiny_gemma_family_ref.json")).unwrap(),
        )
        .unwrap(),
    )
}

#[test]
fn reads_each_gemma_s_config() {
    let g1 = config("tiny_gemma");
    assert_eq!(g1.architecture, Architecture::Gemma);
    assert_eq!(g1.mlp_activation, MlpActivation::GeluTanh); // from "gelu"
    assert!(g1.zero_centered_norms && !g1.sandwich_norms && !g1.qk_norm);
    assert!(g1.sliding_window.is_none() && g1.score_rules().is_plain());

    let g2 = config("tiny_gemma2");
    assert_eq!(g2.architecture, Architecture::Gemma2);
    assert_eq!(g2.sliding_layers, [true, false, true, false]);
    assert_eq!((g2.attn_softcap, g2.final_softcap), (Some(2.0), Some(3.0)));
    assert_eq!(g2.attn_scale, Some(1.0 / 20f32.sqrt()));
    assert_eq!((g2.layer_rules(0).window, g2.layer_rules(1).window), (8, 0));
    assert!(g2.sandwich_norms && !g2.qk_norm);
    assert_eq!(g2.rope_theta_local, None);

    let vault = config("tiny_vaultgemma");
    assert_eq!(vault.architecture, Architecture::VaultGemma);
    assert_eq!(vault.sliding_layers, g2.sliding_layers);
    assert_eq!(
        (vault.attn_scale, vault.attn_softcap),
        (g2.attn_scale, g2.attn_softcap)
    );
    assert!(vault.zero_centered_norms && !vault.sandwich_norms);

    // transformers 4's layout, as unsloth's gemma-3-4b-it: linear RoPE
    // scaling in the global layers only, and tied without saying so.
    let scaled = config("tiny_gemma3_scaled");
    assert_eq!(
        (scaled.rope_factor_of(0), scaled.rope_factor_of(5)),
        (0.0, 8.0)
    );
    assert_eq!((scaled.theta(0), scaled.theta(5)), (10_000.0, 1_000_000.0));
    assert!(scaled.tie_word_embeddings);

    let vlm = config("tiny_gemma3_vlm");
    assert_eq!(vlm.architecture, Architecture::Gemma3);
    assert!(vlm.tie_word_embeddings);
}

#[test]
fn attention_to_later_tokens_is_refused_where_it_is_the_model_s() {
    let json = std::fs::read_to_string(fixture("tiny_gemma3_long").join("config.json")).unwrap();
    let with = |value: serde_json::Value| {
        let mut config: serde_json::Value = serde_json::from_str(&json).unwrap();
        config["use_bidirectional_attention"] = value;
        LlamaConfig::from_json(&config.to_string())
    };
    // EmbeddingGemma's; and what the models that write say.
    let refused = with(true.into()).unwrap_err().to_string();
    assert!(refused.contains("later tokens"), "{refused}");
    for written in [serde_json::Value::Null, false.into(), "vision".into()] {
        assert!(with(written).is_ok());
    }
}

#[test]
fn a_per_layer_vocabulary_without_per_layer_inputs_is_no_obstacle() {
    // google/gemma-4-12B-it-qat-w4a16-ct says 0 for both.
    let json = std::fs::read_to_string(fixture("tiny_gemma4_moe").join("config.json")).unwrap();
    let mut config: serde_json::Value = serde_json::from_str(&json).unwrap();
    let text = match config.get("text_config") {
        Some(_) => &mut config["text_config"],
        None => &mut config,
    };
    text["hidden_size_per_layer_input"] = 0.into();
    text["vocab_size_per_layer_input"] = 0.into();
    let c = LlamaConfig::from_json(&config.to_string()).unwrap();
    assert_eq!(c.per_layer_input, None);
}

#[test]
fn every_position_s_logits_match_transformers() {
    let (file, json) = reference();
    let prompts: Vec<Vec<u32>> = serde_json::from_value(json["prompts"].clone()).unwrap();
    for name in MODELS {
        let mut m = model(name);
        let mut worst = 0.0f32;
        for (i, p) in prompts.iter().enumerate() {
            let want = load_f32(
                &file,
                &DequantRegistry::with_defaults(),
                &format!("{name}_logits_{i}"),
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
        println!("{name}: largest difference {worst:.2e}");
        assert!(worst < TOLERANCE, "{name}: {worst}");
    }
}

#[test]
fn greedy_tokens_match_transformers() {
    let (_, json) = reference();
    let prompts: Vec<Vec<u32>> = serde_json::from_value(json["prompts"].clone()).unwrap();
    for name in MODELS {
        let want: Vec<Vec<u32>> = serde_json::from_value(json[name]["greedy_12"].clone()).unwrap();
        let mut m = model(name);
        assert_eq!(
            generate_batch(&mut m, &prompts, 12, &[]).unwrap(),
            want,
            "{name}"
        );
    }
}
