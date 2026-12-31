//! Qwen4 as its checkpoints are published: FP8, and GGUF as llama.cpp's own
//! converter writes it, in one file and in two; and Qwen3-Next as GGUF
//! (`tests/fixtures/make_qwen4_format_fixtures.py`).

use std::path::PathBuf;

use attunellm_core::{Precision, WeightSource, load_f32};
use attunellm_cpu::CpuBackend;
use attunellm_loader::{GgufWeights, WeightFile, hf_files, open_model_weights};
use attunellm_model::{
    Architecture, KvLayout, LazyLlamaWeights, Llama, LlamaConfig, LlamaWeightSet, NgramTable,
};
use attunellm_quant::{DequantRegistry, NumberFormat};

const VOCAB: usize = 96;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn input() -> Vec<u32> {
    let json = std::fs::read_to_string(fixture("tiny_qwen4_moe_ref.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&json).unwrap();
    serde_json::from_value(json["input_ids"].clone()).unwrap()
}

/// How far the logits of `source`'s model are from `want` at each position of
/// the reference's input, the least first.
fn differences(source: &dyn WeightSource, config: LlamaConfig, want: &[f32]) -> Vec<f32> {
    let registry = DequantRegistry::with_defaults();
    let weights = LazyLlamaWeights::new(source, &registry, &config);
    let layout = KvLayout::for_batch(1, 64, 4);
    let mut model =
        Llama::with_precision(CpuBackend, config, &weights, layout, Precision::default()).unwrap();
    let mut all: Vec<f32> = (input().iter().enumerate())
        .map(|(pos, &token)| {
            let got = model.forward(token, pos).unwrap();
            let pairs = got.iter().zip(&want[pos * VOCAB..]);
            pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
        })
        .collect();
    all.sort_by(f32::total_cmp);
    all
}

fn worst(source: &dyn WeightSource, config: LlamaConfig, want: &[f32]) -> f32 {
    differences(source, config, want).pop().unwrap()
}

fn logits(file: &str, name: &str) -> Vec<f32> {
    let file = WeightFile::open(fixture(file)).unwrap();
    load_f32(&file, &DequantRegistry::with_defaults(), name).unwrap()
}

#[test]
fn fp8_with_its_table_in_fp8_gives_transformers_logits() {
    let dir = fixture("tiny_qwen4_formats/fp8");
    let json = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let config = LlamaConfig::from_json(&json).unwrap();
    assert!(config.quant.is_quantized());
    let file = open_model_weights(&dir).unwrap();
    let want = logits("tiny_qwen4_formats/ref.safetensors", "fp8");
    let off = worst(file.as_ref(), config, &want);
    println!("fp8: logits within {off:.1e} of transformers'");
    assert!(off < 2e-4, "{off}");
}

fn gguf(name: &str) -> (GgufWeights, LlamaConfig) {
    let file = GgufWeights::open(fixture("tiny_qwen4_formats").join(name)).unwrap();
    let config = LlamaConfig::from_json(&hf_files(&file).unwrap().config.to_string()).unwrap();
    (file, config)
}

#[test]
fn llama_cpp_s_files_give_the_model_they_were_made_from() {
    let want = logits("tiny_qwen4_moe_ref.safetensors", "logits");
    // Either of the two files opens the model.
    for part in ["f32-00001-of-00002.gguf", "f32-00002-of-00002.gguf"] {
        let (file, config) = gguf(part);
        let off = worst(&file, config, &want);
        println!("{part}: logits within {off:.1e} of transformers'");
        assert!(off < 2e-4, "{part}: {off}");
    }
    // Blocks round each weight a little. That turns a random model's choice of
    // experts and of blocks here and there, and else moves its logits little.
    let (blocks, config) = gguf("q8_0.gguf");
    let (values, _) = gguf("f32-00001-of-00002.gguf");
    let registry = DequantRegistry::with_defaults();
    for t in values.tensors() {
        let read = |f: &GgufWeights| load_f32(f, &registry, &t.name).unwrap();
        let (exact, rounded) = (read(&values), read(&blocks));
        let largest = exact.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let off = (exact.iter().zip(&rounded)).map(|(a, b)| (a - b).abs());
        let off = off.fold(0.0, f32::max);
        assert!(off <= 0.005 * largest, "{}: {off} of {largest}", t.name);
    }
    let all = differences(&blocks, config, &want);
    let most = all[all.len() * 3 / 4];
    println!("q8_0: three positions of four within {most:.1e} of the values' logits");
    assert!(most < 0.15, "{all:?}");
}

#[test]
fn llama_cpp_s_qwen3_next_gives_the_model_it_was_made_from() {
    let (file, config) = gguf("next.gguf");
    assert_eq!(config.architecture, Architecture::Qwen35);
    assert!(!config.delta_net.unwrap().tiled);
    let want = logits("tiny_qwen3_next_ref.safetensors", "logits");
    let off = worst(&file, config, &want);
    println!("next: logits within {off:.1e} of transformers'");
    assert!(off < 1e-3, "{off}"); // see tests/qwen4.rs
}

#[test]
fn a_gguf_s_metadata_is_the_config_it_was_made_from() {
    let json = std::fs::read_to_string(fixture("tiny_qwen4_moe/config.json")).unwrap();
    let own = LlamaConfig::from_json(&json).unwrap();
    let (file, config) = gguf("q8_0.gguf");
    assert_eq!(config.architecture, Architecture::Qwen4);
    assert_eq!(config.hyper, own.hyper);
    assert_eq!(config.index, own.index);
    assert_eq!(config.ngrams, own.ngrams);
    assert_eq!(config.moe, own.moe);
    assert_eq!(config.layer_kinds, own.layer_kinds);
    assert_eq!(
        (config.rotary_dim, config.rope_theta),
        (own.rotary_dim, own.rope_theta)
    );
    let (net, was) = (config.delta_net.unwrap(), own.delta_net.unwrap());
    assert!(net.tiled && net.sigmoid_gate && !was.tiled);
    assert!(!config.zero_centered_norms && own.zero_centered_norms);
    // The table stays in its blocks, in the file.
    let table = "model.layers.1.ple.ple_embedding.ngram_embedding.weight";
    assert_eq!(file.tensor_info(table).unwrap().format, NumberFormat::Q8_0);
    let registry = DequantRegistry::with_defaults();
    let weights = LazyLlamaWeights::new(&file, &registry, &config);
    let tables = weights.ngram_tables().unwrap();
    assert_eq!(
        tables.iter().map(|t| t.values()).collect::<Vec<_>>(),
        [272 * 32]
    );
    assert_eq!(NgramTable::bytes(&tables[0]), 272 * 34);
    let tokenizer = hf_files(&file).unwrap().tokenizer.unwrap();
    assert_eq!(tokenizer["model"]["ignore_merges"], true);
}
