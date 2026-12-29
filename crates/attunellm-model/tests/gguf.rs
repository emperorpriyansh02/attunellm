//! GGUF files (llama.cpp's) through the same loader as every checkpoint:
//! tests/fixtures/make_gguf_fixtures.py writes each family's tiny model as
//! llama.cpp's converter does (q and k rows permuted for `llama`, Gemma's
//! norms with 1 added), quantized to GGUF's block types, and a Hugging Face
//! checkpoint of what the blocks decode to (by gguf-py). Read through
//! `GgufWeights` and the config built from its metadata, with its matrices
//! kept in their blocks, a GGUF model must give that checkpoint's logits.

use std::path::PathBuf;

use attunellm_core::Precision;
use attunellm_cpu::CpuBackend;
use attunellm_loader::{GgufWeights, WeightFile, hf_files};
use attunellm_model::{
    CheckpointQuant, KvLayout, LazyLlamaWeights, Llama, LlamaConfig, LlamaWeights,
};
use attunellm_quant::DequantRegistry;

fn fixture(name: &str) -> PathBuf {
    [
        env!("CARGO_MANIFEST_DIR"),
        "tests",
        "fixtures",
        "tiny_gguf",
        name,
    ]
    .iter()
    .collect()
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
        / scale
}

fn gguf_model(name: &str) -> (Llama<CpuBackend>, GgufWeights) {
    let gguf = GgufWeights::open(fixture(&format!("{name}.gguf"))).unwrap();
    let config = LlamaConfig::from_json(&hf_files(&gguf).unwrap().config.to_string()).unwrap();
    assert!(
        matches!(config.quant, CheckpointQuant::Gguf { .. }),
        "{name}"
    );
    let registry = DequantRegistry::with_defaults();
    let weights = LazyLlamaWeights::new(&gguf, &registry, &config);
    let model = Llama::with_precision(
        CpuBackend,
        config,
        &weights,
        KvLayout::for_batch(1, 64, 4),
        Precision::default(),
    )
    .unwrap();
    (model, gguf)
}

#[test]
fn every_family_reads_from_gguf_as_its_decoded_checkpoint() {
    let tokens = [1u32, 5, 9, 13, 17, 21, 25, 29];
    for name in [
        "llama",
        "qwen2",
        "qwen3",
        "gemma",
        "gemma2",
        "gemma3",
        "mixtral",
        "qwen2moe",
        "qwen3moe",
        "gemma4",
        "gemma4moe",
        "qwen35",
        "qwen35merged",
        "qwen35mixed",
        "qwen35moe",
    ] {
        let (mut gguf, _) = gguf_model(name);
        let dir = fixture(&format!("{name}_ref"));
        let config =
            LlamaConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
        let weights =
            LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
        let mut reference =
            Llama::new(CpuBackend, config, &weights, KvLayout::for_batch(1, 64, 4)).unwrap();
        let mut worst = 0.0f32;
        for (pos, &t) in tokens.iter().enumerate() {
            let want = reference.forward(t, pos).unwrap().to_vec();
            worst = worst.max(relative(gguf.forward(t, pos).unwrap(), &want));
        }
        println!("{name}: GGUF logits within {worst:.1e} of its decoded checkpoint");
        assert!(worst < 1e-5, "{name}: {worst}");
    }
}

/// The k-quants (Q2_K to Q6_K), each matrix kept in its blocks, against the
/// same file read as values.
#[test]
fn a_model_of_k_quants_reads_its_blocks_as_their_values() {
    let (mut blocks, gguf) = gguf_model("qwen3k");
    let config = LlamaConfig::from_json(&hf_files(&gguf).unwrap().config.to_string()).unwrap();
    let values = LlamaWeights::load(&gguf, &DequantRegistry::with_defaults(), &config).unwrap();
    let mut values =
        Llama::new(CpuBackend, config, &values, KvLayout::for_batch(1, 64, 4)).unwrap();
    let mut worst = 0.0f32;
    for (pos, t) in [3u32, 1, 4, 1, 5].into_iter().enumerate() {
        let want = values.forward(t, pos).unwrap().to_vec();
        worst = worst.max(relative(blocks.forward(t, pos).unwrap(), &want));
    }
    println!("k-quants: within {worst:.1e}");
    assert!(worst < 1e-5, "{worst}");
}
