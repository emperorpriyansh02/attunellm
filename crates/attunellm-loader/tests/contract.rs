//! Contract tests: both containers, read through the same `WeightSource` port,
//! must describe and decode the same model. The fixtures were written by the
//! formats' official Python libraries (see tests/fixtures/make_fixtures.py).

use std::collections::BTreeMap;
use std::path::PathBuf;

use attunellm_core::{WeightSource, load_f32};
use attunellm_loader::{Container, WeightFile};
use attunellm_quant::{DequantRegistry, NumberFormat};

fn fixture(name: &str) -> WeightFile {
    let path: PathBuf = [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect();
    WeightFile::open(&path).unwrap_or_else(|e| panic!("cannot open {name}: {e}"))
}

fn shapes(file: &WeightFile) -> BTreeMap<String, Vec<usize>> {
    file.tensors()
        .iter()
        .map(|info| (info.name.clone(), info.shape.clone()))
        .collect()
}

#[test]
fn each_file_is_detected_as_its_container() {
    assert_eq!(
        fixture("tiny.safetensors").container(),
        Container::Safetensors
    );
    assert_eq!(fixture("tiny.gguf").container(), Container::Gguf);
}

#[test]
fn both_containers_list_the_same_tensors_and_shapes() {
    let from_safetensors = shapes(&fixture("tiny.safetensors"));
    let from_gguf = shapes(&fixture("tiny.gguf"));
    assert_eq!(from_safetensors.len(), 3);
    assert_eq!(from_safetensors, from_gguf);
    assert_eq!(from_gguf["model.embed_tokens.weight"], vec![4, 8]);
}

#[test]
fn plain_tensors_decode_to_the_same_values() {
    let registry = DequantRegistry::with_defaults();
    let expected_embed: Vec<f32> = (0..32).map(|i| i as f32 * 0.25).collect();
    let expected_norm: Vec<f32> = (0..8).map(|i| i as f32 * 0.5 + 1.0).collect();
    for name in ["tiny.safetensors", "tiny.gguf"] {
        let file = fixture(name);
        let embed = load_f32(&file, &registry, "model.embed_tokens.weight").unwrap();
        let norm = load_f32(&file, &registry, "model.norm.weight").unwrap();
        assert_eq!(embed, expected_embed, "{name}");
        assert_eq!(norm, expected_norm, "{name}");
    }
}

#[test]
fn gguf_q8_0_matches_the_original_f32_within_quantization_error() {
    let registry = DequantRegistry::with_defaults();
    let original = fixture("tiny.safetensors");
    let quantized = fixture("tiny.gguf");
    let name = "model.layers.0.mlp.up_proj.weight";
    assert_eq!(
        original.tensor_info(name).unwrap().format,
        NumberFormat::F32
    );
    assert_eq!(
        quantized.tensor_info(name).unwrap().format,
        NumberFormat::Q8_0
    );

    let exact = load_f32(&original, &registry, name).unwrap();
    let approx = load_f32(&quantized, &registry, name).unwrap();
    // Q8_0 rounds each value to the nearest of 255 steps of size max|x| / 127.
    let largest = exact.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    for (a, b) in exact.iter().zip(&approx) {
        assert!((a - b).abs() <= largest / 127.0, "{a} vs {b}");
    }
}

/// Reads a real model. Run with:
/// `ATTUNELLM_MODEL=/path/to/model.safetensors cargo test -p attunellm-loader -- --ignored`
#[test]
#[ignore = "needs a real model file in ATTUNELLM_MODEL"]
fn reads_a_real_model() {
    let path = std::env::var("ATTUNELLM_MODEL").expect("set ATTUNELLM_MODEL to a model file");
    let file = WeightFile::open(&path).unwrap();
    let registry = DequantRegistry::with_defaults();
    assert!(!file.tensors().is_empty());
    for info in file.tensors() {
        let values = load_f32(&file, &registry, &info.name).unwrap();
        assert_eq!(values.len(), info.n_values(), "{}", info.name);
    }
    println!(
        "{:?} file with {} tensors, all decoded",
        file.container(),
        file.tensors().len()
    );
}
