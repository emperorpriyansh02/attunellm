//! wav2vec2 CTC against transformers' Wav2Vec2ForCTC on two tiny random
//! models (make_wav2vec2_fixtures.py): base-style (GroupNorm, post-norm) and
//! large/MMS-style (LayerNorm convolutions, pre-norm, a language adapter).
//! The logits of every row and the greedy ids, clips alone and together.

use std::path::PathBuf;

use attunellm_core::{Dtype, Precision, load_f32};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Wav2Vec2, Wav2Vec2Config, Wav2Vec2Weights};
use attunellm_quant::DequantRegistry;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn check(name: &str) {
    let dir = fixture(name);
    let c = Wav2Vec2Config::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap())
        .unwrap();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let w = Wav2Vec2Weights::load(&file, &DequantRegistry::with_defaults(), &c, None).unwrap();
    let vocab = c.vocab;
    let mut m =
        Wav2Vec2::new(CpuBackend, c, &w, Precision::all(Dtype::F32), 50_000, 4_000).unwrap();
    let reference = WeightFile::open(fixture("tiny_wav2vec2_ref.safetensors")).unwrap();
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_wav2vec2_ref.json")).unwrap())
            .unwrap();
    let registry = DequantRegistry::with_defaults();
    let samples: Vec<Vec<f32>> = ["a", "b"]
        .iter()
        .map(|k| load_f32(&reference, &registry, &format!("samples_{k}")).unwrap())
        .collect();
    let mut want_logits = Vec::new();
    let mut want_ids = Vec::new();
    for (k, key) in ["a", "b"].iter().enumerate() {
        let logits = load_f32(&reference, &registry, &format!("logits_{name}_{key}")).unwrap();
        let got = m.logits(&[&samples[k]]).unwrap();
        let diff = largest_difference(&got, &logits);
        println!(
            "{name} {key}: {} rows, logits within {diff:.2e}",
            got.len() / vocab
        );
        assert!(diff < 1e-3, "{diff}");
        want_logits.extend(logits);
        want_ids.push(serde_json::from_value::<Vec<u32>>(json[name][key]["ids"].clone()).unwrap());
    }
    let both: Vec<&[f32]> = samples.iter().map(Vec::as_slice).collect();
    let got = m.logits(&both).unwrap();
    assert!(largest_difference(&got, &want_logits) < 1e-3);
    assert_eq!(m.transcribe(&both).unwrap(), want_ids);
}

#[test]
fn base_style_wav2vec2_matches_transformers() {
    check("tiny_wav2vec2");
}

#[test]
fn stable_wav2vec2_with_an_adapter_matches_transformers() {
    check("tiny_wav2vec2_stable");
}
