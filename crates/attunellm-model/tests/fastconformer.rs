//! FastConformer CTC against transformers' ParakeetForCTC on a tiny random
//! model (make_parakeet_fixtures.py): the logits of every row, and the
//! greedy CTC pieces, for two clips run one by one and together.

use std::path::PathBuf;

use attunellm_core::{Dtype, Precision, load_f32};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{FastConformer, FastConformerConfig, FastConformerWeights};
use attunellm_quant::DequantRegistry;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn tensor(file: &WeightFile, name: &str) -> Vec<f32> {
    load_f32(file, &DequantRegistry::with_defaults(), name).unwrap()
}

struct Clip {
    features: Vec<f32>,
    real: usize,
    logits: Vec<f32>,
    ids: Vec<u32>,
}

fn reference() -> Vec<Clip> {
    let file = WeightFile::open(fixture("tiny_parakeet_ref.safetensors")).unwrap();
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_parakeet_ref.json")).unwrap())
            .unwrap();
    ["a", "b"]
        .iter()
        .map(|key| Clip {
            features: tensor(&file, &format!("features_{key}")),
            real: json[key]["real"].as_u64().unwrap() as usize,
            logits: tensor(&file, &format!("logits_{key}")),
            ids: serde_json::from_value(json[key]["ids"].clone()).unwrap(),
        })
        .collect()
}

fn model() -> FastConformer<CpuBackend> {
    let dir = fixture("tiny_parakeet");
    let c =
        FastConformerConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap())
            .unwrap();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let w = FastConformerWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    FastConformer::new(CpuBackend, c, &w, Precision::all(Dtype::F32), 300, 64).unwrap()
}

fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn each_clip_matches_transformers() {
    let clips = reference();
    let mut m = model();
    for clip in &clips {
        let got = m.logits(&[(&clip.features, clip.real)]).unwrap();
        let diff = largest_difference(&got, &clip.logits);
        println!(
            "logits of {} rows: largest difference {diff:.2e}",
            got.len() / 40
        );
        assert!(diff < 1e-3, "{diff}");
        assert_eq!(
            m.transcribe(&[(&clip.features, clip.real)]).unwrap()[0],
            clip.ids
        );
    }
}

#[test]
fn clips_run_together_as_they_run_alone() {
    let clips = reference();
    let mut m = model();
    let batch: Vec<(&[f32], usize)> = clips
        .iter()
        .map(|c| (c.features.as_slice(), c.real))
        .collect();
    let got = m.logits(&batch).unwrap();
    let want = [clips[0].logits.clone(), clips[1].logits.clone()].concat();
    let diff = largest_difference(&got, &want);
    println!("both clips: largest difference {diff:.2e}");
    assert!(diff < 1e-3, "{diff}");
    let ids = m.transcribe(&batch).unwrap();
    assert_eq!(ids, [clips[0].ids.clone(), clips[1].ids.clone()]);
}
