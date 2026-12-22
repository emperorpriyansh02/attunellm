//! NeMo's log-mel front end (Parakeet, FastConformer) against transformers'
//! ParakeetFeatureExtractor on the same audio (make_parakeet_features.py).

use std::path::PathBuf;

use attunellm_audio::{NemoMel, decode};
use attunellm_core::load_f32;
use attunellm_loader::WeightFile;
use attunellm_quant::DequantRegistry;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

#[test]
fn nemo_features_match_the_parakeet_feature_extractor() {
    let pcm = decode(&std::fs::read(fixture("speech.wav")).unwrap()).unwrap();
    let file = WeightFile::open(fixture("parakeet_features.safetensors")).unwrap();
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("parakeet_features.json")).unwrap())
            .unwrap();
    for bins in [80, 128] {
        let key = format!("parakeet_{bins}");
        let want = load_f32(&file, &DequantRegistry::with_defaults(), &key).unwrap();
        let mel = NemoMel::new(bins, 512, 400, 160, 16_000, 0.97);
        let (got, real) = mel.features(&pcm.samples);
        let frames = meta[&key]["frames"].as_u64().unwrap() as usize;
        assert_eq!(real, meta[&key]["real"].as_u64().unwrap() as usize);
        assert_eq!(got.len(), frames * bins, "{bins}");
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("{bins} bins: {frames} frames ({real} real), largest difference {worst:.2e}");
        assert!(worst < 1e-3, "{bins} bins: {worst}");
    }
}

#[test]
fn reads_a_parakeet_preprocessor_config() {
    let mel = NemoMel::from_preprocessor_json(
        r#"{"feature_extractor_type": "ParakeetFeatureExtractor", "feature_size": 128,
            "hop_length": 160, "n_fft": 512, "win_length": 400, "preemphasis": 0.97,
            "sampling_rate": 16000}"#,
    )
    .unwrap();
    assert_eq!(
        (mel.n_mels, mel.rate, mel.frames_for(16_000)),
        (128, 16_000, 101)
    );
}
