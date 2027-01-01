//! The Universal Speech Model's log-mel features against transformers'
//! Gemma 4 and Gemma 3n feature extractors (fixtures/make_usm_features.py).

use std::path::Path;

use attunellm_audio::{UsmMel, decode};
use attunellm_core::{WeightSource, load_f32};
use attunellm_loader::WeightFile;
use attunellm_quant::DequantRegistry;

#[test]
fn frames_are_transformers() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let clip = decode(&std::fs::read(dir.join("speech.wav")).unwrap()).unwrap();
    let refs = WeightFile::open(dir.join("usm_features.safetensors")).unwrap();
    assert_eq!(refs.tensors().len(), 4);
    for info in refs.tensors() {
        let words: Vec<&str> = info.name.split(' ').collect();
        let (samples, frames): (usize, usize) =
            (words[1].parse().unwrap(), words[2].parse().unwrap());
        let extractor = match words[0] {
            "gemma4" => {
                r#"{"feature_extractor": {"feature_extractor_type":
                "Gemma4AudioFeatureExtractor", "frame_length": 320, "hop_length": 160,
                "mel_floor": 0.001, "per_bin_mean": null}}"#
            }
            _ => r#"{"feature_extractor_type": "Gemma3nAudioFeatureExtractor"}"#,
        };
        let mel = UsmMel::from_json(extractor).unwrap();
        assert_eq!(mel.frames(samples), frames, "{}", info.name);
        let all = mel.features(&clip.samples[..samples]);
        let got = all.chunks_exact(mel.n_mels).step_by(5).flatten();
        let want = load_f32(&refs, &DequantRegistry::with_defaults(), &info.name).unwrap();
        assert_eq!(got.clone().count(), want.len());
        let off = got.zip(&want).map(|(a, b)| (a - b).abs());
        let off = off.fold(0.0, f32::max);
        assert!(off < 2e-3, "{}: {off}", info.name);
    }
}
