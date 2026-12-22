//! Whisper's log-mel features against transformers' WhisperFeatureExtractor
//! on the same audio (attunellm-model's make_whisper_fixtures.py).

use std::path::PathBuf;

use attunellm_audio::{LogMel, decode};
use attunellm_core::load_f32;
use attunellm_loader::WeightFile;
use attunellm_quant::DequantRegistry;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

#[test]
fn log_mel_matches_the_whisper_feature_extractor() {
    let pcm = decode(&std::fs::read(fixture("speech.wav")).unwrap()).unwrap();
    assert_eq!((pcm.rate, pcm.samples.len()), (16_000, 40_000));
    let file = WeightFile::open(fixture("features.safetensors")).unwrap();
    for bins in [80, 128] {
        let want = load_f32(
            &file,
            &DequantRegistry::with_defaults(),
            &format!("mel{bins}"),
        )
        .unwrap();
        let lm = LogMel::whisper(bins, 30);
        let got = lm.features(&pcm.samples);
        assert_eq!(got.len(), 3000 * bins);
        // The reference is mel-major ([bins, frames]); ours is frame-major.
        let mut worst = 0.0f32;
        for t in 0..3000 {
            for m in 0..bins {
                worst = worst.max((got[t * bins + m] - want[m * 3000 + t]).abs());
            }
        }
        println!("{bins} bins: largest difference {worst:.2e}");
        assert!(worst < 1e-4, "{bins} bins: {worst}");
    }
}

/// The tiny Whisper's preprocessor (1 s windows) reads as transformers'
/// feature extractor does: its window, and the same features.
#[test]
fn a_preprocessor_config_sets_the_window() {
    let model: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "attunellm-model",
        "tests",
        "fixtures",
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(model.join("tiny_whisper").join("preprocessor_config.json"))
        .unwrap();
    let lm = LogMel::from_preprocessor_json(&text).unwrap();
    assert_eq!(
        (lm.frames(), lm.n_mels, lm.window_samples),
        (100, 80, 16_000)
    );
    let pcm = decode(&std::fs::read(fixture("speech.wav")).unwrap()).unwrap();
    let got = lm.features(&pcm.samples[..16_000]);
    let file = WeightFile::open(model.join("tiny_whisper_ref.safetensors")).unwrap();
    let want = load_f32(&file, &DequantRegistry::with_defaults(), "features_a").unwrap();
    let mut worst = 0.0f32;
    for t in 0..100 {
        for m in 0..80 {
            worst = worst.max((got[t * 80 + m] - want[m * 100 + t]).abs());
        }
    }
    assert!(worst < 1e-4, "{worst}");
    // Longer audio comes in windows of that length.
    assert_eq!(lm.windows(&pcm.samples).count(), 3);
}

/// Qwen3-ASR's features of a whole clip (no 30 s window), against its
/// feature extractor (attunellm-model's make_qwen3_asr_fixtures.py).
#[test]
fn whole_clip_features_match_qwen3_asr_s_extractor() {
    let model: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "attunellm-model",
        "tests",
        "fixtures",
    ]
    .iter()
    .collect();
    let pcm = decode(&std::fs::read(fixture("speech.wav")).unwrap()).unwrap();
    let lm = LogMel::whisper(128, 30);
    let (got, frames) = lm.features_whole(&pcm.samples, 8000, 100);
    assert_eq!((frames, got.len()), (250, 300 * 128));
    let file = WeightFile::open(model.join("tiny_qwen3_asr_ref.safetensors")).unwrap();
    let want = load_f32(&file, &DequantRegistry::with_defaults(), "features_a").unwrap();
    let mut worst = 0.0f32;
    for t in 0..300 {
        for m in 0..128 {
            worst = worst.max((got[t * 128 + m] - want[m * 300 + t]).abs());
        }
    }
    println!("whole clip: largest difference {worst:.2e}");
    assert!(worst < 1e-4, "{worst}");
    // A clip under half a second is padded to it.
    let (short, frames) = lm.features_whole(&pcm.samples[..1000], 8000, 100);
    assert_eq!((frames, short.len()), (50, 100 * 128));
}
