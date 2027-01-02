//! Voxtral against transformers: the tiny random Voxtral of
//! make_voxtral_fixtures.py, on the CPU in f32. A clip of one window and one
//! of two (40 s), each in one prompt.

use std::path::PathBuf;
use std::sync::Arc;

use attunellm_core::{
    Dtype, Event, Media, Precision, Request, SamplingParams, Scheduler, SchedulerConfig, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Voxtral, VoxtralConfig, VoxtralWeights};
use attunellm_quant::DequantRegistry;

const MELS: usize = 128;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn reference() -> (WeightFile, serde_json::Value) {
    let file = WeightFile::open(fixture("tiny_voxtral_ref.safetensors")).unwrap();
    let json =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_voxtral_ref.json")).unwrap())
            .unwrap();
    (file, json)
}

fn tensor(file: &WeightFile, name: &str) -> Vec<f32> {
    load_f32(file, &DequantRegistry::with_defaults(), name).unwrap()
}

/// The reference's features are [bins][frames]; a clip's are frame by frame.
fn clip(file: &WeightFile, json: &serde_json::Value, key: &str) -> Media {
    let mel_major = tensor(file, &format!("features_{key}"));
    let frames = json[key]["frames"].as_u64().unwrap() as usize;
    let mut features = vec![0.0; frames * MELS];
    for m in 0..MELS {
        for t in 0..frames {
            features[t * MELS + m] = mel_major[m * frames + t];
        }
    }
    Media {
        features,
        frames,
        bins: MELS,
        pieces: Vec::new(),
        whole_prompt: false,
        splits: false,
    }
}

fn config() -> VoxtralConfig {
    VoxtralConfig::from_json(
        &std::fs::read_to_string(fixture("tiny_voxtral").join("config.json")).unwrap(),
    )
    .unwrap()
}

fn model() -> Voxtral<CpuBackend> {
    let c = config();
    let file = WeightFile::open(fixture("tiny_voxtral").join("model.safetensors")).unwrap();
    let w = VoxtralWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    let layout = KvLayout {
        page_size: 16,
        pages: 128,
        max_batch: 4,
        max_tokens: 1600,
        max_context: 1024,
        host_bytes: 0,
        near_pages: None,
        fit: None,
    };
    Voxtral::new(CpuBackend, c, &w, layout, Precision::all(Dtype::F32), 2, 2).unwrap()
}

#[test]
fn reads_the_config() {
    let c = config();
    assert_eq!(
        (c.group, c.tokens_per_window(), c.audio_token),
        (4, 375, 24)
    );
    assert_eq!(
        (c.encoder.d_model, c.encoder.ffn, c.encoder.n_mels),
        (32, 128, 128)
    );
    assert_eq!(c.text.hidden_size, 48);
}

#[test]
fn the_projected_rows_match_transformers() {
    let (file, json) = reference();
    let mut m = model();
    for key in ["a", "b"] {
        let media = clip(&file, &json, key);
        let got = m.audio_rows(&[&media]).unwrap().to_vec();
        let want = tensor(&file, &format!("audio_{key}"));
        assert_eq!(got.len(), want.len(), "{key}");
        let diff = got
            .iter()
            .zip(&want)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        println!("{key}: projected rows within {diff:.2e}");
        assert!(diff < 1e-4, "{key}: {diff}");
    }
}

#[test]
fn greedy_tokens_match_transformers_for_one_and_two_windows() {
    let (file, json) = reference();
    let mut m = model();
    let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
    let keys = ["a", "b"];
    for (id, key) in keys.into_iter().enumerate() {
        let prompt: Vec<u32> = serde_json::from_value(json[key]["prompt"].clone()).unwrap();
        s.submit(Request {
            id,
            prompt,
            max_new: 12,
            stop: vec![2],
            sampling: SamplingParams::default(),
            media: Some(Arc::new(clip(&file, &json, key))),
        })
        .unwrap();
    }
    let mut out = vec![Vec::new(); keys.len()];
    while !s.is_idle() {
        for e in s.step(&mut m).unwrap() {
            if let Event::Finished { id, tokens, .. } = e {
                out[*id] = tokens.clone();
            }
        }
    }
    for (id, key) in keys.into_iter().enumerate() {
        let want: Vec<u32> = serde_json::from_value(json[key]["tokens"].clone()).unwrap();
        assert_eq!(out[id], want, "{key}");
    }
}
