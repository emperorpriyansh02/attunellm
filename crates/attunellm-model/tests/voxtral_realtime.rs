//! Voxtral Realtime against transformers: the tiny random model of
//! make_voxtral_realtime_fixtures.py, on the CPU in f32. One clip is read at
//! once; the other, of 44 s with what it is padded with, in three parts, whose
//! encoder's cache goes round its ring.

use std::path::PathBuf;
use std::sync::Arc;

use attunellm_core::{
    Dtype, Event, Media, Precision, Request, SamplingParams, Scheduler, SchedulerConfig, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, VoxtralRealtime, VoxtralRealtimeConfig, VoxtralRealtimeWeights};
use attunellm_quant::DequantRegistry;

const MELS: usize = 128;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn reference() -> (WeightFile, serde_json::Value) {
    let file = WeightFile::open(fixture("tiny_voxtral_realtime_ref.safetensors")).unwrap();
    let text = std::fs::read_to_string(fixture("tiny_voxtral_realtime_ref.json")).unwrap();
    (file, serde_json::from_str(&text).unwrap())
}

fn tensor(file: &WeightFile, name: &str) -> Vec<f32> {
    load_f32(file, &DequantRegistry::with_defaults(), name).unwrap()
}

/// The reference's features are [bins][frames]; a clip's are frame by frame.
fn clip(file: &WeightFile, key: &str) -> Media {
    let by_bin = tensor(file, &format!("features_{key}"));
    let frames = by_bin.len() / MELS;
    let features = (0..frames)
        .flat_map(|t| by_bin.iter().skip(t).step_by(frames).copied())
        .collect();
    Media {
        features,
        frames,
        bins: MELS,
        ..Media::default()
    }
}

fn model() -> VoxtralRealtime<CpuBackend> {
    let dir = fixture("tiny_voxtral_realtime");
    let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
    assert!(VoxtralRealtimeConfig::is_realtime(&text));
    let c = VoxtralRealtimeConfig::from_json(&text).unwrap();
    assert_eq!((c.group, c.frames_per_token, c.delay), (4, 8, 6));
    assert_eq!(c.encoder.sliding_window, Some(20));
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let w = VoxtralRealtimeWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    let layout = KvLayout {
        page_size: 16,
        pages: 128,
        max_batch: 4,
        max_tokens: 64,
        max_context: 1024,
        host_bytes: 0,
        near_pages: None,
        fit: None,
    };
    VoxtralRealtime::new(CpuBackend, c, &w, layout, Precision::all(Dtype::F32), 2).unwrap()
}

#[test]
fn a_clip_s_rows_match_transformers() {
    let (file, _) = reference();
    let mut m = model();
    for key in ["a", "b"] {
        let got = m.rows(&clip(&file, key)).unwrap();
        let want = tensor(&file, &format!("rows_{key}"));
        assert_eq!(got.len(), want.len(), "{key}");
        let off = got.iter().zip(&want).map(|(x, y)| (x - y).abs());
        let (at, worst) = off
            .enumerate()
            .fold((0, 0.0), |w, x| if x.1 > w.1 { x } else { w });
        println!("{key}: rows within {worst:.2e} (row {})", at / 48);
        assert!(worst < 2e-4, "{key}: {worst} in row {}", at / 48);
    }
}

/// Both clips at once, in one batch: each writes as long as it has sound.
#[test]
fn what_is_written_down_matches_transformers() {
    let (file, json) = reference();
    let mut m = model();
    let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
    let keys = ["a", "b"];
    let ids = |v: &serde_json::Value| -> Vec<u32> { serde_json::from_value(v.clone()).unwrap() };
    for (id, key) in keys.into_iter().enumerate() {
        let (prompt, media) = (ids(&json[key]["prompt"]), clip(&file, key));
        s.submit(Request {
            id,
            max_new: media.frames / 8 - prompt.len(),
            prompt,
            stop: vec![2],
            sampling: SamplingParams::default(),
            media: Some(Arc::new(media)),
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
        assert!(out[id] == ids(&json[key]["tokens"]), "{key}: {:?}", out[id]);
    }
}
