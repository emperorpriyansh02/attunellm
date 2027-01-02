//! Voxtral against transformers: the tiny random Voxtral of
//! make_voxtral_fixtures.py, on the CPU in f32. A clip of one window and one
//! of two (40 s), each in one prompt.

use std::path::PathBuf;
use std::sync::Arc;

use attunellm_core::{
    Dtype, Event, Media, Piece, PieceKind, Precision, Request, SamplingParams, Scheduler,
    SchedulerConfig, load_f32, media_token,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaWeights, TowerWeights, VoxtralConfig};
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

/// A prompt with a clip: the reference's features are [bins][frames], ours
/// frame by frame.
fn clip(file: &WeightFile, json: &serde_json::Value, key: &str) -> (Vec<u32>, Media) {
    let mel_major = tensor(file, &format!("features_{key}"));
    let frames = json[key]["frames"].as_u64().unwrap() as usize;
    let mut features = vec![0.0; frames * MELS];
    for m in 0..MELS {
        for t in 0..frames {
            features[t * MELS + m] = mel_major[m * frames + t];
        }
    }
    let mut prompt: Vec<u32> = serde_json::from_value(json[key]["prompt"].clone()).unwrap();
    let audio = config().audio_token;
    let at = prompt.iter().position(|&t| t == audio).unwrap();
    let tokens = prompt.iter().filter(|&&t| t == audio).count();
    let id = key.bytes().map(u64::from).sum();
    for (i, t) in prompt[at..at + tokens].iter_mut().enumerate() {
        *t = media_token(id, i);
    }
    let piece = Piece {
        kind: PieceKind::Sound,
        from: 0,
        rows: frames,
        width: MELS,
        at,
        tokens,
        key: id,
    };
    let media = Media {
        features,
        pieces: vec![piece],
        splits: true,
        ..Media::default()
    };
    (prompt, media)
}

fn config() -> VoxtralConfig {
    VoxtralConfig::from_json(
        &std::fs::read_to_string(fixture("tiny_voxtral").join("config.json")).unwrap(),
    )
    .unwrap()
}

/// With room for `max_tokens` tokens a step.
fn model(max_tokens: usize) -> Llama<CpuBackend> {
    let dir = fixture("tiny_voxtral");
    let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let registry = DequantRegistry::with_defaults();
    let layout = KvLayout {
        page_size: 16,
        pages: 128,
        max_batch: 4,
        max_tokens,
        max_context: 1024,
        host_bytes: 0,
        near_pages: None,
        fit: None,
    };
    let (c, precision) = (config().text, Precision::all(Dtype::F32));
    let w = LlamaWeights::load(&file, &registry, &c).unwrap();
    let ear = TowerWeights::load(&file, &registry, &text)
        .unwrap()
        .unwrap();
    assert!(ear.values() > 0);
    let ear = ear.build(&CpuBackend, precision, max_tokens).unwrap();
    let mut m = Llama::with_precision(CpuBackend, c, &w, layout, precision).unwrap();
    m.set_tower(ear).unwrap();
    m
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
    let text = std::fs::read_to_string(fixture("tiny_voxtral").join("config.json")).unwrap();
    let weights = WeightFile::open(fixture("tiny_voxtral").join("model.safetensors")).unwrap();
    let registry = DequantRegistry::with_defaults();
    let ear = TowerWeights::load(&weights, &registry, &text).unwrap();
    let mut ear = (ear.unwrap())
        .build(&CpuBackend, Precision::all(Dtype::F32), 16)
        .unwrap();
    for key in ["a", "b"] {
        let (_, media) = clip(&file, &json, key);
        let want = tensor(&file, &format!("audio_{key}"));
        let got = ear
            .make(&CpuBackend, &media.pieces[0], &media.features)
            .unwrap();
        let off = got.iter().zip(&want).map(|(x, y)| (x - y).abs());
        let diff = off.fold(0.0, f32::max);
        println!("{key}: projected rows within {diff:.2e}");
        assert!(diff < 1e-4, "{key}: {diff}");
    }
}

/// Both clips at once, whole in a step and a hundred tokens at a time.
#[test]
fn greedy_tokens_match_transformers_for_one_and_two_windows() {
    let (file, json) = reference();
    for max_tokens in [1600, 100] {
        let mut m = model(max_tokens);
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        let keys = ["a", "b"];
        for (id, key) in keys.into_iter().enumerate() {
            let (prompt, media) = clip(&file, &json, key);
            s.submit(Request {
                id,
                prompt,
                max_new: 12,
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
            let want: Vec<u32> = serde_json::from_value(json[key]["tokens"].clone()).unwrap();
            assert_eq!(out[id], want, "{key}, steps of {max_tokens}");
        }
    }
}
