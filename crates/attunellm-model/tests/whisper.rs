//! Whisper against Hugging Face transformers: the tiny random model of
//! make_whisper_fixtures.py (2 + 2 layers, 1 s windows), on the CPU in f32.

use std::path::PathBuf;
use std::sync::Arc;

use attunellm_core::{
    Dtype, Event, Media, Precision, Request, SamplingParams, Scheduler, SchedulerConfig, SeqChunk,
    load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Whisper, WhisperConfig, WhisperLayout, WhisperWeights};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;
const D: usize = 64;
const VOCAB: usize = 96;
const SOURCE: usize = 50;
const FRAMES: usize = 100;
const MELS: usize = 80;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn reference() -> (WeightFile, serde_json::Value) {
    let file = WeightFile::open(fixture("tiny_whisper_ref.safetensors")).unwrap();
    let json =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_whisper_ref.json")).unwrap())
            .unwrap();
    (file, json)
}

fn tensor(file: &WeightFile, name: &str) -> Vec<f32> {
    load_f32(file, &DequantRegistry::with_defaults(), name).unwrap()
}

/// A window's features as the model reads them: transformers keeps them
/// mel-major ([bins][frames]); `Media` is frame-major.
fn media(file: &WeightFile, key: &str) -> Media {
    let mel_major = tensor(file, &format!("features_{key}"));
    let mut features = vec![0.0; FRAMES * MELS];
    for m in 0..MELS {
        for t in 0..FRAMES {
            features[t * MELS + m] = mel_major[m * FRAMES + t];
        }
    }
    Media {
        features,
        frames: FRAMES,
        bins: MELS,
        pieces: Vec::new(),
        whole_prompt: false,
        splits: false,
        places: 0,
    }
}

fn model() -> Whisper<CpuBackend> {
    let dir = fixture("tiny_whisper");
    let config =
        WhisperConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap())
            .unwrap();
    assert_eq!((config.d_model, config.frames()), (D, FRAMES));
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let weights = WhisperWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    let layout = WhisperLayout {
        page_size: 16,
        max_batch: 4,
        max_tokens: 64,
        max_media: 2,
    };
    Whisper::new(
        CpuBackend,
        config,
        &weights,
        layout,
        Precision::all(Dtype::F32),
    )
    .unwrap()
}

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn chunk<'a>(
    tokens: &'a [u32],
    pos: usize,
    pages: &'a [u32],
    slot: usize,
    media: Option<&'a Media>,
) -> SeqChunk<'a> {
    SeqChunk {
        tokens,
        pos,
        pages,
        near: None,
        slot,
        media,
        prompt_len: 0,
        outs: 1,
    }
}

fn forced(json: &serde_json::Value) -> Vec<u32> {
    serde_json::from_value(json["forced"].clone()).unwrap()
}

#[test]
fn the_encoder_matches_transformers() {
    let (file, _) = reference();
    let mut m = model();
    let (a, b) = (media(&file, "a"), media(&file, "b"));
    let both = m.encode(&[&a, &b]).unwrap().to_vec();
    assert_eq!(both.len(), 2 * SOURCE * D);
    for (i, key) in ["a", "b"].into_iter().enumerate() {
        let want = tensor(&file, &format!("encoder_{key}"));
        let diff = max_difference(&both[i * SOURCE * D..(i + 1) * SOURCE * D], &want);
        println!("encoder {key}: largest difference {diff:.2e}");
        assert!(diff < TOLERANCE, "{key}: {diff}");
    }
    // One window alone gives the same as beside another.
    let alone = m.encode(&[&b]).unwrap().to_vec();
    assert!(max_difference(&alone, &both[SOURCE * D..]) < 1e-6);
}

#[test]
fn every_position_s_logits_match_transformers_token_by_token_and_at_once() {
    let (file, json) = reference();
    let mut m = model();
    let a = media(&file, "a");
    let want = tensor(&file, "logits_a");
    let tokens = forced(&json);
    let pages = [0u32];
    // One token a step: the first brings the audio.
    let mut worst = 0.0f32;
    for (i, t) in tokens.iter().enumerate() {
        let audio = (i == 0).then_some(&a);
        let got = m
            .step_logits(&[chunk(std::slice::from_ref(t), i, &pages, 0, audio)])
            .unwrap()
            .to_vec();
        worst = worst.max(max_difference(&got, &want[i * VOCAB..(i + 1) * VOCAB]));
    }
    println!("token by token: largest difference {worst:.2e}");
    assert!(worst < TOLERANCE, "{worst}");
    // The whole sequence as one chunk, in another slot.
    let got = m
        .step_logits(&[chunk(&tokens, 0, &[1], 1, Some(&a))])
        .unwrap()
        .to_vec();
    let n = tokens.len();
    assert!(max_difference(&got, &want[(n - 1) * VOCAB..]) < TOLERANCE);
}

#[test]
fn sequences_in_one_step_each_hear_their_own_audio() {
    let (file, json) = reference();
    let mut m = model();
    let (a, b) = (media(&file, "a"), media(&file, "b"));
    let (want_a, want_b) = (tensor(&file, "logits_a"), tensor(&file, "logits_b"));
    let tokens = forced(&json);
    let rows = |w: &[f32], i: usize| w[i * VOCAB..(i + 1) * VOCAB].to_vec();
    let got = m
        .step_logits(&[
            chunk(&tokens[..4], 0, &[2], 3, Some(&a)),
            chunk(&tokens[..2], 0, &[0], 0, Some(&b)),
        ])
        .unwrap()
        .to_vec();
    assert!(max_difference(&got[..VOCAB], &rows(&want_a, 3)) < TOLERANCE);
    assert!(max_difference(&got[VOCAB..], &rows(&want_b, 1)) < TOLERANCE);
    // Then both continue, b first this time.
    let got = m
        .step_logits(&[
            chunk(&tokens[2..3], 2, &[0], 0, None),
            chunk(&tokens[4..5], 4, &[2], 3, None),
        ])
        .unwrap()
        .to_vec();
    assert!(max_difference(&got[..VOCAB], &rows(&want_b, 2)) < TOLERANCE);
    assert!(max_difference(&got[VOCAB..], &rows(&want_a, 4)) < TOLERANCE);
}

/// Runs every request to its end; returns each one's new tokens by id.
fn run(m: &mut Whisper<CpuBackend>, requests: Vec<Request>) -> Vec<Vec<u32>> {
    let mut s = Scheduler::new(SchedulerConfig::for_model(m));
    let n = requests.len();
    for r in requests {
        s.submit(r).unwrap();
    }
    let mut out = vec![Vec::new(); n];
    while !s.is_idle() {
        for e in s.step(m).unwrap() {
            if let Event::Finished { id, tokens, .. } = e {
                out[*id] = tokens.clone();
            }
        }
    }
    out
}

fn request(id: usize, prompt: &[u32], max_new: usize, audio: Media) -> Request {
    Request {
        id,
        prompt: prompt.to_vec(),
        max_new,
        stop: Vec::new(),
        sampling: SamplingParams::default(),
        media: Some(Arc::new(audio)),
    }
}

#[test]
fn greedy_transcripts_through_the_scheduler_match_transformers() {
    let (file, json) = reference();
    let mut m = model();
    let prompt: Vec<u32> = serde_json::from_value(json["prompt"].clone()).unwrap();
    let want =
        |key: &str| -> Vec<u32> { serde_json::from_value(json["greedy_12"][key].clone()).unwrap() };
    // Twice the same audio and prompt: the second must not reuse the
    // first's cached pages (they hold keys made from that audio).
    let out = run(
        &mut m,
        vec![
            request(0, &prompt, 12, media(&file, "a")),
            request(1, &prompt, 12, media(&file, "b")),
            request(2, &prompt, 12, media(&file, "a")),
        ],
    );
    assert_eq!(out[0], want("a"));
    assert_eq!(out[1], want("b"));
    assert_eq!(out[2], want("a"));
}

#[test]
fn suppressed_tokens_are_never_written_and_begin_ones_not_first() {
    let (file, json) = reference();
    let mut m = model();
    let prompt: Vec<u32> = serde_json::from_value(json["prompt"].clone()).unwrap();
    let greedy: Vec<u32> = serde_json::from_value(json["greedy_12"]["a"].clone()).unwrap();
    // The usual first token is begin-suppressed; another usual one always.
    let (first, other) = (greedy[0], greedy[1]);
    assert_ne!(first, other);
    m.set_suppression(&[other], &[first]).unwrap();
    let out = run(&mut m, vec![request(0, &prompt, 12, media(&file, "a"))]);
    assert_ne!(out[0][0], first);
    assert!(!out[0].contains(&other));
    // Which is the best of the rest at the first step.
    let logits = tensor(&file, "logits_a");
    let row = &logits[3 * VOCAB..4 * VOCAB];
    let best = (0..VOCAB as u32)
        .filter(|&t| t != first && t != other)
        .max_by(|&x, &y| row[x as usize].total_cmp(&row[y as usize]))
        .unwrap();
    assert_eq!(out[0][0], best);
}

#[test]
fn a_sequence_must_start_with_its_audio() {
    let (file, _) = reference();
    let mut m = model();
    let a = media(&file, "a");
    assert!(m.step(&[chunk(&[1], 0, &[0], 0, None)]).is_err());
    // A slot that never heard its audio cannot continue.
    assert!(m.step(&[chunk(&[5], 1, &[0], 0, None)]).is_err());
    // Audio only comes first.
    assert!(m.step(&[chunk(&[5], 1, &[0], 0, Some(&a))]).is_err());
    let wrong = Media {
        frames: FRAMES - 1,
        features: vec![0.0; (FRAMES - 1) * MELS],
        bins: MELS,
        pieces: Vec::new(),
        whole_prompt: false,
        splits: false,
        places: 0,
    };
    assert!(m.step(&[chunk(&[1], 0, &[0], 0, Some(&wrong))]).is_err());
    assert!(m.step(&[chunk(&[1], 0, &[0], 0, Some(&a))]).is_ok());
}
