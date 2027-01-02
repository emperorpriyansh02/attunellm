//! Qwen3-ASR against Hugging Face transformers: the tiny random model of
//! make_qwen3_asr_fixtures.py on the CPU in f32. Clip a is three chunks
//! (attention windows of 26 and 7 rows), clip b five (26, 26, 4).

use std::path::PathBuf;
use std::sync::Arc;

use attunellm_core::{
    Dtype, Event, Media, Precision, Request, SamplingParams, Scheduler, SchedulerConfig, SeqChunk,
    load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{
    AudioTowerWeights, KvLayout, LlamaWeights, ProjectorWeights, Qwen3Asr, Qwen3AsrConfig,
};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;
const VOCAB: usize = 96;
const MELS: usize = 128;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn reference() -> (WeightFile, serde_json::Value) {
    let file = WeightFile::open(fixture("tiny_qwen3_asr_ref.safetensors")).unwrap();
    let json =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_qwen3_asr_ref.json")).unwrap())
            .unwrap();
    (file, json)
}

fn tensor(file: &WeightFile, name: &str) -> Vec<f32> {
    load_f32(file, &DequantRegistry::with_defaults(), name).unwrap()
}

/// A clip's real frames, frame-major (transformers keeps them mel-major and
/// padded to whole chunks).
fn media(file: &WeightFile, json: &serde_json::Value, key: &str) -> Media {
    let padded = tensor(file, &format!("features_{key}"));
    let total = padded.len() / MELS;
    let frames = json[key]["frames"].as_u64().unwrap() as usize;
    let mut features = vec![0.0; frames * MELS];
    for m in 0..MELS {
        for t in 0..frames {
            features[t * MELS + m] = padded[m * total + t];
        }
    }
    Media {
        features,
        frames,
        bins: MELS,
        pieces: Vec::new(),
        whole_prompt: false,
        splits: false,
        places: 0,
    }
}

fn model() -> Qwen3Asr<CpuBackend> {
    let dir = fixture("tiny_qwen3_asr");
    let config =
        Qwen3AsrConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap())
            .unwrap();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let registry = DequantRegistry::with_defaults();
    let tower =
        AudioTowerWeights::load(&file, &registry, &config.tower, "model.audio_tower.").unwrap();
    let projector = ProjectorWeights::load(
        &file,
        &registry,
        &config.tower,
        "model.multi_modal_projector.",
    )
    .unwrap();
    let decoder = LlamaWeights::load(&file, &registry, &config.text).unwrap();
    let layout = KvLayout {
        page_size: 16,
        pages: 64,
        max_batch: 4,
        max_tokens: 160,
        max_context: 256,
        host_bytes: 0,
        near_pages: None,
        fit: None,
    };
    Qwen3Asr::new(
        CpuBackend,
        config,
        &tower,
        &projector,
        &decoder,
        layout,
        Precision::all(Dtype::F32),
        2,
        8,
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

fn prompt(json: &serde_json::Value, key: &str) -> Vec<u32> {
    serde_json::from_value(json[key]["prompt"].clone()).unwrap()
}

#[test]
fn the_tower_and_projector_match_transformers() {
    let (file, json) = reference();
    let mut m = model();
    let (a, b) = (media(&file, &json, "a"), media(&file, &json, "b"));
    for projected in [false, true] {
        let name = if projected { "audio" } else { "tower" };
        let both = m.audio_rows(&[&a, &b], projected).unwrap().to_vec();
        let want = [
            tensor(&file, &format!("{name}_a")),
            tensor(&file, &format!("{name}_b")),
        ]
        .concat();
        let diff = max_difference(&both, &want);
        println!("{name}: largest difference {diff:.2e}");
        assert!(diff < TOLERANCE, "{name}: {diff}");
        // One clip alone gives the same as beside the other.
        let alone = m.audio_rows(&[&b], projected).unwrap().to_vec();
        assert!(max_difference(&alone, &want[want.len() - alone.len()..]) < 1e-5);
    }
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

#[test]
fn logits_after_the_audio_match_transformers() {
    let (file, json) = reference();
    let mut m = model();
    let a = media(&file, &json, "a");
    let want = tensor(&file, "logits_a");
    let p = prompt(&json, "a");
    let n = p.len();
    let pages = [0u32, 1, 2];
    // The prompt up to its second-last token with the audio, then one
    // token at a time.
    let mut worst = 0.0f32;
    let got = m
        .step_logits(&[chunk(&p[..n - 3], 0, &pages, 0, Some(&a))])
        .unwrap()
        .to_vec();
    worst = worst.max(max_difference(
        &got,
        &want[(n - 4) * VOCAB..(n - 3) * VOCAB],
    ));
    for i in n - 3..n {
        let got = m
            .step_logits(&[chunk(&p[i..i + 1], i, &pages, 0, None)])
            .unwrap()
            .to_vec();
        worst = worst.max(max_difference(&got, &want[i * VOCAB..(i + 1) * VOCAB]));
    }
    println!("logits: largest difference {worst:.2e}");
    assert!(worst < TOLERANCE, "{worst}");
}

#[test]
fn two_clips_in_one_step_each_take_their_own_rows() {
    let (file, json) = reference();
    let mut m = model();
    let (a, b) = (media(&file, &json, "a"), media(&file, &json, "b"));
    let (pa, pb) = (prompt(&json, "a"), prompt(&json, "b"));
    let (wa, wb) = (tensor(&file, "logits_a"), tensor(&file, "logits_b"));
    let got = m
        .step_logits(&[
            chunk(&pb, 0, &[3, 4, 5, 6], 1, Some(&b)),
            chunk(&pa, 0, &[0, 1, 2], 0, Some(&a)),
        ])
        .unwrap()
        .to_vec();
    let last = |w: &[f32], n: usize| w[(n - 1) * VOCAB..n * VOCAB].to_vec();
    assert!(max_difference(&got[..VOCAB], &last(&wb, pb.len())) < TOLERANCE);
    assert!(max_difference(&got[VOCAB..], &last(&wa, pa.len())) < TOLERANCE);
}

#[test]
fn greedy_through_the_scheduler_matches_transformers() {
    let (file, json) = reference();
    let mut m = model();
    let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
    for (id, key) in ["a", "b", "a"].into_iter().enumerate() {
        s.submit(Request {
            id,
            prompt: prompt(&json, key),
            max_new: 10,
            stop: Vec::new(),
            sampling: SamplingParams::default(),
            media: Some(Arc::new(media(&file, &json, key))),
        })
        .unwrap();
    }
    let mut out = vec![Vec::new(); 3];
    while !s.is_idle() {
        for e in s.step(&mut m).unwrap() {
            if let Event::Finished { id, tokens, .. } = e {
                out[*id] = tokens.clone();
            }
        }
    }
    for (id, key) in ["a", "b", "a"].into_iter().enumerate() {
        let want: Vec<u32> = serde_json::from_value(json[key]["greedy_10"].clone()).unwrap();
        assert_eq!(out[id], want, "{key}");
    }
}

#[test]
fn audio_tokens_must_match_the_clip() {
    let (file, json) = reference();
    let mut m = model();
    let a = media(&file, &json, "a");
    let mut p = prompt(&json, "a");
    // One audio token short.
    let at = p.iter().position(|&t| t == 90).unwrap();
    p.remove(at);
    assert!(m.step(&[chunk(&p, 0, &[0, 1, 2], 0, Some(&a))]).is_err());
    // Audio tokens with no audio.
    let full = prompt(&json, "a");
    assert!(m.step(&[chunk(&full, 0, &[0, 1, 2], 0, None)]).is_err());
}
