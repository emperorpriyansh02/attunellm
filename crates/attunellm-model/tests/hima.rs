//! Hima against its own code: the tiny random Hima of make_hima_fixtures.py
//! (built and run with github.com/Prahaladha-Reddy/hima's `hear` and
//! `write`, converted by tools/convert_hima.py), on the CPU in f32.

use std::path::PathBuf;
use std::sync::Arc;

use attunellm_core::{
    Dtype, Event, Media, Precision, Request, SamplingParams, Scheduler, SchedulerConfig, cut_loop,
    load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{HimaConfig, HimaWeights, KvLayout, Qwen3Asr};
use attunellm_quant::DequantRegistry;

const MELS: usize = 128;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn reference() -> (WeightFile, serde_json::Value) {
    let file = WeightFile::open(fixture("tiny_hima_ref.safetensors")).unwrap();
    let json =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_hima_ref.json")).unwrap())
            .unwrap();
    (file, json)
}

fn tensor(file: &WeightFile, name: &str) -> Vec<f32> {
    load_f32(file, &DequantRegistry::with_defaults(), name).unwrap()
}

fn clip(file: &WeightFile, json: &serde_json::Value, key: &str) -> Media {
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

fn config() -> HimaConfig {
    HimaConfig::from_json(
        &std::fs::read_to_string(fixture("tiny_hima").join("config.json")).unwrap(),
    )
    .unwrap()
}

fn model() -> Qwen3Asr<CpuBackend> {
    let c = config();
    let file = WeightFile::open(fixture("tiny_hima").join("model.safetensors")).unwrap();
    let w = HimaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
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
    let mut m = Qwen3Asr::new(
        CpuBackend,
        c.as_qwen3_asr(),
        &w.tower,
        &w.bridge,
        &w.decoder,
        layout,
        Precision::all(Dtype::F32),
        2,
        8,
    )
    .unwrap();
    m.set_trailing_row(&w.now_write).unwrap();
    m
}

#[test]
fn reads_a_converted_folder() {
    let c = config();
    assert_eq!(
        (c.bos, c.eos, c.audio_token, c.bridge_hidden),
        (2, 1, 0, 40)
    );
    assert_eq!(c.tower.output_dim, 48);
    // As Hima's write: 1.5 pieces a row plus 8, at most 512.
    assert_eq!((c.limit(33), c.limit(22), c.limit(1000)), (57, 41, 512));
    assert_eq!(c.prompt(2, &[]), [2, 0, 0, 0]);
}

#[test]
fn the_bridged_rows_match_hima() {
    let (file, json) = reference();
    let mut m = model();
    let (a, b) = (clip(&file, &json, "a"), clip(&file, &json, "b"));
    let got = m.audio_rows(&[&a, &b], true).unwrap().to_vec();
    let want = [tensor(&file, "bridged_a"), tensor(&file, "bridged_b")].concat();
    let diff = got
        .iter()
        .zip(&want)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max);
    println!("bridged rows: largest difference {diff:.2e}");
    assert!(diff < 1e-4, "{diff}");
}

#[test]
fn hima_writes_the_same_pieces_with_its_guards() {
    let (file, json) = reference();
    let c = config();
    let mut m = model();
    let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
    let keys = ["a", "b"];
    let mut limits = Vec::new();
    for (id, key) in keys.into_iter().enumerate() {
        let rows = json[key]["rows"].as_u64().unwrap() as usize;
        limits.push(c.limit(rows));
        s.submit(Request {
            id,
            prompt: c.prompt(rows, &[]),
            max_new: c.limit(rows),
            stop: vec![c.eos],
            sampling: SamplingParams {
                stop_loops: true,
                ..SamplingParams::default()
            },
            media: Some(Arc::new(clip(&file, &json, key))),
        })
        .unwrap();
    }
    let mut out = vec![Vec::new(); 2];
    while !s.is_idle() {
        for e in s.step(&mut m).unwrap() {
            if let Event::Finished { id, tokens, .. } = e {
                out[*id] = tokens.clone();
            }
        }
    }
    for (id, key) in keys.into_iter().enumerate() {
        // What Hima's write keeps: no end token, a loop cut to one copy
        // unless the length guard stopped it first.
        let mut pieces = out[id].clone();
        if pieces.last() == Some(&c.eos) {
            pieces.pop();
        } else if pieces.len() < limits[id] {
            pieces = cut_loop(&pieces).to_vec();
        }
        let want: Vec<u32> = serde_json::from_value(json[key]["pieces"].clone()).unwrap();
        assert_eq!(pieces, want, "{key}: wrote {:?}", out[id]);
    }
}

/// Hima's release (`hima_asr`) against its own code: make_hima_asr_fixtures.py
/// built a tiny one with Hima's modeling_hima_asr.py, with a trimmed piece
/// table whose rows are shuffled tokenizer ids.
mod release {
    use super::*;

    fn reference() -> (WeightFile, serde_json::Value) {
        let file = WeightFile::open(fixture("tiny_hima_asr_ref.safetensors")).unwrap();
        let json = serde_json::from_str(
            &std::fs::read_to_string(fixture("tiny_hima_asr_ref.json")).unwrap(),
        )
        .unwrap();
        (file, json)
    }

    fn loaded() -> (HimaConfig, HimaWeights) {
        let dir = fixture("tiny_hima_asr");
        let mut c =
            HimaConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
        let w = HimaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
        c.set_keep_ids(w.keep_ids.clone()).unwrap();
        (c, w)
    }

    fn model(c: &HimaConfig, w: &HimaWeights) -> Qwen3Asr<CpuBackend> {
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
        let mut m = Qwen3Asr::new(
            CpuBackend,
            c.as_qwen3_asr(),
            &w.tower,
            &w.bridge,
            &w.decoder,
            layout,
            Precision::all(Dtype::F32),
            2,
            8,
        )
        .unwrap();
        m.set_trailing_row(&w.now_write).unwrap();
        m
    }

    #[test]
    fn reads_the_release_and_maps_ids_to_rows() {
        let (_, json) = reference();
        let (c, _) = loaded();
        assert!(c.release);
        let keep: Vec<u32> = serde_json::from_value(json["keep_ids"].clone()).unwrap();
        assert_eq!(c.keep_ids.as_deref(), Some(keep.as_slice()));
        for (row, &id) in keep.iter().enumerate() {
            assert_eq!((c.row_of(id), c.id_of(row as u32)), (row as u32, id));
        }
        assert_eq!(HimaConfig::label("hi").as_deref(), Some("<hindi native>"));
    }

    #[test]
    fn the_projected_rows_match_hima() {
        let (file, json) = reference();
        let (c, w) = loaded();
        let mut m = model(&c, &w);
        let (a, b) = (clip(&file, &json, "a"), clip(&file, &json, "b"));
        let got = m.audio_rows(&[&a, &b], true).unwrap().to_vec();
        let want = [tensor(&file, "projected_a"), tensor(&file, "projected_b")].concat();
        let diff = got
            .iter()
            .zip(&want)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        println!("projected rows: largest difference {diff:.2e}");
        assert!(diff < 1e-4, "{diff}");
    }

    #[test]
    fn hima_writes_the_same_pieces_with_and_without_a_label() {
        let (file, json) = reference();
        let (c, w) = loaded();
        let mut m = model(&c, &w);
        let label: Vec<u32> = serde_json::from_value(json["label"].clone()).unwrap();
        let cases = [("a", false), ("b", false), ("a", true), ("b", true)];
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        let mut limits = Vec::new();
        for (id, (key, labelled)) in cases.into_iter().enumerate() {
            let rows = json[key]["rows"].as_u64().unwrap() as usize;
            limits.push(c.limit(rows));
            s.submit(Request {
                id,
                prompt: c.prompt(rows, if labelled { &label } else { &[] }),
                max_new: c.limit(rows),
                stop: vec![c.row_of(c.eos)],
                sampling: SamplingParams {
                    stop_loops: true,
                    ..SamplingParams::default()
                },
                media: Some(Arc::new(clip(&file, &json, key))),
            })
            .unwrap();
        }
        let mut out = vec![Vec::new(); cases.len()];
        while !s.is_idle() {
            for e in s.step(&mut m).unwrap() {
                if let Event::Finished { id, tokens, .. } = e {
                    out[*id] = tokens.clone();
                }
            }
        }
        for (id, (key, labelled)) in cases.into_iter().enumerate() {
            let mut rows = out[id].clone();
            if rows.last() == Some(&c.row_of(c.eos)) {
                rows.pop();
            } else if rows.len() < limits[id] {
                rows = cut_loop(&rows).to_vec();
            }
            let pieces: Vec<u32> = rows.iter().map(|&r| c.id_of(r)).collect();
            let field = if labelled { "pieces_hi" } else { "pieces" };
            let want: Vec<u32> = serde_json::from_value(json[key][field].clone()).unwrap();
            assert_eq!(pieces, want, "{key} {field}: wrote {:?}", out[id]);
        }
    }
}
