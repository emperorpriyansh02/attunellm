//! Speech models on the GPU: im2col and write against the CPU, then the tiny
//! Whisper (attunellm-model's make_whisper_fixtures.py) against transformers.
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::sync::Arc;

use attunellm_core::{
    Backend, Conv1d, Dtype, Event, Media, Precision, Request, SamplingParams, Scheduler,
    SchedulerConfig, SeqChunk, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_cuda::CudaBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Whisper, WhisperConfig, WhisperLayout, WhisperWeights};
use attunellm_quant::DequantRegistry;

const VOCAB: usize = 96;
const FRAMES: usize = 100;
const MELS: usize = 80;

fn data(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
        })
        .collect()
}

fn gpu() -> CudaBackend {
    CudaBackend::new().expect("a CUDA GPU")
}

fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn im2col_matches_the_cpu() {
    let g = gpu();
    // Whisper's stem (both layers, large-v3's 128 bins and d_model 1280,
    // two windows), and odd small shapes.
    let shapes = [
        (3000, 128, 1, 2),
        (3000, 1280, 2, 2),
        (7, 3, 1, 3),
        (8, 5, 2, 1),
    ];
    for (rows, channels, stride, batch) in shapes {
        let conv = Conv1d {
            rows,
            channels,
            kernel: 3,
            stride,
            pad: 1,
        };
        let x = data(batch * rows * channels, rows as u64);
        let n = batch * conv.out_rows().unwrap() * conv.width();
        let mut want = vec![f32::NAN; n];
        CpuBackend.im2col(&x, conv, batch, &mut want).unwrap();
        let xg = g.upload(&x).unwrap();
        let mut out = g.upload(&vec![f32::NAN; n]).unwrap();
        g.im2col(&xg, conv, batch, &mut out).unwrap();
        let mut got = vec![0.0; n];
        g.download(&out, &mut got).unwrap();
        println!("im2col {conv:?} × {batch}: {} values", got.len());
        assert_eq!(got, want, "{conv:?}");
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn write_puts_host_values_into_a_buffer() {
    let g = gpu();
    let mut buf = g.upload(&[9.0; 8]).unwrap();
    g.write(&[1.0, 2.0, 3.0], &mut buf).unwrap();
    let mut got = vec![0.0; 8];
    g.download(&buf, &mut got).unwrap();
    assert_eq!(got, [1.0, 2.0, 3.0, 9.0, 9.0, 9.0, 9.0, 9.0]);
    assert!(g.write(&[0.0; 9], &mut buf).is_err());
}

fn fixture(name: &str) -> PathBuf {
    [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "attunellm-model",
        "tests",
        "fixtures",
        name,
    ]
    .iter()
    .collect()
}

fn tensor(file: &WeightFile, name: &str) -> Vec<f32> {
    load_f32(file, &DequantRegistry::with_defaults(), name).unwrap()
}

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

fn whisper(precision: Precision) -> Whisper<CudaBackend> {
    let dir = fixture("tiny_whisper");
    let config =
        WhisperConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap())
            .unwrap();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let weights = WhisperWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    let layout = WhisperLayout {
        page_size: 16,
        max_batch: 4,
        max_tokens: 64,
        max_media: 2,
    };
    Whisper::new(gpu(), config, &weights, layout, precision).unwrap()
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn tiny_whisper_on_the_gpu_matches_transformers() {
    let file = WeightFile::open(fixture("tiny_whisper_ref.safetensors")).unwrap();
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_whisper_ref.json")).unwrap())
            .unwrap();
    let forced: Vec<u32> = serde_json::from_value(json["forced"].clone()).unwrap();
    let prompt: Vec<u32> = serde_json::from_value(json["prompt"].clone()).unwrap();
    let (a, b) = (media(&file, "a"), media(&file, "b"));
    for (precision, tolerance) in [
        (Precision::all(Dtype::F32), 1e-3),
        (Precision::all(Dtype::F16), 0.25),
    ] {
        let mut m = whisper(precision);
        let enc = m.encode(&[&a, &b]).unwrap().to_vec();
        let want: Vec<f32> = [tensor(&file, "encoder_a"), tensor(&file, "encoder_b")].concat();
        let diff = largest_difference(&enc, &want);
        println!("{precision:?} encoder: largest difference {diff:.2e}");
        assert!(diff < tolerance, "{diff}");
        // Every position's logits, one token a step, two sequences at once.
        let (la, lb) = (tensor(&file, "logits_a"), tensor(&file, "logits_b"));
        let mut worst = 0.0f32;
        for (i, t) in forced.iter().enumerate() {
            let first = i == 0;
            let chunks = [
                SeqChunk {
                    tokens: std::slice::from_ref(t),
                    pos: i,
                    pages: &[0],
                    near: None,
                    slot: 0,
                    media: first.then_some(&a),
                    prompt_len: 0,
                    outs: 1,
                },
                SeqChunk {
                    tokens: std::slice::from_ref(t),
                    pos: i,
                    pages: &[1],
                    near: None,
                    slot: 1,
                    media: first.then_some(&b),
                    prompt_len: 0,
                    outs: 1,
                },
            ];
            let got = m.step_logits(&chunks).unwrap();
            let row = |w: &[f32]| w[i * VOCAB..(i + 1) * VOCAB].to_vec();
            worst = worst
                .max(largest_difference(&got[..VOCAB], &row(&la)))
                .max(largest_difference(&got[VOCAB..], &row(&lb)));
        }
        println!("{precision:?} logits: largest difference {worst:.2e}");
        assert!(worst < tolerance, "{worst}");
    }
    // Greedy through the scheduler, in f32, gives transformers' tokens.
    let mut m = whisper(Precision::all(Dtype::F32));
    let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
    for (id, audio) in [a, b].into_iter().enumerate() {
        s.submit(Request {
            id,
            prompt: prompt.clone(),
            max_new: 12,
            stop: Vec::new(),
            sampling: SamplingParams::default(),
            media: Some(Arc::new(audio)),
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
    for (id, key) in ["a", "b"].into_iter().enumerate() {
        let want: Vec<u32> = serde_json::from_value(json["greedy_12"][key].clone()).unwrap();
        assert_eq!(out[id], want, "{key}");
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn im2col_2d_and_scatter_match_the_cpu() {
    use attunellm_core::Conv2d;
    let g = gpu();
    // Qwen3-ASR-1.7B's convolutions on 8 one-second chunks, and odd shapes.
    let shapes = [
        (100, 128, 1, 8),
        (50, 64, 480, 2),
        (25, 32, 480, 8),
        (7, 5, 3, 3),
    ];
    // Gemma 3n's eye, and its ears: zeros after the last position only.
    let uneven = |rows, cols, channels, pad| Conv2d {
        rows,
        cols,
        channels,
        kernel: 3,
        stride: 2,
        pad,
    };
    let more = [
        (uneven(96, 96, 64, [[0; 2]; 2]).same(), 1),
        (uneven(41, 64, 128, [[0, 2], [1, 1]]), 1),
    ];
    let even = shapes.map(|(r, c, n, batch)| (uneven(r, c, n, [[1, 1]; 2]), batch));
    for (conv, batch) in even.into_iter().chain(more) {
        let (rows, cols, channels) = (conv.rows, conv.cols, conv.channels);
        let x = data(batch * rows * cols * channels, rows as u64 + 7);
        let (r, q) = conv.out_shape().unwrap();
        let n = batch * r * q * conv.width();
        let mut want = vec![f32::NAN; n];
        CpuBackend.im2col_2d(&x, conv, batch, &mut want).unwrap();
        let xg = g.upload(&x).unwrap();
        let mut out = g.upload(&vec![f32::NAN; n]).unwrap();
        g.im2col_2d(&xg, conv, batch, &mut out).unwrap();
        let mut got = vec![0.0; n];
        g.download(&out, &mut got).unwrap();
        println!("im2col_2d {conv:?} × {batch}: {n} values");
        assert_eq!(got, want, "{conv:?}");
    }
    // Scatter: rows 2, 7 and 3 of a 9-row table, 1,024 values each.
    let src = data(3 * 1024, 5);
    let base = data(9 * 1024, 6);
    let mut want = base.clone();
    let rows = [2u32, 7, 3];
    let mut idx = attunellm_core::HostIndices::new(3);
    CpuBackend.write_indices(&rows, 9, &mut idx).unwrap();
    CpuBackend
        .scatter_rows(&src, 1024, &idx, &mut want)
        .unwrap();
    let mut gi = g.alloc_indices(3).unwrap();
    g.write_indices(&rows, 9, &mut gi).unwrap();
    let mut out = g.upload(&base).unwrap();
    g.scatter_rows(&g.upload(&src).unwrap(), 1024, &gi, &mut out)
        .unwrap();
    let mut got = vec![0.0; 9 * 1024];
    g.download(&out, &mut got).unwrap();
    assert_eq!(got, want);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_cumulative_norm_matches_the_cpu() {
    let g = gpu();
    // Both of Gemma 3n's over 30 s of sound, and small shapes.
    for (rows, row_len, last) in [(1499, 8192, 128), (750, 1024, 32), (3, 6, 2), (1, 1, 1)] {
        let (x, w) = (data(rows * row_len, 3), data(last, 4));
        let mut want = x.clone();
        let mut stats = vec![0.0; 2 * rows];
        CpuBackend
            .cumulative_norm(&mut want, &w, rows, row_len, 1e-3, &mut stats)
            .unwrap();
        let (mut xg, mut sg) = (g.upload(&x).unwrap(), g.upload(&stats).unwrap());
        let wg = g.upload(&w).unwrap();
        g.cumulative_norm(&mut xg, &wg, rows, row_len, 1e-3, &mut sg)
            .unwrap();
        let mut got = vec![0.0; x.len()];
        g.download(&xg, &mut got).unwrap();
        let off = largest_difference(&got, &want);
        assert!(off < 1e-4, "{rows} × {row_len}: {off}");
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn mean_rows_matches_the_cpu() {
    let g = gpu();
    // Gemma 3's patches, Gemma 4's, and small shapes.
    for (d, group, rows) in [(1152, 16, 256), (768, 9, 280), (5, 1, 3), (3, 4, 1)] {
        let x = data(rows * group * d, 3);
        let (mut want, mut got) = (vec![0.0; rows * d], vec![0.0; rows * d]);
        CpuBackend.mean_rows(&x, d, group, rows, &mut want).unwrap();
        let mut out = g.upload(&vec![f32::NAN; rows * d]).unwrap();
        g.mean_rows(&g.upload(&x).unwrap(), d, group, rows, &mut out)
            .unwrap();
        g.download(&out, &mut got).unwrap();
        assert!(largest_difference(&got, &want) < 1e-6, "{d} {group} {rows}");
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn clamps_and_column_scales_match_the_cpu() {
    let g = gpu();
    for (rows, d) in [(2520, 768), (3, 5), (1, 1)] {
        let (x, w) = (data(rows * d, 8), data(d, 9));
        let mut want = x.clone();
        CpuBackend
            .clamp(&mut want, rows, d, d / 2..d, [-0.5, 1.25])
            .unwrap();
        CpuBackend.scale_columns(&mut want, &w, rows).unwrap();
        let mut on_gpu = g.upload(&x).unwrap();
        g.clamp(&mut on_gpu, rows, d, d / 2..d, [-0.5, 1.25])
            .unwrap();
        g.scale_columns(&mut on_gpu, &g.upload(&w).unwrap(), rows)
            .unwrap();
        let mut got = vec![0.0; rows * d];
        g.download(&on_gpu, &mut got).unwrap();
        assert_eq!(got, want, "{rows} × {d}");
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn tiny_qwen3_asr_on_the_gpu_matches_transformers() {
    use attunellm_model::{
        AudioTowerWeights, KvLayout, LlamaWeights, ProjectorWeights, Qwen3Asr, Qwen3AsrConfig,
    };
    const MELS: usize = 128;
    let dir = fixture("tiny_qwen3_asr");
    let file = WeightFile::open(fixture("tiny_qwen3_asr_ref.safetensors")).unwrap();
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_qwen3_asr_ref.json")).unwrap())
            .unwrap();
    let clip = |key: &str| {
        let padded = tensor(&file, &format!("features_{key}"));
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
    };
    let build = |precision: Precision| {
        let config =
            Qwen3AsrConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let weights = WeightFile::open(dir.join("model.safetensors")).unwrap();
        let registry = DequantRegistry::with_defaults();
        let tower =
            AudioTowerWeights::load(&weights, &registry, &config.tower, "model.audio_tower.")
                .unwrap();
        let projector = ProjectorWeights::load(
            &weights,
            &registry,
            &config.tower,
            "model.multi_modal_projector.",
        )
        .unwrap();
        let decoder = LlamaWeights::load(&weights, &registry, &config.text).unwrap();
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
            gpu(),
            config,
            &tower,
            &projector,
            &decoder,
            layout,
            precision,
            2,
            8,
        )
        .unwrap()
    };
    let (a, b) = (clip("a"), clip("b"));
    for (precision, tolerance) in [
        (Precision::all(Dtype::F32), 1e-3),
        (Precision::all(Dtype::F16), 0.25),
    ] {
        let mut m = build(precision);
        let got = m.audio_rows(&[&a, &b], true).unwrap().to_vec();
        let want = [tensor(&file, "audio_a"), tensor(&file, "audio_b")].concat();
        let diff = largest_difference(&got, &want);
        println!("{precision:?} audio rows: largest difference {diff:.2e}");
        assert!(diff < tolerance, "{diff}");
    }
    let mut m = build(Precision::all(Dtype::F32));
    let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
    for (id, (key, audio)) in [("a", a), ("b", b)].into_iter().enumerate() {
        s.submit(Request {
            id,
            prompt: serde_json::from_value(json[key]["prompt"].clone()).unwrap(),
            max_new: 10,
            stop: Vec::new(),
            sampling: SamplingParams::default(),
            media: Some(Arc::new(audio)),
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
    for (id, key) in ["a", "b"].into_iter().enumerate() {
        let want: Vec<u32> = serde_json::from_value(json[key]["greedy_10"].clone()).unwrap();
        assert_eq!(out[id], want, "{key}");
    }
}

/// The tiny Parakeet (make_parakeet_fixtures.py) on the GPU against
/// transformers: f32 to the CPU's tolerance, f16 weights to the same CTC
/// pieces; both clips alone and together.
#[test]
#[ignore = "needs a CUDA GPU"]
fn fastconformer_matches_transformers_on_the_gpu() {
    use attunellm_model::{FastConformer, FastConformerConfig, FastConformerWeights};
    let dir = fixture("tiny_parakeet");
    let c =
        FastConformerConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap())
            .unwrap();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let w = FastConformerWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    let reference = WeightFile::open(fixture("tiny_parakeet_ref.safetensors")).unwrap();
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_parakeet_ref.json")).unwrap())
            .unwrap();
    // Features, real frames, logits and pieces of each clip.
    type Clip = (Vec<f32>, usize, Vec<f32>, Vec<u32>);
    let clips: Vec<Clip> = ["a", "b"]
        .iter()
        .map(|k| {
            (
                tensor(&reference, &format!("features_{k}")),
                json[k]["real"].as_u64().unwrap() as usize,
                tensor(&reference, &format!("logits_{k}")),
                serde_json::from_value(json[k]["ids"].clone()).unwrap(),
            )
        })
        .collect();
    let batch: Vec<(&[f32], usize)> = clips.iter().map(|c| (c.0.as_slice(), c.1)).collect();
    let want_logits = [clips[0].2.clone(), clips[1].2.clone()].concat();
    let want_ids: Vec<Vec<u32>> = clips.iter().map(|c| c.3.clone()).collect();
    for dtype in [Dtype::F32, Dtype::F16] {
        let mut m =
            FastConformer::new(gpu(), c.clone(), &w, Precision::all(dtype), 300, 64).unwrap();
        let logits = m.logits(&batch).unwrap();
        let diff = largest_difference(&logits, &want_logits);
        println!("{}: logits within {diff:.2e}", dtype.name());
        if dtype == Dtype::F32 {
            assert!(diff < 1e-3, "{diff}");
        }
        assert_eq!(m.transcribe(&batch).unwrap(), want_ids, "{}", dtype.name());
        for (k, clip) in batch.iter().enumerate() {
            assert_eq!(m.transcribe(&[*clip]).unwrap()[0], want_ids[k]);
        }
    }
}

/// The tiny transducers (make_transducer_fixtures.py) on the GPU: the
/// pieces transformers' generate writes, f32 and f16 weights, both clips
/// together.
#[test]
#[ignore = "needs a CUDA GPU"]
fn transducers_match_transformers_on_the_gpu() {
    use attunellm_model::{Transducer, TransducerConfig, TransducerWeights};
    let reference = WeightFile::open(fixture("tiny_transducer_ref.safetensors")).unwrap();
    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("tiny_transducer_ref.json")).unwrap(),
    )
    .unwrap();
    let features: Vec<Vec<f32>> = ["a", "b"]
        .iter()
        .map(|k| tensor(&reference, &format!("features_{k}")))
        .collect();
    let real: Vec<usize> = ["a", "b"]
        .iter()
        .map(|k| json[k]["real"].as_u64().unwrap() as usize)
        .collect();
    let clips: Vec<(&[f32], usize)> = vec![(&features[0], real[0]), (&features[1], real[1])];
    for kind in ["tdt", "rnnt"] {
        let dir = fixture(&format!("tiny_parakeet_{kind}"));
        let c = TransducerConfig::from_json(
            &std::fs::read_to_string(dir.join("config.json")).unwrap(),
            std::fs::read_to_string(dir.join("generation_config.json"))
                .ok()
                .as_deref(),
        )
        .unwrap();
        let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
        let w = TransducerWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
        let want: Vec<Vec<u32>> = ["a", "b"]
            .iter()
            .map(|k| serde_json::from_value(json[kind][k]["pieces"].clone()).unwrap())
            .collect();
        for dtype in [Dtype::F32, Dtype::F16] {
            let mut m =
                Transducer::new(gpu(), c.clone(), &w, Precision::all(dtype), 300, 64, 4).unwrap();
            let got = m.transcribe(&clips).unwrap();
            println!(
                "{kind} {}: {:?}",
                dtype.name(),
                got.iter().map(Vec::len).collect::<Vec<_>>()
            );
            if dtype == Dtype::F32 {
                assert_eq!(got, want, "{kind}");
            }
        }
    }
}

/// The tiny wav2vec2 models (make_wav2vec2_fixtures.py) on the GPU against
/// transformers: f32 logits within the CPU's tolerance, both clips together.
#[test]
#[ignore = "needs a CUDA GPU"]
fn wav2vec2_matches_transformers_on_the_gpu() {
    use attunellm_model::{Wav2Vec2, Wav2Vec2Config, Wav2Vec2Weights};
    let reference = WeightFile::open(fixture("tiny_wav2vec2_ref.safetensors")).unwrap();
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_wav2vec2_ref.json")).unwrap())
            .unwrap();
    let samples: Vec<Vec<f32>> = ["a", "b"]
        .iter()
        .map(|k| tensor(&reference, &format!("samples_{k}")))
        .collect();
    let clips: Vec<&[f32]> = samples.iter().map(Vec::as_slice).collect();
    for name in ["tiny_wav2vec2", "tiny_wav2vec2_stable"] {
        let dir = fixture(name);
        let c =
            Wav2Vec2Config::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
        let w = Wav2Vec2Weights::load(&file, &DequantRegistry::with_defaults(), &c, None).unwrap();
        let want: Vec<f32> = ["a", "b"]
            .iter()
            .flat_map(|k| tensor(&reference, &format!("logits_{name}_{k}")))
            .collect();
        let ids: Vec<Vec<u32>> = ["a", "b"]
            .iter()
            .map(|k| serde_json::from_value(json[name][*k]["ids"].clone()).unwrap())
            .collect();
        for dtype in [Dtype::F32, Dtype::F16] {
            let mut m =
                Wav2Vec2::new(gpu(), c.clone(), &w, Precision::all(dtype), 50_000, 4_000).unwrap();
            let got = m.logits(&clips).unwrap();
            let diff = largest_difference(&got, &want);
            println!("{name} {}: logits within {diff:.2e}", dtype.name());
            if dtype == Dtype::F32 {
                assert!(diff < 1e-3, "{diff}");
                assert_eq!(m.transcribe(&clips).unwrap(), ids);
            }
        }
    }
}

/// Where a real wav2vec2 model's time goes on the GPU: set
/// ATTUNELLM_PROFILE_WAV2VEC2 to a model folder (Wav2Vec2ForCTC). Runs 8
/// clips of 10 s of noise in f16 twice and prints the second run's time per
/// op, largest first.
#[test]
#[ignore = "needs a CUDA GPU and a model folder"]
fn profile_wav2vec2() {
    use attunellm_core::WeightSource;
    use attunellm_model::{Wav2Vec2, Wav2Vec2Config, Wav2Vec2Weights, normalize_samples};
    let Ok(dir) = std::env::var("ATTUNELLM_PROFILE_WAV2VEC2") else {
        println!("ATTUNELLM_PROFILE_WAV2VEC2 is not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let c = Wav2Vec2Config::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap())
        .unwrap();
    let file = attunellm_loader::open_model_weights(&dir).unwrap();
    let w = Wav2Vec2Weights::load(
        file.as_ref() as &dyn WeightSource,
        &DequantRegistry::with_defaults(),
        &c,
        None,
    )
    .unwrap();
    let max_samples = 40 * 16_000;
    let max_rows = 4 * c.rows(max_samples);
    let mut m = Wav2Vec2::new(
        gpu(),
        c,
        &w,
        Precision::all(Dtype::F16),
        max_samples,
        max_rows,
    )
    .unwrap();
    let clips: Vec<Vec<f32>> = (0..8)
        .map(|k| normalize_samples(&data(160_000, 50 + k)))
        .collect();
    let refs: Vec<&[f32]> = clips.iter().map(Vec::as_slice).collect();
    m.transcribe(&refs).unwrap();
    m.backend().profile_start().unwrap();
    let t = std::time::Instant::now();
    m.transcribe(&refs).unwrap();
    let wall = t.elapsed().as_secs_f64();
    let ops = m.backend().profile_take().unwrap();
    m.backend().profile_stop().unwrap();
    let mut by: std::collections::BTreeMap<&str, (f64, usize)> = Default::default();
    for o in &ops {
        let e = by.entry(o.op).or_default();
        e.0 += f64::from(o.ms);
        e.1 += 1;
    }
    let total: f64 = by.values().map(|v| v.0).sum();
    let mut rows: Vec<_> = by.into_iter().collect();
    rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    println!("wav2vec2 profile: 80 s of audio, wall {wall:.3} s, ops {total:.1} ms");
    for (op, (ms, n)) in rows {
        println!(
            "  {op:<24} {ms:>9.2} ms  {:>5.1}%  {n} calls",
            100.0 * ms / total
        );
    }
}
