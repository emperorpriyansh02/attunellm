//! Quantized weights in every model family on the GPU against the CPU with
//! the same weights (attunellm-model's fixtures): decoders (Llama, Qwen2,
//! Qwen3, Qwen3.5, Gemma 3), encoders (BERT, XLM-R, NomicBERT) and Whisper.
//! One token a step uses the GPU's quantized matvec (f32 activations); a
//! 40-token prompt uses its tensor-core kernel (f16 activations).
//!
//! `cargo test -p attunellm-cuda --features cuda --test quantized -- --ignored`

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use attunellm_core::{
    Backend, EmbedSpec, Media, Pooling, Precision, SeqChunk, cosine, embed_all, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_cuda::CudaBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{
    Encoder, EncoderConfig, EncoderWeights, KvLayout, LazyLlamaWeights, Llama, LlamaConfig,
    Whisper, WhisperConfig, WhisperLayout, WhisperWeights,
};
use attunellm_quant::DequantRegistry;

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

fn gpu() -> CudaBackend {
    CudaBackend::new().expect("a CUDA GPU")
}

/// The largest difference relative to the largest magnitude in `want`.
fn relative(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
        / scale
}

/// The precisions with quantized matrices: int8 made at load.
fn quantized() -> Vec<Precision> {
    vec![Precision::int8()]
}

fn decoder<B: Backend>(backend: B, name: &str, precision: Precision) -> Llama<B> {
    let dir = fixture(&format!("tiny_{name}"));
    let config =
        LlamaConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let registry = DequantRegistry::with_defaults();
    let weights = LazyLlamaWeights::new(&file, &registry, &config);
    Llama::with_precision(
        backend,
        config,
        &weights,
        KvLayout::for_batch(2, 64, 4),
        precision,
    )
    .unwrap()
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn every_decoder_with_quantized_weights_matches_the_cpu() {
    let prompt: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % 90).collect();
    let pages: Vec<u32> = (16..26).collect();
    for name in [
        "llama",
        "qwen2",
        "qwen3",
        "qwen35",
        "gemma3",
        "mistral",
        "ministral3",
    ] {
        for precision in quantized() {
            let (mut g, mut c) = (
                decoder(gpu(), name, precision),
                decoder(CpuBackend, name, precision),
            );
            // One token a step.
            let mut worst = 0.0f32;
            for (pos, &t) in prompt[..8].iter().enumerate() {
                let want = c.forward(t, pos).unwrap().to_vec();
                worst = worst.max(relative(g.forward(t, pos).unwrap(), &want));
            }
            println!(
                "{name} {}: one token a step, within {worst:.2e}",
                precision.name()
            );
            // Packed weights round the activations to f16, as every f16
            // matmul past 4 rows does: the same limit for both.
            assert!(worst < 2e-2, "{name}: {worst}");
            // A 40-token prompt in one chunk, in a fresh sequence.
            let chunk = [SeqChunk {
                tokens: &prompt,
                pos: 0,
                pages: &pages,
                near: None,
                slot: 1,
                media: None,
                prompt_len: prompt.len(),
                outs: 1,
            }];
            let want = c.step_logits(&chunk).unwrap().to_vec();
            let got = relative(g.step_logits(&chunk).unwrap(), &want);
            println!(
                "{name} {}: a 40-token prompt, within {got:.2e}",
                precision.name()
            );
            assert!(got < 2e-2, "{name}: {got}");
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn every_encoder_with_quantized_weights_matches_the_cpu() {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_embed_ref.json")).unwrap())
            .unwrap();
    let inputs: Vec<Vec<u32>> = serde_json::from_value(json["inputs"].clone()).unwrap();
    let spec = EmbedSpec {
        pooling: Pooling::Mean,
        normalize: true,
    };
    for name in ["bert", "xlmr", "nomic"] {
        for precision in quantized() {
            let dir = fixture(&format!("tiny_{name}"));
            let config = EncoderConfig::from_json(
                &std::fs::read_to_string(dir.join("config.json")).unwrap(),
            )
            .unwrap();
            let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
            let weights =
                EncoderWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
            let mut g =
                Encoder::new(gpu(), config.clone(), &weights, spec, precision, 4, 64, 64).unwrap();
            let mut c =
                Encoder::new(CpuBackend, config, &weights, spec, precision, 4, 64, 64).unwrap();
            let (got, want) = (
                embed_all(&mut g, &inputs).unwrap(),
                embed_all(&mut c, &inputs).unwrap(),
            );
            for (a, b) in got.iter().zip(&want) {
                let cos = cosine(a, b);
                println!(
                    "{name} {}: GPU against CPU, cosine {cos:.6}",
                    precision.name()
                );
                assert!(cos > 0.9999, "{name}: {cos}");
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn whisper_with_quantized_weights_matches_the_cpu() {
    let (frames, mels) = (100, 80);
    let file = WeightFile::open(fixture("tiny_whisper_ref.safetensors")).unwrap();
    let mel_major = load_f32(&file, &DequantRegistry::with_defaults(), "features_a").unwrap();
    let mut features = vec![0.0; frames * mels];
    for m in 0..mels {
        for t in 0..frames {
            features[t * mels + m] = mel_major[m * frames + t];
        }
    }
    let audio = Media {
        features,
        frames,
        bins: mels,
        pieces: Vec::new(),
        whole_prompt: false,
        splits: false,
        places: 0,
    };
    fn build<B: Backend>(backend: B, precision: Precision) -> Whisper<B> {
        let dir = fixture("tiny_whisper");
        let config =
            WhisperConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
        let weights =
            WhisperWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
        let layout = WhisperLayout {
            page_size: 16,
            max_batch: 4,
            max_tokens: 64,
            max_media: 2,
        };
        Whisper::new(backend, config, &weights, layout, precision).unwrap()
    }
    for precision in quantized() {
        let (mut g, mut c) = (build(gpu(), precision), build(CpuBackend, precision));
        // The encoder reads 50 frames a window at once: the tensor cores.
        let enc = relative(g.encode(&[&audio]).unwrap(), c.encode(&[&audio]).unwrap());
        let mut worst = 0.0f32;
        for (pos, t) in [1u32, 4, 7, 10].iter().enumerate() {
            let chunk = |pos| SeqChunk {
                tokens: std::slice::from_ref(t),
                pos,
                pages: &[0],
                near: None,
                slot: 0,
                media: (pos == 0).then_some(&audio),
                prompt_len: 0,
                outs: 1,
            };
            let want = c.step_logits(&[chunk(pos)]).unwrap().to_vec();
            worst = worst.max(relative(g.step_logits(&[chunk(pos)]).unwrap(), &want));
        }
        println!(
            "whisper {}: encoder within {enc:.2e}, logits within {worst:.2e}",
            precision.name()
        );
        assert!(enc < 2e-2 && worst < 2e-2, "{enc} {worst}");
    }
}

/// The checkpoint fixtures' formats made of every family, and those made
/// of tiny_qwen3 alone.
const FORMATS: &[&str] = &["awq", "gptq4", "fp8"];
const QWEN3_ONLY: &[&str] = &["gptq8", "fp8t"];

/// (family, format) of every quantized checkpoint fixture (attunellm-model's
/// tiny_quant/, made by make_quant_fixtures.py).
fn checkpoints() -> Vec<(&'static str, &'static str)> {
    let mut all = Vec::new();
    for family in [
        "llama", "qwen3", "gemma3", "gemma", "gemma2", "gemma4", "gemma3n",
    ] {
        all.extend(FORMATS.iter().map(|&format| (family, format)));
    }
    all.extend(QWEN3_ONLY.iter().map(|&format| ("qwen3", format)));
    all
}

/// A fixture folder's model with what is not quantized in f16.
fn f16_model<B: Backend>(backend: B, folder: &str) -> Llama<B> {
    let dir = fixture(folder);
    let config =
        LlamaConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let registry = DequantRegistry::with_defaults();
    let weights = LazyLlamaWeights::new(&file, &registry, &config);
    // As the CLI runs a quantized checkpoint: its matrices as stored, the
    // rest f16.
    Llama::with_precision(
        backend,
        config,
        &weights,
        KvLayout::for_batch(2, 64, 4),
        Precision::all(attunellm_core::Dtype::F16),
    )
    .unwrap()
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn every_family_runs_every_checkpoint_format_as_on_the_cpu() {
    let prompt: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % 90).collect();
    let pages: Vec<u32> = (16..26).collect();
    // The GPU's distance from the CPU: one token a step, and a whole prompt.
    let distances = |folder: &str| {
        let (mut g, mut c) = (f16_model(gpu(), folder), f16_model(CpuBackend, folder));
        let mut worst = 0.0f32;
        for (pos, &t) in prompt[..8].iter().enumerate() {
            let want = c.forward(t, pos).unwrap().to_vec();
            worst = worst.max(relative(g.forward(t, pos).unwrap(), &want));
        }
        let chunk = [SeqChunk {
            tokens: &prompt,
            pos: 0,
            pages: &pages,
            near: None,
            slot: 1,
            media: None,
            prompt_len: prompt.len(),
            outs: 1,
        }];
        let want = c.step_logits(&chunk).unwrap().to_vec();
        (worst, relative(g.step_logits(&chunk).unwrap(), &want))
    };
    let mut misses = Vec::new();
    for (family, format) in checkpoints() {
        // The family's own f16 model, nothing quantized, as the control: past
        // 4 rows the GPU rounds activations to f16 for the tensor cores and
        // the CPU does not, and some fixtures magnify that more than others.
        let (_, plain) = distances(&format!("tiny_{family}"));
        let (worst, long) = distances(&format!("tiny_quant/{family}_{format}"));
        let what = format!(
            "quantized {family} {format}: one token a step within {worst:.2e}, a 40-token prompt \
             within {long:.2e} (its f16 model {plain:.2e})"
        );
        println!("{what}");
        // Past 4 rows the GPU also rounds the dequantized weights to f16.
        // Gemma 4's and 3n's random fixtures magnify that: the same
        // roundings done on the CPU move gemma4 awq by 2.2e-2 on this prompt
        // (the T4: 2.7e-2) and by up to 9e-2 on others, the rest by at most
        // 7.5e-3.
        let sensitive = matches!(family, "gemma4" | "gemma3n");
        // Packed weights round the activations at every number of rows.
        let limit = if sensitive { 6e-2 } else { 2e-2 };
        if worst >= limit || long >= limit {
            misses.push(what);
        }
    }
    assert!(misses.is_empty(), "missed:\n{}", misses.join("\n"));
}

fn gguf<B: Backend>(backend: B, name: &str) -> Llama<B> {
    let gguf =
        attunellm_loader::GgufWeights::open(fixture(&format!("tiny_gguf/{name}.gguf"))).unwrap();
    let config = LlamaConfig::from_json(
        &attunellm_loader::hf_files(&gguf)
            .unwrap()
            .config
            .to_string(),
    )
    .unwrap();
    let registry = DequantRegistry::with_defaults();
    let weights = LazyLlamaWeights::new(&gguf, &registry, &config);
    Llama::with_precision(
        backend,
        config,
        &weights,
        KvLayout::for_batch(2, 64, 4),
        Precision::all(attunellm_core::Dtype::F16),
    )
    .unwrap()
}

/// The tiny Qwen3.5 and its mixture in every format their published
/// checkpoints come in (attunellm-model's tests/qwen35_formats.rs has them
/// against transformers), and GGUF files whose layers mix formats.
#[test]
#[ignore = "needs a CUDA GPU"]
fn every_qwen35_format_runs_as_on_the_cpu() {
    let mut folders: Vec<String> = std::fs::read_dir(fixture("tiny_qwen35_quant"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| !n.contains('.'))
        .collect();
    folders.sort();
    assert_eq!(folders.len(), 23);
    let mut misses = Vec::new();
    let mut check = |what: String, g: &mut Llama<CudaBackend>, c: &mut Llama<CpuBackend>| {
        let prompt: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % 90).collect();
        let pages: Vec<u32> = (16..26).collect();
        let mut worst = 0.0f32;
        for (pos, &t) in prompt[..8].iter().enumerate() {
            let want = c.forward(t, pos).unwrap().to_vec();
            worst = worst.max(relative(g.forward(t, pos).unwrap(), &want));
        }
        let chunk = [SeqChunk {
            tokens: &prompt,
            pos: 0,
            pages: &pages,
            near: None,
            slot: 1,
            media: None,
            prompt_len: prompt.len(),
            outs: 1,
        }];
        let want = c.step_logits(&chunk).unwrap().to_vec();
        let long = relative(g.step_logits(&chunk).unwrap(), &want);
        let said = format!(
            "{what}: one token a step within {worst:.2e}, a 40-token prompt within {long:.2e}"
        );
        println!("{said}");
        // These random layers magnify f16's rounding of the activations.
        if worst >= 4e-2 || long >= 4e-2 {
            misses.push(said);
        }
    };
    for name in folders {
        let folder = format!("tiny_qwen35_quant/{name}");
        let (mut g, mut c) = (f16_model(gpu(), &folder), f16_model(CpuBackend, &folder));
        check(name, &mut g, &mut c);
    }
    for name in ["qwen35", "qwen35merged", "qwen35mixed", "qwen35moe"] {
        let (mut g, mut c) = (gguf(gpu(), name), gguf(CpuBackend, name));
        check(format!("gguf {name}"), &mut g, &mut c);
    }
    // The embedding table of a model whose output layer is its own, read over
    // the bus: the same tokens' rows, so the same logits.
    let folder = "tiny_qwen35_quant/moe_modelopt";
    // SAFETY (of the test): GPU tests run one at a time.
    unsafe { std::env::set_var(attunellm_model::TABLE_ON_HOST, "1") };
    let mut host = f16_model(gpu(), folder);
    unsafe { std::env::set_var(attunellm_model::TABLE_ON_HOST, "0") };
    let mut device = f16_model(gpu(), folder);
    unsafe { std::env::remove_var(attunellm_model::TABLE_ON_HOST) };
    for (pos, t) in [3u32, 14, 15].into_iter().enumerate() {
        let want = device.forward(t, pos).unwrap().to_vec();
        assert_eq!(host.forward(t, pos).unwrap(), want, "table on the host");
    }
    assert!(misses.is_empty(), "missed:\n{}", misses.join("\n"));
}

/// GGUF files of every family (and one of k-quants), their matrices in
/// their blocks on the GPU, against the CPU.
#[test]
#[ignore = "needs a CUDA GPU"]
fn every_family_runs_from_gguf_as_on_the_cpu() {
    let prompt: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % 90).collect();
    let pages: Vec<u32> = (16..26).collect();
    for name in [
        "llama", "qwen2", "qwen3", "gemma", "gemma2", "gemma3", "qwen3k",
    ] {
        let (mut g, mut c) = (gguf(gpu(), name), gguf(CpuBackend, name));
        let mut worst = 0.0f32;
        for (pos, &t) in prompt[..8].iter().enumerate() {
            let want = c.forward(t, pos).unwrap().to_vec();
            worst = worst.max(relative(g.forward(t, pos).unwrap(), &want));
        }
        let chunk = [SeqChunk {
            tokens: &prompt,
            pos: 0,
            pages: &pages,
            near: None,
            slot: 1,
            media: None,
            prompt_len: prompt.len(),
            outs: 1,
        }];
        let want = c.step_logits(&chunk).unwrap().to_vec();
        let long = relative(g.step_logits(&chunk).unwrap(), &want);
        println!(
            "gguf {name}: one token a step within {worst:.2e}, a 40-token prompt within {long:.2e}"
        );
        assert!(worst < 2e-2, "{name}: {worst}");
        assert!(long < 2e-2, "{name}: {long}");
    }
}
