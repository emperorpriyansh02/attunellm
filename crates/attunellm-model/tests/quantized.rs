//! Quantized weights in every model family, on the CPU: the same loader and
//! upload path (`load_matrix`, `upload_matrix`, `Backend::upload_quant`)
//! serves decoders (Llama, Qwen2, Qwen3, Qwen3.5, Gemma 3), encoders (BERT,
//! XLM-R, NomicBERT) and speech (Whisper). Each family's tiny fixture runs
//! in f32 and with int8 weights; the two must stay close.

use std::path::PathBuf;

use attunellm_core::{
    Dtype, EmbedSpec, Media, Pooling, Precision, SeqChunk, cosine, embed_all, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{
    Encoder, EncoderConfig, EncoderWeights, KvLayout, LazyLlamaWeights, Llama, LlamaConfig,
    LlamaWeights, Whisper, WhisperConfig, WhisperLayout, WhisperWeights,
};
use attunellm_quant::DequantRegistry;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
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

const DECODERS: [&str; 5] = ["llama", "qwen2", "qwen3", "qwen35", "gemma3"];

fn decoder(name: &str, precision: Precision, lazy: bool) -> Llama<CpuBackend> {
    let dir = fixture(&format!("tiny_{name}"));
    let config =
        LlamaConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let registry = DequantRegistry::with_defaults();
    let layout = KvLayout::for_batch(1, 64, 4);
    if lazy {
        let weights = LazyLlamaWeights::new(&file, &registry, &config);
        Llama::with_precision(CpuBackend, config, &weights, layout, precision).unwrap()
    } else {
        let weights = LlamaWeights::load(&file, &registry, &config).unwrap();
        Llama::with_precision(CpuBackend, config, &weights, layout, precision).unwrap()
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m })
        .0
}

/// int8 against f32: within 15% of the largest logit, the same top token
/// at 6 of 8 positions or more (random weights leave near ties). These random tiny weights are wider than a trained model's;
/// int8's error is about 20 times f16's in each family (Qwen3.5's hybrid
/// layers amplify both: 0.1-0.6% for f16, 4-12% for int8, measured).
#[test]
fn every_decoder_runs_with_int8_weights_close_to_f32() {
    let tokens = [1u32, 5, 9, 13, 17, 21, 25, 29];
    for name in DECODERS {
        let mut full = decoder(name, Precision::default(), false);
        let mut int8 = decoder(name, Precision::int8(), true);
        let (mut worst, mut same) = (0.0f32, 0);
        for (pos, &t) in tokens.iter().enumerate() {
            let want = full.forward(t, pos).unwrap().to_vec();
            let got = int8.forward(t, pos).unwrap();
            worst = worst.max(relative(got, &want));
            same += usize::from(argmax(got) == argmax(&want));
        }
        assert!(same >= 6, "{name}: the same top token at {same} of 8");
        println!(
            "{name}: int8 logits within {:.1}% of f32's largest",
            worst * 100.0
        );
        assert!(worst < 0.15, "{name}: {worst}");
    }
}

#[test]
fn every_encoder_embeds_with_int8_weights_close_to_f32() {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_embed_ref.json")).unwrap())
            .unwrap();
    let inputs: Vec<Vec<u32>> = serde_json::from_value(json["inputs"].clone()).unwrap();
    let spec = EmbedSpec {
        pooling: Pooling::Mean,
        normalize: true,
    };
    for name in ["bert", "xlmr", "nomic"] {
        let build = |precision| {
            let dir = fixture(&format!("tiny_{name}"));
            let config = EncoderConfig::from_json(
                &std::fs::read_to_string(dir.join("config.json")).unwrap(),
            )
            .unwrap();
            let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
            let weights =
                EncoderWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
            Encoder::new(CpuBackend, config, &weights, spec, precision, 4, 64, 64).unwrap()
        };
        let full = embed_all(&mut build(Precision::default()), &inputs).unwrap();
        let int8 = embed_all(&mut build(Precision::int8()), &inputs).unwrap();
        for (a, b) in full.iter().zip(&int8) {
            let cos = cosine(a, b);
            println!("{name}: int8 against f32, cosine {cos:.5}");
            assert!(cos > 0.99, "{name}: {cos}");
        }
    }
}

#[test]
fn whisper_transcribes_with_int8_weights_close_to_f32() {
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
    };
    let build = |precision| {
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
        Whisper::new(CpuBackend, config, &weights, layout, precision).unwrap()
    };
    let (mut full, mut int8) = (build(Precision::all(Dtype::F32)), build(Precision::int8()));
    let enc = relative(
        int8.encode(&[&audio]).unwrap(),
        full.encode(&[&audio]).unwrap(),
    );
    let mut worst = 0.0f32;
    for (pos, t) in [1u32, 4, 7, 10].iter().enumerate() {
        let chunk = |pos| SeqChunk {
            tokens: std::slice::from_ref(t),
            pos,
            pages: &[0],
            slot: 0,
            media: (pos == 0).then_some(&audio),
            prompt_len: 0,
        };
        let want = full.step_logits(&[chunk(pos)]).unwrap();
        worst = worst.max(relative(int8.step_logits(&[chunk(pos)]).unwrap(), want));
    }
    println!(
        "whisper: int8 encoder within {:.1}%, logits within {:.1}%",
        enc * 100.0,
        worst * 100.0
    );
    assert!(enc < 0.1 && worst < 0.1, "{enc} {worst}");
}
