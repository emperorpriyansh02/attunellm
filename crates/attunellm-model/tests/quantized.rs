//! Quantized weights in every model family, on the CPU: the same loader and
//! upload path (`load_matrix`, `upload_matrix`, `Backend::upload_quant`)
//! serves decoders (Llama, Qwen2, Qwen3, Qwen3.5, Gemma 1 to 4 and 3n), encoders (BERT,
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
    LlamaWeights, Matrix, Whisper, WhisperConfig, WhisperLayout, WhisperWeights, load_matrix,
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

/// Gemma 1, 2, 3 (with a window and with linear scaling), 4 and 3n too:
/// their per-layer inputs, AltUp and shared keys and values read lazily.
const DECODERS: [&str; 13] = [
    "llama",
    "qwen2",
    "qwen3",
    "qwen35",
    "gemma3",
    "mistral",
    "ministral3",
    "gemma",
    "gemma2",
    "gemma3_long",
    "gemma3_scaled",
    "gemma4",
    "gemma3n",
];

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
        println!(
            "{name}: int8 logits within {:.1}% of f32's largest, the same top token at {same} of 8",
            worst * 100.0
        );
        // Gemma 4's and 3n's random fixtures are the most sensitive: their
        // per-layer inputs multiply a gate by the input and 3n mixes four
        // streams, so f16 already moves their logits 0.6-1.1% (Gemma 3's
        // 0.1%); int8 stays about 40 times f16's, as for Qwen3.5.
        let sensitive = matches!(name, "gemma4" | "gemma3n");
        let (min_same, max_worst) = if sensitive { (4, 0.6) } else { (6, 0.15) };
        assert!(
            same >= min_same,
            "{name}: the same top token at {same} of 8"
        );
        assert!(worst < max_worst, "{name}: {worst}");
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
        pieces: Vec::new(),
        whole_prompt: false,
        splits: false,
        places: 0,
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
            near: None,
            slot: 0,
            media: (pos == 0).then_some(&audio),
            prompt_len: 0,
            outs: 1,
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

// ---------- Checkpoints stored quantized (AWQ, GPTQ, FP8) ----------
// tiny_quant/ is made by make_quant_fixtures.py from the families' own
// fixtures.

/// The checkpoint fixtures' formats made of every family, and those made
/// of tiny_qwen3 alone.
const FORMATS: &[&str] = &["awq", "gptq4", "fp8"];
const QWEN3_ONLY: &[&str] = &["gptq8", "fp8t"];

/// (family, format) of every quantized checkpoint fixture.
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

fn checkpoint_config(family: &str, format: &str) -> LlamaConfig {
    let dir = fixture(&format!("tiny_quant/{family}_{format}"));
    LlamaConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()
}

/// Each format's matrices, read by AttuneLLM, are what the format's own
/// reference arithmetic (in Python) makes of them.
#[test]
fn each_format_reads_as_its_reference_dequantizes_it() {
    for &format in FORMATS.iter().chain(QWEN3_ONLY) {
        let config = checkpoint_config("qwen3", format);
        assert!(config.quant.is_quantized(), "{format}");
        let file = WeightFile::open(fixture(&format!(
            "tiny_quant/qwen3_{format}/model.safetensors"
        )))
        .unwrap();
        let reference = WeightFile::open(fixture(&format!(
            "tiny_quant/qwen3_{format}_ref.safetensors"
        )))
        .unwrap();
        let registry = DequantRegistry::with_defaults();
        let (d, kv, q, ff) = (
            config.hidden_size,
            config.kv_dim(),
            config.q_dim(),
            config.intermediate_size,
        );
        for (name, shape) in [
            ("self_attn.k_proj", [kv, d]),
            ("self_attn.o_proj", [d, q]),
            ("mlp.down_proj", [d, ff]),
        ] {
            let full = format!("model.layers.0.{name}");
            let m = load_matrix(&file, &registry, &config.quant, &full, shape).unwrap();
            let Matrix::Quantized(m) = m else {
                panic!("{format} {name}: read as values")
            };
            let want = load_f32(&reference, &registry, &format!("{full}.weight")).unwrap();
            let diff = relative(&m.dequantize(), &want);
            println!("{format} {name}: {} within {diff:.1e}", m.code.name());
            assert!(diff < 1e-6, "{format} {name}: {diff}");
        }
    }
}

/// Every family's checkpoint, each format: read a layer at a time with its
/// matrices kept quantized, it runs as the same checkpoint read whole and
/// dequantized to values: as a generator and as an embedder.
#[test]
fn every_family_runs_every_checkpoint_format() {
    let tokens = [1u32, 5, 9, 13, 17, 21];
    // f32 for the rest, so the two differ only in how the matrices travel.
    let full = Precision::default();
    for (family, format) in checkpoints() {
        let config = checkpoint_config(family, format);
        let file = WeightFile::open(fixture(&format!(
            "tiny_quant/{family}_{format}/model.safetensors"
        )))
        .unwrap();
        let registry = DequantRegistry::with_defaults();
        let layout = KvLayout::for_batch(2, 64, 4);
        let lazy = LazyLlamaWeights::new(&file, &registry, &config);
        let whole = LlamaWeights::load(&file, &registry, &config).unwrap();
        let mut quantized =
            Llama::with_precision(CpuBackend, config.clone(), &lazy, layout, full).unwrap();
        let mut values =
            Llama::with_precision(CpuBackend, config.clone(), &whole, layout, full).unwrap();
        let mut worst = 0.0f32;
        for (pos, &t) in tokens.iter().enumerate() {
            let want = values.forward(t, pos).unwrap().to_vec();
            worst = worst.max(relative(quantized.forward(t, pos).unwrap(), &want));
        }
        let spec = EmbedSpec {
            pooling: Pooling::LastToken,
            normalize: true,
        };
        let embed = |m: &mut Llama<CpuBackend>| {
            m.set_embed_spec(spec);
            embed_all(m, &[tokens.to_vec()]).unwrap()
        };
        let cos = cosine(&embed(&mut quantized)[0], &embed(&mut values)[0]);
        println!("{family} {format}: logits within {worst:.1e}, embeddings cosine {cos:.6}");
        assert!(worst < 1e-5, "{family} {format}: {worst}");
        assert!(cos > 0.9999, "{family} {format}: {cos}");
    }
}

#[test]
fn an_act_order_gptq_checkpoint_is_refused_by_name() {
    let config = checkpoint_config("qwen3", "gptq4_actorder");
    let file =
        WeightFile::open(fixture("tiny_quant/qwen3_gptq4_actorder/model.safetensors")).unwrap();
    let registry = DequantRegistry::with_defaults();
    let lazy = LazyLlamaWeights::new(&file, &registry, &config);
    let err = Llama::with_precision(
        CpuBackend,
        config.clone(),
        &lazy,
        KvLayout::for_batch(1, 64, 4),
        Precision::all(Dtype::F16),
    )
    .err()
    .expect("refused")
    .to_string();
    assert!(err.contains("act-order"), "{err}");
}
