//! Embedding models against their own code: tiny random BERT, XLM-RoBERTa
//! and NomicBERT encoders, and tiny_qwen3 as a decoder embedder, with every
//! token's last hidden state from transformers and Nomic's modeling code
//! (`tests/fixtures/make_embed_fixtures.py`); and a tiny EmbeddingGemma, a
//! decoder whose tokens see later ones too (`make_embeddinggemma_fixtures.py`).

use std::path::PathBuf;

use attunellm_core::{
    Dtype, EmbedSpec, Pooling, Precision, SeqChunk, cosine, embed_all, load_f32, pool,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{
    Encoder, EncoderConfig, EncoderWeights, KvLayout, Llama, LlamaConfig, LlamaWeights,
    embedding_projection,
};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;
const D: usize = 64;
const ENCODERS: [&str; 3] = ["bert", "xlmr", "nomic"];

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn inputs() -> Vec<Vec<u32>> {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_embed_ref.json")).unwrap())
            .unwrap();
    json["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            i.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect()
        })
        .collect()
}

/// The reference's last hidden states for model `name`, input `i`.
fn reference(name: &str, i: usize) -> Vec<f32> {
    let file = WeightFile::open(fixture("tiny_embed_ref.safetensors")).unwrap();
    load_f32(
        &file,
        &DequantRegistry::with_defaults(),
        &format!("{name}_{i}"),
    )
    .unwrap()
}

fn encoder(name: &str, spec: EmbedSpec, precision: Precision) -> Encoder<CpuBackend> {
    let config = EncoderConfig::from_json(
        &std::fs::read_to_string(fixture(&format!("tiny_{name}/config.json"))).unwrap(),
    )
    .unwrap();
    let file = WeightFile::open(fixture(&format!("tiny_{name}/model.safetensors"))).unwrap();
    let weights = EncoderWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    Encoder::new(CpuBackend, config, &weights, spec, precision, 4, 64, 64).unwrap()
}

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn every_tokens_hidden_state_matches_the_reference_alone_and_batched() {
    let inputs = inputs();
    for name in ENCODERS {
        let mut model = encoder(name, EmbedSpec::default(), Precision::default());
        let all: Vec<&[u32]> = inputs.iter().map(Vec::as_slice).collect();
        let batched = model.hidden(&all).unwrap().to_vec();
        let mut first = 0;
        for (i, input) in inputs.iter().enumerate() {
            let want = reference(name, i);
            let alone = model.hidden(&[input]).unwrap().to_vec();
            let diff = max_difference(&alone, &want);
            assert!(
                diff < TOLERANCE,
                "{name}, input {i}: largest difference {diff}"
            );
            let rows = &batched[first * D..(first + input.len()) * D];
            assert!(
                max_difference(rows, &want) < TOLERANCE,
                "{name}, input {i} in a batch"
            );
            first += input.len();
            println!(
                "{name}, input {i} ({} tokens): largest difference {diff:.2e}",
                input.len()
            );
        }
    }
}

#[test]
fn pooled_vectors_are_the_cls_or_mean_of_the_reference() {
    let inputs = inputs();
    for (name, pooling) in [
        ("bert", Pooling::Cls),
        ("nomic", Pooling::Mean),
        ("xlmr", Pooling::Mean),
    ] {
        let spec = EmbedSpec {
            pooling,
            normalize: true,
        };
        let mut model = encoder(name, spec, Precision::default());
        let got = embed_all(&mut model, &inputs).unwrap();
        for (i, v) in got.iter().enumerate() {
            let mut want = vec![0.0; D];
            pool(&reference(name, i), D, spec, &mut want);
            assert!(max_difference(v, &want) < TOLERANCE, "{name}, input {i}");
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5);
        }
    }
}

#[test]
fn f16_weights_keep_the_vectors_pointing_the_same_way() {
    let inputs = inputs();
    for name in ENCODERS {
        let spec = EmbedSpec {
            pooling: Pooling::Mean,
            normalize: true,
        };
        let full = embed_all(&mut encoder(name, spec, Precision::default()), &inputs).unwrap();
        let half = embed_all(
            &mut encoder(name, spec, Precision::all(Dtype::F16)),
            &inputs,
        )
        .unwrap();
        for (a, b) in full.iter().zip(&half) {
            let cos = cosine(a, b);
            assert!(cos > 0.999, "{name}: cosine {cos}");
        }
    }
}

#[test]
fn a_decoder_embeds_with_its_last_token() {
    let inputs = inputs();
    let config = LlamaConfig::from_json(
        &std::fs::read_to_string(fixture("tiny_qwen3/config.json")).unwrap(),
    )
    .unwrap();
    let file = WeightFile::open(fixture("tiny_qwen3/model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    let mut model =
        Llama::new(CpuBackend, config, &weights, KvLayout::for_batch(4, 32, 4)).unwrap();
    for pooling in [Pooling::LastToken, Pooling::Mean] {
        let spec = EmbedSpec {
            pooling,
            normalize: true,
        };
        model.set_embed_spec(spec);
        let got = embed_all(&mut model, &inputs).unwrap();
        for (i, v) in got.iter().enumerate() {
            let mut want = vec![0.0; D];
            pool(&reference("qwen3", i), D, spec, &mut want);
            let diff = max_difference(v, &want);
            assert!(
                diff < TOLERANCE,
                "{pooling:?}, input {i}: largest difference {diff}"
            );
        }
    }
}

#[test]
fn an_embeddinggemma_s_tokens_see_both_ways() {
    for name in ["tiny_embeddinggemma", "tiny_embeddinggemma2"] {
        sees_both_ways(name);
    }
}

fn sees_both_ways(name: &str) {
    let json = std::fs::read_to_string(fixture(&format!("{name}_ref.json"))).unwrap();
    let json: serde_json::Value = serde_json::from_str(&json).unwrap();
    let inputs: Vec<Vec<u32>> = serde_json::from_value(json["inputs"].clone()).unwrap();
    let dir = fixture(name);
    let config =
        LlamaConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    assert!(config.both_ways && config.layer_rules(0).ranged && !config.layer_rules(5).ranged);
    let registry = DequantRegistry::with_defaults();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &registry, &config).unwrap();
    // EmbeddingGemma 2's vectors are as many sums of its hidden states.
    let projection = embedding_projection(&file, &registry, &config).unwrap();
    assert_eq!(projection.is_some(), name.ends_with('2'));
    let layout = KvLayout::for_batch(4, 64, 4);
    let mut model = Llama::new(CpuBackend, config, &weights, layout).unwrap();
    let refs = WeightFile::open(fixture(&format!("{name}_ref.safetensors"))).unwrap();
    // The first's last token alone saw the whole text in a causal model too.
    for pooling in [Pooling::Mean, Pooling::Cls] {
        let spec = EmbedSpec {
            pooling,
            normalize: false,
        };
        model.set_embed_spec(spec);
        let got = embed_all(&mut model, &inputs).unwrap();
        for (i, v) in got.iter().enumerate() {
            let hidden = load_f32(&refs, &registry, &format!("hidden_{i}")).unwrap();
            let v = match &projection {
                None => v.clone(),
                Some(p) => (p.chunks_exact(D))
                    .map(|row| row.iter().zip(v).map(|(w, x)| w * x).sum())
                    .collect(),
            };
            let mut want = vec![0.0; v.len()];
            pool(&hidden, v.len(), spec, &mut want);
            let diff = max_difference(&v, &want);
            assert!(diff < TOLERANCE, "{name}, {pooling:?}, input {i}: {diff}");
        }
    }
    // It reads a text whole or not at all.
    let pages = [0, 1];
    let chunk = |tokens, pos| SeqChunk {
        tokens,
        pos,
        pages: &pages,
        near: None,
        slot: 0,
        media: None,
        prompt_len: 0,
        outs: 1,
    };
    assert!(model.step_logits(&[chunk(&[5, 6], 0)]).is_ok());
    let refused = model
        .step_logits(&[chunk(&[7], 2)])
        .unwrap_err()
        .to_string();
    assert!(refused.contains("whole"), "{refused}");
}
