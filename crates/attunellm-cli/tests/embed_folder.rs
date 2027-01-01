//! A whole embedding folder end to end: `Embedder::open` on tiny_bert (a
//! WordPiece tokenizer, sentence-transformers' mean pooling and Normalize),
//! against `SentenceTransformer(...).encode` on the same texts (see
//! attunellm-model's make_embed_fixtures.py), and on tiny_embeddinggemma,
//! which has layers after its pooling and prompts
//! (make_embeddinggemma_fixtures.py).

use std::path::PathBuf;

use attunellm_cli::embed::Embedder;
use attunellm_cli::{Device, PrecisionChoice};
use attunellm_core::{EmbedSpec, Pooling, load_f32};
use attunellm_loader::WeightFile;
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

#[test]
fn a_sentence_transformers_folder_gives_its_own_vectors() {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_embed_ref.json")).unwrap())
            .unwrap();
    let texts: Vec<String> = json["texts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap().to_string())
        .collect();
    let file = WeightFile::open(fixture("tiny_embed_ref.safetensors")).unwrap();
    let want = load_f32(&file, &DequantRegistry::with_defaults(), "st_bert").unwrap();
    let mut e = Embedder::open(
        fixture("tiny_bert"),
        Device::Cpu,
        PrecisionChoice::Auto,
        4,
        64,
    )
    .unwrap();
    assert_eq!(
        e.spec,
        EmbedSpec {
            pooling: Pooling::Mean,
            normalize: true
        }
    );
    println!("{}", e.description);
    for (t, ids) in texts.iter().zip(json["text_ids"].as_array().unwrap()) {
        let ids: Vec<u32> = ids
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(e.encode(t).unwrap(), ids, "{t}");
    }
    let got = e.embed_texts(&texts).unwrap();
    for (i, v) in got.iter().enumerate() {
        let w = &want[i * 64..(i + 1) * 64];
        let diff = v
            .iter()
            .zip(w)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("text {i}: largest difference {diff:.2e}");
        assert!(diff < 1e-5, "text {i}: {diff}");
    }
}

#[test]
fn an_embeddinggemma_folder_gives_its_own_vectors_with_and_without_a_prompt() {
    let json = std::fs::read_to_string(fixture("tiny_embeddinggemma_ref.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&json).unwrap();
    let texts: Vec<String> = serde_json::from_value(json["texts"].clone()).unwrap();
    let file = WeightFile::open(fixture("tiny_embeddinggemma_ref.safetensors")).unwrap();
    let dir = fixture("tiny_embeddinggemma");
    let mut e = Embedder::open(dir, Device::Cpu, PrecisionChoice::Auto, 4, 64).unwrap();
    println!("{}", e.description);
    assert_eq!(e.dim(), 64);
    for (name, prompt) in [("plain", None), ("query", Some("query"))] {
        let want = load_f32(&file, &DequantRegistry::with_defaults(), name).unwrap();
        let before = e.prompts.get(prompt).unwrap().to_string();
        let asked: Vec<String> = texts.iter().map(|t| format!("{before}{t}")).collect();
        let got = e.embed_texts(&asked).unwrap();
        assert_eq!(got.len() * 64, want.len());
        for (v, w) in got.iter().zip(want.chunks_exact(64)) {
            let pairs = v.iter().zip(w).map(|(a, b)| (a - b).abs());
            let off = pairs.fold(0.0f32, f32::max);
            assert!(off < 1e-5, "{name}: {off}");
        }
    }
}
