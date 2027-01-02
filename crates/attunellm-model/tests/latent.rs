//! Latent attention (Mistral 4) against Hugging Face transformers: the tiny
//! random model of make_mistral4_fixtures.py, as values and in Mistral's 8
//! bits, on the CPU in f32.

use std::path::PathBuf;

use attunellm_core::{Dtype, Precision, SeqChunk, generate_batch, load_f32};
use attunellm_cpu::CpuBackend;
use attunellm_loader::{GgufWeights, WeightFile, hf_files};
use attunellm_model::{Architecture, KvLayout, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

const VOCAB: usize = 96;
const GGUF: &str = "gguf";
/// Each model, and whose answers it must give.
const KEYS: [(&str, &str); 3] = [
    ("mistral4", "mistral4"),
    ("mistral4_fp8", "mistral4_fp8"),
    (GGUF, "mistral4"),
];

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn config(key: &str) -> LlamaConfig {
    let at = fixture(&format!("tiny_{key}")).join("config.json");
    LlamaConfig::from_json(&std::fs::read_to_string(at).unwrap()).unwrap()
}

/// `gguf` is the first as llama.cpp's converter writes it.
fn model(key: &str) -> Llama<CpuBackend> {
    let (c, weights): (_, LlamaWeights) = if key == GGUF {
        let file = GgufWeights::open(fixture("tiny_mistral4.gguf")).unwrap();
        let said = hf_files(&file).unwrap().config;
        let c = LlamaConfig::from_json(&said.to_string()).unwrap();
        let w = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
        (c, w)
    } else {
        let c = config(key);
        let at = fixture(&format!("tiny_{key}")).join("model.safetensors");
        let file = WeightFile::open(at).unwrap();
        let w = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
        (c, w)
    };
    let layout = KvLayout::for_batch(4, 64, 16);
    Llama::with_precision(CpuBackend, c, &weights, layout, Precision::all(Dtype::F32)).unwrap()
}

fn reference(key: &str, what: &str) -> Vec<Vec<u32>> {
    let text = std::fs::read_to_string(fixture("tiny_mistral4_ref.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    serde_json::from_value(json[key][what].clone()).unwrap()
}

#[test]
fn its_heads_are_those_of_the_cache() {
    let c = config("mistral4");
    assert_eq!(c.architecture, Architecture::Mistral4);
    assert_eq!((c.n_heads, c.n_kv_heads, c.head_dim), (4, 1, 64));
    assert_eq!((c.rotary_dim, c.mixed_dim_of(0)), (16, 96));
    let latent = c.latent.unwrap();
    assert_eq!(
        (latent.query, latent.latent, latent.value),
        (Some(32), 48, 24)
    );
    assert_eq!((latent.turned, latent.still), (16, 16));
    // (0.1 ln 4 + 1)^2 / sqrt(32)
    assert!(
        (c.attn_scale.unwrap() - 0.229_193).abs() < 1e-5,
        "{:?}",
        c.attn_scale
    );
    assert_eq!(c.moe_layers, [false, true, true]);
    let moe = c.moe.unwrap();
    assert_eq!(
        (moe.shared, moe.gated, moe.route.top_k),
        (Some(32), false, 2)
    );
}

/// Every position's logits, a token a step and a prompt in two parts.
#[test]
fn its_logits_match_transformers() {
    let refs = WeightFile::open(fixture("tiny_mistral4_ref.safetensors")).unwrap();
    for (key, of) in KEYS {
        let mut m = model(key);
        let mut worst = 0.0f32;
        for (i, p) in reference(of, "prompts").iter().enumerate() {
            let name = format!("{of}_logits_{i}");
            let want = load_f32(&refs, &DequantRegistry::with_defaults(), &name).unwrap();
            let first = p.len() / 2;
            let steps = (0..p.len())
                .map(|k| (k, k + 1))
                .chain([(0, first), (first, p.len())]);
            for (at, end) in steps {
                let got = m
                    .step_logits(&[SeqChunk {
                        tokens: &p[at..end],
                        pos: at,
                        pages: &[3, 0, 5, 1],
                        near: None,
                        slot: 0,
                        media: None,
                        prompt_len: 0,
                        outs: 1,
                    }])
                    .unwrap();
                let row = &want[(end - 1) * VOCAB..end * VOCAB];
                let off = got.iter().zip(row).map(|(a, b)| (a - b).abs());
                worst = off.fold(worst, f32::max);
            }
        }
        println!("{key}: largest difference {worst:.2e}");
        assert!(worst < 1e-4, "{key}: {worst}");
    }
}

#[test]
fn its_answers_match_transformers() {
    for (key, of) in KEYS {
        let prompts = reference(of, "prompts");
        let answers = generate_batch(&mut model(key), &prompts, 12, &[]).unwrap();
        assert_eq!(answers, reference(of, "greedy_12"), "{key}");
    }
}
