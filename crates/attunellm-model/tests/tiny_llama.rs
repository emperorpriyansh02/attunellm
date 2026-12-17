//! The forward pass against Hugging Face transformers.
//!
//! `tests/fixtures/tiny_llama/` is a 2-layer random Llama saved by
//! transformers; `tiny_llama_ref.*` holds its logits, final hidden states and
//! greedy tokens for a fixed input, computed by transformers in float32
//! (see `tests/fixtures/make_fixtures.py`). AttuneLLM must reproduce them.

use std::path::PathBuf;

use attunellm_core::{generate, load_f32};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Llama, LlamaConfig, ModelError};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn tiny(max_context: usize) -> Llama<CpuBackend> {
    let config = LlamaConfig::from_json(
        &std::fs::read_to_string(fixture("tiny_llama/config.json")).unwrap(),
    )
    .unwrap();
    let file = WeightFile::open(fixture("tiny_llama/model.safetensors")).unwrap();
    Llama::load(
        CpuBackend,
        &file,
        &DequantRegistry::with_defaults(),
        config,
        max_context,
    )
    .unwrap()
}

struct Reference {
    input_ids: Vec<u32>,
    greedy: Vec<u32>,
    logits: Vec<f32>, // [8, 96]
    hidden: Vec<f32>, // [3, 8, 32]: embeddings, after layer 0, after the final norm
}

fn reference() -> Reference {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_llama_ref.json")).unwrap())
            .unwrap();
    let ids = |key: &str| -> Vec<u32> {
        json[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect()
    };
    let file = WeightFile::open(fixture("tiny_llama_ref.safetensors")).unwrap();
    let registry = DequantRegistry::with_defaults();
    Reference {
        input_ids: ids("input_ids"),
        greedy: ids("greedy_16"),
        logits: load_f32(&file, &registry, "logits").unwrap(),
        hidden: load_f32(&file, &registry, "hidden_states").unwrap(),
    }
}

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn logits_match_transformers_at_every_position() {
    let r = reference();
    let mut model = tiny(64);
    for (pos, &token) in r.input_ids.iter().enumerate() {
        let logits = model.forward(token, pos).unwrap();
        let expected = &r.logits[pos * 96..(pos + 1) * 96];
        let diff = max_difference(logits, expected);
        assert!(
            diff < TOLERANCE,
            "position {pos}: largest difference {diff}"
        );
    }
}

#[test]
fn final_hidden_state_matches_transformers() {
    let r = reference();
    let mut model = tiny(64);
    for (pos, &token) in r.input_ids.iter().enumerate() {
        model.forward(token, pos).unwrap();
        let expected = &r.hidden[(2 * 8 + pos) * 32..(2 * 8 + pos + 1) * 32];
        let diff = max_difference(&model.final_hidden().unwrap(), expected);
        assert!(
            diff < TOLERANCE,
            "position {pos}: largest difference {diff}"
        );
    }
}

#[test]
fn greedy_generation_matches_transformers() {
    let r = reference();
    let mut model = tiny(64);
    assert_eq!(
        generate(&mut model, &r.input_ids, 16, &[]).unwrap(),
        r.greedy
    );
}

#[test]
fn positions_must_come_in_order() {
    let mut model = tiny(64);
    model.forward(1, 0).unwrap();
    assert!(matches!(
        model.forward(5, 2),
        Err(ModelError::OutOfOrder {
            pos: 2,
            expected: 1
        })
    ));
}

#[test]
fn a_token_outside_the_vocabulary_is_an_error() {
    let mut model = tiny(64);
    assert!(matches!(
        model.forward(96, 0),
        Err(ModelError::TokenOutOfRange {
            token: 96,
            vocab: 96
        })
    ));
}

#[test]
fn the_context_limit_is_enforced() {
    let mut model = tiny(2);
    model.forward(1, 0).unwrap();
    model.forward(2, 1).unwrap();
    assert!(matches!(
        model.forward(3, 2),
        Err(ModelError::ContextFull { max: 2 })
    ));
}
