//! Layers with a sliding window on pages of their own, only as many as the
//! windows reach: the tiny Gemmas give the tokens they give with every page,
//! for prompts and answers longer than their windows, shared starts and
//! preemptions included.

use std::path::PathBuf;

use attunellm_core::{BatchLanguageModel, Dtype, NearLayout, Precision, generate, generate_batch};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

fn model(name: &str, dtype: Dtype, near_pages: Option<usize>, tokens: usize) -> Llama<CpuBackend> {
    let dir: PathBuf = [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect();
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let c = LlamaConfig::from_json(&config).unwrap();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    let layout = KvLayout {
        near_pages,
        max_tokens: tokens,
        ..KvLayout::for_batch(3, 96, 4)
    };
    Llama::with_precision(CpuBackend, c, &weights, layout, Precision::all(dtype)).unwrap()
}

/// Prompts of 1 to 60 tokens, half of them after one start of 21.
fn prompts() -> Vec<Vec<u32>> {
    let token = |i: usize, k: usize| ((i * 37 + k * 11 + k * k) % 90 + 3) as u32;
    (0..9)
        .map(|i| {
            let own = 1 + (i * 23) % 40;
            let start = (0..21 * (i % 2)).map(|k| token(100, k));
            start.chain((0..own).map(|k| token(i, k))).collect()
        })
        .collect()
}

/// `name` in `dtype`, in steps of up to `tokens` tokens.
fn few_pages_change_no_token(name: &str, dtype: Dtype, tokens: usize) {
    let prompts = prompts();
    let mut whole = model(name, dtype, None, tokens);
    assert_eq!(whole.near_pages(), None, "everything fits");
    let want = generate_batch(&mut whole, &prompts, 20, &[]).unwrap();
    // Windows of 8 in pages of 4: room for the batch, and for one.
    let shape = NearLayout {
        pages: 0,
        window: 8,
    };
    for pages in [3, 1].map(|n| shape.for_batch(n, tokens, 4)) {
        let mut m = model(name, dtype, Some(pages), tokens);
        assert_eq!(m.near_pages(), Some(NearLayout { pages, ..shape }));
        let got = generate_batch(&mut m, &prompts, 20, &[]).unwrap();
        assert_eq!(got, want, "{name}, {pages} near pages");
        // One sequence, without a scheduler to number its near pages.
        let got = generate(&mut m, &prompts[7], 20, &[]).unwrap();
        assert_eq!(got, want[7], "{name}, {pages} near pages, alone");
    }
}

#[test]
fn gemma_2() {
    few_pages_change_no_token("tiny_gemma2", Dtype::F32, 32);
}

#[test]
fn gemma_3() {
    few_pages_change_no_token("tiny_gemma3_long", Dtype::F16, 12);
}

#[test]
fn gemma_3n() {
    few_pages_change_no_token("tiny_gemma3n", Dtype::F32, 12);
}

#[test]
fn gemma_4() {
    few_pages_change_no_token("tiny_gemma4", Dtype::F16, 32);
}
