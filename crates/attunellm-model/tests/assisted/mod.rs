//! The tiny Gemma 4s with assistants (`fixtures/make_assistant_fixtures.py`)
//! on any backend, and transformers' drafts: for this crate's tests and the
//! GPU's.

use std::path::{Path, PathBuf};

use attunellm_core::{Backend, HeadAsk, Precision, SeqChunk};
use attunellm_loader::WeightFile;
use attunellm_model::{Drafter, KvLayout, Llama, LlamaConfig, LlamaWeights, WithHead};
use attunellm_quant::DequantRegistry;

/// E2B's kind, whose assistant chooses by clusters, and 31B's.
pub const KINDS: [&str; 2] = ["small", "large"];
pub const GUESSES: usize = 4;
const PAGES: [&[u32]; 2] = [&[3, 1, 6, 2, 9, 8, 10], &[0, 4, 5, 7, 11, 12, 13]];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../attunellm-model/tests/fixtures")
        .join(name)
}

fn read(name: &str) -> String {
    std::fs::read_to_string(fixture(name)).unwrap()
}

pub fn layout() -> KvLayout {
    KvLayout::for_batch(4, 32, 4)
}

/// The model of a kind, with its assistant or without.
pub fn tiny<B: Backend>(
    b: B,
    kind: &str,
    with: bool,
    layout: KvLayout,
    precision: Precision,
) -> Llama<B> {
    let registry = DequantRegistry::with_defaults();
    let (model, assistant) = (
        format!("tiny_assisted_{kind}"),
        format!("tiny_assistant_{kind}"),
    );
    let config = LlamaConfig::from_json(&read(&format!("{model}/config.json"))).unwrap();
    let file = WeightFile::open(fixture(&model).join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &registry, &config).unwrap();
    if !with {
        return Llama::with_precision(b, config, &weights, layout, precision).unwrap();
    }
    let text = read(&format!("{assistant}/config.json"));
    let file = WeightFile::open(fixture(&assistant).join("model.safetensors")).unwrap();
    let with = WithHead {
        model: &weights,
        head: Drafter::load(&file, &registry, &text, &config).unwrap(),
    };
    Llama::with_precision(b, config, &with, layout, precision).unwrap()
}

/// The text, and the tokens drafted after each of its places.
pub fn reference(kind: &str) -> (Vec<u32>, Vec<Vec<u32>>) {
    let json: serde_json::Value = serde_json::from_str(&read("tiny_assistant_ref.json")).unwrap();
    let text = serde_json::from_value(json["text"].clone()).unwrap();
    (text, serde_json::from_value(json[kind].clone()).unwrap())
}

pub fn chunk(text: &[u32], from: usize, to: usize, slot: usize) -> SeqChunk<'_> {
    SeqChunk {
        tokens: &text[from..to],
        pos: from,
        pages: PAGES[slot],
        near: None,
        slot,
        media: None,
        prompt_len: 0,
        outs: 1,
    }
}

/// For the tokens from `from` to `to`, whose first is the step's row `row`.
pub fn ask(text: &[u32], row: usize, from: usize, to: usize, slot: usize) -> HeadAsk<'_> {
    HeadAsk {
        row,
        next: &text[from + 1..to + 1],
        pos: from,
        pages: PAGES[slot],
        near: None,
        guesses: GUESSES,
    }
}

/// The drafts after every token of the text, read one by one: as far as they
/// are transformers', and how many there are.
pub fn drafts_right<B: Backend>(model: &mut Llama<B>, kind: &str) -> (usize, usize) {
    let (text, want) = reference(kind);
    let (mut right, mut all, mut out) = (0, 0, Vec::new());
    for (t, want) in want.iter().enumerate() {
        model.step(&[chunk(&text, t, t + 1, 0)]).unwrap();
        model
            .draft(&[ask(&text, 0, t, t + 1, 0)], &mut out)
            .unwrap();
        right += out.iter().zip(want).take_while(|(a, b)| a == b).count();
        all += want.len();
    }
    (right, all)
}
