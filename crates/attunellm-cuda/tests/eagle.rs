//! An EAGLE-3 head on the GPU: PyTorch's drafts, as on the CPU (see
//! attunellm-model/tests/eagle.rs), with every kernel of the attention plan.
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use attunellm_core::{AttentionKernel, AttentionPlan, Dtype, HeadAsk, Precision, SeqChunk};
use attunellm_cuda::CudaBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{
    Drafter, HeadConfig, HeadWeights, KvLayout, Llama, LlamaConfig, LlamaWeights, WithHead,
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

fn tiny(norm_before_residual: bool, precision: Precision) -> Llama<CudaBackend> {
    let registry = DequantRegistry::with_defaults();
    let read = |name| std::fs::read_to_string(fixture(name)).unwrap();
    let config = LlamaConfig::from_json(&read("tiny_llama/config.json")).unwrap();
    let file = WeightFile::open(fixture("tiny_llama/model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &registry, &config).unwrap();
    let text = read("tiny_eagle/config.json");
    let mut head = HeadConfig::from_json(&text, config.n_layers, config.hidden_size).unwrap();
    head.norm_before_residual = norm_before_residual;
    let file = WeightFile::open(fixture("tiny_eagle/model.safetensors")).unwrap();
    let with = WithHead {
        model: &weights,
        head: Drafter::Eagle(
            head.clone(),
            Box::new(HeadWeights::load(&file, &registry, &head).unwrap()),
        ),
    };
    let layout = KvLayout::for_batch(4, 32, 4);
    let backend = CudaBackend::new().expect("a CUDA GPU");
    Llama::with_precision(backend, config, &with, layout, precision).unwrap()
}

fn reference(key: &str) -> (Vec<u32>, Vec<Vec<u32>>) {
    let text = std::fs::read_to_string(fixture("tiny_eagle_ref.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        let all = v.as_array().unwrap().iter();
        all.map(|v| v.as_u64().unwrap() as u32).collect()
    };
    let drafts = json[key].as_array().unwrap().iter().map(ids).collect();
    (ids(&json["text"]), drafts)
}

const PAGES: [&[u32]; 2] = [&[3, 1, 6, 2, 9, 8, 10], &[0, 4, 5, 7, 11, 12, 13]];

fn chunk<'a>(text: &'a [u32], from: usize, to: usize, slot: usize) -> SeqChunk<'a> {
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

fn ask<'a>(text: &'a [u32], row: usize, from: usize, to: usize, slot: usize) -> HeadAsk<'a> {
    HeadAsk {
        row,
        next: &text[from + 1..to + 1],
        pos: from,
        pages: PAGES[slot],
        near: None,
        guesses: 4,
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn drafts_on_the_gpu_match_pytorch() {
    for (key, before) in [("drafts", false), ("drafts_norm_before_residual", true)] {
        let (text, want) = reference(key);
        let mut model = tiny(before, Precision::default());
        let mut out = Vec::new();
        for (t, want) in want.iter().enumerate() {
            model.step(&[chunk(&text, t, t + 1, 0)]).unwrap();
            model
                .draft(&[ask(&text, 0, t, t + 1, 0)], &mut out)
                .unwrap();
            assert_eq!(out, *want, "{key}, after token {t}");
        }
        for kernel in AttentionKernel::ALL {
            let mut model = tiny(before, Precision::default());
            model.set_attention_plan(AttentionPlan {
                decode: kernel,
                decode_one: kernel,
                decode_long: kernel,
                prefill: kernel,
            });
            let steps = [((0, 7), (0, 2)), ((7, 8), (2, 13)), ((8, 20), (13, 14))];
            for ((a, b), (c, d)) in steps {
                let chunks = [chunk(&text, a, b, 0), chunk(&text, c, d, 1)];
                model.step(&chunks).unwrap();
                let asks = [ask(&text, 0, a, b, 0), ask(&text, b - a, c, d, 1)];
                model.draft(&asks, &mut out).unwrap();
                assert_eq!(out[..4], want[b - 1], "{key}, {kernel:?}, up to {b}");
                assert_eq!(
                    out[4..],
                    want[d - 1],
                    "{key}, {kernel:?}, up to {d} beside it"
                );
            }
        }
    }
}

/// f16 weights and cache round a little; most guesses stay.
#[test]
#[ignore = "needs a CUDA GPU"]
fn f16_drafts_on_the_gpu_are_nearly_the_same() {
    let (text, want) = reference("drafts");
    let mut model = tiny(false, Precision::all(Dtype::F16));
    let (mut out, mut same) = (Vec::new(), 0);
    for (t, want) in want.iter().enumerate() {
        model.step(&[chunk(&text, t, t + 1, 0)]).unwrap();
        model
            .draft(&[ask(&text, 0, t, t + 1, 0)], &mut out)
            .unwrap();
        same += usize::from(out == *want);
    }
    assert!(same + 2 >= want.len(), "{same} of {}", want.len());
}
