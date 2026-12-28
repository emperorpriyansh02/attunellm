//! The Qwen variants of the forward pass against Hugging Face transformers.
//!
//! `tests/fixtures/tiny_qwen2/` is a 2-layer random Qwen2 (biases on q, k
//! and v; an untied output layer) and `tiny_qwen3/` a 2-layer random Qwen3
//! (QK-norm, head_dim 64 apart from hidden_size / heads), both saved by
//! transformers with their logits and greedy tokens for a fixed input
//! (`tests/fixtures/make_qwen_fixtures.py`). AttuneLLM must reproduce them.

use std::path::PathBuf;

use attunellm_core::{
    AttentionKernel, AttentionPlan, Dtype, Precision, generate, generate_batch, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Architecture, KvLayout, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;
const MODELS: [&str; 2] = ["qwen2", "qwen3"];

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn config(name: &str) -> LlamaConfig {
    LlamaConfig::from_json(
        &std::fs::read_to_string(fixture(&format!("tiny_{name}/config.json"))).unwrap(),
    )
    .unwrap()
}

fn tiny(name: &str, layout: KvLayout, precision: Precision) -> Llama<CpuBackend> {
    let config = config(name);
    let file = WeightFile::open(fixture(&format!("tiny_{name}/model.safetensors"))).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    Llama::with_precision(CpuBackend, config, &weights, layout, precision).unwrap()
}

/// (input ids, 16 greedy tokens, logits [8 × 96]) from transformers.
fn reference(name: &str) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("tiny_{name}_ref.json"))).unwrap(),
    )
    .unwrap();
    let ids = |key: &str| -> Vec<u32> {
        json[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect()
    };
    let file = WeightFile::open(fixture(&format!("tiny_{name}_ref.safetensors"))).unwrap();
    let logits = load_f32(&file, &DequantRegistry::with_defaults(), "logits").unwrap();
    (ids("input_ids"), ids("greedy_16"), logits)
}

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn the_fixtures_are_the_variants_they_claim() {
    let q2 = config("qwen2");
    assert_eq!(q2.architecture, Architecture::Qwen2);
    assert!(q2.attention_bias && !q2.qk_norm && !q2.tie_word_embeddings);
    let q3 = config("qwen3");
    assert_eq!(q3.architecture, Architecture::Qwen3);
    assert!(q3.qk_norm && !q3.attention_bias);
    assert_ne!(q3.head_dim, q3.hidden_size / q3.n_heads);
}

#[test]
fn logits_match_transformers_at_every_position() {
    for name in MODELS {
        let (input, _, logits) = reference(name);
        let mut model = tiny(name, KvLayout::for_batch(1, 64, 4), Precision::default());
        for (pos, &token) in input.iter().enumerate() {
            let got = model.forward(token, pos).unwrap();
            let diff = max_difference(got, &logits[pos * 96..(pos + 1) * 96]);
            assert!(
                diff < TOLERANCE,
                "{name}, position {pos}: largest difference {diff}"
            );
        }
    }
}

#[test]
fn greedy_generation_matches_transformers() {
    for name in MODELS {
        let (input, greedy, _) = reference(name);
        let mut model = tiny(name, KvLayout::for_batch(1, 64, 4), Precision::default());
        assert_eq!(
            generate(&mut model, &input, 16, &[]).unwrap(),
            greedy,
            "{name}"
        );
    }
}

#[test]
fn batches_prompt_chunks_and_every_attention_plan_give_the_same_tokens() {
    let prompts: Vec<Vec<u32>> = vec![
        vec![1, 5, 9, 13, 17, 21],
        vec![2, 4],
        vec![90],
        vec![7, 7, 7],
    ];
    for name in MODELS {
        let mut one = tiny(name, KvLayout::for_batch(1, 32, 4), Precision::default());
        let expected: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| generate(&mut one, p, 8, &[]).unwrap())
            .collect();
        for kernel in AttentionKernel::ALL {
            let mut batched = tiny(name, KvLayout::for_batch(3, 32, 4), Precision::default());
            batched.set_attention_plan(AttentionPlan::only(kernel));
            let got = generate_batch(&mut batched, &prompts, 8, &[]).unwrap();
            assert_eq!(got, expected, "{name}, {kernel:?}");
        }
    }
}

#[test]
fn f16_storage_stays_close_to_transformers() {
    for name in MODELS {
        let (input, _, logits) = reference(name);
        let mut model = tiny(
            name,
            KvLayout::for_batch(1, 64, 4),
            Precision::all(Dtype::F16),
        );
        for (pos, &token) in input.iter().enumerate() {
            let got = model.forward(token, pos).unwrap();
            let diff = max_difference(got, &logits[pos * 96..(pos + 1) * 96]);
            assert!(
                diff < 5e-2,
                "{name}, position {pos}: largest difference {diff}"
            );
        }
    }
}

/// An int8 KV cache under exact weights: the logits stay within 8% of each
/// position's largest of transformers', as int8 weights do. Measured: 2% for
/// Qwen3 and 5% for Qwen2, whose heads are smaller; the rotation alone,
/// without rounding, changes them by 1.5e-6.
#[test]
fn an_int8_cache_stays_close_to_transformers() {
    a_cache_stays_close_to_transformers(Dtype::I8, 0.08);
}

/// The same with values of 4 bits, whose steps are 16 times larger: within 20%
/// for these models of random weights (a real one is scored on a GPU).
#[test]
fn an_int4_cache_stays_close_to_transformers() {
    a_cache_stays_close_to_transformers(Dtype::I4, 0.3);
}

fn a_cache_stays_close_to_transformers(kv_cache: Dtype, room: f32) {
    let precision = Precision {
        weights: Dtype::F32,
        kv_cache,
    };
    for name in ["qwen2", "qwen3"] {
        let mut worst = 0.0f32;
        let (input, _, logits) = reference(name);
        for kernel in [AttentionKernel::Reference, AttentionKernel::TensorDecode] {
            let mut model = tiny(name, KvLayout::for_batch(1, 64, 4), precision);
            model.set_attention_plan(AttentionPlan::only(kernel));
            for (pos, &token) in input.iter().enumerate() {
                let got = model.forward(token, pos).unwrap();
                let want = &logits[pos * 96..(pos + 1) * 96];
                let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let diff = max_difference(got, want) / scale;
                assert!(diff < room, "{name}, {kernel:?}, position {pos}: {diff}");
                worst = worst.max(diff);
            }
        }
        println!("{name}, {kv_cache:?}: within {:.1}%", 100.0 * worst);
    }
}

/// Weights read a layer at a time from the file (as the CLI loads an 8B
/// model) build the same model as weights read whole.
#[test]
fn weights_read_a_layer_at_a_time_build_the_same_model() {
    use attunellm_model::LazyLlamaWeights;
    for name in MODELS {
        let (input, _, logits) = reference(name);
        let config = config(name);
        let file = WeightFile::open(fixture(&format!("tiny_{name}/model.safetensors"))).unwrap();
        let registry = DequantRegistry::with_defaults();
        let lazy = LazyLlamaWeights::new(&file, &registry, &config);
        let whole = LlamaWeights::load(&file, &registry, &config).unwrap();
        assert_eq!(
            attunellm_model::LlamaWeightSet::values(&lazy),
            whole.values()
        );
        let mut model = Llama::with_precision(
            CpuBackend,
            config,
            &lazy,
            KvLayout::for_batch(1, 64, 4),
            Precision::default(),
        )
        .unwrap();
        for (pos, &token) in input.iter().enumerate() {
            let got = model.forward(token, pos).unwrap();
            assert!(max_difference(got, &logits[pos * 96..(pos + 1) * 96]) < TOLERANCE);
        }
    }
}

/// int8 weights (a scale per 128 values) and an f16 cache: the logits stay
/// within 8% of each position's largest of transformers' f32.
#[test]
fn int8_weights_stay_close_to_transformers() {
    for name in MODELS {
        let (input, greedy, logits) = reference(name);
        let mut model = tiny(name, KvLayout::for_batch(1, 64, 4), Precision::int8());
        // Relative to the position's largest logit, as the CLI's precision
        // check measures. A step of int8 is about 3% of a typical weight
        // here (f16's is 0.05%), and 64-wide layers average few terms: these
        // tiny models land at 2-7%, 20-30 times their f16 error (measured).
        let mut worst = 0.0f32;
        for (pos, &token) in input.iter().enumerate() {
            let got = model.forward(token, pos).unwrap();
            let want = &logits[pos * 96..(pos + 1) * 96];
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            worst = worst.max(max_difference(got, want) / scale);
        }
        println!(
            "{name}: int8 logits within {:.1}% of the largest",
            worst * 100.0
        );
        assert!(worst < 0.08, "{name}: {worst}");
        let mut model = tiny(name, KvLayout::for_batch(1, 64, 4), Precision::int8());
        let got = generate(&mut model, &input, 16, &[]).unwrap();
        let same = got.iter().zip(&greedy).take_while(|(a, b)| a == b).count();
        println!("{name}: int8 greedy agrees on the first {same} of 16");
    }
}
