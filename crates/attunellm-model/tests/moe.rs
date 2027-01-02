//! Mixture-of-experts models against Hugging Face transformers: the tiny
//! random models of make_moe_fixtures.py on the CPU in f32.

use std::path::PathBuf;

use attunellm_core::{Dtype, MoeRoute, Precision, SeqChunk, generate_batch, load_f32};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Architecture, KvLayout, Llama, LlamaConfig, LlamaWeights, MoeConfig};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;
const VOCAB: usize = 96;
const MODELS: [&str; 5] = [
    "qwen3_moe",
    "qwen2_moe",
    "qwen35_moe",
    "mixtral",
    "gemma4_moe",
];

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn config_json(name: &str) -> serde_json::Value {
    let path = fixture(&format!("tiny_{name}")).join("config.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn config(name: &str) -> LlamaConfig {
    LlamaConfig::from_json(&config_json(name).to_string()).unwrap()
}

fn model(name: &str, precision: Precision) -> Llama<CpuBackend> {
    let c = config(name);
    let path = fixture(&format!("tiny_{name}")).join("model.safetensors");
    let file = WeightFile::open(path).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    let layout = KvLayout::for_batch(4, 64, 16);
    Llama::with_precision(CpuBackend, c, &weights, layout, precision).unwrap()
}

fn reference(name: &str, key: &str) -> Vec<Vec<u32>> {
    let text = std::fs::read_to_string(fixture("tiny_moe_ref.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    serde_json::from_value(json[name][key].clone()).unwrap()
}

#[test]
fn reads_each_family_s_experts() {
    let moe = |experts, top_k, normalize, intermediate, shared| {
        Some(MoeConfig {
            route: MoeRoute {
                experts,
                top_k,
                normalize,
            },
            intermediate,
            shared,
            gated: shared.is_some(),
            normed: false,
        })
    };
    let c = config("qwen3_moe");
    assert_eq!(c.architecture, Architecture::Qwen3);
    assert_eq!(c.moe, moe(8, 3, false, 32, None));
    assert_eq!(c.moe_layers, [true, false, true]);
    assert_eq!(c.layer_intermediate, [0, 128, 0]);
    assert!(c.moe_of(1).is_none() && c.moe_of(2).is_some());
    assert_eq!(config("qwen2_moe").moe, moe(6, 2, false, 32, Some(96)));
    assert_eq!(config("qwen35_moe").moe, moe(8, 2, true, 32, Some(64)));
    let c = config("mixtral");
    assert_eq!(c.architecture, Architecture::Mistral);
    assert_eq!(c.moe, moe(4, 2, true, 64, None));
    let c = config("gemma4_moe");
    assert_eq!(c.architecture, Architecture::Gemma4);
    let normed = moe(8, 3, true, 32, Some(96)).map(|m| MoeConfig {
        normed: true,
        gated: false,
        ..m
    });
    assert_eq!(c.moe, normed);
    assert_eq!((c.kv_heads_of(0), c.kv_heads_of(1)), (2, 1));
    assert_eq!((c.head_dim_of(0), c.head_dim_of(1)), (32, 64));
    assert_eq!(
        (c.kv_dim_of(0), c.kv_dim_of(1), c.max_kv_dim()),
        (64, 64, 64)
    );
    assert!(!c.values_are_keys(0) && c.values_are_keys(1));
}

#[test]
fn a_config_without_its_experts_is_refused() {
    for (key, name) in [
        ("num_local_experts", "num_experts"),
        ("num_experts_per_tok", "num_experts_per_tok"),
        ("moe_intermediate_size", "moe_intermediate_size"),
    ] {
        let mut json = config_json("qwen3_moe");
        json.as_object_mut().unwrap().remove(key);
        let e = LlamaConfig::from_json(&json.to_string()).unwrap_err();
        assert!(e.to_string().contains(name), "{e}");
    }
    let mut json = config_json("qwen3_moe");
    json["num_experts_per_tok"] = 9.into();
    assert!(LlamaConfig::from_json(&json.to_string()).is_err());
    // Its dense layer needs a width.
    let mut json = config_json("qwen3_moe");
    json.as_object_mut().unwrap().remove("intermediate_size");
    assert!(LlamaConfig::from_json(&json.to_string()).is_err());
}

/// Every position's logits, a prompt a sequence and all in one step, against
/// transformers'.
#[test]
fn logits_match_transformers() {
    let file = WeightFile::open(fixture("tiny_moe_ref.safetensors")).unwrap();
    for name in MODELS {
        let mut m = model(name, Precision::all(Dtype::F32));
        let prompts = reference(name, "prompts");
        let longest = prompts.iter().map(Vec::len).max().unwrap();
        let mut worst = 0.0f32;
        for k in 0..longest {
            // One token of each prompt that still has one.
            let live: Vec<usize> = (0..prompts.len())
                .filter(|&i| k < prompts[i].len())
                .collect();
            let pages: Vec<[u32; 1]> = live.iter().map(|&i| [i as u32]).collect();
            let chunks: Vec<SeqChunk<'_>> = live
                .iter()
                .zip(&pages)
                .map(|(&i, pages)| SeqChunk {
                    tokens: &prompts[i][k..=k],
                    pos: k,
                    pages,
                    near: None,
                    slot: i,
                    media: None,
                    prompt_len: 0,
                    outs: 1,
                })
                .collect();
            let got = m.step_logits(&chunks).unwrap();
            for (row, i) in got.chunks(VOCAB).zip(&live) {
                let want = load_f32(
                    &file,
                    &DequantRegistry::with_defaults(),
                    &format!("{name}_logits_{i}"),
                )
                .unwrap();
                let want = &want[k * VOCAB..(k + 1) * VOCAB];
                let off = row.iter().zip(want).map(|(a, b)| (a - b).abs());
                worst = worst.max(off.fold(0.0, f32::max));
            }
        }
        println!("{name}: largest difference {worst:.2e}");
        assert!(worst < TOLERANCE, "{name}: {worst}");
    }
}

#[test]
fn greedy_tokens_match_transformers_in_a_batch() {
    for name in MODELS {
        let mut m = model(name, Precision::all(Dtype::F32));
        let prompts = reference(name, "prompts");
        let got = generate_batch(&mut m, &prompts, 12, &[]).unwrap();
        assert_eq!(got, reference(name, "greedy_12"), "{name}");
    }
}

/// Experts stored in f16 and int8 run too, close to the f32 ones (int8 less
/// so: where two of these random models' experts score alike, a rounding
/// changes which one a token goes to).
#[test]
fn experts_run_in_every_precision() {
    for name in MODELS {
        let prompt = &reference(name, "prompts")[0];
        let chunk = [SeqChunk {
            tokens: prompt,
            pos: 0,
            pages: &[0],
            near: None,
            slot: 0,
            media: None,
            prompt_len: 0,
            outs: 1,
        }];
        let mut full = model(name, Precision::all(Dtype::F32));
        let want = full.step_logits(&chunk).unwrap().to_vec();
        let size = want.iter().map(|v| v.abs()).fold(0.0, f32::max);
        for (weights, bound) in [(Dtype::F16, 0.01), (Dtype::I8, 0.3)] {
            let precision = Precision {
                weights,
                kv_cache: Dtype::F32,
            };
            let mut m = model(name, precision);
            let got = m.step_logits(&chunk).unwrap();
            let off = got.iter().zip(&want).map(|(a, b)| (a - b).abs());
            let off = off.fold(0.0, f32::max) / size;
            println!("{name} {}: {off:.4}", weights.name());
            assert!(off < bound, "{name} in {}: {off}", weights.name());
        }
    }
}
