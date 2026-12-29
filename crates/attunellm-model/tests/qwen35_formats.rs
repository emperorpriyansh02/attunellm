//! Qwen3.5 in every format its quantized checkpoints are published in, against
//! transformers.
//!
//! `tests/fixtures/tiny_qwen35_quant/` has the tiny Qwen3.5 and its mixture as
//! the published models store them (`make_qwen35_quant_fixtures.py` names the
//! model each layout is from), packed by the formats' own libraries, and the
//! logits transformers computes with the matrices dequantized.

use std::path::PathBuf;

use attunellm_core::{Precision, QuantCode, load_f32};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{
    CheckpointQuant, KvLayout, LazyLlamaWeights, Llama, LlamaConfig, LlamaWeightSet, Matrix, Mixer,
};
use attunellm_quant::{DequantRegistry, NumberFormat};

const PROMPT: [u32; 12] = [1, 5, 17, 42, 9, 63, 3, 30, 11, 77, 24, 58];

fn fixture(name: &str) -> PathBuf {
    [
        env!("CARGO_MANIFEST_DIR"),
        "tests",
        "fixtures",
        "tiny_qwen35_quant",
        name,
    ]
    .iter()
    .collect()
}

/// Each format, and how the engine keeps a linear layer's q, k and v, and a
/// feed-forward's gate (`None`: as values).
fn formats() -> Vec<(&'static str, Option<QuantCode>, Option<QuantCode>)> {
    use QuantCode::{Blocks, F4E2M1, F8E4M3, I8, U4, U8, U8Min};
    let same = |name, code| (name, Some(code), Some(code));
    vec![
        same("awq", U4),
        ("gptq4", None, Some(U4)),
        same("fp8", F8E4M3),
        same("ct_int4", U4),
        same("ct_int4a", U4),
        ("ct_int8a", None, Some(U8)),
        ("ct_int8_int4", Some(I8), Some(U4)),
        same("ct_int5", U8),
        same("ct_int6", I8),
        same("ct_int5_gaps", I8),
        same("ct_int8c", I8),
        same("ct_fp8", F8E4M3),
        same("ct_nvfp4", F4E2M1),
        ("ct_mixed", Some(F8E4M3), Some(F4E2M1)),
        ("modelopt", Some(F8E4M3), Some(F4E2M1)),
        same("mlx4", Blocks(NumberFormat::Q4_1)),
        same("mlx5", Blocks(NumberFormat::Q5_1)),
        same("mlx6", U8Min),
        same("mlx8", U8Min),
        ("moe_modelopt", Some(F8E4M3), Some(F4E2M1)),
        ("moe_ct_nvfp4", None, Some(F4E2M1)),
        ("moe_fp8", Some(F8E4M3), Some(F8E4M3)),
        ("moe_gptq4", None, Some(U4)),
    ]
}

fn open(name: &str) -> (LlamaConfig, WeightFile) {
    let json = std::fs::read_to_string(fixture(name).join("config.json")).unwrap();
    let config = LlamaConfig::from_json(&json).unwrap_or_else(|e| panic!("{name}: {e}"));
    (
        config,
        WeightFile::open(fixture(name).join("model.safetensors")).unwrap(),
    )
}

#[test]
fn every_published_format_gives_transformers_logits() {
    let registry = DequantRegistry::with_defaults();
    let reference = WeightFile::open(fixture("ref.safetensors")).unwrap();
    for (name, ..) in formats() {
        let (config, file) = open(name);
        assert!(config.quant.is_quantized(), "{name}");
        let weights = LazyLlamaWeights::new(&file, &registry, &config);
        let vocab = config.vocab_size;
        let mut model = Llama::with_precision(
            CpuBackend,
            config,
            &weights,
            KvLayout::for_batch(1, 64, 4),
            Precision::default(),
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let want = load_f32(&reference, &registry, name).unwrap();
        let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let mut worst = 0.0f32;
        for (pos, &t) in PROMPT.iter().enumerate() {
            let got = model.forward(t, pos).unwrap();
            for (a, b) in got.iter().zip(&want[pos * vocab..]) {
                worst = worst.max((a - b).abs() / largest);
            }
        }
        println!("{name}: logits within {worst:.1e} of transformers'");
        assert!(worst < 2e-4, "{name}: {worst}");
    }
}

/// What a checkpoint quantized stays so on its way to the backend.
#[test]
fn every_published_format_keeps_its_matrices_quantized() {
    let registry = DequantRegistry::with_defaults();
    let code = |m: &Matrix| match m {
        Matrix::Quantized(q) => {
            q.validate().unwrap();
            Some(q.code)
        }
        Matrix::Dense(_) => None,
    };
    for (name, linear, mlp) in formats() {
        let (config, file) = open(name);
        let weights = LazyLlamaWeights::new(&file, &registry, &config);
        let l = weights.layer(0).unwrap();
        let Mixer::Linear(w) = &l.mixer else {
            panic!("{name}: layer 0 is linear")
        };
        assert_eq!(code(&w.w_qkv), linear, "{name}");
        assert_eq!(code(&w.w_out), linear, "{name}");
        let gate = match &l.mlp {
            Some(m) if l.moe.is_none() => code(&m.gate),
            _ => code(&weights.experts(0).unwrap()[3].gate),
        };
        assert_eq!(gate, mlp, "{name}");
        // The query and the gate rows of `q_proj` part without values.
        let Mixer::Attention(a) = &weights.layer(3).unwrap().mixer else {
            panic!("{name}: layer 3 is attention")
        };
        assert_eq!(code(&a.wq).is_some(), code(&a.wk).is_some(), "{name}");
        assert_eq!(a.w_out_gate.as_ref().map(code), Some(code(&a.wq)), "{name}");
    }
}

#[test]
fn what_cannot_be_read_right_is_refused_by_name() {
    let of = |q: serde_json::Value| {
        CheckpointQuant::from_config(&serde_json::json!({ "quantization_config": q }))
    };
    let ct = |extra: serde_json::Value| {
        let mut q =
            serde_json::json!({"quant_method": "compressed-tensors", "format": "pack-quantized"});
        for (k, v) in extra.as_object().unwrap() {
            q[k] = v.clone();
        }
        of(q)
    };
    assert!(ct(serde_json::json!({})).is_ok());
    for (what, extra) in [
        ("marlin-24", serde_json::json!({"format": "marlin-24"})),
        (
            "transform",
            serde_json::json!({"transform_config": {"config_groups": {"u": {}}}}),
        ),
        (
            "sparse",
            serde_json::json!({"sparsity_config": {"format": "sparse-bitmask"}}),
        ),
    ] {
        let err = ct(extra).unwrap_err().to_string();
        assert!(err.contains(what), "{what}: {err}");
    }
}
