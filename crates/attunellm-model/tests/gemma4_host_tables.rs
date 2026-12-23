//! Gemma 4 and 3n with their per-layer token tables kept on the host (as E4B's are on
//! a 16 GB GPU) and looked up there each step: the same tokens as with the
//! tables on the device, in f32 and in f16. A test file of its own, since
//! the switch is an environment variable.

use std::path::PathBuf;

use attunellm_core::{Dtype, Precision, generate_batch};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig, LlamaWeights, PLE_ON_HOST};
use attunellm_quant::DequantRegistry;

fn fixture(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect()
}

fn tokens(name: &str, precision: Precision, prompts: &[Vec<u32>]) -> Vec<Vec<u32>> {
    let c = LlamaConfig::from_json(
        &std::fs::read_to_string(fixture(name).join("config.json")).unwrap(),
    )
    .unwrap();
    let file = WeightFile::open(fixture(name).join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    let mut m = Llama::with_precision(
        CpuBackend,
        c,
        &weights,
        KvLayout::for_batch(4, 64, 16),
        precision,
    )
    .unwrap();
    generate_batch(&mut m, prompts, 12, &[]).unwrap()
}

/// Gemma 4's tables, and Gemma 3n's (shorter than the vocabulary: ids past
/// them read row 0, on the host too).
#[test]
fn tables_on_the_host_give_the_same_tokens() {
    for name in ["tiny_gemma4", "tiny_gemma3n"] {
        let json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(fixture(&format!("{name}_ref.json"))).unwrap(),
        )
        .unwrap();
        let prompts: Vec<Vec<u32>> = serde_json::from_value(json["prompts"].clone()).unwrap();
        let want: Vec<Vec<u32>> = serde_json::from_value(json["greedy_12"].clone()).unwrap();
        for dtype in [Dtype::F32, Dtype::F16] {
            // SAFETY (of the test): this file's only test sets the variable.
            unsafe { std::env::set_var(PLE_ON_HOST, "0") };
            let device = tokens(name, Precision::all(dtype), &prompts);
            unsafe { std::env::set_var(PLE_ON_HOST, "1") };
            let host = tokens(name, Precision::all(dtype), &prompts);
            assert_eq!(host, device, "{name} {}", dtype.name());
            if dtype == Dtype::F32 {
                assert_eq!(host, want, "{name}");
            }
        }
    }
}
