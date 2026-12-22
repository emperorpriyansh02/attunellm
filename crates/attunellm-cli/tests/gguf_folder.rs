//! A GGUF file opened as a model: the folder `gguf_folder` builds from its
//! metadata (config, a byte-level BPE tokenizer, the chat template, the stop
//! tokens), its tensors served under Hugging Face's names, its matrices in
//! their blocks. attunellm-model's fixtures (make_gguf_fixtures.py).

use std::path::PathBuf;

use attunellm_cli::{Device, Engine, GenOptions, Limits, gguf_folder};

fn fixture(name: &str) -> PathBuf {
    [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "attunellm-model",
        "tests",
        "fixtures",
        "tiny_gguf",
        name,
    ]
    .iter()
    .collect()
}

#[test]
fn a_gguf_file_opens_as_a_model_folder() {
    let dir = gguf_folder(&fixture("qwen3.gguf")).unwrap();
    for name in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "model.gguf",
    ] {
        assert!(dir.join(name).exists(), "{name}");
    }
    let tokenizer_config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer_config.json")).unwrap())
            .unwrap();
    assert!(
        tokenizer_config["chat_template"]
            .as_str()
            .unwrap()
            .contains("<|im_start|>")
    );
    assert_eq!(tokenizer_config["eos_token"], "<|im_end|>");
    // A folder of safetensors stays as it is.
    let plain = fixture("qwen3_ref");
    assert_eq!(gguf_folder(&plain).unwrap(), plain);
}

#[test]
fn a_gguf_model_tokenizes_and_generates_on_the_cpu() {
    let limits = Limits {
        max_context: 64,
        max_tokens: 64,
        ..Limits::default()
    };
    let mut engine = Engine::open(fixture("qwen3.gguf"), limits, Device::Cpu).unwrap();
    println!("{}", engine.description());
    // Special tokens whole, "!\"" merged, "#" alone.
    assert_eq!(
        engine.encode("<|im_start|>!\"#<|im_end|>").unwrap(),
        vec![94, 93, 2, 95]
    );
    let options = GenOptions {
        max_new: 4,
        ignore_eos: true,
        ..GenOptions::default()
    };
    let done = engine
        .complete_batch(&["!\"#".to_string()], &options)
        .unwrap();
    assert_eq!(done.completions[0].ids.len(), 4);
}
