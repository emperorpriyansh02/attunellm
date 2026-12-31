//! A GGUF file opened as a model: the folder `gguf_folder` builds from its
//! metadata (config, a byte-level BPE tokenizer, the chat template, the stop
//! tokens), its tensors served under Hugging Face's names, its matrices in
//! their blocks. attunellm-model's fixtures (make_gguf_fixtures.py).

use std::path::PathBuf;

use attunellm_cli::{Device, Engine, GenOptions, Limits, gguf_folder};
use attunellm_core::TextTokenizer;
use attunellm_tokenizer::HfTokenizer;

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

#[test]
fn a_sentencepiece_gguf_tokenizes_as_sentencepiece_does() {
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("spm_ref.json")).unwrap()).unwrap();
    for name in ["spm", "spm_plain"] {
        let dir = gguf_folder(&fixture(&format!("{name}.gguf"))).unwrap();
        let tokenizer = HfTokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let expected = &reference[name];
        for item in expected["texts"].as_array().unwrap() {
            let text = item["text"].as_str().unwrap();
            let ids: Vec<u32> = serde_json::from_value(item["ids"].clone()).unwrap();
            assert_eq!(tokenizer.encode(text).unwrap(), ids, "{name}: {text:?}");
            assert_eq!(tokenizer.decode_text(&ids).unwrap(), text, "{name}");
        }
        // The end of a turn stops a chat even where the file names only the
        // end of a document.
        let generation: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("generation_config.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            generation["eos_token_id"],
            serde_json::json!([expected["eos"], expected["end_of_turn"]])
        );
    }
}

fn qwen4(name: &str) -> PathBuf {
    let dir = env!("CARGO_MANIFEST_DIR");
    [
        dir,
        "../attunellm-model/tests/fixtures/tiny_qwen4_formats",
        name,
    ]
    .iter()
    .collect()
}

/// The first tokens after a prompt of the tiny Qwen4 in `dir`.
fn first_tokens(dir: &std::path::Path) -> Vec<u32> {
    let limits = Limits {
        max_context: 64,
        max_tokens: 64,
        ..Limits::default()
    };
    let mut engine = Engine::open(dir, limits, Device::Cpu).unwrap();
    let options = GenOptions {
        max_new: 8,
        ignore_eos: true,
        ..GenOptions::default()
    };
    let prompts = ["abcdefghijklmnopqrst".to_string()];
    let done = engine.complete_batch(&prompts, &options).unwrap();
    done.completions[0].ids.clone()
}

/// A model in two files, as Hugging Face's cache has them: links whose names
/// say which part each is, to files whose names do not.
#[test]
fn a_model_in_two_files_opens_by_the_first() {
    let cache = std::env::temp_dir().join(format!("attunellm-split-{}", std::process::id()));
    std::fs::create_dir_all(&cache).unwrap();
    let part = |i: usize| format!("tiny-0000{i}-of-00002.gguf");
    for i in [1, 2] {
        let blob = cache.join(format!("blob{i}"));
        std::fs::copy(qwen4(&format!("f32-0000{i}-of-00002.gguf")), &blob).unwrap();
        std::os::unix::fs::symlink(&blob, cache.join(part(i))).unwrap();
    }
    let dir = gguf_folder(&cache.join(part(1))).unwrap();
    for name in ["model-00001-of-00002.gguf", "model-00002-of-00002.gguf"] {
        assert!(dir.join(name).exists(), "{name}");
    }
    let whole = first_tokens(&dir);
    std::fs::remove_file(cache.join(part(2))).unwrap();
    let e = gguf_folder(&cache.join(part(1))).unwrap_err().to_string();
    assert!(e.contains(&part(2)), "{e}");
    std::fs::remove_dir_all(&cache).unwrap();

    // The same model with its tokenizer where Qwen4 keeps it.
    let folder = std::env::temp_dir().join(format!("attunellm-compat-{}", std::process::id()));
    std::fs::create_dir_all(folder.join("tokenizer-compat")).unwrap();
    for name in ["tokenizer.json", "tokenizer_config.json"] {
        std::fs::copy(dir.join(name), folder.join("tokenizer-compat").join(name)).unwrap();
    }
    for name in ["config.json", "model.safetensors"] {
        std::fs::copy(qwen4("../tiny_qwen4_moe").join(name), folder.join(name)).unwrap();
    }
    assert_eq!(first_tokens(&folder), whole);
    std::fs::remove_dir_all(&folder).unwrap();
}
