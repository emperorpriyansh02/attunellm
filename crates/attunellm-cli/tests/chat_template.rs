//! A model folder's chat template as AttuneLLM renders and tokenizes it,
//! against transformers' `apply_chat_template` (from make_reference.py
//! `--chat --prompts-only`, which needs only the tokenizer's files). Set
//! `ATTUNELLM_MODEL_DIR` and `ATTUNELLM_REF`.
//!
//! `cargo test -p attunellm-cli --test chat_template -- --ignored --nocapture`

use std::path::Path;

use attunellm_cli::server::chat::ChatTemplate;
use attunellm_core::TextTokenizer;
use attunellm_tokenizer::HfTokenizer;

#[test]
#[ignore = "needs ATTUNELLM_MODEL_DIR and ATTUNELLM_REF (prompts from transformers)"]
fn chat_prompts_match_transformers() {
    let dir = std::env::var("ATTUNELLM_MODEL_DIR").expect("set ATTUNELLM_MODEL_DIR");
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(std::env::var("ATTUNELLM_REF").expect("set ATTUNELLM_REF"))
            .unwrap(),
    )
    .unwrap();
    let template = ChatTemplate::from_dir(Path::new(&dir)).unwrap();
    let tokenizer = HfTokenizer::from_file(Path::new(&dir).join("tokenizer.json")).unwrap();
    for item in reference["items"].as_array().unwrap() {
        let text = template.render_json(&item["messages"]).unwrap();
        assert_eq!(text, item["prompt"].as_str().unwrap(), "{}", item["name"]);
        let ids = tokenizer.encode_rendered(&text).unwrap();
        let want: Vec<u32> = serde_json::from_value(item["prompt_ids"].clone()).unwrap();
        assert_eq!(ids, want, "{}", item["name"]);
        println!(
            "{}: {} tokens, the same text and ids",
            item["name"],
            ids.len()
        );
    }
}
