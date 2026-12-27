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

/// Chats with tools, calls and their results under each model's own
/// template, against transformers' prompts (`fixtures/make_chat_tools.py`).
/// `ATTUNELLM_CHAT_TOOLS` names another folder of the same shape, for
/// templates whose licence keeps them out of this repository.
#[test]
fn chats_with_tools_match_transformers() {
    let dir = std::env::var("ATTUNELLM_CHAT_TOOLS").map_or_else(
        |_| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/chat_tools"),
        Into::into,
    );
    let cases: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("cases.json")).unwrap()).unwrap();
    let tools = cases["tools"].as_array().unwrap();
    let mut wrong = Vec::new();
    for (name, model) in cases["models"].as_object().unwrap() {
        let source = std::fs::read_to_string(dir.join(format!("{name}.jinja"))).unwrap();
        let text = |key: &str| model[key].as_str().unwrap();
        let template = ChatTemplate::new(&source, text("bos"), text("eos"), true).unwrap();
        for (case, chat) in cases["chats"].as_object().unwrap() {
            let tools: &[_] = if chat["tools"] == true { tools } else { &[] };
            let got = template.render_with(
                &chat["messages"],
                tools,
                chat["kwargs"].as_object().unwrap(),
            );
            match (got, model["prompts"][case].as_str()) {
                (Ok(got), Some(want)) if got == want => {}
                (Err(_), None) => {}
                (got, want) => wrong.push(format!("{name} {case}:\n{got:?}\nnot\n{want:?}")),
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
}
