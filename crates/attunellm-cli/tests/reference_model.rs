//! Any downloaded model folder against a reference made by Hugging Face
//! transformers in float32: the T4 runs check every Qwen model this way.
//!
//! The reference (JSON) holds, per prompt, its token ids and the tokens
//! transformers chose greedily, end-of-sequence or not. A chat prompt
//! (`messages`) is written by AttuneLLM's own rendering of the model's chat
//! template and must give transformers' `apply_chat_template` ids. Set:
//!
//! - `ATTUNELLM_MODEL_DIR` – the model folder;
//! - `ATTUNELLM_REF` – the reference file;
//! - `ATTUNELLM_DEVICE` – `cpu` or `cuda` (default `cuda`);
//! - `ATTUNELLM_PRECISION` – `f32` (default), `f16`, `int8` (int8 weights,
//!   f16 cache) or `auto`.
//!
//! With f32 every token must match transformers', all prompts served at
//! once. With f16 the model reads transformers' own sequences one token at a
//! time (teacher forcing) and must pick the same next token at 90% of the
//! positions or more: f16 rounding may flip a near tie, which in free
//! generation would change everything after it.
//!
//! `cargo test --release -p attunellm-cli --features cuda --test reference_model -- --ignored --nocapture`

use attunellm_cli::server::chat::ChatTemplate;
use attunellm_cli::{Device, Engine, GenOptions, Limits, LoadSpec, PrecisionChoice};
use attunellm_core::{Dtype, MIN_AGREEMENT, Precision};

fn env(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.is_empty())
}

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

#[test]
#[ignore = "needs ATTUNELLM_MODEL_DIR and ATTUNELLM_REF (a reference from transformers)"]
fn the_model_matches_its_reference() {
    let dir = env("ATTUNELLM_MODEL_DIR").expect("set ATTUNELLM_MODEL_DIR");
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(env("ATTUNELLM_REF").expect("set ATTUNELLM_REF")).unwrap(),
    )
    .unwrap();
    let device: Device = env("ATTUNELLM_DEVICE")
        .unwrap_or_else(|| "cuda".to_string())
        .parse()
        .unwrap();
    let precision: PrecisionChoice = env("ATTUNELLM_PRECISION")
        .unwrap_or_else(|| "f32".to_string())
        .parse()
        .unwrap();
    let items = reference["items"].as_array().unwrap();
    let new = reference["max_new_tokens"].as_u64().unwrap() as usize;
    // Room for the longest prompt and its new tokens (a long prompt runs
    // past a sliding window).
    let longest = items
        .iter()
        .map(|i| i["prompt_ids"].as_array().unwrap().len())
        .max()
        .unwrap_or(0);
    let limits = Limits {
        max_batch: items.len(),
        max_context: (longest + new + 16).next_multiple_of(256).max(512),
        precision,
        ..Limits::default()
    };
    let mut engine = Engine::open(&dir, limits, device).unwrap();
    // Exact only against a float32 reference.
    let exact = engine.precision() == Precision::all(Dtype::F32)
        && reference["dtype"].as_str().unwrap_or("float32") == "float32";
    println!("{}: {}", reference["model"], engine.description());

    // The tokenizer (and the chat template) first: the same prompt ids as
    // transformers.
    // A chat prompt is transformers' rendering of the template (no special
    // tokens added); AttuneLLM's own rendering of it is reported, not
    // required, since a reference may pass the template a switch such as
    // Qwen3's enable_thinking (tests/chat_template.rs requires it).
    let template = ChatTemplate::from_dir(std::path::Path::new(&dir));
    let chat = reference["chat"].as_bool().unwrap_or(false);
    let mut prompts = Vec::new();
    let mut template_differs = 0;
    for item in items {
        let text = item["prompt"].as_str().unwrap();
        let got = match item.get("messages") {
            Some(messages) => {
                let ours = template
                    .as_ref()
                    .ok()
                    .and_then(|t| t.render_json(messages).ok());
                if ours.as_deref() != Some(text) {
                    template_differs += 1;
                    println!(
                        "note: AttuneLLM's chat template renders {:?} differently",
                        item["name"]
                    );
                }
                engine.encode_rendered(text).unwrap()
            }
            None if chat => engine.encode_rendered(text).unwrap(),
            None => engine.encode(text).unwrap(),
        };
        assert_eq!(
            got,
            ids(&item["prompt_ids"]),
            "prompt ids of {:?}",
            item["prompt"]
        );
        prompts.push(got);
    }

    // Every prompt at once, greedy, never stopping early.
    let options = GenOptions {
        max_new: new,
        ignore_eos: true,
        ..GenOptions::default()
    };
    let load = LoadSpec {
        requests: prompts.len(),
        rate: 0.0,
        seed: 0,
    };
    let done = engine.serve_load_ids(&prompts, &load, &options).unwrap();
    let (mut same_prefix, mut total, mut agree, mut positions) = (0, 0, 0, 0);
    let mut per_prompt = Vec::new();
    for (item, c) in items.iter().zip(&done.completions) {
        let want = ids(&item["generated_ids"]);
        let prefix = c.ids.iter().zip(&want).take_while(|(a, b)| a == b).count();
        same_prefix += prefix;
        total += want.len();
        // Teacher forcing along transformers' own sequence.
        let mut seq = ids(&item["prompt_ids"]);
        let start = seq.len() - 1;
        seq.extend(&want);
        let next = engine.next_tokens_along(&seq[..seq.len() - 1]).unwrap();
        let mut agreed = 0;
        for (k, w) in want.iter().enumerate() {
            positions += 1;
            agreed += usize::from(next[start + k] == *w);
        }
        agree += agreed;
        per_prompt.push(serde_json::json!({
            "name": item.get("name"),
            "prompt_tokens": c.prompt_ids.len(),
            "exact": c.ids == want,
            "same_before_first_difference": prefix,
            "teacher_forced_agreement": agreed as f64 / want.len().max(1) as f64,
            "text": c.text,
        }));
    }
    let agreement = agree as f64 / positions as f64;
    let summary = serde_json::json!({
        "model": reference["model"],
        "precision": engine.precision().name(),
        "precision_note": engine.precision_note(),
        "device": engine.device(),
        "same_tokens_before_first_difference": same_prefix,
        "tokens": total,
        "teacher_forced_agreement": agreement,
        "positions": positions,
        "tokens_per_second": done.report.tokens_per_second,
        "exact_matches": per_prompt.iter().filter(|p| p["exact"] == true).count(),
        "template_differs": template_differs,
        "prompts": per_prompt,
    });
    println!("RESULT {summary}");
    assert!(
        agreement >= MIN_AGREEMENT,
        "agreement {agreement} below {MIN_AGREEMENT}"
    );
    if exact {
        // f32: every prompt's tokens exactly, printed above before failing.
        assert_eq!(agree, positions, "f32 must agree everywhere");
        assert_eq!(same_prefix, total, "f32 must generate transformers' tokens");
    }
}
