//! Any downloaded model folder against a reference made by Hugging Face
//! transformers in float32: the T4 runs check every Qwen model this way.
//!
//! The reference (JSON) holds, per prompt, its token ids and the 32 tokens
//! transformers chose greedily, end-of-sequence or not. Set:
//!
//! - `ATTUNELLM_MODEL_DIR` – the model folder, or a `.gguf` file;
//! - `ATTUNELLM_REF` – the reference file;
//! - `ATTUNELLM_DEVICE` – `cpu` or `cuda` (default `cuda`);
//! - `ATTUNELLM_PRECISION` – `f32` (default), `f16`, `int8` (int8 weights,
//!   f16 cache) or `auto`;
//! - `ATTUNELLM_TEMPLATE_DIR` – the folder whose chat template to use
//!   (default the model's): a quantized copy may carry an older template
//!   than the model the reference was made with.
//!
//! With f32 every token must match transformers', all prompts served at
//! once. With f16 the model reads transformers' own sequences one token at a
//! time (teacher forcing) and must pick the same next token at 90% of the
//! positions or more: f16 rounding may flip a near tie, which in free
//! generation would change everything after it.
//!
//! A reference made with `--chat` holds chats: each must render through the
//! model's chat template to transformers' text and token ids (with
//! `strftime_now`, on the same day), and is generated from those ids.
//! `the_chat_prompts_match_their_reference` checks that alone, with only
//! the tokenizer and template files.
//!
//! `a_batch_writes_what_each_prompt_alone_would` runs the reference's prompts
//! in a batch of 64 and alone, which take different kernels: with f32 the
//! tokens must be the same, with less precision the model alone must agree
//! with 97% of what it wrote in the batch.
//!
//! `cargo test --release -p attunellm-cli --features cuda --test reference_model -- --ignored --nocapture`

use std::path::{Path, PathBuf};

use attunellm_cli::server::chat::ChatTemplate;
use attunellm_cli::{Device, Engine, GenOptions, Limits, PrecisionChoice, gguf_folder};
use attunellm_core::{Dtype, MIN_AGREEMENT, Precision, TextTokenizer};
use attunellm_tokenizer::HfTokenizer;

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

/// The model's folder (a GGUF's built from its metadata).
fn model_dir() -> PathBuf {
    let dir = env("ATTUNELLM_MODEL_DIR").expect("set ATTUNELLM_MODEL_DIR");
    gguf_folder(Path::new(&dir)).unwrap()
}

/// Each chat's prompt text and ids, through the folder's template and
/// tokenizer, against the reference's.
fn check_chat_prompts(dir: &Path, items: &[serde_json::Value]) {
    let template = env("ATTUNELLM_TEMPLATE_DIR").map_or(dir.to_path_buf(), PathBuf::from);
    let template = ChatTemplate::from_dir(&template).unwrap();
    let tokenizer = HfTokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    for (i, item) in items.iter().enumerate() {
        let text = template.render_json(&item["messages"]).unwrap();
        assert_eq!(text, item["prompt"].as_str().unwrap(), "chat {i}: text");
        assert_eq!(
            tokenizer.encode_rendered(&text).unwrap(),
            ids(&item["prompt_ids"]),
            "chat {i}: ids"
        );
    }
    println!("{} chats: the same text and ids", items.len());
}

#[test]
#[ignore = "needs ATTUNELLM_MODEL_DIR and ATTUNELLM_REF (a --chat reference)"]
fn the_chat_prompts_match_their_reference() {
    let dir = model_dir();
    let reference = reference();
    let items = reference["items"].as_array().unwrap();
    assert!(items.iter().all(|i| i.get("messages").is_some()));
    check_chat_prompts(&dir, items);
}

fn reference() -> serde_json::Value {
    let file = env("ATTUNELLM_REF").expect("set ATTUNELLM_REF");
    serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap()
}

fn device_and_precision() -> (Device, PrecisionChoice) {
    let or = |key, default: &str| env(key).unwrap_or_else(|| default.to_string());
    (
        or("ATTUNELLM_DEVICE", "cuda").parse().unwrap(),
        or("ATTUNELLM_PRECISION", "f32").parse().unwrap(),
    )
}

#[test]
#[ignore = "needs ATTUNELLM_MODEL_DIR and ATTUNELLM_REF (a reference from transformers)"]
fn a_batch_writes_what_each_prompt_alone_would() {
    const TOGETHER: usize = 64;
    let reference = reference();
    let (device, precision) = device_and_precision();
    let new = reference["max_new_tokens"].as_u64().unwrap() as usize;
    let items = reference["items"].as_array().unwrap();
    let prompts: Vec<Vec<u32>> = items.iter().map(|i| ids(&i["prompt_ids"])).collect();
    let longest = prompts.iter().map(Vec::len).max().unwrap();
    let limits = Limits {
        max_batch: TOGETHER,
        max_context: (longest + new + 1).max(512),
        precision,
        ..Limits::default()
    };
    let mut engine = Engine::open(&model_dir(), limits, device).unwrap();
    println!("{}: {}", reference["model"], engine.description());
    let options = GenOptions {
        max_new: new,
        ignore_eos: true,
        ..GenOptions::default()
    };
    let batch: Vec<Vec<u32>> = prompts.iter().cycle().take(TOGETHER).cloned().collect();
    let together = engine.complete_batch_ids(&batch, &options).unwrap();
    let exact = engine.precision() == Precision::all(Dtype::F32);
    let (mut same, mut agree, mut positions) = (0, 0, 0);
    for (i, prompt) in prompts.iter().enumerate() {
        let alone = engine
            .complete_batch_ids(std::slice::from_ref(prompt), &options)
            .unwrap();
        let alone = &alone.completions[0].ids;
        let wrote = &together.completions[i].ids;
        same += usize::from(alone == wrote);
        if exact {
            assert_eq!(alone, wrote, "prompt {i}");
        }
        let seq = [prompt.as_slice(), wrote].concat();
        let next = engine.next_tokens_along(&seq[..seq.len() - 1]).unwrap();
        let next = &next[prompt.len() - 1..];
        agree += next.iter().zip(wrote).filter(|(a, b)| a == b).count();
        positions += wrote.len();
    }
    let agreement = agree as f64 / positions as f64;
    println!(
        "BATCH {} prompts, {same} the same alone and among {TOGETHER}; alone it agrees with {agreement:.4} of {positions} tokens",
        prompts.len()
    );
    assert!(agreement >= 0.97, "agreement {agreement}");
}

#[test]
#[ignore = "needs ATTUNELLM_MODEL_DIR and ATTUNELLM_REF (a reference from transformers)"]
fn the_model_matches_its_reference() {
    let dir = model_dir();
    let reference = reference();
    let (device, precision) = device_and_precision();
    let items = reference["items"].as_array().unwrap();
    let new = reference["max_new_tokens"].as_u64().unwrap() as usize;
    let chat = items.iter().all(|i| i.get("messages").is_some());
    let longest = items
        .iter()
        .map(|i| ids(&i["prompt_ids"]).len())
        .max()
        .unwrap();
    let limits = Limits {
        max_batch: items.len(),
        max_context: (longest + new + 1).max(512),
        precision,
        ..Limits::default()
    };
    if chat {
        check_chat_prompts(&dir, items);
    }
    let mut engine = Engine::open(&dir, limits, device).unwrap();
    // Exact only against a float32 reference.
    let exact = engine.precision() == Precision::all(Dtype::F32)
        && reference["dtype"].as_str().unwrap_or("float32") == "float32";
    println!("{}: {}", reference["model"], engine.description());

    // The tokenizer first: the same prompt ids as transformers.
    let mut prompts = Vec::new();
    for item in items {
        let prompt = item["prompt"].as_str().unwrap();
        let got = if chat {
            engine.encode_rendered(prompt).unwrap()
        } else {
            engine.encode(prompt).unwrap()
        };
        assert_eq!(got, ids(&item["prompt_ids"]), "prompt ids of {prompt:?}");
        prompts.push(got);
    }

    // Every prompt at once, greedy, never stopping early.
    let options = GenOptions {
        max_new: new,
        ignore_eos: true,
        ..GenOptions::default()
    };
    let done = engine.complete_batch_ids(&prompts, &options).unwrap();
    let (mut same_prefix, mut total, mut agree, mut positions) = (0, 0, 0, 0);
    let mut exact_prompts = 0;
    let mut per_prompt = Vec::new();
    for (item, c) in items.iter().zip(&done.completions) {
        let want = ids(&item["generated_ids"]);
        let same = c.ids.iter().zip(&want).take_while(|(a, b)| a == b).count();
        same_prefix += same;
        exact_prompts += usize::from(c.ids == want);
        total += want.len();
        per_prompt.push(serde_json::json!({
            "prompt_tokens": c.prompt_ids.len(), "same_before_difference": same, "text": c.text,
        }));
        // Teacher forcing along transformers' own sequence.
        let mut seq = ids(&item["prompt_ids"]);
        let start = seq.len() - 1;
        seq.extend(&want);
        let next = engine.next_tokens_along(&seq[..seq.len() - 1]).unwrap();
        for (k, w) in want.iter().enumerate() {
            positions += 1;
            agree += usize::from(next[start + k] == *w);
        }
        if exact {
            assert_eq!(
                c.ids, want,
                "{}: generated ids for {:?}",
                reference["model"], item["prompt"]
            );
        }
    }
    let agreement = agree as f64 / positions as f64;
    let summary = serde_json::json!({
        "model": reference["model"],
        "precision": engine.precision().name(),
        "precision_note": engine.precision_note(),
        "device": engine.device(),
        "same_tokens_before_first_difference": same_prefix,
        "tokens": total,
        "exact_prompts": exact_prompts,
        "prompts": items.len(),
        "per_prompt": per_prompt,
        "teacher_forced_agreement": agreement,
        "positions": positions,
        "tokens_per_second": done.report.tokens_per_second,
    });
    println!("RESULT {summary}");
    assert!(
        agreement >= MIN_AGREEMENT,
        "agreement {agreement} below {MIN_AGREEMENT}"
    );
    if exact {
        assert_eq!(agree, positions, "f32 must agree everywhere");
    }
}
