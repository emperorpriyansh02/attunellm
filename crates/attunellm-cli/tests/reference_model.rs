//! Any downloaded model folder against a reference made by Hugging Face
//! transformers in float32: the T4 runs check every Qwen model this way.
//!
//! The reference (JSON) holds, per prompt, its token ids and the 32 tokens
//! transformers chose greedily, end-of-sequence or not. Set:
//!
//! - `ATTUNELLM_MODEL_DIR` – the model folder;
//! - `ATTUNELLM_REF` – the reference file;
//! - `ATTUNELLM_DEVICE` – `cpu` or `cuda` (default `cuda`);
//! - `ATTUNELLM_PRECISION` – `f32` (default), `f16` or `auto`.
//!
//! With f32 every token must match transformers', all prompts served at
//! once. With f16 the model reads transformers' own sequences one token at a
//! time (teacher forcing) and must pick the same next token at 90% of the
//! positions or more: f16 rounding may flip a near tie, which in free
//! generation would change everything after it.
//!
//! `cargo test --release -p attunellm-cli --features cuda --test reference_model -- --ignored --nocapture`

use attunellm_cli::{Device, Engine, GenOptions, Limits, PrecisionChoice};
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
    let precision = match env("ATTUNELLM_PRECISION").as_deref().unwrap_or("f32") {
        "f32" => PrecisionChoice::Fixed(Precision::all(Dtype::F32)),
        "f16" => PrecisionChoice::Fixed(Precision::all(Dtype::F16)),
        "auto" => PrecisionChoice::Auto,
        other => panic!("ATTUNELLM_PRECISION {other}: use f32, f16 or auto"),
    };
    let items = reference["items"].as_array().unwrap();
    let new = reference["max_new_tokens"].as_u64().unwrap() as usize;
    let limits = Limits {
        max_batch: items.len(),
        max_context: 512,
        precision,
        ..Limits::default()
    };
    let mut engine = Engine::open(&dir, limits, device).unwrap();
    let exact = engine.precision() == Precision::all(Dtype::F32);
    println!("{}: {}", reference["model"], engine.description());

    // The tokenizer first: the same prompt ids as transformers.
    for item in items {
        let prompt = item["prompt"].as_str().unwrap();
        assert_eq!(
            engine.encode(prompt).unwrap(),
            ids(&item["prompt_ids"]),
            "prompt ids of {prompt:?}"
        );
    }

    // Every prompt at once, greedy, never stopping early.
    let prompts: Vec<String> = items
        .iter()
        .map(|i| i["prompt"].as_str().unwrap().to_string())
        .collect();
    let options = GenOptions {
        max_new: new,
        ignore_eos: true,
        ..GenOptions::default()
    };
    let done = engine.complete_batch(&prompts, &options).unwrap();
    let (mut same_prefix, mut total, mut agree, mut positions) = (0, 0, 0, 0);
    for (item, c) in items.iter().zip(&done.completions) {
        let want = ids(&item["generated_ids"]);
        same_prefix += c.ids.iter().zip(&want).take_while(|(a, b)| a == b).count();
        total += want.len();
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
