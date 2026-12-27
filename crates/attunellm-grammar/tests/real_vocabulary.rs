//! Forms on a real model's vocabulary: every random walk ends in valid JSON,
//! and how long a state's tokens take to work out.
//!
//! `ATTUNELLM_TOKENIZER=<tokenizer.json> cargo test --release -p
//! attunellm-grammar --test real_vocabulary -- --ignored --nocapture`

use std::sync::Arc;
use std::time::{Duration, Instant};

use attunellm_core::{Constraint, Rng, TextTokenizer};
use attunellm_grammar::{Automaton, Before, Form, Vocabulary, grammar_of};
use attunellm_tokenizer::HfTokenizer;
use serde_json::{Value, json};

fn pick(bits: &[u64], rng: &mut Rng) -> u32 {
    let n: u32 = bits.iter().map(|b| b.count_ones()).sum();
    let mut k = (rng.next_u64() % u64::from(n)) as u32;
    for (i, &word) in bits.iter().enumerate() {
        let mut word = word;
        if k >= word.count_ones() {
            k -= word.count_ones();
            continue;
        }
        for _ in 0..k {
            word &= word - 1;
        }
        return i as u32 * 64 + word.trailing_zeros();
    }
    unreachable!("a form always allows something")
}

#[test]
#[ignore = "needs a model's tokenizer.json in ATTUNELLM_TOKENIZER"]
fn forms_on_a_real_vocabulary() {
    let path = std::env::var("ATTUNELLM_TOKENIZER").unwrap();
    let tokenizer = HfTokenizer::from_file(path).unwrap();
    let t = Instant::now();
    let tokens = tokenizer.token_texts().unwrap();
    // An unused id stands for end-of-sequence.
    let end = tokens.len() as u32;
    let vocabulary = Arc::new(Vocabulary::of_tokens(tokens));
    println!("vocabulary of {end}: {:?}", t.elapsed());
    let person = json!({"type": "object", "additionalProperties": false,
        "required": ["name", "age", "email", "tags", "address"], "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 40},
        "age": {"type": "integer", "minimum": 0, "maximum": 130},
        "email": {"type": "string", "format": "email"},
        "kind": {"enum": ["user", "admin", "guest"]},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "address": {"type": "object", "required": ["city"], "properties": {
            "street": {"type": "string"}, "city": {"type": "string"}, "zip": {"type": "string", "pattern": "^[0-9]{5}$"}}}}});
    for (name, form) in [
        ("json_object", Form::JsonObject),
        ("person", Form::Schema(person)),
    ] {
        let t = Instant::now();
        let grammar = grammar_of(&form, Before::Nothing).unwrap();
        let a = Automaton::new(grammar, vocabulary.clone(), vec![end]);
        let built = t.elapsed();
        let (mut times, mut whole) = (Vec::<Duration>::new(), 0);
        for seed in 0..40 {
            let mut rng = Rng::new(seed);
            let (mut state, mut ids) = (a.start(), Vec::new());
            for _ in 0..4_000 {
                let t = Instant::now();
                let allowed = a.allowed(state);
                times.push(t.elapsed());
                let token = pick(&allowed, &mut rng);
                if token == end {
                    let text = tokenizer.decode(&ids).unwrap();
                    let v: Value =
                        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
                    assert!(v.is_object());
                    whole += 1;
                    break;
                }
                state = a.next(state, token);
                ids.push(token);
            }
        }
        times.sort_unstable();
        let at = |q: usize| times[(times.len() - 1) * q / 100];
        println!(
            "{name}: grammar {built:?}; {whole} of 40 walks ended; {} states; allowed tokens p50 {:?} p90 {:?} p99 {:?} max {:?}",
            a.states(),
            at(50),
            at(90),
            at(99),
            at(100)
        );
    }
}
