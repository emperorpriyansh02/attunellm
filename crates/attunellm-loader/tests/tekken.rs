//! A tokenizer made of Mistral's `tekken.json` against the `tokenizer.json`
//! Mistral publishes beside it. Needs a folder with both, as
//! mistralai/Leanstral-2603 has:
//!
//!     ATTUNELLM_TEKKEN=<folder> cargo test -p attunellm-loader --test tekken -- --ignored

use std::path::PathBuf;

use serde_json::Value;

#[test]
#[ignore = "needs ATTUNELLM_TEKKEN: a folder with a tekken.json and a tokenizer.json"]
fn a_tekken_is_the_tokenizer_published_beside_it() {
    let from = PathBuf::from(std::env::var("ATTUNELLM_TEKKEN").expect("ATTUNELLM_TEKKEN"));
    let text = std::fs::read_to_string(from.join("tokenizer.json")).unwrap();
    let want: Value = serde_json::from_str(&text).unwrap();
    // The same folder without it.
    let dir = std::env::temp_dir().join(format!("attunellm-tekken-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for name in ["params.json", "tekken.json"] {
        std::fs::copy(from.join(name), dir.join(name)).unwrap();
    }
    let start = std::time::Instant::now();
    let files = attunellm_loader::native_files(&dir).unwrap();
    println!("made in {:.1?}", start.elapsed());
    std::fs::remove_dir_all(&dir).unwrap();
    let got = files.words.tokenizer.expect("a tokenizer");
    let (vocab, merges) = (&got["model"]["vocab"], &got["model"]["merges"]);
    assert_eq!(vocab, &want["model"]["vocab"]);
    // A merge is two texts, or one with a space between.
    let pair = |m: &Value| match m {
        Value::String(s) => s.clone(),
        m => format!("{} {}", m[0].as_str().unwrap(), m[1].as_str().unwrap()),
    };
    let all = |m: &Value| m.as_array().unwrap().iter().map(pair).collect::<Vec<_>>();
    assert!(all(merges) == all(&want["model"]["merges"]), "other merges");
    let names = |t: &Value| -> Vec<(u64, String)> {
        let added = t["added_tokens"].as_array().unwrap().iter();
        added
            .map(|t| {
                (
                    t["id"].as_u64().unwrap(),
                    t["content"].as_str().unwrap().to_string(),
                )
            })
            .collect()
    };
    assert_eq!(names(&got), names(&want));
    println!(
        "{} tokens, {} merges",
        vocab.as_object().unwrap().len(),
        all(merges).len()
    );
}
