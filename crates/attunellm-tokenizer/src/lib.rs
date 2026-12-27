//! Tokenizer adapter for AttuneLLM: wraps Hugging Face's own Rust tokenizer
//! (the `tokenizers` crate, the same code behind `transformers`' fast
//! tokenizers) and serves it through the core's `TextTokenizer` port.

mod ctc;
mod pieces;

use std::path::{Path, PathBuf};

pub use ctc::CtcVocab;

use attunellm_core::{TextTokenizer, TokenText, TokenizerError};
use serde_json::{Value, json};
use tokenizers::{DecodeOptions, EncodeOptions};

pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
    /// Its file, read again for the tokens' texts when they are asked for.
    path: PathBuf,
}

impl HfTokenizer {
    /// Loads a `tokenizer.json` as transformers 5 builds it: for a
    /// `tokenizer_class` (in `tokenizer_config.json` beside it) whose class
    /// makes its own pipeline, that pipeline (`as_transformers_builds`).
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| TokenizerError(format!("{}: {e}", path.display())))?;
        let config: Value = path
            .parent()
            .and_then(|dir| std::fs::read_to_string(dir.join("tokenizer_config.json")).ok())
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        let text = as_transformers_builds(&text, &config)?;
        let inner = tokenizers::from_str(&text).map_err(|e| TokenizerError(e.to_string()))?;
        Ok(Self {
            inner,
            path: path.into(),
        })
    }

    /// `text`'s ids with no special tokens added (a piece of a prompt that
    /// is put together by hand, such as Voxtral's `lang:en`).
    pub fn encode_plain(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let options = EncodeOptions::default()
            .without_padding()
            .without_truncation()
            .with_add_special_tokens(false);
        let encodings = self
            .inner
            .encode(text, &options)
            .wait()
            .map_err(|e| TokenizerError(e.to_string()))?;
        Ok(encodings
            .first()
            .map(|e| e.ids().to_vec())
            .unwrap_or_default())
    }

    /// The id of a token written exactly as in the vocabulary, such as `<|endoftext|>`.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// The text of `ids` without the special tokens (a transcript without
    /// Whisper's task and end tokens).
    pub fn decode_text(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let mut options = DecodeOptions::default();
        options.skip_special_tokens = true;
        self.inner
            .decode(ids, &options)
            .map_err(|e| TokenizerError(e.to_string()))
    }
}

/// `tokenizer.json` (as text) with the pipeline transformers 5 gives the
/// folder's `tokenizer_class`. transformers 5 takes a saved file as it is
/// unless the class builds its own: then it keeps only the vocabulary, the
/// post-processor and a SentencePiece charsmap from the file.
///
/// `XLMRobertaTokenizer` (bge-m3, multilingual-e5): the charsmap alone as
/// the normalizer, then split on whitespace and prefix every word with `▁`.
/// The hub's files, from an older converter, collapse runs of spaces and
/// mark a trailing space with a `▁` token of its own instead; a text ending
/// in a space then embeds differently.
fn as_transformers_builds(text: &str, config: &Value) -> Result<String, TokenizerError> {
    let class = config["tokenizer_class"].as_str().unwrap_or_default();
    if class.trim_end_matches("Fast") != "XLMRobertaTokenizer" {
        return Ok(text.to_string());
    }
    let mut v: Value = serde_json::from_str(text).map_err(|e| TokenizerError(e.to_string()))?;
    let saved = match &v["normalizer"] {
        Value::Object(n) if n.get("type").and_then(Value::as_str) == Some("Sequence") => {
            n.get("normalizers").cloned().unwrap_or_default()
        }
        n => json!([n]),
    };
    let charsmap = saved
        .as_array()
        .into_iter()
        .flatten()
        .find(|n| n["type"] == "Precompiled")
        .cloned();
    v["normalizer"] = charsmap.unwrap_or(Value::Null);
    let prepend = if config["add_prefix_space"].as_bool().unwrap_or(true) {
        "always"
    } else {
        "never"
    };
    let metaspace = json!({"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": prepend, "split": true});
    v["pre_tokenizer"] =
        json!({"type": "Sequence", "pretokenizers": [{"type": "WhitespaceSplit"}, metaspace]});
    v["decoder"] = metaspace;
    Ok(v.to_string())
}

impl TextTokenizer for HfTokenizer {
    fn decode_text(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        HfTokenizer::decode_text(self, ids)
    }

    fn encode_rendered(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        self.encode_plain(text)
    }

    fn token_texts(&self) -> Result<Vec<Option<TokenText>>, TokenizerError> {
        let bad = |e: String| TokenizerError(format!("{}: {e}", self.path.display()));
        let text = std::fs::read_to_string(&self.path).map_err(|e| bad(e.to_string()))?;
        let file = serde_json::from_str(&text).map_err(|e| bad(e.to_string()))?;
        pieces::token_texts(&file)
    }

    /// Encodes like `transformers`: special tokens are added only if the
    /// tokenizer's own template adds them, and padding or truncation saved
    /// in the file is not applied (transformers applies it only when a call
    /// asks; all-MiniLM-L6-v2's file pads every text to 128).
    fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let options = EncodeOptions::default()
            .without_padding()
            .without_truncation();
        let encodings = self
            .inner
            .encode(text, &options)
            .wait()
            .map_err(|e| TokenizerError(e.to_string()))?;
        let first = encodings
            .first()
            .ok_or_else(|| TokenizerError("the tokenizer returned no encoding".to_string()))?;
        Ok(first.ids().to_vec())
    }

    /// Decodes like `transformers`, which keeps special tokens by default (this
    /// crate drops them by default, so the option is set explicitly).
    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        let mut options = DecodeOptions::default();
        options.skip_special_tokens = false;
        self.inner
            .decode(ids, &options)
            .map_err(|e| TokenizerError(e.to_string()))
    }
}

#[cfg(test)]
mod xlmr_tests {
    use super::*;

    /// transformers 5's ids for an XLM-R tokenizer saved the hub's way
    /// (make_xlmr_tokenizer.py): spaces at either end, in runs, tabs and
    /// line breaks do not become tokens.
    #[test]
    fn xlm_roberta_tokenizes_as_transformers_5_builds_it() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/xlmr");
        let expected: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("expected.json")).unwrap())
                .unwrap();
        let tok = HfTokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let mut changed = 0;
        for case in expected["cases"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            let want: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(tok.encode(text).unwrap(), want, "{text:?}");
            changed += usize::from(case["ids"] != case["file_ids"]);
        }
        assert!(changed > 0, "the file as saved would give the same ids");
    }

    #[test]
    fn only_the_charsmap_of_the_saved_normalizer_is_kept() {
        let saved = r#"{"normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Precompiled", "precompiled_charsmap": "AAAA"},
            {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}]},
            "pre_tokenizer": {"type": "Metaspace", "replacement": "x", "add_prefix_space": true}}"#;
        let config =
            json!({"tokenizer_class": "XLMRobertaTokenizerFast", "add_prefix_space": false});
        let v: Value =
            serde_json::from_str(&as_transformers_builds(saved, &config).unwrap()).unwrap();
        assert_eq!(
            v["normalizer"],
            json!({"type": "Precompiled", "precompiled_charsmap": "AAAA"})
        );
        assert_eq!(
            v["pre_tokenizer"]["pretokenizers"][1]["prepend_scheme"],
            "never"
        );
        // Another class keeps its file as it is.
        let bert = json!({"tokenizer_class": "BertTokenizer"});
        assert_eq!(as_transformers_builds(saved, &bert).unwrap(), saved);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture(name: &str) -> PathBuf {
        [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
            .iter()
            .collect()
    }

    /// The tiny tokenizer, trained by the `tokenizers` Python library, with the
    /// ids and decodings it produced (see attunellm-model's make_fixtures.py).
    fn samples() -> Vec<(String, Vec<u32>, String)> {
        let json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(fixture("tiny_tokenizer_ref.json")).unwrap(),
        )
        .unwrap();
        json["samples"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                let ids = s["ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32);
                (
                    s["text"].as_str().unwrap().to_string(),
                    ids.collect(),
                    s["decoded"].as_str().unwrap().to_string(),
                )
            })
            .collect()
    }

    #[test]
    fn encodes_exactly_like_the_python_library() {
        let tok = HfTokenizer::from_file(fixture("tiny_tokenizer.json")).unwrap();
        for (text, ids, _) in samples() {
            assert_eq!(tok.encode(&text).unwrap(), ids, "{text:?}");
        }
    }

    #[test]
    fn decodes_back_to_the_same_text() {
        let tok = HfTokenizer::from_file(fixture("tiny_tokenizer.json")).unwrap();
        for (_, ids, decoded) in samples() {
            assert_eq!(tok.decode(&ids).unwrap(), decoded);
        }
    }

    #[test]
    fn finds_special_tokens_by_name() {
        let tok = HfTokenizer::from_file(fixture("tiny_tokenizer.json")).unwrap();
        assert_eq!(tok.token_id("<|endoftext|>"), Some(0));
        assert_eq!(tok.token_id("not a token"), None);
    }

    #[test]
    fn decode_text_leaves_special_tokens_out() {
        let tok = HfTokenizer::from_file(fixture("tiny_tokenizer.json")).unwrap();
        let eos = tok.token_id("<|endoftext|>").unwrap();
        let mut ids = tok.encode("hello").unwrap();
        let plain = tok.decode_text(&ids).unwrap();
        ids.push(eos);
        assert!(tok.decode(&ids).unwrap().ends_with("<|endoftext|>"));
        assert_eq!(tok.decode_text(&ids).unwrap(), plain);
    }

    #[test]
    fn a_missing_file_is_an_error() {
        assert!(HfTokenizer::from_file("no/such/tokenizer.json").is_err());
    }

    /// Padding and truncation saved in tokenizer.json are left out, as
    /// transformers leaves them out unless a call asks for them.
    #[test]
    fn saved_padding_and_truncation_are_not_applied() {
        let tok = HfTokenizer::from_file(fixture("padded_tokenizer.json")).unwrap();
        assert_eq!(
            tok.encode("Hello world's 123!").unwrap(),
            [1, 2, 3, 7, 4, 5, 6, 8]
        );
    }

    /// Qwen's pre-tokenizer splits with a regular expression and
    /// XLM-RoBERTa's normalizer replaces with one: both need the crate's
    /// regex backend (make_regex_tokenizer.py made the reference).
    #[test]
    fn encodes_with_regular_expressions_like_the_python_library() {
        let tok = HfTokenizer::from_file(fixture("regex_tokenizer.json")).unwrap();
        let json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(fixture("regex_tokenizer_ref.json")).unwrap(),
        )
        .unwrap();
        for sample in json["samples"].as_array().unwrap() {
            let ids: Vec<u32> = serde_json::from_value(sample["ids"].clone()).unwrap();
            let text = sample["text"].as_str().unwrap();
            assert_eq!(tok.encode(text).unwrap(), ids, "{text:?}");
        }
    }
}
