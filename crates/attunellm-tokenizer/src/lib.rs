//! Tokenizer adapter for AttuneLLM: wraps Hugging Face's own Rust tokenizer
//! (the `tokenizers` crate, the same code behind `transformers`' fast
//! tokenizers) and serves it through the core's `TextTokenizer` port.

use std::path::Path;

use attunellm_core::{TextTokenizer, TokenizerError};
use tokenizers::{DecodeOptions, EncodeOptions};

pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
}

impl HfTokenizer {
    /// Loads a `tokenizer.json`.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let inner =
            tokenizers::from_file(path.as_ref()).map_err(|e| TokenizerError(e.to_string()))?;
        Ok(Self { inner })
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

impl TextTokenizer for HfTokenizer {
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
