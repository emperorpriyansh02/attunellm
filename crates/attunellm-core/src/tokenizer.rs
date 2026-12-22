//! The `TextTokenizer` port: text to token ids and back.

/// Why tokenizing failed, in the adapter's own words.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("tokenizer: {0}")]
pub struct TokenizerError(pub String);

/// Anything that turns text into token ids and back. The engine depends only
/// on this; the Hugging Face tokenizer is one adapter.
pub trait TextTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError>;
    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError>;
    /// `decode` without the special tokens (`<|im_end|>`); the same where
    /// there are none.
    fn decode_text(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.decode(ids)
    }

    /// The ids of a prompt a chat template wrote, which holds its own
    /// special tokens (Mistral's `<s>`): none added, as transformers'
    /// `apply_chat_template` and vLLM's chat completions tokenize. The same
    /// as `encode` for a tokenizer that adds none.
    fn encode_rendered(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        self.encode(text)
    }
}
