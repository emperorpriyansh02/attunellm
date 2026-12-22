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

    /// The ids of a prompt a chat template wrote: no special tokens added,
    /// since the template writes its own (`<bos>`), as transformers'
    /// `apply_chat_template` and vLLM's chat endpoint encode it.
    fn encode_rendered(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        self.encode(text)
    }
}
