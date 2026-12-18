//! Errors from building or running a model.

use attunellm_core::{BackendError, GenerateError, WeightError};

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("config: {0}")]
    Config(String),

    #[error("this model uses {0}, which AttuneLLM does not support yet")]
    Unsupported(String),

    #[error("tensor `{name}` has shape {got:?}, expected {expected:?}")]
    Shape {
        name: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },

    #[error(transparent)]
    Weights(#[from] WeightError),

    #[error(transparent)]
    Backend(#[from] BackendError),

    #[error("token {token} is outside the vocabulary of {vocab}")]
    TokenOutOfRange { token: u32, vocab: usize },

    #[error("batch: {0}")]
    Batch(String),

    #[error("position {pos} given, but the next position is {expected}")]
    OutOfOrder { pos: usize, expected: usize },

    #[error("the context is full: the model holds at most {max} tokens")]
    ContextFull { max: usize },
}

impl From<ModelError> for GenerateError {
    fn from(e: ModelError) -> Self {
        match e {
            ModelError::ContextFull { max } => GenerateError::ContextFull { max },
            other => GenerateError::Model(other.to_string()),
        }
    }
}
