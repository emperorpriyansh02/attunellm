//! Errors returned by this crate. Decoders never panic on bad input.

use crate::format::NumberFormat;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum QuantError {
    /// The input is not a whole number of blocks.
    #[error("{format:?}: {len} bytes is not a whole number of {block_bytes}-byte blocks")]
    PartialBlock {
        format: NumberFormat,
        len: usize,
        block_bytes: usize,
    },

    /// The output slice has the wrong number of values for the input.
    #[error("output holds {got} values but the input decodes to {expected}")]
    LengthMismatch { expected: usize, got: usize },

    /// No dequantizer is registered for this format.
    #[error("no dequantizer registered for {0:?}")]
    Unsupported(NumberFormat),
}
