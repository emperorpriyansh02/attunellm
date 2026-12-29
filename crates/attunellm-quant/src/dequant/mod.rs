//! Dequantizers: one Strategy per number format, all behind one trait.

mod ggml;
mod iq;
mod iq_grids;
mod mxfp4;
mod nvfp4;
mod plain;
mod q4_0;
mod q8_0;

pub use ggml::{GgmlDequant, dequantize_block, scale_min_k4};
pub use iq::{IQ_FORMATS, IQ_RUN, IqBlock, IqDequant, iq_value};
pub use mxfp4::Mxfp4Dequant;
pub use nvfp4::Nvfp4Dequant;
pub use plain::{Bf16Dequant, F16Dequant, F32Dequant};
pub use q4_0::Q4_0Dequant;
pub use q8_0::Q8_0Dequant;

use crate::error::QuantError;
use crate::format::NumberFormat;

/// Turns encoded bytes of one number format into `f32` values.
pub trait Dequantize: Send + Sync {
    /// The format this dequantizer reads.
    fn format(&self) -> NumberFormat;

    /// Decodes `src` into `dst`. `dst.len()` must equal the number of
    /// values `src` holds; otherwise an error is returned and `dst` is untouched.
    fn dequantize(&self, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError>;
}

/// Shared length check for every dequantizer.
/// Returns how many blocks `src` holds.
pub(crate) fn check_lengths(
    format: NumberFormat,
    src: &[u8],
    dst: &[f32],
) -> Result<usize, QuantError> {
    let info = format.info();
    if !src.len().is_multiple_of(info.block_bytes) {
        return Err(QuantError::PartialBlock {
            format,
            len: src.len(),
            block_bytes: info.block_bytes,
        });
    }
    let blocks = src.len() / info.block_bytes;
    let expected = blocks * info.block_values;
    if dst.len() != expected {
        return Err(QuantError::LengthMismatch {
            expected,
            got: dst.len(),
        });
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_blocks_and_matching_output_pass() {
        assert_eq!(
            check_lengths(NumberFormat::Q8_0, &[0; 68], &[0.0; 64]),
            Ok(2)
        );
    }

    #[test]
    fn a_partial_block_is_rejected() {
        assert_eq!(
            check_lengths(NumberFormat::Q8_0, &[0; 35], &[0.0; 32]),
            Err(QuantError::PartialBlock {
                format: NumberFormat::Q8_0,
                len: 35,
                block_bytes: 34
            })
        );
    }

    #[test]
    fn an_output_of_the_wrong_length_is_rejected() {
        assert_eq!(
            check_lengths(NumberFormat::Q8_0, &[0; 34], &[0.0; 31]),
            Err(QuantError::LengthMismatch {
                expected: 32,
                got: 31
            })
        );
    }
}
