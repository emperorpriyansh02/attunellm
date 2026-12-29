//! What each number format is: block size and bytes per block.
//! This module only describes formats; it does not decode anything.

/// Every number format the engine can read (block formats by llama.cpp's
/// names).
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NumberFormat {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q4_0,
    Mxfp4,
    Nvfp4,
    Q4_1,
    Q5_0,
    Q5_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ4_NL,
    IQ4_XS,
    IQ3_XXS,
    IQ3_S,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
}

/// The fixed shape of one block of a format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatInfo {
    /// How many values one block holds. 1 for plain formats.
    pub block_values: usize,
    /// How many bytes one block takes, scales included.
    pub block_bytes: usize,
}

impl NumberFormat {
    /// Every variant, so tests and the registry can loop over all of them.
    pub const ALL: [NumberFormat; 22] = [
        NumberFormat::F32,
        NumberFormat::F16,
        NumberFormat::Bf16,
        NumberFormat::Q8_0,
        NumberFormat::Q4_0,
        NumberFormat::Mxfp4,
        NumberFormat::Nvfp4,
        NumberFormat::Q4_1,
        NumberFormat::Q5_0,
        NumberFormat::Q5_1,
        NumberFormat::Q2_K,
        NumberFormat::Q3_K,
        NumberFormat::Q4_K,
        NumberFormat::Q5_K,
        NumberFormat::Q6_K,
        NumberFormat::IQ4_NL,
        NumberFormat::IQ4_XS,
        NumberFormat::IQ3_XXS,
        NumberFormat::IQ3_S,
        NumberFormat::IQ2_XXS,
        NumberFormat::IQ2_XS,
        NumberFormat::IQ2_S,
    ];

    pub const fn info(self) -> FormatInfo {
        let (block_values, block_bytes) = match self {
            NumberFormat::F32 => (1, 4),
            NumberFormat::F16 => (1, 2),
            NumberFormat::Bf16 => (1, 2),
            NumberFormat::Q8_0 => (32, 34),
            NumberFormat::Q4_0 => (32, 18),
            NumberFormat::Mxfp4 => (32, 17),
            NumberFormat::Nvfp4 => (64, 36),
            NumberFormat::Q4_1 => (32, 20),
            NumberFormat::Q5_0 => (32, 22),
            NumberFormat::Q5_1 => (32, 24),
            NumberFormat::Q2_K => (256, 84),
            NumberFormat::Q3_K => (256, 110),
            NumberFormat::Q4_K => (256, 144),
            NumberFormat::Q5_K => (256, 176),
            NumberFormat::Q6_K => (256, 210),
            NumberFormat::IQ4_NL => (32, 18),
            NumberFormat::IQ4_XS => (256, 136),
            NumberFormat::IQ3_XXS => (256, 98),
            NumberFormat::IQ3_S => (256, 110),
            NumberFormat::IQ2_XXS => (256, 66),
            NumberFormat::IQ2_XS => (256, 74),
            NumberFormat::IQ2_S => (256, 82),
        };
        FormatInfo {
            block_values,
            block_bytes,
        }
    }

    /// Average storage cost per value, scales included.
    pub fn bits_per_value(self) -> f64 {
        let info = self.info();
        (info.block_bytes * 8) as f64 / info.block_values as f64
    }

    /// Bytes needed to store `n_values` values, or `None` if that is not a
    /// whole number of blocks.
    pub fn bytes_for(self, n_values: usize) -> Option<usize> {
        let info = self.info();
        if !n_values.is_multiple_of(info.block_values) {
            return None;
        }
        Some(n_values / info.block_values * info.block_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_per_value_matches_the_ladder() {
        assert_eq!(NumberFormat::F32.bits_per_value(), 32.0);
        assert_eq!(NumberFormat::F16.bits_per_value(), 16.0);
        assert_eq!(NumberFormat::Bf16.bits_per_value(), 16.0);
        assert_eq!(NumberFormat::Q8_0.bits_per_value(), 8.5);
        assert_eq!(NumberFormat::Q4_0.bits_per_value(), 4.5);
        assert_eq!(NumberFormat::Mxfp4.bits_per_value(), 4.25);
        assert_eq!(NumberFormat::Nvfp4.bits_per_value(), 4.5);
    }

    #[test]
    fn bytes_for_whole_blocks() {
        assert_eq!(NumberFormat::Q8_0.bytes_for(64), Some(68));
        assert_eq!(NumberFormat::F16.bytes_for(3), Some(6));
        assert_eq!(NumberFormat::Nvfp4.bytes_for(128), Some(72));
    }

    #[test]
    fn bytes_for_a_partial_block_is_none() {
        assert_eq!(NumberFormat::Q8_0.bytes_for(33), None);
    }
}
