//! GGUF Q4_0: blocks of 32 4-bit values times one f16 scale.
//! Low nibbles hold elements 0..16, high nibbles hold elements 16..32.

use super::{Dequantize, check_lengths};
use crate::block::BlockQ4_0;
use crate::codec::f16_to_f32;
use crate::error::QuantError;
use crate::format::NumberFormat;

pub struct Q4_0Dequant;

impl Dequantize for Q4_0Dequant {
    fn format(&self) -> NumberFormat {
        NumberFormat::Q4_0
    }

    fn dequantize(&self, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
        todo!("step 6: Q4_0")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_nibbles_first_half_high_nibbles_second_half() {
        let mut src = vec![0x00, 0x3C]; // d = 1.0
        src.extend((0..16u8).map(|j| j | (15 - j) << 4));
        let mut dst = [0.0; 32];
        Q4_0Dequant.dequantize(&src, &mut dst).unwrap();
        for j in 0..16 {
            assert_eq!(dst[j], j as f32 - 8.0, "element {j}");
            assert_eq!(dst[j + 16], 7.0 - j as f32, "element {}", j + 16);
        }
    }
}
