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
        check_lengths(self.format(), src, dst)?;
        let info = self.format().info();
        for (bytes, out) in src
            .chunks_exact(info.block_bytes)
            .zip(dst.chunks_exact_mut(info.block_values))
            {
                let block: BlockQ4_0 = bytemuck::pod_read_unaligned(bytes);
                let d = f16_to_f32(u16::from_le(block.d));
                for (j, &byte) in block.qs.iter().enumerate() {
                    let low = (byte & 0x0F) as i32 - 8;
                    let high = (byte >> 4) as i32 - 8;
                    out[j] = low as f32 * d;
                    out[j + 16] = high as f32 * d;
                }
            }
            Ok(())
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
