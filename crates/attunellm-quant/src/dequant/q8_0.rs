//! GGUF Q8_0: blocks of 32 int8 values times one f16 scale.

use super::{Dequantize, check_lengths};
use crate::block::BlockQ8_0;
use crate::codec::f16_to_f32;
use crate::error::QuantError;
use crate::format::NumberFormat;

pub struct Q8_0Dequant;

impl Dequantize for Q8_0Dequant {
    fn format(&self) -> NumberFormat {
        NumberFormat::Q8_0
    }

    fn dequantize(&self, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
        check_lengths(self.format(), src, dst)?;
        let info = self.format().info();
        for (bytes, out) in src
            .chunks_exact(info.block_bytes)
            .zip(dst.chunks_exact_mut(info.block_values))
            {
                let block: BlockQ8_0 = bytemuck::pod_read_unaligned(bytes);
                let d = f16_to_f32(u16::from_le(block.d));
                for (value, &q) in out.iter_mut().zip(block.qs.iter()) {
                    *value = q as f32 * d;
                }
            }
            Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One block: scale d (f16 bits) followed by 32 int8 values.
    fn block(d: u16, qs: impl Fn(usize) -> i8) -> Vec<u8> {
        let mut bytes = d.to_le_bytes().to_vec();
        bytes.extend((0..32).map(|j| qs(j) as u8));
        bytes
    }

    #[test]
    fn one_block_is_q_times_d() {
        let src = block(0x3800, |j| j as i8); // d = 0.5
        let mut dst = [0.0; 32];
        Q8_0Dequant.dequantize(&src, &mut dst).unwrap();
        for (j, value) in dst.iter().enumerate() {
            assert_eq!(*value, j as f32 * 0.5, "element {j}");
        }
    }

    #[test]
    fn negative_values_keep_their_sign() {
        let src = block(0x3C00, |_| -128); // d = 1.0
        let mut dst = [0.0; 32];
        Q8_0Dequant.dequantize(&src, &mut dst).unwrap();
        assert!(dst.iter().all(|&v| v == -128.0));
    }

    #[test]
    fn two_blocks_decode_in_order() {
        let mut src = block(0x3800, |_| 2); // 0.5 * 2 = 1.0
        src.extend(block(0x3C00, |_| 3)); // 1.0 * 3 = 3.0
        let mut dst = [0.0; 64];
        Q8_0Dequant.dequantize(&src, &mut dst).unwrap();
        assert!(dst[..32].iter().all(|&v| v == 1.0));
        assert!(dst[32..].iter().all(|&v| v == 3.0));
    }
}
