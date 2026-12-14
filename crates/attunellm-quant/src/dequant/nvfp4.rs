//! NVFP4 in GGUF's layout: blocks of 64 FP4 E2M1 values in four sub-blocks
//! of 16, each with its own FP8 E4M3 scale. Inside a sub-block, low nibbles
//! hold elements 0..8 and high nibbles hold elements 8..16.

use super::{Dequantize, check_lengths};
use crate::block::BlockNvfp4;
use crate::codec::{e2m1_to_f32, e4m3_to_f32};
use crate::error::QuantError;
use crate::format::NumberFormat;

pub struct Nvfp4Dequant;

impl Dequantize for Nvfp4Dequant {
    fn format(&self) -> NumberFormat {
        NumberFormat::Nvfp4
    }

    fn dequantize(&self, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
        check_lengths(self.format(), src, dst)?;
        let info = self.format().info();
        for (bytes, out) in src
            .chunks_exact(info.block_bytes)
            .zip(dst.chunks_exact_mut(info.block_values))
        {
            let block: BlockNvfp4 = bytemuck::pod_read_unaligned(bytes);
            for (s, sub_out) in out.chunks_exact_mut(16).enumerate() {
                let scale = e4m3_to_f32(block.d[s]);
                let sub_qs = &block.qs[s * 8..s * 8 + 8];
                for (j, &byte) in sub_qs.iter().enumerate() {
                    sub_out[j] = e2m1_to_f32(byte & 0x0F) * scale;
                    sub_out[j + 8] = e2m1_to_f32(byte >> 4) * scale;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_sub_block_uses_its_own_scale() {
        let mut src = vec![0x38, 0x40, 0x30, 0x00]; // scales 1.0, 2.0, 0.5, 0.0
        for _sub_block in 0..4 {
            src.extend((0..8u8).map(|j| j | (j + 8) << 4));
        }
        let mut dst = [0.0; 64];
        Nvfp4Dequant.dequantize(&src, &mut dst).unwrap();

        let magnitudes = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let scales = [1.0, 2.0, 0.5, 0.0];
        for (s, scale) in scales.iter().enumerate() {
            for (j, m) in magnitudes.iter().enumerate() {
                assert_eq!(dst[16 * s + j], m * scale, "sub-block {s}, element {j}");
                assert_eq!(
                    dst[16 * s + j + 8],
                    -m * scale,
                    "sub-block {s}, element {}",
                    j + 8
                );
            }
        }
    }
}
