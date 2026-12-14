//! Unquantized formats: F32, F16 and BF16, stored little-endian.

use super::{Dequantize, check_lengths};
use crate::codec::{bf16_to_f32, f16_to_f32};
use crate::error::QuantError;
use crate::format::NumberFormat;

pub struct F32Dequant;
pub struct F16Dequant;
pub struct Bf16Dequant;

impl Dequantize for F32Dequant {
    fn format(&self) -> NumberFormat {
        NumberFormat::F32
    }

    fn dequantize(&self, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
        check_lengths(self.format(), src, dst)?;
        for (bytes, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
            *out = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        Ok(())
    }
}

impl Dequantize for F16Dequant {
    fn format(&self) -> NumberFormat {
        NumberFormat::F16
    }

    fn dequantize(&self, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
        check_lengths(self.format(), src, dst)?;
        for (bytes, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
            *out = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
        }
        Ok(())
    }
}

impl Dequantize for Bf16Dequant {
    fn format(&self) -> NumberFormat {
        NumberFormat::Bf16
    }

    fn dequantize(&self, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
        check_lengths(self.format(), src, dst)?;
        for (bytes, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
            *out = bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_reads_little_endian() {
        let mut src = Vec::new();
        src.extend_from_slice(&1.5f32.to_le_bytes());
        src.extend_from_slice(&(-2.0f32).to_le_bytes());
        let mut dst = [0.0; 2];
        F32Dequant.dequantize(&src, &mut dst).unwrap();
        assert_eq!(dst, [1.5, -2.0]);
    }

    #[test]
    fn f16_reads_little_endian() {
        let mut dst = [0.0; 2];
        F16Dequant
            .dequantize(&[0x00, 0x3C, 0x00, 0xC0], &mut dst)
            .unwrap();
        assert_eq!(dst, [1.0, -2.0]);
    }

    #[test]
    fn bf16_reads_little_endian() {
        let mut dst = [0.0; 2];
        Bf16Dequant
            .dequantize(&[0x80, 0x3F, 0x00, 0xC0], &mut dst)
            .unwrap();
        assert_eq!(dst, [1.0, -2.0]);
    }
}
