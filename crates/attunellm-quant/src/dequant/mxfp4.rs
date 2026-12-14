//! MXFP4 (OCP microscaling): blocks of 32 FP4 E2M1 values times one E8M0 scale.
//! Same nibble order as Q4_0.

use super::{Dequantize, check_lengths};
use crate::block::BlockMxfp4;
use crate::codec::{e2m1_to_f32, e8m0_to_f32};
use crate::error::QuantError;
use crate::format::NumberFormat;

pub struct Mxfp4Dequant;

impl Dequantize for Mxfp4Dequant {
    fn format(&self) -> NumberFormat {
        NumberFormat::Mxfp4
    }

    fn dequantize(&self, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
        todo!("step 7: MXFP4")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_code_times_the_shared_scale() {
        let mut src = vec![128]; // scale = 2.0
        src.extend((0..16u8).map(|j| j | j << 4));
        let mut dst = [0.0; 32];
        Mxfp4Dequant.dequantize(&src, &mut dst).unwrap();
        let half = [
            0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, -0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0,
            -12.0,
        ];
        assert_eq!(dst[..16], half);
        assert_eq!(dst[16..], half);
    }
}
