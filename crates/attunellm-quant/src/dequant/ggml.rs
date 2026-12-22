//! GGUF's other block formats, decoded as llama.cpp's `dequantize_row_*`
//! (ggml-quants.c) decodes them, operation for operation:
//!
//! | format | values | bytes | layout |
//! |---|---|---|---|
//! | Q4_1 | 32 | 20 | d, m (f16), 16 bytes of nibbles: `q·d + m` |
//! | Q5_0 | 32 | 22 | d, qh (32 high bits), 16 bytes of nibbles: `(q − 16)·d` |
//! | Q5_1 | 32 | 24 | d, m, qh, nibbles: `q·d + m` |
//! | Q2_K | 256 | 84 | 16 scale/min nibble pairs, 64 bytes of 2-bit values, d, dmin |
//! | Q3_K | 256 | 110 | 32 bytes of high bits, 64 bytes of 2-bit values, 12 bytes of 6-bit scales, d |
//! | Q4_K | 256 | 144 | d, dmin, 12 bytes of 6-bit scales and mins, 128 bytes of nibbles |
//! | Q5_K | 256 | 176 | d, dmin, scales and mins, 32 bytes of high bits, nibbles |
//! | Q6_K | 256 | 210 | 128 bytes of low nibbles, 64 of high 2 bits, 16 int8 scales, d |

use super::{Dequantize, check_lengths};
use crate::codec::f16_to_f32;
use crate::error::QuantError;
use crate::format::NumberFormat;

fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// One block of `format` into `y` (its `block_values` values).
pub fn dequantize_block(format: NumberFormat, b: &[u8], y: &mut [f32]) {
    match format {
        NumberFormat::Q4_1 => {
            let (d, m) = (half(b, 0), half(b, 2));
            let qs = &b[4..20];
            for j in 0..16 {
                y[j] = f32::from(qs[j] & 0x0F) * d + m;
                y[j + 16] = f32::from(qs[j] >> 4) * d + m;
            }
        }
        NumberFormat::Q5_0 | NumberFormat::Q5_1 => {
            let one = format == NumberFormat::Q5_1;
            let d = half(b, 0);
            let (m, at) = if one { (half(b, 2), 4) } else { (0.0, 2) };
            let qh = u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
            let qs = &b[at + 4..at + 20];
            for j in 0..16 {
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let x0 = (u32::from(qs[j] & 0x0F) | xh0) as i32;
                let x1 = (u32::from(qs[j] >> 4) | xh1) as i32;
                if one {
                    y[j] = x0 as f32 * d + m;
                    y[j + 16] = x1 as f32 * d + m;
                } else {
                    y[j] = (x0 - 16) as f32 * d;
                    y[j + 16] = (x1 - 16) as f32 * d;
                }
            }
        }
        NumberFormat::Q2_K => {
            let (scales, qs) = (&b[0..16], &b[16..80]);
            let (d, min) = (half(b, 80), half(b, 82));
            let (mut is, mut out) = (0, 0);
            for n in 0..2 {
                let q = &qs[32 * n..];
                for shift in [0, 2, 4, 6] {
                    for half16 in [0, 16] {
                        let sc = scales[is];
                        is += 1;
                        let dl = d * f32::from(sc & 0xF);
                        let ml = min * f32::from(sc >> 4);
                        for l in 0..16 {
                            y[out] = dl * f32::from((q[l + half16] >> shift) & 3) - ml;
                            out += 1;
                        }
                    }
                }
            }
        }
        NumberFormat::Q3_K => {
            let (hm, qs, raw) = (&b[0..32], &b[32..96], &b[96..108]);
            let d_all = half(b, 108);
            let word = |i: usize| u32::from_le_bytes([raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]);
            let (kmask1, kmask2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
            let (a0, a1, tmp) = (word(0), word(4), word(8));
            let aux = [
                (a0 & kmask2) | ((tmp & kmask1) << 4),
                (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4),
                ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4),
                ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4),
            ];
            let scale = |i: usize| (aux[i / 4] >> (8 * (i % 4))) as u8 as i8;
            let (mut is, mut out, mut m) = (0, 0, 1u8);
            for n in 0..2 {
                let q = &qs[32 * n..];
                for shift in [0, 2, 4, 6] {
                    for half16 in [0, 16] {
                        let dl = d_all * f32::from(i16::from(scale(is)) - 32);
                        is += 1;
                        for l in 0..16 {
                            let low = ((q[l + half16] >> shift) & 3) as i8;
                            let high = if hm[l + half16] & m != 0 { 0 } else { 4 };
                            y[out] = dl * f32::from(low - high);
                            out += 1;
                        }
                    }
                    m <<= 1;
                }
            }
        }
        NumberFormat::Q4_K | NumberFormat::Q5_K => {
            let five = format == NumberFormat::Q5_K;
            let (d, min) = (half(b, 0), half(b, 2));
            let scales = &b[4..16];
            let (qh, ql) = if five {
                (&b[16..48], &b[48..176])
            } else {
                (&b[0..0], &b[16..144])
            };
            let (mut out, mut is) = (0, 0);
            let (mut u1, mut u2) = (1u8, 2u8);
            for j in 0..4 {
                let q = &ql[32 * j..];
                let (sc1, m1) = scale_min_k4(is, scales);
                let (sc2, m2) = scale_min_k4(is + 1, scales);
                let (d1, m1) = (d * f32::from(sc1), min * f32::from(m1));
                let (d2, m2) = (d * f32::from(sc2), min * f32::from(m2));
                for l in 0..32 {
                    let hi = if five && qh[l] & u1 != 0 { 16 } else { 0 };
                    y[out] = d1 * f32::from((q[l] & 0xF) + hi) - m1;
                    out += 1;
                }
                for l in 0..32 {
                    let hi = if five && qh[l] & u2 != 0 { 16 } else { 0 };
                    y[out] = d2 * f32::from((q[l] >> 4) + hi) - m2;
                    out += 1;
                }
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        NumberFormat::Q6_K => {
            let d = half(b, 208);
            for n in 0..2 {
                let ql = &b[64 * n..];
                let qh = &b[128 + 32 * n..];
                let sc = &b[192 + 8 * n..];
                let y = &mut y[128 * n..];
                for l in 0..32 {
                    let is = l / 16;
                    let q = |low: u8, high: u8| f32::from(((low | (high << 4)) as i8) - 32);
                    let s = |i: usize| f32::from(sc[i] as i8);
                    y[l] = d * s(is) * q(ql[l] & 0xF, qh[l] & 3);
                    y[l + 32] = d * s(is + 2) * q(ql[l + 32] & 0xF, (qh[l] >> 2) & 3);
                    y[l + 64] = d * s(is + 4) * q(ql[l] >> 4, (qh[l] >> 4) & 3);
                    y[l + 96] = d * s(is + 6) * q(ql[l + 32] >> 4, (qh[l] >> 6) & 3);
                }
            }
        }
        other => unreachable!("{other:?} is not a ggml block format of this module"),
    }
}

/// ggml's `get_scale_min_k4`: sub-block `j`'s 6-bit scale and min.
pub fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// The decoder for one of this module's formats.
pub struct GgmlDequant(pub NumberFormat);

impl GgmlDequant {
    pub const FORMATS: [NumberFormat; 8] = [
        NumberFormat::Q4_1,
        NumberFormat::Q5_0,
        NumberFormat::Q5_1,
        NumberFormat::Q2_K,
        NumberFormat::Q3_K,
        NumberFormat::Q4_K,
        NumberFormat::Q5_K,
        NumberFormat::Q6_K,
    ];
}

impl Dequantize for GgmlDequant {
    fn format(&self) -> NumberFormat {
        self.0
    }

    fn dequantize(&self, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
        check_lengths(self.0, src, dst)?;
        let info = self.0.info();
        for (bytes, out) in src
            .chunks_exact(info.block_bytes)
            .zip(dst.chunks_exact_mut(info.block_values))
        {
            dequantize_block(self.0, bytes, out);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(format: NumberFormat, block: &[u8]) -> Vec<f32> {
        let mut y = vec![0.0; format.info().block_values];
        GgmlDequant(format).dequantize(block, &mut y).unwrap();
        y
    }

    #[test]
    fn q4_1_is_q_times_d_plus_m() {
        let mut b = vec![0x00, 0x40, 0x00, 0xBC]; // d = 2, m = -1
        b.extend((0..16u8).map(|j| j | (15 - j) << 4));
        let y = decode(NumberFormat::Q4_1, &b);
        assert_eq!((y[0], y[1], y[16], y[31]), (-1.0, 1.0, 29.0, -1.0));
    }

    #[test]
    fn q5_0_takes_its_fifth_bit_from_qh() {
        let mut b = vec![0x00, 0x3C]; // d = 1
        b.extend(0x0001_0001u32.to_le_bytes()); // fifth bits of values 0 and 16
        b.extend([0u8; 16]);
        let y = decode(NumberFormat::Q5_0, &b);
        assert_eq!((y[0], y[1], y[16], y[17]), (0.0, -16.0, 0.0, -16.0));
    }

    #[test]
    fn q4_k_reads_six_bit_scales_and_mins() {
        // d = 1, dmin = 1; sub-block 0: scale 2, min 1; sub-block 4 from the
        // high bits: scale 3 + 16·1, min 0.
        let mut b = vec![0x00, 0x3C, 0x00, 0x3C];
        let mut scales = [0u8; 12];
        scales[0] = 2 | (1 << 6); // sub-block 0's scale; its top bits feed sub-block 4's scale
        scales[4] = 1; // sub-block 0's min
        scales[8] = 3; // sub-block 4's low scale bits (and min 0)
        b.extend(scales);
        b.extend([0x21u8; 128]); // low nibble 1, high nibble 2
        let y = decode(NumberFormat::Q4_K, &b);
        assert_eq!(y[0], 2.0 * 1.0 - 1.0);
        assert_eq!(scale_min_k4(4, &scales), (3 | (1 << 4), 0));
        assert_eq!(y[128], 19.0 * 1.0);
    }

    #[test]
    fn q6_k_centres_its_six_bits_on_32() {
        let mut b = vec![0u8; 210];
        b[192] = 1; // scale of values 0..16
        b[208..210].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1
        b[0] = 0x0F; // value 0: low nibble 15, high bits 0 → 15 − 32
        let y = decode(NumberFormat::Q6_K, &b);
        assert_eq!((y[0], y[1]), (-17.0, -32.0));
    }

    #[test]
    fn every_format_has_its_block_size() {
        for (f, values, bytes) in [
            (NumberFormat::Q4_1, 32, 20),
            (NumberFormat::Q5_0, 32, 22),
            (NumberFormat::Q5_1, 32, 24),
            (NumberFormat::Q2_K, 256, 84),
            (NumberFormat::Q3_K, 256, 110),
            (NumberFormat::Q4_K, 256, 144),
            (NumberFormat::Q5_K, 256, 176),
            (NumberFormat::Q6_K, 256, 210),
        ] {
            assert_eq!(
                (f.info().block_values, f.info().block_bytes),
                (values, bytes),
                "{f:?}"
            );
        }
    }
}
