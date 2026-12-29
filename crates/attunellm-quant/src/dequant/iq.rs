//! GGUF's IQ formats: a value is one of a few magnitudes, not evenly spaced,
//! times its run's scale, and IQ2 and IQ3 store runs of 4 or 8 of them as one
//! row of a grid. Decoded as llama.cpp's `dequantize_row_iq*` (ggml-quants.c)
//! decodes them:
//!
//! | format | values | bytes | layout |
//! |---|---|---|---|
//! | IQ4_NL | 32 | 18 | d (f16), 16 bytes of nibbles |
//! | IQ4_XS | 256 | 136 | d, the 6-bit scales of 32 values (2 and 4 bytes), nibbles |
//! | IQ3_XXS | 256 | 98 | d, 64 rows of 4, then a word a 32 values: signs, scale |
//! | IQ3_S | 256 | 110 | d, 64 rows of 4, their ninth bits, signs, 4-bit scales of 32 |
//! | IQ2_XXS | 256 | 66 | d, for 32 values: 4 rows of 8, then signs and a scale |
//! | IQ2_XS | 256 | 74 | d, 32 rows of 8 with their signs, 4-bit scales of 16 |
//! | IQ2_S | 256 | 82 | d, 32 rows of 8, signs, their high bits, 4-bit scales of 16 |
//!
//! No format has more than 16 different values a run, so every one is also a
//! code of 4 bits a value (`IqBlock`): what the GPU's kernels read.

use super::iq_grids;
use super::{Dequantize, check_lengths};
use crate::codec::f16_to_f32;
use crate::error::QuantError;
use crate::format::NumberFormat;

/// Values a scale of `IqBlock` covers.
pub const IQ_RUN: usize = 16;

/// IQ4's values.
const IQ4: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
const IQ3_XXS: [i8; 8] = [4, 12, 20, 28, 36, 44, 52, 62];
const IQ2: [i8; 3] = [8, 25, 43];

/// What a 4-bit code of `format` stands for, before its scale. IQ3_XXS and
/// IQ2: the sign in the highest bit, then the magnitude's index; IQ3_S: the
/// odd numbers from -15 to 15.
pub fn iq_value(format: NumberFormat, code: u8) -> f32 {
    let c = usize::from(code & 15);
    let signed = |m: &[i8], bit: usize| {
        let v = m.get(c % bit).copied().unwrap_or(0);
        f32::from(if c / bit == 1 { -v } else { v })
    };
    match format {
        NumberFormat::IQ4_NL | NumberFormat::IQ4_XS => f32::from(IQ4[c]),
        NumberFormat::IQ3_XXS => signed(&IQ3_XXS, 8),
        NumberFormat::IQ3_S => 2.0 * c as f32 - 15.0,
        NumberFormat::IQ2_XXS | NumberFormat::IQ2_XS | NumberFormat::IQ2_S => signed(&IQ2, 4),
        _ => f32::NAN,
    }
}

/// A block with a 4-bit code a value.
pub struct IqBlock {
    /// Of `iq_value`, one a byte.
    pub codes: [u8; 256],
    /// One for each `IQ_RUN` values.
    pub scales: [f32; 16],
}

impl IqBlock {
    /// One block of `format`, which must be an IQ format (`IQ_FORMATS`).
    pub fn read(format: NumberFormat, b: &[u8]) -> Self {
        let mut out = Self {
            codes: [0; 256],
            scales: [0.0; 16],
        };
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let word = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        // Seven sign bits; the eighth makes their number even.
        let eighth = |s: u32| (s & 127) as u8 | (((s & 127).count_ones() as u8 & 1) << 7);
        let nibble = |at: usize, i: usize| (b[at + i / 2] >> (4 * (i % 2))) & 15;
        match format {
            NumberFormat::IQ4_NL | NumberFormat::IQ4_XS => {
                let xs = format == NumberFormat::IQ4_XS;
                let (runs, at) = if xs { (8, 8) } else { (1, 2) };
                for run in 0..runs {
                    let scale = if xs {
                        let high = (u16::from_le_bytes([b[2], b[3]]) >> (2 * run)) & 3;
                        d * (f32::from(u16::from(nibble(4, run)) | (high << 4)) - 32.0)
                    } else {
                        d
                    };
                    out.scales[2 * run..2 * run + 2].fill(scale);
                    for (j, &q) in b[at + 16 * run..at + 16 * run + 16].iter().enumerate() {
                        out.codes[32 * run + j] = q & 15;
                        out.codes[32 * run + 16 + j] = q >> 4;
                    }
                }
            }
            NumberFormat::IQ3_XXS | NumberFormat::IQ3_S => {
                let s = format == NumberFormat::IQ3_S;
                for run in 0..8 {
                    let signs = word(if s { 74 + 4 * run } else { 66 + 4 * run });
                    let scale = if s {
                        d * (1.0 + 2.0 * f32::from(nibble(106, run)))
                    } else {
                        d * (0.5 + (signs >> 28) as f32) * 0.5
                    };
                    out.scales[2 * run..2 * run + 2].fill(scale);
                    for part in 0..4 {
                        let minus = if s {
                            signs.to_le_bytes()[part]
                        } else {
                            eighth(signs >> (7 * part))
                        };
                        for half in 0..2 {
                            let k = 2 * part + half;
                            let low = usize::from(b[2 + 8 * run + k]);
                            let row = if s {
                                let ninth = usize::from(b[66 + run] >> k) & 1;
                                iq_grids::IQ3_S[low | (ninth << 8)]
                            } else {
                                iq_grids::IQ3_XXS[low]
                            };
                            for j in 0..4 {
                                let m = ((row >> (3 * j)) & 7) as u8;
                                let less = (minus >> (4 * half + j)) & 1 == 1;
                                out.codes[32 * run + 4 * k + j] = match (s, less) {
                                    (true, false) => 8 + m,
                                    (true, true) => 7 - m,
                                    (false, _) => m | (u8::from(less) << 3),
                                };
                            }
                        }
                    }
                }
            }
            NumberFormat::IQ2_XXS | NumberFormat::IQ2_XS | NumberFormat::IQ2_S => {
                for i in 0..32 {
                    // Row `i` of 8 values: its place in the grid, signs, scale.
                    let (row, minus, scale) = match format {
                        NumberFormat::IQ2_XXS => {
                            let signs = word(2 + 8 * (i / 4) + 4);
                            (
                                iq_grids::IQ2_XXS[usize::from(b[2 + 8 * (i / 4) + i % 4])],
                                eighth(signs >> (7 * (i % 4))),
                                (signs >> 28) as f32,
                            )
                        }
                        NumberFormat::IQ2_XS => {
                            let q = u16::from_le_bytes([b[2 + 2 * i], b[3 + 2 * i]]);
                            (
                                iq_grids::IQ2_XS[usize::from(q & 511)],
                                eighth(u32::from(q >> 9)),
                                f32::from(nibble(66, i / 2)),
                            )
                        }
                        _ => {
                            let high = usize::from(b[66 + i / 4] >> (2 * (i % 4))) & 3;
                            (
                                iq_grids::IQ2_S[usize::from(b[2 + i]) | (high << 8)],
                                b[34 + i],
                                f32::from(nibble(74, i / 2)),
                            )
                        }
                    };
                    out.scales[i / 2] = d * (0.5 + scale) * 0.25;
                    for j in 0..8 {
                        out.codes[8 * i + j] =
                            ((row >> (2 * j)) & 3) as u8 | (((minus >> j) & 1) << 2);
                    }
                }
            }
            other => panic!("{other:?} is not an IQ format"),
        }
        out
    }
}

/// The IQ formats.
pub const IQ_FORMATS: [NumberFormat; 7] = [
    NumberFormat::IQ4_NL,
    NumberFormat::IQ4_XS,
    NumberFormat::IQ3_XXS,
    NumberFormat::IQ3_S,
    NumberFormat::IQ2_XXS,
    NumberFormat::IQ2_XS,
    NumberFormat::IQ2_S,
];

/// Decodes one of `IQ_FORMATS`.
pub struct IqDequant(pub NumberFormat);

impl Dequantize for IqDequant {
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
            let block = IqBlock::read(self.0, bytes);
            for (i, v) in out.iter_mut().enumerate() {
                *v = iq_value(self.0, block.codes[i]) * block.scales[i / IQ_RUN];
            }
        }
        Ok(())
    }
}
