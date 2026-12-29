//! Quantized weight matrices in one form the backends read, whatever model
//! they belong to: int8 made at load, the matrices of AWQ, GPTQ and FP8
//! checkpoints (their loaders repack them into it), and GGUF's blocks as the
//! file stores them. A backend's `matmul` takes the buffer
//! `Backend::upload_quant` makes from one; the CPU reference dequantizes.

use attunellm_quant::{DequantRegistry, NumberFormat};

use crate::half::{f16_to_f32, f32_to_f16, round_to_f16};

/// Values sharing one scale in int8 made at load (`QuantMatrix::int8`).
pub const I8_GROUP: usize = 128;

/// How a quantized matrix's codes read as numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantCode {
    /// Signed 8-bit integers, symmetric: `q · scale` (int8 made at load).
    I8,
    /// Unsigned 4-bit integers, two a byte (the even value in the low
    /// nibble): `(q − zero) · scale` (AWQ, GPTQ 4-bit).
    U4,
    /// Unsigned 8-bit integers: `(q − zero) · scale` (GPTQ 8-bit).
    U8,
    /// Unsigned 8-bit integers from a least value: `q · scale + min` (MLX's
    /// 6 and 8 bits).
    U8Min,
    /// 8-bit floats, E4M3 (`float8_e4m3fn`: no infinities, ±448 at most):
    /// `fp8 · scale` (FP8 checkpoints).
    F8E4M3,
    /// 4-bit floats, E2M1 (0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives),
    /// two a byte as `U4`: `fp4 · scale` (NVFP4 checkpoints).
    F4E2M1,
    /// Blocks of a block format (GGUF's Q8_0, Q4_0 and the others): each
    /// `group` values one block, its scales inside, as the file stores it.
    Blocks(NumberFormat),
}

impl QuantCode {
    /// The codes with separate scales.
    pub const SCALED: [QuantCode; 6] = [
        QuantCode::I8,
        QuantCode::U4,
        QuantCode::U8,
        QuantCode::U8Min,
        QuantCode::F8E4M3,
        QuantCode::F4E2M1,
    ];

    /// Every code: the scaled ones and each block format.
    pub fn all() -> Vec<QuantCode> {
        let blocks = NumberFormat::ALL
            .into_iter()
            .filter(|f| f.info().block_values > 1)
            .map(QuantCode::Blocks);
        Self::SCALED.into_iter().chain(blocks).collect()
    }

    /// Bytes the codes of `values` values take (`None` for a block format
    /// when that is not whole blocks).
    pub fn code_bytes(self, values: usize) -> Option<usize> {
        match self {
            QuantCode::U4 | QuantCode::F4E2M1 => Some(values.div_ceil(2)),
            QuantCode::Blocks(f) => f.bytes_for(values),
            _ => Some(values),
        }
    }

    /// Whether each block has a zero point (`(q − zero) · scale`).
    pub fn has_zeros(self) -> bool {
        matches!(self, QuantCode::U4 | QuantCode::U8)
    }

    /// Whether the codes are floats, whose scales are any f32.
    pub fn floats(self) -> bool {
        matches!(self, QuantCode::F8E4M3 | QuantCode::F4E2M1)
    }

    /// Whether scales are kept apart from the codes (all but block formats).
    pub fn has_scales(self) -> bool {
        !matches!(self, QuantCode::Blocks(_))
    }

    pub fn name(self) -> String {
        match self {
            QuantCode::I8 => "int8".to_string(),
            QuantCode::U4 => "uint4".to_string(),
            QuantCode::U8 => "uint8".to_string(),
            QuantCode::U8Min => "uint8-min".to_string(),
            QuantCode::F8E4M3 => "fp8-e4m3".to_string(),
            QuantCode::F4E2M1 => "fp4-e2m1".to_string(),
            QuantCode::Blocks(f) => format!("{f:?}").to_lowercase(),
        }
    }

    /// The number code `c` stands for, before its zero and scale (codes
    /// with separate scales only).
    pub fn value(self, c: u8) -> f32 {
        match self {
            QuantCode::I8 => f32::from(c as i8),
            QuantCode::U4 => f32::from(c & 15),
            QuantCode::U8 | QuantCode::U8Min => f32::from(c),
            QuantCode::F8E4M3 => f8e4m3_to_f32(c),
            QuantCode::F4E2M1 => f4e2m1_to_f32(c),
            QuantCode::Blocks(_) => f32::NAN,
        }
    }
}

/// The value of an FP8 E4M3 (`e4m3fn`) bit pattern: 4 exponent bits (bias
/// 7), 3 mantissa bits, `0x7f`/`0xff` NaN, no infinities.
pub fn f8e4m3_to_f32(c: u8) -> f32 {
    let sign = if c & 0x80 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (i32::from((c >> 3) & 15), f32::from(c & 7));
    if e == 15 && m == 7.0 {
        return f32::NAN;
    }
    let magnitude = if e == 0 {
        m * 2f32.powi(-9)
    } else {
        (8.0 + m) * 2f32.powi(e - 10)
    };
    sign * magnitude
}

/// The value of an FP4 E2M1 bit pattern (the low nibble): 2 exponent bits
/// (bias 1), a mantissa bit, no infinities or NaN.
pub fn f4e2m1_to_f32(c: u8) -> f32 {
    const VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = VALUES[usize::from(c & 7)];
    if c & 8 != 0 { -v } else { v }
}

/// A weight matrix stored quantized: `rows` outputs of `cols` inputs each
/// (PyTorch's layout, as `Backend::matmul` reads it), value (r, c) being
/// `(code − zero) · scale`.
///
/// Values share a scale (and a zero) in blocks of `block_rows` rows ×
/// `group` columns. With `block_rows` 1 the groups run along the flat
/// array, value `i` in group `i / group`: a row of a multiple of `group`
/// columns holds whole groups (AWQ, GPTQ, int8 made at load). Otherwise
/// blocks tile the matrix (FP8's 128 × 128; one block of every row and
/// column for a per-tensor scale). A block format's blocks run along the
/// flat array too (`group` its block's values), scales inside.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantMatrix {
    pub code: QuantCode,
    pub rows: usize,
    pub cols: usize,
    pub group: usize,
    pub block_rows: usize,
    /// Row-major: a code a byte, or two (`U4` and `F4E2M1`, value `i` in byte `i / 2`).
    pub codes: Vec<u8>,
    /// One a block, in `block` order (none for a block format). For the
    /// integer codes each is an f16 value (backends may store it so).
    pub scales: Vec<f32>,
    /// One a block for `U4` and `U8`, else empty.
    pub zeros: Vec<u8>,
    /// One a block for `U8Min`, else empty.
    pub mins: Vec<f32>,
}

impl QuantMatrix {
    /// `data` as int8 made at load: each `I8_GROUP` consecutive values
    /// share a scale, their largest magnitude over 127 rounded to f16; the
    /// codes are the values over it, rounded, in -127..=127.
    pub fn int8(data: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols, "int8: {rows} × {cols} values");
        let mut codes = Vec::with_capacity(data.len());
        let mut scales = Vec::with_capacity(data.len().div_ceil(I8_GROUP));
        for group in data.chunks(I8_GROUP) {
            let max = group.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let scale = f16_to_f32(f32_to_f16(max / 127.0));
            scales.push(scale);
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            codes.extend(
                group
                    .iter()
                    .map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8 as u8),
            );
        }
        Self {
            code: QuantCode::I8,
            rows,
            cols,
            group: I8_GROUP,
            block_rows: 1,
            codes,
            scales,
            zeros: Vec::new(),
            mins: Vec::new(),
        }
    }

    /// How many values the matrix holds.
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Blocks across a row of blocks (when `block_rows` > 1).
    pub fn block_cols(&self) -> usize {
        self.cols.div_ceil(self.group)
    }

    /// How many blocks (scales) the matrix has.
    pub fn blocks(&self) -> usize {
        if self.block_rows == 1 {
            self.len().div_ceil(self.group)
        } else {
            self.rows.div_ceil(self.block_rows) * self.block_cols()
        }
    }

    /// The block value (r, c) belongs to.
    pub fn block(&self, r: usize, c: usize) -> usize {
        if self.block_rows == 1 {
            (r * self.cols + c) / self.group
        } else {
            r / self.block_rows * self.block_cols() + c / self.group
        }
    }

    /// A block format's matrix: `codes` holds its blocks, row-major.
    pub fn block_format(format: NumberFormat, rows: usize, cols: usize, codes: Vec<u8>) -> Self {
        Self {
            code: QuantCode::Blocks(format),
            rows,
            cols,
            group: format.info().block_values,
            block_rows: 1,
            codes,
            scales: Vec::new(),
            zeros: Vec::new(),
            mins: Vec::new(),
        }
    }

    /// The code of value `i` (flat; codes with separate scales only).
    pub fn code_at(&self, i: usize) -> u8 {
        match self.code {
            QuantCode::U4 | QuantCode::F4E2M1 => (self.codes[i / 2] >> (4 * (i % 2))) & 15,
            _ => self.codes[i],
        }
    }

    /// Bytes the codes, scales and zeros take as the matrix holds them.
    pub fn bytes(&self) -> usize {
        self.codes.len() + 4 * (self.scales.len() + self.mins.len()) + self.zeros.len()
    }

    /// Checks that the parts have the lengths the shape and layout need.
    pub fn validate(&self) -> Result<(), String> {
        let name = self.code.name();
        if self.group == 0 || self.block_rows == 0 {
            return Err(format!("{name}: group and block rows must be positive"));
        }
        if let QuantCode::Blocks(f) = self.code
            && (self.group != f.info().block_values || self.block_rows != 1)
        {
            return Err(format!(
                "{name}: blocks of {} values",
                f.info().block_values
            ));
        }
        let codes = self
            .code
            .code_bytes(self.len())
            .ok_or_else(|| format!("{name}: {} values are not whole blocks", self.len()))?;
        if self.codes.len() != codes {
            return Err(format!(
                "{name}: {} bytes of codes for {} × {}, not {codes}",
                self.codes.len(),
                self.rows,
                self.cols
            ));
        }
        let scales = if self.code.has_scales() {
            self.blocks()
        } else {
            0
        };
        if self.scales.len() != scales {
            return Err(format!(
                "{name}: {} scales, not {scales}",
                self.scales.len()
            ));
        }
        let zeros = if self.code.has_zeros() {
            self.blocks()
        } else {
            0
        };
        if self.zeros.len() != zeros {
            return Err(format!("{name}: {} zeros, not {zeros}", self.zeros.len()));
        }
        let mins = if self.code == QuantCode::U8Min {
            self.blocks()
        } else {
            0
        };
        if self.mins.len() != mins {
            return Err(format!("{name}: {} mins, not {mins}", self.mins.len()));
        }
        if self.code == QuantCode::U4 && self.zeros.iter().any(|&z| z > 15) {
            return Err(format!("{name}: a zero above 15"));
        }
        if !self.code.floats() && self.scales.iter().any(|&s| round_to_f16(s) != s) {
            return Err(format!("{name}: a scale that is not an f16 value"));
        }
        Ok(())
    }

    /// Every value as `f32`, row-major: the CPU reference reads these.
    pub fn dequantize(&self) -> Vec<f32> {
        if let QuantCode::Blocks(f) = self.code {
            let mut out = vec![0.0; self.len()];
            DequantRegistry::with_defaults()
                .get(f)
                .and_then(|d| d.dequantize(&self.codes, &mut out))
                .unwrap_or_else(|e| panic!("{}: {e}", self.code.name()));
            return out;
        }
        let mut out = Vec::with_capacity(self.len());
        for r in 0..self.rows {
            for c in 0..self.cols {
                let b = self.block(r, c);
                let q = self.code.value(self.code_at(r * self.cols + c));
                let zero = self.zeros.get(b).map_or(0.0, |&z| f32::from(z));
                let min = self.mins.get(b).copied().unwrap_or(0.0);
                out.push((q - zero) * self.scales[b] + min);
            }
        }
        out
    }

    /// GGUF's Q8_0 and Q4_0 as the separate-scale codes they are, for the
    /// faster kernels: Q8_0 (32 int8 codes and an f16 scale a block) is int8
    /// in groups of 32; Q4_0 (`(q − 8) · d`, values j and j + 16 in byte j) is
    /// uint4 with zero 8, its nibbles put in uint4's order. The same values
    /// exactly (a backend's faster form; the CPU keeps the blocks). `None`
    /// for every other matrix.
    pub fn as_scaled(&self) -> Option<QuantMatrix> {
        if self.code == QuantCode::Blocks(NumberFormat::Nvfp4) {
            return self.nvfp4_as_scaled();
        }
        let (code, block) = match self.code {
            QuantCode::Blocks(NumberFormat::Q8_0) => (QuantCode::I8, 34),
            QuantCode::Blocks(NumberFormat::Q4_0) => (QuantCode::U4, 18),
            _ => return None,
        };
        let blocks = self.codes.len() / block;
        let mut codes = Vec::with_capacity(if code == QuantCode::U4 { 16 } else { 32 } * blocks);
        let mut scales = Vec::with_capacity(blocks);
        for b in self.codes.chunks_exact(block) {
            scales.push(f16_to_f32(u16::from_le_bytes([b[0], b[1]])));
            let q = &b[2..];
            if code == QuantCode::I8 {
                codes.extend(q);
            } else {
                // Value k is q[k] & 15 for k < 16, q[k - 16] >> 4 after.
                let value = |k: usize| if k < 16 { q[k] & 15 } else { q[k - 16] >> 4 };
                codes.extend((0..16).map(|i| value(2 * i) | (value(2 * i + 1) << 4)));
            }
        }
        let zeros = if code == QuantCode::U4 {
            vec![8; blocks]
        } else {
            Vec::new()
        };
        Some(QuantMatrix {
            code,
            rows: self.rows,
            cols: self.cols,
            group: 32,
            block_rows: 1,
            codes,
            scales,
            zeros,
            mins: Vec::new(),
        })
    }

    /// GGUF's NVFP4 (four e4m3 scales, then four runs of 16 codes, values j
    /// and j + 8 of a run in a byte) as fp4 in groups of 16.
    fn nvfp4_as_scaled(&self) -> Option<QuantMatrix> {
        let mut codes = Vec::with_capacity(self.codes.len() / 36 * 32);
        let mut scales = Vec::with_capacity(self.codes.len() / 36 * 4);
        for b in self.codes.chunks_exact(36) {
            scales.extend(b[..4].iter().map(|&d| f8e4m3_to_f32(d)));
            for q in b[4..].chunks_exact(8) {
                let value = |k: usize| (q[k % 8] >> (4 * (k / 8))) & 15;
                codes.extend((0..8).map(|i| value(2 * i) | (value(2 * i + 1) << 4)));
            }
        }
        Some(QuantMatrix {
            code: QuantCode::F4E2M1,
            rows: self.rows,
            cols: self.cols,
            group: 16,
            block_rows: 1,
            codes,
            scales,
            zeros: Vec::new(),
            mins: Vec::new(),
        })
    }

    /// Q4_K as Q5_K, the same values exactly: both have a scale and a least
    /// value for each 32 values, and codes of 0 to 15 are codes below 32.
    fn q4_k_as_q5_k(&self) -> Option<QuantMatrix> {
        if self.code != QuantCode::Blocks(NumberFormat::Q4_K) {
            return None;
        }
        // d, dmin and the scales; Q5_K's high bits, none set; the low four.
        const HEAD: usize = 16;
        let mut codes = Vec::with_capacity(self.codes.len() / 144 * 176);
        for block in self.codes.chunks_exact(144) {
            codes.extend_from_slice(&block[..HEAD]);
            codes.extend_from_slice(&[0; 32]);
            codes.extend_from_slice(&block[HEAD..]);
        }
        Some(Self::block_format(
            NumberFormat::Q5_K,
            self.rows,
            self.cols,
            codes,
        ))
    }

    /// The rows of `ranges`, one range after another, or `None` when a block
    /// holds values of two rows.
    pub fn select_rows(
        &self,
        ranges: impl IntoIterator<Item = std::ops::Range<usize>>,
    ) -> Option<QuantMatrix> {
        let tall = self.block_rows;
        if tall == 1 && !self.cols.is_multiple_of(self.group) {
            return None;
        }
        let row = self.code.code_bytes(self.cols)?;
        let blocks = self.block_cols();
        let mut out = QuantMatrix {
            rows: 0,
            codes: Vec::new(),
            scales: Vec::new(),
            zeros: Vec::new(),
            mins: Vec::new(),
            ..*self
        };
        for r in ranges {
            // Whole blocks: those before the range and in it.
            if !r.start.is_multiple_of(tall) || !r.len().is_multiple_of(tall) {
                return None;
            }
            out.rows += r.len();
            out.codes
                .extend_from_slice(self.codes.get(r.start * row..r.end * row)?);
            let part = r.start / tall * blocks..r.end / tall * blocks;
            if self.code.has_scales() {
                out.scales.extend_from_slice(self.scales.get(part.clone())?);
            }
            if self.code.has_zeros() {
                out.zeros.extend_from_slice(self.zeros.get(part.clone())?);
            }
            if self.code == QuantCode::U8Min {
                out.mins.extend_from_slice(self.mins.get(part)?);
            }
        }
        Some(out)
    }

    /// Whether `next`'s rows can follow this matrix's in one: the same form,
    /// and no block (nor byte of 4-bit codes) with values of both.
    pub fn joins(&self, next: &QuantMatrix) -> bool {
        let whole = if self.block_rows == 1 {
            self.len().is_multiple_of(self.group) && self.len().is_multiple_of(2)
        } else {
            self.rows.is_multiple_of(self.block_rows)
        };
        whole
            && self.code == next.code
            && self.cols == next.cols
            && self.group == next.group
            && self.block_rows == next.block_rows
    }

    /// The matrices one above another (the model stacks q, k and v into
    /// one), or `None` when a block would span two of them. Q4_K beside Q5_K
    /// becomes Q5_K (llama.cpp's Q4_K_M mixes them in Qwen3.5's layers).
    pub fn stack(parts: &[&QuantMatrix]) -> Option<QuantMatrix> {
        let is = |m: &QuantMatrix, f| m.code == QuantCode::Blocks(f);
        if parts.iter().any(|m| is(m, NumberFormat::Q5_K))
            && parts.iter().any(|m| is(m, NumberFormat::Q4_K))
        {
            let wide: Vec<QuantMatrix> = (parts.iter())
                .map(|m| m.q4_k_as_q5_k().unwrap_or_else(|| (*m).clone()))
                .collect();
            return Self::stack(&wide.iter().collect::<Vec<_>>());
        }
        let first = parts.first()?;
        if !parts.windows(2).all(|two| two[0].joins(two[1])) {
            return None;
        }
        let mut out = QuantMatrix {
            rows: parts.iter().map(|m| m.rows).sum(),
            codes: Vec::new(),
            scales: Vec::new(),
            zeros: Vec::new(),
            mins: Vec::new(),
            ..(*first).clone()
        };
        for m in parts {
            out.codes.extend(&m.codes);
            out.scales.extend(&m.scales);
            out.zeros.extend(&m.zeros);
            out.mins.extend(&m.mins);
        }
        Some(out)
    }
}

/// What `data` reads back as once stored as int8 made at load.
pub fn round_to_i8(data: &[f32]) -> Vec<f32> {
    QuantMatrix::int8(data, 1, data.len()).dequantize()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
            .collect()
    }

    #[test]
    fn int8_keeps_each_value_within_half_a_step_of_its_group() {
        let data = ramp(300);
        let m = QuantMatrix::int8(&data, 3, 100);
        m.validate().unwrap();
        assert_eq!(m.scales.len(), 3);
        for (i, (&x, y)) in data.iter().zip(m.dequantize()).enumerate() {
            let scale = m.scales[i / I8_GROUP];
            assert!((x - y).abs() <= scale / 2.0 * 1.001, "{i}: {x} {y}");
        }
        assert_eq!(round_to_i8(&data), m.dequantize());
        let zeros = QuantMatrix::int8(&[0.0; 4], 1, 4);
        assert_eq!(zeros.dequantize(), vec![0.0; 4]);
    }

    #[test]
    fn gguf_q8_0_and_q4_0_as_scaled_codes_keep_every_value() {
        for (format, block) in [(NumberFormat::Q8_0, 34), (NumberFormat::Q4_0, 18)] {
            let (rows, cols) = (3, 64);
            let mut state = 7u32;
            let mut codes: Vec<u8> = (0..rows * cols / 32 * block)
                .map(|_| {
                    state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    (state >> 16) as u8
                })
                .collect();
            for (b, chunk) in codes.chunks_exact_mut(block).enumerate() {
                let d = f32_to_f16(0.01 * (b as f32 + 1.0) * if b % 2 == 0 { 1.0 } else { -1.0 });
                chunk[..2].copy_from_slice(&d.to_le_bytes());
            }
            let m = QuantMatrix::block_format(format, rows, cols, codes);
            let s = m.as_scaled().unwrap();
            s.validate().unwrap();
            assert_eq!(s.group, 32);
            assert_eq!(s.dequantize(), m.dequantize(), "{format:?}");
        }
        let other = QuantMatrix::int8(&ramp(64), 1, 64);
        assert!(other.as_scaled().is_none());
    }

    #[test]
    fn gguf_nvfp4_as_scaled_codes_keeps_every_value() {
        let codes: Vec<u8> = (0..3 * 36u32)
            .map(|i| (i * 73 % 251) as u8 & if i % 36 < 4 { 0x7D } else { 0xFF })
            .collect();
        let m = QuantMatrix::block_format(NumberFormat::Nvfp4, 3, 64, codes);
        let s = m.as_scaled().unwrap();
        s.validate().unwrap();
        assert_eq!((s.code, s.group), (QuantCode::F4E2M1, 16));
        assert_eq!(s.dequantize(), m.dequantize());
    }

    #[test]
    fn fp4_e2m1_has_its_sixteen_values_two_a_byte() {
        let m = QuantMatrix {
            code: QuantCode::F4E2M1,
            rows: 1,
            cols: 32,
            group: 16,
            block_rows: 1,
            // Values 2k and 2k + 1 in byte k, the even one in the low nibble.
            codes: (0..32u8)
                .step_by(2)
                .map(|c| (c % 16) | ((c % 16 + 1) << 4))
                .collect(),
            scales: vec![1.0, 0.25],
            zeros: Vec::new(),
            mins: Vec::new(),
        };
        m.validate().unwrap();
        let magnitudes = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let fp4: Vec<f32> = (magnitudes.iter().copied())
            .chain(magnitudes.iter().map(|v| -v))
            .collect();
        let got = m.dequantize();
        assert_eq!(got[..16], fp4[..]);
        assert_eq!(
            got[16..],
            fp4.iter().map(|v| v * 0.25).collect::<Vec<_>>()[..]
        );
    }

    #[test]
    fn fp8_e4m3_decodes_its_known_values() {
        for (c, v) in [
            (0x00u8, 0.0f32),
            (0x38, 1.0),
            (0xb8, -1.0),
            (0x40, 2.0),
            (0x7e, 448.0),
            (0x01, 2f32.powi(-9)),
            (0x08, 2f32.powi(-6)),
            (0x3c, 1.5),
        ] {
            assert_eq!(f8e4m3_to_f32(c), v, "{c:#04x}");
        }
        assert!(f8e4m3_to_f32(0x7f).is_nan() && f8e4m3_to_f32(0xff).is_nan());
    }

    #[test]
    fn four_bit_codes_with_zeros_and_tiled_blocks_dequantize() {
        // 2 × 4, groups of 2 along the flat array: (q − zero) · scale.
        let m = QuantMatrix {
            code: QuantCode::U4,
            rows: 2,
            cols: 4,
            group: 2,
            block_rows: 1,
            codes: vec![0x10, 0x32, 0x54, 0xf6],
            scales: vec![1.0, 0.5, 2.0, 0.25],
            zeros: vec![0, 2, 8, 15],
            mins: Vec::new(),
        };
        m.validate().unwrap();
        assert_eq!(
            m.dequantize(),
            vec![0.0, 1.0, 0.0, 0.5, -8.0, -6.0, -2.25, 0.0]
        );
        // FP8 with 2 × 2 blocks over a 3 × 3 matrix: 2 × 2 scales.
        let f = QuantMatrix {
            code: QuantCode::F8E4M3,
            rows: 3,
            cols: 3,
            group: 2,
            block_rows: 2,
            codes: vec![0x38; 9],
            scales: vec![1.0, 2.0, 3.0, 4.0],
            zeros: vec![],
            mins: Vec::new(),
        };
        f.validate().unwrap();
        assert_eq!(
            f.dequantize(),
            vec![1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 3.0, 3.0, 4.0]
        );
    }

    #[test]
    fn q4_k_beside_q5_k_keeps_every_value() {
        let blocks = |f, bytes: usize, seed: usize| {
            let mut codes: Vec<u8> = (0..4 * bytes)
                .map(|i| (i * 131 + i / 7 + seed * 53) as u8)
                .collect();
            for b in codes.chunks_exact_mut(bytes) {
                b[..2].copy_from_slice(&f32_to_f16(0.0123).to_le_bytes());
                b[2..4].copy_from_slice(&f32_to_f16(0.0457).to_le_bytes());
            }
            QuantMatrix::block_format(f, 2, 512, codes)
        };
        let a = blocks(NumberFormat::Q5_K, 176, 1);
        let b = blocks(NumberFormat::Q4_K, 144, 2);
        let both = QuantMatrix::stack(&[&a, &b, &b]).unwrap();
        both.validate().unwrap();
        assert_eq!((both.code, both.rows), (a.code, 6));
        let want = [a.dequantize(), b.dequantize(), b.dequantize()].concat();
        assert_eq!(both.dequantize(), want);
    }

    #[test]
    fn rows_are_selected_with_their_scales() {
        let cols = I8_GROUP;
        let data = ramp(6 * cols);
        let q = QuantMatrix::int8(&data, 6, cols);
        let some = q.select_rows([4..6, 0..1]).unwrap();
        some.validate().unwrap();
        let all = q.dequantize();
        assert_eq!(some.rows, 3);
        assert_eq!(some.dequantize(), [&all[4 * cols..], &all[..cols]].concat());
        assert_eq!(q.select_rows([0..1, 5..7]), None);
        // Rows that share a block.
        let narrow = QuantMatrix::int8(&data, 12, cols / 2);
        assert_eq!(narrow.select_rows([0..1, 1..2]), None);
    }

    #[test]
    fn stacking_keeps_whole_blocks_or_refuses() {
        let a = QuantMatrix::int8(&ramp(256), 2, 128);
        let b = QuantMatrix::int8(&ramp(384)[128..], 2, 128);
        let ab = QuantMatrix::stack(&[&a, &b]).unwrap();
        ab.validate().unwrap();
        assert_eq!(ab.rows, 4);
        let mut want = a.dequantize();
        want.extend(b.dequantize());
        assert_eq!(ab.dequantize(), want);
        // Only the last part may end inside a group; widths must agree.
        let (whole, half) = (
            QuantMatrix::int8(&ramp(128), 2, 64),
            QuantMatrix::int8(&ramp(64), 1, 64),
        );
        assert!(QuantMatrix::stack(&[&whole, &half]).is_some());
        assert!(QuantMatrix::stack(&[&half, &whole]).is_none());
        assert!(QuantMatrix::stack(&[&a, &whole]).is_none());
    }

    #[test]
    fn block_formats_keep_their_blocks_and_dequantize_by_the_format() {
        // Two Q8_0 blocks (an f16 scale, then 32 int8 values): scale 0.5 and 2.
        let mut codes = Vec::new();
        for (scale, q) in [(0x3800u16, 2i8), (0x4000, -3)] {
            codes.extend(scale.to_le_bytes());
            codes.extend(std::iter::repeat_n(q as u8, 32));
        }
        let m = QuantMatrix::block_format(NumberFormat::Q8_0, 2, 32, codes);
        m.validate().unwrap();
        let v = m.dequantize();
        assert_eq!((v[0], v[31], v[32], v[63]), (1.0, 1.0, -6.0, -6.0));
        let both = QuantMatrix::stack(&[&m, &m]).unwrap();
        assert_eq!(both.rows, 4);
        assert!(QuantCode::all().contains(&QuantCode::Blocks(NumberFormat::Q4_0)));
        let mut short = m.clone();
        short.codes.pop();
        assert!(short.validate().is_err());
    }

    #[test]
    fn validation_catches_wrong_lengths() {
        let mut m = QuantMatrix::int8(&ramp(256), 2, 128);
        m.scales.pop();
        assert!(m.validate().is_err());
        let mut m = QuantMatrix::int8(&ramp(256), 2, 128);
        m.scales[0] = 0.1; // not an f16 value
        assert!(m.validate().is_err());
    }
}
