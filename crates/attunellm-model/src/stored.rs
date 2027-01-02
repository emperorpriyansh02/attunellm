//! Quantized matrices that say themselves how they are stored: a checkpoint
//! of compressed-tensors (llm-compressor), NVIDIA's ModelOpt or MLX mixes
//! formats freely (NVFP4 feed-forwards beside FP8 attention, 8 bits in some
//! layers and 4 in others, single matrices left as values), and names them in
//! rules over module names. The tensors that follow a matrix's name, their
//! types and their shapes tell the same without the rules:
//!
//! | tensors | what it is |
//! |---|---|
//! | `weight_packed` I32, `weight_scale` (`weight_zero_point`) | integers of 2 to 8 bits, packed |
//! | `weight_packed` U8, `weight_scale` E4M3, `weight_global_scale` | NVFP4 |
//! | `weight` U8, `weight_scale` E4M3, `weight_scale_2` | NVFP4 as ModelOpt writes it |
//! | `weight` F8_E4M3, `weight_scale` or `weight_scale_inv` | FP8 with a scale a tensor or an output |
//! | `weight` I8, `weight_scale` (`weight_zero_point`) | int8, a byte a value |
//! | `weight` U32, `scales`, `biases` | MLX's affine integers |

use attunellm_core::{
    NumberFormat, QuantCode, QuantMatrix, RawTensor, WeightSource, f8e4m3_to_f32, f32_to_f16,
    round_to_f16,
};
use attunellm_quant::DequantRegistry;

use crate::error::ModelError;
use crate::matrix::{Matrix, gather_codes, raw, shape_error};

/// Values a scale of NVFP4 covers.
const FP4_GROUP: usize = 16;

/// The matrix `name` (`[outs, ins]`) if its tensors are of one of the forms
/// above; `None` if it is stored as values.
pub(crate) fn stored(
    source: &dyn WeightSource,
    registry: &DequantRegistry,
    name: &str,
    shape: [usize; 2],
) -> Result<Option<Matrix>, ModelError> {
    let r = Tensors {
        source,
        registry,
        name,
        shape,
    };
    if raw(source, &format!("{name}.weight_g_idx")).is_some() {
        return Err(ModelError::Unsupported(format!(
            "`{name}`: groups of inputs in an order of their own (`weight_g_idx`)"
        )));
    }
    if let Some(w) = raw(source, &format!("{name}.weight_packed")) {
        return match w.kind {
            "I32" => r.packed_ints(&w),
            "U8" => {
                let over = r.one("weight_global_scale")?.unwrap_or(1.0);
                r.nvfp4(&w, 1.0 / over)
            }
            other => Err(r.unsupported("weight_packed", other)),
        }
        .map(Some);
    }
    let Some(w) = raw(source, &format!("{name}.weight")) else {
        return Ok(None);
    };
    match w.kind {
        "F8_E4M3" => r.fp8(&w),
        "I8" => r.int8(&w),
        "U8" => r.nvfp4(&w, r.one("weight_scale_2")?.unwrap_or(1.0)),
        "U32" => r.mlx(&w),
        other => Err(r.unsupported("weight", other)),
    }
    .map(Some)
}

/// The tensors of one matrix.
struct Tensors<'a> {
    source: &'a dyn WeightSource,
    registry: &'a DequantRegistry,
    name: &'a str,
    shape: [usize; 2],
}

impl Tensors<'_> {
    fn unsupported(&self, tensor: &str, kind: &str) -> ModelError {
        ModelError::Unsupported(format!("`{}.{tensor}` stored as {kind}", self.name))
    }

    fn wrong(&self, tensor: &str, expected: &[usize], got: &[usize]) -> ModelError {
        shape_error(&format!("{}.{tensor}", self.name), expected.to_vec(), got)
    }

    /// A tensor of floats, and its shape.
    fn floats(&self, tensor: &str) -> Result<(Vec<f32>, Vec<usize>), ModelError> {
        let name = format!("{}.{tensor}", self.name);
        let shape = self.source.tensor_info(&name)?.shape.clone();
        Ok((
            attunellm_core::load_f32(self.source, self.registry, &name)?,
            shape,
        ))
    }

    /// A tensor of one float (`None` if there is none).
    fn one(&self, tensor: &str) -> Result<Option<f32>, ModelError> {
        let name = format!("{}.{tensor}", self.name);
        if self.source.tensor_info(&name).is_err() {
            return Ok(None);
        }
        match self.floats(tensor)? {
            (v, _) if v.len() == 1 => Ok(Some(v[0])),
            (_, shape) => Err(self.wrong(tensor, &[1], &shape)),
        }
    }

    /// `weight_scale`: one for each run of inputs of each output, a whole
    /// tensor's repeated for its outputs. With how many inputs one covers.
    fn scales(&self) -> Result<(Vec<f32>, usize), ModelError> {
        let [outs, ins] = self.shape;
        // FP8's own name says inverse and means the same: what a stored value
        // is multiplied by.
        let inverse = format!("{}.weight_scale_inv", self.name);
        let (v, shape) = match self.source.tensor_info(&inverse) {
            Ok(_) => self.floats("weight_scale_inv")?,
            Err(_) => self.floats("weight_scale")?,
        };
        match shape[..] {
            _ if v.len() == 1 => Ok((vec![v[0]; outs], ins)),
            [n] if n == outs => Ok((v, ins)),
            [n, groups] if n == outs && groups > 0 && ins.is_multiple_of(groups) => {
                Ok((v, ins / groups))
            }
            _ => Err(self.wrong("weight_scale", &[outs, 1], &shape)),
        }
    }

    /// Integers less a scale's zero, `codes` counting from the lowest of
    /// `bits` bits: 4 bits stay 4, others take a byte. `zeros` count so too.
    fn ints(
        &self,
        bits: usize,
        code: impl Fn(usize, usize) -> u8 + Sync,
        zeros: Option<Vec<u8>>,
    ) -> Result<Matrix, ModelError> {
        let [outs, ins] = self.shape;
        let (scales, group) = self.scales()?;
        let middle = 1u8 << (bits - 1);
        // int8 has no zeros: codes count from the middle.
        let (kind, flip) = match (&zeros, bits <= 4) {
            (_, true) => (QuantCode::U4, 0),
            (Some(_), _) => (QuantCode::U8, 0),
            (None, _) => (QuantCode::I8, middle),
        };
        let codes = gather_codes(kind, self.shape, |o, i| code(o, i).wrapping_sub(flip));
        let zeros = match (zeros, kind) {
            (_, QuantCode::I8) => Vec::new(),
            (Some(z), _) => z,
            (None, _) => vec![middle; scales.len()],
        };
        Ok(Matrix::Quantized(QuantMatrix {
            code: kind,
            rows: outs,
            cols: ins,
            group,
            block_rows: 1,
            codes,
            scales: scales.into_iter().map(round_to_f16).collect(),
            zeros,
            mins: Vec::new(),
        }))
    }

    /// compressed-tensors' `pack-quantized`: each output's codes from bit 0 of
    /// its first word on, the zeros of a run of inputs the same way down the
    /// outputs, all counted from the lowest value.
    fn packed_ints(&self, w: &RawTensor<'_>) -> Result<Matrix, ModelError> {
        let [outs, ins] = self.shape;
        let q = Bits::of(w, ins, 1).filter(|_| w.shape[0] == outs);
        let q = q.ok_or_else(|| self.wrong("weight_packed", &[outs, ins], w.shape))?;
        let zeros = match raw(self.source, &format!("{}.weight_zero_point", self.name)) {
            None => None,
            Some(z) => {
                let (_, group) = self.scales()?;
                let groups = ins / group;
                let packed = Bits {
                    along: 0,
                    ..Bits::of(&z, outs, 0).unwrap_or(q)
                };
                if z.kind != "I32" || z.shape.len() != 2 || z.shape[1] != groups {
                    return Err(self.wrong("weight_zero_point", &[outs, groups], z.shape));
                }
                if packed.bits != q.bits {
                    return Err(self.wrong("weight_zero_point", &[outs, groups], z.shape));
                }
                let at = |o, g| packed.code(&z, o, g);
                Some(
                    (0..outs * groups)
                        .map(|i| at(i / groups, i % groups))
                        .collect(),
                )
            }
        };
        self.ints(q.bits, |o, i| q.code(w, o, i), zeros)
    }

    /// compressed-tensors' `int-quantized` and `naive-quantized`.
    fn int8(&self, w: &RawTensor<'_>) -> Result<Matrix, ModelError> {
        let [_, ins] = self.shape;
        if w.shape != self.shape {
            return Err(self.wrong("weight", &self.shape, w.shape));
        }
        let from_lowest = |b: u8| b ^ 0x80;
        let zeros = raw(self.source, &format!("{}.weight_zero_point", self.name))
            .filter(|z| z.bytes.iter().any(|&b| b != 0));
        let zeros = match zeros {
            None => None,
            Some(z) => {
                let (scales, _) = self.scales()?;
                if z.kind != "I8" || z.bytes.len() != scales.len() {
                    return Err(self.wrong("weight_zero_point", &[scales.len()], z.shape));
                }
                Some(z.bytes.iter().map(|&b| from_lowest(b)).collect())
            }
        };
        self.ints(8, |o, i| from_lowest(w.bytes[o * ins + i]), zeros)
    }

    /// FP8 with a scale an output, or one for the whole matrix: kept as one
    /// an output, so that matrices with scales of their own can stack.
    fn fp8(&self, w: &RawTensor<'_>) -> Result<Matrix, ModelError> {
        if w.shape != self.shape {
            return Err(self.wrong("weight", &self.shape, w.shape));
        }
        let (scales, group) = self.scales()?;
        Ok(Matrix::Quantized(QuantMatrix {
            code: QuantCode::F8E4M3,
            rows: self.shape[0],
            cols: self.shape[1],
            group,
            block_rows: 1,
            codes: w.bytes.to_vec(),
            scales,
            zeros: Vec::new(),
            mins: Vec::new(),
        }))
    }

    /// NVFP4: E2M1 codes two a byte, the first in the low nibble; an E4M3
    /// scale for 16 inputs of an output, times `all` for the whole matrix.
    fn nvfp4(&self, w: &RawTensor<'_>, all: f32) -> Result<Matrix, ModelError> {
        let [outs, ins] = self.shape;
        if w.shape != [outs, ins / 2] || !ins.is_multiple_of(FP4_GROUP) {
            return Err(self.wrong("weight", &[outs, ins / 2], w.shape));
        }
        let expected = [outs, ins / FP4_GROUP];
        let scale = format!("{}.weight_scale", self.name);
        let scales = match raw(self.source, &scale) {
            Some(s) if s.kind == "F8_E4M3" && s.shape == expected => s.bytes.iter(),
            Some(s) if s.kind != "F8_E4M3" => return Err(self.unsupported("weight_scale", s.kind)),
            Some(s) => return Err(self.wrong("weight_scale", &expected, s.shape)),
            None => return Err(self.unsupported("weight_scale", "something else than F8_E4M3")),
        };
        Ok(Matrix::Quantized(QuantMatrix {
            code: QuantCode::F4E2M1,
            rows: outs,
            cols: ins,
            group: FP4_GROUP,
            block_rows: 1,
            codes: w.bytes.to_vec(),
            scales: scales.map(|&s| f8e4m3_to_f32(s) * all).collect(),
            zeros: Vec::new(),
            mins: Vec::new(),
        }))
    }

    /// MLX's `affine` mode: codes · scale + bias, a scale and a bias for each
    /// run of inputs of an output. Up to 5 bits as GGUF's Q4_1 or Q5_1, which
    /// are the same numbers; more, a byte each.
    fn mlx(&self, w: &RawTensor<'_>) -> Result<Matrix, ModelError> {
        let [outs, ins] = self.shape;
        let q = Bits::of(w, ins, 1).filter(|q| w.shape[0] == outs && !q.gaps);
        let q = q.ok_or_else(|| self.wrong("weight", &[outs, ins], w.shape))?;
        let ((scales, shape), (biases, _)) = (self.floats("scales")?, self.floats("biases")?);
        let groups = shape.get(1).copied().unwrap_or(0);
        if shape != [outs, groups]
            || groups == 0
            || !ins.is_multiple_of(groups)
            || biases.len() != scales.len()
        {
            return Err(self.wrong("scales", &[outs, groups], &shape));
        }
        let group = ins / groups;
        if q.bits <= 5 && group.is_multiple_of(32) {
            return Ok(Matrix::Quantized(self.blocks_of_32(
                w,
                q,
                (&scales, &biases),
                group,
            )));
        }
        let codes = gather_codes(QuantCode::U8Min, self.shape, |o, i| q.code(w, o, i));
        Ok(Matrix::Quantized(QuantMatrix {
            code: QuantCode::U8Min,
            rows: outs,
            cols: ins,
            group,
            block_rows: 1,
            codes,
            scales: scales.into_iter().map(round_to_f16).collect(),
            zeros: Vec::new(),
            mins: biases,
        }))
    }

    /// Codes of up to 5 bits with a scale and a least value a group, as Q4_1
    /// or Q5_1: a block of 32 has both in f16, then its fifth bits, then
    /// values j and j + 16 in byte j.
    fn blocks_of_32(
        &self,
        w: &RawTensor<'_>,
        q: Bits,
        (scales, biases): (&[f32], &[f32]),
        group: usize,
    ) -> QuantMatrix {
        const VALUES: usize = 32;
        let [outs, ins] = self.shape;
        let five = q.bits == 5;
        let size = if five { 24 } else { 20 };
        let row = ins / VALUES * size;
        let mut blocks = vec![0u8; outs * row];
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
        let share = outs.div_ceil(workers).max(1);
        std::thread::scope(|s| {
            for (k, part) in blocks.chunks_mut(share * row).enumerate() {
                s.spawn(move || {
                    for (at, b) in part.chunks_exact_mut(size).enumerate() {
                        let o = k * share + at / (ins / VALUES);
                        let i = at % (ins / VALUES) * VALUES;
                        let g = o * (ins / group) + i / group;
                        b[..2].copy_from_slice(&f32_to_f16(scales[g]).to_le_bytes());
                        b[2..4].copy_from_slice(&f32_to_f16(biases[g]).to_le_bytes());
                        let codes: [u8; VALUES] = std::array::from_fn(|j| q.code(w, o, i + j));
                        if five {
                            let high =
                                (0..VALUES).fold(0u32, |h, j| h | (u32::from(codes[j] >> 4) << j));
                            b[4..8].copy_from_slice(&high.to_le_bytes());
                        }
                        for (j, two) in b[size - 16..].iter_mut().enumerate() {
                            *two = (codes[j] & 15) | (codes[j + 16] << 4);
                        }
                    }
                });
            }
        });
        let format = if five {
            NumberFormat::Q5_1
        } else {
            NumberFormat::Q4_1
        };
        QuantMatrix::block_format(format, outs, ins, blocks)
    }
}

/// How codes of `bits` bits lie in rows, or columns, of 32-bit words: one
/// right after another, or as many whole ones as fit a word (`gaps`; the two
/// are the same for 2, 4 and 8 bits).
#[derive(Clone, Copy)]
struct Bits {
    bits: usize,
    gaps: bool,
    /// The dimension the codes run along: 1 for rows.
    along: usize,
}

impl Bits {
    /// For `n` codes along dimension `along` of `w`, by its shape.
    fn of(w: &RawTensor<'_>, n: usize, along: usize) -> Option<Self> {
        let [rows, cols] = *w.shape else {
            return None;
        };
        let words = if along == 1 { cols } else { rows };
        if w.bytes.len() != 4 * rows * cols {
            return None;
        }
        let fits = |bits: &usize, gaps: bool| match gaps {
            false => words == (n * bits).div_ceil(32),
            true => words == n.div_ceil(32 / bits),
        };
        let found = |gaps| (2..=8).find(|b| fits(b, gaps));
        let whole = found(false).map(|bits| (bits, false));
        let (bits, gaps) = whole.or(found(true).map(|bits| (bits, true)))?;
        Some(Self { bits, gaps, along })
    }

    /// The code at row `r`, column `c`.
    fn code(&self, w: &RawTensor<'_>, r: usize, c: usize) -> u8 {
        let (i, line) = if self.along == 1 { (c, r) } else { (r, c) };
        let word = |k: usize| -> u32 {
            let at = 4 * match self.along {
                1 => line * w.shape[1] + k,
                _ => k * w.shape[1] + line,
            };
            w.bytes
                .get(at..at + 4)
                .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let (k, shift) = if self.gaps {
            let per = 32 / self.bits;
            (i / per, i % per * self.bits)
        } else {
            (i * self.bits / 32, i * self.bits % 32)
        };
        let mut v = word(k) >> shift;
        if shift + self.bits > 32 {
            v |= word(k + 1) << (32 - shift);
        }
        (v & ((1 << self.bits) - 1)) as u8
    }
}
