//! Weight matrices in the order the tensor cores read them.
//!
//! `matmul_p_kernel` (kernels/packed.cu) multiplies with `mma.m16n8k16`,
//! whose weight operand is 16 inputs × 8 outputs spread over a warp: lane
//! `l` holds inputs 2(l % 4), +1, +8 and +9 of output l / 4. Codes stored in
//! that order go from a lane's 16-byte load straight into its registers, two
//! weights an instruction, with no shared memory and no shuffling. (The idea
//! is Marlin's, Frantar et al. 2024; the layout and the kernel are ours.)
//!
//! The matrix is cut into tiles of 64 outputs (the last padded with zeros)
//! and each tile into chunks of 32 inputs, two halves of 16. A half is 512
//! bytes of 4-bit codes, 16 a lane, or 1,024 of 8-bit codes, in two loads.
//! 5- and 6-bit codes are the nibbles of two halves, then the bits past them.
//! Scales, and zeros or mins (`bias`), are f16, one per output and group of inputs,
//! 16 bytes a lane: those of its 8 outputs.
//!
//! f16 weights stay plain rows, padded with rows of zeros to whole tiles:
//! cuBLAS multiplies long prompts by the whole matrix in one call, which on an
//! L4 takes three quarters of the time it does in pieces, and the kernels for
//! fewer rows read a tile's rows through shared memory.

use attunellm_core::{
    IQ_RUN, IqBlock, NumberFormat, QuantCode, QuantMatrix, f16_to_f32, f32_to_f16,
};

/// Outputs a tile, inputs a chunk, inputs a half (the kernel's P_OUTS, P_CHUNK).
pub const TILE: usize = 64;
pub const CHUNK: usize = 32;
const HALF: usize = 16;

/// How the kernel turns a packed code into a weight (its `P_*` codes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedCode {
    /// (code - zero) · scale, 4 bits; `bias` holds the zeros, a byte each.
    U4 = 0,
    /// The same with 8 bits.
    U8 = 1,
    /// (code - 128) · scale: int8 with its sign bit flipped; no `bias`.
    I8 = 2,
    /// fp8 e4m3 · scale; the scales hold 256 times theirs, the kernel
    /// decoding a code to its value over 256; no `bias`.
    F8 = 3,
    /// code · scale + `bias`, 4 bits: GGUF's Q4_1 and Q4_K.
    U4Min = 4,
    /// (code - 32) · scale, 6 bits: GGUF's Q6_K. A half chunk's scale is a
    /// signed byte times an f16 of 256 inputs: `scales` has two bytes an
    /// output and chunk (128 more than they are), `bias` the f16s.
    K6 = 5,
    /// As `U4Min` with 8 bits: MLX's 6- and 8-bit codes.
    U8Min = 6,
    /// (code - 4) · scale, 4 bits, with a scale for each half chunk: the
    /// first half's in the scales, the second's in `bias`. GGUF's Q3_K.
    U4Halves = 7,
    /// The weight itself, as f16.
    F16 = 8,
    /// (code - 8) · scale, 4 bits: GGUF's Q4_0, and any uint4 whose zeros are
    /// all 8. No `bias`, a tenth of what `U4` reads.
    U4Eight = 9,
    /// fp4 e2m1 · scale, with a scale for each half chunk as `U4Halves`
    /// (NVFP4). They hold 2^14 times theirs, the kernel decoding a code to
    /// its value over 2^14.
    F4Halves = 10,
    /// One of IQ4's 16 values · scale; no `bias`.
    Iq4 = 11,
    /// One of IQ3_XXS's 16 values · scale; no `bias`.
    Iq3 = 12,
    /// One of IQ2's 6 values, with a scale for each half chunk.
    Iq2 = 13,
    /// As `U4Min` with 5 bits: GGUF's Q5_0 and Q5_1.
    U5Min = 14,
    /// GGUF's Q4_K: as `U4Min`, a chunk's scale and min being bytes times two
    /// f16s of 256 inputs, as `K6`'s; `bias` has them, the mins' negative.
    K4 = 15,
    /// Q5_K: the same with 5 bits.
    K5 = 16,
    /// As `F4Halves`, a scale being an fp8 e4m3 byte times an f16 of 256
    /// inputs, as in NVFP4 files: 4.5 bits a weight and not 5. The f16s hold
    /// 2^22 times theirs, the kernel decoding a byte to its value over 2^8.
    F4 = 17,
}

impl PackedCode {
    pub fn bits(self) -> usize {
        match self {
            Self::U4
            | Self::U4Min
            | Self::U4Halves
            | Self::U4Eight
            | Self::F4Halves
            | Self::Iq4
            | Self::Iq3
            | Self::Iq2
            | Self::K4
            | Self::F4 => 4,
            Self::U5Min | Self::K5 => 5,
            Self::K6 => 6,
            Self::U8 | Self::I8 | Self::F8 | Self::U8Min => 8,
            Self::F16 => 16,
        }
    }

    /// f16s an output has for each 256 inputs, where its scales are bytes.
    fn wide(self) -> Option<usize> {
        match self {
            Self::K4 | Self::K5 => Some(2),
            Self::K6 | Self::F4 => Some(1),
            _ => None,
        }
    }

    /// Whether `bias` has bytes, not f16s.
    fn zeros(self) -> bool {
        matches!(self, Self::U4 | Self::U8)
    }

    fn has_bias(self) -> bool {
        !matches!(
            self,
            Self::I8 | Self::F8 | Self::F16 | Self::U4Eight | Self::Iq4 | Self::Iq3
        )
    }
}

/// Where the parts of a packed matrix sit: codes from 0, then the scales
/// and the biases, each from a 16-byte boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedLayout {
    pub code: PackedCode,
    pub rows: usize,
    pub cols: usize,
    /// Inputs a scale covers, a multiple of `CHUNK`.
    pub group: usize,
    pub scales_at: usize,
    pub bias_at: Option<usize>,
}

/// Where a code's nibble or byte goes: its byte in the tile's half, and its
/// lowest bit.
fn place(bits: usize, n: usize, k: usize) -> (usize, usize) {
    let (sub, lane) = (n / 8, 4 * (n % 8) + (k % 8) / 2);
    let (register, second) = (k / 8, k % 2);
    if bits == 4 {
        // Word sub / 2 of the load: nibbles p and p + 4 make register pair p.
        let nibble = 2 * (sub % 2) + register + 4 * second;
        (16 * lane + 4 * (sub / 2) + nibble / 2, 4 * (nibble % 2))
    } else {
        // Word sub of two loads: bytes r and r + 2 make register r.
        let load = sub / 4;
        (
            512 * load + 16 * lane + 4 * (sub % 4) + register + 2 * second,
            0,
        )
    }
}

/// Where the bits a code has past its nibble go (one of a 5-bit code, two of
/// a 6-bit one): the byte in those of a tile's chunk, which follow its two
/// halves, and the lowest bit. A lane has 8 bytes a bit; register r of its
/// output tile `sub` is pair 2 sub + r of them, the second code 16 bits up.
fn place_high(high: usize, half: usize, n: usize, k: usize) -> (usize, usize) {
    let (sub, lane) = (n / 8, 4 * (n % 8) + (k % 8) / 2);
    let (pair, second) = (2 * sub + k / 8, k % 2);
    let (word, bit) = match high {
        1 => (half, pair),
        _ => (2 * half + pair / 8, 2 * (pair % 8)),
    };
    let bit = bit + 16 * second;
    (8 * high * lane + 4 * word + bit / 8, bit % 8)
}

/// Rows of `cols` values as packed f16, or `None` if inputs are not whole
/// chunks. The last tile's missing outputs are zeros.
pub fn pack_f16(data: &[f32], cols: usize) -> Option<(PackedLayout, Vec<u16>)> {
    if data.is_empty()
        || cols == 0
        || !cols.is_multiple_of(CHUNK)
        || !data.len().is_multiple_of(cols)
    {
        return None;
    }
    let rows = data.len() / cols;
    let mut halves = vec![0u16; rows.next_multiple_of(TILE) * cols];
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = rows.div_ceil(workers) * cols;
    std::thread::scope(|s| {
        for (part, from) in halves.chunks_mut(share).zip(data.chunks(share)) {
            s.spawn(move || {
                for (h, &x) in part.iter_mut().zip(from) {
                    *h = f32_to_f16(x);
                }
            });
        }
    });
    let layout = PackedLayout {
        code: PackedCode::F16,
        rows,
        cols,
        group: cols,
        scales_at: 2 * halves.len(),
        bias_at: None,
    };
    Some((layout, halves))
}

/// `m` packed, or `None` if its shape does not fit: inputs a multiple of
/// `CHUNK`, and scales over whole chunks of one output.
pub fn pack(m: &QuantMatrix) -> Option<(PackedLayout, Vec<u8>)> {
    if m.rows == 0 || m.cols == 0 || !m.cols.is_multiple_of(CHUNK) {
        return None;
    }
    if let QuantCode::Blocks(f) = m.code {
        return match f {
            NumberFormat::Q3_K => pack_q3_k(m),
            NumberFormat::Q4_K => pack_k_mins(m, false),
            NumberFormat::Q5_K => pack_k_mins(m, true),
            NumberFormat::Q6_K => pack_q6_k(m),
            NumberFormat::IQ4_NL | NumberFormat::IQ4_XS => pack_iq(m, f, PackedCode::Iq4),
            NumberFormat::IQ3_XXS => pack_iq(m, f, PackedCode::Iq3),
            NumberFormat::IQ3_S => pack_iq(m, f, PackedCode::U4Min),
            NumberFormat::IQ2_XXS | NumberFormat::IQ2_XS | NumberFormat::IQ2_S => {
                pack_iq(m, f, PackedCode::Iq2)
            }
            _ => pack_blocks_of_32(m, f),
        };
    }
    let code = match m.code {
        QuantCode::U4 if !m.zeros.is_empty() && m.zeros.iter().all(|&z| z == 8) => {
            PackedCode::U4Eight
        }
        QuantCode::U4 => PackedCode::U4,
        QuantCode::U8 => PackedCode::U8,
        QuantCode::U8Min => PackedCode::U8Min,
        QuantCode::I8 => PackedCode::I8,
        QuantCode::F8E4M3 => PackedCode::F8,
        QuantCode::F4E2M1 => return pack_f4(m),
        QuantCode::Blocks(_) => return None,
    };
    let group = m.group.min(m.cols);
    // Flat groups: whole ones an output, or whole outputs a group. Else an
    // output's values would need the scales of two.
    let aligned =
        m.block_rows > 1 || m.cols.is_multiple_of(m.group) || m.group.is_multiple_of(m.cols);
    if !group.is_multiple_of(CHUNK) || !aligned {
        return None;
    }
    let scale = |r: usize, g: usize| {
        let s = m.scales[m.block(r, g * group)];
        f32_to_f16(if code == PackedCode::F8 { 256.0 * s } else { s })
    };
    let bias = |r: usize, g: usize| {
        if let Some(&min) = m.mins.get(m.block(r, g * group)) {
            return f32_to_f16(min);
        }
        u16::from(m.zeros.get(m.block(r, g * group)).copied().unwrap_or(0))
    };
    let flip = if code == PackedCode::I8 { 0x80 } else { 0 };
    let row = |r: usize, out: &mut [u8]| {
        let at = r * m.cols;
        if code.bits() == 4 {
            for (c, v) in out.iter_mut().enumerate() {
                *v = (m.codes[(at + c) / 2] >> (4 * ((at + c) % 2))) & 15;
            }
        } else {
            for (v, &q) in out.iter_mut().zip(&m.codes[at..at + m.cols]) {
                *v = q ^ flip;
            }
        }
    };
    Some(assemble(code, (m.rows, m.cols), group, row, scale, bias))
}

/// fp4 with a scale for 16 values of an output, or for a multiple of 16.
fn pack_f4(m: &QuantMatrix) -> Option<(PackedLayout, Vec<u8>)> {
    const OVER: f32 = 16384.0; // what the kernel's codes leave out
    let whole = m.group.is_multiple_of(HALF) && m.cols.is_multiple_of(m.group.min(m.cols));
    let largest = m.scales.iter().fold(0.0f32, |a, s| a.max(s.abs()));
    if !whole || m.block_rows != 1 || largest * OVER > 65504.0 {
        return None;
    }
    let scale = |r: usize, c: usize| f32_to_f16(OVER * m.scales[m.block(r, c)]);
    let row = |r: usize, out: &mut [u8]| {
        for (c, v) in out.iter_mut().enumerate() {
            *v = m.code_at(r * m.cols + c);
        }
    };
    if m.group == HALF
        && m.cols.is_multiple_of(256)
        && let Some((bytes, units)) = fp8_scales(&m.scales, m.cols / HALF)
    {
        let across = m.cols / HALF;
        return Some(assemble(
            PackedCode::F4,
            (m.rows, m.cols),
            CHUNK,
            row,
            |r, g| {
                let at = r * across + 2 * g;
                u16::from_le_bytes([bytes[at], bytes[at + 1]])
            },
            |r, _| f32_to_f16(UNIT * units[r]),
        ));
    }
    Some(assemble(
        PackedCode::F4Halves,
        (m.rows, m.cols),
        CHUNK,
        row,
        |r, g| scale(r, g * CHUNK),
        |r, g| scale(r, g * CHUNK + HALF),
    ))
}

/// 2^22: what the kernel's decoding of `F4`'s bytes and codes leaves out.
const UNIT: f32 = 4_194_304.0;

/// Rows of `across` scales as fp8 e4m3 bytes times a number a row, if that is
/// what they are: a matrix of an NVFP4 file has one number, and a stack of two
/// has two. A row's largest scale is one of the 8 mantissas in the highest
/// place it has (448 is the most; 480 would be the NaN), times that number.
fn fp8_scales(scales: &[f32], across: usize) -> Option<(Vec<u8>, Vec<f32>)> {
    let byte = |v: f32| -> Option<u8> {
        // v is m · 2^(e - 10) for m from 8 to 15 and e from 1 to 15, or for less m
        // and e = 1.
        if v == 0.0 {
            return Some(0);
        }
        let e = (v.log2().floor() as i32 + 7).clamp(1, 15);
        let m = v * 2f32.powi(10 - e);
        // A hair under a power of two rounds up to the next place's first.
        let (e, whole) = match m.round() {
            16.0 => (e + 1, 8.0),
            whole => (e, whole),
        };
        let near = (v * 2f32.powi(10 - e) - whole).abs() <= 1e-4 * whole;
        match whole as u8 {
            _ if !near || e > 15 || (e == 15 && whole == 15.0) => None,
            m if m < 8 => Some(m),
            m if m < 16 => Some(((e as u8) << 3) | (m - 8)),
            _ => None,
        }
    };
    let (mut bytes, mut units) = (Vec::with_capacity(scales.len()), Vec::new());
    for row in scales.chunks_exact(across) {
        let largest = row.iter().fold(0.0f32, |a, &s| a.max(s));
        if row.iter().any(|s| s.is_nan() || *s < 0.0) {
            return None;
        }
        if largest == 0.0 {
            bytes.resize(bytes.len() + across, 0);
            units.push(0.0);
            continue;
        }
        // The number of the row before, most often this one's too.
        let last = units.last().copied().filter(|&u| u > 0.0);
        let others = (8..16).map(|m| largest / (m * if m < 15 { 32 } else { 16 }) as f32);
        let units_of = last.into_iter().chain(others);
        // What the kernel's f16 holds.
        let mut held = units_of.filter(|u| u * UNIT <= 65504.0);
        let found = held.find_map(|unit| {
            let of: Option<Vec<u8>> = row.iter().map(|&s| byte(s / unit)).collect();
            Some((of?, unit))
        });
        let (of, unit) = found?;
        bytes.extend(of);
        units.push(unit);
    }
    Some((bytes, units))
}

/// GGUF's IQ formats, a nibble a value whatever grid it came from: the
/// kernel's table names the values, but IQ3_S's, which are the odd numbers
/// 2 · code - 15.
fn pack_iq(m: &QuantMatrix, f: NumberFormat, code: PackedCode) -> Option<(PackedLayout, Vec<u8>)> {
    let info = f.info();
    if !m.cols.is_multiple_of(info.block_values) {
        return None;
    }
    // A row at a time, decoded once: its codes, and a scale for each 16.
    let across = m.cols / info.block_values;
    let blocks = |r: usize| {
        let at = r * across * info.block_bytes;
        m.codes[at..at + across * info.block_bytes]
            .chunks_exact(info.block_bytes)
            .map(move |b| IqBlock::read(f, b))
    };
    let runs = info.block_values / IQ_RUN;
    let scales: Vec<f32> = (0..m.rows)
        .flat_map(|r| blocks(r).flat_map(move |b| b.scales.into_iter().take(runs)))
        .collect();
    let scale = |r: usize, half: usize| scales[r * (m.cols / IQ_RUN) + half];
    let row = |r: usize, out: &mut [u8]| {
        for (values, b) in out.chunks_exact_mut(info.block_values).zip(blocks(r)) {
            values.copy_from_slice(&b.codes[..info.block_values]);
        }
    };
    let odd = f == NumberFormat::IQ3_S;
    Some(assemble(
        code,
        (m.rows, m.cols),
        CHUNK,
        row,
        |r, g| f32_to_f16(scale(r, 2 * g) * if odd { 2.0 } else { 1.0 }),
        |r, g| {
            f32_to_f16(if odd {
                -15.0 * scale(r, 2 * g)
            } else {
                scale(r, 2 * g + 1)
            })
        },
    ))
}

/// A GGUF block's f16 at byte `at`.
fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// Q4_1, Q5_0 and Q5_1: blocks of 32 values with a scale, and a min but for
/// Q5_0, whose zero is 16. Values j and j + 16 are byte j's nibbles, their
/// fifth bits in 4 bytes before them.
fn pack_blocks_of_32(m: &QuantMatrix, f: NumberFormat) -> Option<(PackedLayout, Vec<u8>)> {
    const VALUES: usize = 32;
    let (code, five, min) = match f {
        NumberFormat::Q4_1 => (PackedCode::U4Min, false, true),
        NumberFormat::Q5_0 => (PackedCode::U5Min, true, false),
        NumberFormat::Q5_1 => (PackedCode::U5Min, true, true),
        _ => return None,
    };
    let low_at = 2 + 2 * usize::from(min) + 4 * usize::from(five);
    let bytes = low_at + VALUES / 2;
    let block = |r: usize, g: usize| {
        let at = (r * m.cols / VALUES + g) * bytes;
        &m.codes[at..at + bytes]
    };
    let row = |r: usize, out: &mut [u8]| {
        for (g, values) in out.chunks_exact_mut(VALUES).enumerate() {
            let b = block(r, g);
            for (c, v) in values.iter_mut().enumerate() {
                let low = (b[low_at + c % 16] >> (4 * (c / 16))) & 15;
                let high = if five {
                    (b[low_at - 4 + c / 8] >> (c % 8)) & 1
                } else {
                    0
                };
                *v = low | (high << 4);
            }
        }
    };
    Some(assemble(
        code,
        (m.rows, m.cols),
        VALUES,
        row,
        |r, g| f32_to_f16(half(block(r, g), 0)),
        |r, g| {
            let b = block(r, g);
            f32_to_f16(if min { half(b, 2) } else { -16.0 * half(b, 0) })
        },
    ))
}

/// Q4_K's and Q5_K's sub-blocks of 32 values: 4- or 5-bit codes with a scale
/// and a min each, d · sc and dmin · mn of its super-block of 256.
fn pack_k_mins(m: &QuantMatrix, five: bool) -> Option<(PackedLayout, Vec<u8>)> {
    const VALUES: usize = 256;
    const SUB: usize = 32;
    let bytes = if five { 176 } else { 144 };
    if !m.cols.is_multiple_of(VALUES) {
        return None;
    }
    let block = |r: usize, c: usize| {
        let at = (r * m.cols + c) / VALUES * bytes;
        &m.codes[at..at + bytes]
    };
    // The 6-bit scale and min of sub-block `i`, as ggml packs them.
    let sixes = |b: &[u8], i: usize| {
        let s = &b[4..16];
        if i < 4 {
            (s[i] & 63, s[4 + i] & 63)
        } else {
            let j = i - 4;
            (
                (s[8 + j] & 15) | ((s[j] >> 6) << 4),
                (s[8 + j] >> 4) | ((s[4 + j] >> 6) << 4),
            )
        }
    };
    // A run's two bytes, and the f16s of a block.
    let bytes_of = |r: usize, g: usize| {
        let (scale, min) = sixes(block(r, g * SUB), g % 8);
        u16::from_le_bytes([scale, min])
    };
    let wide = |r: usize, w: usize| {
        let b = block(r, w / 2 * VALUES);
        f32_to_f16(if w.is_multiple_of(2) {
            half(b, 0)
        } else {
            -half(b, 2)
        })
    };
    let row = |r: usize, out: &mut [u8]| {
        for (i, values) in out.chunks_exact_mut(VALUES).enumerate() {
            let b = block(r, i * VALUES);
            // Q5_K's fifth bits first: bit `sub` of byte c % 32.
            let (high, q) = b[16..].split_at(if five { SUB } else { 0 });
            for (c, v) in values.iter_mut().enumerate() {
                let low = (q[c / 64 * 32 + c % 32] >> (4 * (c % 64 / 32))) & 15;
                let high = high.get(c % SUB).map_or(0, |h| (h >> (c / SUB)) & 1);
                *v = low | (high << 4);
            }
        }
    };
    let code = if five { PackedCode::K5 } else { PackedCode::K4 };
    Some(assemble(code, (m.rows, m.cols), SUB, row, bytes_of, wide))
}

/// Q3_K's 3-bit codes, 4 below their value, a nibble each. A scale covers 16
/// values, d · (sc - 32) of a super-block of 256.
fn pack_q3_k(m: &QuantMatrix) -> Option<(PackedLayout, Vec<u8>)> {
    const VALUES: usize = 256;
    const BYTES: usize = 110;
    if !m.cols.is_multiple_of(VALUES) {
        return None;
    }
    let block = |r: usize, c: usize| {
        let at = (r * m.cols + c) / VALUES * BYTES;
        &m.codes[at..at + BYTES]
    };
    // The scale of the 16 values from input `c`: four low bits, eight of
    // them in the bytes' low nibbles, and two high ones.
    let scale = |r: usize, c: usize| {
        let (b, i) = (block(r, c), c % VALUES / HALF);
        let s = &b[96..108];
        let low = (s[i % 8] >> (4 * (i / 8))) & 15;
        let high = (s[8 + i % 4] >> (2 * (i / 4))) & 3;
        f32_to_f16(half(b, 108) * (f32::from(low | (high << 4)) - 32.0))
    };
    let row = |r: usize, out: &mut [u8]| {
        for (i, values) in out.chunks_exact_mut(VALUES).enumerate() {
            let b = block(r, i * VALUES);
            for (c, v) in values.iter_mut().enumerate() {
                let (run, l) = (c / 32, c % 32);
                let low = (b[32 + 32 * (run / 4) + l] >> (2 * (run % 4))) & 3;
                *v = low | (((b[l] >> run) & 1) << 2);
            }
        }
    };
    Some(assemble(
        PackedCode::U4Halves,
        (m.rows, m.cols),
        CHUNK,
        row,
        |r, g| scale(r, g * CHUNK),
        |r, g| scale(r, g * CHUNK + HALF),
    ))
}

/// Q6_K's 6-bit codes, 32 below their value. A scale covers 16 values, d · sc
/// of a super-block of 256.
fn pack_q6_k(m: &QuantMatrix) -> Option<(PackedLayout, Vec<u8>)> {
    const VALUES: usize = 256;
    const BYTES: usize = 210;
    if !m.cols.is_multiple_of(VALUES) {
        return None;
    }
    let block = |r: usize, c: usize| {
        let at = (r * m.cols + c) / VALUES * BYTES;
        &m.codes[at..at + BYTES]
    };
    // The bytes of a chunk's two halves, and the f16 of a block.
    let bytes_of = |r: usize, g: usize| {
        let (b, i) = (block(r, g * CHUNK), g * CHUNK % VALUES / HALF);
        u16::from_le_bytes([b[192 + i] ^ 0x80, b[193 + i] ^ 0x80])
    };
    let wide = |r: usize, w: usize| f32_to_f16(half(block(r, w * VALUES), 208));
    let row = |r: usize, out: &mut [u8]| {
        for (i, values) in out.chunks_exact_mut(VALUES).enumerate() {
            let b = block(r, i * VALUES);
            for (c, v) in values.iter_mut().enumerate() {
                // Of each 128 values, four runs of 32: low bits from two
                // rows of bytes, a nibble each; high bits two a byte.
                let (side, run, l) = (c / 128, c % 128 / 32, c % 32);
                let low = (b[64 * side + 32 * (run % 2) + l] >> (4 * (run / 2))) & 15;
                let high = (b[128 + 32 * side + l] >> (2 * run)) & 3;
                *v = low | (high << 4);
            }
        }
    };
    Some(assemble(
        PackedCode::K6,
        (m.rows, m.cols),
        CHUNK,
        row,
        bytes_of,
        wide,
    ))
}

/// `scale` and `bias` give the two tables' 16 bits for an output and entry.
/// Lays the parts out, a tile a task over the machine's cores: an 8B
/// model has 8 billion codes to place.
fn assemble(
    code: PackedCode,
    (rows, cols): (usize, usize),
    group: usize,
    row: impl Fn(usize, &mut [u8]) + Sync,
    scale: impl Fn(usize, usize) -> u16 + Sync,
    bias: impl Fn(usize, usize) -> u16 + Sync,
) -> (PackedLayout, Vec<u8>) {
    let tiles = rows.div_ceil(TILE);
    // A code's nibble (or byte), then the bits it has past that.
    let (low, high) = match code.bits() {
        bits @ (5 | 6) => (4, bits - 4),
        bits => (bits, 0),
    };
    let half_bytes = TILE * HALF * low / 8;
    let chunk_bytes = 2 * half_bytes + TILE * CHUNK * high / 8;
    let tile_bytes = cols / CHUNK * chunk_bytes;
    let groups = cols.div_ceil(group);
    // The table of `bias` has an entry a group too, or `wide` of them each 256
    // inputs, an output's in 8 lots of 16 bytes one after another.
    let table = tiles * groups * TILE * 2;
    let entries = match code.wide() {
        Some(wide) => cols / 256 * wide,
        None => groups,
    };
    let scales_at = tiles * tile_bytes;
    let bias_at = code.has_bias().then_some(scales_at + table);
    let size = if code.zeros() { 1 } else { 2 };
    let end = bias_at.map_or(scales_at + table, |at| at + tiles * entries * TILE * size);
    let mut bytes = vec![0u8; end];

    let mut places = [[(0usize, 0usize); HALF]; TILE];
    for (n, of_n) in places.iter_mut().enumerate() {
        for (k, p) in of_n.iter_mut().enumerate() {
            *p = place(low, n, k);
        }
    }
    let mask = if low == 4 { 15 } else { 255 };
    let (codes, tables) = bytes.split_at_mut(scales_at);
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = tiles.div_ceil(workers).max(1);
    std::thread::scope(|s| {
        for (w, part) in codes.chunks_mut(share * tile_bytes).enumerate() {
            let (row, places) = (&row, &places);
            s.spawn(move || {
                let mut values = vec![0u8; cols];
                for (t, tile) in part.chunks_exact_mut(tile_bytes).enumerate() {
                    for (n, of_n) in places.iter().enumerate() {
                        let r = (w * share + t) * TILE + n;
                        if r >= rows {
                            break;
                        }
                        row(r, &mut values);
                        for (chunk, v) in tile
                            .chunks_exact_mut(chunk_bytes)
                            .zip(values.chunks_exact(CHUNK))
                        {
                            for (h, v) in v.chunks_exact(HALF).enumerate() {
                                let half = &mut chunk[h * half_bytes..];
                                for (&(byte, bit), &q) in of_n.iter().zip(v) {
                                    half[byte] |= (q & mask) << bit;
                                }
                                if high == 0 {
                                    continue;
                                }
                                let past = &mut chunk[2 * half_bytes..];
                                for (k, &q) in v.iter().enumerate() {
                                    let (byte, bit) = place_high(high, h, n, k);
                                    past[byte] |= (q >> 4) << bit;
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    let mut fill =
        |from: usize, groups: usize, size: usize, value: &dyn Fn(usize, usize) -> u16| {
            for r in 0..rows {
                let n = r % TILE;
                for g in 0..groups {
                    let at = ((r / TILE * groups + g) * 8 + n % 8) * 8 + n / 8;
                    tables[from + size * at..][..size]
                        .copy_from_slice(&value(r, g).to_le_bytes()[..size]);
                }
            }
        };
    fill(0, groups, 2, &scale);
    if code.has_bias() {
        fill(table, entries, size, &bias);
    }
    let layout = PackedLayout {
        code,
        rows,
        cols,
        group,
        scales_at,
        bias_at,
    };
    (layout, bytes)
}
