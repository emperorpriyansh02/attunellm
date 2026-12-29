//! The packed layout, read back on the host the way the kernel's lanes read
//! it: no GPU and no `cuda` feature needed.

#[path = "../src/packed.rs"]
#[allow(dead_code)] // the crate uses the rest
mod packed;

use attunellm_core::{NumberFormat, QuantCode, QuantMatrix, f16_to_f32, f32_to_f16, iq_value};
use packed::{CHUNK, PackedCode, PackedLayout, TILE, pack, pack_f16};

struct Noise(u64);
impl Noise {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 20
    }
}

fn random(
    code: QuantCode,
    rows: usize,
    cols: usize,
    group: usize,
    block_rows: usize,
) -> QuantMatrix {
    let mut n = Noise(0x9E37_79B9 + rows as u64 * 31 + cols as u64);
    let mut m = QuantMatrix {
        code,
        rows,
        cols,
        group,
        block_rows,
        codes: (0..code.code_bytes(rows * cols).unwrap())
            .map(|_| {
                let b = n.next() as u8;
                // fp8 without its two NaN codes.
                if code == QuantCode::F8E4M3 && b & 0x7F == 0x7F {
                    b ^ 1
                } else {
                    b
                }
            })
            .collect(),
        scales: Vec::new(),
        zeros: Vec::new(),
        mins: Vec::new(),
    };
    m.scales = (0..m.blocks())
        .map(|_| f16_to_f32(f32_to_f16((n.next() % 1000 + 1) as f32 * 1e-5)))
        .collect();
    if code.has_zeros() {
        let top = if code == QuantCode::U4 { 16 } else { 256 };
        m.zeros = (0..m.blocks()).map(|_| (n.next() % top) as u8).collect();
    }
    if code == QuantCode::U8Min {
        m.mins = m.scales.iter().map(|s| -100.0 * s).collect();
    }
    m.validate().unwrap();
    m
}

fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// Every weight as a warp would hold it: lane by lane, its loads, the two
/// f16 of each register, and the `mma.m16n8k16` operand they are.
fn as_the_lanes_read_it(l: &PackedLayout, bytes: &[u8]) -> Vec<f32> {
    let mut w = vec![f32::NAN; l.rows.div_ceil(TILE) * TILE * l.cols];
    let groups = l.cols.div_ceil(l.group);
    // Loads of a half's nibbles or bytes, and the bits a code has past them.
    let (loads, past) = match l.code.bits() {
        bits @ (5 | 6) => (1, bits - 4),
        bits => (bits / 4, 0),
    };
    let chunk_bytes = 1024 * loads + 256 * past;
    for tile in 0..l.rows.div_ceil(TILE) {
        for chunk in 0..l.cols / CHUNK {
            for h in 0..2 {
                for lane in 0..32 {
                    let start = (tile * (l.cols / CHUNK) + chunk) * chunk_bytes;
                    let base = start + h * 512 * loads;
                    let g = chunk * CHUNK / l.group;
                    let table = ((tile * groups + g) * 8 + lane / 4) * 16;
                    for sub in 0..8 {
                        let mut scale = half(bytes, l.scales_at + table + 2 * sub);
                        let mut bias = l.bias_at.map(|at| {
                            // K formats have fewer: past them, not read here.
                            let at = at + table + 2 * sub;
                            if at + 2 <= bytes.len() {
                                half(bytes, at)
                            } else {
                                0.0
                            }
                        });
                        // Their scales and mins: a byte times an f16 of 256 inputs.
                        let k = |which: usize, lots: usize, less: f32| {
                            let two = &bytes[l.scales_at + table + 2 * sub..];
                            let lot = (tile * (groups / 8) + chunk / 8) * lots + which % lots;
                            let at = l.bias_at.unwrap() + (lot * 8 + lane / 4) * 16 + 2 * sub;
                            (f32::from(two[which]) - less) * half(bytes, at)
                        };
                        match l.code {
                            PackedCode::K4 | PackedCode::K5 => {
                                (scale, bias) = (k(0, 2, 0.0), Some(k(1, 2, 0.0)));
                            }
                            PackedCode::K6 => scale = k(h, 1, 128.0),
                            PackedCode::F4 => {
                                let two = &bytes[l.scales_at + table + 2 * sub..];
                                let lot = tile * (groups / 8) + chunk / 8;
                                let at = l.bias_at.unwrap() + (lot * 8 + lane / 4) * 16 + 2 * sub;
                                scale = f16_to_f32(u16::from(two[h]) << 7) * half(bytes, at);
                            }
                            _ => {}
                        }
                        // Q3_K and others: the second half's scale in the bias table.
                        let scale = match l.code {
                            PackedCode::U4Halves | PackedCode::F4Halves | PackedCode::Iq2
                                if h == 1 =>
                            {
                                bias.unwrap()
                            }
                            _ => scale,
                        };
                        for register in 0..2 {
                            for second in 0..2 {
                                let word = |i: usize| {
                                    let at = base + 512 * (i / 4) + 16 * lane + 4 * (i % 4);
                                    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
                                };
                                let q = if loads == 1 {
                                    let pair = word(sub / 2) >> (4 * (2 * (sub % 2) + register));
                                    // Its other bits: 8 bytes a lane for each,
                                    // pair by pair, a half after another.
                                    let p = 2 * sub + register;
                                    let (w, bit) = match past {
                                        2 => (2 * h + p / 8, 2 * (p % 8)),
                                        _ => (h, p),
                                    };
                                    let at = start + 1024 + 8 * past * lane + 4 * w;
                                    let high = match past {
                                        0 => 0,
                                        _ => u32::from_le_bytes(
                                            bytes[at..at + 4].try_into().unwrap(),
                                        ),
                                    };
                                    let high = (high >> (bit + 16 * second)) & ((1 << past) - 1);
                                    ((pair >> (16 * second)) & 15) | (high << 4)
                                } else {
                                    (word(sub) >> (8 * register + 16 * second)) & 255
                                } as f32;
                                let v = match l.code {
                                    PackedCode::U4 | PackedCode::U8 => {
                                        (q - f32::from(bytes[l.bias_at.unwrap() + table / 2 + sub]))
                                            * scale
                                    }
                                    PackedCode::I8 => (q - 128.0) * scale,
                                    PackedCode::K6 => (q - 32.0) * scale,
                                    PackedCode::F8 => {
                                        let b = q as u16;
                                        f16_to_f32((b & 0x80) << 8 | (b & 0x7F) << 7) * scale
                                    }
                                    PackedCode::U4Min
                                    | PackedCode::U5Min
                                    | PackedCode::U8Min
                                    | PackedCode::K4
                                    | PackedCode::K5 => q * scale + bias.unwrap(),
                                    PackedCode::U4Halves => (q - 4.0) * scale,
                                    PackedCode::U4Eight => (q - 8.0) * scale,
                                    PackedCode::F4 | PackedCode::F4Halves => {
                                        let b = q as u16;
                                        f16_to_f32((b & 8) << 12 | (b & 7) << 9) * scale
                                    }
                                    PackedCode::Iq4 => {
                                        iq_value(NumberFormat::IQ4_XS, q as u8) * scale
                                    }
                                    PackedCode::Iq3 => {
                                        iq_value(NumberFormat::IQ3_XXS, q as u8) * scale
                                    }
                                    PackedCode::Iq2 => {
                                        iq_value(NumberFormat::IQ2_S, q as u8) * scale
                                    }
                                    PackedCode::F16 => unreachable!(),
                                };
                                // The operand: output lane / 4, inputs 2(lane % 4), +1, +8, +9.
                                let n = tile * TILE + 8 * sub + lane / 4;
                                let k =
                                    chunk * CHUNK + 16 * h + 2 * (lane % 4) + second + 8 * register;
                                assert!(w[n * l.cols + k].is_nan(), "{n}, {k} twice");
                                w[n * l.cols + k] = v;
                            }
                        }
                    }
                }
            }
        }
    }
    w
}

fn check(what: &str, m: &QuantMatrix, relative: f32) {
    let (layout, bytes) = pack(m).unwrap_or_else(|| panic!("{what}: not packed"));
    assert_eq!(bytes.len() % 16, 0, "{what}");
    let got = as_the_lanes_read_it(&layout, &bytes);
    let want = m.dequantize();
    let largest = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= relative * largest,
            "{what} {i}: {g} not {w}"
        );
    }
    assert!(
        got[want.len()..].iter().all(|v| *v == 0.0),
        "{what}: padding"
    );
}

#[test]
fn every_code_reads_back_as_its_values() {
    for code in [
        QuantCode::U4,
        QuantCode::U8,
        QuantCode::U8Min,
        QuantCode::I8,
        QuantCode::F8E4M3,
    ] {
        // f16 holds these scales exactly; fp8's, of any f32, to 2^-11.
        let off = if matches!(code, QuantCode::F8E4M3 | QuantCode::U8Min) {
            5e-4
        } else {
            1e-6
        };
        for (rows, cols, group, block_rows) in [
            (64, 128, 128, 1),
            (130, 256, 64, 1),
            (1, 32, 32, 1),
            (200, 384, 128, 128), // tiled blocks, partial below
            (96, 160, 160, 96),   // one scale for the whole matrix
            (65, 96, 1 << 20, 4096),
            (65, 64, 128, 1), // a group is whole outputs
        ] {
            let mut m = random(code, rows, cols, group, block_rows);
            let what = format!("{} {rows}x{cols} by {group}", code.name());
            check(&what, &m, off);
            if code == QuantCode::U4 {
                assert_eq!(pack(&m).unwrap().0.code, PackedCode::U4);
                m.zeros.fill(8);
                assert_eq!(pack(&m).unwrap().0.code, PackedCode::U4Eight);
                check(&format!("{what}, zeros of 8"), &m, off);
            }
        }
    }
}

#[test]
fn nvfp4_reads_back_as_its_values() {
    for (rows, cols, group) in [(64, 128, 16), (130, 96, 16), (1, 32, 32), (70, 256, 256)] {
        let m = random(QuantCode::F4E2M1, rows, cols, group, 1);
        assert_eq!(pack(&m).unwrap().0.code, PackedCode::F4Halves);
        check(&format!("nvfp4 {rows}x{cols} by {group}"), &m, 5e-4);
    }
    // As a file has it: fp8 scales times one number for the matrix, and a
    // stack of two matrices with numbers of their own.
    let mut m = random(QuantCode::F4E2M1, 100, 512, 16, 1);
    for (i, s) in m.scales.iter_mut().enumerate() {
        let of = if i < 40 * 32 { 1.9e-4 } else { 0.0317 / 448.0 };
        *s = attunellm_core::f8e4m3_to_f32((i * 37 % 127) as u8) * of;
    }
    m.scales[..32].fill(0.0); // an output that is nothing
    assert_eq!(pack(&m).unwrap().0.code, PackedCode::F4);
    check("nvfp4 with fp8 scales", &m, 1e-3);
    // A scale the kernel's f16 cannot hold 2^14 times over.
    let mut m = random(QuantCode::F4E2M1, 1, 32, 16, 1);
    m.scales[0] = 4.0;
    assert!(pack(&m).is_none());
}

#[test]
fn f16_weights_read_back_as_they_are() {
    for (rows, cols) in [
        (1, 32),
        (64, 64),
        (65, 96),
        (1300, 128),
        (200, 4096),
        (2118, 160),
    ] {
        let mut n = Noise(5 + rows as u64);
        let w: Vec<f32> = (0..rows * cols)
            .map(|_| f16_to_f32(f32_to_f16((n.next() % 2001) as f32 * 1e-3 - 1.0)))
            .collect();
        let (layout, halves) = pack_f16(&w, cols).unwrap();
        assert_eq!((layout.rows, layout.cols), (rows, cols));
        assert_eq!(halves.len(), rows.next_multiple_of(TILE) * cols);
        let got: Vec<f32> = halves.iter().map(|&h| f16_to_f32(h)).collect();
        assert_eq!(got[..w.len()], w[..], "{rows}x{cols}");
        assert!(got[w.len()..].iter().all(|v| *v == 0.0), "{rows}x{cols}");
    }
    // Inputs not whole chunks, values not whole rows, and nothing.
    assert!(pack_f16(&[0.0; 80], 40).is_none());
    assert!(pack_f16(&[0.0; 80], 32).is_none());
    assert!(pack_f16(&[], 32).is_none());
}

/// Every GGUF block format but Q2_K, whose sub-blocks have two scales and
/// two mins a chunk; Q8_0 and Q4_0 are packed as the int8 and uint4 they are.
#[test]
fn gguf_blocks_read_back_as_their_values() {
    // A block's values, bytes, and where its f16 scales and mins are.
    let formats: [(NumberFormat, usize, usize, &[usize]); 17] = [
        (NumberFormat::Q4_0, 32, 18, &[0]),
        (NumberFormat::Q4_1, 32, 20, &[0, 2]),
        (NumberFormat::Q5_0, 32, 22, &[0]),
        (NumberFormat::Q5_1, 32, 24, &[0, 2]),
        (NumberFormat::Q8_0, 32, 34, &[0]),
        (NumberFormat::Q3_K, 256, 110, &[108]),
        (NumberFormat::Q4_K, 256, 144, &[0, 2]),
        (NumberFormat::Q5_K, 256, 176, &[0, 2]),
        (NumberFormat::Q6_K, 256, 210, &[208]),
        (NumberFormat::Nvfp4, 64, 36, &[]),
        (NumberFormat::IQ4_NL, 32, 18, &[0]),
        (NumberFormat::IQ4_XS, 256, 136, &[0]),
        (NumberFormat::IQ3_XXS, 256, 98, &[0]),
        (NumberFormat::IQ3_S, 256, 110, &[0]),
        (NumberFormat::IQ2_XXS, 256, 66, &[0]),
        (NumberFormat::IQ2_XS, 256, 74, &[0]),
        (NumberFormat::IQ2_S, 256, 82, &[0]),
    ];
    let (rows, cols) = (70, 512);
    for (format, values, size, halves) in formats {
        let mut n = Noise(77);
        let mut codes: Vec<u8> = (0..rows * cols / values * size)
            .map(|_| n.next() as u8)
            .collect();
        for block in codes.chunks_exact_mut(size) {
            if format == NumberFormat::Nvfp4 {
                // Scales of less than 1.
                block[..4].iter_mut().for_each(|d| *d %= 0x38);
            }
            for &at in halves {
                let d = f32_to_f16((n.next() % 1000) as f32 * 1e-6);
                block[at..at + 2].copy_from_slice(&d.to_le_bytes());
            }
        }
        let m = QuantMatrix::block_format(format, rows, cols, codes);
        let m = m.as_scaled().unwrap_or(m);
        check(&format!("{format:?}"), &m, 1e-3);
        if format == NumberFormat::Nvfp4 {
            assert_eq!(pack(&m).unwrap().0.code, PackedCode::F4);
        }
    }
}

#[test]
fn shapes_the_kernel_cannot_read_are_left_as_they_are() {
    for (rows, cols, group, block_rows) in [
        (64, 200, 128, 128), // inputs not whole chunks
        (64, 160, 128, 1),   // groups running on into the next output
        (64, 96, 128, 1),    // the same, an output shorter than a group
        (64, 64, 16, 1),     // scales finer than a chunk
    ] {
        assert!(pack(&random(QuantCode::U4, rows, cols, group, block_rows)).is_none());
    }
    let q2 = NumberFormat::Q2_K;
    assert!(pack(&QuantMatrix::block_format(q2, 1, 256, vec![0; 84])).is_none());
}
