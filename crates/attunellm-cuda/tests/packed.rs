//! The packed layout, read back on the host the way the kernel's lanes read
//! it: no GPU and no `cuda` feature needed.

#[path = "../src/packed.rs"]
#[allow(dead_code)] // the crate uses the rest
mod packed;

use attunellm_core::{NumberFormat, QuantCode, QuantMatrix, f16_to_f32, f32_to_f16};
use packed::{CHUNK, PackedCode, PackedLayout, TILE, pack};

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
    };
    m.scales = (0..m.blocks())
        .map(|_| f16_to_f32(f32_to_f16((n.next() % 1000 + 1) as f32 * 1e-5)))
        .collect();
    if code.has_zeros() {
        let top = if code == QuantCode::U4 { 16 } else { 256 };
        m.zeros = (0..m.blocks()).map(|_| (n.next() % top) as u8).collect();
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
    let loads = l.code.bits() / 4;
    for tile in 0..l.rows.div_ceil(TILE) {
        for chunk in 0..l.cols / CHUNK {
            for h in 0..2 {
                for lane in 0..32 {
                    let base = ((tile * (l.cols / CHUNK) + chunk) * 2 + h) * 512 * loads;
                    let g = chunk * CHUNK / l.group;
                    let table = ((tile * groups + g) * 8 + lane / 4) * 16;
                    for sub in 0..8 {
                        let scale = half(bytes, l.scales_at + table + 2 * sub);
                        let bias = l.bias_at.map(|at| half(bytes, at + table + 2 * sub));
                        // Q6_K: the second half's scale in the bias table.
                        let scale = match l.code {
                            PackedCode::I8Halves if h == 1 => bias.unwrap(),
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
                                    (pair >> (16 * second)) & 15
                                } else {
                                    (word(sub) >> (8 * register + 16 * second)) & 255
                                } as f32;
                                let v = match l.code {
                                    PackedCode::U4 | PackedCode::U8 => {
                                        (1024.0 + q - bias.unwrap()) * scale
                                    }
                                    PackedCode::I8 | PackedCode::I8Halves => (q - 128.0) * scale,
                                    PackedCode::F8 => {
                                        let b = q as u16;
                                        f16_to_f32((b & 0x80) << 8 | (b & 0x7F) << 7) * scale
                                    }
                                    PackedCode::U4Min => q * scale + bias.unwrap(),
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
        QuantCode::I8,
        QuantCode::F8E4M3,
    ] {
        // f16 holds these scales exactly; fp8's, of any f32, to 2^-11.
        let off = if code == QuantCode::F8E4M3 {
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
        ] {
            let m = random(code, rows, cols, group, block_rows);
            check(
                &format!("{} {rows}x{cols} by {group}", code.name()),
                &m,
                off,
            );
        }
    }
}

#[test]
fn q4_k_blocks_read_back_as_their_values() {
    let format = NumberFormat::Q4_K;
    let (rows, cols) = (70, 512);
    let mut n = Noise(77);
    let mut codes: Vec<u8> = (0..rows * cols / 256 * 144)
        .map(|_| n.next() as u8)
        .collect();
    for block in codes.chunks_exact_mut(144) {
        for at in [0, 2] {
            let d = f32_to_f16((n.next() % 1000) as f32 * 1e-6);
            block[at..at + 2].copy_from_slice(&d.to_le_bytes());
        }
    }
    check(
        "Q4_K",
        &QuantMatrix::block_format(format, rows, cols, codes),
        1e-3,
    );
}

#[test]
fn q6_k_blocks_read_back_as_their_values() {
    let format = NumberFormat::Q6_K;
    let (rows, cols) = (70, 512);
    let mut n = Noise(78);
    let mut codes: Vec<u8> = (0..rows * cols / 256 * 210)
        .map(|_| n.next() as u8)
        .collect();
    for block in codes.chunks_exact_mut(210) {
        let d = f32_to_f16((n.next() % 1000) as f32 * 1e-6);
        block[208..].copy_from_slice(&d.to_le_bytes());
    }
    check(
        "Q6_K",
        &QuantMatrix::block_format(format, rows, cols, codes),
        1e-3,
    );
}

#[test]
fn shapes_the_kernel_cannot_read_are_left_as_they_are() {
    for (rows, cols, group, block_rows) in [
        (64, 200, 128, 128), // inputs not whole chunks
        (64, 160, 128, 1),   // groups running on into the next output
        (64, 64, 16, 1),     // scales finer than a chunk
    ] {
        assert!(pack(&random(QuantCode::U4, rows, cols, group, block_rows)).is_none());
    }
    let q5 = NumberFormat::Q5_K;
    assert!(pack(&QuantMatrix::block_format(q5, 1, 256, vec![0; 176])).is_none());
}
