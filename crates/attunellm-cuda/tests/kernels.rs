//! Every CUDA kernel against the CPU reference kernel, on sizes that do not
//! divide evenly into warps and blocks (the usual place for GPU bugs), for
//! one row and for a batch of rows.
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

use attunellm_core::{
    AttentionKernel, Backend, BackendError, DeviceBuffer, DeviceIndices, Dtype, HeadMatmul,
    HostIndices, LatentPlace, NumberFormat, PagedAttention, QkvLayout, QkvPrep, QuantCode,
    QuantMatrix, RopeAxes, ScoreRules, attention_tiles, round_to_f16,
};
use attunellm_cpu::CpuBackend;
use attunellm_cuda::{CudaBackend, CudaBuffer, CudaIndices};

/// Values in [-1, 1) from a fixed seed, so every run sees the same data.
fn data(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn gpu() -> CudaBackend {
    CudaBackend::new().expect("a CUDA GPU")
}

fn up(g: &CudaBackend, v: &[f32]) -> CudaBuffer {
    g.upload(v).unwrap()
}

fn down(g: &CudaBackend, b: &CudaBuffer, n: usize) -> Vec<f32> {
    let mut out = vec![0.0; n];
    g.download(b, &mut out).unwrap();
    out
}

/// The same index values on both backends.
fn indices(g: &CudaBackend, values: &[u32], limit: u32) -> (CudaIndices, HostIndices) {
    let mut on_gpu = g.alloc_indices(values.len()).unwrap();
    g.write_indices(values, limit, &mut on_gpu).unwrap();
    let mut on_cpu = CpuBackend.alloc_indices(values.len()).unwrap();
    CpuBackend
        .write_indices(values, limit, &mut on_cpu)
        .unwrap();
    (on_gpu, on_cpu)
}

/// The GPU adds in a different order than the CPU, so results differ in the
/// last bits. Relative to the size of the value, with a floor for tiny values.
/// The largest difference relative to the largest magnitude in `cpu`: for
/// the paths that round weights and activations to f16 (the tensor cores),
/// whose error scales with the row, not with each output.
fn assert_scaled(what: &str, gpu: &[f32], cpu: &[f32], tolerance: f32) {
    assert_eq!(gpu.len(), cpu.len(), "{what}: length");
    let scale = cpu.iter().fold(1.0f32, |m, c| m.max(c.abs()));
    let worst = gpu
        .iter()
        .zip(cpu)
        .map(|(g, c)| (g - c).abs())
        .fold(0.0, f32::max)
        / scale;
    println!("{what}: largest difference {worst:.2e} of the largest value");
    assert!(worst <= tolerance, "{what}: {worst} > {tolerance}");
}

fn assert_close(what: &str, gpu: &[f32], cpu: &[f32], tolerance: f32) {
    assert_eq!(gpu.len(), cpu.len(), "{what}: length");
    let worst = gpu
        .iter()
        .zip(cpu)
        .map(|(g, c)| (g - c).abs() / c.abs().max(1.0))
        .fold(0.0, f32::max);
    println!("{what}: largest relative difference {worst:.2e}");
    assert!(worst <= tolerance, "{what}: {worst} > {tolerance}");
}

/// On a T4 the largest difference seen in slice 4 was 9.6e-6 (matvec, 1,536
/// products per row); 1e-4 leaves a tenfold margin while still catching any
/// real bug, which shows up as differences near 1.
const TOL: f32 = 1e-4;

#[test]
#[ignore = "needs a CUDA GPU"]
fn memory_and_indices_round_trip() {
    let g = gpu();
    println!("{}", g.name());
    assert_eq!(down(&g, &g.alloc(1000).unwrap(), 1000), vec![0.0; 1000]);
    let v = data(1000, 1);
    assert_eq!(down(&g, &up(&g, &v), 1000), v);
    assert_eq!(down(&g, &up(&g, &v), 10), v[..10]); // the first values only
    let mut dst = g.alloc(10).unwrap();
    g.copy(&up(&g, &v), 5, &mut dst, 3, 4).unwrap();
    assert_eq!(down(&g, &dst, 10)[3..7], v[5..9]);

    let (ids, _) = indices(&g, &[7, 0, 3], 8);
    assert_eq!((ids.capacity(), ids.count(), ids.limit()), (3, 3, 8));
    let mut back = [0; 3];
    g.read_indices(&ids, &mut back).unwrap();
    assert_eq!(back, [7, 0, 3]);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn element_wise_kernels_match_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    for n in [1, 255, 256, 257, 10_000] {
        let (a, b) = (data(n + 5, 2), data(n + 5, 3)); // only the first n are used
        let mut out = g.alloc(n + 5).unwrap();
        g.silu_mul(&up(&g, &a), &up(&g, &b), n, &mut out).unwrap();
        let mut expected = vec![0.0; n + 5];
        c.silu_mul(&a, &b, n, &mut expected).unwrap();
        let what = format!("silu_mul n={n}");
        assert_close(&what, &down(&g, &out, n + 5), &expected, TOL);

        let mut x = up(&g, &a);
        g.add_in_place(&mut x, &up(&g, &b), n).unwrap();
        let mut expected = a.clone();
        c.add_in_place(&mut expected, &b, n).unwrap();
        let what = format!("add n={n}");
        assert_close(&what, &down(&g, &x, n + 5), &expected, TOL);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn gather_rows_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    for (vocab, d, ids) in [(3, 1, vec![2]), (97, 576, vec![96, 0, 5, 5, 40])] {
        let table = data(vocab * d, 4);
        let (gi, ci) = indices(&g, &ids, vocab as u32);
        let mut out = g.alloc(ids.len() * d).unwrap();
        g.gather_rows(&up(&g, &table), d, &gi, &mut out).unwrap();
        let mut expected = vec![0.0; ids.len() * d];
        c.gather_rows(&table, d, &ci, &mut expected).unwrap();
        let what = format!("gather {} rows of {d}", ids.len());
        assert_close(&what, &down(&g, &out, ids.len() * d), &expected, 0.0);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn rms_norm_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    for (rows, n) in [(1, 1), (1, 31), (3, 576), (7, 2049)] {
        let (x, w) = (data(rows * n, 4), data(n, 5));
        let mut out = g.alloc(rows * n).unwrap();
        g.rms_norm(&up(&g, &x), &up(&g, &w), 1e-5, rows, &mut out)
            .unwrap();
        let mut expected = vec![0.0; rows * n];
        c.rms_norm(&x, &w, 1e-5, rows, &mut expected).unwrap();
        let what = format!("rms_norm {rows}x{n}");
        assert_close(&what, &down(&g, &out, rows * n), &expected, TOL);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn matmul_matches_the_cpu_for_one_row_and_many() {
    let (g, c) = (gpu(), CpuBackend);
    // One row runs our matvec kernel; more rows run cuBLAS.
    for rows in [1, 2, 5, 64] {
        for (outs, cols) in [(1, 1), (3, 33), (576, 576), (1536, 576), (577, 1536)] {
            let (w, x) = (data(outs * cols, 6), data(rows * cols, 7));
            let mut out = g.alloc(rows * outs).unwrap();
            g.matmul(&up(&g, &w), &up(&g, &x), rows, cols, &mut out)
                .unwrap();
            let mut expected = vec![0.0; rows * outs];
            c.matmul(&w, &x, rows, cols, &mut expected).unwrap();
            let what = format!("matmul {rows} rows, {outs}x{cols}");
            assert_close(&what, &down(&g, &out, rows * outs), &expected, TOL);
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn rope_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    for (heads, dim, positions) in [
        (1, 2, vec![1]),
        (4, 8, vec![100]),
        (9, 64, vec![0, 7, 2047]),
        (3, 64, vec![5, 5, 0, 1, 900]),
    ] {
        let n = positions.len() * heads * dim;
        let x = data(n, 8);
        let (gp, cp) = indices(&g, &positions, 4096);
        let mut on_gpu = up(&g, &x);
        g.rope(&mut on_gpu, heads, dim, &gp, 100_000.0).unwrap();
        let mut expected = x.clone();
        c.rope(&mut expected, heads, dim, &cp, 100_000.0).unwrap();
        let what = format!("rope {heads}x{dim} at {positions:?}");
        assert_close(&what, &down(&g, &on_gpu, n), &expected, TOL);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn rope_by_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    for (heads, dim, rows) in [(1, 2, 1), (4, 8, 3), (16, 64, 300), (16, 104, 37)] {
        let n = rows * heads * dim;
        let (x, angles) = (data(n, 8), data(rows * dim / 2, 9));
        let angles: Vec<f32> = angles.iter().map(|a| a * 90.0).collect();
        let mut on_gpu = up(&g, &x);
        let turns = up(&g, &angles);
        g.rope_by(&mut on_gpu, heads, dim, rows, &turns).unwrap();
        let mut expected = x.clone();
        c.rope_by(&mut expected, heads, dim, rows, &angles).unwrap();
        let what = format!("rope_by, {rows} rows of {heads}x{dim}");
        assert_close(&what, &down(&g, &on_gpu, n), &expected, TOL);
        assert!(
            g.rope_by(&mut on_gpu, heads, dim, rows + 1, &turns)
                .is_err()
        );
    }
}

/// Mistral Small 4's shapes, the tiny one's, and some that fill no tile.
#[test]
#[ignore = "needs a CUDA GPU"]
fn latent_attention_s_products_match_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    let m = |heads, skip, keep, ins, outs, row| HeadMatmul {
        heads,
        skip,
        keep,
        ins,
        outs,
        row,
    };
    for m in [
        m(32, 64, true, 64, 256, 34 * 320),
        m(32, 64, false, 256, 128, 32 * 128),
        m(4, 16, true, 16, 48, 6 * 64),
        m(3, 2, true, 5, 300, 910),
    ] {
        for rows in [1, 15, 16, 70] {
            let [from, _] = m.each();
            let w = data(m.heads * m.ins * m.outs, 31);
            let (x, before) = (data(rows * m.heads * from, 32), data(rows * m.row, 33));
            let mut on_gpu = up(&g, &before);
            g.matmul_heads(&up(&g, &w), &up(&g, &x), rows, &m, &mut on_gpu)
                .unwrap();
            let mut expected = before.clone();
            c.matmul_heads(&w, &x, rows, &m, &mut expected).unwrap();
            let what = format!("matmul_heads, {rows} rows, {m:?}");
            assert_close(&what, &down(&g, &on_gpu, before.len()), &expected, 1e-4);
        }
    }
    for (turned, latent, at, times, row) in [
        (64, 256, 10_240, 2, 10_880),
        (16, 48, 256, 2, 384),
        (0, 5, 1, 3, 20),
    ] {
        let p = LatentPlace {
            turned,
            latent,
            at,
            times,
            row,
        };
        let rows = 37;
        let (x, w) = (data(rows * (turned + latent), 34), data(latent, 35));
        let before = data(rows * row, 36);
        let mut on_gpu = up(&g, &before);
        g.norm_latents(&up(&g, &x), &up(&g, &w), 1e-6, rows, &p, &mut on_gpu)
            .unwrap();
        let mut expected = before.clone();
        c.norm_latents(&x, &w, 1e-6, rows, &p, &mut expected)
            .unwrap();
        let what = format!("norm_latents, {p:?}");
        assert_close(&what, &down(&g, &on_gpu, before.len()), &expected, 1e-5);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn write_kv_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    let (kv_dim, slots) = (192, vec![9, 0, 4]);
    let (k, v) = (data(3 * kv_dim, 12), data(3 * kv_dim, 13));
    let cache = 10 * kv_dim;
    let (gs, cs) = indices(&g, &slots, 10);
    let (mut gk, mut gv) = (g.alloc(cache).unwrap(), g.alloc(cache).unwrap());
    g.write_kv(
        &up(&g, &k),
        &up(&g, &v),
        kv_dim,
        &gs,
        &mut gk,
        &mut gv,
        Dtype::F32,
    )
    .unwrap();
    let (mut ck, mut cv) = (vec![0.0; cache], vec![0.0; cache]);
    c.write_kv(&k, &v, kv_dim, &cs, &mut ck, &mut cv, Dtype::F32)
        .unwrap();
    // A half cache takes the same rows only when told it is half.
    let (mut hk, mut hv) = (
        g.alloc_as(cache, Dtype::F16).unwrap(),
        g.alloc_as(cache, Dtype::F16).unwrap(),
    );
    let (gk2, gv2) = (up(&g, &k), up(&g, &v));
    assert!(
        g.write_kv(&gk2, &gv2, kv_dim, &gs, &mut hk, &mut hv, Dtype::F32)
            .is_err()
    );
    g.write_kv(&gk2, &gv2, kv_dim, &gs, &mut hk, &mut hv, Dtype::F16)
        .unwrap();
    assert!(g.download(&hk, &mut vec![0.0; cache]).is_err()); // not f32
    assert_close("write_kv keys", &down(&g, &gk, cache), &ck, 0.0);
    assert_close("write_kv values", &down(&g, &gv, cache), &cv, 0.0);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn every_attention_kernel_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    // (heads, KV heads, head_dim, page_size, chunks as (first position, tokens)).
    // Each chunk is its own sequence: a decode row is a chunk of 1 token.
    // Every shape runs with no window and with sliding windows of 7 and 100
    // positions (Mistral's), which cut most of these rows.
    type Shape = (usize, usize, usize, usize, Vec<(usize, usize)>);
    let shapes: Vec<Shape> = vec![
        (1, 1, 2, 1, vec![(0, 1)]),
        (4, 2, 8, 4, vec![(2, 1), (0, 9)]),
        (9, 3, 64, 16, vec![(0, 1), (299, 1), (0, 40), (10, 7)]),
        (9, 3, 64, 16, vec![(2047, 1)]),
        (8, 8, 32, 16, vec![(100, 20), (0, 3)]),
        (16, 2, 128, 16, vec![(500, 33), (700, 1)]),
    ];
    for (n_heads, n_kv_heads, head_dim, page_size, chunks) in shapes {
        let longest = chunks.iter().map(|&(p, n)| p + n).max().unwrap();
        let max_pages = longest.div_ceil(page_size);
        let pages = chunks.len() * max_pages + 3;
        // Sequence s gets pages from the end of the pool, interleaved.
        let seq_pages = |s: usize| -> Vec<u32> {
            (0..max_pages)
                .map(|i| (pages - 1 - (i * chunks.len() + s)) as u32)
                .collect()
        };
        let (mut table, mut lens, mut chunk_rows) = (Vec::new(), Vec::new(), Vec::new());
        for (s, &(first, n)) in chunks.iter().enumerate() {
            for pos in first..first + n {
                table.extend(seq_pages(s));
                lens.push(pos as u32 + 1);
            }
            chunk_rows.push(n);
        }
        let rows = lens.len();
        let mut p = PagedAttention {
            n_heads,
            n_kv_heads,
            head_dim,
            page_size,
            max_pages,
            kernel: AttentionKernel::Reference,
            kv_dtype: Dtype::F32,
            rules: Default::default(),
        };
        let q_len = rows * n_heads * head_dim;
        let cache = pages * page_size * n_kv_heads * head_dim;
        let (q, k, v) = (data(q_len, 9), data(cache, 10), data(cache, 11));
        let (gt, ct) = indices(&g, &table, pages as u32);
        let (gl, cl) = indices(&g, &lens, (max_pages * page_size + 1) as u32);
        for (dtype, window) in [Dtype::F32, Dtype::F16]
            .into_iter()
            .flat_map(|d| [0, 7, 100].map(|w| (d, w)))
        {
            p.rules.window = window;
            // A half cache holds the values rounded to f16: the CPU reads those.
            let stored = |x: &[f32]| -> Vec<f32> {
                match dtype {
                    Dtype::F32 => x.to_vec(),
                    Dtype::F16 => x.iter().map(|&v| round_to_f16(v)).collect(),
                    Dtype::I8 | Dtype::I4 => unreachable!("int8 matrices have their own tests"),
                }
            };
            let (k, v) = (stored(&k), stored(&v));
            p.kv_dtype = dtype;
            p.kernel = AttentionKernel::Reference;
            let mut expected = vec![0.0; q_len];
            let mut cpu_scores = vec![0.0; p.scratch(rows).unwrap()];
            let no_tiles = c.alloc_indices(0).unwrap();
            c.paged_attention(
                &q,
                &k,
                &v,
                &p,
                &ct,
                &cl,
                &no_tiles,
                &mut cpu_scores,
                &mut expected,
            )
            .unwrap();
            let (gk, gv, gq) = (
                g.upload_as(&k, dtype).unwrap(),
                g.upload_as(&v, dtype).unwrap(),
                up(&g, &q),
            );
            for kernel in g.attention_kernels() {
                p.kernel = kernel;
                if !p.supported() {
                    println!(
                        "{kernel:?} does not support {n_heads}/{n_kv_heads} heads of {head_dim}"
                    );
                    continue;
                }
                let mut tile_values = Vec::new();
                attention_tiles(chunk_rows.iter().copied(), p.tile_rows(), &mut tile_values);
                let (gtiles, _) = indices(&g, &tile_values, rows as u32 + 1);
                let mut scores = g.alloc(p.scratch(rows).unwrap().max(1)).unwrap();
                let mut out = g.alloc(q_len).unwrap();
                g.paged_attention(&gq, &gk, &gv, &p, &gt, &gl, &gtiles, &mut scores, &mut out)
                    .unwrap();
                let what = format!(
                    "{kernel:?} {} cache, window {window}, {n_heads}/{n_kv_heads} heads of {head_dim}, pages of {page_size}, chunks {chunks:?}",
                    dtype.name()
                );
                assert_close(&what, &down(&g, &out, q_len), &expected, TOL);
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn f16_weights_match_the_cpu_with_rounded_weights() {
    let (g, c) = (gpu(), CpuBackend);
    // Up to 4 rows run our half-weight kernel with f32 activations: as
    // exact as the f32 matvec. More rows round the activations to half too
    // and run on the tensor cores, which costs about three decimal digits.
    for rows in [1, 2, 3, 4, 5, 16, 64, 256] {
        // Columns in eights (16-byte loads), in pairs, and odd.
        for (outs, cols) in [
            (1, 1),
            (3, 33),
            (5, 10),
            (576, 576),
            (1536, 576),
            (577, 1536),
        ] {
            let (w, x) = (data(outs * cols, 6), data(rows * cols, 7));
            let rounded: Vec<f32> = w.iter().map(|&v| round_to_f16(v)).collect();
            let gw = g.upload_as(&w, Dtype::F16).unwrap();
            assert_eq!((gw.dtype(), gw.len()), (Dtype::F16, outs * cols));
            let mut out = g.alloc(rows * outs).unwrap();
            g.matmul(&gw, &up(&g, &x), rows, cols, &mut out).unwrap();
            let mut expected = vec![0.0; rows * outs];
            c.matmul(&rounded, &x, rows, cols, &mut expected).unwrap();
            let what = format!("f16 matmul {rows} rows, {outs}x{cols}");
            let tolerance = if rows <= 4 { TOL } else { 2e-2 };
            assert_close(&what, &down(&g, &out, rows * outs), &expected, tolerance);
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn int8_weights_match_the_cpu_with_the_same_int8_weights() {
    let (g, c) = (gpu(), CpuBackend);
    // The CPU stores what int8 reads back as (each value times its group's
    // scale), so up to 4 rows (our int8 matvec, f32 activations) match it
    // as the f32 matvec does; more rows use the tensor cores (dequantizing
    // tile by tile, or the whole matrix for cuBLAS past 256 rows), rounding
    // weights and activations to half.
    for rows in [1, 2, 3, 4, 5, 9, 16, 17, 64, 256, 300] {
        // Columns in sixteens (16-byte loads, whole groups per row), a row
        // not a multiple of 128 (groups across rows), and odd.
        for (outs, cols) in [
            (1, 1),
            (3, 33),
            (5, 10),
            (576, 576),
            (1536, 576),
            (577, 1536),
            (64, 208),
        ] {
            let (w, x) = (data(outs * cols, 6), data(rows * cols, 7));
            let gw = g.upload_as(&w, Dtype::I8).unwrap();
            assert_eq!((gw.dtype(), gw.len()), (Dtype::I8, outs * cols));
            let cw = c.upload_as(&w, Dtype::I8).unwrap();
            let mut out = g.alloc(rows * outs).unwrap();
            g.matmul(&gw, &up(&g, &x), rows, cols, &mut out).unwrap();
            let mut expected = vec![0.0; rows * outs];
            c.matmul(&cw, &x, rows, cols, &mut expected).unwrap();
            let what = format!("int8 matmul {rows} rows, {outs}x{cols}");
            let got = down(&g, &out, rows * outs);
            if rows <= 4 {
                assert_close(&what, &got, &expected, TOL);
            } else {
                assert_scaled(&what, &got, &expected, 5e-3);
            }
        }
    }
}

/// A quantized matrix of random codes, scales and zeros.
fn random_quant(
    code: QuantCode,
    (rows, cols): (usize, usize),
    (group, block_rows): (usize, usize),
    seed: u64,
) -> QuantMatrix {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut byte = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 24) as u8
    };
    let mut m = QuantMatrix {
        code,
        rows,
        cols,
        group,
        block_rows,
        codes: Vec::new(),
        scales: Vec::new(),
        zeros: Vec::new(),
        mins: Vec::new(),
    };
    let n_codes = code.code_bytes(rows * cols).unwrap();
    // fp8: no NaN codes (0x7f, 0xff).
    m.codes = (0..n_codes)
        .map(|_| match (code, byte()) {
            (QuantCode::F8E4M3, b) if b & 0x7f == 0x7f => b & 0xf0,
            (_, b) => b,
        })
        .collect();
    let blocks = m.blocks();
    m.scales = (0..blocks)
        .map(|_| {
            let s = 0.002 + f32::from(byte()) / 255.0 * 0.03;
            if code.floats() {
                s / 20.0
            } else {
                attunellm_core::round_to_f16(s)
            }
        })
        .collect();
    if code.has_zeros() {
        let top = if code == QuantCode::U4 { 16 } else { 256 };
        m.zeros = (0..blocks)
            .map(|_| (u32::from(byte()) % top) as u8)
            .collect();
    }
    if code == QuantCode::U8Min {
        m.mins = m.scales.iter().map(|s| -110.0 * s).collect();
    }
    m.validate().unwrap();
    m
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn quantized_weights_match_the_cpu_for_every_code_the_gpu_reads() {
    let (g, c) = (gpu(), CpuBackend);
    // The codes with scales of their own (block formats: the next test).
    let codes: Vec<QuantCode> = g
        .quant_codes()
        .into_iter()
        .filter(|c| c.has_scales())
        .collect();
    println!("codes read on the GPU: {:?}", g.quant_codes());
    // (outs, cols, group, block rows): groups along the flat array, groups
    // across rows, tiled blocks (fp8's 128 × 128, partial at the edges), a
    // whole-matrix block, and shapes the 16-byte loads do not fit.
    let layouts = [
        (576, 576, 64, 1),
        (1536, 576, 128, 1),
        (577, 1536, 128, 1),
        (64, 208, 32, 1),
        (577, 1536, 16, 1), // NVFP4's
        (5, 10, 2, 1),
        (300, 384, 128, 128),
        (257, 200, 128, 128),
        (96, 160, 160, 96),
        // Packed for the tensor cores: chunks of 32 inputs that do not share
        // out evenly between a block's warps, and an odd number of tiles
        // in the kernel for wide matrices.
        (128, 32, 32, 1),
        (100, 96, 96, 1),
        (10_300, 160, 32, 1),
        // One scale for all of a row's inputs, more than a run of chunks.
        (640, 1184, 1184, 1),
        // Enough tiles for blocks of 4 by 64 rows on any GPU we build for.
        (20_500, 64, 64, 1),
    ];
    let mut worst = [0.0f32; 2];
    for code in codes {
        for (i, &(outs, cols, group, block_rows)) in layouts.iter().enumerate() {
            let m = random_quant(code, (outs, cols), (group, block_rows), 31 + i as u64);
            let gw = g.upload_quant(&m, Dtype::F16).unwrap();
            // uint8 with mins has packed kernels alone: else it becomes f16.
            assert!(gw.dtype() == Dtype::I8 || code == QuantCode::U8Min);
            assert_eq!(gw.len(), outs * cols);
            let cw = c.upload_quant(&m, Dtype::F16).unwrap();
            for rows in [1, 2, 5, 8, 9, 16, 17, 32, 64, 100, 256, 300] {
                let x = data(rows * cols, 8 + rows as u64);
                let mut out = g.alloc(rows * outs).unwrap();
                g.matmul(&gw, &up(&g, &x), rows, cols, &mut out).unwrap();
                let mut expected = vec![0.0; rows * outs];
                c.matmul(&cw, &x, rows, cols, &mut expected).unwrap();
                let what = format!(
                    "{} matmul {rows} rows, {outs}x{cols}, blocks {block_rows}x{group}",
                    code.name()
                );
                let got = down(&g, &out, rows * outs);
                // Packed (packed.rs), activations round to f16 at any number
                // of rows; the matvec for other shapes keeps them f32.
                let packed = gw.dtype() == Dtype::F16 || g.matmul_parts(&gw);
                if rows <= 4 && !packed {
                    assert_close(&what, &got, &expected, TOL);
                } else {
                    assert_scaled(&what, &got, &expected, 5e-3);
                    let largest = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let off = got.iter().zip(&expected).map(|(a, b)| (a - b).abs());
                    let k = usize::from(packed);
                    worst[k] = worst[k].max(off.fold(0.0, f32::max) / largest);
                }
            }
        }
    }
    println!(
        "largest difference: {:.1e} packed, {:.1e} not",
        worst[1], worst[0]
    );
}

/// Random blocks of a GGUF format, each block's f16 fields (scales, mins)
/// set to finite values.
fn random_blocks(format: NumberFormat, rows: usize, cols: usize, seed: u64) -> QuantMatrix {
    let info = format.info();
    let halves: &[usize] = match format {
        NumberFormat::Q4_0 | NumberFormat::Q5_0 | NumberFormat::Q8_0 => &[0],
        NumberFormat::Q4_1 | NumberFormat::Q5_1 | NumberFormat::Q4_K | NumberFormat::Q5_K => {
            &[0, 2]
        }
        NumberFormat::Q2_K => &[80, 82],
        NumberFormat::Q3_K => &[108],
        NumberFormat::Q6_K => &[208],
        NumberFormat::Nvfp4 => &[],
        f if attunellm_core::IQ_FORMATS.contains(&f) => &[0],
        other => panic!("{other:?}"),
    };
    let blocks = rows * cols / info.block_values;
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut codes: Vec<u8> = (0..blocks * info.block_bytes)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        })
        .collect();
    let small = data(blocks * halves.len(), seed + 1);
    for (b, block) in codes.chunks_exact_mut(info.block_bytes).enumerate() {
        if format == NumberFormat::Nvfp4 {
            // Scales above 0, up to 0.06.
            block[..4].iter_mut().for_each(|d| *d %= 0x18);
        }
        for (k, &at) in halves.iter().enumerate() {
            let h = attunellm_core::f32_to_f16(small[b * halves.len() + k] * 0.02);
            block[at..at + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    let m = QuantMatrix::block_format(format, rows, cols, codes);
    m.validate().unwrap();
    m
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn gguf_blocks_match_the_cpu_for_every_format_the_gpu_reads() {
    let (g, c) = (gpu(), CpuBackend);
    let formats: Vec<NumberFormat> = g
        .quant_codes()
        .into_iter()
        .filter_map(|code| match code {
            QuantCode::Blocks(f) => Some(f),
            _ => None,
        })
        .collect();
    assert!(!formats.is_empty());
    for format in formats {
        for (i, (outs, cols)) in [
            (64, 256),
            (577, 512),
            (1536, 1024),
            (300, 2560),
            (10_300, 256),
        ]
        .into_iter()
        .enumerate()
        {
            let m = random_blocks(format, outs, cols, 70 + i as u64);
            let gw = g.upload_quant(&m, Dtype::F16).unwrap();
            let cw = c.upload_quant(&m, Dtype::F16).unwrap();
            for rows in [1, 3, 8, 9, 16, 17, 64, 300] {
                let x = data(rows * cols, 9 + rows as u64);
                let mut out = g.alloc(rows * outs).unwrap();
                g.matmul(&gw, &up(&g, &x), rows, cols, &mut out).unwrap();
                let mut expected = vec![0.0; rows * outs];
                c.matmul(&cw, &x, rows, cols, &mut expected).unwrap();
                let what = format!("{format:?} matmul {rows} rows, {outs}x{cols}");
                let got = down(&g, &out, rows * outs);
                // K-quant blocks decode to values up to a hundred, whose
                // products cancel to near zero in some outputs, so the
                // order of the f32 sums alone moves those by more than
                // TOL of themselves (Q6_K, 1,024 inputs: 2.6e-4); measured
                // against the largest output instead.
                // Packed formats (packed.rs) have their activations in f16 at
                // any number of rows.
                let packed = format != NumberFormat::Q2_K;
                if rows <= 4 && !packed {
                    assert_scaled(&what, &got, &expected, 2e-5);
                } else {
                    assert_scaled(&what, &got, &expected, 5e-3);
                }
            }
        }
    }
}

/// A prompt's rows go to cuBLAS with the packed weights unpacked, some rows of
/// them at a time: the first 64 rows get what the packed kernels, checked
/// against the CPU above, give them alone.
#[test]
#[ignore = "needs a CUDA GPU"]
fn packed_weights_give_a_prompt_what_they_give_its_rows() {
    let g = gpu();
    let (rows, few) = (1030, 64);
    // A last tile in part, and more weights than are unpacked at once.
    for (outs, cols) in [(200, 256), (577, 1536), (70_000, 256)] {
        let mut weights = vec![(
            "f16".to_string(),
            g.upload_matrix(&data(outs * cols, 21), cols, Dtype::F16)
                .unwrap(),
        )];
        for code in g.quant_codes() {
            let m = match code {
                // Q2_K is not packed.
                QuantCode::Blocks(NumberFormat::Q2_K) => continue,
                QuantCode::Blocks(f) => random_blocks(f, outs, cols, 22),
                _ => random_quant(code, (outs, cols), (128, 1), 22),
            };
            weights.push((code.name(), g.upload_quant(&m, Dtype::F16).unwrap()));
        }
        let x = data(rows * cols, 23);
        for (name, w) in &weights {
            let mut all = g.alloc(rows * outs).unwrap();
            g.matmul(w, &up(&g, &x), rows, cols, &mut all).unwrap();
            let mut some = g.alloc(few * outs).unwrap();
            g.matmul(w, &up(&g, &x[..few * cols]), few, cols, &mut some)
                .unwrap();
            assert_scaled(
                &format!("{name} matmul, {outs}x{cols}"),
                &down(&g, &all, few * outs),
                &down(&g, &some, few * outs),
                1e-3,
            );
        }
    }
}

/// Matrices that are a part of a row's outputs, one after another: each writes
/// its own place, at every number of rows, and the row is that of the matrices
/// stacked.
#[test]
#[ignore = "needs a CUDA GPU"]
fn matrices_of_different_codes_fill_one_row() {
    let (g, c) = (gpu(), CpuBackend);
    let cols = 512;
    for rows in [1, 4, 5, 8, 9, 40, 64, 100, 1030] {
        let x = data(rows * cols, 31);
        // As a Qwen3.5 GGUF's linear layer: Q6_K, Q4_K, then f16.
        let parts = [
            random_blocks(NumberFormat::Q6_K, 640, cols, 41),
            random_blocks(NumberFormat::Q4_K, 300, cols, 42),
            random_blocks(NumberFormat::IQ4_XS, 77, cols, 43),
            random_quant(QuantCode::F4E2M1, (130, cols), (16, 1), 44),
        ];
        let plain = data(96 * cols, 45);
        let stride = 640 + 300 + 77 + 130 + 96;
        let (gx, mut got) = (up(&g, &x), g.alloc(rows * stride).unwrap());
        let mut want = vec![0.0; rows * stride];
        let mut at = 0;
        let mut one = |w: CudaBuffer, values: Vec<f32>| {
            assert!(g.matmul_parts(&w));
            g.matmul_part(&w, &gx, rows, cols, &mut got, at, stride)
                .unwrap();
            c.matmul_part(&values, &x, rows, cols, &mut want, at, stride)
                .unwrap();
            at += values.len() / cols;
        };
        for m in &parts {
            one(g.upload_quant(m, Dtype::F16).unwrap(), m.dequantize());
        }
        one(g.upload_matrix(&plain, cols, Dtype::F16).unwrap(), plain);
        assert_scaled(
            &format!("parts, {rows} rows"),
            &down(&g, &got, rows * stride),
            &want,
            5e-3,
        );
        // Past the row's end.
        let w = g.upload_quant(&parts[0], Dtype::F16).unwrap();
        assert!(
            g.matmul_part(&w, &gx, rows, cols, &mut got, stride - 639, stride)
                .is_err()
        );
    }
}

/// `rows` rows of `n` halves, read back as floats.
fn halves_down(g: &CudaBackend, b: &CudaBuffer, rows: usize, n: usize) -> Vec<f32> {
    let ids: Vec<u32> = (0..rows as u32).collect();
    let mut out = g.alloc(rows * n).unwrap();
    g.gather_rows(b, n, &indices(g, &ids, rows as u32).0, &mut out)
        .unwrap();
    down(g, &out, rows * n)
}

/// What the matmul rounds to f16 as it reads may be written as f16 in the
/// first place: the same bits. Its own output as f16 is cuBLAS's f32 output
/// rounded, but for the last place.
#[test]
#[ignore = "needs a CUDA GPU"]
fn activations_written_as_f16_give_what_those_rounded_on_the_way_give() {
    let g = gpu();
    let halved = |n: usize| {
        let mut b = g.alloc(n).unwrap();
        g.store_as(&mut b, Dtype::F16).unwrap();
        b
    };
    let rounded = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(round_to_f16).collect() };
    // 256 values a row, and 2 x 383 (not in fours) behind the activations.
    for (rows, ff) in [(5, 256), (64, 256), (1030, 256), (70, 383)] {
        let gate_up = data(rows * 2 * ff, 31);
        for silu in [true, false] {
            let act = |from: &CudaBuffer, to: &mut CudaBuffer| match silu {
                true => g.swiglu(from, ff, rows, to).unwrap(),
                false => g.geglu(from, ff, rows, to).unwrap(),
            };
            let (mut plain, mut half) = (g.alloc(rows * ff).unwrap(), halved(rows * ff));
            act(&up(&g, &gate_up), &mut plain);
            act(&up(&g, &gate_up), &mut half);
            let want = rounded(down(&g, &plain, rows * ff));
            assert_eq!(halves_down(&g, &half, rows, ff), want, "{rows}x{ff}");
            // And from halves: as from the floats they stand for.
            let from = g.upload_as(&gate_up, Dtype::F16).unwrap();
            act(&up(&g, &rounded(gate_up.clone())), &mut plain);
            act(&from, &mut half);
            let want = rounded(down(&g, &plain, rows * ff));
            assert_eq!(halves_down(&g, &half, rows, ff), want, "{rows}x{ff}");
        }
        let (x, y, w) = (data(rows * ff, 4), data(rows * ff, 8), data(ff, 5));
        let (mut plain, mut half) = (g.alloc(rows * ff).unwrap(), halved(rows * ff));
        for out in [&mut plain, &mut half] {
            g.add_rms_norm(&mut up(&g, &x), &up(&g, &y), &up(&g, &w), 1e-5, rows, out)
                .unwrap();
        }
        let want = rounded(down(&g, &plain, rows * ff));
        assert_eq!(halves_down(&g, &half, rows, ff), want, "{rows}x{ff}");
    }
    for (outs, cols) in [(200, 256), (577, 1536)] {
        let mut weights = vec![
            (
                "f16 packed".to_string(),
                g.upload_matrix(&data(outs * cols, 21), cols, Dtype::F16)
                    .unwrap(),
            ),
            (
                "f16".to_string(),
                g.upload_as(&data(outs * cols, 21), Dtype::F16).unwrap(),
            ),
            (
                "int8 flat".to_string(),
                g.upload_as(&data(outs * cols, 21), Dtype::I8).unwrap(),
            ),
        ];
        for code in g.quant_codes() {
            let m = match code {
                QuantCode::Blocks(f) => random_blocks(f, outs, cols, 22),
                _ => random_quant(code, (outs, cols), (128, 1), 22),
            };
            weights.push((code.name(), g.upload_quant(&m, Dtype::F16).unwrap()));
        }
        for rows in [1, 4, 5, 64, 300, 1030] {
            let x = data(rows * cols, 23);
            let (floats, half) = (up(&g, &x), g.upload_as(&x, Dtype::F16).unwrap());
            for (name, w) in &weights {
                let what = format!("{name}, {rows} rows, {outs}x{cols}");
                let mut plain = g.alloc(rows * outs).unwrap();
                g.matmul(w, &floats, rows, cols, &mut plain).unwrap();
                let plain = down(&g, &plain, rows * outs);
                let mut out = g.alloc(rows * outs).unwrap();
                let ran = g.matmul(w, &half, rows, cols, &mut out);
                assert_eq!(ran.is_ok(), g.matmul_takes_halves(w, rows), "{what}");
                if ran.is_ok() {
                    assert_eq!(down(&g, &out, rows * outs), plain, "{what}");
                }
                let mut out = halved(rows * outs);
                let ran = g.matmul(w, &floats, rows, cols, &mut out);
                assert_eq!(ran.is_ok(), g.matmul_gives_halves(w, rows), "{what}");
                if ran.is_ok() {
                    let got = halves_down(&g, &out, rows, outs);
                    assert_scaled(&what, &got, &plain, 1e-3);
                }
            }
        }
    }
    // Any other use of a buffer of halves is refused, not misread.
    assert!(g.download(&halved(8), &mut [0.0; 8]).is_err());
}

/// Not a check: how long a step's matmul takes with f16, int8, 4-bit and
/// GGUF weights, for the row counts a server sees (decoding 1 to 256
/// sequences, prompts of 512 to 2048), at an 8B model's widths. Printed for the
/// build log.
/// f16 weights have kernels of their own up to 64 rows; 24,610 outputs are not
/// a whole tile. A sample of the outputs, the last ones
/// among them, against sums in f64.
#[test]
#[ignore = "needs a CUDA GPU"]
fn large_f16_weights_give_few_rows_their_products() {
    let g = gpu();
    let (outs, cols) = (24_610, 1056);
    let rounded = |n, seed| -> Vec<f32> { data(n, seed).into_iter().map(round_to_f16).collect() };
    let (w, x) = (rounded(outs * cols, 41), rounded(70 * cols, 42));
    let on_gpu = g.upload_matrix(&w, cols, Dtype::F16).unwrap();
    let sampled: Vec<usize> = (0..outs).step_by(37).chain(outs - 70..outs).collect();
    for rows in [1, 3, 4, 5, 16, 17, 32, 33, 48, 49, 64, 65, 70] {
        let mut out = g.alloc(rows * outs).unwrap();
        g.matmul(&on_gpu, &up(&g, &x[..rows * cols]), rows, cols, &mut out)
            .unwrap();
        let all = down(&g, &out, rows * outs);
        let (mut got, mut want) = (Vec::new(), Vec::new());
        for r in 0..rows {
            let row = &x[r * cols..][..cols];
            for &o in &sampled {
                let products = w[o * cols..][..cols].iter().zip(row);
                got.push(all[r * outs + o]);
                want.push(products.map(|(a, b)| f64::from(a * b)).sum::<f64>() as f32);
            }
        }
        assert_scaled(&format!("{outs}x{cols}, {rows} rows"), &got, &want, 1e-3);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn quantized_and_f16_matmul_times() {
    let g = gpu();
    // Qwen2.5-0.5B's and 3B's widths, then an 8B model's.
    for (outs, cols) in [
        (896, 896),
        (9728, 896),
        (2048, 2048),
        (22016, 2048),
        (4096, 4096),
        (24576, 4096),
        (4096, 12288),
    ] {
        let w = data(outs * cols, 12);
        let mut u4 = random_quant(QuantCode::U4, (outs, cols), (128, 1), 3);
        u4.scales
            .iter_mut()
            .for_each(|s| *s = round_to_f16(*s / 4.0));
        let weights = [
            ("f16", g.upload_as(&w, Dtype::F16).unwrap()),
            ("f16 packed", g.upload_matrix(&w, cols, Dtype::F16).unwrap()),
            (
                "int8",
                g.upload_quant(&QuantMatrix::int8(&w, outs, cols), Dtype::F16)
                    .unwrap(),
            ),
            (
                "uint4 (AWQ, GPTQ)",
                g.upload_quant(&u4, Dtype::F16).unwrap(),
            ),
            (
                "Q8_0",
                g.upload_quant(
                    &random_blocks(NumberFormat::Q8_0, outs, cols, 4),
                    Dtype::F16,
                )
                .unwrap(),
            ),
            (
                "Q4_K",
                g.upload_quant(
                    &random_blocks(NumberFormat::Q4_K, outs, cols, 5),
                    Dtype::F16,
                )
                .unwrap(),
            ),
            (
                "Q6_K",
                g.upload_quant(
                    &random_blocks(NumberFormat::Q6_K, outs, cols, 6),
                    Dtype::F16,
                )
                .unwrap(),
            ),
            (
                "Q5_K",
                g.upload_quant(
                    &random_blocks(NumberFormat::Q5_K, outs, cols, 7),
                    Dtype::F16,
                )
                .unwrap(),
            ),
        ];
        for rows in [1, 2, 4, 5, 8, 16, 32, 64, 256, 512, 768, 1024, 2048] {
            let x = up(&g, &data(rows * cols, 13));
            let mut out = g.alloc(rows * outs).unwrap();
            let mut probe = vec![0.0; 1];
            let mut time = |w: &CudaBuffer| {
                for _ in 0..3 {
                    g.matmul(w, &x, rows, cols, &mut out).unwrap();
                }
                g.download(&out, &mut probe).unwrap();
                let start = std::time::Instant::now();
                let n = 20;
                for _ in 0..n {
                    g.matmul(w, &x, rows, cols, &mut out).unwrap();
                }
                g.download(&out, &mut probe).unwrap();
                start.elapsed().as_secs_f64() * 1e6 / n as f64
            };
            let times: Vec<String> = weights
                .iter()
                .map(|(name, w)| format!("{name} {:.0} us", time(w)))
                .collect();
            println!("matmul {outs}x{cols}, {rows} rows: {}", times.join(", "));
        }
    }
}

/// A token and its draft: a row at a time on tensor-decode or a tile on
/// tensor-prefill, with the same outputs; their times are printed, and say
/// where `PagedAttention::short_chunk` belongs.
#[test]
#[ignore = "needs a CUDA GPU"]
fn short_chunks_as_rows_and_as_tiles() {
    let g = gpu();
    let (page_size, max_pages, chunks) = (16, 32, 64);
    // Qwen3-4B's heads, Qwen3-1.7B's, and as many KV heads as query heads.
    for (n_heads, n_kv_heads) in [(32, 8), (16, 8), (16, 16)] {
        let head_dim = 128;
        let slots = chunks * max_pages * page_size;
        // The same values over and over: reading them costs the same.
        let cache = |seed| {
            let part = data(1 << 20, seed);
            let all: Vec<f32> = (part.iter().copied().cycle())
                .take(slots * n_kv_heads * head_dim)
                .collect();
            g.upload_as(&all, Dtype::F16).unwrap()
        };
        let (k, v) = (cache(51), cache(52));
        for context in [150, 480] {
            for feed in [1, 2, 3, 4, 5, 6, 8, 12, 16] {
                let rows = chunks * feed;
                let mut table = Vec::new();
                let mut lens = Vec::new();
                for c in 0..chunks {
                    for r in 0..feed {
                        table.extend((0..max_pages).map(|p| (c * max_pages + p) as u32));
                        lens.push((context + r + 1) as u32);
                    }
                }
                let mut tiles = Vec::new();
                attention_tiles((0..chunks).map(|_| feed), 64, &mut tiles);
                let on_gpu = |values: &[u32], limit: usize| {
                    let mut i = g.alloc_indices(values.len()).unwrap();
                    g.write_indices(values, limit as u32, &mut i).unwrap();
                    i
                };
                let table = on_gpu(&table, chunks * max_pages);
                let lens = on_gpu(&lens, max_pages * page_size + 1);
                let tiles = on_gpu(&tiles, rows + 1);
                let width = n_heads * head_dim;
                let q = up(&g, &data(rows * width, 53));
                let run = |kernel| {
                    let p = PagedAttention {
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        page_size,
                        max_pages,
                        kernel,
                        kv_dtype: Dtype::F16,
                        rules: Default::default(),
                    };
                    let mut scratch = g.alloc(p.scratch(rows).unwrap().max(1)).unwrap();
                    let mut out = g.alloc(rows * width).unwrap();
                    let mut times = |n: usize| {
                        let start = std::time::Instant::now();
                        for _ in 0..n {
                            g.paged_attention(
                                &q,
                                &k,
                                &v,
                                &p,
                                &table,
                                &lens,
                                &tiles,
                                &mut scratch,
                                &mut out,
                            )
                            .unwrap();
                        }
                        g.download(&out, &mut [0.0]).unwrap();
                        start.elapsed().as_secs_f64() * 1e6 / n as f64
                    };
                    times(3);
                    let us = times(20);
                    (us, down(&g, &out, rows * width))
                };
                let (as_rows, want) = run(AttentionKernel::TensorDecode);
                let (as_tiles, got) = run(AttentionKernel::TensorPrefill);
                let what = format!("{n_heads}/{n_kv_heads} heads, {chunks} x {feed} at {context}");
                assert_scaled(&what, &got, &want, 1e-3);
                println!("attention {what}: {as_rows:.0} us as rows, {as_tiles:.0} as tiles");
            }
        }
    }
}

/// The attention of the last `rows` rows of a text of `tokens`, 16 query heads
/// of `head_dim` over an f16 cache, by `kernel`: milliseconds and what it gives.
fn gemma_4_s_attention(
    g: &CudaBackend,
    (n_kv_heads, head_dim, window): (usize, usize, usize),
    (rows, tokens): (usize, usize),
    (kernel, kv_dtype): (AttentionKernel, Dtype),
) -> (f64, Vec<f32>) {
    let page_size = 16;
    let max_pages = tokens / page_size;
    let part = data(1 << 20, 61);
    let all: Vec<f32> = (part.iter().copied().cycle())
        .take(tokens * n_kv_heads * head_dim)
        .collect();
    // Of codes only the time counts: an empty cache.
    let cache = match kv_dtype {
        Dtype::I8 => g.alloc_cache(tokens, n_kv_heads, head_dim, Dtype::I8),
        _ => g.upload_as(&all, Dtype::F16),
    };
    let cache = cache.unwrap();
    let on_gpu = |values: &[u32], limit: usize| {
        let mut i = g.alloc_indices(values.len()).unwrap();
        g.write_indices(values, limit as u32, &mut i).unwrap();
        i
    };
    let row: Vec<u32> = (0..max_pages as u32).collect();
    let table = on_gpu(&row.repeat(rows), max_pages);
    let lens: Vec<u32> = (0..rows).map(|r| (tokens - rows + r + 1) as u32).collect();
    let lens = on_gpu(&lens, tokens + 1);
    let mut tiles = Vec::new();
    attention_tiles([rows], 64, &mut tiles);
    let tiles = on_gpu(&tiles, rows + 1);
    let width = 16 * head_dim;
    let q = up(g, &data(rows * width, 62));
    let p = PagedAttention {
        n_heads: 16,
        n_kv_heads,
        head_dim,
        page_size,
        max_pages,
        kernel,
        kv_dtype,
        rules: ScoreRules {
            window,
            scale: 1.0 / head_dim as f32,
            ..ScoreRules::default()
        },
    };
    assert!(p.supported(), "{kernel:?}");
    let mut scratch = g.alloc(p.scratch(rows).unwrap().max(1)).unwrap();
    let mut out = g.alloc(rows * width).unwrap();
    let mut time = |n: usize| {
        let start = std::time::Instant::now();
        for _ in 0..n {
            g.paged_attention(
                &q,
                &cache,
                &cache,
                &p,
                &table,
                &lens,
                &tiles,
                &mut scratch,
                &mut out,
            )
            .unwrap();
        }
        g.download(&out, &mut [0.0]).unwrap();
        start.elapsed().as_secs_f64() * 1e3 / n as f64
    };
    time(1);
    (time(3), down(g, &out, rows * width))
}

/// Buffers of different parts share memory, those of one part do not, and all
/// of it is given back.
#[test]
#[ignore = "needs a CUDA GPU"]
fn buffers_used_in_turns_lie_over_each_other() {
    const N: usize = 16 << 20;
    const BYTES: usize = N * 4;
    let g = gpu();
    let (a, b) = (up(&g, &data(1000, 81)), up(&g, &data(1000, 82)));
    let before = g.free_memory().unwrap();
    let mut parts = g
        .alloc_in_turns(&[vec![N + 1, N, 0], vec![2 * N], vec![10]])
        .unwrap();
    let taken = before - g.free_memory().unwrap();
    assert!((2 * BYTES..3 * BYTES).contains(&taken), "{taken} bytes");
    let lens: Vec<Vec<usize>> = (parts.iter())
        .map(|p| p.iter().map(|b| b.len()).collect())
        .collect();
    assert_eq!(lens, [vec![N + 1, N, 0], vec![2 * N], vec![10]]);
    // The first ends where the second starts.
    g.copy(&a, 0, &mut parts[0][0], N + 1 - 1000, 1000).unwrap();
    g.copy(&b, 0, &mut parts[0][1], 0, 1000).unwrap();
    let first = down(&g, &parts[0][0], N + 1);
    assert_eq!(first[N + 1 - 1000..], down(&g, &a, 1000));
    assert_eq!(down(&g, &parts[0][1], 1000), down(&g, &b, 1000));
    // Another part's turn.
    g.copy(&b, 0, &mut parts[1][0], 0, 1000).unwrap();
    assert_eq!(down(&g, &parts[0][0], 1000), down(&g, &b, 1000));
    // The memory stays until the last buffer goes.
    let last = parts.remove(0).pop();
    drop(parts);
    assert!(before - g.free_memory().unwrap() >= 2 * BYTES);
    drop(last);
    assert!(before - g.free_memory().unwrap() < BYTES);
}

/// A step of 256 prompt tokens after a long text, in both kinds of Gemma 4
/// 12B's layers: tensor-prefill's time, and split-KV's, which the heads of
/// 512 ran on before.
#[test]
#[ignore = "needs a CUDA GPU"]
fn long_prompts_through_gemma_4_s_heads() {
    let g = gpu();
    for heads in [(1, 512, 0), (8, 256, 1024)] {
        for tokens in [1024usize, 16_384] {
            let run = |k| gemma_4_s_attention(&g, heads, (256, tokens), (k, Dtype::F16));
            let (tiles_ms, got) = run(AttentionKernel::TensorPrefill);
            let (rows_ms, want) = run(AttentionKernel::SplitKv);
            let what = format!("16/{} heads of {}, 256 rows at {tokens}", heads.0, heads.1);
            assert_scaled(&what, &got, &want, 1e-3);
            println!("long prompt, {what}: {tiles_ms:.2} ms as tiles, {rows_ms:.2} split-KV");
        }
    }
}

/// A full step of a prompt after 65,536 tokens with an int8 cache, as Gemma 4
/// 12B and a 27B read a long text: the times alone.
#[test]
#[ignore = "needs a CUDA GPU"]
fn a_prompt_step_after_a_long_text_is_timed() {
    let g = gpu();
    for (heads, rows) in [((1, 512, 0), 2048), ((4, 256, 0), 1024)] {
        let how = (AttentionKernel::TensorPrefill, Dtype::I8);
        let (ms, _) = gemma_4_s_attention(&g, heads, (rows, 65_536), how);
        let (kv, dim) = (heads.0, heads.1);
        println!("long prompt, int8, 16/{kv} heads of {dim}, {rows} rows at 65536: {ms:.1} ms");
    }
}

/// One token after a long text in Gemma 4 12B's full-attention layers, whose
/// 16 query heads share a KV head: flash-decode reads it 4 times and cuts it
/// over many blocks, tensor-prefill reads it once a query head.
#[test]
#[ignore = "needs a CUDA GPU"]
fn a_token_after_a_long_text_through_gemma_4_s_heads() {
    let g = gpu();
    for tokens in [512usize, 4096, 65_536] {
        let run = |k| gemma_4_s_attention(&g, (1, 512, 0), (1, tokens), (k, Dtype::F16));
        let (_, want) = run(AttentionKernel::SplitKv);
        let mut times = Vec::new();
        for kernel in [
            AttentionKernel::FlashDecode,
            AttentionKernel::BatchDecode,
            AttentionKernel::TensorPrefill,
        ] {
            let (ms, got) = run(kernel);
            assert_scaled(&format!("{kernel:?} at {tokens}"), &got, &want, 1e-3);
            times.push(format!("{ms:.2} ms {}", kernel.name()));
        }
        println!("one token at {tokens}: {}", times.join(", "));
    }
}

/// Tokens looked up in an embedding table as a checkpoint quantized it.
#[test]
#[ignore = "needs a CUDA GPU"]
fn gather_rows_reads_quantized_tables() {
    let g = gpu();
    let (rows, len) = (200, 512);
    let ids: Vec<u32> = vec![3, 0, 199, 3, 64, 63, 135, 100];
    let gi = indices(&g, &ids, rows as u32).0;
    let mut tables: Vec<(String, QuantMatrix)> = [
        NumberFormat::Q4_0,
        NumberFormat::Q4_1,
        NumberFormat::Q5_1,
        NumberFormat::Q8_0,
        NumberFormat::Q3_K,
        NumberFormat::Q4_K,
        NumberFormat::Q5_K,
        NumberFormat::Q6_K,
    ]
    .map(|f| (format!("{f:?}"), random_blocks(f, rows, len, 7)))
    .into();
    for code in [QuantCode::U4, QuantCode::U8, QuantCode::I8] {
        let m = random_quant(code, (rows, len), (128, 1), 8);
        tables.push((code.name().to_string(), m));
    }
    for (name, m) in tables {
        let on_gpu = g.upload_quant(&m, Dtype::F16).unwrap();
        assert!(g.looks_up(&on_gpu), "{name} is not packed");
        let all = m.dequantize();
        let want: Vec<f32> = (ids.iter())
            .flat_map(|&i| all[i as usize * len..][..len].iter().copied())
            .collect();
        let mut got = g.alloc(ids.len() * len).unwrap();
        g.gather_rows(&on_gpu, len, &gi, &mut got).unwrap();
        // Each weight is rounded to f16.
        assert_scaled(&name, &down(&g, &got, ids.len() * len), &want, 1e-3);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn gather_rows_reads_an_f16_table() {
    let (g, c) = (gpu(), CpuBackend);
    let (rows, len) = (150, 96);
    let table = data(rows * len, 9);
    let ids: Vec<u32> = vec![3, 0, 149, 3, 17, 64];
    let (gi, ci) = indices(&g, &ids, rows as u32);
    let mut want = vec![0.0; ids.len() * len];
    c.gather_rows(
        &c.upload_as(&table, Dtype::F16).unwrap(),
        len,
        &ci,
        &mut want,
    )
    .unwrap();
    // As rows, and packed for the output layer that shares the table.
    for on_gpu in [
        g.upload_as(&table, Dtype::F16).unwrap(),
        g.upload_matrix(&table, len, Dtype::F16).unwrap(),
    ] {
        let mut got = g.alloc(ids.len() * len).unwrap();
        g.gather_rows(&on_gpu, len, &gi, &mut got).unwrap();
        assert_eq!(down(&g, &got, ids.len() * len), want);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn add_rms_norm_is_the_add_then_the_norm() {
    let (g, c) = (gpu(), CpuBackend);
    for (rows, n) in [(1, 1), (1, 31), (3, 576), (7, 2049)] {
        let (x, y, w) = (data(rows * n, 4), data(rows * n, 8), data(n, 5));
        let mut gx = up(&g, &x);
        let mut out = g.alloc(rows * n).unwrap();
        g.add_rms_norm(&mut gx, &up(&g, &y), &up(&g, &w), 1e-5, rows, &mut out)
            .unwrap();
        let (mut cx, mut expected) = (x.clone(), vec![0.0; rows * n]);
        c.add_rms_norm(&mut cx, &y, &w, 1e-5, rows, &mut expected)
            .unwrap();
        let what = format!("add_rms_norm {rows}x{n}");
        assert_close(&what, &down(&g, &gx, rows * n), &cx, TOL);
        assert_close(&what, &down(&g, &out, rows * n), &expected, TOL);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_recorded_graph_replays_its_kernels_on_new_inputs() {
    let g = gpu();
    let n = 1000;
    let (a, b) = (data(n, 2), data(n, 3));
    let (mut x, y) = (up(&g, &a), up(&g, &b));
    let mut out = g.alloc(n).unwrap();
    // Recording runs nothing.
    assert!(g.begin_capture().unwrap());
    g.add_in_place(&mut x, &y, n).unwrap();
    g.silu_mul(&x, &y, n, &mut out).unwrap();
    let graph = g.end_capture().unwrap();
    assert_eq!(down(&g, &x, n), a);
    // Each replay adds y once more, reading the buffers as they are now.
    let mut expected = a.clone();
    let mut expected_out = vec![0.0; n];
    for _ in 0..3 {
        g.launch_graph(&graph).unwrap();
        CpuBackend.add_in_place(&mut expected, &b, n).unwrap();
    }
    CpuBackend
        .silu_mul(&expected, &b, n, &mut expected_out)
        .unwrap();
    assert_close("graph x", &down(&g, &x, n), &expected, TOL);
    assert_close("graph out", &down(&g, &out, n), &expected_out, TOL);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn argmax_rows_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    for (rows, vocab) in [(1, 1), (1, 49_152), (5, 257), (64, 49_152)] {
        let mut logits = data(rows * vocab, 14);
        if vocab > 2 {
            logits[1] = logits[0].max(logits[1]) + 2.0; // a clear winner in row 0
            logits[2] = logits[1]; // tied with it: the lower index wins
            logits[3] = f32::NAN; // never wins
        }
        let mut gi = g.alloc_indices(rows).unwrap();
        g.argmax_rows(&up(&g, &logits), vocab, rows, &mut gi)
            .unwrap();
        let mut ci = c.alloc_indices(rows).unwrap();
        c.argmax_rows(&logits, vocab, rows, &mut ci).unwrap();
        let mut got = vec![0; rows];
        g.read_indices(&gi, &mut got).unwrap();
        assert_eq!(got, ci.values(), "argmax {rows}x{vocab}");
        assert_eq!(gi.limit(), vocab as u32);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_wrong_size_or_stray_index_never_reaches_the_gpu() {
    let g = gpu();
    let (w, x) = (g.alloc(5).unwrap(), g.alloc(3).unwrap());
    let mut out = g.alloc(2).unwrap();
    assert!(matches!(
        g.matmul(&w, &x, 1, 3, &mut out),
        Err(BackendError::Shape { op: "matmul", .. })
    ));
    assert!(g.copy(&x, 2, &mut out, 0, 2).is_err());
    let mut ids = g.alloc_indices(2).unwrap();
    assert!(g.write_indices(&[0, 4], 4, &mut ids).is_err()); // 4 is not below 4
    assert!(g.write_indices(&[0, 1, 2], 4, &mut ids).is_err()); // no room
    g.write_indices(&[0, 3], 4, &mut ids).unwrap();
    let table = g.alloc(6).unwrap(); // 3 rows of 2: id 3 would read past it
    assert!(g.gather_rows(&table, 2, &ids, &mut out).is_err());
    g.synchronize().unwrap();
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn profiling_times_each_op_only_while_on() {
    let g = gpu();
    let (rows, n, outs) = (4, 576, 1536);
    let (x, w, m) = (
        up(&g, &data(rows * n, 1)),
        up(&g, &data(n, 2)),
        up(&g, &data(outs * n, 3)),
    );
    let mut normed = g.alloc(rows * n).unwrap();
    let mut out = g.alloc(rows * outs).unwrap();
    g.rms_norm(&x, &w, 1e-5, rows, &mut normed).unwrap(); // not timed
    g.profile_start().unwrap();
    g.rms_norm(&x, &w, 1e-5, rows, &mut normed).unwrap();
    g.matmul(&m, &normed, rows, n, &mut out).unwrap();
    let times = g.profile_take().unwrap();
    let ops: Vec<_> = times.iter().map(|t| (t.op, t.shape)).collect();
    assert_eq!(
        ops,
        [("rms_norm", [rows, n, 0]), ("matmul f32", [rows, outs, n])]
    );
    assert!(
        times.iter().all(|t| t.ms > 0.0 && t.ms < 100.0),
        "{times:?}"
    );
    assert_eq!(times[1].bytes, outs * n * 4 + rows * (n + outs) * 4);
    println!("{times:?}");
    assert!(g.profile_take().unwrap().is_empty()); // taken
    g.profile_stop().unwrap();
    g.matmul(&m, &normed, rows, n, &mut out).unwrap();
    assert!(g.profile_take().unwrap().is_empty()); // off
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn flash_decode_merges_its_splits_launch_after_launch() {
    // One long row and some short ones: the long one is split and merged by
    // its last block, whose ticket must be back at 0 for the next launch.
    let (g, c) = (gpu(), CpuBackend);
    let (n_heads, n_kv_heads, head_dim, page_size) = (9, 3, 64, 16);
    let lens = [1500u32, 40, 7, 300];
    let max_pages = 96; // 1,536 positions
    let pages = lens.len() * max_pages;
    let table: Vec<u32> = (0..lens.len() * max_pages)
        .map(|i| ((i * 37) % pages) as u32)
        .collect();
    let rows = lens.len();
    let q_len = rows * n_heads * head_dim;
    let cache = pages * page_size * n_kv_heads * head_dim;
    let (q, k, v) = (data(q_len, 21), data(cache, 22), data(cache, 23));
    let mut p = PagedAttention {
        n_heads,
        n_kv_heads,
        head_dim,
        page_size,
        max_pages,
        kernel: AttentionKernel::Reference,
        kv_dtype: Dtype::F32,
        rules: Default::default(),
    };
    let (gt, ct) = indices(&g, &table, pages as u32);
    let (gl, cl) = indices(&g, &lens, (max_pages * page_size + 1) as u32);
    let none = c.alloc_indices(0).unwrap();
    let gnone = g.alloc_indices(0).unwrap();
    for dtype in [Dtype::F32, Dtype::F16] {
        let stored = |x: &[f32]| -> Vec<f32> {
            match dtype {
                Dtype::F32 => x.to_vec(),
                Dtype::F16 => x.iter().map(|&v| round_to_f16(v)).collect(),
                Dtype::I8 | Dtype::I4 => unreachable!("int8 matrices have their own tests"),
            }
        };
        let (ks, vs) = (stored(&k), stored(&v));
        p.kv_dtype = dtype;
        p.kernel = AttentionKernel::Reference;
        let mut expected = vec![0.0; q_len];
        let mut scratch = vec![0.0; p.scratch(rows).unwrap()];
        c.paged_attention(
            &q,
            &ks,
            &vs,
            &p,
            &ct,
            &cl,
            &none,
            &mut scratch,
            &mut expected,
        )
        .unwrap();
        let (gq, gk, gv) = (
            up(&g, &q),
            g.upload_as(&ks, dtype).unwrap(),
            g.upload_as(&vs, dtype).unwrap(),
        );
        for kernel in [
            AttentionKernel::FlashDecode,
            AttentionKernel::BatchDecode,
            AttentionKernel::TensorDecode,
        ] {
            p.kernel = kernel;
            if !p.supported() {
                continue; // tensor-decode: f16 caches only
            }
            let mut scores = g.alloc(p.scratch(rows).unwrap()).unwrap();
            for launch in 0..4 {
                let mut out = g.alloc(q_len).unwrap();
                g.paged_attention(&gq, &gk, &gv, &p, &gt, &gl, &gnone, &mut scores, &mut out)
                    .unwrap();
                assert_close(
                    &format!("{kernel:?}, {} cache, launch {launch}", dtype.name()),
                    &down(&g, &out, q_len),
                    &expected,
                    TOL,
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn rope_write_kv_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    let l = QkvLayout {
        n_heads: 9,
        n_kv_heads: 3,
        head_dim: 64,
    };
    let rows = 5;
    let qkv = data(rows * l.width(), 31);
    let (positions, slots) = ([0u32, 7, 300, 2047, 15], [12u32, 0, 3, 19, 8]);
    let (gp, cp) = indices(&g, &positions, 4096);
    let (gs, cs) = indices(&g, &slots, 20);
    let cache = 20 * l.kv_dim();
    let mut gq = g.alloc(rows * l.q_dim()).unwrap();
    let (mut gk, mut gv) = (g.alloc(cache).unwrap(), g.alloc(cache).unwrap());
    g.rope_write_kv(
        &up(&g, &qkv),
        l,
        QkvPrep::none(),
        &gp,
        1e5,
        &gs,
        &mut gq,
        &mut gk,
        &mut gv,
        Dtype::F32,
    )
    .unwrap();
    let mut cq = vec![0.0; rows * l.q_dim()];
    let (mut ck, mut cv) = (vec![0.0; cache], vec![0.0; cache]);
    c.rope_write_kv(
        &qkv,
        l,
        QkvPrep::none(),
        &cp,
        1e5,
        &cs,
        &mut cq,
        &mut ck,
        &mut cv,
        Dtype::F32,
    )
    .unwrap();
    assert_close(
        "rope_write_kv q",
        &down(&g, &gq, rows * l.q_dim()),
        &cq,
        TOL,
    );
    assert_close("rope_write_kv k", &down(&g, &gk, cache), &ck, TOL);
    assert_close("rope_write_kv v", &down(&g, &gv, cache), &cv, 0.0);
    // Half caches take it only when told so.
    let (mut hk, mut hv) = (
        g.alloc_as(cache, Dtype::F16).unwrap(),
        g.alloc_as(cache, Dtype::F16).unwrap(),
    );
    let gqkv = up(&g, &qkv);
    assert!(
        g.rope_write_kv(
            &gqkv,
            l,
            QkvPrep::none(),
            &gp,
            1e5,
            &gs,
            &mut gq,
            &mut hk,
            &mut hv,
            Dtype::F32
        )
        .is_err()
    );
    g.rope_write_kv(
        &gqkv,
        l,
        QkvPrep::none(),
        &gp,
        1e5,
        &gs,
        &mut gq,
        &mut hk,
        &mut hv,
        Dtype::F16,
    )
    .unwrap();
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn swiglu_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    for (rows, ff) in [(1, 1), (3, 1536), (17, 257)] {
        let gu = data(rows * 2 * ff, 41);
        let mut out = g.alloc(rows * ff).unwrap();
        g.swiglu(&up(&g, &gu), ff, rows, &mut out).unwrap();
        let mut expected = vec![0.0; rows * ff];
        c.swiglu(&gu, ff, rows, &mut expected).unwrap();
        assert_close(
            &format!("swiglu {rows}x{ff}"),
            &down(&g, &out, rows * ff),
            &expected,
            TOL,
        );
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn rope_write_kv_with_bias_and_qk_norm_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    // Qwen2 shapes (bias, head of 64) and Qwen3 shapes (QK-norm, heads of 128
    // and of 64), each with and without the norm where the head allows;
    // Qwen3.5's, rotary over a quarter of the head (0: the whole head);
    // Ministral 3's: YaRN's table of frequencies, its scale on cos and sin,
    // and Llama 4's query scale (an original length of 16, so that the
    // positions 31 and 1000 are scaled), without and with QK-norm; and
    // Gemma 4's: heads of 256 and 512 with the value norm, the global ones
    // turning 64 of their 256 pairs, and a layer of queries alone (it reads
    // another layer's keys and values); linear RoPE scaling (Gemma 3 4B's
    // global layers: 8) with and without the norm. Each that turns whole heads, or
    // a part of them, as plain RoPE does also by three positions a row (Qwen's
    // pictures), its pairs in turns and section by section.
    for (heads, kv_heads, head_dim, bias, norm, rotary, yarn, pairs, v_norm, factor) in [
        (14, 2, 64, true, false, 0, false, 0, false, 0.0),
        (16, 8, 128, false, true, 0, false, 0, false, 0.0),
        (4, 2, 64, true, true, 0, false, 0, false, 0.0),
        (3, 1, 32, false, true, 0, false, 0, false, 0.0),
        (8, 2, 256, false, true, 64, false, 0, false, 0.0),
        (4, 2, 32, false, true, 8, false, 0, false, 0.0),
        (32, 8, 128, false, false, 0, true, 0, false, 0.0),
        (4, 2, 64, false, true, 0, true, 0, false, 0.0),
        (8, 1, 256, false, true, 0, false, 0, true, 0.0),
        (8, 2, 512, false, true, 0, false, 64, true, 0.0),
        (8, 0, 512, false, true, 0, false, 64, true, 0.0),
        (8, 4, 256, false, true, 0, false, 0, false, 8.0),
        (14, 2, 64, true, false, 0, false, 0, false, 8.0),
    ] {
        let l = QkvLayout {
            n_heads: heads,
            n_kv_heads: kv_heads,
            head_dim,
        };
        let rows = 4;
        let qkv = data(rows * l.width(), 51);
        let b = data(l.width(), 52);
        let (qn, kn) = (data(head_dim, 53), data(head_dim, 54));
        let (positions, slots) = ([0u32, 9, 1000, 31], [5u32, 0, 2, 7]);
        let turned = if rotary > 0 { rotary } else { head_dim } / 2;
        let sections = [turned - 2 * (turned / 3), turned / 3, turned / 3];
        let plain = !yarn && pairs == 0;
        for axes in [None, Some(true), Some(false)] {
            if axes.is_some() && !plain {
                continue;
            }
            let axes = axes.map(|interleaved| RopeAxes {
                sections,
                interleaved,
            });
            // A row's places in time, down and across.
            let each = |&p: &u32| match axes {
                Some(_) => vec![p, p + 3, 2 * p + 1],
                None => vec![p],
            };
            let positions: Vec<u32> = positions.iter().flat_map(each).collect();
            let (gp, cp) = indices(&g, &positions, 4096);
            let (gs, cs) = indices(&g, &slots, 8);
            let cache = (8 * l.kv_dim()).max(1);
            let (gb, gqn, gkn) = (up(&g, &b), up(&g, &qn), up(&g, &kn));
            let freqs: Vec<f32> = (0..head_dim / 2)
                .map(|i| 1.0 / (1.0 + i as f32 * 37.0))
                .collect();
            let gfreqs = up(&g, &freqs);
            let (scale, query_scale) = if yarn {
                (1.25, Some((0.1, 16.0)))
            } else {
                (1.0, None)
            };
            let gprep = QkvPrep {
                bias: bias.then_some(&gb),
                q_norm: norm.then_some(&gqn),
                k_norm: (norm && kv_heads > 0).then_some(&gkn),
                norm_eps: 1e-6,
                rotary_dim: rotary,
                inv_freq: yarn.then_some(&gfreqs),
                rope_scale: scale,
                query_scale,
                rope_pairs: pairs,
                v_norm,
                rope_factor: factor,
                axes,
            };
            let cprep = QkvPrep {
                bias: bias.then_some(&b),
                q_norm: norm.then_some(&qn),
                k_norm: (norm && kv_heads > 0).then_some(&kn),
                norm_eps: 1e-6,
                rotary_dim: rotary,
                inv_freq: yarn.then_some(&freqs),
                rope_scale: scale,
                query_scale,
                rope_pairs: pairs,
                v_norm,
                rope_factor: factor,
                axes,
            };
            let mut gq = g.alloc(rows * l.q_dim()).unwrap();
            let (mut gk, mut gv) = (g.alloc(cache).unwrap(), g.alloc(cache).unwrap());
            g.rope_write_kv(
                &up(&g, &qkv),
                l,
                gprep,
                &gp,
                1e6,
                &gs,
                &mut gq,
                &mut gk,
                &mut gv,
                Dtype::F32,
            )
            .unwrap();
            let mut cq = vec![0.0; rows * l.q_dim()];
            let (mut ck, mut cv) = (vec![0.0; cache], vec![0.0; cache]);
            c.rope_write_kv(
                &qkv,
                l,
                cprep,
                &cp,
                1e6,
                &cs,
                &mut cq,
                &mut ck,
                &mut cv,
                Dtype::F32,
            )
            .unwrap();
            let what = format!(
                "{heads}/{kv_heads} heads of {head_dim}, bias {bias}, norm {norm}, rotary {rotary}, \
             yarn {yarn}, pairs {pairs}, value norm {v_norm}, factor {factor}"
            );
            assert_close(
                &format!("{what}: q"),
                &down(&g, &gq, rows * l.q_dim()),
                &cq,
                TOL,
            );
            assert_close(&format!("{what}: k"), &down(&g, &gk, cache), &ck, TOL);
            assert_close(&format!("{what}: v"), &down(&g, &gv, cache), &cv, TOL);
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_decode_kernels_match_the_cpu_with_many_long_sequences() {
    // 96 sequences decoding at 300 to 1,000 tokens, Qwen2.5-1.5B's, Qwen3-4B's
    // and Gemma 4 12B's wide head shapes, f32 and f16 caches: the shape where batch-decode
    // is meant to win, with the scratch as small as the bound allows.
    let (g, c) = (gpu(), CpuBackend);
    for (n_heads, n_kv_heads, head_dim) in [(12, 2, 128), (32, 8, 128), (16, 1, 512)] {
        let (page_size, max_pages, rows) = (16, 64, 96);
        let lens: Vec<u32> = (0..rows as u32).map(|r| 300 + (r * 97) % 700).collect();
        let pages = rows * max_pages;
        let table: Vec<u32> = (0..pages).map(|i| ((i * 53) % pages) as u32).collect();
        let q_len = rows * n_heads * head_dim;
        let cache = pages * page_size * n_kv_heads * head_dim;
        let (q, k, v) = (data(q_len, 61), data(cache, 62), data(cache, 63));
        let (gt, ct) = indices(&g, &table, pages as u32);
        let (gl, cl) = indices(&g, &lens, (max_pages * page_size + 1) as u32);
        let none = c.alloc_indices(0).unwrap();
        let gnone = g.alloc_indices(0).unwrap();
        for dtype in [Dtype::F32, Dtype::F16] {
            let stored = |x: &[f32]| -> Vec<f32> {
                match dtype {
                    Dtype::F32 => x.to_vec(),
                    Dtype::F16 => x.iter().map(|&v| round_to_f16(v)).collect(),
                    Dtype::I8 | Dtype::I4 => unreachable!("int8 matrices have their own tests"),
                }
            };
            let (ks, vs) = (stored(&k), stored(&v));
            let mut p = PagedAttention {
                n_heads,
                n_kv_heads,
                head_dim,
                page_size,
                max_pages,
                kernel: AttentionKernel::Reference,
                kv_dtype: dtype,
                rules: Default::default(),
            };
            let mut expected = vec![0.0; q_len];
            let mut scratch = vec![0.0; p.scratch(rows).unwrap()];
            c.paged_attention(
                &q,
                &ks,
                &vs,
                &p,
                &ct,
                &cl,
                &none,
                &mut scratch,
                &mut expected,
            )
            .unwrap();
            let (gk, gv, gq) = (
                g.upload_as(&ks, dtype).unwrap(),
                g.upload_as(&vs, dtype).unwrap(),
                up(&g, &q),
            );
            for kernel in [
                AttentionKernel::FlashDecode,
                AttentionKernel::BatchDecode,
                AttentionKernel::TensorDecode,
            ] {
                p.kernel = kernel;
                if !p.supported() {
                    continue; // tensor-decode: f16 caches only
                }
                let mut scores = g.alloc(p.scratch(rows).unwrap()).unwrap();
                let mut out = g.alloc(q_len).unwrap();
                g.paged_attention(&gq, &gk, &gv, &p, &gt, &gl, &gnone, &mut scores, &mut out)
                    .unwrap();
                let what = format!(
                    "{kernel:?}, {n_heads}/{n_kv_heads} heads, {} cache, 96 rows",
                    dtype.name()
                );
                assert_close(&what, &down(&g, &out, q_len), &expected, TOL);
            }
        }
    }
}

/// Gemma's score rules on every kernel that has them: sliding windows
/// shorter and longer than the rows, soft-capping small enough to bite, and a
/// scale of its own; heads of 256 (Gemma's) and 128, groups of 1, 4 and 8,
/// f32 and f16 caches (tensor-decode and tensor-prefill: f16 only). Kernels
/// that take windows alone refuse the rest.
#[test]
#[ignore = "needs a CUDA GPU"]
fn the_score_rules_match_the_cpu() {
    use attunellm_core::ScoreRules;
    let (g, c) = (gpu(), CpuBackend);
    let rules = |window, ranged, softcap, scale| ScoreRules {
        window,
        ranged,
        softcap,
        scale,
    };
    let rule_sets = [
        rules(7, false, 0.0, 0.0),
        rules(0, false, 2.0, 0.0),
        rules(40, false, 3.0, 1.0),
        rules(300, false, 0.0, 0.0625),
        rules(0, true, 0.0, 0.0625),
        rules(0, true, 3.0, 0.0),
    ];
    for (n_heads, n_kv_heads, head_dim) in [
        (8, 2, 256),
        (24, 4, 256), // Qwen3.6 27B's
        (4, 1, 256),
        (8, 1, 256),
        (8, 8, 128),
    ] {
        let (page_size, max_pages) = (16, 40);
        // Prefill-like rows (lengths 1..) and decode rows of up to 600.
        let lens: Vec<u32> = [1u32, 5, 7, 8, 33, 64, 257, 300, 301, 599, 600]
            .into_iter()
            .collect();
        let rows = lens.len();
        let pages = rows * max_pages;
        let table: Vec<u32> = (0..pages).map(|i| ((i * 37) % pages) as u32).collect();
        let q_len = rows * n_heads * head_dim;
        let cache = pages * page_size * n_kv_heads * head_dim;
        let (q, k, v) = (data(q_len, 71), data(cache, 72), data(cache, 73));
        let (gt, ct) = indices(&g, &table, pages as u32);
        // A row's range starts anywhere, at its last position at the latest.
        let starts = lens
            .iter()
            .enumerate()
            .map(|(i, n)| (n - 1) * (i as u32 % 4) / 3);
        let ranges: Vec<u32> = lens.iter().copied().chain(starts).collect();
        let most = (max_pages * page_size + 1) as u32;
        let (plain, ranged) = (indices(&g, &lens, most), indices(&g, &ranges, most));
        let none = c.alloc_indices(0).unwrap();
        for dtype in [Dtype::F32, Dtype::F16] {
            let stored = |x: &[f32]| -> Vec<f32> {
                match dtype {
                    Dtype::F32 => x.to_vec(),
                    Dtype::F16 => x.iter().map(|&v| round_to_f16(v)).collect(),
                    Dtype::I8 | Dtype::I4 => unreachable!("int8 matrices have their own tests"),
                }
            };
            let (ks, vs) = (stored(&k), stored(&v));
            let (gk, gv, gq) = (
                g.upload_as(&ks, dtype).unwrap(),
                g.upload_as(&vs, dtype).unwrap(),
                up(&g, &q),
            );
            for rules in rule_sets {
                let (gl, cl) = if rules.ranged { &ranged } else { &plain };
                let mut p = PagedAttention {
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    page_size,
                    max_pages,
                    kernel: AttentionKernel::Reference,
                    kv_dtype: dtype,
                    rules,
                };
                let mut expected = vec![0.0; q_len];
                let mut scratch = vec![0.0; p.scratch(rows).unwrap()];
                c.paged_attention(
                    &q,
                    &ks,
                    &vs,
                    &p,
                    &ct,
                    cl,
                    &none,
                    &mut scratch,
                    &mut expected,
                )
                .unwrap();
                for kernel in AttentionKernel::ALL {
                    p.kernel = kernel;
                    // Neither takes a cap, and tiled no scale.
                    let refused = match kernel {
                        AttentionKernel::Tiled => !rules.plain_scores(),
                        AttentionKernel::TensorPrefill => rules.softcap != 0.0,
                        _ => false,
                    };
                    if refused {
                        assert!(!p.supported(), "{kernel:?} has no {rules:?}");
                        continue;
                    }
                    if !p.supported() {
                        continue;
                    }
                    // Each row is a sequence of its own, so a tile of its own.
                    let mut tiles = Vec::new();
                    attention_tiles(std::iter::repeat_n(1, rows), p.tile_rows(), &mut tiles);
                    let (gtiles, _) = indices(&g, &tiles, rows as u32 + 1);
                    let mut scores = g.alloc(p.scratch(rows).unwrap().max(1)).unwrap();
                    let mut out = g.alloc(q_len).unwrap();
                    g.paged_attention(&gq, &gk, &gv, &p, &gt, gl, &gtiles, &mut scores, &mut out)
                        .unwrap();
                    let what = format!(
                        "{kernel:?}, {n_heads}/{n_kv_heads} heads of {head_dim}, {} cache, {rules:?}",
                        dtype.name()
                    );
                    assert_close(&what, &down(&g, &out, q_len), &expected, TOL);
                }
            }
        }
    }
    // Soft-capping logits; Gemma 4's products, scalars and half tables.
    let (x, y) = (data(1000, 74), data(1000, 75));
    let mut want = x.clone();
    c.softcap(&mut want, 1000, 0.5).unwrap();
    let mut gx = up(&g, &x);
    g.softcap(&mut gx, 1000, 0.5).unwrap();
    assert_close("softcap", &down(&g, &gx, 1000), &want, TOL);
    let mut want = x.clone();
    c.mul(&mut want, &y, 999).unwrap();
    c.scale(&mut want, 998, 0.37).unwrap();
    let mut gx = up(&g, &x);
    g.mul(&mut gx, &up(&g, &y), 999).unwrap();
    g.scale(&mut gx, 998, 0.37).unwrap();
    assert_close("mul, scale", &down(&g, &gx, 1000), &want, TOL);
    let table: Vec<f32> = data(40 * 25, 76).iter().map(|&v| round_to_f16(v)).collect();
    let ids = [3u32, 39, 0, 3];
    let (gi, ci) = indices(&g, &ids, 40);
    let mut want = vec![0.0; 4 * 25];
    c.gather_rows(&table, 25, &ci, &mut want).unwrap();
    let mut got = g.alloc(4 * 25).unwrap();
    g.gather_rows(&g.upload_as(&table, Dtype::F16).unwrap(), 25, &gi, &mut got)
        .unwrap();
    assert_close("gather from halves", &down(&g, &got, 100), &want, 0.0);
    // Gemma 3n: AltUp's mixing (4 sources, with and without a base),
    // magnitude matching and activation sparsity.
    let (rows, width) = (37, 300);
    let srcs: Vec<Vec<f32>> = (0..4).map(|i| data(rows * width, 80 + i)).collect();
    let coefs = data(rows * 16, 84);
    let base = data(rows * width, 85);
    let (gs, gc, gb): (Vec<CudaBuffer>, _, _) = (
        srcs.iter().map(|s| up(&g, s)).collect(),
        up(&g, &coefs),
        up(&g, &base),
    );
    for (count, at, add, with_base) in [(4, 4, 0.0, true), (1, 2, 1.0, false), (2, 14, 0.5, true)] {
        let mix = attunellm_core::RowMix {
            rows,
            width,
            stride: 16,
            at,
            add,
        };
        let csrc: Vec<&Vec<f32>> = srcs.iter().take(count).collect();
        let gsrc: Vec<&CudaBuffer> = gs.iter().take(count).collect();
        let mut want = vec![0.0; rows * width];
        c.mix_rows(&csrc, &coefs, mix, with_base.then_some(&base), &mut want)
            .unwrap();
        let mut got = g.alloc(rows * width).unwrap();
        g.mix_rows(&gsrc, &gc, mix, with_base.then_some(&gb), &mut got)
            .unwrap();
        assert_close(
            &format!("mix_rows {count} at {at}"),
            &down(&g, &got, rows * width),
            &want,
            TOL,
        );
    }
    let mut want = srcs[0].clone();
    c.match_magnitude(&mut want, &srcs[1], rows, width, 1e-5)
        .unwrap();
    let mut got = up(&g, &srcs[0]);
    g.match_magnitude(&mut got, &gs[1], rows, width, 1e-5)
        .unwrap();
    assert_close("match_magnitude", &down(&g, &got, rows * width), &want, TOL);
    let mut want = srcs[2].clone();
    c.gaussian_topk(&mut want, rows, 250, width, 1.6448536)
        .unwrap();
    let mut got = up(&g, &srcs[2]);
    g.gaussian_topk(&mut got, rows, 250, width, 1.6448536)
        .unwrap();
    assert_close("gaussian_topk", &down(&g, &got, rows * width), &want, TOL);
}

/// Encoder windows (an audio encoder's, an embedding model's): every row of
/// a window attends to all of it. The tensor-prefill kernel against the CPU,
/// with windows longer than a tile, shorter than a warp's 16 rows and of one
/// row, with grouped heads of 128, MMS-1B's heads of 80 and grouped heads of
/// 96; then Whisper large-v3's two windows of 1,500 rows over 20 heads and
/// MMS-1B's two of 1,999 over 16 heads of 80 against the tiled kernel, with
/// both timed.
#[test]
#[ignore = "needs a CUDA GPU"]
fn tensor_prefill_matches_the_cpu_on_encoder_windows() {
    let (g, c) = (gpu(), CpuBackend);
    // (heads, KV heads, head_dim, windows, compared with the CPU).
    type Shape = (usize, usize, usize, Vec<usize>, bool);
    let shapes: Vec<Shape> = vec![
        (4, 4, 64, vec![1500, 104, 37, 1], true),
        (16, 4, 128, vec![100, 64, 65, 15], true),
        // MMS-1B's heads of 80 and a grouped 96: the two-tile tail load.
        (16, 16, 80, vec![300, 77, 9, 1], true),
        (8, 2, 96, vec![130, 64, 3], true),
        (20, 20, 64, vec![1500, 1500], false),
        // MMS-1B's 40 s windows (1,999 rows) over 16 heads of 80.
        (16, 16, 80, vec![1999, 1999], false),
    ];
    let page_size = 16;
    for (n_heads, n_kv_heads, head_dim, windows, on_cpu) in shapes {
        let max_pages = windows.iter().max().unwrap().div_ceil(page_size);
        // Each window's pages one after another, as the encoders lay them out.
        let (mut table, mut lens, mut pages) = (Vec::new(), Vec::new(), 0);
        for &w in &windows {
            let n = w.div_ceil(page_size);
            for _ in 0..w {
                table.extend((pages..pages + n).map(|p| p as u32));
                table.resize(table.len() + max_pages - n, 0);
                lens.push(w as u32);
            }
            pages += n;
        }
        let rows = lens.len();
        let mut p = PagedAttention {
            n_heads,
            n_kv_heads,
            head_dim,
            page_size,
            max_pages,
            kernel: AttentionKernel::Reference,
            kv_dtype: Dtype::F16,
            rules: Default::default(),
        };
        let q_len = rows * n_heads * head_dim;
        let cache = pages * page_size * n_kv_heads * head_dim;
        let half = |x: Vec<f32>| -> Vec<f32> { x.into_iter().map(round_to_f16).collect() };
        let (q, k, v) = (
            data(q_len, 21),
            half(data(cache, 22)),
            half(data(cache, 23)),
        );
        let (gt, ct) = indices(&g, &table, pages as u32);
        let (gl, cl) = indices(&g, &lens, (max_pages * page_size + 1) as u32);
        let (gq, gk, gv) = (
            up(&g, &q),
            g.upload_as(&k, Dtype::F16).unwrap(),
            g.upload_as(&v, Dtype::F16).unwrap(),
        );
        let what = format!("{n_heads}/{n_kv_heads} heads of {head_dim}, windows {windows:?}");
        let mut run = |kernel: AttentionKernel| -> (Vec<f32>, f64) {
            p.kernel = kernel;
            assert!(p.supported(), "{kernel:?} for {what}");
            let mut tile_values = Vec::new();
            attention_tiles(windows.iter().copied(), p.tile_rows(), &mut tile_values);
            let (gtiles, _) = indices(&g, &tile_values, rows as u32 + 1);
            let mut scores = g.alloc(p.scratch(rows).unwrap().max(1)).unwrap();
            let mut out = g.alloc(q_len).unwrap();
            let mut call = |out: &mut CudaBuffer| {
                g.paged_attention(&gq, &gk, &gv, &p, &gt, &gl, &gtiles, &mut scores, out)
                    .unwrap();
                down(&g, out, 1) // waits for the kernel
            };
            call(&mut out);
            let start = std::time::Instant::now();
            for _ in 0..5 {
                call(&mut out);
            }
            let ms = start.elapsed().as_secs_f64() * 1e3 / 5.0;
            (down(&g, &out, q_len), ms)
        };
        let (tensor, tensor_ms) = run(AttentionKernel::TensorPrefill);
        let (tiled, tiled_ms) = run(AttentionKernel::Tiled);
        println!("{what}: tensor-prefill {tensor_ms:.2} ms, tiled {tiled_ms:.2} ms");
        if on_cpu {
            p.kernel = AttentionKernel::Reference;
            let mut expected = vec![0.0; q_len];
            let mut cpu_scores = vec![0.0; p.scratch(rows).unwrap()];
            let no_tiles = c.alloc_indices(0).unwrap();
            c.paged_attention(
                &q,
                &k,
                &v,
                &p,
                &ct,
                &cl,
                &no_tiles,
                &mut cpu_scores,
                &mut expected,
            )
            .unwrap();
            assert_close(&format!("tensor-prefill, {what}"), &tensor, &expected, TOL);
            assert_close(&format!("tiled, {what}"), &tiled, &expected, TOL);
        } else {
            assert_close(
                &format!("tensor-prefill against tiled, {what}"),
                &tensor,
                &tiled,
                TOL,
            );
        }
    }
}

/// FastConformer's ops against the CPU: ReLU and SiLU, the depthwise
/// convolutions (over time within windows of 7, 1 and 12 rows; over images
/// at stride 2), and relative-position attention in the same windows.
#[test]
#[ignore = "needs a CUDA GPU"]
fn the_conformer_ops_match_the_cpu() {
    use attunellm_core::{Activation, Conv2d, RelPosAttention};
    let (g, c) = (gpu(), CpuBackend);
    let n = 1000;
    for act in [Activation::Relu, Activation::Silu] {
        let x = data(n, 31);
        let mut cx = x.clone();
        c.activate(&mut cx, n, act).unwrap();
        let mut gx = up(&g, &x);
        g.activate(&mut gx, n, act).unwrap();
        assert_close(&format!("{act:?}"), &down(&g, &gx, n), &cx, TOL);
    }
    // GroupNorm with a group per channel: 300 rows of 24.
    let (rows, ch) = (300, 24);
    let (x, wt, bs) = (data(rows * ch, 38), data(ch, 39), data(ch, 40));
    let mut want = vec![0.0; rows * ch];
    c.channel_norm(&x, rows, ch, &wt, &bs, 1e-5, &mut want)
        .unwrap();
    let mut got = g.alloc(rows * ch).unwrap();
    g.channel_norm(
        &up(&g, &x),
        rows,
        ch,
        &up(&g, &wt),
        &up(&g, &bs),
        1e-5,
        &mut got,
    )
    .unwrap();
    assert_close("channel_norm", &down(&g, &got, rows * ch), &want, TOL);
    // A grouped convolution, even kernel, windows of 9 and 14 rows.
    let (rows, ch, groups, k) = (23, 32, 4, 8);
    let mut bounds = vec![];
    for (first, end) in [(0u32, 9u32), (9, 23)] {
        for _ in first..end {
            bounds.extend([first, end]);
        }
    }
    let (gb, cb) = indices(&g, &bounds, rows as u32 + 1);
    let (x, wt, bs) = (
        data(rows * ch, 41),
        data(ch * (ch / groups) * k, 42),
        data(ch, 43),
    );
    let mut want = vec![0.0; rows * ch];
    c.grouped_conv1d(&x, &wt, &bs, rows, ch, groups, k, &cb, &mut want)
        .unwrap();
    let mut got = g.alloc(rows * ch).unwrap();
    g.grouped_conv1d(
        &up(&g, &x),
        &up(&g, &wt),
        &up(&g, &bs),
        rows,
        ch,
        groups,
        k,
        &gb,
        &mut got,
    )
    .unwrap();
    assert_close("grouped_conv1d", &down(&g, &got, rows * ch), &want, TOL);
    // As MMS's positional convolution: 80 inputs a group, kernel 128, rows in
    // several tiles and two windows (the tiled kernel's chunks and edges).
    let (rows, ch, groups, k) = (150, 160, 2, 128);
    let mut bounds = vec![];
    for (first, end) in [(0u32, 70u32), (70, 150)] {
        for _ in first..end {
            bounds.extend([first, end]);
        }
    }
    let (gb, cb) = indices(&g, &bounds, rows as u32 + 1);
    let (x, wt, bs) = (
        data(rows * ch, 44),
        data(ch * (ch / groups) * k, 45),
        data(ch, 46),
    );
    let mut want = vec![0.0; rows * ch];
    c.grouped_conv1d(&x, &wt, &bs, rows, ch, groups, k, &cb, &mut want)
        .unwrap();
    let mut got = g.alloc(rows * ch).unwrap();
    g.grouped_conv1d(
        &up(&g, &x),
        &up(&g, &wt),
        &up(&g, &bs),
        rows,
        ch,
        groups,
        k,
        &gb,
        &mut got,
    )
    .unwrap();
    assert_close(
        "grouped_conv1d n 80",
        &down(&g, &got, rows * ch),
        &want,
        TOL,
    );
    // An LSTM cell step: 5 rows of 48 units.
    let (rows, hidden) = (5, 48);
    let (gates, c0, h0) = (
        data(rows * 4 * hidden, 35),
        data(rows * hidden, 36),
        data(rows * hidden, 37),
    );
    let (mut cc, mut ch) = (c0.clone(), h0.clone());
    c.lstm_cell(&gates, rows, hidden, &mut cc, &mut ch).unwrap();
    let (gg, mut gc, mut gh) = (up(&g, &gates), up(&g, &c0), up(&g, &h0));
    g.lstm_cell(&gg, rows, hidden, &mut gc, &mut gh).unwrap();
    assert_close("lstm c", &down(&g, &gc, rows * hidden), &cc, TOL);
    assert_close("lstm h", &down(&g, &gh, rows * hidden), &ch, TOL);
    // Windows of 7, 1 and 12 rows.
    let windows = [7usize, 1, 12];
    let rows: usize = windows.iter().sum();
    let mut bounds = Vec::new();
    let mut first = 0;
    for &w in &windows {
        for _ in 0..w {
            bounds.extend([first as u32, (first + w) as u32]);
        }
        first += w;
    }
    let (gb, cb) = indices(&g, &bounds, rows as u32 + 1);
    let (channels, kernel) = (24, 9);
    let (x, w, bias) = (
        data(rows * channels, 32),
        data(channels * kernel, 33),
        data(channels, 34),
    );
    let mut want = vec![0.0; rows * channels];
    c.depthwise_conv1d(&x, &w, &bias, rows, channels, kernel, &cb, &mut want)
        .unwrap();
    let mut got = g.alloc(rows * channels).unwrap();
    g.depthwise_conv1d(
        &up(&g, &x),
        &up(&g, &w),
        &up(&g, &bias),
        rows,
        channels,
        kernel,
        &gb,
        &mut got,
    )
    .unwrap();
    assert_close(
        "depthwise_conv1d",
        &down(&g, &got, rows * channels),
        &want,
        TOL,
    );

    let conv = Conv2d {
        rows: 37,
        cols: 20,
        channels: 16,
        kernel: 3,
        stride: 2,
        pad: [[1, 1]; 2],
    };
    let (orows, ocols) = conv.out_shape().unwrap();
    let batch = 2;
    let x2 = data(batch * conv.rows * conv.cols * conv.channels, 35);
    let w2 = data(conv.channels * 9, 36);
    let b2 = data(conv.channels, 37);
    let len = batch * orows * ocols * conv.channels;
    let mut want2 = vec![0.0; len];
    c.depthwise_conv2d(&x2, &w2, &b2, conv, batch, &mut want2)
        .unwrap();
    let mut got2 = g.alloc(len).unwrap();
    g.depthwise_conv2d(
        &up(&g, &x2),
        &up(&g, &w2),
        &up(&g, &b2),
        conv,
        batch,
        &mut got2,
    )
    .unwrap();
    assert_close("depthwise_conv2d", &down(&g, &got2, len), &want2, TOL);

    for (head_dim, cap) in [(64, 0.0), (128, 0.0), (128, 2.0)] {
        let a = RelPosAttention {
            rows,
            heads: 4,
            head_dim,
            positions: 2 * 12 - 1,
            cap,
        };
        let width = a.width();
        let (qkv, p, u, v) = (
            data(rows * 3 * width, 38),
            data(a.positions * width, 39),
            data(width, 40),
            data(width, 41),
        );
        let mut want = vec![0.0; rows * width];
        c.rel_pos_attention(&qkv, &p, &u, &v, a, &cb, &mut want)
            .unwrap();
        let mut got = g.alloc(rows * width).unwrap();
        g.rel_pos_attention(
            &up(&g, &qkv),
            &up(&g, &p),
            &up(&g, &u),
            &up(&g, &v),
            a,
            &gb,
            &mut got,
        )
        .unwrap();
        assert_close(
            &format!("rel_pos_attention, heads of {head_dim}, capped at {cap}"),
            &down(&g, &got, rows * width),
            &want,
            TOL,
        );
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn copy_within_moves_a_page_in_f32_and_f16() {
    // A KV page copy: 6 values from 2 to 9, as on the CPU, in either storage.
    let g = gpu();
    let v: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let mut want = v.clone();
    CpuBackend.copy_within(&mut want, 2, 9, 6).unwrap();
    for dtype in [Dtype::F32, Dtype::F16] {
        let mut b = g.upload_as(&v, dtype).unwrap();
        g.copy_within(&mut b, 2, 9, 6).unwrap();
        // Halves have no download of their own: as a 16 x 1 matrix times 1.
        let got = match dtype {
            Dtype::F16 => {
                let mut out = g.alloc(16).unwrap();
                g.matmul(&b, &up(&g, &[1.0]), 1, 1, &mut out).unwrap();
                down(&g, &out, 16)
            }
            _ => down(&g, &b, 16),
        };
        assert_eq!(got, want, "{dtype:?}");
        // Overlapping or outside ranges are refused.
        assert!(g.copy_within(&mut b, 2, 5, 6).is_err());
        assert!(g.copy_within(&mut b, 2, 11, 6).is_err());
    }
}

/// Pages of a KV cache to the host's memory and back to other pages, in
/// every storage: read by attention, they give what the first pages gave.
#[test]
#[ignore = "needs a CUDA GPU"]
fn cache_pages_go_to_the_host_and_come_back() {
    let g = gpu();
    let l = QkvLayout {
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
    };
    let (rows, slots) = (32, 128); // 2 pages of 16, of 8
    let page = 16 * l.kv_dim();
    let qkv: Vec<f32> = (0..rows * l.width())
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
        .collect();
    let at: Vec<u32> = (0..rows as u32).collect();
    let mut positions = g.alloc_indices(rows).unwrap();
    g.write_indices(&at, slots as u32, &mut positions).unwrap();
    for dtype in Dtype::ALL {
        let (keys, values) = dtype.cache_pair();
        let alloc = |dtype| {
            g.alloc_cache(slots, l.n_kv_heads, l.head_dim, dtype)
                .unwrap()
        };
        let (mut k, mut v) = (alloc(keys), alloc(values));
        let mut q = g.alloc(rows * l.q_dim()).unwrap();
        g.rope_write_kv(
            &up(&g, &qkv),
            l,
            QkvPrep::none(),
            &positions,
            1e4,
            &positions,
            &mut q,
            &mut k,
            &mut v,
            dtype,
        )
        .unwrap();
        let read = |k: &CudaBuffer, v: &CudaBuffer, pages: [u32; 2]| {
            let p = PagedAttention {
                n_heads: l.n_heads,
                n_kv_heads: l.n_kv_heads,
                head_dim: l.head_dim,
                page_size: 16,
                max_pages: 2,
                kernel: AttentionKernel::Reference,
                kv_dtype: dtype,
                rules: ScoreRules::default(),
            };
            let mut table = g.alloc_indices(2 * rows).unwrap();
            g.write_indices(&pages.repeat(rows), 8, &mut table).unwrap();
            let mut lens = g.alloc_indices(rows).unwrap();
            let ends: Vec<u32> = (1..=rows as u32).collect();
            g.write_indices(&ends, 33, &mut lens).unwrap();
            let tiles = g.alloc_indices(0).unwrap();
            let mut scores = g.alloc(p.scratch(rows).unwrap()).unwrap();
            let mut out = g.alloc(rows * l.q_dim()).unwrap();
            g.paged_attention(&q, k, v, &p, &table, &lens, &tiles, &mut scores, &mut out)
                .unwrap();
            down(&g, &out, rows * l.q_dim())
        };
        let want = read(&k, &v, [0, 1]);
        let host = |dtype| {
            g.alloc_host_cache(48, l.n_kv_heads, l.head_dim, dtype)
                .unwrap()
        };
        let (mut hk, mut hv) = (host(keys), host(values));
        for (buffer, host) in [(&mut k, &mut hk), (&mut v, &mut hv)] {
            // Pages 0 and 1 to host pages 2 and 0, and those to 6 and 3.
            g.copy_cache(buffer, 0, host, 2 * page, page).unwrap();
            g.copy_cache(buffer, page, host, 0, page).unwrap();
            g.copy_cache(host, 2 * page, buffer, 6 * page, page)
                .unwrap();
            g.copy_cache(host, 0, buffer, 3 * page, page).unwrap();
            assert!(g.copy_cache(buffer, 0, host, 3 * page, page).is_err());
        }
        assert_eq!(read(&k, &v, [6, 3]), want, "{}", dtype.name());
        assert_ne!(read(&k, &v, [3, 6]), want, "{}", dtype.name());
    }
}

/// DiffusionGemma's two: probabilities from logits with what is chosen by
/// them, and the means of a table by those.
#[test]
#[ignore = "needs a CUDA GPU"]
fn rows_of_logits_soften_as_on_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    for (rows, vocab) in [(1, 1), (3, 96), (5, 257), (64, 49_152), (4, 262_144)] {
        for temperature in [0.4, 1.0] {
            let logits: Vec<f32> = data(rows * vocab, 61).iter().map(|v| v * 9.0).collect();
            let draws: Vec<f32> = (0..rows).map(|r| (r as f32 * 0.37) % 1.0).collect();
            let (mut want, mut spread) = (logits.clone(), vec![0.0; rows]);
            let mut ci = c.alloc_indices(2 * rows).unwrap();
            c.soften(
                &mut want,
                vocab,
                rows,
                temperature,
                &draws,
                &mut ci,
                &mut spread,
            )
            .unwrap();
            let (mut x, mut entropy) = (up(&g, &logits), g.alloc(rows).unwrap());
            let mut gi = g.alloc_indices(2 * rows).unwrap();
            g.soften(
                &mut x,
                vocab,
                rows,
                temperature,
                &up(&g, &draws),
                &mut gi,
                &mut entropy,
            )
            .unwrap();
            let name = format!("soften {rows}x{vocab} at {temperature}");
            let got = down(&g, &x, rows * vocab);
            assert_close(&name, &got, &want, TOL);
            assert_close(&name, &down(&g, &entropy, rows), &spread, 1e-3);
            let mut picks = vec![0; 2 * rows];
            g.read_indices(&gi, &mut picks).unwrap();
            for (r, (got, want)) in picks.chunks(2).zip(ci.values().chunks(2)).enumerate() {
                assert_eq!(got[0], want[0], "{name}: the likeliest of row {r}");
                // The same token, or one next to it where the draw falls on
                // the edge between two.
                if got[1] != want[1] {
                    let row = &x_row(&logits, vocab, r, temperature);
                    let upto = |t: u32| row[..=t as usize].iter().sum::<f64>();
                    let edge = upto(got[1].min(want[1])) - f64::from(draws[r]);
                    assert!(
                        edge.abs() < 1e-4,
                        "{name}: row {r} drew {got:?}, not {want:?}"
                    );
                }
            }
            // The means, by both forms of the table.
            let width = 48;
            if vocab > 60_000 {
                continue;
            }
            let table = data(vocab * width, 62);
            for dtype in [Dtype::F32, Dtype::F16] {
                let (ct, gt) = (
                    c.upload_as(&table, dtype).unwrap(),
                    g.upload_matrix(&table, width, dtype).unwrap(),
                );
                let mut want_mean = vec![0.0; rows * width];
                c.mix_table(&want, &ct, width, rows, &mut want_mean)
                    .unwrap();
                let mut mean = g.alloc(rows * width).unwrap();
                g.mix_table(&x, &gt, width, rows, &mut mean).unwrap();
                let tol = if dtype == Dtype::F32 { TOL } else { 3e-3 };
                let name = format!("mix_table {rows}x{vocab} {}", dtype.name());
                assert_close(&name, &down(&g, &mean, rows * width), &want_mean, tol);
            }
        }
    }
}

/// Row `r`'s probabilities, in double precision.
fn x_row(logits: &[f32], vocab: usize, r: usize, temperature: f32) -> Vec<f64> {
    let row = &logits[r * vocab..][..vocab];
    let max = row.iter().copied().fold(f32::MIN, f32::max);
    let weight = |v: &f32| (f64::from(v - max) / f64::from(temperature)).exp();
    let total: f64 = row.iter().map(weight).sum();
    row.iter().map(|v| weight(v) / total).collect()
}

/// RecurrentGemma's recurrent unit: one token a chunk, and chunks of several,
/// one of which starts its sequence, then a step that takes up their states.
#[test]
#[ignore = "needs a CUDA GPU"]
fn the_rg_lru_matches_the_cpu() {
    use attunellm_core::{RgLru, RgLruWeights};
    let (g, c) = (gpu(), CpuBackend);
    // The 9B's, the 2B's and a small one.
    for (width, blocks, taps) in [(4096, 16, 4), (2560, 10, 4), (48, 2, 3)] {
        let lru = RgLru {
            width,
            blocks,
            taps,
        };
        let small =
            |len: usize, seed| -> Vec<f32> { data(len, seed).iter().map(|v| v * 0.05).collect() };
        let weights = [
            data(width * taps, 41),
            small(width, 42),
            small(2 * width * lru.block(), 43),
            data(2 * width, 44),
            data(width, 45).iter().map(|v| -v.abs() - 0.01).collect(),
        ];
        let on_gpu = weights.each_ref().map(|w| up(&g, w));
        let slots = 4;
        let (conv, state) = (data(slots * lru.conv_state(), 46), data(slots * width, 47));
        let mut host = [conv.clone(), state.clone()];
        let mut device = [up(&g, &conv), up(&g, &state)];
        let steps: [(&[u32], usize); 3] = [
            (&[0, 7, 2, 1, 7, 5, 0, 0], 12),
            (&[0, 1, 2, 0, 1, 1, 0, 0, 2, 1, 3, 1], 3),
            (&[0, 40, 3, 0], 40),
        ];
        for (k, (spans, rows)) in steps.into_iter().enumerate() {
            let x = data(rows * width, 50 + k as u64);
            let mut hi = attunellm_core::HostIndices::new(spans.len());
            c.write_indices(spans, 1000, &mut hi).unwrap();
            let mut gi = g.alloc_indices(spans.len()).unwrap();
            g.write_indices(spans, 1000, &mut gi).unwrap();
            let (mut want, mut room) = (vec![0.0; rows * width], vec![0.0; lru.scratch(rows)]);
            let [hc, hs] = &mut host;
            let [conv, conv_bias, gates, gate_bias, decay] = &weights;
            let w = RgLruWeights {
                conv,
                conv_bias,
                gates,
                gate_bias,
                decay,
            };
            c.rg_lru(&x, lru, w, &hi, rows, hc, hs, &mut room, &mut want)
                .unwrap();
            let mut got = g.alloc(rows * width).unwrap();
            let mut room = g.alloc(lru.scratch(rows)).unwrap();
            let [dc, ds] = &mut device;
            let [conv, conv_bias, gates, gate_bias, decay] = &on_gpu;
            let w = RgLruWeights {
                conv,
                conv_bias,
                gates,
                gate_bias,
                decay,
            };
            g.rg_lru(&up(&g, &x), lru, w, &gi, rows, dc, ds, &mut room, &mut got)
                .unwrap();
            assert_close("rg_lru", &down(&g, &got, rows * width), &want, TOL);
            assert_close(
                "its inputs",
                &down(&g, dc, slots * lru.conv_state()),
                &host[0],
                TOL,
            );
            assert_close("its state", &down(&g, ds, slots * width), &host[1], TOL);
        }
    }
}
