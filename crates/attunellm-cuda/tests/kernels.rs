//! Every CUDA kernel against the CPU reference kernel, on sizes that do not
//! divide evenly into warps and blocks (the usual place for GPU bugs).
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

use attunellm_core::{AttentionParams, Backend, BackendError};
use attunellm_cpu::CpuBackend;
use attunellm_cuda::{CudaBackend, CudaBuffer};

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

/// The GPU adds in a different order than the CPU, so results differ in the
/// last bits. Relative to the size of the value, with a floor for tiny values.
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

/// On a T4 the largest difference seen was 9.6e-6 (matvec, 1,536 products
/// per row); 1e-4 leaves a tenfold margin while still catching any real bug,
/// which shows up as differences near 1.
const TOL: f32 = 1e-4;

#[test]
#[ignore = "needs a CUDA GPU"]
fn memory_round_trips_and_starts_at_zero() {
    let g = gpu();
    println!("{}", g.name());
    assert_eq!(down(&g, &g.alloc(1000).unwrap(), 1000), vec![0.0; 1000]);
    let v = data(1000, 1);
    assert_eq!(down(&g, &up(&g, &v), 1000), v);
    let mut dst = g.alloc(10).unwrap();
    g.copy(&up(&g, &v), 5, &mut dst, 3, 4).unwrap();
    assert_eq!(down(&g, &dst, 10)[3..7], v[5..9]);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn element_wise_kernels_match_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    for n in [1, 255, 256, 257, 10_000] {
        let (a, b) = (data(n, 2), data(n, 3));
        let mut out = g.alloc(n).unwrap();
        g.silu_mul(&up(&g, &a), &up(&g, &b), &mut out).unwrap();
        let mut expected = vec![0.0; n];
        c.silu_mul(&a, &b, &mut expected).unwrap();
        assert_close(
            &format!("silu_mul n={n}"),
            &down(&g, &out, n),
            &expected,
            TOL,
        );

        let mut x = up(&g, &a);
        g.add_in_place(&mut x, &up(&g, &b)).unwrap();
        let mut expected = a.clone();
        c.add_in_place(&mut expected, &b).unwrap();
        assert_close(&format!("add n={n}"), &down(&g, &x, n), &expected, TOL);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn rms_norm_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    for n in [1, 31, 576, 2049] {
        let (x, w) = (data(n, 4), data(n, 5));
        let mut out = g.alloc(n).unwrap();
        g.rms_norm(&up(&g, &x), &up(&g, &w), 1e-5, &mut out)
            .unwrap();
        let mut expected = vec![0.0; n];
        c.rms_norm(&x, &w, 1e-5, &mut expected).unwrap();
        assert_close(
            &format!("rms_norm n={n}"),
            &down(&g, &out, n),
            &expected,
            TOL,
        );
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn matvec_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    for (rows, cols) in [
        (1, 1),
        (3, 33),
        (9, 576),
        (576, 576),
        (1536, 576),
        (577, 1536),
    ] {
        let (w, x) = (data(rows * cols, 6), data(cols, 7));
        let mut out = g.alloc(rows).unwrap();
        g.matvec(&up(&g, &w), &up(&g, &x), &mut out).unwrap();
        let mut expected = vec![0.0; rows];
        c.matvec(&w, &x, &mut expected).unwrap();
        let what = format!("matvec {rows}x{cols}");
        assert_close(&what, &down(&g, &out, rows), &expected, TOL);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn rope_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    for (heads, dim, pos) in [
        (1, 2, 1),
        (4, 8, 100),
        (9, 64, 0),
        (9, 64, 7),
        (3, 64, 2047),
    ] {
        let x = data(heads * dim, 8);
        let mut on_gpu = up(&g, &x);
        g.rope(&mut on_gpu, heads, dim, pos, 100_000.0).unwrap();
        let mut expected = x.clone();
        c.rope(&mut expected, heads, dim, pos, 100_000.0).unwrap();
        let what = format!("rope {heads}x{dim} at {pos}");
        assert_close(&what, &down(&g, &on_gpu, heads * dim), &expected, TOL);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn attention_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    for (n_heads, n_kv_heads, head_dim, seq_len) in [
        (1, 1, 2, 1),
        (4, 2, 8, 3),
        (9, 3, 64, 1),
        (9, 3, 64, 300),
        (9, 3, 64, 2048),
    ] {
        let p = AttentionParams {
            n_heads,
            n_kv_heads,
            head_dim,
            seq_len,
        };
        let cached = seq_len * n_kv_heads * head_dim;
        let (q, k, v) = (
            data(n_heads * head_dim, 9),
            data(cached, 10),
            data(cached, 11),
        );
        let mut scores = g.alloc(n_heads * seq_len).unwrap();
        let mut out = g.alloc(n_heads * head_dim).unwrap();
        let (gk, gv) = (up(&g, &k), up(&g, &v));
        g.attention(&up(&g, &q), &gk, &gv, &p, &mut scores, &mut out)
            .unwrap();
        let mut cpu_scores = vec![0.0; n_heads * seq_len];
        let mut expected = vec![0.0; n_heads * head_dim];
        c.attention(&q, &k, &v, &p, &mut cpu_scores, &mut expected)
            .unwrap();
        let what =
            format!("attention {n_heads}/{n_kv_heads} heads of {head_dim}, {seq_len} positions");
        assert_close(&what, &down(&g, &out, n_heads * head_dim), &expected, TOL);
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_wrong_size_never_reaches_the_gpu() {
    let g = gpu();
    let (w, x) = (g.alloc(5).unwrap(), g.alloc(3).unwrap());
    let mut out = g.alloc(2).unwrap();
    assert!(matches!(
        g.matvec(&w, &x, &mut out),
        Err(BackendError::Shape { op: "matvec", .. })
    ));
    assert!(g.copy(&x, 2, &mut out, 0, 2).is_err());
    g.synchronize().unwrap();
}
