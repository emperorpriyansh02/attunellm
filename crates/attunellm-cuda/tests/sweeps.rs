//! Every GPU kernel against the CPU across the grids vLLM's kernel tests use
//! (tests/kernels/attention/test_attention.py, test_prefix_prefill.py,
//! core/test_layernorm.py, test_activation.py, test_pos_encoding.py; vLLM is
//! Apache-2.0), widened to AttuneLLM's own kernels: every attention kernel,
//! head sizes from 32 to 256, grouped and multi-query heads, pages of 8 to
//! 32, decode rows, prompts, chunks after a cached start and mixed batches.
//!
//! Each test runs its whole grid and then fails once, listing every case
//! that missed, so one run shows every shape a kernel gets wrong.
//!
//! Needs a CUDA GPU: `cargo test --release -p attunellm-cuda --features cuda --test sweeps -- --ignored`

#![cfg(feature = "cuda")]

use attunellm_core::{
    Activation, AttentionKernel, Backend, Dtype, HostIndices, LogitEdit, NO_MASK, PagedAttention,
    QkvLayout, QkvPrep, RankAsk, RankHead, RankPlan, Ranked, ScoreRules, attention_tiles,
    mask_words, round_to_f16,
};
use attunellm_cpu::CpuBackend;
use attunellm_cuda::{CudaBackend, CudaBuffer, CudaIndices};

/// A seeded generator (splitmix64): every run sees the same shapes and data.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// In `lo..=hi`.
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next() % (hi - lo + 1) as u64) as usize
    }

    /// `n` values in [-scale, scale).
    fn data(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale)
            .collect()
    }

    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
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

fn indices(g: &CudaBackend, values: &[u32], limit: u32) -> (CudaIndices, HostIndices) {
    let mut on_gpu = g.alloc_indices(values.len()).unwrap();
    g.write_indices(values, limit, &mut on_gpu).unwrap();
    let mut on_cpu = CpuBackend.alloc_indices(values.len()).unwrap();
    CpuBackend
        .write_indices(values, limit, &mut on_cpu)
        .unwrap();
    (on_gpu, on_cpu)
}

/// The largest difference relative to the value, with a floor of 1 (as the
/// kernel tests measure it); NaN or a length mismatch counts as infinite.
fn worst(gpu: &[f32], cpu: &[f32]) -> f32 {
    if gpu.len() != cpu.len() {
        return f32::INFINITY;
    }
    gpu.iter()
        .zip(cpu)
        .map(|(g, c)| {
            let d = (g - c).abs() / c.abs().max(1.0);
            if d.is_nan() { f32::INFINITY } else { d }
        })
        .fold(0.0, f32::max)
}

/// The cases a sweep ran and the ones that missed.
struct Sweep {
    name: &'static str,
    cases: usize,
    misses: Vec<String>,
    largest: f32,
}

impl Sweep {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            cases: 0,
            misses: Vec::new(),
            largest: 0.0,
        }
    }

    fn check(&mut self, what: impl Fn() -> String, gpu: &[f32], cpu: &[f32], tolerance: f32) {
        self.cases += 1;
        let w = worst(gpu, cpu);
        if w.is_finite() {
            self.largest = self.largest.max(w);
        }
        if w > tolerance {
            self.misses
                .push(format!("{}: {w:.3e} > {tolerance:.1e}", what()));
        }
    }

    fn check_eq<T: PartialEq + std::fmt::Debug>(
        &mut self,
        what: impl Fn() -> String,
        got: T,
        want: T,
    ) {
        self.cases += 1;
        if got != want {
            self.misses.push(format!("{}: {got:?} != {want:?}", what()));
        }
    }

    /// Prints the count and fails with every miss.
    fn finish(self) {
        println!(
            "{}: {} cases, {} missed, largest relative difference {:.2e}",
            self.name,
            self.cases,
            self.misses.len(),
            self.largest
        );
        assert!(
            self.misses.is_empty(),
            "{} of {} {} cases missed:\n{}",
            self.misses.len(),
            self.cases,
            self.name,
            self.misses.join("\n")
        );
    }
}

/// f32 against the CPU: sums in another order differ in the last bits; the
/// kernel tests' 1e-4 holds a tenfold margin over the T4's largest.
const TOL: f32 = 1e-4;

// ---------------------------------------------------------------- attention

/// One sequence's part of a step: positions `first..first + rows`.
#[derive(Clone, Copy, Debug)]
struct Chunk {
    first: usize,
    rows: usize,
}

/// vLLM's head layouts (32/8, 40/40, 64/8) and the ones AttuneLLM's models
/// use: SmolLM2's 9/3, Qwen's 16/2 and 28/4, multi-query 8/1, BERT's 12/12.
const HEADS: [(usize, usize); 8] = [
    (32, 8),
    (40, 40),
    (64, 8),
    (9, 3),
    (16, 2),
    (28, 4),
    (8, 1),
    (12, 12),
];

/// vLLM's HEAD_SIZES and UNSUPPORTED_HEAD_SIZES, and 112 and 120.
const HEAD_DIMS: [usize; 9] = [32, 64, 80, 96, 112, 120, 128, 192, 256];

/// What a step holds; lengths are drawn from the seeded generator.
#[derive(Clone, Copy, Debug)]
enum Workload {
    /// 7 sequences (vLLM's NUM_GEN_SEQS) one token each, up to 1,500 long.
    Decode,
    /// 3 prompts from position 0, up to 200 tokens.
    Prefill,
    /// 2 prompt chunks after a cached start (test_prefix_prefill).
    Chunked,
    /// Decode rows, a prompt and a chunk in one step.
    Mixed,
    /// The edges: position 0 alone, a page exactly full, one past a page.
    Edges,
}

const WORKLOADS: [Workload; 5] = [
    Workload::Decode,
    Workload::Prefill,
    Workload::Chunked,
    Workload::Mixed,
    Workload::Edges,
];

/// How scores may differ from plain ones: vLLM's sliding windows of 16 and
/// 2,048 (test_prefix_prefill.py) and one inside most rows, Gemma 2's
/// soft-capping, a scale of the model's own, and all of them at once.
const RULES: [ScoreRules; 6] = [
    rules(16, 0.0, 0.0),
    rules(2048, 0.0, 0.0),
    rules(100, 0.0, 0.0),
    rules(0, 1.5, 0.0),
    rules(0, 0.0, 0.05),
    rules(40, 2.0, 0.1),
];

const fn rules(window: usize, softcap: f32, scale: f32) -> ScoreRules {
    ScoreRules {
        window,
        ranged: false,
        softcap,
        scale,
    }
}

fn chunks(w: Workload, page_size: usize, rng: &mut Rng) -> Vec<Chunk> {
    let decode = |rng: &mut Rng| {
        let len = rng.range(1, 1500);
        Chunk {
            first: len - 1,
            rows: 1,
        }
    };
    let prompt = |rng: &mut Rng| Chunk {
        first: 0,
        rows: rng.range(1, 200),
    };
    let chunk = |rng: &mut Rng| Chunk {
        first: rng.range(1, 1000),
        rows: rng.range(1, 100),
    };
    match w {
        Workload::Decode => (0..7).map(|_| decode(rng)).collect(),
        Workload::Prefill => (0..3).map(|_| prompt(rng)).collect(),
        Workload::Chunked => (0..2).map(|_| chunk(rng)).collect(),
        Workload::Mixed => {
            let mut v: Vec<Chunk> = (0..5).map(|_| decode(rng)).collect();
            v.push(prompt(rng));
            v.push(chunk(rng));
            v
        }
        Workload::Edges => vec![
            Chunk { first: 0, rows: 1 },
            Chunk {
                first: 0,
                rows: page_size,
            },
            Chunk {
                first: 3 * page_size,
                rows: 1,
            },
            Chunk {
                first: page_size - 1,
                rows: 2,
            },
        ],
    }
}

/// The GPU's attention kernels against the CPU's reference on one step.
#[allow(clippy::too_many_arguments)]
fn attention_case(
    g: &CudaBackend,
    sweep: &mut Sweep,
    skipped: &mut usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    page_size: usize,
    workload: Workload,
    rules: ScoreRules,
    rng: &mut Rng,
) {
    let c = CpuBackend;
    let chunks = chunks(workload, page_size, rng);
    let longest = chunks.iter().map(|c| c.first + c.rows).max().unwrap();
    let max_pages = longest.div_ceil(page_size);
    // Pages scattered through a pool larger than the step needs, as a busy
    // cache leaves them (vLLM draws block tables at random from 4,321).
    let pages = chunks.len() * max_pages + 7;
    let mut pool: Vec<u32> = (0..pages as u32).collect();
    rng.shuffle(&mut pool);
    let (mut table, mut lens, mut chunk_rows) = (Vec::new(), Vec::new(), Vec::new());
    for (s, ch) in chunks.iter().enumerate() {
        let own = &pool[s * max_pages..(s + 1) * max_pages];
        for pos in ch.first..ch.first + ch.rows {
            table.extend_from_slice(own);
            lens.push(pos as u32 + 1);
        }
        chunk_rows.push(ch.rows);
    }
    let rows = lens.len();
    let q_len = rows * n_heads * head_dim;
    let cache = pages * page_size * n_kv_heads * head_dim;
    // Scores of a few units, as trained models give: queries and keys of
    // about 1 over sqrt(head_dim) of the scale would make every row uniform.
    let q = rng.data(q_len, 1.0);
    let (k, v) = (rng.data(cache, 1.0), rng.data(cache, 1.0));
    let (gt, ct) = indices(g, &table, pages as u32);
    let (gl, cl) = indices(g, &lens, (max_pages * page_size + 1) as u32);
    let gq = up(g, &q);
    for dtype in [Dtype::F32, Dtype::F16] {
        let stored = |x: &[f32]| -> Vec<f32> {
            match dtype {
                Dtype::F32 => x.to_vec(),
                Dtype::F16 => x.iter().map(|&v| round_to_f16(v)).collect(),
                Dtype::I8 | Dtype::I4 => {
                    unreachable!("int8 caches are written by heads: their own sweep")
                }
            }
        };
        let (k, v) = (stored(&k), stored(&v));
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
        let (gk, gv) = (
            g.upload_as(&k, dtype).unwrap(),
            g.upload_as(&v, dtype).unwrap(),
        );
        for kernel in g.attention_kernels() {
            p.kernel = kernel;
            if !p.supported() {
                *skipped += 1;
                continue;
            }
            let what = || {
                format!(
                    "{} {} cache, {n_heads}/{n_kv_heads} heads of {head_dim}, pages of {page_size}, {rules:?}, {workload:?} {:?}",
                    kernel.name(),
                    dtype.name(),
                    chunks.iter().map(|c| (c.first, c.rows)).collect::<Vec<_>>()
                )
            };
            let mut tile_values = Vec::new();
            attention_tiles(chunk_rows.iter().copied(), p.tile_rows(), &mut tile_values);
            let (gtiles, _) = indices(g, &tile_values, rows as u32 + 1);
            let mut scores = g.alloc(p.scratch(rows).unwrap().max(1)).unwrap();
            let mut out = g.alloc(q_len).unwrap();
            match g.paged_attention(&gq, &gk, &gv, &p, &gt, &gl, &gtiles, &mut scores, &mut out) {
                Ok(()) => sweep.check(what, &down(g, &out, q_len), &expected, TOL),
                Err(e) => {
                    sweep.cases += 1;
                    sweep
                        .misses
                        .push(format!("{}: supported but failed: {e}", what()));
                }
            }
        }
    }
}

/// Every head layout × every head size, each with one workload and page
/// size in turn (all five workloads and pages of 8, 16 and 32 come round
/// for every head size), with f32 and f16 caches, on every kernel that
/// supports the shape; then again with one of `RULES`.
#[test]
#[ignore = "needs a CUDA GPU"]
fn attention_sweep_matches_the_cpu() {
    let g = gpu();
    let mut sweep = Sweep::new("attention");
    let mut skipped = 0;
    let mut rng = Rng(2024);
    let mut turn = 0;
    for &head_dim in &HEAD_DIMS {
        for &(n_heads, n_kv_heads) in &HEADS {
            let workload = WORKLOADS[turn % WORKLOADS.len()];
            let page_size = [16, 8, 32][turn % 3];
            turn += 1;
            let own = RULES[rng.range(0, RULES.len() - 1)];
            for rules in [ScoreRules::default(), own] {
                attention_case(
                    &g,
                    &mut sweep,
                    &mut skipped,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    page_size,
                    workload,
                    rules,
                    &mut rng,
                );
            }
        }
    }
    println!("attention: {skipped} kernel and shape pairs not supported, skipped");
    sweep.finish();
}

/// Each workload on the shapes the shipped models run (heads of 64 and 128,
/// grouped 4:1 and 8:1) with every page size: the paths that serve traffic,
/// in full. And both kinds of Gemma 4 12B's layers, unscaled as they are, and
/// Mistral Small 4's latents.
#[test]
#[ignore = "needs a CUDA GPU"]
fn attention_on_served_shapes_covers_every_workload_and_page_size() {
    let g = gpu();
    let mut sweep = Sweep::new("attention, served shapes");
    let mut skipped = 0;
    let mut rng = Rng(7);
    for (n_heads, n_kv_heads, head_dim, own) in [
        (32, 8, 128, None),
        (16, 2, 64, None),
        (28, 4, 128, None),
        (16, 1, 512, Some(rules(0, 0.0, 1.0))),
        (32, 1, 320, Some(rules(0, 0.0, 0.195))),
        (16, 8, 256, Some(rules(1024, 0.0, 1.0))),
    ] {
        for page_size in [8, 16, 32] {
            for workload in WORKLOADS {
                let own = own.unwrap_or(RULES[rng.range(0, RULES.len() - 1)]);
                for rules in [ScoreRules::default(), own] {
                    attention_case(
                        &g,
                        &mut sweep,
                        &mut skipped,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        page_size,
                        workload,
                        rules,
                        &mut rng,
                    );
                }
            }
        }
    }
    sweep.finish();
}

/// How far one output may be from the CPU's with an int8 or int4 cache: a
/// step of its codes for the sweep's values of up to 2, as the two may round
/// a value near the middle of two codes differently and a row may read one
/// key alone.
fn code_tolerance(cache: Dtype) -> f32 {
    2.0 / if cache == Dtype::I4 { 8.0 } else { 127.0 }
}

/// And all outputs on average: such values are few.
const CODES_MEAN_TOL: f32 = 5e-4;

/// An int8 or int4 cache written by `rope_write_kv`, its pages then moved, and read
/// by every kernel for one sequence of prompt rows: against the CPU's, and
/// every kernel closely against the GPU's own reference kernel.
#[test]
#[ignore = "needs a CUDA GPU"]
fn an_int8_cache_written_moved_and_read_matches_the_cpu() {
    a_cache_of_codes_matches_the_cpu(Dtype::I8);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn an_int4_cache_written_moved_and_read_matches_the_cpu() {
    a_cache_of_codes_matches_the_cpu(Dtype::I4);
}

fn a_cache_of_codes_matches_the_cpu(cache_dtype: Dtype) {
    let (g, c) = (gpu(), CpuBackend);
    let mut sweep = Sweep::new(cache_dtype.name());
    let (key_dtype, value_dtype) = cache_dtype.cache_pair();
    let mut rng = Rng(127);
    let (page_size, max_pages) = (16, 5);
    for head_dim in [32, 64, 128, 256, 512] {
        for (n_heads, n_kv_heads) in [(4, 4), (8, 2), (8, 1)] {
            let l = QkvLayout {
                n_heads,
                n_kv_heads,
                head_dim,
            };
            // One sequence of 75 tokens, written at once into pages 0 to 4,
            // which are then copied to scattered ones.
            let rows = 75;
            let positions: Vec<u32> = (0..rows as u32).collect();
            let own: [u32; 5] = [9, 6, 11, 5, 8];
            let slots_total = 12 * page_size;
            let mut qkv = rng.data(rows * l.width(), 2.0);
            // A few places of every key head far larger than the rest.
            for row in qkv.chunks_exact_mut(l.width()) {
                for head in row[l.q_dim()..l.q_dim() + l.kv_dim()].chunks_exact_mut(head_dim) {
                    head[3] *= 20.0;
                }
            }
            let (gp, cp) = indices(&g, &positions, 128);
            let (gs, cs) = indices(&g, &positions, slots_total as u32);
            let mut gq = g.alloc(rows * l.q_dim()).unwrap();
            let cache = |dtype| {
                g.alloc_cache(slots_total, n_kv_heads, head_dim, dtype)
                    .unwrap()
            };
            let (mut gk, mut gv) = (cache(key_dtype), cache(value_dtype));
            g.rope_write_kv(
                &up(&g, &qkv),
                l,
                QkvPrep::none(),
                &gp,
                1e4,
                &gs,
                &mut gq,
                &mut gk,
                &mut gv,
                cache_dtype,
            )
            .unwrap();
            let mut cq = vec![0.0; rows * l.q_dim()];
            let len = slots_total * l.kv_dim();
            let (mut ck, mut cv) = (vec![0.0; len], vec![0.0; len]);
            c.rope_write_kv(
                &qkv,
                l,
                QkvPrep::none(),
                &cp,
                1e4,
                &cs,
                &mut cq,
                &mut ck,
                &mut cv,
                cache_dtype,
            )
            .unwrap();
            let shape = format!("{n_heads}/{n_kv_heads} heads of {head_dim}");
            let q_len = rows * l.q_dim();
            sweep.check(
                || format!("queries spread, {shape}"),
                &down(&g, &gq, q_len),
                &cq,
                rope_tolerance(&positions),
            );
            let page = page_size * l.kv_dim();
            for (from, &to) in own.iter().enumerate() {
                let (from, to) = (from * page, to as usize * page);
                g.copy_within(&mut gk, from, to, page).unwrap();
                g.copy_within(&mut gv, from, to, page).unwrap();
                c.copy_within(&mut ck, from, to, page).unwrap();
                c.copy_within(&mut cv, from, to, page).unwrap();
            }
            assert!(g.copy_within(&mut gk, 1, page, head_dim).is_err());
            let table = own.repeat(rows);
            let lens: Vec<u32> = (1..=rows as u32).collect();
            let (gt, ct) = indices(&g, &table, 12);
            let (gl, cl) = indices(&g, &lens, (max_pages * page_size + 1) as u32);
            let mut p = PagedAttention {
                n_heads,
                n_kv_heads,
                head_dim,
                page_size,
                max_pages,
                kernel: AttentionKernel::Reference,
                kv_dtype: cache_dtype,
                rules: ScoreRules::default(),
            };
            let mut want = vec![0.0; q_len];
            let mut cpu_scores = vec![0.0; p.scratch(rows).unwrap()];
            let no_tiles = c.alloc_indices(0).unwrap();
            c.paged_attention(
                &cq,
                &ck,
                &cv,
                &p,
                &ct,
                &cl,
                &no_tiles,
                &mut cpu_scores,
                &mut want,
            )
            .unwrap();
            let mut first: Option<Vec<f32>> = None;
            for kernel in g.attention_kernels() {
                p.kernel = kernel;
                if !p.supported() {
                    continue;
                }
                let mut tile_values = Vec::new();
                attention_tiles([rows], p.tile_rows(), &mut tile_values);
                let (gtiles, _) = indices(&g, &tile_values, rows as u32 + 1);
                let mut scores = g.alloc(p.scratch(rows).unwrap().max(1)).unwrap();
                let mut out = g.alloc(q_len).unwrap();
                g.paged_attention(&gq, &gk, &gv, &p, &gt, &gl, &gtiles, &mut scores, &mut out)
                    .unwrap();
                let got = down(&g, &out, q_len);
                let what = || format!("{}, {shape}", kernel.name());
                sweep.check(what, &got, &want, code_tolerance(cache_dtype));
                let off: f32 = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).sum();
                let mean = off / q_len as f32;
                sweep.check_eq(
                    || format!("{}, {mean:.1e} off on average", what()),
                    mean < CODES_MEAN_TOL,
                    true,
                );
                match &first {
                    // The reference kernel comes first.
                    Some(r) => {
                        // Its weights are halves beside codes: off by 2^-11 of
                        // values up to 2.
                        let tolerance = match kernel {
                            AttentionKernel::TensorPrefill => 1e-3,
                            _ => TOL,
                        };
                        sweep.check(|| format!("{} vs reference", what()), &got, r, tolerance);
                    }
                    None => first = Some(got),
                }
            }
        }
    }
    sweep.finish();
}

// ---------------------------------------------------------------- norms

/// vLLM's NUM_TOKENS and HIDDEN_SIZES (core/test_layernorm.py), and 1 token.
const NORM_TOKENS: [usize; 4] = [1, 7, 83, 4096];
const NORM_HIDDEN: [usize; 6] = [8, 768, 769, 5120, 5125, 8192];

#[test]
#[ignore = "needs a CUDA GPU"]
fn norm_sweep_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    let mut sweep = Sweep::new("norms");
    let mut rng = Rng(11);
    for &rows in &NORM_TOKENS {
        for &d in &NORM_HIDDEN {
            let n = rows * d;
            // Inputs with an offset and a spread, as residual streams have.
            let x: Vec<f32> = rng.data(n, 4.0).iter().map(|v| v + 0.5).collect();
            let y = rng.data(n, 4.0);
            let (w, b) = (rng.data(d, 2.0), rng.data(d, 1.0));
            let (gx, gy, gw, gb) = (up(&g, &x), up(&g, &y), up(&g, &w), up(&g, &b));
            for eps in [1e-6, 1e-5] {
                let mut out = g.alloc(n).unwrap();
                g.rms_norm(&gx, &gw, eps, rows, &mut out).unwrap();
                let mut want = vec![0.0; n];
                c.rms_norm(&x, &w, eps, rows, &mut want).unwrap();
                sweep.check(
                    || format!("rms_norm {rows}x{d} eps {eps}"),
                    &down(&g, &out, n),
                    &want,
                    TOL,
                );

                let (mut gsum, mut csum) = (up(&g, &x), x.clone());
                g.add_rms_norm(&mut gsum, &gy, &gw, eps, rows, &mut out)
                    .unwrap();
                c.add_rms_norm(&mut csum, &y, &w, eps, rows, &mut want)
                    .unwrap();
                sweep.check(
                    || format!("add_rms_norm sum {rows}x{d}"),
                    &down(&g, &gsum, n),
                    &csum,
                    TOL,
                );
                sweep.check(
                    || format!("add_rms_norm {rows}x{d} eps {eps}"),
                    &down(&g, &out, n),
                    &want,
                    TOL,
                );

                g.layer_norm(&gx, &gw, &gb, eps, rows, &mut out).unwrap();
                c.layer_norm(&x, &w, &b, eps, rows, &mut want).unwrap();
                sweep.check(
                    || format!("layer_norm {rows}x{d} eps {eps}"),
                    &down(&g, &out, n),
                    &want,
                    TOL,
                );

                let (mut gsum, mut csum) = (up(&g, &x), x.clone());
                g.add_layer_norm(&mut gsum, &gy, &gw, &gb, eps, rows)
                    .unwrap();
                c.add_layer_norm(&mut csum, &y, &w, &b, eps, rows).unwrap();
                sweep.check(
                    || format!("add_layer_norm {rows}x{d} eps {eps}"),
                    &down(&g, &gsum, n),
                    &csum,
                    TOL,
                );
            }
        }
    }
    sweep.finish();
}

// ---------------------------------------------------------------- activations

/// vLLM's NUM_TOKENS and D (core/test_activation.py), and an odd width.
const ACT_TOKENS: [usize; 3] = [7, 83, 2048];
const ACT_D: [usize; 3] = [512, 769, 13824];

#[test]
#[ignore = "needs a CUDA GPU"]
fn activation_sweep_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    let mut sweep = Sweep::new("activations");
    let mut rng = Rng(13);
    for &rows in &ACT_TOKENS {
        for &d in &ACT_D {
            let n = rows * d;
            // Wide enough to reach GELU's and SiLU's tails.
            let gate_up = rng.data(2 * n, 8.0);
            let ggu = up(&g, &gate_up);
            let mut out = g.alloc(n).unwrap();
            let mut want = vec![0.0; n];

            g.swiglu(&ggu, d, rows, &mut out).unwrap();
            c.swiglu(&gate_up, d, rows, &mut want).unwrap();
            sweep.check(
                || format!("swiglu {rows}x{d}"),
                &down(&g, &out, n),
                &want,
                TOL,
            );

            g.geglu(&ggu, d, rows, &mut out).unwrap();
            c.geglu(&gate_up, d, rows, &mut want).unwrap();
            sweep.check(
                || format!("geglu {rows}x{d}"),
                &down(&g, &out, n),
                &want,
                TOL,
            );

            let (gate, upv) = (&gate_up[..n], &gate_up[n..]);
            g.silu_mul(&up(&g, gate), &up(&g, upv), n, &mut out)
                .unwrap();
            c.silu_mul(&gate.to_vec(), &upv.to_vec(), n, &mut want)
                .unwrap();
            sweep.check(
                || format!("silu_mul {rows}x{d}"),
                &down(&g, &out, n),
                &want,
                TOL,
            );

            for tanh in [false, true] {
                let mut gx = up(&g, gate);
                g.gelu(&mut gx, n, tanh).unwrap();
                let mut cx = gate.to_vec();
                c.gelu(&mut cx, n, tanh).unwrap();
                sweep.check(
                    || format!("gelu tanh={tanh} {rows}x{d}"),
                    &down(&g, &gx, n),
                    &cx,
                    TOL,
                );
            }
            for act in [Activation::Relu, Activation::Silu] {
                let mut gx = up(&g, gate);
                g.activate(&mut gx, n, act).unwrap();
                let mut cx = gate.to_vec();
                c.activate(&mut cx, n, act).unwrap();
                sweep.check(
                    || format!("{act:?} {rows}x{d}"),
                    &down(&g, &gx, n),
                    &cx,
                    TOL,
                );
            }
        }
    }
    sweep.finish();
}

// ---------------------------------------------------------------- rotary

/// What two correct f32 rotaries may differ by: the GPU's and the CPU's powf
/// can differ in a frequency's last place, which at position p turns a pair
/// by p · 2^-23 more (9.8e-4 at 8,191). At small positions this is `TOL`.
fn rope_tolerance(positions: &[u32]) -> f32 {
    TOL + positions.iter().copied().max().unwrap_or(0) as f32 * f32::EPSILON
}

/// vLLM's HEAD_SIZES, ROTARY_DIMS and SEQ_LENS (core/test_pos_encoding.py):
/// heads of 64, 80, 120 and 256 (and 128), turned whole or 32 values,
/// positions up to 8,191, 17 heads; with Qwen2's biases and Qwen3's
/// query/key norms, at rope thetas of 10,000 and 1,000,000.
#[test]
#[ignore = "needs a CUDA GPU"]
fn rope_sweep_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    let mut sweep = Sweep::new("rope");
    let mut rng = Rng(17);
    for head_dim in [64, 80, 120, 128, 256] {
        for (n_heads, n_kv_heads) in [(17, 17), (16, 4), (9, 3)] {
            for max_len in [11, 8192] {
                let rows = 5;
                let positions: Vec<u32> = (0..rows)
                    .map(|_| rng.range(0, max_len - 1) as u32)
                    .collect();
                for theta in [1e4f32, 1e6] {
                    // rope on its own: the whole head of every row.
                    let n = rows * n_heads * head_dim;
                    let x = rng.data(n, 2.0);
                    let (gp, cp) = indices(&g, &positions, max_len as u32);
                    let mut gx = up(&g, &x);
                    g.rope(&mut gx, n_heads, head_dim, &gp, theta).unwrap();
                    let mut cx = x.clone();
                    c.rope(&mut cx, n_heads, head_dim, &cp, theta).unwrap();
                    sweep.check(
                        || format!("rope {n_heads}x{head_dim} at {positions:?}, theta {theta}"),
                        &down(&g, &gx, n),
                        &cx,
                        rope_tolerance(&positions),
                    );
                    rope_write_kv_case(
                        &g, &mut sweep, &mut rng, n_heads, n_kv_heads, head_dim, &positions,
                        max_len, theta,
                    );
                }
            }
        }
    }
    sweep.finish();
}

/// What rope_write_kv does before turning: a bias, query/key norms, and
/// how many values of a head it turns (0: all).
fn prep<'a, B>(
    bias: Option<&'a B>,
    q_norm: Option<&'a B>,
    k_norm: Option<&'a B>,
    rotary_dim: usize,
) -> QkvPrep<'a, B> {
    QkvPrep {
        bias,
        q_norm,
        k_norm,
        norm_eps: 1e-6,
        rotary_dim,
        ..QkvPrep::none()
    }
}

#[allow(clippy::too_many_arguments)]
fn rope_write_kv_case(
    g: &CudaBackend,
    sweep: &mut Sweep,
    rng: &mut Rng,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    positions: &[u32],
    max_len: usize,
    theta: f32,
) {
    let c = CpuBackend;
    let l = QkvLayout {
        n_heads,
        n_kv_heads,
        head_dim,
    };
    let rows = positions.len();
    let qkv = rng.data(rows * l.width(), 2.0);
    let n_slots = rows + 9;
    let mut slots: Vec<u32> = (0..n_slots as u32).collect();
    rng.shuffle(&mut slots);
    slots.truncate(rows);
    let (gp, cp) = indices(g, positions, max_len as u32);
    let (gs, cs) = indices(g, &slots, n_slots as u32);
    let bias = rng.data(l.width(), 0.5);
    let norms = (rng.data(head_dim, 1.0), rng.data(head_dim, 1.0));
    let (gbias, gqn, gkn) = (up(g, &bias), up(g, &norms.0), up(g, &norms.1));
    let gqkv = up(g, &qkv);
    // (bias, query/key norms, rotary values): plain, Qwen2, Qwen3, a part
    // turned without norms and with them (Qwen3.5).
    for (with_bias, with_norms, rotary_dim) in [
        (false, false, 0),
        (true, false, 0),
        (false, true, 0),
        (false, false, 32),
        (false, true, 32),
    ] {
        // What the kernels are built for: norms need heads of whole warps
        // (32 values), and turning a part of a head needs the norms.
        let built = if with_norms {
            head_dim.is_multiple_of(32)
        } else {
            rotary_dim == 0
        };
        let cache = n_slots * l.kv_dim();
        let mut gq = g.alloc(rows * l.q_dim()).unwrap();
        let (mut gk, mut gv) = (g.alloc(cache).unwrap(), g.alloc(cache).unwrap());
        let on_gpu = g.rope_write_kv(
            &gqkv,
            l,
            prep(
                with_bias.then_some(&gbias),
                with_norms.then_some(&gqn),
                with_norms.then_some(&gkn),
                rotary_dim,
            ),
            &gp,
            theta,
            &gs,
            &mut gq,
            &mut gk,
            &mut gv,
            Dtype::F32,
        );
        if !built {
            sweep.check_eq(
                || format!("rope_write_kv refuses heads of {head_dim}, norms {with_norms}, rotary {rotary_dim}"),
                on_gpu.is_err(),
                true,
            );
            continue;
        }
        on_gpu.unwrap();
        let mut cq = vec![0.0; rows * l.q_dim()];
        let (mut ck, mut cv) = (vec![0.0; cache], vec![0.0; cache]);
        c.rope_write_kv(
            &qkv,
            l,
            prep(
                with_bias.then_some(&bias),
                with_norms.then_some(&norms.0),
                with_norms.then_some(&norms.1),
                rotary_dim,
            ),
            &cp,
            theta,
            &cs,
            &mut cq,
            &mut ck,
            &mut cv,
            Dtype::F32,
        )
        .unwrap();
        let what = |part: &str| {
            format!(
                "rope_write_kv {part}, {n_heads}/{n_kv_heads} heads of {head_dim}, bias {with_bias}, norms {with_norms}, rotary {rotary_dim}, theta {theta}, positions {positions:?}"
            )
        };
        sweep.check(
            || what("q"),
            &down(g, &gq, rows * l.q_dim()),
            &cq,
            rope_tolerance(positions),
        );
        sweep.check(
            || what("k"),
            &down(g, &gk, cache),
            &ck,
            rope_tolerance(positions),
        );
        sweep.check(
            || what("v"),
            &down(g, &gv, cache),
            &cv,
            rope_tolerance(positions),
        );
    }
}

// ---------------------------------------------------------------- matmul

/// `x` (rows of `cols`) times `w` (outputs of `cols`), summed in f64. The CPU
/// backend sums in f32, and over 4,864 products its own rounding passes
/// 1e-4 (1.25e-4 measured): too coarse to judge the GPU by.
fn exact_matmul(w: &[f32], x: &[f32], cols: usize, out: &mut [f32]) {
    let outs = w.len() / cols;
    for (xr, or) in x.chunks_exact(cols).zip(out.chunks_exact_mut(outs)) {
        for (wr, o) in w.chunks_exact(cols).zip(or) {
            let sum: f64 = wr.iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum();
            *o = sum as f32;
        }
    }
}

/// Rows from one (decode) to 256 (a prompt chunk), through every kernel
/// boundary (the matvec up to 4 rows, split-K, cuBLAS); outputs and inputs
/// odd, in eights and in model sizes.
#[test]
#[ignore = "needs a CUDA GPU"]
fn matmul_sweep_matches_the_cpu() {
    let g = gpu();
    let mut sweep = Sweep::new("matmul");
    let mut rng = Rng(19);
    for (outs, cols) in [
        (1, 8),
        (13, 7),
        (769, 768),
        (896, 4864),
        (2560, 1024),
        (65, 96),
    ] {
        let w = rng.data(outs * cols, 1.0);
        let rounded: Vec<f32> = w.iter().map(|&v| round_to_f16(v)).collect();
        let gw32 = up(&g, &w);
        let gw16 = [
            ("rows", g.upload_as(&w, Dtype::F16).unwrap()),
            ("packed", g.upload_matrix(&w, cols, Dtype::F16).unwrap()),
        ];
        for rows in [1, 2, 3, 4, 5, 7, 8, 16, 17, 40, 64, 83, 256] {
            let x = rng.data(rows * cols, 1.0);
            let gx = up(&g, &x);
            let mut out = g.alloc(rows * outs).unwrap();
            let mut want = vec![0.0; rows * outs];
            g.matmul(&gw32, &gx, rows, cols, &mut out).unwrap();
            exact_matmul(&w, &x, cols, &mut want);
            sweep.check(
                || format!("f32 matmul {rows} rows, {outs}x{cols}"),
                &down(&g, &out, rows * outs),
                &want,
                TOL,
            );

            exact_matmul(&rounded, &x, cols, &mut want);
            // Past 4 rows the activations are rounded to half for the tensor
            // cores too (kernels.rs: f16_weights_match_the_cpu_with_rounded_weights).
            let tolerance = if rows <= 4 { TOL } else { 2e-2 };
            for (how, gw) in &gw16 {
                g.matmul(gw, &gx, rows, cols, &mut out).unwrap();
                sweep.check(
                    || format!("f16 matmul ({how}) {rows} rows, {outs}x{cols}"),
                    &down(&g, &out, rows * outs),
                    &want,
                    tolerance,
                );
            }
        }
    }
    sweep.finish();
}

// ---------------------------------------------------------------- vocab-sized ops

/// Greedy picks over the vocabularies of the shipped models (SmolLM2's
/// 49,152, Llama 3's 128,256, Qwen's 151,936, Gemma's 262,144), with a tie
/// (the lower index wins) and a NaN (never wins) planted in each row.
#[test]
#[ignore = "needs a CUDA GPU"]
fn argmax_sweep_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    let mut sweep = Sweep::new("argmax");
    let mut rng = Rng(23);
    for vocab in [1, 2, 31, 32_000, 49_152, 128_256, 151_936, 262_144] {
        for rows in [1, 7, 64] {
            let mut logits = rng.data(rows * vocab, 10.0);
            for r in 0..rows {
                if vocab > 3 {
                    let row = &mut logits[r * vocab..(r + 1) * vocab];
                    let (a, b) = (rng.range(0, vocab - 1), rng.range(0, vocab - 1));
                    let (lo, hi) = (a.min(b), a.max(b));
                    row[lo] = 100.0 + r as f32;
                    row[hi] = row[lo];
                    let nan = (lo + 1) % vocab;
                    if nan != hi {
                        row[nan] = f32::NAN;
                    }
                }
            }
            let mut gi = g.alloc_indices(rows).unwrap();
            g.argmax_rows(&up(&g, &logits), vocab, rows, &mut gi)
                .unwrap();
            let mut ci = c.alloc_indices(rows).unwrap();
            c.argmax_rows(&logits, vocab, rows, &mut ci).unwrap();
            let mut got = vec![0; rows];
            g.read_indices(&gi, &mut got).unwrap();
            sweep.check_eq(
                || format!("argmax {rows}x{vocab}"),
                got,
                ci.values().to_vec(),
            );
        }
    }
    sweep.finish();
}

/// The most likely tokens of each row: vocabularies on and off a mask's
/// words, rows with masks, ties, NaN, nothing allowed and too much alike.
#[test]
#[ignore = "needs a CUDA GPU"]
fn rank_sweep_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    let mut sweep = Sweep::new("rank");
    let mut rng = Rng(29);
    let (mut gr, mut cr) = (Ranked::default(), Ranked::default());
    for vocab in [1, 2, 63, 64, 65, 4_099, 49_152, 151_936, 262_144] {
        for rows in [1, 7, 64] {
            let mut logits = rng.data(rows * vocab, 12.0);
            let words = mask_words(vocab);
            // Masks of every 2nd, 65th and 7th token, and of none.
            let masks: Vec<u64> = (0..4 * words)
                .map(|w| {
                    let (mask, from) = (w / words, w % words * 64);
                    let every = [2, 65, 7, usize::MAX][mask];
                    (0..64)
                        .filter(|b| mask < 3 && (from + b) % every == 0 && from + b < vocab)
                        .fold(0, |bits, b| bits | 1 << b)
                })
                .collect();
            let asks: Vec<RankAsk> = (0..rows)
                .map(|r| {
                    let mask = if r % 5 == 4 { NO_MASK } else { r as u32 % 5 };
                    RankAsk::new([0.0, 0.7, 1.0, 2.5][r / 5 % 4], mask)
                })
                .collect();
            for (r, row) in logits.chunks_exact_mut(vocab).enumerate() {
                if r % 6 == 5 {
                    row.fill(1.5); // more alike than a list holds
                }
                if vocab > 8 {
                    row[2] = f32::NAN;
                    row[4] = f32::NEG_INFINITY;
                    (row[6], row[8]) = (30.0, 30.0);
                }
            }
            // Every 11th token of every 3rd row, but never one place twice.
            let edits = (0..rows * vocab)
                .filter(|at| at / vocab % 3 == 1 && at % vocab % 11 == 0)
                .map(|at| LogitEdit {
                    at: at as u32,
                    bias: rng.data(1, 4.0)[0],
                    repetition: 1.3,
                    minus: 0.7,
                })
                .collect();
            let plan = RankPlan { asks, masks, edits };
            let mut on_gpu = up(&g, &logits);
            g.rank_rows(&mut on_gpu, vocab, &plan, &mut gr).unwrap();
            c.rank_rows(&mut logits, vocab, &plan, &mut cr).unwrap();
            for r in 0..rows {
                let (a, b) = (gr.heads[r], cr.heads[r]);
                let exact = |h: RankHead| (h.max, h.best, h.possible, h.listed, h.reach);
                let name = |what: &str| format!("{what} of row {r}, {rows}x{vocab}");
                sweep.check_eq(|| name("head"), exact(a), exact(b));
                let near = (a.total - b.total).abs() <= 1e-4 * b.total;
                sweep.check_eq(|| name("total"), near, true);
                let sorted = |k: &Ranked| {
                    let mut list: Vec<(u32, f32)> =
                        k.list(r).iter().map(|c| (c.token, c.logit)).collect();
                    list.sort_unstable_by_key(|c| c.0);
                    list
                };
                sweep.check_eq(|| name("list"), sorted(&gr), sorted(&cr));
            }
        }
    }
    sweep.finish();
}

/// Embedding lookups: tables of model widths, ids repeated, first and last.
#[test]
#[ignore = "needs a CUDA GPU"]
fn gather_sweep_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    let mut sweep = Sweep::new("gather_rows");
    let mut rng = Rng(29);
    for (vocab, d) in [(3, 1), (1000, 769), (32_000, 896), (8192, 4096)] {
        let table = rng.data(vocab * d, 1.0);
        let gtable = up(&g, &table);
        for n in [1, 7, 300] {
            let mut ids: Vec<u32> = (0..n).map(|_| rng.range(0, vocab - 1) as u32).collect();
            ids[0] = (vocab - 1) as u32;
            if n > 2 {
                ids[1] = 0;
                ids[2] = ids[0];
            }
            let (gi, ci) = indices(&g, &ids, vocab as u32);
            let mut out = g.alloc(n * d).unwrap();
            g.gather_rows(&gtable, d, &gi, &mut out).unwrap();
            let mut want = vec![0.0; n * d];
            c.gather_rows(&table, d, &ci, &mut want).unwrap();
            sweep.check(
                || format!("gather {n} rows of {d} from {vocab}"),
                &down(&g, &out, n * d),
                &want,
                0.0,
            );
        }
    }
    sweep.finish();
}

/// Writes into the cache at scattered slots, for every head layout and head
/// size the attention sweep uses.
#[test]
#[ignore = "needs a CUDA GPU"]
fn write_kv_sweep_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    let mut sweep = Sweep::new("write_kv");
    let mut rng = Rng(31);
    for &head_dim in &HEAD_DIMS {
        for &(_, n_kv_heads) in &HEADS[..4] {
            let kv_dim = n_kv_heads * head_dim;
            let rows = rng.range(1, 40);
            let n_slots = rows + 25;
            let mut slots: Vec<u32> = (0..n_slots as u32).collect();
            rng.shuffle(&mut slots);
            slots.truncate(rows);
            let (k, v) = (rng.data(rows * kv_dim, 1.0), rng.data(rows * kv_dim, 1.0));
            let (gs, cs) = indices(&g, &slots, n_slots as u32);
            let cache = n_slots * kv_dim;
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
            sweep.check(
                || format!("write_kv keys, {rows} rows of {kv_dim}"),
                &down(&g, &gk, cache),
                &ck,
                0.0,
            );
            sweep.check(
                || format!("write_kv values, {rows} rows of {kv_dim}"),
                &down(&g, &gv, cache),
                &cv,
                0.0,
            );
        }
    }
    sweep.finish();
}
