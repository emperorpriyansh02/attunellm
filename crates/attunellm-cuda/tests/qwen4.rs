//! Qwen4 on the GPU: its kernels at the published model's sizes against the
//! CPU reference (tests/emulated.rs has more shapes, without a GPU), then
//! the tiny models of attunellm-model's tests (see its
//! make_qwen4_fixtures.py) against transformers and the CPU.
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use attunellm_core::{
    AttentionKernel, Backend, BlockIndex, CausalConv, DeviceIndices, Dtype, PagedAttention,
    Precision, ScoreRules, SeqChunk, Streams, attention_tiles, generate, generate_batch, load_f32,
    touched_blocks,
};
use attunellm_cpu::CpuBackend;
use attunellm_cuda::{CudaBackend, CudaIndices};
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

const VOCAB: usize = 96;
const MODELS: [&str; 3] = ["tiny_qwen4_moe", "tiny_qwen4", "tiny_qwen3_next"];

/// How far logits may be from transformers'. The tiny Qwen3-Next magnifies
/// what is rounded: transformers' own logits for a whole text and for a token
/// at a time are up to 3.1e-4 apart.
fn tolerance(name: &str) -> f32 {
    if name == "tiny_qwen3_next" {
        1e-3
    } else {
        2e-4
    }
}

fn data(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005) | 1;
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

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn indices<B: Backend>(b: &B, values: &[u32], limit: usize) -> B::Indices {
    let mut on = b.alloc_indices(values.len()).unwrap();
    b.write_indices(values, limit as u32, &mut on).unwrap();
    on
}

fn whole(g: &CudaBackend, i: &CudaIndices) -> Vec<u32> {
    let mut out = vec![0; i.count()];
    g.read_indices(i, &mut out).unwrap();
    out
}

/// The streams' operations one after another, as a layer has them; what each
/// step leaves in the streams.
fn stream_steps<B: Backend>(b: &B, rows: usize) -> Vec<Vec<f32>> {
    let s = Streams {
        count: 4,
        width: 2048,
    };
    let (all, rank, stride) = (rows * s.values(), 256, 260);
    let up = |n: usize, seed: u64, by: f32| {
        let values: Vec<f32> = data(n, seed).iter().map(|v| v * by).collect();
        b.upload(&values).unwrap()
    };
    let (mut x, weight) = (up(all, 1, 2.0), up(s.values(), 2, 1.0));
    let (y, low) = (up(rows * s.width, 3, 1.0), up(rows * stride, 4, 9.0));
    let (gate, key) = (up(all, 5, 6.0), up(all, 6, 1.0));
    let mut normed = b.alloc(all).unwrap();
    let mut out = Vec::new();
    let mut keep = |buffer: &B::Buffer, n: usize| {
        let mut v = vec![0.0; n];
        b.download(buffer, &mut v).unwrap();
        out.push(v);
    };
    b.stream_norm(&x, s, &weight, 1e-6, rows, &mut normed)
        .unwrap();
    keep(&normed, all);
    b.add_streams_norm(
        &mut x,
        &y,
        &low,
        rank,
        stride,
        s,
        &weight,
        1e-6,
        rows,
        &mut normed,
    )
    .unwrap();
    keep(&x, all);
    keep(&normed, all);
    b.add_streams(&mut x, &y, &low, rank, stride, s, rows)
        .unwrap();
    keep(&x, all);
    let mut ranked = b.alloc(rows * rank).unwrap();
    b.stream_rank(&low, rank, stride, s.count, rows, &mut ranked)
        .unwrap();
    keep(&ranked, rows * rank);
    let mut mixed = b.alloc(rows * s.width).unwrap();
    b.mix_streams(&gate, &normed, s, rows, &mut mixed).unwrap();
    keep(&mixed, rows * s.width);
    b.gate_streams(&key, &normed, &y, s, rows, &mut x).unwrap();
    keep(&x, all);
    let conv = CausalConv {
        channels: s.values(),
        kernel: 4,
        dilation: 3,
    };
    let taps = up(conv.channels * 4, 7, 1.0);
    let mut state = up(3 * conv.state(), 8, 1.0);
    // Two chunks, the second going on; then more of the second alone.
    let rest = rows as u32 - 2;
    for spans in [&[0, 2, 2, 1, 2, rest, 0, 0][..], &[0, rest, 0, 0]] {
        let spans = indices(b, spans, rows + 1);
        b.add_causal_conv1d(&normed, &taps, conv, &spans, rows, &mut state, &mut x)
            .unwrap();
        keep(&x, all);
        keep(&state, 3 * conv.state());
    }
    out
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_stream_kernels_match_the_cpu() {
    for rows in [7, 60] {
        let (got, want) = (stream_steps(&gpu(), rows), stream_steps(&CpuBackend, rows));
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let worst = max_difference(g, w);
            println!("{rows} rows, step {i}: off by {worst:.1e}");
            assert!(worst < 3e-5, "{rows} rows, step {i}: {worst}");
        }
    }
}

/// Every row's table of blocks and its length, and the keys written after,
/// for texts of tens of thousands of tokens.
fn pick<B: Backend>(b: &B, dtype: Dtype) -> (B::Indices, B::Indices, Vec<f32>) {
    let index = BlockIndex {
        heads: 4,
        dim: 128,
        rotary: 64,
        block: 4,
        budget: 2048,
    };
    let p = PagedAttention {
        n_heads: 16,
        n_kv_heads: 2,
        head_dim: 256,
        page_size: 16,
        max_pages: 1024,
        kernel: AttentionKernel::Reference,
        kv_dtype: dtype,
        rules: ScoreRules::default(),
    };
    // Prompts' chunks and tokens: (position, rows, slot).
    let chunks = [(16_000, 40, 0), (9_001, 1, 2), (2_030, 60, 1), (0, 9, 3)];
    let rows: usize = chunks.iter().map(|c| c.1).sum();
    let page = |c: usize, i: usize| (c * p.max_pages + (i * 7 + 3) % p.max_pages) as u32;
    let (mut positions, mut lens, mut table) = (Vec::new(), Vec::new(), Vec::new());
    for (c, &(pos, n, _)) in chunks.iter().enumerate() {
        for at in pos..pos + n {
            positions.push(at as u32);
            lens.push(at as u32 + 1);
            table.extend((0..p.max_pages).map(|i| page(c, i)));
        }
    }
    let pages = chunks.len() * p.max_pages;
    let keys = data(pages * 4 * 128, 3);
    let mut cache = b.upload_as(&keys, dtype).unwrap();
    let qk = b.upload(&data(rows * index.width(), 1)).unwrap();
    let weight = b.upload(&vec![1.0; 128]).unwrap();
    let mut tiles = Vec::new();
    attention_tiles(chunks.iter().map(|c| c.1), index.tile_rows(), &mut tiles);
    let mut scores = b.alloc(index.scratch(p.max_len(), rows)).unwrap();
    let mut own = b.alloc_indices(rows * index.entries()).unwrap();
    let mut own_lens = b.alloc_indices(rows).unwrap();
    let on = indices(b, &positions, p.max_len());
    b.pick_blocks(
        &qk,
        &index,
        &weight,
        1e-6,
        1e7,
        &on,
        &cache,
        &p,
        &indices(b, &table, pages),
        &indices(b, &lens, p.max_len() + 1),
        &indices(b, &tiles, rows + 1),
        &mut scores,
        &mut own,
        &mut own_lens,
    )
    .unwrap();
    let (mut touches, mut entries) = (Vec::new(), Vec::new());
    let entry = |c: usize, k: usize| page(c, k / 4) * 4 + (k % 4) as u32;
    touched_blocks(chunks, 4, entry, &mut touches, &mut entries);
    let mut sums = b.upload(&data(4 * 128, 5)).unwrap();
    b.index_keys(
        &qk,
        &index,
        &weight,
        1e-6,
        1e7,
        &on,
        &indices(b, &touches, rows + 1),
        &indices(b, &entries, pages * 4),
        &mut sums,
        &mut cache,
    )
    .unwrap();
    let mut keys = vec![0.0; pages * 4 * 128];
    b.download(&cache, &mut keys).unwrap();
    (own, own_lens, keys)
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_indexer_picks_the_cpu_s_blocks() {
    for dtype in [Dtype::F32, Dtype::F16] {
        let g = gpu();
        let (table, lens, keys) = pick(&g, dtype);
        let (want, want_lens, want_keys) = pick(&CpuBackend, dtype);
        assert_eq!(whole(&g, &lens), want_lens.values(), "{dtype:?}");
        let (table, want) = (whole(&g, &table), want.values());
        // A score off by a rounding may change the last block picked.
        let off = table.iter().zip(want).filter(|(a, b)| a != b).count();
        println!("{dtype:?}: {off} of {} entries differ", want.len());
        assert!(off * 1000 <= want.len(), "{dtype:?}: {off}");
        let room = if dtype == Dtype::F16 { 4e-3 } else { 1e-3 };
        let worst = max_difference(&keys, &want_keys);
        assert!(worst < room, "{dtype:?}: keys off by {worst}");
    }
}

fn fixture(name: &str) -> PathBuf {
    [
        env!("CARGO_MANIFEST_DIR"),
        "..",
        "attunellm-model",
        "tests",
        "fixtures",
        name,
    ]
    .iter()
    .collect()
}

fn tiny<B: Backend>(name: &str, backend: B, layout: KvLayout, precision: Precision) -> Llama<B> {
    let json = std::fs::read_to_string(fixture(name).join("config.json")).unwrap();
    let config = LlamaConfig::from_json(&json).unwrap();
    let file = WeightFile::open(fixture(name).join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    Llama::with_precision(backend, config, &weights, layout, precision).unwrap()
}

/// (input ids, 16 greedy tokens, logits [42 × 96]) from transformers.
fn reference(name: &str) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let json = std::fs::read_to_string(fixture(&format!("{name}_ref.json"))).unwrap();
    let json: serde_json::Value = serde_json::from_str(&json).unwrap();
    let ids = |key: &str| -> Vec<u32> { serde_json::from_value(json[key].clone()).unwrap() };
    let file = WeightFile::open(fixture(&format!("{name}_ref.safetensors"))).unwrap();
    let logits = load_f32(&file, &DequantRegistry::with_defaults(), "logits").unwrap();
    (ids("input_ids"), ids("greedy_16"), logits)
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn tiny_qwen4_on_the_gpu_matches_transformers() {
    for name in MODELS {
        let (input, greedy, logits) = reference(name);
        let layout = KvLayout::for_batch(2, 64, 4);
        let mut model = tiny(name, gpu(), layout, Precision::default());
        for (pos, &token) in input.iter().enumerate() {
            let got = model.forward(token, pos).unwrap();
            let diff = max_difference(got, &logits[pos * VOCAB..][..VOCAB]);
            assert!(diff < tolerance(name), "{name}, position {pos}: {diff}");
        }
        // Again from position 0, now with recorded decode steps.
        assert!(model.recorded_graphs() > 0);
        assert_eq!(generate(&mut model, &input, 16, &[]).unwrap(), greedy);
        // The prompt in one chunk, and in two cut within a block.
        let pages: Vec<u32> = (16..27).rev().collect();
        for cuts in [&[42usize][..], &[17, 42]] {
            let mut from = 0;
            for &to in cuts {
                let chunk = SeqChunk {
                    tokens: &input[from..to],
                    pos: from,
                    pages: &pages,
                    near: None,
                    slot: 1,
                    media: None,
                    prompt_len: 0,
                    outs: 1,
                };
                let got = model.step_logits(&[chunk]).unwrap();
                let diff = max_difference(got, &logits[(to - 1) * VOCAB..][..VOCAB]);
                assert!(diff < tolerance(name), "{name}, {from}..{to}: {diff}");
                from = to;
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn tiny_qwen4_in_halves_and_int8_on_the_gpu_stays_by_the_cpu() {
    for name in MODELS {
        let (input, ..) = reference(name);
        let halves = Precision::all(Dtype::F16);
        let codes = Precision {
            kv_cache: Dtype::I8,
            ..halves
        };
        for precision in [halves, codes] {
            let layout = KvLayout::for_batch(1, 64, 4);
            let mut on_gpu = tiny(name, gpu(), layout, precision);
            let mut on_cpu = tiny(name, CpuBackend, layout, precision);
            let mut worst = 0.0f32;
            for (pos, &token) in input.iter().enumerate() {
                let want = on_cpu.forward(token, pos).unwrap().to_vec();
                worst = worst.max(max_difference(on_gpu.forward(token, pos).unwrap(), &want));
            }
            println!("{name}, {:?}: off by {worst:.1e}", precision.kv_cache);
            assert!(worst < 2e-2, "{name}, {precision:?}: {worst}");
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn tiny_qwen4_batches_on_the_gpu_give_each_sequence_its_own_tokens() {
    for name in MODELS {
        let (input, ..) = reference(name);
        let prompts: Vec<Vec<u32>> = vec![
            input[..30].to_vec(),
            vec![2, 4],
            input[7..29].to_vec(),
            vec![90],
            vec![7, 7, 7, 30, 61],
        ];
        let layout = KvLayout::for_batch(1, 64, 4);
        let mut one = tiny(name, CpuBackend, layout, Precision::default());
        let expected: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| generate(&mut one, p, 14, &[]).unwrap())
            .collect();
        let layout = KvLayout {
            max_tokens: 7,
            ..KvLayout::for_batch(4, 64, 4)
        };
        let mut many = tiny(name, gpu(), layout, Precision::default());
        let got = generate_batch(&mut many, &prompts, 14, &[]).unwrap();
        assert_eq!(got, expected, "{name}");
    }
}
