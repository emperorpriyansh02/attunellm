//! Mixture-of-experts layers on the GPU: routing, the experts' matrices in
//! every format and the weighted sum against the CPU reference, then the tiny
//! mixtures of attunellm-model's tests (see its make_moe_fixtures.py) against
//! transformers and the CPU.
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use attunellm_core::{
    Backend, DeviceIndices, Dtype, ExpertPicks, HostIndices, MoeRoute, NumberFormat, Precision,
    QuantCode, QuantMatrix, TILE_FIELDS, generate_batch, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_cuda::{CudaBackend, CudaBuffer, CudaIndices};
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

const VOCAB: usize = 96;

struct Noise(u64);
impl Noise {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 20
    }
    fn values(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| (self.next() % 20_001) as f32 / 10_000.0 - 1.0)
            .collect()
    }
}

fn gpu() -> CudaBackend {
    CudaBackend::new().expect("a CUDA GPU")
}

fn down(g: &CudaBackend, b: &CudaBuffer, n: usize) -> Vec<f32> {
    let mut out = vec![0.0; n];
    g.download(b, &mut out).unwrap();
    out
}

fn read(g: &CudaBackend, i: &CudaIndices) -> Vec<u32> {
    let mut out = vec![0; i.count()];
    g.read_indices(i, &mut out).unwrap();
    out
}

fn worst(gpu: &[f32], cpu: &[f32]) -> f32 {
    assert_eq!(gpu.len(), cpu.len());
    let scale = cpu.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    gpu.iter()
        .zip(cpu)
        .map(|(g, c)| {
            if g.is_finite() {
                (g - c).abs()
            } else {
                f32::MAX
            }
        })
        .fold(0.0, f32::max)
        / scale
}

type CpuPicks = ExpertPicks<Vec<f32>, HostIndices>;
type GpuPicks = ExpertPicks<CudaBuffer, CudaIndices>;

fn route_both(
    g: &CudaBackend,
    scores: &[f32],
    rows: usize,
    route: MoeRoute,
    scale: Option<&[f32]>,
) -> (GpuPicks, CpuPicks) {
    let mut on_gpu = ExpertPicks::new(g, route, rows).unwrap();
    let mut on_cpu = ExpertPicks::new(&CpuBackend, route, rows).unwrap();
    let s = g.upload(scores).unwrap();
    let k = scale.map(|v| g.upload(v).unwrap());
    // Twice: the counters must be zeros again after a step.
    for _ in 0..2 {
        g.route_experts(&s, rows, route, k.as_ref(), &mut on_gpu)
            .unwrap();
    }
    let k = scale.map(<[f32]>::to_vec);
    CpuBackend
        .route_experts(&scores.to_vec(), rows, route, k.as_ref(), &mut on_cpu)
        .unwrap();
    (on_gpu, on_cpu)
}

/// Each token's expert of each choice, by the tile its pair is in; every
/// pair must be one token's and in one tile.
fn experts_of(pair_of: &[u32], row_of: &[u32], tiles: &[u32], top_k: usize) -> Vec<u32> {
    let mut expert = vec![u32::MAX; pair_of.len()];
    for t in tiles.chunks_exact(TILE_FIELDS).filter(|t| t[2] > 0) {
        for p in t[1]..t[1] + t[2] {
            assert_eq!(expert[p as usize], u32::MAX, "pair {p} in two tiles");
            expert[p as usize] = t[0];
        }
    }
    let mut seen = vec![false; pair_of.len()];
    pair_of
        .iter()
        .enumerate()
        .map(|(at, &p)| {
            assert!(!std::mem::replace(&mut seen[p as usize], true));
            assert_eq!(row_of[p as usize] as usize, at / top_k, "choice {at}");
            expert[p as usize]
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU"]
fn tokens_go_to_the_reference_experts() {
    let g = gpu();
    let mut noise = Noise(0x1234_5678_9ABC);
    for (experts, top_k) in [
        (1, 1),
        (6, 2),
        (8, 2),
        (60, 4),
        (128, 8),
        (256, 8),
        (300, 16),
    ] {
        for rows in [1, 2, 7, 64, 513] {
            let mut scores = noise.values(rows * experts);
            for (i, s) in scores.iter_mut().enumerate() {
                // Some experts busier than others; and some equal scores.
                *s = *s * 4.0
                    + if (i % experts).is_multiple_of(5) {
                        2.0
                    } else {
                        0.0
                    };
                if rows == 7 {
                    *s = s.round();
                }
            }
            let scale = noise.values(experts);
            for (normalize, scale) in [(true, None), (false, Some(scale.as_slice()))] {
                let route = MoeRoute {
                    experts,
                    top_k,
                    normalize,
                };
                let (a, b) = route_both(&g, &scores, rows, route, scale);
                let what = format!("{rows} tokens, {top_k} of {experts}");
                let gpu_experts = experts_of(
                    &read(&g, &a.pair_of),
                    &read(&g, &a.row_of),
                    &read(&g, &a.tiles),
                    top_k,
                );
                let cpu_experts = experts_of(
                    b.pair_of.values(),
                    b.row_of.values(),
                    b.tiles.values(),
                    top_k,
                );
                assert_eq!(gpu_experts, cpu_experts, "{what}");
                assert_eq!(read(&g, &a.tiles), b.tiles.values(), "{what}: tiles");
                let off = worst(&down(&g, &a.weights, rows * top_k), &b.weights);
                assert!(off < 1e-5, "{what}: weights off by {off}");
            }
        }
    }
}

/// A random matrix in `code`.
fn quant(
    noise: &mut Noise,
    code: QuantCode,
    rows: usize,
    cols: usize,
    group: usize,
) -> QuantMatrix {
    let mut m = QuantMatrix {
        code,
        rows,
        cols,
        group,
        block_rows: 1,
        codes: (0..code.code_bytes(rows * cols).unwrap())
            .map(|_| match noise.next() as u8 {
                b if code == QuantCode::F8E4M3 && b & 0x7F == 0x7F => b ^ 1,
                b => b,
            })
            .collect(),
        scales: Vec::new(),
        zeros: Vec::new(),
        mins: Vec::new(),
    };
    if let QuantCode::Blocks(f) = code {
        // Finite, small f16 scales where each format has them.
        let (size, at): (usize, &[usize]) = match f {
            NumberFormat::Q4_K => (144, &[0, 2]),
            NumberFormat::Q5_K => (176, &[0, 2]),
            NumberFormat::Q5_1 => (24, &[0, 2]),
            NumberFormat::Q2_K => (84, &[80, 82]),
            NumberFormat::Q3_K => (110, &[108]),
            NumberFormat::Q6_K => (210, &[208]),
            NumberFormat::IQ4_XS => (136, &[0]),
            NumberFormat::IQ2_S => (82, &[0]),
            other => panic!("no blocks of {other:?} here"),
        };
        for b in m.codes.chunks_exact_mut(size) {
            for &at in at {
                let half = attunellm_core::f32_to_f16((noise.next() % 100 + 1) as f32 * 1e-5);
                b[at..at + 2].copy_from_slice(&half.to_le_bytes());
            }
        }
        m.validate().unwrap();
        return m;
    }
    m.scales = (0..m.blocks())
        .map(|_| {
            let half = attunellm_core::f32_to_f16((noise.next() % 1000 + 1) as f32 * 1e-5);
            attunellm_core::f16_to_f32(half)
        })
        .collect();
    if code.has_zeros() {
        let top = if code == QuantCode::U4 { 16 } else { 256 };
        m.zeros = (0..m.blocks())
            .map(|_| (noise.next() % top) as u8)
            .collect();
    }
    m.validate().unwrap();
    m
}

/// Every storage and format an expert can have, at widths that fill the
/// tensor cores' tiles and widths that do not, for few and many tokens.
#[test]
#[ignore = "needs a GPU"]
fn experts_multiply_as_the_reference() {
    let (g, c) = (gpu(), CpuBackend);
    let mut noise = Noise(0xFEED_5EED_1234);
    let experts = 7;
    let blocks = |f| Some(QuantCode::Blocks(f));
    let formats = [
        ("f32", None, Dtype::F32),
        ("f16", None, Dtype::F16),
        ("uint4", Some(QuantCode::U4), Dtype::F16),
        ("uint8", Some(QuantCode::U8), Dtype::F16),
        ("int8", Some(QuantCode::I8), Dtype::F16),
        ("fp8", Some(QuantCode::F8E4M3), Dtype::F16),
        ("Q4_K", blocks(NumberFormat::Q4_K), Dtype::F16),
        ("Q6_K", blocks(NumberFormat::Q6_K), Dtype::F16),
        ("Q5_K", blocks(NumberFormat::Q5_K), Dtype::F16),
        ("Q5_1", blocks(NumberFormat::Q5_1), Dtype::F16),
        ("Q3_K", blocks(NumberFormat::Q3_K), Dtype::F16),
        ("nvfp4", Some(QuantCode::F4E2M1), Dtype::F16),
        ("IQ4_XS", blocks(NumberFormat::IQ4_XS), Dtype::F16),
        ("IQ2_S", blocks(NumberFormat::IQ2_S), Dtype::F16),
        // Does not pack: kept as f16.
        ("Q2_K", blocks(NumberFormat::Q2_K), Dtype::F16),
    ];
    for (name, code, dtype) in formats {
        let shapes: &[(usize, usize, usize)] = match code {
            Some(QuantCode::Blocks(NumberFormat::Q5_1)) => &[(100, 512, 32), (256, 256, 32)],
            Some(QuantCode::Blocks(_)) => &[(100, 512, 256), (256, 256, 256)],
            None => &[(96, 64, 0), (50, 36, 0), (17, 30, 0)],
            // The last does not pack: kept as f16.
            Some(_) => &[
                (128, 256, 128),
                (100, 512, 32),
                (64, 192, 192),
                (40, 48, 16),
            ],
        };
        for &(outs, cols, group) in shapes {
            let (mut on_gpu, mut on_cpu) = (Vec::new(), Vec::new());
            for _ in 0..experts {
                match code {
                    Some(code) => {
                        let m = quant(&mut noise, code, outs, cols, group);
                        on_gpu.push(g.upload_quant(&m, dtype).unwrap());
                        on_cpu.push(m.dequantize());
                    }
                    None => {
                        let v = noise.values(outs * cols);
                        on_gpu.push(g.upload_as(&v, dtype).unwrap());
                        on_cpu.push(c.upload_as(&v, dtype).unwrap());
                    }
                }
            }
            let w = g.upload_experts(on_gpu, experts).unwrap();
            let cw = c.upload_experts(on_cpu, experts).unwrap();
            for rows in [1, 3, 40] {
                let route = MoeRoute {
                    experts,
                    top_k: 3,
                    normalize: true,
                };
                let scores: Vec<f32> = noise.values(rows * experts);
                let (a, b) = route_both(&g, &scores, rows, route, None);
                let pairs = 3 * rows;
                let x = noise.values(rows * cols);
                let (gx, mut by_pair) = (g.upload(&x).unwrap(), g.alloc(pairs * cols).unwrap());
                g.gather_rows(&gx, cols, &a.row_of, &mut by_pair).unwrap();
                let mut y = g.alloc(pairs * outs).unwrap();
                g.matmul_experts(&w, experts, &by_pair, &a, cols, &mut y)
                    .unwrap();
                let mut got = g.alloc(rows * outs).unwrap();
                let shared = noise.values(rows * outs);
                let gate = noise.values(rows);
                let (gs, gg) = (g.upload(&shared).unwrap(), g.upload(&gate).unwrap());
                g.combine_experts(&y, outs, rows, 3, &a, Some((&gs, &gg)), &mut got)
                    .unwrap();

                let mut by_pair = vec![0.0; pairs * cols];
                c.gather_rows(&x, cols, &b.row_of, &mut by_pair).unwrap();
                let mut y = vec![0.0; pairs * outs];
                c.matmul_experts(&cw, experts, &by_pair, &b, cols, &mut y)
                    .unwrap();
                let mut want = vec![0.0; rows * outs];
                c.combine_experts(&y, outs, rows, 3, &b, Some((&shared, &gate)), &mut want)
                    .unwrap();
                let off = worst(&down(&g, &got, rows * outs), &want);
                println!("{name} {outs} by {cols}, {rows} tokens: off by {off:.1e}");
                // Activations are rounded to f16 for the tensor cores.
                let limit = if code.is_none() { 1e-5 } else { 2e-3 };
                assert!(off < limit, "{name} {outs} by {cols}, {rows} tokens: {off}");
            }
        }
    }
}

fn fixture(parts: &[&str]) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("../attunellm-model/tests/fixtures");
    p.extend(parts);
    p
}

fn model<B: Backend>(b: B, name: &str, precision: Precision) -> Llama<B> {
    model_with(b, name, precision, None)
}

fn model_with<B: Backend>(
    b: B,
    name: &str,
    precision: Precision,
    slots: Option<usize>,
) -> Llama<B> {
    let dir = format!("tiny_{name}");
    let json = std::fs::read_to_string(fixture(&[&dir, "config.json"])).unwrap();
    let config = LlamaConfig::from_json(&json).unwrap();
    let file = WeightFile::open(fixture(&[&dir, "model.safetensors"])).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    let kv = KvLayout::for_batch(4, 64, 16);
    Llama::with_expert_slots(b, config, &weights, kv, precision, slots).unwrap()
}

const FAMILIES: [&str; 5] = [
    "qwen3_moe",
    "qwen2_moe",
    "qwen35_moe",
    "mixtral",
    "gemma4_moe",
];

fn logits_off<B: Backend>(
    m: &mut Llama<B>,
    prompt: &[u32],
    want: &mut dyn FnMut(usize, u32) -> Vec<f32>,
) -> f32 {
    let mut off = 0.0f32;
    for (pos, &t) in prompt.iter().enumerate() {
        let want = want(pos, t);
        let got = m.forward(t, pos).unwrap();
        off = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(off, f32::max);
    }
    off
}

/// How far the GPU's logits are from the CPU's in the same precision.
fn off_the_cpu(name: &str, precision: Precision, prompt: &[u32]) -> f32 {
    off_from(
        &mut model(gpu(), name, precision),
        &mut model(CpuBackend, name, precision),
        prompt,
    )
}

/// How far `m`'s logits are from the CPU model's.
fn off_from<B: Backend>(m: &mut Llama<B>, on_cpu: &mut Llama<CpuBackend>, prompt: &[u32]) -> f32 {
    logits_off(m, prompt, &mut |pos, t| {
        on_cpu.forward(t, pos).unwrap().to_vec()
    })
}

#[test]
#[ignore = "needs a GPU"]
fn tiny_mixtures_match_transformers() {
    let refs = WeightFile::open(fixture(&["tiny_moe_ref.safetensors"])).unwrap();
    let registry = DequantRegistry::with_defaults();
    let cases: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture(&["tiny_moe_ref.json"])).unwrap())
            .unwrap();
    let mut wrong = Vec::new();
    for name in FAMILIES {
        let read = |key: &str| -> Vec<Vec<u32>> {
            serde_json::from_value(cases[name][key].clone()).unwrap()
        };
        let (prompts, greedy) = (read("prompts"), read("greedy_12"));
        let mut m = model(gpu(), name, Precision::all(Dtype::F32));
        let logits = load_f32(&refs, &registry, &format!("{name}_logits_0")).unwrap();
        let off = logits_off(&mut m, &prompts[0], &mut |pos, _| {
            logits[pos * VOCAB..(pos + 1) * VOCAB].to_vec()
        });
        println!("{name} f32: logits within {off:.1e} of transformers");
        if off >= 2e-4 {
            wrong.push(format!("{name} f32: {off}"));
        }
        // Rounding these models' weights to f16 moves their logits by up to
        // 0.12, so f16 is held to the CPU's with the same weights.
        let halves = Precision {
            weights: Dtype::F16,
            ..Precision::all(Dtype::F32)
        };
        let off = off_the_cpu(name, halves, &prompts[0]);
        println!("{name} f16: logits within {off:.1e} of the CPU's");
        // The GPU keeps a Gated DeltaNet's matrices in f16 then, and the CPU
        // in f32: rounded on the CPU at the same tokens, they move this
        // prompt's logits, of up to 7.3, by 6.7e-3.
        let limit = if name.contains("qwen35") {
            1.5e-2
        } else {
            2e-3
        };
        if off >= limit {
            wrong.push(format!("{name} f16: {off}"));
        }
        let mut m = model(gpu(), name, Precision::all(Dtype::F32));
        if generate_batch(&mut m, &prompts, 12, &[]).unwrap() != greedy {
            wrong.push(format!("{name}: other tokens"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// int8 experts, packed for the tensor cores, against the CPU's int8. The
/// kernel rounds its inputs to f16, which moves some of these random models
/// ten times as far as others: each is held to twice what rounding its
/// weights to f16 does on the CPU.
#[test]
#[ignore = "needs a GPU"]
fn tiny_mixtures_in_int8_match_the_cpu() {
    let mut wrong = Vec::new();
    for name in FAMILIES {
        let precision = Precision {
            weights: Dtype::I8,
            ..Precision::all(Dtype::F32)
        };
        let prompt: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
        let off = off_the_cpu(name, precision, &prompt);
        let halves = Precision {
            weights: Dtype::F16,
            ..Precision::all(Dtype::F32)
        };
        let rounding = off_from(
            &mut model(CpuBackend, name, halves),
            &mut model(CpuBackend, name, Precision::all(Dtype::F32)),
            &prompt,
        );
        println!("{name} int8: logits within {off:.1e} of the CPU's, f16 rounding {rounding:.1e}");
        if off >= 2.0 * rounding {
            wrong.push(format!("{name}: {off}, f16 rounding {rounding}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// Experts that do not all fit on the GPU: whatever tokens a step has and
/// however few slots there are, each is multiplied by its own expert.
#[test]
#[ignore = "needs a GPU"]
fn experts_come_from_the_host_when_needed() {
    let g = gpu();
    let mut noise = Noise(0xCAFE_1234);
    let (experts, outs, cols) = (300, 96, 128);
    let matrices: Vec<QuantMatrix> = (0..experts)
        .map(|_| quant(&mut noise, QuantCode::U4, outs, cols, 128))
        .collect();
    let upload = |slots| {
        let all = matrices
            .iter()
            .map(|m| g.upload_quant(m, Dtype::F16).unwrap())
            .collect();
        g.upload_experts(all, slots).unwrap()
    };
    let whole = upload(experts);
    for slots in [1, 5, 40, 299] {
        let w = upload(slots);
        for (step, rows) in [1, 1, 2, 1, 30, 1, 200, 3, 1, 64].into_iter().enumerate() {
            let route = MoeRoute {
                experts,
                top_k: 4,
                normalize: true,
            };
            let scores = g.upload(&noise.values(rows * experts)).unwrap();
            let mut picks = ExpertPicks::new(&g, route, rows).unwrap();
            g.route_experts(&scores, rows, route, None, &mut picks)
                .unwrap();
            let x = g.upload(&noise.values(4 * rows * cols)).unwrap();
            let run = |w: &CudaBuffer| {
                let mut out = g.alloc(4 * rows * outs).unwrap();
                g.matmul_experts(w, experts, &x, &picks, cols, &mut out)
                    .unwrap();
                down(&g, &out, 4 * rows * outs)
            };
            let want = run(&whole);
            assert!(want.iter().any(|v| *v != 0.0));
            // Twice: the second finds what fits already there.
            assert_eq!(run(&w), want, "{slots} slots, step {step}");
            assert_eq!(run(&w), want, "{slots} slots, step {step} again");
        }
    }
}

/// A whole model keeping 1, 2 or 3 experts a layer on the GPU, its decode
/// steps replayed as graphs, writes what it writes with all of them there.
#[test]
#[ignore = "needs a GPU"]
fn a_mixture_writes_the_same_from_the_host() {
    for name in FAMILIES {
        for weights in [Dtype::F16, Dtype::I8] {
            let precision = Precision {
                weights,
                ..Precision::all(Dtype::F32)
            };
            let prompts: Vec<Vec<u32>> = (0..4)
                .map(|s| {
                    (0..5 + s)
                        .map(|i| (i * 7 + s * 5 + 3) % VOCAB as u32)
                        .collect()
                })
                .collect();
            let want = generate_batch(&mut model(gpu(), name, precision), &prompts, 24, &[]);
            let want = want.unwrap();
            for slots in 1..=3 {
                let mut m = model_with(gpu(), name, precision, Some(slots));
                assert_eq!(m.expert_slots().unwrap().0, slots);
                let got = generate_batch(&mut m, &prompts, 24, &[]).unwrap();
                assert_eq!(got, want, "{name} {} {slots}", weights.name());
            }
        }
    }
}
