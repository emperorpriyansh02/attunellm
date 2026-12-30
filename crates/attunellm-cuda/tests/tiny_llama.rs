//! The tiny Llama on the GPU against Hugging Face transformers, with the same
//! fixtures and tolerance as the CPU test in attunellm-model, one sequence at
//! a time and in batches.
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use attunellm_core::{
    AttentionKernel, AttentionPlan, Dtype, Event, Precision, Request, SamplingParams, Scheduler,
    SchedulerConfig, SeqChunk, generate, generate_batch, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_cuda::CudaBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;

/// f16 on the GPU against f16 on the CPU. Both store the same halves and sum
/// in f32, but in a different order: a key or value the GPU computes a few
/// f32 ulps away can land on the other side of a half rounding boundary and
/// be stored one half ulp (about 1e-3 relative) apart, which then moves the
/// logits by up to about 1e-4 of their size (Qwen2 on a T4: 1.9e-4 with
/// logits up to 8.3). A real bug moves them by about 1.
const F16_TOLERANCE: f32 = 1e-3;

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

fn tiny<B: attunellm_core::Backend>(backend: B, layout: KvLayout) -> Llama<B> {
    tiny_as(backend, layout, Precision::default())
}

fn tiny_as<B: attunellm_core::Backend>(
    backend: B,
    layout: KvLayout,
    precision: Precision,
) -> Llama<B> {
    let config = LlamaConfig::from_json(
        &std::fs::read_to_string(fixture("tiny_llama/config.json")).unwrap(),
    )
    .unwrap();
    let file = WeightFile::open(fixture("tiny_llama/model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    Llama::with_precision(backend, config, &weights, layout, precision).unwrap()
}

fn gpu_backend() -> CudaBackend {
    CudaBackend::new().expect("a CUDA GPU")
}

fn gpu(layout: KvLayout) -> Llama<CudaBackend> {
    tiny(gpu_backend(), layout)
}

fn reference() -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_llama_ref.json")).unwrap())
            .unwrap();
    let ids = |key: &str| -> Vec<u32> {
        json[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect()
    };
    let file = WeightFile::open(fixture("tiny_llama_ref.safetensors")).unwrap();
    let logits = load_f32(&file, &DequantRegistry::with_defaults(), "logits").unwrap();
    (ids("input_ids"), ids("greedy_16"), logits)
}

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn logits_on_the_gpu_match_transformers() {
    let (input_ids, _, logits) = reference();
    let mut model = gpu(KvLayout::for_batch(1, 64, 4));
    for (pos, &token) in input_ids.iter().enumerate() {
        let got = model.forward(token, pos).unwrap();
        let diff = max_difference(got, &logits[pos * 96..(pos + 1) * 96]);
        assert!(
            diff < TOLERANCE,
            "position {pos}: largest difference {diff}"
        );
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn greedy_generation_on_the_gpu_matches_transformers() {
    let (input_ids, greedy, _) = reference();
    let mut model = gpu(KvLayout::for_batch(1, 64, 4));
    assert_eq!(generate(&mut model, &input_ids, 16, &[]).unwrap(), greedy);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_batch_on_the_gpu_matches_the_cpu() {
    // Three sequences of different lengths on scattered pages, so the batch
    // shrinks as the short ones end; cuBLAS runs while two or more are left.
    let prompts: [&[u32]; 3] = [
        &[1, 5, 9, 13, 17, 21, 25, 29, 33, 37],
        &[2, 4, 6],
        &[90, 80, 70, 60, 50, 40],
    ];
    let pages: [&[u32]; 3] = [&[7, 2, 11], &[0], &[5, 9]];
    let layout = KvLayout {
        page_size: 4,
        pages: 12,
        max_batch: 3,
        max_tokens: 3,
        max_context: 64,
        host_bytes: 0,
        near_pages: None,
        fit: None,
    };
    let mut on_gpu = gpu(layout);
    let mut on_cpu = tiny(CpuBackend, layout);
    for pos in 0..10 {
        let batch: Vec<SeqChunk> = (0..3)
            .filter(|&s| pos < prompts[s].len())
            .map(|s| SeqChunk {
                tokens: &prompts[s][pos..pos + 1],
                pos,
                pages: pages[s],
                near: None,
                slot: s,
                media: None,
                prompt_len: 0,
                outs: 1,
            })
            .collect();
        let expected = on_cpu.step_logits(&batch).unwrap().to_vec();
        let diff = max_difference(on_gpu.step_logits(&batch).unwrap(), &expected);
        assert!(
            diff < TOLERANCE,
            "position {pos}: largest difference {diff}"
        );
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn batched_generation_on_the_gpu_matches_the_cpu() {
    let prompts: Vec<Vec<u32>> = (0..9u32)
        .map(|i| (0..(i % 4 + 1)).map(|j| (i * 7 + j * 3) % 96).collect())
        .collect();
    let mut on_cpu = tiny(CpuBackend, KvLayout::for_batch(4, 32, 4));
    let expected = generate_batch(&mut on_cpu, &prompts, 12, &[]).unwrap();
    let mut on_gpu = gpu(KvLayout::for_batch(4, 32, 4));
    assert_eq!(
        generate_batch(&mut on_gpu, &prompts, 12, &[]).unwrap(),
        expected
    );
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn prompt_chunks_on_the_gpu_match_the_cpu() {
    // A 10-token prompt read as chunks of 4, 4 and 2 next to a generating
    // sequence: each chunk is many rows through cuBLAS and paged attention.
    let a: &[u32] = &[1, 5, 9, 13, 17, 21, 25, 29, 33, 37];
    let b: &[u32] = &[90, 80, 70, 60, 50];
    let (pages_a, pages_b): (&[u32], &[u32]) = (&[6, 1, 3], &[0, 4]);
    let layout = KvLayout::for_batch(2, 32, 4);
    let mut on_gpu = gpu(layout);
    let mut on_cpu = tiny(CpuBackend, layout);
    let steps = [(0, 4), (4, 8), (8, 10)];
    for (k, &(start, end)) in steps.iter().enumerate() {
        let chunks = [
            SeqChunk {
                tokens: &a[start..end],
                pos: start,
                pages: pages_a,
                near: None,
                slot: 0,
                media: None,
                prompt_len: 0,
                outs: 1,
            },
            SeqChunk {
                tokens: &b[k..k + 1],
                pos: k,
                pages: pages_b,
                near: None,
                slot: 1,
                media: None,
                prompt_len: 0,
                outs: 1,
            },
        ];
        let expected = on_cpu.step_logits(&chunks).unwrap().to_vec();
        let diff = max_difference(on_gpu.step_logits(&chunks).unwrap(), &expected);
        assert!(
            diff < TOLERANCE,
            "chunk {start}..{end}: largest difference {diff}"
        );
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn cached_prefix_pages_on_the_gpu_give_the_cpu_tokens() {
    // Prompts sharing 9 tokens, one at a time on the GPU: the later ones
    // reuse the first's cached pages and must match the CPU from scratch.
    let shared: Vec<u32> = vec![3, 14, 15, 92, 65, 35, 89, 79, 32];
    let prompts: Vec<Vec<u32>> = [vec![38], vec![46, 26], vec![43, 38, 32, 79]]
        .into_iter()
        .map(|tail| shared.iter().copied().chain(tail).collect())
        .collect();
    let mut on_cpu = tiny(CpuBackend, KvLayout::for_batch(1, 64, 4));
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| generate(&mut on_cpu, p, 10, &[]).unwrap())
        .collect();
    let mut on_gpu = gpu(KvLayout::for_batch(1, 32, 4));
    let mut s = Scheduler::new(SchedulerConfig::for_model(&on_gpu));
    for (id, prompt) in prompts.iter().enumerate() {
        s.submit(Request {
            id,
            prompt: prompt.clone(),
            max_new: 10,
            stop: Vec::new(),
            sampling: SamplingParams::default(),
            media: None,
        })
        .unwrap();
    }
    let mut got = vec![(Vec::new(), 0); 3];
    while !s.is_idle() {
        for e in s.step(&mut on_gpu).unwrap() {
            if let Event::Finished {
                id,
                tokens,
                cached_tokens,
                ..
            } = e
            {
                got[*id] = (tokens.clone(), *cached_tokens);
            }
        }
    }
    // Two whole pages and one token of a third, copied on the GPU.
    assert_eq!(got.iter().map(|g| g.1).collect::<Vec<_>>(), vec![0, 9, 9]);
    assert_eq!(got.into_iter().map(|g| g.0).collect::<Vec<_>>(), expected);
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn every_attention_kernel_gives_the_cpu_logits_and_tokens() {
    // Prompt chunks next to a generating sequence, then batched generation,
    // under each kernel alone on the GPU, against the CPU.
    let a: &[u32] = &[1, 5, 9, 13, 17, 21, 25, 29, 33, 37];
    let b: &[u32] = &[90, 80, 70, 60, 50];
    let (pages_a, pages_b): (&[u32], &[u32]) = (&[6, 1, 3], &[0, 4]);
    let layout = KvLayout::for_batch(2, 32, 4);
    let mut on_cpu = tiny(CpuBackend, layout);
    let steps = [(0, 4), (4, 8), (8, 10)];
    let mut expected = Vec::new();
    for (k, &(start, end)) in steps.iter().enumerate() {
        let chunks = [
            SeqChunk {
                tokens: &a[start..end],
                pos: start,
                pages: pages_a,
                near: None,
                slot: 0,
                media: None,
                prompt_len: 0,
                outs: 1,
            },
            SeqChunk {
                tokens: &b[k..k + 1],
                pos: k,
                pages: pages_b,
                near: None,
                slot: 1,
                media: None,
                prompt_len: 0,
                outs: 1,
            },
        ];
        expected.push(on_cpu.step_logits(&chunks).unwrap().to_vec());
    }
    let prompts: Vec<Vec<u32>> = (0..6u32)
        .map(|i| (0..(i % 3 + 2)).map(|j| (i * 11 + j * 5) % 96).collect())
        .collect();
    let mut cpu_batch = tiny(CpuBackend, KvLayout::for_batch(3, 32, 4));
    let expected_tokens = generate_batch(&mut cpu_batch, &prompts, 12, &[]).unwrap();
    for kernel in AttentionKernel::ALL {
        let mut on_gpu = gpu(layout);
        on_gpu.set_attention_plan(AttentionPlan::only(kernel));
        for (k, &(start, end)) in steps.iter().enumerate() {
            let chunks = [
                SeqChunk {
                    tokens: &a[start..end],
                    pos: start,
                    pages: pages_a,
                    near: None,
                    slot: 0,
                    media: None,
                    prompt_len: 0,
                    outs: 1,
                },
                SeqChunk {
                    tokens: &b[k..k + 1],
                    pos: k,
                    pages: pages_b,
                    near: None,
                    slot: 1,
                    media: None,
                    prompt_len: 0,
                    outs: 1,
                },
            ];
            let diff = max_difference(on_gpu.step_logits(&chunks).unwrap(), &expected[k]);
            assert!(diff < TOLERANCE, "{kernel:?}, chunk {start}..{end}: {diff}");
        }
        let mut batched = gpu(KvLayout::for_batch(3, 32, 4));
        batched.set_attention_plan(AttentionPlan::only(kernel));
        let tokens = generate_batch(&mut batched, &prompts, 12, &[]).unwrap();
        assert_eq!(tokens, expected_tokens, "{kernel:?}");
        println!("{kernel:?}: logits and tokens match the CPU");
    }
}

/// Six sequences generating and two reading prompts in one step: the first
/// six run the plan's decode kernel and the prompts its kernel of tiles, in
/// f32 (tiled) and in f16 (tiled and tensor-prefill; tensor-decode too).
#[test]
#[ignore = "needs a CUDA GPU"]
fn a_step_of_prompts_and_generating_sequences_matches_the_cpu() {
    let prompts: Vec<Vec<u32>> = (0..8u32)
        .map(|i| (0..5 + 3 * i).map(|j| (i * 17 + j * 7) % 96).collect())
        .collect();
    let pages: Vec<Vec<u32>> = (0..8u32)
        .map(|i| (0..8).map(|p| p * 8 + i).collect())
        .collect();
    let layout = KvLayout {
        max_tokens: 192,
        ..KvLayout::for_batch(8, 32, 4)
    };
    let chunk = |i: usize, from: usize, to: usize| SeqChunk {
        tokens: &prompts[i][from..to],
        pos: from,
        pages: &pages[i],
        near: None,
        slot: i,
        media: None,
        prompt_len: 0,
        outs: 1,
    };
    let ends: Vec<usize> = prompts.iter().map(Vec::len).collect();
    let first: Vec<_> = (0..6).map(|i| chunk(i, 0, ends[i] - 1)).collect();
    let mixed: Vec<_> = (0..6)
        .map(|i| chunk(i, ends[i] - 1, ends[i]))
        .chain((6..8).map(|i| chunk(i, 0, ends[i])))
        .collect();
    for (dtype, tolerance) in [(Dtype::F32, TOLERANCE), (Dtype::F16, 2e-2)] {
        let precision = Precision::all(dtype);
        let mut on_cpu = tiny_as(CpuBackend, layout, precision);
        on_cpu.step(&first).unwrap();
        let expected = on_cpu.step_logits(&mixed).unwrap().to_vec();
        for prefill in [AttentionKernel::Tiled, AttentionKernel::TensorPrefill] {
            for decode in AttentionKernel::ALL {
                let mut on_gpu = tiny_as(gpu_backend(), layout, precision);
                on_gpu.set_attention_plan(AttentionPlan {
                    decode,
                    decode_one: decode,
                    decode_long: decode,
                    prefill,
                });
                on_gpu.step(&first).unwrap();
                let diff = max_difference(on_gpu.step_logits(&mixed).unwrap(), &expected);
                assert!(
                    diff < tolerance,
                    "{dtype:?}, {decode:?}, {prefill:?}: {diff}"
                );
            }
        }
        println!("{dtype:?}: a mixed step matches the CPU on every pair of kernels");
    }
}

/// Chunks with a draft at their end: the logits after each drafted token are
/// those of feeding them one at a time, also when the tokens before were a
/// draft that failed, written over in the cache.
#[test]
#[ignore = "needs a CUDA GPU"]
fn a_draft_on_the_gpu_gets_the_cpu_logits_after_each_of_its_tokens() {
    let text: Vec<u32> = (0..30).map(|i| (i * 13 + 5) % 96).collect();
    let layout = KvLayout {
        max_tokens: 64,
        ..KvLayout::for_batch(16, 32, 4)
    };
    let chunk = |tokens, pos, slot: usize, outs| SeqChunk {
        tokens,
        pos,
        pages: [&[3, 1, 6, 2, 9, 8, 10, 15], &[0, 4, 5, 7, 11, 12, 13, 14]][slot],
        near: None,
        slot,
        media: None,
        prompt_len: 0,
        outs,
    };
    let wrong = [text[5], 90, 91, 92, 93, 94, 95];
    let first = [chunk(&text[..5], 0, 0, 1), chunk(&text[..20], 0, 1, 1)];
    let failed = [chunk(&wrong, 5, 0, 7), chunk(&text[20..21], 20, 1, 1)];
    let last = [chunk(&text[6..13], 6, 0, 7), chunk(&text[21..30], 21, 1, 9)];
    for (dtype, tolerance) in [(Dtype::F32, TOLERANCE), (Dtype::F16, 2e-2)] {
        let precision = Precision::all(dtype);
        let mut on_cpu = tiny_as(CpuBackend, layout, precision);
        on_cpu.step(&first).unwrap();
        let expected = on_cpu.step_logits(&failed).unwrap().to_vec();
        let expected_last = on_cpu.step_logits(&last).unwrap().to_vec();
        for prefill in [AttentionKernel::Tiled, AttentionKernel::TensorPrefill] {
            let mut on_gpu = tiny_as(gpu_backend(), layout, precision);
            on_gpu.set_attention_plan(AttentionPlan {
                prefill,
                ..on_gpu.attention_plan()
            });
            on_gpu.step(&first).unwrap();
            for (chunks, expected) in [(&failed, &expected), (&last, &expected_last)] {
                let diff = max_difference(on_gpu.step_logits(chunks).unwrap(), expected);
                assert!(diff < tolerance, "{dtype:?}, {prefill:?}: {diff}");
            }
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn f16_on_the_gpu_matches_f16_on_the_cpu() {
    // The CPU stores f16 by rounding; the GPU stores real halves. Both then
    // compute in f32, so up to 4 rows a step they agree as closely as f32
    // runs do. Steps of more rows also round the activations to half for the
    // tensor cores, which moves logits by about a thousandth of their size.
    let half = Precision::all(Dtype::F16);
    let (input_ids, _, _) = reference();
    let mut on_gpu = tiny_as(gpu_backend(), KvLayout::for_batch(1, 64, 4), half);
    let mut on_cpu = tiny_as(CpuBackend, KvLayout::for_batch(1, 64, 4), half);
    for (pos, &token) in input_ids.iter().enumerate() {
        let expected = on_cpu.forward(token, pos).unwrap().to_vec();
        let diff = max_difference(on_gpu.forward(token, pos).unwrap(), &expected);
        assert!(
            diff < F16_TOLERANCE,
            "position {pos}: largest difference {diff}"
        );
    }
    // Three sequences decoding together (3 rows), then a 10-row prompt chunk
    // next to one of them.
    let prompts: [&[u32]; 3] = [&[1, 5, 9, 13, 17, 21], &[2, 4, 6, 8], &[90, 80, 70, 60, 50]];
    let pages: [&[u32]; 3] = [&[7, 2, 11], &[0], &[5, 9]];
    let layout = KvLayout {
        page_size: 4,
        pages: 12,
        max_batch: 3,
        max_tokens: 16,
        max_context: 64,
        host_bytes: 0,
        near_pages: None,
        fit: None,
    };
    let mut on_gpu = tiny_as(gpu_backend(), layout, half);
    let mut on_cpu = tiny_as(CpuBackend, layout, half);
    for pos in 0..4 {
        let batch: Vec<SeqChunk> = (0..3)
            .map(|s| SeqChunk {
                tokens: &prompts[s][pos..pos + 1],
                pos,
                pages: pages[s],
                near: None,
                slot: s,
                media: None,
                prompt_len: 0,
                outs: 1,
            })
            .collect();
        let expected = on_cpu.step_logits(&batch).unwrap().to_vec();
        let diff = max_difference(on_gpu.step_logits(&batch).unwrap(), &expected);
        assert!(
            diff < F16_TOLERANCE,
            "decode at {pos}: largest difference {diff}"
        );
    }
    let long: Vec<u32> = (0..10).map(|i| (i * 9 + 3) % 96).collect();
    let chunks = [
        SeqChunk {
            tokens: &long,
            pos: 0,
            pages: &[3, 4, 6],
            near: None,
            slot: 0,
            media: None,
            prompt_len: 0,
            outs: 1,
        },
        SeqChunk {
            tokens: &prompts[0][4..5],
            pos: 4,
            pages: pages[0],
            near: None,
            slot: 1,
            media: None,
            prompt_len: 0,
            outs: 1,
        },
    ];
    let expected = on_cpu.step_logits(&chunks).unwrap().to_vec();
    let got = on_gpu.step_logits(&chunks).unwrap().to_vec();
    let scale = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let diff = max_difference(&got, &expected);
    println!("f16 10-row chunk: largest difference {diff} of logits up to {scale}");
    assert!(diff < 2e-2 * scale.max(1.0), "a 10-row chunk: {diff}");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn decode_graphs_give_the_same_tokens_as_kernel_by_kernel() {
    let prompts: Vec<Vec<u32>> = (0..9u32)
        .map(|i| (0..(i % 4 + 1)).map(|j| (i * 7 + j * 3) % 96).collect())
        .collect();
    for precision in [Precision::default(), Precision::all(Dtype::F16)] {
        for kernel in AttentionKernel::ALL {
            let layout = KvLayout::for_batch(4, 32, 4);
            let mut plain = tiny_as(gpu_backend(), layout, precision);
            plain.set_graphs(false);
            plain.set_attention_plan(AttentionPlan::only(kernel));
            let expected = generate_batch(&mut plain, &prompts, 12, &[]).unwrap();
            assert_eq!(plain.recorded_graphs(), 0);
            let mut graphed = tiny_as(gpu_backend(), layout, precision);
            graphed.set_attention_plan(AttentionPlan::only(kernel));
            let got = generate_batch(&mut graphed, &prompts, 12, &[]).unwrap();
            assert!(graphed.graphs_enabled());
            assert!(
                graphed.recorded_graphs() > 0,
                "{kernel:?}: nothing recorded"
            );
            assert_eq!(got, expected, "{} {kernel:?}", precision.name());
            println!(
                "{} {kernel:?}: {} decode graphs, same tokens",
                precision.name(),
                graphed.recorded_graphs()
            );
        }
    }
}
