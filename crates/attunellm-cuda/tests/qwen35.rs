//! Qwen3.5's Gated DeltaNet on the GPU: each kernel against the CPU
//! reference, then the tiny Qwen3.5 of attunellm-model's tests (see its
//! make_qwen35_fixtures.py) against transformers and the CPU.
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use attunellm_core::{
    Backend, DeltaNet, DeviceIndices, Dtype, Event, HostIndices, Precision, Request, SPAN,
    SamplingParams, Scheduler, SchedulerConfig, generate, generate_batch, load_f32,
};
use attunellm_cpu::CpuBackend;
use attunellm_cuda::{CudaBackend, CudaBuffer, CudaIndices, recurrent_matrices};
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;
/// f16 on the GPU against f16 on the CPU. The GPU's recurrent matrices are f16
/// then, and the CPU's f32: rounded on the CPU at the same tokens, they move
/// position 6 by 1.2e-3. The f16 weights move it by 9e-2.
const F16_TOLERANCE: f32 = 3e-3;
const VOCAB: usize = 96;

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

fn indices(g: &CudaBackend, values: &[u32], limit: u32) -> (CudaIndices, HostIndices) {
    let mut on_gpu = g.alloc_indices(values.len()).unwrap();
    g.write_indices(values, limit, &mut on_gpu).unwrap();
    let mut on_cpu = CpuBackend.alloc_indices(values.len()).unwrap();
    CpuBackend
        .write_indices(values, limit, &mut on_cpu)
        .unwrap();
    assert_eq!(on_cpu.count(), values.len());
    (on_gpu, on_cpu)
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

/// Runs the convolution, the delta rule and the gated norm on both backends
/// for some steps over the same states, and compares outputs and states.
fn delta_net_matches_the_cpu(net: DeltaNet) {
    // Matrices in f16 are rounded as they are rewritten.
    let state_tolerance = if net.half_state { 2e-3 } else { TOLERANCE };
    let (g, c) = (gpu(), CpuBackend);
    let slots = 3;
    // Step 1: a fresh 5-token chunk in slot 2 and a fresh 1-token one in
    // slot 0. Step 2: both continue, and slot 1 starts. Then a token each,
    // for longer than products wait to join their matrix, slot 0 starting
    // again on the way; a longer chunk while some wait; and tokens again.
    let one: &[u32] = &[0, 1, 1, 0, 1, 1, 2, 0, 2, 1, 0, 0];
    let mut steps: Vec<&[u32]> = vec![
        &[0, 5, 2, 1, 5, 1, 0, 1],
        &[0, 1, 2, 0, 1, 3, 0, 0, 4, 2, 1, 1],
    ];
    steps.extend([one; 4]);
    steps.push(&[0, 1, 0, 1, 1, 1, 1, 0, 2, 1, 2, 0]);
    steps.extend([one; 9]);
    steps.push(&[0, 4, 1, 0, 4, 1, 2, 0]);
    steps.extend([one; 2]);
    // Prompts: chunks around the kernel's runs of 16 tokens and its blocks of
    // rows, next to a sequence that decodes, then more of the same prompts.
    steps.push(&[0, 33, 0, 1, 33, 1, 1, 0, 34, 16, 2, 0]);
    steps.push(&[0, 100, 0, 0, 100, 17, 1, 0, 117, 2, 2, 0]);
    steps.push(one);
    steps.push(&[0, 300, 2, 1]);
    steps.extend([one; 2]);
    let rows = 300;
    let w = net.in_width();
    let weight = data(net.conv_dim() * net.conv_kernel, 1);
    let (a_log, dt_bias) = (data(net.n_v_heads, 2), data(net.n_v_heads, 3));
    let norm = data(net.v_dim, 4);
    let (gw, ga, gd, gn) = (
        up(&g, &weight),
        up(&g, &a_log),
        up(&g, &dt_bias),
        up(&g, &norm),
    );
    let mut cs = (
        vec![0.5; slots * net.conv_state()],
        vec![0.5; slots * net.recurrent_state()],
    );
    // Every slot starts afresh before it is read, so any values will do.
    let on_gpu = slots * g.recurrent_state_len(net);
    let mut gs = (up(&g, &cs.0), up(&g, &vec![0.5; on_gpu]));
    for (k, spans) in steps.iter().enumerate() {
        let input: Vec<f32> = data(rows * w, 10 + k as u64)
            .iter()
            .map(|x| 3.0 * x)
            .collect();
        let gi = up(&g, &input);
        let (gsp, csp) = indices(&g, spans, 512);
        let mut cconv = vec![0.0; rows * net.conv_dim()];
        let mut gconv = g.alloc(rows * net.conv_dim()).unwrap();
        let used: usize = spans.chunks_exact(SPAN).map(|s| s[1] as usize).sum();
        c.conv1d_silu(&input, net, &weight, &csp, used, &mut cs.0, &mut cconv)
            .unwrap();
        g.conv1d_silu(&gi, net, &gw, &gsp, used, &mut gs.0, &mut gconv)
            .unwrap();
        let what = format!("{net:?}, step {k}");
        let n = used * net.conv_dim();
        assert_close(
            &format!("{what}: conv"),
            &down(&g, &gconv, n),
            &cconv[..n],
            TOLERANCE,
        );
        let mut ccore = vec![0.0; rows * net.value_dim()];
        let mut gcore = g.alloc(rows * net.value_dim()).unwrap();
        c.gated_delta_rule(
            &cconv, &input, net, &a_log, &dt_bias, &csp, used, &mut cs.1, &mut ccore,
        )
        .unwrap();
        g.gated_delta_rule(
            &gconv, &gi, net, &ga, &gd, &gsp, used, &mut gs.1, &mut gcore,
        )
        .unwrap();
        let n = used * net.value_dim();
        assert_close(
            &format!("{what}: delta rule"),
            &down(&g, &gcore, n),
            &ccore[..n],
            state_tolerance,
        );
        let mut cnorm = vec![0.0; rows * net.value_dim()];
        let mut gnorm = g.alloc(rows * net.value_dim()).unwrap();
        c.gated_rms_norm(&ccore, &input, net, &norm, 1e-6, used, &mut cnorm)
            .unwrap();
        g.gated_rms_norm(&gcore, &gi, net, &gn, 1e-6, used, &mut gnorm)
            .unwrap();
        assert_close(
            &format!("{what}: gated norm"),
            &down(&g, &gnorm, n),
            &cnorm[..n],
            state_tolerance,
        );
    }
    assert_close(
        "conv states",
        &down(&g, &gs.0, cs.0.len()),
        &cs.0,
        TOLERANCE,
    );
    assert_close(
        "recurrent states",
        &recurrent_matrices(net, &down(&g, &gs.1, on_gpu)),
        &cs.1,
        state_tolerance,
    );
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_delta_net_kernels_match_the_cpu() {
    // The tiny fixture's shape, and Qwen3.5's: key and value heads of 128,
    // 16 key heads shared by 32 value heads; in Hugging Face's order and in
    // llama.cpp's.
    for net in [
        DeltaNet {
            n_k_heads: 2,
            n_v_heads: 4,
            k_dim: 16,
            v_dim: 16,
            conv_kernel: 4,
            tiled: false,
            half_state: false,
            sigmoid_gate: false,
        },
        DeltaNet {
            n_k_heads: 16,
            n_v_heads: 32,
            k_dim: 128,
            v_dim: 128,
            conv_kernel: 4,
            tiled: false,
            half_state: false,
            sigmoid_gate: false,
        },
        // Qwen3.6 27B's.
        DeltaNet {
            n_k_heads: 16,
            n_v_heads: 48,
            k_dim: 128,
            v_dim: 128,
            conv_kernel: 4,
            tiled: false,
            half_state: true,
            sigmoid_gate: false,
        },
    ] {
        delta_net_matches_the_cpu(net);
        delta_net_matches_the_cpu(DeltaNet { tiled: true, ..net });
        delta_net_matches_the_cpu(DeltaNet {
            half_state: true,
            sigmoid_gate: false,
            ..net
        });
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn sigmoid_mul_matches_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    let n = 1000;
    let (x, gate) = (data(n, 7), data(n, 8));
    let mut cx = x.clone();
    c.sigmoid_mul(&mut cx, &gate, n).unwrap();
    let mut gx = up(&g, &x);
    g.sigmoid_mul(&mut gx, &up(&g, &gate), n).unwrap();
    assert_close("sigmoid_mul", &down(&g, &gx, n), &cx, TOLERANCE);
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

fn tiny<B: Backend>(backend: B, layout: KvLayout, precision: Precision) -> Llama<B> {
    let config = LlamaConfig::from_json(
        &std::fs::read_to_string(fixture("tiny_qwen35/config.json")).unwrap(),
    )
    .unwrap();
    let file = WeightFile::open(fixture("tiny_qwen35/model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    Llama::with_precision(backend, config, &weights, layout, precision).unwrap()
}

fn reference() -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_qwen35_ref.json")).unwrap())
            .unwrap();
    let ids = |key: &str| -> Vec<u32> {
        json[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect()
    };
    let file = WeightFile::open(fixture("tiny_qwen35_ref.safetensors")).unwrap();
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
fn tiny_qwen35_on_the_gpu_matches_transformers() {
    let (input, greedy, logits) = reference();
    let mut model = tiny(gpu(), KvLayout::for_batch(1, 64, 4), Precision::default());
    for (pos, &token) in input.iter().enumerate() {
        let diff = max_difference(
            model.forward(token, pos).unwrap(),
            &logits[pos * VOCAB..(pos + 1) * VOCAB],
        );
        assert!(
            diff < TOLERANCE,
            "position {pos}: largest difference {diff}"
        );
    }
    let mut model = tiny(gpu(), KvLayout::for_batch(1, 64, 4), Precision::default());
    assert_eq!(generate(&mut model, &input, 16, &[]).unwrap(), greedy);
    // Again from position 0, with graphs replaying recorded decode steps.
    assert_eq!(generate(&mut model, &input, 16, &[]).unwrap(), greedy);
    println!("qwen3.5: transformers' logits and tokens on the GPU");
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn tiny_qwen35_f16_on_the_gpu_matches_f16_on_the_cpu() {
    let (input, _, _) = reference();
    let half = Precision::all(Dtype::F16);
    let mut g = tiny(gpu(), KvLayout::for_batch(1, 64, 4), half);
    let mut c = tiny(CpuBackend, KvLayout::for_batch(1, 64, 4), half);
    for (pos, &token) in input.iter().enumerate() {
        let want = c.forward(token, pos).unwrap().to_vec();
        let got = g.forward(token, pos).unwrap();
        let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        let diff = max_difference(got, &want) / scale;
        assert!(diff < F16_TOLERANCE, "position {pos}: {diff}");
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn tiny_qwen35_batches_on_the_gpu_give_each_sequences_own_tokens() {
    let prompts: Vec<Vec<u32>> = vec![
        vec![1, 5, 9, 13, 17, 21],
        vec![2, 4],
        vec![90],
        vec![7, 7, 7, 30, 61],
    ];
    let mut one = tiny(
        CpuBackend,
        KvLayout::for_batch(1, 32, 4),
        Precision::default(),
    );
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| generate(&mut one, p, 10, &[]).unwrap())
        .collect();
    let mut many = tiny(
        gpu(),
        KvLayout {
            max_tokens: 4,
            ..KvLayout::for_batch(4, 32, 4)
        },
        Precision::default(),
    );
    assert_eq!(
        generate_batch(&mut many, &prompts, 10, &[]).unwrap(),
        expected
    );
}

/// Prompts of a conversation and of others with the same start, one after
/// another and then together: the tokens are those of a model that computes
/// every prompt in full, and most of what they share is not computed again.
#[test]
#[ignore = "needs a CUDA GPU"]
fn prompts_start_from_snapshots_of_the_recurrent_state() {
    let start: Vec<u32> = (0..24).map(|i| (i * 7 + 3) % 96).collect();
    let prompts: Vec<Vec<u32>> = (0..6u32)
        .map(|k| {
            let own = (0..4 + 2 * k).map(|i| (i * 5 + 11 * k) % 96);
            start.iter().copied().chain(own).collect()
        })
        .collect();
    let layout = KvLayout::for_batch(4, 64, 4);
    let mut plain = tiny(gpu(), layout, Precision::default());
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| generate(&mut plain, p, 12, &[]).unwrap())
        .collect();
    let mut model = tiny(gpu(), layout, Precision::default());
    let mut config = SchedulerConfig::for_model(&model);
    assert!(config.prefix_cache);
    config.states.as_mut().unwrap().min_tokens = 4;
    let mut scheduler = Scheduler::new(config);
    for together in [false, true] {
        let mut got = vec![(Vec::new(), 0); prompts.len()];
        for (id, prompt) in prompts.iter().enumerate() {
            let request = Request {
                id,
                prompt: prompt.clone(),
                max_new: 12,
                stop: Vec::new(),
                sampling: SamplingParams::default(),
                media: None,
            };
            scheduler.submit(request).unwrap();
            while !scheduler.is_idle() && (!together || id + 1 == prompts.len()) {
                for event in scheduler.step(&mut model).unwrap() {
                    if let Event::Finished {
                        id,
                        tokens,
                        cached_tokens,
                        ..
                    } = event
                    {
                        got[*id] = (tokens.clone(), *cached_tokens);
                    }
                }
            }
        }
        for (k, (tokens, cached)) in got.iter().enumerate() {
            assert_eq!(tokens, &expected[k], "prompt {k}, together {together}");
            // The third is the first to find a state where they part.
            let least = if k >= 2 || together { 20 } else { 0 };
            assert!(*cached >= least, "prompt {k}: {cached} cached");
        }
    }
}
