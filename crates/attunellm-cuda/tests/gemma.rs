//! The tiny Gemma 1, 2 and 3 models (attunellm-model's
//! make_gemma_family_fixtures.py) on the GPU: transformers' greedy tokens in
//! f32 with every attention kernel that can run them (sliding windows,
//! soft-capped scores and a query scale of their own), and f16 against f16
//! on the CPU.
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use attunellm_core::{
    AttentionKernel, AttentionPlan, Backend, BatchLanguageModel, Dtype, Event, NearLayout,
    Precision, Request, SamplingParams, Scheduler, SchedulerConfig, generate_batch,
};
use attunellm_cpu::CpuBackend;
use attunellm_cuda::CudaBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

const MODELS: [&str; 6] = [
    "tiny_gemma",
    "tiny_gemma2",
    "tiny_vaultgemma",
    "tiny_gemma3_long",
    "tiny_gemma3_scaled",
    "tiny_gemma3_vlm",
];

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

fn tiny<B: Backend>(backend: B, name: &str, precision: Precision) -> Llama<B> {
    tiny_as(backend, name, precision, KvLayout::for_batch(4, 64, 16))
}

fn tiny_as<B: Backend>(backend: B, name: &str, precision: Precision, layout: KvLayout) -> Llama<B> {
    let c = LlamaConfig::from_json(
        &std::fs::read_to_string(fixture(name).join("config.json")).unwrap(),
    )
    .unwrap();
    let file = WeightFile::open(fixture(name).join("model.safetensors")).unwrap();
    let w = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    Llama::with_precision(backend, c, &w, layout, precision).unwrap()
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn gemma_tokens_on_the_gpu_match_transformers_with_every_kernel_that_can_run_them() {
    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("tiny_gemma_family_ref.json")).unwrap(),
    )
    .unwrap();
    let prompts: Vec<Vec<u32>> = serde_json::from_value(json["prompts"].clone()).unwrap();
    for name in MODELS {
        let want: Vec<Vec<u32>> = serde_json::from_value(json[name]["greedy_12"].clone()).unwrap();
        let mut ran = Vec::new();
        for kernel in AttentionKernel::ALL {
            let mut m = tiny(CudaBackend::new().unwrap(), name, Precision::default());
            m.set_attention_plan(AttentionPlan::only(kernel));
            let got = generate_batch(&mut m, &prompts, 12, &[]).unwrap();
            assert_eq!(got, want, "{name} with {kernel:?} (or its fallback)");
            ran.push(kernel);
        }
        // f16 weights and caches on the GPU against the same on the CPU.
        let half = Precision::all(Dtype::F16);
        let mut cpu = tiny(CpuBackend, name, half);
        let mut gpu = tiny(CudaBackend::new().unwrap(), name, half);
        assert_eq!(
            generate_batch(&mut gpu, &prompts, 12, &[]).unwrap(),
            generate_batch(&mut cpu, &prompts, 12, &[]).unwrap(),
            "{name} in f16"
        );
        println!("{name}: transformers' tokens on the GPU, plans {ran:?}");
    }
}

/// Gemma 4 (make_gemma4_fixtures.py): transformers' greedy tokens in f32
/// with every plan (its full-attention layers, heads of 64 here, on the
/// step's kernel or the fallback that runs them), f16 against f16 on the
/// CPU, and the per-layer token tables kept on the host.
#[test]
#[ignore = "needs a CUDA GPU"]
fn gemma4_tokens_on_the_gpu_match_transformers() {
    let name = "tiny_gemma4";
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_gemma4_ref.json")).unwrap())
            .unwrap();
    let prompts: Vec<Vec<u32>> = serde_json::from_value(json["prompts"].clone()).unwrap();
    let want: Vec<Vec<u32>> = serde_json::from_value(json["greedy_12"].clone()).unwrap();
    for kernel in AttentionKernel::ALL {
        let mut m = tiny(CudaBackend::new().unwrap(), name, Precision::default());
        m.set_attention_plan(AttentionPlan::only(kernel));
        assert_eq!(
            generate_batch(&mut m, &prompts, 12, &[]).unwrap(),
            want,
            "{kernel:?}"
        );
    }
    let half = Precision::all(Dtype::F16);
    let on_cpu = generate_batch(&mut tiny(CpuBackend, name, half), &prompts, 12, &[]).unwrap();
    let mut gpu = tiny(CudaBackend::new().unwrap(), name, half);
    assert_eq!(
        generate_batch(&mut gpu, &prompts, 12, &[]).unwrap(),
        on_cpu,
        "f16"
    );
    // SAFETY (of the test): GPU tests run one at a time.
    unsafe { std::env::set_var(attunellm_model::PLE_ON_HOST, "1") };
    let mut host = tiny(CudaBackend::new().unwrap(), name, half);
    let got = generate_batch(&mut host, &prompts, 12, &[]).unwrap();
    unsafe { std::env::remove_var(attunellm_model::PLE_ON_HOST) };
    assert_eq!(got, on_cpu, "f16, tables on the host");
    println!("{name}: transformers' tokens on the GPU with every plan; f16 as on the CPU");
}

/// RecurrentGemma (make_recurrentgemma_fixtures.py): transformers' tokens in
/// f32 in a batch, which reads its prompts in chunks, and f16 against f16 on
/// the CPU.
#[test]
#[ignore = "needs a CUDA GPU"]
fn recurrentgemma_tokens_on_the_gpu_match_transformers() {
    let name = "tiny_recurrentgemma";
    let text = std::fs::read_to_string(fixture("tiny_recurrentgemma_ref.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let [prompts, want] = ["prompts", "greedy_12"]
        .map(|key| serde_json::from_value::<Vec<Vec<u32>>>(json[key].clone()).unwrap());
    let half = Precision::all(Dtype::F16);
    let on_cpu = generate_batch(&mut tiny(CpuBackend, name, half), &prompts, 12, &[]).unwrap();
    for (precision, want) in [(Precision::default(), want), (half, on_cpu)] {
        let mut gpu = tiny(CudaBackend::new().unwrap(), name, precision);
        let got = generate_batch(&mut gpu, &prompts, 12, &[]).unwrap();
        assert_eq!(got, want, "{precision:?}");
    }
}

/// DiffusionGemma (make_diffusiongemma_fixtures.py): transformers' blocks in
/// f32, alone and beside each other, and f16 against f16 on the CPU.
#[test]
#[ignore = "needs a CUDA GPU"]
fn diffusiongemma_blocks_on_the_gpu_match_transformers() {
    let name = "tiny_diffusiongemma";
    let read = |file: &str| std::fs::read_to_string(fixture(file)).unwrap();
    let json: serde_json::Value =
        serde_json::from_str(&read("tiny_diffusiongemma_ref.json")).unwrap();
    let [prompts, mut want] = ["prompts", "answers"]
        .map(|key| serde_json::from_value::<Vec<Vec<u32>>>(json[key].clone()).unwrap());
    for answer in &mut want {
        let end = answer.iter().position(|&t| t == 1);
        answer.truncate(end.map_or(answer.len(), |end| end + 1));
    }
    let half = Precision::all(Dtype::F16);
    let on_cpu = blocks(tiny_blocks(CpuBackend, name, half), &prompts);
    for (precision, want) in [(Precision::default(), want), (half, on_cpu)] {
        let gpu = tiny_blocks(CudaBackend::new().unwrap(), name, precision);
        assert_eq!(blocks(gpu, &prompts), want, "{precision:?}");
    }
}

/// T5Gemma, both of them (make_t5gemma_fixtures.py): transformers' tokens in
/// f32, three at once, whose answers are longer than the window; and f16
/// against f16 on the CPU.
#[test]
#[ignore = "needs a CUDA GPU"]
fn t5gemma_answers_on_the_gpu_match_transformers() {
    let text = std::fs::read_to_string(fixture("tiny_t5gemma_ref.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let of = |key: &str| serde_json::from_value::<Vec<Vec<u32>>>(json[key].clone()).unwrap();
    let prompts = of("prompts");
    let layout = KvLayout::for_batch(3, 64, 8);
    let half = Precision::all(Dtype::F16);
    for name in ["t5gemma", "t5gemma2"] {
        let folder = format!("tiny_{name}");
        let mut on_cpu = tiny_as(CpuBackend, &folder, half, layout);
        let on_cpu = generate_batch(&mut on_cpu, &prompts, 24, &[]).unwrap();
        for (precision, want) in [(Precision::default(), of(name)), (half, on_cpu)] {
            let mut gpu = tiny_as(CudaBackend::new().unwrap(), &folder, precision, layout);
            let got = generate_batch(&mut gpu, &prompts, 24, &[]).unwrap();
            assert_eq!(got, want, "{name}, {precision:?}");
        }
    }
}

/// `tiny` for a model that writes blocks, with its settings.
fn tiny_blocks<B: Backend>(backend: B, name: &str, precision: Precision) -> Llama<B> {
    let read = |file: &str| std::fs::read_to_string(fixture(&format!("{name}/{file}"))).unwrap();
    let mut c = LlamaConfig::from_json(&read("config.json")).unwrap();
    let settings = read("generation_config.json");
    c.diffusion = (c.diffusion).map(|d| d.with_settings(&settings).unwrap());
    let file = WeightFile::open(fixture(&format!("{name}/model.safetensors"))).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &c).unwrap();
    let layout = KvLayout {
        max_tokens: 40,
        ..KvLayout::for_batch(3, 128, 8)
    };
    Llama::with_precision(backend, c, &weights, layout, precision).unwrap()
}

/// 24 tokens after each prompt, its noise from the seed 100 and its place.
fn blocks<B: Backend>(mut model: Llama<B>, prompts: &[Vec<u32>]) -> Vec<Vec<u32>> {
    let mut scheduler = Scheduler::new(SchedulerConfig::for_model(&model));
    for (id, prompt) in prompts.iter().enumerate() {
        let sampling = SamplingParams {
            seed: 100 + id as u64,
            ..SamplingParams::default()
        };
        let request = Request {
            id,
            prompt: prompt.clone(),
            max_new: 24,
            stop: vec![1],
            sampling,
            media: None,
        };
        scheduler.submit(request).unwrap();
    }
    let mut answers = vec![Vec::new(); prompts.len()];
    while !scheduler.is_idle() {
        for event in scheduler.step(&mut model).unwrap() {
            if let Event::Finished { id, tokens, .. } = event {
                answers[*id] = tokens.clone();
            }
        }
    }
    answers
}

/// Layers with a sliding window on pages of their own, as many as the windows
/// of the batch reach: the tokens are those with every page, in texts long
/// enough for wider page tables and new graphs on the way (`table_width`).
#[test]
#[ignore = "needs a CUDA GPU"]
fn few_pages_for_sliding_layers_change_no_token() {
    let prompts: Vec<Vec<u32>> = [250usize, 3, 40, 251]
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            (0..n)
                .map(|k| ((i * 37 + k * 11 + k * k) % 90 + 3) as u32)
                .collect()
        })
        .collect();
    let shape = NearLayout {
        pages: 0,
        window: 8,
    };
    for name in ["tiny_gemma2", "tiny_gemma3_long", "tiny_gemma4"] {
        for kv_cache in [Dtype::F16, Dtype::I8] {
            let run = |near_pages: Option<usize>| {
                let precision = Precision {
                    kv_cache,
                    ..Precision::all(Dtype::F16)
                };
                let layout = KvLayout {
                    near_pages,
                    max_tokens: 100,
                    ..KvLayout::for_batch(4, 320, 4)
                };
                let mut m = tiny_as(CudaBackend::new().unwrap(), name, precision, layout);
                assert_eq!(m.near_pages().map(|n| n.pages), near_pages);
                generate_batch(&mut m, &prompts, 40, &[]).unwrap()
            };
            let near = shape.for_batch(4, 100, 4);
            assert_eq!(run(Some(near)), run(None), "{name}, {}", kv_cache.name());
        }
        println!("{name}: the same tokens with few near pages");
    }
}
