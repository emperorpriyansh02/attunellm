//! Embedding models on the GPU: the encoder kernels against the CPU, then
//! the tiny encoders and tiny_qwen3 as an embedder against their own code
//! (attunellm-model's make_embed_fixtures.py).
//!
//! Needs a CUDA GPU: `cargo test -p attunellm-cuda --features cuda -- --ignored`

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use attunellm_core::{
    Backend, Dense, DenseActivation, Dtype, EmbedSpec, Pooling, Precision, Projected, cosine,
    embed_all, load_f32, normalize, pool,
};
use attunellm_cpu::CpuBackend;
use attunellm_cuda::{CudaBackend, CudaBuffer};
use attunellm_loader::WeightFile;
use attunellm_model::{
    Encoder, EncoderConfig, EncoderWeights, KvLayout, Llama, LlamaConfig, LlamaWeights,
    embedding_projection,
};
use attunellm_quant::DequantRegistry;

const TOLERANCE: f32 = 1e-4;
const D: usize = 64;

fn data(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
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

#[test]
#[ignore = "needs a CUDA GPU"]
fn the_encoder_kernels_match_the_cpu() {
    let (g, c) = (gpu(), CpuBackend);
    for (rows, d) in [(3, 64), (7, 384), (5, 1024)] {
        let (x, y) = (data(rows * d, 1), data(rows * d, 2));
        let (w, b) = (data(d, 3), data(d, 4));
        let (gw, gb) = (up(&g, &w), up(&g, &b));
        let mut cout = vec![0.0; rows * d];
        c.layer_norm(&x, &w, &b, 1e-12, rows, &mut cout).unwrap();
        let mut gout = g.alloc(rows * d).unwrap();
        g.layer_norm(&up(&g, &x), &gw, &gb, 1e-12, rows, &mut gout)
            .unwrap();
        assert_close(
            &format!("layer_norm {rows}x{d}"),
            &down(&g, &gout, rows * d),
            &cout,
            TOLERANCE,
        );
        let mut cx = x.clone();
        c.add_layer_norm(&mut cx, &y, &w, &b, 1e-5, rows).unwrap();
        let mut gx = up(&g, &x);
        g.add_layer_norm(&mut gx, &up(&g, &y), &gw, &gb, 1e-5, rows)
            .unwrap();
        assert_close(
            &format!("add_layer_norm {rows}x{d}"),
            &down(&g, &gx, rows * d),
            &cx,
            TOLERANCE,
        );
        let mut cx = x.clone();
        c.bias_add(&mut cx, &b, rows).unwrap();
        let mut gx = up(&g, &x);
        g.bias_add(&mut gx, &gb, rows).unwrap();
        assert_close(
            &format!("bias_add {rows}x{d}"),
            &down(&g, &gx, rows * d),
            &cx,
            TOLERANCE,
        );
        for tanh in [false, true] {
            let mut cx = x.clone();
            c.gelu(&mut cx, rows * d, tanh).unwrap();
            let mut gx = up(&g, &x);
            g.gelu(&mut gx, rows * d, tanh).unwrap();
            assert_close(
                &format!("gelu tanh {tanh} {rows}x{d}"),
                &down(&g, &gx, rows * d),
                &cx,
                1e-6,
            );
        }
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

fn inputs() -> Vec<Vec<u32>> {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixture("tiny_embed_ref.json")).unwrap())
            .unwrap();
    json["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            i.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect()
        })
        .collect()
}

fn reference(name: &str, i: usize) -> Vec<f32> {
    let file = WeightFile::open(fixture("tiny_embed_ref.safetensors")).unwrap();
    load_f32(
        &file,
        &DequantRegistry::with_defaults(),
        &format!("{name}_{i}"),
    )
    .unwrap()
}

fn encoder(name: &str, precision: Precision) -> Encoder<CudaBackend> {
    let config = EncoderConfig::from_json(
        &std::fs::read_to_string(fixture(&format!("tiny_{name}/config.json"))).unwrap(),
    )
    .unwrap();
    let file = WeightFile::open(fixture(&format!("tiny_{name}/model.safetensors"))).unwrap();
    let weights = EncoderWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    let spec = EmbedSpec {
        pooling: Pooling::Mean,
        normalize: true,
    };
    Encoder::new(gpu(), config, &weights, spec, precision, 4, 64, 64).unwrap()
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn tiny_encoders_on_the_gpu_match_their_own_code() {
    let inputs = inputs();
    for name in ["bert", "xlmr", "nomic"] {
        let mut model = encoder(name, Precision::default());
        println!("{name}: attention {}", model.attention_kernel().name());
        let all: Vec<&[u32]> = inputs.iter().map(Vec::as_slice).collect();
        let hidden = model.hidden(&all).unwrap().to_vec();
        let mut first = 0;
        for (i, input) in inputs.iter().enumerate() {
            let rows = &hidden[first * D..(first + input.len()) * D];
            assert_close(
                &format!("{name}, input {i}"),
                rows,
                &reference(name, i),
                TOLERANCE,
            );
            first += input.len();
        }
        // f16 weights: the same directions.
        let full = embed_all(&mut model, &inputs).unwrap();
        let half = embed_all(&mut encoder(name, Precision::all(Dtype::F16)), &inputs).unwrap();
        for (a, b) in full.iter().zip(&half) {
            let cos = cosine(a, b);
            println!("{name}: f16 against f32, cosine {cos:.6}");
            assert!(cos > 0.999);
        }
    }
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn a_decoder_embeds_on_the_gpu() {
    let inputs = inputs();
    let config = LlamaConfig::from_json(
        &std::fs::read_to_string(fixture("tiny_qwen3/config.json")).unwrap(),
    )
    .unwrap();
    let file = WeightFile::open(fixture("tiny_qwen3/model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    let mut model = Llama::new(gpu(), config, &weights, KvLayout::for_batch(4, 32, 4)).unwrap();
    let spec = EmbedSpec {
        pooling: Pooling::LastToken,
        normalize: true,
    };
    model.set_embed_spec(spec);
    let got = embed_all(&mut model, &inputs).unwrap();
    for (i, v) in got.iter().enumerate() {
        let mut want = vec![0.0; D];
        pool(&reference("qwen3", i), D, spec, &mut want);
        assert_close(&format!("qwen3 last token, input {i}"), v, &want, TOLERANCE);
    }
}

/// Every kernel that an embedder whose tokens see later ones may run, with
/// texts shorter and longer than its window.
#[test]
#[ignore = "needs a CUDA GPU"]
fn tiny_embeddinggemmas_embed_on_the_gpu() {
    for name in ["tiny_embeddinggemma", "tiny_embeddinggemma2"] {
        embeds_both_ways(name);
    }
}

fn embeds_both_ways(name: &str) {
    let json = std::fs::read_to_string(fixture(&format!("{name}_ref.json"))).unwrap();
    let json: serde_json::Value = serde_json::from_str(&json).unwrap();
    let inputs: Vec<Vec<u32>> = serde_json::from_value(json["inputs"].clone()).unwrap();
    let dir = fixture(name);
    let config =
        LlamaConfig::from_json(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let registry = DequantRegistry::with_defaults();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &registry, &config).unwrap();
    let refs = WeightFile::open(fixture(&format!("{name}_ref.safetensors"))).unwrap();
    let projection = embedding_projection(&file, &registry, &config).unwrap();
    let layer = projection.and_then(|w| Dense::new(w, None, D, DenseActivation::Identity));
    let spec = EmbedSpec {
        pooling: Pooling::Mean,
        normalize: false,
    };
    for (dtype, tolerance) in [(Dtype::F32, TOLERANCE), (Dtype::F16, 2e-2)] {
        let layout = KvLayout::for_batch(4, 64, 4);
        let mut model = Llama::with_precision(
            gpu(),
            config.clone(),
            &weights,
            layout,
            Precision::all(dtype),
        )
        .unwrap();
        model.set_embed_spec(spec);
        let layers = layer.iter().cloned().collect();
        let mut model = Projected::new(Box::new(model), layers, true).unwrap();
        let got = embed_all(&mut model, &inputs).unwrap();
        for (i, v) in got.iter().enumerate() {
            let hidden = load_f32(&refs, &registry, &format!("hidden_{i}")).unwrap();
            let mut want = vec![0.0; v.len()];
            pool(&hidden, v.len(), spec, &mut want);
            normalize(&mut want);
            assert_close(
                &format!("{name}, {dtype:?}, input {i}"),
                v,
                &want,
                tolerance,
            );
        }
    }
}
