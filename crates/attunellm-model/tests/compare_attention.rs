//! `Llama::compare_attention` and the tuner on real layers: attention kernels
//! that are wrong in a known way on a backend that is otherwise the CPU's.

use std::path::PathBuf;

use attunellm_core::{
    AttentionKernel, Backend, BackendError, BatchLanguageModel, Dtype, LAYER_LIMIT, PagedAttention,
    Precision, QkvLayout, QkvPrep, RankPlan, Ranked, SeqChunk, TuneSpec, tune_attention,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{KvLayout, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

fn model<B: Backend>(backend: B, name: &str, layout: KvLayout, precision: Precision) -> Llama<B> {
    let dir: PathBuf = [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect();
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let config = LlamaConfig::from_json(&config).unwrap();
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    Llama::with_precision(backend, config, &weights, layout, precision).unwrap()
}

/// The CPU, with four attention kernels: the reference, grouped (its first
/// head is zero), tiled (it ignores the sliding window) and split-kv (right,
/// but for rounding).
#[derive(Clone)]
struct Faulty;

impl Backend for Faulty {
    type Buffer = <CpuBackend as Backend>::Buffer;
    type Indices = <CpuBackend as Backend>::Indices;
    type Graph = ();

    fn name(&self) -> String {
        "faulty".to_string()
    }
    fn alloc(&self, len: usize) -> Result<Self::Buffer, BackendError> {
        CpuBackend.alloc(len)
    }
    fn alloc_indices(&self, capacity: usize) -> Result<Self::Indices, BackendError> {
        CpuBackend.alloc_indices(capacity)
    }
    fn upload(&self, data: &[f32]) -> Result<Self::Buffer, BackendError> {
        CpuBackend.upload(data)
    }
    fn download(&self, buf: &Self::Buffer, out: &mut [f32]) -> Result<(), BackendError> {
        CpuBackend.download(buf, out)
    }
    fn write_indices(
        &self,
        src: &[u32],
        limit: u32,
        dst: &mut Self::Indices,
    ) -> Result<(), BackendError> {
        CpuBackend.write_indices(src, limit, dst)
    }
    fn read_indices(&self, src: &Self::Indices, out: &mut [u32]) -> Result<(), BackendError> {
        CpuBackend.read_indices(src, out)
    }
    fn copy(
        &self,
        src: &Self::Buffer,
        src_at: usize,
        dst: &mut Self::Buffer,
        dst_at: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        CpuBackend.copy(src, src_at, dst, dst_at, len)
    }
    fn gather_rows(
        &self,
        table: &Self::Buffer,
        row_len: usize,
        ids: &Self::Indices,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        CpuBackend.gather_rows(table, row_len, ids, out)
    }
    fn rms_norm(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        eps: f32,
        rows: usize,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        CpuBackend.rms_norm(x, weight, eps, rows, out)
    }
    fn matmul(
        &self,
        w: &Self::Buffer,
        x: &Self::Buffer,
        rows: usize,
        cols: usize,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        CpuBackend.matmul(w, x, rows, cols, out)
    }
    fn rope(
        &self,
        x: &mut Self::Buffer,
        n_heads: usize,
        head_dim: usize,
        positions: &Self::Indices,
        theta: f32,
    ) -> Result<(), BackendError> {
        CpuBackend.rope(x, n_heads, head_dim, positions, theta)
    }
    fn silu_mul(
        &self,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        n: usize,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        CpuBackend.silu_mul(gate, up, n, out)
    }
    fn add_in_place(
        &self,
        x: &mut Self::Buffer,
        y: &Self::Buffer,
        n: usize,
    ) -> Result<(), BackendError> {
        CpuBackend.add_in_place(x, y, n)
    }
    fn write_kv(
        &self,
        k: &Self::Buffer,
        v: &Self::Buffer,
        kv_dim: usize,
        slots: &Self::Indices,
        k_cache: &mut Self::Buffer,
        v_cache: &mut Self::Buffer,
        cache_dtype: Dtype,
    ) -> Result<(), BackendError> {
        CpuBackend.write_kv(k, v, kv_dim, slots, k_cache, v_cache, cache_dtype)
    }
    fn argmax_rows(
        &self,
        logits: &Self::Buffer,
        vocab: usize,
        rows: usize,
        out: &mut Self::Indices,
    ) -> Result<(), BackendError> {
        CpuBackend.argmax_rows(logits, vocab, rows, out)
    }
    fn rank_rows(
        &self,
        logits: &mut Self::Buffer,
        vocab: usize,
        plan: &RankPlan,
        out: &mut Ranked,
    ) -> Result<(), BackendError> {
        CpuBackend.rank_rows(logits, vocab, plan, out)
    }
    fn rope_write_kv(
        &self,
        qkv: &Self::Buffer,
        layout: QkvLayout,
        prep: QkvPrep<'_, Self::Buffer>,
        positions: &Self::Indices,
        theta: f32,
        slots: &Self::Indices,
        q: &mut Self::Buffer,
        k_cache: &mut Self::Buffer,
        v_cache: &mut Self::Buffer,
        cache_dtype: Dtype,
    ) -> Result<(), BackendError> {
        CpuBackend.rope_write_kv(
            qkv,
            layout,
            prep,
            positions,
            theta,
            slots,
            q,
            k_cache,
            v_cache,
            cache_dtype,
        )
    }
    fn add_rms_norm(
        &self,
        x: &mut Self::Buffer,
        y: &Self::Buffer,
        weight: &Self::Buffer,
        eps: f32,
        rows: usize,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        CpuBackend.add_rms_norm(x, y, weight, eps, rows, out)
    }
    fn swiglu(
        &self,
        gate_up: &Self::Buffer,
        ff: usize,
        rows: usize,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        CpuBackend.swiglu(gate_up, ff, rows, out)
    }
    fn attention_kernels(&self) -> Vec<AttentionKernel> {
        vec![
            AttentionKernel::Reference,
            AttentionKernel::Grouped,
            AttentionKernel::SplitKv,
            AttentionKernel::Tiled,
        ]
    }
    fn paged_attention(
        &self,
        q: &Self::Buffer,
        k_cache: &Self::Buffer,
        v_cache: &Self::Buffer,
        p: &PagedAttention,
        page_table: &Self::Indices,
        seq_lens: &Self::Indices,
        tiles: &Self::Indices,
        scores: &mut Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        let mut run = *p;
        if p.kernel == AttentionKernel::Tiled {
            run.rules.window = 0;
        }
        CpuBackend.paged_attention(
            q, k_cache, v_cache, &run, page_table, seq_lens, tiles, scores, out,
        )?;
        let width = p.n_heads * p.head_dim;
        match p.kernel {
            AttentionKernel::Grouped => out
                .chunks_exact_mut(width)
                .for_each(|row| row[..p.head_dim].fill(0.0)),
            AttentionKernel::SplitKv => out
                .iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v *= 1.0 + 3e-4 * ((i % 3) as f32 - 1.0)),
            _ => {}
        }
        Ok(())
    }
}

/// Mistral's fixture slides over 16 positions.
#[test]
fn the_tuner_finds_the_wrong_kernels_of_a_real_model() {
    let layout = KvLayout::for_batch(4, 128, 8);
    let mut m = model(Faulty, "tiny_mistral", layout, Precision::all(Dtype::F32));
    assert_eq!(BatchLanguageModel::attention_window(&m), Some(16));
    let spec = TuneSpec {
        decode_batch: 2,
        context: 20,
        prefill_tokens: 32,
        steps: 1,
        tolerance: 0.0, // the logits decide nothing
    };
    let report = tune_attention(&mut m, &spec).unwrap();
    for r in &report.results {
        let right = matches!(
            r.kernel,
            AttentionKernel::Reference | AttentionKernel::SplitKv
        );
        assert_eq!(r.decode.passed(), right, "{r:?}");
        assert_eq!(r.prefill.passed(), right, "{r:?}");
    }
    let split = &report.results[2];
    assert!(split.decode.diff > Some(1e-5) && split.decode.diff < Some(LAYER_LIMIT));
}

/// Every decoder with its own heads, windows and rules a layer: on the CPU
/// each kernel is the reference, so all agree, and the step leaves the same
/// logits and plan as before.
#[test]
fn every_decoder_compares_its_layers() {
    let kernels = &AttentionKernel::ALL[1..];
    for name in [
        "tiny_llama",
        "tiny_qwen2",
        "tiny_qwen3",
        "tiny_qwen35",
        "tiny_mistral",
        "tiny_ministral3",
        "tiny_gemma",
        "tiny_gemma2",
        "tiny_gemma3",
        "tiny_gemma3n",
        "tiny_gemma4",
    ] {
        for precision in [Precision::all(Dtype::F32), Precision::all(Dtype::F16)] {
            let layout = KvLayout::for_batch(4, 64, 8);
            let mut m = model(CpuBackend, name, layout, precision);
            let prompt: Vec<u32> = (0..21).map(|i| (i * 7 + 3) % 90).collect();
            let step = [
                SeqChunk {
                    tokens: &prompt,
                    pos: 0,
                    pages: &[4, 1, 6],
                    near: None,
                    slot: 0,
                    media: None,
                    prompt_len: 0,
                    outs: 1,
                },
                SeqChunk {
                    tokens: &prompt[..1],
                    pos: 0,
                    pages: &[2],
                    near: None,
                    slot: 1,
                    media: None,
                    prompt_len: 0,
                    outs: 1,
                },
            ];
            let plan = m.attention_plan();
            let checks = m.compare_attention(&step, kernels).unwrap();
            assert_eq!(checks.len(), kernels.len());
            for (kernel, check) in kernels.iter().zip(checks) {
                assert_eq!(check.diff, Some(0.0), "{name} {kernel:?}: {check:?}");
                assert!(check.passed());
            }
            assert_eq!(m.attention_plan(), plan);
            let after = m.step_logits(&step).unwrap().to_vec();
            let layout = KvLayout::for_batch(4, 64, 8);
            let mut fresh = model(CpuBackend, name, layout, precision);
            assert_eq!(after, fresh.step_logits(&step).unwrap(), "{name}");
        }
    }
}
