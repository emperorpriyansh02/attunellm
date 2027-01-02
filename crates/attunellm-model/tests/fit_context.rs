//! `KvLayout::fit`: the longest text a model reads, or as much of it as the
//! device's memory holds, on a backend that computes on the CPU and counts
//! what it holds.

use std::ops::{Deref, DerefMut};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use attunellm_core::BatchLanguageModel;
use attunellm_core::{
    Backend, BackendError, DeviceBuffer, Dtype, PagedAttention, Precision, QkvLayout, QkvPrep,
    RankPlan, Ranked, cache_bytes, generate,
};
use attunellm_cpu::CpuBackend;
use attunellm_loader::WeightFile;
use attunellm_model::{Fit, KvLayout, Llama, LlamaConfig, LlamaWeights};
use attunellm_quant::DequantRegistry;

/// The CPU with `memory` bytes.
#[derive(Clone)]
struct Small {
    memory: usize,
    used: Arc<AtomicUsize>,
    /// The most ever in use.
    peak: Arc<AtomicUsize>,
}

/// A buffer of a `Small`, which has its bytes back when it is dropped.
struct Held {
    values: Vec<f32>,
    bytes: usize,
    used: Arc<AtomicUsize>,
}

impl Drop for Held {
    fn drop(&mut self) {
        self.used.fetch_sub(self.bytes, Relaxed);
    }
}

impl Deref for Held {
    type Target = Vec<f32>;
    fn deref(&self) -> &Vec<f32> {
        &self.values
    }
}

impl DerefMut for Held {
    fn deref_mut(&mut self) -> &mut Vec<f32> {
        &mut self.values
    }
}

impl DeviceBuffer for Held {
    fn len(&self) -> usize {
        self.values.len()
    }
}

impl Small {
    fn new(memory: usize) -> Self {
        Self {
            memory,
            used: Arc::default(),
            peak: Arc::default(),
        }
    }

    fn hold(
        &self,
        bytes: usize,
        make: impl FnOnce() -> Result<Vec<f32>, BackendError>,
    ) -> Result<Held, BackendError> {
        if self.used.load(Relaxed) + bytes > self.memory {
            return Err(BackendError::Device("out of memory".to_string()));
        }
        let now = self.used.fetch_add(bytes, Relaxed) + bytes;
        self.peak.fetch_max(now, Relaxed);
        Ok(Held {
            values: make()?,
            bytes,
            used: self.used.clone(),
        })
    }
}

impl Backend for Small {
    type Buffer = Held;
    type Indices = <CpuBackend as Backend>::Indices;
    type Graph = ();

    fn name(&self) -> String {
        "small".to_string()
    }
    fn free_memory(&self) -> Option<usize> {
        Some(self.memory - self.used.load(Relaxed))
    }
    fn dtypes(&self) -> Vec<Dtype> {
        CpuBackend.dtypes()
    }
    fn alloc(&self, len: usize) -> Result<Held, BackendError> {
        self.alloc_as(len, Dtype::F32)
    }
    fn alloc_as(&self, len: usize, dtype: Dtype) -> Result<Held, BackendError> {
        self.hold(len * dtype.bytes(), || CpuBackend.alloc_as(len, dtype))
    }
    fn alloc_cache(
        &self,
        slots: usize,
        heads: usize,
        head_dim: usize,
        dtype: Dtype,
    ) -> Result<Held, BackendError> {
        self.hold(slots * cache_bytes(heads, head_dim, dtype), || {
            CpuBackend.alloc_cache(slots, heads, head_dim, dtype)
        })
    }
    fn upload_as(&self, data: &[f32], dtype: Dtype) -> Result<Held, BackendError> {
        self.hold(data.len() * dtype.bytes(), || {
            CpuBackend.upload_as(data, dtype)
        })
    }
    fn alloc_indices(&self, capacity: usize) -> Result<Self::Indices, BackendError> {
        CpuBackend.alloc_indices(capacity)
    }
    fn upload(&self, data: &[f32]) -> Result<Held, BackendError> {
        self.upload_as(data, Dtype::F32)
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
            QkvPrep {
                bias: prep.bias.map(|b| &**b),
                q_norm: prep.q_norm.map(|b| &**b),
                k_norm: prep.k_norm.map(|b| &**b),
                norm_eps: prep.norm_eps,
                rotary_dim: prep.rotary_dim,
                inv_freq: prep.inv_freq.map(|b| &**b),
                rope_scale: prep.rope_scale,
                query_scale: prep.query_scale,
                rope_pairs: prep.rope_pairs,
                v_norm: prep.v_norm,
                rope_factor: prep.rope_factor,
                axes: prep.axes,
            },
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
        CpuBackend.paged_attention(
            q, k_cache, v_cache, p, page_table, seq_lens, tiles, scores, out,
        )
    }
}

const LIMIT: usize = 1 << 18;
const MB: usize = 1 << 20;
/// Large, for models as small as these: a page is to outweigh its entries in
/// the page tables, as a large model's do.
const PAGE: usize = 256;
const FREE_TO_CHANGE: Fit = Fit {
    cache: true,
    steps: true,
    most: None,
};

/// `name`, made to read `LIMIT` tokens, on a device with `memory` bytes.
fn laid_out(
    name: &str,
    memory: usize,
    layout: KvLayout,
    precision: Precision,
) -> (Small, Llama<Small>) {
    let dir: PathBuf = [env!("CARGO_MANIFEST_DIR"), "tests", "fixtures", name]
        .iter()
        .collect();
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let mut config = LlamaConfig::from_json(&config).unwrap();
    config.max_position_embeddings = LIMIT;
    let file = WeightFile::open(dir.join("model.safetensors")).unwrap();
    let weights = LlamaWeights::load(&file, &DequantRegistry::with_defaults(), &config).unwrap();
    let backend = Small::new(memory);
    let model = Llama::with_precision(backend.clone(), config, &weights, layout, precision);
    (
        backend,
        model.unwrap_or_else(|e| panic!("{name}, {} MB: {e}", memory / MB)),
    )
}

fn fitted(name: &str, memory: usize, chats: usize, fit: Option<Fit>) -> (Small, Llama<Small>) {
    let layout = KvLayout {
        max_tokens: 1024,
        fit,
        ..KvLayout::for_batch(chats, 64, PAGE)
    };
    laid_out(name, memory, layout, Precision::all(Dtype::F16))
}

/// What a fitted model came to: its context, cache and step.
fn found(m: &Llama<Small>) -> (usize, Dtype, usize) {
    let context = BatchLanguageModel::max_context(m);
    (context, m.precision().kv_cache, m.max_tokens())
}

#[test]
fn a_context_is_the_models_own_where_it_fits_and_the_longest_that_does_where_not() {
    for name in ["tiny_llama", "tiny_qwen35", "tiny_gemma4"] {
        let mut seen = Vec::new();
        let mut before = (0, Dtype::F32, 0);
        for memory in (0..100).map(|i| 360 * MB + i * MB) {
            let (device, m) = fitted(name, memory, 1, Some(FREE_TO_CHANGE));
            let now = found(&m);
            assert!(device.used.load(Relaxed) <= memory);
            // More memory holds more, or a tenth less with a faster layout.
            assert!(now.0 * 11 >= before.0 * 10, "{name}: {before:?}, {now:?}");
            assert_eq!(m.total_pages() * m.page_size() / now.0, 1);
            if now.0 == LIMIT && !seen.contains(&now) {
                println!("{} MB: {now:?}", memory / MB);
                seen.push(now);
            }
            before = now;
        }
        println!("{name}: {seen:?}");
        // With enough memory nothing is given up.
        assert_eq!(before, (LIMIT, Dtype::F16, 1024), "{name}");
        // With a little less the cache is int8, and holds as much.
        assert!(seen.contains(&(LIMIT, Dtype::I8, 1024)), "{name}: {seen:?}");
        // With less still the steps are shorter.
        assert!(seen.contains(&(LIMIT, Dtype::I8, 512)), "{name}: {seen:?}");
    }
}

/// Two chats have half as much each, and what the caller has settled stays.
#[test]
fn every_chat_has_room_at_once_and_only_what_may_change_does() {
    let memory = 700 * MB;
    let (_, one) = fitted("tiny_llama", memory, 1, Some(FREE_TO_CHANGE));
    let (_, eight) = fitted("tiny_llama", memory, 64, Some(FREE_TO_CHANGE));
    let pages = eight.total_pages() / 64 * PAGE;
    assert_eq!(found(&eight).0, pages.min(LIMIT));
    assert!(found(&eight).0 < found(&one).0);
    let (_, fixed) = fitted(
        "tiny_llama",
        memory,
        64,
        Some(Fit {
            cache: false,
            steps: false,
            most: None,
        }),
    );
    let (context, cache, step) = found(&fixed);
    assert_eq!((cache, step), (Dtype::F16, 1024));
    assert!(context < found(&eight).0);
    // Without `fit` the layout is the caller's.
    let (_, asked) = fitted("tiny_llama", memory, 1, None);
    assert_eq!(found(&asked), (64, Dtype::F16, 1024));
}

/// A context that is asked for changes nothing where it fits; where not, the
/// cache's type and then the steps give way before the context does.
#[test]
fn a_context_asked_for_is_kept_at_the_cost_of_exactness_then_of_speed() {
    const ASKED: usize = LIMIT / 2;
    for name in ["tiny_llama", "tiny_qwen35", "tiny_gemma4"] {
        let mut seen = Vec::new();
        for memory in (0..100).map(|i| 360 * MB + i * MB) {
            let fit = Fit {
                most: Some(ASKED),
                ..FREE_TO_CHANGE
            };
            let layout = KvLayout {
                max_tokens: 1024,
                fit: Some(fit),
                ..KvLayout::for_batch(4, ASKED, PAGE)
            };
            let (device, m) = laid_out(name, memory, layout, Precision::all(Dtype::F16));
            let now = found(&m);
            assert!(device.used.load(Relaxed) <= memory);
            assert!(now.0 <= ASKED);
            // The four share the cache: one of them may take all of it.
            assert!(m.total_pages() * m.page_size() >= now.0);
            if now.0 == ASKED && !seen.contains(&(now.1, now.2)) {
                seen.push((now.1, now.2));
            }
        }
        println!("{name}: {seen:?}");
        // From little memory to much.
        assert!(seen.len() >= 3, "{name}: {seen:?}");
        assert_eq!(seen[0].0, Dtype::I8, "{name}: {seen:?}");
        assert!(seen[0].1 < 1024, "{name}: {seen:?}");
        assert_eq!(seen.last(), Some(&(Dtype::F16, 1024)), "{name}: {seen:?}");
    }
}

/// The layouts tried and left leave nothing behind: the model answers as one
/// laid out so from the start, and holds no more memory.
#[test]
fn a_fitted_model_is_the_model_laid_out_so() {
    let (device, mut m) = fitted("tiny_llama", 700 * MB, 64, Some(FREE_TO_CHANGE));
    let (context, cache, step) = found(&m);
    assert_eq!(cache, Dtype::I8);
    let precision = m.precision();
    let layout = KvLayout {
        max_tokens: step,
        ..KvLayout::for_batch(64, context, PAGE)
    };
    let (plain, mut again) = laid_out("tiny_llama", usize::MAX / 2, layout, precision);
    let (used, needed) = (device.used.load(Relaxed), plain.used.load(Relaxed));
    assert!(
        used >= needed && used - needed < needed / 100,
        "{used} against {needed}"
    );
    let prompt: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % 90).collect();
    let answer = generate(&mut m, &prompt, 12, &[]).unwrap();
    assert_eq!(answer, generate(&mut again, &prompt, 12, &[]).unwrap());
}
