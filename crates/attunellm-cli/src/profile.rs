//! Where a decode step's time goes on a CUDA GPU (`attunellm profile`).
//!
//! The same decode steps run three ways: replayed from CUDA graphs, kernel
//! by kernel, and kernel by kernel with every op timed between two CUDA
//! events. The first two give the wall time of a step; the third adds up
//! the device's busy time op by op. Wall time minus busy time is what the
//! device spends waiting: for the host to prepare a step, launch kernels,
//! or copy the next tokens back.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use attunellm_core::{
    AttentionPlan, Dtype, PagePool, Precision, SeqChunk, SeqPages, TuneSpec, tune_attention,
};
use attunellm_cuda::{CudaBackend, OpTime};
use attunellm_model::{LazyLlamaWeights, Llama, LlamaConfig, ModelError};
use attunellm_quant::DequantRegistry;

use crate::{EngineError, Limits, PrecisionChoice, read, tune_tolerance};

/// One op, as often as it runs in a step.
#[derive(Clone, Debug, PartialEq)]
pub struct OpRow {
    pub op: &'static str,
    pub shape: [usize; 3],
    /// Calls per step.
    pub calls: f64,
    /// Device milliseconds per step, all calls together.
    pub ms: f64,
    /// Bytes moved per second, from the op's own estimate of its bytes.
    pub gb_per_s: f64,
}

pub struct ProfileReport {
    pub device: String,
    pub precision: Precision,
    pub plan: AttentionPlan,
    pub batch: usize,
    pub context: usize,
    pub steps: usize,
    /// Whether the steps read whole prompts of `context` tokens in, not a
    /// token a sequence.
    pub prompts: bool,
    /// Wall milliseconds per step with graphs (decoding only), and without.
    pub step_ms_graphs: f64,
    pub step_ms_plain: f64,
    /// Wall milliseconds per step while every op was timed (the events add
    /// a little).
    pub step_ms_timed: f64,
    /// Device milliseconds per step: every op's time added up.
    pub busy_ms: f64,
    /// The ops, slowest first.
    pub ops: Vec<OpRow>,
}

/// Loads the model on the GPU as `limits` say (auto precision means f16
/// here: the profile does not check it), tunes attention for this shape,
/// and profiles `steps` decode steps of `batch` sequences that already
/// hold `context` tokens, or with `prompts` steps that each read in the
/// prompts of `batch` sequences, `context` tokens long.
pub fn profile_decode(
    dir: &Path,
    limits: Limits,
    batch: usize,
    context: usize,
    steps: usize,
    prompts: bool,
    (tokens, short): (usize, Option<usize>),
) -> Result<ProfileReport, EngineError> {
    let config = LlamaConfig::from_json(&read(&dir.join("config.json"))?)?;
    let file = attunellm_loader::open_model_weights(dir)?;
    // A layer at a time, as `Engine::open`: an 8B model is 33 GB in f32, more
    // than the host may have.
    let registry = DequantRegistry::with_defaults();
    let weights = LazyLlamaWeights::new(file.as_ref(), &registry, &config);
    let precision = match limits.precision {
        PrecisionChoice::Auto => Precision::all(Dtype::F16),
        PrecisionChoice::Fixed(p) => p,
    };
    let precision = Precision {
        kv_cache: limits.kv_cache.unwrap_or(precision.kv_cache),
        ..precision
    };
    let backend = CudaBackend::new()?;
    let device = attunellm_core::Backend::name(&backend);
    let layout = crate::Limits {
        // Every token has a result, as those of a draft do.
        max_batch: batch * tokens,
        max_context: limits.max_context.max(context + (steps + 8) * tokens),
        kv_pages: (limits.kv_pages).or_else(|| {
            let full = limits.max_context.max(context + (steps + 8) * tokens);
            (tokens > 1).then(|| batch * full.div_ceil(limits.page_size))
        }),
        ..limits
    }
    .layout();
    let mut model = Llama::with_precision(backend, config.clone(), &weights, layout, precision)?;
    drop(weights);
    if let Ok(prompts) = std::env::var("DIAG") {
        diag(&mut model, &prompts)?;
    }
    let spec = TuneSpec {
        decode_batch: batch,
        context,
        prefill_tokens: limits.max_tokens.min(1024),
        tolerance: tune_tolerance(precision),
        ..TuneSpec::default()
    };
    let report = tune_attention(&mut model, &spec)?;
    if std::env::var("DIAG").is_ok() {
        for r in &report.results {
            eprintln!("tuned {:?}", r);
        }
        eprintln!("plan {:?}", report.plan);
        std::process::exit(0);
    }
    let plan = report.plan;

    if let Some(short) = short {
        model.set_short_chunk(short);
    }
    model.set_graphs(true);
    let run = |model: &mut _, batch, context, steps, timed| match prompts {
        true => prefill(model, batch, context, steps, timed),
        false => decode(model, batch, tokens, context, steps, timed),
    };
    let step_ms_graphs = run(&mut model, batch, context, steps, false)?.0;
    model.set_graphs(false);
    let step_ms_plain = run(&mut model, batch, context, steps, false)?.0;
    let (step_ms_timed, times) = run(&mut model, batch, context, steps, true)?;
    model.set_graphs(true);

    let mut rows: HashMap<(&'static str, [usize; 3]), (usize, f64, usize)> = HashMap::new();
    for t in &times {
        let row = rows.entry((t.op, t.shape)).or_default();
        row.0 += 1;
        row.1 += t.ms as f64;
        row.2 += t.bytes;
    }
    let per_step = |v: f64| v / steps as f64;
    let mut ops: Vec<OpRow> = rows
        .into_iter()
        .map(|((op, shape), (calls, ms, bytes))| OpRow {
            op,
            shape,
            calls: per_step(calls as f64),
            ms: per_step(ms),
            gb_per_s: if ms > 0.0 {
                bytes as f64 / (ms * 1e-3) / 1e9
            } else {
                0.0
            },
        })
        .collect();
    ops.sort_by(|a, b| b.ms.total_cmp(&a.ms));
    let busy_ms = ops.iter().map(|o| o.ms).sum();
    Ok(ProfileReport {
        device,
        precision,
        plan,
        batch,
        context,
        steps,
        prompts,
        step_ms_graphs,
        step_ms_plain,
        step_ms_timed,
        busy_ms,
        ops,
    })
}

fn diag(model: &mut Llama<CudaBackend>, prompts: &str) -> Result<(), EngineError> {
    use attunellm_core::AttentionKernel as K;
    let t0 = Instant::now();
    let ps = attunellm_core::BatchLanguageModel::page_size(model);
    let prompts: Vec<Vec<u32>> = prompts
        .split(';')
        .map(|p| p.split(',').map(|t| t.trim().parse().unwrap()).collect())
        .collect();
    fn chunk<'a>(tokens: &'a [u32], pos: usize, pages: &'a [u32]) -> SeqChunk<'a> {
        SeqChunk {
            tokens,
            pos,
            pages,
            near: None,
            slot: 0,
            media: None,
            prompt_len: 0,
            outs: 1,
        }
    }
    let mut pool = PagePool::new(attunellm_core::BatchLanguageModel::total_pages(model));
    for (i, p) in prompts.iter().enumerate() {
        let mut s = SeqPages::new();
        assert!(s.ensure(p.len() + 40, ps, &mut pool));
        eprintln!(
            "[{:.1}s] prompt {i}: {} tokens",
            t0.elapsed().as_secs_f64(),
            p.len()
        );
        let kernels = [
            K::TensorPrefill,
            K::SplitKv,
            K::BatchDecode,
            K::TensorDecode,
            K::Reference,
        ];
        let checks = model.compare_attention(&[chunk(p, 0, s.pages())], &kernels)?;
        for (k, c) in kernels.iter().zip(&checks) {
            eprintln!("prompt {i} {}: {:?} {:?}", k.name(), c.diff, c.error);
        }
        for (name, prefill, one) in [
            ("reference", K::Reference, K::Reference),
            (
                "tensor-prefill then reference",
                K::TensorPrefill,
                K::Reference,
            ),
            ("split-kv then reference", K::SplitKv, K::Reference),
            (
                "reference then tensor-decode",
                K::Reference,
                K::TensorDecode,
            ),
        ] {
            model.set_attention_plan(AttentionPlan {
                decode: one,
                decode_one: one,
                prefill,
            });
            let mut out = vec![model.step(&[chunk(p, 0, s.pages())])?[0]];
            for k in 0..14 {
                let last = [out[k]];
                out.push(model.step(&[chunk(&last, p.len() + k, s.pages())])?[0]);
            }
            eprintln!(
                "[{:.1}s] prompt {i} {name}: {out:?}",
                t0.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}

/// Reads `batch` prompts of `context` tokens in at once, 2 times to warm up
/// and `steps` more: what `decode` returns, for those.
fn prefill(
    model: &mut Llama<CudaBackend>,
    batch: usize,
    context: usize,
    steps: usize,
    timed: bool,
) -> Result<(f64, Vec<OpTime>), EngineError> {
    const WARM: usize = 2;
    let ps = attunellm_core::BatchLanguageModel::page_size(model);
    let vocab = model.config().vocab_size as u32;
    let mut pool = PagePool::new(attunellm_core::BatchLanguageModel::total_pages(model));
    let mut seqs: Vec<SeqPages> = (0..batch).map(|_| SeqPages::new()).collect();
    for s in &mut seqs {
        if !s.ensure(context - 1, ps, &mut pool) {
            return Err(ModelError::Batch(format!(
                "{batch} prompts of {context} tokens do not fit the KV cache"
            ))
            .into());
        }
    }
    let prompt: Vec<u32> = (0..context as u32).map(|i| (i * 7 + 3) % vocab).collect();
    let chunks: Vec<SeqChunk<'_>> = (seqs.iter().enumerate())
        .map(|(slot, s)| SeqChunk {
            tokens: &prompt,
            pos: 0,
            pages: s.pages(),
            near: None,
            slot,
            media: None,
            prompt_len: context,
            outs: 1,
        })
        .collect();
    let mut wall = 0.0;
    for k in 0..WARM + steps {
        if k == WARM && timed {
            model.backend().profile_start()?;
        }
        let start = Instant::now();
        model.step(&chunks)?;
        if k >= WARM {
            wall += start.elapsed().as_secs_f64();
        }
    }
    let times = if timed {
        let t = model.backend().profile_take()?;
        model.backend().profile_stop()?;
        t
    } else {
        Vec::new()
    };
    Ok((wall * 1e3 / steps as f64, times))
}

/// Fills `batch` sequences with `context` tokens, warms up with 4 decode
/// steps, then times `steps` more. Returns the wall milliseconds per timed
/// step and, when `timed`, every op of the timed steps. Each sequence feeds
/// `feed` tokens a step, as with drafts.
fn decode(
    model: &mut Llama<CudaBackend>,
    batch: usize,
    feed: usize,
    context: usize,
    steps: usize,
    timed: bool,
) -> Result<(f64, Vec<OpTime>), EngineError> {
    const WARM: usize = 4;
    let ps = attunellm_core::BatchLanguageModel::page_size(model);
    let vocab = model.config().vocab_size as u32;
    let chunk = attunellm_core::BatchLanguageModel::max_tokens(model).max(1);
    let mut pool = PagePool::new(attunellm_core::BatchLanguageModel::total_pages(model));
    let mut seqs: Vec<SeqPages> = (0..batch).map(|_| SeqPages::new()).collect();
    let full = context + (WARM + steps) * feed;
    for s in &mut seqs {
        if !s.ensure(full - 1, ps, &mut pool) {
            return Err(ModelError::Batch(format!(
                "{batch} sequences of {full} tokens do not fit the KV cache"
            ))
            .into());
        }
    }
    let prompt: Vec<u32> = (0..context as u32).map(|i| (i * 7 + 3) % vocab).collect();
    for (slot, s) in seqs.iter().enumerate() {
        for start in (0..context).step_by(chunk) {
            let end = (start + chunk).min(context);
            model.step(&[SeqChunk {
                tokens: &prompt[start..end],
                pos: start,
                pages: s.pages(),
                near: None,
                slot,
                media: None,
                prompt_len: 0,
                outs: 1,
            }])?;
        }
    }
    let mut next: Vec<u32> = vec![1; batch * feed];
    let mut wall = 0.0;
    for k in 0..WARM + steps {
        if k == WARM && timed {
            model.backend().profile_start()?;
        }
        let pos = context + k * feed;
        let tokens = next.clone();
        let chunks: Vec<SeqChunk<'_>> = seqs
            .iter()
            .zip(tokens.chunks_exact(feed))
            .enumerate()
            .map(|(slot, (s, t))| SeqChunk {
                tokens: t,
                pos,
                pages: s.pages(),
                near: None,
                slot,
                media: None,
                prompt_len: 0,
                outs: feed,
            })
            .collect();
        let start = Instant::now();
        let out = model.step(&chunks)?;
        if k >= WARM {
            wall += start.elapsed().as_secs_f64();
        }
        next.copy_from_slice(out);
    }
    let times = if timed {
        let t = model.backend().profile_take()?;
        model.backend().profile_stop()?;
        t
    } else {
        Vec::new()
    };
    Ok((wall * 1e3 / steps as f64, times))
}
