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
use attunellm_model::{LazyLlamaWeights, Llama, ModelError};
use attunellm_quant::DequantRegistry;
use attunellm_tokenizer::HfTokenizer;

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

/// What a profile of prompts reads: `Default` is made-up tokens from the
/// start of the cache.
#[derive(Clone, Debug, Default)]
pub struct Reading<'a> {
    /// Tokens of the same text that every sequence has read before the step.
    pub after: usize,
    /// A file whose text the prompts are, from its start and as often as it
    /// takes.
    pub text: Option<&'a Path>,
    /// Where the inputs of the step's largest kernels are written, for
    /// `tools/kernel_lab`.
    pub capture: Option<&'a Path>,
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
    prompts: Option<Reading<'_>>,
    (tokens, short): (usize, Option<usize>),
) -> Result<ProfileReport, EngineError> {
    let after = prompts.as_ref().map_or(0, |r| r.after);
    let context_with = |more: usize| (after + context + more).max(limits.max_context);
    let config = crate::read_config(dir, &read(&dir.join("config.json"))?)?;
    if config.source.is_some() {
        return Err(EngineError::Model(
            attunellm_model::ModelError::Unsupported(
                "a profile of a model whose encoder reads its prompts".to_string(),
            ),
        ));
    }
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
        max_context: context_with((steps + 8) * tokens),
        kv_pages: (limits.kv_pages).or_else(|| {
            let full = context_with((steps + 8) * tokens);
            (tokens > 1).then(|| batch * full.div_ceil(limits.page_size))
        }),
        ..limits
    }
    .layout();
    let mut model = Llama::with_precision(backend, config.clone(), &weights, layout, precision)?;
    drop(weights);
    let spec = TuneSpec {
        decode_batch: batch,
        context,
        prefill_tokens: limits.max_tokens.min(1024),
        tolerance: tune_tolerance(precision),
        ..TuneSpec::default()
    };
    let plan = tune_attention(&mut model, &spec)?.plan;

    if let Some(short) = short {
        model.set_short_chunk(short);
    }
    model.set_graphs(true);
    let vocab = config.vocab_size as u32;
    let text: Vec<u32> = match prompts.as_ref().and_then(|r| r.text) {
        Some(file) => {
            let tokenizer =
                HfTokenizer::from_file(crate::tokenizer_dir(dir).join("tokenizer.json"))?;
            tokenizer.encode_plain(&read(file)?)?
        }
        None => (0..context as u32).map(|i| (i * 7 + 3) % vocab).collect(),
    };
    if text.is_empty() {
        return Err(ModelError::Batch("a text without tokens".to_string()).into());
    }
    let text: Vec<u32> = (text.into_iter().cycle()).take(after + context).collect();
    // What comes before the step is read once: its pages are the same in
    // every run.
    let mut before = after;
    let mut run = |model: &mut _, batch, context, steps, timed| match prompts {
        Some(_) => prefill(model, batch, &text, context, steps, timed, &mut before),
        None => decode(model, batch, tokens, context, steps, timed),
    };
    let step_ms_graphs = run(&mut model, batch, context, steps, false)?.0;
    model.set_graphs(false);
    let step_ms_plain = run(&mut model, batch, context, steps, false)?.0;
    let (step_ms_timed, times) = run(&mut model, batch, context, steps, true)?;
    if let Some(to) = prompts.as_ref().and_then(|r| r.capture) {
        model.backend().capture_to(Some(to));
        run(&mut model, batch, context, 1, false)?;
        model.backend().capture_to(None);
    }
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
        prompts: prompts.is_some(),
        step_ms_graphs,
        step_ms_plain,
        step_ms_timed,
        busy_ms,
        ops,
    })
}

/// Reads the last `context` tokens of `text` in for `batch` sequences at once,
/// 2 times to warm up and `steps` more: what `decode` returns, for those. The
/// first `before` tokens are read first, and are none after that.
fn prefill(
    model: &mut Llama<CudaBackend>,
    batch: usize,
    text: &[u32],
    context: usize,
    steps: usize,
    timed: bool,
    before: &mut usize,
) -> Result<(f64, Vec<OpTime>), EngineError> {
    const WARM: usize = 2;
    let ps = attunellm_core::BatchLanguageModel::page_size(model);
    let after = text.len() - context;
    let mut pool = PagePool::new(attunellm_core::BatchLanguageModel::total_pages(model));
    let mut seqs: Vec<SeqPages> = (0..batch).map(|_| SeqPages::new()).collect();
    for s in &mut seqs {
        if !s.ensure(text.len() - 1, ps, &mut pool) {
            return Err(ModelError::Batch(format!(
                "{batch} prompts of {} tokens do not fit the KV cache",
                text.len()
            ))
            .into());
        }
    }
    let whole = text.len();
    let chunks = |from: usize, to: usize| -> Vec<SeqChunk<'_>> {
        (seqs.iter().enumerate())
            .map(|(slot, s)| SeqChunk {
                tokens: &text[from..to],
                pos: from,
                pages: s.pages(),
                near: None,
                slot,
                media: None,
                prompt_len: whole,
                outs: 1,
            })
            .collect()
    };
    for from in (0..std::mem::take(before)).step_by(context) {
        model.step(&chunks(from, (from + context).min(after)))?;
    }
    let chunks = chunks(after, whole);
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
