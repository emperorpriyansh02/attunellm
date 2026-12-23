//! The startup tuner for attention: which kernel to use on this GPU, for this
//! model.
//!
//! Every kernel the backend offers is first checked: one probe step (a long
//! sequence generating, a prompt chunk, a single token, on scattered pages)
//! must give the same logits as the reference kernel. The kernels that pass
//! are then timed on a decode step of the engine's batch, a decode step of one
//! sequence, and a prefill step shaped like the engine's own limits, and the
//! fastest of each becomes the plan.

use std::time::Instant;

use crate::backend::{AttentionKernel, PagedAttention};
use crate::batch::{BatchLanguageModel, SeqChunk};
use crate::generate::GenerateError;
use crate::kv::{PagePool, SeqPages};

/// Decode steps of at most this many sequences use the plan's `decode_one`.
pub const SMALL_DECODE: usize = 4;

/// Which kernel runs which kind of step: `decode` for steps where every
/// sequence feeds one token, `decode_one` for such steps of at most
/// `SMALL_DECODE` sequences (a kernel that splits the work over many blocks
/// can win there and lose for a full batch), `prefill` for steps with a
/// prompt chunk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttentionPlan {
    pub decode: AttentionKernel,
    pub decode_one: AttentionKernel,
    pub prefill: AttentionKernel,
}

impl AttentionPlan {
    /// The same kernel for every step.
    pub fn only(kernel: AttentionKernel) -> Self {
        Self {
            decode: kernel,
            decode_one: kernel,
            prefill: kernel,
        }
    }

    /// A plan made without measuring, for a model that is not tuned: for
    /// each kind of step the first kernel, in the order of what it is built
    /// for, that the backend offers (`kernels`) and that runs `shape`;
    /// otherwise the reference. Prefill: tensor-prefill, tiled. Many
    /// decoding sequences: tensor-decode, batch-decode, flash-decode. A few:
    /// flash-decode, tensor-decode.
    pub fn default_for(kernels: &[AttentionKernel], shape: &PagedAttention) -> Self {
        let pick = |order: &[AttentionKernel]| {
            order
                .iter()
                .copied()
                .find(|&kernel| {
                    kernels.contains(&kernel) && PagedAttention { kernel, ..*shape }.supported()
                })
                .unwrap_or(AttentionKernel::Reference)
        };
        Self {
            prefill: pick(&[AttentionKernel::TensorPrefill, AttentionKernel::Tiled]),
            decode: pick(&[
                AttentionKernel::TensorDecode,
                AttentionKernel::BatchDecode,
                AttentionKernel::FlashDecode,
            ]),
            decode_one: pick(&[AttentionKernel::FlashDecode, AttentionKernel::TensorDecode]),
        }
    }

    /// In words: "flash-decode for up to 4 decoding sequences, grouped for
    /// more, tiled for prefill".
    pub fn describe(&self) -> String {
        format!(
            "{} for up to {SMALL_DECODE} decoding sequences, {} for more, {} for prefill",
            self.decode_one.name(),
            self.decode.name(),
            self.prefill.name()
        )
    }

    /// The kernel for a step of `rows` rows, of which `decode` says whether
    /// every one is a single generating token.
    pub fn kernel_for(&self, rows: usize, decode: bool) -> AttentionKernel {
        match (decode, rows <= SMALL_DECODE) {
            (true, true) => self.decode_one,
            (true, false) => self.decode,
            (false, _) => self.prefill,
        }
    }
}

/// The shapes the tuner measures.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuneSpec {
    /// Sequences in the timed decode step.
    pub decode_batch: usize,
    /// Tokens already in each of those sequences.
    pub context: usize,
    /// Tokens in the timed prefill chunk.
    pub prefill_tokens: usize,
    /// Timed steps per kernel, after warming up.
    pub steps: usize,
    /// The largest relative difference from the reference logits that passes.
    pub tolerance: f32,
}

impl Default for TuneSpec {
    fn default() -> Self {
        Self {
            decode_batch: 32,
            context: 512,
            prefill_tokens: 256,
            steps: 8,
            tolerance: 1e-3,
        }
    }
}

/// How one kernel did.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelResult {
    pub kernel: AttentionKernel,
    /// The largest relative difference from the reference on the probe, if it ran.
    pub max_diff: Option<f32>,
    /// Why it was ruled out, if it was.
    pub error: Option<String>,
    /// Milliseconds per decode step of the batch, of one sequence, and per
    /// prefill step, if timed.
    pub decode_ms: Option<f64>,
    pub decode_one_ms: Option<f64>,
    pub prefill_ms: Option<f64>,
}

impl KernelResult {
    pub fn passed(&self) -> bool {
        self.error.is_none()
    }
}

/// What the tuner found, and the plan it chose.
#[derive(Clone, Debug, PartialEq)]
pub struct TuneReport {
    pub results: Vec<KernelResult>,
    pub plan: AttentionPlan,
    /// The shapes actually measured (the spec, fitted to the model's limits).
    pub decode_batch: usize,
    pub context: usize,
    pub prefill_tokens: usize,
}

/// A token id for position `i` of probe sequence `seq`: arbitrary but fixed.
fn token(seq: usize, i: usize, vocab: usize) -> u32 {
    ((seq * 7919 + i * 31 + 17) % vocab) as u32
}

/// Takes pages from the back of the pool so they are not 0, 1, 2…
fn pages_for(len: usize, page_size: usize, pool: &mut PagePool) -> Result<SeqPages, GenerateError> {
    let mut pages = SeqPages::new();
    if len > 0 && !pages.ensure(len - 1, page_size, pool) {
        return Err(GenerateError::Model(
            "the KV cache is too small for the tuner's probe".to_string(),
        ));
    }
    Ok(pages)
}

/// Feeds `tokens` of a sequence from position 0, in chunks of `max_tokens`.
fn fill(
    model: &mut dyn BatchLanguageModel,
    tokens: &[u32],
    pages: &SeqPages,
    slot: usize,
) -> Result<(), GenerateError> {
    let max = model.max_tokens();
    for (k, chunk) in tokens.chunks(max).enumerate() {
        model.step(&[SeqChunk {
            tokens: chunk,
            pos: k * max,
            pages: pages.pages(),
            slot,
            media: None,
            prompt_len: 0,
        }])?;
    }
    Ok(())
}

/// The probe: sequence B fills `long` tokens, then one step feeds B's next
/// token, a prompt chunk of sequence A and a single token of sequence C, and
/// its logits are returned.
fn probe(model: &mut dyn BatchLanguageModel) -> Result<Vec<f32>, GenerateError> {
    let ps = model.page_size();
    let vocab = model.vocab_size();
    let long = 300.min(model.max_context().saturating_sub(2)).max(1);
    let chunk = 20.min(model.max_tokens().saturating_sub(2)).max(1);
    let mut pool = PagePool::new(model.total_pages());
    // Scatter the pages: take a few and give them back in another order.
    let mut spare = Vec::new();
    for _ in 0..3.min(model.total_pages()) {
        spare.extend(pool.alloc());
    }
    for page in spare {
        pool.release(page);
    }
    let b_tokens: Vec<u32> = (0..=long).map(|i| token(1, i, vocab)).collect();
    let a_tokens: Vec<u32> = (0..chunk).map(|i| token(2, i, vocab)).collect();
    let c_token = [token(3, 0, vocab)];
    let pages_b = pages_for(long + 1, ps, &mut pool)?;
    let pages_a = pages_for(chunk, ps, &mut pool)?;
    let pages_c = pages_for(1, ps, &mut pool)?;
    fill(model, &b_tokens[..long], &pages_b, 0)?;
    let chunks = [
        SeqChunk {
            tokens: &b_tokens[long..],
            pos: long,
            pages: pages_b.pages(),
            slot: 0,
            media: None,
            prompt_len: 0,
        },
        SeqChunk {
            tokens: &a_tokens,
            pos: 0,
            pages: pages_a.pages(),
            slot: 1,
            media: None,
            prompt_len: 0,
        },
        SeqChunk {
            tokens: &c_token,
            pos: 0,
            pages: pages_c.pages(),
            slot: 2,
            media: None,
            prompt_len: 0,
        },
    ];
    let n = chunks.len().min(model.max_batch());
    Ok(model.step_logits(&chunks[..n])?.to_vec())
}

/// The largest difference between two sets of logits, relative to the
/// reference value with a floor of 1. NaN counts as infinitely different.
fn max_relative_diff(got: &[f32], reference: &[f32]) -> f32 {
    got.iter()
        .zip(reference)
        .map(|(g, r)| {
            let d = (g - r).abs() / r.abs().max(1.0);
            if d.is_nan() { f32::INFINITY } else { d }
        })
        .fold(0.0, f32::max)
}

/// Seconds per step: `steps` steps after one warm-up, each built by `chunks`.
fn time_steps(
    model: &mut dyn BatchLanguageModel,
    steps: usize,
    mut run: impl FnMut(&mut dyn BatchLanguageModel, usize) -> Result<(), GenerateError>,
) -> Result<f64, GenerateError> {
    run(model, 0)?;
    let start = Instant::now();
    for i in 0..steps {
        run(model, i)?;
    }
    Ok(start.elapsed().as_secs_f64() / steps.max(1) as f64)
}

/// Checks and times every attention kernel the model's backend offers, sets
/// the fastest correct plan on the model, and reports.
pub fn tune_attention(
    model: &mut dyn BatchLanguageModel,
    spec: &TuneSpec,
) -> Result<TuneReport, GenerateError> {
    let kernels = model.attention_kernels();
    let ps = model.page_size();
    let vocab = model.vocab_size();
    let steps = spec.steps.max(1);
    // Fit the shapes to the model: room for every sequence's context and
    // timed steps in the cache, and a prefill chunk within one step.
    let context = spec
        .context
        .min(model.max_context().saturating_sub(steps + 2))
        .max(1);
    let per_seq = (context + steps + 1).div_ceil(ps);
    let decode_batch = spec
        .decode_batch
        .min(model.max_batch())
        .min(model.total_pages() / per_seq.max(1))
        .max(1);
    let prefill_tokens = spec
        .prefill_tokens
        .min(model.max_tokens())
        .min(model.max_context().saturating_sub(1))
        .max(1);
    let mut report = TuneReport {
        results: Vec::new(),
        plan: AttentionPlan::default(),
        decode_batch,
        context,
        prefill_tokens,
    };
    if kernels.len() <= 1 {
        let only = kernels.first().copied().unwrap_or_default();
        report.plan = AttentionPlan::only(only);
        report.results.push(KernelResult {
            kernel: only,
            max_diff: Some(0.0),
            error: None,
            decode_ms: None,
            decode_one_ms: None,
            prefill_ms: None,
        });
        model.set_attention_plan(report.plan);
        return Ok(report);
    }

    // 1. Correctness: the probe under each kernel against the reference.
    model.set_attention_plan(AttentionPlan::only(AttentionKernel::Reference));
    let reference = probe(model)?;
    for &kernel in &kernels {
        model.set_attention_plan(AttentionPlan::only(kernel));
        let (max_diff, error) = match probe(model) {
            Ok(logits) => {
                let d = max_relative_diff(&logits, &reference);
                if d <= spec.tolerance {
                    (Some(d), None)
                } else {
                    (
                        Some(d),
                        Some(format!("differs from the reference by {d:.2e}")),
                    )
                }
            }
            Err(e) => (None, Some(e.to_string())),
        };
        report.results.push(KernelResult {
            kernel,
            max_diff,
            error,
            decode_ms: None,
            decode_one_ms: None,
            prefill_ms: None,
        });
    }

    // 2. Decode timing: `decode_batch` sequences of `context` tokens, each
    // kernel timing the same positions.
    let mut pool = PagePool::new(model.total_pages());
    let mut seqs = Vec::with_capacity(decode_batch);
    model.set_attention_plan(AttentionPlan::only(AttentionKernel::Reference));
    for s in 0..decode_batch {
        let pages = pages_for(context + steps + 1, ps, &mut pool)?;
        let tokens: Vec<u32> = (0..context).map(|i| token(10 + s, i, vocab)).collect();
        fill(model, &tokens, &pages, s)?;
        seqs.push(pages);
    }
    let one = [1u32];
    for r in report.results.iter_mut().filter(|r| r.passed()) {
        model.set_attention_plan(AttentionPlan::only(r.kernel));
        // The whole batch, then its first sequence alone (rewriting the
        // same positions, which leaves the cache as it was).
        for alone in [false, true] {
            let n = if alone { 1 } else { seqs.len() };
            let timed = time_steps(model, steps, |m, i| {
                let batch: Vec<SeqChunk<'_>> = seqs[..n]
                    .iter()
                    .enumerate()
                    .map(|(slot, p)| SeqChunk {
                        tokens: &one,
                        pos: context + i,
                        pages: p.pages(),
                        slot,
                        media: None,
                        prompt_len: 0,
                    })
                    .collect();
                m.step(&batch).map(|_| ())
            });
            match (timed, alone) {
                (Ok(s), false) => r.decode_ms = Some(s * 1e3),
                (Ok(s), true) => r.decode_one_ms = Some(s * 1e3),
                (Err(e), _) => r.error = Some(e.to_string()),
            }
        }
    }

    // 3. Prefill timing: one chunk of `prefill_tokens` from position 0.
    for s in seqs {
        let mut s = s;
        s.release(&mut pool);
    }
    let prompt: Vec<u32> = (0..prefill_tokens).map(|i| token(99, i, vocab)).collect();
    let pages = pages_for(prefill_tokens, ps, &mut pool)?;
    for r in report.results.iter_mut().filter(|r| r.passed()) {
        model.set_attention_plan(AttentionPlan::only(r.kernel));
        let timed = time_steps(model, steps.min(4), |m, _| {
            m.step(&[SeqChunk {
                tokens: &prompt,
                pos: 0,
                pages: pages.pages(),
                slot: 0,
                media: None,
                prompt_len: 0,
            }])
            .map(|_| ())
        });
        match timed {
            Ok(s) => r.prefill_ms = Some(s * 1e3),
            Err(e) => r.error = Some(e.to_string()),
        }
    }

    // 4. The fastest correct kernel for each kind of step.
    let fastest = |time: fn(&KernelResult) -> Option<f64>| {
        report
            .results
            .iter()
            .filter(|r| r.passed())
            .filter_map(|r| time(r).map(|t| (r.kernel, t)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(k, _)| k)
            .unwrap_or_default()
    };
    report.plan = AttentionPlan {
        decode: fastest(|r| r.decode_ms),
        decode_one: fastest(|r| r.decode_one_ms),
        prefill: fastest(|r| r.prefill_ms),
    };
    model.set_attention_plan(report.plan);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::half::Dtype;

    /// A model whose logits depend on the kernel only for `Grouped` (wrong),
    /// and whose steps take a fixed time per kernel and kind of step.
    struct Fake {
        plan: AttentionPlan,
        kernels: Vec<AttentionKernel>,
        out: Vec<u32>,
        logits: Vec<f32>,
        prefill_runs: usize,
    }

    impl Fake {
        fn new(kernels: Vec<AttentionKernel>) -> Self {
            Self {
                plan: AttentionPlan::default(),
                kernels,
                out: Vec::new(),
                logits: Vec::new(),
                prefill_runs: 0,
            }
        }

        fn run(&mut self, chunks: &[SeqChunk<'_>]) -> AttentionKernel {
            let decode = chunks.iter().all(|c| c.tokens.len() == 1);
            let rows: usize = chunks.iter().map(|c| c.tokens.len()).sum();
            let kernel = self.plan.kernel_for(rows, decode);
            let alone = decode && chunks.len() == 1;
            if !decode {
                self.prefill_runs += 1;
            }
            let ms = match (kernel, decode) {
                (AttentionKernel::Reference, _) => 8,
                (AttentionKernel::Grouped, _) => 1, // fastest, but wrong
                (AttentionKernel::SplitKv, true) => 2,
                (AttentionKernel::SplitKv, false) => 6,
                (AttentionKernel::Tiled, true) => 4,
                (AttentionKernel::Tiled, false) => 2,
                // Fastest for one sequence, slow for a batch.
                (AttentionKernel::FlashDecode, true) if alone => 1,
                (AttentionKernel::FlashDecode, _) => 7,
                (AttentionKernel::BatchDecode, _) => 9,
                (AttentionKernel::TensorDecode, _) => 10,
                (AttentionKernel::TensorPrefill, true) => 11,
                (AttentionKernel::TensorPrefill, false) => 3,
            };
            std::thread::sleep(Duration::from_millis(ms));
            kernel
        }
    }

    impl BatchLanguageModel for Fake {
        fn vocab_size(&self) -> usize {
            10
        }
        fn page_size(&self) -> usize {
            16
        }
        fn total_pages(&self) -> usize {
            256
        }
        fn max_batch(&self) -> usize {
            8
        }
        fn max_tokens(&self) -> usize {
            64
        }
        fn max_context(&self) -> usize {
            512
        }
        fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], GenerateError> {
            self.run(chunks);
            self.out = vec![0; chunks.len()];
            Ok(&self.out)
        }
        fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], GenerateError> {
            let kernel = self.run(chunks);
            let off = if kernel == AttentionKernel::Grouped {
                0.5
            } else {
                0.0
            };
            self.logits = (0..chunks.len() * 10).map(|i| i as f32 + off).collect();
            Ok(&self.logits)
        }
        fn attention_kernels(&self) -> Vec<AttentionKernel> {
            self.kernels.clone()
        }
        fn set_attention_plan(&mut self, plan: AttentionPlan) {
            self.plan = plan;
        }
        fn attention_plan(&self) -> AttentionPlan {
            self.plan
        }
    }

    fn quick() -> TuneSpec {
        TuneSpec {
            decode_batch: 4,
            context: 40,
            prefill_tokens: 32,
            steps: 3,
            tolerance: 1e-3,
        }
    }

    #[test]
    fn a_wrong_kernel_is_ruled_out_and_the_fastest_correct_ones_win() {
        let mut m = Fake::new(AttentionKernel::ALL.to_vec());
        let report = tune_attention(&mut m, &quick()).unwrap();
        let grouped = &report.results[1];
        assert_eq!(grouped.kernel, AttentionKernel::Grouped);
        assert!(!grouped.passed() && grouped.decode_ms.is_none());
        let expected = AttentionPlan {
            decode: AttentionKernel::SplitKv,
            decode_one: AttentionKernel::FlashDecode,
            prefill: AttentionKernel::Tiled,
        };
        assert_eq!(report.plan, expected);
        assert_eq!(m.attention_plan(), expected);
        assert!(
            report
                .results
                .iter()
                .filter(|r| r.passed())
                .all(|r| r.decode_ms.is_some() && r.decode_one_ms.is_some())
        );
    }

    #[test]
    fn an_untuned_plan_takes_what_each_kernel_is_built_for() {
        let shape = |head_dim, kv_dtype| PagedAttention {
            n_heads: 20,
            n_kv_heads: 20,
            head_dim,
            page_size: 16,
            max_pages: 94,
            kernel: AttentionKernel::Reference,
            kv_dtype,
            rules: Default::default(),
        };
        let all = AttentionKernel::ALL;
        let half = AttentionPlan::default_for(&all, &shape(64, Dtype::F16));
        assert_eq!(
            half,
            AttentionPlan {
                decode: AttentionKernel::TensorDecode,
                decode_one: AttentionKernel::FlashDecode,
                prefill: AttentionKernel::TensorPrefill,
            }
        );
        // The tensor-core kernels read f16 caches only.
        let full = AttentionPlan::default_for(&all, &shape(64, Dtype::F32));
        assert_eq!(
            (full.decode, full.prefill),
            (AttentionKernel::BatchDecode, AttentionKernel::Tiled)
        );
        // A backend with the reference only (the CPU) keeps it.
        let cpu = AttentionPlan::default_for(&[AttentionKernel::Reference], &shape(64, Dtype::F16));
        assert_eq!(cpu, AttentionPlan::only(AttentionKernel::Reference));
        // A head of 256 is too wide for the tiled and tensor-prefill kernels;
        // tensor-decode takes it.
        let wide = AttentionPlan::default_for(&all, &shape(256, Dtype::F16));
        assert_eq!(
            (wide.prefill, wide.decode),
            (AttentionKernel::Reference, AttentionKernel::TensorDecode)
        );
    }

    #[test]
    fn a_plan_picks_its_kernel_by_the_step() {
        let plan = AttentionPlan {
            decode: AttentionKernel::Grouped,
            decode_one: AttentionKernel::FlashDecode,
            prefill: AttentionKernel::Tiled,
        };
        assert_eq!(plan.kernel_for(1, true), AttentionKernel::FlashDecode);
        assert_eq!(
            plan.kernel_for(SMALL_DECODE, true),
            AttentionKernel::FlashDecode
        );
        assert_eq!(
            plan.kernel_for(SMALL_DECODE + 1, true),
            AttentionKernel::Grouped
        );
        assert_eq!(plan.kernel_for(2, false), AttentionKernel::Tiled);
    }

    #[test]
    fn shapes_are_fitted_to_the_model() {
        let mut m = Fake::new(AttentionKernel::ALL.to_vec());
        let spec = TuneSpec {
            decode_batch: 100,
            context: 5000,
            prefill_tokens: 1000,
            ..quick()
        };
        let report = tune_attention(&mut m, &spec).unwrap();
        // 512 - 3 steps - 2 = 507 tokens of context; 8 sequences at most;
        // 64 tokens in a step.
        assert_eq!(
            (report.context, report.decode_batch, report.prefill_tokens),
            (507, 8, 64)
        );
    }

    #[test]
    fn one_kernel_needs_no_measuring() {
        let mut m = Fake::new(vec![AttentionKernel::Reference]);
        let report = tune_attention(&mut m, &quick()).unwrap();
        assert_eq!(report.plan, AttentionPlan::only(AttentionKernel::Reference));
        assert_eq!(m.prefill_runs, 0);
    }

    #[test]
    fn differences_are_relative_with_a_floor_and_nan_fails() {
        assert_eq!(max_relative_diff(&[10.5, 0.1], &[10.0, 0.0]), 0.1);
        assert!(max_relative_diff(&[f32::NAN], &[1.0]).is_infinite());
    }
}
