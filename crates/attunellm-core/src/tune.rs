//! The startup tuner for attention: which kernel to use on this GPU, for this
//! model.
//!
//! Every kernel the backend offers is first checked, for decode steps and for
//! steps with prompt chunks separately, against the reference kernel: on the
//! attention's own output, layer by layer, both on the reference's inputs
//! (`BatchLanguageModel::compare_attention`). The model's logits would be a
//! poor judge: f16 rounding in the layers after an attention moves them as
//! much for a kernel 1e-6 off as for one 3e-4 off. A model that cannot
//! compare its layers is judged by its logits all the same.
//!
//! The kernels that pass are then timed on a decode step of the engine's
//! batch, a decode step of one sequence, and a prefill step shaped like the
//! engine's own limits. They take turns, a step each, so a card that warms up
//! and lowers its clock slows them all alike. The fastest of each becomes the
//! plan if it is clearly faster than the model's default.

use std::time::Instant;

use crate::backend::{AttentionKernel, PagedAttention, TENSOR_PREFILL_ROWS};
use crate::batch::{BatchLanguageModel, SeqChunk};
use crate::generate::GenerateError;
use crate::kv::{PagePool, SeqPages};

/// Decode steps of at most this many sequences use the plan's `decode_one`.
pub const SMALL_DECODE: usize = 4;

/// Decode steps with a text of more tokens than this take the plan's
/// `decode_long`: all of at most `SMALL_DECODE` sequences, and those of more
/// whose kernel does not cut a text over many blocks. What is fastest for a
/// short text need not be for a long one: tensor-prefill, a block a query
/// head, was for one sequence of Gemma 4 12B, and gave 2.1 tokens/s after
/// 260,000 tokens.
pub const LONG_DECODE: usize = 4096;

/// Tokens of the text that the kernels for long ones are timed with, where the
/// cache holds so many.
const LONG_TIMED: usize = 32_768;

/// The kernels that cut a text's keys over many blocks and read each once
/// for several query heads, in the order of preference for few sequences.
const SPLITTING: [AttentionKernel; 4] = [
    AttentionKernel::FlashDecode,
    AttentionKernel::TensorDecode,
    AttentionKernel::BatchDecode,
    AttentionKernel::SplitKv,
];

/// Which kernel runs which kind of step: `decode` for steps where every
/// sequence feeds one token, `decode_one` for such steps of at most
/// `SMALL_DECODE` sequences (a kernel that splits the work over many blocks
/// can win there and lose for a full batch), `prefill` for steps with a
/// prompt chunk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttentionPlan {
    pub decode: AttentionKernel,
    pub decode_one: AttentionKernel,
    /// For decode steps with a long text: see `LONG_DECODE`.
    pub decode_long: AttentionKernel,
    pub prefill: AttentionKernel,
}

impl AttentionPlan {
    /// The same kernel for every step.
    pub fn only(kernel: AttentionKernel) -> Self {
        Self {
            decode: kernel,
            decode_one: kernel,
            decode_long: kernel,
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
            decode_long: pick(&SPLITTING),
        }
    }

    /// In words: "flash-decode for up to 4 decoding sequences, grouped for
    /// more, tiled for prefill".
    pub fn describe(&self) -> String {
        let long = match self.kernel_for(1, true, LONG_DECODE + 1) {
            kernel if kernel == self.decode_one => String::new(),
            kernel => format!(" ({} for long texts)", kernel.name()),
        };
        format!(
            "{} for up to {SMALL_DECODE} decoding sequences{long}, {} for more, {} for prefill",
            self.decode_one.name(),
            self.decode.name(),
            self.prefill.name()
        )
    }

    /// The kernel for a step of `rows` rows, of which `decode` says whether
    /// every one is a single generating token, and whose longest text has
    /// `longest` tokens.
    pub fn kernel_for(&self, rows: usize, decode: bool, longest: usize) -> AttentionKernel {
        let kernel = match (decode, rows <= SMALL_DECODE) {
            (true, true) => self.decode_one,
            (true, false) => self.decode,
            (false, _) => return self.prefill,
        };
        // The reference is a choice of its own: the others are held to it.
        let splits = SPLITTING.contains(&kernel) && rows > SMALL_DECODE;
        let stays = splits || kernel == AttentionKernel::Reference;
        match longest > LONG_DECODE && !stays {
            true => self.decode_long,
            false => kernel,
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
    /// Tokens in the timed prefill chunk. A server full of long prompts runs
    /// steps of thousands, and the kernel that is fastest for 256 may not be
    /// the one that is fastest there.
    pub prefill_tokens: usize,
    /// Timed steps per kernel, after warming up.
    pub steps: usize,
    /// The largest relative difference from the reference logits that
    /// passes, for a model judged by its logits.
    pub tolerance: f32,
}

impl Default for TuneSpec {
    fn default() -> Self {
        Self {
            decode_batch: 32,
            context: 512,
            prefill_tokens: 1024,
            steps: 8,
            tolerance: 1e-3,
        }
    }
}

/// How far a kernel's attention output may be from the reference's
/// (`worst_head`), whatever the model and its precision. On a T4 every
/// kernel of six models (Gemma 2 and 3, Qwen3 and Qwen3.5; f32, f16 and int8)
/// was within 6.2e-6; in a simulation of f16 models on the CPU correct
/// kernels stayed below 5e-4, and the mildest wrong one, a single value of a
/// head missing, was at 1.7e-1.
pub const LAYER_LIMIT: f32 = 1e-3;

/// `LAYER_LIMIT` with a KV cache of codes, whose own rounding, half a code in 127,
/// is as large: a kernel may round its queries and weights to f16 there.
pub const CODES_LIMIT: f32 = 5e-3;

/// How much faster than the default a kernel must be to replace it: timings
/// this close are noise.
const CLEARLY_FASTER: f64 = 0.03;

/// Untimed rounds first: a step's first run warms up, and its second may be
/// recorded as a device graph.
const WARM_ROUNDS: usize = 2;

/// A kernel this many times slower than the fastest in the warm rounds is not
/// timed further: it cannot win, and its steps are what start-up waits for.
const FAR_BEHIND: f64 = 3.0;

/// Steps this long (a prompt step of a model of some billions of values) vary
/// little and are what start-up waits for: a kernel `LONG_BEHIND` the fastest
/// after any warm round is timed no further, the others `LONG_ROUNDS` more
/// rounds.
const LONG_STEP_MS: f64 = 100.0;
const LONG_BEHIND: f64 = 1.25;
const LONG_ROUNDS: usize = 2;

/// A kernel against the reference.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KernelCheck {
    /// The largest difference, if it ran.
    pub diff: Option<f32>,
    /// Why it was ruled out, if it was.
    pub error: Option<String>,
}

impl KernelCheck {
    pub fn passed(&self) -> bool {
        self.error.is_none()
    }

    /// `diff`, ruled out if it is over `limit` (or not a number).
    fn within(diff: f32, limit: f32) -> Self {
        Self {
            diff: Some(diff),
            error: (diff.is_nan() || diff > limit)
                .then(|| format!("differs from the reference by {diff:.2e}")),
        }
    }

    /// This check and another of the same kernel: the worse of both.
    pub fn worse(self, other: Self) -> Self {
        Self {
            diff: match (self.diff, other.diff) {
                (Some(a), Some(b)) => Some(if a.is_nan() { a } else { b.max(a) }),
                (a, b) => a.or(b),
            },
            error: self.error.or(other.error),
        }
    }
}

/// How one kernel did.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelResult {
    pub kernel: AttentionKernel,
    /// In steps where every sequence feeds one token.
    pub decode: KernelCheck,
    /// In steps with prompt chunks.
    pub prefill: KernelCheck,
    /// Milliseconds per decode step of the batch, of one sequence, and per
    /// prefill step, if timed.
    pub decode_ms: Option<f64>,
    pub decode_one_ms: Option<f64>,
    /// The same for one sequence with a long text (`LONG_TIMED`).
    pub decode_long_ms: Option<f64>,
    pub prefill_ms: Option<f64>,
}

/// The largest difference of any head in any row between two attention
/// outputs (`heads` heads of `head_dim` a row), as a share of the row's norm
/// in `want`: a head that is wrong shows however many others are right, and
/// one that is near zero anyway does not trip it. NaN counts as infinite.
pub fn worst_head(got: &[f32], want: &[f32], heads: usize, head_dim: usize) -> f32 {
    let norm =
        |v: &mut dyn Iterator<Item = f32>| v.map(|x| x as f64 * x as f64).sum::<f64>().sqrt();
    let width = (heads * head_dim).max(1);
    let mut worst = 0.0f64;
    for (g, w) in got.chunks_exact(width).zip(want.chunks_exact(width)) {
        let row = norm(&mut w.iter().copied());
        for (gh, wh) in g.chunks_exact(head_dim).zip(w.chunks_exact(head_dim)) {
            let off = norm(&mut gh.iter().zip(wh).map(|(a, b)| a - b));
            let share = if off == 0.0 { 0.0 } else { off / row };
            if share.is_nan() {
                return f32::INFINITY;
            }
            worst = worst.max(share);
        }
    }
    worst as f32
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
            near: None,
            slot,
            media: None,
            prompt_len: 0,
            outs: 1,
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
            near: None,
            slot: 0,
            media: None,
            prompt_len: 0,
            outs: 1,
        },
        SeqChunk {
            tokens: &a_tokens,
            pos: 0,
            pages: pages_a.pages(),
            near: None,
            slot: 1,
            media: None,
            prompt_len: 0,
            outs: 1,
        },
        SeqChunk {
            tokens: &c_token,
            pos: 0,
            pages: pages_c.pages(),
            near: None,
            slot: 2,
            media: None,
            prompt_len: 0,
            outs: 1,
        },
    ];
    let n = chunks.len().min(model.max_batch());
    Ok(model.step_logits(&chunks[..n])?.to_vec())
}

/// The steps the layers are compared on. Decode: a sequence of `LONG` tokens,
/// the same one at shorter lengths, a new one, and one longer than the
/// model's sliding window. Prompt chunks:
/// a prompt of more than one tile (`TENSOR_PREFILL_ROWS`), the long sequence
/// going on, one crossing its window, and a new token beside them. Lengths
/// end inside a page wherever the model leaves room.
struct LayerProbe {
    /// (first position, tokens, pages) of each chunk.
    decode: Vec<Chunk>,
    prefill: Vec<Chunk>,
    /// A prompt in a step of its own, as a first question comes: less than a
    /// tile of the lowest token ids, where models keep those that begin a
    /// text or a turn. Made-up tokens in a full step do not show all that
    /// can go wrong there. Empty if the cache has no room.
    short: Vec<Chunk>,
    /// The long sequence's tokens before all this, and its pages.
    long: Vec<u32>,
    long_pages: Vec<u32>,
}

struct Chunk {
    pos: usize,
    tokens: Vec<u32>,
    pages: Vec<u32>,
}

/// Tokens of the long sequence before the compared steps.
const LONG: usize = 300;

/// Tokens of the short prompt.
const SHORT: usize = 25;

impl LayerProbe {
    fn new(model: &dyn BatchLanguageModel) -> Result<Self, GenerateError> {
        let (ps, vocab, max) = (model.page_size(), model.vocab_size(), model.max_context());
        let mut pool = PagePool::new(model.total_pages());
        // Scatter the pages: take a few and give them back in another order.
        let spare: Vec<u32> = (0..3).filter_map(|_| pool.alloc()).collect();
        for page in spare {
            pool.release(page);
        }
        // `n` tokens at most, not ending at a page's end if that can be.
        let inside = |start: usize, n: usize| {
            if n > 1 && (start + n).is_multiple_of(ps) {
                n - 1
            } else {
                n
            }
        };
        let tokens = |seq: usize, pos: usize, n: usize| -> Vec<u32> {
            (pos..pos + n).map(|i| token(seq, i, vocab)).collect()
        };
        let rows = model.max_tokens();
        // Half the cache at most for the long sequence.
        let room = max.min((model.total_pages() / 2).max(1) * ps);
        let next = 20.min(rows).min(room.saturating_sub(2)).max(1);
        let long = inside(1, LONG.min(room.saturating_sub(next + 1)));
        let next = inside(long + 1, next);
        let long_pages = pages_for((long + 1 + next).min(max), ps, &mut pool)?;
        let long_pages = long_pages.pages().to_vec();
        // Its next token, and tokens it already holds fed again (which
        // leaves the cache as it was): a decode step has one row a sequence,
        // and a small fault shows in some rows only.
        let mut decode: Vec<Chunk> = [1, 2, 4, 8, 16, 60]
            .map(|part| inside(1, long / part))
            .into_iter()
            .map(|pos| Chunk {
                pos,
                tokens: tokens(1, pos, 1),
                pages: long_pages.clone(),
            })
            .collect();
        decode.dedup_by_key(|c| c.pos);
        let quarter = (model.total_pages() / 4).max(1) * ps;
        let prompt = inside(0, (TENSOR_PREFILL_ROWS + 6).min(rows).min(max).min(quarter));
        let prompt_pages = pages_for(prompt, ps, &mut pool)?.pages().to_vec();
        let mut prefill = vec![Chunk {
            pos: 0,
            tokens: tokens(2, 0, prompt),
            pages: prompt_pages,
        }];
        if long + 1 + next <= max {
            prefill.push(Chunk {
                pos: long + 1,
                tokens: tokens(1, long + 1, next),
                pages: long_pages.clone(),
            });
        }
        // Past the window. Nothing fills those thousands of positions: their
        // pages are the long sequence's full ones, again and again, and only
        // the pages the chunk writes are its own.
        let full = &long_pages[..long / ps];
        if let Some(window) = model.attention_window()
            && !full.is_empty()
        {
            // None if the model's context or cache ends before it.
            let mut past = |pos: usize, n: usize| -> Option<Chunk> {
                if pos + n > max {
                    return None;
                }
                let own = pages_for(n, ps, &mut pool).ok()?;
                let mut pages: Vec<u32> = (0..pos / ps).map(|i| full[i % full.len()]).collect();
                pages.extend(own.pages());
                Some(Chunk {
                    pos,
                    tokens: tokens(4, pos, n),
                    pages,
                })
            };
            // Each starts a page of its own: half a window past the window
            // (two pages past it if the context ends before that), and
            // prompt chunks there and across the window's end.
            let far = [window + window / 2, window + 2 * ps]
                .map(|pos| pos / ps * ps)
                .into_iter()
                .find(|&pos| pos + 1 + ps <= max);
            if let Some(pos) = far {
                decode.extend(past(pos, 1));
                prefill.extend(past(pos, inside(pos, (ps + ps / 4).min(rows))));
            }
            let start = window.saturating_sub(ps / 2) / ps * ps;
            let across = (window - start + ps).min(rows);
            prefill.extend(past(start, inside(start, across)));
        }
        if let Ok(new) = pages_for(1, ps, &mut pool) {
            for steps in [&mut decode, &mut prefill] {
                steps.push(Chunk {
                    pos: 0,
                    tokens: tokens(3, 0, 1),
                    pages: new.pages().to_vec(),
                });
            }
        }
        let n = inside(0, SHORT.min(rows).min(max).min(vocab));
        let short = pages_for(n, ps, &mut pool).map_or(Vec::new(), |pages| {
            vec![Chunk {
                pos: 0,
                tokens: (0..n as u32).collect(),
                pages: pages.pages().to_vec(),
            }]
        });
        Ok(Self {
            decode,
            prefill,
            short,
            long: tokens(1, 0, long),
            long_pages,
        })
    }

    /// Each kernel's check over `chunks`, as many in a step as the model
    /// takes. A step left with single tokens only would be a decode step, so
    /// it is skipped when `prompts` are compared.
    fn compare(
        model: &mut dyn BatchLanguageModel,
        kernels: &[AttentionKernel],
        chunks: &[Chunk],
        prompts: bool,
    ) -> Result<Option<Vec<KernelCheck>>, GenerateError> {
        let mut checks = vec![KernelCheck::default(); kernels.len()];
        let mut from = 0;
        while from < chunks.len() {
            let mut rows = 0;
            let n = chunks[from..]
                .iter()
                .take(model.max_batch())
                .take_while(|c| {
                    rows += c.tokens.len();
                    rows <= model.max_tokens()
                })
                .count()
                .max(1);
            let step: Vec<SeqChunk<'_>> = chunks[from..from + n]
                .iter()
                .enumerate()
                .map(|(slot, c)| SeqChunk {
                    tokens: &c.tokens,
                    pos: c.pos,
                    pages: &c.pages,
                    near: None,
                    slot,
                    media: None,
                    prompt_len: 0,
                    outs: 1,
                })
                .collect();
            from += n;
            if prompts && step.iter().all(|c| c.tokens.len() == 1) {
                continue;
            }
            let Some(found) = model.compare_attention(&step, kernels)? else {
                return Ok(None);
            };
            let limit = layer_limit(model);
            for (check, new) in checks.iter_mut().zip(found) {
                let new = match (new.diff, &new.error) {
                    (Some(d), None) => KernelCheck::within(d, limit),
                    _ => new,
                };
                *check = std::mem::take(check).worse(new);
            }
        }
        Ok(Some(checks))
    }
}

/// How far a layer's outputs may be from the reference's in this model.
fn layer_limit(model: &dyn BatchLanguageModel) -> f32 {
    match model.precision().kv_cache.has_codes() {
        true => CODES_LIMIT,
        false => LAYER_LIMIT,
    }
}

/// Every kernel's checks in decode steps and in steps with prompt chunks,
/// layer by layer; `None` if the model cannot compare its layers.
#[allow(clippy::type_complexity)]
fn check_layers(
    model: &mut dyn BatchLanguageModel,
    kernels: &[AttentionKernel],
) -> Result<Option<(Vec<KernelCheck>, Vec<KernelCheck>)>, GenerateError> {
    let p = LayerProbe::new(model)?;
    model.set_attention_plan(AttentionPlan::only(AttentionKernel::Reference));
    let mut pages = SeqPages::new();
    p.long_pages.iter().for_each(|&page| pages.adopt(page));
    fill(model, &p.long, &pages, 0)?;
    let Some(decode) = LayerProbe::compare(model, kernels, &p.decode, false)? else {
        return Ok(None);
    };
    let mut prefill = vec![KernelCheck::within(0.0, layer_limit(model)); kernels.len()];
    for chunks in [&p.prefill, &p.short] {
        let Some(found) = LayerProbe::compare(model, kernels, chunks, true)? else {
            return Ok(None);
        };
        for (check, new) in prefill.iter_mut().zip(found) {
            *check = std::mem::take(check).worse(new);
        }
    }
    Ok(Some((decode, prefill)))
}

/// The same from the logits of one step with a kernel in place of the
/// reference in every layer: one check for both kinds of step.
fn check_logits(
    model: &mut dyn BatchLanguageModel,
    kernels: &[AttentionKernel],
    tolerance: f32,
) -> Result<Vec<KernelCheck>, GenerateError> {
    model.set_attention_plan(AttentionPlan::only(AttentionKernel::Reference));
    let reference = probe(model)?;
    let mut checks = Vec::with_capacity(kernels.len());
    for &kernel in kernels {
        model.set_attention_plan(AttentionPlan::only(kernel));
        checks.push(match probe(model) {
            Ok(logits) => KernelCheck::within(max_relative_diff(&logits, &reference), tolerance),
            Err(e) => KernelCheck {
                diff: None,
                error: Some(e.to_string()),
            },
        });
    }
    Ok(checks)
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

/// The kernel for one kind of step from the milliseconds of those that
/// passed: the fastest, but `default` if it is among them and none is
/// clearly faster.
fn choose(timed: &[(AttentionKernel, f64)], default: AttentionKernel) -> AttentionKernel {
    let Some(&(fastest, best)) = timed.iter().min_by(|a, b| a.1.total_cmp(&b.1)) else {
        return AttentionKernel::Reference;
    };
    match timed.iter().find(|(k, _)| *k == default) {
        Some(&(_, ms)) if best > ms * (1.0 - CLEARLY_FASTER) => default,
        _ => fastest,
    }
}

/// The median milliseconds of a step under each of `results`' kernels whose
/// `check` passed, given to `keep`. The kernels take turns, a step each, for `steps`
/// rounds, every second round in the opposite order. A kernel `FAR_BEHIND`
/// after the warm rounds keeps its better time from them. Long steps take
/// fewer rounds (`LONG_STEP_MS`). A kernel whose step fails is ruled out.
fn time_in_turns(
    model: &mut dyn BatchLanguageModel,
    results: &mut [KernelResult],
    steps: usize,
    check: fn(&mut KernelResult) -> &mut KernelCheck,
    mut run: impl FnMut(&mut dyn BatchLanguageModel, usize) -> Result<(), GenerateError>,
    keep: fn(&mut KernelResult) -> &mut Option<f64>,
) {
    let mut samples = vec![Vec::with_capacity(steps); results.len()];
    let mut warm = vec![f64::INFINITY; results.len()];
    let mut limit = f64::INFINITY;
    for round in 0..WARM_ROUNDS + steps {
        let fastest = warm.iter().copied().fold(f64::INFINITY, f64::min);
        if fastest.is_finite() && fastest >= LONG_STEP_MS {
            if round >= WARM_ROUNDS + LONG_ROUNDS {
                break;
            }
            limit = LONG_BEHIND * fastest;
        } else if round == WARM_ROUNDS {
            limit = FAR_BEHIND * fastest;
        }
        for k in 0..results.len() {
            let k = if round % 2 == 0 {
                k
            } else {
                results.len() - 1 - k
            };
            if !check(&mut results[k]).passed() || warm[k] > limit {
                continue;
            }
            model.set_attention_plan(AttentionPlan::only(results[k].kernel));
            let start = Instant::now();
            let ran = run(model, round.saturating_sub(WARM_ROUNDS));
            let ms = start.elapsed().as_secs_f64() * 1e3;
            match ran {
                Ok(()) if round >= WARM_ROUNDS => samples[k].push(ms),
                Ok(()) => warm[k] = warm[k].min(ms),
                Err(e) => check(&mut results[k]).error = Some(e.to_string()),
            }
        }
    }
    for ((r, mut ms), warm) in results.iter_mut().zip(samples).zip(warm) {
        if check(r).passed() {
            if warm > limit {
                ms.push(warm);
            }
            ms.sort_by(f64::total_cmp);
            *keep(r) = ms.get(ms.len() / 2).copied();
        }
    }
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
        .min(model.total_pages() * ps)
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
            decode: KernelCheck::within(0.0, LAYER_LIMIT),
            prefill: KernelCheck::within(0.0, LAYER_LIMIT),
            decode_ms: None,
            decode_one_ms: None,
            decode_long_ms: None,
            prefill_ms: None,
        });
        model.set_attention_plan(report.plan);
        return Ok(report);
    }

    // 1. Correctness, in decode steps and with prompt chunks.
    let default = model.default_attention_plan();
    let (decode, prefill) = match check_layers(model, &kernels)? {
        Some(checks) => checks,
        None => {
            let both = check_logits(model, &kernels, spec.tolerance)?;
            (both.clone(), both)
        }
    };
    for ((&kernel, decode), prefill) in kernels.iter().zip(decode).zip(prefill) {
        report.results.push(KernelResult {
            kernel,
            decode,
            prefill,
            decode_ms: None,
            decode_one_ms: None,
            decode_long_ms: None,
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
    // The whole batch, then its first sequence alone (rewriting the same
    // positions, which leaves the cache as it was).
    for alone in [false, true] {
        let n = if alone { 1 } else { seqs.len() };
        time_in_turns(
            model,
            &mut report.results,
            steps,
            |r| &mut r.decode,
            |m, i| {
                let batch: Vec<SeqChunk<'_>> = seqs[..n]
                    .iter()
                    .enumerate()
                    .map(|(slot, p)| SeqChunk {
                        tokens: &one,
                        pos: context + i,
                        pages: p.pages(),
                        near: None,
                        slot,
                        media: None,
                        prompt_len: 0,
                        outs: 1,
                    })
                    .collect();
                m.step(&batch).map(|_| ())
            },
            if alone {
                |r| &mut r.decode_one_ms
            } else {
                |r| &mut r.decode_ms
            },
        );
    }

    for s in seqs {
        let mut s = s;
        s.release(&mut pool);
    }

    // One sequence with a long text, for the kernels that split it. Its
    // tokens are never fed: a step takes as long whatever the cache holds.
    let long = LONG_TIMED
        .min(model.max_context())
        .min(model.total_pages() * ps);
    if long > LONG_DECODE {
        let pages = pages_for(long, ps, &mut pool)?;
        let mut splitting: Vec<KernelResult> = (report.results.iter())
            .filter(|r| SPLITTING.contains(&r.kernel))
            .cloned()
            .collect();
        time_in_turns(
            model,
            &mut splitting,
            steps,
            |r| &mut r.decode,
            |m, _| {
                m.step(&[SeqChunk {
                    tokens: &one,
                    pos: long - 1,
                    pages: pages.pages(),
                    near: None,
                    slot: 0,
                    media: None,
                    prompt_len: 0,
                    outs: 1,
                }])
                .map(|_| ())
            },
            |r| &mut r.decode_long_ms,
        );
        for timed in splitting {
            for r in report
                .results
                .iter_mut()
                .filter(|r| r.kernel == timed.kernel)
            {
                *r = timed.clone();
            }
        }
        let mut pages = pages;
        pages.release(&mut pool);
    }

    // 3. Prefill timing: one chunk of `prefill_tokens` from position 0.
    let prompt: Vec<u32> = (0..prefill_tokens).map(|i| token(99, i, vocab)).collect();
    let pages = pages_for(prefill_tokens, ps, &mut pool)?;
    time_in_turns(
        model,
        &mut report.results,
        steps.min(4),
        |r| &mut r.prefill,
        |m, _| {
            m.step(&[SeqChunk {
                tokens: &prompt,
                pos: 0,
                pages: pages.pages(),
                near: None,
                slot: 0,
                media: None,
                prompt_len: 0,
                outs: 1,
            }])
            .map(|_| ())
        },
        |r| &mut r.prefill_ms,
    );

    // 4. The plan: for each kind of step, the default or a correct kernel
    // clearly faster than it.
    let pick = |default: AttentionKernel, time: fn(&KernelResult) -> Option<f64>| {
        let timed: Vec<_> = report
            .results
            .iter()
            .filter_map(|r| time(r).map(|ms| (r.kernel, ms)))
            .collect();
        choose(&timed, default)
    };
    let decode_one = pick(default.decode_one, |r| {
        r.decode_one_ms.filter(|_| r.decode.passed())
    });
    let right = |&kernel: &AttentionKernel| {
        let mut results = report.results.iter();
        results.any(|r| r.kernel == kernel && r.decode.passed() && r.decode_one_ms.is_some())
    };
    report.plan = AttentionPlan {
        decode: pick(default.decode, |r| {
            r.decode_ms.filter(|_| r.decode.passed())
        }),
        decode_one,
        // Not timed if the model's texts are never so long.
        decode_long: match SPLITTING.into_iter().find(right) {
            _ if SPLITTING.contains(&decode_one) && long <= LONG_DECODE => decode_one,
            Some(first) if long <= LONG_DECODE => first,
            Some(first) => pick(first, |r| r.decode_long_ms.filter(|_| r.decode.passed())),
            None => decode_one,
        },
        prefill: pick(default.prefill, |r| {
            r.prefill_ms.filter(|_| r.prefill.passed())
        }),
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
        /// Every step takes this much longer than the one before it: a card
        /// warming up and lowering its clock.
        slowing: f64,
        runs: usize,
        /// The most tokens of a text.
        context: usize,
    }

    impl Fake {
        fn new(kernels: Vec<AttentionKernel>) -> Self {
            Self {
                plan: AttentionPlan::default(),
                kernels,
                out: Vec::new(),
                logits: Vec::new(),
                prefill_runs: 0,
                slowing: 0.0,
                runs: 0,
                context: 512,
            }
        }

        fn run(&mut self, chunks: &[SeqChunk<'_>]) -> AttentionKernel {
            let decode = chunks.iter().all(|c| c.tokens.len() == 1);
            let rows: usize = chunks.iter().map(|c| c.tokens.len()).sum();
            let kernel = self.plan.kernel_for(rows, decode, 0);
            let alone = decode && chunks.len() == 1;
            if !decode {
                self.prefill_runs += 1;
            }
            let long = chunks.iter().any(|c| c.pos > LONG_DECODE);
            let ms = match (kernel, decode) {
                (AttentionKernel::TensorDecode, _) if long => 1,
                (AttentionKernel::FlashDecode, _) if long => 4,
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
            self.runs += 1;
            let slower = 1.0 + self.slowing * self.runs as f64;
            std::thread::sleep(Duration::from_millis(ms).mul_f64(slower));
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
            256.max(self.context / 16)
        }
        fn max_batch(&self) -> usize {
            8
        }
        fn max_tokens(&self) -> usize {
            64
        }
        fn max_context(&self) -> usize {
            self.context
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
        assert!(!grouped.decode.passed() && !grouped.prefill.passed());
        assert!(grouped.decode_ms.is_none() && grouped.prefill_ms.is_none());
        let expected = AttentionPlan {
            decode: AttentionKernel::SplitKv,
            decode_one: AttentionKernel::FlashDecode,
            decode_long: AttentionKernel::FlashDecode,
            prefill: AttentionKernel::Tiled,
        };
        assert_eq!(report.plan, expected);
        assert_eq!(m.attention_plan(), expected);
        assert!(
            report
                .results
                .iter()
                .filter(|r| r.decode.passed())
                .all(|r| r.decode_ms.is_some() && r.decode_one_ms.is_some())
        );
    }

    #[test]
    fn a_card_that_slows_down_does_not_favour_the_kernels_timed_first() {
        // For a batch flash-decode takes 7 ms and the reference 8 ms: timed
        // one after the other, flash-decode would run on the slower card.
        let mut m = Fake::new(vec![
            AttentionKernel::Reference,
            AttentionKernel::FlashDecode,
        ]);
        m.slowing = 0.05;
        let spec = TuneSpec {
            steps: 8,
            ..quick()
        };
        let report = tune_attention(&mut m, &spec).unwrap();
        assert_eq!(
            report.plan,
            AttentionPlan::only(AttentionKernel::FlashDecode)
        );
    }

    /// Ways to get attention wrong.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Wrong {
        /// Right to rounding: every value off by up to 3e-4 of itself.
        Rounds,
        SeesOneFutureToken,
        MissesTheNewestToken,
        MissesTheFirstPage,
        MissesAMiddlePage,
        OneHeadZero,
        OneValueOfAHeadZero,
        IgnoresTheWindow,
        /// The last rows of a prompt's second tile are left out.
        SecondTileZero,
        /// A head is left out in steps of one prompt shorter than a tile.
        ShortPromptAloneZero,
        CannotRun,
    }

    const HEADS: usize = 40;
    const DIM: usize = 8;

    /// One layer of real attention over a paged cache of random keys and
    /// values, where some kernels are wrong in a known way. Its logits
    /// differ by 0.5 whatever the kernel, as noise in later layers would.
    struct Layer {
        plan: AttentionPlan,
        default: AttentionPlan,
        wrong: Vec<(AttentionKernel, Wrong)>,
        kernels: Vec<AttentionKernel>,
        window: Option<usize>,
        max_batch: usize,
        max_tokens: usize,
        max_context: usize,
        /// Which token fills each cache slot.
        cache: Vec<u32>,
        /// The longest sequence a compared decode step and prompt step held.
        seen: [usize; 2],
        out: Vec<u32>,
        logits: Vec<f32>,
        steps: usize,
    }

    const PAGE: usize = 16;

    /// Value `i` of the vector `what` of a token: pseudo-random in [-1, 1].
    fn value(what: u64, token: u32, i: usize) -> f32 {
        let mut z = what << 48 ^ (token as u64) << 16 ^ i as u64;
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) as u32 as f32 / u32::MAX as f32 * 2.0 - 1.0
    }

    impl Layer {
        fn new(wrong: &[(AttentionKernel, Wrong)]) -> Self {
            let mut kernels = vec![AttentionKernel::Reference];
            kernels.extend(wrong.iter().map(|w| w.0));
            Self {
                plan: AttentionPlan::default(),
                default: AttentionPlan::default(),
                wrong: wrong.to_vec(),
                kernels,
                window: None,
                max_batch: 8,
                max_tokens: 256,
                max_context: 2048,
                cache: vec![0; 256 * PAGE],
                seen: [0; 2],
                out: Vec::new(),
                logits: Vec::new(),
                steps: 0,
            }
        }

        fn write(&mut self, chunks: &[SeqChunk<'_>]) {
            for c in chunks {
                for (i, &t) in c.tokens.iter().enumerate() {
                    let pos = c.pos + i;
                    self.cache[c.pages[pos / PAGE] as usize * PAGE + pos % PAGE] = t;
                }
            }
        }

        /// The output of row `row` of a chunk, `wrong` as given.
        fn attend(&self, c: &SeqChunk<'_>, row: usize, wrong: Option<Wrong>) -> Vec<f32> {
            let pos = c.pos + row;
            let query = c.tokens[row];
            let first = match self.window {
                Some(w) if wrong != Some(Wrong::IgnoresTheWindow) => (pos + 1).saturating_sub(w),
                _ => 0,
            };
            let end = c.pos + c.tokens.len();
            let seen = |t: usize| match wrong {
                Some(Wrong::SeesOneFutureToken) => t <= pos + 1 && t < end,
                Some(Wrong::MissesTheNewestToken) => t < pos || pos == 0,
                Some(Wrong::MissesTheFirstPage) => t >= PAGE || pos < PAGE,
                Some(Wrong::MissesAMiddlePage) => t / PAGE != 10 || pos / PAGE <= 10,
                _ => true,
            } && (t <= pos || wrong == Some(Wrong::SeesOneFutureToken));
            let mut out = vec![0.0; HEADS * DIM];
            for h in 0..HEADS {
                let mut total = 0.0;
                for t in (first..end.max(pos + 1)).filter(|&t| seen(t)) {
                    let token = self.cache[c.pages[t / PAGE] as usize * PAGE + t % PAGE];
                    let score: f32 = (0..DIM)
                        .map(|d| value(1, query, h * DIM + d) * value(2, token, h * DIM + d))
                        .sum();
                    // Positions differ, as with rotary embeddings.
                    let p = (score + value(3, t as u32, h)).exp();
                    total += p;
                    for d in 0..DIM {
                        out[h * DIM + d] += p * value(4, token, h * DIM + d);
                    }
                }
                out[h * DIM..(h + 1) * DIM]
                    .iter_mut()
                    .for_each(|v| *v /= total);
            }
            match wrong {
                Some(Wrong::Rounds) => {
                    (0..out.len()).for_each(|i| out[i] *= 1.0 + 3e-4 * value(5, query, i))
                }
                Some(Wrong::OneHeadZero) => out[..DIM].fill(0.0),
                Some(Wrong::OneValueOfAHeadZero) => out[3] = 0.0,
                Some(Wrong::SecondTileZero) if row >= TENSOR_PREFILL_ROWS => out.fill(0.0),
                _ => {}
            }
            out
        }
    }

    impl BatchLanguageModel for Layer {
        fn vocab_size(&self) -> usize {
            1000
        }
        fn page_size(&self) -> usize {
            PAGE
        }
        fn total_pages(&self) -> usize {
            256
        }
        fn max_batch(&self) -> usize {
            self.max_batch
        }
        fn max_tokens(&self) -> usize {
            self.max_tokens
        }
        fn max_context(&self) -> usize {
            self.max_context
        }
        fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], GenerateError> {
            self.write(chunks);
            self.steps += 1;
            self.out = vec![0; chunks.len()];
            Ok(&self.out)
        }
        fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], GenerateError> {
            self.steps += 1;
            self.logits = vec![self.steps as f32 * 0.5; chunks.len() * 1000];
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
        fn default_attention_plan(&self) -> AttentionPlan {
            self.default
        }
        fn attention_window(&self) -> Option<usize> {
            self.window
        }
        fn compare_attention(
            &mut self,
            chunks: &[SeqChunk<'_>],
            kernels: &[AttentionKernel],
        ) -> Result<Option<Vec<KernelCheck>>, GenerateError> {
            self.write(chunks);
            let prompts = chunks.iter().any(|c| c.tokens.len() > 1);
            for c in chunks {
                let len = c.pos + c.tokens.len();
                assert!(len <= self.max_context && c.tokens.len() <= self.max_tokens);
                let seen = &mut self.seen[usize::from(prompts)];
                *seen = len.max(*seen);
            }
            let all = |wrong: Option<Wrong>| -> Vec<f32> {
                chunks
                    .iter()
                    .flat_map(|c| (0..c.tokens.len()).map(move |row| (c, row)))
                    .flat_map(|(c, row)| self.attend(c, row, wrong))
                    .collect()
            };
            let want = all(None);
            let checks = kernels.iter().map(|k| {
                let wrong = self.wrong.iter().find(|w| w.0 == *k).map(|w| w.1);
                if wrong == Some(Wrong::CannotRun) {
                    return KernelCheck {
                        diff: None,
                        error: Some("no room".to_string()),
                    };
                }
                let alone = matches!(chunks, [c] if c.tokens.len() < TENSOR_PREFILL_ROWS);
                let wrong = match wrong {
                    Some(Wrong::ShortPromptAloneZero) => {
                        (alone && prompts).then_some(Wrong::OneHeadZero)
                    }
                    other => other,
                };
                KernelCheck {
                    diff: Some(worst_head(&all(wrong), &want, HEADS, DIM)),
                    error: None,
                }
            });
            Ok(Some(checks.collect()))
        }
    }

    /// Whether the tuner let a kernel with this fault run decode steps, and
    /// steps with prompt chunks.
    fn passes(wrong: Wrong, window: Option<usize>) -> (bool, bool) {
        let kernel = AttentionKernel::TensorDecode;
        let mut m = Layer::new(&[(kernel, wrong)]);
        m.window = window;
        let report = tune_attention(&mut m, &quick()).unwrap();
        let r = &report.results[1];
        assert_eq!(r.kernel, kernel);
        println!("{wrong:?}: decode {:?}, prompts {:?}", r.decode, r.prefill);
        assert!(r.decode.error.is_some() || r.decode_ms.is_some());
        (r.decode.passed(), r.prefill.passed())
    }

    #[test]
    fn a_kernel_that_only_rounds_passes_though_the_logits_are_noisy() {
        assert_eq!(passes(Wrong::Rounds, None), (true, true));
        assert_eq!(passes(Wrong::Rounds, Some(100)), (true, true));
    }

    #[test]
    fn every_wrong_kernel_is_ruled_out() {
        for wrong in [
            Wrong::MissesTheNewestToken,
            Wrong::MissesTheFirstPage,
            Wrong::MissesAMiddlePage,
            Wrong::OneHeadZero,
            Wrong::OneValueOfAHeadZero,
            Wrong::CannotRun,
        ] {
            assert_eq!(passes(wrong, None), (false, false), "{wrong:?}");
        }
    }

    #[test]
    fn a_kernel_wrong_in_prompt_chunks_only_still_decodes() {
        for wrong in [
            Wrong::SeesOneFutureToken,
            Wrong::SecondTileZero,
            Wrong::ShortPromptAloneZero,
        ] {
            assert_eq!(passes(wrong, None), (true, false), "{wrong:?}");
        }
    }

    #[test]
    fn a_kernel_that_ignores_the_window_is_ruled_out() {
        // A window shorter and one longer than the long sequence.
        for window in [100, 1000] {
            assert_eq!(
                passes(Wrong::IgnoresTheWindow, Some(window)),
                (false, false),
                "window {window}"
            );
        }
    }

    #[test]
    fn the_compared_sequences_pass_the_window_and_end_inside_a_page() {
        let mut m = Layer::new(&[(AttentionKernel::Tiled, Wrong::Rounds)]);
        m.window = Some(1000);
        tune_attention(&mut m, &quick()).unwrap();
        assert!(m.seen[0] > 1000 && m.seen[1] > 1000, "{:?}", m.seen);
        for window in [None, Some(100), Some(1000)] {
            m.window = window;
            let p = LayerProbe::new(&m).unwrap();
            for c in p.decode.iter().chain(&p.prefill) {
                let end = c.pos + c.tokens.len();
                assert!(end % PAGE != 0 && c.pages.len() >= end.div_ceil(PAGE));
            }
            assert!(p.prefill[0].tokens.len() > TENSOR_PREFILL_ROWS);
        }
    }

    #[test]
    fn small_models_are_compared_within_their_limits() {
        for (batch, tokens, context) in [(1, 256, 2048), (2, 8, 2048), (8, 256, 40), (1, 2, 4)] {
            let mut m = Layer::new(&[(AttentionKernel::Tiled, Wrong::OneHeadZero)]);
            (m.max_batch, m.max_tokens, m.max_context) = (batch, tokens, context);
            m.window = Some(16);
            let report = tune_attention(&mut m, &quick()).unwrap();
            let r = &report.results[1];
            assert!(
                !r.decode.passed() && !r.prefill.passed(),
                "{batch} chunks, {tokens} tokens, context {context}"
            );
        }
    }

    #[test]
    fn the_worst_head_is_measured_against_its_row() {
        // Two rows of 40 heads of 1; one head of the second row missing.
        let want = vec![1.0f32; 80];
        let mut got = want.clone();
        got[57] = 0.0;
        let share = worst_head(&got, &want, 40, 1);
        assert!((share - 1.0 / 40f32.sqrt()).abs() < 1e-6, "{share}");
        // A head near zero that is off by half of itself is no fault.
        let mut small = want.clone();
        small[3] = 1e-6;
        let mut off = small.clone();
        off[3] = 1.5e-6;
        assert!(worst_head(&off, &small, 40, 1) < 1e-6);
        assert_eq!(
            worst_head(&[f32::NAN, 1.0], &[1.0, 1.0], 1, 2),
            f32::INFINITY
        );
        assert_eq!(worst_head(&[0.0, 0.0], &[0.0, 0.0], 1, 2), 0.0);
        assert_eq!(worst_head(&[0.1, 0.0], &[0.0, 0.0], 1, 2), f32::INFINITY);
    }

    #[test]
    fn the_default_stays_unless_another_is_clearly_faster() {
        use AttentionKernel::{FlashDecode, Reference, TensorDecode};
        let timed = [(Reference, 9.9), (FlashDecode, 10.0), (TensorDecode, 12.0)];
        assert_eq!(choose(&timed, FlashDecode), FlashDecode); // 1% faster
        assert_eq!(choose(&timed, TensorDecode), Reference);
        assert_eq!(choose(&timed[..1], FlashDecode), Reference); // default ruled out
        assert_eq!(choose(&[], FlashDecode), Reference);
    }

    #[test]
    fn a_kernel_far_behind_after_the_warm_rounds_is_not_run_again() {
        let kernels = [
            AttentionKernel::Reference,
            AttentionKernel::Tiled,
            AttentionKernel::TensorPrefill,
        ];
        let mut results = kernels.map(|kernel| KernelResult {
            kernel,
            decode: KernelCheck::within(0.0, LAYER_LIMIT),
            prefill: KernelCheck::within(0.0, LAYER_LIMIT),
            decode_ms: None,
            decode_one_ms: None,
            decode_long_ms: None,
            prefill_ms: None,
        });
        // The reference is five times slower than the best, the other kernel
        // half as slow again: that one stays in.
        let mut runs = [0; 3];
        let mut model = Fake::new(kernels.to_vec());
        time_in_turns(
            &mut model,
            &mut results,
            4,
            |r| &mut r.prefill,
            |m, _| {
                let kernel = m.attention_plan().prefill;
                let k = kernels.iter().position(|&k| k == kernel).unwrap();
                runs[k] += 1;
                std::thread::sleep(Duration::from_millis([50, 10, 15][k]));
                Ok(())
            },
            |r| &mut r.prefill_ms,
        );
        assert_eq!(runs, [WARM_ROUNDS, WARM_ROUNDS + 4, WARM_ROUNDS + 4]);
        // Its time is still reported, from the warm rounds.
        assert!(results[0].prefill_ms.unwrap() >= 50.0);
        assert!(results[1].prefill_ms.unwrap() < results[2].prefill_ms.unwrap());
    }

    #[test]
    fn long_steps_are_timed_in_few_rounds() {
        let kernels = [
            AttentionKernel::Reference,
            AttentionKernel::Tiled,
            AttentionKernel::TensorPrefill,
        ];
        let mut results = kernels.map(|kernel| KernelResult {
            kernel,
            decode: KernelCheck::within(0.0, LAYER_LIMIT),
            prefill: KernelCheck::within(0.0, LAYER_LIMIT),
            decode_ms: None,
            decode_one_ms: None,
            decode_long_ms: None,
            prefill_ms: None,
        });
        // The reference takes half as long again as the best: out after one
        // run. The other kernel is close, and timed as often as the best.
        let mut runs = [0; 3];
        let mut model = Fake::new(kernels.to_vec());
        time_in_turns(
            &mut model,
            &mut results,
            8,
            |r| &mut r.prefill,
            |m, _| {
                let kernel = m.attention_plan().prefill;
                let k = kernels.iter().position(|&k| k == kernel).unwrap();
                runs[k] += 1;
                std::thread::sleep(Duration::from_millis([180, 120, 130][k]));
                Ok(())
            },
            |r| &mut r.prefill_ms,
        );
        let often = WARM_ROUNDS + LONG_ROUNDS;
        assert_eq!(runs, [1, often, often]);
        let ms = results.map(|r| r.prefill_ms.unwrap());
        assert!(ms[1] < ms[2] && ms[2] < ms[0], "{ms:?}");
    }

    #[test]
    fn one_slow_step_does_not_decide_a_timing() {
        let mut m = Fake::new(vec![AttentionKernel::Reference]);
        let mut results = vec![KernelResult {
            kernel: AttentionKernel::Reference,
            decode: KernelCheck::default(),
            prefill: KernelCheck::default(),
            decode_ms: None,
            decode_one_ms: None,
            decode_long_ms: None,
            prefill_ms: None,
        }];
        time_in_turns(
            &mut m,
            &mut results,
            5,
            |r| &mut r.decode,
            |_, i| {
                std::thread::sleep(Duration::from_millis(if i == 1 { 60 } else { 2 }));
                Ok(())
            },
            |r| &mut r.decode_ms,
        );
        assert!(results[0].decode_ms.unwrap() < 20.0);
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
                decode_long: AttentionKernel::FlashDecode,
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
        // A head of 256 (Qwen3.5) is too wide for the tiled kernel, not for
        // those of the tensor cores; one of 512 (Gemma 4's) runs prompts on
        // them, and one of 1,024 nothing.
        let wide = AttentionPlan::default_for(&all, &shape(256, Dtype::F16));
        assert_eq!(
            (wide.prefill, wide.decode),
            (
                AttentionKernel::TensorPrefill,
                AttentionKernel::TensorDecode
            )
        );
        let prefill = |dim| AttentionPlan::default_for(&all, &shape(dim, Dtype::F16)).prefill;
        assert_eq!(prefill(512), AttentionKernel::TensorPrefill);
        assert_eq!(prefill(1024), AttentionKernel::Reference);
    }

    #[test]
    fn a_plan_picks_its_kernel_by_the_step() {
        let plan = AttentionPlan {
            decode: AttentionKernel::Grouped,
            decode_one: AttentionKernel::FlashDecode,
            decode_long: AttentionKernel::FlashDecode,
            prefill: AttentionKernel::Tiled,
        };
        assert_eq!(plan.kernel_for(1, true, 100), AttentionKernel::FlashDecode);
        assert_eq!(
            plan.kernel_for(SMALL_DECODE, true, 9000),
            AttentionKernel::FlashDecode
        );
        assert_eq!(
            plan.kernel_for(SMALL_DECODE + 1, true, 100),
            AttentionKernel::Grouped
        );
        assert_eq!(plan.kernel_for(2, false, 9000), AttentionKernel::Tiled);
        // A block a query head reads a long text once for each: not then.
        let plan = AttentionPlan {
            decode: AttentionKernel::TensorPrefill,
            decode_one: AttentionKernel::TensorPrefill,
            ..plan
        };
        for rows in [1, SMALL_DECODE + 1] {
            let kernel = |longest| plan.kernel_for(rows, true, longest);
            assert_eq!(kernel(LONG_DECODE), AttentionKernel::TensorPrefill);
            assert_eq!(kernel(LONG_DECODE + 1), AttentionKernel::FlashDecode);
        }
        assert!(plan.describe().contains("flash-decode for long texts"));
        let reference = AttentionPlan::only(AttentionKernel::Reference);
        let kernel = reference.kernel_for(1, true, 9000);
        assert_eq!(kernel, AttentionKernel::Reference);
    }

    #[test]
    fn a_long_text_has_the_kernel_that_is_fastest_for_one() {
        let mut m = Fake::new(AttentionKernel::ALL.to_vec());
        m.context = 2 * LONG_TIMED;
        let report = tune_attention(&mut m, &quick()).unwrap();
        assert_eq!(report.plan.decode_one, AttentionKernel::FlashDecode);
        assert_eq!(report.plan.decode_long, AttentionKernel::TensorDecode);
        let timed = |k| {
            let mut results = report.results.iter();
            results.find(|r| r.kernel == k).unwrap().decode_long_ms
        };
        assert!(timed(AttentionKernel::TensorDecode) < timed(AttentionKernel::FlashDecode));
        assert_eq!(timed(AttentionKernel::Tiled), None);
        let plan = report.plan;
        let kernel = |rows, tokens| plan.kernel_for(rows, true, tokens);
        assert_eq!(kernel(1, 1000), AttentionKernel::FlashDecode);
        assert_eq!(kernel(1, 100_000), AttentionKernel::TensorDecode);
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
