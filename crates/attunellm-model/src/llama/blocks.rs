//! Text a block at a time (DiffusionGemma).
//!
//! The model reads its text like any other, each token after those before it,
//! into the KV cache. What follows it writes as a block of tokens that starts
//! as noise: pass after pass it reads the whole block, each token seeing all
//! the others and the text before, and keeps the tokens it is sure of, until
//! the block no longer changes. Then the block is text, read as such.
//!
//! A pass writes the block's keys and values where the text will go on, and
//! past the text's last page into pages nobody else gets (`spare`), so it
//! leaves nothing behind.

use attunellm_core::{Backend, BlockAsk, Dtype, NearLayout, Rng, SeqChunk};

use super::{DeviceMlp, Llama, Reads, upload_mlp};
use crate::config::Diffusion;
use crate::error::ModelError;
use crate::weights::Conditioning;

/// The most rows of logits at a time: with a large vocabulary one row of
/// them takes a megabyte.
const LOGIT_ROWS: usize = 64;

/// What the model makes of its last guess at a block, on the device.
pub(super) struct DeviceConditioning<T> {
    norm: T,
    mlp: DeviceMlp<T>,
    /// The weights of a norm that has none.
    ones: T,
}

impl<T> DeviceConditioning<T> {
    pub fn upload<B: Backend<Buffer = T>>(
        b: &B,
        w: &Conditioning,
        wd: Dtype,
    ) -> Result<Self, ModelError> {
        let d = w.norm.len();
        Ok(Self {
            norm: b.upload(&w.norm)?,
            mlp: upload_mlp(b, &w.mlp, wd, d)?,
            ones: b.upload(&vec![1.0; d])?,
        })
    }
}

/// The room blocks take, from the config and the layout alone.
#[derive(Clone, Copy, Debug)]
pub(super) struct BlockRoom {
    pub shape: Diffusion,
    /// Blocks in one pass.
    pub at_once: usize,
    /// Pages of each kind for the parts of blocks past their texts' pages.
    pub spare: usize,
    /// Rows of logits at a time.
    pub rows: usize,
}

impl BlockRoom {
    /// For steps of `max_batch` chunks and `max_tokens` tokens.
    pub fn new(
        shape: Diffusion,
        [max_batch, max_tokens]: [usize; 2],
        page_size: usize,
    ) -> Result<Self, ModelError> {
        let block = shape.block;
        if block == 0 || max_tokens < block {
            return Err(ModelError::Batch(format!(
                "steps of {max_tokens} tokens, and blocks of {block} that are read whole"
            )));
        }
        let at_once = (max_tokens / block).min(max_batch).max(1);
        Ok(Self {
            shape,
            at_once,
            spare: at_once * block.div_ceil(page_size),
            rows: block.min(LOGIT_ROWS),
        })
    }
}

/// A block on its way from noise to text.
#[derive(Debug)]
struct Draft {
    /// Which of the step's blocks it is.
    order: usize,
    /// The place of its first token in the text.
    at: usize,
    rng: Rng,
    greedy: bool,
    pages: Vec<u32>,
    near: Vec<u32>,
    tokens: Vec<u32>,
    /// The likeliest tokens, as the last passes had them, the newest last.
    likeliest: Vec<Vec<u32>>,
    /// Passes left.
    left: usize,
    /// Whether the last pass left something in its place.
    guessed: bool,
}

/// Scratch and state for writing blocks.
pub(super) struct Blocks<B: Backend> {
    pub room: BlockRoom,
    /// Each place's last guess: a mean of embeddings a row.
    guess: B::Buffer,
    none: B::Buffer,
    draws: B::Buffer,
    entropy: B::Buffer,
    picks: B::Indices,
    /// The first spare page of each kind.
    spare_from: [usize; 2],
}

impl<B: Backend> Blocks<B> {
    pub fn new(
        b: &B,
        room: BlockRoom,
        d: usize,
        [pages, near]: [usize; 2],
    ) -> Result<Self, ModelError> {
        let block = room.shape.block;
        Ok(Self {
            room,
            guess: b.alloc(room.at_once * block * d)?,
            none: b.upload(&vec![0.0; block * d])?,
            draws: b.alloc(room.rows)?,
            entropy: b.alloc(room.rows)?,
            picks: b.alloc_indices(2 * room.rows)?,
            spare_from: [pages, near].map(|all| all.saturating_sub(room.spare)),
        })
    }

    /// Pages for texts, of those there are.
    pub fn for_texts(&self, near: bool) -> usize {
        self.spare_from[usize::from(near)]
    }
}

/// Of the tokens with these entropies, which to keep: the surest ones, until
/// those before the last of them have more than `bound` together.
pub(crate) fn sure_enough(entropy: &[f32], bound: f32) -> Vec<bool> {
    let mut order: Vec<usize> = (0..entropy.len()).collect();
    order.sort_by(|&a, &b| entropy[a].total_cmp(&entropy[b]));
    let mut keep = vec![false; entropy.len()];
    let mut before = 0.0;
    for i in order {
        if before > bound {
            break;
        }
        keep[i] = true;
        before += entropy[i];
    }
    keep
}

impl<B: Backend> Llama<B> {
    /// One step of a model that writes blocks: reads every chunk, and puts
    /// into `out` the block that follows each one with an ask.
    pub fn step_blocks(
        &mut self,
        chunks: &[SeqChunk<'_>],
        asks: &[Option<BlockAsk>],
        out: &mut Vec<Vec<u32>>,
    ) -> Result<(), ModelError> {
        // Away while the model works with the rest of itself.
        let Some(mut blocks) = self.blocks.take() else {
            return Err(ModelError::Batch("a model that writes no blocks".into()));
        };
        let wrote = self.read_and_write(&mut blocks, chunks, asks, out);
        self.blocks = Some(blocks);
        wrote
    }

    fn read_and_write(
        &mut self,
        blocks: &mut Blocks<B>,
        chunks: &[SeqChunk<'_>],
        asks: &[Option<BlockAsk>],
        out: &mut Vec<Vec<u32>>,
    ) -> Result<(), ModelError> {
        // Text alone: what it says of the next token is not asked.
        let reads: Vec<_> = (chunks.iter())
            .map(|c| SeqChunk { outs: 0, ..*c })
            .collect();
        self.run(&reads, None)?;
        let shape = blocks.room.shape;
        let (ps, vocab) = (self.cache.page_size(), self.config.vocab_size);
        let near_texts = blocks.for_texts(true) as u32;
        let mut waiting = Vec::new();
        for (c, ask) in chunks.iter().zip(asks) {
            let Some(ask) = ask else { continue };
            let at = c.pos + c.tokens.len();
            let pages = at.div_ceil(ps);
            let near = match (&self.near, c.near) {
                (Some(_), Some(near)) => near[..pages].to_vec(),
                (Some(_), None) => c.pages[..pages].iter().map(|p| p % near_texts).collect(),
                (None, _) => Vec::new(),
            };
            let mut rng = Rng::new(Rng::new(ask.seed ^ at as u64).next_u64());
            waiting.push(Draft {
                order: waiting.len(),
                at,
                greedy: ask.greedy,
                pages: c.pages[..pages].to_vec(),
                near,
                tokens: (0..shape.block).map(|_| noise(&mut rng, vocab)).collect(),
                rng,
                likeliest: Vec::new(),
                left: shape.steps.max(1),
                guessed: false,
            });
        }
        out.clear();
        out.resize(waiting.len(), Vec::new());
        waiting.reverse();
        let mut open: Vec<Draft> = Vec::new();
        while !(open.is_empty() && waiting.is_empty()) {
            let free = blocks.room.at_once - open.len();
            open.extend((0..free).map_while(|_| waiting.pop()));
            self.pass(blocks, &mut open)?;
            let mut place = 0;
            while place < open.len() {
                if !open[place].done() {
                    place += 1;
                    continue;
                }
                let draft = open.swap_remove(place);
                let Some(tokens) = draft.likeliest.into_iter().next_back() else {
                    return Err(ModelError::Batch("a block without a pass".to_string()));
                };
                out[draft.order] = tokens;
                // The last one takes its place.
                let (last, len) = (open.len(), shape.block * self.config.hidden_size);
                if place < last {
                    let b = &self.backend;
                    b.copy_within(&mut blocks.guess, last * len, place * len, len)?;
                }
            }
        }
        Ok(())
    }

    /// Reads every open block once and lets each go on from what it says.
    fn pass(&mut self, blocks: &mut Blocks<B>, open: &mut [Draft]) -> Result<(), ModelError> {
        let shape = blocks.room.shape;
        let (block, ps) = (shape.block, self.cache.page_size());
        let (d, vocab) = (self.config.hidden_size, self.config.vocab_size);
        // The pages of its text, then spare ones.
        let spare = block.div_ceil(ps) as u32;
        let (reach, near) = (spare as usize, self.near.is_some());
        let paged = |pages: &[u32], from: usize, place: usize| -> Vec<u32> {
            let from = from as u32 + place as u32 * spare;
            pages.iter().copied().chain(from..from + spare).collect()
        };
        let pages: Vec<_> = (open.iter().enumerate())
            .map(|(place, o)| {
                debug_assert!(o.pages.len() * ps + reach * ps >= o.at + block);
                let whole = paged(&o.pages, blocks.spare_from[0], place);
                (whole, paged(&o.near, blocks.spare_from[1], place))
            })
            .collect();
        let chunks: Vec<_> = (open.iter().zip(&pages))
            .map(|(o, (pages, slid))| SeqChunk {
                tokens: &o.tokens,
                pos: o.at,
                pages: &pages[..(o.at + block).div_ceil(ps)],
                near: near.then(|| &slid[..(o.at + block).div_ceil(ps)]),
                slot: 0,
                media: None,
                prompt_len: 0,
                outs: 0,
            })
            .collect();
        let (n, attn) = self.prepare(&chunks, Reads::Block)?;
        drop(chunks);
        self.embed_rows(n, None)?;
        let b = &self.backend;
        for (place, o) in open.iter().enumerate().filter(|(_, o)| !o.guessed) {
            debug_assert!(o.likeliest.is_empty());
            b.copy(
                &blocks.none,
                0,
                &mut blocks.guess,
                place * block * d,
                block * d,
            )?;
        }
        self.condition(n, &blocks.guess)?;
        self.layers(n, &attn)?;

        let rows = blocks.room.rows;
        let mut picks = vec![0; 2 * block];
        let mut entropy = vec![0.0; block];
        for (place, o) in open.iter_mut().enumerate() {
            let warmth = shape.temperature(o.left);
            let draws: Vec<f32> = match o.greedy {
                true => vec![0.0; block],
                false => (0..block).map(|_| o.rng.next_f32()).collect(),
            };
            for from in (0..block).step_by(rows) {
                let count = rows.min(block - from);
                let first = (place * block + from) as u32;
                self.host.last_rows.clear();
                self.host.last_rows.extend(first..first + count as u32);
                let b = &self.backend;
                b.write_indices(&self.host.last_rows, n as u32, &mut self.last_rows)?;
                self.results(count)?;
                let b = &self.backend;
                b.write(&draws[from..from + count], &mut blocks.draws)?;
                b.soften(
                    &mut self.logits,
                    vocab,
                    count,
                    warmth,
                    &blocks.draws,
                    &mut blocks.picks,
                    &mut blocks.entropy,
                )?;
                if o.left > 1 {
                    let (table, mean) = (&self.weights.embed, &mut self.last_normed);
                    b.mix_table(&self.logits, table, d, count, mean)?;
                    if let Some(scale) = self.weights.embed_scale {
                        b.scale(mean, count * d, scale)?;
                    }
                    let at = first as usize * d;
                    b.copy(mean, 0, &mut blocks.guess, at, count * d)?;
                }
                b.read_indices(&blocks.picks, &mut picks[2 * from..][..2 * count])?;
                b.download(&blocks.entropy, &mut entropy[from..from + count])?;
            }
            let chosen = |which: usize| picks.chunks_exact(2).map(move |p| p[which]);
            let keep = sure_enough(&entropy, shape.entropy_bound);
            let taken = chosen(usize::from(!o.greedy)).zip(keep);
            let tokens = taken.map(|(token, keep)| {
                let other = noise(&mut o.rng, vocab);
                if keep { token } else { other }
            });
            o.tokens = tokens.collect();
            let mean = entropy.iter().sum::<f32>() / block as f32;
            o.end_pass(chosen(0).collect(), mean, &shape);
        }
        Ok(())
    }

    /// Adds to the `n` embedded rows in `x` what the model makes of its last
    /// `guess` at each, and norms them.
    fn condition(&mut self, n: usize, guess: &B::Buffer) -> Result<(), ModelError> {
        let Some(w) = &self.weights.conditioning else {
            return Err(ModelError::Config("no self-conditioning".to_string()));
        };
        let (b, c) = (&self.backend, &self.config);
        let (d, eps) = (c.hidden_size, c.rms_norm_eps);
        let ff = c.intermediate_size;
        for scratch in [&mut self.xb, &mut self.gate_up, &mut self.ffn] {
            b.store_as(scratch, Dtype::F32)?; // after a step that failed
        }
        b.rms_norm(guess, &w.norm, eps, n, &mut self.xb)?;
        w.mlp.gate_up.matmul(b, &self.xb, n, d, &mut self.gate_up)?;
        b.geglu(&self.gate_up, ff, n, &mut self.ffn)?;
        b.matmul(&w.mlp.down, &self.ffn, n, ff, &mut self.proj)?;
        b.add_in_place(&mut self.x, &self.proj, n * d)?;
        b.rms_norm(&self.x, &w.ones, eps, n, &mut self.xb)?;
        b.copy(&self.xb, 0, &mut self.x, 0, n * d)?;
        Ok(())
    }

    /// `near_pages` without the spare ones.
    pub(super) fn near_for_texts(&self) -> Option<NearLayout> {
        let layout = self.near.as_ref().map(|n| n.layout)?;
        Some(match &self.blocks {
            Some(b) => NearLayout {
                pages: b.for_texts(true),
                ..layout
            },
            None => layout,
        })
    }
}

/// A token of noise.
fn noise(rng: &mut Rng, vocab: usize) -> u32 {
    (rng.next_u64() % vocab as u64) as u32
}

impl Draft {
    /// After a pass that found these likeliest tokens, with this mean entropy.
    fn end_pass(&mut self, likeliest: Vec<u32>, entropy: f32, shape: &Diffusion) {
        let n = shape.stable;
        let same = self.likeliest.len() >= n && {
            let last = &self.likeliest[self.likeliest.len() - n..];
            last.iter().all(|before| *before == likeliest)
        };
        if self.likeliest.len() > n {
            self.likeliest.remove(0);
        }
        self.likeliest.push(likeliest);
        self.guessed = true;
        self.left -= 1;
        if same && entropy < shape.confidence {
            self.left = 0;
        }
    }

    fn done(&self) -> bool {
        self.left == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: Diffusion = Diffusion {
        block: 2,
        steps: 4,
        entropy_bound: 0.1,
        temperatures: [0.4, 0.8],
        stable: 1,
        confidence: 0.5,
    };

    #[test]
    fn the_surest_tokens_stay() {
        // 0.05, then 0.06 and 0.3 while what came before is at most 0.1...
        let entropy = [0.3, 2.0, 0.05, 0.04];
        assert_eq!(sure_enough(&entropy, 0.1), [true, false, true, true]);
        assert_eq!(sure_enough(&entropy, 0.05), [false, false, true, true]);
        // One always stays.
        assert_eq!(sure_enough(&[3.0, 2.0], 0.0), [false, true]);
    }

    fn draft() -> Draft {
        Draft {
            order: 0,
            at: 0,
            rng: Rng::new(0),
            greedy: true,
            pages: Vec::new(),
            near: Vec::new(),
            tokens: Vec::new(),
            likeliest: Vec::new(),
            left: SHAPE.steps,
            guessed: false,
        }
    }

    #[test]
    fn a_block_ends_when_it_is_sure_and_stays_the_same() {
        let mut d = draft();
        d.end_pass(vec![1, 2], 0.1, &SHAPE);
        assert!(!d.done()); // nothing before it
        d.end_pass(vec![1, 3], 0.1, &SHAPE);
        assert!(!d.done()); // another token
        d.end_pass(vec![1, 3], 0.1, &SHAPE);
        assert!(d.done());
        // Not sure: it takes every pass there is.
        let mut d = draft();
        for _ in 0..SHAPE.steps {
            assert!(!d.done());
            d.end_pass(vec![1, 2], 0.9, &SHAPE);
        }
        assert!(d.done());
        // Three in a row.
        let shape = Diffusion { stable: 2, ..SHAPE };
        let mut d = draft();
        for done in [false, false, true] {
            d.end_pass(vec![1, 2], 0.1, &shape);
            assert_eq!(d.done(), done);
        }
    }

    #[test]
    fn it_cools_down_with_every_pass() {
        let t: Vec<f32> = (1..=4).rev().map(|left| SHAPE.temperature(left)).collect();
        for (t, want) in t.iter().zip([0.8, 0.7, 0.6, 0.5]) {
            assert!((t - want).abs() < 1e-6, "{t} {want}");
        }
    }
}
