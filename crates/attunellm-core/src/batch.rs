//! Many sequences at once: the `BatchLanguageModel` port and the
//! continuous-batching `generate_batch` use case.
//!
//! Each step feeds one token for every sequence in the batch (its next prompt
//! token, or the token it generated last) and returns each sequence's greedy
//! next token. A sequence leaves the batch as soon as it finishes and gives
//! its KV pages back, and a waiting one takes its place in the next step.

use std::collections::VecDeque;

use crate::generate::GenerateError;
use crate::kv::{PagePool, SeqPages};

/// One sequence's part in a step.
#[derive(Clone, Copy, Debug)]
pub struct SeqStep<'a> {
    pub token: u32,
    /// The token's position in its sequence.
    pub pos: usize,
    /// The sequence's KV pages; they must cover `pos`.
    pub pages: &'a [u32],
}

/// A model that runs many sequences per step over a paged KV cache.
pub trait BatchLanguageModel {
    fn vocab_size(&self) -> usize;

    /// Tokens per KV page.
    fn page_size(&self) -> usize;

    /// KV pages in the whole cache.
    fn total_pages(&self) -> usize;

    /// The most sequences in one step.
    fn max_batch(&self) -> usize;

    /// The most tokens one sequence can hold.
    fn max_context(&self) -> usize;

    /// Feeds each sequence's token and returns each one's greedy next token,
    /// in the same order.
    fn step(&mut self, batch: &[SeqStep<'_>]) -> Result<&[u32], GenerateError>;
}

/// One request in flight.
struct Active {
    index: usize,
    fed: usize,
    last: u32,
    out: Vec<u32>,
    pages: SeqPages,
}

/// Greedy generation for every prompt, many at a time (continuous batching).
/// Returns each prompt's new tokens, in the order of `prompts`.
pub fn generate_batch(
    model: &mut dyn BatchLanguageModel,
    prompts: &[Vec<u32>],
    max_new: usize,
    stop: &[u32],
) -> Result<Vec<Vec<u32>>, GenerateError> {
    let max = model.max_context();
    for p in prompts {
        if p.is_empty() {
            return Err(GenerateError::EmptyPrompt);
        }
        if p.len() + max_new > max {
            return Err(GenerateError::ContextFull { max });
        }
    }
    let mut results = vec![Vec::new(); prompts.len()];
    if max_new == 0 {
        return Ok(results);
    }
    let page_size = model.page_size();
    let mut pool = PagePool::new(model.total_pages());
    let mut waiting: VecDeque<usize> = (0..prompts.len()).collect();
    let mut active: Vec<Active> = Vec::with_capacity(model.max_batch());
    let mut next = Vec::with_capacity(model.max_batch());
    loop {
        while active.len() < model.max_batch() {
            let Some(index) = waiting.pop_front() else {
                break;
            };
            active.push(Active {
                index,
                fed: 0,
                last: 0,
                out: Vec::with_capacity(max_new),
                pages: SeqPages::new(),
            });
        }
        if active.is_empty() {
            return Ok(results);
        }
        for a in &mut active {
            if !a.pages.ensure(a.fed, page_size, &mut pool) {
                return Err(GenerateError::Model(
                    "the KV cache has no free page left".to_string(),
                ));
            }
        }
        let steps: Vec<SeqStep<'_>> = active
            .iter()
            .map(|a| {
                let prompt = &prompts[a.index];
                SeqStep {
                    token: if a.fed < prompt.len() {
                        prompt[a.fed]
                    } else {
                        a.last
                    },
                    pos: a.fed,
                    pages: a.pages.pages(),
                }
            })
            .collect();
        next.clear();
        next.extend_from_slice(model.step(&steps)?);
        drop(steps);
        for (a, &token) in active.iter_mut().zip(&next) {
            a.fed += 1;
            if a.fed >= prompts[a.index].len() {
                a.out.push(token);
                a.last = token;
            }
        }
        // Retire every finished sequence and give its pages back.
        let mut i = 0;
        while i < active.len() {
            let a = &active[i];
            let done = a.out.len() == max_new || a.out.last().is_some_and(|t| stop.contains(t));
            if done {
                let mut a = active.swap_remove(i);
                a.pages.release(&mut pool);
                results[a.index] = a.out;
            } else {
                i += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fake batched model: after token t it always predicts (t + 1) mod
    /// vocab, and it checks that every sequence's pages cover its position.
    struct Counter {
        vocab: usize,
        max_batch: usize,
        pages: usize,
        biggest_batch: usize,
        out: Vec<u32>,
    }

    impl Counter {
        fn new(max_batch: usize, pages: usize) -> Self {
            Self {
                vocab: 100,
                max_batch,
                pages,
                biggest_batch: 0,
                out: Vec::new(),
            }
        }
    }

    impl BatchLanguageModel for Counter {
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn page_size(&self) -> usize {
            4
        }
        fn total_pages(&self) -> usize {
            self.pages
        }
        fn max_batch(&self) -> usize {
            self.max_batch
        }
        fn max_context(&self) -> usize {
            64
        }
        fn step(&mut self, batch: &[SeqStep<'_>]) -> Result<&[u32], GenerateError> {
            assert!(batch.len() <= self.max_batch, "batch too large");
            self.biggest_batch = self.biggest_batch.max(batch.len());
            self.out.clear();
            for s in batch {
                assert!(
                    s.pages.len() > s.pos / 4,
                    "pages do not cover position {}",
                    s.pos
                );
                self.out.push((s.token + 1) % self.vocab as u32);
            }
            Ok(&self.out)
        }
    }

    #[test]
    fn each_prompt_gets_its_own_continuation() {
        let mut m = Counter::new(8, 16);
        let out =
            generate_batch(&mut m, &[vec![3, 4], vec![10], vec![50, 51, 52]], 3, &[]).unwrap();
        assert_eq!(out, vec![vec![5, 6, 7], vec![11, 12, 13], vec![53, 54, 55]]);
    }

    #[test]
    fn waiting_prompts_take_the_place_of_finished_ones() {
        let mut m = Counter::new(2, 16);
        let prompts: Vec<Vec<u32>> = (0..5).map(|i| vec![i * 10]).collect();
        let out = generate_batch(&mut m, &prompts, 2, &[]).unwrap();
        assert_eq!(out[4], vec![41, 42]);
        assert_eq!(m.biggest_batch, 2);
    }

    #[test]
    fn a_stop_token_ends_one_sequence_and_keeps_the_token() {
        let mut m = Counter::new(8, 16);
        let out = generate_batch(&mut m, &[vec![7], vec![20]], 4, &[9]).unwrap();
        assert_eq!(out, vec![vec![8, 9], vec![21, 22, 23, 24]]);
    }

    #[test]
    fn pages_are_shared_as_sequences_come_and_go() {
        // 2 pages of 4 tokens: each sequence (2 prompt + 4 new tokens) needs
        // both, so they can only run one after another, each reusing the
        // pages the previous one gave back.
        let mut m = Counter::new(1, 2);
        let prompts = vec![vec![1, 2], vec![3, 4], vec![5, 6]];
        assert!(generate_batch(&mut m, &prompts, 4, &[]).is_ok());
    }

    #[test]
    fn running_out_of_pages_is_an_error() {
        let mut m = Counter::new(4, 1);
        let r = generate_batch(&mut m, &[vec![1], vec![2]], 2, &[]);
        assert!(matches!(r, Err(GenerateError::Model(_))));
    }

    #[test]
    fn bad_prompts_are_refused_before_any_step() {
        let mut m = Counter::new(4, 16);
        assert_eq!(
            generate_batch(&mut m, &[vec![1], vec![]], 2, &[]),
            Err(GenerateError::EmptyPrompt)
        );
        assert_eq!(
            generate_batch(&mut m, &[vec![1; 60]], 8, &[]),
            Err(GenerateError::ContextFull { max: 64 })
        );
        assert_eq!(m.biggest_batch, 0);
    }
}
