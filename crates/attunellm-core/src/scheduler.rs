//! The scheduler: which sequences run in the next step, and how many of
//! their tokens.
//!
//! Requests wait in a queue until there is room: a free place in the batch,
//! tokens left in the step's budget and KV pages for their first chunk.
//! Every step, each sequence that is generating gets its one token first;
//! prompts being read in share what is left of the budget (chunked prefill).
//! When a sequence needs a new KV page and none is free, the sequence that
//! joined last is preempted: its pages go back to the pool and it waits at the
//! front of the queue, to be computed again from its tokens when there is
//! room (recompute, as vLLM does).

use std::collections::VecDeque;

use crate::batch::{BatchLanguageModel, SeqChunk};
use crate::generate::{GenerateError, argmax};
use crate::kv::{PagePool, SeqPages};
use crate::sampling::{Rng, Sampler, SamplingParams};

/// One request for text.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    /// Chosen by the caller; events carry it back.
    pub id: usize,
    pub prompt: Vec<u32>,
    /// The most new tokens; at least 1.
    pub max_new: usize,
    /// Tokens that end the request (and are kept), such as end-of-sequence.
    pub stop: Vec<u32>,
    pub sampling: SamplingParams,
}

/// The limits the scheduler plans within.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// The most sequences in one step.
    pub max_batch: usize,
    /// The most tokens in one step.
    pub max_tokens: usize,
    pub page_size: usize,
    pub total_pages: usize,
    /// The most tokens one sequence can hold.
    pub max_context: usize,
}

impl SchedulerConfig {
    /// The model's own limits.
    pub fn for_model(model: &dyn BatchLanguageModel) -> Self {
        Self {
            max_batch: model.max_batch(),
            max_tokens: model.max_tokens(),
            page_size: model.page_size(),
            total_pages: model.total_pages(),
            max_context: model.max_context(),
        }
    }
}

/// What happened to a request in a step.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// The request has a new token.
    Token { id: usize, token: u32 },
    /// The request is done: every new token, and how often it was preempted.
    Finished {
        id: usize,
        tokens: Vec<u32>,
        preemptions: usize,
    },
}

/// A request inside the scheduler.
#[derive(Debug)]
struct Sequence {
    id: usize,
    /// The prompt, then every token generated so far.
    tokens: Vec<u32>,
    prompt_len: usize,
    max_new: usize,
    stop: Vec<u32>,
    sampling: SamplingParams,
    rng: Rng,
    /// How many of `tokens` have their keys and values in the cache.
    computed: usize,
    pages: SeqPages,
    preemptions: usize,
}

impl Sequence {
    /// Tokens still to feed to the model: 1 while generating, more while the
    /// prompt (or, after a preemption, the whole sequence) is read in.
    fn remaining(&self) -> usize {
        self.tokens.len() - self.computed
    }

    fn generated(&self) -> &[u32] {
        &self.tokens[self.prompt_len..]
    }

    fn is_finished(&self) -> bool {
        let new = self.generated();
        new.len() >= self.max_new || new.last().is_some_and(|t| self.stop.contains(t))
    }

    /// Takes the pages for `n` more tokens. All or nothing: on failure the
    /// sequence keeps only the pages it had.
    fn reserve(&mut self, n: usize, page_size: usize, pool: &mut PagePool) -> bool {
        let had = self.pages.pages().len();
        if self.pages.ensure(self.computed + n - 1, page_size, pool) {
            return true;
        }
        self.pages.truncate(had, pool);
        false
    }
}

/// Plans and runs steps for many requests.
pub struct Scheduler {
    config: SchedulerConfig,
    pool: PagePool,
    waiting: VecDeque<Sequence>,
    /// In the order they joined: the last is the first to be preempted.
    running: Vec<Sequence>,
    /// This step's plan: (index into `running`, tokens to feed).
    plan: Vec<(usize, usize)>,
    next: Vec<u32>,
    sampler: Sampler,
    events: Vec<Event>,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            pool: PagePool::new(config.total_pages),
            waiting: VecDeque::new(),
            running: Vec::with_capacity(config.max_batch),
            plan: Vec::with_capacity(config.max_batch),
            next: Vec::with_capacity(config.max_batch),
            sampler: Sampler::new(),
            events: Vec::new(),
            config,
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    /// Requests not yet started, or preempted.
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    /// Requests in the batch.
    pub fn running(&self) -> usize {
        self.running.len()
    }

    /// Nothing waiting and nothing running.
    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }

    /// Queues a request, after checking that it can ever be served.
    pub fn submit(&mut self, r: Request) -> Result<(), GenerateError> {
        let c = &self.config;
        if r.prompt.is_empty() {
            return Err(GenerateError::EmptyPrompt);
        }
        if r.max_new == 0 {
            return Err(GenerateError::Model(format!(
                "request {} asks for no new tokens",
                r.id
            )));
        }
        let longest = r.prompt.len() + r.max_new;
        if longest > c.max_context {
            return Err(GenerateError::ContextFull { max: c.max_context });
        }
        // The last new token is never fed back, so it needs no KV slot.
        if (longest - 1).div_ceil(c.page_size) > c.total_pages {
            return Err(GenerateError::Model(format!(
                "request {} needs more KV pages than the cache has",
                r.id
            )));
        }
        self.waiting.push_back(Sequence {
            id: r.id,
            prompt_len: r.prompt.len(),
            tokens: r.prompt,
            max_new: r.max_new,
            stop: r.stop,
            rng: Rng::new(r.sampling.seed),
            sampling: r.sampling,
            computed: 0,
            pages: SeqPages::new(),
            preemptions: 0,
        });
        Ok(())
    }

    /// Plans one step, runs it on `model` and applies the new tokens.
    /// Returns what happened; nothing if the scheduler is idle.
    pub fn step(&mut self, model: &mut dyn BatchLanguageModel) -> Result<&[Event], GenerateError> {
        self.events.clear();
        if self.is_idle() {
            return Ok(&self.events);
        }
        self.schedule();
        if self.plan.is_empty() {
            return Err(GenerateError::Model(
                "no request fits in the KV cache".to_string(),
            ));
        }
        self.run(model)?;
        self.apply();
        Ok(&self.events)
    }

    /// Fills `plan`: generating sequences first (one token each), then
    /// prompts being read in, then new requests, within the token budget and
    /// the KV pages, preempting the newest sequence when pages run out.
    fn schedule(&mut self) {
        let c = self.config;
        self.plan.clear();
        let decoding = self.running.iter().filter(|s| s.remaining() == 1).count();
        let mut prefill_budget = c.max_tokens.saturating_sub(decoding);
        let mut i = 0;
        while i < self.running.len() {
            let remaining = self.running[i].remaining();
            let n = if remaining == 1 {
                1
            } else {
                remaining.min(prefill_budget)
            };
            if n == 0 {
                i += 1;
                continue;
            }
            if self.running[i].reserve(n, c.page_size, &mut self.pool) {
                if remaining > 1 {
                    prefill_budget -= n;
                }
                self.plan.push((i, n));
                i += 1;
            } else {
                // Preempt the newest; if that is this one, it waits too.
                self.preempt_last();
            }
        }
        // New requests, in arrival order, while there is room.
        let mut budget = c.max_tokens - self.plan.iter().map(|p| p.1).sum::<usize>();
        while self.running.len() < c.max_batch && budget > 0 {
            let Some(mut s) = self.waiting.pop_front() else {
                break;
            };
            let n = s.remaining().min(budget);
            if !s.reserve(n, c.page_size, &mut self.pool) {
                self.waiting.push_front(s);
                break;
            }
            budget -= n;
            self.plan.push((self.running.len(), n));
            self.running.push(s);
        }
    }

    /// Moves the newest running sequence back to the front of the queue and
    /// frees its pages. It will be computed again from its tokens.
    fn preempt_last(&mut self) {
        if let Some(mut s) = self.running.pop() {
            s.pages.release(&mut self.pool);
            s.computed = 0;
            s.preemptions += 1;
            self.waiting.push_front(s);
        }
    }

    /// Runs the planned chunks and leaves one token per chunk in `next`.
    /// The logits come back only if a request that finishes its chunk
    /// samples.
    fn run(&mut self, model: &mut dyn BatchLanguageModel) -> Result<(), GenerateError> {
        let running = &self.running;
        let chunks: Vec<SeqChunk<'_>> = self
            .plan
            .iter()
            .map(|&(i, n)| {
                let s = &running[i];
                SeqChunk {
                    tokens: &s.tokens[s.computed..s.computed + n],
                    pos: s.computed,
                    pages: s.pages.pages(),
                }
            })
            .collect();
        let samples = self.plan.iter().any(|&(i, n)| {
            let s = &running[i];
            n == s.remaining() && !s.sampling.is_greedy()
        });
        self.next.clear();
        if !samples {
            self.next.extend_from_slice(model.step(&chunks)?);
            return Ok(());
        }
        let logits = model.step_logits(&chunks)?;
        let vocab = logits.len() / self.plan.len();
        for (row, &(i, n)) in logits.chunks_exact(vocab).zip(&self.plan) {
            let s = &mut self.running[i];
            let token = if n < s.remaining() {
                0 // the chunk stops inside the prompt: no token is wanted
            } else if s.sampling.is_greedy() {
                argmax(row)
            } else {
                self.sampler.sample(row, &s.sampling, &s.tokens, &mut s.rng)
            };
            self.next.push(token);
        }
        Ok(())
    }

    /// Advances every planned sequence, appends the new tokens, and retires
    /// the finished ones, giving their pages back.
    fn apply(&mut self) {
        for (&(i, n), &token) in self.plan.iter().zip(&self.next) {
            let s = &mut self.running[i];
            s.computed += n;
            if s.computed == s.tokens.len() {
                s.tokens.push(token);
                self.events.push(Event::Token { id: s.id, token });
            }
        }
        let mut i = 0;
        while i < self.running.len() {
            if self.running[i].is_finished() {
                let mut s = self.running.remove(i);
                s.pages.release(&mut self.pool);
                self.events.push(Event::Finished {
                    id: s.id,
                    tokens: s.generated().to_vec(),
                    preemptions: s.preemptions,
                });
            } else {
                i += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::tests::Counter;

    fn request(id: usize, prompt: Vec<u32>, max_new: usize) -> Request {
        Request {
            id,
            prompt,
            max_new,
            stop: Vec::new(),
            sampling: SamplingParams::default(),
        }
    }

    /// Runs until idle; returns each request's tokens and preemption count, by id.
    fn run_all(s: &mut Scheduler, m: &mut Counter, n: usize) -> Vec<(Vec<u32>, usize)> {
        let mut out = vec![(Vec::new(), 0); n];
        while !s.is_idle() {
            for e in s.step(m).unwrap() {
                if let Event::Finished {
                    id,
                    tokens,
                    preemptions,
                } = e
                {
                    out[*id] = (tokens.clone(), *preemptions);
                }
            }
        }
        out
    }

    #[test]
    fn a_request_that_can_never_fit_is_refused() {
        let m = Counter::new(4, 2); // 2 pages of 4 tokens
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        assert_eq!(
            s.submit(request(0, vec![], 1)),
            Err(GenerateError::EmptyPrompt)
        );
        assert!(s.submit(request(0, vec![1], 0)).is_err());
        assert!(s.submit(request(0, vec![1; 6], 3)).is_ok()); // 8 positions fed
        assert!(s.submit(request(1, vec![1; 6], 4)).is_err()); // 9 do not fit
        assert_eq!(s.waiting(), 1);
    }

    #[test]
    fn generating_sequences_go_first_and_prompts_share_the_rest() {
        // Budget 8 tokens. Request 0 is generating; request 1 arrives with a
        // 20-token prompt and gets the other 7 tokens of each step.
        let mut m = Counter::new(4, 32);
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        s.submit(request(0, vec![5], 10)).unwrap();
        s.step(&mut m).unwrap();
        s.submit(request(1, (0..20).collect(), 2)).unwrap();
        let first = s.step(&mut m).unwrap().to_vec();
        assert_eq!(first, vec![Event::Token { id: 0, token: 7 }]);
        assert_eq!(m.biggest_step, 8);
        s.step(&mut m).unwrap(); // 7 more prompt tokens: 14 of 20
        let third = s.step(&mut m).unwrap().to_vec(); // the last 6, then a token
        assert!(third.contains(&Event::Token { id: 1, token: 20 }));
    }

    #[test]
    fn running_out_of_pages_preempts_the_newest_and_it_is_recomputed() {
        // 3 pages of 4 tokens; each request needs 2 (1 prompt + 5 new tokens).
        // Both start on 1 page each; when both cross into a second page only
        // one fits, so the newer is preempted, then runs again from the start.
        let mut m = Counter::new(4, 3);
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        s.submit(request(0, vec![10], 6)).unwrap();
        s.submit(request(1, vec![50], 6)).unwrap();
        let out = run_all(&mut s, &mut m, 2);
        assert_eq!(out[0], (vec![11, 12, 13, 14, 15, 16], 0));
        assert_eq!(out[1].0, vec![51, 52, 53, 54, 55, 56]);
        assert_eq!(out[1].1, 1);
    }

    #[test]
    fn pages_go_back_to_the_pool_when_requests_finish() {
        let mut m = Counter::new(2, 4);
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        for id in 0..6 {
            s.submit(request(id, vec![id as u32; 3], 5)).unwrap();
        }
        let out = run_all(&mut s, &mut m, 6);
        assert!(out.iter().all(|(t, _)| t.len() == 5));
        assert_eq!(s.pool.free_pages(), 4);
    }

    #[test]
    fn a_sampled_request_gets_its_token_from_the_logits() {
        // Counter's logits give the greedy token 100 and every other 0, so
        // sampling at 0.7 still picks it; the path through step_logits is used.
        let mut m = Counter::new(2, 8);
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        let mut r = request(0, vec![3], 3);
        r.sampling = SamplingParams {
            temperature: 0.7,
            top_k: 5,
            seed: 11,
            ..SamplingParams::default()
        };
        s.submit(r).unwrap();
        s.submit(request(1, vec![40, 41], 2)).unwrap();
        let out = run_all(&mut s, &mut m, 2);
        assert_eq!(out[0].0, vec![4, 5, 6]);
        assert_eq!(out[1].0, vec![42, 43]);
    }
}
