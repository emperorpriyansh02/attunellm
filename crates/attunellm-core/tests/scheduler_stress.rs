//! The scheduler and the prefix cache checked as vLLM's and SGLang's tests
//! check theirs (vLLM tests/v1/core: test_scheduler.py, test_prefix_caching.py,
//! test_priority_scheduler_random.py; SGLang's radix cache tests; both
//! Apache-2.0): every step within the limits, prefix hits and LRU eviction,
//! preemption, aborts, no page leaked, and random stress in which every
//! answer must be the one the request gets alone.
//!
//! The model here keeps the tokens it is fed in the pages the scheduler names
//! and reads each sequence back through its page table to pick the next
//! token, so a page shared by mistake, evicted while in use or overwritten
//! changes the answer.

use attunellm_core::{
    BatchLanguageModel, Event, GenerateError, LPM_WINDOW, PageMove, Policy, Request,
    SamplingParams, Scheduler, SchedulerConfig, SeqChunk,
};

const VOCAB: usize = 1000;
const PAGE: usize = 4;

/// FNV-1a over a sequence: the next token is a function of all of it.
fn digest(tokens: impl IntoIterator<Item = u32>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for t in tokens {
        h ^= t as u64 + 1;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// The token a correct model gives after `tokens`.
fn oracle(tokens: &[u32]) -> u32 {
    (digest(tokens.iter().copied()) % VOCAB as u64) as u32
}

/// A model whose KV cache is real: what it reads back is what it was given.
struct PageModel {
    max_batch: usize,
    max_tokens: usize,
    pages: usize,
    max_context: usize,
    recurrent: bool,
    /// Whether it copies pages, so that a sequence may start inside one.
    copies: bool,
    /// Each page's tokens, as written.
    store: Vec<[Option<u32>; PAGE]>,
    /// The same of the pages in the host's memory.
    host: Vec<[Option<u32>; PAGE]>,
    /// Places for snapshots, after the slots of running sequences.
    places: usize,
    /// A recurrent model's state per slot: (length, digest so far).
    slots: Vec<Option<(usize, u64)>>,
    out: Vec<u32>,
    logits: Vec<f32>,
    steps: usize,
    /// Every check a step failed, in words.
    faults: Vec<String>,
}

impl PageModel {
    fn new(max_batch: usize, max_tokens: usize, pages: usize, max_context: usize) -> Self {
        Self {
            max_batch,
            max_tokens,
            pages,
            max_context,
            recurrent: false,
            copies: false,
            store: vec![[None; PAGE]; pages],
            host: Vec::new(),
            places: 0,
            slots: vec![None; max_batch],
            out: Vec::new(),
            logits: Vec::new(),
            steps: 0,
            faults: Vec::new(),
        }
    }

    fn run(&mut self, chunks: &[SeqChunk<'_>]) {
        self.steps += 1;
        let tokens: usize = chunks.iter().map(|c| c.tokens.len()).sum();
        if chunks.is_empty() || chunks.len() > self.max_batch || tokens > self.max_tokens {
            self.faults.push(format!(
                "step {}: {} chunks, {tokens} tokens (limits {}, {})",
                self.steps,
                chunks.len(),
                self.max_batch,
                self.max_tokens
            ));
        }
        // Pages written this step: no two chunks may write one page.
        let mut written: Vec<Option<usize>> = vec![None; self.pages];
        let mut slot_seen = vec![false; self.max_batch];
        for (k, c) in chunks.iter().enumerate() {
            let end = c.pos + c.tokens.len();
            if c.tokens.is_empty() || end > self.max_context || c.pages.len() * PAGE < end {
                self.faults.push(format!(
                    "step {}: chunk at {} of {} tokens on {} pages",
                    self.steps,
                    c.pos,
                    c.tokens.len(),
                    c.pages.len()
                ));
                continue;
            }
            if c.slot >= self.max_batch || std::mem::replace(&mut slot_seen[c.slot], true) {
                self.faults.push(format!(
                    "step {}: slot {} twice or out of range",
                    self.steps, c.slot
                ));
            }
            for (i, &t) in c.tokens.iter().enumerate() {
                let p = c.pos + i;
                let page = c.pages[p / PAGE] as usize;
                match written[page] {
                    Some(other) if other != k => self.faults.push(format!(
                        "step {}: page {page} written by chunks {other} and {k}",
                        self.steps
                    )),
                    _ => written[page] = Some(k),
                }
                self.store[page][p % PAGE] = Some(t);
            }
        }
        self.out.clear();
        for c in chunks {
            let end = c.pos + c.tokens.len();
            let next = if self.recurrent {
                // The state carries the sequence: a chunk not at 0 must
                // continue exactly where its slot stopped.
                let start = if c.pos == 0 {
                    Some((0, digest([])))
                } else {
                    self.slots[c.slot]
                };
                match start {
                    Some((len, seen))
                        if len == c.pos
                            && seen == digest(self.read(c.pages, len).iter().copied()) =>
                    {
                        // Recompute the digest from the pages, as the state
                        // would hold it; a wrong slot or a skipped chunk differs.
                        let seq = self.read(c.pages, end);
                        self.slots[c.slot] = Some((end, digest(seq.iter().copied())));
                        oracle(&seq)
                    }
                    other => {
                        self.faults.push(format!(
                            "step {}: slot {} at {:?}, chunk at {}",
                            self.steps,
                            c.slot,
                            other.map(|s| s.0),
                            c.pos
                        ));
                        0
                    }
                }
            } else {
                oracle(&self.read(c.pages, end))
            };
            self.out.push(next);
        }
    }

    /// Positions 0..len through the page table; a never-written slot reads
    /// as a token no request uses.
    fn read(&self, pages: &[u32], len: usize) -> Vec<u32> {
        (0..len)
            .map(|p| self.store[pages[p / PAGE] as usize][p % PAGE].unwrap_or(u32::MAX))
            .collect()
    }
}

impl BatchLanguageModel for PageModel {
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn page_size(&self) -> usize {
        PAGE
    }
    fn total_pages(&self) -> usize {
        self.pages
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
    fn recurrent(&self) -> bool {
        self.recurrent
    }
    fn copies_pages(&self) -> bool {
        self.copies
    }
    fn copy_pages(&mut self, pairs: &[(u32, u32)]) -> Result<(), GenerateError> {
        for &(from, to) in pairs {
            self.store[to as usize] = self.store[from as usize];
        }
        Ok(())
    }
    fn state_places(&self) -> usize {
        self.places
    }
    fn copy_states(&mut self, pairs: &[(usize, usize)]) -> Result<(), GenerateError> {
        for &(from, to) in pairs {
            self.slots[to] = self.slots[from];
        }
        Ok(())
    }
    fn host_pages(&self) -> usize {
        self.host.len()
    }
    fn move_pages(&mut self, moves: &[PageMove]) -> Result<(), GenerateError> {
        for &m in moves {
            match m {
                PageMove::ToHost { page, host } => {
                    self.host[host as usize] = self.store[page as usize];
                }
                PageMove::ToDevice { host, page } => {
                    self.store[page as usize] = self.host[host as usize];
                }
            }
        }
        Ok(())
    }
    fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], GenerateError> {
        self.run(chunks);
        Ok(&self.out)
    }
    fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], GenerateError> {
        self.run(chunks);
        // Scores from the correct next token: it leads, the rest spread out,
        // so sampling has real choices that depend on the sequence alone.
        self.logits.clear();
        for &t in &self.out {
            let mut state = (t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) + 1;
            for j in 0..VOCAB {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let noise = (state >> 40) as f32 / (1u64 << 24) as f32;
                self.logits
                    .push(if j as u32 == t { 4.0 } else { noise * 3.0 });
            }
        }
        Ok(&self.logits)
    }
}

/// A splitmix64 generator for the stress cases.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next() % (hi - lo + 1) as u64) as usize
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

fn greedy(id: usize, prompt: Vec<u32>, max_new: usize) -> Request {
    Request {
        id,
        prompt,
        max_new,
        stop: Vec::new(),
        sampling: SamplingParams::default(),
        media: None,
    }
}

/// What a run gave each request: its tokens, preemptions and cached prompt
/// tokens, or None if it never finished (aborted).
type Outcome = Vec<Option<(Vec<u32>, usize, usize)>>;

/// Steps until idle, aborting each `(id, step)` in `aborts` at that step.
/// Fails the test after `limit` steps: something never finishes.
fn run(
    s: &mut Scheduler,
    m: &mut PageModel,
    n: usize,
    aborts: &[(usize, usize)],
    limit: usize,
) -> Outcome {
    let mut out = vec![None; n];
    let mut step = 0;
    while !s.is_idle() {
        for &(id, at) in aborts {
            if at == step {
                s.abort(id);
            }
        }
        for e in s.step(m).unwrap() {
            if let Event::Finished {
                id,
                tokens,
                preemptions,
                cached_tokens,
            } = e
            {
                assert!(out[*id].is_none(), "request {id} finished twice");
                out[*id] = Some((tokens.clone(), *preemptions, *cached_tokens));
            }
        }
        step += 1;
        assert!(step <= limit, "not idle after {limit} steps");
    }
    assert!(
        m.faults.is_empty(),
        "the model saw:\n{}",
        m.faults.join("\n")
    );
    out
}

fn config(m: &PageModel, prefix_cache: bool, policy: Policy) -> SchedulerConfig {
    let mut c = SchedulerConfig::for_model(m);
    if let Some(states) = &mut c.states {
        states.min_tokens = PAGE; // as often as can be
    }
    SchedulerConfig {
        prefix_cache,
        policy,
        // Sequences join with no room to grow, and are preempted.
        room_to_grow: 0,
        ..c
    }
}

/// The tokens a request gets on a model and scheduler of its own, with
/// room for it alone.
fn alone(r: &Request, max_context: usize) -> Vec<u32> {
    let mut m = PageModel::new(1, 16, max_context.div_ceil(PAGE), max_context);
    let mut s = Scheduler::new(config(&m, false, Policy::Fcfs));
    s.submit(Request { id: 0, ..r.clone() }).unwrap();
    run(&mut s, &mut m, 1, &[], 10_000)[0].clone().unwrap().0
}

/// After a run every page must be back (free, or cached and unused), and
/// a request as long as the context still reads its own pages.
fn every_page_comes_back(s: &mut Scheduler, m: &mut PageModel) {
    assert_eq!(s.free_pages(), m.pages, "pages leaked");
    let prompt: Vec<u32> = (0..m.max_context as u32 - 1).map(|t| t % 997).collect();
    s.submit(greedy(0, prompt.clone(), 1)).unwrap();
    let got = run(s, m, 1, &[], 10_000)[0].clone().unwrap().0;
    assert_eq!(
        got,
        vec![oracle(&prompt)],
        "the last request read wrong pages"
    );
    assert_eq!(s.free_pages(), m.pages, "pages leaked");
}

// ---------------------------------------------------------------- targeted

#[test]
fn every_answer_is_the_models_own_through_chunks_and_batches() {
    // vLLM test_scheduler's basics: prompts longer than a step's budget are
    // read in chunks, many sequences share a step, each greedy answer is the
    // one the model gives the sequence.
    let mut m = PageModel::new(4, 10, 64, 64);
    let mut s = Scheduler::new(config(&m, false, Policy::Fcfs));
    let prompts: Vec<Vec<u32>> = (0..9)
        .map(|i| {
            (0..3 + 5 * i as u32)
                .map(|t| (t * 7 + i as u32) % 500)
                .collect()
        })
        .collect();
    for (id, p) in prompts.iter().enumerate() {
        s.submit(greedy(id, p.clone(), 6)).unwrap();
    }
    let out = run(&mut s, &mut m, 9, &[], 1000);
    for (id, p) in prompts.iter().enumerate() {
        let mut seq = p.clone();
        for _ in 0..6 {
            seq.push(oracle(&seq));
        }
        assert_eq!(out[id].as_ref().unwrap().0, seq[p.len()..], "request {id}");
    }
    every_page_comes_back(&mut s, &mut m);
}

#[test]
fn a_repeated_prompt_finds_its_full_pages_and_computes_the_rest() {
    // vLLM test_prefix_caching: the second request with the same 11-token
    // prompt finds its 2 full pages (8 tokens), and with page copies all but
    // the last token (10); the third, which shares only the first page,
    // finds 4.
    for (copies, cached) in [(false, 8), (true, 10)] {
        let mut m = PageModel::new(2, 16, 32, 64);
        m.copies = copies;
        let mut s = Scheduler::new(config(&m, true, Policy::Fcfs));
        let prompt: Vec<u32> = (100..111).collect();
        s.submit(greedy(0, prompt.clone(), 3)).unwrap();
        let first = run(&mut s, &mut m, 1, &[], 100)[0].clone().unwrap();
        s.submit(greedy(0, prompt.clone(), 3)).unwrap();
        let second = run(&mut s, &mut m, 1, &[], 100)[0].clone().unwrap();
        assert_eq!(first.2, 0);
        assert_eq!(second.2, cached);
        assert_eq!(first.0, second.0, "a cached prefix changed the answer");
        let mut other = prompt[..4].to_vec();
        other.extend([900, 901, 902, 903, 904]);
        s.submit(greedy(0, other.clone(), 2)).unwrap();
        let third = run(&mut s, &mut m, 1, &[], 100)[0].clone().unwrap();
        assert_eq!(third.2, 4);
        assert_eq!(third.0, alone(&greedy(0, other, 2), 64));
        every_page_comes_back(&mut s, &mut m);
    }
}

#[test]
fn a_prompt_of_whole_pages_still_computes_its_last_token() {
    // A prompt exactly 2 pages long, seen before: its last token must be fed
    // to give the first new one, so at most the first page comes from the
    // cache (vLLM keeps the last token out of a hit the same way).
    let mut m = PageModel::new(2, 16, 32, 64);
    let mut s = Scheduler::new(config(&m, true, Policy::Fcfs));
    let prompt: Vec<u32> = (200..208).collect();
    for id in 0..2 {
        s.submit(greedy(id, prompt.clone(), 2)).unwrap();
    }
    let out = run(&mut s, &mut m, 2, &[], 100);
    assert_eq!(out[0].as_ref().unwrap().0, out[1].as_ref().unwrap().0);
    s.submit(greedy(0, prompt.clone(), 2)).unwrap();
    let again = run(&mut s, &mut m, 1, &[], 100)[0].clone().unwrap();
    assert!(
        again.2 < prompt.len(),
        "{} cached of {}",
        again.2,
        prompt.len()
    );
    assert_eq!(again.0, alone(&greedy(0, prompt, 2), 64));
}

#[test]
fn the_least_recently_used_prefix_is_evicted_first() {
    // SGLang's radix cache eviction: 6 pages. A, then B, each leave 2 pages
    // cached; A is used again; C needs 4 pages, so 2 cached pages must go:
    // B's (least recently used), not A's.
    let mut m = PageModel::new(1, 16, 6, 24);
    let mut s = Scheduler::new(config(&m, true, Policy::Fcfs));
    let a: Vec<u32> = (10..19).collect(); // 9 tokens: 2 full pages + 1
    let b: Vec<u32> = (30..39).collect();
    let c: Vec<u32> = (50..63).collect(); // 13 tokens + 2 new: 4 pages
    for (p, n) in [(&a, 1), (&b, 1), (&a, 1), (&c, 2)] {
        s.submit(greedy(0, p.clone(), n)).unwrap();
        run(&mut s, &mut m, 1, &[], 100);
    }
    s.submit(greedy(0, a.clone(), 1)).unwrap();
    let a_again = run(&mut s, &mut m, 1, &[], 100)[0].clone().unwrap();
    s.submit(greedy(0, b.clone(), 1)).unwrap();
    let b_again = run(&mut s, &mut m, 1, &[], 100)[0].clone().unwrap();
    assert_eq!(a_again.2, 8, "A, used most recently before C, stays cached");
    assert_eq!(b_again.2, 0, "B was the least recently used");
    assert!(s.cache_stats().evictions >= 2);
    assert_eq!(a_again.0, alone(&greedy(0, a, 1), 24));
    assert_eq!(b_again.0, alone(&greedy(0, b, 1), 24));
}

#[test]
fn an_evicted_prefix_comes_back_from_the_hosts_memory() {
    // 6 pages, and 8 more on the host. A leaves 2 full pages, which go there
    // when B needs all 6. A takes its 8 tokens back from the host, then B
    // its 20 that are still there, and A again.
    let mut m = PageModel::new(1, 16, 6, 24);
    m.host = vec![[None; PAGE]; 8];
    let mut s = Scheduler::new(config(&m, true, Policy::Fcfs));
    let a: Vec<u32> = (10..19).collect();
    let b: Vec<u32> = (30..51).collect();
    for (k, (p, cached)) in [(&a, 0), (&b, 0), (&a, 8), (&b, 20), (&a, 8)]
        .into_iter()
        .enumerate()
    {
        s.submit(greedy(0, p.clone(), 2)).unwrap();
        let got = run(&mut s, &mut m, 1, &[], 100)[0].clone().unwrap();
        assert_eq!(got.0, alone(&greedy(0, p.clone(), 2), 24), "request {k}");
        assert_eq!(got.2, cached, "request {k}");
    }
    assert!(s.cache_stats().host_hit_tokens >= 16);
    every_page_comes_back(&mut s, &mut m);
}

#[test]
fn pages_in_use_are_never_evicted() {
    // Two long requests run at once and hold cached pages; a third whose
    // prompt matches neither needs room: it must wait or preempt, never take
    // a page a running sequence still reads.
    let mut m = PageModel::new(3, 12, 12, 40);
    let mut s = Scheduler::new(config(&m, true, Policy::Fcfs));
    let shared: Vec<u32> = (1..13).collect();
    let mut p1 = shared.clone();
    p1.push(500);
    let mut p2 = shared.clone();
    p2.push(600);
    let p3: Vec<u32> = (700..713).collect();
    let reqs = [greedy(0, p1, 8), greedy(1, p2, 8), greedy(2, p3, 8)];
    for r in &reqs {
        s.submit(r.clone()).unwrap();
    }
    let out = run(&mut s, &mut m, 3, &[], 1000);
    for (i, r) in reqs.iter().enumerate() {
        assert_eq!(out[i].as_ref().unwrap().0, alone(r, 40), "request {i}");
    }
    every_page_comes_back(&mut s, &mut m);
}

#[test]
fn a_recurrent_model_never_starts_after_cached_pages() {
    // Its state is not in the pages, so a repeated prompt must be read again
    // from position 0, here through the config every caller starts from.
    let mut m = PageModel::new(1, 16, 32, 64);
    m.recurrent = true;
    let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
    let prompt: Vec<u32> = (100..111).collect();
    for _ in 0..2 {
        s.submit(greedy(0, prompt.clone(), 3)).unwrap();
        let got = run(&mut s, &mut m, 1, &[], 100)[0].clone().unwrap();
        assert_eq!(got.0, alone(&greedy(0, prompt.clone(), 3), 64));
        assert_eq!(got.2, 0);
    }
}

#[test]
fn first_come_first_served_finishes_in_order_on_one_slot() {
    let mut m = PageModel::new(1, 8, 32, 64);
    let mut s = Scheduler::new(config(&m, false, Policy::Fcfs));
    for id in 0..5 {
        s.submit(greedy(id, vec![id as u32 + 1; 3], 2)).unwrap();
    }
    let mut order = Vec::new();
    while !s.is_idle() {
        for e in s.step(&mut m).unwrap() {
            if let Event::Finished { id, .. } = e {
                order.push(*id);
            }
        }
    }
    assert_eq!(order, [0, 1, 2, 3, 4]);
}

#[test]
fn an_abort_at_any_step_gives_every_page_back() {
    // vLLM's abort tests: aborting while waiting, mid-prompt, mid-decode or
    // just after finishing never leaks a page and never disturbs the others.
    for at in 0..12 {
        let mut m = PageModel::new(2, 6, 16, 64);
        let mut s = Scheduler::new(config(&m, true, Policy::Fcfs));
        let reqs: Vec<Request> = (0..4)
            .map(|id| greedy(id, (0..9).map(|t| t + 20 * id as u32).collect(), 5))
            .collect();
        for r in &reqs {
            s.submit(r.clone()).unwrap();
        }
        let out = run(&mut s, &mut m, 4, &[(1, at), (3, at / 2)], 1000);
        for id in [0, 2] {
            assert_eq!(
                out[id].as_ref().unwrap().0,
                alone(&reqs[id], 64),
                "abort at {at}"
            );
        }
        every_page_comes_back(&mut s, &mut m);
    }
}

#[test]
fn a_request_with_no_shared_prefix_is_not_starved_by_longest_prefix_first() {
    // One slot, and a request with nothing cached at the head of a queue of
    // requests that all share a cached prefix. Always taking the longest
    // match would leave it to the very end (for ever, if more keep coming);
    // it goes after LPM_WINDOW others at most. SGLang bounds the same wait
    // by admitting a long queue in fixed batches (bounded_lpm.py).
    let n = LPM_WINDOW + 40;
    let mut m = PageModel::new(1, 16, 64, 64);
    let mut s = Scheduler::new(config(&m, true, Policy::LongestPrefix));
    let shared: Vec<u32> = (1..9).collect();
    s.submit(greedy(0, shared.clone(), 1)).unwrap(); // caches the prefix
    run(&mut s, &mut m, 1, &[], 100);
    s.submit(greedy(0, vec![999, 998, 997], 1)).unwrap();
    for id in 1..n {
        let mut p = shared.clone();
        p.push(id as u32);
        s.submit(greedy(id, p, 1)).unwrap();
    }
    let mut finished = Vec::new();
    while !s.is_idle() {
        for e in s.step(&mut m).unwrap() {
            if let Event::Finished { id, .. } = e {
                finished.push(*id);
            }
        }
    }
    let at = finished.iter().position(|&id| id == 0).unwrap();
    assert_eq!(at, LPM_WINDOW, "requests that went before it");
}

// ---------------------------------------------------------------- random stress

/// vLLM's test_priority_scheduler_random, for AttuneLLM: random pools,
/// batches, budgets, prompts that share prefixes, greedy and sampled
/// requests, stop tokens, aborts, both policies, the cache on and off, and a
/// recurrent model. Every request that finishes gets exactly the tokens it
/// gets alone; every step stays within the limits; no page leaks.
#[test]
fn random_traffic_gives_every_request_its_own_answer() {
    let mut rng = Rng(31);
    let mut preempted = 0;
    let mut hits = 0;
    let mut aborted = 0;
    let (mut from_host, mut from_state) = (0, 0);
    for case in 0..300 {
        let max_context = 48;
        let pages = rng.range(max_context / PAGE, 40);
        let max_batch = rng.range(1, 8);
        let max_tokens = rng.range(max_batch.max(4), 24);
        let mut m = PageModel::new(max_batch, max_tokens, pages, max_context);
        m.recurrent = rng.chance(20);
        m.copies = !m.recurrent && case % 2 == 0;
        if m.recurrent {
            m.places = rng.range(0, 4);
            m.slots = vec![None; max_batch + m.places];
        } else if rng.chance(60) {
            m.host = vec![[None; PAGE]; rng.range(1, 40)];
        }
        let policy = if rng.chance(50) {
            Policy::Fcfs
        } else {
            Policy::LongestPrefix
        };
        // A recurrent model starts after cached pages only from a snapshot.
        let cache = rng.chance(70) && (!m.recurrent || m.places > 0);
        let mut s = Scheduler::new(SchedulerConfig {
            room_to_grow: [0, 4, 128][case % 3],
            ..config(&m, cache, policy)
        });
        // A few starts many prompts share.
        let starts: Vec<Vec<u32>> = (0..3)
            .map(|_| {
                (0..rng.range(1, 14))
                    .map(|_| rng.range(0, 99) as u32)
                    .collect()
            })
            .collect();
        let n = rng.range(1, 20);
        let mut reqs = Vec::new();
        for id in 0..n {
            let mut prompt = if rng.chance(70) {
                starts[rng.range(0, 2)].clone()
            } else {
                Vec::new()
            };
            for _ in 0..rng.range(1, 12) {
                prompt.push(rng.range(0, 999) as u32);
            }
            prompt.truncate(max_context - 13);
            let max_new = rng.range(1, 12);
            let sampled = rng.chance(30);
            let stop = if rng.chance(30) {
                (0..20).map(|t| t * 50).collect() // ends some sequences early
            } else {
                Vec::new()
            };
            let r = Request {
                id,
                prompt,
                max_new,
                stop,
                sampling: SamplingParams {
                    temperature: if sampled { 0.8 } else { 0.0 },
                    top_k: if sampled { 20 } else { 0 },
                    seed: case as u64 * 100 + id as u64,
                    ..SamplingParams::default()
                },
                media: None,
            };
            s.submit(r.clone()).unwrap();
            reqs.push(r);
        }
        let mut aborts = Vec::new();
        for id in 0..n {
            if rng.chance(10) {
                aborts.push((id, rng.range(0, 30)));
            }
        }
        let out = run(&mut s, &mut m, n, &aborts, 20_000);
        for (id, r) in reqs.iter().enumerate() {
            match &out[id] {
                Some((tokens, p, cached)) => {
                    let want = alone(r, max_context);
                    assert_eq!(
                        tokens,
                        &want,
                        "case {case}, request {id} ({} prompt tokens, {} cached, {p} preemptions; \
                         {max_batch} slots, {max_tokens} tokens, {pages} pages, cache {cache}, \
                         {policy:?}, recurrent {}, copies {})",
                        r.prompt.len(),
                        cached,
                        m.recurrent,
                        m.copies
                    );
                    preempted += p;
                    hits += cached;
                    from_state += if m.recurrent { *cached } else { 0 };
                }
                None => {
                    assert!(
                        aborts.iter().any(|a| a.0 == id),
                        "case {case}: request {id} vanished"
                    );
                    aborted += 1;
                }
            }
        }
        from_host += s.cache_stats().host_hit_tokens;
        every_page_comes_back(&mut s, &mut m);
    }
    println!(
        "300 cases: {preempted} preemptions, {hits} cached prompt tokens ({from_state} from \
         snapshots), {from_host} from the host's memory, {aborted} aborted"
    );
    assert!(
        preempted > 0 && hits > 0 && aborted > 0 && from_host > 0 && from_state > 0,
        "the stress missed a path"
    );
}
