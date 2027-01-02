//! The scheduler: which sequences run in the next step, and how many of
//! their tokens.
//!
//! Requests wait in a queue until there is room: a free place in the batch,
//! tokens left in the step's budget and KV pages (`Scheduler::has_room_for`).
//! Every step, each sequence that is generating gets its one token first;
//! prompts being read in share what is left of the budget (chunked prefill).
//! When a sequence needs a new KV page and none is free, the sequence that
//! joined last is preempted: its pages go back to the pool and it waits at the
//! front of the queue, to be computed again from its tokens when there is
//! room (recompute, as vLLM does). So that this stays rare, a request joins
//! only when all of it fits beside what the running ones may soon add.
//!
//! Pages come from the prefix cache. A request that joins first takes the
//! longest run of cached pages its tokens start with and computes only the
//! rest; every page a sequence fills is cached as it fills, so later requests
//! (and the same one after a preemption) can reuse it. With the
//! longest-prefix policy, the waiting request with the most cached tokens
//! joins first, as in SGLang.
//!
//! Requests that arrive together often share a start that is not cached
//! yet (a chat template's system prompt). One computes it; a request whose
//! next `SHARED_PREFIX_WAIT` tokens or more repeat what a running sequence
//! still reading its prompt has yet to compute waits a step, then takes
//! those pages from the cache (SGLang's in-batch prefix caching).

use std::cmp::Reverse;
use std::collections::VecDeque;
use std::sync::OnceLock;
use std::time::Instant;

use std::sync::Arc;

use crate::batch::{
    BatchLanguageModel, BlockAsk, HeadAsk, Media, NearLayout, SeqChunk, is_media_token,
};
use crate::constraint::{drop_tokens, keep_allowed};
use crate::draft::{Reading, Store, SuffixAutomaton};
use crate::generate::{GenerateError, argmax};
use crate::kv::{NearPages, PageSource, SeqPages};
use crate::prefix::{CacheStats, PrefixCache};
use crate::rank::{NO_MASK, RankAsk, RankPlan, Ranked, mask_words};
use crate::sampling::loop_length;
use crate::sampling::{Pick, Rng, Sampler, SamplingParams, TokenLogprobs, token_logprobs};
use crate::step_time::{Costs, Step, StepTimes, Trust};
use crate::thought::Thought;

/// `SchedulerConfig::room_to_grow` for a model: it may stop long before the
/// most it may say, so not all of it is kept free.
const ROOM_TO_GROW: usize = 128;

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
    /// Input besides the prompt, such as audio for a speech model.
    pub media: Option<Arc<Media>>,
}

/// The order in which waiting requests join the batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Policy {
    /// First come, first served.
    Fcfs,
    /// The request with the most tokens already in the prefix cache first,
    /// among the first `LPM_WINDOW` waiting; on a tie, the earlier one. The
    /// head of the queue goes next once `LPM_WINDOW` others went before it.
    #[default]
    LongestPrefix,
}

/// How far down the queue the longest-prefix policy looks, and how many
/// requests it lets go before the one at the head.
pub const LPM_WINDOW: usize = 128;

/// A joining request waits a step when at least this many of the tokens it
/// would compute are ones a running sequence still reading its prompt has
/// yet to compute (SGLang's threshold).
pub const SHARED_PREFIX_WAIT: usize = 32;

/// `StatePlaces::min_tokens` unless set otherwise: less than a short question
/// and its answer, or a chat of such turns reads some of them again each time.
pub const SNAPSHOT_TOKENS: usize = 64;

/// A chat template often writes the last few tokens of a prompt (the start of
/// the answer) differently once the answer is part of the conversation, so
/// the snapshot for the next turn stops before them.
const TEMPLATE_TAIL: usize = 8;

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
    /// Keep computed pages for reuse.
    pub prefix_cache: bool,
    pub policy: Policy,
    /// The most new sequences with media (each runs an encoder) per step.
    pub max_media: usize,
    /// A joining sequence may also take the first tokens of a cached page
    /// that its tokens only partly match, by copying that page to one of its
    /// own (the model copies pages, and has no state besides them).
    pub page_copies: bool,
    /// A recurrent model's places for snapshots of a sequence's state: a
    /// sequence starts after cached pages only where there is one. `None`
    /// for a model whose state is all in its pages.
    pub states: Option<StatePlaces>,
    /// Evicted pages the model keeps in the host's memory.
    pub host_pages: usize,
    /// Pages the model keeps apart for layers with a sliding window.
    pub near: Option<NearLayout>,
    /// How many new tokens of its own and of each running one a joining
    /// sequence must find pages for, beside those for all of their text: with
    /// too few it is soon preempted, and what it computed is lost.
    pub room_to_grow: usize,
    /// Speculative decoding with drafts from the text itself, for a model
    /// that checks them. Off unless set.
    pub drafts: Option<Drafts>,
    /// `BatchLanguageModel::writes_blocks`.
    pub blocks: bool,
    /// `BatchLanguageModel::starts_answer`. Such a model's sequences keep their
    /// prompts to themselves, and one joins only if it can finish: what it read
    /// of a prompt is not read again.
    pub starts_answer: Option<u32>,
}

/// When a generating sequence feeds a draft of its next tokens too, for the
/// model to check in the same step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drafts {
    /// The shortest end of the text that must have stood before.
    pub min_match: usize,
    /// The most tokens of a draft.
    pub max: usize,
    /// How long a step takes that only reads the weights, in tokens: as long
    /// as it takes to add so many more (Qwen3-4B, 1 to 64 chats: about 150 on
    /// an L4, 115 on a T4). The larger, the more drafts a step gets. With
    /// `measure` it is where the estimate starts.
    pub step_cost: usize,
    /// Tokens of finished answers kept for drafts in others, twice so many at
    /// most; 0 to draft from a sequence's own text alone.
    pub shared: usize,
    /// The most tokens a model's own head guesses for a draft, a round each;
    /// 0 to leave it unused.
    pub head: usize,
    /// Learn what steps, drafts and the head cost by timing them.
    pub measure: bool,
}

impl Default for Drafts {
    /// Twenty answers of Qwen3-1.7B, replayed, took the fewest steps with 1
    /// or 2; with 1, chats had more than twice as many wrong drafts.
    fn default() -> Self {
        Self {
            min_match: 2,
            max: 16,
            step_cost: 130,
            shared: 1 << 18,
            head: 5,
            measure: true,
        }
    }
}

/// What a step with any draft costs beyond its tokens, in tokens as
/// `Drafts::step_cost` counts: kernels for chunks beside those for single
/// tokens, and no recorded graph.
const DRAFT_COST: f32 = 15.0;

/// What a head's reading of the last step costs, and each round of its
/// guesses: a layer and a small output layer.
const HEAD_COST: f32 = 8.0;
const HEAD_ROUND_COST: f32 = 10.0;

/// After so many steps in a row without a guess for a sequence its head reads
/// it no longer: reading costs too. It cannot take it up again.
const HEAD_IDLE: usize = 48;

/// Of a sequence's drafted tokens so far, how much an older draft counts for
/// each newer one, and for each step in which one was not worth its cost: so
/// a sequence whose drafts failed is tried again.
const DRAFT_MEMORY: f32 = 0.7;
const DRAFT_FORGET: f32 = 0.98;

/// The same for all sequences' together (`Trust`), a draft not worth it each.
const TRUST_FORGET: f32 = 0.9995;

/// For how many drafted tokens the length of a match counts.
const MATCH_WEIGHT: f32 = 4.0;

/// The shortest end of a text that must stand in another's answer.
const SHARED_MATCH: usize = 4;

/// The end of a prompt that goes into the store before its answer: what an
/// answer's first tokens are found by.
const SHARED_PROMPT: usize = 16;

/// How likely a head's guess is right, before it has guessed for a request
/// (Qwen3-1.7B, five kinds of tasks: 0.47 to 0.89), for as much as
/// `MATCH_WEIGHT` drafted tokens.
const HEAD_CHANCE: f32 = 0.65;

/// How a sequence's drafts went: tokens that were right and the first wrong
/// ones, the older counting less (`DRAFT_MEMORY`).
#[derive(Clone, Copy, Debug, Default)]
struct Luck {
    right: f32,
    wrong: f32,
}

impl Luck {
    /// How likely the next is right, when `expected` is what else is known.
    fn chance(&self, expected: f32) -> f32 {
        (self.right + MATCH_WEIGHT * expected) / (self.right + self.wrong + MATCH_WEIGHT)
    }
}

/// Rows of the last step that a head has to read: those of request `id` whose
/// next token is known.
#[derive(Clone, Copy, Debug)]
struct Fresh {
    id: usize,
    /// The first one's place in the step, and its position.
    row: usize,
    pos: usize,
    rows: usize,
    /// How many tokens it was asked for.
    guesses: usize,
}

/// The place a draft is copied from.
#[derive(Clone, Copy, Debug)]
enum Source {
    Text(usize),
    Store,
}

/// What speculative decoding has done so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftStats {
    /// Drafts checked, their tokens, and those that were right.
    pub drafts: usize,
    pub tokens: usize,
    pub right: usize,
    /// The tokens among them that a head guessed, and its right ones.
    pub head_tokens: usize,
    pub head_right: usize,
}

/// The seconds a step takes: for itself, for each token fed, for checking any
/// drafts and for each of their tokens, for a head to read the last step, and
/// for each round of its guesses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepCosts {
    pub step: f32,
    pub token: f32,
    pub drafts: f32,
    pub drafted: f32,
    pub head: f32,
    pub round: f32,
}

/// Where a recurrent model keeps snapshots, and when one is worth taking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatePlaces {
    /// The first place's number, after the model's slots.
    pub first: usize,
    pub count: usize,
    /// The fewest tokens a snapshot must spare a later request: a chunk
    /// split for less costs more time than it saves.
    pub min_tokens: usize,
}

impl SchedulerConfig {
    /// The model's own limits, longest-prefix first, with the prefix cache on
    /// unless the model is recurrent and keeps no snapshots.
    pub fn for_model(model: &dyn BatchLanguageModel) -> Self {
        let states = model.recurrent().then(|| StatePlaces {
            first: model.max_batch(),
            count: model.state_places(),
            min_tokens: SNAPSHOT_TOKENS,
        });
        Self {
            max_batch: model.max_batch(),
            max_tokens: model.max_tokens(),
            page_size: model.page_size(),
            total_pages: model.total_pages(),
            max_context: model.max_context(),
            prefix_cache: states.is_none_or(|s| s.count > 0),
            policy: Policy::LongestPrefix,
            max_media: model.max_media(),
            page_copies: model.copies_pages() && !model.recurrent(),
            states,
            // Pages without the state after them are no start.
            host_pages: if model.recurrent() {
                0
            } else {
                model.host_pages()
            },
            near: model.near_pages(),
            room_to_grow: match model.starts_answer() {
                Some(_) => usize::MAX,
                None => ROOM_TO_GROW,
            },
            drafts: None,
            blocks: model.writes_blocks(),
            starts_answer: model.starts_answer(),
        }
    }
}

/// What happened to a request in a step.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// The request has a new token, with its log-probabilities if asked for.
    Token {
        id: usize,
        token: u32,
        logprobs: Option<TokenLogprobs>,
    },
    /// The request is done: every new token, how often it was preempted, and
    /// how many of its prompt tokens came from the prefix cache.
    Finished {
        id: usize,
        tokens: Vec<u32>,
        preemptions: usize,
        cached_tokens: usize,
    },
}

/// A request inside the scheduler.
#[derive(Debug)]
struct Sequence {
    id: usize,
    /// The prompt, then every token generated so far; during a step, a draft
    /// after them.
    tokens: Vec<u32>,
    /// How many of `tokens`, the last ones, are drafted (see `text`).
    ahead: usize,
    /// What stood where in the text, for drafts; made for the first one.
    phrases: Option<SuffixAutomaton>,
    /// How far it was followed among other requests' answers.
    reading: Reading,
    /// How drafts from the text went, and how the head's.
    luck: Luck,
    head_luck: Luck,
    /// Whether its draft is the head's.
    by_head: bool,
    /// How many tokens of its draft its chance says are right.
    expected: f32,
    /// What follows its text in the last block its model wrote, if the model
    /// writes blocks.
    known: Vec<u32>,
    /// Steps since the head last guessed for it: see `HEAD_IDLE`.
    head_idle: usize,
    /// The length of the match its draft follows.
    matched: usize,
    prompt_len: usize,
    max_new: usize,
    stop: Vec<u32>,
    sampling: SamplingParams,
    rng: Rng,
    /// Where the new tokens are in their form (`SamplingParams::constraint`).
    form: u32,
    /// And in their thought (`SamplingParams::thought`).
    thought: Thought,
    /// How many of `tokens` have their keys and values in the cache.
    computed: usize,
    pages: SeqPages,
    /// How many of `pages`, from the first, the prefix cache holds.
    cached: usize,
    /// Prompt tokens found in the cache when the request first joined.
    cached_tokens: Option<usize>,
    /// How many requests were admitted before this one while it waited at the
    /// head of the queue.
    passed_over: usize,
    preemptions: usize,
    /// The model's state slot while the sequence runs.
    slot: Option<usize>,
    /// A cached page to copy into one of its own before its next step:
    /// `(cached page, own page)`. It holds a reference to the cached one.
    copy_from: Option<(u32, u32)>,
    /// Its pages for layers with a sliding window, where those are apart, and
    /// such a page to copy with `copy_from`.
    near: NearPages,
    near_copy: Option<(u32, u32)>,
    /// The place of the snapshot to copy into its slot before its next step.
    restore: Option<usize>,
    /// Where in the prompt to stop and take a snapshot, the next one last.
    stops: Vec<usize>,
    /// Input besides the prompt (audio), given to the model with the first chunk.
    media: Option<Arc<Media>>,
}

impl Sequence {
    /// Tokens still to feed to the model: 1 while generating, more while the
    /// prompt (or, after a preemption, the whole sequence) is read in.
    fn remaining(&self) -> usize {
        self.text().len() - self.computed
    }

    /// Its tokens without what is drafted.
    fn text(&self) -> &[u32] {
        &self.tokens[..self.tokens.len() - self.ahead]
    }

    /// How many of `n` tokens to feed now: none past the next snapshot,
    /// and no piece of its media in part.
    fn until_stop(&self, n: usize) -> usize {
        let n = match self.stops.last() {
            Some(&stop) => n.min(stop - self.computed),
            None => n,
        };
        match &self.media {
            Some(m) => m.unsplit(self.computed, n),
            None => n,
        }
    }

    /// Whether its keys and values depend on more than its tokens: on media
    /// for the whole prompt, which the prefix cache's keys do not tell.
    fn private(&self) -> bool {
        self.media.as_ref().is_some_and(|m| m.private())
    }

    /// The media that its next `n` tokens need.
    fn media_for(&self, n: usize) -> Option<&Media> {
        let (m, from) = (self.media.as_deref()?, self.computed);
        let needed = match m.pieces.is_empty() {
            true => from == 0,
            // Later tokens' places depend on it too.
            false => m.places > 0 || m.pieces.iter().any(|p| p.meets(from, from + n)),
        };
        needed.then_some(m)
    }

    fn generated(&self) -> &[u32] {
        &self.text()[self.prompt_len..]
    }

    /// Whether its next token may not end it yet.
    fn must_go_on(&self) -> bool {
        self.generated().len() < self.sampling.min_new
    }

    /// The one token it may take next, where its thought is at the limit.
    fn forced(&self) -> Option<u32> {
        self.sampling.thought.as_ref()?.forced(self.thought)
    }

    /// The tokens it may take next, as one of `masks` (of `words` each);
    /// `NO_MASK` for any. `masked` holds the forms' own among them, so that
    /// requests at the same place of the same form share one.
    fn mask(&self, words: usize, masks: &mut Vec<u64>, masked: &mut Vec<(Arc<[u64]>, u32)>) -> u32 {
        if let Some(token) = self.forced() {
            let from = masks.len();
            masks.resize(from + words, 0);
            if let Some(bits) = masks[from..].get_mut(token as usize / 64) {
                *bits = 1 << (token % 64);
            }
            return (from / words) as u32;
        }
        let form = self.sampling.constraint.as_ref();
        let allowed = form.map(|c| c.0.allowed(self.form));
        let go_on = self.must_go_on();
        if allowed.is_none() && !go_on {
            return NO_MASK;
        }
        if let (Some(a), false) = (&allowed, go_on)
            && let Some((_, at)) = masked.iter().find(|(m, _)| Arc::ptr_eq(m, a))
        {
            return *at;
        }
        let from = masks.len();
        let at = (from / words) as u32;
        match &allowed {
            Some(a) => masks.extend(a.iter().take(words)),
            None => masks.resize(from + words, u64::MAX),
        }
        masks.resize(from + words, 0);
        if go_on {
            // As `drop_tokens`: unless that leaves none.
            let mask = &mut masks[from..];
            let others = (mask.iter().enumerate()).any(|(w, &bits)| {
                let stops = (self.stop.iter())
                    .filter(|&&t| t as usize / 64 == w)
                    .fold(0u64, |b, t| b | 1 << (t % 64));
                bits & !stops != 0
            });
            for &t in self.stop.iter().filter(|_| others) {
                if let Some(bits) = mask.get_mut(t as usize / 64) {
                    *bits &= !(1 << (t % 64));
                }
            }
        } else if let Some(a) = allowed {
            masked.push((a, at));
        }
        at
    }

    /// `row` with minus infinity for the tokens it may not take next.
    fn may_take<'a>(&self, row: &'a [f32], kept: &'a mut Vec<f32>) -> &'a [f32] {
        if let Some(token) = self.forced() {
            kept.clear();
            kept.resize(row.len(), f32::NEG_INFINITY);
            if let Some(l) = kept.get_mut(token as usize) {
                *l = 0.0;
            }
            return kept;
        }
        let go_on = self.must_go_on();
        match &self.sampling.constraint {
            Some(c) => keep_allowed(row, &c.0.allowed(self.form), kept),
            None if go_on => {
                kept.clear();
                kept.extend_from_slice(row);
            }
            None => return row,
        }
        if go_on {
            drop_tokens(kept, &self.stop);
        }
        kept
    }

    /// The next token from its whole row of logits, and its
    /// log-probabilities if it asked: the model's own, whatever its form
    /// allowed.
    fn pick_from(
        &mut self,
        row: &[f32],
        sampler: &mut Sampler,
        kept: &mut Vec<f32>,
    ) -> (u32, Option<TokenLogprobs>) {
        let from = self.may_take(row, kept);
        let token = if self.sampling.is_greedy() {
            argmax(from)
        } else {
            sampler.sample(
                from,
                &self.sampling,
                &self.tokens[..self.tokens.len() - self.ahead],
                self.prompt_len,
                &mut self.rng,
            )
        };
        let top = self.sampling.logprobs;
        (token, top.map(|top| token_logprobs(row, token, top)))
    }

    /// How likely a token of its draft is right, if those before it are: by
    /// how the last ones went, and by the length of the match it follows
    /// (2 tokens: a third, 5: two thirds, 17: eight ninths).
    fn chance(&self) -> f32 {
        if self.by_head {
            return self.head_luck.chance(HEAD_CHANCE);
        }
        let m = self.matched.max(1) as f32;
        self.luck.chance((m - 1.0) / (m + 1.0))
    }

    fn luck_of_draft(&mut self) -> &mut Luck {
        match self.by_head {
            true => &mut self.head_luck,
            false => &mut self.luck,
        }
    }

    /// The most tokens a draft can have: the last new one needs none, as
    /// nothing follows it.
    fn draft_room(&self) -> usize {
        let new = self.text().len() - self.prompt_len;
        (self.max_new - new).saturating_sub(1)
    }

    /// Appends the next tokens its text or `store` suggests, `max` at most, as
    /// far as its form allows them; `ahead` counts them.
    fn draft(&mut self, d: &Drafts, store: &Store, max: usize) {
        let max = max.min(self.draft_room());
        self.by_head = false;
        let phrases = self.phrases.get_or_insert_default();
        for &t in &self.tokens[phrases.len()..] {
            phrases.push(t);
        }
        let own = phrases.match_len();
        let mut from = (own >= d.min_match.max(1)).then(|| Source::Text(phrases.follows()));
        self.matched = own;
        if !store.is_empty() {
            store.read(&mut self.reading, &self.tokens);
            let (len, after) = store.draft(&self.reading, max);
            if len > own && len >= SHARED_MATCH && !after.is_empty() {
                from = Some(Source::Store);
                self.matched = len;
            }
        }
        let end = self.tokens.len();
        match from {
            Some(Source::Text(at)) => self.tokens.extend_from_within(at..(at + max).min(end)),
            Some(Source::Store) => {
                let (_, after) = store.draft(&self.reading, max);
                self.tokens.extend_from_slice(after);
            }
            None => {}
        }
        // A picture's tokens stand in the prompt alone.
        let drafted = &self.tokens[end..];
        if let Some(at) = drafted.iter().position(|&t| is_media_token(t)) {
            self.tokens.truncate(end + at);
        }
        self.fit_draft(end);
    }

    /// Takes the tokens from `end` on as its draft, as far as its form allows
    /// them.
    fn fit_draft(&mut self, end: usize) {
        if let Some(c) = &self.sampling.constraint {
            let mut form = self.form;
            let fits = self.tokens[end..].iter().take_while(|&&t| {
                let allowed = c.0.allowed(form);
                let word = allowed.get(t as usize / 64).copied().unwrap_or(0);
                form = c.0.next(form, t);
                word >> (t % 64) & 1 == 1
            });
            let fits = fits.count();
            self.tokens.truncate(end + fits);
        }
        if let Some(limit) = &self.sampling.thought {
            let mut at = self.thought;
            let fits = self.tokens[end..].iter().take_while(|&&t| {
                let fits = limit.forced(at).is_none_or(|only| only == t);
                at = limit.next(at, t);
                fits
            });
            let fits = fits.count();
            self.tokens.truncate(end + fits);
        }
        self.ahead = self.tokens.len() - end;
    }

    /// Cuts its draft to `n` tokens.
    fn cut_draft(&mut self, n: usize) {
        let drop = self.ahead.saturating_sub(n);
        self.tokens.truncate(self.tokens.len() - drop);
        self.ahead -= drop;
    }

    /// Moves its form and its thought on past `token`.
    fn follow(&mut self, token: u32) {
        if let Some(form) = &self.sampling.constraint {
            self.form = form.0.next(self.form, token);
        }
        if let Some(limit) = &self.sampling.thought {
            self.thought = limit.next(self.thought, token);
        }
    }

    fn is_finished(&self) -> bool {
        let new = self.generated();
        new.len() >= self.max_new
            || new.last().is_some_and(|t| self.stop.contains(t))
            || (self.sampling.stop_loops && loop_length(new) > 0)
    }

    /// Takes the pages for `n` more tokens. All or nothing: on failure the
    /// sequence keeps only the pages it had.
    fn reserve(&mut self, n: usize, page_size: usize, pool: &mut PrefixCache) -> bool {
        let (had, near_had) = (self.pages.pages().len(), self.near.pages().len());
        let last = self.computed + n - 1;
        // What its window has passed goes first: it may be what is missing.
        let from = pool.near_from(self.computed);
        if let Some(mut behind) = pool.near_behind() {
            self.near.drop_before(from, &mut behind);
        }
        if self.pages.ensure(last, page_size, pool)
            && (pool.near()).is_none_or(|mut near| self.near.ensure(last, page_size, &mut near))
        {
            return true;
        }
        self.pages.truncate(had, pool);
        if let Some(mut near) = pool.near() {
            self.near.truncate(near_had, &mut near);
        }
        false
    }

    /// Gives every page back (a cached page only loses this sequence's
    /// reference) and its state slot, and forgets what was computed, to
    /// start again later.
    fn release(&mut self, cache: &mut PrefixCache, slots: &mut Vec<usize>) {
        if let Some((from, _)) = self.copy_from.take() {
            cache.release(from);
        }
        if let Some(mut near) = cache.near() {
            if let Some((from, _)) = self.near_copy.take() {
                near.release(from);
            }
            self.near.release(&mut near);
        }
        self.pages.release(cache);
        slots.extend(self.slot.take());
        self.restore = None;
        self.stops.clear();
        self.computed = 0;
        self.cached = 0;
    }
}

/// A step's rows of logits: all on the host, or fetched from the model one by
/// one where a list of the best did not settle the token.
enum Rows<'a> {
    All(&'a [f32], usize),
    OnDemand(&'a mut dyn BatchLanguageModel),
}

impl Rows<'_> {
    fn row(&mut self, row: usize) -> Result<&[f32], GenerateError> {
        match self {
            Rows::All(logits, vocab) => Ok(&logits[row * *vocab..][..*vocab]),
            Rows::OnDemand(model) => model.row_logits(row),
        }
    }
}

/// How many of a draft's `most` tokens have a chance above `ratio`, each being
/// right with `chance` if those before it are, and how many of them will be.
/// `trust` is how far such chances came true.
fn worth(chance: f32, trust: f32, ratio: f32, most: usize) -> (usize, f32) {
    let (mut p, mut sum, mut k) = (chance * trust, 0.0, 0);
    while k < most && p > ratio {
        sum += p;
        p *= chance;
        k += 1;
    }
    (k, sum)
}

/// What could be checked of one sequence.
#[derive(Clone, Copy, Debug)]
struct Offer {
    chance: f32,
    trust: f32,
    most: usize,
}

/// The most tokens per time a step can bring by checking drafts: `n` tokens
/// come in `time` without. Drafts cost `extra` time, and each token `row`; the
/// offers are the likeliest first.
fn best_rate(
    n: f32,
    time: f32,
    extra: f32,
    row: f32,
    room: usize,
    offers: impl Iterator<Item = Offer> + Clone,
) -> f32 {
    let mut rate = n / time;
    loop {
        let (mut right, mut fed) = (0.0, 0);
        for o in offers.clone() {
            let (k, sum) = worth(o.chance, o.trust, rate * row, o.most.min(room - fed));
            right += sum;
            fed += k;
        }
        let better = (n + right) / (time + extra + fed as f32 * row);
        if better <= rate * 1.001 {
            return rate;
        }
        rate = better;
    }
}

/// Seconds since the first call.
fn seconds() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Plans and runs steps for many requests.
pub struct Scheduler {
    config: SchedulerConfig,
    cache: PrefixCache,
    waiting: VecDeque<Sequence>,
    /// In the order they joined: the last is the first to be preempted.
    running: Vec<Sequence>,
    /// This step's plan: (index into `running`, tokens to feed).
    plan: Vec<(usize, usize)>,
    /// State slots no running sequence holds, the lowest last.
    free_slots: Vec<usize>,
    /// Snapshots to take before the next step: (slot, place). The slot's
    /// state is still what it was after the last step.
    saves: Vec<(usize, usize)>,
    next: Vec<u32>,
    /// Beside `next` when a step read the logits; else empty.
    next_logprobs: Vec<Option<TokenLogprobs>>,
    sampler: Sampler,
    /// A constrained request's logits, the tokens its form rules out at
    /// minus infinity.
    kept: Vec<f32>,
    /// What each planned sequence asks of its row, the forms its masks came
    /// from, and the answers.
    rank: RankPlan,
    masked: Vec<(Arc<[u64]>, u32)>,
    ranked: Ranked,
    events: Vec<Event>,
    draft_stats: DraftStats,
    /// The sequences a step may feed drafts for, in the order they are asked.
    drafting: Vec<usize>,
    /// Finished answers, for drafts in others.
    store: Store,
    /// The last step's rows for the model's head, and its guesses.
    fresh: Vec<Fresh>,
    guesses: Vec<u32>,
    /// For a model that writes blocks: what each chunk asks, and its answers.
    asks: Vec<Option<BlockAsk>>,
    blocks: Vec<Vec<u32>>,
    times: StepTimes,
    /// The time in seconds, from any start.
    clock: fn() -> f64,
    /// How far the chances given to drafts from texts, and to a head's, came
    /// true.
    trust: [Trust; 2],
    /// Requests left waiting this step because a running sequence computes
    /// their start (`SHARED_PREFIX_WAIT`).
    deferred: Vec<usize>,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            cache: {
                let cache =
                    PrefixCache::new(config.total_pages, config.page_size, config.prefix_cache)
                        .with_host_pages(config.host_pages);
                let cache = match config.near {
                    Some(n) => cache.with_near_pages(n.pages, n.window),
                    None => cache,
                };
                match config.states {
                    Some(s) => cache.with_states(s.first..s.first + s.count),
                    None => cache,
                }
            },
            waiting: VecDeque::new(),
            running: Vec::with_capacity(config.max_batch),
            plan: Vec::with_capacity(config.max_batch),
            free_slots: (0..config.max_batch).rev().collect(),
            saves: Vec::new(),
            next: Vec::with_capacity(config.max_batch),
            next_logprobs: Vec::new(),
            sampler: Sampler::new(),
            kept: Vec::new(),
            rank: RankPlan::default(),
            masked: Vec::new(),
            ranked: Ranked::default(),
            events: Vec::new(),
            draft_stats: DraftStats::default(),
            drafting: Vec::with_capacity(config.max_batch),
            fresh: Vec::new(),
            guesses: Vec::new(),
            asks: Vec::new(),
            blocks: Vec::new(),
            times: StepTimes::new(Costs {
                step: config.drafts.map_or(1.0, |d| d.step_cost as f32),
                token: 1.0,
                read: HEAD_COST,
                round: HEAD_ROUND_COST,
                drafts: DRAFT_COST,
                drafted: 1.0,
            }),
            clock: seconds,
            trust: [Trust::default(); 2],
            store: Store::new(config.drafts.map_or(0, |d| d.shared)),
            deferred: Vec::with_capacity(LPM_WINDOW),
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

    /// What the prefix cache has done so far.
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }

    /// What drafts have done so far.
    pub fn draft_stats(&self) -> DraftStats {
        self.draft_stats
    }

    /// Takes the time from `clock` when it measures steps: a simulation's own.
    pub fn set_clock(&mut self, clock: fn() -> f64) {
        self.clock = clock;
    }

    /// What it goes by when it weighs drafts: see `Drafts::measure`.
    pub fn step_costs(&self) -> StepCosts {
        let c = self.times.costs();
        StepCosts {
            step: c.step,
            token: c.token,
            drafts: c.drafts,
            drafted: c.drafted,
            head: c.read,
            round: c.round,
        }
    }

    /// Pages a new sequence could take now: free ones, and cached ones no
    /// running sequence uses. All of them when nothing runs.
    pub fn free_pages(&self) -> usize {
        self.cache.available()
    }

    /// Nothing waiting and nothing running.
    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }

    /// Queues a request, after checking that it can ever be served.
    pub fn submit(&mut self, mut r: Request) -> Result<(), GenerateError> {
        let c = &self.config;
        if r.prompt.is_empty() {
            return Err(GenerateError::EmptyPrompt);
        }
        if let Some(start) = c.starts_answer {
            r.prompt.push(start);
            r.media
                .get_or_insert_with(|| Arc::new(Media::whole_prompt()));
        }
        if r.max_new == 0 {
            return Err(GenerateError::Model(format!(
                "request {} asks for no new tokens",
                r.id
            )));
        }
        if c.blocks && (r.sampling.constraint.is_some() || r.sampling.logprobs.is_some()) {
            return Err(GenerateError::Model(
                "this model writes whole blocks of text: it can keep to no form, and tells no \
                 probabilities of tokens"
                    .to_string(),
            ));
        }
        if let Some(m) = &r.media {
            // Chats that answer take a token each of every step.
            let longest_piece = m.pieces.iter().map(|p| p.tokens).max();
            let (longest, room) = match longest_piece.filter(|_| !m.private()) {
                Some(_) if m.splits => (1, c.max_tokens),
                Some(tokens) => (tokens, c.max_tokens.saturating_sub(c.max_batch - 1)),
                None => (r.prompt.len(), c.max_tokens),
            };
            if longest > room {
                return Err(GenerateError::Model(format!(
                    "request {}: {} is read in one step, and {longest} tokens do not fit in {room}",
                    r.id,
                    match m.private() {
                        true if m.pieces.is_empty() => "the whole prompt",
                        true => "a prompt with media",
                        false => "a picture or clip",
                    },
                )));
            }
        }
        let longest = r.prompt.len() + r.max_new;
        if longest - usize::from(c.starts_answer.is_some()) > c.max_context {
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
            ahead: 0,
            phrases: None,
            reading: Reading::default(),
            luck: Luck::default(),
            head_luck: Luck::default(),
            by_head: false,
            expected: 0.0,
            head_idle: 0,
            known: Vec::new(),
            matched: 0,
            max_new: r.max_new,
            stop: r.stop,
            rng: Rng::new(r.sampling.seed),
            form: r.sampling.constraint.as_ref().map_or(0, |c| c.0.start()),
            thought: (r.sampling.thought.as_ref()).map_or_else(Thought::default, |t| t.start()),
            sampling: r.sampling,
            media: r.media,
            computed: 0,
            pages: SeqPages::new(),
            cached: 0,
            cached_tokens: None,
            passed_over: 0,
            preemptions: 0,
            slot: None,
            copy_from: None,
            near: NearPages::default(),
            near_copy: None,
            restore: None,
            stops: Vec::new(),
        });
        Ok(())
    }

    /// Drops request `id`, waiting or running, and gives its pages back; the
    /// pages it filled stay in the prefix cache. Returns false if no such
    /// request is open (it finished, or never came). No event follows.
    pub fn abort(&mut self, id: usize) -> bool {
        if let Some(k) = self.waiting.iter().position(|s| s.id == id) {
            let mut s = self.waiting.remove(k).expect("a found index");
            s.release(&mut self.cache, &mut self.free_slots);
            return true;
        }
        if let Some(i) = self.running.iter().position(|s| s.id == id) {
            let mut s = self.running.remove(i);
            s.release(&mut self.cache, &mut self.free_slots);
            return true;
        }
        false
    }

    /// The ids of every open request, waiting or running.
    pub fn open_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.waiting.iter().chain(&self.running).map(|s| s.id)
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
        if self.config.blocks {
            self.add_known();
            self.run(model)?;
        } else if let Some(d) = self.config.drafts.filter(|_| model.checks_drafts()) {
            // Prompts are read faster than as many single tokens.
            let running = &self.running;
            let steady = (self.plan.iter()).all(|&(i, _)| running[i].remaining() == 1);
            let start = (self.clock)();
            let (reads, rounds) = self.add_drafts(&d, model)?;
            self.run(model)?;
            if d.measure && steady {
                let rows: usize = self.plan.iter().map(|p| p.1).sum();
                let step = Step {
                    tokens: self.plan.len(),
                    drafted: rows - self.plan.len(),
                    reads: reads > 0,
                    rounds,
                };
                self.times.add(step, (self.clock)() - start);
            }
        } else {
            self.run(model)?;
        }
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
                self.running[i].until_stop(remaining.min(prefill_budget))
            };
            if n == 0 {
                i += 1;
                continue;
            }
            if self.running[i].reserve(n, c.page_size, &mut self.cache) {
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
        // Waiting requests, in the policy's order, while there is room (and,
        // for those with media, encoder room in this step).
        let mut budget = c.max_tokens - self.plan.iter().map(|p| p.1).sum::<usize>();
        let mut media = 0;
        self.deferred.clear();
        while self.running.len() < c.max_batch && budget > 0 {
            let Some(k) = self.next_waiting() else {
                break;
            };
            if self.waiting[k].private() {
                if media >= c.max_media {
                    break;
                }
                media += 1;
            }
            let mut s = self.waiting.remove(k).expect("an index from next_waiting");
            let first_join = s.cached_tokens;
            self.attach_prefix(&mut s);
            if let Some((other, common)) = self.start_is_being_computed(&s) {
                budget += self.stop_running_at(other, common);
                // It has not joined: what it finds in the cache counts later.
                s.cached_tokens = first_join;
                s.release(&mut self.cache, &mut self.free_slots);
                self.deferred.push(s.id);
                self.waiting.insert(k, s);
                continue;
            }
            let n = s.until_stop(s.remaining().min(budget));
            // The model puts the media's rows in place of prompt tokens, so a
            // sequence with media starts with its whole prompt, or with all
            // of its first picture, or waits.
            let whole = n > 0 && (!s.private() || n >= s.prompt_len.min(s.remaining()));
            if !whole || !self.has_room_for(&s) || !s.reserve(n, c.page_size, &mut self.cache) {
                s.release(&mut self.cache, &mut self.free_slots);
                self.waiting.insert(k, s);
                break;
            }
            if k > 0 {
                self.waiting[0].passed_over += 1;
            }
            budget -= n;
            // Fewer than max_batch run, so a slot is free.
            s.slot = self.free_slots.pop();
            self.plan.push((self.running.len(), n));
            self.running.push(s);
        }
    }

    /// Whether the pages left hold all of `s`, not only its first chunk, and
    /// what it and the running sequences may soon add: a sequence that joins
    /// for less is preempted before it has said much, and what it computed is
    /// lost. Alone it may always join.
    fn has_room_for(&self, s: &Sequence) -> bool {
        if self.running.is_empty() {
            return true;
        }
        let ps = self.config.page_size;
        let pages = |r: &Sequence| {
            let left = r.max_new - r.generated().len();
            let all = r.text().len() + left.min(self.config.room_to_grow);
            all.div_ceil(ps).saturating_sub(r.pages.pages().len())
        };
        let need = self.running.iter().map(pages).sum::<usize>() + pages(s);
        self.cache.has_available(need)
    }

    /// Drafts for the planned sequences that are generating, in the tokens,
    /// results and pages the plan leaves free: nobody waits for a draft.
    ///
    /// A token is fed if it raises the step's tokens over its time. With `n`
    /// results and `rows` tokens planned the step gives `n / (cost + rows)`;
    /// a drafted token adds its chance to the one and 1 to the other, so it
    /// belongs in while its chance is above that ratio, which every token
    /// that belongs in raises.
    fn add_drafts(
        &mut self,
        d: &Drafts,
        model: &mut dyn BatchLanguageModel,
    ) -> Result<(usize, usize), GenerateError> {
        let c = self.config;
        let rows = self.plan.iter().map(|p| p.1).sum::<usize>();
        let mut room = c.max_tokens.saturating_sub(rows);
        room = room.min(c.max_batch - self.plan.len());
        let running = &self.running;
        self.drafting.clear();
        self.drafting
            .extend((self.plan.iter().map(|p| p.0)).filter(|&i| running[i].remaining() == 1));
        // Now and then a step without, to know what drafts are up against.
        if d.measure && self.times.wants_plain() {
            room = 0;
        }
        for &i in &self.drafting {
            self.running[i].draft(d, &self.store, room.min(d.max));
        }
        let (mut reads, mut rounds) = (0, 0);
        if d.head > 0 && model.has_head() {
            (reads, rounds) = self.ask_head(d.head.min(room), rows, room, model)?;
        }
        let running = &self.running;
        self.drafting.retain(|&i| running[i].ahead > 0);
        if self.drafting.is_empty() {
            return Ok((reads, rounds));
        }
        // Those whose drafts were right most often first.
        self.drafting
            .sort_by(|&a, &b| running[b].chance().total_cmp(&running[a].chance()));
        // The head's time is spent by now.
        let cost = self.times.costs();
        let time = cost.step
            + rows as f32 * cost.token
            + reads as f32 * cost.read
            + rounds as f32 * cost.round;
        let n = self.plan.len() as f32;
        let trust = self.trust.map(|t| t.factor());
        let offers = self.drafting.iter().map(|&i| Offer {
            chance: running[i].chance(),
            trust: trust[usize::from(running[i].by_head)],
            most: running[i].ahead,
        });
        let rate = best_rate(n, time, cost.drafts, cost.drafted, room, offers);
        let feeds = rate > n / time;
        for &i in &self.drafting {
            let s = &mut self.running[i];
            let (chance, by_head) = (s.chance(), usize::from(s.by_head));
            let price = rate * cost.drafted;
            let (k, _) = worth(chance, trust[by_head], price, s.ahead.min(room));
            let k = if feeds { k } else { 0 };
            s.cut_draft(k);
            if k > 0 && !s.reserve(1 + k, c.page_size, &mut self.cache) {
                s.cut_draft(0);
            }
            room -= s.ahead;
            (_, s.expected) = worth(chance, 1.0, 0.0, s.ahead);
            if s.ahead == 0 {
                let luck = s.luck_of_draft();
                luck.right *= DRAFT_FORGET;
                luck.wrong *= DRAFT_FORGET;
                self.trust[by_head].fade(TRUST_FORGET);
            }
        }
        for (i, n) in &mut self.plan {
            *n += self.running[*i].ahead;
        }
        // Short chunks first: a model may have a faster way for them.
        self.plan.sort_by_key(|p| p.1);
        Ok((reads, rounds))
    }

    /// Adds to each answering sequence's chunk what is left of its block, up
    /// to a token that ends it.
    fn add_known(&mut self) {
        let c = self.config;
        let rows = self.plan.iter().map(|p| p.1).sum::<usize>();
        let mut room = c.max_tokens.saturating_sub(rows);
        for (i, n) in &mut self.plan {
            let s = &mut self.running[*i];
            if s.remaining() != 1 {
                continue;
            }
            let more = s.known.iter().take_while(|t| !s.stop.contains(t));
            let more = more.count().min(room).min(s.draft_room());
            s.tokens.extend_from_slice(&s.known[..more]);
            s.ahead = more;
            if more > 0 && !s.reserve(1 + more, c.page_size, &mut self.cache) {
                s.cut_draft(0);
            }
            *n += s.ahead;
            room -= s.ahead;
        }
        self.plan.sort_by_key(|p| p.1);
    }

    /// Lets the model's head read the last step's rows, and guess up to `most`
    /// tokens for sequences without a draft as likely to be right, if that
    /// brings more tokens in the time it takes. `rows` are planned, `room` is
    /// left for drafts. Returns 1 if it read, and how many rounds it guessed.
    fn ask_head(
        &mut self,
        most: usize,
        rows: usize,
        room: usize,
        model: &mut dyn BatchLanguageModel,
    ) -> Result<(usize, usize), GenerateError> {
        let page_size = self.config.page_size;
        let mut fresh = std::mem::take(&mut self.fresh);
        // Those still where the step left them: finished and preempted ones
        // have given their pages back.
        let running = &self.running;
        fresh.retain(|f| {
            (running.iter().find(|s| s.id == f.id)).is_some_and(|s| {
                s.slot.is_some() && s.computed == f.pos + f.rows && s.head_idle < HEAD_IDLE
            })
        });
        // Each one's offers: its text's, and the head's by its longest.
        let trust = self.trust.map(|t| t.factor());
        let mut offers: Vec<(Offer, Offer)> = (self.drafting.iter())
            .map(|&i| {
                let s = &running[i];
                let text = Offer {
                    chance: if s.ahead > 0 { s.chance() } else { 0.0 },
                    trust: trust[0],
                    most: s.ahead,
                };
                let reads = fresh.iter().any(|f| f.id == s.id);
                let head = Offer {
                    chance: match reads {
                        true => s.head_luck.chance(HEAD_CHANCE),
                        false => 0.0,
                    },
                    trust: trust[1],
                    most: most.min(s.draft_room()),
                };
                (text, head)
            })
            .collect();
        let best = |(text, head): &(Offer, Offer)| text.chance.max(head.chance);
        offers.sort_by(|a, b| best(b).total_cmp(&best(a)));
        let cost = self.times.costs();
        let time = cost.step + rows as f32 * cost.token + cost.read;
        let n = self.plan.len() as f32;
        let (mut rounds, mut rate) = (0, 0.0);
        for r in 0..=most {
            let offers = offers.iter().map(|&(text, head)| {
                if r > 0 && head.chance > text.chance {
                    Offer {
                        most: head.most.min(r),
                        ..head
                    }
                } else {
                    text
                }
            });
            // The rounds are part of what drafts cost, as they may be saved.
            let extra = cost.drafts + r as f32 * cost.round;
            let got = best_rate(n, time, extra, cost.drafted, room, offers);
            if got > rate * 1.001 {
                (rounds, rate) = (r, got);
            }
        }
        for f in &mut fresh {
            let Some(i) = self.running.iter().position(|s| s.id == f.id) else {
                continue;
            };
            if !self.drafting.contains(&i) {
                continue;
            }
            let s = &mut self.running[i];
            let chance = s.head_luck.chance(HEAD_CHANCE);
            if s.ahead == 0 || s.chance() < chance {
                let price = rate * cost.drafted;
                (f.guesses, _) = worth(chance, trust[1], price, rounds.min(s.draft_room()));
                if f.guesses > 0 && !s.reserve(1 + f.guesses, page_size, &mut self.cache) {
                    f.guesses = 0;
                }
            }
            if f.guesses > 0 {
                s.cut_draft(0);
                s.by_head = true;
                s.head_idle = 0;
            } else {
                s.head_idle += 1;
                self.trust[1].fade(TRUST_FORGET);
            }
        }
        let of = |id: usize| self.running.iter().find(|s| s.id == id);
        let apart = self.config.near.is_some();
        let asks: Vec<HeadAsk<'_>> = (fresh.iter())
            .filter_map(|f| {
                let s = of(f.id)?;
                Some(HeadAsk {
                    row: f.row,
                    next: &s.tokens[f.pos + 1..][..f.rows],
                    pos: f.pos,
                    pages: s.pages.pages(),
                    near: apart.then_some(s.near.pages()),
                    guesses: f.guesses,
                })
            })
            .collect();
        let reads = usize::from(!asks.is_empty());
        let rounds = asks.iter().map(|a| a.guesses).max().unwrap_or(0);
        if reads > 0 {
            model.draft_ahead(&asks, &mut self.guesses)?;
        }
        let mut at = 0;
        for f in fresh.iter().filter(|f| f.guesses > 0) {
            if let Some(s) = self.running.iter_mut().find(|s| s.id == f.id) {
                let end = s.tokens.len();
                s.tokens
                    .extend_from_slice(&self.guesses[at..at + f.guesses]);
                s.fit_draft(end);
            }
            at += f.guesses;
        }
        fresh.clear();
        self.fresh = fresh;
        Ok((reads, rounds))
    }

    /// The index of the waiting request to admit next, if any, past those
    /// deferred this step.
    fn next_waiting(&self) -> Option<usize> {
        let open = |s: &Sequence| !self.deferred.contains(&s.id);
        match self.config.policy {
            Policy::Fcfs => self.waiting.iter().position(open),
            Policy::LongestPrefix
                if self
                    .waiting
                    .front()
                    .is_some_and(|s| s.passed_over >= LPM_WINDOW && open(s)) =>
            {
                Some(0)
            }
            Policy::LongestPrefix => self
                .waiting
                .iter()
                .take(LPM_WINDOW)
                .enumerate()
                .filter(|(_, s)| open(s))
                .max_by_key(|&(k, s)| (self.cache.match_len(&s.tokens), Reverse(k)))
                .map(|(k, _)| k),
        }
    }

    /// Whether a running sequence still reading its prompt has yet to
    /// compute `SHARED_PREFIX_WAIT` or more of the tokens joining `s` would
    /// compute: the same tokens after the same start. Then `s` had better
    /// wait and take them from the cache. Gives that sequence's index and
    /// how many tokens the two start with in common.
    fn start_is_being_computed(&self, s: &Sequence) -> Option<(usize, usize)> {
        if !self.config.prefix_cache || s.private() {
            return None;
        }
        let worth = self
            .config
            .states
            .map_or(SHARED_PREFIX_WAIT, |c| c.min_tokens);
        self.running
            .iter()
            .enumerate()
            .filter(|(_, o)| !o.private() && o.remaining() > 1)
            .find_map(|(i, o)| {
                let common = s
                    .tokens
                    .iter()
                    .zip(&o.tokens)
                    .take_while(|(a, b)| a == b)
                    .count();
                let ahead = common.saturating_sub(s.computed.max(o.computed));
                // Or it is on its way to a snapshot `s` can start from.
                let stop = common / self.config.page_size * self.config.page_size;
                let coming = stop > s.computed && o.stops.contains(&stop);
                (ahead >= worth || coming).then_some((i, common))
            })
    }

    /// For a recurrent model: has running sequence `i` stop for a snapshot at
    /// the last whole page of the `common` tokens a waiting one starts with
    /// too, in this step if its chunk goes further. Gives the tokens that
    /// takes off the step's plan.
    fn stop_running_at(&mut self, i: usize, common: usize) -> usize {
        let s = &mut self.running[i];
        let stop = common.min(s.tokens.len() - 1) / self.config.page_size * self.config.page_size;
        if self.config.states.is_none() || stop <= s.computed || s.stops.contains(&stop) {
            return 0;
        }
        s.stops.push(stop);
        s.stops.sort_unstable_by_key(|&at| Reverse(at));
        match self.plan.iter_mut().find(|(k, _)| *k == i) {
            Some((_, n)) => {
                let had = *n;
                *n = s.until_stop(had);
                had - *n
            }
            None => 0,
        }
    }

    /// `attach_prefix` for a recurrent model: from the deepest snapshot, with
    /// stops to take new ones where they save the most later (Marconi's two):
    /// where the cached pages end without one, as at least two requests have
    /// that start; and near the prompt's end, for the conversation's next
    /// turn, whose template often changes the last few tokens.
    fn attach_state(&mut self, s: &mut Sequence, whole: usize) {
        let ps = self.config.page_size;
        let worth = self.config.states.map_or(0, |c| c.min_tokens);
        let hit = self.cache.lookup_state(&s.tokens[..whole]);
        for page in hit.pages {
            s.pages.adopt(page);
        }
        s.cached = s.pages.pages().len();
        s.computed = s.cached * ps;
        s.restore = hit.state;
        let mut from = s.computed;
        let end = whole.min(s.prompt_len.saturating_sub(TEMPLATE_TAIL) / ps * ps);
        for stop in [hit.matched, end] {
            if self.config.prefix_cache && stop >= from + worth {
                s.stops.insert(0, stop);
                from = stop;
            }
        }
        s.cached_tokens.get_or_insert(s.computed);
    }

    /// Takes the snapshot `running[i]` has stopped for, if it has: the copy
    /// is made before the next step, while the slot is as it is now.
    fn save_state(&mut self, i: usize) {
        let s = &mut self.running[i];
        if s.stops.last() != Some(&s.computed) {
            return;
        }
        s.stops.pop();
        let page = s.pages.pages()[s.computed / self.config.page_size - 1];
        if let (Some(slot), Some(place)) = (s.slot, self.cache.save_state(page)) {
            self.saves.push((slot, place));
        }
    }

    /// Starts a joining sequence from the longest run of cached pages its
    /// tokens begin with. At least one token is left to compute: the model
    /// must see a token to give the next one.
    /// A sequence with media for its whole prompt takes nothing: its keys
    /// and values depend on the media, which the cache's token keys do not
    /// hold.
    fn attach_prefix(&mut self, s: &mut Sequence) {
        let ps = self.config.page_size;
        let whole = if s.private() {
            0
        } else {
            (s.tokens.len() - 1) / ps * ps
        };
        if self.config.states.is_some() {
            return self.attach_state(s, whole);
        }
        for page in self.cache.lookup(&s.tokens[..whole]) {
            s.pages.adopt(page);
        }
        s.near = self.cache.take_near(s.pages.pages());
        s.cached = s.pages.pages().len();
        s.computed = s.cached * ps;
        // Then part of a page: the cached page after these whose tokens
        // start as the next ones do, copied to a page of its own (a shared
        // system prompt seldom ends on a page boundary).
        if self.config.page_copies && !s.private() {
            let rest = &s.tokens[s.computed..s.tokens.len() - 1];
            let after = s.pages.pages().last().copied();
            if let Some((from, k)) = self.cache.lookup_partial(after, rest) {
                let near = self.cache.hold_near(from);
                let to = self.cache.alloc();
                let near_to = self.cache.near().map(|mut n| n.alloc());
                match (to, near_to) {
                    (Some(to), None | Some(Some(_))) => {
                        s.pages.adopt(to);
                        s.copy_from = Some((from, to));
                        s.computed += k;
                        if let (Some(from), Some(to)) = (near, near_to.flatten()) {
                            s.near.adopt(to);
                            s.near_copy = Some((from, to));
                        }
                    }
                    _ => {
                        for page in [Some(from), to].into_iter().flatten() {
                            self.cache.release(page);
                        }
                        if let Some(mut source) = self.cache.near() {
                            for page in [near, near_to.flatten()].into_iter().flatten() {
                                source.release(page);
                            }
                        }
                    }
                }
            }
        }
        s.cached_tokens.get_or_insert(s.computed);
    }

    /// Hands every page of `running[i]` that has just filled up to the
    /// prefix cache. If the cache already holds a page with the same tokens
    /// after the same pages, the sequence switches to it and frees its copy.
    fn cache_full_pages(&mut self, i: usize) {
        let ps = self.config.page_size;
        let s = &mut self.running[i];
        if s.private() {
            return; // its pages depend on its media (see attach_prefix)
        }
        while (s.cached + 1) * ps <= s.computed {
            let j = s.cached;
            let after = j.checked_sub(1).map(|k| s.pages.pages()[k]);
            let mine = s.pages.pages()[j];
            let used = self
                .cache
                .insert(after, &s.tokens[j * ps..(j + 1) * ps], mine);
            if used != mine {
                s.pages.replace(j, used);
                self.cache.release(mine);
            }
            if let Some(mine) = s.near.get(j) {
                let kept = self.cache.insert_near(used, mine);
                if kept != mine {
                    s.near.replace(j, kept);
                    if let Some(mut near) = self.cache.near() {
                        near.release(mine);
                    }
                }
            }
            s.cached += 1;
        }
    }

    /// Moves the newest running sequence back to the front of the queue and
    /// gives its pages back. Its cached pages stay in the cache, so it is
    /// computed again only from where they end.
    fn preempt_last(&mut self) {
        if let Some(mut s) = self.running.pop() {
            s.release(&mut self.cache, &mut self.free_slots);
            s.preemptions += 1;
            self.waiting.push_front(s);
        }
    }

    /// Runs the planned chunks and leaves one token per chunk in `next`, or
    /// one for each token of a draft and the one before it.
    ///
    /// Each is picked as if there were no draft: from what the model gives
    /// after the text up to there, by the request's own rules and random
    /// numbers. A drafted token counts if it is the one picked, and the first
    /// that is not ends the draft. So the text, and the odds of a sampled
    /// one, are those of a run without drafts.
    /// The logits come back only if a request that finishes its chunk
    /// samples.
    fn run(&mut self, model: &mut dyn BatchLanguageModel) -> Result<(), GenerateError> {
        let moves = self.cache.take_moves();
        if !moves.is_empty() {
            model.move_pages(&moves)?;
        }
        let copies: Vec<(u32, u32)> = self
            .plan
            .iter()
            .filter_map(|&(i, _)| self.running[i].copy_from)
            .collect();
        if !copies.is_empty() {
            model.copy_pages(&copies)?;
            let near: Vec<(u32, u32)> = (self.plan.iter())
                .filter_map(|&(i, _)| self.running[i].near_copy)
                .collect();
            if !near.is_empty() {
                model.copy_near_pages(&near)?;
            }
            for k in 0..self.plan.len() {
                let i = self.plan[k].0;
                if let Some((from, _)) = self.running[i].copy_from.take() {
                    self.cache.release(from);
                }
                let near = self.running[i].near_copy.take();
                if let (Some((from, _)), Some(mut source)) = (near, self.cache.near()) {
                    source.release(from);
                }
            }
        }
        // Snapshots first: a slot freed since the last step may be another's
        // now, and is about to be written.
        let mut states = std::mem::take(&mut self.saves);
        for &(i, _) in &self.plan {
            let s = &mut self.running[i];
            if let (Some(place), Some(slot)) = (s.restore.take(), s.slot) {
                states.push((place, slot));
            }
        }
        if !states.is_empty() {
            model.copy_states(&states)?;
        }
        let mut logits = false;
        let mut ranks = false;
        self.rank.clear();
        self.masked.clear();
        let vocab = model.vocab_size();
        for &(i, n) in &self.plan {
            let s = &mut self.running[i];
            let (drafted, form, thought) = (s.ahead, s.form, s.thought);
            let picks = n == s.remaining() + drafted;
            logits |= picks && (s.sampling.needs_logits() || s.must_go_on());
            // A row after each drafted token, as if the text went so far.
            for ahead in (0..=drafted).rev() {
                s.ahead = ahead;
                logits |= picks && s.forced().is_some();
                let mut mask = NO_MASK;
                if picks && s.sampling.ranks() {
                    ranks = true;
                    mask = s.mask(mask_words(vocab), &mut self.rank.masks, &mut self.masked);
                    if !s.sampling.keeps_logits() {
                        let (row, to) = (self.rank.asks.len(), &mut self.rank.edits);
                        self.sampler
                            .edits(&s.sampling, s.text(), s.prompt_len, vocab, row, to);
                    }
                }
                self.rank
                    .asks
                    .push(RankAsk::new(s.sampling.temperature, mask));
                if ahead > 0 {
                    s.follow(s.tokens[s.tokens.len() - ahead]);
                }
            }
            (s.ahead, s.form, s.thought) = (drafted, form, thought);
        }
        let running = &self.running;
        // A block for each text that goes on after its last known token.
        self.asks.clear();
        let asks = self.plan.iter().map(|&(i, n)| {
            let s = &running[i];
            let ends = n == s.remaining() + s.ahead && s.known.len() == s.ahead;
            ends.then_some(BlockAsk {
                seed: s.sampling.seed,
                greedy: s.sampling.temperature == 0.0,
            })
        });
        self.asks.extend(asks);
        let apart = self.config.near.is_some();
        let chunks: Vec<SeqChunk<'_>> = self
            .plan
            .iter()
            .map(|&(i, n)| {
                let s = &running[i];
                SeqChunk {
                    tokens: &s.tokens[s.computed..s.computed + n],
                    pos: s.computed,
                    pages: s.pages.pages(),
                    near: apart.then_some(s.near.pages()),
                    slot: s.slot.expect("a running sequence holds a slot"),
                    media: s.media_for(n),
                    prompt_len: s.prompt_len,
                    outs: 1 + s.ahead,
                }
            })
            .collect();
        self.next.clear();
        self.next_logprobs.clear();
        if self.config.blocks {
            model.step_blocks(&chunks, &self.asks, &mut self.blocks)?;
            let mut blocks = self.blocks.drain(..);
            for (&(i, n), ask) in self.plan.iter().zip(&self.asks) {
                let s = &mut self.running[i];
                let (drafted, end) = (s.ahead, self.next.len() + s.ahead + 1);
                if n < s.remaining() {
                    self.next.push(0);
                    continue;
                }
                if ask.is_some() {
                    s.known.extend(blocks.next().unwrap_or_default());
                }
                if s.known.len() <= drafted {
                    return Err(GenerateError::Model("a block is missing".to_string()));
                }
                for k in 0..=drafted {
                    s.ahead = drafted - k;
                    // A thought whose time is up ends as elsewhere, and what
                    // would have followed it goes.
                    let token = s.forced().unwrap_or(s.known[k]);
                    self.next.push(token);
                    s.follow(token);
                    if token != s.known[k] {
                        s.known.clear();
                        break;
                    }
                }
                s.ahead = drafted;
                s.known.drain(..(drafted + 1).min(s.known.len()));
                self.next.resize(end, 0);
            }
            return Ok(());
        }
        if !logits {
            self.next.extend_from_slice(model.step(&chunks)?);
            let mut from = 0;
            for &(i, n) in &self.plan {
                let s = &mut self.running[i];
                let end = from + s.ahead;
                if s.sampling.thought.is_some() && n >= s.remaining() {
                    let drafted = s.text().len();
                    for (ahead, &token) in self.next[from..=end].iter().enumerate() {
                        s.follow(token);
                        if s.tokens.get(drafted + ahead) != Some(&token) {
                            break; // the rows after it follow another text
                        }
                    }
                }
                from = end + 1;
            }
            return Ok(());
        }
        // Most tokens are settled by a short list of each row's best; the
        // rest take their whole row.
        let ranked = ranks && model.step_ranked(&chunks, &self.rank, &mut self.ranked)?;
        let mut rows = if ranked {
            Rows::OnDemand(model)
        } else {
            Rows::All(model.step_logits(&chunks)?, vocab)
        };
        let mut from = 0;
        for &(i, n) in &self.plan {
            let s = &mut self.running[i];
            let drafted = s.ahead;
            let end = from + drafted;
            if n < s.remaining() {
                // The chunk stops inside the prompt: no token is wanted.
                self.next.push(0);
                self.next_logprobs.push(None);
                from = end + 1;
                continue;
            }
            for row in from..=end {
                s.ahead = end - row;
                let (token, logprobs) = if ranked && s.sampling.ranks() {
                    let (head, list) = (&self.ranked.heads[row], self.ranked.list(row));
                    let token = match self.sampler.pick(head, list, &s.sampling, &mut s.rng) {
                        Pick::Token(token) => token,
                        Pick::Whole => {
                            let row = s.may_take(rows.row(row)?, &mut self.kept);
                            self.sampler.draw(row, &s.sampling, &mut s.rng)
                        }
                        Pick::Unlisted(point) => {
                            let row = s.may_take(rows.row(row)?, &mut self.kept);
                            let t = s.sampling.temperature;
                            self.sampler.sample_unlisted(row, head, t, point)
                        }
                    };
                    (token, None)
                } else {
                    s.pick_from(rows.row(row)?, &mut self.sampler, &mut self.kept)
                };
                s.follow(token);
                self.next.push(token);
                self.next_logprobs.push(logprobs);
                let agreed = s.ahead > 0 && s.tokens[s.text().len()] == token;
                if !agreed || s.stop.contains(&token) {
                    break; // the rows after it follow another text
                }
            }
            self.next.resize(end + 1, 0);
            self.next_logprobs.resize_with(end + 1, || None);
            s.ahead = drafted;
            from = end + 1;
        }
        Ok(())
    }

    /// Advances every planned sequence, appends the new tokens, and retires
    /// the finished ones, giving their pages back.
    fn apply(&mut self) {
        let (mut from, mut row) = (0, 0);
        self.fresh.clear();
        for k in 0..self.plan.len() {
            let (i, n) = self.plan[k];
            let s = &mut self.running[i];
            let drafted = std::mem::take(&mut s.ahead);
            let pos = s.computed;
            s.computed += n - drafted;
            if s.computed == s.tokens.len() - drafted {
                let draft = s.tokens.split_off(s.computed);
                let mut right = 0;
                loop {
                    let row = from + right;
                    let token = self.next[row];
                    s.tokens.push(token);
                    self.events.push(Event::Token {
                        id: s.id,
                        token,
                        logprobs: self.next_logprobs.get_mut(row).and_then(Option::take),
                    });
                    if draft.get(right) != Some(&token) || s.is_finished() {
                        break;
                    }
                    // It was fed already, where it now stands.
                    s.computed += 1;
                    right += 1;
                }
                if drafted > 0 && !self.config.blocks {
                    let failed = right < drafted && !s.is_finished();
                    self.trust[usize::from(s.by_head)].add(s.expected, right);
                    let luck = s.luck_of_draft();
                    luck.right = luck.right * DRAFT_MEMORY + right as f32;
                    luck.wrong = luck.wrong * DRAFT_MEMORY + f32::from(failed);
                    self.draft_stats.drafts += 1;
                    self.draft_stats.tokens += drafted;
                    self.draft_stats.right += right;
                    if s.by_head {
                        self.draft_stats.head_tokens += drafted;
                        self.draft_stats.head_right += right;
                    }
                }
            }
            // Every token up to `computed` has one after it.
            self.fresh.push(Fresh {
                id: s.id,
                row,
                pos,
                rows: s.computed - pos,
                guesses: 0,
            });
            row += n;
            from += 1 + drafted;
            self.cache_full_pages(i);
            self.save_state(i);
        }
        let mut i = 0;
        while i < self.running.len() {
            if self.running[i].is_finished() {
                let mut s = self.running.remove(i);
                s.release(&mut self.cache, &mut self.free_slots);
                let from = s.prompt_len.saturating_sub(SHARED_PROMPT);
                self.store.add(&s.tokens[from..]);
                self.events.push(Event::Finished {
                    id: s.id,
                    tokens: s.generated().to_vec(),
                    preemptions: s.preemptions,
                    cached_tokens: s.cached_tokens.unwrap_or(0),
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
    use crate::batch::{Piece, PieceKind, media_token};

    fn request(id: usize, prompt: Vec<u32>, max_new: usize) -> Request {
        Request {
            id,
            prompt,
            max_new,
            stop: Vec::new(),
            sampling: SamplingParams::default(),
            media: None,
        }
    }

    /// Allows the tokens `state * 10` to `state * 10 + 9`, then 99 as the end.
    struct Tens;

    impl crate::constraint::Constraint for Tens {
        fn start(&self) -> u32 {
            1
        }
        fn next(&self, state: u32, _: u32) -> u32 {
            state + 1
        }
        fn allowed(&self, state: u32) -> Arc<[u64]> {
            let mut bits = [0u64; 2];
            let tokens = if state < 5 {
                state * 10..state * 10 + 10
            } else {
                99..100
            };
            for t in tokens {
                bits[t as usize / 64] |= 1 << (t % 64);
            }
            Arc::new(bits)
        }
    }

    /// A constrained request picks only what its form allows, greedy or not,
    /// goes on where it was after a preemption, and leaves its neighbours be.
    #[test]
    fn a_form_decides_which_tokens_may_come() {
        for (temperature, pages) in [(0.0, 64), (1.5, 64), (1.5, 7)] {
            let mut m = Counter::new(4, pages);
            let mut s = Scheduler::new(config(&m, false, Policy::Fcfs));
            s.submit(request(0, vec![40, 41], 6)).unwrap();
            for id in 1..4 {
                let mut r = request(id, vec![40 + id as u32; 5], 9);
                r.stop = vec![99];
                r.sampling.temperature = temperature;
                r.sampling.seed = id as u64;
                r.sampling.constraint = Some(crate::constraint::SharedConstraint(Arc::new(Tens)));
                s.submit(r).unwrap();
            }
            let mut preempted = 0;
            while !s.is_idle() {
                for e in s.step(&mut m).unwrap() {
                    if let Event::Finished {
                        id,
                        tokens,
                        preemptions,
                        ..
                    } = e
                    {
                        preempted += preemptions;
                        if *id == 0 {
                            assert_eq!(*tokens, [42, 43, 44, 45, 46, 47]);
                        } else {
                            let tens: Vec<u32> = tokens.iter().map(|t| t / 10).collect();
                            assert_eq!(tens, [1, 2, 3, 4, 9], "{tokens:?}");
                            assert_eq!(tokens[4], 99);
                        }
                    }
                }
            }
            assert_eq!(preempted > 0, pages < 64, "{pages} pages");
        }
    }

    /// A model that ranks its logits gives what one that sends them all
    /// does, and whole rows only to requests that need them.
    #[test]
    fn a_model_that_ranks_its_logits_gives_the_same_tokens() {
        let form = || Some(crate::constraint::SharedConstraint(Arc::new(Tens)));
        let greedy = SamplingParams::default;
        let kinds: Vec<(SamplingParams, bool)> = vec![
            (greedy(), false),
            (
                SamplingParams {
                    constraint: form(),
                    ..greedy()
                },
                false,
            ),
            (
                SamplingParams {
                    min_new: 6,
                    ..greedy()
                },
                false,
            ),
            (
                SamplingParams {
                    constraint: form(),
                    min_new: 3,
                    ..greedy()
                },
                false,
            ),
            (
                SamplingParams {
                    logprobs: Some(2),
                    ..greedy()
                },
                true,
            ),
            (
                SamplingParams {
                    constraint: form(),
                    logprobs: Some(1),
                    ..greedy()
                },
                true,
            ),
            (
                SamplingParams {
                    frequency_penalty: 1.5,
                    ..greedy()
                },
                false,
            ),
            (
                SamplingParams {
                    presence_penalty: 1.0,
                    frequency_penalty: -1.0,
                    ..greedy()
                },
                false,
            ),
            (
                SamplingParams {
                    repetition_penalty: 1.4,
                    constraint: form(),
                    ..greedy()
                },
                false,
            ),
            (
                SamplingParams {
                    logit_bias: vec![(12, 9.0), (47, -100.0)],
                    ..greedy()
                },
                false,
            ),
            (
                SamplingParams {
                    frequency_penalty: 1.5,
                    logprobs: Some(1),
                    ..greedy()
                },
                true,
            ),
            // One token to draw from, whatever the order of the draw.
            (
                SamplingParams {
                    temperature: 0.8,
                    top_k: 1,
                    ..greedy()
                },
                false,
            ),
        ];
        let run = |ranks: bool, picked: &[&SamplingParams]| {
            let mut m = Counter::new(8, 64);
            (m.spread, m.ranks) = (true, ranks);
            let mut s = Scheduler::new(config(&m, false, Policy::Fcfs));
            for (id, sampling) in picked.iter().enumerate() {
                let mut r = request(id, vec![40 + id as u32; 5], 9);
                r.stop = (90..100).collect();
                r.sampling = (*sampling).clone();
                s.submit(r).unwrap();
            }
            let mut events = Vec::new();
            while !s.is_idle() {
                events.extend(s.step(&mut m).unwrap().iter().cloned());
            }
            (events, m.whole_rows)
        };
        let all: Vec<&SamplingParams> = kinds.iter().map(|k| &k.0).collect();
        let (events, whole) = run(true, &all);
        assert_eq!(events, run(false, &all).0);
        assert!(whole > 0);
        for (sampling, needs_rows) in &kinds {
            let (events, whole) = run(true, &[&greedy(), sampling]);
            assert_eq!(events, run(false, &[&greedy(), sampling]).0);
            assert_eq!(whole > 0, *needs_rows, "{sampling:?}");
        }
    }

    /// The counting model would never close its thought: the limit does, and
    /// the count goes on from there. Its neighbours, and a request that
    /// closes it in time, are left alone, preempted or not.
    #[test]
    fn a_thought_at_its_limit_is_closed_for_every_way_a_token_is_picked() {
        let limited = |id: usize, ranks: bool, pages: usize, change: &dyn Fn(&mut Request)| {
            let mut m = Counter::new(4, pages);
            m.ranks = ranks;
            let mut s = Scheduler::new(config(&m, false, Policy::Fcfs));
            for other in 0..3 {
                let r = request(other, vec![other as u32; 3], 9);
                s.submit(r).unwrap();
            }
            let mut r = request(id, vec![40, 41], 9);
            r.sampling.thought = Some(Arc::new(crate::thought::ThoughtLimit {
                most: 3,
                open: 98,
                close: 60,
                inside: true,
                end: vec![70, 60, 20],
            }));
            change(&mut r);
            s.submit(r).unwrap();
            let out = run_all(&mut s, &mut m, 4);
            for (other, (tokens, _)) in out[..3].iter().enumerate() {
                let first = other as u32 + 1;
                assert_eq!(*tokens, (first..first + 9).collect::<Vec<_>>());
            }
            out[id].clone()
        };
        let closed = vec![42, 43, 44, 70, 60, 20, 21, 22, 23];
        for ranks in [false, true] {
            for pages in [64, 9] {
                let get = |change: &dyn Fn(&mut Request)| limited(3, ranks, pages, change);
                let (tokens, preempted) = get(&|_| ());
                assert_eq!(tokens, closed, "ranks {ranks}, {pages} pages");
                assert_eq!(preempted > 0, pages < 64);
                assert_eq!(get(&|r| r.sampling.temperature = 0.7).0, closed);
                assert_eq!(get(&|r| r.sampling.logprobs = Some(2)).0, closed);
                assert_eq!(get(&|r| r.sampling.frequency_penalty = 0.5).0, closed);
                // It closes the thought itself, two tokens in.
                let own = |r: &mut Request| r.prompt = vec![57];
                assert_eq!(get(&own).0, (58..67).collect::<Vec<_>>());
            }
        }
    }

    fn token_event(id: usize, token: u32) -> Event {
        Event::Token {
            id,
            token,
            logprobs: None,
        }
    }

    /// A greedy request may ask for log-probabilities: its tokens stay the
    /// model's own, each comes with them, and its neighbours' come without.
    #[test]
    fn log_probabilities_come_with_the_tokens_of_the_request_that_asked() {
        let mut m = Counter::new(2, 16);
        let mut s = Scheduler::new(config(&m, false, Policy::Fcfs));
        let mut asks = request(0, (0..10).collect(), 3); // its prompt takes 2 steps
        asks.sampling.logprobs = Some(2);
        s.submit(asks).unwrap();
        s.submit(request(1, vec![40], 3)).unwrap();
        let mut seen = [Vec::new(), Vec::new()];
        while !s.is_idle() {
            for e in s.step(&mut m).unwrap() {
                if let Event::Token {
                    id,
                    token,
                    logprobs,
                } = e
                {
                    seen[*id].push((*token, logprobs.clone()));
                }
            }
        }
        let tokens = |i: usize| seen[i].iter().map(|t| t.0).collect::<Vec<_>>();
        assert_eq!((tokens(0), tokens(1)), (vec![10, 11, 12], vec![41, 42, 43]));
        assert!(seen[1].iter().all(|t| t.1.is_none()));
        for (token, l) in &seen[0] {
            let l = l.as_ref().unwrap();
            assert_eq!((l.top.len(), l.top[0].0), (2, *token));
            assert!(l.logprob > -1e-3 && l.top[1].1 < -90.0); // 100 against 0
        }
    }

    /// 16 chats of 325 tokens and a cache that holds all of them, but not
    /// their answers of 32 tokens too (Qwen3.6 27B on an L4, a quarter as
    /// long). A recurrent model's prompts are read in parts, so one that was
    /// preempted joined again as soon as its first part fitted, only to be
    /// preempted again: 3.5 times the tokens were computed.
    #[test]
    fn a_full_cache_does_not_have_prompts_read_twice() {
        for (places, chunk) in [(8, 512), (8, 128), (0, 512), (0, 128)] {
            let mut m = Counter::new(16, 1333);
            if places > 0 {
                m = m.with_places(places);
            }
            m.max_tokens = chunk;
            let mut c = SchedulerConfig::for_model(&m);
            c.max_context = 512;
            if let Some(states) = &mut c.states {
                states.min_tokens = 16;
            }
            let mut s = Scheduler::new(c);
            for id in 0..16 {
                let prompt = (0..325).map(|i| ((i * (id + 3) * 7 + id) % 90) as u32);
                s.submit(request(id, prompt.collect(), 32)).unwrap();
            }
            let out = run_all(&mut s, &mut m, 16);
            assert!(out.iter().all(|(tokens, _)| tokens.len() == 32));
            assert_eq!(m.fed, 16 * (325 + 31), "{places} places, {chunk} a step");
        }
    }

    /// Room is kept for what may come soon, not for all a request may say:
    /// 4 of them may say 2,000 tokens each, in a cache of 1,200.
    #[test]
    fn long_limits_do_not_keep_requests_waiting() {
        let mut m = Counter::new(4, 300);
        m.max_tokens = 64;
        let mut s = Scheduler::new(SchedulerConfig {
            max_context: 1100,
            ..SchedulerConfig::for_model(&m)
        });
        for id in 0..4 {
            s.submit(request(id, vec![id as u32; 10], 1000)).unwrap();
        }
        s.step(&mut m).unwrap();
        assert_eq!(s.running.len(), 4);
    }

    /// Runs until idle; returns each request's tokens and preemption count, by id.
    fn run_all(s: &mut Scheduler, m: &mut Counter, n: usize) -> Vec<(Vec<u32>, usize)> {
        run_all_cached(s, m, n)
            .into_iter()
            .map(|(tokens, preemptions, _)| (tokens, preemptions))
            .collect()
    }

    /// Like `run_all`, with each request's prompt tokens found in the cache.
    fn run_all_cached(
        s: &mut Scheduler,
        m: &mut Counter,
        n: usize,
    ) -> Vec<(Vec<u32>, usize, usize)> {
        let mut out = vec![(Vec::new(), 0, 0); n];
        while !s.is_idle() {
            for e in s.step(m).unwrap() {
                if let Event::Finished {
                    id,
                    tokens,
                    preemptions,
                    cached_tokens,
                } = e
                {
                    out[*id] = (tokens.clone(), *preemptions, *cached_tokens);
                }
            }
        }
        out
    }

    fn config(m: &Counter, prefix_cache: bool, policy: Policy) -> SchedulerConfig {
        SchedulerConfig {
            prefix_cache,
            policy,
            // Sequences join with no room to grow, and are preempted.
            room_to_grow: 0,
            ..SchedulerConfig::for_model(m)
        }
    }

    #[test]
    fn a_shared_start_ending_inside_a_page_is_copied_not_computed() {
        // Prompts share 6 tokens: one page of 4 and half the next. One at a
        // time, the later ones take the first page and copy the second's
        // first 2 tokens; their tokens must be those computed from scratch.
        let shared = [7, 3, 9, 1, 4, 8];
        let prompts: Vec<Vec<u32>> = [vec![2], vec![5, 6], vec![9, 9, 9]]
            .into_iter()
            .map(|tail| shared.iter().copied().chain(tail).collect())
            .collect();
        let run = |prefix_cache: bool| {
            let mut m = Counter::new(1, 16);
            m.kv = Some(vec![u32::MAX; 16 * 4]);
            let mut s = Scheduler::new(config(&m, prefix_cache, Policy::Fcfs));
            assert!(s.config().page_copies);
            for (id, prompt) in prompts.iter().enumerate() {
                s.submit(request(id, prompt.clone(), 5)).unwrap();
            }
            let out = run_all_cached(&mut s, &mut m, 3);
            assert_eq!(s.cache.available(), 16, "every page given back");
            out
        };
        let (cached, computed) = (run(true), run(false));
        let tokens =
            |o: &[(Vec<u32>, usize, usize)]| o.iter().map(|r| r.0.clone()).collect::<Vec<_>>();
        assert_eq!(tokens(&cached), tokens(&computed));
        let hits: Vec<usize> = cached.iter().map(|r| r.2).collect();
        assert_eq!(hits, vec![0, 6, 6]);
    }

    #[test]
    fn near_pages_hold_what_every_window_reaches() {
        // Chats that share starts of any length and go on for turns, with
        // near pages for all of them, for a few windows, and for hardly one:
        // the model checks each token a window reaches, and the answers are
        // those without near pages.
        let mut rng = Rng::new(5);
        let mut below = move |n: usize| (rng.next_u64() % n as u64) as usize;
        let starts: Vec<Vec<u32>> = (0..3)
            .map(|_| (0..5 + below(40)).map(|_| below(9) as u32).collect())
            .collect();
        let prompts: Vec<Vec<u32>> = (0..40)
            .map(|_| {
                let start = &starts[below(3)];
                let mut p = start[..1 + below(start.len())].to_vec();
                p.extend((0..below(12)).map(|_| below(9) as u32));
                p
            })
            .collect();
        let run = |near: Option<(usize, usize)>, pages: usize, cache: bool| {
            let mut m = Counter::new(4, pages);
            m.max_tokens = 10;
            m.kv = Some(vec![u32::MAX; pages * 4]);
            m.near = near
                .map(|(pages, window)| (NearLayout { pages, window }, vec![u32::MAX; pages * 4]));
            let mut s = Scheduler::new(config(&m, cache, Policy::LongestPrefix));
            for (id, prompt) in prompts.iter().enumerate() {
                s.submit(request(id, prompt.clone(), 1 + id % 13)).unwrap();
            }
            let out = run_all_cached(&mut s, &mut m, prompts.len());
            assert_eq!(s.cache.available(), pages, "every page given back");
            assert_eq!(s.cache.near_available(), near.map_or(0, |n| n.0));
            let hits: usize = out.iter().map(|o| o.2).sum();
            let preempted: usize = out.iter().map(|o| o.1).sum();
            let tokens: Vec<Vec<u32>> = out.into_iter().map(|o| o.0).collect();
            (tokens, hits, preempted)
        };
        let (plain, most, _) = run(None, 200, true);
        assert!(most > 100);
        for window in [1, 3, 4, 9, 16] {
            let least = (NearLayout { pages: 0, window }).for_batch(1, 10, 4);
            for near in [200, 4 * least, least] {
                for (pages, cache) in [(200, true), (30, true), (200, false)] {
                    let (tokens, hits, preempted) = run(Some((near, window)), pages, cache);
                    let what = format!("window {window}, {near} of {pages} pages, {cache}");
                    assert_eq!(tokens, plain, "{what}");
                    assert_eq!(hits > 0, cache, "{what}");
                    if near == least && window > 4 && cache {
                        assert!(preempted > 0, "{what}");
                    }
                }
            }
        }
        // Room for a few windows keeps nearly every start.
        let (_, few, _) = run(Some((40, 9)), 200, true);
        assert!(few * 10 > most * 8, "{few} of {most}");
    }

    #[test]
    fn each_running_sequence_keeps_its_own_slot_through_preemptions() {
        // Few pages: sequences are preempted and computed again from position
        // 0, and finished ones hand their slots to new requests.
        let mut m = Counter::new(3, 6);
        m.recurrent = true;
        let mut s = Scheduler::new(config(&m, false, Policy::Fcfs));
        for id in 0..7 {
            s.submit(request(id, vec![id as u32 + 1; 3 + id % 4], 6))
                .unwrap();
        }
        let out = run_all(&mut s, &mut m, 7);
        for (id, (tokens, _)) in out.iter().enumerate() {
            let first = id as u32 + 2;
            assert_eq!(tokens, &(first..first + 6).collect::<Vec<_>>());
        }
        assert!(out.iter().any(|(_, preemptions)| *preemptions > 0));
    }

    #[test]
    fn an_aborted_request_gives_its_pages_back_and_says_nothing_more() {
        let mut m = Counter::new(4, 4); // 4 pages of 4 tokens
        let mut s = Scheduler::new(config(&m, true, Policy::Fcfs));
        s.submit(request(0, vec![1; 6], 8)).unwrap(); // 14 tokens: all 4 pages
        s.submit(request(1, vec![2; 3], 2)).unwrap();
        s.step(&mut m).unwrap();
        assert_eq!((s.running(), s.waiting()), (2, 0));
        assert_eq!(s.open_ids().collect::<Vec<_>>(), vec![0, 1]);
        assert!(s.abort(0));
        assert!(!s.abort(0)); // already gone
        assert!(!s.abort(7)); // never came
        let mut finished = Vec::new();
        while !s.is_idle() {
            for e in s.step(&mut m).unwrap() {
                if let Event::Finished { id, tokens, .. } = e {
                    finished.push((*id, tokens.clone()));
                }
            }
        }
        assert_eq!(finished, vec![(1, vec![3, 4])]);
        // Every page is free again: a request needing all four fits.
        s.submit(request(2, vec![5; 6], 8)).unwrap();
        assert!(s.abort(2)); // a waiting request can go too
        assert!(s.is_idle());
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
        assert_eq!(first, vec![token_event(0, 7)]);
        assert_eq!(m.biggest_step, 8);
        s.step(&mut m).unwrap(); // 7 more prompt tokens: 14 of 20
        let third = s.step(&mut m).unwrap().to_vec(); // the last 6, then a token
        assert!(third.contains(&token_event(1, 20)));
    }

    #[test]
    fn running_out_of_pages_preempts_the_newest_and_it_is_recomputed() {
        // 3 pages of 4 tokens; each request needs 2 (1 prompt + 5 new tokens).
        // Both start on 1 page each; when both cross into a second page only
        // one fits, so the newer is preempted, then runs again from the start.
        let mut m = Counter::new(4, 3);
        let mut s = Scheduler::new(config(&m, true, Policy::LongestPrefix));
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
        assert_eq!(s.cache.available(), 4);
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

    /// vLLM's test_seed, through the scheduler: a seeded request draws the
    /// same tokens alone and in a crowded batch where it is preempted and
    /// computed again, and another seed draws others.
    #[test]
    fn a_seed_gives_the_same_tokens_whatever_else_is_in_the_batch() {
        let sampled = |id: usize, seed: u64| Request {
            sampling: SamplingParams {
                temperature: 1.0,
                top_p: 0.9,
                presence_penalty: 0.3,
                seed,
                ..SamplingParams::default()
            },
            ..request(id, vec![5 + id as u32, 6], 12)
        };
        let alone = |seed: u64| {
            let mut m = Counter::new(4, 16);
            m.spread = true;
            let mut s = Scheduler::new(config(&m, false, Policy::Fcfs));
            s.submit(sampled(0, seed)).unwrap();
            run_all(&mut s, &mut m, 1).remove(0).0
        };
        let by_itself = alone(77);
        assert_eq!(by_itself.len(), 12);
        assert_ne!(by_itself, alone(78));
        // Few pages and slots: the others crowd it out and back in.
        let mut m = Counter::new(3, 9);
        m.spread = true;
        let mut s = Scheduler::new(config(&m, false, Policy::Fcfs));
        for id in 1..4 {
            s.submit(sampled(id, 1000 + id as u64)).unwrap();
        }
        s.submit(sampled(0, 77)).unwrap();
        for id in 4..7 {
            s.submit(request(id, vec![id as u32; 5], 9)).unwrap();
        }
        let out = run_all(&mut s, &mut m, 7);
        assert!(out.iter().any(|(_, p)| *p > 0), "nothing was preempted");
        assert_eq!(out[0].0, by_itself);
    }

    fn with_media(id: usize, prompt: Vec<u32>, max_new: usize, frames: usize) -> Request {
        Request {
            media: Some(Arc::new(Media {
                features: vec![0.5; frames * 2],
                frames,
                bins: 2,
                pieces: Vec::new(),
                whole_prompt: false,
                splits: false,
                places: 0,
            })),
            ..request(id, prompt, max_new)
        }
    }

    #[test]
    fn media_comes_with_the_first_chunk_only_and_nothing_is_cached() {
        // The same 10-token prompt twice, each time with its media: the
        // second computes everything again, because cached pages would hold
        // keys and values made from the first one's media.
        let mut m = Counter::new(2, 16);
        m.max_tokens = 16; // the whole prompt in one step
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        let prompt: Vec<u32> = (0..10).collect();
        for _ in 0..2 {
            let fed = m.fed;
            m.media_steps.clear();
            s.submit(with_media(0, prompt.clone(), 3, 7)).unwrap();
            let out = run_all_cached(&mut s, &mut m, 1);
            assert_eq!(out[0], (vec![10, 11, 12], 0, 0));
            assert_eq!(m.fed - fed, 12);
            let with: Vec<_> = m.media_steps.iter().flatten().collect();
            assert_eq!(with, [&(0, 10, 7)]);
        }
    }

    #[test]
    fn a_prompt_with_media_is_never_split() {
        // Steps of 8 tokens: the first 6-token prompt with media joins; the
        // second waits for a step with room for all of its prompt.
        let mut m = Counter::new(8, 64);
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        assert_eq!(m.max_tokens, 8);
        s.submit(with_media(0, vec![1, 2, 3, 4, 5, 6], 2, 3))
            .unwrap();
        s.submit(with_media(1, vec![11, 12, 13, 14, 15, 16], 2, 3))
            .unwrap();
        let out = run_all_cached(&mut s, &mut m, 2);
        assert_eq!(
            (out[0].0.clone(), out[1].0.clone()),
            (vec![7, 8], vec![17, 18])
        );
        let with: Vec<_> = m.media_steps.iter().flatten().collect();
        assert_eq!(with, [&(0, 6, 3), &(0, 6, 3)]);
        assert!(m.media_steps.iter().all(|step| step.len() <= 1));
        // A prompt longer than any step is refused at once.
        assert!(s.submit(with_media(2, vec![1; 9], 2, 3)).is_err());
    }

    /// A prompt of text around pictures, each `(key, tokens)`.
    fn with_pictures(id: usize, parts: &[Result<u32, (u64, usize)>]) -> Request {
        let (mut prompt, mut pieces) = (Vec::new(), Vec::new());
        for part in parts {
            match *part {
                Ok(token) => prompt.push(token),
                Err((key, tokens)) => {
                    pieces.push(Piece {
                        kind: PieceKind::Picture { wide: 1, high: 1 },
                        from: pieces.len(),
                        key,
                        rows: 1,
                        width: 1,
                        at: prompt.len(),
                        tokens,
                    });
                    prompt.extend((0..tokens).map(|i| media_token(key, i)));
                }
            }
        }
        let media = Media {
            features: vec![0.5; pieces.len()],
            pieces,
            ..Media::default()
        };
        Request {
            media: Some(Arc::new(media)),
            ..request(id, prompt, 2)
        }
    }

    #[test]
    fn a_picture_is_read_in_one_step_with_its_media() {
        // Steps of 8 tokens, of which a chat that answers takes one: 3 tokens
        // and then not the picture's 6, the picture, the rest.
        let mut m = Counter::new(2, 64);
        m.max_tokens = 8;
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        s.submit(with_pictures(
            0,
            &[Ok(1), Ok(2), Ok(3), Err((7, 6)), Ok(4), Ok(5)],
        ))
        .unwrap();
        let out = run_all_cached(&mut s, &mut m, 1);
        assert_eq!(out[0].0, [6, 7]);
        let with: Vec<usize> = m.media_steps.iter().map(Vec::len).collect();
        assert_eq!(with, [0, 1, 0]);
        assert_eq!(m.media_steps[1], [(3, 11, 0)]);
        // No step has room for a longer one beside another chat.
        assert!(s.submit(with_pictures(1, &[Err((7, 8)), Ok(1)])).is_err());
    }

    #[test]
    fn a_picture_that_splits_is_read_in_as_many_steps_as_it_takes() {
        // 3 tokens of text and 5 of the picture's 20, then 8, then 7 and the
        // last of the text; each step with the media, and nothing waits.
        let mut m = Counter::new(2, 64);
        m.max_tokens = 8;
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        let mut r = with_pictures(0, &[Ok(1), Ok(2), Ok(3), Err((7, 20)), Ok(4)]);
        let whole = r.media.take().unwrap();
        assert!(
            s.submit(Request {
                media: Some(whole.clone()),
                ..r.clone()
            })
            .is_err()
        );
        let splits = Media {
            splits: true,
            ..(*whole).clone()
        };
        s.submit(Request {
            media: Some(Arc::new(splits)),
            ..r
        })
        .unwrap();
        let out = run_all_cached(&mut s, &mut m, 1);
        assert_eq!(out[0].0, [5, 6]);
        let with: Vec<usize> = m.media_steps.iter().map(Vec::len).collect();
        assert_eq!(with, [1, 1, 1, 0]);
    }

    #[test]
    fn the_same_picture_is_cached_and_another_is_not() {
        let mut m = Counter::new(2, 64);
        m.max_tokens = 32;
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        let ps = BatchLanguageModel::page_size(&m);
        let parts = |key| [Ok(1), Ok(2), Err((key, 2 * ps)), Ok(3), Ok(4)];
        let mut cached = Vec::new();
        for (key, more) in [(7, 0), (7, 0), (8, 0), (7, 1)] {
            let mut r = with_pictures(0, &parts(key));
            r.prompt.extend((0..more).map(|i| 50 + i));
            m.media_steps.clear();
            s.submit(r).unwrap();
            let out = run_all_cached(&mut s, &mut m, 1);
            let with = m.media_steps.iter().flatten().count();
            cached.push((out[0].2, with));
        }
        // The same prompt again reads the last page's tokens, two of them the
        // picture's, for which the model needs its media; a longer one finds
        // every page with the picture, and needs none.
        assert_eq!(cached, [(0, 1), (2 * ps, 1), (0, 1), (3 * ps, 0)]);
    }

    #[test]
    fn no_draft_holds_a_picture_s_tokens() {
        let mut m = Counter::new(1, 64);
        m.max_tokens = 64;
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        s.submit(with_pictures(
            0,
            &[Ok(1), Ok(2), Ok(3), Err((7, 4)), Ok(1), Ok(2), Ok(3)],
        ))
        .unwrap();
        s.step(&mut m).unwrap();
        let q = &mut s.running[0];
        q.tokens.truncate(q.prompt_len);
        let d = Drafts {
            min_match: 2,
            ..Drafts::default()
        };
        q.draft(&d, &Store::default(), 4);
        assert_eq!(q.ahead, 0);
    }

    #[test]
    fn a_request_that_stops_loops_ends_when_its_text_loops() {
        // The counter writes 1, 2, 3, ... modulo 100: no loop, so it runs to
        // max_new; a prompt ending in 99 then 0 makes it count on.
        let mut m = Counter::new(2, 64);
        m.vocab = 2; // 0, 1, 0, 1, ...: a loop of 2
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        let mut r = request(0, vec![1], 20);
        r.sampling.stop_loops = true;
        s.submit(r).unwrap();
        s.submit(request(1, vec![1], 20)).unwrap();
        let out = run_all_cached(&mut s, &mut m, 2);
        // 0 1 0 1 0 1 0 1: the 2-token run 4 times.
        assert_eq!(out[0].0, [0, 1, 0, 1, 0, 1, 0, 1]);
        assert_eq!(out[1].0.len(), 20);
    }

    #[test]
    fn at_most_max_media_sequences_with_media_join_a_step() {
        let mut m = Counter::new(4, 64);
        m.max_media = 1;
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        for id in 0..3 {
            s.submit(with_media(id, vec![id as u32 * 10], 2, 3))
                .unwrap();
        }
        s.submit(request(3, vec![90], 2)).unwrap();
        let out = run_all_cached(&mut s, &mut m, 4);
        assert_eq!(out[2].0, vec![21, 22]);
        assert!(m.media_steps.iter().all(|step| step.len() <= 1));
        assert_eq!(m.media_steps.iter().flatten().count(), 3);
    }

    #[test]
    fn a_repeated_prompt_computes_only_what_is_not_cached() {
        // A 10-token prompt fills 2 pages of 4. The second time, those 8
        // tokens come from the cache: the model is fed the last 2 prompt
        // tokens and 1 generated token, and gives the same tokens.
        let mut m = Counter::new(2, 16);
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        let prompt: Vec<u32> = (0..10).collect();
        s.submit(request(0, prompt.clone(), 2)).unwrap();
        let first = run_all_cached(&mut s, &mut m, 1);
        let fed = m.fed;
        s.submit(request(0, prompt, 2)).unwrap();
        let second = run_all_cached(&mut s, &mut m, 1);
        assert_eq!(first[0], (vec![10, 11], 0, 0));
        assert_eq!(second[0], (vec![10, 11], 0, 8));
        assert_eq!(m.fed - fed, 3);
    }

    /// A recurrent model with room for `places` snapshots, each to spare at
    /// least 8 tokens, and what it answers with and without them.
    fn recurrent(slots: usize, places: usize) -> (Counter, Scheduler) {
        let mut m = Counter::new(slots, 64).with_places(places);
        m.max_tokens = 64;
        let mut c = SchedulerConfig::for_model(&m);
        c.states.as_mut().unwrap().min_tokens = 8;
        let s = Scheduler::new(c);
        (m, s)
    }

    fn answers(m: &mut Counter, s: &mut Scheduler, prompts: &[Vec<u32>]) -> Vec<(Vec<u32>, usize)> {
        for (id, p) in prompts.iter().enumerate() {
            s.submit(request(id, p.clone(), 6)).unwrap();
        }
        let out = run_all_cached(s, m, prompts.len());
        out.into_iter().map(|(t, _, cached)| (t, cached)).collect()
    }

    fn alone(prompt: &[u32]) -> Vec<u32> {
        let (mut m, mut s) = recurrent(1, 0);
        assert!(!s.config().prefix_cache, "no places, no reuse");
        answers(&mut m, &mut s, &[prompt.to_vec()]).remove(0).0
    }

    #[test]
    fn a_recurrent_model_starts_from_a_snapshot_near_the_prompts_end() {
        // 30 tokens: the snapshot is at the last page of 4 that ends 8 or
        // more before the end, 20. The next turn repeats the prompt but for
        // its last 2 tokens, and leaves one where the two part, at 28.
        let (mut m, mut s) = recurrent(2, 4);
        let first: Vec<u32> = (0..30).collect();
        let next: Vec<u32> = (0..28).chain([70, 71, 72, 73]).collect();
        for (prompt, cached) in [(&first, 0), (&next, 20), (&first, 28)] {
            let got = answers(&mut m, &mut s, std::slice::from_ref(prompt));
            assert_eq!(got, [(alone(prompt), cached)]);
        }
        assert_eq!((m.saved, m.restored), (2, 2));
    }

    #[test]
    fn a_recurrent_model_takes_a_snapshot_where_prompts_part() {
        // Prompts that arrive together: the first stops for the others where
        // the 24 tokens they share end.
        let (mut m, mut s) = recurrent(4, 4);
        let prompts: Vec<Vec<u32>> = (0..4)
            .map(|i| (0..24).chain([50 + i; 9]).collect())
            .collect();
        let got = answers(&mut m, &mut s, &prompts);
        for (k, ((tokens, cached), prompt)) in got.iter().zip(&prompts).enumerate() {
            assert_eq!(tokens, &alone(prompt), "request {k}");
            assert_eq!(*cached, if k == 0 { 0 } else { 24 }, "request {k}");
        }
        // One that comes later and shares 12: their pages are there but no
        // state, so it computes them and leaves one for the next.
        let later: Vec<Vec<u32>> = (0..2)
            .map(|i| (0..12).chain([60 + i; 9]).collect())
            .collect();
        for (prompt, cached) in later.iter().zip([0, 12]) {
            let got = answers(&mut m, &mut s, std::slice::from_ref(prompt));
            assert_eq!(got, [(alone(prompt), cached)]);
        }
    }

    #[test]
    fn a_chat_of_short_turns_leaves_a_snapshot_at_each() {
        // A question of 17 tokens and an answer of 100, turn after turn, with
        // the engine's own distance between snapshots.
        let mut m = Counter::new(4, 4000).with_places(8);
        let mut c = SchedulerConfig::for_model(&m);
        c.max_context = 1000;
        let mut s = Scheduler::new(c);
        let mut chat: Vec<u32> = (0..200).map(|t| t % 50).collect();
        for turn in 0..5 {
            chat.extend((0..17).map(|k| 50 + (turn * 5 + k) % 40));
            s.submit(request(0, chat.clone(), 100)).unwrap();
            let (tokens, _, cached) = run_all_cached(&mut s, &mut m, 1).remove(0);
            // All but the end of the last prompt, its answer and this question,
            // or a few tokens more: from where the answer before it ended.
            let fresh = 8 + 3 + 100 + 17 + 16;
            assert!(
                turn == 0 || cached + fresh >= chat.len(),
                "turn {turn}: {cached} of {} cached",
                chat.len()
            );
            chat.extend(tokens);
        }
    }

    #[test]
    fn many_chats_keep_the_snapshot_of_their_last_turn() {
        // 32 chats after one start, of four turns, with two places each. The
        // template ends a prompt with two tokens that are gone once the
        // answer is part of the chat, so every turn's pages branch off just
        // after the snapshot of the turn before. A step reads a few chats,
        // which come in another order every turn.
        let mut m = Counter::new(32, 2000).with_places(64);
        m.max_tokens = 64;
        let mut c = SchedulerConfig::for_model(&m);
        c.max_context = 256;
        c.states.as_mut().unwrap().min_tokens = 8;
        let mut s = Scheduler::new(c);
        let mut chats: Vec<Vec<u32>> = (0..32).map(|_| (0..40).collect()).collect();
        for turn in 0..4 {
            for (i, chat) in chats.iter_mut().enumerate() {
                let i = i as u32;
                chat.extend((0..14).map(|k| 41 + (i * 7 + turn * 3 + k * (i + 1)) % 50));
            }
            let order: Vec<usize> = (0..32)
                .map(|k| (k * [1, 13, 21, 5][turn as usize] + 7) % 32)
                .collect();
            let prompts: Vec<Vec<u32>> = order
                .iter()
                .map(|&i| chats[i].iter().copied().chain([91, 92]).collect())
                .collect();
            let got = answers(&mut m, &mut s, &prompts);
            let mut short = 0;
            for (&i, (prompt, (tokens, cached))) in order.iter().zip(prompts.iter().zip(got)) {
                // All but the last turn's end and answer and this message.
                let fresh = 8 + 3 + 6 + 14 + 2;
                short += usize::from(turn > 0 && cached + fresh < prompt.len());
                chats[i].extend(tokens);
            }
            assert_eq!(short, 0, "chats of turn {turn} that lost their snapshot");
        }
    }

    #[test]
    fn snapshots_give_the_right_tokens_whatever_is_evicted() {
        // Few slots, places and pages, and prompts with starts in common:
        // states are saved, replaced, restored and lost with their pages.
        let mut m = Counter::new(3, 24).with_places(2);
        m.max_tokens = 16;
        let mut c = SchedulerConfig::for_model(&m);
        c.states.as_mut().unwrap().min_tokens = 4;
        let mut s = Scheduler::new(c);
        let mut seed = 1u64;
        let mut rand = |n: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % n
        };
        let prompts: Vec<Vec<u32>> = (0..60)
            .map(|_| {
                let (start, shared, own) = (rand(3) as u32, 4 + rand(20), 1 + rand(20));
                (0..shared as u32)
                    .map(|t| t * (start + 1) % 90)
                    .chain((0..own).map(|_| rand(90) as u32))
                    .collect()
            })
            .collect();
        let got = answers(&mut m, &mut s, &prompts);
        for (k, ((tokens, _), prompt)) in got.iter().zip(&prompts).enumerate() {
            assert_eq!(tokens, &alone(prompt), "request {k}");
        }
        assert!(m.saved > 4 && m.restored > 4, "{} {}", m.saved, m.restored);
        assert!(got.iter().any(|(_, cached)| *cached > 0));
        assert_eq!(s.free_pages(), 24, "every page can be had again");
    }

    #[test]
    fn requests_sharing_an_uncached_start_wait_for_the_first_to_compute_it() {
        // Four 41-token prompts that share their first 40 tokens arrive
        // together. The first computes them; the others wait a step, then
        // take 40 from the cache and compute one prompt token each.
        for prefix_cache in [true, false] {
            let mut m = Counter::new(4, 64);
            m.max_tokens = 64;
            let mut s = Scheduler::new(config(&m, prefix_cache, Policy::LongestPrefix));
            for id in 0..4 {
                let prompt = (0..40).chain([50 + id as u32]).collect();
                s.submit(request(id, prompt, 2)).unwrap();
            }
            let out = run_all_cached(&mut s, &mut m, 4);
            for (id, (tokens, _, cached)) in out.iter().enumerate() {
                assert_eq!(tokens, &[51 + id as u32, 52 + id as u32]);
                let want = if prefix_cache && id > 0 { 40 } else { 0 };
                assert_eq!(*cached, want, "request {id}, cache {prefix_cache}");
            }
            if prefix_cache {
                // 41 + 1 for the first, 1 + 1 for each of the others.
                assert_eq!(m.fed, 42 + 3 * 2);
                assert_eq!(m.biggest_step, 41);
            }
        }
    }

    #[test]
    fn a_short_shared_start_does_not_make_a_request_wait() {
        // Fewer than SHARED_PREFIX_WAIT tokens in common: both join at once.
        let mut m = Counter::new(2, 64);
        m.max_tokens = 64;
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        s.submit(request(0, (0..20).collect(), 1)).unwrap();
        s.submit(request(1, (0..20).chain([77]).collect(), 1))
            .unwrap();
        s.step(&mut m).unwrap();
        assert_eq!((s.running() + s.waiting(), m.biggest_batch), (0, 2));
    }

    #[test]
    fn a_fully_cached_prompt_still_computes_its_last_token() {
        // An 8-token prompt is exactly 2 pages, but the model must be fed at
        // least one token to give the next, so only the first page is reused.
        let mut m = Counter::new(1, 16);
        let mut s = Scheduler::new(SchedulerConfig::for_model(&m));
        let prompt: Vec<u32> = (20..28).collect();
        for _ in 0..2 {
            s.submit(request(0, prompt.clone(), 1)).unwrap();
        }
        let out = run_all_cached(&mut s, &mut m, 1);
        assert_eq!(out[0], (vec![28], 0, 4));
    }

    #[test]
    fn without_the_cache_everything_is_computed_again() {
        let mut m = Counter::new(2, 16);
        let mut s = Scheduler::new(config(&m, false, Policy::Fcfs));
        let prompt: Vec<u32> = (0..10).collect();
        for _ in 0..2 {
            s.submit(request(0, prompt.clone(), 2)).unwrap();
            assert_eq!(run_all_cached(&mut s, &mut m, 1)[0], (vec![10, 11], 0, 0));
        }
        assert_eq!(m.fed, 2 * 11);
        assert_eq!(s.cache_stats().hit_tokens, 0);
    }

    #[test]
    fn longest_prefix_first_admits_the_request_with_most_cached() {
        // One place in the batch. Request 0 fills the cache with 0..8; then
        // request 1 (nothing cached) and request 2 (8 tokens cached) wait.
        for (policy, first) in [(Policy::Fcfs, 1), (Policy::LongestPrefix, 2)] {
            let mut m = Counter::new(1, 16);
            let mut s = Scheduler::new(config(&m, true, policy));
            s.submit(request(0, (0..9).collect(), 1)).unwrap();
            run_all(&mut s, &mut m, 1);
            s.submit(request(1, (50..55).collect(), 1)).unwrap();
            s.submit(request(2, (0..8).chain([99]).collect(), 1))
                .unwrap();
            let events = s.step(&mut m).unwrap();
            assert!(
                matches!(events[0], Event::Token { id, .. } if id == first),
                "{policy:?}"
            );
        }
    }

    /// A model whose next token depends on the two before it, as its KV cache
    /// has them: what a draft that failed left behind would show.
    struct Pairs {
        kv: Vec<u32>,
        ranks: bool,
        out: Vec<u32>,
        logits: Vec<f32>,
        steps: usize,
        most_outs: usize,
        /// Its head's guesses are the model's own words, but for every
        /// `slips`th; 0 for no head. And the rows of the last step it may read,
        /// (position, token), and those it did in all.
        slips: usize,
        rows: Vec<(usize, u32)>,
        guessed: usize,
        read: usize,
    }

    const PAIRS_VOCAB: usize = 40;

    impl Pairs {
        fn new(pages: usize, ranks: bool) -> Self {
            Self {
                kv: vec![u32::MAX; pages * 4],
                ranks,
                out: Vec::new(),
                logits: Vec::new(),
                steps: 0,
                most_outs: 0,
                slips: 0,
                rows: Vec::new(),
                guessed: 0,
                read: 0,
            }
        }

        fn logits_after(before: u32, token: u32) -> impl Iterator<Item = f32> {
            let mut x = u64::from(before) << 32 | u64::from(token);
            (0..PAIRS_VOCAB).map(move |_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (x >> 40) as f32 / (1u64 << 24) as f32 * 8.0
            })
        }
    }

    impl BatchLanguageModel for Pairs {
        fn vocab_size(&self) -> usize {
            PAIRS_VOCAB
        }
        fn page_size(&self) -> usize {
            4
        }
        fn total_pages(&self) -> usize {
            self.kv.len() / 4
        }
        fn max_batch(&self) -> usize {
            8
        }
        fn max_tokens(&self) -> usize {
            32
        }
        fn max_context(&self) -> usize {
            100
        }
        fn checks_drafts(&self) -> bool {
            true
        }
        fn has_head(&self) -> bool {
            self.slips > 0
        }
        fn draft_ahead(
            &mut self,
            asks: &[HeadAsk<'_>],
            out: &mut Vec<u32>,
        ) -> Result<(), GenerateError> {
            out.clear();
            for a in asks {
                let rows = &self.rows[a.row..][..a.next.len()];
                for (k, &(pos, token)) in rows.iter().enumerate() {
                    assert_eq!(pos, a.pos + k, "a row of another place");
                    let slot = a.pages[pos / 4] as usize * 4 + pos % 4;
                    assert_eq!(self.kv[slot], token, "a row that did not stand");
                    assert!(k == 0 || a.next[k - 1] == token, "not what came next");
                }
                self.read += rows.len();
                let last = a.pos + a.next.len() + a.guesses;
                assert!(a.guesses == 0 || a.pages.len() * 4 >= last - 1);
                let (mut before, mut token) = (rows[rows.len() - 1].1, a.next[rows.len() - 1]);
                for _ in 0..a.guesses {
                    let row: Vec<f32> = Self::logits_after(before, token).collect();
                    self.guessed += 1;
                    let slip = u32::from(self.guessed.is_multiple_of(self.slips));
                    (before, token) = (token, (argmax(&row) + slip) % PAIRS_VOCAB as u32);
                    out.push(token);
                }
            }
            Ok(())
        }
        fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], GenerateError> {
            self.step_logits(chunks)?;
            self.out = self.logits.chunks(PAIRS_VOCAB).map(argmax).collect();
            Ok(&self.out)
        }
        fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], GenerateError> {
            self.steps += 1;
            self.logits.clear();
            let outs = chunks.iter().map(|c| c.outs).sum::<usize>();
            self.most_outs = self.most_outs.max(outs);
            self.rows.clear();
            for c in chunks {
                let at = c.tokens.iter().enumerate();
                self.rows.extend(at.map(|(k, &t)| (c.pos + k, t)));
            }
            assert!(outs <= 8 && chunks.iter().map(|c| c.tokens.len()).sum::<usize>() <= 32);
            for c in chunks {
                let slot = |p: usize| c.pages[p / 4] as usize * 4 + p % 4;
                for (k, &t) in c.tokens.iter().enumerate() {
                    self.kv[slot(c.pos + k)] = t;
                }
                let end = c.pos + c.tokens.len();
                for p in end - c.outs..end {
                    let before = if p > 0 { self.kv[slot(p - 1)] } else { 0 };
                    self.logits
                        .extend(Self::logits_after(before, self.kv[slot(p)]));
                }
            }
            Ok(&self.logits)
        }
        fn step_ranked(
            &mut self,
            chunks: &[SeqChunk<'_>],
            plan: &RankPlan,
            out: &mut Ranked,
        ) -> Result<bool, GenerateError> {
            use crate::rank::{LISTED, rank_row};
            if !self.ranks {
                return Ok(false);
            }
            self.step_logits(chunks)?;
            let rows = self.logits.len() / PAIRS_VOCAB;
            assert_eq!(plan.asks.len(), rows);
            out.resize(rows);
            for e in &plan.edits {
                let x = &mut self.logits[e.at as usize];
                *x = e.apply(*x);
            }
            for (r, a) in plan.asks.iter().enumerate() {
                let row = &self.logits[r * PAIRS_VOCAB..][..PAIRS_VOCAB];
                let list = &mut out.lists[r * LISTED..][..LISTED];
                out.heads[r] = rank_row(row, a.sharpness, plan.mask(r, PAIRS_VOCAB), list);
            }
            Ok(true)
        }
        fn row_logits(&mut self, row: usize) -> Result<&[f32], GenerateError> {
            Ok(&self.logits[row * PAIRS_VOCAB..][..PAIRS_VOCAB])
        }
    }

    /// Never the token whose remainder by 5 is the state's.
    struct Remainders;

    impl crate::constraint::Constraint for Remainders {
        fn start(&self) -> u32 {
            0
        }
        fn next(&self, state: u32, token: u32) -> u32 {
            (state + token) % 5
        }
        fn allowed(&self, state: u32) -> Arc<[u64]> {
            let bits = (0..PAIRS_VOCAB as u32).filter(|t| t % 5 != state);
            Arc::new([bits.fold(0, |b, t| b | 1 << t)])
        }
    }

    /// Requests of every kind: greedy, sampled, penalized, held to a form,
    /// with log-probabilities, stops and a least length.
    fn kinds() -> Vec<Request> {
        let sampled = SamplingParams {
            temperature: 0.4,
            seed: 5,
            ..SamplingParams::default()
        };
        let form = Some(crate::constraint::SharedConstraint(Arc::new(Remainders)));
        let thought = Some(Arc::new(crate::thought::ThoughtLimit {
            most: 25,
            open: 38,
            close: 39,
            inside: true,
            end: vec![5, 6, 39, 5, 6],
        }));
        let sampling = vec![
            SamplingParams::default(),
            sampled.clone(),
            SamplingParams {
                top_p: 0.8,
                top_k: 6,
                ..sampled.clone()
            },
            SamplingParams {
                repetition_penalty: 1.05,
                presence_penalty: 0.2,
                frequency_penalty: 0.02,
                ..sampled.clone()
            },
            SamplingParams {
                frequency_penalty: 0.02,
                ..SamplingParams::default()
            },
            SamplingParams {
                constraint: form.clone(),
                ..SamplingParams::default()
            },
            SamplingParams {
                constraint: form,
                ..sampled.clone()
            },
            SamplingParams {
                logprobs: Some(2),
                ..SamplingParams::default()
            },
            SamplingParams {
                min_new: 30,
                ..sampled.clone()
            },
            SamplingParams::default(),
            SamplingParams {
                thought: thought.clone(),
                ..SamplingParams::default()
            },
            SamplingParams { thought, ..sampled },
        ];
        (sampling.into_iter().enumerate())
            .map(|(id, sampling)| Request {
                stop: if id < 8 { vec![] } else { vec![3, 7, 11, 20] },
                sampling,
                ..request(id, (0..6 + id as u32).map(|k| k * 7 % 40).collect(), 60)
            })
            .collect()
    }

    /// Every request's tokens with their log-probabilities, as they came, and
    /// as the end gave them.
    #[allow(clippy::type_complexity)]
    fn all_of(
        s: &mut Scheduler,
        m: &mut Pairs,
        requests: Vec<Request>,
    ) -> Vec<(Vec<(u32, Option<TokenLogprobs>)>, Vec<u32>)> {
        let mut got = vec![(Vec::new(), Vec::new()); requests.len()];
        for r in requests {
            s.submit(r).unwrap();
        }
        while !s.is_idle() {
            for e in s.step(m).unwrap() {
                match e {
                    Event::Token {
                        id,
                        token,
                        logprobs,
                    } => got[*id].0.push((*token, logprobs.clone())),
                    Event::Finished { id, tokens, .. } => got[*id].1 = tokens.clone(),
                }
            }
        }
        got
    }

    #[test]
    fn drafts_change_no_answer_of_any_kind() {
        let (mut right, mut wrong) = (0, 0);
        for ranks in [false, true] {
            // Room for all, and so little that some are preempted.
            for pages in [400, 45] {
                let run = |drafts| {
                    let mut m = Pairs::new(pages, ranks);
                    let mut c = SchedulerConfig::for_model(&m);
                    assert_eq!(c.drafts, None, "off unless asked for");
                    c.drafts = drafts;
                    let mut s = Scheduler::new(c);
                    let got = all_of(&mut s, &mut m, kinds());
                    (got, m.steps, s.draft_stats())
                };
                let (plain, _, none) = run(None);
                assert_eq!(none, DraftStats::default());
                for (min_match, max) in [(1, 1), (1, 7), (2, 4), (3, 16)] {
                    let (got, _, stats) = run(Some(Drafts {
                        min_match,
                        max,
                        // Time hardly counts: many drafts, wrong ones too.
                        step_cost: 2000,
                        measure: false,
                        ..Drafts::default()
                    }));
                    let what = format!("ranks {ranks}, {pages} pages, {min_match}, {max}");
                    for (id, (g, p)) in got.iter().zip(&plain).enumerate() {
                        assert_eq!(g, p, "request {id}, {what}");
                    }
                    right += stats.right;
                    wrong += stats.tokens - stats.right;
                }
            }
        }
        // Both ways of a draft were taken, often.
        assert!(right > 100 && wrong > 100, "{right} right, {wrong} wrong");
    }

    #[test]
    fn a_text_that_repeats_itself_takes_fewer_steps() {
        let run = |drafts| {
            let mut m = Pairs::new(400, false);
            let mut c = SchedulerConfig::for_model(&m);
            c.drafts = drafts;
            let mut s = Scheduler::new(c);
            let got = all_of(&mut s, &mut m, vec![request(0, vec![1, 2], 90)]);
            (got, m.steps, m.most_outs, s.draft_stats())
        };
        let (plain, slow, _, _) = run(None);
        // Not by the clock: a pause of this machine in a step with a draft would
        // count as what drafts cost, and end them.
        let (got, fast, outs, stats) = run(Some(Drafts {
            measure: false,
            ..Drafts::default()
        }));
        assert_eq!(got, plain);
        // Greedy text of so small a model comes round to a loop.
        assert!(stats.right > 30, "{stats:?}");
        assert_eq!(fast + stats.right, slow, "a step less for each");
        assert!(outs <= 8, "no more results than the model gives");
    }

    #[test]
    fn a_draft_waits_for_room() {
        // Eight sequences fill the step's results: none is left for a draft.
        let mut m = Pairs::new(400, false);
        let mut c = SchedulerConfig::for_model(&m);
        c.drafts = Some(Drafts {
            min_match: 1,
            max: 8,
            measure: false,
            ..Drafts::default()
        });
        let mut s = Scheduler::new(c);
        let requests = (0..8).map(|id| request(id, vec![id as u32, 1], 60));
        all_of(&mut s, &mut m, requests.collect());
        assert_eq!(s.draft_stats(), DraftStats::default());
        assert_eq!(m.most_outs, 8);
    }

    #[test]
    fn a_draft_is_fed_as_far_as_it_is_worth_its_time() {
        assert_eq!(worth(0.5, 1.0, 0.2, 9), (2, 0.75));
        assert_eq!(worth(0.5, 1.0, 0.2, 1), (1, 0.5));
        assert_eq!(worth(0.5, 1.0, 0.6, 9), (0, 0.0));
        // Chances that came true half the time.
        assert_eq!(worth(0.5, 0.5, 0.2, 9), (1, 0.25));
        let mut m = Pairs::new(400, false);
        let mut c = SchedulerConfig::for_model(&m);
        let d = Drafts {
            min_match: 1,
            max: 6,
            step_cost: 20,
            shared: 0,
            head: 0,
            measure: false,
        };
        c.drafts = Some(d);
        let mut s = Scheduler::new(c);
        for id in 0..3 {
            s.submit(request(id, vec![1, 2, 3, 4, 5, 6, 7, 1, 2], 40))
                .unwrap();
        }
        s.step(&mut m).unwrap();
        // Each has five tokens to offer after its last one, a 3.
        let mut feed = |s: &mut Scheduler, past: [(f32, f32); 3], room: usize| {
            s.plan = (0..3).map(|i| (i, 1)).collect();
            s.config.max_tokens = 3 + room;
            s.config.max_batch = 3 + room;
            for (r, (right, wrong)) in s.running.iter_mut().zip(past) {
                // As if the text came round again, whatever the model said.
                *r.tokens.last_mut().unwrap() = 3;
                r.phrases = None;
                r.luck = Luck { right, wrong };
            }
            s.fresh.clear();
            s.add_drafts(&d, &mut m).unwrap();
            let fed: Vec<usize> = s.running.iter().map(|r| r.ahead).collect();
            s.running.iter_mut().for_each(|r| r.cut_draft(0));
            fed
        };
        let (good, bad) = ((60.0, 0.0), (0.0, 30.0));
        assert_eq!(feed(&mut s, [good, good, good], 29), [6, 6, 6]);
        // One that never guesses right gets none beside those that do.
        let fed = feed(&mut s, [good, bad, good], 29);
        assert!(fed[1] == 0 && fed[0] == 6 && fed[2] == 6, "{fed:?}");
        // Short of room, the best guesser comes first.
        assert_eq!(feed(&mut s, [(3.0, 1.0), good, (3.0, 1.0)], 7)[1], 6);
        // Nothing worth its time: none, and it is tried again some day.
        assert_eq!(feed(&mut s, [bad, bad, bad], 29), [0, 0, 0]);
        assert!(s.running[0].luck.wrong < 30.0);
    }

    #[test]
    fn an_answer_drafts_for_the_same_question_after_it() {
        let run = |shared| {
            let mut m = Pairs::new(400, false);
            let mut c = SchedulerConfig::for_model(&m);
            c.prefix_cache = false;
            c.drafts = Some(Drafts {
                min_match: 90, // never from its own text
                shared,
                measure: false,
                ..Drafts::default()
            });
            let mut s = Scheduler::new(c);
            let mut got = Vec::new();
            let mut steps = Vec::new();
            for id in 0..2 {
                let before = m.steps;
                let prompt = (0..12).map(|k| k * 5 % 40).collect();
                got.push(all_of(
                    &mut s,
                    &mut m,
                    vec![Request {
                        id: 0,
                        ..request(id, prompt, 40)
                    }],
                ));
                steps.push(m.steps - before);
            }
            assert_eq!(got[0], got[1], "the same question, the same answer");
            steps
        };
        let alone = run(0);
        assert_eq!(alone[0], alone[1]);
        let shared = run(1000);
        assert_eq!(shared[0], alone[0]);
        assert!(shared[1] * 3 < shared[0], "{shared:?}");
    }

    #[test]
    fn a_heads_drafts_change_no_answer_and_it_reads_every_row() {
        let two = || kinds().into_iter().filter(|r| r.id == 0 || r.id == 9);
        let few = || two().zip(0..).map(|(r, id)| Request { id, ..r }).collect();
        for (requests, pages, slips) in [
            (kinds(), 400, 1000),
            (kinds(), 400, 3),
            (kinds(), 45, 4),
            (kinds(), 400, 1),
            (few(), 400, 1000),
        ] {
            let run = |slips| {
                let mut m = Pairs::new(pages, false);
                m.slips = slips;
                let mut c = SchedulerConfig::for_model(&m);
                c.prefix_cache = false;
                c.drafts = (slips > 0).then(|| Drafts {
                    step_cost: 200,
                    measure: false,
                    ..Drafts::default()
                });
                let mut s = Scheduler::new(c);
                let got = all_of(&mut s, &mut m, requests.clone());
                (got, m.steps, m.read, s.draft_stats())
            };
            let (plain, slow, ..) = run(0);
            let (got, fast, read, stats) = run(slips);
            assert_eq!(got, plain, "{pages} pages, a slip in {slips}");
            assert!(stats.drafts > 0);
            if requests.len() == 2 {
                // It says what the greedy ones will.
                assert!(fast * 2 < slow, "{fast} steps for {slow}, {stats:?}");
                // It reads every token with one after it, but for a request's
                // last step: it is over then.
                let tokens: usize = (requests.iter().zip(&got))
                    .map(|(r, g)| r.prompt.len() + g.1.len() - 1)
                    .sum();
                let unread = 2 * (1 + Drafts::default().head);
                assert!(
                    read <= tokens && read + unread >= tokens,
                    "{read} of {tokens}"
                );
            }
        }
    }

    #[test]
    fn a_head_that_takes_too_long_is_left_alone() {
        // A step with a draft and one round of guesses, in plain steps' time.
        for (guessing, pays) in [(1.1, true), (4.0, false)] {
            let mut m = Pairs::new(400, false);
            m.slips = 3;
            let mut c = SchedulerConfig::for_model(&m);
            c.prefix_cache = false;
            c.drafts = Some(Drafts {
                min_match: 90, // nothing from the text
                shared: 0,
                measure: false,
                ..Drafts::default()
            });
            let mut s = Scheduler::new(c);
            for _ in 0..50 {
                let step = |drafted| Step {
                    tokens: 4,
                    drafted,
                    reads: true,
                    rounds: drafted / 4,
                };
                s.times.add(step(0), 1.0);
                s.times.add(step(4), guessing);
            }
            let requests: Vec<Request> = (0..4)
                .map(|id| request(id, vec![id as u32, 1], 95))
                .collect();
            let got = all_of(&mut s, &mut m, requests.clone());
            assert_eq!(m.guessed > 0, pays, "{guessing}: {}", m.guessed);
            // It gives up reading too.
            let tokens: usize = got.iter().map(|g| g.1.len()).sum();
            assert_eq!(m.read > tokens * 3 / 4, pays, "{} of {tokens}", m.read);
            let mut m = Pairs::new(400, false);
            c.drafts = None;
            assert_eq!(all_of(&mut Scheduler::new(c), &mut m, requests), got);
        }
    }

    #[test]
    fn measured_costs_change_no_answer() {
        let run = |drafts| {
            let mut m = Pairs::new(45, false);
            m.slips = 4;
            let mut c = SchedulerConfig::for_model(&m);
            c.drafts = drafts;
            all_of(&mut Scheduler::new(c), &mut m, kinds())
        };
        assert_eq!(run(Some(Drafts::default())), run(None));
    }
}
