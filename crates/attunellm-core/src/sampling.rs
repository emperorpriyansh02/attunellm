//! Choosing the next token from the logits: greedy, or sampled with
//! temperature, min-p, top-k and top-p, after Hugging Face's repetition
//! penalty and OpenAI's presence and frequency penalties, in vLLM's order.
//! Each request has its own seeded random numbers, so a run can be repeated
//! exactly, whatever else is in the batch.

use std::sync::Arc;

use crate::constraint::SharedConstraint;
use crate::generate::argmax;
use crate::rank::{Candidate, LISTED, LogitEdit, NO_MASK, RankAsk, RankHead, rank_row};
use crate::thought::ThoughtLimit;

/// How one request picks its tokens. The default is greedy decoding.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    /// 0 is greedy; higher spreads the choice over more tokens.
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens; 0 keeps all.
    pub top_k: usize,
    /// Keep the most likely tokens until their probabilities add up to
    /// `top_p`; 1 keeps all.
    pub top_p: f32,
    /// Drop tokens less likely than `min_p` times the most likely one; 0 keeps all.
    pub min_p: f32,
    /// Above 1, makes every token already in the sequence less likely; 1 is off.
    pub repetition_penalty: f32,
    /// OpenAI's: subtracted from the score of every token among the new ones
    /// (not the prompt); 0 is off, negative makes repeats more likely.
    pub presence_penalty: f32,
    /// OpenAI's: subtracted once for each time a token is among the new ones.
    pub frequency_penalty: f32,
    /// OpenAI's: (token, value) added to that token's score before anything
    /// else; tokens outside the vocabulary are ignored.
    pub logit_bias: Vec<(u32, f32)>,
    /// Report each new token's log-probability, and this many of the most
    /// likely tokens'; None reports nothing.
    pub logprobs: Option<usize>,
    /// The seed of this request's random numbers.
    pub seed: u64,
    /// End the request when its new tokens end in a loop (`loop_length`):
    /// a speech model's guard against writing the same piece for ever.
    pub stop_loops: bool,
    /// The form the new tokens must follow; None leaves them free.
    pub constraint: Option<SharedConstraint>,
    /// How long the model may think.
    pub thought: Option<Arc<ThoughtLimit>>,
    /// The request's stop tokens may come only after this many new ones,
    /// where its form leaves another way.
    pub min_new: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
            logprobs: None,
            seed: 0,
            stop_loops: false,
            constraint: None,
            thought: None,
            min_new: 0,
        }
    }
}

/// How many tokens the loop at the end of `tokens` has, or 0 if they do not
/// end in one: the same tokens again and again, one token 6 times, 2 to 8
/// tokens 4 times, or 9 to 80 tokens 3 times (Hima's rule).
pub fn loop_length(tokens: &[u32]) -> usize {
    (1..=80)
        .find(|&size| {
            let times = match size {
                1 => 6,
                2..=8 => 4,
                _ => 3,
            };
            tokens.len() >= size * times && {
                let unit = &tokens[tokens.len() - size..];
                tokens[tokens.len() - size * times..]
                    .chunks_exact(size)
                    .all(|c| c == unit)
            }
        })
        .unwrap_or(0)
}

/// `tokens` without the loop at their end but one copy of what repeats.
pub fn cut_loop(tokens: &[u32]) -> &[u32] {
    let size = loop_length(tokens);
    if size == 0 {
        return tokens;
    }
    let mut end = tokens.len();
    let unit = &tokens[end - size..end];
    while end >= 2 * size && &tokens[end - 2 * size..end - size] == unit {
        end -= size;
    }
    &tokens[..end]
}

impl SamplingParams {
    /// True when the plain argmax of the logits is the answer, so the model
    /// can pick the token itself (on the GPU) without sending the logits back.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 && self.keeps_logits()
    }

    /// True when a row's `RankHead` and list can be enough to pick the
    /// token: no log-probabilities to report, which are of the whole row.
    pub fn ranks(&self) -> bool {
        self.logprobs.is_none()
    }

    /// True when no penalty or bias changes a logit.
    pub fn keeps_logits(&self) -> bool {
        self.repetition_penalty == 1.0
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
            && self.logit_bias.is_empty()
    }

    /// True when picking the token takes the logits themselves.
    pub fn needs_logits(&self) -> bool {
        !self.is_greedy() || self.logprobs.is_some() || self.constraint.is_some()
    }
}

/// A new token's log-probability and the most likely tokens at its place.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprobs {
    pub logprob: f32,
    /// (token, log-probability), most likely first; the lower id on a tie.
    pub top: Vec<(u32, f32)>,
}

/// The log-probabilities the model itself gave: the softmax of its logits
/// before any penalty, bias or temperature, as vLLM reports them. NaN counts
/// as impossible.
pub fn token_logprobs(logits: &[f32], token: u32, top: usize) -> TokenLogprobs {
    let clean = |v: f32| if v.is_nan() { f32::NEG_INFINITY } else { v };
    let max = logits
        .iter()
        .fold(f32::NEG_INFINITY, |m, &v| m.max(clean(v)));
    // In f64: the sum runs over the whole vocabulary.
    let sum: f64 = logits
        .iter()
        .map(|&v| ((clean(v) - max) as f64).exp())
        .sum();
    let of = |v: f32| ((clean(v) - max) as f64 - sum.ln()) as f32;
    let k = top.min(logits.len());
    let mut best = Vec::new();
    if k > 0 {
        best = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (clean(v), i as u32))
            .collect();
        if k < best.len() {
            best.select_nth_unstable_by(k - 1, most_likely_first);
            best.truncate(k);
        }
        best.sort_unstable_by(most_likely_first);
    }
    TokenLogprobs {
        logprob: logits
            .get(token as usize)
            .map_or(f32::NEG_INFINITY, |&v| of(v)),
        top: best.into_iter().map(|(v, t)| (t, of(v))).collect(),
    }
}

/// A small, fast random number generator (SplitMix64). Not for secrets;
/// only to make sampling repeatable from a seed.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number in `[0, 1)`, from the top 24 bits (all an `f32` can hold).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// What `Sampler::pick` makes of a row's list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pick {
    Token(u32),
    /// The list does not settle it: `sample` from the whole row.
    Whole,
    /// The draw fell on a token not listed, at this point among the weights
    /// of those: `sample_unlisted` from the whole row.
    Unlisted(f32),
}

/// Picks tokens from logits. Holds its working memory, so picking a token
/// allocates nothing once it has seen the vocabulary size.
#[derive(Debug, Default)]
pub struct Sampler {
    /// (score, token) for every token still in the running.
    candidates: Vec<(f32, u32)>,
    /// While `edits` runs, one more than where a token's edit is among those
    /// it has made; 0 for tokens without.
    edit_of: Vec<u32>,
    /// `sample`'s own edits, and the row they were made in.
    edits: Vec<LogitEdit>,
    edited: Vec<f32>,
    /// `sample`'s own list of a row's best tokens.
    list: Vec<Candidate>,
}

impl Sampler {
    pub fn new() -> Self {
        Self::default()
    }

    /// The next token after `history` (the prompt, then the `prompt_len`..
    /// new tokens so far), from its `logits`: the one `pick` and
    /// `sample_unlisted` give the same `rng`, where they give one.
    pub fn sample(
        &mut self,
        logits: &[f32],
        params: &SamplingParams,
        history: &[u32],
        prompt_len: usize,
        rng: &mut Rng,
    ) -> u32 {
        if params.is_greedy() {
            return argmax(logits);
        }
        if params.keeps_logits() {
            return self.draw(logits, params, rng);
        }
        self.edit(logits, params, history, prompt_len);
        let row = std::mem::take(&mut self.edited);
        let token = self.draw(&row, params, rng);
        self.edited = row;
        token
    }

    /// `sample` from a row whose penalties and biases are in its logits.
    pub fn draw(&mut self, logits: &[f32], params: &SamplingParams, rng: &mut Rng) -> u32 {
        let mut list = std::mem::take(&mut self.list);
        list.resize(LISTED, Candidate::default());
        let sharpness = RankAsk::new(params.temperature, NO_MASK).sharpness;
        let head = rank_row(logits, sharpness, None, &mut list);
        let pick = self.pick(&head, &list[..head.listed as usize], params, rng);
        self.list = list;
        match pick {
            Pick::Token(token) => return token,
            Pick::Unlisted(point) => {
                return self.sample_unlisted(logits, &head, params.temperature, point);
            }
            Pick::Whole => {}
        }
        let total = self.filter(logits, params);
        // Draw: walk the weights until they pass a random point in [0, total).
        let mut point = rng.next_f32() * total;
        for c in &self.candidates {
            if point < c.0 {
                return c.1;
            }
            point -= c.0;
        }
        self.candidates[self.candidates.len() - 1].1
    }

    /// Adds to `out` what `params` changes in the logits of row `row`, of a
    /// vocabulary of `vocab`: each token with a bias, in the history (the
    /// repetition penalty) or among its new tokens (the other two), once.
    #[allow(clippy::too_many_arguments)]
    pub fn edits(
        &mut self,
        params: &SamplingParams,
        history: &[u32],
        prompt_len: usize,
        vocab: usize,
        row: usize,
        out: &mut Vec<LogitEdit>,
    ) {
        let from = out.len();
        if self.edit_of.len() < vocab {
            self.edit_of.resize(vocab, 0);
        }
        let edit_of = &mut self.edit_of;
        let mut change = |t: u32, f: &dyn Fn(&mut LogitEdit)| {
            if t as usize >= vocab {
                return;
            }
            let at = &mut edit_of[t as usize];
            if *at == 0 {
                out.push(LogitEdit::new((row * vocab) as u32 + t));
                *at = (out.len() - from) as u32;
            }
            f(&mut out[from + *at as usize - 1]);
        };
        for &(t, bias) in &params.logit_bias {
            change(t, &|e| e.bias += bias);
        }
        if params.repetition_penalty != 1.0 {
            for &t in history {
                change(t, &|e| e.repetition = params.repetition_penalty);
            }
        }
        let (presence, frequency) = (params.presence_penalty, params.frequency_penalty);
        if presence != 0.0 || frequency != 0.0 {
            for &t in &history[prompt_len.min(history.len())..] {
                change(t, &|e| e.minus += 1.0); // for now: how often it came
            }
        }
        for e in &mut out[from..] {
            if e.minus > 0.0 {
                e.minus = frequency * e.minus + presence;
            }
            self.edit_of[e.at as usize - row * vocab] = 0;
        }
    }

    /// `logits` with those edits made, into `edited`.
    fn edit(
        &mut self,
        logits: &[f32],
        params: &SamplingParams,
        history: &[u32],
        prompt_len: usize,
    ) {
        let mut edits = std::mem::take(&mut self.edits);
        edits.clear();
        self.edits(params, history, prompt_len, logits.len(), 0, &mut edits);
        self.edited.clear();
        self.edited.extend_from_slice(logits);
        for e in &edits {
            let x = &mut self.edited[e.at as usize];
            *x = e.apply(*x);
        }
        self.edits = edits;
    }

    /// The next token from a row's most likely ones, drawn with the
    /// probabilities `draw` draws with.
    /// `rng` moves on unless the answer is `Whole`.
    pub fn pick(
        &mut self,
        head: &RankHead,
        list: &[Candidate],
        params: &SamplingParams,
        rng: &mut Rng,
    ) -> Pick {
        if head.possible == 0 || !head.max.is_finite() || !head.total.is_finite() {
            return Pick::Whole;
        }
        if params.temperature <= 0.0 {
            return Pick::Token(head.best);
        }
        // Whether every token that may be drawn is among the candidates, and
        // the weight of all that may be.
        let mut all = list.len() == head.possible as usize;
        let mut total = head.total;
        self.candidates.clear();
        self.candidates
            .extend(list.iter().map(|c| (c.logit, c.token)));
        // Lists come in no order: the draw needs one, the same every time.
        self.candidates.sort_unstable_by(most_likely_first);
        if params.top_k > 0 && params.top_k < head.possible as usize {
            if params.top_k > list.len() {
                return Pick::Whole;
            }
            self.candidates.truncate(params.top_k);
            all = true;
        }
        for c in &mut self.candidates {
            c.0 = ((c.0 - head.max) / params.temperature).exp();
        }
        if params.min_p > 0.0 {
            if !all && (-head.reach / params.temperature).exp() >= params.min_p {
                return Pick::Whole;
            }
            self.candidates.retain(|c| c.0 >= params.min_p);
            all = true;
        }
        let mut listed: f32 = self.candidates.iter().map(|c| c.0).sum();
        if all {
            total = listed;
        }
        if params.top_p < 1.0 {
            let target = params.top_p * total;
            if !all && listed < target {
                return Pick::Whole;
            }
            let mut kept = 0.0;
            let run = self.candidates.iter().position(|c| {
                kept += c.0;
                kept >= target
            });
            if let Some(last) = run {
                self.candidates.truncate(last + 1);
                listed = kept;
            }
            (total, all) = (listed, true);
        }
        let mut point = rng.next_f32() * total;
        for c in &self.candidates {
            if point < c.0 {
                return Pick::Token(c.1);
            }
            point -= c.0;
        }
        match self.candidates.last() {
            Some(c) if all => Pick::Token(c.1),
            _ => Pick::Unlisted(point),
        }
    }

    /// The token at `point` among the weights of those not listed, from all
    /// of the row's `logits` (minus infinity for those it may not take).
    pub fn sample_unlisted(
        &self,
        logits: &[f32],
        head: &RankHead,
        temperature: f32,
        mut point: f32,
    ) -> u32 {
        let mut last = head.best;
        for (t, &x) in logits.iter().enumerate() {
            // As `rank_row` lists them.
            if x > f32::NEG_INFINITY && head.max - x >= head.reach {
                let weight = ((x - head.max) / temperature).exp();
                if weight > 0.0 {
                    last = t as u32;
                    if point < weight {
                        break;
                    }
                    point -= weight;
                }
            }
        }
        last
    }

    /// What `sample` draws from: (weight, token) of every token it may
    /// pick, weights not summing to 1; one token of weight 1 when greedy.
    pub fn distribution(
        &mut self,
        logits: &[f32],
        params: &SamplingParams,
        history: &[u32],
        prompt_len: usize,
    ) -> &[(f32, u32)] {
        self.edit(logits, params, history, prompt_len);
        let row = std::mem::take(&mut self.edited);
        self.filter(&row, params);
        self.edited = row;
        &self.candidates
    }

    /// Leaves in `candidates` the tokens that may be drawn with their
    /// weights, and returns their total: temperature (0: the best token
    /// alone), then min-p, top-k and top-p.
    fn filter(&mut self, logits: &[f32], params: &SamplingParams) -> f32 {
        // Every token, NaN counted as impossible.
        self.candidates.clear();
        self.candidates.extend(
            logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (if v.is_nan() { f32::NEG_INFINITY } else { v }, i as u32)),
        );
        if params.temperature <= 0.0 {
            let best = self.best();
            self.candidates.clear();
            self.candidates.push((1.0, best));
            return 1.0;
        }
        let k = params.top_k;
        if k > 0 && k < self.candidates.len() {
            self.candidates
                .select_nth_unstable_by(k - 1, most_likely_first);
            self.candidates.truncate(k);
        }
        // Softmax of score / temperature; the scores become weights, the best
        // weighing 1. No sort: the draw works in any order.
        let max = self
            .candidates
            .iter()
            .fold(f32::NEG_INFINITY, |m, c| m.max(c.0));
        let mut total = 0.0;
        for c in &mut self.candidates {
            c.0 = ((c.0 - max) / params.temperature).exp();
            total += c.0;
        }
        // Min-p: against the best token's weight, 1. It and top-k each keep
        // a run of the most likely tokens, so their order does not matter.
        if params.min_p > 0.0 {
            self.candidates.retain(|c| c.0 >= params.min_p);
            total = self.candidates.iter().map(|c| c.0).sum();
        }
        if params.top_p < 1.0 {
            total = self.keep_top_p(params.top_p * total);
        }
        total
    }

    /// Top-p: keeps the shortest run of most likely candidates whose weights
    /// reach `target`, and returns their total. Sorting all 49,152 tokens of a
    /// vocabulary for every request would cost milliseconds, so it sorts only
    /// the best 64, then the best 256, 1,024, … until the run is found; each
    /// round costs one pass over the candidates.
    fn keep_top_p(&mut self, target: f32) -> f32 {
        let len = self.candidates.len();
        let mut k = len.min(64);
        loop {
            if k < len {
                self.candidates
                    .select_nth_unstable_by(k - 1, most_likely_first);
            }
            self.candidates[..k].sort_unstable_by(most_likely_first);
            let mut kept = 0.0;
            for i in 0..k {
                kept += self.candidates[i].0;
                if kept >= target {
                    self.candidates.truncate(i + 1);
                    return kept;
                }
            }
            if k == len {
                return kept; // rounding kept the sum just below the target: keep all
            }
            k = (k * 4).min(len);
        }
    }

    /// The candidate with the highest score; on a tie the lower token id.
    fn best(&self) -> u32 {
        let mut best = self.candidates[0];
        for &c in &self.candidates[1..] {
            if c.0 > best.0 {
                best = c;
            }
        }
        best.1
    }
}

/// Orders candidates most likely first; on a tie the lower token id first.
fn most_likely_first(a: &(f32, u32), b: &(f32, u32)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One edit a token, whatever asks for it, and none left for the next row.
    #[test]
    fn edits_gather_what_changes_each_logit() {
        let params = SamplingParams {
            repetition_penalty: 2.0,
            presence_penalty: 1.0,
            frequency_penalty: -1.0,
            logit_bias: vec![(5, 3.0), (99, 1.0)],
            ..SamplingParams::default()
        };
        let (mut s, mut out) = (Sampler::new(), Vec::new());
        for row in 0..2 {
            // Prompt 4 5; new 5 6 6 6.
            s.edits(&params, &[4, 5, 5, 6, 6, 6], 2, 10, row, &mut out);
        }
        let edit = |at, bias, minus| LogitEdit {
            at,
            bias,
            repetition: 2.0,
            minus,
        };
        let first = [edit(5, 3.0, 0.0), edit(4, 0.0, 0.0), edit(6, 0.0, -2.0)];
        let second = first.map(|e| LogitEdit { at: e.at + 10, ..e });
        assert_eq!(out, [first, second].concat());
        assert_eq!(first[0].apply(1.0), 2.0); // (1 + 3) / 2
        assert_eq!(first[2].apply(-1.0), 0.0); // -1 * 2 + 2
    }

    /// How often `pick` (or what it asks for) draws each token of `logits`.
    fn shares(logits: &[f32], params: &SamplingParams, room: usize) -> (Vec<f32>, usize) {
        let mut list = vec![Candidate::default(); room];
        let ask = crate::rank::RankAsk::new(params.temperature, 0);
        let head = crate::rank::rank_row(logits, ask.sharpness, None, &mut list);
        list.truncate(head.listed as usize);
        let (mut s, mut rng) = (Sampler::new(), Rng::new(7));
        let (mut counts, mut whole, n) = (vec![0.0; logits.len()], 0, 200_000);
        for _ in 0..n {
            let token = match s.pick(&head, &list, params, &mut rng) {
                Pick::Token(t) => t,
                Pick::Unlisted(point) => {
                    s.sample_unlisted(logits, &head, params.temperature, point)
                }
                Pick::Whole => {
                    whole += 1;
                    s.sample(logits, params, &[], 0, &mut rng)
                }
            };
            counts[token as usize] += 1.0 / n as f32;
        }
        (counts, whole)
    }

    /// A list, long or short, gives the odds the whole row does.
    #[test]
    fn a_pick_from_a_list_has_the_odds_of_the_whole_row() {
        let logits = [1.0, 3.0, 2.5, 0.0, 2.9, f32::NAN, -1.0, 2.5, -40.0, 1.9];
        for (temperature, top_k, top_p, min_p) in [
            (1.0, 0, 1.0, 0.0),
            (2.0, 0, 1.0, 0.0),
            (0.7, 0, 0.8, 0.0),
            (1.5, 3, 1.0, 0.0),
            (1.5, 5, 0.7, 0.0),
            (1.0, 0, 1.0, 0.3),
            (1.0, 4, 0.9, 0.1),
        ] {
            let params = SamplingParams {
                temperature,
                top_k,
                top_p,
                min_p,
                ..Default::default()
            };
            let mut s = Sampler::new();
            let mut want = vec![0.0; logits.len()];
            let odds = s.distribution(&logits, &params, &[], 0).to_vec();
            let total: f32 = odds.iter().map(|c| c.0).sum();
            for (w, t) in odds {
                want[t as usize] = w / total;
            }
            for room in [2, 4, 100] {
                let (got, whole) = shares(&logits, &params, room);
                for (t, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!((g - w).abs() < 0.006, "{params:?} {room}: {t} {g} {w}");
                }
                assert!(room < 100 || whole == 0, "{params:?}: {whole} whole rows");
            }
        }
    }

    #[test]
    fn a_greedy_pick_is_the_best_token() {
        let head = RankHead {
            max: 2.0,
            best: 9,
            total: 700.0,
            possible: 700,
            ..Default::default()
        };
        let (mut s, mut rng) = (Sampler::new(), Rng::new(1));
        let greedy = SamplingParams::default();
        assert_eq!(s.pick(&head, &[], &greedy, &mut rng), Pick::Token(9));
        let none = RankHead::default();
        assert_eq!(s.pick(&none, &[], &greedy, &mut rng), Pick::Whole);
    }

    #[test]
    fn loops_are_found_and_cut_as_hima_does() {
        assert_eq!(loop_length(&[1, 2, 7, 7, 7, 7, 7, 7]), 1);
        assert_eq!(loop_length(&[7, 7, 7, 7, 7]), 0); // 5 times is not yet a loop
        assert_eq!(loop_length(&[9, 3, 4, 3, 4, 3, 4, 3, 4]), 2);
        assert_eq!(loop_length(&[1, 2, 3, 1, 2, 3]), 0);
        assert_eq!(cut_loop(&[1, 2, 7, 7, 7, 7, 7, 7]), &[1, 2, 7]);
        assert_eq!(cut_loop(&[9, 3, 4, 3, 4, 3, 4, 3, 4]), &[9, 3, 4]);
        assert_eq!(cut_loop(&[1, 2, 3]), &[1, 2, 3]);
        // A run of 10 three times is a loop; twice is not.
        let unit: Vec<u32> = (10..20).collect();
        let twice = [vec![1], unit.clone(), unit.clone()].concat();
        assert_eq!(loop_length(&twice), 0);
        let thrice = [twice.clone(), unit.clone()].concat();
        assert_eq!(loop_length(&thrice), 10);
        assert_eq!(cut_loop(&thrice), [vec![1], unit].concat().as_slice());
    }

    fn sampled(temperature: f32) -> SamplingParams {
        SamplingParams {
            temperature,
            ..SamplingParams::default()
        }
    }

    #[test]
    fn the_default_is_greedy_and_picks_the_argmax() {
        let p = SamplingParams::default();
        assert!(p.is_greedy());
        let mut s = Sampler::new();
        assert_eq!(
            s.sample(&[0.1, 2.0, 2.0, -1.0], &p, &[], 0, &mut Rng::new(1)),
            1
        );
    }

    #[test]
    fn the_same_seed_gives_the_same_tokens() {
        let logits = [1.0, 1.1, 0.9, 1.05, 1.0];
        let draw = |seed| {
            let mut s = Sampler::new();
            let mut rng = Rng::new(seed);
            (0..20)
                .map(|_| s.sample(&logits, &sampled(1.0), &[], 0, &mut rng))
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(7), draw(7));
        assert_ne!(draw(7), draw(8));
    }

    #[test]
    fn tokens_are_drawn_in_proportion_to_their_softmax() {
        // Probabilities 1/4 and 3/4.
        let logits = [0.0, 3f32.ln()];
        let mut s = Sampler::new();
        let mut rng = Rng::new(42);
        let ones = (0..20_000)
            .filter(|_| s.sample(&logits, &sampled(1.0), &[], 0, &mut rng) == 1)
            .count();
        let share = ones as f64 / 20_000.0;
        assert!((share - 0.75).abs() < 0.01, "share of token 1: {share}");
    }

    #[test]
    fn top_k_one_and_a_tiny_top_p_keep_only_the_best_token() {
        let logits = [0.5, 0.4, 0.6, 0.1];
        let mut s = Sampler::new();
        let mut rng = Rng::new(3);
        for _ in 0..50 {
            let k1 = SamplingParams {
                top_k: 1,
                ..sampled(5.0)
            };
            let p_tiny = SamplingParams {
                top_p: 0.01,
                ..sampled(5.0)
            };
            assert_eq!(s.sample(&logits, &k1, &[], 0, &mut rng), 2);
            assert_eq!(s.sample(&logits, &p_tiny, &[], 0, &mut rng), 2);
        }
    }

    #[test]
    fn top_k_never_picks_outside_the_k_best() {
        let logits = [5.0, 4.0, 3.0, 2.0, 1.0];
        let mut s = Sampler::new();
        let mut rng = Rng::new(9);
        let k2 = SamplingParams {
            top_k: 2,
            ..sampled(100.0)
        };
        for _ in 0..200 {
            assert!(s.sample(&logits, &k2, &[], 0, &mut rng) < 2);
        }
    }

    #[test]
    fn the_repetition_penalty_applies_once_per_token() {
        // Token 0 was seen twice: 1.0 / 2 = 0.5 once (not 0.25), so token 1
        // (0.9) wins, but token 2's -0.2 × 2 = -0.4 stays below both.
        let logits = [1.0, 0.9, -0.2];
        let p = SamplingParams {
            repetition_penalty: 2.0,
            ..SamplingParams::default()
        };
        assert!(!p.is_greedy());
        let mut s = Sampler::new();
        assert_eq!(s.sample(&logits, &p, &[0, 0, 2], 0, &mut Rng::new(1)), 1);
        assert_eq!(s.sample(&[0.4, 0.9], &p, &[1, 1], 0, &mut Rng::new(1)), 1); // 0.45 > 0.4
    }

    #[test]
    fn top_p_keeps_exactly_the_shortest_run_that_reaches_p() {
        // 300 tokens: token i has weight proportional to 300 - i once softmaxed
        // at temperature 1 (logit ln(300 - i)). The best 100 hold
        // (300 + 201) × 100 / 2 = 25,050 of 45,150, 55.5%: with top_p 0.55
        // every draw is below 100 and some land in the 90s, so the run is
        // found past the first 64 (in the second round of the search).
        let logits: Vec<f32> = (0..300).map(|i| ((300 - i) as f32).ln()).collect();
        let p = SamplingParams {
            top_p: 0.55,
            ..sampled(1.0)
        };
        let mut s = Sampler::new();
        let mut rng = Rng::new(4);
        let draws: Vec<u32> = (0..5_000)
            .map(|_| s.sample(&logits, &p, &[], 0, &mut rng))
            .collect();
        assert!(draws.iter().all(|&t| t < 100));
        assert!(draws.iter().any(|&t| t >= 90));
    }

    /// The probabilities a request draws from, the slow and obvious way:
    /// every token sorted (most likely first, the lower id on a tie), then
    /// each step of vLLM's sampler in its order. Repetition over the whole
    /// sequence, presence and frequency over the new tokens; temperature;
    /// min-p against the most likely token; top-k; top-p over what is left.
    /// Returns (token, probability) most likely first, and whether the
    /// top-p cut was close enough to its target that rounding may move it.
    fn reference(
        logits: &[f32],
        p: &SamplingParams,
        history: &[u32],
        prompt_len: usize,
    ) -> (Vec<(u32, f64)>, bool) {
        let mut scores: Vec<f64> = logits
            .iter()
            .map(|&v| {
                if v.is_nan() {
                    f64::NEG_INFINITY
                } else {
                    v as f64
                }
            })
            .collect();
        for &(t, bias) in &p.logit_bias {
            if let Some(s) = scores.get_mut(t as usize) {
                *s += bias as f64;
            }
        }
        let mut seen = vec![false; scores.len()];
        for &t in history {
            let t = t as usize;
            if t < scores.len() && !seen[t] {
                seen[t] = true;
                let r = p.repetition_penalty as f64;
                scores[t] = if scores[t] > 0.0 {
                    scores[t] / r
                } else {
                    scores[t] * r
                };
            }
        }
        let mut count = vec![0usize; scores.len()];
        for &t in &history[prompt_len.min(history.len())..] {
            if (t as usize) < scores.len() {
                count[t as usize] += 1;
            }
        }
        for (s, &c) in scores.iter_mut().zip(&count) {
            if c > 0 {
                *s -= p.frequency_penalty as f64 * c as f64 + p.presence_penalty as f64;
            }
        }
        let mut order: Vec<u32> = (0..scores.len() as u32).collect();
        order.sort_by(|&a, &b| {
            scores[b as usize]
                .total_cmp(&scores[a as usize])
                .then(a.cmp(&b))
        });
        if p.temperature <= 0.0 {
            return (vec![(order[0], 1.0)], false);
        }
        let max = scores[order[0] as usize];
        let mut kept: Vec<(u32, f64)> = order
            .iter()
            .map(|&t| (t, ((scores[t as usize] - max) / p.temperature as f64).exp()))
            .filter(|&(_, w)| w >= p.min_p as f64)
            .collect();
        if p.top_k > 0 {
            kept.truncate(p.top_k);
        }
        let total: f64 = kept.iter().map(|k| k.1).sum();
        let mut near = false;
        if p.top_p < 1.0 {
            let target = p.top_p as f64 * total;
            let mut sum = 0.0;
            let mut cut = kept.len();
            for (i, k) in kept.iter().enumerate() {
                sum += k.1;
                if sum >= target {
                    cut = i + 1;
                    near = (sum - target).abs() < 1e-4 * total
                        || (sum - k.1 - target).abs() < 1e-4 * total;
                    break;
                }
            }
            kept.truncate(cut);
        }
        let total: f64 = kept.iter().map(|k| k.1).sum();
        (
            kept.into_iter().map(|(t, w)| (t, w / total)).collect(),
            near,
        )
    }

    /// vLLM's test_topk_impl_equivalence, widened: thousands of seeded
    /// cases (vocabularies of 1 to 3,000 with tied scores, NaN and -inf;
    /// every option on and off) give exactly the reference's tokens and,
    /// within rounding, its probabilities.
    #[test]
    fn the_distribution_is_the_references_for_every_option() {
        let mut rng = Rng::new(2026);
        let mut s = Sampler::new();
        let mut near_cuts = 0;
        for case in 0..3000 {
            let vocab = 1 + (rng.next_u64() % 3000) as usize;
            // Scores on a grid of 0.25 so ties are common.
            let mut logits: Vec<f32> = (0..vocab)
                .map(|_| (rng.next_u64() % 64) as f32 * 0.25 - 8.0)
                .collect();
            if vocab > 4 && case % 5 == 0 {
                logits[1] = f32::NAN;
                logits[3] = f32::NEG_INFINITY;
            }
            // Each option on half the time, at a random strength.
            let mut pick = |off: f32, lo: f32, span: f32| {
                if rng.next_u64().is_multiple_of(2) {
                    off
                } else {
                    lo + rng.next_f32() * span
                }
            };
            let temperature = pick(0.0, 0.05, 1.95);
            let top_p = pick(1.0, 0.01, 0.98);
            let min_p = pick(0.0, 0.0, 0.5);
            let repetition_penalty = pick(1.0, 0.5, 1.5);
            let presence_penalty = pick(0.0, -2.0, 4.0);
            let frequency_penalty = pick(0.0, -2.0, 4.0);
            let top_k = if rng.next_u64().is_multiple_of(2) {
                0
            } else {
                1 + (rng.next_u64() % 50) as usize
            };
            // Up to 3 biased tokens, on the scores' grid so ties stay ties.
            let logit_bias = (0..rng.next_u64() % 4)
                .map(|_| {
                    let t = (rng.next_u64() % (vocab as u64 + 1)) as u32;
                    (t, (rng.next_u64() % 33) as f32 * 0.25 - 4.0)
                })
                .collect();
            let p = SamplingParams {
                logit_bias,
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty,
                presence_penalty,
                frequency_penalty,
                ..SamplingParams::default()
            };
            let len = (rng.next_u64() % 40) as usize;
            let history: Vec<u32> = (0..len)
                .map(|_| (rng.next_u64() % (vocab as u64 + 2)) as u32) // a few out of range
                .collect();
            let prompt_len = (rng.next_u64() % (len as u64 + 1)) as usize;
            let (want, near) = reference(&logits, &p, &history, prompt_len);
            if logits.iter().all(|v| !v.is_finite()) {
                continue;
            }
            let got = s.distribution(&logits, &p, &history, prompt_len).to_vec();
            if near {
                near_cuts += 1;
                // Only the last token of the top-p run may differ.
                assert!(got.len().abs_diff(want.len()) <= 1, "case {case}: {p:?}");
                continue;
            }
            let mut got_tokens: Vec<u32> = got.iter().map(|g| g.1).collect();
            let mut want_tokens: Vec<u32> = want.iter().map(|w| w.0).collect();
            got_tokens.sort_unstable();
            want_tokens.sort_unstable();
            assert_eq!(got_tokens, want_tokens, "case {case}: {p:?}, vocab {vocab}");
            let total: f64 = got.iter().map(|g| g.0 as f64).sum();
            for &(w, t) in &got {
                let want_p = want.iter().find(|x| x.0 == t).unwrap().1;
                let got_p = w as f64 / total;
                assert!(
                    (got_p - want_p).abs() < 1e-5,
                    "case {case}: token {t} {got_p} vs {want_p}, {p:?}"
                );
            }
        }
        assert!(near_cuts < 30, "{near_cuts} cases at a top-p boundary");
    }

    #[test]
    fn min_p_drops_tokens_below_its_share_of_the_best() {
        // Probabilities 0.5, 0.3, 0.15, 0.05: min_p 0.2 keeps tokens at
        // 0.1 and above (0.2 × 0.5), so token 3 is never drawn and token 2 is.
        let logits: Vec<f32> = [0.5f32, 0.3, 0.15, 0.05].iter().map(|p| p.ln()).collect();
        let p = SamplingParams {
            min_p: 0.2,
            ..sampled(1.0)
        };
        let mut s = Sampler::new();
        let mut rng = Rng::new(8);
        let draws: Vec<u32> = (0..4000)
            .map(|_| s.sample(&logits, &p, &[], 0, &mut rng))
            .collect();
        assert!(!draws.contains(&3));
        assert!(draws.contains(&2));
    }

    #[test]
    fn presence_and_frequency_count_only_the_new_tokens() {
        // Prompt [2]; new tokens [0, 0, 1]. Frequency 0.3 and presence 0.5:
        // token 0 at 1 - 0.6 - 0.5 = -0.1, token 1 at 1 - 0.3 - 0.5 = 0.2,
        // token 2 (only in the prompt) stays at 1 and wins, greedily.
        let p = SamplingParams {
            presence_penalty: 0.5,
            frequency_penalty: 0.3,
            ..SamplingParams::default()
        };
        assert!(!p.is_greedy());
        let mut s = Sampler::new();
        let history = [2, 0, 0, 1];
        assert_eq!(
            s.sample(&[1.0, 1.0, 1.0], &p, &history, 1, &mut Rng::new(1)),
            2
        );
        let d = s.distribution(&[1.0, 1.0, 1.0], &p, &history, 1).to_vec();
        assert_eq!(d.len(), 1);
        // Negative penalties make repeats more likely: token 0 wins.
        let p = SamplingParams {
            frequency_penalty: -1.0,
            ..SamplingParams::default()
        };
        assert_eq!(
            s.sample(&[1.0, 1.0, 1.0], &p, &history, 1, &mut Rng::new(1)),
            0
        );
    }

    #[test]
    fn logit_bias_moves_a_greedy_pick_and_bans_a_token() {
        let pick = |bias: Vec<(u32, f32)>| {
            let p = SamplingParams {
                logit_bias: bias,
                ..SamplingParams::default()
            };
            Sampler::new().sample(&[1.0, 3.0, 2.0], &p, &[], 0, &mut Rng::new(1))
        };
        assert_eq!(pick(vec![]), 1);
        assert_eq!(pick(vec![(1, -100.0)]), 2);
        assert_eq!(pick(vec![(0, 100.0)]), 0);
        assert_eq!(pick(vec![(9, 100.0)]), 1); // outside the vocabulary
    }

    #[test]
    fn logprobs_are_the_log_softmax_of_the_raw_logits() {
        // Probabilities 1/8, 1/2, 1/4, 1/8 whatever constant is added.
        let logits: Vec<f32> = [1.0f32, 4.0, 2.0, 1.0]
            .iter()
            .map(|p| p.ln() + 30.0)
            .collect();
        let near = |a: f32, b: f32| assert!((a - b).abs() < 1e-5, "{a} {b}");
        let l = token_logprobs(&logits, 2, 3);
        near(l.logprob, 0.25f32.ln());
        assert_eq!(l.top.iter().map(|t| t.0).collect::<Vec<_>>(), [1, 2, 0]); // 0 ties with 3
        near(l.top[0].1, 0.5f32.ln());
        near(l.top[2].1, 0.125f32.ln());
        assert!(token_logprobs(&logits, 0, 0).top.is_empty());
        assert_eq!(token_logprobs(&logits, 0, 99).top.len(), 4);
        // NaN is impossible, and does not spoil the others.
        let l = token_logprobs(&[f32::NAN, 0.0, 0.0], 1, 1);
        near(l.logprob, 0.5f32.ln());
        assert_eq!(
            token_logprobs(&[f32::NAN, 0.0], 0, 0).logprob,
            f32::NEG_INFINITY
        );
    }

    #[test]
    fn nan_is_never_drawn() {
        let logits = [f32::NAN, 0.0, f32::NAN];
        let mut s = Sampler::new();
        let mut rng = Rng::new(5);
        for _ in 0..100 {
            assert_eq!(s.sample(&logits, &sampled(1.0), &[], 0, &mut rng), 1);
        }
    }
}
