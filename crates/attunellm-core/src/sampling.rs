//! Choosing the next token from the logits: greedy, or sampled with
//! temperature, top-k, top-p and a repetition penalty, as Hugging Face's
//! `generate` does. Each request has its own seeded random numbers, so a run
//! can be repeated exactly.

use crate::generate::argmax;

/// How one request picks its tokens. The default is greedy decoding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    /// 0 is greedy; higher spreads the choice over more tokens.
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens; 0 keeps all.
    pub top_k: usize,
    /// Keep the most likely tokens until their probabilities add up to
    /// `top_p`; 1 keeps all.
    pub top_p: f32,
    /// Above 1, makes every token already in the sequence less likely; 1 is off.
    pub repetition_penalty: f32,
    /// The seed of this request's random numbers.
    pub seed: u64,
    /// End the request when its new tokens end in a loop (`loop_length`):
    /// a speech model's guard against writing the same piece for ever.
    pub stop_loops: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 0,
            stop_loops: false,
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
        self.temperature <= 0.0 && self.repetition_penalty == 1.0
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

/// Picks tokens from logits. Holds its working memory, so picking a token
/// allocates nothing once it has seen the vocabulary size.
#[derive(Debug, Default)]
pub struct Sampler {
    /// (score, token) for every token still in the running.
    candidates: Vec<(f32, u32)>,
    /// Which tokens the repetition penalty has already been applied to.
    penalized: Vec<bool>,
}

impl Sampler {
    pub fn new() -> Self {
        Self::default()
    }

    /// The next token after `history` (the sequence so far), from its `logits`.
    pub fn sample(
        &mut self,
        logits: &[f32],
        params: &SamplingParams,
        history: &[u32],
        rng: &mut Rng,
    ) -> u32 {
        if params.is_greedy() {
            return argmax(logits);
        }
        // Every token, NaN counted as impossible.
        self.candidates.clear();
        self.candidates.extend(
            logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (if v.is_nan() { f32::NEG_INFINITY } else { v }, i as u32)),
        );
        self.penalize(history, params.repetition_penalty);
        if params.temperature <= 0.0 {
            return self.best();
        }
        let k = params.top_k;
        if k > 0 && k < self.candidates.len() {
            self.candidates
                .select_nth_unstable_by(k - 1, most_likely_first);
            self.candidates.truncate(k);
        }
        // Softmax of score / temperature; the scores become weights. No sort:
        // the draw below works in any order.
        let max = self
            .candidates
            .iter()
            .fold(f32::NEG_INFINITY, |m, c| m.max(c.0));
        let mut total = 0.0;
        for c in &mut self.candidates {
            c.0 = ((c.0 - max) / params.temperature).exp();
            total += c.0;
        }
        if params.top_p < 1.0 {
            total = self.keep_top_p(params.top_p * total);
        }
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

    /// Hugging Face's repetition penalty: each token in `history` once, a
    /// positive score divided by `penalty`, a negative one multiplied.
    fn penalize(&mut self, history: &[u32], penalty: f32) {
        if penalty == 1.0 {
            return;
        }
        self.penalized.clear();
        self.penalized.resize(self.candidates.len(), false);
        for &t in history {
            let t = t as usize;
            if t < self.candidates.len() && !self.penalized[t] {
                self.penalized[t] = true;
                let score = &mut self.candidates[t].0;
                *score = if *score > 0.0 {
                    *score / penalty
                } else {
                    *score * penalty
                };
            }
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
            s.sample(&[0.1, 2.0, 2.0, -1.0], &p, &[], &mut Rng::new(1)),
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
                .map(|_| s.sample(&logits, &sampled(1.0), &[], &mut rng))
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
            .filter(|_| s.sample(&logits, &sampled(1.0), &[], &mut rng) == 1)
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
            assert_eq!(s.sample(&logits, &k1, &[], &mut rng), 2);
            assert_eq!(s.sample(&logits, &p_tiny, &[], &mut rng), 2);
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
            assert!(s.sample(&logits, &k2, &[], &mut rng) < 2);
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
        assert_eq!(s.sample(&logits, &p, &[0, 0, 2], &mut Rng::new(1)), 1);
        assert_eq!(s.sample(&[0.4, 0.9], &p, &[1, 1], &mut Rng::new(1)), 1); // 0.45 > 0.4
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
            .map(|_| s.sample(&logits, &p, &[], &mut rng))
            .collect();
        assert!(draws.iter().all(|&t| t < 100));
        assert!(draws.iter().any(|&t| t >= 90));
    }

    #[test]
    fn nan_is_never_drawn() {
        let logits = [f32::NAN, 0.0, f32::NAN];
        let mut s = Sampler::new();
        let mut rng = Rng::new(5);
        for _ in 0..100 {
            assert_eq!(s.sample(&logits, &sampled(1.0), &[], &mut rng), 1);
        }
    }
}
