//! The most likely tokens of each row of logits, found where the logits are:
//! the host then samples from a few hundred values a row instead of a whole
//! vocabulary, which for 64 rows of 152,000 took it longer than the model's
//! step took a GPU.

/// The most tokens listed a row.
pub const LISTED: usize = 512;

/// Tokens are counted by how far below the best they are, in steps of
/// 1 / `BINS_PER_UNIT`, `BINS` of them; those further down are never listed.
pub const BINS: usize = 256;
pub const BINS_PER_UNIT: f32 = 8.0;

/// `RankAsk::mask` of a row that may take any token.
pub const NO_MASK: u32 = u32::MAX;

/// What to do with one row.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RankAsk {
    /// Weights are exp((logit - best) * this): 1 / temperature.
    pub sharpness: f32,
    /// Which of the masks says what tokens the row may take, or `NO_MASK`.
    pub mask: u32,
}

impl RankAsk {
    pub fn new(temperature: f32, mask: u32) -> Self {
        let sharpness = if temperature > 0.0 {
            (1.0 / temperature).min(f32::MAX)
        } else {
            1.0
        };
        Self { sharpness, mask }
    }
}

/// A change to one logit before its row is ranked: OpenAI's bias, then
/// Hugging Face's repetition penalty (1 for none; a positive logit divided
/// by it, a negative one multiplied), then what OpenAI's presence and
/// frequency penalties take off.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogitEdit {
    /// The logit's place: its row times the vocabulary, plus its token.
    pub at: u32,
    pub bias: f32,
    pub repetition: f32,
    pub minus: f32,
}

impl LogitEdit {
    pub fn new(at: u32) -> Self {
        Self {
            at,
            bias: 0.0,
            repetition: 1.0,
            minus: 0.0,
        }
    }

    pub fn apply(&self, logit: f32) -> f32 {
        let x = logit + self.bias;
        let x = if x > 0.0 {
            x / self.repetition
        } else {
            x * self.repetition
        };
        x - self.minus
    }
}

/// What to do with a step's rows, kept from step to step.
#[derive(Clone, Debug, Default)]
pub struct RankPlan {
    /// One a row, in order.
    pub asks: Vec<RankAsk>,
    /// The masks one after another, each of `mask_words(vocab)`.
    pub masks: Vec<u64>,
    /// Made in the logits themselves, each place at most once.
    pub edits: Vec<LogitEdit>,
}

impl RankPlan {
    pub fn clear(&mut self) {
        self.asks.clear();
        self.masks.clear();
        self.edits.clear();
    }

    /// The mask ask `row` names.
    pub fn mask(&self, row: usize, vocab: usize) -> Option<&[u64]> {
        let (at, words) = (self.asks[row].mask, mask_words(vocab));
        (at != NO_MASK).then(|| &self.masks[at as usize * words..][..words])
    }
}

/// A row's best token and what its list leaves out. Only tokens the row may
/// take count, NaN and minus infinity as impossible.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RankHead {
    /// The highest logit and its token, the lowest id on a tie. With no
    /// possible token, `possible` is 0 and they mean nothing.
    pub max: f32,
    pub best: u32,
    /// The weights of all possible tokens, listed or not.
    pub total: f32,
    pub possible: u32,
    /// Tokens listed: all less than `reach` below `max`, and no other.
    pub listed: u32,
    pub reach: f32,
}

/// A token and its logit.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Candidate {
    pub logit: f32,
    pub token: u32,
}

/// `Backend::rank_rows`' answers, kept from step to step.
#[derive(Clone, Debug, Default)]
pub struct Ranked {
    pub heads: Vec<RankHead>,
    /// `LISTED` places a row; the first `listed` hold its tokens, in no
    /// order.
    pub lists: Vec<Candidate>,
}

impl Ranked {
    /// Makes room for `rows` rows, whatever they held.
    pub fn resize(&mut self, rows: usize) {
        self.heads.resize(rows, RankHead::default());
        self.lists.resize(rows * LISTED, Candidate::default());
    }

    pub fn list(&self, row: usize) -> &[Candidate] {
        let from = row * LISTED;
        &self.lists[from..from + self.heads[row].listed as usize]
    }
}

/// Words of 64 tokens in one row's mask.
pub fn mask_words(vocab: usize) -> usize {
    vocab.div_ceil(64)
}

/// One row, as every backend must rank it. `mask` as `Constraint::allowed`
/// gives it; `list` has room for `LISTED`.
pub fn rank_row(
    logits: &[f32],
    sharpness: f32,
    mask: Option<&[u64]>,
    list: &mut [Candidate],
) -> RankHead {
    let possible = || {
        logits.iter().enumerate().filter(move |&(t, &x)| {
            x > f32::NEG_INFINITY && mask.is_none_or(|m| m[t / 64] >> (t % 64) & 1 == 1)
        })
    };
    let mut head = RankHead {
        max: f32::NEG_INFINITY,
        ..Default::default()
    };
    for (t, &x) in possible() {
        head.possible += 1;
        if x > head.max {
            (head.max, head.best) = (x, t as u32);
        }
    }
    if head.possible == 0 {
        return RankHead::default();
    }
    let bin = |x: f32| {
        let below = (head.max - x) * BINS_PER_UNIT;
        (below < BINS as f32).then_some(below as usize)
    };
    let mut counts = [0usize; BINS];
    let mut total = 0.0f64;
    for (_, &x) in possible() {
        total += f64::from((-(head.max - x) * sharpness).exp());
        if let Some(b) = bin(x) {
            counts[b] += 1;
        }
    }
    head.total = total as f32;
    let (mut bins, mut n) = (0, 0);
    while bins < BINS && n + counts[bins] <= list.len().min(LISTED) {
        n += counts[bins];
        bins += 1;
    }
    head.reach = bins as f32 / BINS_PER_UNIT;
    for (t, &x) in possible() {
        if bin(x).is_some_and(|b| b < bins) {
            list[head.listed as usize] = Candidate {
                logit: x,
                token: t as u32,
            };
            head.listed += 1;
        }
    }
    head
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rank(logits: &[f32], sharpness: f32, mask: Option<&[u64]>) -> (RankHead, Vec<Candidate>) {
        let mut list = vec![Candidate::default(); LISTED];
        let head = rank_row(logits, sharpness, mask, &mut list);
        list.truncate(head.listed as usize);
        (head, list)
    }

    #[test]
    fn a_row_lists_what_is_near_its_best() {
        let (head, list) = rank(&[1.0, 3.0, f32::NAN, 3.0, -100.0], 1.0, None);
        assert_eq!((head.max, head.best, head.possible), (3.0, 1, 4));
        let tokens: Vec<u32> = list.iter().map(|c| c.token).collect();
        assert_eq!(tokens, [0, 1, 3], "-100 is too far down");
        assert!((head.total - (2.0 + (-2.0f32).exp())).abs() < 1e-6);
        assert_eq!(head.reach, 32.0);
    }

    #[test]
    fn a_full_list_stops_before_the_first_step_it_cannot_hold() {
        // 100 tokens a step of 1/8 down: five steps are 500, six too many.
        let logits: Vec<f32> = (0..1000).map(|t| -((t / 100) as f32) / 8.0).collect();
        let (head, list) = rank(&logits, 1.0, None);
        assert_eq!((head.listed, head.reach), (500, 0.625));
        assert!(list.iter().all(|c| c.token < 500));
        // Too many as good as the best: none, but the best is known.
        let (head, _) = rank(&[2.0; 600], 1.0, None);
        assert_eq!((head.listed, head.reach, head.best), (0, 0.0, 0));
        assert_eq!(head.total, 600.0);
    }

    #[test]
    fn a_mask_hides_tokens() {
        let mut logits = vec![0.0; 70];
        (logits[3], logits[5], logits[69]) = (9.0, 1.0, 2.0);
        let mask = [1 << 5, 1 << 5];
        let (head, list) = rank(&logits, 2.0, Some(&mask));
        assert_eq!((head.max, head.best, head.possible), (2.0, 69, 2));
        assert_eq!(list.len(), 2);
        assert!((head.total - (1.0 + (-2.0f32).exp())).abs() < 1e-6);
        let (head, _) = rank(&logits, 1.0, Some(&[0, 0]));
        assert_eq!(head, RankHead::default());
    }
}
