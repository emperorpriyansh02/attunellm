//! What a step takes, learned from the steps taken: which drafts are worth
//! their time depends on the GPU, the model and how many are served.

/// How much a measured step counts for each newer one: some 200 count.
const MEMORY: f64 = 0.995;

/// For how many steps the first estimate counts. As older steps fade, a part
/// not seen for long goes back to it, and so is tried again.
const FIRST_WEIGHT: f64 = 2.0;

/// A step this many times slower than expected was held up by something else.
const HELD_UP: f64 = 4.0;

/// Steps without drafts to see before the first with some, and how many with
/// drafts in a row before another without: what they are compared with.
const PLAIN_FIRST: usize = 3;
const DRAFTS_IN_A_ROW: usize = 128;

/// What the parts of a step cost, in seconds once steps were measured.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Costs {
    /// A step without drafts: itself (the weights are read once), and each
    /// token fed.
    pub step: f32,
    pub token: f32,
    /// The head reading the last step, and each round of its guesses.
    pub read: f32,
    pub round: f32,
    /// What drafts add: checking any at all, and each of their tokens.
    pub drafts: f32,
    pub drafted: f32,
}

/// What a step was made of.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Step {
    /// Tokens fed that are no drafts, and those that are.
    pub tokens: usize,
    pub drafted: usize,
    /// Whether a head read the last step, and the rounds it guessed.
    pub reads: bool,
    pub rounds: usize,
}

/// Steps without drafts, and what steps with some took beyond them. They are
/// apart as more tokens a step can mean other kernels: a line through both
/// would call plain steps slower than they are, and drafts cheaper.
pub(crate) struct StepTimes {
    first: Costs,
    plain: Fit<3>,
    extra: Fit<3>,
    seen: usize,
    in_a_row: usize,
}

impl StepTimes {
    /// From a first estimate in any unit: only its proportions matter.
    pub(crate) fn new(first: Costs) -> Self {
        Self {
            first,
            plain: Fit::new([first.step, first.token, first.read].map(f64::from), true),
            extra: Fit::new(
                [first.drafts, first.drafted, first.round].map(f64::from),
                false,
            ),
            seen: 0,
            in_a_row: 0,
        }
    }

    pub(crate) fn costs(&self) -> Costs {
        let [step, token, read] = self.plain.cost.map(|c| c as f32);
        let [drafts, drafted, round] = self.extra.cost.map(|c| c as f32);
        Costs {
            step,
            token,
            read,
            round,
            drafts,
            drafted,
        }
    }

    /// Whether the next step should do without drafts, to know what one takes.
    pub(crate) fn wants_plain(&self) -> bool {
        self.seen < PLAIN_FIRST || self.in_a_row >= DRAFTS_IN_A_ROW
    }

    pub(crate) fn add(&mut self, step: Step, seconds: f64) {
        let plain = [1.0, step.tokens as f64, f64::from(u8::from(step.reads))];
        if step.drafted == 0 && step.rounds == 0 {
            self.seen += 1;
            self.in_a_row = 0;
            self.plain.add(plain, seconds);
            let f = self.first;
            let unit = self.plain.unit;
            self.extra.first = [f.drafts, f.drafted, f.round].map(|c| f64::from(c) * unit);
            self.extra.fade();
        } else {
            self.in_a_row += 1;
            let beyond = seconds - dot(&self.plain.cost, &plain);
            let any = f64::from(u8::from(step.drafted > 0));
            self.extra
                .add([any, step.drafted as f64, step.rounds as f64], beyond);
        }
    }
}

/// The cost of each of `N` parts, fitted to the measured steps by least squares.
struct Fit<const N: usize> {
    first: [f64; N],
    /// What `first` is counted in, in seconds, and whether that is to be found.
    unit: f64,
    free: bool,
    cost: [f64; N],
    steps: f64,
    /// Sums over the steps: of the products of two parts, and of a part and
    /// the seconds.
    parts: [[f64; N]; N],
    seconds: [f64; N],
}

impl<const N: usize> Fit<N> {
    fn new(first: [f64; N], free: bool) -> Self {
        Self {
            first,
            unit: 1.0,
            free,
            cost: first,
            steps: 0.0,
            parts: [[0.0; N]; N],
            seconds: [0.0; N],
        }
    }

    fn fade(&mut self) {
        self.steps *= MEMORY;
        self.parts.iter_mut().flatten().for_each(|x| *x *= MEMORY);
        self.seconds.iter_mut().for_each(|x| *x *= MEMORY);
        self.fit();
    }

    /// A step with so much of each part took `seconds`.
    fn add(&mut self, step: [f64; N], seconds: f64) {
        let seconds = match self.steps > 10.0 {
            true => seconds.min(HELD_UP * dot(&self.cost, &step)),
            false => seconds,
        };
        self.steps += 1.0;
        for i in 0..N {
            for j in 0..N {
                self.parts[i][j] += step[i] * step[j];
            }
            self.seconds[i] += step[i] * seconds;
        }
        self.fade();
    }

    /// The costs that explain the steps best, and stay near the first
    /// estimate where the steps do not tell.
    fn fit(&mut self) {
        if self.free {
            let explained: f64 = (self.parts.iter().zip(&self.first))
                .map(|(row, f)| f * dot(row, &self.first))
                .sum();
            if explained > 0.0 {
                self.unit = dot(&self.first, &self.seconds) / explained;
            }
        }
        let near = self.first.map(|f| f * self.unit);
        let mut a = self.parts;
        let mut b = self.seconds;
        for i in 0..N {
            b[i] -= dot(&self.parts[i], &near);
            // As if seen in `FIRST_WEIGHT` steps, as large as it is there.
            let size = self.parts[i][i] / self.steps.max(1.0);
            a[i][i] += FIRST_WEIGHT * size.max(1.0);
        }
        let off = solve(a, b);
        for i in 0..N {
            self.cost[i] = (near[i] + off[i]).max(near[i] * 0.1);
        }
    }
}

/// How far expectations came true: tokens that were right for those expected
/// to be, of late. The likeliest guesses are chosen to be checked, and the
/// likeliest looking are those looked at too kindly.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Trust {
    expected: f32,
    right: f32,
}

impl Trust {
    /// For so many expected tokens nothing is held against it.
    const FIRST: f32 = 8.0;
    const MEMORY: f32 = 0.99;

    /// What to multiply the next expectation by.
    pub(crate) fn factor(&self) -> f32 {
        ((self.right + Self::FIRST) / (self.expected + Self::FIRST)).clamp(0.1, 1.2)
    }

    pub(crate) fn add(&mut self, expected: f32, right: usize) {
        self.fade(Self::MEMORY);
        self.expected += expected;
        self.right += right as f32;
    }

    /// As time goes by without a guess, so it is tried again.
    pub(crate) fn fade(&mut self, by: f32) {
        self.expected *= by;
        self.right *= by;
    }
}

fn dot<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `x` of `a x = b`, for a symmetric positive definite `a`.
fn solve<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> [f64; N] {
    for i in 0..N {
        for j in i + 1..N {
            let f = a[j][i] / a[i][i];
            let above = a[i];
            for (x, y) in a[j].iter_mut().zip(above) {
                *x -= f * y;
            }
            b[j] -= f * b[i];
        }
    }
    for i in (0..N).rev() {
        let known: f64 = (i + 1..N).map(|k| a[i][k] * b[k]).sum();
        b[i] = (b[i] - known) / a[i][i];
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIRST: Costs = Costs {
        step: 130.0,
        token: 1.0,
        read: 8.0,
        round: 10.0,
        drafts: 15.0,
        drafted: 1.0,
    };

    fn step(tokens: usize, drafted: usize, reads: bool, rounds: usize) -> Step {
        Step {
            tokens,
            drafted,
            reads,
            rounds,
        }
    }

    fn close(got: f32, want: f64, by: f64) -> bool {
        (f64::from(got) - want).abs() <= want * by
    }

    #[test]
    fn it_finds_what_each_part_costs() {
        let mut t = StepTimes::new(FIRST);
        assert!(t.wants_plain());
        for i in 0..900usize {
            let drafted = if i % 3 > 0 { 1 + i * 5 % 37 } else { 0 };
            let rounds = if i % 3 == 2 { 1 + i % 4 } else { 0 };
            let s = step(8 + i * 7 % 60, drafted, i % 5 > 0, rounds);
            let any = if drafted > 0 { 0.009 } else { 0.0 };
            let took = 0.030
                + 0.0003 * s.tokens as f64
                + 0.0006 * drafted as f64
                + any
                + if s.reads { 0.002 } else { 0.0 }
                + 0.004 * rounds as f64;
            t.add(s, took * (1.0 + ((i * 13 % 7) as f64 - 3.0) / 300.0));
        }
        let c = t.costs();
        for (what, got, want) in [
            ("a step", c.step, 0.030),
            ("a token", c.token, 0.0003),
            ("reading", c.read, 0.002),
            ("a round", c.round, 0.004),
            ("drafts", c.drafts, 0.009),
            ("a drafted token", c.drafted, 0.0006),
        ] {
            assert!(close(got, want, 0.2), "{what}: {got} for {want}");
        }
        assert!(!t.wants_plain());
    }

    #[test]
    fn what_steps_do_not_tell_stays_in_proportion() {
        let mut t = StepTimes::new(FIRST);
        // The first estimate's own machine, 5000 tokens a second.
        for _ in 0..50 {
            t.add(step(64, 0, false, 0), 194.0 / 5000.0);
        }
        let c = t.costs();
        for (got, first) in [
            (c.step, FIRST.step),
            (c.token, FIRST.token),
            (c.round, FIRST.round),
            (c.drafts, FIRST.drafts),
            (c.drafted, FIRST.drafted),
        ] {
            assert!(
                close(got, f64::from(first) / 5000.0, 0.01),
                "{got} for {first}"
            );
        }
    }

    #[test]
    fn a_step_held_up_changes_little_and_an_old_one_fades() {
        let mut t = StepTimes::new(FIRST);
        for _ in 0..100 {
            t.add(step(64, 0, false, 0), 0.04);
        }
        let plain = |t: &StepTimes| t.costs().step + 64.0 * t.costs().token;
        t.add(step(64, 0, false, 0), 30.0);
        assert!(plain(&t) < 0.043, "{}", plain(&t));
        let before = t.costs().drafts;
        for _ in 0..10 {
            t.add(step(64, 26, false, 0), 0.1);
        }
        // Drafts that cost much do not make plain steps look slower.
        assert!(plain(&t) < 0.043, "{}", plain(&t));
        let seen = t.costs().drafts;
        assert!(seen > 3.0 * before, "{seen} after {before}");
        for _ in 0..1500 {
            t.add(step(64, 0, false, 0), 0.04);
        }
        assert!(
            t.costs().drafts < 2.0 * before,
            "{} is back",
            t.costs().drafts
        );
        // Drafts for long: another plain step is due.
        for _ in 0..DRAFTS_IN_A_ROW {
            assert!(!t.wants_plain());
            t.add(step(64, 26, false, 0), 0.05);
        }
        assert!(t.wants_plain());
    }

    #[test]
    fn trust_follows_what_came_true() {
        let mut t = Trust::default();
        assert_eq!(t.factor(), 1.0);
        for _ in 0..200 {
            t.add(1.0, 0);
            t.add(1.0, 1);
        }
        assert!((0.5..0.6).contains(&t.factor()), "{}", t.factor());
        for _ in 0..3000 {
            t.fade(0.998);
        }
        assert!(t.factor() > 0.95, "{}", t.factor());
    }
}
