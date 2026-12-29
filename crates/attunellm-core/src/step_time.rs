//! What a step takes, learned from the steps taken: which drafts are worth
//! their time depends on the GPU, the model and how many are served.

/// What a step's time is made of, in order: the step itself (the weights are
/// read once), each token fed, checking any draft at all, the head reading
/// the last step, and each round of its guesses.
pub(crate) const PARTS: usize = 5;

/// How much a measured step counts for each newer one: some 200 count.
const MEMORY: f64 = 0.995;

/// For how many steps the first estimate counts. As older steps fade, a part
/// not seen for long goes back to it, and so is tried again.
const FIRST_WEIGHT: f64 = 2.0;

/// A step this many times slower than expected was held up by something else.
const HELD_UP: f64 = 4.0;

/// The cost of each part, fitted to the measured steps by least squares.
pub(crate) struct StepTimes {
    first: [f64; PARTS],
    cost: [f64; PARTS],
    /// Sums over the steps: of the products of two parts, and of a part and
    /// the seconds.
    parts: [[f64; PARTS]; PARTS],
    seconds: [f64; PARTS],
}

impl StepTimes {
    /// From a first estimate in any unit: only their proportions matter.
    pub(crate) fn new(first: [f64; PARTS]) -> Self {
        Self {
            first,
            cost: first,
            parts: [[0.0; PARTS]; PARTS],
            seconds: [0.0; PARTS],
        }
    }

    /// Each part's cost: in seconds once a step was measured.
    pub(crate) fn cost(&self) -> [f32; PARTS] {
        self.cost.map(|c| c as f32)
    }

    /// A step with so much of each part took `seconds`.
    pub(crate) fn add(&mut self, step: [f64; PARTS], seconds: f64) {
        let steps = self.parts[0][0];
        let expected = dot(&self.cost, &step);
        let seconds = match steps > 10.0 {
            true => seconds.min(HELD_UP * expected),
            false => seconds,
        };
        for i in 0..PARTS {
            for j in 0..PARTS {
                self.parts[i][j] = self.parts[i][j] * MEMORY + step[i] * step[j];
            }
            self.seconds[i] = self.seconds[i] * MEMORY + step[i] * seconds;
        }
        self.fit();
    }

    /// The costs that explain the steps best, and stay near the first
    /// estimate, in the unit that fits best, where the steps do not tell.
    fn fit(&mut self) {
        let explained: f64 = (self.parts.iter().zip(&self.first))
            .map(|(row, f)| f * dot(row, &self.first))
            .sum();
        let unit = dot(&self.first, &self.seconds) / explained;
        let near = self.first.map(|f| f * unit);
        let mut a = self.parts;
        let mut b = self.seconds;
        for i in 0..PARTS {
            b[i] -= dot(&self.parts[i], &near);
            // As if seen in `FIRST_WEIGHT` steps, as large as it is there.
            let size = self.parts[i][i] / self.parts[0][0];
            a[i][i] += FIRST_WEIGHT * size.max(1.0);
        }
        let off = solve(a, b);
        for i in 0..PARTS {
            self.cost[i] = (near[i] + off[i]).max(near[i] * 0.1);
        }
    }
}

fn dot(a: &[f64; PARTS], b: &[f64; PARTS]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `x` of `a x = b`, for a symmetric positive definite `a`.
fn solve(mut a: [[f64; PARTS]; PARTS], mut b: [f64; PARTS]) -> [f64; PARTS] {
    for i in 0..PARTS {
        for j in i + 1..PARTS {
            let f = a[j][i] / a[i][i];
            let above = a[i];
            for (x, y) in a[j].iter_mut().zip(above) {
                *x -= f * y;
            }
            b[j] -= f * b[i];
        }
    }
    for i in (0..PARTS).rev() {
        let known: f64 = (i + 1..PARTS).map(|k| a[i][k] * b[k]).sum();
        b[i] = (b[i] - known) / a[i][i];
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIRST: [f64; PARTS] = [130.0, 1.0, 15.0, 8.0, 10.0];

    fn close(got: f32, want: f64, by: f64) -> bool {
        (f64::from(got) - want).abs() <= want * by
    }

    #[test]
    fn it_finds_what_each_part_costs() {
        let real = [0.030, 0.0003, 0.009, 0.002, 0.004];
        let mut t = StepTimes::new(FIRST);
        for i in 0..400usize {
            let drafts = i % 3 > 0;
            let rounds = if i % 3 == 2 { 1 + i % 4 } else { 0 };
            let rows = 8 + i * 7 % 60 + if drafts { 20 } else { 0 };
            let step = [
                1.0,
                rows as f64,
                f64::from(u8::from(drafts)),
                f64::from(u8::from(i % 5 > 0)),
                rounds as f64,
            ];
            let noise = 1.0 + ((i * 13 % 7) as f64 - 3.0) / 300.0;
            t.add(step, dot(&real, &step) * noise);
        }
        for (i, (got, want)) in t.cost().into_iter().zip(real).enumerate() {
            assert!(close(got, want, 0.2), "part {i}: {got} for {want}");
        }
    }

    #[test]
    fn what_steps_do_not_tell_stays_in_proportion() {
        let mut t = StepTimes::new(FIRST);
        // The first estimate's own machine, 5000 tokens a second.
        for _ in 0..50 {
            t.add([1.0, 64.0, 0.0, 0.0, 0.0], 194.0 / 5000.0);
        }
        for (got, first) in t.cost().into_iter().zip(FIRST) {
            assert!(close(got, first / 5000.0, 0.01), "{got} for {first}");
        }
    }

    #[test]
    fn a_step_held_up_changes_little_and_an_old_one_fades() {
        let plain = [1.0, 64.0, 0.0, 0.0, 0.0];
        let drafts = [1.0, 90.0, 1.0, 0.0, 0.0];
        let mut t = StepTimes::new(FIRST);
        for _ in 0..100 {
            t.add(plain, 0.04);
        }
        let step = |t: &StepTimes| t.cost()[0] + 64.0 * t.cost()[1];
        t.add(plain, 30.0);
        assert!(step(&t) < 0.043, "{}", step(&t));
        let before = t.cost()[2];
        for _ in 0..10 {
            t.add(drafts, 0.1);
        }
        let seen = t.cost()[2];
        assert!(seen > 3.0 * before, "{seen} after {before}");
        for _ in 0..1500 {
            t.add(plain, 0.04);
        }
        assert!(t.cost()[2] < 2.0 * before, "{} is back", t.cost()[2]);
    }
}
