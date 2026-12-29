//! The engine measuring itself: how long one step takes with `B` sequences,
//! and the straight line `T(B) = T0 + a · B` through those times (see the
//! performance model in the architecture doc).

use std::time::Instant;

use crate::batch::{BatchLanguageModel, SeqChunk};
use crate::generate::GenerateError;
use crate::kv::{PagePool, SeqPages};

/// A straight line fitted by least squares: `y = intercept + slope · x`,
/// and how much of the variation it explains (`r2`, 1 is perfect).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineFit {
    pub intercept: f64,
    pub slope: f64,
    pub r2: f64,
}

/// The least-squares line through `points`, or `None` with fewer than two
/// distinct `x` values.
pub fn fit_line(points: &[(f64, f64)]) -> Option<LineFit> {
    let n = points.len() as f64;
    let mean_x = points.iter().map(|p| p.0).sum::<f64>() / n;
    let mean_y = points.iter().map(|p| p.1).sum::<f64>() / n;
    let sxx: f64 = points.iter().map(|p| (p.0 - mean_x).powi(2)).sum();
    if points.len() < 2 || sxx == 0.0 {
        return None;
    }
    let sxy: f64 = points.iter().map(|p| (p.0 - mean_x) * (p.1 - mean_y)).sum();
    let slope = sxy / sxx;
    let intercept = mean_y - slope * mean_x;
    let ss_res: f64 = points
        .iter()
        .map(|p| (p.1 - (intercept + slope * p.0)).powi(2))
        .sum();
    let ss_tot: f64 = points.iter().map(|p| (p.1 - mean_y).powi(2)).sum();
    let r2 = if ss_tot == 0.0 {
        1.0
    } else {
        1.0 - ss_res / ss_tot
    };
    Some(LineFit {
        intercept,
        slope,
        r2,
    })
}

/// The step-time model `T(B) = t0 + a · B`, in seconds, and what follows from it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepModel {
    pub t0: f64,
    pub a: f64,
}

impl StepModel {
    pub fn from_fit(fit: &LineFit) -> Self {
        Self {
            t0: fit.intercept,
            a: fit.slope,
        }
    }

    /// Seconds per step with `b` sequences.
    pub fn step_time(&self, b: f64) -> f64 {
        self.t0 + self.a * b
    }

    /// Tokens per second with `b` sequences.
    pub fn throughput(&self, b: f64) -> f64 {
        b / self.step_time(b)
    }

    /// The ceiling throughput approaches as the batch grows: `1 / a`.
    pub fn max_throughput(&self) -> f64 {
        1.0 / self.a
    }

    /// The balanced batch (Kleinrock's optimum): `t0 / a`. There the engine
    /// gives half the ceiling throughput at twice the single-user step time.
    pub fn balanced_batch(&self) -> f64 {
        self.t0 / self.a
    }

    /// The largest batch whose step takes at most `seconds`: each user then
    /// gets a token at least every `seconds`. At least 1, even when one
    /// sequence alone is slower than that.
    pub fn batch_for_step_time(&self, seconds: f64) -> usize {
        let b = ((seconds - self.t0) / self.a).floor();
        if b.is_finite() && b >= 1.0 {
            b as usize
        } else {
            1
        }
    }
}

/// Times one step with each batch size: every sequence first fills `context`
/// positions, then the next `steps` steps are timed and averaged.
/// Returns `(batch size, seconds per step)` pairs.
pub fn measure_steps(
    model: &mut dyn BatchLanguageModel,
    batch_sizes: &[usize],
    context: usize,
    steps: usize,
) -> Result<Vec<(usize, f64)>, GenerateError> {
    let page_size = model.page_size();
    let mut out = Vec::with_capacity(batch_sizes.len());
    for &b in batch_sizes {
        let mut pool = PagePool::new(model.total_pages());
        let mut seqs: Vec<SeqPages> = (0..b).map(|_| SeqPages::new()).collect();
        let mut seconds = 0.0;
        for pos in 0..context + steps {
            for s in &mut seqs {
                if !s.ensure(pos, page_size, &mut pool) {
                    return Err(GenerateError::Model(format!(
                        "{b} sequences of {} tokens do not fit the KV cache",
                        context + steps
                    )));
                }
            }
            let batch: Vec<SeqChunk<'_>> = seqs
                .iter()
                .enumerate()
                .map(|(slot, s)| SeqChunk {
                    tokens: &[1],
                    pos,
                    pages: s.pages(),
                    near: None,
                    slot,
                    media: None,
                    prompt_len: 0,
                    outs: 1,
                })
                .collect();
            let start = Instant::now();
            model.step(&batch)?;
            if pos >= context {
                seconds += start.elapsed().as_secs_f64();
            }
        }
        out.push((b, seconds / steps as f64));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_batch_for_a_step_time_comes_from_the_line() {
        // The T4 fit of slice 5: 5.06 ms + 0.201 ms per sequence.
        let m = StepModel {
            t0: 5.06e-3,
            a: 0.201e-3,
        };
        assert_eq!(m.batch_for_step_time(10e-3), 24);
        assert_eq!(m.batch_for_step_time(4e-3), 1); // slower than asked even alone
        assert_eq!(m.batch_for_step_time(1.0), 4949);
    }

    #[test]
    fn an_exact_line_is_recovered() {
        let fit = fit_line(&[(1.0, 5.0), (2.0, 7.0), (4.0, 11.0)]).unwrap();
        assert!((fit.intercept - 3.0).abs() < 1e-12);
        assert!((fit.slope - 2.0).abs() < 1e-12);
        assert!((fit.r2 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn noise_lowers_r2() {
        let fit = fit_line(&[(1.0, 5.0), (2.0, 8.0), (3.0, 8.0), (4.0, 11.0)]).unwrap();
        assert!(fit.r2 < 1.0 && fit.r2 > 0.8);
    }

    #[test]
    fn a_line_needs_two_distinct_x() {
        assert_eq!(fit_line(&[(1.0, 2.0)]), None);
        assert_eq!(fit_line(&[(3.0, 1.0), (3.0, 2.0)]), None);
    }

    #[test]
    fn the_step_model_gives_ceiling_and_balanced_batch() {
        // The L4 example from the architecture doc: T0 = 26.8 ms, a = 0.45 ms.
        let m = StepModel {
            t0: 0.0268,
            a: 0.00045,
        };
        assert!((m.max_throughput() - 2222.2).abs() < 0.1);
        assert!((m.balanced_batch() - 59.6).abs() < 0.1);
        let half = m.throughput(m.balanced_batch());
        assert!((half - m.max_throughput() / 2.0).abs() < 1e-9);
    }
}
