//! Checking a cheaper storage precision against the full one, before using
//! it: the same token sequences are fed to both models, one token at a time,
//! and their logits compared at every position.
//!
//! Feeding both the same tokens (teacher forcing) compares like with like: a
//! single early disagreement in free generation would make every later
//! position differ, saying nothing about them.

use crate::generate::{GenerateError, LanguageModel, argmax};

/// The fewest positions whose most likely token must agree.
pub const MIN_AGREEMENT: f64 = 0.9;

/// How closely a candidate's logits follow the reference's.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PrecisionCheck {
    /// Positions compared.
    pub positions: usize,
    /// Positions where both pick the same most likely token.
    pub agreeing: usize,
    /// The largest difference in a logit, relative to the reference's
    /// largest logit magnitude at the same position.
    pub worst_relative: f32,
}

impl PrecisionCheck {
    /// The share of positions that agree: 1 when nothing was compared.
    pub fn agreement(&self) -> f64 {
        if self.positions == 0 {
            1.0
        } else {
            self.agreeing as f64 / self.positions as f64
        }
    }

    /// At least `MIN_AGREEMENT` of the positions agree and no logit is NaN.
    pub fn passes(&self) -> bool {
        self.positions > 0 && self.agreement() >= MIN_AGREEMENT && self.worst_relative.is_finite()
    }
}

/// The logits after each of `tokens`, fed from position 0, one row of
/// `vocab_size` per token.
pub fn logits_along(
    model: &mut dyn LanguageModel,
    tokens: &[u32],
) -> Result<Vec<f32>, GenerateError> {
    model.reset();
    let mut rows = Vec::with_capacity(tokens.len() * model.vocab_size());
    for (pos, &token) in tokens.iter().enumerate() {
        rows.extend_from_slice(model.forward(token, pos)?);
    }
    model.reset();
    Ok(rows)
}

/// Compares rows of `vocab` logits, position by position.
pub fn compare_logits(reference: &[f32], candidate: &[f32], vocab: usize) -> PrecisionCheck {
    assert!(
        vocab > 0 && reference.len() == candidate.len() && reference.len().is_multiple_of(vocab)
    );
    let mut check = PrecisionCheck::default();
    for (r, c) in reference.chunks(vocab).zip(candidate.chunks(vocab)) {
        check.positions += 1;
        if argmax(r) == argmax(c) {
            check.agreeing += 1;
        }
        let scale = r
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()))
            .max(f32::MIN_POSITIVE);
        let diff = r
            .iter()
            .zip(c)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, |m, d| if d.is_nan() { f32::NAN } else { m.max(d) });
        let relative = diff / scale;
        check.worst_relative = if relative.is_nan() {
            f32::NAN
        } else {
            check.worst_relative.max(relative)
        };
    }
    check
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_logits_agree_everywhere() {
        let rows = [1.0, 3.0, 2.0, 5.0, 0.0, 1.0];
        let check = compare_logits(&rows, &rows, 3);
        assert_eq!((check.positions, check.agreeing), (2, 2));
        assert_eq!(check.worst_relative, 0.0);
        assert!(check.passes());
    }

    #[test]
    fn a_changed_winner_and_the_largest_relative_difference_are_counted() {
        let reference = [1.0, 3.0, 2.0, 10.0, 0.0, 1.0];
        let candidate = [1.0, 2.0, 2.5, 10.0, 0.5, 1.0];
        let check = compare_logits(&reference, &candidate, 3);
        assert_eq!((check.positions, check.agreeing), (2, 1));
        assert_eq!(check.agreement(), 0.5);
        assert!((check.worst_relative - 1.0 / 3.0).abs() < 1e-6);
        assert!(!check.passes());
    }

    #[test]
    fn nan_logits_never_pass() {
        let check = compare_logits(&[1.0, 2.0], &[1.0, f32::NAN], 2);
        assert!(check.worst_relative.is_nan());
        assert!(!check.passes());
    }

    #[test]
    fn nothing_compared_does_not_pass() {
        assert!(!compare_logits(&[], &[], 4).passes());
    }

    /// Logits that are one-hot at `token + shift`.
    struct Shifted {
        shift: u32,
        out: Vec<f32>,
        resets: usize,
    }

    impl LanguageModel for Shifted {
        fn vocab_size(&self) -> usize {
            4
        }
        fn max_context(&self) -> usize {
            8
        }
        fn reset(&mut self) {
            self.resets += 1;
        }
        fn forward(&mut self, token: u32, _pos: usize) -> Result<&[f32], GenerateError> {
            self.out = vec![0.0; 4];
            self.out[((token + self.shift) % 4) as usize] = 1.0;
            Ok(&self.out)
        }
    }

    #[test]
    fn logits_along_feeds_every_token_from_a_fresh_start() {
        let mut model = Shifted {
            shift: 1,
            out: Vec::new(),
            resets: 0,
        };
        let rows = logits_along(&mut model, &[0, 2]).unwrap();
        assert_eq!(rows, vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(model.resets, 2); // before and after
    }
}
