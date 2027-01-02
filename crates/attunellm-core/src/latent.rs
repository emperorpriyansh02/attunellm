//! Latent attention (DeepSeek's MLA, Mistral Small 4): what a token leaves for
//! later ones is a short summary, its latent, and the few values of a key that
//! rotary turns. Every head has a matrix that makes its key of the latent, and
//! one that makes its value.
//!
//! The engine keeps the latents. A head's query times the matrix of its keys
//! meets a latent as the query meets the key, and the weighted sum of latents
//! times the matrix of its values is the weighted sum of values. So to every
//! attention kernel this is one key head, `turned + latent` values wide, that
//! all the query heads share, with a product by each head's own matrix before
//! and after (`Backend::matmul_heads`).

use crate::backend::{BackendError, check_rows};

/// The shape of a product in which every head of a row has its own matrix.
/// A row of the input is `heads` times `skip + ins` values, and a head's
/// output is `w[head] · input[skip ..]`, behind the `skip` values themselves
/// if `keep` says so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadMatmul {
    pub heads: usize,
    pub skip: usize,
    pub keep: bool,
    pub ins: usize,
    pub outs: usize,
    /// Values from one row of the output to the next: the heads' and what
    /// stands behind them.
    pub row: usize,
}

impl HeadMatmul {
    /// A head's values in the input, and in the output.
    pub fn each(&self) -> [usize; 2] {
        let kept = if self.keep { self.skip } else { 0 };
        [self.skip + self.ins, kept + self.outs]
    }
}

/// The matrices, `[heads][ins][outs]`, and rows of both sides fit.
pub fn check_matmul_heads(
    w: usize,
    x: usize,
    rows: usize,
    m: &HeadMatmul,
    out: usize,
) -> Result<(), BackendError> {
    let op = "matmul_heads";
    let [from, to] = m.each();
    check_rows(op, m.heads * m.ins, m.outs, &[w])?;
    check_rows(op, rows, m.heads * from, &[x])?;
    check_rows(op, rows, m.row, &[out])?;
    if m.heads * to > m.row || m.ins > 512 {
        return Err(BackendError::Shape {
            op,
            detail: format!("{m:?}"),
        });
    }
    Ok(())
}

/// Where `norm_latents` puts a row's keys: `times` copies side by side (the
/// keys, and the values, which are the same), from value `at` of an output
/// row of `row` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatentPlace {
    /// The values before the latent, which are not normed.
    pub turned: usize,
    pub latent: usize,
    pub at: usize,
    pub times: usize,
    pub row: usize,
}

pub fn check_norm_latents(
    x: usize,
    weight: usize,
    rows: usize,
    p: &LatentPlace,
    out: usize,
) -> Result<(), BackendError> {
    let op = "norm_latents";
    let width = p.turned + p.latent;
    check_rows(op, 1, p.latent, &[weight])?;
    check_rows(op, rows, width, &[x])?;
    check_rows(op, rows, p.row, &[out])?;
    if p.latent == 0 || p.at + p.times * width > p.row {
        return Err(BackendError::Shape {
            op,
            detail: format!("{p:?}"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_that_do_not_fit_are_refused() {
        let m = HeadMatmul {
            heads: 2,
            skip: 1,
            keep: true,
            ins: 3,
            outs: 4,
            row: 12,
        };
        assert_eq!(m.each(), [4, 5]);
        assert!(check_matmul_heads(24, 16, 2, &m, 24).is_ok());
        assert!(check_matmul_heads(23, 16, 2, &m, 24).is_err());
        assert!(check_matmul_heads(24, 15, 2, &m, 24).is_err());
        assert!(check_matmul_heads(24, 16, 2, &HeadMatmul { row: 9, ..m }, 24).is_err());
        let p = LatentPlace {
            turned: 2,
            latent: 3,
            at: 4,
            times: 2,
            row: 14,
        };
        assert!(check_norm_latents(10, 3, 2, &p, 28).is_ok());
        assert!(check_norm_latents(10, 3, 2, &LatentPlace { at: 5, ..p }, 28).is_err());
        assert!(check_norm_latents(10, 2, 2, &p, 28).is_err());
    }
}
