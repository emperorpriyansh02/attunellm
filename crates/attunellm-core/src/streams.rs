//! Hyper-connections (Qwen4): the residual is `count` streams of `width`
//! values side by side in each row. A block of a layer reads a gated mean of
//! the normed streams, and what it gives is added to every stream with a
//! weight of that stream's own. Here are the shapes of the backend's
//! operations on them, and what each checks.

use crate::backend::{BackendError, check_rows};

/// A row of `count` streams of `width` values each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Streams {
    pub count: usize,
    pub width: usize,
}

/// The most streams the kernels run.
pub const MAX_STREAMS: usize = 8;

impl Streams {
    /// Values in a row, all streams together.
    pub fn values(self) -> usize {
        self.count * self.width
    }

    fn check(self, op: &'static str) -> Result<(), BackendError> {
        if self.width == 0 || !(1..=MAX_STREAMS).contains(&self.count) {
            return Err(BackendError::Shape {
                op,
                detail: format!("{self:?}: 1 to {MAX_STREAMS} streams"),
            });
        }
        Ok(())
    }
}

/// A causal depthwise convolution over a sequence's rows: `out[t][c] =
/// Σ_j w[c][j] · x[t − (kernel − 1 − j) · dilation][c]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CausalConv {
    pub channels: usize,
    pub kernel: usize,
    pub dilation: usize,
}

impl CausalConv {
    /// The rows before a chunk it reads.
    pub fn reach(self) -> usize {
        self.kernel.saturating_sub(1) * self.dilation
    }

    /// Values one sequence keeps of them.
    pub fn state(self) -> usize {
        self.reach() * self.channels
    }
}

/// `x` and `out` hold `rows` rows of streams, `weight` a value for each.
pub fn check_stream_norm(
    s: Streams,
    rows: usize,
    weight: usize,
    rows_of: &[usize],
) -> Result<(), BackendError> {
    let op = "stream_norm";
    s.check(op)?;
    check_rows(op, 1, s.values(), &[weight])?;
    check_rows(op, rows, s.values(), rows_of)
}

/// `x` (rows of streams), `y` (rows of one) and `gains` (`stride` values a
/// row, the streams' from `at`).
pub fn check_add_streams(
    s: Streams,
    rows: usize,
    [x, y, gains]: [usize; 3],
    [at, stride]: [usize; 2],
) -> Result<(), BackendError> {
    let op = "add_streams";
    s.check(op)?;
    check_rows(op, rows, s.values(), &[x])?;
    check_rows(op, rows, s.width, &[y])?;
    check_rows(op, rows, stride, &[gains])?;
    if at + s.count > stride {
        return Err(BackendError::Shape {
            op,
            detail: format!("gains {at}..{} of rows of {stride}", at + s.count),
        });
    }
    Ok(())
}

/// `low` holds `rows` rows of `stride` values, the first `rank` of which are
/// read; `out` gets `rows` rows of `rank`.
pub fn check_stream_rank(
    [rank, stride]: [usize; 2],
    rows: usize,
    low: usize,
    out: usize,
) -> Result<(), BackendError> {
    let op = "stream_rank";
    if rank == 0 || rank > stride {
        return Err(BackendError::Shape {
            op,
            detail: format!("{rank} values of rows of {stride}"),
        });
    }
    check_rows(op, rows, stride, &[low])?;
    check_rows(op, rows, rank, &[out])
}

/// `gate` and `x` are rows of streams, `out` rows of one.
pub fn check_mix_streams(
    s: Streams,
    rows: usize,
    [gate, x, out]: [usize; 3],
) -> Result<(), BackendError> {
    let op = "mix_streams";
    s.check(op)?;
    check_rows(op, rows, s.values(), &[gate, x])?;
    check_rows(op, rows, s.width, &[out])
}

/// `key`, `query` and `out` are rows of streams, `value` rows of one.
pub fn check_gate_streams(
    s: Streams,
    rows: usize,
    [key, query, value, out]: [usize; 4],
) -> Result<(), BackendError> {
    let op = "gate_streams";
    s.check(op)?;
    check_rows(op, rows, s.values(), &[key, query, out])?;
    check_rows(op, rows, s.width, &[value])
}

/// Sizes for `add_causal_conv1d`; returns the state's slots.
pub fn check_causal_conv1d(
    conv: CausalConv,
    rows: usize,
    [x, weight, state, out]: [usize; 4],
) -> Result<usize, BackendError> {
    let op = "add_causal_conv1d";
    if conv.channels == 0 || !(2..=8).contains(&conv.kernel) || conv.dilation == 0 {
        return Err(BackendError::Shape {
            op,
            detail: format!("{conv:?}: 2 to 8 taps"),
        });
    }
    check_rows(op, rows, conv.channels, &[x, out])?;
    check_rows(op, conv.channels, conv.kernel, &[weight])?;
    Ok(state / conv.state())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO: Streams = Streams { count: 2, width: 4 };

    #[test]
    fn streams_must_fit_their_rows() {
        assert!(check_stream_norm(TWO, 3, 8, &[24, 24]).is_ok());
        assert!(check_stream_norm(TWO, 3, 7, &[24]).is_err());
        assert!(check_stream_norm(TWO, 3, 8, &[24, 23]).is_err());
        let many = Streams { count: 9, width: 4 };
        assert!(check_stream_norm(many, 1, 36, &[36]).is_err());
        assert!(check_add_streams(TWO, 3, [24, 12, 15], [3, 5]).is_ok());
        assert!(check_add_streams(TWO, 3, [24, 12, 15], [4, 5]).is_err());
        assert!(check_stream_rank([3, 5], 3, 15, 9).is_ok());
        assert!(check_stream_rank([6, 5], 3, 18, 18).is_err());
        assert!(check_mix_streams(TWO, 3, [24, 24, 12]).is_ok());
        assert!(check_mix_streams(TWO, 3, [24, 24, 11]).is_err());
        assert!(check_gate_streams(TWO, 3, [24, 24, 12, 24]).is_ok());
        assert!(check_gate_streams(TWO, 3, [24, 23, 12, 24]).is_err());
    }

    #[test]
    fn a_convolution_keeps_the_rows_its_taps_reach() {
        let conv = CausalConv {
            channels: 8,
            kernel: 4,
            dilation: 3,
        };
        assert_eq!((conv.reach(), conv.state()), (9, 72));
        assert_eq!(check_causal_conv1d(conv, 2, [16, 32, 150, 16]).unwrap(), 2);
        assert!(check_causal_conv1d(conv, 2, [16, 31, 150, 16]).is_err());
        let one = CausalConv { kernel: 1, ..conv };
        assert!(check_causal_conv1d(one, 2, [16, 8, 150, 16]).is_err());
    }
}
