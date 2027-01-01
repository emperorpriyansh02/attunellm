//! Two-dimensional convolutions for the towers that see and hear, some rows at
//! a time: what a convolution reads, unfolded for a matmul, takes many times
//! the room of the picture itself.

use attunellm_core::{Backend, Conv2d};

use crate::error::ModelError;

/// The most values a slice unfolds to, unless one row of it is more.
pub const UNFOLDED: usize = 4 << 20;

/// Some rows of what a convolution makes, and the rows they are made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slice {
    /// The first row it reads.
    pub from: usize,
    /// The first it makes, and how many.
    pub first: usize,
    pub rows: usize,
    /// The convolution over those rows alone.
    pub conv: Conv2d,
    /// It reads all there is.
    pub whole: bool,
}

/// `conv` in slices that unfold to `most` values at most.
pub fn slices(conv: Conv2d, most: usize) -> Vec<Slice> {
    let Some((rows, cols)) = conv.out_shape() else {
        return Vec::new();
    };
    let each = (most / (cols * conv.width()).max(1)).max(1);
    let above = conv.pad[0][0];
    let slice = |first: usize| {
        let n = each.min(rows - first);
        // Counted from the first zero above.
        let top = first * conv.stride;
        let end = top + (n - 1) * conv.stride + conv.kernel;
        let from = top.saturating_sub(above).min(conv.rows);
        let to = end.saturating_sub(above).clamp(from, conv.rows);
        let zeros = [above.saturating_sub(top), end.saturating_sub(above + to)];
        Slice {
            from,
            first,
            rows: n,
            conv: Conv2d {
                rows: to - from,
                pad: [zeros, conv.pad[1]],
                ..conv
            },
            whole: to - from == conv.rows,
        }
    };
    (0..rows).step_by(each).map(slice).collect()
}

/// Room to unfold slices.
pub struct Unfold<B: Backend> {
    part: B::Buffer,
    cols: B::Buffer,
}

impl<B: Backend> Unfold<B> {
    /// For slices of up to `UNFOLDED` values of any of `convs`.
    pub fn new(b: &B, convs: impl IntoIterator<Item = Conv2d>) -> Result<Self, ModelError> {
        let (mut part, mut cols) = (1, 1);
        for s in convs.into_iter().flat_map(|c| slices(c, UNFOLDED)) {
            let c = s.conv;
            if !s.whole {
                part = part.max(c.rows * c.cols * c.channels);
            }
            let (rows, across) = c.out_shape().unwrap_or((0, 0));
            cols = cols.max(rows * across * c.width());
        }
        Ok(Self {
            part: b.alloc(part)?,
            cols: b.alloc(cols)?,
        })
    }

    /// What slice `s` of a convolution over `x` reads, a row for each place it
    /// makes.
    pub fn run(&mut self, b: &B, x: &B::Buffer, s: &Slice) -> Result<&B::Buffer, ModelError> {
        let row = s.conv.cols * s.conv.channels;
        let x = match s.whole {
            true => x,
            false => {
                b.copy(x, s.from * row, &mut self.part, 0, s.conv.rows * row)?;
                &self.part
            }
        };
        b.im2col_2d(x, s.conv, 1, &mut self.cols)?;
        Ok(&self.cols)
    }
}

/// A convolution's weights, [out][from][taps][taps] in the file, with the
/// channels last: [out][taps][taps][from], as a matmul over what `Unfold`
/// makes needs them.
pub fn channels_last(w: &[f32], from: usize, taps: usize) -> Vec<f32> {
    let all = taps * taps;
    w.chunks_exact((from * all).max(1))
        .flat_map(|filter| {
            let value = |i: usize| filter[i % from * all + i / from];
            (0..filter.len()).map(value).collect::<Vec<f32>>()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use attunellm_cpu::CpuBackend;

    /// Whatever the size of the slices, they unfold to what the whole does.
    #[test]
    fn slices_make_what_the_whole_does() {
        let b = CpuBackend;
        for (rows, kernel, stride, pad) in [
            (12, 3, 2, [[0, 1], [0, 1]]),
            (13, 5, 2, [[1, 2], [2, 2]]),
            (11, 3, 2, [[0, 2], [1, 1]]),
            (9, 3, 1, [[1, 1], [1, 1]]),
        ] {
            let conv = Conv2d {
                rows,
                cols: 7,
                channels: 2,
                kernel,
                stride,
                pad,
            };
            let x: Vec<f32> = (0..rows * 14).map(|i| i as f32 + 1.0).collect();
            let (made, cols) = conv.out_shape().unwrap();
            let row = cols * conv.width();
            let mut want = vec![f32::NAN; made * row];
            b.im2col_2d(&x, conv, 1, &mut want).unwrap();
            let mut room = Unfold::new(&b, [conv]).unwrap();
            room.part = vec![f32::NAN; x.len()];
            for each in [1, 2, 3, made] {
                let all = slices(conv, each * row);
                assert_eq!(all.iter().map(|s| s.rows).sum::<usize>(), made);
                for s in all {
                    let got = &room.run(&b, &x, &s).unwrap()[..s.rows * row];
                    assert_eq!(got, &want[s.first * row..][..s.rows * row], "{s:?}");
                }
            }
        }
    }
}
