//! 1-D convolution as im2col: the reference the GPU kernel is checked against.

use attunellm_core::Conv1d;

/// Unfolds `batch` sequences of `conv.rows` rows of `x` (see
/// `Backend::im2col`) into `out`, one output row after another.
pub fn im2col(x: &[f32], conv: Conv1d, batch: usize, out: &mut [f32]) {
    let Some(rows) = conv.out_rows() else {
        return;
    };
    let (c, width) = (conv.channels, conv.width());
    for b in 0..batch {
        let seq = &x[b * conv.rows * c..(b + 1) * conv.rows * c];
        for t in 0..rows {
            let row = &mut out[(b * rows + t) * width..(b * rows + t + 1) * width];
            for (j, tap) in row.chunks_exact_mut(c).enumerate() {
                let src = (t * conv.stride + j).checked_sub(conv.pad);
                match src.filter(|&s| s < conv.rows) {
                    Some(s) => tap.copy_from_slice(&seq[s * c..(s + 1) * c]),
                    None => tap.fill(0.0),
                }
            }
        }
    }
}

/// A plain 1-D convolution (PyTorch's `conv1d`, weights [out][in][kernel]),
/// for tests: `batch` sequences of `conv.rows` rows in, `out_rows` rows of
/// `w.len() / (in · kernel)` out.
pub fn conv1d(x: &[f32], w: &[f32], bias: &[f32], conv: Conv1d, batch: usize) -> Vec<f32> {
    let rows = conv.out_rows().unwrap_or(0);
    let (c, k) = (conv.channels, conv.kernel);
    let outs = w.len() / (c * k);
    let mut y = vec![0.0f32; batch * rows * outs];
    for b in 0..batch {
        for t in 0..rows {
            for o in 0..outs {
                let mut acc = bias[o];
                for j in 0..k {
                    let Some(s) = (t * conv.stride + j).checked_sub(conv.pad) else {
                        continue;
                    };
                    if s >= conv.rows {
                        continue;
                    }
                    for i in 0..c {
                        acc += w[(o * c + i) * k + j] * x[(b * conv.rows + s) * c + i];
                    }
                }
                y[(b * rows + t) * outs + o] = acc;
            }
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    /// im2col then a matmul with the weights as [out][kernel][in] gives the
    /// convolution, for both of Whisper's stem layers' shapes.
    #[test]
    fn im2col_then_matmul_is_a_convolution() {
        for (stride, rows) in [(1, 7), (2, 7), (2, 8)] {
            let conv = Conv1d {
                rows,
                channels: 3,
                kernel: 3,
                stride,
                pad: 1,
            };
            let (batch, outs) = (2, 4);
            let x: Vec<f32> = (0..batch * rows * 3)
                .map(|i| (i as f32 * 0.37).sin())
                .collect();
            let w: Vec<f32> = (0..outs * 3 * 3).map(|i| (i as f32 * 0.11).cos()).collect();
            let bias = [0.1, -0.2, 0.3, 0.0];
            let want = conv1d(&x, &w, &bias, conv, batch);
            let out_rows = conv.out_rows().unwrap();
            assert_eq!(out_rows, if stride == 1 { rows } else { rows.div_ceil(2) });
            let mut cols = vec![f32::NAN; batch * out_rows * conv.width()];
            im2col(&x, conv, batch, &mut cols);
            // [out][in][kernel] → [out][kernel][in].
            let mut wt = vec![0.0; w.len()];
            for o in 0..outs {
                for i in 0..3 {
                    for j in 0..3 {
                        wt[(o * 3 + j) * 3 + i] = w[(o * 3 + i) * 3 + j];
                    }
                }
            }
            for r in 0..batch * out_rows {
                for o in 0..outs {
                    let got: f32 =
                        bias[o] + (0..9).map(|k| wt[o * 9 + k] * cols[r * 9 + k]).sum::<f32>();
                    assert!((got - want[r * outs + o]).abs() < 1e-5, "{r} {o}");
                }
            }
        }
    }
}
