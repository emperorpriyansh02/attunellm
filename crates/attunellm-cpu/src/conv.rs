//! 1-D convolution as im2col: the reference the GPU kernel is checked against.

use attunellm_core::{Conv1d, Conv2d};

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

/// Unfolds `batch` images of `conv.rows` × `conv.cols` positions (channels
/// last) of `x` (see `Backend::im2col_2d`) into `out`.
pub fn im2col_2d(x: &[f32], conv: Conv2d, batch: usize, out: &mut [f32]) {
    let Some((rows, cols)) = conv.out_shape() else {
        return;
    };
    let (c, k, width) = (conv.channels, conv.kernel, conv.width());
    let [[above, _], [left, _]] = conv.pad;
    let image = conv.rows * conv.cols * c;
    for b in 0..batch {
        let img = &x[b * image..(b + 1) * image];
        for r in 0..rows {
            for q in 0..cols {
                let at = ((b * rows + r) * cols + q) * width;
                let patch = &mut out[at..at + width];
                for (t, tap) in patch.chunks_exact_mut(c).enumerate() {
                    let (i, j) = (t / k, t % k);
                    let src_r = (r * conv.stride + i).checked_sub(above);
                    let src_c = (q * conv.stride + j).checked_sub(left);
                    match (src_r, src_c) {
                        (Some(sr), Some(sc)) if sr < conv.rows && sc < conv.cols => {
                            let from = (sr * conv.cols + sc) * c;
                            tap.copy_from_slice(&img[from..from + c]);
                        }
                        _ => tap.fill(0.0),
                    }
                }
            }
        }
    }
}

/// A plain 2-D convolution (PyTorch's `conv2d` with weights
/// [out][in][kernel][kernel], the image's rows first), for tests: channels
/// last in and out.
pub fn conv2d(x: &[f32], w: &[f32], bias: &[f32], conv: Conv2d, batch: usize) -> Vec<f32> {
    let (rows, cols) = conv.out_shape().unwrap_or((0, 0));
    let (c, k) = (conv.channels, conv.kernel);
    let outs = w.len() / (c * k * k);
    let [[above, _], [left, _]] = conv.pad;
    let mut y = vec![0.0f32; batch * rows * cols * outs];
    for b in 0..batch {
        for r in 0..rows {
            for q in 0..cols {
                for o in 0..outs {
                    let mut acc = bias[o];
                    for i in 0..k {
                        for j in 0..k {
                            let (Some(sr), Some(sc)) = (
                                (r * conv.stride + i).checked_sub(above),
                                (q * conv.stride + j).checked_sub(left),
                            ) else {
                                continue;
                            };
                            if sr >= conv.rows || sc >= conv.cols {
                                continue;
                            }
                            for ch in 0..c {
                                let xv = x[((b * conv.rows + sr) * conv.cols + sc) * c + ch];
                                acc += w[((o * c + ch) * k + i) * k + j] * xv;
                            }
                        }
                    }
                    y[((b * rows + r) * cols + q) * outs + o] = acc;
                }
            }
        }
    }
    y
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

    /// im2col_2d then a matmul with the weights as [out][i][j][in] gives the
    /// convolution, for odd and even sizes and several channels.
    #[test]
    fn im2col_2d_then_matmul_is_a_convolution() {
        for (rows, cols, channels) in [(5, 7, 1), (6, 4, 3), (9, 8, 2)] {
            let conv = Conv2d {
                rows,
                cols,
                channels,
                kernel: 3,
                stride: 2,
                pad: [[1, 1]; 2],
            };
            let (batch, outs) = (2, 4);
            let x: Vec<f32> = (0..batch * rows * cols * channels)
                .map(|i| (i as f32 * 0.29).sin())
                .collect();
            let w: Vec<f32> = (0..outs * channels * 9)
                .map(|i| (i as f32 * 0.13).cos())
                .collect();
            let bias = [0.2, -0.1, 0.0, 0.4];
            let want = conv2d(&x, &w, &bias, conv, batch);
            let (r, q) = conv.out_shape().unwrap();
            assert_eq!((r, q), (rows.div_ceil(2), cols.div_ceil(2)));
            let mut cols_buf = vec![f32::NAN; batch * r * q * conv.width()];
            im2col_2d(&x, conv, batch, &mut cols_buf);
            // [out][in][i][j] → [out][i][j][in].
            let mut wt = vec![0.0; w.len()];
            for o in 0..outs {
                for ch in 0..channels {
                    for t in 0..9 {
                        wt[(o * 9 + t) * channels + ch] = w[(o * channels + ch) * 9 + t];
                    }
                }
            }
            let width = conv.width();
            for p in 0..batch * r * q {
                for o in 0..outs {
                    let got: f32 = bias[o]
                        + (0..width)
                            .map(|v| wt[o * width + v] * cols_buf[p * width + v])
                            .sum::<f32>();
                    assert!((got - want[p * outs + o]).abs() < 1e-5, "{p} {o}");
                }
            }
        }
    }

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
