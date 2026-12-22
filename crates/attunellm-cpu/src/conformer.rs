//! The reference for FastConformer's ops: ReLU and SiLU, depthwise
//! convolutions over time and over images, and attention with
//! Transformer-XL's relative positions.

use attunellm_core::{Activation, Conv2d, RelPosAttention};

pub fn activate(x: &mut [f32], act: Activation) {
    match act {
        Activation::Relu => x.iter_mut().for_each(|v| *v = v.max(0.0)),
        Activation::Silu => x.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp()),
    }
}

/// `out[t][c] = bias[c] + Σ_k w[c][k] · x[t + k − (K − 1)/2][c]` within
/// each row's window `bounds[2t]..bounds[2t + 1]`.
pub fn depthwise_conv1d(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    channels: usize,
    kernel: usize,
    bounds: &[u32],
    out: &mut [f32],
) {
    let half = (kernel / 2) as isize;
    for (t, row) in out.chunks_exact_mut(channels).enumerate() {
        let (first, end) = (bounds[2 * t] as isize, bounds[2 * t + 1] as isize);
        for (c, o) in row.iter_mut().enumerate() {
            let mut acc = bias[c];
            for k in 0..kernel {
                let s = t as isize + k as isize - half;
                if s >= first && s < end {
                    acc += w[c * kernel + k] * x[s as usize * channels + c];
                }
            }
            *o = acc;
        }
    }
}

/// `batch` images of `conv.rows × conv.cols` positions, channels last;
/// `w[c][i][j]`.
pub fn depthwise_conv2d(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    conv: Conv2d,
    batch: usize,
    out: &mut [f32],
) {
    let Some((rows, cols)) = conv.out_shape() else {
        return;
    };
    let (ch, k) = (conv.channels, conv.kernel);
    let at = |n: usize, s: usize| (n * conv.stride) as isize - conv.pad as isize + s as isize;
    for b in 0..batch {
        let image = &x[b * conv.rows * conv.cols * ch..];
        for r in 0..rows {
            for q in 0..cols {
                let o = &mut out[((b * rows + r) * cols + q) * ch..][..ch];
                for (c, v) in o.iter_mut().enumerate() {
                    let mut acc = bias[c];
                    for i in 0..k {
                        let y = at(r, i);
                        if y < 0 || y >= conv.rows as isize {
                            continue;
                        }
                        for j in 0..k {
                            let z = at(q, j);
                            if z < 0 || z >= conv.cols as isize {
                                continue;
                            }
                            acc += w[(c * k + i) * k + j]
                                * image[(y as usize * conv.cols + z as usize) * ch + c];
                        }
                    }
                    *v = acc;
                }
            }
        }
    }
}

/// One LSTM cell step per row (gates i, f, g, o, each `hidden` wide).
pub fn lstm_cell(gates: &[f32], hidden: usize, c: &mut [f32], h: &mut [f32]) {
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    for ((g, c), h) in gates
        .chunks_exact(4 * hidden)
        .zip(c.chunks_exact_mut(hidden))
        .zip(h.chunks_exact_mut(hidden))
    {
        for k in 0..hidden {
            let (i, f) = (sigmoid(g[k]), sigmoid(g[hidden + k]));
            let (cell, o) = (g[2 * hidden + k].tanh(), sigmoid(g[3 * hidden + k]));
            c[k] = f * c[k] + i * cell;
            h[k] = o * c[k].tanh();
        }
    }
}

/// Row i, head h: softmax over its window's rows j of
/// `((q_i + u)·k_j + (q_i + v)·p[centre − (i − j)]) / √d`, times v_j.
pub fn rel_pos_attention(
    qkv: &[f32],
    p: &[f32],
    u: &[f32],
    v: &[f32],
    a: RelPosAttention,
    bounds: &[u32],
    out: &mut [f32],
) {
    let (width, d) = (a.width(), a.head_dim);
    let centre = a.centre() as isize;
    let scale = 1.0 / (d as f32).sqrt();
    let mut scores = Vec::new();
    for i in 0..a.rows {
        let (first, end) = (bounds[2 * i] as usize, bounds[2 * i + 1] as usize);
        for h in 0..a.heads {
            let q = &qkv[i * 3 * width + h * d..][..d];
            scores.clear();
            for j in first..end {
                let k = &qkv[j * 3 * width + width + h * d..][..d];
                let pr = (centre - (i as isize - j as isize)) as usize;
                let pos = &p[pr * width + h * d..][..d];
                let mut s = 0.0f32;
                for e in 0..d {
                    s += (q[e] + u[h * d + e]) * k[e] + (q[e] + v[h * d + e]) * pos[e];
                }
                scores.push(s * scale);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                total += *s;
            }
            let o = &mut out[i * width + h * d..][..d];
            o.iter_mut().for_each(|x| *x = 0.0);
            for (n, j) in (first..end).enumerate() {
                let val = &qkv[j * 3 * width + 2 * width + h * d..][..d];
                let wgt = scores[n] / total;
                for e in 0..d {
                    o[e] += wgt * val[e];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_lstm_cell_steps_as_pytorch_does() {
        // i = σ(0) = 0.5, f = σ(0) = 0.5, g = tanh(0) = 0, o = σ(0) = 0.5.
        let (mut c, mut h) = (vec![2.0], vec![9.0]);
        lstm_cell(&[0.0, 0.0, 0.0, 0.0], 1, &mut c, &mut h);
        assert_eq!(c, [1.0]);
        assert!((h[0] - 0.5 * 1f32.tanh()).abs() < 1e-7);
        // A large input gate and cell: c = 0·c_old... f = σ(−50) ≈ 0.
        let (mut c, mut h) = (vec![2.0], vec![0.0]);
        lstm_cell(&[50.0, -50.0, 50.0, 50.0], 1, &mut c, &mut h);
        assert!((c[0] - 1.0).abs() < 1e-6 && (h[0] - 1f32.tanh()).abs() < 1e-6);
    }

    #[test]
    fn relu_and_silu() {
        let mut x = vec![-1.0, 0.0, 2.0];
        activate(&mut x, Activation::Relu);
        assert_eq!(x, [0.0, 0.0, 2.0]);
        let mut y = vec![0.0, 1.0];
        activate(&mut y, Activation::Silu);
        assert_eq!(y[0], 0.0);
        assert!((y[1] - 0.731_058_6).abs() < 1e-6);
    }

    /// Two windows of 3 and 2 rows, one channel, kernel 3 of [1, 10, 100]:
    /// no row reads across a window's edge.
    #[test]
    fn a_depthwise_conv_stays_in_its_window() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let bounds = [0, 3, 0, 3, 0, 3, 3, 5, 3, 5];
        let mut out = [0.0; 5];
        depthwise_conv1d(&x, &[1.0, 10.0, 100.0], &[0.5], 1, 3, &bounds, &mut out);
        // t: x[t-1] + 10 x[t] + 100 x[t+1] (+ 0.5), zero past the window.
        assert_eq!(out, [210.5, 321.5, 32.5, 540.5, 54.5]);
    }

    /// A 3×3 image of 2 channels, stride 2, pad 1: 2×2 outputs; channel 1's
    /// kernel picks the centre tap only.
    #[test]
    fn a_depthwise_conv2d_reads_each_channel_alone() {
        let conv = Conv2d {
            rows: 3,
            cols: 3,
            channels: 2,
            kernel: 3,
            stride: 2,
            pad: 1,
        };
        let x: Vec<f32> = (0..18).map(|i| i as f32).collect();
        let mut w = vec![1.0; 9];
        let mut centre = vec![0.0; 9];
        centre[4] = 1.0;
        w.extend(centre);
        let mut out = vec![0.0; 8];
        depthwise_conv2d(&x, &w, &[0.0, 1.0], conv, 1, &mut out);
        // Channel 0 sums the taps inside the image: at (0, 0) positions
        // (0,0),(0,1),(1,0),(1,1) → 0 + 2 + 6 + 8. Channel 1 is the centre
        // tap, x at (2r, 2q), plus its bias 1.
        assert_eq!(out, [16.0, 2.0, 24.0, 6.0, 40.0, 14.0, 48.0, 18.0]);
    }

    /// With p, u and v at zero it is plain attention; a position table that
    /// favours distance 0 strongly makes each row attend to itself.
    #[test]
    fn relative_positions_shift_the_scores() {
        let a = RelPosAttention {
            rows: 2,
            heads: 1,
            head_dim: 1,
            positions: 3,
        };
        // q, k, v per row.
        let qkv = [1.0, 1.0, 10.0, 1.0, 1.0, 20.0];
        let bounds = [0, 2, 0, 2];
        let mut out = [0.0; 2];
        rel_pos_attention(&qkv, &[0.0; 3], &[0.0], &[0.0], a, &bounds, &mut out);
        assert_eq!(out, [15.0, 15.0]);
        // p[centre] (distance 0) = 100: q·p = 100 for j = i.
        rel_pos_attention(
            &qkv,
            &[0.0, 100.0, 0.0],
            &[0.0],
            &[0.0],
            a,
            &bounds,
            &mut out,
        );
        assert!((out[0] - 10.0).abs() < 1e-3 && (out[1] - 20.0).abs() < 1e-3);
    }
}
