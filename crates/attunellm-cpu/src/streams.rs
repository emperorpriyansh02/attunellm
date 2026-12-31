//! Hyper-connections and the n-gram embedding's gate and convolution
//! (Qwen4), row by row: the definition the GPU kernels are tested against.
//! See `Backend::stream_norm` and the operations after it.

use attunellm_core::{CausalConv, SPAN, Streams};

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn stream_norm(x: &[f32], s: Streams, weight: &[f32], eps: f32, rows: usize, out: &mut [f32]) {
    let d = s.width;
    for i in 0..rows * s.count {
        let (x, w) = (&x[i * d..][..d], &weight[i % s.count * d..][..d]);
        let mean = x.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (mean + eps).sqrt();
        for ((o, v), w) in out[i * d..][..d].iter_mut().zip(x).zip(w) {
            *o = v * inv * w;
        }
    }
}

pub fn add_streams(
    x: &mut [f32],
    y: &[f32],
    gains: &[f32],
    [at, stride]: [usize; 2],
    s: Streams,
    rows: usize,
) {
    let d = s.width;
    for r in 0..rows {
        for i in 0..s.count {
            let gain = 2.0 * sigmoid(gains[r * stride + at + i] / s.count as f32);
            let stream = &mut x[(r * s.count + i) * d..][..d];
            for (x, y) in stream.iter_mut().zip(&y[r * d..]) {
                *x += gain * y;
            }
        }
    }
}

pub fn stream_rank(
    low: &[f32],
    [rank, stride]: [usize; 2],
    count: usize,
    rows: usize,
    out: &mut [f32],
) {
    for r in 0..rows {
        for (o, v) in out[r * rank..][..rank].iter_mut().zip(&low[r * stride..]) {
            *o = silu(v / count as f32);
        }
    }
}

pub fn mix_streams(gate: &[f32], x: &[f32], s: Streams, rows: usize, out: &mut [f32]) {
    let (d, row) = (s.width, s.values());
    for r in 0..rows {
        for j in 0..d {
            let sum: f32 = (0..s.count)
                .map(|i| r * row + i * d + j)
                .map(|at| sigmoid(gate[at]) * x[at])
                .sum();
            out[r * d + j] = sum / s.count as f32;
        }
    }
}

pub fn gate_streams(
    key: &[f32],
    query: &[f32],
    value: &[f32],
    s: Streams,
    rows: usize,
    out: &mut [f32],
) {
    let d = s.width;
    for i in 0..rows * s.count {
        let of = i * d..(i + 1) * d;
        let dot: f32 = key[of.clone()]
            .iter()
            .zip(&query[of.clone()])
            .map(|(k, q)| k * q)
            .sum();
        let g = dot / (d as f32).sqrt();
        // Of 0, torch's sign is 0.
        let sign = if g == 0.0 { 0.0 } else { g.signum() };
        let gate = sigmoid(g.abs().max(1e-6).sqrt() * sign);
        for (o, v) in out[of].iter_mut().zip(&value[i / s.count * d..]) {
            *o = gate * v;
        }
    }
}

pub fn add_causal_conv1d(
    x: &[f32],
    weight: &[f32],
    conv: CausalConv,
    spans: &[u32],
    state: &mut [f32],
    out: &mut [f32],
) {
    let (c, k, reach) = (conv.channels, conv.kernel, conv.reach());
    for s in spans.chunks_exact(SPAN) {
        let [first, n, slot] = [s[0], s[1], s[2]].map(|v| v as usize);
        let st = &mut state[slot * conv.state()..][..conv.state()];
        if s[3] == 1 {
            st.fill(0.0);
        }
        // The slot's rows, then the chunk's.
        let mut all = st.to_vec();
        all.extend_from_slice(&x[first * c..(first + n) * c]);
        for t in 0..n {
            for ch in 0..c {
                let sum: f32 = (0..k)
                    .map(|j| weight[ch * k + j] * all[(t + j * conv.dilation) * c + ch])
                    .sum();
                out[(first + t) * c + ch] += silu(sum);
            }
        }
        st.copy_from_slice(&all[n * c..(n + reach) * c]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO: Streams = Streams { count: 2, width: 2 };

    #[test]
    fn each_stream_is_normed_apart_with_its_own_weights() {
        let mut out = [0.0; 4];
        stream_norm(
            &[3.0, 4.0, 0.0, -2.0],
            TWO,
            &[1.0, 1.0, 5.0, 2.0],
            0.0,
            1,
            &mut out,
        );
        let (a, b) = (12.5f32.sqrt(), 2f32.sqrt());
        assert_eq!(out, [3.0 / a, 4.0 / a, 0.0, -2.0 / b * 2.0]);
    }

    #[test]
    fn streams_take_what_a_block_gives_by_their_gains() {
        // Gains of 0 count once (2 · sigmoid(0)), a large one twice.
        let mut x = [1.0, 1.0, 1.0, 1.0];
        add_streams(&mut x, &[10.0, 20.0], &[9.0, 0.0, 200.0], [1, 3], TWO, 1);
        assert_eq!(x, [11.0, 21.0, 21.0, 41.0]);
    }

    #[test]
    fn the_mix_is_a_gated_mean() {
        let mut out = [0.0; 2];
        mix_streams(
            &[0.0, 200.0, 0.0, -200.0],
            &[2.0, 3.0, 4.0, 5.0],
            TWO,
            1,
            &mut out,
        );
        assert_eq!(out, [1.5, 1.5]);
        let mut low = [0.0; 2];
        stream_rank(&[2.0, -2.0, 7.0], [2, 3], 2, 1, &mut low);
        assert_eq!(low, [silu(1.0), silu(-1.0)]);
    }

    #[test]
    fn a_stream_takes_the_value_by_its_key_and_query() {
        let mut out = [0.0; 4];
        gate_streams(
            &[1.0, 1.0, 0.0, 0.0],
            &[-2.0, -2.0, 3.0, 3.0],
            &[8.0, 4.0],
            TWO,
            1,
            &mut out,
        );
        let g = sigmoid(-(4.0 / 2f32.sqrt()).sqrt());
        assert_eq!(out, [8.0 * g, 4.0 * g, 4.0, 2.0]);
    }

    #[test]
    fn a_dilated_convolution_carries_its_rows_across_chunks() {
        let conv = CausalConv {
            channels: 2,
            kernel: 3,
            dilation: 2,
        };
        let x: Vec<f32> = (0..14).map(|i| (i as f32 * 0.7).sin()).collect();
        let weight = [0.5, -1.0, 2.0, 1.0, 0.25, -0.5];
        let mut whole = vec![1.0; 14];
        let mut state = vec![9.0; conv.state()];
        add_causal_conv1d(&x, &weight, conv, &[0, 7, 0, 1], &mut state, &mut whole);
        for t in 0..7usize {
            for ch in 0..2 {
                let at = |back: usize| t.checked_sub(back).map_or(0.0, |t| x[t * 2 + ch]);
                let w = &weight[ch * 3..];
                let sum = w[0] * at(4) + w[1] * at(2) + w[2] * at(0);
                assert!((whole[t * 2 + ch] - 1.0 - silu(sum)).abs() < 1e-6);
            }
        }
        // In chunks of 1, 2 and 4 rows, in slot 1.
        let mut parts = vec![1.0; 14];
        let mut state = vec![9.0; 2 * conv.state()];
        for (from, to) in [(0, 1), (1, 3), (3, 7)] {
            let span = [0, (to - from) as u32, 1, u32::from(from == 0)];
            add_causal_conv1d(
                &x[from * 2..to * 2],
                &weight,
                conv,
                &span,
                &mut state,
                &mut parts[from * 2..to * 2],
            );
        }
        assert_eq!(parts, whole);
        assert_eq!(state[..conv.state()], vec![9.0; conv.state()]);
    }
}
