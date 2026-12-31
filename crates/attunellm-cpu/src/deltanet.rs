//! Qwen3.5's Gated DeltaNet, token by token: the definition the GPU kernels
//! are tested against. It follows transformers' recurrent path
//! (`torch_recurrent_gated_delta_rule`), which its chunked prefill path
//! equals up to rounding.
//!
//! Each step's rows come in chunks (`spans`, `SPAN` values each: first row,
//! rows, state slot, and 1 when the chunk starts its sequence). A chunk's
//! rows are consecutive tokens of one sequence; its state slot carries the
//! convolution's last inputs and the recurrent matrices from one chunk to
//! the next.

use attunellm_core::{DeltaNet, SPAN};

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `ln(1 + e^x)`, as PyTorch computes it (linear above 20).
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// One span: (first row, rows, slot, starts its sequence).
fn span(s: &[u32]) -> (usize, usize, usize, bool) {
    (s[0] as usize, s[1] as usize, s[2] as usize, s[3] == 1)
}

/// The causal depthwise convolution and SiLU; see `Backend::conv1d_silu`.
/// `state` holds `conv_dim × (K - 1)` values per slot, oldest input first.
pub fn conv1d_silu(
    input: &[f32],
    net: DeltaNet,
    weight: &[f32],
    spans: &[u32],
    state: &mut [f32],
    out: &mut [f32],
) {
    let (w, c, k) = (net.in_width(), net.conv_dim(), net.conv_kernel);
    let keep = k - 1;
    let mut window = vec![0.0; keep];
    for s in spans.chunks_exact(SPAN) {
        let (first, n, slot, fresh) = span(s);
        let st = &mut state[slot * c * keep..(slot + 1) * c * keep];
        if fresh {
            st.fill(0.0);
        }
        for ch in 0..c {
            let taps = &weight[ch * k..(ch + 1) * k];
            window.copy_from_slice(&st[ch * keep..(ch + 1) * keep]);
            for t in 0..n {
                let x = input[(first + t) * w + ch];
                let mut acc = taps[keep] * x;
                for (tap, prev) in taps.iter().zip(&window) {
                    acc += tap * prev;
                }
                out[(first + t) * c + ch] = silu(acc);
                window.rotate_left(1);
                window[keep - 1] = x;
            }
            st[ch * keep..(ch + 1) * keep].copy_from_slice(&window);
        }
    }
}

/// `x / √(Σx² + 1e-6)`, as transformers' and FLA's `l2norm`.
fn l2_normed(x: &[f32], out: &mut [f32]) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
    for (o, v) in out.iter_mut().zip(x) {
        *o = v * inv;
    }
}

/// The gated delta rule; see `Backend::gated_delta_rule`. `state` holds a
/// `k_dim × v_dim` matrix (row-major) per value head, per slot.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule(
    conv: &[f32],
    input: &[f32],
    net: DeltaNet,
    a_log: &[f32],
    dt_bias: &[f32],
    spans: &[u32],
    state: &mut [f32],
    out: &mut [f32],
) {
    let (c, w) = (net.conv_dim(), net.in_width());
    let (nv, dk, dv) = (net.n_v_heads, net.k_dim, net.v_dim);
    let (key_dim, per) = (net.key_dim(), dk * dv);
    let scale = 1.0 / (dk as f32).sqrt();
    let (mut q, mut k, mut kv) = (vec![0.0; dk], vec![0.0; dk], vec![0.0; dv]);
    for s in spans.chunks_exact(SPAN) {
        let (first, n, slot, fresh) = span(s);
        let st = &mut state[slot * nv * per..(slot + 1) * nv * per];
        if fresh {
            st.fill(0.0);
        }
        for row in first..first + n {
            let cr = &conv[row * c..(row + 1) * c];
            let ir = &input[row * w..(row + 1) * w];
            for h in 0..nv {
                let kh = net.key_head(h);
                l2_normed(&cr[kh * dk..(kh + 1) * dk], &mut q);
                q.iter_mut().for_each(|x| *x *= scale);
                l2_normed(&cr[key_dim + kh * dk..key_dim + (kh + 1) * dk], &mut k);
                let v = &cr[2 * key_dim + h * dv..2 * key_dim + (h + 1) * dv];
                let beta = sigmoid(ir[net.b_at() + h]);
                let a = ir[net.b_at() + nv + h];
                let decay = (-a_log[h].exp() * softplus(a + dt_bias[h])).exp();
                let m = &mut st[h * per..(h + 1) * per];
                m.iter_mut().for_each(|x| *x *= decay);
                // What the decayed state recalls for this key.
                kv.fill(0.0);
                for (i, &ki) in k.iter().enumerate() {
                    for (r, &s) in kv.iter_mut().zip(&m[i * dv..(i + 1) * dv]) {
                        *r += s * ki;
                    }
                }
                // Write the correction, then read with the query.
                let o =
                    &mut out[row * net.value_dim() + h * dv..row * net.value_dim() + (h + 1) * dv];
                o.fill(0.0);
                for i in 0..dk {
                    let mrow = &mut m[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        mrow[j] += k[i] * (v[j] - kv[j]) * beta;
                        o[j] += mrow[j] * q[i];
                    }
                }
            }
        }
    }
}

/// RMSNorm of each value head, times `silu(z)` or `sigmoid(z)`; see `Backend::gated_rms_norm`.
pub fn gated_rms_norm(
    x: &[f32],
    input: &[f32],
    net: DeltaNet,
    weight: &[f32],
    eps: f32,
    rows: usize,
    out: &mut [f32],
) {
    let (dv, w, vd) = (net.v_dim, net.in_width(), net.value_dim());
    let act = if net.sigmoid_gate { sigmoid } else { silu };
    for r in 0..rows {
        for h in 0..net.n_v_heads {
            let at = r * vd + h * dv;
            let head = &x[at..at + dv];
            let inv = 1.0 / (head.iter().map(|v| v * v).sum::<f32>() / dv as f32 + eps).sqrt();
            let z = &input[r * w + net.z_at() + h * dv..r * w + net.z_at() + (h + 1) * dv];
            for j in 0..dv {
                out[at + j] = head[j] * inv * weight[j] * act(z[j]);
            }
        }
    }
}

/// `x[i] *= sigmoid(gate[i])`.
pub fn sigmoid_mul(x: &mut [f32], gate: &[f32]) {
    for (v, g) in x.iter_mut().zip(gate) {
        *v *= sigmoid(*g);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One key head, one value head, both of one value: the rule by hand.
    const ONE: DeltaNet = DeltaNet {
        n_k_heads: 1,
        n_v_heads: 1,
        k_dim: 1,
        v_dim: 1,
        conv_kernel: 2,
        tiled: false,
        half_state: false,
        sigmoid_gate: false,
    };

    #[test]
    fn the_convolution_carries_its_inputs_across_chunks() {
        // conv_dim 3 (q, k, v of one value), in_width 3 + 1 + 2 = 6.
        let net = ONE;
        let w = net.in_width();
        let weight = [0.5, 2.0, 1.0, -1.0, 0.0, 3.0]; // per channel: previous, current
        let input: Vec<f32> = (0..3 * w).map(|i| (i as f32 * 0.37).sin()).collect();
        let x = |t: usize, ch: usize| input[t * w + ch];
        // All three rows as one chunk, from a fresh start.
        let mut state = vec![9.0; net.conv_state()];
        let mut whole = vec![0.0; 3 * 3];
        conv1d_silu(&input, net, &weight, &[0, 3, 0, 1], &mut state, &mut whole);
        for t in 0..3 {
            for ch in 0..3 {
                let prev = if t == 0 { 0.0 } else { x(t - 1, ch) };
                let want = silu(weight[ch * 2] * prev + weight[ch * 2 + 1] * x(t, ch));
                assert!((whole[t * 3 + ch] - want).abs() < 1e-6);
            }
        }
        // One row, then two in a later step (in slot 1): the state carries
        // the first row's inputs over, so the outputs are the same.
        let mut state = vec![7.0; 2 * net.conv_state()];
        let mut split = vec![0.0; 3 * 3];
        conv1d_silu(
            &input[..w],
            net,
            &weight,
            &[0, 1, 1, 1],
            &mut state,
            &mut split[..3],
        );
        conv1d_silu(
            &input[w..],
            net,
            &weight,
            &[0, 2, 1, 0],
            &mut state,
            &mut split[3..],
        );
        assert_eq!(split, whole);
        // Slot 0 was not touched.
        assert_eq!(&state[..net.conv_state()], &[7.0; 3]);
    }

    #[test]
    fn the_delta_rule_by_hand_for_one_value() {
        let net = ONE;
        // conv rows: q, k, v; input rows: (q k v), z, b, a.
        let conv = [2.0, -3.0, 4.0, 1.0, 1.0, -2.0];
        let w = net.in_width();
        let mut input = vec![0.0; 2 * w];
        input[net.b_at()] = 0.5; // b, row 0
        input[net.b_at() + 1] = -1.0; // a, row 0
        input[w + net.b_at()] = -0.25;
        input[w + net.b_at() + 1] = 0.75;
        let (a_log, dt_bias) = ([0.3f32], [0.2f32]);
        let mut state = vec![0.0; net.recurrent_state()];
        let mut out = vec![0.0; 2];
        gated_delta_rule(
            &conv,
            &input,
            net,
            &a_log,
            &dt_bias,
            &[0, 2, 0, 1],
            &mut state,
            &mut out,
        );
        // With one value, l2norm gives the sign (to 1e-6), and q is scaled by 1.
        let norm = |x: f32| x / (x * x + 1e-6).sqrt();
        let mut s = 0.0f32;
        for t in 0..2 {
            let (q, k, v) = (norm(conv[3 * t]), norm(conv[3 * t + 1]), conv[3 * t + 2]);
            let (b, a) = (input[t * w + net.b_at()], input[t * w + net.b_at() + 1]);
            let decay = (-(a_log[0].exp()) * softplus(a + dt_bias[0])).exp();
            s *= decay;
            s += k * (v - s * k) * sigmoid(b);
            assert!(
                (out[t] - s * q).abs() < 1e-5,
                "row {t}: {} vs {}",
                out[t],
                s * q
            );
        }
        assert!((state[0] - s).abs() < 1e-6);
    }

    #[test]
    fn value_heads_share_key_heads_in_order() {
        // 1 key head shared by 2 value heads: both read the same q and k.
        let net = DeltaNet {
            n_k_heads: 1,
            n_v_heads: 2,
            k_dim: 2,
            v_dim: 1,
            conv_kernel: 2,
            tiled: false,
            half_state: false,
            sigmoid_gate: false,
        };
        let conv = [0.6, 0.8, 1.0, 0.0, 5.0, 5.0]; // q (2), k (2), v (2)
        let input = vec![0.0; net.in_width()];
        let mut state = vec![0.0; net.recurrent_state()];
        let mut out = vec![0.0; 2];
        gated_delta_rule(
            &conv,
            &input,
            net,
            &[0.0; 2],
            &[0.0; 2],
            &[0, 1, 0, 1],
            &mut state,
            &mut out,
        );
        assert!((out[0] - out[1]).abs() < 1e-6);
    }

    #[test]
    fn the_gated_norm_is_rms_norm_times_silu_of_z() {
        let net = DeltaNet {
            n_k_heads: 1,
            n_v_heads: 2,
            k_dim: 1,
            v_dim: 2,
            conv_kernel: 2,
            tiled: false,
            half_state: false,
            sigmoid_gate: false,
        };
        let x = [3.0, 4.0, 1.0, -1.0];
        let mut input = vec![0.0; net.in_width()];
        input[net.z_at()..net.z_at() + 4].copy_from_slice(&[1.0, 2.0, -1.0, 0.0]);
        let mut out = vec![0.0; 4];
        gated_rms_norm(&x, &input, net, &[1.0, 0.5], 0.0, 1, &mut out);
        let inv0 = 1.0 / (12.5f32).sqrt();
        assert!((out[0] - 3.0 * inv0 * silu(1.0)).abs() < 1e-6);
        assert!((out[1] - 4.0 * inv0 * 0.5 * silu(2.0)).abs() < 1e-6);
        assert!((out[3] - 0.0).abs() < 1e-6); // silu(0) = 0
        let net = DeltaNet {
            sigmoid_gate: true,
            ..net
        };
        gated_rms_norm(&x, &input, net, &[1.0, 0.5], 0.0, 1, &mut out);
        assert!((out[0] - 3.0 * inv0 * sigmoid(1.0)).abs() < 1e-6);
        assert!((out[3] + 0.5 * 0.5).abs() < 1e-6); // sigmoid(0) = 1/2
    }

    #[test]
    fn sigmoid_mul_gates_each_value() {
        let mut x = [2.0, 2.0];
        sigmoid_mul(&mut x, &[0.0, 100.0]);
        assert_eq!(x, [1.0, 2.0]);
    }
}
