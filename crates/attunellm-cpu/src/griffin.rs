//! RecurrentGemma's recurrent unit: the reference the GPU kernels are checked
//! against.

use attunellm_core::{RgLru, RgLruWeights, SPAN};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `Backend::rg_lru` (sizes checked by the caller).
pub fn rg_lru(
    x: &[f32],
    lru: RgLru,
    w: RgLruWeights<'_, Vec<f32>>,
    spans: &[u32],
    [conv_state, state]: [&mut [f32]; 2],
    out: &mut [f32],
) {
    let (d, block, keep) = (lru.width, lru.block(), lru.taps - 1);
    let mut y = vec![0.0f32; d];
    let mut gates = vec![0.0f32; 2 * d];
    for s in spans.chunks_exact(SPAN) {
        let (first, n, slot, fresh) = (s[0] as usize, s[1] as usize, s[2] as usize, s[3] == 1);
        let past = &mut conv_state[slot * d * keep..][..d * keep];
        let h = &mut state[slot * d..][..d];
        if fresh {
            past.fill(0.0);
            h.fill(0.0);
        }
        for t in 0..n {
            let row = &x[(first + t) * d..][..d];
            for c in 0..d {
                let taps = &w.conv[c * lru.taps..][..lru.taps];
                let before = (0..keep).map(|k| taps[k] * past[k * d + c]);
                y[c] = before.sum::<f32>() + taps[keep] * row[c] + w.conv_bias[c];
            }
            past.copy_within(d.min(past.len()).., 0);
            past[(keep - 1) * d..].copy_from_slice(row);
            gates.copy_from_slice(w.gate_bias);
            for (i, gate) in gates.chunks_exact_mut(block).enumerate() {
                let from = &y[i % lru.blocks * block..][..block];
                let weights = &w.gates[i * block * block..][..block * block];
                for (v, weights) in from.iter().zip(weights.chunks_exact(block)) {
                    gate.iter_mut().zip(weights).for_each(|(g, w)| *g += v * w);
                }
            }
            let out = &mut out[(first + t) * d..][..d];
            for c in 0..d {
                let input = y[c] * sigmoid(gates[c]);
                let leak = w.decay[c] * sigmoid(gates[d + c]);
                h[c] = match fresh && t == 0 {
                    true => input,
                    false => leak.exp() * h[c] + (1.0 - (2.0 * leak).exp()).sqrt() * input,
                };
                out[c] = h[c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One channel, no convolution to speak of, both gates half open: a leaky
    /// sum that starts at its first input.
    #[test]
    fn a_channel_leaks_and_starts_afresh() {
        let lru = RgLru {
            width: 1,
            blocks: 1,
            taps: 2,
        };
        let (conv, zero, gates) = (vec![0.5, 1.0], vec![0.0], vec![0.0; 2]);
        let (bias, decay) = (vec![0.0; 2], vec![2.0 * 0.5f32.ln()]);
        let w = RgLruWeights {
            conv: &conv,
            conv_bias: &zero,
            gates: &gates,
            gate_bias: &bias,
            decay: &decay,
        };
        let (mut past, mut h, mut out) = (vec![9.0], vec![9.0], vec![0.0; 3]);
        // y = 2, 1 + 1, 4 + 0.5: gated to half; each step keeps half of h.
        let x = [2.0, 1.0, 4.0];
        rg_lru(&x, lru, w, &[0, 3, 0, 1], [&mut past, &mut h], &mut out);
        let kept = 0.75f32.sqrt();
        let second = 0.5 + kept;
        let want = [1.0, second, 0.5 * second + kept * 2.25];
        for (o, w) in out.iter().zip(want) {
            assert!((o - w).abs() < 1e-6, "{out:?} {want:?}");
        }
        // In two chunks it is the same.
        let mut parts = vec![0.0; 3];
        rg_lru(
            &x[..1],
            lru,
            w,
            &[0, 1, 0, 1],
            [&mut past, &mut h],
            &mut parts,
        );
        rg_lru(
            &x[1..],
            lru,
            w,
            &[0, 2, 0, 0],
            [&mut past, &mut h],
            &mut parts[1..],
        );
        assert_eq!(parts, out);
    }
}
