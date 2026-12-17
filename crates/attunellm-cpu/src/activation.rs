//! Softmax and the SwiGLU gate.

/// Turns scores into probabilities that sum to 1. The maximum is subtracted
/// first so `exp` never overflows; the result is the same.
pub fn softmax_in_place(x: &mut [f32]) {
    assert!(!x.is_empty(), "softmax_in_place: empty input");
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// SwiGLU: `out[i] = silu(gate[i]) * up[i]`, where `silu(g) = g / (1 + e^-g)`.
pub fn silu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
    assert_eq!(
        gate.len(),
        up.len(),
        "silu_mul: gate and up differ in length"
    );
    assert_eq!(
        gate.len(),
        out.len(),
        "silu_mul: gate and out differ in length"
    );
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        *o = g / (1.0 + (-g).exp()) * u;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_of_equal_scores_is_uniform() {
        let mut x = [2.0; 4];
        softmax_in_place(&mut x);
        assert_eq!(x, [0.25; 4]);
    }

    #[test]
    fn softmax_matches_the_formula() {
        // e^0 = 1 and e^ln(2) = 2, so the probabilities are 1/3 and 2/3.
        let mut y = [0.0, 2.0f32.ln()];
        softmax_in_place(&mut y);
        assert!((y[0] - 1.0 / 3.0).abs() < 1e-6);
        assert!((y[1] - 2.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn softmax_survives_huge_scores() {
        let mut x = [1000.0, 1000.0];
        softmax_in_place(&mut x);
        assert_eq!(x, [0.5, 0.5]);
    }

    #[test]
    fn silu_mul_known_values() {
        let mut out = [0.0; 3];
        silu_mul(&[0.0, 1.0, -1.0], &[5.0, 2.0, 2.0], &mut out);
        assert_eq!(out[0], 0.0);
        assert!((out[1] - 2.0 * 0.731_058_6).abs() < 1e-6); // silu(1) = 0.7310586
        assert!((out[2] + 2.0 * 0.268_941_4).abs() < 1e-6); // silu(-1) = -0.2689414
    }
}
