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

/// The error function, within 1.2e-7 (Numerical Recipes' Chebyshev fit of
/// erfc, in f64): close enough to `torch.erf` for an exact GELU in f32.
pub fn erf(x: f32) -> f32 {
    let x = f64::from(x);
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    // Numerical Recipes' erfc, fractional error below 1.2e-7 everywhere.
    let y = t
        * (-x * x - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    (if x >= 0.0 { 1.0 - y } else { y - 1.0 }) as f32
}

/// GELU in place: `x · Φ(x)` with erf, or the tanh approximation.
pub fn gelu(x: &mut [f32], tanh: bool) {
    for v in x.iter_mut() {
        let a = *v;
        *v = if tanh {
            let k = (2.0 / std::f32::consts::PI).sqrt();
            0.5 * a * (1.0 + (k * (a + 0.044715 * a * a * a)).tanh())
        } else {
            0.5 * a * (1.0 + erf(a / std::f32::consts::SQRT_2))
        };
    }
}

#[cfg(test)]
mod gelu_tests {
    use super::*;

    #[test]
    fn erf_and_gelu_match_known_values() {
        // erf(0.5) = 0.5204998778, erf(-1.5) = -0.9661051465
        assert!((erf(0.5) - 0.520_499_9).abs() < 2e-7);
        assert!((erf(-1.5) + 0.966_105_1).abs() < 2e-7);
        assert!(erf(0.0).abs() < 1.2e-7);
        let mut x = [1.0, -1.0, 0.0];
        gelu(&mut x, false);
        // gelu(1) = 0.8413447, gelu(-1) = -0.1586553
        assert!((x[0] - 0.841_344_7).abs() < 1e-6 && (x[1] + 0.158_655_3).abs() < 1e-6);
        let mut t = [1.0];
        gelu(&mut t, true);
        assert!((t[0] - 0.841_192).abs() < 1e-5);
    }
}
