//! RMSNorm and the residual add.

/// Llama's RMSNorm: `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    assert_eq!(
        x.len(),
        weight.len(),
        "rms_norm: x and weight differ in length"
    );
    assert_eq!(x.len(), out.len(), "rms_norm: x and out differ in length");
    let mean_square = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = 1.0 / (mean_square + eps).sqrt();
    for ((o, &v), &w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * scale * w;
    }
}

/// The residual connection: `x[i] += y[i]`.
pub fn add_in_place(x: &mut [f32], y: &[f32]) {
    assert_eq!(x.len(), y.len(), "add_in_place: lengths differ");
    for (a, &b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_divides_by_the_root_mean_square() {
        // mean of squares of [3, 4] is 12.5; its root is about 3.5355.
        let mut out = [0.0; 2];
        rms_norm(&[3.0, 4.0], &[1.0, 1.0], 0.0, &mut out);
        assert!((out[0] - 0.848_528_1).abs() < 1e-6);
        assert!((out[1] - 1.131_370_8).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_applies_the_weight() {
        let mut out = [0.0; 2];
        rms_norm(&[2.0, 2.0], &[0.5, 3.0], 0.0, &mut out);
        assert_eq!(out, [0.5, 3.0]); // x / rms is [1, 1]
    }

    #[test]
    fn rms_norm_eps_keeps_zeros_finite() {
        let mut out = [9.0; 3];
        rms_norm(&[0.0; 3], &[1.0; 3], 1e-5, &mut out);
        assert_eq!(out, [0.0; 3]);
    }

    #[test]
    fn add_in_place_adds_elementwise() {
        let mut x = [1.0, 2.0, 3.0];
        add_in_place(&mut x, &[10.0, 20.0, 30.0]);
        assert_eq!(x, [11.0, 22.0, 33.0]);
    }
}

/// LayerNorm of one row: `(x - mean) / √(var + eps) · weight + bias`, with
/// the population variance, as PyTorch's `nn.LayerNorm`.
pub fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    assert!(
        x.len() == weight.len() && x.len() == bias.len() && x.len() == out.len(),
        "layer_norm: lengths differ"
    );
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for (((o, v), w), b) in out.iter_mut().zip(x).zip(weight).zip(bias) {
        *o = (v - mean) * inv * w + b;
    }
}

#[cfg(test)]
mod layer_norm_tests {
    use super::*;

    #[test]
    fn layer_norm_centres_scales_and_shifts() {
        let mut out = [0.0; 4];
        layer_norm(&[1.0, 2.0, 3.0, 4.0], &[1.0; 4], &[0.5; 4], 0.0, &mut out);
        // mean 2.5, variance 1.25
        let inv = 1.0 / 1.25f32.sqrt();
        assert!((out[0] - (-1.5 * inv + 0.5)).abs() < 1e-6);
        assert!((out[3] - (1.5 * inv + 0.5)).abs() < 1e-6);
    }
}
