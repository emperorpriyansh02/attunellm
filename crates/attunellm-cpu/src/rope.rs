//! Rotary position embedding, in Hugging Face's "rotate half" layout.

/// Rotates every head of `x` (one token, `n_heads * head_dim` values) by its
/// position. Within a head, value `i` is paired with value `i + head_dim / 2`
/// and the pair is rotated by the angle `pos * theta^(-2i / head_dim)`.
pub fn rope(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    rope_partial(x, n_heads, head_dim, head_dim, pos, theta);
}

/// `rope` over the first `rotary` values of each head only (Qwen3.5 turns a
/// quarter): value `i < rotary / 2` pairs with `i + rotary / 2`, the angle
/// is `pos * theta^(-2i / rotary)`, and the rest of the head is left alone.
pub fn rope_partial(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rotary: usize,
    pos: usize,
    theta: f32,
) {
    assert_eq!(
        x.len(),
        n_heads * head_dim,
        "rope: x is not n_heads * head_dim"
    );
    assert!(
        rotary.is_multiple_of(2) && rotary <= head_dim,
        "rope: rotary must be even and fit the head"
    );
    rope_pairs(x, n_heads, head_dim, rotary, rotary / 2, pos, theta, 1.0);
}

/// Turns value `i` of every head of `row` with value `i + head_dim / 2` by
/// `angles[i]`.
pub fn rope_by(row: &mut [f32], head_dim: usize, angles: &[f32]) {
    for head in row.chunks_exact_mut(head_dim) {
        let (a, b) = head.split_at_mut(head_dim / 2);
        for ((a, b), angle) in a.iter_mut().zip(b).zip(angles) {
            let (sin, cos) = angle.sin_cos();
            (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
        }
    }
}

/// `rope_partial` turning only the first `pairs` of its `rotary / 2` pairs
/// (Gemma 4's proportional rotary: a quarter of a whole head's pairs, at
/// frequencies over the whole head); the others are left alone. Every
/// frequency is divided by `factor` (linear scaling; 1 for none).
#[allow(clippy::too_many_arguments)]
pub fn rope_pairs(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rotary: usize,
    pairs: usize,
    pos: usize,
    theta: f32,
    factor: f32,
) {
    let freqs = frequencies(rotary, pairs, theta, factor);
    rope_table(x, n_heads, head_dim, rotary, pos, &freqs, 1.0);
}

/// The inverse frequencies of the first `pairs` pairs of `rotary` values:
/// `theta^(-2i / rotary) / factor`.
pub fn frequencies(rotary: usize, pairs: usize, theta: f32, factor: f32) -> Vec<f32> {
    (0..pairs)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / rotary as f32) / factor)
        .collect()
}

/// Turns the first `inv_freq.len()` pairs of each head's first `rotary`
/// values, value `i` with value `i + rotary / 2`, at the frequencies given
/// (YaRN's, say), the turned values then multiplied by `scale` (YaRN's
/// attention factor, which transformers puts on cos and sin).
pub fn rope_table(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rotary: usize,
    pos: usize,
    inv_freq: &[f32],
    scale: f32,
) {
    assert_eq!(
        x.len(),
        n_heads * head_dim,
        "rope: x is not n_heads * head_dim"
    );
    let half = rotary / 2;
    assert!(
        rotary.is_multiple_of(2) && rotary <= head_dim && inv_freq.len() <= half,
        "rope: rotary must be even and fit the head"
    );
    for head in x.chunks_exact_mut(head_dim) {
        for (i, &f) in inv_freq.iter().enumerate() {
            let (sin, cos) = (pos as f32 * f).sin_cos();
            let (sin, cos) = (sin * scale, cos * scale);
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * cos - b * sin;
            head[i + half] = b * cos + a * sin;
        }
    }
}

/// Llama 4's attention temperature for a query at `pos`:
/// `1 + beta · ln(1 + ⌊pos / original⌋)`.
pub fn query_scale(pos: usize, beta: f32, original: f32) -> f32 {
    1.0 + beta * (1.0 + (pos as f32 / original).floor()).ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_rotary_turns_the_leading_values_only() {
        let mut x = [1.0, 0.0, 0.0, 0.0, 5.0, 6.0, 7.0, 8.0];
        rope_partial(&mut x, 1, 8, 4, 1, 10000.0);
        // Pair (0, 2) turns by 1 radian; values 4.. are untouched.
        assert!((x[0] - 1f32.cos()).abs() < 1e-6);
        assert!((x[2] - 1f32.sin()).abs() < 1e-6);
        assert_eq!(&x[4..], &[5.0, 6.0, 7.0, 8.0]);
        let mut whole = [0.3f32, -1.2, 0.7, 2.0];
        let mut same = whole;
        rope(&mut whole, 1, 4, 3, 100.0);
        rope_partial(&mut same, 1, 4, 4, 3, 100.0);
        assert_eq!(whole, same);
    }

    #[test]
    fn a_table_of_theta_s_frequencies_is_plain_rope() {
        let mut a = [0.3f32, -1.2, 0.7, 2.0, 1.0, 1.0, -1.0, 0.5];
        let mut b = a;
        rope_partial(&mut a, 1, 8, 8, 5, 500.0);
        let freqs: Vec<f32> = (0..4)
            .map(|i| 1.0 / 500f32.powf(2.0 * i as f32 / 8.0))
            .collect();
        rope_table(&mut b, 1, 8, 8, 5, &freqs, 1.0);
        assert_eq!(a, b);
        rope_table(&mut b, 1, 8, 8, 0, &freqs, 2.0);
        assert_eq!(b, a.map(|v| v * 2.0));
    }

    #[test]
    fn the_query_scale_is_one_until_the_original_length() {
        assert_eq!(query_scale(0, 0.1, 16.0), 1.0);
        assert_eq!(query_scale(15, 0.1, 16.0), 1.0);
        assert!((query_scale(16, 0.1, 16.0) - (1.0 + 0.1 * 2f32.ln())).abs() < 1e-7);
        assert!((query_scale(40, 0.1, 16.0) - (1.0 + 0.1 * 3f32.ln())).abs() < 1e-7);
    }

    #[test]
    fn position_zero_changes_nothing() {
        let mut x = [1.0, 2.0, 3.0, 4.0];
        rope(&mut x, 1, 4, 0, 10000.0);
        assert_eq!(x, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn pairs_value_i_with_value_i_plus_half() {
        // head_dim 2: one pair (x0, x1), inv_freq 1, so position 1 turns it by 1 radian.
        let mut x = [1.0, 0.0];
        rope(&mut x, 1, 2, 1, 10000.0);
        assert!((x[0] - 1f32.cos()).abs() < 1e-6);
        assert!((x[1] - 1f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn keeps_each_pair_the_same_length() {
        let mut x = [0.3f32, -1.2, 0.7, 2.0, 1.0, 1.0, -1.0, 0.5];
        let before: Vec<f32> = (0..2).map(|i| x[i].hypot(x[i + 2])).collect();
        rope(&mut x[..4], 1, 4, 7, 10000.0);
        let after: Vec<f32> = (0..2).map(|i| x[i].hypot(x[i + 2])).collect();
        for (b, a) in before.iter().zip(&after) {
            assert!((b - a).abs() < 1e-5);
        }
    }

    #[test]
    fn every_head_is_rotated_alike() {
        let mut x = [1.0, 0.0, 1.0, 0.0];
        rope(&mut x, 2, 2, 3, 10000.0);
        assert_eq!(x[0], x[2]);
        assert_eq!(x[1], x[3]);
    }
}
