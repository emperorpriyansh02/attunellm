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
    assert_eq!(
        x.len(),
        n_heads * head_dim,
        "rope: x is not n_heads * head_dim"
    );
    assert!(
        rotary.is_multiple_of(2) && rotary <= head_dim && pairs <= rotary / 2,
        "rope: rotary must be even and fit the head"
    );
    let half = rotary / 2;
    for head in x.chunks_exact_mut(head_dim) {
        for i in 0..pairs {
            let inv_freq = 1.0 / theta.powf((2 * i) as f32 / rotary as f32) / factor;
            let (sin, cos) = (pos as f32 * inv_freq).sin_cos();
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * cos - b * sin;
            head[i + half] = b * cos + a * sin;
        }
    }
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
