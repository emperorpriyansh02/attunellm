//! Rotary position embedding, in Hugging Face's "rotate half" layout.

/// Rotates every head of `x` (one token, `n_heads * head_dim` values) by its
/// position. Within a head, value `i` is paired with value `i + head_dim / 2`
/// and the pair is rotated by the angle `pos * theta^(-2i / head_dim)`.
pub fn rope(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    todo!("step 3: rotate each (i, i + head_dim/2) pair")
}

#[cfg(test)]
mod tests {
    use super::*;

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
