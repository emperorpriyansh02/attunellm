//! Causal attention for one new token, with grouped-query heads.

use crate::activation::softmax_in_place;

/// Attention for the newest token.
///
/// * `q`: this token's queries, `n_heads * head_dim` values.
/// * `k_cache`, `v_cache`: keys and values of positions `0..seq_len`, each
///   position holding `n_kv_heads * head_dim` values. The newest token is the
///   last position, so it attends to itself and everything before it (causal).
/// * `scores`: scratch space for at least `seq_len` values.
/// * `out`: `n_heads * head_dim` values.
///
/// Query head `h` reads key/value head `h / (n_heads / n_kv_heads)`.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    scores: &mut [f32],
    out: &mut [f32],
) {
    todo!("step 5: scores, softmax, weighted sum of values, per head")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_position_returns_its_value() {
        let mut scores = [0.0; 1];
        let mut out = [0.0; 2];
        attention(
            &[1.0, 1.0],
            &[3.0, 4.0],
            &[7.0, -2.0],
            1,
            1,
            2,
            1,
            &mut scores,
            &mut out,
        );
        assert_eq!(out, [7.0, -2.0]);
    }

    #[test]
    fn equal_scores_average_the_values() {
        // The query is orthogonal to both keys, so both scores are 0: weights 0.5 / 0.5.
        let k = [0.0, 1.0, 0.0, 2.0];
        let v = [2.0, 0.0, 4.0, 10.0];
        let mut scores = [0.0; 2];
        let mut out = [0.0; 2];
        attention(&[1.0, 0.0], &k, &v, 1, 1, 2, 2, &mut scores, &mut out);
        assert_eq!(out, [3.0, 5.0]);
    }

    #[test]
    fn query_heads_share_kv_heads_in_groups() {
        // 2 query heads, 1 kv head: both heads read the same value.
        let mut scores = [0.0; 1];
        let mut out = [0.0; 4];
        attention(
            &[1.0, 0.0, 0.0, 1.0],
            &[1.0, 1.0],
            &[5.0, 6.0],
            2,
            1,
            2,
            1,
            &mut scores,
            &mut out,
        );
        assert_eq!(out, [5.0, 6.0, 5.0, 6.0]);
    }

    #[test]
    fn scores_are_scaled_by_root_head_dim() {
        // keys give raw dot products 0 and 2; with head_dim 4 the scale is 0.5,
        // so the scores are 0 and 1, and the weights are 1/(1+e) and e/(1+e).
        let q = [1.0, 1.0, 0.0, 0.0];
        let k = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        let v = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut scores = [0.0; 2];
        let mut out = [0.0; 4];
        attention(&q, &k, &v, 1, 1, 4, 2, &mut scores, &mut out);
        let e = std::f32::consts::E;
        assert!((out[0] - 1.0 / (1.0 + e)).abs() < 1e-6);
        assert!((out[1] - e / (1.0 + e)).abs() < 1e-6);
    }
}
