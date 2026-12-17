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
    let kv_dim = n_kv_heads * head_dim;
    assert!(seq_len > 0, "attention: no positions");
    assert!(
        n_heads.is_multiple_of(n_kv_heads),
        "attention: heads do not group evenly"
    );
    assert_eq!(q.len(), n_heads * head_dim, "attention: q size");
    assert_eq!(out.len(), n_heads * head_dim, "attention: out size");
    assert!(
        k_cache.len() >= seq_len * kv_dim,
        "attention: k_cache too short"
    );
    assert!(
        v_cache.len() >= seq_len * kv_dim,
        "attention: v_cache too short"
    );
    assert!(scores.len() >= seq_len, "attention: scores too short");

    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let scores = &mut scores[..seq_len];
    for h in 0..n_heads {
        let kv_offset = (h / group) * head_dim;
        let q_head = &q[h * head_dim..(h + 1) * head_dim];
        for (t, s) in scores.iter_mut().enumerate() {
            let k = &k_cache[t * kv_dim + kv_offset..][..head_dim];
            *s = q_head.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
        }
        softmax_in_place(scores);
        let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
        out_head.fill(0.0);
        for (t, &p) in scores.iter().enumerate() {
            let v = &v_cache[t * kv_dim + kv_offset..][..head_dim];
            for (o, &vv) in out_head.iter_mut().zip(v) {
                *o += p * vv;
            }
        }
    }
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
