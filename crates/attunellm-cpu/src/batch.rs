//! Batched reference kernels: the operations of one step for many sequences
//! at once, written as loops over the single-sequence kernels where possible.
//! They define what the batched GPU kernels must compute.

use attunellm_core::{PagedAttention, argmax};

use crate::activation::softmax_in_place;
use crate::{matvec, rms_norm, rope};

/// RMSNorm of each of the first `rows` rows of `x`.
pub fn rms_norm_rows(x: &[f32], weight: &[f32], eps: f32, rows: usize, out: &mut [f32]) {
    let d = weight.len();
    for (xr, or) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)).take(rows) {
        rms_norm(xr, weight, eps, or);
    }
}

/// `out[r] = w · x[r]` for the first `rows` rows of `x`, each `cols` long.
pub fn matmul(w: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    let outs = w.len() / cols;
    for (xr, or) in x
        .chunks_exact(cols)
        .zip(out.chunks_exact_mut(outs))
        .take(rows)
    {
        matvec(w, xr, or);
    }
}

/// Rotates row `r` of `x` by `positions[r]`, for every position given.
pub fn rope_rows(x: &mut [f32], n_heads: usize, head_dim: usize, positions: &[u32], theta: f32) {
    let width = n_heads * head_dim;
    for (xr, &pos) in x.chunks_exact_mut(width).zip(positions) {
        rope(xr, n_heads, head_dim, pos as usize, theta);
    }
}

/// Row `r` of `out` = row `ids[r]` of `table`.
pub fn gather_rows(table: &[f32], row_len: usize, ids: &[u32], out: &mut [f32]) {
    for (or, &id) in out.chunks_exact_mut(row_len).zip(ids) {
        let start = id as usize * row_len;
        or.copy_from_slice(&table[start..start + row_len]);
    }
}

/// Stores row `r` of `k` and `v` in slot `slots[r]` of the caches.
pub fn write_kv(
    k: &[f32],
    v: &[f32],
    kv_dim: usize,
    slots: &[u32],
    k_cache: &mut [f32],
    v_cache: &mut [f32],
) {
    for (r, &slot) in slots.iter().enumerate() {
        let at = slot as usize * kv_dim;
        k_cache[at..at + kv_dim].copy_from_slice(&k[r * kv_dim..(r + 1) * kv_dim]);
        v_cache[at..at + kv_dim].copy_from_slice(&v[r * kv_dim..(r + 1) * kv_dim]);
    }
}

/// Attention for every row, over its own pages: row `b` attends to positions
/// `0..seq_lens[b]` (with a window `w`, the last `w` of them, and with
/// `starts` from `starts[b]` on); position `t`
/// lives in cache slot
/// `page_table[b * max_pages + t / page_size] * page_size + t % page_size`.
/// The reference for every attention kernel; `scores` holds one score per
/// position (`p.scratch` for the reference kernel).
#[allow(clippy::too_many_arguments)]
pub fn paged_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    p: &PagedAttention,
    page_table: &[u32],
    seq_lens: &[u32],
    starts: Option<&[u32]>,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let PagedAttention {
        n_heads,
        n_kv_heads,
        head_dim,
        page_size,
        max_pages,
        rules,
        ..
    } = *p;
    let kv_dim = n_kv_heads * head_dim;
    let q_dim = n_heads * head_dim;
    let group = n_heads / n_kv_heads;
    let max_len = max_pages * page_size;
    let scale = rules.scale_for(head_dim);
    for (b, &len) in seq_lens.iter().enumerate() {
        let len = len as usize;
        let first = match starts {
            Some(starts) => (starts[b] as usize).min(len),
            None => rules.first(len),
        };
        let pages = &page_table[b * max_pages..(b + 1) * max_pages];
        let slot = |t: usize| pages[t / page_size] as usize * page_size + t % page_size;
        for h in 0..n_heads {
            let kv_offset = (h / group) * head_dim;
            let q_head = &q[b * q_dim + h * head_dim..][..head_dim];
            let s = &mut scores[(b * n_heads + h) * max_len..][first..len];
            for (i, st) in s.iter_mut().enumerate() {
                let k = &k_cache[slot(first + i) * kv_dim + kv_offset..][..head_dim];
                let dot = q_head.iter().zip(k).map(|(a, c)| a * c).sum::<f32>() * scale;
                *st = rules.cap(dot);
            }
            softmax_in_place(s);
            let o = &mut out[b * q_dim + h * head_dim..][..head_dim];
            o.fill(0.0);
            for (i, &w) in s.iter().enumerate() {
                let t = first + i;
                let v = &v_cache[slot(t) * kv_dim + kv_offset..][..head_dim];
                for (oo, &vv) in o.iter_mut().zip(v) {
                    *oo += w * vv;
                }
            }
        }
    }
}

/// The index of the largest value of each of the first `rows` rows.
pub fn argmax_rows(logits: &[f32], vocab: usize, rows: usize, out: &mut [u32]) {
    for (row, o) in logits.chunks_exact(vocab).zip(out.iter_mut()).take(rows) {
        *o = argmax(row);
    }
}

#[cfg(test)]
mod tests {
    use attunellm_core::ScoreRules;

    use super::*;

    /// Gemma's rules: a window of 1 sees only the newest position; a cap far
    /// above every score changes nothing; a scale of its own is used.
    #[test]
    fn score_rules_window_cap_and_scale() {
        use attunellm_core::ScoreRules;
        let run = |rules: ScoreRules| {
            let p = PagedAttention {
                n_heads: 1,
                n_kv_heads: 1,
                head_dim: 2,
                page_size: 4,
                max_pages: 1,
                kernel: Default::default(),
                kv_dtype: Default::default(),
                rules,
            };
            // Positions 0..3: keys along the query, values 1, 2, 3.
            let k = [1.0, 0.0, 2.0, 0.0, 3.0, 0.0];
            let v = [1.0, 0.0, 2.0, 0.0, 3.0, 0.0];
            let (mut kc, mut vc) = (vec![0.0; 8], vec![0.0; 8]);
            kc[..6].copy_from_slice(&k);
            vc[..6].copy_from_slice(&v);
            let mut out = vec![0.0; 2];
            let mut scores = vec![0.0; 4];
            let (q, lens) = ([1.0, 0.0], [3]);
            let starts = rules.ranged.then_some(&[1][..]);
            paged_attention(&q, &kc, &vc, &p, &[0], &lens, starts, &mut scores, &mut out);
            out[0]
        };
        let plain = run(ScoreRules::default());
        assert_eq!(
            run(ScoreRules {
                window: 1,
                ..Default::default()
            }),
            3.0
        );
        // From position 1: between the two newest values.
        let two = run(ScoreRules {
            ranged: true,
            ..Default::default()
        });
        assert!(two > 2.0 && two < 3.0 && two > plain, "{two}");
        let wide_cap = run(ScoreRules {
            softcap: 1e6,
            ..Default::default()
        });
        assert!((wide_cap - plain).abs() < 1e-5);
        // Scale 0 (default 1/√2) against an explicit 1/√2, and a cap that bites.
        let explicit = run(ScoreRules {
            scale: 1.0 / 2f32.sqrt(),
            ..Default::default()
        });
        assert!((explicit - plain).abs() < 1e-6);
        let capped = run(ScoreRules {
            softcap: 0.1,
            ..Default::default()
        });
        assert!((capped - 2.0).abs() < 0.05, "{capped}"); // nearly even weights
    }
    use crate::attention;

    #[test]
    fn batched_kernels_apply_the_single_kernel_to_each_row() {
        let w = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x = [1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 9.0, 9.0, 9.0];
        let mut out = [0.0; 6];
        matmul(&w, &x, 2, 3, &mut out); // the third row is not in use
        assert_eq!(out[..4], [-2.0, -2.0, 2.0, 5.0]);

        let mut norm = [0.0; 4];
        rms_norm_rows(&[3.0, 4.0, 2.0, 2.0], &[1.0, 1.0], 0.0, 2, &mut norm);
        assert!((norm[0] - 0.848_528_1).abs() < 1e-6 && (norm[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn each_row_is_rotated_by_its_own_position() {
        let mut x = [1.0, 0.0, 1.0, 0.0];
        rope_rows(&mut x, 1, 2, &[0, 1], 10_000.0);
        assert_eq!(x[..2], [1.0, 0.0]);
        assert!((x[2] - 1f32.cos()).abs() < 1e-6 && (x[3] - 1f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn gather_and_write_kv_move_whole_rows() {
        let mut out = [0.0; 4];
        gather_rows(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], 2, &[2, 0], &mut out);
        assert_eq!(out, [4.0, 5.0, 0.0, 1.0]);
        let (mut kc, mut vc) = ([0.0; 6], [0.0; 6]);
        write_kv(&[1.0, 2.0], &[3.0, 4.0], 2, &[2], &mut kc, &mut vc);
        assert_eq!((&kc[4..], &vc[4..]), (&[1.0, 2.0][..], &[3.0, 4.0][..]));
    }

    #[test]
    fn paged_attention_matches_contiguous_attention_whatever_the_pages() {
        // 2 heads sharing 1 key/value head of 4; 5 positions in pages of 2.
        let (n_heads, n_kv, hd, ps) = (2, 1, 4, 2);
        let len = 5;
        let q: Vec<f32> = (0..8).map(|i| (i as f32 * 0.37).sin()).collect();
        let k: Vec<f32> = (0..len * 4).map(|i| (i as f32 * 0.11).cos()).collect();
        let v: Vec<f32> = (0..len * 4).map(|i| i as f32 * 0.1).collect();
        let mut expected = vec![0.0; 8];
        attention(
            &q,
            &k,
            &v,
            n_heads,
            n_kv,
            hd,
            len,
            &mut vec![0.0; len],
            &mut expected,
        );

        // Scatter the 5 positions over pages 4, 0, 2 of a 5-page cache.
        let pages = [4u32, 0, 2];
        let (mut kc, mut vc) = (vec![0.0; 5 * ps * 4], vec![0.0; 5 * ps * 4]);
        let slots: Vec<u32> = (0..len)
            .map(|t| pages[t / ps] * ps as u32 + (t % ps) as u32)
            .collect();
        write_kv(&k, &v, 4, &slots, &mut kc, &mut vc);
        let p = PagedAttention {
            n_heads,
            n_kv_heads: n_kv,
            head_dim: hd,
            page_size: ps,
            max_pages: 3,
            kernel: Default::default(),
            kv_dtype: Default::default(),
            rules: Default::default(),
        };
        let mut out = vec![0.0; 8];
        let mut scores = vec![0.0; 2 * 6];
        paged_attention(
            &q,
            &kc,
            &vc,
            &p,
            &pages,
            &[len as u32],
            None,
            &mut scores,
            &mut out,
        );
        for (a, b) in out.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-6, "{out:?} vs {expected:?}");
        }

        // A window of 3: the last 3 positions alone.
        let mut last3 = vec![0.0; 8];
        attention(
            &q,
            &k[2 * 4..],
            &v[2 * 4..],
            n_heads,
            n_kv,
            hd,
            3,
            &mut [0.0; 3],
            &mut last3,
        );
        let rules = |window| ScoreRules {
            window,
            ..ScoreRules::default()
        };
        let windowed = PagedAttention {
            rules: rules(3),
            ..p
        };
        paged_attention(
            &q,
            &kc,
            &vc,
            &windowed,
            &pages,
            &[len as u32],
            None,
            &mut scores,
            &mut out,
        );
        for (a, b) in out.iter().zip(&last3) {
            assert!((a - b).abs() < 1e-6, "{out:?} vs {last3:?}");
        }
        // A window as long as the sequence, or longer, is no window.
        for window in [5, 9] {
            let p = PagedAttention {
                rules: rules(window),
                ..p
            };
            paged_attention(
                &q,
                &kc,
                &vc,
                &p,
                &pages,
                &[len as u32],
                None,
                &mut scores,
                &mut out,
            );
            for (a, b) in out.iter().zip(&expected) {
                assert!(
                    (a - b).abs() < 1e-6,
                    "window {window}: {out:?} vs {expected:?}"
                );
            }
        }
    }

    #[test]
    fn argmax_of_each_row() {
        let mut out = [9; 2];
        argmax_rows(&[0.1, 3.0, -1.0, 7.0, 7.0, 0.0], 3, 2, &mut out);
        assert_eq!(out, [1, 0]);
    }
}
