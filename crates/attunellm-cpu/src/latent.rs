//! The two operations of latent attention, as the reference.

use attunellm_core::{HeadMatmul, LatentPlace};

use crate::norm::rms_norm;

/// `Backend::matmul_heads`: each head of each row by its own matrix.
pub fn matmul_heads(w: &[f32], x: &[f32], rows: usize, m: &HeadMatmul, out: &mut [f32]) {
    let [from, to] = m.each();
    let matrix = (m.ins * m.outs).max(1);
    let all = x
        .chunks_exact((m.heads * from).max(1))
        .zip(out.chunks_exact_mut(m.row.max(1)));
    for (x, out) in all.take(rows) {
        let heads = x.chunks_exact(from.max(1)).zip(out.chunks_exact_mut(to));
        for ((x, out), w) in heads.zip(w.chunks_exact(matrix)) {
            let (kept, x) = x.split_at(m.skip);
            let (front, sums) = out.split_at_mut(to - m.outs);
            front.copy_from_slice(&kept[..front.len()]);
            sums.fill(0.0);
            for (x, w) in x.iter().zip(w.chunks_exact(m.outs)) {
                for (sum, w) in sums.iter_mut().zip(w) {
                    *sum += x * w;
                }
            }
        }
    }
}

/// `Backend::norm_latents`.
pub fn norm_latents(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    rows: usize,
    p: &LatentPlace,
    out: &mut [f32],
) {
    let width = p.turned + p.latent;
    let all = x.chunks_exact(width).zip(out.chunks_exact_mut(p.row));
    for (x, out) in all.take(rows) {
        for out in out[p.at..].chunks_exact_mut(width).take(p.times) {
            let (turned, latent) = out.split_at_mut(p.turned);
            turned.copy_from_slice(&x[..p.turned]);
            rms_norm(&x[p.turned..], &weight[..p.latent], eps, latent);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_head_has_its_own_matrix() {
        let m = HeadMatmul {
            heads: 2,
            skip: 1,
            keep: true,
            ins: 2,
            outs: 1,
            row: 5,
        };
        // Head 0 adds its two values, head 1 takes the second from the first.
        let w = [1.0, 1.0, 1.0, -1.0];
        let x = [9.0, 1.0, 2.0, 8.0, 5.0, 3.0];
        let mut out = [0.5; 5];
        matmul_heads(&w, &x, 1, &m, &mut out);
        assert_eq!(out, [9.0, 3.0, 8.0, 2.0, 0.5]);
        let m = HeadMatmul {
            keep: false,
            row: 2,
            ..m
        };
        matmul_heads(&w, &x, 1, &m, &mut out);
        assert_eq!(out[..2], [3.0, 2.0]);
    }

    #[test]
    fn latents_are_normed_and_what_turns_is_not() {
        let p = LatentPlace {
            turned: 1,
            latent: 2,
            at: 1,
            times: 2,
            row: 7,
        };
        let mut out = [0.0; 7];
        norm_latents(&[7.0, 3.0, 3.0], &[1.0, 2.0], 0.0, 1, &p, &mut out);
        assert_eq!(out, [0.0, 7.0, 1.0, 2.0, 7.0, 1.0, 2.0]);
    }
}
