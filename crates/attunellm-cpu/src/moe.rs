//! Mixture-of-experts reference kernels: they define what
//! `Backend::route_experts`, `matmul_experts` and `combine_experts` compute.

use attunellm_core::{EXPERT_TILE, MoeRoute, TILE_FIELDS};

use crate::activation::softmax_in_place;
use crate::matvec;

/// Each token's `top_k` experts, highest first (the lower expert first of
/// equal ones), into `chosen`, and their weights into `weights`.
pub fn choose_experts(
    scores: &[f32],
    route: MoeRoute,
    scale: Option<&[f32]>,
    chosen: &mut [u32],
    weights: &mut [f32],
) {
    let k = route.top_k;
    let mut probs = vec![0.0; route.experts];
    let mut order: Vec<u32> = Vec::with_capacity(route.experts);
    for ((row, chosen), weights) in scores
        .chunks_exact(route.experts)
        .zip(chosen.chunks_exact_mut(k))
        .zip(weights.chunks_exact_mut(k))
    {
        probs.copy_from_slice(row);
        softmax_in_place(&mut probs);
        order.clear();
        order.extend(0..route.experts as u32);
        order.sort_by(|&a, &b| probs[b as usize].total_cmp(&probs[a as usize]));
        chosen.copy_from_slice(&order[..k]);
        let kept: f32 = chosen.iter().map(|&e| probs[e as usize]).sum();
        for (w, &e) in weights.iter_mut().zip(chosen.iter()) {
            *w = probs[e as usize];
            if route.normalize {
                *w /= kept;
            }
            if let Some(scale) = scale {
                *w *= scale[e as usize];
            }
        }
    }
}

/// `out[p] = w_e · x[p]` for each pair of each tile, e being the tile's
/// expert and `w_e` its `w.len() / experts` values of `w`.
pub fn matmul_experts(
    w: &[f32],
    experts: usize,
    x: &[f32],
    tiles: &[u32],
    cols: usize,
    out: &mut [f32],
) {
    let one = w.len() / experts;
    let outs = one / cols;
    for t in tiles.chunks_exact(TILE_FIELDS) {
        let (expert, first, pairs) = (t[0] as usize, t[1] as usize, t[2] as usize);
        debug_assert!(pairs <= EXPERT_TILE);
        let w = &w[expert * one..(expert + 1) * one];
        for p in first..first + pairs {
            matvec(
                w,
                &x[p * cols..(p + 1) * cols],
                &mut out[p * outs..(p + 1) * outs],
            );
        }
    }
}

/// `out[r] = Σ_c weights[r, c] · y[pair_of[r, c]]`, plus
/// `sigmoid(gate[r]) · x[r]` for `shared = (x, gate)`.
pub fn combine_experts(
    y: &[f32],
    width: usize,
    top_k: usize,
    weights: &[f32],
    pair_of: &[u32],
    shared: Option<(&[f32], &[f32])>,
    out: &mut [f32],
) {
    for (r, ((out, weights), pairs)) in out
        .chunks_exact_mut(width)
        .zip(weights.chunks_exact(top_k))
        .zip(pair_of.chunks_exact(top_k))
        .enumerate()
    {
        out.fill(0.0);
        for (&w, &p) in weights.iter().zip(pairs) {
            let y = &y[p as usize * width..(p as usize + 1) * width];
            out.iter_mut().zip(y).for_each(|(o, v)| *o += w * v);
        }
        if let Some((x, gate)) = shared {
            let g = 1.0 / (1.0 + (-gate[r]).exp());
            let x = &x[r * width..(r + 1) * width];
            out.iter_mut().zip(x).for_each(|(o, v)| *o += g * v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuBackend;
    use attunellm_core::{Backend, ExpertPicks};

    fn route(experts: usize, top_k: usize, normalize: bool) -> MoeRoute {
        MoeRoute {
            experts,
            top_k,
            normalize,
        }
    }

    #[test]
    fn the_highest_scores_are_chosen_with_their_softmax() {
        let ln = |v: [f32; 4]| v.map(f32::ln);
        let scores = [ln([0.1, 0.4, 0.2, 0.3]), ln([0.25, 0.25, 0.25, 0.25])].concat();
        let (mut chosen, mut weights) = ([9; 4], [0.0; 4]);
        choose_experts(&scores, route(4, 2, false), None, &mut chosen, &mut weights);
        assert_eq!(chosen, [1, 3, 0, 1]); // of equal ones, the lower
        for (w, want) in weights.iter().zip([0.4, 0.3, 0.25, 0.25]) {
            assert!((w - want).abs() < 1e-6);
        }
        let scale = [1.0, 2.0, 1.0, 10.0];
        choose_experts(
            &scores,
            route(4, 2, true),
            Some(&scale),
            &mut chosen,
            &mut weights,
        );
        for (w, want) in weights.iter().zip([8.0 / 7.0, 30.0 / 7.0, 0.5, 1.0]) {
            assert!((w - want).abs() < 1e-5, "{w} {want}");
        }
    }

    /// Through the port: three experts, each a multiple of the identity.
    #[test]
    fn a_layer_sums_its_experts_by_weight() {
        let b = CpuBackend;
        let r = route(3, 2, true);
        let mut picks = ExpertPicks::new(&b, r, 2).unwrap();
        let ln = |v: [f32; 3]| v.map(f32::ln);
        let scores = [ln([0.6, 0.2, 0.2]), ln([0.1, 0.1, 0.8])].concat();
        b.route_experts(&scores, 2, r, None, &mut picks).unwrap();
        let experts = [1.0, 10.0, 100.0].map(|m| vec![m, 0.0, 0.0, m]).to_vec();
        let w = b.upload_experts(experts, 3).unwrap();
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let mut by_pair = vec![0.0; 8];
        b.gather_rows(&x, 2, &picks.row_of, &mut by_pair).unwrap();
        let mut y = vec![0.0; 8];
        b.matmul_experts(&w, 3, &by_pair, &picks, 2, &mut y)
            .unwrap();
        let mut out = vec![0.0; 4];
        b.combine_experts(&y, 2, 2, 2, &picks, None, &mut out)
            .unwrap();
        // Token 0: 3/4 of expert 0 and 1/4 of expert 1; token 1: 8/9 of
        // expert 2 and 1/9 of expert 0.
        let (a, c) = (0.75 + 2.5, 800.0 / 9.0 + 1.0 / 9.0);
        for (o, want) in out.iter().zip([a, 2.0 * a, 3.0 * c, 4.0 * c]) {
            assert!((o - want).abs() < 1e-3, "{out:?}");
        }
        // An expert for every token, at half weight.
        let shared = vec![10.0; 4];
        let mut both = vec![0.0; 4];
        b.combine_experts(
            &y,
            2,
            2,
            2,
            &picks,
            Some((&shared, &vec![0.0; 2])),
            &mut both,
        )
        .unwrap();
        for (o, want) in both.iter().zip(&out) {
            assert!((o - want - 5.0).abs() < 1e-3);
        }
    }

    #[test]
    fn experts_of_different_sizes_are_refused() {
        assert!(
            CpuBackend
                .upload_experts(vec![vec![0.0; 4], vec![0.0; 6]], 2)
                .is_err()
        );
        assert!(CpuBackend.upload_experts(Vec::new(), 1).is_err());
    }
}
