//! Attention to picked blocks (Qwen4's sparse attention), row by row: the
//! definition the GPU kernels are tested against. See `Backend::index_keys` and
//! `pick_blocks`.

use attunellm_core::{BlockIndex, PagedAttention, TOUCH, best_blocks};

use crate::norm::rms_norm;
use crate::rope::rope_partial;

/// Writes the keys of the blocks that `touches` finish to `cache`, and the
/// sums of the others to `sums`.
#[allow(clippy::too_many_arguments)]
pub fn index_keys(
    qk: &[f32],
    index: &BlockIndex,
    weight: &[f32],
    eps: f32,
    theta: f32,
    positions: &[u32],
    touches: &[u32],
    entries: &[u32],
    sums: &mut [f32],
    cache: &mut [f32],
) {
    let (dim, width) = (index.dim, index.width());
    let mut mean = vec![0.0; dim];
    for (t, &entry) in touches.chunks_exact(TOUCH).zip(entries) {
        let [first, rows, before, slot] = [t[0], t[1], t[2], t[3]].map(|v| v as usize);
        let sum = &mut sums[slot * dim..][..dim];
        if before == 0 {
            sum.fill(0.0);
        }
        for r in first..first + rows {
            for (s, k) in sum.iter_mut().zip(&qk[(r + 1) * width - dim..]) {
                *s += k;
            }
        }
        if before + rows == index.block {
            for (m, s) in mean.iter_mut().zip(&*sum) {
                *m = s / index.block as f32;
            }
            let key = &mut cache[entry as usize * dim..][..dim];
            rms_norm(&mean, weight, eps, key);
            let start = positions[first] as usize - before;
            rope_partial(key, 1, dim, index.rotary, start, theta);
        }
    }
}

/// Every row's table of blocks, `index.entries()` long, and its length in
/// tokens.
#[allow(clippy::too_many_arguments)]
pub fn pick_blocks(
    qk: &[f32],
    index: &BlockIndex,
    weight: &[f32],
    eps: f32,
    theta: f32,
    positions: &[u32],
    cache: &[f32],
    p: &PagedAttention,
    page_table: &[u32],
    seq_lens: &[u32],
    table: &mut Vec<u32>,
    lens: &mut Vec<u32>,
) {
    let (dim, per_page) = (index.dim, p.page_size / index.block);
    let mut q = vec![0.0; index.heads * dim];
    let (mut scores, mut best) = (Vec::new(), Vec::new());
    table.clear();
    lens.clear();
    for (r, &len) in seq_lens.iter().enumerate() {
        let row = &qk[r * index.width()..][..q.len()];
        for (q, x) in q.chunks_exact_mut(dim).zip(row.chunks_exact(dim)) {
            rms_norm(x, weight, eps, q);
        }
        rope_partial(
            &mut q,
            index.heads,
            dim,
            index.rotary,
            positions[r] as usize,
            theta,
        );
        let pages = &page_table[r * p.max_pages..][..p.max_pages];
        let entry = |b: usize| pages[b / per_page] as usize * per_page + b % per_page;
        let (len, complete) = (len as usize, len as usize / index.block);
        scores.clear();
        scores.extend((0..complete).map(|b| {
            let key = &cache[entry(b) * dim..][..dim];
            q.chunks_exact(dim)
                .map(|q| q.iter().zip(key).map(|(a, b)| a * b).sum::<f32>().max(0.0))
                .sum::<f32>()
        }));
        best_blocks(&scores, index.picks(), &mut best);
        let tail = len % index.block;
        lens.push((best.len() * index.block + tail) as u32);
        table.extend(best.iter().map(|&b| entry(b as usize) as u32));
        if tail > 0 {
            table.push(entry(complete) as u32);
        }
        table.resize((r + 1) * index.entries(), 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use attunellm_core::{AttentionKernel, Dtype, ScoreRules, touched_blocks};

    const INDEX: BlockIndex = BlockIndex {
        heads: 2,
        dim: 4,
        rotary: 2,
        block: 2,
        budget: 4,
    };
    const PAGED: PagedAttention = PagedAttention {
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 4,
        page_size: 4,
        max_pages: 3,
        kernel: AttentionKernel::Reference,
        kv_dtype: Dtype::F32,
        rules: ScoreRules {
            window: 0,
            ranged: false,
            softcap: 0.0,
            scale: 0.0,
        },
    };

    fn values(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as u32 * 37 + seed * 101) % 97) as f32 / 48.0 - 1.0)
            .collect()
    }

    fn keys_of(qk: &[f32], cuts: &[usize]) -> Vec<f32> {
        let weight = [1.0, 0.5, 2.0, 1.5];
        let mut cache = vec![0.0; 6 * 4];
        let mut sums = vec![7.0; 3 * 4];
        let (mut touches, mut entries) = (Vec::new(), Vec::new());
        let mut from = 0;
        for &to in cuts {
            let chunk = (from, to - from, 2);
            touched_blocks([chunk], 2, |_, b| b as u32, &mut touches, &mut entries);
            let positions: Vec<u32> = (from as u32..to as u32).collect();
            index_keys(
                &qk[from * 12..to * 12],
                &INDEX,
                &weight,
                1e-6,
                100.0,
                &positions,
                &touches,
                &entries,
                &mut sums,
                &mut cache,
            );
            from = to;
        }
        cache
    }

    #[test]
    fn a_block_s_key_does_not_depend_on_how_its_rows_come() {
        let qk = values(11 * 12, 1);
        let whole = keys_of(&qk, &[11]);
        assert_eq!(keys_of(&qk, &[1, 2, 5, 11]), whole);
        assert_eq!(whole[5 * 4..], [0.0; 4]); // the sixth block is not finished
        // The second block by hand: the mean of rows 2 and 3, normed, turned
        // by position 2.
        let part = |r: usize| &qk[r * 12 + 8..][..4];
        let mean: Vec<f32> = part(2)
            .iter()
            .zip(part(3))
            .map(|(a, b)| (a + b) / 2.0)
            .collect();
        let mut key = vec![0.0; 4];
        rms_norm(&mean, &[1.0, 0.5, 2.0, 1.5], 1e-6, &mut key);
        rope_partial(&mut key, 1, 4, 2, 2, 100.0);
        assert_eq!(whole[4..8], key);
    }

    #[test]
    fn a_row_sees_its_best_blocks_and_its_unfinished_one() {
        let (qk, cache) = (values(3 * 12, 5), values(6 * 4, 9));
        let table: Vec<u32> = [2, 0, 1].repeat(3);
        let lens = [11, 5, 1];
        let (mut own, mut own_lens) = (Vec::new(), Vec::new());
        pick_blocks(
            &qk,
            &INDEX,
            &[1.0; 4],
            1e-6,
            100.0,
            &[10, 4, 0],
            &cache,
            &PAGED,
            &table,
            &lens,
            &mut own,
            &mut own_lens,
        );
        assert_eq!(own_lens, [5, 5, 1]);
        // Pages 2, 0, 1 of two blocks each: the text's blocks are 4, 5, 0, 1,
        // 2 and 3. Row 0 has two of its five and the sixth, of one token.
        assert_eq!(own[2], 3);
        let place = |entry: u32| [4, 5, 0, 1, 2].iter().position(|&e| e == entry).unwrap();
        assert!(place(own[0]) < place(own[1]));
        assert_eq!(own[3..], [4, 5, 0, 4, 0, 0]);
        // Rows whose whole text is seen get what attention to it gives.
        let (q, k, v) = (values(3 * 8, 2), values(12 * 4, 3), values(12 * 4, 4));
        let run = |p: &PagedAttention, table: &[u32], lens: &[u32]| {
            let (mut out, mut scratch) = (vec![0.0; 3 * 8], vec![0.0; 3 * 2 * 12]);
            crate::batch::paged_attention(&q, &k, &v, p, table, lens, None, &mut scratch, &mut out);
            out
        };
        let picked = run(&INDEX.over_picks(&PAGED), &own, &own_lens);
        let plain = run(&PAGED, &table, &lens);
        assert_eq!(picked[8..], plain[8..]);
        assert_ne!(picked[..8], plain[..8]);
    }
}
