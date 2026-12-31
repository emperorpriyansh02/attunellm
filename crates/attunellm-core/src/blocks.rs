//! Attention to the blocks of a text an indexer picks (Qwen4's sparse
//! attention). Beside its keys and values, a layer keeps one small key for
//! every `block` tokens in a row: the mean of a projection of theirs, normed
//! and turned by the position of the first. A token scores every complete
//! block of its text by a few small query heads, and attends to the best
//! `budget` tokens' worth and to the tokens of its own unfinished block.
//! What it attends to is written as a page table of its own, whose pages are
//! blocks: any attention kernel then runs on it as on a short text.
//!
//! The small keys lie in the KV cache's pages, `page_size / block` to a page,
//! so a shared page brings its own; what an unfinished block has summed up is
//! part of the sequence's state.

use crate::backend::{BackendError, DeviceIndices, PagedAttention, check_rows};

/// An indexer's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockIndex {
    /// Query heads; there is one key head.
    pub heads: usize,
    /// Values a head.
    pub dim: usize,
    /// The leading values of a head that rotary turns.
    pub rotary: usize,
    /// Tokens a block.
    pub block: usize,
    /// Tokens in the blocks a token may pick.
    pub budget: usize,
}

/// The rows whose blocks are picked at once: a long prompt's go in turns, so
/// that their scores take tens of megabytes and not hundreds.
pub const PICK_ROWS: usize = 256;

/// Values for each block a step's rows touch: its first row, how many of its
/// rows there are, how many of the block's tokens came before, and the state
/// slot of its sequence.
pub const TOUCH: usize = 4;

impl BlockIndex {
    /// Blocks a token picks at most.
    pub fn picks(&self) -> usize {
        self.budget / self.block
    }

    /// Values in a row of the fused projections: the query heads, the key.
    pub fn width(&self) -> usize {
        (self.heads + 1) * self.dim
    }

    /// The longest text whose every token is picked.
    pub fn whole(&self) -> usize {
        self.budget + self.block - 1
    }

    /// Scores `pick_blocks` works with: one for each block of a text of
    /// `max_len` tokens, for as many of a step's `rows` as go at once.
    pub fn scratch(&self, max_len: usize, rows: usize) -> usize {
        rows.min(PICK_ROWS) * max_len.div_ceil(self.block)
    }

    /// Blocks picked at the end of a text of `len` tokens.
    pub fn picked(&self, len: usize) -> usize {
        (len / self.block).min(self.picks())
    }

    /// Entries of a row's table of blocks: its picks, and its unfinished one.
    pub fn entries(&self) -> usize {
        self.picks() + 1
    }

    /// The attention `p` over the picked blocks: a block is a page.
    pub fn over_picks(&self, p: &PagedAttention) -> PagedAttention {
        PagedAttention {
            page_size: self.block,
            max_pages: self.entries(),
            ..*p
        }
    }

    /// Rows of a chunk that read the blocks' keys together (`attention_tiles`
    /// of this many): as many as have 64 query heads, whose values fit in
    /// 48 KB.
    pub fn tile_rows(&self) -> usize {
        let heads = (12288 / self.dim.max(1)).min(64);
        (heads / self.heads.max(1)).clamp(1, 16)
    }

    /// Whether the kernels run this shape.
    pub fn valid(&self) -> bool {
        (1..=16).contains(&self.heads)
            && (2..=512).contains(&self.dim)
            && self.rotary >= 2
            && self.rotary.is_multiple_of(2)
            && self.rotary <= self.dim
            && (1..=64).contains(&self.block)
            && self.budget >= self.block
            && self.budget.is_multiple_of(self.block)
    }

    fn check(&self, op: &'static str) -> Result<(), BackendError> {
        match self.valid() {
            true => Ok(()),
            false => Err(fail(op, format!("{self:?} is not a shape the kernels run"))),
        }
    }
}

fn fail(op: &'static str, detail: String) -> BackendError {
    BackendError::Shape { op, detail }
}

/// The touched blocks of a step whose chunks are `(position, rows, slot)`,
/// written to `touches` (`TOUCH` values each), and to `entries` where each
/// one's key is kept: `entry(chunk, block)`.
pub fn touched_blocks(
    chunks: impl IntoIterator<Item = (usize, usize, usize)>,
    block: usize,
    entry: impl Fn(usize, usize) -> u32,
    touches: &mut Vec<u32>,
    entries: &mut Vec<u32>,
) {
    touches.clear();
    entries.clear();
    let mut first = 0;
    for (chunk, (pos, rows, slot)) in chunks.into_iter().enumerate() {
        let mut done = 0;
        while done < rows {
            let before = (pos + done) % block;
            let n = (block - before).min(rows - done);
            touches.extend([(first + done) as u32, n as u32, before as u32, slot as u32]);
            entries.push(entry(chunk, (pos + done) / block));
            done += n;
        }
        first += rows;
    }
}

/// Sizes for `index_keys` that a device knows of its indices: a row of
/// projections a position, `touches` values for `entries` places below
/// `entries_limit` in a cache of keys, and a sum a slot. Returns the slots.
pub fn check_index_sizes(
    index: &BlockIndex,
    [qk, weight, sums, cache]: [usize; 4],
    positions: usize,
    touches: usize,
    (entries, entries_limit): (usize, u32),
) -> Result<usize, BackendError> {
    let op = "index_keys";
    index.check(op)?;
    check_rows(op, positions, index.width(), &[qk])?;
    check_rows(op, 1, index.dim, &[weight])?;
    check_rows(op, entries_limit as usize, index.dim, &[cache])?;
    if touches != entries * TOUCH || entries > positions {
        return Err(fail(
            op,
            format!("{touches} touch values for {entries} entries of {positions} rows"),
        ));
    }
    Ok(sums / index.dim)
}

/// `check_index_sizes`, and the touched blocks in order and whole.
#[allow(clippy::too_many_arguments)]
pub fn check_index_keys(
    index: &BlockIndex,
    qk: usize,
    weight: usize,
    positions: usize,
    touches: &[u32],
    entries: (usize, u32),
    sums: usize,
    cache: usize,
) -> Result<(), BackendError> {
    let op = "index_keys";
    let sizes = [qk, weight, sums, cache];
    let slots = check_index_sizes(index, sizes, positions, touches.len(), entries)?;
    let mut next = 0;
    for t in touches.chunks_exact(TOUCH) {
        let [first, rows, before, slot] = [t[0], t[1], t[2], t[3]].map(|v| v as usize);
        if first != next || rows == 0 || before + rows > index.block || slot >= slots {
            return Err(fail(
                op,
                format!("block {t:?} after row {next}, {slots} slots"),
            ));
        }
        next = first + rows;
    }
    if next > positions {
        return Err(fail(op, format!("blocks reach row {next} of {positions}")));
    }
    Ok(())
}

/// Sizes for `pick_blocks`: a row of projections, a position, a length and a
/// row of the page table for each row; the rows in tiles; scores for as many
/// rows as go at once; and room for every row's table and length. Returns the
/// limits of those two.
#[allow(clippy::too_many_arguments)]
pub fn check_pick_blocks<I: DeviceIndices>(
    index: &BlockIndex,
    p: &PagedAttention,
    [qk, weight, cache, scores]: [usize; 4],
    positions: &I,
    page_table: &I,
    seq_lens: &I,
    tiles: &I,
    [table, lens]: [usize; 2],
) -> Result<[u32; 2], BackendError> {
    let op = "pick_blocks";
    index.check(op)?;
    let rows = seq_lens.count();
    if p.page_size == 0 || !p.page_size.is_multiple_of(index.block) {
        return Err(fail(
            op,
            format!("pages of {} for blocks of {}", p.page_size, index.block),
        ));
    }
    let shape = [positions.count(), page_table.count(), tiles.count() % 2];
    if shape != [rows, rows * p.max_pages, 0]
        || tiles.limit() as usize > rows + 1
        || seq_lens.limit() as usize > p.max_len() + 1
    {
        return Err(fail(
            op,
            format!(
                "{shape:?} positions, pages and tile values, tiles below {} and lengths below {} \
                 for {rows} rows of {p:?}",
                tiles.limit(),
                seq_lens.limit(),
            ),
        ));
    }
    check_rows(op, rows, index.width(), &[qk])?;
    check_rows(op, 1, index.dim, &[weight])?;
    let keys = page_table.limit() as usize * (p.page_size / index.block);
    check_rows(op, keys, index.dim, &[cache])?;
    check_rows(op, 1, index.scratch(p.max_len(), rows), &[scores])?;
    check_rows(op, rows, index.entries(), &[table])?;
    check_rows(op, rows, 1, &[lens])?;
    let limit = u32::try_from(keys).map_err(|_| fail(op, format!("{keys} blocks")))?;
    Ok([limit, index.whole() as u32 + 1])
}

/// The `picks` best blocks of `scores` (one for each complete block), the
/// earlier of equals first, in the order of the text.
pub fn best_blocks(scores: &[f32], picks: usize, out: &mut Vec<u32>) {
    out.clear();
    out.extend(0..scores.len() as u32);
    if scores.len() > picks {
        out.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
        out.truncate(picks);
        out.sort_unstable();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INDEX: BlockIndex = BlockIndex {
        heads: 2,
        dim: 8,
        rotary: 4,
        block: 4,
        budget: 8,
    };

    #[test]
    fn a_text_within_the_budget_is_seen_whole() {
        assert_eq!((INDEX.picks(), INDEX.width(), INDEX.whole()), (2, 24, 11));
        assert_eq!([3, 4, 8, 11, 40].map(|n| INDEX.picked(n)), [0, 1, 2, 2, 2]);
        assert!(INDEX.valid());
        let odd = BlockIndex { budget: 9, ..INDEX };
        assert!(!odd.valid());
    }

    #[test]
    fn picked_blocks_are_the_pages_of_a_short_text() {
        use crate::backend::{AttentionKernel, HostIndices, ScoreRules};
        let p = PagedAttention {
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 32,
            page_size: 16,
            max_pages: 5,
            kernel: AttentionKernel::Reference,
            kv_dtype: crate::half::Dtype::F32,
            rules: ScoreRules::default(),
        };
        let own = INDEX.over_picks(&p);
        assert_eq!((own.page_size, own.max_pages, own.max_len()), (4, 3, 12));
        let tile = |heads, dim| {
            BlockIndex {
                heads,
                dim,
                ..INDEX
            }
            .tile_rows()
        };
        assert_eq!((own.n_heads, INDEX.tile_rows()), (4, 16));
        assert_eq!([tile(4, 128), tile(4, 256), tile(16, 256)], [16, 12, 3]);
        let of = |values: &[u32], limit| {
            let mut i = HostIndices::new(values.len());
            i.set(values, limit);
            i
        };
        let (positions, lens) = (of(&[3, 70], 80), of(&[4, 71], 81));
        let (table, tiles) = (of(&[0; 10], 7), of(&[0, 1, 1, 1], 3));
        let check = |sizes, out| {
            check_pick_blocks(&INDEX, &p, sizes, &positions, &table, &lens, &tiles, out)
        };
        // 7 pages of 4 blocks; a score for each of 20 blocks of two rows.
        let sizes = [2 * 24, 8, 28 * 8, 40];
        assert_eq!(check(sizes, [6, 2]).unwrap(), [28, 12]);
        assert!(check([47, 8, 28 * 8, 40], [6, 2]).is_err());
        assert!(check([48, 8, 27 * 8, 40], [6, 2]).is_err());
        assert!(check([48, 8, 28 * 8, 39], [6, 2]).is_err());
        assert!(check(sizes, [5, 2]).is_err());
        assert!(check(sizes, [6, 1]).is_err());
    }

    #[test]
    fn chunks_touch_the_blocks_their_rows_are_in() {
        let (mut touches, mut entries) = (Vec::new(), Vec::new());
        // Rows 0..7 at positions 2..9 of slot 5, row 7 at position 4 of slot 1.
        touched_blocks(
            [(2, 7, 5), (4, 1, 1)],
            4,
            |chunk, block| (100 * chunk + block) as u32,
            &mut touches,
            &mut entries,
        );
        assert_eq!(touches, [0, 2, 2, 5, 2, 4, 0, 5, 6, 1, 0, 5, 7, 1, 0, 1]);
        assert_eq!(entries, [0, 1, 2, 101]);
        let check = |touches: &[u32], entries, sums| {
            check_index_keys(&INDEX, 8 * 24, 8, 8, touches, (entries, 102), sums, 102 * 8)
        };
        assert!(check(&touches, 4, 6 * 8).is_ok());
        assert!(check(&touches, 4, 5 * 8).is_err()); // slot 5 of 5
        assert!(check(&touches, 3, 6 * 8).is_err());
        assert!(check(&[0, 3, 2, 0], 1, 8).is_err()); // 5 tokens of a block of 4
        assert!(check(&[1, 1, 0, 0], 1, 8).is_err()); // row 0 is missing
    }

    #[test]
    fn the_best_blocks_come_in_order_and_the_first_of_equals_wins() {
        let mut out = Vec::new();
        best_blocks(&[0.0, 3.0, 0.0, 5.0, 0.0], 3, &mut out);
        assert_eq!(out, [0, 1, 3]);
        best_blocks(&[1.0, 2.0], 3, &mut out);
        assert_eq!(out, [0, 1]);
        best_blocks(&[], 3, &mut out);
        assert!(out.is_empty());
    }
}
