//! Mixture-of-experts layers in the port: which experts each token goes to,
//! and the token-expert pairs grouped so that a backend reads an expert's
//! matrices once for the tokens that share it.
//!
//! A layer is `Backend::route_experts`, `gather_rows` of its input by pair,
//! `matmul_experts` for the experts' gate and up projections, `swiglu` (or
//! `geglu`), `matmul_experts` for their down projections, and
//! `combine_experts`. None of them wait for the host, so a step of them can
//! be recorded and replayed.

use crate::backend::{Backend, BackendError, DeviceBuffer, DeviceIndices, check_rows};

/// The most rows of one expert in a tile: what a kernel multiplies by an
/// expert's matrix at a time.
pub const EXPERT_TILE: usize = 8;

/// Values a tile takes in `ExpertPicks::tiles`: its expert, its first pair
/// and its pairs (0: no tile).
pub const TILE_FIELDS: usize = 3;

/// The most experts a token goes to.
pub const MAX_TOP_K: usize = 16;

/// How a router's scores choose experts: a softmax over all of a token's
/// scores, its `top_k` highest kept (the lower expert first of equal ones).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeRoute {
    pub experts: usize,
    pub top_k: usize,
    /// Whether the kept probabilities are divided by their sum.
    pub normalize: bool,
}

impl MoeRoute {
    /// Token-expert pairs of `rows` tokens.
    pub fn pairs(&self, rows: usize) -> usize {
        rows * self.top_k
    }

    /// The most tiles `rows` tokens' pairs make: each expert's are cut into
    /// `EXPERT_TILE`s, so at most one tile an expert is not full.
    pub fn max_tiles(&self, rows: usize) -> usize {
        let pairs = self.pairs(rows);
        pairs.min(pairs / EXPERT_TILE + self.experts)
    }

    /// The route is one the kernels run.
    pub fn check(&self) -> Result<(), BackendError> {
        if self.top_k == 0 || self.top_k > self.experts.min(MAX_TOP_K) {
            return Err(BackendError::Shape {
                op: "route_experts",
                detail: format!(
                    "{} of {} experts a token (at most {MAX_TOP_K})",
                    self.top_k, self.experts
                ),
            });
        }
        Ok(())
    }
}

/// The experts a step's tokens go to. A token's choices are its highest
/// first; an expert's pairs are next to one another, the experts in order (which
/// of its pairs a token's is may differ between backends).
pub struct ExpertPicks<T, I> {
    /// Token r's choice c, at `r · top_k + c`: the expert's weight in the
    /// token's output.
    pub weights: T,
    /// ...and which pair it is.
    pub pair_of: I,
    /// Each pair's token.
    pub row_of: I,
    /// `TILE_FIELDS` values a tile, `MoeRoute::max_tiles` of them: every pair
    /// is in one tile, the unused tiles hold 0 pairs.
    pub tiles: I,
}

impl<T, I> ExpertPicks<T, I> {
    /// Room for `rows` tokens.
    pub fn new<B>(b: &B, route: MoeRoute, rows: usize) -> Result<Self, BackendError>
    where
        B: Backend<Buffer = T, Indices = I>,
    {
        route.check()?;
        Ok(Self {
            weights: b.alloc(route.pairs(rows))?,
            pair_of: b.alloc_indices(route.pairs(rows))?,
            row_of: b.alloc_indices(route.pairs(rows))?,
            tiles: b.alloc_indices(TILE_FIELDS * route.max_tiles(rows))?,
        })
    }
}

/// Orders the pairs of `chosen` (each token's experts, `route.top_k` a
/// token) by expert, then by token, and cuts them into tiles: the reference
/// for `route_experts`.
pub fn group_experts(
    chosen: &[u32],
    route: MoeRoute,
    pair_of: &mut [u32],
    row_of: &mut [u32],
    tiles: &mut [u32],
) {
    let mut pair = 0;
    let mut tile = tiles.chunks_exact_mut(TILE_FIELDS);
    for expert in 0..route.experts as u32 {
        let first = pair;
        for (at, _) in chosen.iter().enumerate().filter(|(_, e)| **e == expert) {
            pair_of[at] = pair as u32;
            row_of[pair] = (at / route.top_k) as u32;
            pair += 1;
        }
        for start in (first..pair).step_by(EXPERT_TILE) {
            if let Some(t) = tile.next() {
                t.copy_from_slice(&[expert, start as u32, (pair - start).min(EXPERT_TILE) as u32]);
            }
        }
    }
    tile.for_each(|t| t.fill(0));
}

/// Experts of one size and storage, for `upload_experts`.
pub fn check_upload_experts<T: DeviceBuffer>(experts: &[T]) -> Result<(), BackendError> {
    let detail = match experts.first() {
        None => "no experts".to_string(),
        Some(first) => match experts
            .iter()
            .find(|e| e.len() != first.len() || e.dtype() != first.dtype())
        {
            None => return Ok(()),
            Some(other) => format!(
                "an expert of {} {} values beside one of {} {}",
                other.len(),
                other.dtype().name(),
                first.len(),
                first.dtype().name()
            ),
        },
    };
    Err(BackendError::Shape {
        op: "upload_experts",
        detail,
    })
}

/// `route_experts`'s buffers hold `rows` tokens, and `scale` one value an
/// expert.
pub fn check_route<T, I: DeviceIndices>(
    scores: usize,
    rows: usize,
    route: MoeRoute,
    scale: Option<usize>,
    weights: usize,
    picks: &ExpertPicks<T, I>,
) -> Result<(), BackendError> {
    let op = "route_experts";
    route.check()?;
    check_rows(op, rows, route.experts, &[scores])?;
    if let Some(scale) = scale {
        check_rows(op, 1, route.experts, &[scale])?;
    }
    let rooms = [weights, picks.pair_of.capacity(), picks.row_of.capacity()];
    check_rows(op, rows, route.top_k, &rooms)?;
    check_rows(
        op,
        route.max_tiles(rows),
        TILE_FIELDS,
        &[picks.tiles.capacity()],
    )
}

/// `w` is `experts` matrices of `cols` inputs, `x` a row a pair and `out` a
/// row of their outputs a pair. Returns the outputs of one expert.
pub fn check_matmul_experts(
    w: usize,
    experts: usize,
    x: usize,
    pairs: usize,
    cols: usize,
    out: usize,
) -> Result<usize, BackendError> {
    let op = "matmul_experts";
    let one = cols * experts;
    if one == 0 || !w.is_multiple_of(one) {
        return Err(BackendError::Shape {
            op,
            detail: format!("{w} weights are not {experts} matrices of {cols} inputs"),
        });
    }
    let outs = w / one;
    check_rows(op, pairs, cols, &[x])?;
    check_rows(op, pairs, outs, &[out])?;
    Ok(outs)
}

/// `y` holds a row of `width` a pair, `out` one a token; `shared` is a row
/// and a gate value a token.
#[allow(clippy::too_many_arguments)]
pub fn check_combine(
    y: usize,
    width: usize,
    rows: usize,
    top_k: usize,
    weights: usize,
    pairs: usize,
    shared: Option<(usize, usize)>,
    out: usize,
) -> Result<(), BackendError> {
    let op = "combine_experts";
    if pairs != rows * top_k {
        return Err(BackendError::Shape {
            op,
            detail: format!("{pairs} pairs for {rows} tokens of {top_k} experts"),
        });
    }
    check_rows(op, pairs, 1, &[weights])?;
    check_rows(op, pairs, width, &[y])?;
    check_rows(op, rows, width, &[out])?;
    if let Some((x, gate)) = shared {
        check_rows(op, rows, width, &[x])?;
        check_rows(op, rows, 1, &[gate])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(experts: usize, top_k: usize) -> MoeRoute {
        MoeRoute {
            experts,
            top_k,
            normalize: true,
        }
    }

    fn group(chosen: &[u32], r: MoeRoute) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let mut pair_of = vec![9; chosen.len()];
        let mut row_of = vec![9; chosen.len()];
        let mut tiles = vec![9; TILE_FIELDS * r.max_tiles(chosen.len() / r.top_k)];
        group_experts(chosen, r, &mut pair_of, &mut row_of, &mut tiles);
        (pair_of, row_of, tiles)
    }

    #[test]
    fn pairs_are_ordered_by_expert_then_token() {
        let (pair_of, row_of, tiles) = group(&[2, 0, 0, 3, 2, 3], route(4, 2));
        assert_eq!(row_of, [0, 1, 0, 2, 1, 2]);
        assert_eq!(pair_of, [2, 0, 1, 4, 3, 5]);
        // Experts 0, 2 and 3 have two pairs each; expert 1 none.
        assert_eq!(tiles[..9], [0, 0, 2, 2, 2, 2, 3, 4, 2]);
        assert!(tiles[9..].iter().all(|&v| v == 0));
    }

    #[test]
    fn a_busy_expert_is_cut_into_tiles() {
        let (_, _, tiles) = group(&[1; 19], route(3, 1));
        assert_eq!(tiles[..9], [1, 0, 8, 1, 8, 8, 1, 16, 3]);
    }

    /// However the tokens choose, every pair is in one tile and the tiles fit.
    #[test]
    fn the_tiles_always_fit() {
        let mut seed = 7u32;
        for (experts, top_k) in [(1, 1), (4, 2), (60, 4), (128, 8), (8, 8)] {
            let r = route(experts, top_k);
            for rows in [1, 2, 7, 8, 9, 64, 200] {
                let mut chosen = Vec::new();
                for _ in 0..rows {
                    // Skewed towards the low experts, without repeats.
                    let mut row: Vec<u32> = Vec::new();
                    while row.len() < top_k {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let span = 1 + (seed >> 8) as usize % experts;
                        let e = (seed >> 16) % span as u32;
                        if !row.contains(&e) {
                            row.push(e);
                        }
                    }
                    chosen.extend(row);
                }
                let (pair_of, row_of, tiles) = group(&chosen, r);
                let covered: usize = tiles.chunks(TILE_FIELDS).map(|t| t[2] as usize).sum();
                assert_eq!(covered, chosen.len(), "{experts} experts, {rows} rows");
                for (at, &e) in chosen.iter().enumerate() {
                    let pair = pair_of[at];
                    assert_eq!(row_of[pair as usize] as usize, at / top_k);
                    let mine = |t: &&[u32]| t[2] > 0 && (t[1]..t[1] + t[2]).contains(&pair);
                    let tile = tiles.chunks(TILE_FIELDS).find(mine).unwrap();
                    assert_eq!(tile[0], e);
                }
            }
        }
    }

    #[test]
    fn routes_that_cannot_run_are_refused() {
        assert!(route(8, 2).check().is_ok());
        assert!(route(8, 0).check().is_err());
        assert!(route(2, 4).check().is_err());
        assert!(route(64, MAX_TOP_K + 1).check().is_err());
    }

    #[test]
    fn expert_shapes_are_checked() {
        assert_eq!(check_matmul_experts(4 * 6 * 3, 4, 30, 10, 3, 60), Ok(6));
        assert!(check_matmul_experts(4 * 6 * 3 + 1, 4, 30, 10, 3, 60).is_err());
        assert!(check_matmul_experts(4 * 6 * 3, 4, 29, 10, 3, 60).is_err());
        assert!(check_matmul_experts(4 * 6 * 3, 4, 30, 10, 3, 59).is_err());
        assert!(check_combine(12, 3, 2, 2, 4, 4, None, 6).is_ok());
        assert!(check_combine(12, 3, 2, 2, 4, 3, None, 6).is_err());
        assert!(check_combine(12, 3, 2, 2, 4, 4, Some((6, 1)), 6).is_err());
    }
}
