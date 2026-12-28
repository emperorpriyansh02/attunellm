//! What an int8 KV cache holds, on the host: the CPU backend stores it, and
//! the GPU's kernels are checked against it.
//!
//! Each head of each token is kept as int8 codes times one scale. A few
//! places of a key head are often many times larger than the rest and would
//! take the whole range, so a key head is spread first: random signs, then
//! an orthonormal Hadamard transform, which gives every value a share of
//! every other. A query head is spread the same way, which leaves its dot
//! products with the keys as they were. Value heads have no such places and
//! are kept as they are. (Rotating before rounding: Ashkboos et al. 2024,
//! "QuaRot".)

/// The largest code; -128 is not used.
pub const INT8_CACHE_MAX: f32 = 127.0;

/// Whether heads of `head_dim` values can be kept as int8: a Hadamard
/// transform needs a power of two.
pub fn int8_cache_fits(head_dim: usize) -> bool {
    head_dim.is_power_of_two() && (2..=1024).contains(&head_dim)
}

/// Whether place `i` of a head changes its sign before the transform: a
/// fixed bit hash, the same for every head (kv_int8.cu has it too).
fn flips(i: usize) -> bool {
    let mut x = (i as u32).wrapping_mul(0x9E37_79B1);
    x ^= x >> 15;
    x = x.wrapping_mul(0x85EB_CA77);
    x >> 31 == 1
}

/// Spreads one key or query head over all its places, in place. The length
/// must pass `int8_cache_fits`.
pub fn spread_head(head: &mut [f32]) {
    debug_assert!(int8_cache_fits(head.len()));
    for (i, x) in head.iter_mut().enumerate() {
        if flips(i) {
            *x = -*x;
        }
    }
    let mut half = 1;
    while half < head.len() {
        for block in head.chunks_exact_mut(2 * half) {
            let (a, b) = block.split_at_mut(half);
            for (a, b) in a.iter_mut().zip(b) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half *= 2;
    }
    let unit = 1.0 / (head.len() as f32).sqrt();
    head.iter_mut().for_each(|x| *x *= unit);
}

/// Rounds one head to the values its codes and scale stand for, in place.
pub fn round_head_to_int8(head: &mut [f32]) {
    let largest = head.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    if largest == 0.0 {
        return;
    }
    let scale = largest / INT8_CACHE_MAX;
    for x in head {
        *x = (*x / scale).round_ties_even() * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 + seed * 11) % 101) as f32 / 50.0 - 1.0)
            .collect()
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }

    #[test]
    fn spreading_both_sides_keeps_their_dot_product() {
        for n in [2, 32, 128, 512] {
            let (mut q, mut k) = (head(n, 1), head(n, 2));
            let want = dot(&q, &k);
            spread_head(&mut q);
            spread_head(&mut k);
            assert!((dot(&q, &k) - want).abs() < 1e-4 * n as f32, "{n}");
        }
    }

    #[test]
    fn one_large_place_no_longer_takes_the_whole_range() {
        // Place 5 is 100 times the rest, as in many models' keys.
        let (q, mut k) = (head(128, 3), head(128, 4));
        k[5] = 100.0;
        let error = |spread: bool| {
            let (mut q, mut k) = (q.clone(), k.clone());
            let want = dot(&q, &k);
            if spread {
                spread_head(&mut q);
                spread_head(&mut k);
            }
            round_head_to_int8(&mut k);
            (dot(&q, &k) - want).abs()
        };
        assert!(
            error(true) < 0.5 * error(false),
            "{} {}",
            error(true),
            error(false)
        );
    }

    #[test]
    fn rounding_is_off_by_half_a_step_at_most() {
        let x = head(64, 5);
        let mut y = x.clone();
        round_head_to_int8(&mut y);
        let step = x.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 127.0;
        assert!(x.iter().zip(&y).all(|(x, y)| (x - y).abs() <= 0.501 * step));
        let mut zeros = [0.0; 8];
        round_head_to_int8(&mut zeros);
        assert_eq!(zeros, [0.0; 8]);
    }

    #[test]
    fn a_power_of_two_is_needed() {
        assert!([32, 64, 128, 256, 512].into_iter().all(int8_cache_fits));
        assert!(![0, 1, 80, 96, 2048].into_iter().any(int8_cache_fits));
    }
}
