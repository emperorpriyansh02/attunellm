//! How the GPU keeps a Gated DeltaNet's recurrent state.
//!
//! A value head's state is `scale` times the sum of a `k_dim × v_dim` matrix
//! and up to `PENDING` outer products not yet added to it, so that a token
//! writes one product and not the whole matrix (kernels/deltanet.cu). A slot
//! holds its heads' matrices, then for each head `PENDING_HEAD` values (the
//! scale, the products pending, two spare), the products' keys and their
//! values. The matrices may be f16 (`DeltaNet::half_state`): a chat of Qwen3.6
//! 27B's then takes 100 MB where it took 176, and a token reads half.

use attunellm_core::{DeltaNet, f16_to_f32};

/// Tokens between two rewrites of a matrix (the kernel's PENDING).
const PENDING: usize = 8;
/// Values before a head's products (the kernel's PENDING_HEAD).
const PENDING_HEAD: usize = 4;

fn pending_len(net: DeltaNet) -> usize {
    PENDING_HEAD + PENDING * (net.k_dim + net.v_dim)
}

/// f32s a slot's matrices take.
fn matrices_len(net: DeltaNet) -> usize {
    match net.half_state {
        true => net.recurrent_state().div_ceil(2),
        false => net.recurrent_state(),
    }
}

/// f32s a slot takes.
pub(crate) fn state_len(net: DeltaNet) -> usize {
    matrices_len(net) + net.n_v_heads * pending_len(net)
}

/// Bytes a chunk moves: its slot read and written, or for one token read
/// with half the products, and written a `PENDING`-th of the time.
pub(crate) fn step_bytes(net: DeltaNet, one_token: bool) -> usize {
    if one_token {
        let products = net.n_v_heads * PENDING / 2 * (net.k_dim + net.v_dim);
        4 * (matrices_len(net) * (PENDING + 2) / PENDING + products)
    } else {
        8 * matrices_len(net)
    }
}

/// The matrices that `state`, as many slots as it holds, stands for:
/// `net.recurrent_state()` values a slot, as the CPU keeps them.
pub fn recurrent_matrices(net: DeltaNet, state: &[f32]) -> Vec<f32> {
    let (dk, dv, per) = (net.k_dim, net.v_dim, net.k_dim * net.v_dim);
    let mut all = Vec::new();
    for slot in state.chunks_exact(state_len(net)) {
        let (matrices, pending) = slot.split_at(matrices_len(net));
        let matrices: Vec<f32> = match net.half_state {
            true => (matrices.iter())
                .flat_map(|v| [v.to_bits() as u16, (v.to_bits() >> 16) as u16])
                .map(f16_to_f32)
                .collect(),
            false => matrices.to_vec(),
        };
        for (m, more) in matrices
            .chunks_exact(per)
            .zip(pending.chunks_exact(pending_len(net)))
        {
            let (scale, count) = (more[0], more[1] as usize);
            let (k, w) = more[PENDING_HEAD..].split_at(PENDING * dk);
            all.extend(m.iter().enumerate().map(|(at, m)| {
                let (i, j) = (at / dv, at % dv);
                let products: f32 = (0..count.min(PENDING))
                    .map(|c| k[c * dk + i] * w[c * dv + j])
                    .sum();
                scale * (m + products)
            }));
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_products_are_part_of_the_matrix() {
        let net = DeltaNet {
            n_k_heads: 1,
            n_v_heads: 1,
            k_dim: 2,
            v_dim: 2,
            conv_kernel: 2,
            tiled: false,
            half_state: false,
            sigmoid_gate: false,
        };
        let mut state = vec![0.0; 2 * state_len(net)];
        state[..4].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        // Scale 0.5, one product: keys (1, 10), values (2, 3).
        state[4..6].copy_from_slice(&[0.5, 1.0]);
        let keys = 4 + PENDING_HEAD;
        state[keys..keys + 2].copy_from_slice(&[1.0, 10.0]);
        let values = keys + PENDING * 2;
        state[values..values + 2].copy_from_slice(&[2.0, 3.0]);
        assert_eq!(
            recurrent_matrices(net, &state),
            [1.5, 2.5, 11.5, 17.0, 0.0, 0.0, 0.0, 0.0]
        );
        // The same with 1, 2, 3 and 4 as f16.
        let half = DeltaNet {
            half_state: true,
            sigmoid_gate: false,
            ..net
        };
        let two = |a: u32, b: u32| f32::from_bits(a | b << 16);
        let halves = [two(0x3C00, 0x4000), two(0x4200, 0x4400)];
        let state = [&halves, &state[4..state_len(net)]].concat();
        assert_eq!(state.len(), state_len(half));
        assert_eq!(recurrent_matrices(half, &state), [1.5, 2.5, 11.5, 17.0]);
    }
}
