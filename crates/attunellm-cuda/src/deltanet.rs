//! How the GPU keeps a Gated DeltaNet's recurrent state.
//!
//! A value head's state is `scale` times the sum of a `k_dim × v_dim` matrix
//! and up to `PENDING` outer products not yet added to it, so that a token
//! writes one product and not the whole matrix (kernels/deltanet.cu). A slot
//! holds its heads' matrices, then for each head `PENDING_HEAD` values (the
//! scale, the products pending, two spare), the products' keys and their
//! values.

use attunellm_core::DeltaNet;

/// Tokens between two rewrites of a matrix (the kernel's PENDING).
const PENDING: usize = 8;
/// Values before a head's products (the kernel's PENDING_HEAD).
const PENDING_HEAD: usize = 4;

fn pending_len(net: DeltaNet) -> usize {
    PENDING_HEAD + PENDING * (net.k_dim + net.v_dim)
}

/// Values a slot holds.
pub(crate) fn state_len(net: DeltaNet) -> usize {
    net.recurrent_state() + net.n_v_heads * pending_len(net)
}

/// Bytes a chunk moves: its slot read and written, or for one token read
/// with half the products, and written a `PENDING`-th of the time.
pub(crate) fn step_bytes(net: DeltaNet, one_token: bool) -> usize {
    if one_token {
        let products = net.n_v_heads * PENDING / 2 * (net.k_dim + net.v_dim);
        4 * (net.recurrent_state() * (PENDING + 2) / PENDING + products)
    } else {
        8 * net.recurrent_state()
    }
}

/// The matrices that `state`, as many slots as it holds, stands for:
/// `net.recurrent_state()` values a slot, as the CPU keeps them.
pub fn recurrent_matrices(net: DeltaNet, state: &[f32]) -> Vec<f32> {
    let (dk, dv, per) = (net.k_dim, net.v_dim, net.k_dim * net.v_dim);
    let mut all = Vec::new();
    for slot in state.chunks_exact(state_len(net)) {
        let (matrices, pending) = slot.split_at(net.recurrent_state());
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
    }
}
