//! Matrix times vector, with the matrix stored the way PyTorch stores a
//! linear layer's weight: `[out_features, in_features]`, row-major.

/// `out[r] = sum over c of w[r * x.len() + c] * x[c]`, for every row `r`.
/// `w` must hold `out.len()` rows of `x.len()` values.
pub fn matvec(w: &[f32], x: &[f32], out: &mut [f32]) {
    let cols = x.len();
    assert_eq!(
        w.len(),
        out.len() * cols,
        "matvec: w is not out.len() rows of x.len()"
    );
    for (o, row) in out.iter_mut().zip(w.chunks_exact(cols)) {
        *o = row.iter().zip(x).map(|(a, b)| a * b).sum();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplies_each_row_by_the_vector() {
        // [[1, 2, 3], [4, 5, 6]] times [1, 0, -1]
        let w = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut out = [0.0; 2];
        matvec(&w, &[1.0, 0.0, -1.0], &mut out);
        assert_eq!(out, [-2.0, -2.0]);
    }

    #[test]
    fn identity_returns_the_vector() {
        let w = [1.0, 0.0, 0.0, 1.0];
        let mut out = [0.0; 2];
        matvec(&w, &[7.0, -3.0], &mut out);
        assert_eq!(out, [7.0, -3.0]);
    }

    #[test]
    #[should_panic(expected = "matvec")]
    fn a_wrong_size_matrix_panics() {
        let mut out = [0.0; 2];
        matvec(&[1.0; 5], &[1.0; 3], &mut out);
    }
}
