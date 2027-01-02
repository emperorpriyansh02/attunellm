//! Weight matrices whose outputs a step wants side by side in each row: q, k
//! and v; gate and up; a Gated DeltaNet's inputs. One matrix on the device
//! where they are stored alike, and one matmul. A quantized checkpoint often
//! stores them in different forms (llama.cpp's Q4_K_M: v in Q6_K beside q and
//! k in Q4_K; every format: `in_proj_a` and `in_proj_b` as values), and then
//! each run of them stays as it is, a matmul a run into its place in the row.

use attunellm_core::{Backend, BackendError, DeviceBuffer, Dtype};

use crate::error::ModelError;
use crate::matrix::{Matrix, upload_matrix};

pub(crate) struct Stacked<T> {
    /// A matrix, and its first output's place in the row.
    parts: Vec<(T, usize)>,
    /// Outputs a row, all parts together.
    outs: usize,
}

impl<T: DeviceBuffer> Stacked<T> {
    /// `matrices` (`[out, ins]` each) one above another, values stored as `wd`.
    pub fn upload<B: Backend<Buffer = T>>(
        b: &B,
        matrices: &[&Matrix],
        wd: Dtype,
        ins: usize,
    ) -> Result<Self, ModelError> {
        let outs = matrices.iter().map(|m| m.len()).sum::<usize>() / ins.max(1);
        let runs: Vec<&[&Matrix]> = matrices.chunk_by(|a, b| a.joins(b)).collect();
        if runs.len() > 1 {
            let (mut parts, mut at) = (Vec::with_capacity(runs.len()), 0);
            for run in runs {
                let m = upload_matrix(b, run, wd, ins)?;
                if !b.matmul_parts(&m) {
                    break;
                }
                let n = m.len() / ins;
                parts.push((m, at));
                at += n;
            }
            if at == outs {
                return Ok(Self { parts, outs });
            }
            // A part the backend multiplies by only whole: all as values.
        }
        let whole = upload_matrix(b, matrices, wd, ins)?;
        Ok(Self {
            parts: vec![(whole, 0)],
            outs,
        })
    }

    /// No matrix at all.
    pub fn none() -> Self {
        Self {
            parts: Vec::new(),
            outs: 0,
        }
    }

    pub fn bytes(&self) -> usize {
        self.parts.iter().map(|(m, _)| m.bytes()).sum()
    }

    /// `Backend::matmul_takes_halves`, for all of it.
    pub fn takes_halves<B: Backend<Buffer = T>>(&self, b: &B, rows: usize) -> bool {
        (self.parts.iter()).all(|(m, _)| b.matmul_takes_halves(m, rows))
    }

    /// `Backend::matmul_gives_halves`: a matrix in parts writes floats.
    pub fn gives_halves<B: Backend<Buffer = T>>(&self, b: &B, rows: usize) -> bool {
        matches!(&self.parts[..], [(m, _)] if b.matmul_gives_halves(m, rows))
    }

    /// `Backend::matmul`.
    pub fn matmul<B: Backend<Buffer = T>>(
        &self,
        b: &B,
        x: &T,
        rows: usize,
        cols: usize,
        out: &mut T,
    ) -> Result<(), BackendError> {
        if let [(m, _)] = &self.parts[..] {
            return b.matmul(m, x, rows, cols, out);
        }
        for (m, at) in &self.parts {
            b.matmul_part(m, x, rows, cols, out, *at, self.outs)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use attunellm_core::{NumberFormat, QuantMatrix};
    use attunellm_cpu::CpuBackend;

    #[test]
    fn matrices_of_different_forms_stay_apart_and_give_the_same_rows() {
        let b = CpuBackend;
        let (ins, rows) = (256, 3);
        let values = |outs: usize, seed: usize| -> Vec<f32> {
            (0..outs * ins)
                .map(|i| ((i * 37 + seed) % 101) as f32 / 50.0 - 1.0)
                .collect()
        };
        let int8 =
            |outs, seed| Matrix::Quantized(QuantMatrix::int8(&values(outs, seed), outs, ins));
        let blocks = vec![0x15u8; 2 * 144];
        let q4_k = Matrix::Quantized(QuantMatrix::block_format(
            NumberFormat::Q4_K,
            2,
            ins,
            blocks,
        ));
        let parts = [int8(4, 0), int8(2, 5), q4_k, Matrix::Dense(values(3, 9))];
        let refs: Vec<&Matrix> = parts.iter().collect();
        let stacked = Stacked::upload(&b, &refs, Dtype::F32, ins).unwrap();
        assert_eq!(
            stacked.parts.iter().map(|(_, at)| *at).collect::<Vec<_>>(),
            [0, 6, 8]
        );
        assert_eq!(stacked.outs, 11);
        let x = values(rows, 3);
        let mut out = vec![0.0; rows * 11];
        stacked.matmul(&b, &x, rows, ins, &mut out).unwrap();
        let whole: Vec<f32> = parts.iter().flat_map(|m| m.clone().into_dense()).collect();
        let mut want = vec![0.0; rows * 11];
        b.matmul(&whole, &x, rows, ins, &mut want).unwrap();
        assert_eq!(out, want);
    }
}
