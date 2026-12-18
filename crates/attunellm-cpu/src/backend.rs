//! `CpuBackend`: the kernels of this crate behind the core's `Backend` port.
//!
//! Buffers are plain `Vec<f32>`. Sizes are checked with the core's `check_*`
//! functions first, so a wrong size is an error here, never a panic.

use attunellm_core::backend::{check_attention, check_copy, check_matvec, check_rope, check_same};
use attunellm_core::{AttentionParams, Backend, BackendError};

use crate::{add_in_place, attention, matvec, rms_norm, rope, silu_mul};

/// The CPU, running the reference kernels on host memory.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuBackend;

impl Backend for CpuBackend {
    type Buffer = Vec<f32>;

    fn name(&self) -> String {
        "cpu".to_string()
    }

    fn alloc(&self, len: usize) -> Result<Vec<f32>, BackendError> {
        Ok(vec![0.0; len])
    }

    fn upload(&self, data: &[f32]) -> Result<Vec<f32>, BackendError> {
        Ok(data.to_vec())
    }

    fn download(&self, buf: &Vec<f32>, out: &mut [f32]) -> Result<(), BackendError> {
        check_same("download", &[buf.len(), out.len()])?;
        out.copy_from_slice(buf);
        Ok(())
    }

    fn copy(
        &self,
        src: &Vec<f32>,
        src_at: usize,
        dst: &mut Vec<f32>,
        dst_at: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        check_copy(src.len(), src_at, dst.len(), dst_at, len)?;
        dst[dst_at..dst_at + len].copy_from_slice(&src[src_at..src_at + len]);
        Ok(())
    }

    fn rms_norm(
        &self,
        x: &Vec<f32>,
        weight: &Vec<f32>,
        eps: f32,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_same("rms_norm", &[x.len(), weight.len(), out.len()])?;
        rms_norm(x, weight, eps, out);
        Ok(())
    }

    fn matvec(&self, w: &Vec<f32>, x: &Vec<f32>, out: &mut Vec<f32>) -> Result<(), BackendError> {
        check_matvec(w.len(), x.len(), out.len())?;
        matvec(w, x, out);
        Ok(())
    }

    fn rope(
        &self,
        x: &mut Vec<f32>,
        n_heads: usize,
        head_dim: usize,
        pos: usize,
        theta: f32,
    ) -> Result<(), BackendError> {
        check_rope(x.len(), n_heads, head_dim)?;
        rope(x, n_heads, head_dim, pos, theta);
        Ok(())
    }

    fn silu_mul(
        &self,
        gate: &Vec<f32>,
        up: &Vec<f32>,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_same("silu_mul", &[gate.len(), up.len(), out.len()])?;
        silu_mul(gate, up, out);
        Ok(())
    }

    fn add_in_place(&self, x: &mut Vec<f32>, y: &Vec<f32>) -> Result<(), BackendError> {
        check_same("add_in_place", &[x.len(), y.len()])?;
        add_in_place(x, y);
        Ok(())
    }

    fn attention(
        &self,
        q: &Vec<f32>,
        k_cache: &Vec<f32>,
        v_cache: &Vec<f32>,
        p: &AttentionParams,
        scores: &mut Vec<f32>,
        out: &mut Vec<f32>,
    ) -> Result<(), BackendError> {
        check_attention(
            q.len(),
            k_cache.len(),
            v_cache.len(),
            p,
            scores.len(),
            out.len(),
        )?;
        attention(
            q,
            k_cache,
            v_cache,
            p.n_heads,
            p.n_kv_heads,
            p.head_dim,
            p.seq_len,
            scores,
            out,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_and_download_round_trip() {
        let b = CpuBackend;
        let buf = b.upload(&[1.0, 2.0, 3.0]).unwrap();
        let mut out = [0.0; 3];
        b.download(&buf, &mut out).unwrap();
        assert_eq!(out, [1.0, 2.0, 3.0]);
        assert_eq!(b.alloc(4).unwrap(), vec![0.0; 4]);
    }

    #[test]
    fn copy_moves_a_slice_between_buffers() {
        let b = CpuBackend;
        let src = b.upload(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let mut dst = b.alloc(5).unwrap();
        b.copy(&src, 1, &mut dst, 3, 2).unwrap();
        assert_eq!(dst, [0.0, 0.0, 0.0, 2.0, 3.0]);
    }

    #[test]
    fn operations_match_the_kernels() {
        let b = CpuBackend;
        let w = b.upload(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let x = b.upload(&[1.0, 0.0, -1.0]).unwrap();
        let mut out = b.alloc(2).unwrap();
        b.matvec(&w, &x, &mut out).unwrap();
        assert_eq!(out, [-2.0, -2.0]);

        let mut y = b.upload(&[1.0, 2.0]).unwrap();
        b.add_in_place(&mut y, &out).unwrap();
        assert_eq!(y, [-1.0, 0.0]);
    }

    #[test]
    fn a_wrong_size_is_an_error_not_a_panic() {
        let b = CpuBackend;
        let w = b.alloc(5).unwrap();
        let x = b.alloc(3).unwrap();
        let mut out = b.alloc(2).unwrap();
        assert!(matches!(
            b.matvec(&w, &x, &mut out),
            Err(BackendError::Shape { op: "matvec", .. })
        ));
        assert!(b.copy(&x, 2, &mut out, 0, 2).is_err());
    }
}
