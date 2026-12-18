//! `CudaBackend`: the CUDA kernels behind the core's `Backend` port.
//!
//! Each method checks sizes with the core's `check_*` functions, converts
//! them to the C `int` the kernels take, and only then crosses the C ABI.

use std::ffi::{CStr, c_char};

use attunellm_core::backend::{check_attention, check_copy, check_matvec, check_rope, check_same};
use attunellm_core::{AttentionParams, Backend, BackendError, DeviceBuffer};

use crate::buffer::CudaBuffer;
use crate::ffi::{self, check, int};

/// The current CUDA device.
pub struct CudaBackend {
    name: String,
}

impl CudaBackend {
    /// Opens the current CUDA device; an error if there is none.
    pub fn new() -> Result<Self, BackendError> {
        let mut buf = [0 as c_char; 256];
        // SAFETY: atl_device_name writes at most `buf.len()` bytes, NUL included.
        check(unsafe { ffi::atl_device_name(buf.as_mut_ptr(), buf.len()) })?;
        // SAFETY: the buffer now holds a NUL-terminated string.
        let name = unsafe { CStr::from_ptr(buf.as_ptr()) };
        Ok(Self {
            name: format!("cuda: {}", name.to_string_lossy()),
        })
    }

    /// Waits for every launched kernel to finish, and reports a failure in one.
    pub fn synchronize(&self) -> Result<(), BackendError> {
        // SAFETY: no arguments; only waits.
        check(unsafe { ffi::atl_synchronize() })
    }
}

impl Backend for CudaBackend {
    type Buffer = CudaBuffer;

    fn name(&self) -> String {
        self.name.clone()
    }

    fn alloc(&self, len: usize) -> Result<CudaBuffer, BackendError> {
        CudaBuffer::alloc(len)
    }

    fn upload(&self, data: &[f32]) -> Result<CudaBuffer, BackendError> {
        let mut buf = CudaBuffer::alloc(data.len())?;
        // SAFETY: `buf` holds data.len() floats, and `data` is a valid host slice.
        check(unsafe { ffi::atl_upload(buf.as_mut_ptr(), data.as_ptr(), data.len()) })?;
        Ok(buf)
    }

    fn download(&self, buf: &CudaBuffer, out: &mut [f32]) -> Result<(), BackendError> {
        check_same("download", &[buf.len(), out.len()])?;
        // SAFETY: both hold out.len() floats (checked above).
        check(unsafe { ffi::atl_download(out.as_mut_ptr(), buf.as_ptr(), out.len()) })
    }

    fn copy(
        &self,
        src: &CudaBuffer,
        src_at: usize,
        dst: &mut CudaBuffer,
        dst_at: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        check_copy(src.len(), src_at, dst.len(), dst_at, len)?;
        if len == 0 {
            return Ok(());
        }
        // Device addresses are only numbers to Rust, so `wrapping_add` (plain
        // address arithmetic) rather than `add`, whose rules are about Rust's
        // own allocations.
        let to = dst.as_mut_ptr().wrapping_add(dst_at);
        let from = src.as_ptr().wrapping_add(src_at);
        // SAFETY: check_copy proved both ranges lie inside their buffers.
        check(unsafe { ffi::atl_copy(to, from, len) })
    }

    fn rms_norm(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        eps: f32,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        check_same("rms_norm", &[x.len(), weight.len(), out.len()])?;
        let n = int("rms_norm", x.len())?;
        // SAFETY: the three buffers hold `n` floats each (checked above).
        check(unsafe { ffi::atl_rms_norm(x.as_ptr(), weight.as_ptr(), eps, out.as_mut_ptr(), n) })
    }

    fn matvec(
        &self,
        w: &CudaBuffer,
        x: &CudaBuffer,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        check_matvec(w.len(), x.len(), out.len())?;
        let (rows, cols) = (int("matvec", out.len())?, int("matvec", x.len())?);
        // SAFETY: `w` holds rows × cols floats, `x` cols and `out` rows (checked above).
        check(unsafe { ffi::atl_matvec(w.as_ptr(), x.as_ptr(), out.as_mut_ptr(), rows, cols) })
    }

    fn rope(
        &self,
        x: &mut CudaBuffer,
        n_heads: usize,
        head_dim: usize,
        pos: usize,
        theta: f32,
    ) -> Result<(), BackendError> {
        check_rope(x.len(), n_heads, head_dim)?;
        let (heads, dim, pos) = (
            int("rope", n_heads)?,
            int("rope", head_dim)?,
            int("rope", pos)?,
        );
        // SAFETY: `x` holds n_heads × head_dim floats (checked above).
        check(unsafe { ffi::atl_rope(x.as_mut_ptr(), heads, dim, pos, theta) })
    }

    fn silu_mul(
        &self,
        gate: &CudaBuffer,
        up: &CudaBuffer,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        check_same("silu_mul", &[gate.len(), up.len(), out.len()])?;
        let n = int("silu_mul", out.len())?;
        // SAFETY: the three buffers hold `n` floats each (checked above).
        check(unsafe { ffi::atl_silu_mul(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n) })
    }

    fn add_in_place(&self, x: &mut CudaBuffer, y: &CudaBuffer) -> Result<(), BackendError> {
        check_same("add_in_place", &[x.len(), y.len()])?;
        let n = int("add_in_place", x.len())?;
        // SAFETY: both buffers hold `n` floats (checked above).
        check(unsafe { ffi::atl_add_in_place(x.as_mut_ptr(), y.as_ptr(), n) })
    }

    fn attention(
        &self,
        q: &CudaBuffer,
        k_cache: &CudaBuffer,
        v_cache: &CudaBuffer,
        p: &AttentionParams,
        scores: &mut CudaBuffer,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        check_attention(
            q.len(),
            k_cache.len(),
            v_cache.len(),
            p,
            scores.len(),
            out.len(),
        )?;
        let op = "attention";
        let (heads, kv_heads) = (int(op, p.n_heads)?, int(op, p.n_kv_heads)?);
        let (dim, seq) = (int(op, p.head_dim)?, int(op, p.seq_len)?);
        // SAFETY: check_attention proved every buffer is large enough for
        // this shape, and that the heads group evenly.
        check(unsafe {
            ffi::atl_attention(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                scores.as_mut_ptr(),
                out.as_mut_ptr(),
                heads,
                kv_heads,
                dim,
                seq,
            )
        })
    }
}
