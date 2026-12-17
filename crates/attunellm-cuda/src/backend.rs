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
        todo!("step 12: read the device name")
    }

    /// Waits for every launched kernel to finish, and reports a failure in one.
    pub fn synchronize(&self) -> Result<(), BackendError> {
        todo!("step 12")
    }
}

impl Backend for CudaBackend {
    type Buffer = CudaBuffer;

    fn name(&self) -> String {
        todo!("step 12")
    }

    fn alloc(&self, len: usize) -> Result<CudaBuffer, BackendError> {
        todo!("step 12")
    }

    fn upload(&self, data: &[f32]) -> Result<CudaBuffer, BackendError> {
        todo!("step 12")
    }

    fn download(&self, buf: &CudaBuffer, out: &mut [f32]) -> Result<(), BackendError> {
        todo!("step 12")
    }

    fn copy(
        &self,
        src: &CudaBuffer,
        src_at: usize,
        dst: &mut CudaBuffer,
        dst_at: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        todo!("step 12")
    }

    fn rms_norm(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        eps: f32,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        todo!("step 12")
    }

    fn matvec(
        &self,
        w: &CudaBuffer,
        x: &CudaBuffer,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        todo!("step 12")
    }

    fn rope(
        &self,
        x: &mut CudaBuffer,
        n_heads: usize,
        head_dim: usize,
        pos: usize,
        theta: f32,
    ) -> Result<(), BackendError> {
        todo!("step 12")
    }

    fn silu_mul(
        &self,
        gate: &CudaBuffer,
        up: &CudaBuffer,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        todo!("step 12")
    }

    fn add_in_place(&self, x: &mut CudaBuffer, y: &CudaBuffer) -> Result<(), BackendError> {
        todo!("step 12")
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
        todo!("step 12")
    }
}
