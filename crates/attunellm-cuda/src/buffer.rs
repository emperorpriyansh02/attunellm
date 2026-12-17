//! `CudaBuffer`: `f32` values in GPU memory, freed when the buffer is dropped.

use attunellm_core::{BackendError, DeviceBuffer};

use crate::ffi::{atl_alloc, atl_free, check};

/// Owns `len` floats of device memory. It is not `Send`: the engine uses
/// the GPU from one thread.
pub struct CudaBuffer {
    ptr: *mut f32,
    len: usize,
}

impl CudaBuffer {
    /// `len` zeros on the GPU.
    pub(crate) fn alloc(len: usize) -> Result<Self, BackendError> {
        todo!("step 11: atl_alloc")
    }

    pub(crate) fn as_ptr(&self) -> *const f32 {
        todo!("step 11")
    }

    /// Needs `&mut self`, so Rust's borrow rules guarantee that a kernel's
    /// output never aliases one of its inputs.
    pub(crate) fn as_mut_ptr(&mut self) -> *mut f32 {
        todo!("step 11")
    }
}

impl DeviceBuffer for CudaBuffer {
    fn len(&self) -> usize {
        todo!("step 11")
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        todo!("step 11: atl_free")
    }
}
