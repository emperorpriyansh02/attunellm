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
        let mut ptr = std::ptr::null_mut();
        // SAFETY: atl_alloc writes one device pointer through `&mut ptr`.
        check(unsafe { atl_alloc(&mut ptr, len) })?;
        Ok(Self { ptr, len })
    }

    pub(crate) fn as_ptr(&self) -> *const f32 {
        self.ptr
    }

    /// Needs `&mut self`, so Rust's borrow rules guarantee that a kernel's
    /// output never aliases one of its inputs.
    pub(crate) fn as_mut_ptr(&mut self) -> *mut f32 {
        self.ptr
    }
}

impl DeviceBuffer for CudaBuffer {
    fn len(&self) -> usize {
        self.len
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from atl_alloc and is freed exactly once, here.
        // A failure cannot be reported from drop, and leaves nothing to undo.
        unsafe {
            atl_free(self.ptr);
        }
    }
}
