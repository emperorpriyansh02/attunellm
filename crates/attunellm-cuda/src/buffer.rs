//! Device memory: `CudaBuffer` for `f32` values and `CudaIndices` for `u32`
//! indices, each freed when dropped.

use attunellm_core::{BackendError, DeviceBuffer, DeviceIndices};

use crate::ffi::{atl_alloc, atl_alloc_indices, atl_free, atl_free_indices, check};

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

/// Owns room for `capacity` indices in device memory. The first `count` are
/// in use, and each is below `limit`: `CudaBackend::write_indices` checks
/// that on the host before it copies them over, so a kernel never reads an
/// index that points outside its buffer.
pub struct CudaIndices {
    ptr: *mut u32,
    capacity: usize,
    count: usize,
    limit: u32,
}

impl CudaIndices {
    /// `capacity` zeros on the GPU, none in use.
    pub(crate) fn alloc(capacity: usize) -> Result<Self, BackendError> {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: atl_alloc_indices writes one device pointer through `&mut ptr`.
        check(unsafe { atl_alloc_indices(&mut ptr, capacity) })?;
        Ok(Self {
            ptr,
            capacity,
            count: 0,
            limit: 0,
        })
    }

    pub(crate) fn as_ptr(&self) -> *const u32 {
        self.ptr
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut u32 {
        self.ptr
    }

    /// Records what the values just written are. Only `write_indices` and
    /// `argmax_rows` call it, after checking or producing those values.
    pub(crate) fn set_in_use(&mut self, count: usize, limit: u32) {
        self.count = count;
        self.limit = limit;
    }
}

impl DeviceIndices for CudaIndices {
    fn capacity(&self) -> usize {
        self.capacity
    }

    fn count(&self) -> usize {
        self.count
    }

    fn limit(&self) -> u32 {
        self.limit
    }
}

impl Drop for CudaIndices {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from atl_alloc_indices and is freed exactly once, here.
        unsafe {
            atl_free_indices(self.ptr);
        }
    }
}
