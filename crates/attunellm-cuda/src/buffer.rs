//! Device memory: `CudaBuffer` for values stored as `f32` or `f16`, and
//! `CudaIndices` for `u32` indices, each freed when dropped.

use std::ffi::c_void;

use attunellm_core::{BackendError, DeviceBuffer, DeviceIndices, Dtype};

use crate::ffi::{atl_alloc_bytes, atl_alloc_indices, atl_free, atl_free_indices, check};

/// Owns `len` values of device memory, stored as `dtype`. It is not `Send`:
/// the engine uses the GPU from one thread.
pub struct CudaBuffer {
    ptr: *mut c_void,
    len: usize,
    dtype: Dtype,
}

impl CudaBuffer {
    /// `len` zeros on the GPU, stored as `dtype`.
    pub(crate) fn alloc(len: usize, dtype: Dtype) -> Result<Self, BackendError> {
        let bytes = len
            .checked_mul(dtype.bytes())
            .ok_or_else(|| BackendError::Shape {
                op: "alloc",
                detail: format!("{len} values overflow"),
            })?;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: atl_alloc_bytes writes one device pointer through `&mut ptr`.
        check(unsafe { atl_alloc_bytes(&mut ptr, bytes) })?;
        Ok(Self { ptr, len, dtype })
    }

    /// The device address of an `f32` buffer, for kernels that read floats.
    /// Callers check `dtype()` first (`CudaBackend` does, in every operation).
    pub(crate) fn as_ptr(&self) -> *const f32 {
        debug_assert_eq!(self.dtype, Dtype::F32);
        self.ptr.cast()
    }

    /// Needs `&mut self`, so Rust's borrow rules guarantee that a kernel's
    /// output never aliases one of its inputs.
    pub(crate) fn as_mut_ptr(&mut self) -> *mut f32 {
        debug_assert_eq!(self.dtype, Dtype::F32);
        self.ptr.cast()
    }

    /// The device address whatever the storage type, for kernels told the type.
    pub(crate) fn raw(&self) -> *const c_void {
        self.ptr
    }

    pub(crate) fn raw_mut(&mut self) -> *mut c_void {
        self.ptr
    }
}

impl DeviceBuffer for CudaBuffer {
    fn len(&self) -> usize {
        self.len
    }

    fn dtype(&self) -> Dtype {
        self.dtype
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from atl_alloc_bytes and is freed exactly once, here.
        // A failure cannot be reported from drop, and leaves nothing to undo.
        unsafe {
            atl_free(self.ptr.cast());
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

/// A recorded CUDA graph, ready to launch; destroyed when dropped.
pub struct CudaGraph {
    exec: *mut c_void,
}

impl CudaGraph {
    pub(crate) fn new(exec: *mut c_void) -> Self {
        Self { exec }
    }

    pub(crate) fn exec(&self) -> *mut c_void {
        self.exec
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        // SAFETY: `exec` came from atl_graph_end and is destroyed exactly once, here.
        unsafe {
            crate::ffi::atl_graph_free(self.exec);
        }
    }
}
