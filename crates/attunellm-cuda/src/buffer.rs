//! Device memory: `CudaBuffer` for values stored as `f32` or `f16`, or a
//! quantized matrix's codes, scales and zeros, and `CudaIndices` for `u32`
//! indices, each freed when dropped.

use std::ffi::c_void;

use attunellm_core::{
    BackendError, DeviceBuffer, DeviceIndices, Dtype, NumberFormat, QuantCode, QuantMatrix,
};

use crate::ffi::{
    atl_alloc_bytes, atl_alloc_indices, atl_free, atl_free_indices, atl_upload_bytes, check,
};
use crate::packed::{PackedLayout, pack};

/// Where a quantized matrix's parts sit in its buffer: the codes first,
/// then the scales (f16, or f32 for fp8) and the zeros, each from a 16-byte
/// boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QuantLayout {
    pub code: QuantCode,
    pub cols: usize,
    pub group: usize,
    pub block_rows: usize,
    pub scales_at: usize,
    pub zeros_at: Option<usize>,
}

/// How a quantized buffer holds its matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Quant {
    /// Row-major, as the checkpoint has it: any shape and format.
    Flat(QuantLayout),
    /// In the tensor cores' order (packed.rs).
    Packed(PackedLayout),
}

/// How a buffer holds a mixture's experts: one after another, then a table
/// of their addresses, which the kernels find them by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpertStack {
    pub count: usize,
    /// Bytes from one expert to the next.
    pub stride: usize,
    pub table_at: usize,
}

/// Owns `len` values of device memory, stored as `dtype` (`I8`: a quantized
/// matrix, as `quant` lays it out). It is not `Send`: the engine uses the
/// GPU from one thread.
pub struct CudaBuffer {
    ptr: *mut c_void,
    len: usize,
    dtype: Dtype,
    bytes: usize,
    quant: Option<Quant>,
    experts: Option<ExpertStack>,
}

impl CudaBuffer {
    /// `len` zeros on the GPU, stored as `dtype` (`f32` or `f16`: a
    /// quantized buffer is made from its matrix, by `upload_quant`).
    pub(crate) fn alloc(len: usize, dtype: Dtype) -> Result<Self, BackendError> {
        if dtype == Dtype::I8 {
            return Err(BackendError::Shape {
                op: "alloc",
                detail: "an int8 buffer is made from values, not zeros".to_string(),
            });
        }
        let bytes = len
            .checked_mul(dtype.bytes())
            .ok_or_else(|| BackendError::Shape {
                op: "alloc",
                detail: format!("{len} values overflow"),
            })?;
        Self::alloc_bytes(len, dtype, bytes, None)
    }

    fn alloc_bytes(
        len: usize,
        dtype: Dtype,
        bytes: usize,
        quant: Option<Quant>,
    ) -> Result<Self, BackendError> {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: atl_alloc_bytes writes one device pointer through `&mut ptr`.
        check(unsafe { atl_alloc_bytes(&mut ptr, bytes) })?;
        Ok(Self {
            ptr,
            len,
            dtype,
            bytes,
            quant,
            experts: None,
        })
    }

    /// Room for `count` experts, each of `one`'s length, stored as `dtype`
    /// in `stride` bytes, with their table filled in. `one` lays each out.
    pub(crate) fn alloc_experts(
        count: usize,
        len: usize,
        dtype: Dtype,
        stride: usize,
        one: Option<Quant>,
    ) -> Result<Self, BackendError> {
        let stride = stride.next_multiple_of(16);
        let stack = ExpertStack {
            count,
            stride,
            table_at: stride * count,
        };
        let bytes = stack.table_at + count * size_of::<u64>();
        let mut buf = Self::alloc_bytes(len * count, dtype, bytes, one)?;
        buf.experts = Some(stack);
        let table: Vec<u64> = (0..count).map(|e| buf.raw_at(e * stride) as u64).collect();
        let at = buf.raw_at(stack.table_at).cast_mut();
        // SAFETY: the buffer has room for `count` addresses at `table_at`.
        check(unsafe { atl_upload_bytes(at, table.as_ptr().cast(), size_of_val(&*table)) })?;
        Ok(buf)
    }

    /// The experts the buffer holds, if it is a mixture's (`quant` then lays
    /// out one of them).
    pub(crate) fn experts(&self) -> Option<ExpertStack> {
        self.experts
    }

    /// `m` on the GPU: packed for the tensor cores if its shape and format
    /// allow, else as it is.
    pub(crate) fn upload_quant(m: &QuantMatrix) -> Result<Self, BackendError> {
        if let Some(same) = m.as_scaled() {
            return Self::upload_quant(&same);
        }
        match pack(m) {
            Some((layout, bytes)) => Self::upload_codes(m.len(), Quant::Packed(layout), &bytes),
            None => Self::upload_flat(m),
        }
    }

    fn upload_codes(len: usize, quant: Quant, bytes: &[u8]) -> Result<Self, BackendError> {
        let buf = Self::alloc_bytes(len, Dtype::I8, bytes.len(), Some(quant))?;
        // SAFETY: `buf` holds bytes.len() bytes.
        check(unsafe { atl_upload_bytes(buf.ptr, bytes.as_ptr().cast(), bytes.len()) })?;
        Ok(buf)
    }

    /// `m` as it is: codes, scales and zeros.
    pub(crate) fn upload_flat(m: &QuantMatrix) -> Result<Self, BackendError> {
        let pad = |b: &mut Vec<u8>| b.resize(b.len().div_ceil(16) * 16, 0);
        let mut bytes = Vec::with_capacity(m.codes.len() + 4 * m.scales.len() + m.zeros.len() + 48);
        match m.code {
            // Q6_K's 210-byte blocks padded to 224, so each starts on 16
            // bytes and the kernels read it with 16- and 8-byte loads.
            QuantCode::Blocks(NumberFormat::Q6_K) => {
                for block in m.codes.chunks_exact(Q6_K_BYTES) {
                    bytes.extend(block);
                    bytes.resize(bytes.len() + Q6_K_STRIDE - Q6_K_BYTES, 0);
                }
            }
            _ => bytes.extend(&m.codes),
        }
        pad(&mut bytes);
        let scales_at = bytes.len();
        if m.code == QuantCode::F8E4M3 {
            bytes.extend(m.scales.iter().flat_map(|s| s.to_le_bytes()));
        } else {
            bytes.extend(
                m.scales
                    .iter()
                    .flat_map(|&s| attunellm_core::f32_to_f16(s).to_le_bytes()),
            );
        }
        let zeros_at = if m.code.has_zeros() {
            pad(&mut bytes);
            let at = bytes.len();
            bytes.extend(&m.zeros);
            Some(at)
        } else {
            None
        };
        pad(&mut bytes);
        let layout = QuantLayout {
            code: m.code,
            cols: m.cols,
            group: m.group,
            block_rows: m.block_rows,
            scales_at,
            zeros_at,
        };
        Self::upload_codes(m.len(), Quant::Flat(layout), &bytes)
    }

    /// How a quantized buffer is laid out (`None` for `f32` and `f16`).
    pub(crate) fn quant(&self) -> Option<Quant> {
        self.quant
    }

    /// Bytes of device memory the buffer holds.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// The device address `offset` bytes in.
    pub(crate) fn raw_at(&self, offset: usize) -> *const c_void {
        debug_assert!(offset <= self.bytes);
        // SAFETY: within the allocation (offsets come from its layout).
        unsafe { self.ptr.cast::<u8>().add(offset).cast() }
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

/// Q6_K's block, as GGUF stores it and as the GPU does (matmul.cu's
/// `GgmlBlock<14>::STRIDE`).
const Q6_K_BYTES: usize = 210;
const Q6_K_STRIDE: usize = 224;
