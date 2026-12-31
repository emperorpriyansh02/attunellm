//! Device memory: `CudaBuffer` for values stored as `f32` or `f16`, or a
//! quantized matrix's codes, scales and zeros, and `CudaIndices` for `u32`
//! indices, each freed when dropped.

use std::ffi::c_void;
use std::rc::Rc;

use attunellm_core::backend::{cache_code_bytes, cache_scale_bytes, check_int8_cache};
use attunellm_core::{
    BackendError, DeviceBuffer, DeviceIndices, Dtype, NumberFormat, QuantCode, QuantMatrix,
};

use crate::ffi::{
    ExpertCache, atl_alloc_bytes, atl_alloc_host, atl_alloc_indices, atl_expert_overflow, atl_free,
    atl_free_host, atl_free_indices, atl_upload_bytes, check,
};
use crate::packed::{PackedLayout, pack, pack_f16};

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

/// How an int8 or int4 KV cache sits in its buffer: heads of `head_dim`
/// codes, then, `scales_at` bytes in, each head's scales: an f32, and for
/// int4 its groups' multipliers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CacheLayout {
    pub head_dim: usize,
    pub dtype: Dtype,
    pub scales_at: usize,
}

impl CacheLayout {
    /// Where the values from `at` on (a head's first) keep their codes and
    /// their scales, in bytes; `None` for part of a head.
    pub(crate) fn places(&self, at: usize) -> Option<[usize; 2]> {
        let scales = cache_scale_bytes(self.head_dim, self.dtype);
        at.is_multiple_of(self.head_dim).then(|| {
            [
                cache_code_bytes(at, self.dtype),
                self.scales_at + at / self.head_dim * scales,
            ]
        })
    }

    /// Bytes `len` values (whole heads) take as codes and as scales.
    pub(crate) fn sizes(&self, len: usize) -> Option<[usize; 2]> {
        let [codes, scales] = self.places(len)?;
        Some([codes, scales - self.scales_at])
    }
}

/// How a buffer holds its matrix, if not as rows of `f32` or `f16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Quant {
    /// A KV cache's keys or values.
    Cache(CacheLayout),
    /// Row-major, as the checkpoint has it: any shape and format.
    Flat(QuantLayout),
    /// In the tensor cores' order (packed.rs).
    Packed(PackedLayout),
}

/// How a buffer holds a mixture's experts: `slots` of them one after
/// another, then a table of their addresses, which the kernels find them by.
/// With fewer slots than experts, all of them are in the host's memory too
/// and what the kernels keep of the slots follows the table.
pub(crate) struct ExpertStack {
    pub count: usize,
    pub slots: usize,
    /// Bytes from one expert to the next.
    pub stride: usize,
    pub table_at: usize,
    host: Option<HostMemory>,
}

impl ExpertStack {
    /// Where the kernels' view of the slots is: each expert's slot and
    /// heat, each slot's expert and the jobs.
    fn cache_parts(&self) -> [usize; 4] {
        let (word, n) = (size_of::<u32>(), self.count);
        let from = self.table_at + 8 * n;
        [0, n, 2 * n, 2 * n + self.slots].map(|at| from + at * word)
    }
}

/// Pinned host memory, which the device reads over the bus.
struct HostMemory(*mut c_void);

impl HostMemory {
    fn alloc(bytes: usize) -> Result<Self, BackendError> {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: atl_alloc_host writes one pointer through `&mut ptr`.
        check(unsafe { atl_alloc_host(&mut ptr, bytes) }).map_err(|e| {
            BackendError::Device(format!(
                "no {:.2} GB of the host's memory for the GPU to read: {e}",
                bytes as f64 / 1e9
            ))
        })?;
        Ok(Self(ptr))
    }
}

impl Drop for HostMemory {
    fn drop(&mut self) {
        // SAFETY: the pointer came from atl_alloc_host and is freed once.
        unsafe {
            atl_free_host(self.0);
        }
    }
}

/// Device memory that several buffers lie in (`CudaBuffer::in_turns`).
struct DeviceBlock(*mut c_void);

impl Drop for DeviceBlock {
    fn drop(&mut self) {
        // SAFETY: the pointer came from atl_alloc_bytes and is freed once,
        // after the last buffer in it.
        found_whole(unsafe { atl_free(self.0.cast()) });
    }
}

/// Fails a test whose kernels wrote outside a guarded buffer, which freeing
/// it finds (`CudaBackend::guard_buffers`). Any other failure to free cannot
/// be reported from drop, and leaves nothing to undo.
fn found_whole(freed: i32) {
    if freed == OVERRUN && !std::thread::panicking() {
        panic!("a kernel wrote past the start or the end of a buffer");
    }
}

/// `ATL_OVERRUN` of attunellm.h.
const OVERRUN: i32 = 9001;

/// Owns `len` values of device memory, stored as `dtype` (`I8`: a quantized
/// matrix, as `quant` lays it out; so is `F16` when it is packed). It is not `Send`: the engine uses the
/// GPU from one thread.
pub struct CudaBuffer {
    ptr: *mut c_void,
    len: usize,
    dtype: Dtype,
    bytes: usize,
    quant: Option<Quant>,
    experts: Option<ExpertStack>,
    /// Where `ptr` points if the buffer is in the host's memory.
    host: Option<HostMemory>,
    /// The memory `ptr` points into if it is not the buffer's own.
    block: Option<Rc<DeviceBlock>>,
}

impl CudaBuffer {
    /// Zeros in f32 for each list of `parts`, the lists laid over each other
    /// in one allocation (`Backend::alloc_in_turns`).
    pub(crate) fn in_turns(parts: &[Vec<usize>]) -> Result<Vec<Vec<Self>>, BackendError> {
        const ALIGN: usize = 256; // as cudaMalloc gives it
        let bytes = |len: usize| len * Dtype::F32.bytes();
        let room = |lens: &Vec<usize>| -> usize {
            lens.iter().map(|&n| bytes(n).next_multiple_of(ALIGN)).sum()
        };
        let whole = parts.iter().map(room).max().unwrap_or(0);
        let mut ptr = std::ptr::null_mut();
        // SAFETY: atl_alloc_bytes writes one device pointer through `&mut ptr`.
        check(unsafe { atl_alloc_bytes(&mut ptr, whole) })?;
        let block = Rc::new(DeviceBlock(ptr));
        let of = |lens: &Vec<usize>| {
            let mut at = 0;
            let place = |&len: &usize| {
                let from = at;
                at += bytes(len).next_multiple_of(ALIGN);
                Self {
                    // SAFETY: `from` and the buffer after it are within `whole`.
                    ptr: unsafe { ptr.cast::<u8>().add(from).cast() },
                    len,
                    dtype: Dtype::F32,
                    bytes: bytes(len),
                    quant: None,
                    experts: None,
                    host: None,
                    block: Some(block.clone()),
                }
            };
            lens.iter().map(place).collect()
        };
        Ok(parts.iter().map(of).collect())
    }

    /// `len` zeros on the GPU, stored as `dtype` (`f32` or `f16`: a
    /// quantized buffer is made from its matrix, by `upload_quant`).
    pub(crate) fn alloc(len: usize, dtype: Dtype) -> Result<Self, BackendError> {
        if dtype.has_codes() {
            return Err(BackendError::Shape {
                op: "alloc",
                detail: format!("an {} buffer is made from values, not zeros", dtype.name()),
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

    /// A KV cache of `heads` heads of `head_dim` zeros; in the host's memory
    /// (`host`), of whatever is there.
    pub(crate) fn alloc_cache(
        heads: usize,
        head_dim: usize,
        dtype: Dtype,
        host: bool,
    ) -> Result<Self, BackendError> {
        let len = heads * head_dim;
        let (bytes, quant) = if dtype.has_codes() {
            check_int8_cache("alloc_cache", head_dim)?;
            let scales_at = cache_code_bytes(len, dtype).next_multiple_of(16);
            let layout = CacheLayout {
                head_dim,
                dtype,
                scales_at,
            };
            let bytes = scales_at + heads * cache_scale_bytes(head_dim, dtype);
            (bytes, Some(Quant::Cache(layout)))
        } else {
            (len * dtype.bytes(), None)
        };
        if !host {
            return Self::alloc_bytes(len, dtype, bytes, quant);
        }
        let host = HostMemory::alloc(bytes)?;
        Ok(Self {
            ptr: host.0,
            len,
            dtype,
            bytes,
            quant,
            experts: None,
            host: Some(host),
            block: None,
        })
    }

    /// `data` as f16 in the host's memory, for kernels to read over the bus.
    pub(crate) fn upload_host_f16(data: &[f32]) -> Result<Self, BackendError> {
        let bytes = 2 * data.len();
        let host = HostMemory::alloc(bytes)?;
        // SAFETY: the memory is `bytes` long, aligned to a page, and this
        // buffer's alone.
        let halves = unsafe {
            std::slice::from_raw_parts_mut(host.0.cast::<std::mem::MaybeUninit<u16>>(), data.len())
        };
        for (h, &v) in halves.iter_mut().zip(data) {
            h.write(attunellm_core::f32_to_f16(v));
        }
        Ok(Self {
            ptr: host.0,
            len: data.len(),
            dtype: Dtype::F16,
            bytes,
            quant: None,
            experts: None,
            host: Some(host),
            block: None,
        })
    }

    pub(crate) fn on_host(&self) -> bool {
        self.host.is_some()
    }

    /// The layout of an int8 or int4 KV cache, if the buffer is one.
    pub(crate) fn cache(&self) -> Option<CacheLayout> {
        match self.quant {
            Some(Quant::Cache(layout)) => Some(layout),
            _ => None,
        }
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
            host: None,
            block: None,
        })
    }

    /// Room for `count` experts of `len` values, stored as `dtype` in
    /// `stride` bytes and laid out as `one`, `slots` of them on the device:
    /// the first, until the kernels bring others. Each is to be written
    /// where `expert_at` says.
    pub(crate) fn alloc_experts(
        (count, slots): (usize, usize),
        len: usize,
        dtype: Dtype,
        stride: usize,
        one: Option<Quant>,
    ) -> Result<Self, BackendError> {
        let stride = stride.next_multiple_of(16);
        let slots = slots.clamp(1, count);
        let host = (slots < count).then(|| HostMemory::alloc(stride * count));
        let stack = ExpertStack {
            count,
            slots,
            stride,
            table_at: stride * slots,
            host: host.transpose()?,
        };
        // The table (8 bytes an expert), then the parts `cache_parts` places.
        let word = size_of::<u32>();
        let bytes = stack.table_at + count * 8 + (3 * count + slots) * word;
        let mut buf = Self::alloc_bytes(len * count, dtype, bytes, one)?;
        // An expert without a slot is given an address before it is used.
        let table: Vec<u64> = (0..count)
            .map(|e| buf.raw_at(e.min(slots - 1) * stride) as u64)
            .collect();
        let slot_of: Vec<i32> = (0..count as i32)
            .map(|e| if (e as usize) < slots { e } else { -1 })
            .collect();
        let [slot_of_at, _, expert_in_at, ..] = stack.cache_parts();
        // SAFETY: the buffer has room for `count` addresses at `table_at`,
        // `count` numbers at `slot_of_at` and `slots` at `expert_in_at`,
        // whose first values are the same.
        unsafe {
            let up = |at: usize, from: *const c_void, bytes: usize| {
                check(atl_upload_bytes(buf.raw_at(at).cast_mut(), from, bytes))
            };
            up(stack.table_at, table.as_ptr().cast(), count * 8)?;
            up(slot_of_at, slot_of.as_ptr().cast(), count * word)?;
            up(expert_in_at, slot_of.as_ptr().cast(), slots * word)?;
            check(atl_expert_overflow((count - slots) * stride))?;
        }
        buf.experts = Some(stack);
        Ok(buf)
    }

    /// Where expert `e` is written when the experts are uploaded: its place
    /// in the host's memory and its slot, each if it has one.
    pub(crate) fn expert_at(&self, e: usize) -> [Option<*mut c_void>; 2] {
        let Some(stack) = &self.experts else {
            return [None, None];
        };
        debug_assert!(e < stack.count);
        let host = stack.host.as_ref();
        // SAFETY: the host memory holds `count` experts, `stride` apart.
        let host = host.map(|h| unsafe { h.0.cast::<u8>().add(e * stack.stride).cast() });
        let slot = (e < stack.slots).then(|| self.raw_at(e * stack.stride).cast_mut());
        [host, slot]
    }

    /// The kernels' view of experts that are not all on the device.
    pub(crate) fn expert_cache(&self) -> Option<ExpertCache> {
        let stack = self.experts.as_ref()?;
        let host = stack.host.as_ref()?.0.cast_const();
        let [slot_of, heat, expert_in, jobs] =
            stack.cache_parts().map(|at| self.raw_at(at).cast_mut());
        Some(ExpertCache {
            host,
            slots: self.raw_at(0).cast_mut(),
            stride: stack.stride,
            table: self.raw_at(stack.table_at).cast_mut(),
            slot_of,
            heat,
            expert_in,
            jobs,
            count: stack.count as i32,
            n_slots: stack.slots as i32,
        })
    }

    /// The experts the buffer holds, if it is a mixture's (`quant` then lays
    /// out one of them).
    pub(crate) fn experts(&self) -> Option<&ExpertStack> {
        self.experts.as_ref()
    }

    /// `m` on the GPU: packed for the tensor cores if its shape and format
    /// allow, else as it is if `flat` says there are kernels for its code.
    pub(crate) fn upload_quant(
        m: &QuantMatrix,
        flat: impl Fn(QuantCode) -> bool,
    ) -> Result<Option<Self>, BackendError> {
        if let Some(same) = m.as_scaled() {
            return Self::upload_quant(&same, flat);
        }
        match pack(m) {
            Some((layout, bytes)) => {
                Self::upload_laid_out(m.len(), Dtype::I8, Quant::Packed(layout), &bytes).map(Some)
            }
            None if flat(m.code) => Self::upload_flat(m).map(Some),
            None => Ok(None),
        }
    }

    /// Rows of `cols` values as f16, packed for the tensor cores; `None` if
    /// the shape does not allow it.
    pub(crate) fn upload_packed_f16(
        data: &[f32],
        cols: usize,
    ) -> Result<Option<Self>, BackendError> {
        pack_f16(data, cols)
            .map(|(layout, halves)| {
                Self::upload_laid_out(data.len(), Dtype::F16, Quant::Packed(layout), &halves)
            })
            .transpose()
    }

    /// `parts`, plain numbers, as they are.
    fn upload_laid_out<T: Copy>(
        len: usize,
        dtype: Dtype,
        quant: Quant,
        parts: &[T],
    ) -> Result<Self, BackendError> {
        let bytes = size_of_val(parts);
        let buf = Self::alloc_bytes(len, dtype, bytes, Some(quant))?;
        // SAFETY: `buf` holds `bytes` bytes, and so does `parts`.
        check(unsafe { atl_upload_bytes(buf.ptr, parts.as_ptr().cast(), bytes) })?;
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
        if m.code.floats() {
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
        Self::upload_laid_out(m.len(), Dtype::I8, Quant::Flat(layout), &bytes)
    }

    /// How the buffer is laid out (`None` for rows of `f32` or `f16`).
    pub(crate) fn quant(&self) -> Option<Quant> {
        self.quant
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
    /// output never aliases one of its inputs (of `in_turns`' buffers, one of
    /// the same part).
    pub(crate) fn as_mut_ptr(&mut self) -> *mut f32 {
        debug_assert_eq!(self.dtype, Dtype::F32);
        self.ptr.cast()
    }

    /// Holds values of `dtype` from now on, if it has room for as many.
    pub(crate) fn store_as(&mut self, dtype: Dtype) -> Result<(), BackendError> {
        if self.dtype == dtype {
            return Ok(());
        }
        let plain = |d| matches!(d, Dtype::F32 | Dtype::F16);
        if !plain(self.dtype) || !plain(dtype) || self.len * dtype.bytes() > self.bytes {
            return Err(BackendError::Shape {
                op: "store_as",
                detail: format!(
                    "{} {} values in {} bytes as {}",
                    self.len,
                    self.dtype.name(),
                    self.bytes,
                    dtype.name()
                ),
            });
        }
        self.dtype = dtype;
        Ok(())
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

    fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.on_host() || self.block.is_some() {
            return; // `host` or the block frees it
        }
        // SAFETY: `ptr` came from atl_alloc_bytes and is freed exactly once, here.
        found_whole(unsafe { atl_free(self.ptr.cast()) });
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
        found_whole(unsafe { atl_free_indices(self.ptr) });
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaBackend;

    #[test]
    #[ignore = "needs a CUDA GPU"]
    fn a_write_past_a_guarded_buffer_fails_when_it_is_freed() {
        let g = CudaBackend::new().unwrap();
        g.guard_buffers(true).unwrap();
        for past in [0usize, 1] {
            let mut b = CudaBuffer::alloc(100, Dtype::F32).unwrap();
            let values = vec![1.0f32; 100 + past];
            // SAFETY: the guard after the buffer has room for one more.
            check(unsafe { crate::ffi::atl_upload(b.as_mut_ptr(), values.as_ptr(), values.len()) })
                .unwrap();
            let freed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b)));
            assert_eq!(freed.is_err(), past > 0, "{past} past the end");
        }
        g.guard_buffers(false).unwrap();
    }
}
