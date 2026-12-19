//! `CudaBackend`: the CUDA kernels behind the core's `Backend` port.
//!
//! Each method checks sizes and index limits with the core's `check_*`
//! functions, converts them to the C `int` the kernels take, and only then
//! crosses the C ABI.

use std::ffi::{CStr, c_char};

use attunellm_core::backend::{
    check_argmax, check_copy, check_gather, check_indices, check_matmul, check_paged_attention,
    check_rope, check_rows, check_write_kv,
};
use attunellm_core::{
    AttentionKernel, Backend, BackendError, DeviceBuffer, DeviceIndices, PagedAttention,
};

use crate::buffer::{CudaBuffer, CudaIndices};
use crate::ffi::{self, check, int};

/// The current CUDA device.
pub struct CudaBackend {
    name: String,
}

impl CudaBackend {
    /// Opens the current CUDA device and cuBLAS; an error if there is no GPU.
    pub fn new() -> Result<Self, BackendError> {
        let mut buf = [0 as c_char; 256];
        // SAFETY: atl_device_name writes at most `buf.len()` bytes, NUL included.
        check(unsafe { ffi::atl_device_name(buf.as_mut_ptr(), buf.len()) })?;
        // SAFETY: the buffer now holds a NUL-terminated string.
        let name = unsafe { CStr::from_ptr(buf.as_ptr()) };
        // SAFETY: no arguments; creates the cuBLAS handle once.
        check(unsafe { ffi::atl_init() })?;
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
    type Indices = CudaIndices;

    fn name(&self) -> String {
        self.name.clone()
    }

    fn attention_kernels(&self) -> Vec<AttentionKernel> {
        AttentionKernel::ALL.to_vec()
    }

    fn alloc(&self, len: usize) -> Result<CudaBuffer, BackendError> {
        CudaBuffer::alloc(len)
    }

    fn alloc_indices(&self, capacity: usize) -> Result<CudaIndices, BackendError> {
        CudaIndices::alloc(capacity)
    }

    fn upload(&self, data: &[f32]) -> Result<CudaBuffer, BackendError> {
        let mut buf = CudaBuffer::alloc(data.len())?;
        // SAFETY: `buf` holds data.len() floats, and `data` is a valid host slice.
        check(unsafe { ffi::atl_upload(buf.as_mut_ptr(), data.as_ptr(), data.len()) })?;
        Ok(buf)
    }

    fn download(&self, buf: &CudaBuffer, out: &mut [f32]) -> Result<(), BackendError> {
        check_rows("download", 1, out.len(), &[buf.len()])?;
        // SAFETY: `buf` holds at least out.len() floats (checked above).
        check(unsafe { ffi::atl_download(out.as_mut_ptr(), buf.as_ptr(), out.len()) })
    }

    fn write_indices(
        &self,
        src: &[u32],
        limit: u32,
        dst: &mut CudaIndices,
    ) -> Result<(), BackendError> {
        check_indices(src, limit, dst.capacity())?;
        if !src.is_empty() {
            // SAFETY: `dst` has room for src.len() indices (checked above).
            check(unsafe { ffi::atl_upload_indices(dst.as_mut_ptr(), src.as_ptr(), src.len()) })?;
        }
        dst.set_in_use(src.len(), limit);
        Ok(())
    }

    fn read_indices(&self, src: &CudaIndices, out: &mut [u32]) -> Result<(), BackendError> {
        check_rows("read_indices", 1, out.len(), &[src.count()])?;
        if out.is_empty() {
            return Ok(());
        }
        // SAFETY: `src` holds at least out.len() indices in use (checked above).
        check(unsafe { ffi::atl_download_indices(out.as_mut_ptr(), src.as_ptr(), out.len()) })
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

    fn gather_rows(
        &self,
        table: &CudaBuffer,
        row_len: usize,
        ids: &CudaIndices,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        check_gather(table.len(), row_len, ids.count(), ids.limit(), out.len())?;
        let op = "gather_rows";
        let (len, rows) = (int(op, row_len)?, int(op, ids.count())?);
        int(op, ids.count() * row_len)?; // the kernel's value count fits an int
        // SAFETY: every id is below the table's row count and `out` holds one
        // row per id (checked above).
        check(unsafe {
            ffi::atl_gather_rows(table.as_ptr(), len, ids.as_ptr(), rows, out.as_mut_ptr())
        })
    }

    fn rms_norm(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        eps: f32,
        rows: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        check_rows("rms_norm", rows, weight.len(), &[x.len(), out.len()])?;
        let (n, rows) = (int("rms_norm", weight.len())?, int("rms_norm", rows)?);
        // SAFETY: `x` and `out` hold `rows` rows of `n` floats (checked above).
        check(unsafe {
            ffi::atl_rms_norm(x.as_ptr(), weight.as_ptr(), eps, out.as_mut_ptr(), n, rows)
        })
    }

    fn matmul(
        &self,
        w: &CudaBuffer,
        x: &CudaBuffer,
        rows: usize,
        cols: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let outs = check_matmul(w.len(), x.len(), out.len(), rows, cols)?;
        let op = "matmul";
        let (r, c, o) = (int(op, rows)?, int(op, cols)?, int(op, outs)?);
        // SAFETY: `w` holds outs × cols floats, `x` rows × cols and `out`
        // rows × outs (checked above).
        check(unsafe { ffi::atl_matmul(w.as_ptr(), x.as_ptr(), out.as_mut_ptr(), r, c, o) })
    }

    fn rope(
        &self,
        x: &mut CudaBuffer,
        n_heads: usize,
        head_dim: usize,
        positions: &CudaIndices,
        theta: f32,
    ) -> Result<(), BackendError> {
        let rows = positions.count();
        check_rope(x.len(), n_heads, head_dim, rows)?;
        let op = "rope";
        int(op, rows * n_heads * head_dim)?; // the kernel's thread count fits an int
        let (heads, dim, r) = (int(op, n_heads)?, int(op, head_dim)?, int(op, rows)?);
        // SAFETY: `x` holds one row of n_heads × head_dim floats per position (checked above).
        check(unsafe { ffi::atl_rope(x.as_mut_ptr(), heads, dim, positions.as_ptr(), r, theta) })
    }

    fn silu_mul(
        &self,
        gate: &CudaBuffer,
        up: &CudaBuffer,
        n: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        check_rows("silu_mul", 1, n, &[gate.len(), up.len(), out.len()])?;
        let n = int("silu_mul", n)?;
        // SAFETY: the three buffers hold at least `n` floats each (checked above).
        check(unsafe { ffi::atl_silu_mul(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n) })
    }

    fn add_in_place(
        &self,
        x: &mut CudaBuffer,
        y: &CudaBuffer,
        n: usize,
    ) -> Result<(), BackendError> {
        check_rows("add_in_place", 1, n, &[x.len(), y.len()])?;
        let n = int("add_in_place", n)?;
        // SAFETY: both buffers hold at least `n` floats (checked above).
        check(unsafe { ffi::atl_add_in_place(x.as_mut_ptr(), y.as_ptr(), n) })
    }

    fn write_kv(
        &self,
        k: &CudaBuffer,
        v: &CudaBuffer,
        kv_dim: usize,
        slots: &CudaIndices,
        k_cache: &mut CudaBuffer,
        v_cache: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let rows = slots.count();
        check_write_kv(
            k.len(),
            v.len(),
            kv_dim,
            rows,
            slots.limit(),
            k_cache.len(),
            v_cache.len(),
        )?;
        let op = "write_kv";
        int(op, rows * kv_dim)?; // the kernel's thread count fits an int
        let (dim, r) = (int(op, kv_dim)?, int(op, rows)?);
        // SAFETY: `k` and `v` hold one row per slot, and every slot is below
        // the caches' slot count (checked above).
        check(unsafe {
            ffi::atl_write_kv(
                k.as_ptr(),
                v.as_ptr(),
                dim,
                slots.as_ptr(),
                r,
                k_cache.as_mut_ptr(),
                v_cache.as_mut_ptr(),
            )
        })
    }

    fn paged_attention(
        &self,
        q: &CudaBuffer,
        k_cache: &CudaBuffer,
        v_cache: &CudaBuffer,
        p: &PagedAttention,
        page_table: &CudaIndices,
        seq_lens: &CudaIndices,
        tiles: &CudaIndices,
        scores: &mut CudaBuffer,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let batch = seq_lens.count();
        check_paged_attention(
            q.len(),
            k_cache.len(),
            v_cache.len(),
            p,
            page_table.count(),
            page_table.limit(),
            batch,
            seq_lens.limit(),
            tiles.count(),
            tiles.limit(),
            scores.len(),
            out.len(),
        )?;
        let op = "paged_attention";
        let (heads, kv_heads) = (int(op, p.n_heads)?, int(op, p.n_kv_heads)?);
        let (dim, page_size) = (int(op, p.head_dim)?, int(op, p.page_size)?);
        let (max_pages, b) = (int(op, p.max_pages)?, int(op, batch)?);
        let kernel = match p.kernel {
            AttentionKernel::Reference => 0,
            AttentionKernel::Grouped => 1,
            AttentionKernel::SplitKv => 2,
            AttentionKernel::Tiled => 3,
        };
        let (splits, tile_rows) = (int(op, p.splits())?, int(op, p.tile_rows())?);
        let n_tiles = int(op, tiles.count() / 2)?;
        // SAFETY: check_paged_attention proved every buffer is large enough
        // for this shape and kernel (including the split-KV scratch), every
        // page id names a page inside both caches, no sequence is longer than
        // its row of the page table, the heads group evenly, and the kernel
        // supports the shape. The tiled kernel clamps every tile to the rows
        // and to `tile_rows`, so tile values cannot reach past a buffer.
        check(unsafe {
            ffi::atl_paged_attention(
                q.as_ptr(),
                k_cache.as_ptr(),
                v_cache.as_ptr(),
                page_table.as_ptr(),
                seq_lens.as_ptr(),
                tiles.as_ptr(),
                scores.as_mut_ptr(),
                out.as_mut_ptr(),
                heads,
                kv_heads,
                dim,
                page_size,
                max_pages,
                b,
                kernel,
                splits,
                n_tiles,
                tile_rows,
            )
        })
    }

    fn argmax_rows(
        &self,
        logits: &CudaBuffer,
        vocab: usize,
        rows: usize,
        out: &mut CudaIndices,
    ) -> Result<(), BackendError> {
        let limit = check_argmax(logits.len(), vocab, rows, out.capacity())?;
        let op = "argmax_rows";
        let (v, r) = (int(op, vocab)?, int(op, rows)?);
        // SAFETY: `logits` holds `rows` rows of `vocab` and `out` has room for
        // `rows` indices (checked above).
        check(unsafe { ffi::atl_argmax_rows(logits.as_ptr(), v, r, out.as_mut_ptr()) })?;
        // Each result is an index into a row, so below `vocab`.
        out.set_in_use(rows, limit);
        Ok(())
    }
}
