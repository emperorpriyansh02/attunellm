//! `CudaBackend`: the CUDA kernels behind the core's `Backend` port.
//!
//! Each method checks sizes and index limits with the core's `check_*`
//! functions, converts them to the C `int` the kernels take, and only then
//! crosses the C ABI.

use std::cell::RefCell;
use std::ffi::{CStr, c_char};
use std::path::Path;
use std::rc::Rc;

use attunellm_core::backend::{
    check_argmax, check_bias_add, check_bounds, check_channel_norm, check_conv1d, check_copy,
    check_copy_within, check_cumulative_norm, check_delta_rule, check_depthwise_conv1d,
    check_depthwise_conv2d, check_gated_rms_norm, check_gather, check_grouped_conv1d, check_im2col,
    check_im2col_2d, check_indices, check_layer_norm, check_lstm_cell, check_matmul,
    check_matmul_part, check_mix_table, check_paged_attention, check_rank, check_rel_pos_attention,
    check_rg_lru, check_rope, check_rope_by, check_rope_write_kv, check_rows, check_scatter,
    check_sigmoid_mul, check_soften, check_swiglu, check_write_kv, int4_is_a_cache,
};
use attunellm_core::blocks::{check_index_sizes, check_pick_blocks};
use attunellm_core::latent::{check_matmul_heads, check_norm_latents};
use attunellm_core::moe::{check_combine, check_matmul_experts, check_route, check_upload_experts};
use attunellm_core::streams::{
    check_add_streams, check_causal_conv1d, check_gate_streams, check_mix_streams,
    check_stream_norm, check_stream_rank,
};
use attunellm_core::{
    Activation, AttentionKernel, Backend, BackendError, BlockIndex, CausalConv, Conv1d, Conv2d,
    DeltaNet, DeviceBuffer, DeviceIndices, Dtype, ExpertPicks, HeadMatmul, IQ_FORMATS, LISTED,
    LatentPlace, MAX_MIX, MoeRoute, NumberFormat, PagedAttention, QkvLayout, QkvPrep, QuantCode,
    QuantMatrix, RankPlan, Ranked, RelPosAttention, RgLru, RgLruWeights, RowMix, SPAN, Streams,
    TILE_FIELDS, check_mix_rows, f32_to_f16, mask_words,
};

use crate::buffer::{CudaBuffer, CudaGraph, CudaIndices, Quant};
use crate::capture::{Capture, Part};
use crate::deltanet;
use crate::ffi::{self, check, int};
use crate::packed::{PackedCode, PackedLayout};

/// The current CUDA device.
#[derive(Clone, Debug)]
pub struct CudaBackend {
    name: String,
    /// While profiling: one span per op, between two events on the stream.
    spans: RefCell<Option<Vec<Span>>>,
    /// While capturing: where a step's calls go.
    capture: Rc<RefCell<Option<Capture>>>,
}

/// One timed op: its two event marks.
#[derive(Clone, Copy, Debug)]
struct Span {
    op: &'static str,
    shape: [usize; 3],
    bytes: usize,
    from: i32,
    to: i32,
}

/// How long one op took on the device.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpTime {
    /// The op, such as "matmul f16" or "attention".
    pub op: &'static str,
    /// What sets its size: for a matmul [rows, outputs, inputs]; for
    /// attention [sequences, kernel, longest context]; for the rest the rows
    /// and widths.
    pub shape: [usize; 3],
    /// Bytes it reads and writes, about: what its bandwidth is measured by.
    pub bytes: usize,
    pub ms: f32,
}

impl CudaBackend {
    /// Opens the current CUDA device and cuBLAS; an error if there is no GPU.
    pub fn new() -> Result<Self, BackendError> {
        let mut buf = [0 as c_char; 256];
        // SAFETY: atl_device_name writes at most `buf.len()` bytes, NUL included.
        check(unsafe { ffi::atl_device_name(buf.as_mut_ptr(), buf.len()) })?;
        // SAFETY: the buffer now holds a NUL-terminated string.
        let name = unsafe { CStr::from_ptr(buf.as_ptr()) };
        // SAFETY: no arguments; asks for an empty kernel's attributes.
        if let Err(e) = check(unsafe { ffi::atl_kernels_fit() }) {
            return Err(BackendError::Device(format!(
                "the CUDA kernels were built for ATTUNELLM_CUDA_ARCH={} and cannot run on {}: \
                 rebuild on this machine (native), for its sm_ number or with all ({e})",
                env!("ATTUNELLM_CUDA_ARCH_BUILT"),
                name.to_string_lossy()
            )));
        }
        // SAFETY: no arguments; creates the cuBLAS handle once.
        check(unsafe { ffi::atl_init() })?;
        let backend = Self {
            name: format!("cuda: {}", name.to_string_lossy()),
            spans: RefCell::new(None),
            capture: Rc::default(),
        };
        if std::env::var_os("ATTUNELLM_GUARD").is_some_and(|v| v == "1") {
            backend.guard_buffers(true)?;
        }
        Ok(backend)
    }

    /// For tests: buffers made from now on (or no longer) have guards, and a
    /// kernel that writes past one makes dropping it panic. ATTUNELLM_GUARD=1
    /// turns it on from the start.
    pub fn guard_buffers(&self, on: bool) -> Result<(), BackendError> {
        // SAFETY: no pointers.
        check(unsafe { ffi::atl_guard(i32::from(on)) })
    }

    /// Writes the first call of every shape of the packed matmul and of the
    /// attention to `dir` from now on (`tools/kernel_lab` replays them);
    /// `None` stops.
    pub fn capture_to(&self, dir: Option<&Path>) {
        *self.capture.borrow_mut() = dir.map(|d| Capture::new(d.to_path_buf()));
    }

    fn captured(
        &self,
        call: impl FnOnce() -> (String, Vec<(&'static str, f64)>, Vec<Part>),
    ) -> Result<(), BackendError> {
        match self.capture.borrow_mut().as_mut() {
            Some(capture) => {
                let (name, numbers, parts) = call();
                capture.save(name, &numbers, &parts)
            }
            None => Ok(()),
        }
    }

    /// Starts timing every op on the device, each between two CUDA events.
    /// Do not record graphs meanwhile: their kernels would not be timed.
    pub fn profile_start(&self) -> Result<(), BackendError> {
        // SAFETY: no pointers.
        check(unsafe { ffi::atl_profile(1) })?;
        *self.spans.borrow_mut() = Some(Vec::new());
        Ok(())
    }

    /// Every op timed since `profile_start` or the last take, in order;
    /// timing goes on.
    pub fn profile_take(&self) -> Result<Vec<OpTime>, BackendError> {
        let spans = self
            .spans
            .borrow_mut()
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default();
        let mut out = Vec::with_capacity(spans.len());
        for s in spans {
            let mut ms = 0.0f32;
            // SAFETY: both marks were recorded and not yet reset; `ms` is one float.
            check(unsafe { ffi::atl_profile_elapsed(s.from, s.to, &mut ms) })?;
            out.push(OpTime {
                op: s.op,
                shape: s.shape,
                bytes: s.bytes,
                ms,
            });
        }
        // SAFETY: no pointers.
        check(unsafe { ffi::atl_profile_reset() })?;
        Ok(out)
    }

    /// Stops timing.
    pub fn profile_stop(&self) -> Result<(), BackendError> {
        *self.spans.borrow_mut() = None;
        // SAFETY: no pointers.
        check(unsafe { ffi::atl_profile(0) })
    }

    /// `matmul` with weights packed for the tensor cores, its outputs being
    /// values `at..` of rows of `stride`.
    fn matmul_packed(
        &self,
        w: &CudaBuffer,
        p: &PackedLayout,
        (x, x_half): (&CudaBuffer, i32),
        (rows, cols): (usize, usize),
        (out, out_half): (&mut CudaBuffer, i32),
        (at, stride): (usize, usize),
    ) -> Result<(), BackendError> {
        let op = "matmul";
        let outs = p.rows;
        if p.cols != cols || w.len() != outs * cols {
            return Err(BackendError::Shape {
                op,
                detail: format!("weights packed for {} inputs, not {cols}", p.cols),
            });
        }
        int(op, rows * cols)?; // the activations it rounds to half
        let (r, c, o, group) = (
            int(op, rows)?,
            int(op, cols)?,
            int(op, outs)?,
            int(op, p.group)?,
        );
        let label = match p.code {
            PackedCode::U4 | PackedCode::U4Eight => "matmul uint4",
            PackedCode::U8 => "matmul uint8",
            PackedCode::I8 => "matmul int8",
            PackedCode::F8 => "matmul fp8",
            PackedCode::F16 => "matmul f16",
            PackedCode::F4 | PackedCode::F4Halves => "matmul nvfp4",
            PackedCode::U4Min
            | PackedCode::K4
            | PackedCode::K5
            | PackedCode::K6
            | PackedCode::U5Min
            | PackedCode::U8Min
            | PackedCode::U4Halves
            | PackedCode::Iq4
            | PackedCode::Iq3
            | PackedCode::Iq2 => "matmul gguf",
        };
        let bias = p.bias_at.map_or(std::ptr::null(), |at| w.raw_at(at));
        let bytes = w.bytes() + rows * (cols * x.dtype().bytes() + outs * out.dtype().bytes());
        let stride = int(op, stride)?;
        self.captured(|| {
            let numbers = [
                ("code", p.code as i32),
                ("group", group),
                ("rows", r),
                ("cols", c),
                ("outs", o),
                ("x_half", x_half),
                ("out_half", out_half),
            ];
            let mut numbers: Vec<_> = numbers.map(|(k, v)| (k, f64::from(v))).into();
            numbers.push(("scales_at", p.scales_at as f64));
            numbers.push(("bias_at", p.bias_at.map_or(-1.0, |at| at as f64)));
            let parts = vec![
                ("w", w.raw(), w.bytes()),
                ("x", x.raw(), rows * cols * x.dtype().bytes()),
            ];
            (format!("matmul-{outs}x{cols}-{rows}"), numbers, parts)
        })?;
        // SAFETY: `w` holds what `p` describes, `x` rows × cols values and
        // `out` rows × stride, of which outs from `at`, each of the type
        // said (`matmul` and `matmul_part` checked them).
        self.timed(label, [rows, outs, cols], bytes, || {
            check(unsafe {
                ffi::atl_matmul_p(
                    p.code as i32,
                    w.raw(),
                    w.raw_at(p.scales_at),
                    bias,
                    group,
                    x.raw(),
                    x_half,
                    out.raw_at(at * out.dtype().bytes()).cast_mut(),
                    out_half,
                    r,
                    c,
                    o,
                    stride,
                )
            })
        })
    }

    /// Runs `launch`, timing it when profiling.
    fn timed(
        &self,
        op: &'static str,
        shape: [usize; 3],
        bytes: usize,
        launch: impl FnOnce() -> Result<(), BackendError>,
    ) -> Result<(), BackendError> {
        if self.spans.borrow().is_none() {
            return launch();
        }
        let mark = || -> Result<i32, BackendError> {
            let mut index = -1;
            // SAFETY: writes one int.
            check(unsafe { ffi::atl_profile_mark(&mut index) })?;
            Ok(index)
        };
        let from = mark()?;
        let result = launch();
        let to = mark()?;
        if let Some(spans) = self.spans.borrow_mut().as_mut() {
            spans.push(Span {
                op,
                shape,
                bytes,
                from,
                to,
            });
        }
        result
    }

    /// Waits for every launched kernel to finish, and reports a failure in one.
    pub fn synchronize(&self) -> Result<(), BackendError> {
        // SAFETY: no arguments; only waits.
        check(unsafe { ffi::atl_synchronize() })
    }
}

/// The kernels' number for a flat quantized format.
fn code_of(code: QuantCode) -> Option<i32> {
    Some(match code {
        QuantCode::I8 => 0,
        QuantCode::U4 => 1,
        QuantCode::U8 => 2,
        QuantCode::F8E4M3 => 3,
        QuantCode::F4E2M1 => 4,
        QuantCode::U8Min => return None,
        QuantCode::Blocks(f) => 100 + ggml_type(f)?,
    })
}

/// Every buffer must hold `f32` values: only matmul weights and the KV cache
/// may be stored otherwise, and kernels reading floats from a half buffer
/// would read past its end.
fn f32s(op: &'static str, bufs: &[&CudaBuffer]) -> Result<(), BackendError> {
    match bufs.iter().find(|b| b.dtype() != Dtype::F32) {
        Some(b) => Err(BackendError::Shape {
            op,
            detail: format!(
                "a buffer stored as {} where f32 is needed",
                b.dtype().name()
            ),
        }),
        None => Ok(()),
    }
}

/// The most rows whose activations the matmuls read as floats (`W16_ROWS` and
/// `Q_ROWS` in matmul.cu, and packed.cu's f16 rows).
const FLOAT_ROWS: usize = 4;

/// Packed weights go to cuBLAS from this many rows of up to so many inputs
/// (`P_BLAS_ROWS` and `P_BLAS_COLS` in packed.cu). f16 ones go there from
/// `P_F16_BLAS_ROWS` on, but ask it for halves only from this many: sequences
/// decoding keep floats.
const GEMM_ROWS: usize = 1024;
const GEMM_F16_ROWS: usize = 128;
const GEMM_COLS: usize = 1 << 17;

/// Activations as floats or halves: 1 for halves, as the kernels are told.
fn half_or_float(op: &'static str, b: &CudaBuffer) -> Result<i32, BackendError> {
    match b.dtype() {
        Dtype::F32 => Ok(0),
        Dtype::F16 => Ok(1),
        other => Err(BackendError::Shape {
            op,
            detail: format!("activations stored as {}", other.name()),
        }),
    }
}

/// Both caches must be stored as `dtype`: what the kernel is told of it, its
/// type and where the scales start (0 without).
fn caches_are(
    op: &'static str,
    dtype: Dtype,
    k: &CudaBuffer,
    v: &CudaBuffer,
) -> Result<(i32, [usize; 2]), BackendError> {
    if (k.dtype(), v.dtype()) != dtype.cache_pair() {
        return Err(BackendError::Shape {
            op,
            detail: format!(
                "the caches are stored as {} and {}, not {}",
                k.dtype().name(),
                v.dtype().name(),
                dtype.name()
            ),
        });
    }
    match (dtype, k.cache(), v.cache()) {
        (Dtype::F32, ..) => Ok((0, [0, 0])),
        (Dtype::F16, ..) => Ok((1, [0, 0])),
        (Dtype::I8 | Dtype::I4, Some(k), Some(v)) if k.head_dim == v.head_dim => {
            let kv_type = if dtype == Dtype::I4 { 3 } else { 2 };
            Ok((kv_type, [k.scales_at, v.scales_at]))
        }
        (Dtype::I8 | Dtype::I4, ..) => Err(BackendError::Shape {
            op,
            detail: format!(
                "{} caches of one layout are needed (alloc_cache)",
                dtype.name()
            ),
        }),
    }
}

/// An int8 or int4 cache's heads must be the layer's.
fn cache_heads_are(
    op: &'static str,
    cache: &CudaBuffer,
    head_dim: usize,
) -> Result<(), BackendError> {
    match cache.cache() {
        Some(c) if c.head_dim != head_dim => Err(BackendError::Shape {
            op,
            detail: format!(
                "an int8 cache of heads of {} values, not {head_dim}",
                c.head_dim
            ),
        }),
        _ => Ok(()),
    }
}

/// The ggml type of a GGUF block format the kernels read.
/// The block formats only the packed kernels read: a matrix of a shape that
/// does not pack becomes f16.
fn packs_only(f: NumberFormat) -> bool {
    IQ_FORMATS.contains(&f) || f == NumberFormat::Nvfp4
}

fn ggml_type(f: NumberFormat) -> Option<i32> {
    Some(match f {
        NumberFormat::Q4_0 => 2,
        NumberFormat::Q4_1 => 3,
        NumberFormat::Q5_0 => 6,
        NumberFormat::Q5_1 => 7,
        NumberFormat::Q8_0 => 8,
        NumberFormat::Q2_K => 10,
        NumberFormat::Q3_K => 11,
        NumberFormat::Q4_K => 12,
        NumberFormat::Q5_K => 13,
        NumberFormat::Q6_K => 14,
        _ => return None,
    })
}

/// 1 for a buffer of halves, 0 for one of floats.
fn halves_or_floats(op: &'static str, buffer: &CudaBuffer) -> Result<i32, BackendError> {
    match buffer.dtype() {
        Dtype::F32 => Ok(0),
        Dtype::F16 => Ok(1),
        other => Err(BackendError::Shape {
            op,
            detail: format!("a buffer of {}", other.name()),
        }),
    }
}

impl Backend for CudaBackend {
    type Buffer = CudaBuffer;
    type Indices = CudaIndices;
    type Graph = CudaGraph;

    fn name(&self) -> String {
        self.name.clone()
    }

    fn attention_kernels(&self) -> Vec<AttentionKernel> {
        AttentionKernel::ALL.to_vec()
    }

    fn alloc(&self, len: usize) -> Result<CudaBuffer, BackendError> {
        CudaBuffer::alloc(len, Dtype::F32)
    }

    fn alloc_in_turns(&self, parts: &[Vec<usize>]) -> Result<Vec<Vec<CudaBuffer>>, BackendError> {
        CudaBuffer::in_turns(parts)
    }

    fn reserve_scratch(&self, inputs: usize, cached: usize) -> Result<(), BackendError> {
        // SAFETY: allocates and keeps what it allocates.
        check(unsafe { ffi::atl_reserve_scratch(inputs, cached) })
    }

    fn free_memory(&self) -> Option<usize> {
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: writes two size_t values.
        let ok = check(unsafe { ffi::atl_mem_info(&mut free, &mut total) }).is_ok();
        ok.then_some(free)
    }

    fn dtypes(&self) -> Vec<Dtype> {
        Dtype::ALL.to_vec()
    }

    fn quant_codes(&self) -> Vec<QuantCode> {
        // int8, AWQ and GPTQ 4-bit (U4), GPTQ 8-bit (U8), FP8 and NVFP4
        // (dequantized to f16 or f32 as read: the T4 has no fp8 math), and
        // GGUF's blocks.
        let mut codes = vec![
            QuantCode::I8,
            QuantCode::U4,
            QuantCode::U8,
            QuantCode::U8Min,
            QuantCode::F8E4M3,
            QuantCode::F4E2M1,
        ];
        codes.extend(
            NumberFormat::ALL
                .into_iter()
                .filter(|&f| ggml_type(f).is_some() || packs_only(f))
                .map(QuantCode::Blocks),
        );
        codes
    }

    fn upload_quant(&self, m: &QuantMatrix, fallback: Dtype) -> Result<CudaBuffer, BackendError> {
        m.validate().map_err(|detail| BackendError::Shape {
            op: "upload_quant",
            detail,
        })?;
        if self.quant_codes().contains(&m.code)
            && let Some(b) = CudaBuffer::upload_quant(m, |code| code_of(code).is_some())?
        {
            return Ok(b);
        }
        self.upload_as(&m.dequantize(), fallback)
    }

    fn alloc_as(&self, len: usize, dtype: Dtype) -> Result<CudaBuffer, BackendError> {
        CudaBuffer::alloc(len, dtype)
    }

    fn alloc_cache(
        &self,
        slots: usize,
        heads: usize,
        head_dim: usize,
        dtype: Dtype,
    ) -> Result<CudaBuffer, BackendError> {
        CudaBuffer::alloc_cache(slots * heads, head_dim, dtype, false)
    }

    fn alloc_host_cache(
        &self,
        slots: usize,
        heads: usize,
        head_dim: usize,
        dtype: Dtype,
    ) -> Result<CudaBuffer, BackendError> {
        CudaBuffer::alloc_cache(slots * heads, head_dim, dtype, true)
    }

    fn copy_cache(
        &self,
        src: &CudaBuffer,
        src_at: usize,
        dst: &mut CudaBuffer,
        dst_at: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        let op = "copy_cache";
        check_copy(src.len(), src_at, dst.len(), dst_at, len)?;
        let layouts = (src.cache(), dst.cache());
        let word = src.dtype().bytes();
        // (from, to, bytes) of the values, then of a cache of codes' scales.
        let mut parts = [(src_at * word, dst_at * word, len * word), (0, 0, 0)];
        match layouts {
            _ if src.dtype() != dst.dtype() => {
                return Err(BackendError::Shape {
                    op,
                    detail: "caches stored in two ways".to_string(),
                });
            }
            (None, None) if src.quant().is_none() && dst.quant().is_none() => {}
            (Some(a), Some(b))
                if a.head_dim == b.head_dim
                    && [src_at, dst_at, len].iter().all(|n| n % a.head_dim == 0) =>
            {
                let places = (a.places(src_at), b.places(dst_at), a.sizes(len));
                if let (Some(from), Some(to), Some(bytes)) = places {
                    parts = [0, 1].map(|i| (from[i], to[i], bytes[i]));
                }
            }
            _ => {
                return Err(BackendError::Shape {
                    op,
                    detail: "whole heads of two caches of one layout are needed".to_string(),
                });
            }
        }
        for (from, to, bytes) in parts.into_iter().filter(|p| p.2 > 0) {
            // SAFETY: check_copy proved both ranges of values lie inside
            // their buffers, so their heads' scales do too; both stay
            // allocated until the stream has passed the copy (a buffer is
            // freed after a wait for it, or by a call that waits).
            check(unsafe {
                ffi::atl_copy_bytes(dst.raw_at(to).cast_mut(), src.raw_at(from), bytes)
            })?;
        }
        Ok(())
    }

    fn upload_as(&self, data: &[f32], dtype: Dtype) -> Result<CudaBuffer, BackendError> {
        if dtype == Dtype::F32 {
            return self.upload(data);
        }
        if dtype == Dtype::I4 {
            return Err(int4_is_a_cache("upload_as"));
        }
        if dtype == Dtype::I8 {
            // Groups along the flat array: without the matrix's shape it cannot
            // be packed for the tensor cores (upload_quant's way).
            return CudaBuffer::upload_flat(&QuantMatrix::int8(data, 1, data.len()));
        }
        let halves: Vec<u16> = data.iter().map(|&x| f32_to_f16(x)).collect();
        let mut buf = CudaBuffer::alloc(data.len(), Dtype::F16)?;
        let bytes = std::mem::size_of_val(halves.as_slice());
        // SAFETY: `buf` holds data.len() halves, the bytes of `halves`.
        check(unsafe { ffi::atl_upload_bytes(buf.raw_mut(), halves.as_ptr().cast(), bytes) })?;
        Ok(buf)
    }

    fn upload_host_table(&self, data: &[f32], dtype: Dtype) -> Result<CudaBuffer, BackendError> {
        match dtype {
            Dtype::F16 => CudaBuffer::upload_host_f16(data),
            _ => self.upload_as(data, dtype),
        }
    }

    /// f16 packed for the tensor cores when the shape allows.
    fn upload_matrix(
        &self,
        data: &[f32],
        cols: usize,
        dtype: Dtype,
    ) -> Result<CudaBuffer, BackendError> {
        if dtype == Dtype::F16
            && let Some(packed) = CudaBuffer::upload_packed_f16(data, cols)?
        {
            return Ok(packed);
        }
        self.upload_as(data, dtype)
    }

    fn begin_capture(&self) -> Result<bool, BackendError> {
        // SAFETY: no arguments; starts recording the engine's stream.
        check(unsafe { ffi::atl_graph_begin() })?;
        Ok(true)
    }

    fn end_capture(&self) -> Result<CudaGraph, BackendError> {
        let mut exec = std::ptr::null_mut();
        // SAFETY: atl_graph_end writes one graph handle through `&mut exec`.
        check(unsafe { ffi::atl_graph_end(&mut exec) })?;
        Ok(CudaGraph::new(exec))
    }

    fn launch_graph(&self, graph: &CudaGraph) -> Result<(), BackendError> {
        // SAFETY: the handle came from atl_graph_end and lives as long as `graph`.
        check(unsafe { ffi::atl_graph_launch(graph.exec()) })
    }

    fn alloc_indices(&self, capacity: usize) -> Result<CudaIndices, BackendError> {
        CudaIndices::alloc(capacity)
    }

    fn upload(&self, data: &[f32]) -> Result<CudaBuffer, BackendError> {
        let mut buf = CudaBuffer::alloc(data.len(), Dtype::F32)?;
        // SAFETY: `buf` holds data.len() floats, and `data` is a valid host slice.
        check(unsafe { ffi::atl_upload(buf.as_mut_ptr(), data.as_ptr(), data.len()) })?;
        Ok(buf)
    }

    fn write(&self, data: &[f32], dst: &mut CudaBuffer) -> Result<(), BackendError> {
        check_rows("write", 1, data.len(), &[dst.len()])?;
        f32s("write", &[dst])?;
        // SAFETY: `dst` holds at least data.len() floats (checked above).
        self.timed("write", [data.len(), 0, 0], data.len() * 4, || {
            check(unsafe { ffi::atl_upload(dst.as_mut_ptr(), data.as_ptr(), data.len()) })
        })
    }

    fn download(&self, buf: &CudaBuffer, out: &mut [f32]) -> Result<(), BackendError> {
        check_rows("download", 1, out.len(), &[buf.len()])?;
        f32s("download", &[buf])?;
        // SAFETY: `buf` holds at least out.len() floats (checked above).
        self.timed("download", [out.len(), 0, 0], out.len() * 4, || {
            check(unsafe { ffi::atl_download(out.as_mut_ptr(), buf.as_ptr(), out.len()) })
        })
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
            self.timed("upload indices", [src.len(), 0, 0], src.len() * 4, || {
                check(unsafe { ffi::atl_upload_indices(dst.as_mut_ptr(), src.as_ptr(), src.len()) })
            })?;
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
        self.timed("download indices", [out.len(), 0, 0], out.len() * 4, || {
            check(unsafe { ffi::atl_download_indices(out.as_mut_ptr(), src.as_ptr(), out.len()) })
        })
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
        f32s("copy", &[src, dst])?;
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

    fn copy_within(
        &self,
        buf: &mut CudaBuffer,
        src_at: usize,
        dst_at: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        check_copy_within(buf.len(), src_at, dst_at, len)?;
        if let Some(c) = buf.cache() {
            // Whole heads: their codes, then their scales.
            let (Some(from), Some(to), Some(bytes)) =
                (c.places(src_at), c.places(dst_at), c.sizes(len))
            else {
                return Err(BackendError::Shape {
                    op: "copy_within",
                    detail: format!("part of a head of {} values", c.head_dim),
                });
            };
            for (from, to, bytes) in [0, 1].map(|i| (from[i], to[i], bytes[i])) {
                if bytes > 0 {
                    // SAFETY: both ranges of heads lie inside the buffer and
                    // do not overlap (check_copy_within), so neither do
                    // their scales.
                    check(unsafe {
                        ffi::atl_copy_bytes(buf.raw_at(to).cast_mut(), buf.raw_at(from), bytes)
                    })?;
                }
            }
            return Ok(());
        }
        if buf.quant().is_some() {
            return Err(BackendError::Shape {
                op: "copy_within",
                detail: "a quantized buffer is copied whole".to_string(),
            });
        }
        if len == 0 {
            return Ok(());
        }
        let size = buf.dtype().bytes();
        let from = buf.raw_at(src_at * size);
        let to = buf.raw_at(dst_at * size).cast_mut();
        // SAFETY: check_copy_within proved both ranges lie inside the buffer
        // and do not overlap.
        check(unsafe { ffi::atl_copy_bytes(to, from, len * size) })
    }

    fn gather_rows(
        &self,
        table: &CudaBuffer,
        row_len: usize,
        ids: &CudaIndices,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        check_gather(table.len(), row_len, ids.count(), ids.limit(), out.len())?;
        f32s("gather_rows", &[out])?;
        let op = "gather_rows";
        let (len, rows) = (int(op, row_len)?, int(op, ids.count())?);
        int(op, ids.count() * row_len)?; // the kernel's value count fits an int
        if let Some(Quant::Packed(p)) = table.quant()
            && p.code != PackedCode::F16
        {
            if p.cols != row_len {
                return Err(BackendError::Shape {
                    op,
                    detail: format!("a table packed in rows of {}, not {row_len}", p.cols),
                });
            }
            let (group, outs) = (int(op, p.group)?, int(op, p.rows)?);
            let bias = p.bias_at.map_or(std::ptr::null(), |at| table.raw_at(at));
            let bytes = ids.count() * row_len * (p.code.bits() + 32) / 8;
            // SAFETY: `table` holds what `p` describes, every id is below its
            // rows and `out` holds a row per id (checked above).
            return self.timed("gather rows", [ids.count(), row_len, 1], bytes, || {
                check(unsafe {
                    ffi::atl_gather_rows_p(
                        p.code as i32,
                        table.raw(),
                        table.raw_at(p.scales_at),
                        bias,
                        group,
                        len,
                        outs,
                        ids.as_ptr(),
                        rows,
                        out.as_mut_ptr(),
                    )
                })
            });
        }
        let half = match (table.dtype(), table.quant()) {
            (Dtype::F16, None) => true,
            // Its f16 rows are plain ones.
            (Dtype::F16, Some(Quant::Packed(p))) if p.cols == row_len => true,
            (Dtype::F16, Some(_)) => {
                return Err(BackendError::Shape {
                    op,
                    detail: format!("a table that is not packed in rows of {row_len}"),
                });
            }
            _ => f32s(op, &[table]).map(|_| false)?,
        };
        // SAFETY: every id is below the table's row count and `out` holds one
        // row per id (checked above); the kernel reads the table's dtype.
        self.timed(
            "gather rows",
            [ids.count(), row_len, 0],
            ids.count() * row_len * 8,
            || {
                check(unsafe {
                    if half {
                        ffi::atl_gather_rows_h(
                            table.raw(),
                            len,
                            ids.as_ptr(),
                            rows,
                            out.as_mut_ptr(),
                        )
                    } else {
                        ffi::atl_gather_rows(
                            table.as_ptr(),
                            len,
                            ids.as_ptr(),
                            rows,
                            out.as_mut_ptr(),
                        )
                    }
                })
            },
        )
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
        f32s("rms_norm", &[x, weight, out])?;
        let shape = [rows, weight.len(), 0];
        let (n, rows) = (int("rms_norm", weight.len())?, int("rms_norm", rows)?);
        // SAFETY: `x` and `out` hold `rows` rows of `n` floats (checked above).
        self.timed("rms_norm", shape, shape[0] * shape[1] * 8, || {
            check(unsafe {
                ffi::atl_rms_norm(x.as_ptr(), weight.as_ptr(), eps, out.as_mut_ptr(), n, rows)
            })
        })
    }

    fn add_rms_norm(
        &self,
        x: &mut CudaBuffer,
        y: &CudaBuffer,
        weight: &CudaBuffer,
        eps: f32,
        rows: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "add_rms_norm";
        check_rows(op, rows, weight.len(), &[x.len(), y.len(), out.len()])?;
        f32s(op, &[x, y, weight])?;
        let out_half = half_or_float(op, out)?;
        let (n, r) = (int(op, weight.len())?, int(op, rows)?);
        // SAFETY: `x`, `y` and `out` hold `rows` rows of `n` values, `out` of
        // the type said (checked above); `x` and `out` are distinct buffers, as `&mut` proves.
        self.timed(
            "add_rms_norm",
            [rows, weight.len(), 0],
            rows * weight.len() * 16,
            || {
                check(unsafe {
                    ffi::atl_add_rms_norm(
                        x.as_mut_ptr(),
                        y.as_ptr(),
                        weight.as_ptr(),
                        eps,
                        out.raw_mut(),
                        out_half,
                        n,
                        r,
                    )
                })
            },
        )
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
        let (x_half, out_half) = (half_or_float(op, x)?, half_or_float(op, out)?);
        if (x_half == 1 && !self.matmul_takes_halves(w, rows))
            || (out_half == 1 && !self.matmul_gives_halves(w, rows))
        {
            return Err(BackendError::Shape {
                op,
                detail: format!("{rows} rows by {} weights as halves", w.dtype().name()),
            });
        }
        if w.experts().is_some() {
            return Err(BackendError::Shape {
                op,
                detail: "a mixture's experts are multiplied by matmul_experts".to_string(),
            });
        }
        if let Some(Quant::Packed(p)) = w.quant() {
            let whole = (0, outs);
            return self.matmul_packed(w, &p, (x, x_half), (rows, cols), (out, out_half), whole);
        }
        let (r, c, o) = (int(op, rows)?, int(op, cols)?, int(op, outs)?);
        // Weights once, activations in and out: what the profile divides by.
        let bytes = w.bytes() + rows * (cols * x.dtype().bytes() + outs * out.dtype().bytes());
        let shape = [rows, outs, cols];
        match w.dtype() {
            // SAFETY: `w` holds outs × cols floats, `x` rows × cols and `out`
            // rows × outs (checked above).
            Dtype::F32 => self.timed("matmul f32", shape, bytes, || {
                check(unsafe { ffi::atl_matmul(w.as_ptr(), x.as_ptr(), out.as_mut_ptr(), r, c, o) })
            }),
            Dtype::F16 => {
                int(op, rows * cols)?; // the activations it rounds to half
                // SAFETY: as above, with `w` holding outs × cols halves.
                self.timed("matmul f16", shape, bytes, || {
                    check(unsafe {
                        ffi::atl_matmul_w16(
                            w.raw(),
                            x.raw(),
                            x_half,
                            out.raw_mut(),
                            out_half,
                            r,
                            c,
                            o,
                        )
                    })
                })
            }
            Dtype::I4 => Err(int4_is_a_cache(op)),
            Dtype::I8 => {
                int(op, rows * cols)?; // the activations it rounds to half
                let q = match w.quant() {
                    Some(Quant::Flat(q)) => q,
                    _ => {
                        return Err(BackendError::Shape {
                            op,
                            detail: "an int8 buffer without its layout".to_string(),
                        });
                    }
                };
                let (group, block_rows) = (int(op, q.group)?, int(op, q.block_rows)?);
                let zeros = q.zeros_at.map_or(std::ptr::null(), |at| w.raw_at(at));
                let label = match q.code {
                    QuantCode::I8 => "matmul int8",
                    QuantCode::U4 => "matmul uint4",
                    QuantCode::U8 | QuantCode::U8Min => "matmul uint8",
                    QuantCode::F8E4M3 => "matmul fp8",
                    QuantCode::F4E2M1 => "matmul nvfp4",
                    QuantCode::Blocks(_) => "matmul gguf",
                };
                let code = code_of(q.code).ok_or_else(|| BackendError::Shape {
                    op,
                    detail: format!("{} blocks are not read here", q.code.name()),
                })?;
                // SAFETY: as above, with `w` holding the outs × cols codes,
                // then their scales and zeros where its layout says.
                self.timed(label, shape, bytes, || {
                    check(unsafe {
                        ffi::atl_matmul_q(
                            code,
                            w.raw(),
                            w.raw_at(q.scales_at),
                            zeros,
                            group,
                            block_rows,
                            x.raw(),
                            x_half,
                            out.as_mut_ptr(),
                            r,
                            c,
                            o,
                        )
                    })
                })
            }
        }
    }

    fn matmul_part(
        &self,
        w: &CudaBuffer,
        x: &CudaBuffer,
        rows: usize,
        cols: usize,
        out: &mut CudaBuffer,
        at: usize,
        stride: usize,
    ) -> Result<(), BackendError> {
        let op = "matmul_part";
        let place = (at, stride);
        check_matmul_part((w.len(), x.len(), out.len()), (rows, cols), place)?;
        let x_half = half_or_float(op, x)?;
        f32s(op, &[out])?;
        match w.quant() {
            Some(Quant::Packed(p))
                if w.experts().is_none() && (x_half == 0 || self.matmul_takes_halves(w, rows)) =>
            {
                self.matmul_packed(w, &p, (x, x_half), (rows, cols), (out, 0), place)
            }
            _ => Err(BackendError::Shape {
                op,
                detail: format!("{rows} rows by {} weights", w.dtype().name()),
            }),
        }
    }

    fn matmul_parts(&self, w: &CudaBuffer) -> bool {
        matches!(w.quant(), Some(Quant::Packed(_))) && w.experts().is_none()
    }

    /// The kernels of a few rows read floats; the tensor cores read halves.
    fn matmul_takes_halves(&self, w: &CudaBuffer, rows: usize) -> bool {
        match w.quant() {
            Some(Quant::Packed(p)) => p.code != PackedCode::F16 || rows > FLOAT_ROWS,
            _ => w.dtype() != Dtype::F32 && rows > FLOAT_ROWS,
        }
    }

    /// cuBLAS writes halves; the kernels of this crate write floats.
    fn matmul_gives_halves(&self, w: &CudaBuffer, rows: usize) -> bool {
        match w.quant() {
            Some(Quant::Packed(p)) => {
                let from = match p.code {
                    PackedCode::F16 => GEMM_F16_ROWS,
                    _ => GEMM_ROWS,
                };
                rows >= from && p.cols <= GEMM_COLS
            }
            _ => w.dtype() == Dtype::F16 && rows > FLOAT_ROWS,
        }
    }

    fn looks_up(&self, matrix: &CudaBuffer) -> bool {
        matches!(matrix.quant(), Some(Quant::Packed(_)))
    }

    fn store_as(&self, scratch: &mut CudaBuffer, dtype: Dtype) -> Result<(), BackendError> {
        scratch.store_as(dtype)
    }

    /// Quantized experts stay packed for the tensor cores; a format or shape
    /// that does not pack is kept as f16. With fewer slots than experts, all
    /// of them are in pinned host memory, and the device keeps the ones used
    /// last (kernels/moe.cu).
    fn upload_experts(
        &self,
        experts: Vec<CudaBuffer>,
        slots: usize,
    ) -> Result<CudaBuffer, BackendError> {
        check_upload_experts(&experts)?;
        let op = "upload_experts";
        let (first, count) = (&experts[0], experts.len());
        let (len, dtype) = (first.len(), first.dtype());
        let flat = match first.quant() {
            Some(Quant::Flat(q)) => Some(q),
            _ => None,
        };
        if experts.iter().any(|e| e.quant() != first.quant()) {
            return Err(BackendError::Shape {
                op,
                detail: "experts quantized in different ways".to_string(),
            });
        }
        if dtype == Dtype::F16 && first.quant().is_some() {
            return Err(BackendError::Shape {
                op,
                detail: "f16 experts are read as rows (upload_as), not packed".to_string(),
            });
        }
        let (many, bytes, quant) = ((count, slots), first.bytes(), first.quant());
        let to = match flat {
            None => CudaBuffer::alloc_experts(many, len, dtype, bytes, quant)?,
            Some(_) => CudaBuffer::alloc_experts(many, len, Dtype::F16, 2 * len, None)?,
        };
        // A format that does not pack becomes f16 here, an expert at a time.
        let half = flat
            .map(|_| CudaBuffer::alloc(len, Dtype::F16))
            .transpose()?;
        for (i, e) in experts.iter().enumerate() {
            let from = match (flat, &half) {
                (Some(q), Some(half)) => {
                    let code = code_of(q.code).ok_or_else(|| BackendError::Shape {
                        op,
                        detail: format!("{} blocks are not read here", q.code.name()),
                    })?;
                    let zeros = q.zeros_at.map_or(std::ptr::null(), |z| e.raw_at(z));
                    let (cols, outs) = (int(op, q.cols)?, int(op, len / q.cols.max(1))?);
                    let (group, rows) = (int(op, q.group)?, int(op, q.block_rows)?);
                    // SAFETY: `e` holds the outs × cols codes, scales and
                    // zeros its layout says, and `half` as many halves.
                    check(unsafe {
                        ffi::atl_dequantize(
                            code,
                            e.raw(),
                            e.raw_at(q.scales_at),
                            zeros,
                            group,
                            rows,
                            cols,
                            outs,
                            half.raw().cast_mut(),
                        )
                    })?;
                    half
                }
                _ => e,
            };
            for at in to.expert_at(i).into_iter().flatten() {
                // SAFETY: `at` has room for an expert, on either side of the
                // bus, and `from` holds one.
                check(unsafe { ffi::atl_copy_bytes(at, from.raw(), from.bytes()) })?;
            }
        }
        // The copies must end before the experts are freed.
        self.synchronize()?;
        Ok(to)
    }

    fn route_experts(
        &self,
        scores: &CudaBuffer,
        rows: usize,
        route: MoeRoute,
        scale: Option<&CudaBuffer>,
        picks: &mut ExpertPicks<CudaBuffer, CudaIndices>,
    ) -> Result<(), BackendError> {
        let op = "route_experts";
        let (scale_len, weights) = (scale.map(|s| s.len()), picks.weights.len());
        check_route(scores.len(), rows, route, scale_len, weights, picks)?;
        f32s(op, &[scores, &picks.weights])?;
        if let Some(scale) = scale {
            f32s(op, &[scale])?;
        }
        let (pairs, max_tiles) = (route.pairs(rows), route.max_tiles(rows));
        int(op, rows * route.experts)?;
        let (r, e, k) = (
            int(op, rows)?,
            int(op, route.experts)?,
            int(op, route.top_k)?,
        );
        let tiles = int(op, max_tiles)?;
        let bytes = 4 * (rows * route.experts + 4 * pairs);
        // SAFETY: `scores` holds rows × experts floats, `scale` one an expert,
        // the picks' buffers a value a pair and TILE_FIELDS a tile (checked
        // above).
        self.timed(
            "route experts",
            [rows, route.experts, k as usize],
            bytes,
            || {
                check(unsafe {
                    ffi::atl_route_experts(
                        scores.as_ptr(),
                        r,
                        e,
                        k,
                        route.normalize as i32,
                        scale.map_or(std::ptr::null(), CudaBuffer::as_ptr),
                        picks.weights.as_mut_ptr(),
                        picks.pair_of.as_mut_ptr(),
                        picks.row_of.as_mut_ptr(),
                        picks.tiles.as_mut_ptr(),
                        tiles,
                    )
                })
            },
        )?;
        picks.pair_of.set_in_use(pairs, pairs as u32);
        picks.row_of.set_in_use(pairs, rows as u32);
        let limit = route.experts.max(pairs + 1) as u32;
        picks.tiles.set_in_use(TILE_FIELDS * max_tiles, limit);
        Ok(())
    }

    fn matmul_experts(
        &self,
        w: &CudaBuffer,
        experts: usize,
        x: &CudaBuffer,
        picks: &ExpertPicks<CudaBuffer, CudaIndices>,
        cols: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "matmul_experts";
        let (pairs, tiles) = (picks.row_of.count(), picks.tiles.count() / TILE_FIELDS);
        let outs = check_matmul_experts(w.len(), experts, x.len(), pairs, cols, out.len())?;
        f32s(op, &[x, out])?;
        // Which of them are on the device changes under a shared reference:
        // that is the kernels' business, on the one stream they run on.
        let stack = w.experts().filter(|s| s.count == experts);
        let Some(stack) = stack else {
            return Err(BackendError::Shape {
                op,
                detail: format!("weights that are not {experts} experts of `upload_experts`"),
            });
        };
        int(op, pairs * cols)?; // the activations it rounds to half
        let (e, t, p) = (int(op, experts)?, int(op, tiles)?, int(op, pairs)?);
        let (c, o) = (int(op, cols)?, int(op, outs)?);
        let table = w.raw_at(stack.table_at);
        if let Some(cache) = w.expert_cache() {
            let shape = [pairs, stack.slots, experts];
            // SAFETY: `cache` describes `w`'s parts, which only this call
            // and the kernels change, in the stream's order.
            self.timed("fetch experts", shape, pairs * stack.stride, || {
                check(unsafe { ffi::atl_fetch_experts(&cache, picks.tiles.as_ptr(), t, p) })
            })?;
        }
        // Weights once a tile that is likely full: about what it reads.
        let bytes = pairs.div_ceil(4).min(tiles) * stack.stride + pairs * (cols + outs) * 4;
        let shape = [pairs, outs, cols];
        let layout = match w.quant() {
            None => {
                let half = (w.dtype() == Dtype::F16) as i32;
                // SAFETY: `table` has the addresses of `experts` matrices of
                // outs × cols values, `x` and `out` a row a pair, and the
                // kernel skips a tile that names anything else.
                return self.timed("matmul experts", shape, bytes, || {
                    check(unsafe {
                        ffi::atl_matmul_experts(
                            half,
                            table,
                            e,
                            picks.tiles.as_ptr(),
                            t,
                            p,
                            x.as_ptr(),
                            out.as_mut_ptr(),
                            c,
                            o,
                        )
                    })
                });
            }
            Some(Quant::Packed(l)) if l.cols == cols && l.rows == outs => l,
            Some(_) => {
                return Err(BackendError::Shape {
                    op,
                    detail: format!("experts that are not packed for {cols} inputs"),
                });
            }
        };
        let group = int(op, layout.group)?;
        // SAFETY: as above, each matrix being what `layout` describes.
        self.timed("matmul experts", shape, bytes, || {
            check(unsafe {
                ffi::atl_matmul_p_experts(
                    layout.code as i32,
                    table,
                    e,
                    layout.scales_at,
                    layout.bias_at.unwrap_or(0),
                    group,
                    picks.tiles.as_ptr(),
                    t,
                    p,
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    c,
                    o,
                )
            })
        })
    }

    fn combine_experts(
        &self,
        y: &CudaBuffer,
        width: usize,
        rows: usize,
        top_k: usize,
        picks: &ExpertPicks<CudaBuffer, CudaIndices>,
        shared: Option<(&CudaBuffer, &CudaBuffer)>,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "combine_experts";
        check_combine(
            y.len(),
            width,
            rows,
            top_k,
            picks.weights.len(),
            picks.pair_of.count(),
            shared.map(|(x, gate)| (x.len(), gate.len())),
            out.len(),
        )?;
        f32s(op, &[y, &picks.weights, out])?;
        if let Some((x, gate)) = shared {
            f32s(op, &[x, gate])?;
        }
        int(op, rows * width)?;
        let (w, r, k) = (int(op, width)?, int(op, rows)?, int(op, top_k)?);
        let null = std::ptr::null();
        let (x, gate) = shared.map_or((null, null), |(x, g)| (x.as_ptr(), g.as_ptr()));
        let bytes = 4 * rows * width * (top_k + 1);
        // SAFETY: `y` holds a row a pair, `out` and `x` one a token, `gate`
        // a value a token and the picks top_k values a token below `pairs`
        // (checked above and by `route_experts`).
        self.timed("combine experts", [rows, width, top_k], bytes, || {
            check(unsafe {
                ffi::atl_combine_experts(
                    y.as_ptr(),
                    w,
                    r,
                    k,
                    picks.weights.as_ptr(),
                    picks.pair_of.as_ptr(),
                    x,
                    gate,
                    out.as_mut_ptr(),
                )
            })
        })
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
        f32s("rope", &[x])?;
        let op = "rope";
        int(op, rows * n_heads * head_dim)?; // the kernel's thread count fits an int
        let (heads, dim, r) = (int(op, n_heads)?, int(op, head_dim)?, int(op, rows)?);
        // SAFETY: `x` holds one row of n_heads × head_dim floats per position (checked above).
        self.timed(
            "rope",
            [r as usize, heads as usize, dim as usize],
            x.len() * 8,
            || {
                check(unsafe {
                    ffi::atl_rope(x.as_mut_ptr(), heads, dim, positions.as_ptr(), r, theta)
                })
            },
        )
    }

    fn matmul_heads(
        &self,
        w: &CudaBuffer,
        x: &CudaBuffer,
        rows: usize,
        shape: &HeadMatmul,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "matmul_heads";
        check_matmul_heads(w.len(), x.len(), rows, shape, out.len())?;
        f32s(op, &[w, x, out])?;
        let [from, to] = shape.each();
        int(op, rows * shape.row)?;
        int(op, rows * shape.heads * from)?;
        let of = |v: usize| int(op, v);
        let (n, heads, row) = (of(rows)?, of(shape.heads)?, of(shape.row)?);
        let (skip, kept) = (of(shape.skip)?, of(to - shape.outs)?);
        let (ins, outs) = (of(shape.ins)?, of(shape.outs)?);
        let bytes = (w.len() + rows * (shape.heads * (from + to))) * 4;
        // SAFETY: `w` holds a matrix of ins × outs a head, `x` and `out` `rows` rows of `heads` heads (checked above).
        self.timed(op, [rows, shape.ins, shape.outs], bytes, || {
            check(unsafe {
                ffi::atl_matmul_heads(
                    w.as_ptr(),
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    n,
                    heads,
                    skip,
                    kept,
                    ins,
                    outs,
                    row,
                )
            })
        })
    }

    fn norm_latents(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        eps: f32,
        rows: usize,
        place: &LatentPlace,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "norm_latents";
        check_norm_latents(x.len(), weight.len(), rows, place, out.len())?;
        f32s(op, &[x, weight, out])?;
        let of = |v: usize| int(op, v);
        let (n, turned, latent) = (of(rows)?, of(place.turned)?, of(place.latent)?);
        let (at, times, row) = (of(place.at)?, of(place.times)?, of(place.row)?);
        let width = place.turned + place.latent;
        // SAFETY: `x` holds `rows` rows of turned + latent floats, `weight` one a value of a latent, and a row of `out` every copy (checked above).
        self.timed(op, [rows, width, 0], rows * width * 12, || {
            check(unsafe {
                ffi::atl_norm_latents(
                    x.as_ptr(),
                    weight.as_ptr(),
                    eps,
                    n,
                    turned,
                    latent,
                    out.as_mut_ptr(),
                    at,
                    times,
                    row,
                )
            })
        })
    }

    fn rope_by(
        &self,
        x: &mut CudaBuffer,
        n_heads: usize,
        head_dim: usize,
        rows: usize,
        angles: &CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "rope_by";
        check_rope_by(x.len(), n_heads, head_dim, rows, angles.len())?;
        f32s(op, &[x, angles])?;
        int(op, rows * n_heads * head_dim)?; // the kernel's thread count fits an int
        let (heads, dim, r) = (int(op, n_heads)?, int(op, head_dim)?, int(op, rows)?);
        // SAFETY: `x` holds `rows` rows of n_heads × head_dim floats, `angles` half a head each (checked above).
        self.timed(op, [rows, n_heads, head_dim], x.len() * 8, || {
            check(unsafe { ffi::atl_rope_by(x.as_mut_ptr(), heads, dim, r, angles.as_ptr()) })
        })
    }

    fn silu_mul(
        &self,
        gate: &CudaBuffer,
        up: &CudaBuffer,
        n: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        check_rows("silu_mul", 1, n, &[gate.len(), up.len(), out.len()])?;
        f32s("silu_mul", &[gate, up, out])?;
        let n = int("silu_mul", n)?;
        // SAFETY: the three buffers hold at least `n` floats each (checked above).
        self.timed("silu_mul", [n as usize, 0, 0], n as usize * 12, || {
            check(unsafe { ffi::atl_silu_mul(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n) })
        })
    }

    fn rope_write_kv(
        &self,
        qkv: &CudaBuffer,
        layout: QkvLayout,
        prep: QkvPrep<'_, CudaBuffer>,
        positions: &CudaIndices,
        theta: f32,
        slots: &CudaIndices,
        q: &mut CudaBuffer,
        k_cache: &mut CudaBuffer,
        v_cache: &mut CudaBuffer,
        cache_dtype: Dtype,
    ) -> Result<(), BackendError> {
        let op = "rope_write_kv";
        let (kv_type, scales_at) = caches_are(op, cache_dtype, k_cache, v_cache)?;
        cache_heads_are(op, k_cache, layout.head_dim)?;
        if cache_dtype.has_codes() && !(32..=512).contains(&layout.head_dim) {
            return Err(BackendError::Shape {
                op,
                detail: format!(
                    "an {} KV cache needs heads of 32 to 512 values, not {}",
                    cache_dtype.name(),
                    layout.head_dim
                ),
            });
        }
        f32s(op, &[qkv, q])?;
        let extras: Vec<&CudaBuffer> = [prep.bias, prep.q_norm, prep.k_norm, prep.inv_freq]
            .into_iter()
            .flatten()
            .collect();
        f32s(op, &extras)?;
        let lens = (
            prep.bias.map(|b| b.len()),
            prep.q_norm.map(|b| b.len()),
            prep.k_norm.map(|b| b.len()),
            prep.inv_freq.map(|b| b.len()),
        );
        let len_prep = QkvPrep {
            bias: lens.0.as_ref(),
            q_norm: lens.1.as_ref(),
            k_norm: lens.2.as_ref(),
            norm_eps: prep.norm_eps,
            rotary_dim: prep.rotary_dim,
            inv_freq: lens.3.as_ref(),
            rope_scale: prep.rope_scale,
            query_scale: prep.query_scale,
            rope_pairs: prep.rope_pairs,
            v_norm: prep.v_norm,
            rope_factor: prep.rope_factor,
            axes: prep.axes,
        };
        let rows = slots.count();
        check_rope_write_kv(
            qkv.len(),
            layout,
            len_prep,
            positions.count(),
            rows,
            slots.limit(),
            q.len(),
            k_cache.len(),
            v_cache.len(),
        )?;
        int(op, rows * layout.width())?; // the kernel's thread count fits an int
        let (heads, kv_heads, dim) = (
            int(op, layout.n_heads)?,
            int(op, layout.n_kv_heads)?,
            int(op, layout.head_dim)?,
        );
        let norm_head = |d: usize| d.is_multiple_of(32) && ((32..=256).contains(&d) || d == 512);
        if prep.q_norm.is_some() && !norm_head(layout.head_dim) {
            return Err(BackendError::Shape {
                op,
                detail: format!(
                    "QK-norm needs a head of 32 to 256 values in steps of 32, or 512, not {}",
                    layout.head_dim
                ),
            });
        }
        let rotary_all = prep.pairs(layout.head_dim) == prep.rotary(layout.head_dim) / 2;
        if prep.q_norm.is_none() && (prep.v_norm || !rotary_all) {
            return Err(BackendError::Shape {
                op,
                detail: "a value norm or proportional rotary needs QK-norm".to_string(),
            });
        }
        let ptr = |b: Option<&CudaBuffer>| b.map_or(std::ptr::null(), |b| b.as_ptr());
        let (bias, q_norm, k_norm) = (ptr(prep.bias), ptr(prep.q_norm), ptr(prep.k_norm));
        let inv_freq = ptr(prep.inv_freq);
        // No query scale is beta 0 (the kernel's 1).
        let (q_beta, q_original) = prep.query_scale.unwrap_or((0.0, 1.0));
        let r = int(op, rows)?;
        let rotary = int(op, prep.rotary(layout.head_dim))?;
        let pairs = int(op, prep.pairs(layout.head_dim))?;
        let (axes, sections) = match prep.axes {
            None => (0, [0; 3]),
            Some(a) => (if a.interleaved { 1 } else { 2 }, a.sections),
        };
        let [time, down, across] = sections.map(|n| int(op, n));
        let (time, down, across) = (time?, down?, across?);
        let bytes = rows
            * (layout.width() * 4 + layout.q_dim() * 4 + 2 * layout.kv_dim() * cache_dtype.bytes());
        // SAFETY: `qkv` holds `rows` rows of the layout and `q` rows of
        // queries; every slot is below both caches' slot count (checked above).
        self.timed(op, [rows, layout.width(), 0], bytes, || {
            check(unsafe {
                ffi::atl_rope_write_kv(
                    qkv.as_ptr(),
                    bias,
                    q_norm,
                    k_norm,
                    prep.norm_eps,
                    heads,
                    kv_heads,
                    dim,
                    positions.as_ptr(),
                    theta,
                    inv_freq,
                    prep.rope_scale,
                    q_beta,
                    q_original,
                    prep.factor(),
                    rotary,
                    pairs,
                    i32::from(prep.v_norm),
                    axes,
                    time,
                    down,
                    across,
                    slots.as_ptr(),
                    r,
                    q.as_mut_ptr(),
                    k_cache.raw_mut(),
                    v_cache.raw_mut(),
                    kv_type,
                    scales_at[0],
                    scales_at[1],
                )
            })
        })
    }

    fn layer_norm(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        bias: &CudaBuffer,
        eps: f32,
        rows: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "layer_norm";
        check_layer_norm(op, x.len(), weight.len(), bias.len(), rows, out.len())?;
        f32s(op, &[x, weight, bias, out])?;
        int(op, rows * weight.len())?;
        let (r, n) = (int(op, rows)?, int(op, weight.len())?);
        // SAFETY: `x` and `out` hold `rows` rows of n, weight and bias n each.
        self.timed(op, [rows, weight.len(), 0], rows * weight.len() * 8, || {
            check(unsafe {
                ffi::atl_layer_norm(
                    x.as_ptr(),
                    std::ptr::null(),
                    weight.as_ptr(),
                    bias.as_ptr(),
                    eps,
                    r,
                    n,
                    out.as_mut_ptr(),
                )
            })
        })
    }

    fn add_layer_norm(
        &self,
        x: &mut CudaBuffer,
        y: &CudaBuffer,
        weight: &CudaBuffer,
        bias: &CudaBuffer,
        eps: f32,
        rows: usize,
    ) -> Result<(), BackendError> {
        let op = "add_layer_norm";
        check_layer_norm(op, x.len(), weight.len(), bias.len(), rows, y.len())?;
        f32s(op, &[x, y, weight, bias])?;
        int(op, rows * weight.len())?;
        let (r, n) = (int(op, rows)?, int(op, weight.len())?);
        let xp = x.as_mut_ptr();
        // SAFETY: `x` and `y` hold `rows` rows of n (checked above); the
        // kernel reads each row whole before writing it back in place.
        self.timed(
            op,
            [rows, weight.len(), 0],
            rows * weight.len() * 12,
            || {
                check(unsafe {
                    ffi::atl_layer_norm(
                        xp,
                        y.as_ptr(),
                        weight.as_ptr(),
                        bias.as_ptr(),
                        eps,
                        r,
                        n,
                        xp,
                    )
                })
            },
        )
    }

    fn bias_add(
        &self,
        x: &mut CudaBuffer,
        bias: &CudaBuffer,
        rows: usize,
    ) -> Result<(), BackendError> {
        let op = "bias_add";
        check_bias_add(x.len(), bias.len(), rows)?;
        f32s(op, &[x, bias])?;
        let (r, c) = (int(op, rows)?, int(op, bias.len())?);
        // SAFETY: `x` holds `rows` rows of the bias's length (checked above).
        self.timed(op, [rows, bias.len(), 0], rows * bias.len() * 8, || {
            check(unsafe { ffi::atl_bias_add(x.as_mut_ptr(), bias.as_ptr(), r, c) })
        })
    }

    fn im2col(
        &self,
        x: &CudaBuffer,
        conv: Conv1d,
        batch: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "im2col";
        let rows = check_im2col(x.len(), conv, batch, out.len())?;
        f32s(op, &[x, out])?;
        let n = batch * rows * conv.width();
        let args = [
            int(op, batch)?,
            int(op, conv.rows)?,
            int(op, conv.channels)?,
            int(op, conv.kernel)?,
            int(op, conv.stride)?,
            int(op, conv.pad)?,
            int(op, rows)?,
        ];
        // SAFETY: `x` holds `batch` sequences of the input and `out` as many
        // of the unfolded output (checked above).
        self.timed(op, [batch, rows, conv.width()], n * 8, || {
            check(unsafe {
                ffi::atl_im2col(
                    x.as_ptr(),
                    args[0],
                    args[1],
                    args[2],
                    args[3],
                    args[4],
                    args[5],
                    args[6],
                    out.as_mut_ptr(),
                )
            })
        })
    }

    fn im2col_2d(
        &self,
        x: &CudaBuffer,
        conv: Conv2d,
        batch: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "im2col_2d";
        let (rows, cols) = check_im2col_2d(x.len(), conv, batch, out.len())?;
        f32s(op, &[x, out])?;
        let n = batch * rows * cols * conv.width();
        let a = [
            int(op, batch)?,
            int(op, conv.rows)?,
            int(op, conv.cols)?,
            int(op, conv.channels)?,
            int(op, conv.kernel)?,
            int(op, conv.stride)?,
            int(op, conv.pad[0][0])?,
            int(op, conv.pad[1][0])?,
            int(op, rows)?,
            int(op, cols)?,
        ];
        // SAFETY: `x` holds `batch` images and `out` as many unfolded
        // outputs (checked above).
        self.timed(op, [batch, rows * cols, conv.width()], n * 8, || {
            check(unsafe {
                ffi::atl_im2col_2d(
                    x.as_ptr(),
                    a[0],
                    a[1],
                    a[2],
                    a[3],
                    a[4],
                    a[5],
                    a[6],
                    a[7],
                    a[8],
                    a[9],
                    out.as_mut_ptr(),
                )
            })
        })
    }

    fn soften(
        &self,
        x: &mut CudaBuffer,
        vocab: usize,
        rows: usize,
        temperature: f32,
        draws: &CudaBuffer,
        picks: &mut CudaIndices,
        entropy: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "soften";
        check_soften(
            x.len(),
            vocab,
            rows,
            temperature,
            [draws.len(), entropy.len(), picks.capacity()],
        )?;
        f32s(op, &[x, draws, entropy])?;
        let (v, r) = (int(op, vocab)?, int(op, rows)?);
        // SAFETY: `x` holds `rows` rows of `vocab`, `draws` and `entropy` a
        // value a row and `picks` two (checked above).
        self.timed(op, [rows, vocab, 0], rows * vocab * 16, || {
            check(unsafe {
                ffi::atl_soften(
                    x.as_mut_ptr(),
                    v,
                    r,
                    temperature,
                    draws.as_ptr(),
                    picks.as_mut_ptr(),
                    entropy.as_mut_ptr(),
                )
            })
        })?;
        // Tokens of a row, all of them below `vocab`.
        picks.set_in_use(2 * rows, vocab as u32);
        Ok(())
    }

    fn mix_table(
        &self,
        x: &CudaBuffer,
        table: &CudaBuffer,
        row_len: usize,
        rows: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "mix_table";
        let tokens = check_mix_table(x.len(), table.len(), row_len, rows, out.len())?;
        f32s(op, &[x, out])?;
        let half = match (table.dtype(), table.quant()) {
            (Dtype::F16, None) => true,
            (Dtype::F16, Some(Quant::Packed(p))) if p.cols == row_len => true,
            (Dtype::F16, Some(_)) => {
                return Err(BackendError::Shape {
                    op,
                    detail: format!("a table that is not in rows of {row_len}"),
                });
            }
            _ => f32s(op, &[table]).map(|_| false)?,
        };
        let (t, len, r) = (int(op, tokens)?, int(op, row_len)?, int(op, rows)?);
        int(op, rows * tokens)?; // the kernel's value count fits an int
        // SAFETY: `table` holds `tokens` rows of `row_len` values of its
        // dtype, `x` a share of each and `out` a row, for every row (checked
        // above).
        self.timed(op, [rows, tokens, row_len], rows * tokens * 4, || {
            check(unsafe {
                ffi::atl_mix_table(
                    x.as_ptr(),
                    table.raw(),
                    i32::from(half),
                    t,
                    len,
                    r,
                    out.as_mut_ptr(),
                )
            })
        })
    }

    fn cumulative_norm(
        &self,
        x: &mut CudaBuffer,
        w: &CudaBuffer,
        rows: usize,
        row_len: usize,
        eps: f32,
        stats: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "cumulative_norm";
        check_cumulative_norm(x.len(), w.len(), rows, row_len, stats.len())?;
        f32s(op, &[x, w, stats])?;
        let (n, len, last) = (int(op, rows)?, int(op, row_len)?, int(op, w.len())?);
        // SAFETY: `x` holds the rows, `stats` two values for each, and the
        // weights go into a row without a rest (checked above).
        self.timed(op, [rows, row_len, 0], rows * row_len * 16, || {
            check(unsafe {
                ffi::atl_cumulative_norm(
                    x.as_mut_ptr(),
                    w.as_ptr(),
                    n,
                    len,
                    last,
                    eps,
                    stats.as_mut_ptr(),
                )
            })
        })
    }

    fn clamp(
        &self,
        x: &mut CudaBuffer,
        rows: usize,
        row_len: usize,
        cols: std::ops::Range<usize>,
        [low, high]: [f32; 2],
    ) -> Result<(), BackendError> {
        let op = "clamp";
        check_rows(op, rows, row_len.max(cols.end), &[x.len()])?;
        f32s(op, &[x])?;
        let (n, len) = (int(op, rows)?, int(op, row_len)?);
        let (from, to) = (int(op, cols.start.min(cols.end))?, int(op, cols.end)?);
        let bytes = rows * cols.len() * 8;
        // SAFETY: `x` holds the rows, and the columns are within each
        // (checked above).
        self.timed(op, [rows, row_len, 0], bytes, || {
            check(unsafe { ffi::atl_clamp(x.as_mut_ptr(), n, len, from, to, low, high) })
        })
    }

    fn scale_columns(
        &self,
        x: &mut CudaBuffer,
        w: &CudaBuffer,
        rows: usize,
    ) -> Result<(), BackendError> {
        let op = "scale_columns";
        check_rows(op, rows, w.len(), &[x.len()])?;
        f32s(op, &[x, w])?;
        let (n, len) = (int(op, rows)?, int(op, w.len())?);
        // SAFETY: `x` holds `rows` rows as long as `w` (checked above).
        self.timed(op, [rows, w.len(), 0], rows * w.len() * 8, || {
            check(unsafe { ffi::atl_scale_columns(x.as_mut_ptr(), w.as_ptr(), n, len) })
        })
    }

    fn mean_rows(
        &self,
        x: &CudaBuffer,
        row_len: usize,
        group: usize,
        rows: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "mean_rows";
        check_rows(op, rows * group, row_len, &[x.len()])?;
        check_rows(op, rows, row_len, &[out.len()])?;
        f32s(op, &[x, out])?;
        let (len, of, n) = (int(op, row_len)?, int(op, group)?, int(op, rows)?);
        let bytes = rows * (group + 1) * row_len * 4;
        // SAFETY: `x` holds `group` rows for each of `out`'s (checked above).
        self.timed(op, [rows, row_len, group], bytes, || {
            check(unsafe { ffi::atl_mean_rows(x.as_ptr(), len, of, n, out.as_mut_ptr()) })
        })
    }

    fn scatter_rows(
        &self,
        src: &CudaBuffer,
        row_len: usize,
        rows: &CudaIndices,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "scatter_rows";
        check_scatter(src.len(), row_len, rows.count(), rows.limit(), out.len())?;
        f32s(op, &[src, out])?;
        let (len, count) = (int(op, row_len)?, int(op, rows.count())?);
        int(op, rows.count() * row_len)?;
        // SAFETY: `src` holds a row per index, and every index names a row
        // of `out` (checked above).
        self.timed(
            op,
            [rows.count(), row_len, 0],
            rows.count() * row_len * 8,
            || {
                check(unsafe {
                    ffi::atl_scatter_rows(src.as_ptr(), len, rows.as_ptr(), count, out.as_mut_ptr())
                })
            },
        )
    }

    fn gelu(&self, x: &mut CudaBuffer, n: usize, tanh: bool) -> Result<(), BackendError> {
        let op = "gelu";
        check_rows(op, 1, n, &[x.len()])?;
        f32s(op, &[x])?;
        let n32 = int(op, n)?;
        // SAFETY: `x` holds at least `n` floats (checked above).
        self.timed(op, [n, 0, 0], n * 8, || {
            check(unsafe { ffi::atl_gelu(x.as_mut_ptr(), n32, i32::from(tanh)) })
        })
    }

    fn mix_rows(
        &self,
        srcs: &[&CudaBuffer],
        coefs: &CudaBuffer,
        mix: RowMix,
        base: Option<&CudaBuffer>,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "mix_rows";
        if srcs.len() > MAX_MIX {
            return check_mix_rows(&[0; MAX_MIX + 1], 0, mix, None, 0);
        }
        // No allocation: at most MAX_MIX sources.
        let mut lens = [0; MAX_MIX];
        let mut ptrs = [std::ptr::null(); MAX_MIX];
        for ((l, p), s) in lens.iter_mut().zip(&mut ptrs).zip(srcs) {
            f32s(op, &[s])?;
            *l = s.len();
            *p = s.as_ptr();
        }
        check_mix_rows(
            &lens[..srcs.len()],
            coefs.len(),
            mix,
            base.map(|b| b.len()),
            out.len(),
        )?;
        f32s(op, &[coefs, out])?;
        if let Some(b) = base {
            f32s(op, &[b])?;
        }
        let (rows, width) = (int(op, mix.rows)?, int(op, mix.width)?);
        int(op, mix.rows * mix.width)?;
        let (stride, at) = (int(op, mix.stride)?, int(op, mix.at)?);
        let base = base.map_or(std::ptr::null(), |b| b.as_ptr());
        let bytes = mix.rows * mix.width * 4 * (srcs.len() + 2);
        // SAFETY: every source, the base and `out` hold `rows` rows of `width`
        // floats and `coefs` `rows` rows of `stride` (checked above).
        self.timed(op, [mix.rows, mix.width, srcs.len()], bytes, || {
            check(unsafe {
                ffi::atl_mix_rows(
                    ptrs.as_ptr(),
                    srcs.len() as i32,
                    coefs.as_ptr(),
                    stride,
                    at,
                    mix.add,
                    base,
                    rows,
                    width,
                    out.as_mut_ptr(),
                )
            })
        })
    }

    fn match_magnitude(
        &self,
        x: &mut CudaBuffer,
        target: &CudaBuffer,
        rows: usize,
        width: usize,
        floor: f32,
    ) -> Result<(), BackendError> {
        let op = "match_magnitude";
        check_rows(op, rows, width, &[x.len(), target.len()])?;
        f32s(op, &[x, target])?;
        let (r, w) = (int(op, rows)?, int(op, width)?);
        // SAFETY: both hold `rows` rows of `width` floats (checked above).
        self.timed(op, [rows, width, 0], rows * width * 12, || {
            check(unsafe { ffi::atl_match_magnitude(x.as_mut_ptr(), target.as_ptr(), r, w, floor) })
        })
    }

    fn gaussian_topk(
        &self,
        x: &mut CudaBuffer,
        rows: usize,
        cols: usize,
        stride: usize,
        multiplier: f32,
    ) -> Result<(), BackendError> {
        let op = "gaussian_topk";
        if cols > stride || cols == 0 {
            return Err(BackendError::Shape {
                op,
                detail: format!("{cols} values in rows of {stride}"),
            });
        }
        check_rows(op, rows, stride, &[x.len()])?;
        f32s(op, &[x])?;
        let (r, c, s) = (int(op, rows)?, int(op, cols)?, int(op, stride)?);
        // SAFETY: `x` holds `rows` rows of `stride` floats (checked above).
        self.timed(op, [rows, cols, 0], rows * cols * 12, || {
            check(unsafe { ffi::atl_gaussian_topk(x.as_mut_ptr(), r, c, s, multiplier) })
        })
    }

    fn mul(&self, x: &mut CudaBuffer, y: &CudaBuffer, n: usize) -> Result<(), BackendError> {
        let op = "mul";
        check_rows(op, 1, n, &[x.len(), y.len()])?;
        f32s(op, &[x, y])?;
        let n32 = int(op, n)?;
        // SAFETY: `x` and `y` hold at least `n` floats (checked above).
        self.timed(op, [n, 0, 0], n * 12, || {
            check(unsafe { ffi::atl_mul(x.as_mut_ptr(), y.as_ptr(), n32) })
        })
    }

    fn scale(&self, x: &mut CudaBuffer, n: usize, factor: f32) -> Result<(), BackendError> {
        let op = "scale";
        check_rows(op, 1, n, &[x.len()])?;
        f32s(op, &[x])?;
        let n32 = int(op, n)?;
        // SAFETY: `x` holds at least `n` floats (checked above).
        self.timed(op, [n, 0, 0], n * 8, || {
            check(unsafe { ffi::atl_scale(x.as_mut_ptr(), n32, factor) })
        })
    }

    fn softcap(&self, x: &mut CudaBuffer, n: usize, cap: f32) -> Result<(), BackendError> {
        let op = "softcap";
        check_rows(op, 1, n, &[x.len()])?;
        f32s(op, &[x])?;
        let n32 = int(op, n)?;
        if cap <= 0.0 {
            return Ok(());
        }
        // SAFETY: `x` holds at least `n` floats (checked above).
        self.timed(op, [n, 0, 0], n * 8, || {
            check(unsafe { ffi::atl_softcap(x.as_mut_ptr(), n32, cap) })
        })
    }

    fn activate(&self, x: &mut CudaBuffer, n: usize, act: Activation) -> Result<(), BackendError> {
        let op = "activate";
        check_rows(op, 1, n, &[x.len()])?;
        f32s(op, &[x])?;
        let n32 = int(op, n)?;
        let kind = match act {
            Activation::Relu => 0,
            Activation::Silu => 1,
        };
        // SAFETY: `x` holds at least `n` floats (checked above).
        self.timed(op, [n, 0, 0], n * 8, || {
            check(unsafe { ffi::atl_activate(x.as_mut_ptr(), n32, kind) })
        })
    }

    fn depthwise_conv1d(
        &self,
        x: &CudaBuffer,
        w: &CudaBuffer,
        bias: &CudaBuffer,
        rows: usize,
        channels: usize,
        kernel: usize,
        bounds: &CudaIndices,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "depthwise_conv1d";
        check_depthwise_conv1d(
            x.len(),
            w.len(),
            bias.len(),
            rows,
            channels,
            kernel,
            out.len(),
        )?;
        check_bounds(op, bounds.count(), bounds.limit(), rows)?;
        f32s(op, &[x, w, bias, out])?;
        let (r, c, k) = (int(op, rows)?, int(op, channels)?, int(op, kernel)?);
        // SAFETY: the buffers hold `rows` rows of `channels` (checked above),
        // and every bound is below rows + 1, so every row read is in `x`.
        self.timed(op, [rows, channels, kernel], rows * channels * 8, || {
            check(unsafe {
                ffi::atl_depthwise_conv1d(
                    x.as_ptr(),
                    w.as_ptr(),
                    bias.as_ptr(),
                    bounds.as_ptr(),
                    r,
                    c,
                    k,
                    out.as_mut_ptr(),
                )
            })
        })
    }

    fn depthwise_conv2d(
        &self,
        x: &CudaBuffer,
        w: &CudaBuffer,
        bias: &CudaBuffer,
        conv: Conv2d,
        batch: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "depthwise_conv2d";
        let (rows, cols) =
            check_depthwise_conv2d(x.len(), w.len(), bias.len(), conv, batch, out.len())?;
        f32s(op, &[x, w, bias, out])?;
        let args = [
            batch,
            conv.rows,
            conv.cols,
            conv.channels,
            conv.kernel,
            conv.stride,
            conv.pad[0][0],
            conv.pad[1][0],
            rows,
            cols,
        ]
        .map(|v| int(op, v));
        let [b, r, c, ch, k, st, above, left, orr, oc] = args;
        let (b, r, c, ch, k) = (b?, r?, c?, ch?, k?);
        let (st, above, left, orr, oc) = (st?, above?, left?, orr?, oc?);
        // SAFETY: the shapes were checked against every buffer above.
        self.timed(
            op,
            [batch * rows * cols, conv.channels, conv.kernel],
            out.len() * 8,
            || {
                check(unsafe {
                    ffi::atl_depthwise_conv2d(
                        x.as_ptr(),
                        w.as_ptr(),
                        bias.as_ptr(),
                        b,
                        r,
                        c,
                        ch,
                        k,
                        st,
                        above,
                        left,
                        orr,
                        oc,
                        out.as_mut_ptr(),
                    )
                })
            },
        )
    }

    fn channel_norm(
        &self,
        x: &CudaBuffer,
        rows: usize,
        channels: usize,
        weight: &CudaBuffer,
        bias: &CudaBuffer,
        eps: f32,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "channel_norm";
        check_channel_norm(x.len(), rows, channels, weight.len(), bias.len(), out.len())?;
        f32s(op, &[x, weight, bias, out])?;
        let (r, c) = (int(op, rows)?, int(op, channels)?);
        // SAFETY: x and out hold `rows` rows of `channels`, weight and bias
        // `channels` values (checked above).
        self.timed(op, [rows, channels, 0], rows * channels * 12, || {
            check(unsafe {
                ffi::atl_channel_norm(
                    x.as_ptr(),
                    r,
                    c,
                    weight.as_ptr(),
                    bias.as_ptr(),
                    eps,
                    out.as_mut_ptr(),
                )
            })
        })
    }

    fn grouped_conv1d(
        &self,
        x: &CudaBuffer,
        w: &CudaBuffer,
        bias: &CudaBuffer,
        rows: usize,
        channels: usize,
        groups: usize,
        kernel: usize,
        bounds: &CudaIndices,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "grouped_conv1d";
        check_grouped_conv1d(
            x.len(),
            w.len(),
            bias.len(),
            rows,
            channels,
            groups,
            kernel,
            out.len(),
        )?;
        check_bounds(op, bounds.count(), bounds.limit(), rows)?;
        f32s(op, &[x, w, bias, out])?;
        let (r, c, g, k) = (
            int(op, rows)?,
            int(op, channels)?,
            int(op, groups)?,
            int(op, kernel)?,
        );
        // SAFETY: the buffers hold `rows` rows of `channels` and the weights
        // (checked above); every bound is below rows + 1.
        self.timed(op, [rows, channels, kernel], rows * channels * 8, || {
            check(unsafe {
                ffi::atl_grouped_conv1d(
                    x.as_ptr(),
                    w.as_ptr(),
                    bias.as_ptr(),
                    bounds.as_ptr(),
                    r,
                    c,
                    g,
                    k,
                    out.as_mut_ptr(),
                )
            })
        })
    }

    fn lstm_cell(
        &self,
        gates: &CudaBuffer,
        rows: usize,
        hidden: usize,
        c: &mut CudaBuffer,
        h: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "lstm_cell";
        check_lstm_cell(gates.len(), c.len(), h.len(), rows, hidden)?;
        f32s(op, &[gates, c, h])?;
        let (r32, h32) = (int(op, rows)?, int(op, hidden)?);
        // SAFETY: the buffers hold `rows` rows of 4·hidden and hidden floats
        // (checked above).
        self.timed(op, [rows, hidden, 0], rows * hidden * 28, || {
            check(unsafe {
                ffi::atl_lstm_cell(gates.as_ptr(), r32, h32, c.as_mut_ptr(), h.as_mut_ptr())
            })
        })
    }

    fn rel_pos_attention(
        &self,
        qkv: &CudaBuffer,
        p: &CudaBuffer,
        u: &CudaBuffer,
        v: &CudaBuffer,
        a: RelPosAttention,
        bounds: &CudaIndices,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "rel_pos_attention";
        check_rel_pos_attention(qkv.len(), p.len(), u.len(), v.len(), a, out.len())?;
        check_bounds(op, bounds.count(), bounds.limit(), a.rows)?;
        f32s(op, &[qkv, p, u, v, out])?;
        // A window holds at most centre + 1 rows (its distances must be in
        // the table): that many scores go to shared memory.
        let max_window = a.centre() + 1;
        let args = [a.rows, a.heads, a.head_dim, a.centre(), max_window].map(|x| int(op, x));
        let [rows, heads, dim, centre, window] = args;
        let (rows, heads, dim, centre, window) = (rows?, heads?, dim?, centre?, window?);
        // SAFETY: the buffers hold their rows (checked above); every bound is
        // a row below rows + 1, and windows of at most centre + 1 rows keep
        // every position row inside the table. The kernel refuses windows
        // past its shared memory and heads past its registers.
        self.timed(op, [a.rows, a.heads, max_window], qkv.len() * 4, || {
            check(unsafe {
                ffi::atl_rel_pos_attention(
                    qkv.as_ptr(),
                    p.as_ptr(),
                    u.as_ptr(),
                    v.as_ptr(),
                    bounds.as_ptr(),
                    rows,
                    heads,
                    dim,
                    centre,
                    window,
                    a.cap,
                    out.as_mut_ptr(),
                )
            })
        })
    }

    fn sigmoid_mul(
        &self,
        x: &mut CudaBuffer,
        gate: &CudaBuffer,
        n: usize,
    ) -> Result<(), BackendError> {
        let op = "sigmoid_mul";
        check_sigmoid_mul(x.len(), gate.len(), n)?;
        f32s(op, &[x, gate])?;
        let n32 = int(op, n)?;
        // SAFETY: both buffers hold at least `n` floats (checked above).
        self.timed(op, [n, 0, 0], n * 12, || {
            check(unsafe { ffi::atl_sigmoid_mul(x.as_mut_ptr(), gate.as_ptr(), n32) })
        })
    }

    fn conv1d_silu(
        &self,
        input: &CudaBuffer,
        net: DeltaNet,
        weight: &CudaBuffer,
        spans: &CudaIndices,
        rows: usize,
        state: &mut CudaBuffer,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "conv1d_silu";
        f32s(op, &[input, weight, state, out])?;
        // The spans' values are on the device: the kernel clamps every chunk
        // to `rows` and skips a slot beyond the state.
        let slots = check_conv1d(net, input.len(), weight.len(), state.len(), rows, out.len())?;
        let n_spans = spans.count() / SPAN;
        let (w, c, k) = (
            int(op, net.in_width())?,
            int(op, net.conv_dim())?,
            int(op, net.conv_kernel)?,
        );
        let (n, sl, mr) = (int(op, n_spans)?, int(op, slots)?, int(op, rows)?);
        // Chunks have at least a row each: as many as rows are one each.
        let one_token = n_spans == rows;
        let bytes = rows * net.conv_dim() * 8;
        // SAFETY: the kernel reads rows below `rows` of `input` and
        // writes those of `out`, and only slots below `slots` of `state`,
        // whose sizes were checked above.
        self.timed(op, [n_spans, net.conv_dim(), 0], bytes, || {
            check(unsafe {
                ffi::atl_conv1d_silu(
                    input.as_ptr(),
                    w,
                    c,
                    k,
                    weight.as_ptr(),
                    spans.as_ptr(),
                    n,
                    sl,
                    mr,
                    one_token as i32,
                    state.as_mut_ptr(),
                    out.as_mut_ptr(),
                )
            })
        })
    }

    fn rg_lru(
        &self,
        x: &CudaBuffer,
        lru: RgLru,
        w: RgLruWeights<'_, CudaBuffer>,
        spans: &CudaIndices,
        rows: usize,
        conv_state: &mut CudaBuffer,
        state: &mut CudaBuffer,
        scratch: &mut CudaBuffer,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "rg_lru";
        let all = [w.conv, w.conv_bias, w.gates, w.gate_bias, w.decay];
        f32s(op, &all)?;
        f32s(op, &[x, conv_state, state, scratch, out])?;
        let weights = all.map(DeviceBuffer::len);
        let (own, states) = ([x.len(), out.len()], [conv_state.len(), state.len()]);
        // The spans' values are on the device: the kernels clamp every chunk
        // to `rows` and skip a slot beyond the state.
        let slots = check_rg_lru(lru, rows, own, weights, states, scratch.len())?;
        let n_spans = spans.count() / SPAN;
        let (d, blocks, taps) = (
            int(op, lru.width)?,
            int(op, lru.blocks)?,
            int(op, lru.taps)?,
        );
        let (n, sl, r) = (int(op, n_spans)?, int(op, slots)?, int(op, rows)?);
        // SAFETY: the kernels read rows below `rows` of `x` and write those of
        // `scratch` and `out`, and only slots below `slots` of the states,
        // whose sizes, and the weights', were checked above.
        self.timed(
            op,
            [n_spans, lru.width, rows],
            rows * lru.width * 32,
            || {
                check(unsafe {
                    ffi::atl_rg_lru(
                        x.as_ptr(),
                        d,
                        blocks,
                        taps,
                        w.conv.as_ptr(),
                        w.conv_bias.as_ptr(),
                        w.gates.as_ptr(),
                        w.gate_bias.as_ptr(),
                        w.decay.as_ptr(),
                        spans.as_ptr(),
                        n,
                        sl,
                        r,
                        conv_state.as_mut_ptr(),
                        state.as_mut_ptr(),
                        scratch.as_mut_ptr(),
                        out.as_mut_ptr(),
                    )
                })
            },
        )
    }

    fn gated_delta_rule(
        &self,
        conv: &CudaBuffer,
        input: &CudaBuffer,
        net: DeltaNet,
        a_log: &CudaBuffer,
        dt_bias: &CudaBuffer,
        spans: &CudaIndices,
        rows: usize,
        state: &mut CudaBuffer,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "gated_delta_rule";
        f32s(op, &[conv, input, a_log, dt_bias, state, out])?;
        check_delta_rule(
            net,
            conv.len(),
            input.len(),
            a_log.len(),
            dt_bias.len(),
            rows,
            out.len(),
        )?;
        let slots = state.len() / deltanet::state_len(net);
        if !(net.k_dim.is_multiple_of(16) && net.k_dim <= 128 && net.v_dim <= 1024) {
            return Err(BackendError::Shape {
                op,
                detail: format!("key heads of 16 to 128 in steps of 16, not {:?}", net),
            });
        }
        let n_spans = spans.count() / SPAN;
        let (w, nk, nv) = (
            int(op, net.in_width())?,
            int(op, net.n_k_heads)?,
            int(op, net.n_v_heads)?,
        );
        let (dk, dv) = (int(op, net.k_dim)?, int(op, net.v_dim)?);
        let (n, sl, mr) = (int(op, n_spans)?, int(op, slots)?, int(op, rows)?);
        // Chunks have at least a row each: as many as rows are one each.
        let one_token = n_spans == rows;
        let bytes = n_spans * deltanet::step_bytes(net, one_token);
        // SAFETY: as conv1d_silu: rows clamped to `rows`, which every buffer
        // holds, slots below `slots` of `state`, sizes checked above.
        self.timed(
            op,
            [n_spans, net.n_v_heads, net.k_dim * net.v_dim],
            bytes,
            || {
                check(unsafe {
                    ffi::atl_gated_delta_rule(
                        conv.as_ptr(),
                        input.as_ptr(),
                        w,
                        nk,
                        nv,
                        dk,
                        dv,
                        i32::from(net.tiled),
                        a_log.as_ptr(),
                        dt_bias.as_ptr(),
                        spans.as_ptr(),
                        n,
                        sl,
                        mr,
                        one_token as i32,
                        i32::from(net.half_state),
                        state.as_mut_ptr(),
                        out.as_mut_ptr(),
                    )
                })
            },
        )
    }

    fn recurrent_state_len(&self, net: DeltaNet) -> usize {
        deltanet::state_len(net)
    }

    fn gated_rms_norm(
        &self,
        x: &CudaBuffer,
        input: &CudaBuffer,
        net: DeltaNet,
        weight: &CudaBuffer,
        eps: f32,
        rows: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "gated_rms_norm";
        check_gated_rms_norm(net, x.len(), input.len(), weight.len(), rows, out.len())?;
        f32s(op, &[x, input, weight, out])?;
        int(op, rows * net.value_dim())?;
        let (w, z, nv, dv) = (
            int(op, net.in_width())?,
            int(op, net.z_at())?,
            int(op, net.n_v_heads)?,
            int(op, net.v_dim)?,
        );
        let r = int(op, rows)?;
        // SAFETY: `x` and `out` hold `rows` rows of value_dim and `input`
        // rows of in_width (checked above).
        self.timed(
            op,
            [rows, net.value_dim(), 0],
            rows * net.value_dim() * 12,
            || {
                check(unsafe {
                    ffi::atl_gated_rms_norm(
                        x.as_ptr(),
                        input.as_ptr(),
                        w,
                        z,
                        nv,
                        dv,
                        weight.as_ptr(),
                        eps,
                        r,
                        i32::from(net.sigmoid_gate),
                        out.as_mut_ptr(),
                    )
                })
            },
        )
    }

    fn stream_norm(
        &self,
        x: &CudaBuffer,
        s: Streams,
        weight: &CudaBuffer,
        eps: f32,
        rows: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "stream_norm";
        check_stream_norm(s, rows, weight.len(), &[x.len(), out.len()])?;
        f32s(op, &[x, weight, out])?;
        let (k, d, r) = (int(op, s.count)?, int(op, s.width)?, int(op, rows)?);
        // SAFETY: `x` and `out` hold `rows` rows of streams and `weight` one
        // (checked above).
        self.timed(op, [rows, s.count, s.width], rows * s.values() * 8, || {
            check(unsafe {
                ffi::atl_stream_norm(x.as_ptr(), k, d, weight.as_ptr(), eps, r, out.as_mut_ptr())
            })
        })
    }

    fn add_streams(
        &self,
        x: &mut CudaBuffer,
        y: &CudaBuffer,
        gains: &CudaBuffer,
        at: usize,
        stride: usize,
        s: Streams,
        rows: usize,
    ) -> Result<(), BackendError> {
        let op = "add_streams";
        check_add_streams(s, rows, [x.len(), y.len(), gains.len()], [at, stride])?;
        f32s(op, &[x, y, gains])?;
        let (k, d, r) = (int(op, s.count)?, int(op, s.width)?, int(op, rows)?);
        let (at, stride) = (int(op, at)?, int(op, stride)?);
        // SAFETY: `x` holds `rows` rows of streams, `y` of one stream and
        // `gains` of `stride` values, a stream's within them (checked above).
        // Without weights nothing else is read or written.
        self.timed(op, [rows, s.count, s.width], rows * s.values() * 8, || {
            check(unsafe {
                ffi::atl_add_streams(
                    x.as_mut_ptr(),
                    y.as_ptr(),
                    gains.as_ptr(),
                    at,
                    stride,
                    k,
                    d,
                    std::ptr::null(),
                    0.0,
                    r,
                    std::ptr::null_mut(),
                )
            })
        })
    }

    fn add_streams_norm(
        &self,
        x: &mut CudaBuffer,
        y: &CudaBuffer,
        gains: &CudaBuffer,
        at: usize,
        stride: usize,
        s: Streams,
        weight: &CudaBuffer,
        eps: f32,
        rows: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "add_streams_norm";
        check_add_streams(s, rows, [x.len(), y.len(), gains.len()], [at, stride])?;
        check_stream_norm(s, rows, weight.len(), &[x.len(), out.len()])?;
        f32s(op, &[x, y, gains, weight, out])?;
        let (k, d, r) = (int(op, s.count)?, int(op, s.width)?, int(op, rows)?);
        let (at, stride) = (int(op, at)?, int(op, stride)?);
        // SAFETY: as in `add_streams`; `weight` holds a row of streams and
        // `out` `rows` of them (checked above).
        self.timed(op, [rows, s.count, s.width], rows * s.values() * 16, || {
            check(unsafe {
                ffi::atl_add_streams(
                    x.as_mut_ptr(),
                    y.as_ptr(),
                    gains.as_ptr(),
                    at,
                    stride,
                    k,
                    d,
                    weight.as_ptr(),
                    eps,
                    r,
                    out.as_mut_ptr(),
                )
            })
        })
    }

    fn stream_rank(
        &self,
        low: &CudaBuffer,
        rank: usize,
        stride: usize,
        count: usize,
        rows: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "stream_rank";
        check_stream_rank([rank, stride], rows, low.len(), out.len())?;
        f32s(op, &[low, out])?;
        int(op, rows * rank)?;
        let (n, st) = (int(op, rank)?, int(op, stride)?);
        let (k, r) = (int(op, count)?, int(op, rows)?);
        // SAFETY: `low` holds `rows` rows of `stride` values and `out` of
        // `rank` (checked above).
        self.timed(op, [rows, rank, 0], rows * rank * 8, || {
            check(unsafe { ffi::atl_stream_rank(low.as_ptr(), n, st, k, r, out.as_mut_ptr()) })
        })
    }

    fn mix_streams(
        &self,
        gate: &CudaBuffer,
        x: &CudaBuffer,
        s: Streams,
        rows: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "mix_streams";
        check_mix_streams(s, rows, [gate.len(), x.len(), out.len()])?;
        f32s(op, &[gate, x, out])?;
        int(op, rows * s.width)?;
        let (k, d, r) = (int(op, s.count)?, int(op, s.width)?, int(op, rows)?);
        // SAFETY: `gate` and `x` hold `rows` rows of streams and `out` of one
        // (checked above).
        self.timed(op, [rows, s.count, s.width], rows * s.values() * 8, || {
            check(unsafe {
                ffi::atl_mix_streams(gate.as_ptr(), x.as_ptr(), k, d, r, out.as_mut_ptr())
            })
        })
    }

    fn gate_streams(
        &self,
        key: &CudaBuffer,
        query: &CudaBuffer,
        value: &CudaBuffer,
        s: Streams,
        rows: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "gate_streams";
        check_gate_streams(s, rows, [key.len(), query.len(), value.len(), out.len()])?;
        f32s(op, &[key, query, value, out])?;
        let (k, d, r) = (int(op, s.count)?, int(op, s.width)?, int(op, rows)?);
        // SAFETY: `key`, `query` and `out` hold `rows` rows of streams and
        // `value` of one (checked above).
        self.timed(op, [rows, s.count, s.width], rows * s.values() * 16, || {
            check(unsafe {
                ffi::atl_gate_streams(
                    key.as_ptr(),
                    query.as_ptr(),
                    value.as_ptr(),
                    k,
                    d,
                    r,
                    out.as_mut_ptr(),
                )
            })
        })
    }

    fn add_causal_conv1d(
        &self,
        x: &CudaBuffer,
        weight: &CudaBuffer,
        conv: CausalConv,
        spans: &CudaIndices,
        rows: usize,
        state: &mut CudaBuffer,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "add_causal_conv1d";
        let lens = [x.len(), weight.len(), state.len(), out.len()];
        let slots = check_causal_conv1d(conv, rows, lens)?;
        f32s(op, &[x, weight, state, out])?;
        let (c, k, d) = (
            int(op, conv.channels)?,
            int(op, conv.kernel)?,
            int(op, conv.dilation)?,
        );
        let (n, sl, r) = (
            int(op, spans.count() / SPAN)?,
            int(op, slots)?,
            int(op, rows)?,
        );
        let bytes = rows * conv.channels * 4 * (conv.kernel + 2);
        // SAFETY: `x` and `out` hold `rows` rows of the channels, `weight`
        // the taps of each (checked above). The spans' values are on the
        // device: the kernel clamps every chunk to `rows` and skips a slot
        // that is not below `slots`.
        self.timed(op, [rows, conv.channels, conv.kernel], bytes, || {
            check(unsafe {
                ffi::atl_add_causal_conv1d(
                    x.as_ptr(),
                    weight.as_ptr(),
                    c,
                    k,
                    d,
                    spans.as_ptr(),
                    n,
                    sl,
                    r,
                    state.as_mut_ptr(),
                    out.as_mut_ptr(),
                )
            })
        })
    }

    fn index_keys(
        &self,
        qk: &CudaBuffer,
        index: &BlockIndex,
        weight: &CudaBuffer,
        eps: f32,
        theta: f32,
        positions: &CudaIndices,
        touches: &CudaIndices,
        entries: &CudaIndices,
        sums: &mut CudaBuffer,
        cache: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "index_keys";
        let slots = check_index_sizes(
            index,
            [qk.len(), weight.len(), sums.len(), cache.len()],
            positions.count(),
            touches.count(),
            (entries.count(), entries.limit()),
        )?;
        f32s(op, &[qk, weight, sums])?;
        let half = halves_or_floats(op, cache)?;
        let (w, dim) = (int(op, index.width())?, int(op, index.dim)?);
        let (rotary, block) = (int(op, index.rotary)?, int(op, index.block)?);
        let (r, n) = (int(op, positions.count())?, int(op, entries.count())?);
        let sl = int(op, slots)?;
        let bytes = positions.count() * index.dim * 4;
        // SAFETY: `qk` holds a row for each position, `weight` a head, and
        // every entry is a place in `cache` (checked above). What the touches
        // say is on the device: the kernel skips one whose rows or slot are
        // not within `r` and `sl`.
        self.timed(op, [positions.count(), index.dim, 0], bytes, || {
            check(unsafe {
                ffi::atl_index_keys(
                    qk.as_ptr(),
                    w,
                    dim,
                    rotary,
                    block,
                    weight.as_ptr(),
                    eps,
                    theta,
                    positions.as_ptr(),
                    r,
                    touches.as_ptr(),
                    entries.as_ptr(),
                    n,
                    sl,
                    sums.as_mut_ptr(),
                    cache.raw_mut(),
                    half,
                )
            })
        })
    }

    fn pick_blocks(
        &self,
        qk: &CudaBuffer,
        index: &BlockIndex,
        weight: &CudaBuffer,
        eps: f32,
        theta: f32,
        positions: &CudaIndices,
        cache: &CudaBuffer,
        p: &PagedAttention,
        page_table: &CudaIndices,
        seq_lens: &CudaIndices,
        tiles: &CudaIndices,
        scores: &mut CudaBuffer,
        table: &mut CudaIndices,
        lens: &mut CudaIndices,
    ) -> Result<(), BackendError> {
        const { assert!(attunellm_core::PICK_ROWS == 256, "PICK_ROWS in blocks.cu") };
        let op = "pick_blocks";
        let limits = check_pick_blocks(
            index,
            p,
            [qk.len(), weight.len(), cache.len(), scores.len()],
            positions,
            page_table,
            seq_lens,
            tiles,
            [table.capacity(), lens.capacity()],
        )?;
        f32s(op, &[qk, weight, scores])?;
        let half = halves_or_floats(op, cache)?;
        let rows = seq_lens.count();
        let blocks = p.max_len().div_ceil(index.block);
        let (w, heads, dim) = (
            int(op, index.width())?,
            int(op, index.heads)?,
            int(op, index.dim)?,
        );
        let (rotary, block) = (int(op, index.rotary)?, int(op, index.block)?);
        let (picks, r, stride) = (int(op, index.picks())?, int(op, rows)?, int(op, blocks)?);
        let (per_page, max_pages) = (int(op, p.page_size / index.block)?, int(op, p.max_pages)?);
        let n_tiles = int(op, tiles.count() / 2)?;
        let read = tiles.count() / 2 * blocks * index.dim * if half == 1 { 2 } else { 4 };
        // SAFETY: `qk` holds a row for each length and position, the page
        // table a row of pages for each, every page's keys in `cache`, and
        // `scores` a score a block for as many rows as go at once; `table` and
        // `lens` have room for every row's (checked above). The kernel keeps
        // a tile to `r` rows, and a text to `stride` blocks.
        self.timed(op, [rows, blocks, index.heads], read, || {
            check(unsafe {
                ffi::atl_pick_blocks(
                    qk.as_ptr(),
                    w,
                    heads,
                    dim,
                    rotary,
                    block,
                    picks,
                    weight.as_ptr(),
                    eps,
                    theta,
                    positions.as_ptr(),
                    cache.raw(),
                    half,
                    page_table.as_ptr(),
                    per_page,
                    max_pages,
                    seq_lens.as_ptr(),
                    r,
                    tiles.as_ptr(),
                    n_tiles,
                    scores.as_mut_ptr(),
                    stride,
                    table.as_mut_ptr(),
                    lens.as_mut_ptr(),
                )
            })
        })?;
        // Places the page table has, which is checked; and at most the picks
        // and an unfinished block.
        table.set_in_use(rows * index.entries(), limits[0]);
        lens.set_in_use(rows, limits[1]);
        Ok(())
    }

    fn geglu(
        &self,
        gate_up: &CudaBuffer,
        ff: usize,
        rows: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "geglu";
        check_swiglu(gate_up.len(), ff, rows, out.len())?;
        let (in_half, out_half) = (half_or_float(op, gate_up)?, half_or_float(op, out)?);
        int(op, rows * ff * 2)?;
        let (f, r) = (int(op, ff)?, int(op, rows)?);
        // SAFETY: `gate_up` holds `rows` rows of 2 × ff and `out` rows of ff.
        self.timed(
            op,
            [rows, ff, 0],
            rows * ff * (2 * gate_up.dtype().bytes() + out.dtype().bytes()),
            || {
                check(unsafe {
                    ffi::atl_geglu(gate_up.raw(), in_half, f, r, out.raw_mut(), out_half)
                })
            },
        )
    }

    fn swiglu(
        &self,
        gate_up: &CudaBuffer,
        ff: usize,
        rows: usize,
        out: &mut CudaBuffer,
    ) -> Result<(), BackendError> {
        let op = "swiglu";
        check_swiglu(gate_up.len(), ff, rows, out.len())?;
        let (in_half, out_half) = (half_or_float(op, gate_up)?, half_or_float(op, out)?);
        int(op, rows * ff * 2)?;
        let (f, r) = (int(op, ff)?, int(op, rows)?);
        // SAFETY: `gate_up` holds `rows` rows of 2 × ff and `out` rows of ff.
        self.timed(
            op,
            [rows, ff, 0],
            rows * ff * (2 * gate_up.dtype().bytes() + out.dtype().bytes()),
            || {
                check(unsafe {
                    ffi::atl_swiglu(gate_up.raw(), in_half, f, r, out.raw_mut(), out_half)
                })
            },
        )
    }

    fn add_in_place(
        &self,
        x: &mut CudaBuffer,
        y: &CudaBuffer,
        n: usize,
    ) -> Result<(), BackendError> {
        check_rows("add_in_place", 1, n, &[x.len(), y.len()])?;
        f32s("add_in_place", &[x, y])?;
        let n = int("add_in_place", n)?;
        // SAFETY: both buffers hold at least `n` floats (checked above).
        self.timed("add_in_place", [n as usize, 0, 0], n as usize * 12, || {
            check(unsafe { ffi::atl_add_in_place(x.as_mut_ptr(), y.as_ptr(), n) })
        })
    }

    fn write_kv(
        &self,
        k: &CudaBuffer,
        v: &CudaBuffer,
        kv_dim: usize,
        slots: &CudaIndices,
        k_cache: &mut CudaBuffer,
        v_cache: &mut CudaBuffer,
        cache_dtype: Dtype,
    ) -> Result<(), BackendError> {
        let rows = slots.count();
        let (kv_type, _) = caches_are("write_kv", cache_dtype, k_cache, v_cache)?;
        if cache_dtype.has_codes() {
            return Err(BackendError::Shape {
                op: "write_kv",
                detail: "an int8 cache is written by heads: rope_write_kv".to_string(),
            });
        }
        f32s("write_kv", &[k, v])?;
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
        self.timed(
            "write_kv",
            [rows, kv_dim, 0],
            rows * kv_dim * (8 + 2 * cache_dtype.bytes()),
            || {
                check(unsafe {
                    ffi::atl_write_kv(
                        k.as_ptr(),
                        v.as_ptr(),
                        dim,
                        slots.as_ptr(),
                        r,
                        k_cache.raw_mut(),
                        v_cache.raw_mut(),
                        kv_type,
                    )
                })
            },
        )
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
        let batch = p.rows(seq_lens.count())?;
        let (kv_type, scales_at) = caches_are("paged_attention", p.kv_dtype, k_cache, v_cache)?;
        cache_heads_are("paged_attention", k_cache, p.head_dim)?;
        f32s("paged_attention", &[q, scores, out])?;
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
        if !p.supported() {
            return Err(BackendError::Shape {
                op,
                detail: format!("{:?} cannot run {:?}", p.kernel, p),
            });
        }
        let kernel = match p.kernel {
            AttentionKernel::Reference => 0,
            AttentionKernel::Grouped => 1,
            AttentionKernel::SplitKv => 2,
            AttentionKernel::Tiled => 3,
            AttentionKernel::FlashDecode => 4,
            AttentionKernel::BatchDecode => 5,
            AttentionKernel::TensorDecode => 6,
            AttentionKernel::TensorPrefill => 7,
        };
        let splits = match p.kernel {
            // As many splits per row as the scratch holds for these rows (at
            // least one: check_paged_attention proved scratch(rows) fits).
            AttentionKernel::FlashDecode
            | AttentionKernel::BatchDecode
            | AttentionKernel::TensorDecode => {
                let per_split = (batch * p.n_heads * (p.head_dim + 2)).max(1);
                p.flash_splits().min(scores.len() / per_split).max(1)
            }
            _ => p.splits(),
        };
        let (splits, tile_rows) = (int(op, splits)?, int(op, p.tile_rows())?);
        let n_tiles = int(op, tiles.count() / 2)?;
        // The kernels take ranges for a window below 0.
        let window = match p.rules.ranged {
            true => -1,
            false => int(op, p.rules.window)?,
        };
        self.captured(|| {
            let numbers = [
                ("heads", heads),
                ("kv_heads", kv_heads),
                ("dim", dim),
                ("page_size", page_size),
                ("max_pages", max_pages),
                ("rows", b),
                ("kernel", kernel),
                ("splits", splits),
                ("n_tiles", n_tiles),
                ("tile_rows", tile_rows),
                ("kv_type", kv_type),
                ("window", window),
            ];
            let mut numbers: Vec<_> = numbers.map(|(k, v)| (k, f64::from(v))).into();
            numbers.push(("k_scales_at", scales_at[0] as f64));
            numbers.push(("v_scales_at", scales_at[1] as f64));
            numbers.push(("scratch", scores.len() as f64));
            numbers.push(("softcap", f64::from(p.rules.softcap)));
            numbers.push(("scale", f64::from(p.rules.scale)));
            let words = |i: &CudaIndices| (i.as_ptr().cast(), i.count() * size_of::<u32>());
            let (table, lens, tiles) = (words(page_table), words(seq_lens), words(tiles));
            let parts = vec![
                ("q", q.raw(), batch * p.n_heads * p.head_dim * 4),
                ("k", k_cache.raw(), k_cache.bytes()),
                ("v", v_cache.raw(), v_cache.bytes()),
                ("table", table.0, table.1),
                ("lens", lens.0, lens.1),
                ("tiles", tiles.0, tiles.1),
            ];
            let name = format!("attention-{kv_heads}x{dim}-{window}-{batch}");
            (name, numbers, parts)
        })?;
        // SAFETY: check_paged_attention proved every buffer is large enough
        // for this shape and kernel (including the split-KV scratch), every
        // page id names a page inside both caches, with ranges the starts
        // stand after the lengths (`rows`), no sequence is longer than
        // its row of the page table, the heads group evenly, and the kernel
        // supports the shape. The tiled kernel clamps every tile to the rows
        // and to `tile_rows`, so tile values cannot reach past a buffer.
        self.timed(
            "attention",
            [batch, p.kernel as usize, p.max_pages * p.page_size],
            q.len() * 8,
            || {
                check(unsafe {
                    ffi::atl_paged_attention(
                        q.as_ptr(),
                        k_cache.raw(),
                        v_cache.raw(),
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
                        kv_type,
                        scales_at[0],
                        scales_at[1],
                        window,
                        p.rules.softcap,
                        p.rules.scale,
                    )
                })
            },
        )
    }

    fn argmax_rows(
        &self,
        logits: &CudaBuffer,
        vocab: usize,
        rows: usize,
        out: &mut CudaIndices,
    ) -> Result<(), BackendError> {
        let limit = check_argmax(logits.len(), vocab, rows, out.capacity())?;
        f32s("argmax_rows", &[logits])?;
        let op = "argmax_rows";
        let (v, r) = (int(op, vocab)?, int(op, rows)?);
        // SAFETY: `logits` holds `rows` rows of `vocab` and `out` has room for
        // `rows` indices (checked above).
        self.timed("argmax", [rows, vocab, 0], rows * vocab * 4, || {
            check(unsafe { ffi::atl_argmax_rows(logits.as_ptr(), v, r, out.as_mut_ptr()) })
        })?;
        // Each result is an index into a row, so below `vocab`.
        out.set_in_use(rows, limit);
        Ok(())
    }

    fn rank_rows(
        &self,
        logits: &mut CudaBuffer,
        vocab: usize,
        plan: &RankPlan,
        out: &mut Ranked,
    ) -> Result<(), BackendError> {
        const { assert!(LISTED == 512, "ATL_LISTED") };
        check_rank(logits.len(), vocab, plan)?;
        f32s("rank_rows", &[logits])?;
        let op = "rank_rows";
        let rows = plan.asks.len();
        let held = plan.masks.len() / mask_words(vocab);
        let (v, r) = (int(op, vocab)?, int(op, rows)?);
        let (m, e) = (int(op, held)?, int(op, plan.edits.len())?);
        out.resize(rows);
        // SAFETY: `logits` holds a row of `vocab` per ask, every ask's mask
        // is one of the `held` in `masks`, every edit is in those rows (checked
        // above), and `out` has a head and LISTED places a row.
        self.timed("rank", [rows, vocab, 0], rows * vocab * 4, || {
            check(unsafe {
                ffi::atl_rank_rows(
                    logits.as_mut_ptr(),
                    v,
                    r,
                    plan.asks.as_ptr(),
                    plan.masks.as_ptr(),
                    m,
                    plan.edits.as_ptr(),
                    e,
                    out.heads.as_mut_ptr(),
                    out.lists.as_mut_ptr(),
                )
            })
        })
    }
}
