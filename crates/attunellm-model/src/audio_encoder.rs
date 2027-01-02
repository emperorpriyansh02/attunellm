//! What the encoders of sound and pictures share (Whisper's, Qwen3-ASR's
//! audio tower, SigLIP's vision tower):
//! pre-norm Transformer layers over windows of rows, where every row of a
//! window attends to every row of it and to no other. The attention is the
//! decoders' paged attention, each window on pages of its own in a cache that
//! lives for one step, every row's length its window's.

use attunellm_core::{
    AttentionKernel, Backend, DeviceBuffer, Dtype, PagedAttention, QkvLayout, QkvPrep,
    attention_tiles,
};

use crate::error::ModelError;
use crate::llama::SCRATCH_ROWS;

/// Tokens per page of the per-step cache (and of Whisper's cross-attention
/// cache).
pub const PAGE: usize = 16;

/// The kernels to try, in order, when the planned one cannot run a step.
const FALLBACKS: [AttentionKernel; 4] = [
    AttentionKernel::Tiled,
    AttentionKernel::BatchDecode,
    AttentionKernel::FlashDecode,
    AttentionKernel::Reference,
];

/// One pre-norm encoder layer's weights (`T` = host vectors or device
/// buffers).
#[derive(Clone, Debug)]
pub struct EncoderLayer<T> {
    pub ln1: (T, T),
    /// Query, key and value projections stacked, [3·d][d].
    pub wqkv: T,
    /// Their biases (Whisper's key bias is zero).
    pub bqkv: T,
    pub wo: T,
    pub bo: T,
    pub ln2: (T, T),
    pub fc1: T,
    pub b1: T,
    pub fc2: T,
    pub b2: T,
}

/// Attention scratch for steps of up to `rows` rows over sequences of up to
/// `max_pages` pages: every kernel's need, the row-hungry ones counted for at
/// most `SCRATCH_ROWS` rows. `heads`: of the queries, and of the keys and
/// values.
pub(crate) fn scratch(
    heads: [usize; 2],
    head_dim: usize,
    page_size: usize,
    max_pages: usize,
    rows: usize,
) -> usize {
    AttentionKernel::ALL
        .into_iter()
        .filter_map(|kernel| {
            let p = PagedAttention {
                n_heads: heads[0],
                n_kv_heads: heads[1],
                head_dim,
                page_size,
                max_pages,
                kernel,
                kv_dtype: Dtype::F32,
                rules: Default::default(),
            };
            match kernel {
                AttentionKernel::Reference
                | AttentionKernel::Grouped
                | AttentionKernel::SplitKv => p.scratch(rows.min(SCRATCH_ROWS)),
                _ => p.scratch(rows),
            }
        })
        .max()
        .unwrap_or(0)
        .max(1)
}

/// `shape` run with `wanted` if that kernel can run it for `rows` rows within
/// `room` scratch values, else with the first of `FALLBACKS` that can.
pub(crate) fn fit(
    shape: PagedAttention,
    wanted: AttentionKernel,
    rows: usize,
    room: usize,
) -> Result<PagedAttention, ModelError> {
    std::iter::once(wanted)
        .chain(FALLBACKS)
        .map(|kernel| PagedAttention { kernel, ..shape })
        .find(|p| p.supported() && p.scratch(rows).is_some_and(|need| need <= room))
        .ok_or_else(|| {
            ModelError::Batch(format!(
                "no attention kernel fits {rows} rows in {room} scratch values"
            ))
        })
}

#[derive(Default)]
struct Host {
    zeros: Vec<u32>,
    slots: Vec<u32>,
    table: Vec<u32>,
    lens: Vec<u32>,
    tiles: Vec<u32>,
}

/// The buffers of pre-norm layers over up to `rows` rows in windows of up
/// to `max_window` rows. The layers read `h` and leave their output, after
/// the final norm, in `xb`.
pub(crate) struct LayerBuffers<B: Backend> {
    pub h: B::Buffer,
    pub xb: B::Buffer,
    pub qkv: B::Buffer,
    pub q: B::Buffer,
    pub att: B::Buffer,
    pub proj: B::Buffer,
    pub up: B::Buffer,
    scores: B::Buffer,
    k_cache: B::Buffer,
    v_cache: B::Buffer,
    zeros: B::Indices,
    slots: B::Indices,
    table: B::Indices,
    lens: B::Indices,
    tiles: B::Indices,
    shape: PagedAttention,
    pages: usize,
    rows: usize,
    d: usize,
    ffn: usize,
    host: Host,
}

impl<B: Backend> LayerBuffers<B> {
    /// Buffers for `rows` rows of `d` values in at most `windows` windows of
    /// at most `max_window` rows, `heads` heads, a feed-forward of `ffn`;
    /// the keys and values stored as `kv_dtype` (f16 runs the
    /// tensor-prefill kernel).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        b: &B,
        rows: usize,
        windows: usize,
        max_window: usize,
        d: usize,
        heads: usize,
        ffn: usize,
        kv_dtype: Dtype,
    ) -> Result<Self, ModelError> {
        let wide = [d, 3 * d];
        Self::with(
            b,
            [rows, windows, max_window],
            d,
            [heads, d / heads],
            wide,
            ffn,
            kv_dtype,
        )
    }

    /// Buffers for one window of up to `rows` rows of `d` values, whose
    /// queries, keys and values (`heads` of each, and the size of one) are
    /// made apart: `qkv` holds one of the three, for `attend_apart`.
    pub fn apart(
        b: &B,
        rows: usize,
        d: usize,
        [heads, head_dim]: [usize; 2],
        ffn: usize,
        kv_dtype: Dtype,
    ) -> Result<Self, ModelError> {
        Self::apart_in(b, [rows, 1], d, [heads, head_dim], ffn, kv_dtype)
    }

    /// `apart`, for rows in up to so many windows.
    pub fn apart_in(
        b: &B,
        [rows, windows]: [usize; 2],
        d: usize,
        [heads, head_dim]: [usize; 2],
        ffn: usize,
        kv_dtype: Dtype,
    ) -> Result<Self, ModelError> {
        let wide = [heads * head_dim, heads * head_dim];
        Self::with(
            b,
            [rows, windows, rows],
            d,
            [heads, head_dim],
            wide,
            ffn,
            kv_dtype,
        )
    }

    /// `wide`: the values of a row's queries, and of `qkv`.
    fn with(
        b: &B,
        [rows, windows, max_window]: [usize; 3],
        d: usize,
        [heads, head_dim]: [usize; 2],
        wide: [usize; 2],
        ffn: usize,
        kv_dtype: Dtype,
    ) -> Result<Self, ModelError> {
        let max_pages = max_window.div_ceil(PAGE).max(1);
        let pages = rows.div_ceil(PAGE) + windows + 1;
        let shape = PagedAttention {
            n_heads: heads,
            n_kv_heads: heads,
            head_dim,
            page_size: PAGE,
            max_pages,
            kernel: AttentionKernel::Tiled,
            kv_dtype,
            rules: Default::default(),
        };
        Ok(Self {
            h: b.alloc(rows * d)?,
            xb: b.alloc(rows * d)?,
            qkv: b.alloc(rows * wide[1])?,
            q: b.alloc(rows * wide[0])?,
            att: b.alloc(rows * wide[0])?,
            proj: b.alloc(rows * d)?,
            up: b.alloc(rows * ffn)?,
            scores: b.alloc(scratch([heads; 2], head_dim, PAGE, max_pages, rows))?,
            k_cache: b.alloc_as(pages * PAGE * wide[0], kv_dtype)?,
            v_cache: b.alloc_as(pages * PAGE * wide[0], kv_dtype)?,
            zeros: b.alloc_indices(rows)?,
            slots: b.alloc_indices(rows)?,
            table: b.alloc_indices(rows * max_pages)?,
            lens: b.alloc_indices(rows)?,
            tiles: b.alloc_indices(2 * rows)?,
            shape,
            pages,
            rows,
            d,
            ffn,
            host: Host::default(),
        })
    }

    /// Attention of the queries in `q` over `k` and `v`, each ready as it is,
    /// into `att`.
    pub fn attend_apart(
        &mut self,
        b: &B,
        k: &B::Buffer,
        v: &B::Buffer,
        attn: &PagedAttention,
    ) -> Result<(), ModelError> {
        let wide = attn.n_heads * attn.head_dim;
        let dtype = self.shape.kv_dtype;
        b.write_kv(
            k,
            v,
            wide,
            &self.slots,
            &mut self.k_cache,
            &mut self.v_cache,
            dtype,
        )?;
        b.paged_attention(
            &self.q,
            &self.k_cache,
            &self.v_cache,
            attn,
            &self.table,
            &self.lens,
            &self.tiles,
            &mut self.scores,
            &mut self.att,
        )?;
        Ok(())
    }

    /// Writes the indices for `windows`, runs of rows one after another, and
    /// chooses the attention kernel (`wanted` if it fits). Returns the rows.
    pub fn set_windows(
        &mut self,
        b: &B,
        windows: &[usize],
        wanted: AttentionKernel,
    ) -> Result<(usize, PagedAttention), ModelError> {
        let rows: usize = windows.iter().sum();
        let max_pages = self.shape.max_pages;
        let used: usize = windows.iter().map(|w| w.div_ceil(PAGE)).sum();
        if rows == 0 || rows > self.rows || used > self.pages {
            return Err(ModelError::Batch(format!(
                "{rows} encoder rows in {} windows; room for {} rows",
                windows.len(),
                self.rows
            )));
        }
        if let Some(w) = windows.iter().find(|&&w| w.div_ceil(PAGE) > max_pages) {
            return Err(ModelError::Batch(format!(
                "an encoder window of {w} rows, at most {} allowed",
                max_pages * PAGE
            )));
        }
        let h = &mut self.host;
        for v in [&mut h.zeros, &mut h.slots, &mut h.table, &mut h.lens] {
            v.clear();
        }
        let mut page = 0;
        for &w in windows {
            let n = w.div_ceil(PAGE);
            for t in 0..w {
                h.zeros.push(0);
                h.slots.push(((page + t / PAGE) * PAGE + t % PAGE) as u32);
                h.table.extend((page..page + n).map(|p| p as u32));
                h.table.resize(h.table.len() + max_pages - n, 0);
                h.lens.push(w as u32);
            }
            page += n;
        }
        let attn = fit(self.shape, wanted, rows, self.scores.len())?;
        attention_tiles(windows.iter().copied(), attn.tile_rows(), &mut h.tiles);
        let total = self.pages as u32;
        b.write_indices(&h.zeros, 1, &mut self.zeros)?;
        b.write_indices(&h.slots, total * PAGE as u32, &mut self.slots)?;
        b.write_indices(&h.table, total, &mut self.table)?;
        b.write_indices(&h.lens, (max_pages * PAGE) as u32 + 1, &mut self.lens)?;
        b.write_indices(&h.tiles, rows as u32 + 1, &mut self.tiles)?;
        Ok((rows, attn))
    }

    /// Attention alone, for a model whose layers are its own (wav2vec2):
    /// `qkv` holds each row's queries, keys and values before their biases
    /// (`bias`); every row attends to every row of its window (as
    /// `set_windows` set them) and `out` gets each row's heads.
    pub fn attend(
        &mut self,
        b: &B,
        qkv: &B::Buffer,
        bias: &B::Buffer,
        attn: &PagedAttention,
        out: &mut B::Buffer,
    ) -> Result<(), ModelError> {
        let layout = QkvLayout {
            n_heads: attn.n_heads,
            n_kv_heads: attn.n_heads,
            head_dim: attn.head_dim,
        };
        // Position 0 turns by nothing: the call adds the biases and writes
        // the keys and values.
        let prep = QkvPrep {
            bias: Some(bias),
            ..QkvPrep::none()
        };
        b.rope_write_kv(
            qkv,
            layout,
            prep,
            &self.zeros,
            10_000.0,
            &self.slots,
            &mut self.q,
            &mut self.k_cache,
            &mut self.v_cache,
            self.shape.kv_dtype,
        )?;
        b.paged_attention(
            &self.q,
            &self.k_cache,
            &self.v_cache,
            attn,
            &self.table,
            &self.lens,
            &self.tiles,
            &mut self.scores,
            out,
        )?;
        Ok(())
    }

    /// Every layer over `rows` rows of `h`, then `last` (the final
    /// LayerNorm) into `xb`. `tanh`: GELU by its tanh approximation.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        b: &B,
        layers: &[EncoderLayer<B::Buffer>],
        last: &(B::Buffer, B::Buffer),
        rows: usize,
        attn: &PagedAttention,
        eps: f32,
        tanh: bool,
    ) -> Result<(), ModelError> {
        let (d, ffn) = (self.d, self.ffn);
        let layout = QkvLayout {
            n_heads: attn.n_heads,
            n_kv_heads: attn.n_heads,
            head_dim: attn.head_dim,
        };
        for w in layers {
            b.layer_norm(&self.h, &w.ln1.0, &w.ln1.1, eps, rows, &mut self.xb)?;
            b.matmul(&w.wqkv, &self.xb, rows, d, &mut self.qkv)?;
            // Position 0 turns by nothing: the call adds the biases and
            // writes the keys and values.
            let prep = QkvPrep {
                bias: Some(&w.bqkv),
                q_norm: None,
                k_norm: None,
                norm_eps: 0.0,
                rotary_dim: 0,
                ..QkvPrep::none()
            };
            b.rope_write_kv(
                &self.qkv,
                layout,
                prep,
                &self.zeros,
                10_000.0,
                &self.slots,
                &mut self.q,
                &mut self.k_cache,
                &mut self.v_cache,
                self.shape.kv_dtype,
            )?;
            b.paged_attention(
                &self.q,
                &self.k_cache,
                &self.v_cache,
                attn,
                &self.table,
                &self.lens,
                &self.tiles,
                &mut self.scores,
                &mut self.att,
            )?;
            b.matmul(&w.wo, &self.att, rows, d, &mut self.proj)?;
            b.bias_add(&mut self.proj, &w.bo, rows)?;
            b.add_in_place(&mut self.h, &self.proj, rows * d)?;
            b.layer_norm(&self.h, &w.ln2.0, &w.ln2.1, eps, rows, &mut self.xb)?;
            b.matmul(&w.fc1, &self.xb, rows, d, &mut self.up)?;
            b.bias_add(&mut self.up, &w.b1, rows)?;
            b.gelu(&mut self.up, rows * ffn, tanh)?;
            b.matmul(&w.fc2, &self.up, rows, ffn, &mut self.proj)?;
            b.bias_add(&mut self.proj, &w.b2, rows)?;
            b.add_in_place(&mut self.h, &self.proj, rows * d)?;
        }
        b.layer_norm(&self.h, &last.0, &last.1, eps, rows, &mut self.xb)?;
        Ok(())
    }
}

/// Uploads a layer's weights: matrices as `wd`, norms and biases in f32.
pub(crate) fn upload_layer<B: Backend>(
    b: &B,
    w: &EncoderLayer<Vec<f32>>,
    wd: Dtype,
) -> Result<EncoderLayer<B::Buffer>, ModelError> {
    Ok(EncoderLayer {
        ln1: (b.upload(&w.ln1.0)?, b.upload(&w.ln1.1)?),
        wqkv: b.upload_as(&w.wqkv, wd)?,
        bqkv: b.upload(&w.bqkv)?,
        wo: b.upload_as(&w.wo, wd)?,
        bo: b.upload(&w.bo)?,
        ln2: (b.upload(&w.ln2.0)?, b.upload(&w.ln2.1)?),
        fc1: b.upload_as(&w.fc1, wd)?,
        b1: b.upload(&w.b1)?,
        fc2: b.upload_as(&w.fc2, wd)?,
        b2: b.upload(&w.b2)?,
    })
}
