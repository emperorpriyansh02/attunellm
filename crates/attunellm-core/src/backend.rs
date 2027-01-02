//! The `Backend` port: everything the model needs from a compute device.
//!
//! A backend owns its own memory: `Buffer` for `f32` values and `Indices` for
//! `u32` values (token ids, positions, KV slots, page tables). It runs the
//! operations of a Llama layer for a whole batch of sequences at once: every
//! operation works on the first `rows` rows of its buffers, so buffers sized
//! for the largest batch serve every smaller one.
//!
//! Every operation checks its sizes with the `check_*` functions below before
//! touching memory, and index values are checked against a limit when they
//! are written (`write_indices`). For a GPU this is what keeps a wrong size or
//! a stray index from becoming an out-of-bounds access on the device, so the
//! checks live here, once, and every backend uses them.

use crate::blocks::BlockIndex;
use crate::half::Dtype;
use crate::kv_int8::{INT4_GROUP, int8_cache_fits};
use crate::latent::{HeadMatmul, LatentPlace};
use crate::moe::{ExpertPicks, MoeRoute};
use crate::quant::{QuantCode, QuantMatrix};
use crate::rank::{NO_MASK, RankPlan, Ranked, mask_words};
use crate::streams::{CausalConv, Streams};

/// What can go wrong on a device.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BackendError {
    /// The device or its driver reported an error.
    #[error("device error: {0}")]
    Device(String),

    /// Buffer sizes or index values do not fit the operation.
    #[error("{op}: {detail}")]
    Shape { op: &'static str, detail: String },
}

/// `f32` values that live on a backend.
pub trait DeviceBuffer {
    /// Values in the buffer (not bytes).
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// How the values are stored. Only weights and the KV cache are ever
    /// stored as anything but `F32`; every other buffer is `F32`.
    fn dtype(&self) -> Dtype {
        Dtype::F32
    }

    /// Bytes of the device's memory it takes.
    fn bytes(&self) -> usize {
        self.len() * self.dtype().bytes()
    }
}

/// Host memory is a buffer too: the CPU backend uses it directly.
impl DeviceBuffer for Vec<f32> {
    fn len(&self) -> usize {
        Vec::len(self)
    }
}

/// `u32` values that live on a backend. Only the first `count` are in use,
/// and every one of them is below `limit`, which was checked when they were
/// written.
pub trait DeviceIndices {
    fn capacity(&self) -> usize;
    fn count(&self) -> usize;
    fn limit(&self) -> u32;
}

/// Index values in host memory: the CPU backend's `Indices`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostIndices {
    values: Vec<u32>,
    count: usize,
    limit: u32,
}

impl HostIndices {
    /// Room for `capacity` values, none in use yet.
    pub fn new(capacity: usize) -> Self {
        Self {
            values: vec![0; capacity],
            count: 0,
            limit: 0,
        }
    }

    /// The values in use.
    pub fn values(&self) -> &[u32] {
        &self.values[..self.count]
    }

    /// Replaces the values in use. Call `check_indices` first.
    pub fn set(&mut self, src: &[u32], limit: u32) {
        self.write(src.len(), limit).copy_from_slice(src);
    }

    /// Puts `count` values in use and returns them to be filled, each below
    /// `limit`. Lets a kernel write its results without allocating.
    pub fn write(&mut self, count: usize, limit: u32) -> &mut [u32] {
        self.count = count;
        self.limit = limit;
        &mut self.values[..count]
    }
}

impl DeviceIndices for HostIndices {
    fn capacity(&self) -> usize {
        self.values.len()
    }

    fn count(&self) -> usize {
        self.count
    }

    fn limit(&self) -> u32 {
        self.limit
    }
}

/// Which attention kernel runs. Every kernel computes what `Reference`
/// computes; they differ in how the work is split over the device, so which
/// is fastest depends on the GPU and the shape (the startup tuner measures).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AttentionKernel {
    /// One block per query head and row: the oracle the others are checked against.
    #[default]
    Reference,
    /// One block per KV head and row: each key and value is read once for
    /// every query head that shares it.
    Grouped,
    /// Like `Grouped`, with the context also split over several blocks whose
    /// partial results are merged (flash-decoding).
    SplitKv,
    /// One block per KV head and tile of a prompt chunk's rows: keys and
    /// values are loaded once into shared memory for the whole tile, with an
    /// online softmax (flash-attention 2).
    Tiled,
    /// Flash-decoding sized by each row's own length: its keys are cut into
    /// up to `FLASH_MAX_SPLITS` splits of at least `FLASH_KEYS`, one block
    /// each per KV head, every warp reading whole key and value rows
    /// (coalesced) with an online softmax for the head's whole query group;
    /// the last block of a row merges the splits.
    FlashDecode,
    /// Flash-decode's splits and merge, for many sequences at once: each
    /// lane scores a whole key against every query head of the group (the
    /// queries in shared memory, no shuffle per key), the softmax runs once
    /// per tile of 32 keys, and the values are summed with lanes across the
    /// head.
    BatchDecode,
    /// Flash-decode's splits and merge on tensor cores: a warp scores 16 keys
    /// against the whole query group with mma and sums values the same way,
    /// the softmax in registers (flash-attention 2's layout). f16 caches,
    /// head sizes 64 and 128.
    TensorDecode,
    /// Flash-attention 2 on tensor cores for prompt chunks and encoder
    /// windows: one block per query head and tile of up to
    /// `TENSOR_PREFILL_ROWS` rows, 16 rows a warp; keys and values go
    /// through shared memory 64 at a time, the scores and the softmax stay
    /// in registers. f16 caches, head sizes 64, 80, 96, 128 and 256.
    TensorPrefill,
}

impl AttentionKernel {
    pub const ALL: [AttentionKernel; 8] = [
        AttentionKernel::Reference,
        AttentionKernel::Grouped,
        AttentionKernel::SplitKv,
        AttentionKernel::Tiled,
        AttentionKernel::FlashDecode,
        AttentionKernel::BatchDecode,
        AttentionKernel::TensorDecode,
        AttentionKernel::TensorPrefill,
    ];

    pub fn name(self) -> &'static str {
        match self {
            AttentionKernel::Reference => "reference",
            AttentionKernel::Grouped => "grouped",
            AttentionKernel::SplitKv => "split-kv",
            AttentionKernel::Tiled => "tiled",
            AttentionKernel::FlashDecode => "flash-decode",
            AttentionKernel::BatchDecode => "batch-decode",
            AttentionKernel::TensorDecode => "tensor-decode",
            AttentionKernel::TensorPrefill => "tensor-prefill",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == name)
    }

    /// Whether it runs the rows its tiles name, several rows of a chunk at
    /// once, and no others; the other kernels run every row on its own.
    pub fn takes_tiles(self) -> bool {
        matches!(
            self,
            AttentionKernel::Tiled | AttentionKernel::TensorPrefill
        )
    }
}

/// Keys per split in the split-KV kernel.
pub const SPLIT_KEYS: usize = 256;

/// The fewest keys one flash-decode split takes (but a short row's only
/// split takes all of them).
pub const FLASH_KEYS: usize = 32;

/// The most splits of one row in the flash-decode kernel.
pub const FLASH_MAX_SPLITS: usize = 32;

/// Split results beyond one per row that the flash- and batch-decode
/// scratch holds: with many rows the grid needs no more splits than this to
/// fill a GPU, so the scratch need not grow with rows × splits.
pub const FLASH_SPLIT_ROWS: usize = 512;

/// The most query heads per KV head a flash-decode block holds (4 of heads of
/// 512); a larger group is several blocks' work.
pub const FLASH_MAX_GROUP: usize = 8;

/// The largest head size the flash-decode kernel holds, 8 values a lane, but
/// for heads of twice as many (Gemma 4's full-attention layers) and of
/// `LATENT_HEAD_DIM`.
pub const FLASH_MAX_HEAD_DIM: usize = 256;

/// The head sizes the tensor-prefill kernel is built for: 16 values a step,
/// MMS-1B's 80 (1,280 over 16 heads) and the 512 of Gemma 4's full-attention
/// layers among them, and the latents of Mistral Small 4.
pub const TENSOR_PREFILL_HEAD_DIMS: [usize; 7] = [64, 80, 96, 128, 256, LATENT_HEAD_DIM, 512];

/// Mistral Small 4's one key head: 64 values that rotary turns and 256 of a
/// latent.
pub const LATENT_HEAD_DIM: usize = 320;
/// Head sizes the tensor-core decode kernel runs: Gemma's 256 as well.
pub const TENSOR_DECODE_HEAD_DIMS: [usize; 3] = [64, 128, 256];

/// Rows per tile of the tensor-prefill kernel: 16 for each of its 4 warps.
pub const TENSOR_PREFILL_ROWS: usize = 64;

/// The most query values (rows × query heads × head_dim) one block of the
/// grouped, split-KV and tiled kernels holds in shared memory: 16 KB.
pub const QUERY_TILE: usize = 4096;

/// The largest head size the tiled kernel keeps in registers.
pub const TILED_MAX_HEAD_DIM: usize = 128;

/// The most query vectors (rows × query heads) in one tile: 8 per warp.
pub const TILED_MAX_QUERIES: usize = 64;

/// The most query heads a split-KV block scores at a time: a larger group
/// takes turns.
const SPLIT_GROUP: usize = 8;

/// The shared memory, in values, a split-KV block may use for its heads'
/// queries and scores: a GPU's 48 KB less what its sums take.
const SPLIT_SHARED: usize = 12 * 1024 - 64;

/// How a model's attention scores differ from plain scaled dot products
/// (Gemma): each row sees only its last `window` positions (0: all of them,
/// a sliding window otherwise), scores are soft-capped to
/// `softcap · tanh(s / softcap)` (0: not capped), and `q · k` is multiplied by
/// `scale` (0: by `head_dim^-1/2`). Not every kernel has these:
/// `PagedAttention::supported` says which.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScoreRules {
    pub window: usize,
    /// The first position each row sees stands in `seq_lens` too, after all
    /// the lengths, in place of a window. So a row may see later tokens and
    /// not the earliest: those of its picture, or around it in an embedder.
    pub ranged: bool,
    pub softcap: f32,
    pub scale: f32,
}

impl PartialEq for ScoreRules {
    fn eq(&self, other: &Self) -> bool {
        self.window == other.window
            && self.ranged == other.ranged
            && self.softcap.to_bits() == other.softcap.to_bits()
            && self.scale.to_bits() == other.scale.to_bits()
    }
}

impl Eq for ScoreRules {}

impl std::hash::Hash for ScoreRules {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.window.hash(state);
        self.ranged.hash(state);
        self.softcap.to_bits().hash(state);
        self.scale.to_bits().hash(state);
    }
}

impl ScoreRules {
    /// Plain attention: every position, no cap, `head_dim^-1/2`.
    pub fn is_plain(&self) -> bool {
        self.window == 0 && !self.ranged && self.softcap == 0.0 && self.scale == 0.0
    }

    /// Scores as plain attention has them (a window may still apply).
    pub fn plain_scores(&self) -> bool {
        self.softcap == 0.0 && self.scale == 0.0
    }

    /// The scale of `q · k` for heads of `head_dim`.
    pub fn scale_for(&self, head_dim: usize) -> f32 {
        if self.scale > 0.0 {
            self.scale
        } else {
            1.0 / (head_dim as f32).sqrt()
        }
    }

    /// The first position a row of `seq_len` positions attends to.
    pub fn first(&self, seq_len: usize) -> usize {
        if self.window > 0 && seq_len > self.window {
            seq_len - self.window
        } else {
            0
        }
    }

    /// A scaled score after soft-capping.
    pub fn cap(&self, s: f32) -> f32 {
        if self.softcap > 0.0 {
            self.softcap * (s / self.softcap).tanh()
        } else {
            s
        }
    }
}

/// Bytes a head's scales take in a cache of `dtype`: an f32, and for int4 a
/// multiplier of a byte for every `INT4_GROUP` values, whole words of them.
pub fn cache_scale_bytes(head_dim: usize, dtype: Dtype) -> usize {
    match dtype {
        Dtype::F32 | Dtype::F16 => 0,
        Dtype::I8 => 4,
        Dtype::I4 => 4 + head_dim.div_ceil(INT4_GROUP).next_multiple_of(4),
    }
}

/// Bytes `len` values take in a cache of `dtype`, without the scales.
pub fn cache_code_bytes(len: usize, dtype: Dtype) -> usize {
    match dtype {
        Dtype::I4 => len.div_ceil(2),
        other => len * other.bytes(),
    }
}

/// Bytes one token's keys (or values) take in a buffer of `dtype`: `heads`
/// heads of `head_dim` values with their scales.
pub fn cache_bytes(heads: usize, head_dim: usize, dtype: Dtype) -> usize {
    heads * (cache_code_bytes(head_dim, dtype) + cache_scale_bytes(head_dim, dtype))
}

/// The shape of one paged-attention call, and the kernel to run it with.
///
/// Sequence `b`'s keys and values live in the cache pages listed in row `b`
/// of the page table (`max_pages` entries per row); position `t` is slot
/// `page_table[b][t / page_size] * page_size + t % page_size`. Each row
/// attends to its own positions `0..seq_len[b]` (`ScoreRules` may leave out
/// the first of them). Later attention variants add
/// fields here instead of changing every backend's signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedAttention {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub page_size: usize,
    pub max_pages: usize,
    pub kernel: AttentionKernel,
    /// How the KV cache stores its values. With `I8` or `I4` the queries are spread
    /// as the keys are (`kv_int8`), which `rope_write_kv` sees to.
    pub kv_dtype: Dtype,
    /// Windows, soft-capping and the scale (plain unless a model says).
    pub rules: ScoreRules,
}

impl PagedAttention {
    /// The rows of a call whose `seq_lens` has `count` entries: one a row, or
    /// two with ranges.
    pub fn rows(&self, count: usize) -> Result<usize, BackendError> {
        match self.rules.ranged {
            false => Ok(count),
            true if count.is_multiple_of(2) => Ok(count / 2),
            true => Err(shape(
                "paged_attention",
                format!("{count} entries are no lengths with as many starts"),
            )),
        }
    }

    /// Query heads per KV head.
    pub fn group(&self) -> usize {
        self.n_heads / self.n_kv_heads.max(1)
    }

    /// Up to how many tokens a chunk (a token and its draft) runs a row at a
    /// time, as single tokens do, and not as a tile. A decode kernel reads a
    /// sequence's keys and values once a row for a whole group of query heads,
    /// tensor-prefill once a query head for all the rows of a chunk; and of a
    /// short tile most of its warps have nothing to do. On an L4 with 64
    /// chunks, rows and tiles took the same time at 8 tokens a chunk for groups
    /// of 4, at 4 to 5 for groups of 2, and at 1 to 3 without groups.
    pub fn short_chunk(&self) -> usize {
        self.group() * 2
    }

    /// The longest sequence a row of the page table can hold.
    pub fn max_len(&self) -> usize {
        self.max_pages * self.page_size
    }

    /// Splits of the context in the split-KV kernel.
    pub fn splits(&self) -> usize {
        self.max_len().div_ceil(SPLIT_KEYS)
    }

    /// The most splits of a row in the flash-decode kernel: enough for the
    /// longest sequence at `FLASH_KEYS` keys each, at most `FLASH_MAX_SPLITS`.
    pub fn flash_splits(&self) -> usize {
        self.max_len()
            .div_ceil(FLASH_KEYS)
            .clamp(1, FLASH_MAX_SPLITS)
    }

    /// Rows per tile: `TENSOR_PREFILL_ROWS` for the tensor-prefill kernel;
    /// for the tiled kernel (and the others, which take no tiles) as many as
    /// fit in `QUERY_TILE`, between 1 and 16.
    pub fn tile_rows(&self) -> usize {
        if self.kernel == AttentionKernel::TensorPrefill {
            return TENSOR_PREFILL_ROWS;
        }
        let queries = (QUERY_TILE / self.head_dim.max(1)).min(TILED_MAX_QUERIES);
        (queries / self.group().max(1)).clamp(1, 16)
    }

    /// Whether `kernel` can run this shape: the grouped, split-KV and tiled
    /// kernels keep a group's queries in shared memory, and the tiled kernel
    /// keeps a head's output in registers.
    pub fn supported(&self) -> bool {
        let group_fits = self.group() * self.head_dim <= QUERY_TILE;
        // The tiled kernel has windows, but no caps or scales; tensor-prefill
        // has no caps.
        let plain = self.rules.plain_scores();
        match self.kernel {
            AttentionKernel::Reference => true,
            AttentionKernel::Grouped => group_fits,
            AttentionKernel::SplitKv => {
                self.group().min(SPLIT_GROUP) * (SPLIT_KEYS + self.head_dim) <= SPLIT_SHARED
            }
            AttentionKernel::Tiled => {
                plain
                    && group_fits
                    && self.group() <= TILED_MAX_QUERIES
                    && self.head_dim <= TILED_MAX_HEAD_DIM
            }
            AttentionKernel::FlashDecode | AttentionKernel::BatchDecode => {
                // A larger query group is cut into parts, each a block's.
                self.head_dim.is_multiple_of(32)
                    && ((32..=FLASH_MAX_HEAD_DIM).contains(&self.head_dim)
                        || [LATENT_HEAD_DIM, 2 * FLASH_MAX_HEAD_DIM].contains(&self.head_dim))
            }
            AttentionKernel::TensorDecode => {
                self.kv_dtype != Dtype::F32
                    && TENSOR_DECODE_HEAD_DIMS.contains(&self.head_dim)
                    && self.group() <= FLASH_MAX_GROUP
            }
            AttentionKernel::TensorPrefill => {
                self.rules.softcap == 0.0
                    && self.kv_dtype != Dtype::F32
                    && TENSOR_PREFILL_HEAD_DIMS.contains(&self.head_dim)
            }
        }
    }

    /// Values `scores` must hold for `rows` rows: one score per position for
    /// the reference and grouped kernels; each split's maximum, sum and
    /// partial output for split-KV and flash-decode; nothing for the tiled
    /// kernel.
    pub fn scratch(&self, rows: usize) -> Option<usize> {
        let per_row = match self.kernel {
            AttentionKernel::Reference | AttentionKernel::Grouped => {
                self.n_heads.checked_mul(self.max_len())?
            }
            AttentionKernel::SplitKv => self
                .n_heads
                .checked_mul(self.splits())?
                .checked_mul(self.head_dim + 2)?,
            AttentionKernel::Tiled | AttentionKernel::TensorPrefill => 0,
            AttentionKernel::FlashDecode
            | AttentionKernel::BatchDecode
            | AttentionKernel::TensorDecode => {
                // One partial result per (row, head, split), for at most
                // rows + FLASH_SPLIT_ROWS split-rows: few rows may split far,
                // many rows need no splits to fill the GPU.
                let split_rows = rows
                    .checked_mul(self.flash_splits())?
                    .min(rows.checked_add(FLASH_SPLIT_ROWS)?);
                return split_rows
                    .checked_mul(self.n_heads)?
                    .checked_mul(self.head_dim + 2);
            }
        };
        rows.checked_mul(per_row)
    }
}

/// The tiles of the tiled kernel: (first row, rows) pairs that cut each
/// chunk's consecutive rows into tiles of at most `tile` rows. `chunk_rows`
/// gives each chunk's row count, in row order.
pub fn attention_tiles(
    chunk_rows: impl IntoIterator<Item = usize>,
    tile: usize,
    out: &mut Vec<u32>,
) {
    out.clear();
    let mut first = 0;
    for rows in chunk_rows {
        let mut done = 0;
        while done < rows {
            let n = tile.min(rows - done);
            out.push((first + done) as u32);
            out.push(n as u32);
            done += n;
        }
        first += rows;
    }
}

/// How a row of fused query, key and value projections is laid out: the
/// `n_heads` query heads, then the `n_kv_heads` key heads, then the value
/// heads, each `head_dim` long (one matmul with the three weight matrices
/// stacked gives this).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QkvLayout {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

impl QkvLayout {
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// One row's values: queries, keys and values. A layout without key and
    /// value heads is queries alone (a layer that reads another layer's
    /// keys and values, Gemma 4's KV sharing): nothing is written.
    pub fn width(&self) -> usize {
        self.q_dim() + 2 * self.kv_dim()
    }
}

/// What a fused query/key/value row gets before rotary: a bias on every
/// value (Qwen2), and an RMSNorm over each query and key head with its own
/// weights (Qwen3's QK-norm). Both are optional; both norms or neither.
pub struct QkvPrep<'a, B> {
    /// One value per row value (`QkvLayout::width`).
    pub bias: Option<&'a B>,
    /// `head_dim` weights each, for query heads and key heads.
    pub q_norm: Option<&'a B>,
    pub k_norm: Option<&'a B>,
    pub norm_eps: f32,
    /// How many leading values of each query and key head rotary turns
    /// (Qwen3.5 turns a quarter); 0 means the whole head.
    pub rotary_dim: usize,
    /// RoPE's inverse frequencies, one per rotated pair (`rotary / 2`), when
    /// they are not `theta^(-2i / rotary)` (YaRN); theta is then unused.
    pub inv_freq: Option<&'a B>,
    /// The rotated values multiplied by this (YaRN's attention factor, which
    /// transformers puts on cos and sin); 1 for none.
    pub rope_scale: f32,
    /// Queries multiplied by `1 + beta · ln(1 + ⌊position / original⌋)`
    /// after rotary (Llama 4's attention temperature, which Ministral 3
    /// has): `(beta, original)`.
    pub query_scale: Option<(f32, f32)>,
    /// How many of rotary's `rotary / 2` pairs turn, value `i` with value
    /// `i + rotary / 2` at frequency `theta^(-2i / rotary)`; 0 means all of
    /// them. Gemma 4's proportional rotary turns a quarter of a whole head's
    /// pairs this way and leaves the rest as they are.
    pub rope_pairs: usize,
    /// An RMSNorm without weights over each value head (Gemma 4).
    pub v_norm: bool,
    /// Linear RoPE scaling: every frequency divided by this (Gemma 3 4B's
    /// global layers: 8); 0 or 1 means none.
    pub rope_factor: f32,
    /// Three positions a row, and which of them each pair turns by (Qwen's
    /// pictures): a patch has a place in time, down and across.
    pub axes: Option<RopeAxes>,
}

/// Which of a row's three positions each pair of a head turns by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeAxes {
    /// How many pairs turn by each: time, down, across.
    pub sections: [usize; 3],
    /// The pairs of the three in turns, as long as the last two have any left,
    /// and not one section after another.
    pub interleaved: bool,
}

impl RopeAxes {
    /// The position pair `i` turns by.
    pub fn of(&self, i: usize) -> usize {
        let [time, down, _] = self.sections;
        match (self.interleaved, i % 3) {
            (true, axis) if i < 3 * self.sections[axis] => axis,
            (true, _) => 0,
            (false, _) if i < time => 0,
            (false, _) if i < time + down => 1,
            (false, _) => 2,
        }
    }
}

impl<B> QkvPrep<'_, B> {
    /// Nothing before rotary, and rotary over the whole head.
    pub fn none() -> Self {
        Self {
            bias: None,
            q_norm: None,
            k_norm: None,
            norm_eps: 0.0,
            rotary_dim: 0,
            inv_freq: None,
            rope_scale: 1.0,
            query_scale: None,
            rope_pairs: 0,
            v_norm: false,
            rope_factor: 0.0,
            axes: None,
        }
    }

    /// The divisor of every rotary frequency (1 without scaling).
    pub fn factor(&self) -> f32 {
        if self.rope_factor > 0.0 {
            self.rope_factor
        } else {
            1.0
        }
    }

    /// The pairs of a head of `head_dim` that rotary turns.
    pub fn pairs(&self, head_dim: usize) -> usize {
        if self.rope_pairs == 0 {
            self.rotary(head_dim) / 2
        } else {
            self.rope_pairs
        }
    }

    /// The values of a head of `head_dim` that rotary turns.
    pub fn rotary(&self, head_dim: usize) -> usize {
        if self.rotary_dim == 0 {
            head_dim
        } else {
            self.rotary_dim
        }
    }
}

/// How `Backend::mix_rows` combines rows: `rows` rows of `width` values; row
/// r's coefficient for source j is `coefs[r · stride + at + j] + add`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowMix {
    pub rows: usize,
    pub width: usize,
    pub stride: usize,
    pub at: usize,
    pub add: f32,
}

/// The most sources one `mix_rows` takes.
pub const MAX_MIX: usize = 4;

/// The shape of a Gated DeltaNet layer: Qwen3.5's linear attention.
///
/// A step's input for these layers is one matmul with four projections
/// stacked, so each row holds, in order: the queries, keys and values the
/// A 1-D convolution over sequences of `rows` rows of `channels` values:
/// `kernel` taps, a step of `stride` rows and `pad` zero rows at each end
/// (Whisper's audio stem: kernel 3, pad 1, stride 1 then 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv1d {
    pub rows: usize,
    pub channels: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
}

impl Conv1d {
    /// Output rows of each sequence, or None if the kernel does not fit.
    pub fn out_rows(&self) -> Option<usize> {
        let padded = self.rows.checked_add(2 * self.pad)?;
        if self.kernel == 0 || self.stride == 0 || padded < self.kernel {
            return None;
        }
        Some((padded - self.kernel) / self.stride + 1)
    }

    /// Values in one output row of `im2col`: every tap's channels.
    pub fn width(&self) -> usize {
        self.kernel * self.channels
    }
}

/// Elementwise activations of `activate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Relu,
    /// x · sigmoid(x).
    Silu,
}

/// The shape of a relative-position attention call (FastConformer's).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelPosAttention {
    pub rows: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// Rows of the position table: `2 c + 1`, row `c − r` for distance r.
    pub positions: usize,
    /// A score `s` becomes `cap · tanh(s / cap)` (Gemma's audio tower); 0 for
    /// none.
    pub cap: f32,
}

impl RelPosAttention {
    pub fn width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// The table's row for distance 0.
    pub fn centre(&self) -> usize {
        self.positions / 2
    }
}

/// A 2-D convolution over images of `rows` × `cols` positions of `channels`
/// values, stored row by row with the channels last: a square kernel of
/// `kernel` taps, the same `stride` both ways (Qwen3-ASR's audio stem: 3 and
/// 2 over time × frequency, padded by 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv2d {
    pub rows: usize,
    pub cols: usize,
    pub channels: usize,
    pub kernel: usize,
    pub stride: usize,
    /// Zeros before the first and after the last row, then column.
    pub pad: [[usize; 2]; 2],
}

impl Conv2d {
    /// The same convolution with an output for every `stride` positions each
    /// way: as many zeros as that takes, the odd one after (TensorFlow's
    /// `SAME`).
    pub fn same(self) -> Self {
        let along = |n: usize| {
            let reach = n.div_ceil(self.stride.max(1)).saturating_sub(1) * self.stride;
            let pad = (reach + self.kernel).saturating_sub(n);
            [pad / 2, pad - pad / 2]
        };
        Self {
            pad: [along(self.rows), along(self.cols)],
            ..self
        }
    }

    /// Output rows and columns of each image, or None if the kernel does not
    /// fit.
    pub fn out_shape(&self) -> Option<(usize, usize)> {
        let along = |n: usize, [before, after]: [usize; 2]| {
            let steps = (n + before + after).checked_sub(self.kernel)?;
            Some(steps.checked_div(self.stride)? + 1)
        };
        let some = self.rows > 0 && self.cols > 0 && self.kernel > 0;
        some.then_some(())?;
        Some((
            along(self.rows, self.pad[0])?,
            along(self.cols, self.pad[1])?,
        ))
    }

    /// Values in one output position of `im2col_2d`: every tap's channels.
    pub fn width(&self) -> usize {
        self.kernel * self.kernel * self.channels
    }
}

/// convolution reads (`conv_dim`), the output gate `z` (`value_dim`), then
/// `b` and `a` (one value per value head each). The query and key heads are
/// shared by `n_v_heads / n_k_heads` value heads each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaNet {
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    /// Values per query and key head.
    pub k_dim: usize,
    /// Values per value head.
    pub v_dim: usize,
    /// The causal convolution's width.
    pub conv_kernel: usize,
    /// llama.cpp's order of the value heads: the first of every key head,
    /// then the second of each. Else a key head's stand side by side.
    pub tiled: bool,
    /// Whether a backend may keep the recurrent matrices in f16.
    pub half_state: bool,
    /// The output gate is `sigmoid(z)` (Qwen4), not `silu(z)`.
    pub sigmoid_gate: bool,
}

impl DeltaNet {
    /// The query and key head that value head `v` goes with.
    pub fn key_head(&self, v: usize) -> usize {
        match self.tiled {
            true => v % self.n_k_heads,
            false => v / (self.n_v_heads / self.n_k_heads),
        }
    }

    pub fn key_dim(&self) -> usize {
        self.n_k_heads * self.k_dim
    }

    pub fn value_dim(&self) -> usize {
        self.n_v_heads * self.v_dim
    }

    /// Channels of the convolution: queries, keys and values.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    /// Values in one row of the stacked input projections.
    pub fn in_width(&self) -> usize {
        self.conv_dim() + self.value_dim() + 2 * self.n_v_heads
    }

    /// Where `z` starts in an input row.
    pub fn z_at(&self) -> usize {
        self.conv_dim()
    }

    /// Where `b` starts in an input row; `a` follows it.
    pub fn b_at(&self) -> usize {
        self.conv_dim() + self.value_dim()
    }

    /// Values one sequence's convolution state holds: the last
    /// `conv_kernel - 1` inputs of every channel.
    pub fn conv_state(&self) -> usize {
        self.conv_dim() * (self.conv_kernel - 1)
    }

    /// Values one sequence's recurrent state holds: a `k_dim × v_dim` matrix
    /// per value head.
    pub fn recurrent_state(&self) -> usize {
        self.n_v_heads * self.k_dim * self.v_dim
    }

    /// Whether the shape is one the kernels can run: heads that share evenly,
    /// a convolution of 2 to 8 taps, and heads of at most 256 values.
    pub fn valid(&self) -> bool {
        self.n_k_heads > 0
            && self.n_v_heads.is_multiple_of(self.n_k_heads)
            && (2..=8).contains(&self.conv_kernel)
            && (1..=256).contains(&self.k_dim)
            && (1..=256).contains(&self.v_dim)
    }
}

/// A Real-Gated Linear Recurrent Unit (RecurrentGemma's): `width` channels,
/// each a leaky sum of its own input, whose leak and input gate are of the
/// channels of its block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RgLru {
    pub width: usize,
    /// The blocks the gates' matrices are made of.
    pub blocks: usize,
    /// Of the causal convolution before it.
    pub taps: usize,
}

impl RgLru {
    /// Channels of a block.
    pub fn block(&self) -> usize {
        self.width / self.blocks.max(1)
    }

    /// Values of a sequence's convolution state: the last `taps - 1` inputs.
    pub fn conv_state(&self) -> usize {
        self.width * (self.taps - 1)
    }

    /// Values of `rg_lru`'s scratch for `rows` rows.
    pub fn scratch(&self, rows: usize) -> usize {
        3 * self.width * rows
    }

    pub fn valid(&self) -> bool {
        self.width > 0
            && self.blocks > 0
            && self.width.is_multiple_of(self.blocks)
            && self.block() <= 1024
            && (2..=8).contains(&self.taps)
    }
}

/// An `RgLru`'s weights.
#[derive(Debug)]
pub struct RgLruWeights<'a, T> {
    /// The convolution's taps, [width][taps], the last for the newest input,
    /// and its bias.
    pub conv: &'a T,
    pub conv_bias: &'a T,
    /// The input gate's blocks, then the leak's: [2][blocks][from][to], and
    /// their biases, [2][width].
    pub gates: &'a T,
    pub gate_bias: &'a T,
    /// Each channel's leak with its gate open: `−8 · softplus(a)`.
    pub decay: &'a T,
}

impl<T> Clone for RgLruWeights<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for RgLruWeights<'_, T> {}

/// Values per chunk in a step's spans: its first row, its rows, its state
/// slot, and 1 if it starts its sequence (position 0) or else 0.
pub const SPAN: usize = 4;

/// The port. One implementation per device.
pub trait Backend: Clone {
    type Buffer: DeviceBuffer;
    type Indices: DeviceIndices;
    /// A recorded sequence of operations that can be replayed with one launch
    /// (a CUDA graph). Backends that record none use `()`.
    type Graph;

    /// A short description of the device, for logs.
    fn name(&self) -> String;

    /// A buffer of `len` zeros.
    fn alloc(&self, len: usize) -> Result<Self::Buffer, BackendError>;

    /// Buffers of zeros for work that is done in turns, a list of lengths for
    /// each part of it: buffers of different parts are never in use at once,
    /// and a part writes what it reads. So a backend may lay the parts over
    /// each other, and what one left is gone when the next has written.
    fn alloc_in_turns(&self, parts: &[Vec<usize>]) -> Result<Vec<Vec<Self::Buffer>>, BackendError> {
        (parts.iter())
            .map(|lens| lens.iter().map(|&len| self.alloc(len)).collect())
            .collect()
    }

    /// Room for `capacity` index values, none in use.
    fn alloc_indices(&self, capacity: usize) -> Result<Self::Indices, BackendError>;

    /// Copies host values into a new buffer.
    fn upload(&self, data: &[f32]) -> Result<Self::Buffer, BackendError>;

    /// Bytes of device memory free now, if the backend knows (the KV cache
    /// is sized from it).
    fn free_memory(&self) -> Option<usize> {
        None
    }

    /// Makes room now for what the kernels keep to themselves: the inputs of
    /// a matrix product of `inputs` values, and `cached` keys and values on
    /// their way into a quantized cache. A model asks before the KV cache
    /// takes the memory that is left; a backend that needs none does nothing.
    fn reserve_scratch(&self, _inputs: usize, _cached: usize) -> Result<(), BackendError> {
        Ok(())
    }

    /// The storage types this backend can hold weights and the KV cache in.
    fn dtypes(&self) -> Vec<Dtype> {
        vec![Dtype::F32]
    }

    /// A buffer of `len` zeros stored as `dtype`.
    fn alloc_as(&self, len: usize, dtype: Dtype) -> Result<Self::Buffer, BackendError> {
        match dtype {
            Dtype::F32 => self.alloc(len),
            other => Err(unsupported(other)),
        }
    }

    /// Copies host values into a new buffer stored as `dtype` (rounded to it).
    fn upload_as(&self, data: &[f32], dtype: Dtype) -> Result<Self::Buffer, BackendError> {
        match dtype {
            Dtype::F32 => self.upload(data),
            other => Err(unsupported(other)),
        }
    }

    /// `upload_as` for a table only `gather_rows` reads, kept in the host's
    /// memory where the device reads that itself: a step's few rows cross the
    /// bus, and the device has room for a model that would not fit.
    fn upload_host_table(&self, data: &[f32], dtype: Dtype) -> Result<Self::Buffer, BackendError> {
        self.upload_as(data, dtype)
    }

    /// `upload_as` for a weight matrix, rows of `cols` values, that only
    /// `matmul` and `gather_rows` read: a backend may store it in whatever
    /// order those are fastest in.
    fn upload_matrix(
        &self,
        data: &[f32],
        cols: usize,
        dtype: Dtype,
    ) -> Result<Self::Buffer, BackendError> {
        let _ = cols;
        self.upload_as(data, dtype)
    }

    /// The quantized codes this backend's `matmul` reads as they are stored.
    fn quant_codes(&self) -> Vec<QuantCode> {
        Vec::new()
    }

    /// Copies a quantized weight matrix into a new buffer for `matmul`
    /// (its `w`). A backend that does not read `m.code` stores the values
    /// instead, rounded to `fallback`, as the default does.
    fn upload_quant(&self, m: &QuantMatrix, fallback: Dtype) -> Result<Self::Buffer, BackendError> {
        self.upload_as(&m.dequantize(), fallback)
    }

    /// Starts recording the operations that follow instead of running them,
    /// to replay later. `false` if this backend does not record; then the
    /// operations run as usual.
    fn begin_capture(&self) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Ends a recording begun by `begin_capture` and returns it. Nothing
    /// recorded has run yet.
    fn end_capture(&self) -> Result<Self::Graph, BackendError> {
        Err(BackendError::Device(
            "this backend records no graphs".to_string(),
        ))
    }

    /// Runs a recorded graph once, with whatever the buffers and indices it
    /// reads hold now.
    fn launch_graph(&self, _graph: &Self::Graph) -> Result<(), BackendError> {
        Err(BackendError::Device(
            "this backend records no graphs".to_string(),
        ))
    }

    /// Copies the first `out.len()` values of a buffer to the host.
    fn download(&self, buf: &Self::Buffer, out: &mut [f32]) -> Result<(), BackendError>;

    /// Replaces the index values in use with `src`, after checking that every
    /// value is below `limit`.
    fn write_indices(
        &self,
        src: &[u32],
        limit: u32,
        dst: &mut Self::Indices,
    ) -> Result<(), BackendError>;

    /// Copies the first `out.len()` index values in use to the host.
    fn read_indices(&self, src: &Self::Indices, out: &mut [u32]) -> Result<(), BackendError>;

    /// Copies `data` from the host to the first `data.len()` values of `dst`
    /// (an f32 buffer): a step's input, written where the step reads it.
    fn write(&self, _data: &[f32], _dst: &mut Self::Buffer) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "write",
            detail: "this backend cannot write into a buffer".to_string(),
        })
    }

    /// Copies `len` values from `src[src_at..]` to `dst[dst_at..]`.
    fn copy(
        &self,
        src: &Self::Buffer,
        src_at: usize,
        dst: &mut Self::Buffer,
        dst_at: usize,
        len: usize,
    ) -> Result<(), BackendError>;

    /// `alloc_cache` in the host's memory: a buffer only `copy_cache` takes,
    /// in the same layout.
    fn alloc_host_cache(
        &self,
        slots: usize,
        heads: usize,
        head_dim: usize,
        dtype: Dtype,
    ) -> Result<Self::Buffer, BackendError> {
        self.alloc_cache(slots, heads, head_dim, dtype)
    }

    /// Copies `len` values, whole heads, between two caches of one layout,
    /// either of them in the host's memory. In order with the kernels; it
    /// need not wait for the copy.
    fn copy_cache(
        &self,
        src: &Self::Buffer,
        src_at: usize,
        dst: &mut Self::Buffer,
        dst_at: usize,
        len: usize,
    ) -> Result<(), BackendError> {
        self.copy(src, src_at, dst, dst_at, len)
    }

    /// Copies `len` values of `buf` from `src_at` to `dst_at`, two ranges
    /// that do not overlap, in the buffer's own storage (a KV page copied to
    /// another page).
    fn copy_within(
        &self,
        _buf: &mut Self::Buffer,
        _src_at: usize,
        _dst_at: usize,
        _len: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "copy_within",
            detail: "this backend cannot copy within a buffer".to_string(),
        })
    }

    /// Whether `gather_rows` reads this matrix, uploaded quantized, as it is.
    fn looks_up(&self, _matrix: &Self::Buffer) -> bool {
        false
    }

    /// Row `r` of `out` = row `ids[r]` of `table`, for every id in use.
    fn gather_rows(
        &self,
        table: &Self::Buffer,
        row_len: usize,
        ids: &Self::Indices,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError>;

    /// RMSNorm of each of the first `rows` rows of `x` (each `weight.len()` long).
    fn rms_norm(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        eps: f32,
        rows: usize,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError>;

    /// `out[r] = w · x[r]` for the first `rows` rows of `x`, each `cols` long;
    /// `w` holds `w.len() / cols` rows of `cols` values (PyTorch's layout).
    fn matmul(
        &self,
        w: &Self::Buffer,
        x: &Self::Buffer,
        rows: usize,
        cols: usize,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError>;

    /// `matmul` by a matrix that is a part of a row's outputs:
    /// `out[r · stride + at ..] = w · x[r]`. For matrices `matmul_parts` says
    /// it takes, so parts stored in different forms need not become one.
    #[allow(clippy::too_many_arguments)]
    fn matmul_part(
        &self,
        _w: &Self::Buffer,
        _x: &Self::Buffer,
        _rows: usize,
        _cols: usize,
        _out: &mut Self::Buffer,
        _at: usize,
        _stride: usize,
    ) -> Result<(), BackendError> {
        Err(shape("matmul_part", "not on this backend".to_string()))
    }

    /// Whether `matmul_part` takes `w`.
    fn matmul_parts(&self, _w: &Self::Buffer) -> bool {
        false
    }

    /// Whether `matmul` by `w` reads the activations of `rows` rows as f16,
    /// however they come: then `add_rms_norm`, `swiglu` and `geglu` can write
    /// them so (`store_as`), with the same result for half the memory traffic.
    fn matmul_takes_halves(&self, _w: &Self::Buffer, _rows: usize) -> bool {
        false
    }

    /// Whether `matmul` by `w` can write `rows` rows as f16, which `swiglu`
    /// and `geglu` read too.
    fn matmul_gives_halves(&self, _w: &Self::Buffer, _rows: usize) -> bool {
        false
    }

    /// A scratch buffer allocated as f32 holds values of `dtype` from now on;
    /// what it held is lost, unless that is what it holds already.
    fn store_as(&self, _scratch: &mut Self::Buffer, dtype: Dtype) -> Result<(), BackendError> {
        match dtype {
            Dtype::F32 => Ok(()),
            other => Err(unsupported(other)),
        }
    }

    /// Rotates row `r` of `x` (`n_heads` heads) by position `positions[r]`,
    /// for every position in use.
    fn rope(
        &self,
        x: &mut Self::Buffer,
        n_heads: usize,
        head_dim: usize,
        positions: &Self::Indices,
        theta: f32,
    ) -> Result<(), BackendError>;

    /// Turns value `i` of every head of row `r` of `x` with value `i +
    /// head_dim / 2` by `angles[r][i]`, for `rows` rows: a rotary whose angles
    /// go by more than one position (a patch's places down and across).
    fn rope_by(
        &self,
        x: &mut Self::Buffer,
        n_heads: usize,
        head_dim: usize,
        rows: usize,
        angles: &Self::Buffer,
    ) -> Result<(), BackendError> {
        let _ = (x, n_heads, head_dim, rows, angles);
        Err(BackendError::Shape {
            op: "rope_by",
            detail: "this backend turns by positions only".to_string(),
        })
    }

    /// A product with a matrix for every head of a row (`HeadMatmul`). `w` is
    /// `[heads][ins][outs]`, in f32.
    fn matmul_heads(
        &self,
        w: &Self::Buffer,
        x: &Self::Buffer,
        rows: usize,
        shape: &HeadMatmul,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        let _ = (w, x, rows, shape, out);
        Err(no_latents("matmul_heads"))
    }

    /// Rows of `turned` values and a latent, the latent RMS-normed, to where
    /// `place` says in the rows of `out`.
    fn norm_latents(
        &self,
        x: &Self::Buffer,
        weight: &Self::Buffer,
        eps: f32,
        rows: usize,
        place: &LatentPlace,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        let _ = (x, weight, eps, rows, place, out);
        Err(no_latents("norm_latents"))
    }

    /// The first `n` values: `out = silu(gate) * up`.
    fn silu_mul(
        &self,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        n: usize,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError>;

    /// The first `n` values: `x += y`.
    fn add_in_place(
        &self,
        x: &mut Self::Buffer,
        y: &Self::Buffer,
        n: usize,
    ) -> Result<(), BackendError>;

    /// The residual add followed by the next norm: `x += y` on the first
    /// `rows` rows, then `out` = RMSNorm of those rows. A backend may fuse
    /// the two into one pass.
    fn add_rms_norm(
        &self,
        x: &mut Self::Buffer,
        y: &Self::Buffer,
        weight: &Self::Buffer,
        eps: f32,
        rows: usize,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        let n = product("add_rms_norm", rows, weight.len())?;
        self.add_in_place(x, y, n)?;
        self.rms_norm(x, weight, eps, rows, out)
    }

    /// Zeros for one layer's keys or values: `slots` tokens of `heads` heads
    /// of `head_dim` values, stored as `dtype`. With `I8` a head is codes
    /// and a scale, which `cache_bytes` counts.
    fn alloc_cache(
        &self,
        slots: usize,
        heads: usize,
        head_dim: usize,
        dtype: Dtype,
    ) -> Result<Self::Buffer, BackendError> {
        self.alloc_as(slots * heads * head_dim, dtype)
    }

    /// Stores row `r` of `k` and `v` (each `kv_dim` long) in cache slot
    /// `slots[r]`, for every slot in use, converted to the caches' storage
    /// type `cache_dtype` (not `I8`, which goes by heads: `rope_write_kv`).
    #[allow(clippy::too_many_arguments)]
    fn write_kv(
        &self,
        k: &Self::Buffer,
        v: &Self::Buffer,
        kv_dim: usize,
        slots: &Self::Indices,
        k_cache: &mut Self::Buffer,
        v_cache: &mut Self::Buffer,
        cache_dtype: Dtype,
    ) -> Result<(), BackendError>;

    /// For each row `r` of `qkv` (laid out as `layout` says): adds `prep`'s
    /// bias and norms each query and key head with its weights (when given),
    /// rotates the query and key heads by `positions[r]` as `rope` does,
    /// writes the queries to row `r` of `q`, and stores the keys and values in
    /// cache slot `slots[r]` as `write_kv` does. One pass instead of up to
    /// five. For an int8 cache it also spreads the query and key heads
    /// (`kv_int8`), so the queries only go with that cache.
    #[allow(clippy::too_many_arguments)]
    fn rope_write_kv(
        &self,
        _qkv: &Self::Buffer,
        _layout: QkvLayout,
        _prep: QkvPrep<'_, Self::Buffer>,
        _positions: &Self::Indices,
        _theta: f32,
        _slots: &Self::Indices,
        _q: &mut Self::Buffer,
        _k_cache: &mut Self::Buffer,
        _v_cache: &mut Self::Buffer,
        _cache_dtype: Dtype,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "rope_write_kv",
            detail: "this backend has no fused rope and cache write".to_string(),
        })
    }

    /// `out[r][i] = silu(gate_up[r][i]) * gate_up[r][ff + i]` for the first
    /// `rows` rows: each row of `gate_up` holds its gate, then its up
    /// projection, `ff` values each (one matmul with both weights stacked).
    fn swiglu(
        &self,
        _gate_up: &Self::Buffer,
        _ff: usize,
        _rows: usize,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "swiglu",
            detail: "this backend has no fused swiglu".to_string(),
        })
    }

    /// `out[r][i] = gelu_tanh(gate_up[r][i]) * gate_up[r][ff + i]` for the
    /// first `rows` rows: `swiglu` with GELU (tanh form) for the gate, as
    /// Gemma's feed-forward has it.
    fn geglu(
        &self,
        _gate_up: &Self::Buffer,
        _ff: usize,
        _rows: usize,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "geglu",
            detail: "this backend has no fused geglu".to_string(),
        })
    }

    /// LayerNorm (mean and variance, then `weight` and `bias`) of each of the
    /// first `rows` rows of `x`, each `weight.len()` long.
    #[allow(clippy::too_many_arguments)]
    fn layer_norm(
        &self,
        _x: &Self::Buffer,
        _weight: &Self::Buffer,
        _bias: &Self::Buffer,
        _eps: f32,
        _rows: usize,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "layer_norm",
            detail: "this backend has no LayerNorm".to_string(),
        })
    }

    /// A post-norm residual (BERT): `x = LayerNorm(x + y)` on the first
    /// `rows` rows, in place.
    fn add_layer_norm(
        &self,
        _x: &mut Self::Buffer,
        _y: &Self::Buffer,
        _weight: &Self::Buffer,
        _bias: &Self::Buffer,
        _eps: f32,
        _rows: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "add_layer_norm",
            detail: "this backend has no LayerNorm".to_string(),
        })
    }

    /// Adds `bias` to each of the first `rows` rows of `x` (each
    /// `bias.len()` long).
    fn bias_add(
        &self,
        _x: &mut Self::Buffer,
        _bias: &Self::Buffer,
        _rows: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "bias_add",
            detail: "this backend has no bias add".to_string(),
        })
    }

    /// GELU of the first `n` values, in place: the exact one with erf, or
    /// the tanh approximation (`gelu_new`, `gelu_pytorch_tanh`).
    fn gelu(&self, _x: &mut Self::Buffer, _n: usize, _tanh: bool) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "gelu",
            detail: "this backend has no GELU".to_string(),
        })
    }

    /// Soft-capping of the first `n` values in place: `cap · tanh(x / cap)`
    /// (Gemma 2's and 4's final logits).
    fn softcap(&self, _x: &mut Self::Buffer, _n: usize, _cap: f32) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "softcap",
            detail: "this backend has no soft-capping".to_string(),
        })
    }

    /// `out[r] = base[r] + Σ_j c_rj · srcs[j][r]` for each row r (without a
    /// base, 0 + …), `c_rj` as `mix` says: Gemma 3n's AltUp predicts and
    /// corrects its streams this way. At most `MAX_MIX` sources.
    fn mix_rows(
        &self,
        _srcs: &[&Self::Buffer],
        _coefs: &Self::Buffer,
        _mix: RowMix,
        _base: Option<&Self::Buffer>,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "mix_rows",
            detail: "this backend cannot mix rows".to_string(),
        })
    }

    /// The matrices of a mixture's experts (each a `matmul`'s `w`, all of one
    /// shape and storage) as one buffer for `matmul_experts`. A device with
    /// memory of its own keeps `slots` of them there at a time, and brings
    /// the others from the host's when a step's tokens go to them.
    fn upload_experts(
        &self,
        _experts: Vec<Self::Buffer>,
        _slots: usize,
    ) -> Result<Self::Buffer, BackendError> {
        Err(no_experts("upload_experts"))
    }

    /// Chooses each of the first `rows` tokens' experts from its `route.experts`
    /// scores, as `route` says, and groups the pairs. A chosen expert's weight
    /// is multiplied by its `scale` (Gemma 4's), after normalizing.
    fn route_experts(
        &self,
        _scores: &Self::Buffer,
        _rows: usize,
        _route: MoeRoute,
        _scale: Option<&Self::Buffer>,
        _picks: &mut ExpertPicks<Self::Buffer, Self::Indices>,
    ) -> Result<(), BackendError> {
        Err(no_experts("route_experts"))
    }

    /// `out[p] = w_e · x[p]` for every pair p of `picks`, `w_e` being the
    /// matrix of its expert among the `experts` in `w`, and `x` a row of
    /// `cols` values a pair.
    fn matmul_experts(
        &self,
        _w: &Self::Buffer,
        _experts: usize,
        _x: &Self::Buffer,
        _picks: &ExpertPicks<Self::Buffer, Self::Indices>,
        _cols: usize,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(no_experts("matmul_experts"))
    }

    /// Each token's experts' outputs (`y`, a row of `width` values a pair)
    /// summed by their weights: `out[r] = Σ_c weight(r, c) · y[pair(r, c)]`,
    /// plus `sigmoid(gate[r]) · x[r]` for `shared = (x, gate)`, the output of
    /// an expert every token goes to.
    #[allow(clippy::too_many_arguments)]
    fn combine_experts(
        &self,
        _y: &Self::Buffer,
        _width: usize,
        _rows: usize,
        _top_k: usize,
        _picks: &ExpertPicks<Self::Buffer, Self::Indices>,
        _shared: Option<(&Self::Buffer, &Self::Buffer)>,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(no_experts("combine_experts"))
    }

    /// Scales each of the first `rows` rows of `x` (`width` values) to the
    /// root mean square of the same row of `target`:
    /// `x · rms(target) / sqrt(max(mean(x²), floor))` (Gemma 3n's streams).
    fn match_magnitude(
        &self,
        _x: &mut Self::Buffer,
        _target: &Self::Buffer,
        _rows: usize,
        _width: usize,
        _floor: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "match_magnitude",
            detail: "this backend cannot match magnitudes".to_string(),
        })
    }

    /// Gemma 3n's activation sparsity: the first `cols` values of each of
    /// `rows` rows, `stride` apart, become `relu(x − (mean + std ·
    /// multiplier))` with the row's mean and population standard deviation.
    fn gaussian_topk(
        &self,
        _x: &mut Self::Buffer,
        _rows: usize,
        _cols: usize,
        _stride: usize,
        _multiplier: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "gaussian_topk",
            detail: "this backend has no activation sparsity".to_string(),
        })
    }

    /// `x[i] *= y[i]` for the first `n` values.
    fn mul(&self, _x: &mut Self::Buffer, _y: &Self::Buffer, _n: usize) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "mul",
            detail: "this backend has no elementwise product".to_string(),
        })
    }

    /// `x[i] *= factor` for the first `n` values.
    fn scale(&self, _x: &mut Self::Buffer, _n: usize, _factor: f32) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "scale",
            detail: "this backend cannot scale a buffer".to_string(),
        })
    }

    /// Values `cols` of each of the first `rows` rows (of `row_len`) of `x`, at
    /// least `range[0]` and at most `range[1]`.
    fn clamp(
        &self,
        _x: &mut Self::Buffer,
        _rows: usize,
        _row_len: usize,
        _cols: std::ops::Range<usize>,
        _range: [f32; 2],
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "clamp",
            detail: "this backend has no clamp".to_string(),
        })
    }

    /// `x[r][c] *= w[c]` for the first `rows` rows, each `w.len()` long.
    fn scale_columns(
        &self,
        _x: &mut Self::Buffer,
        _w: &Self::Buffer,
        _rows: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "scale_columns",
            detail: "this backend has no column scales".to_string(),
        })
    }

    /// The first `n` values through `act`.
    fn activate(
        &self,
        _x: &mut Self::Buffer,
        _n: usize,
        _act: Activation,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "activate",
            detail: "this backend has no activations".to_string(),
        })
    }

    /// Depthwise convolution over rows with `same` padding, each row within
    /// its window (`bounds`: each row's window as first row and end row):
    /// `out[t][c] = bias[c] + Σ_k w[c][k] · x[t + k − (kernel − 1) / 2][c]`,
    /// zero outside the window. `x` and `out` hold `rows` rows of
    /// `channels`; `kernel` is odd.
    #[allow(clippy::too_many_arguments)]
    fn depthwise_conv1d(
        &self,
        _x: &Self::Buffer,
        _w: &Self::Buffer,
        _bias: &Self::Buffer,
        _rows: usize,
        _channels: usize,
        _kernel: usize,
        _bounds: &Self::Indices,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "depthwise_conv1d",
            detail: "this backend has no depthwise convolution".to_string(),
        })
    }

    /// Depthwise 2-D convolution of `batch` images of `conv.rows ×
    /// conv.cols` positions, channels last: `out[r][q][c] = bias[c] +
    /// Σ_ij w[c][i][j] · x[r·stride − pad + i][q·stride − pad + j][c]`, by the
    /// zeros before each.
    fn depthwise_conv2d(
        &self,
        _x: &Self::Buffer,
        _w: &Self::Buffer,
        _bias: &Self::Buffer,
        _conv: Conv2d,
        _batch: usize,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "depthwise_conv2d",
            detail: "this backend has no depthwise convolution".to_string(),
        })
    }

    /// GroupNorm with a group per channel (wav2vec2's first convolution):
    /// each of `channels` columns of the first `rows` rows of `x` (channels
    /// last) normalized over those rows, then `weight[c]` and `bias[c]`.
    #[allow(clippy::too_many_arguments)]
    fn channel_norm(
        &self,
        _x: &Self::Buffer,
        _rows: usize,
        _channels: usize,
        _weight: &Self::Buffer,
        _bias: &Self::Buffer,
        _eps: f32,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "channel_norm",
            detail: "this backend has no channel norm".to_string(),
        })
    }

    /// A grouped convolution over rows, `same` length (wav2vec2's
    /// positional convolution; an even kernel drops its last output):
    /// `out[t][c] = bias[c] + Σ_j Σ_i w[c][i][j] · x[t + j − ⌊kernel/2⌋][g·n + i]`
    /// for the `n = channels / groups` inputs `i` of `c`'s group `g`, zero
    /// outside each row's window (`bounds`).
    #[allow(clippy::too_many_arguments)]
    fn grouped_conv1d(
        &self,
        _x: &Self::Buffer,
        _w: &Self::Buffer,
        _bias: &Self::Buffer,
        _rows: usize,
        _channels: usize,
        _groups: usize,
        _kernel: usize,
        _bounds: &Self::Indices,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "grouped_conv1d",
            detail: "this backend has no grouped convolution".to_string(),
        })
    }

    /// One step of an LSTM's cell for the first `rows` rows: `gates` holds
    /// each row's input, forget, cell and output pre-activations, `hidden`
    /// each, PyTorch's order (the two matmuls and biases already summed);
    /// `c = σ(f)·c + σ(i)·tanh(g)`, then `h = σ(o)·tanh(c)`, both in place.
    fn lstm_cell(
        &self,
        _gates: &Self::Buffer,
        _rows: usize,
        _hidden: usize,
        _c: &mut Self::Buffer,
        _h: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "lstm_cell",
            detail: "this backend has no LSTM cell".to_string(),
        })
    }

    /// Attention with Transformer-XL's relative positions (FastConformer):
    /// row i, head h, attends to every row j of its window (`bounds`) with
    /// score `((q_i + u_h)·k_j + (q_i + v_h)·p[centre − (i − j)]) / √head_dim`,
    /// capped if the shape says so.
    /// `qkv` holds each row's queries, keys and values, `p` the projected
    /// position table, `u` and `v` a row each; `out` gets each row's heads.
    #[allow(clippy::too_many_arguments)]
    fn rel_pos_attention(
        &self,
        _qkv: &Self::Buffer,
        _p: &Self::Buffer,
        _u: &Self::Buffer,
        _v: &Self::Buffer,
        _shape: RelPosAttention,
        _bounds: &Self::Indices,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "rel_pos_attention",
            detail: "this backend has no relative-position attention".to_string(),
        })
    }

    /// Unfolds a convolution's input (im2col): `x` holds `batch` sequences of
    /// `conv.rows` rows; output row `t` of a sequence holds its input rows
    /// `t·stride − pad + j` for `j` in `0..kernel`, one after another (zeros
    /// outside the sequence), so a matmul with weights laid out as
    /// [out][kernel][in] convolves.
    fn im2col(
        &self,
        _x: &Self::Buffer,
        _conv: Conv1d,
        _batch: usize,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "im2col",
            detail: "this backend has no im2col".to_string(),
        })
    }

    /// Unfolds a 2-D convolution's input: `x` holds `batch` images of
    /// `conv.rows` × `conv.cols` positions (channels last); output position
    /// (r, c) of an image holds input positions (r·stride − pad + i,
    /// c·stride − pad + j), by the zeros before each, for every tap (i, j), i
    /// major, each `channels`
    /// long (zeros outside the image). Output positions go row by row, so a
    /// matmul with weights laid out as [out][i][j][in] convolves and leaves
    /// the result channels last.
    fn im2col_2d(
        &self,
        _x: &Self::Buffer,
        _conv: Conv2d,
        _batch: usize,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "im2col_2d",
            detail: "this backend has no im2col_2d".to_string(),
        })
    }

    /// Norms each row of `x` by all values up to its end (Gemma 3n's ears),
    /// in place: with `m_r` the mean of rows 0 to r, and `v_r` the mean over
    /// those rows of `(x[t] − m_t)²`, `x[r] = (x[r] − m_r) / √(v_r + eps)`,
    /// then times `w`, which goes over the last axis of a row. `stats`:
    /// scratch of `2 · rows` values.
    fn cumulative_norm(
        &self,
        _x: &mut Self::Buffer,
        _w: &Self::Buffer,
        _rows: usize,
        _row_len: usize,
        _eps: f32,
        _stats: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "cumulative_norm",
            detail: "this backend has no cumulative_norm".to_string(),
        })
    }

    /// Each of the first `rows` rows of logits (`vocab` long) becomes the
    /// probabilities `softmax(x / temperature)`. Of each, `picks` gets its most
    /// likely token (the first of equals) and the one at which the sum of the
    /// probabilities from token 0 on passes `draws[r]`, from 0 to 1: one drawn
    /// by them; and `entropy` its entropy, in nats.
    #[allow(clippy::too_many_arguments)]
    fn soften(
        &self,
        _x: &mut Self::Buffer,
        _vocab: usize,
        _rows: usize,
        _temperature: f32,
        _draws: &Self::Buffer,
        _picks: &mut Self::Indices,
        _entropy: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "soften",
            detail: "this backend has no soften".to_string(),
        })
    }

    /// `out[r] = Σ_v x[r][v] · table[v]` for the first `rows` rows of `x`, as
    /// long as `table` has rows of `row_len` values (f32 or f16): the mean of
    /// an embedding table by the probabilities in `x`.
    fn mix_table(
        &self,
        _x: &Self::Buffer,
        _table: &Self::Buffer,
        _row_len: usize,
        _rows: usize,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "mix_table",
            detail: "this backend has no mix_table".to_string(),
        })
    }

    /// Row `r` of `out` = the mean of rows `r · group` to `(r + 1) · group` of
    /// `x`, for the first `rows` rows of `out`: patches of a picture that
    /// become one token.
    fn mean_rows(
        &self,
        _x: &Self::Buffer,
        _row_len: usize,
        _group: usize,
        _rows: usize,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "mean_rows",
            detail: "this backend has no mean_rows".to_string(),
        })
    }

    /// Row `rows[i]` of `out` = row `i` of `src`, for every index in use: the
    /// inverse of `gather_rows` (rows put in place of some tokens' embeddings).
    fn scatter_rows(
        &self,
        _src: &Self::Buffer,
        _row_len: usize,
        _rows: &Self::Indices,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "scatter_rows",
            detail: "this backend has no scatter".to_string(),
        })
    }

    /// `x[i] *= sigmoid(gate[i])` for the first `n` values: the output gate
    /// of Qwen3.5's attention.
    fn sigmoid_mul(
        &self,
        _x: &mut Self::Buffer,
        _gate: &Self::Buffer,
        _n: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "sigmoid_mul",
            detail: "this backend has no sigmoid gate".to_string(),
        })
    }

    /// The causal depthwise convolution of a Gated DeltaNet layer, then
    /// SiLU. For each chunk in `spans` (`SPAN` values each; together they are
    /// the step's `rows` rows), over its rows of
    /// `input` (`net.in_width()` long, the first `net.conv_dim()` read):
    /// `out[t][c] = silu(Σ_j weight[c][j] · x[t - K + 1 + j][c])`, where
    /// inputs before the chunk come from the slot's `state` (zeros when the
    /// chunk starts its sequence). The state then keeps the chunk's last
    /// `K - 1` inputs. `weight` is `conv_dim × K`; `state` holds
    /// `net.conv_state()` values per slot.
    #[allow(clippy::too_many_arguments)]
    fn conv1d_silu(
        &self,
        _input: &Self::Buffer,
        _net: DeltaNet,
        _weight: &Self::Buffer,
        _spans: &Self::Indices,
        _rows: usize,
        _state: &mut Self::Buffer,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "conv1d_silu",
            detail: "this backend has no Gated DeltaNet".to_string(),
        })
    }

    /// The gated delta rule, token by token within each chunk of `spans`.
    /// For row `t` and value head `h` (key head `h / (n_v / n_k)`), with `q`,
    /// `k`, `v` from `conv` (rows of `net.conv_dim()`), L2-normed `q` and `k`
    /// (`q` also scaled by `1/√k_dim`), and from `input`'s `b` and `a`:
    /// `β = sigmoid(b)`, `g = -exp(a_log[h]) · softplus(a + dt_bias[h])`,
    /// the slot's state `S` (`k_dim × v_dim`) becomes
    /// `S·e^g + k ⊗ β(v - Sᵀk)` (with `Sᵀk` taken after the decay), and
    /// `out[t][h] = Sᵀq`. A chunk that starts its sequence starts from zero.
    /// `rows` is the chunks' rows together; `state` holds
    /// `recurrent_state_len` values a slot.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_rule(
        &self,
        _conv: &Self::Buffer,
        _input: &Self::Buffer,
        _net: DeltaNet,
        _a_log: &Self::Buffer,
        _dt_bias: &Self::Buffer,
        _spans: &Self::Indices,
        _rows: usize,
        _state: &mut Self::Buffer,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "gated_delta_rule",
            detail: "this backend has no Gated DeltaNet".to_string(),
        })
    }

    /// An `RgLru` over each chunk of `spans`, token by token. Each channel of
    /// `x` (rows of `lru.width`) goes through its causal convolution; with `y`
    /// its output, a row's gates are `g = sigmoid(W_i y + b_i)` and `l =
    /// decay · sigmoid(W_a y + b_a)`, and the slot's `state` becomes `h =
    /// e^l · h + √(1 − e^(2 l)) · g · y`, which is `out`'s row too. A chunk
    /// that starts its sequence has `h = g · y` in its first row, and no
    /// inputs before it. `conv_state` holds each slot's last inputs, oldest
    /// first; `scratch`, `lru.scratch(rows)` values.
    #[allow(clippy::too_many_arguments)]
    fn rg_lru(
        &self,
        _x: &Self::Buffer,
        _lru: RgLru,
        _w: RgLruWeights<'_, Self::Buffer>,
        _spans: &Self::Indices,
        _rows: usize,
        _conv_state: &mut Self::Buffer,
        _state: &mut Self::Buffer,
        _scratch: &mut Self::Buffer,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "rg_lru",
            detail: "this backend has no RG-LRU".to_string(),
        })
    }

    /// Values of `gated_delta_rule`'s state a slot takes: a backend may keep
    /// more than the matrices themselves.
    fn recurrent_state_len(&self, net: DeltaNet) -> usize {
        net.recurrent_state()
    }

    /// For the first `rows` rows of `x` (`net.value_dim()` long) and each
    /// value head: RMSNorm of the head with `weight` (`v_dim`), times
    /// `silu(z)`, or `sigmoid(z)` if `net` says so, where `z` is that head's
    /// gate in the row of `input`.
    #[allow(clippy::too_many_arguments)]
    fn gated_rms_norm(
        &self,
        _x: &Self::Buffer,
        _input: &Self::Buffer,
        _net: DeltaNet,
        _weight: &Self::Buffer,
        _eps: f32,
        _rows: usize,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(BackendError::Shape {
            op: "gated_rms_norm",
            detail: "this backend has no Gated DeltaNet".to_string(),
        })
    }

    /// RMSNorm of every stream of each of the first `rows` rows of `x`, each
    /// value scaled by its own of `weight` (a row of streams).
    fn stream_norm(
        &self,
        _x: &Self::Buffer,
        _streams: Streams,
        _weight: &Self::Buffer,
        _eps: f32,
        _rows: usize,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(no_streams("stream_norm"))
    }

    /// `x[r][s] += 2 · sigmoid(g / count) · y[r]` for every stream `s` of each
    /// row, `g` being value `at + s` of the row of `gains`, `stride` long.
    #[allow(clippy::too_many_arguments)]
    fn add_streams(
        &self,
        _x: &mut Self::Buffer,
        _y: &Self::Buffer,
        _gains: &Self::Buffer,
        _at: usize,
        _stride: usize,
        _streams: Streams,
        _rows: usize,
    ) -> Result<(), BackendError> {
        Err(no_streams("add_streams"))
    }

    /// `add_streams`, then `stream_norm` of the result into `out`: a backend
    /// may do both in one pass.
    #[allow(clippy::too_many_arguments)]
    fn add_streams_norm(
        &self,
        x: &mut Self::Buffer,
        y: &Self::Buffer,
        gains: &Self::Buffer,
        at: usize,
        stride: usize,
        streams: Streams,
        weight: &Self::Buffer,
        eps: f32,
        rows: usize,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        self.add_streams(x, y, gains, at, stride, streams, rows)?;
        self.stream_norm(x, streams, weight, eps, rows, out)
    }

    /// `out[r][i] = silu(low[r][i] / count)` for the first `rank` values of
    /// each row of `low`, `stride` long.
    fn stream_rank(
        &self,
        _low: &Self::Buffer,
        _rank: usize,
        _stride: usize,
        _count: usize,
        _rows: usize,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(no_streams("stream_rank"))
    }

    /// The streams of each row of `x` gated and averaged into one:
    /// `out[r][j] = mean_s sigmoid(gate[r][s][j]) · x[r][s][j]`.
    fn mix_streams(
        &self,
        _gate: &Self::Buffer,
        _x: &Self::Buffer,
        _streams: Streams,
        _rows: usize,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(no_streams("mix_streams"))
    }

    /// `out[r][s] = sigmoid(sign(g) · √max(|g|, 1e-6)) · value[r]`, `g` being
    /// `key[r][s] · query[r][s] / √width`: how much of a token's n-gram
    /// embedding each stream takes (Qwen4).
    fn gate_streams(
        &self,
        _key: &Self::Buffer,
        _query: &Self::Buffer,
        _value: &Self::Buffer,
        _streams: Streams,
        _rows: usize,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(no_streams("gate_streams"))
    }

    /// `out[t] += silu(conv(x)[t])` for each chunk of `spans`, with the rows
    /// before it from its slot's `state` (zeros when it starts its sequence),
    /// which then keeps the last `conv.reach()` rows. `weight` is
    /// `channels × kernel`; `state` holds `conv.state()` values a slot, the
    /// oldest row first.
    #[allow(clippy::too_many_arguments)]
    fn add_causal_conv1d(
        &self,
        _x: &Self::Buffer,
        _weight: &Self::Buffer,
        _conv: CausalConv,
        _spans: &Self::Indices,
        _rows: usize,
        _state: &mut Self::Buffer,
        _out: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(no_streams("add_causal_conv1d"))
    }

    /// The keys of the blocks a step's rows finish (`blocks.rs`). `qk` has a
    /// row of `index.width()` values a token, the last `dim` of which are its
    /// part of the key; `touches` and `entries` are `touched_blocks`'s. A
    /// block's parts are summed, with what `sums` has of it for its slot if
    /// it began in an earlier step. One that is not finished leaves its sum
    /// there; of one that is, the mean, normed with `weight` and turned by the
    /// position of its first token, goes to its entry in `cache`.
    #[allow(clippy::too_many_arguments)]
    fn index_keys(
        &self,
        _qk: &Self::Buffer,
        _index: &BlockIndex,
        _weight: &Self::Buffer,
        _eps: f32,
        _theta: f32,
        _positions: &Self::Indices,
        _touches: &Self::Indices,
        _entries: &Self::Indices,
        _sums: &mut Self::Buffer,
        _cache: &mut Self::Buffer,
    ) -> Result<(), BackendError> {
        Err(no_blocks("index_keys"))
    }

    /// The blocks each row attends to: of the complete ones among its
    /// `seq_lens` tokens, the `index.picks()` with the largest
    /// `Σ_h relu(q_h · key)`, the earlier of equals first (all of them if
    /// there are no more), in the order of the text, and then its unfinished
    /// one. Each row of `table` (`index.entries()` long) gets where they are
    /// in the caches, in blocks, and `lens` how many tokens they have:
    /// `paged_attention` over them is that of `index.over_picks(p)`. `q_h` are
    /// the row's query heads in `qk`, normed with `weight` and turned by its
    /// position; `p` gives the pages; `tiles` are `attention_tiles` of
    /// `index.tile_rows()` that cover the step; `scores` is scratch of
    /// `index.scratch(p.max_len(), rows)`.
    #[allow(clippy::too_many_arguments)]
    fn pick_blocks(
        &self,
        _qk: &Self::Buffer,
        _index: &BlockIndex,
        _weight: &Self::Buffer,
        _eps: f32,
        _theta: f32,
        _positions: &Self::Indices,
        _cache: &Self::Buffer,
        _p: &PagedAttention,
        _page_table: &Self::Indices,
        _seq_lens: &Self::Indices,
        _tiles: &Self::Indices,
        _scores: &mut Self::Buffer,
        _table: &mut Self::Indices,
        _lens: &mut Self::Indices,
    ) -> Result<(), BackendError> {
        Err(no_blocks("pick_blocks"))
    }

    /// The attention kernels this backend has. Every backend accepts every
    /// kernel; one with a single implementation lists only `Reference`.
    fn attention_kernels(&self) -> Vec<AttentionKernel> {
        vec![AttentionKernel::Reference]
    }

    /// Attention for every row in use (one per entry of `seq_lens`), each
    /// over its own pages up to its own length, with `p.kernel`. `scores` is
    /// scratch of `p.scratch(rows)` values. `tiles` is used by the tiled and
    /// tensor-prefill kernels only: (first row, rows) pairs from
    /// `attention_tiles`, of at most `p.tile_rows()` rows.
    #[allow(clippy::too_many_arguments)]
    fn paged_attention(
        &self,
        q: &Self::Buffer,
        k_cache: &Self::Buffer,
        v_cache: &Self::Buffer,
        p: &PagedAttention,
        page_table: &Self::Indices,
        seq_lens: &Self::Indices,
        tiles: &Self::Indices,
        scores: &mut Self::Buffer,
        out: &mut Self::Buffer,
    ) -> Result<(), BackendError>;

    /// For each of the first `rows` rows of `logits` (`vocab` long), the index
    /// of its largest value; written to `out` as `rows` indices below `vocab`.
    fn argmax_rows(
        &self,
        logits: &Self::Buffer,
        vocab: usize,
        rows: usize,
        out: &mut Self::Indices,
    ) -> Result<(), BackendError>;

    /// Makes `plan`'s edits in `logits` (rows of `vocab`), then gives for
    /// each of its asks, a row each from the first, what `rank_row` does.
    fn rank_rows(
        &self,
        logits: &mut Self::Buffer,
        vocab: usize,
        plan: &RankPlan,
        out: &mut Ranked,
    ) -> Result<(), BackendError>;
}

fn unsupported(dtype: Dtype) -> BackendError {
    BackendError::Device(format!(
        "this backend cannot store values as {}",
        dtype.name()
    ))
}

fn shape(op: &'static str, detail: String) -> BackendError {
    BackendError::Shape { op, detail }
}

fn no_streams(op: &'static str) -> BackendError {
    shape(op, "this backend has no hyper-connections".to_string())
}

fn no_blocks(op: &'static str) -> BackendError {
    shape(op, "this backend has no sparse attention".to_string())
}

fn no_experts(op: &'static str) -> BackendError {
    shape(
        op,
        "this backend runs no mixture-of-experts layers".to_string(),
    )
}

/// `a * b`, or a `Shape` error naming `op` if it overflows.
fn product(op: &'static str, a: usize, b: usize) -> Result<usize, BackendError> {
    a.checked_mul(b)
        .ok_or_else(|| shape(op, format!("{a} × {b} overflows")))
}

fn no_latents(op: &'static str) -> BackendError {
    shape(op, "this backend has no latent attention".to_string())
}

/// Each buffer must hold at least `rows` rows of `width` values.
pub fn check_rows(
    op: &'static str,
    rows: usize,
    width: usize,
    lens: &[usize],
) -> Result<(), BackendError> {
    let need = product(op, rows, width)?;
    if let Some(len) = lens.iter().find(|&&len| len < need) {
        return Err(shape(
            op,
            format!("a buffer of {len} values cannot hold {rows} rows of {width}"),
        ));
    }
    Ok(())
}

/// `src` fits in an index buffer of `capacity`, and every value is below `limit`.
pub fn check_indices(src: &[u32], limit: u32, capacity: usize) -> Result<(), BackendError> {
    if src.len() > capacity {
        return Err(shape(
            "indices",
            format!("{} values do not fit in {capacity}", src.len()),
        ));
    }
    if let Some(v) = src.iter().find(|&&v| v >= limit) {
        return Err(shape(
            "indices",
            format!("value {v} is not below the limit {limit}"),
        ));
    }
    Ok(())
}

/// `src[src_at..src_at + len]` and `dst[dst_at..dst_at + len]` must both exist.
pub fn check_copy(
    src: usize,
    src_at: usize,
    dst: usize,
    dst_at: usize,
    len: usize,
) -> Result<(), BackendError> {
    let fits = |total: usize, at: usize| at.checked_add(len).is_some_and(|end| end <= total);
    if !fits(src, src_at) || !fits(dst, dst_at) {
        return Err(shape(
            "copy",
            format!("{len} values from {src_at} of {src} into {dst_at} of {dst}"),
        ));
    }
    Ok(())
}

/// Both ranges of `len` lie inside a buffer of `total` values and do not
/// overlap.
pub fn check_copy_within(
    total: usize,
    src_at: usize,
    dst_at: usize,
    len: usize,
) -> Result<(), BackendError> {
    let fits = |at: usize| at.checked_add(len).is_some_and(|end| end <= total);
    let apart = src_at + len <= dst_at || dst_at + len <= src_at;
    if !fits(src_at) || !fits(dst_at) || !apart {
        return Err(shape(
            "copy_within",
            format!("{len} values from {src_at} to {dst_at} of {total}"),
        ));
    }
    Ok(())
}

/// `w` is whole rows of `cols`; `x` and `out` hold `rows` rows of their width.
/// Returns the number of output features.
pub fn check_matmul(
    w: usize,
    x: usize,
    out: usize,
    rows: usize,
    cols: usize,
) -> Result<usize, BackendError> {
    if cols == 0 || !w.is_multiple_of(cols) {
        return Err(shape(
            "matmul",
            format!("w has {w} values, not whole rows of {cols}"),
        ));
    }
    let outs = w / cols;
    check_rows("matmul", rows, cols, &[x])?;
    check_rows("matmul", rows, outs, &[out])?;
    Ok(outs)
}

/// As `check_matmul`, the outputs being values `at..` of rows of `stride`.
pub fn check_matmul_part(
    (w, x, out): (usize, usize, usize),
    (rows, cols): (usize, usize),
    (at, stride): (usize, usize),
) -> Result<usize, BackendError> {
    let outs = w.checked_div(cols).unwrap_or(0);
    if at + outs > stride {
        return Err(shape(
            "matmul_part",
            format!("outputs {at} to {} of rows of {stride}", at + outs),
        ));
    }
    check_rows("matmul_part", rows, stride, &[out])?;
    check_matmul(w, x, out, rows, cols)
}

/// The ids select rows of `table`; `out` holds one row per id.
pub fn check_gather(
    table: usize,
    row_len: usize,
    ids_count: usize,
    ids_limit: u32,
    out: usize,
) -> Result<(), BackendError> {
    if row_len == 0 || (ids_limit as usize) > table / row_len {
        return Err(shape(
            "gather_rows",
            format!(
                "ids up to {ids_limit} do not fit a table of {table} values in rows of {row_len}"
            ),
        ));
    }
    check_rows("gather_rows", ids_count, row_len, &[out])
}

/// `x` holds `rows` rows of `n_heads` heads of an even `head_dim`.
pub fn check_rope(
    x: usize,
    n_heads: usize,
    head_dim: usize,
    rows: usize,
) -> Result<(), BackendError> {
    if !head_dim.is_multiple_of(2) {
        return Err(shape("rope", format!("head_dim {head_dim} is odd")));
    }
    check_rows("rope", rows, product("rope", n_heads, head_dim)?, &[x])
}

/// `x` holds `rows` rows of heads of an even size, `angles` one for each pair
/// of a head in each.
pub fn check_rope_by(
    x: usize,
    n_heads: usize,
    head_dim: usize,
    rows: usize,
    angles: usize,
) -> Result<(), BackendError> {
    check_rope(x, n_heads, head_dim, rows)?;
    check_rows("rope_by", rows, head_dim / 2, &[angles])
}

/// `qkv` holds one row of `layout` per position and `q` one row of queries;
/// the slots fit both caches; positions and slots come one per row; the
/// head size is even.
#[allow(clippy::too_many_arguments)]
pub fn check_rope_write_kv(
    qkv: usize,
    layout: QkvLayout,
    prep: QkvPrep<'_, usize>,
    positions: usize,
    slots: usize,
    slots_limit: u32,
    q: usize,
    k_cache: usize,
    v_cache: usize,
) -> Result<(), BackendError> {
    let op = "rope_write_kv";
    if !layout.head_dim.is_multiple_of(2) || layout.head_dim == 0 {
        return Err(shape(
            op,
            format!("head_dim {} is odd or 0", layout.head_dim),
        ));
    }
    let each = if prep.axes.is_some() { 3 } else { 1 };
    if positions != each * slots {
        return Err(shape(
            op,
            format!("{positions} positions, {each} a row, for {slots} slots"),
        ));
    }
    let rotary = prep.rotary(layout.head_dim);
    if !rotary.is_multiple_of(2)
        || rotary > layout.head_dim
        || prep.pairs(layout.head_dim) > rotary / 2
    {
        return Err(shape(
            op,
            format!(
                "rotary over {rotary} of a head of {}, {} pairs turning",
                layout.head_dim,
                prep.pairs(layout.head_dim)
            ),
        ));
    }
    check_rows(op, slots, layout.width(), &[qkv])?;
    check_rows(op, slots, layout.q_dim(), &[q])?;
    if let Some(&freqs) = prep.inv_freq
        && freqs != rotary / 2
    {
        return Err(shape(
            op,
            format!(
                "{freqs} inverse frequencies for {} rotated pairs",
                rotary / 2
            ),
        ));
    }
    if let Some((_, original)) = prep.query_scale
        && original <= 0.0
    {
        return Err(shape(
            op,
            format!("a query scale over {original} positions"),
        ));
    }
    if let Some(&bias) = prep.bias {
        check_rows(op, 1, layout.width(), &[bias])?;
    }
    match (prep.q_norm, prep.k_norm) {
        (None, None) => {}
        (Some(&qn), Some(&kn)) => check_rows(op, 1, layout.head_dim, &[qn, kn])?,
        // Queries alone need no key norm.
        (Some(&qn), None) if layout.n_kv_heads == 0 => check_rows(op, 1, layout.head_dim, &[qn])?,
        _ => {
            return Err(shape(
                op,
                "a norm for queries or keys but not both".to_string(),
            ));
        }
    }
    check_rows(
        op,
        slots_limit as usize,
        layout.kv_dim(),
        &[k_cache, v_cache],
    )
}

/// `mix_rows`'s sources, base and output hold its rows, and its
/// coefficients every row's.
pub fn check_mix_rows(
    srcs: &[usize],
    coefs: usize,
    mix: RowMix,
    base: Option<usize>,
    out: usize,
) -> Result<(), BackendError> {
    let op = "mix_rows";
    if srcs.is_empty() || srcs.len() > MAX_MIX {
        return Err(shape(
            op,
            format!("{} sources, 1 to {MAX_MIX} allowed", srcs.len()),
        ));
    }
    if mix.at + srcs.len() > mix.stride {
        return Err(shape(
            op,
            format!(
                "coefficients {}..{} past a stride of {}",
                mix.at,
                mix.at + srcs.len(),
                mix.stride
            ),
        ));
    }
    let mut all = srcs.to_vec();
    all.extend(base);
    all.push(out);
    check_rows(op, mix.rows, mix.width, &all)?;
    check_rows(op, mix.rows, mix.stride, &[coefs])
}

/// `gate_up` holds `rows` rows of `2 × ff` and `out` `rows` rows of `ff`.
pub fn check_swiglu(
    gate_up: usize,
    ff: usize,
    rows: usize,
    out: usize,
) -> Result<(), BackendError> {
    check_rows("swiglu", rows, product("swiglu", 2, ff)?, &[gate_up])?;
    check_rows("swiglu", rows, ff, &[out])
}

/// LayerNorm sizes: `x` and `out` hold `rows` rows of the weight's length,
/// and the bias is as long as the weight.
pub fn check_layer_norm(
    op: &'static str,
    x: usize,
    weight: usize,
    bias: usize,
    rows: usize,
    out: usize,
) -> Result<(), BackendError> {
    if weight == 0 || bias != weight {
        return Err(shape(op, format!("weight of {weight} and bias of {bias}")));
    }
    check_rows(op, rows, weight, &[x, out])
}

/// `x` holds `rows` rows of the bias's length.
pub fn check_bias_add(x: usize, bias: usize, rows: usize) -> Result<(), BackendError> {
    if bias == 0 {
        return Err(shape("bias_add", "an empty bias".to_string()));
    }
    check_rows("bias_add", rows, bias, &[x])
}

/// The convolution fits, `x` holds `batch` sequences of its input and `out`
/// as many of its unfolded output. Returns the output rows per sequence.
pub fn check_im2col(
    x: usize,
    conv: Conv1d,
    batch: usize,
    out: usize,
) -> Result<usize, BackendError> {
    let op = "im2col";
    let rows = conv
        .out_rows()
        .ok_or_else(|| shape(op, format!("{conv:?} has no output rows")))?;
    if conv.channels == 0 {
        return Err(shape(op, "no channels".to_string()));
    }
    let seqs = product(op, batch, conv.rows)?;
    check_rows(op, seqs, conv.channels, &[x])?;
    check_rows(op, product(op, batch, rows)?, conv.width(), &[out])?;
    Ok(rows)
}

/// The convolution fits, `x` holds `batch` of its images and `out` as many
/// unfolded outputs. Returns each image's output rows and columns.
pub fn check_im2col_2d(
    x: usize,
    conv: Conv2d,
    batch: usize,
    out: usize,
) -> Result<(usize, usize), BackendError> {
    let op = "im2col_2d";
    let (rows, cols) = conv
        .out_shape()
        .ok_or_else(|| shape(op, format!("{conv:?} has no output")))?;
    if conv.channels == 0 {
        return Err(shape(op, "no channels".to_string()));
    }
    let images = product(op, batch, product(op, conv.rows, conv.cols)?)?;
    check_rows(op, images, conv.channels, &[x])?;
    let outs = product(op, batch, product(op, rows, cols)?)?;
    check_rows(op, outs, conv.width(), &[out])?;
    Ok((rows, cols))
}

/// A `soften` of `rows` rows.
pub fn check_soften(
    x: usize,
    vocab: usize,
    rows: usize,
    temperature: f32,
    [draws, entropy, picks]: [usize; 3],
) -> Result<(), BackendError> {
    let op = "soften";
    // Not a number is no temperature either.
    if vocab == 0 || !(temperature > 0.0 && temperature.is_finite()) {
        return Err(shape(
            op,
            format!("a temperature of {temperature} over {vocab} tokens"),
        ));
    }
    check_rows(op, rows, vocab, &[x])?;
    check_rows(op, rows, 1, &[draws, entropy])?;
    check_rows(op, rows, 2, &[picks])
}

/// A `mix_table` of `rows` rows; returns the rows of the table.
pub fn check_mix_table(
    x: usize,
    table: usize,
    row_len: usize,
    rows: usize,
    out: usize,
) -> Result<usize, BackendError> {
    let op = "mix_table";
    if row_len == 0 || table == 0 || !table.is_multiple_of(row_len) {
        return Err(shape(
            op,
            format!("a table of {table} values in rows of {row_len}"),
        ));
    }
    check_rows(op, rows, table / row_len, &[x])?;
    check_rows(op, rows, row_len, &[out])?;
    Ok(table / row_len)
}

/// A `cumulative_norm` of `rows` rows.
pub fn check_cumulative_norm(
    x: usize,
    w: usize,
    rows: usize,
    row_len: usize,
    stats: usize,
) -> Result<(), BackendError> {
    let op = "cumulative_norm";
    if w == 0 || row_len == 0 || !row_len.is_multiple_of(w) {
        return Err(shape(op, format!("{w} weights for rows of {row_len}")));
    }
    check_rows(op, rows, row_len, &[x])?;
    check_rows(op, rows, 2, &[stats])
}

/// `bounds` holds a (first, end) pair for each of `rows` rows, each a
/// window that contains its row (the values are below `rows + 1`).
pub fn check_bounds(
    op: &'static str,
    count: usize,
    limit: u32,
    rows: usize,
) -> Result<(), BackendError> {
    if count != 2 * rows || limit as usize > rows + 1 {
        return Err(shape(
            op,
            format!("{count} bound values below {limit} are not windows of {rows} rows"),
        ));
    }
    Ok(())
}

pub fn check_channel_norm(
    x: usize,
    rows: usize,
    channels: usize,
    weight: usize,
    bias: usize,
    out: usize,
) -> Result<(), BackendError> {
    let op = "channel_norm";
    if weight != channels || bias != channels {
        return Err(shape(
            op,
            format!("{weight} weights and {bias} biases for {channels} channels"),
        ));
    }
    check_rows(op, channels, rows, &[x, out])
}

#[allow(clippy::too_many_arguments)]
pub fn check_grouped_conv1d(
    x: usize,
    w: usize,
    bias: usize,
    rows: usize,
    channels: usize,
    groups: usize,
    kernel: usize,
    out: usize,
) -> Result<(), BackendError> {
    let op = "grouped_conv1d";
    if groups == 0 || kernel == 0 || !channels.is_multiple_of(groups) {
        return Err(shape(
            op,
            format!("{channels} channels in {groups} groups, kernel {kernel}"),
        ));
    }
    if w != channels * (channels / groups) * kernel || bias != channels {
        return Err(shape(
            op,
            format!("{w} weights and {bias} biases for {channels} channels in {groups} groups"),
        ));
    }
    check_rows(op, channels, rows, &[x, out])
}

pub fn check_lstm_cell(
    gates: usize,
    c: usize,
    h: usize,
    rows: usize,
    hidden: usize,
) -> Result<(), BackendError> {
    let op = "lstm_cell";
    check_rows(op, 4 * hidden, rows, &[gates])?;
    check_rows(op, hidden, rows, &[c, h])
}

pub fn check_depthwise_conv1d(
    x: usize,
    w: usize,
    bias: usize,
    rows: usize,
    channels: usize,
    kernel: usize,
    out: usize,
) -> Result<(), BackendError> {
    let op = "depthwise_conv1d";
    if kernel == 0 || kernel.is_multiple_of(2) {
        return Err(shape(op, format!("a kernel of {kernel}: it must be odd")));
    }
    check_rows(op, rows, channels, &[x, out])?;
    check_rows(op, channels, kernel, &[w])?;
    check_rows(op, 1, channels, &[bias])
}

/// Returns each image's output rows and columns.
pub fn check_depthwise_conv2d(
    x: usize,
    w: usize,
    bias: usize,
    conv: Conv2d,
    batch: usize,
    out: usize,
) -> Result<(usize, usize), BackendError> {
    let op = "depthwise_conv2d";
    let (rows, cols) = conv
        .out_shape()
        .ok_or_else(|| shape(op, format!("{conv:?} has no output")))?;
    if conv.channels == 0 {
        return Err(shape(op, "no channels".to_string()));
    }
    let images = product(op, batch, product(op, conv.rows, conv.cols)?)?;
    check_rows(op, images, conv.channels, &[x])?;
    check_rows(
        op,
        product(op, batch, product(op, rows, cols)?)?,
        conv.channels,
        &[out],
    )?;
    check_rows(op, conv.channels, conv.kernel * conv.kernel, &[w])?;
    check_rows(op, 1, conv.channels, &[bias])?;
    Ok((rows, cols))
}

pub fn check_rel_pos_attention(
    qkv: usize,
    p: usize,
    u: usize,
    v: usize,
    a: RelPosAttention,
    out: usize,
) -> Result<(), BackendError> {
    let op = "rel_pos_attention";
    let width = product(op, a.heads, a.head_dim)?;
    if width == 0 || a.positions.is_multiple_of(2) {
        return Err(shape(
            op,
            format!("{a:?}: heads and an odd position table are needed"),
        ));
    }
    check_rows(op, a.rows, 3 * width, &[qkv])?;
    check_rows(op, a.rows, width, &[out])?;
    check_rows(op, a.positions, width, &[p])?;
    check_rows(op, 1, width, &[u, v])
}

/// `src` holds a row for each index in use, every index names a row of
/// `out` (below `limit`), and `out` holds them.
pub fn check_scatter(
    src: usize,
    row_len: usize,
    count: usize,
    limit: u32,
    out: usize,
) -> Result<(), BackendError> {
    let op = "scatter_rows";
    if row_len == 0 {
        return Err(shape(op, "rows of no values".to_string()));
    }
    check_rows(op, count, row_len, &[src])?;
    check_rows(op, limit as usize, row_len, &[out])
}

/// `x` and `gate` hold `n` values each.
pub fn check_sigmoid_mul(x: usize, gate: usize, n: usize) -> Result<(), BackendError> {
    check_rows("sigmoid_mul", 1, n, &[x, gate])
}

/// A step's chunk spans (`SPAN` values each, as written by the model) are
/// whole, in order, inside `rows` rows, and name slots below `slots`.
/// Returns the rows they cover.
pub fn check_spans(
    op: &'static str,
    spans: &[u32],
    slots: usize,
    rows: usize,
) -> Result<usize, BackendError> {
    if !spans.len().is_multiple_of(SPAN) {
        return Err(shape(
            op,
            format!("{} span values, not whole spans", spans.len()),
        ));
    }
    let mut next = 0usize;
    for s in spans.chunks_exact(SPAN) {
        let (first, n, slot, fresh) = (s[0] as usize, s[1] as usize, s[2] as usize, s[3]);
        if first != next || n == 0 || slot >= slots || fresh > 1 {
            return Err(shape(
                op,
                format!("span {s:?} after row {next}, {slots} slots"),
            ));
        }
        next = first + n;
    }
    if next > rows {
        return Err(shape(op, format!("spans reach row {next} of {rows}")));
    }
    Ok(next)
}

/// Sizes for `rg_lru`, all but the spans': of `x`, `out`, the weights in their
/// order, the two states and the scratch. Returns the slots there are.
pub fn check_rg_lru(
    lru: RgLru,
    rows: usize,
    [x, out]: [usize; 2],
    weights: [usize; 5],
    [conv_state, state]: [usize; 2],
    scratch: usize,
) -> Result<usize, BackendError> {
    let op = "rg_lru";
    if !lru.valid() {
        return Err(shape(op, format!("{lru:?} is not a shape the kernels run")));
    }
    let w = lru.width;
    let needed = [w * lru.taps, w, 2 * w * lru.block(), 2 * w, w];
    if weights != needed {
        return Err(shape(op, format!("weights of {weights:?}, not {needed:?}")));
    }
    check_rows(op, rows, w, &[x, out])?;
    check_rows(op, 1, lru.scratch(rows), &[scratch])?;
    let slots = state / w;
    check_rows(op, slots, lru.conv_state(), &[conv_state])?;
    Ok(slots)
}

/// Sizes for `conv1d_silu`: `rows` input rows of `in_width`, the weights,
/// `slots` states, and `rows` output rows of `conv_dim`.
pub fn check_conv1d(
    net: DeltaNet,
    input: usize,
    weight: usize,
    state: usize,
    rows: usize,
    out: usize,
) -> Result<usize, BackendError> {
    let op = "conv1d_silu";
    if !net.valid() {
        return Err(shape(op, format!("{net:?} is not a shape the kernels run")));
    }
    check_rows(op, rows, net.in_width(), &[input])?;
    check_rows(op, net.conv_dim(), net.conv_kernel, &[weight])?;
    check_rows(op, rows, net.conv_dim(), &[out])?;
    Ok(state / net.conv_state().max(1))
}

/// Sizes for `gated_delta_rule` but the state's.
#[allow(clippy::too_many_arguments)]
pub fn check_delta_rule(
    net: DeltaNet,
    conv: usize,
    input: usize,
    a_log: usize,
    dt_bias: usize,
    rows: usize,
    out: usize,
) -> Result<(), BackendError> {
    let op = "gated_delta_rule";
    if !net.valid() {
        return Err(shape(op, format!("{net:?} is not a shape the kernels run")));
    }
    check_rows(op, rows, net.conv_dim(), &[conv])?;
    check_rows(op, rows, net.in_width(), &[input])?;
    check_rows(op, 1, net.n_v_heads, &[a_log, dt_bias])?;
    check_rows(op, rows, net.value_dim(), &[out])
}

/// Sizes for `gated_rms_norm`.
pub fn check_gated_rms_norm(
    net: DeltaNet,
    x: usize,
    input: usize,
    weight: usize,
    rows: usize,
    out: usize,
) -> Result<(), BackendError> {
    let op = "gated_rms_norm";
    check_rows(op, rows, net.value_dim(), &[x, out])?;
    check_rows(op, rows, net.in_width(), &[input])?;
    check_rows(op, 1, net.v_dim, &[weight])
}

/// `logits` holds `rows` rows of `vocab`, and `out` has room for one index
/// per row. Returns the limit of the results: `vocab`.
pub fn check_argmax(
    logits: usize,
    vocab: usize,
    rows: usize,
    out_capacity: usize,
) -> Result<u32, BackendError> {
    let op = "argmax_rows";
    check_rows(op, rows, vocab, &[logits])?;
    check_rows(op, rows, 1, &[out_capacity])?;
    match u32::try_from(vocab) {
        Ok(limit) if limit > 0 => Ok(limit),
        _ => Err(shape(
            op,
            format!("a vocabulary of {vocab} cannot be indexed"),
        )),
    }
}

/// `logits` holds a row of `vocab` per ask, token ids fit an index, every
/// ask's mask is among the plan's, and every edit is in one of the rows.
pub fn check_rank(logits: usize, vocab: usize, plan: &RankPlan) -> Result<(), BackendError> {
    let (op, asks) = ("rank_rows", plan.asks.len());
    check_argmax(logits, vocab, asks, asks)?;
    let held = plan.masks.len() / mask_words(vocab);
    let stray = |m: u32| m != NO_MASK && m as usize >= held;
    if let Some(a) = plan.asks.iter().find(|a| stray(a.mask)) {
        return Err(shape(op, format!("mask {} of {held}", a.mask)));
    }
    match plan.edits.iter().find(|e| e.at as usize >= asks * vocab) {
        Some(e) => Err(shape(
            op,
            format!("an edit at {} of {}", e.at, asks * vocab),
        )),
        None => Ok(()),
    }
}

/// `k` and `v` hold one row per slot; every slot exists in both caches.
pub fn check_write_kv(
    k: usize,
    v: usize,
    kv_dim: usize,
    rows: usize,
    slots_limit: u32,
    k_cache: usize,
    v_cache: usize,
) -> Result<(), BackendError> {
    check_rows("write_kv", rows, kv_dim, &[k, v])?;
    check_rows(
        "write_kv",
        slots_limit as usize,
        kv_dim,
        &[k_cache, v_cache],
    )
}

/// The error of a buffer other than a KV cache asked for as `Dtype::I4`.
pub fn int4_is_a_cache(op: &'static str) -> BackendError {
    shape(op, "int4 is a way to store a KV cache only".to_string())
}

/// Heads of `head_dim` values can be kept as int8.
pub fn check_int8_cache(op: &'static str, head_dim: usize) -> Result<(), BackendError> {
    if int8_cache_fits(head_dim) {
        return Ok(());
    }
    Err(shape(
        op,
        format!("an int8 KV cache needs heads of a power of two, not {head_dim} values"),
    ))
}

/// Every buffer fits the shape, every page id names a page that exists in
/// both caches, and no sequence is longer than its row of the page table.
#[allow(clippy::too_many_arguments)]
pub fn check_paged_attention(
    q: usize,
    k_cache: usize,
    v_cache: usize,
    p: &PagedAttention,
    table_count: usize,
    table_limit: u32,
    batch: usize,
    lens_limit: u32,
    tiles_count: usize,
    tiles_limit: u32,
    scores: usize,
    out: usize,
) -> Result<(), BackendError> {
    let PagedAttention {
        n_heads,
        n_kv_heads,
        head_dim,
        page_size,
        max_pages,
        kernel,
        ..
    } = *p;
    let op = "paged_attention";
    let fail = |detail: String| Err(shape(op, detail));
    if head_dim == 0 || page_size == 0 || n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        return fail(format!("{p:?} is not a valid shape"));
    }
    let q_dim = product(op, n_heads, head_dim)?;
    check_rows(op, batch, q_dim, &[q, out])?;
    if table_count != product(op, batch, max_pages)? {
        return fail(format!(
            "the page table has {table_count} entries, not {batch} rows of {max_pages}"
        ));
    }
    let page_values = product(op, product(op, page_size, n_kv_heads)?, head_dim)?;
    check_rows(op, table_limit as usize, page_values, &[k_cache, v_cache])?;
    let max_len = product(op, max_pages, page_size)?;
    if lens_limit as usize > max_len + 1 {
        return fail(format!(
            "sequence lengths up to {lens_limit} exceed {max_pages} pages of {page_size}"
        ));
    }
    if !p.supported() {
        return fail(format!("the {} kernel cannot run {p:?}", kernel.name()));
    }
    if kernel.takes_tiles()
        && (tiles_count == 0 || !tiles_count.is_multiple_of(2) || tiles_limit as usize > batch + 1)
    {
        return fail(format!(
            "{tiles_count} tile values below {tiles_limit} are not (first row, rows) pairs of {batch} rows"
        ));
    }
    let need = p
        .scratch(batch)
        .ok_or_else(|| shape(op, format!("the scratch for {batch} rows overflows")))?;
    if scores < need {
        return fail(format!(
            "the {} kernel needs {need} scratch values, not {scores}",
            kernel.name()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paged() -> PagedAttention {
        PagedAttention {
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
            page_size: 4,
            max_pages: 3,
            kernel: AttentionKernel::Reference,
            kv_dtype: Dtype::F32,
            rules: Default::default(),
        }
    }

    #[test]
    fn rows_must_fit_every_buffer() {
        assert!(check_rows("add", 3, 4, &[12, 20]).is_ok());
        assert!(check_rows("add", 3, 4, &[12, 11]).is_err());
        assert!(check_rows("add", usize::MAX, 2, &[1]).is_err()); // no overflow
    }

    #[test]
    fn indices_must_fit_and_stay_below_the_limit() {
        assert!(check_indices(&[0, 4, 9], 10, 3).is_ok());
        assert!(check_indices(&[0, 10], 10, 3).is_err());
        assert!(check_indices(&[1, 2, 3, 4], 10, 3).is_err());
    }

    #[test]
    fn host_indices_keep_count_and_limit() {
        let mut ids = HostIndices::new(4);
        ids.set(&[7, 3], 10);
        assert_eq!(ids.values(), &[7, 3]);
        assert_eq!((ids.capacity(), ids.count(), ids.limit()), (4, 2, 10));
    }

    #[test]
    fn copy_must_fit_both_buffers() {
        assert!(check_copy(10, 2, 8, 0, 8).is_ok());
        assert!(check_copy(10, 3, 8, 0, 8).is_err());
        assert!(check_copy(10, usize::MAX, 8, 0, 2).is_err());
    }

    #[test]
    fn matmul_needs_whole_rows_of_weights() {
        assert_eq!(check_matmul(6, 6, 4, 2, 3), Ok(2));
        assert!(check_matmul(5, 6, 4, 2, 3).is_err()); // w not whole rows
        assert!(check_matmul(6, 5, 4, 2, 3).is_err()); // x too short
        assert!(check_matmul(6, 6, 3, 2, 3).is_err()); // out too short
    }

    #[test]
    fn gather_ids_must_name_rows_of_the_table() {
        assert!(check_gather(12, 4, 2, 3, 8).is_ok());
        assert!(check_gather(12, 4, 2, 4, 8).is_err()); // id 3 would be past 3 rows
        assert!(check_gather(12, 4, 3, 3, 8).is_err()); // out too short
    }

    #[test]
    fn argmax_needs_whole_rows_and_room_for_each_result() {
        assert_eq!(check_argmax(12, 4, 3, 3), Ok(4));
        assert!(check_argmax(11, 4, 3, 3).is_err()); // logits too short
        assert!(check_argmax(12, 4, 3, 2).is_err()); // no room for 3 results
        assert!(check_argmax(0, 0, 0, 0).is_err()); // nothing to index
    }

    #[test]
    fn the_fused_ops_check_their_rows() {
        let l = QkvLayout {
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 8,
        };
        assert_eq!((l.q_dim(), l.kv_dim(), l.width()), (32, 16, 64));
        let none = QkvPrep::none;
        // 2 rows; caches of 6 slots.
        assert!(check_rope_write_kv(128, l, none(), 2, 2, 6, 64, 96, 96).is_ok());
        assert!(check_rope_write_kv(127, l, none(), 2, 2, 6, 64, 96, 96).is_err()); // qkv short
        assert!(check_rope_write_kv(128, l, none(), 2, 2, 6, 63, 96, 96).is_err()); // q short
        assert!(check_rope_write_kv(128, l, none(), 2, 2, 7, 64, 96, 96).is_err()); // slot 6 past
        assert!(check_rope_write_kv(128, l, none(), 1, 2, 6, 64, 96, 96).is_err()); // a position missing
        let odd = QkvLayout { head_dim: 7, ..l };
        assert!(check_rope_write_kv(1000, odd, none(), 1, 1, 1, 100, 100, 100).is_err());
        let with = |bias, qn, kn| QkvPrep {
            bias: Some(bias),
            q_norm: qn,
            k_norm: kn,
            norm_eps: 1e-6,
            ..QkvPrep::none()
        };
        assert!(
            check_rope_write_kv(128, l, with(&64, Some(&8), Some(&8)), 2, 2, 6, 64, 96, 96).is_ok()
        );
        assert!(check_rope_write_kv(128, l, with(&63, None, None), 2, 2, 6, 64, 96, 96).is_err()); // bias short
        assert!(
            check_rope_write_kv(128, l, with(&64, Some(&7), Some(&8)), 2, 2, 6, 64, 96, 96)
                .is_err()
        );
        assert!(
            check_rope_write_kv(128, l, with(&64, Some(&8), None), 2, 2, 6, 64, 96, 96).is_err()
        );
        // YaRN's table: one frequency per rotated pair.
        let freqs = |n| QkvPrep {
            inv_freq: Some(n),
            ..QkvPrep::none()
        };
        assert!(check_rope_write_kv(128, l, freqs(&4), 2, 2, 6, 64, 96, 96).is_ok());
        assert!(check_rope_write_kv(128, l, freqs(&3), 2, 2, 6, 64, 96, 96).is_err());
        let scaled = QkvPrep {
            query_scale: Some((0.1, 0.0)),
            ..QkvPrep::none()
        };
        assert!(check_rope_write_kv(128, l, scaled, 2, 2, 6, 64, 96, 96).is_err());
        assert!(check_swiglu(24, 4, 3, 12).is_ok());
        assert!(check_swiglu(23, 4, 3, 12).is_err());
        assert!(check_swiglu(24, 4, 3, 11).is_err());
    }

    #[test]
    fn tensor_decode_needs_an_f16_cache_and_a_head_of_64_128_or_256() {
        let p = PagedAttention {
            n_heads: 12,
            n_kv_heads: 2,
            head_dim: 128,
            page_size: 16,
            max_pages: 64,
            kernel: AttentionKernel::TensorDecode,
            kv_dtype: Dtype::F16,
            rules: Default::default(),
        };
        assert!(p.supported());
        assert!(PagedAttention { head_dim: 64, ..p }.supported());
        assert!(
            !PagedAttention {
                kv_dtype: Dtype::F32,
                ..p
            }
            .supported()
        );
        assert!(!PagedAttention { head_dim: 96, ..p }.supported());
        assert!(PagedAttention { head_dim: 256, ..p }.supported());
        assert!(!PagedAttention { head_dim: 512, ..p }.supported());
        assert!(!PagedAttention { n_heads: 18, ..p }.supported()); // a group of 9
        // It has the score rules; tensor-prefill does not.
        let gemma = ScoreRules {
            window: 4096,
            ranged: false,
            softcap: 50.0,
            scale: 0.0625,
        };
        assert!(PagedAttention { rules: gemma, ..p }.supported());
        assert!(
            !PagedAttention {
                rules: gemma,
                kernel: AttentionKernel::TensorPrefill,
                ..p
            }
            .supported()
        );
        // The same scratch as flash-decode.
        let flash = PagedAttention {
            kernel: AttentionKernel::FlashDecode,
            ..p
        };
        assert_eq!(p.scratch(7), flash.scratch(7));
        assert_eq!(p.scratch(1000), flash.scratch(1000));
        assert_eq!(
            AttentionKernel::from_name("tensor-decode"),
            Some(AttentionKernel::TensorDecode)
        );
    }

    #[test]
    fn flash_decode_sizes_its_splits_by_the_longest_row() {
        let p = PagedAttention {
            kernel: AttentionKernel::FlashDecode,
            ..paged()
        };
        // paged(): pages of 4, 3 a row: at most 12 positions, one split.
        assert_eq!(p.flash_splits(), 1);
        let long = PagedAttention {
            max_pages: 512,
            page_size: 16,
            ..p
        };
        assert_eq!(long.flash_splits(), FLASH_MAX_SPLITS);
        assert_eq!(
            long.scratch(2),
            Some(2 * long.n_heads * FLASH_MAX_SPLITS * (long.head_dim + 2))
        );
        // Many rows: at most rows + FLASH_SPLIT_ROWS split results.
        assert_eq!(
            long.scratch(1000),
            Some((1000 + FLASH_SPLIT_ROWS) * long.n_heads * (long.head_dim + 2))
        );
        let batch = PagedAttention {
            kernel: AttentionKernel::BatchDecode,
            ..long
        };
        assert_eq!(batch.scratch(1000), long.scratch(1000));
        assert_eq!(
            AttentionKernel::from_name("batch-decode"),
            Some(AttentionKernel::BatchDecode)
        );
        assert!(!p.supported()); // a head of 8 is not a whole warp
        let wide = PagedAttention {
            head_dim: 64,
            n_heads: 16,
            n_kv_heads: 2,
            ..p
        };
        assert!(wide.supported());
        // A group of 9 or 16 is cut into parts; heads are 32 to 256, or 512.
        for (n_heads, head_dim, right) in [
            (18, 64, true),
            (32, 512, true),
            (16, 48, false),
            (16, 384, false),
            (16, 1024, false),
        ] {
            let p = PagedAttention {
                n_heads,
                head_dim,
                ..wide
            };
            assert_eq!(p.supported(), right, "{n_heads} heads of {head_dim}");
        }
    }

    #[test]
    fn rope_and_write_kv_check_their_rows() {
        assert!(check_rope(64, 4, 8, 2).is_ok());
        assert!(check_rope(63, 4, 8, 2).is_err());
        assert!(check_rope(60, 4, 5, 3).is_err()); // odd head_dim
        assert!(check_rope_by(64, 4, 8, 2, 8).is_ok());
        assert!(check_rope_by(64, 4, 8, 2, 7).is_err());
        assert!(check_write_kv(32, 32, 16, 2, 6, 96, 96).is_ok());
        assert!(check_write_kv(32, 32, 16, 2, 7, 96, 96).is_err()); // slot 6 past the cache
    }

    #[test]
    fn paged_attention_checks_every_buffer_and_page() {
        let p = paged();
        // 2 sequences: q/out 2 × 32, table 2 × 3, caches 5 pages of 4 × 16, scores 2 × 4 × 12.
        let ok = |table_limit, lens_limit, cache, scores| {
            check_paged_attention(
                64,
                cache,
                cache,
                &p,
                6,
                table_limit,
                2,
                lens_limit,
                0,
                0,
                scores,
                64,
            )
            .is_ok()
        };
        assert!(ok(5, 13, 320, 96));
        assert!(!ok(6, 13, 320, 96)); // a page id past the cache
        assert!(!ok(5, 14, 320, 96)); // a sequence longer than 3 pages of 4
        assert!(!ok(5, 13, 320, 95)); // scores: one row per head per sequence
        assert!(check_paged_attention(64, 320, 320, &p, 5, 5, 2, 13, 0, 0, 96, 64).is_err());
    }

    #[test]
    fn each_kernel_checks_its_own_scratch_and_tiles() {
        let with = |kernel| PagedAttention { kernel, ..paged() };
        let check = |p: &PagedAttention, tiles, tiles_limit, scores| {
            check_paged_attention(64, 320, 320, p, 6, 5, 2, 13, tiles, tiles_limit, scores, 64)
                .is_ok()
        };
        // Split-KV: 1 split of 256 keys, (8 + 2) values per head and row.
        let split = with(AttentionKernel::SplitKv);
        assert_eq!(split.scratch(2), Some(2 * 4 * 10));
        assert!(check(&split, 0, 0, 80) && !check(&split, 0, 0, 79));
        // Tiled: no scratch, but (first row, rows) pairs naming the 2 rows.
        let tiled = with(AttentionKernel::Tiled);
        assert!(check(&tiled, 2, 3, 0));
        assert!(!check(&tiled, 0, 0, 0)); // no tiles
        assert!(!check(&tiled, 3, 3, 0)); // not pairs
        assert!(!check(&tiled, 2, 4, 0)); // past the rows
        // Tensor-prefill: the same tiles, of up to 64 rows, on an f16 cache.
        let tensor = PagedAttention {
            kv_dtype: Dtype::F16,
            head_dim: 64,
            ..with(AttentionKernel::TensorPrefill)
        };
        assert_eq!((tensor.tile_rows(), tensor.scratch(1000)), (64, Some(0)));
        let fits = |p: &PagedAttention, tiles, tiles_limit| {
            let cache = 5 * 4 * 2 * 64;
            check_paged_attention(
                2 * 4 * 64,
                cache,
                cache,
                p,
                6,
                5,
                2,
                13,
                tiles,
                tiles_limit,
                0,
                2 * 4 * 64,
            )
            .is_ok()
        };
        assert!(fits(&tensor, 2, 3));
        assert!(!fits(&tensor, 0, 0)); // no tiles
        assert!(!fits(&tensor, 2, 4)); // past the rows
    }

    #[test]
    fn the_conformer_ops_check_their_shapes() {
        // Kernels must be odd; buffers must hold their rows.
        assert!(check_depthwise_conv1d(12, 6, 2, 6, 2, 3, 12).is_ok());
        assert!(check_depthwise_conv1d(12, 8, 2, 6, 2, 4, 12).is_err());
        assert!(check_depthwise_conv1d(11, 6, 2, 6, 2, 3, 12).is_err());
        let conv = Conv2d {
            rows: 5,
            cols: 4,
            channels: 3,
            kernel: 3,
            stride: 2,
            pad: [[1, 1]; 2],
        };
        // 5 × 4 → 3 × 2 positions, twice.
        assert_eq!(check_depthwise_conv2d(120, 27, 3, conv, 2, 36), Ok((3, 2)));
        assert!(check_depthwise_conv2d(120, 27, 3, conv, 2, 35).is_err());
        let a = RelPosAttention {
            rows: 4,
            heads: 2,
            head_dim: 3,
            positions: 7,
            cap: 0.0,
        };
        assert_eq!((a.width(), a.centre()), (6, 3));
        assert!(check_rel_pos_attention(72, 42, 6, 6, a, 24).is_ok());
        assert!(
            check_rel_pos_attention(72, 42, 6, 6, RelPosAttention { positions: 6, ..a }, 24)
                .is_err()
        );
        assert!(check_rel_pos_attention(71, 42, 6, 6, a, 24).is_err());
        assert!(check_bounds("x", 8, 5, 4).is_ok());
        assert!(check_bounds("x", 8, 6, 4).is_err());
        assert!(check_lstm_cell(8, 2, 2, 1, 2).is_ok());
        assert!(check_lstm_cell(7, 2, 2, 1, 2).is_err());
        assert!(check_lstm_cell(16, 4, 3, 2, 2).is_err());
        assert!(check_channel_norm(6, 3, 2, 2, 2, 6).is_ok());
        assert!(check_channel_norm(6, 3, 2, 3, 2, 6).is_err());
        assert!(check_grouped_conv1d(8, 6, 2, 4, 2, 2, 3, 8).is_ok());
        assert!(check_grouped_conv1d(8, 6, 2, 4, 2, 3, 3, 8).is_err());
        assert!(check_grouped_conv1d(8, 5, 2, 4, 2, 2, 3, 8).is_err());
    }

    #[test]
    fn tensor_prefill_runs_half_caches_with_heads_of_64_to_512() {
        let p = |head_dim, kv_dtype| PagedAttention {
            n_heads: 16,
            n_kv_heads: 4,
            head_dim,
            page_size: 16,
            max_pages: 94,
            kernel: AttentionKernel::TensorPrefill,
            kv_dtype,
            rules: Default::default(),
        };
        for head_dim in [64, 80, 96, 128] {
            assert!(p(head_dim, Dtype::F16).supported(), "heads of {head_dim}");
        }
        assert!(!p(64, Dtype::F32).supported()); // tensor cores read halves
        // Heads of 16 values a step only (MMS's 80, not 72), at most 512.
        assert!(p(256, Dtype::F16).supported()); // Qwen3.5
        assert!(p(512, Dtype::I8).supported()); // Gemma 4's full attention
        assert!(!p(72, Dtype::F16).supported() && !p(1024, Dtype::F16).supported());
        // Any group: a block runs one query head.
        let mha = PagedAttention {
            n_kv_heads: 16,
            ..p(64, Dtype::F16)
        };
        assert!(mha.supported());
        assert_eq!(mha.tile_rows(), TENSOR_PREFILL_ROWS);
    }

    #[test]
    fn kernels_have_names_and_shape_limits() {
        for k in AttentionKernel::ALL {
            assert_eq!(AttentionKernel::from_name(k.name()), Some(k));
        }
        assert_eq!(AttentionKernel::from_name("flash"), None);
        // SmolLM2: 9 query heads on 3 KV heads of 64 → 21 rows fit, capped at 16.
        let smol = PagedAttention {
            n_heads: 9,
            n_kv_heads: 3,
            head_dim: 64,
            page_size: 16,
            max_pages: 128,
            kernel: AttentionKernel::Tiled,
            kv_dtype: Dtype::F32,
            rules: Default::default(),
        };
        assert_eq!((smol.group(), smol.tile_rows(), smol.splits()), (3, 16, 8));
        assert!(smol.supported());
        let wide = PagedAttention {
            head_dim: 256,
            ..smol
        };
        assert!(!wide.supported()); // too wide for the tiled kernel's registers
        assert!(
            PagedAttention {
                kernel: AttentionKernel::Reference,
                ..wide
            }
            .supported()
        );
    }

    #[test]
    fn tiles_cut_each_chunk_into_runs_of_rows() {
        let mut tiles = Vec::new();
        attention_tiles([1, 5, 2], 2, &mut tiles);
        // chunk 0: row 0; chunk 1: rows 1-5 as 1-2, 3-4, 5; chunk 2: rows 6-7.
        assert_eq!(tiles, vec![0, 1, 1, 2, 3, 2, 5, 1, 6, 2]);
    }

    #[test]
    fn im2col_needs_a_kernel_that_fits_and_room_for_its_rows() {
        let conv = Conv1d {
            rows: 3000,
            channels: 80,
            kernel: 3,
            stride: 2,
            pad: 1,
        };
        assert_eq!(conv.out_rows(), Some(1500));
        assert_eq!(
            check_im2col(2 * 3000 * 80, conv, 2, 2 * 1500 * 240),
            Ok(1500)
        );
        assert!(check_im2col(2 * 3000 * 80 - 1, conv, 2, 2 * 1500 * 240).is_err());
        assert!(check_im2col(2 * 3000 * 80, conv, 2, 2 * 1500 * 240 - 1).is_err());
        let one_row = Conv1d {
            rows: 1,
            pad: 1,
            ..conv
        };
        assert_eq!(one_row.out_rows(), Some(1));
        let no_room = Conv1d {
            rows: 0,
            pad: 0,
            ..conv
        };
        assert_eq!(no_room.out_rows(), None);
        assert!(check_im2col(0, no_room, 1, 0).is_err());
        assert!(check_im2col(10, Conv1d { stride: 0, ..conv }, 1, 10).is_err());
    }

    #[test]
    fn im2col_2d_and_scatter_check_their_shapes() {
        // Qwen3-ASR's first convolution: a 1 s chunk, 100 frames × 128 bins.
        let conv = Conv2d {
            rows: 100,
            cols: 128,
            channels: 1,
            kernel: 3,
            stride: 2,
            pad: [[1, 1]; 2],
        };
        assert_eq!(conv.out_shape(), Some((50, 64)));
        assert_eq!(
            check_im2col_2d(3 * 12_800, conv, 3, 3 * 3200 * 9),
            Ok((50, 64))
        );
        assert!(check_im2col_2d(3 * 12_800 - 1, conv, 3, 3 * 3200 * 9).is_err());
        assert!(check_im2col_2d(3 * 12_800, conv, 3, 3 * 3200 * 9 - 1).is_err());
        let tiny = Conv2d {
            rows: 0,
            pad: [[0, 0]; 2],
            ..conv
        };
        assert!(check_im2col_2d(0, tiny, 1, 0).is_err());
        // Gemma 3n's eye: an output for every other pixel, no zero before.
        let eye = Conv2d { cols: 101, ..conv }.same();
        assert_eq!(eye.pad, [[0, 1], [1, 1]]);
        assert_eq!(eye.out_shape(), Some((50, 51)));
        let wide = Conv2d { kernel: 5, ..conv }.same();
        assert_eq!(wide.pad, [[1, 2]; 2]);
        assert!(check_scatter(6, 3, 2, 4, 12).is_ok());
        assert!(check_scatter(5, 3, 2, 4, 12).is_err());
        assert!(check_scatter(6, 3, 2, 5, 12).is_err());
        assert!(check_scatter(6, 0, 2, 4, 12).is_err());
    }

    #[test]
    fn a_cumulative_norm_checks_its_shapes() {
        assert!(check_cumulative_norm(24, 4, 3, 8, 6).is_ok());
        assert!(check_cumulative_norm(24, 3, 3, 8, 6).is_err());
        assert!(check_cumulative_norm(23, 4, 3, 8, 6).is_err());
        assert!(check_cumulative_norm(24, 4, 3, 8, 5).is_err());
    }

    #[test]
    fn a_vec_is_a_buffer() {
        let v = vec![1.0f32, 2.0];
        assert_eq!(DeviceBuffer::len(&v), 2);
        assert!(!DeviceBuffer::is_empty(&v));
    }
}
