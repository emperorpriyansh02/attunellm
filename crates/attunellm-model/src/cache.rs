//! The paged KV cache: every past token's keys and values, per layer, in one
//! pool of equal pages on the backend. Which page belongs to which sequence
//! is decided outside (`attunellm_core::PagePool`); this only holds the memory.

use attunellm_core::{Backend, BackendError, BlockIndex, Dtype, PageMove, cache_bytes};

/// How the KV cache is laid out, and the batch the model is sized for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvLayout {
    /// Tokens per page.
    pub page_size: usize,
    /// Pages in the whole cache.
    pub pages: usize,
    /// The most sequences in one step.
    pub max_batch: usize,
    /// The most tokens in one step, all sequences together: one per
    /// generating sequence, more for prompts read in chunks.
    pub max_tokens: usize,
    /// The most tokens one sequence can hold.
    pub max_context: usize,
    /// Bytes of the host's memory for pages the cache has no room for.
    pub host_bytes: usize,
    /// Pages for the layers with a sliding window, apart from the others'.
    /// `None`: the model keeps them apart where not every page fits, and
    /// gives them what the others leave.
    pub near_pages: Option<usize>,
    /// Hold the longest text the model reads for each of `max_batch`
    /// sequences, or as much of it as the device's memory has room for, in
    /// place of `max_context` and `pages`.
    pub fit: Option<Fit>,
}

/// What a layout may change to hold longer texts (`KvLayout::fit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fit {
    /// Store an f16 KV cache as int8.
    pub cache: bool,
    /// Take steps of fewer tokens.
    pub steps: bool,
    /// Texts of up to this many tokens are asked for, each of which may take
    /// the whole cache: nothing changes if one fits as it is.
    pub most: Option<usize>,
}

/// The step budget `for_batch` gives when the batch is smaller: room for a
/// 256-token prompt chunk.
pub const DEFAULT_STEP_TOKENS: usize = 256;

impl KvLayout {
    /// Enough pages for `max_batch` sequences of `max_context` tokens each,
    /// and a step budget of `max_batch` or 256 tokens, whichever is larger.
    pub fn for_batch(max_batch: usize, max_context: usize, page_size: usize) -> Self {
        Self {
            page_size,
            pages: max_batch * max_context.div_ceil(page_size),
            max_batch,
            max_tokens: max_batch.max(DEFAULT_STEP_TOKENS),
            max_context,
            host_bytes: 0,
            near_pages: None,
            fit: None,
        }
    }
}

pub struct PagedKvCache<B: Backend> {
    keys: Vec<B::Buffer>,
    values: Vec<B::Buffer>,
    /// Each layer's keys and values of the pages in the host's memory.
    host: Vec<[B::Buffer; 2]>,
    host_pages: usize,
    page_size: usize,
    pages: usize,
    /// The layers whose pages are kept apart, `near_pages` of them.
    near: Vec<bool>,
    near_pages: usize,
    /// Each layer's values per token.
    kv_dims: Vec<usize>,
    dtype: Dtype,
    /// Each layer's keys of blocks of tokens, if an indexer picks what its
    /// attention sees (`BlockIndex`), on the device and in the host's memory,
    /// and the values of a page of them.
    blocks: Vec<B::Buffer>,
    host_blocks: Vec<B::Buffer>,
    block_page: usize,
}

/// How a cache of `dtype` keeps the keys of blocks: they are read whole for
/// every token, and are too few to be worth codes.
fn block_dtype(dtype: Dtype) -> Dtype {
    match dtype {
        Dtype::F32 => Dtype::F32,
        _ => Dtype::F16,
    }
}

impl<B: Backend> PagedKvCache<B> {
    /// `pages` pages of `page_size` tokens of `kv_dim` values, for each of `n_layers` layers.
    pub fn new(
        backend: &B,
        n_layers: usize,
        kv_dim: usize,
        page_size: usize,
        pages: usize,
    ) -> Result<Self, BackendError> {
        Self::new_as(backend, n_layers, kv_dim, page_size, pages, Dtype::F32)
    }

    /// The same, storing every value as `dtype`: `f16` halves the memory, so
    /// twice the pages fit.
    pub fn new_as(
        backend: &B,
        n_layers: usize,
        kv_dim: usize,
        page_size: usize,
        pages: usize,
        dtype: Dtype,
    ) -> Result<Self, BackendError> {
        Self::with_layer_heads(
            backend,
            &vec![(1, kv_dim); n_layers],
            page_size,
            pages,
            dtype,
        )
    }

    /// Bytes a page of every layer takes, keys and values.
    pub fn page_bytes(heads: &[(usize, usize)], page_size: usize, dtype: Dtype) -> usize {
        let (keys, values) = dtype.cache_pair();
        let token: usize = heads
            .iter()
            .map(|&(n, dim)| cache_bytes(n, dim, keys) + cache_bytes(n, dim, values))
            .sum();
        page_size * token
    }

    /// The same with each layer's own heads and values a head (Gemma 4's
    /// full-attention layers have larger ones), which an int8 cache goes by.
    pub fn with_layer_heads(
        backend: &B,
        heads: &[(usize, usize)],
        page_size: usize,
        pages: usize,
        dtype: Dtype,
    ) -> Result<Self, BackendError> {
        let none = vec![false; heads.len()];
        Self::with_near(backend, heads, &none, page_size, [pages, 0], dtype)
    }

    /// The same with the pages of the layers in `near` apart: `pages[0]` for
    /// the others, `pages[1]` for them.
    pub fn with_near(
        backend: &B,
        heads: &[(usize, usize)],
        near: &[bool],
        page_size: usize,
        [pages, near_pages]: [usize; 2],
        dtype: Dtype,
    ) -> Result<Self, BackendError> {
        let (key_dtype, value_dtype) = dtype.cache_pair();
        let mut keys = Vec::with_capacity(heads.len());
        let mut values = Vec::with_capacity(heads.len());
        for (&(n, dim), &near) in heads.iter().zip(near) {
            let pages = if near { near_pages } else { pages };
            keys.push(backend.alloc_cache(pages * page_size, n, dim, key_dtype)?);
            values.push(backend.alloc_cache(pages * page_size, n, dim, value_dtype)?);
        }
        Ok(Self {
            keys,
            values,
            host: Vec::new(),
            host_pages: 0,
            page_size,
            pages,
            near: near.to_vec(),
            near_pages,
            kv_dims: heads.iter().map(|&(n, dim)| n * dim).collect(),
            dtype,
            blocks: Vec::new(),
            host_blocks: Vec::new(),
            block_page: 0,
        })
    }

    /// Bytes the keys of blocks add to a page, for each layer.
    pub fn block_bytes(index: &BlockIndex, page_size: usize, dtype: Dtype) -> usize {
        page_size / index.block * index.dim * block_dtype(dtype).bytes()
    }

    /// Adds every layer's keys of blocks, in the pages it has here and in the
    /// host's memory.
    pub fn with_blocks(mut self, backend: &B, index: &BlockIndex) -> Result<Self, BackendError> {
        if !self.page_size.is_multiple_of(index.block) {
            return Err(BackendError::Shape {
                op: "cache",
                detail: format!("pages of {} for {index:?}", self.page_size),
            });
        }
        let (dtype, keys) = (block_dtype(self.dtype), self.page_size / index.block);
        for _ in &self.kv_dims {
            self.blocks
                .push(backend.alloc_cache(self.pages * keys, 1, index.dim, dtype)?);
            if self.host_pages > 0 {
                let keys = self.host_pages * keys;
                self.host_blocks
                    .push(backend.alloc_host_cache(keys, 1, index.dim, dtype)?);
            }
        }
        self.block_page = keys * index.dim;
        Ok(self)
    }

    /// Layer `l`'s keys of blocks.
    pub fn blocks(&self, l: usize) -> Option<&B::Buffer> {
        self.blocks.get(l)
    }

    pub fn blocks_mut(&mut self, l: usize) -> Option<&mut B::Buffer> {
        self.blocks.get_mut(l)
    }

    /// Adds room for `pages` pages in the host's memory.
    pub fn with_host_pages(
        mut self,
        backend: &B,
        heads: &[(usize, usize)],
        pages: usize,
    ) -> Result<Self, BackendError> {
        let slots = pages * self.page_size;
        for &(n, dim) in heads.iter().filter(|_| pages > 0) {
            let (keys, values) = self.dtype.cache_pair();
            self.host.push([
                backend.alloc_host_cache(slots, n, dim, keys)?,
                backend.alloc_host_cache(slots, n, dim, values)?,
            ]);
        }
        self.host_pages = pages;
        Ok(self)
    }

    pub fn host_pages(&self) -> usize {
        self.host_pages
    }

    /// Every layer's keys and values of a page copied to the host's memory
    /// or back.
    pub fn move_page(&mut self, backend: &B, m: PageMove) -> Result<(), BackendError> {
        let layers = self.keys.iter_mut().zip(&mut self.values);
        let copy = |device: &mut B::Buffer, host: &mut B::Buffer, len: usize| match m {
            PageMove::ToHost { page, host: to } => {
                let (from, to) = (page as usize * len, to as usize * len);
                backend.copy_cache(device, from, host, to, len)
            }
            PageMove::ToDevice { host: from, page } => {
                let (from, to) = (from as usize * len, page as usize * len);
                backend.copy_cache(host, from, device, to, len)
            }
        };
        for (((k, v), host), kv_dim) in layers.zip(&mut self.host).zip(&self.kv_dims) {
            let len = self.page_size * kv_dim;
            for (device, host) in [k, v].into_iter().zip(host) {
                copy(device, host, len)?;
            }
        }
        for (device, host) in self.blocks.iter_mut().zip(&mut self.host_blocks) {
            copy(device, host, self.block_page)?;
        }
        Ok(())
    }

    /// How the values are stored.
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn pages(&self) -> usize {
        self.pages
    }

    /// Pages of the layers kept apart; 0 if none are.
    pub fn near_pages(&self) -> usize {
        self.near_pages
    }

    /// Whether layer `l`'s pages are apart.
    pub fn is_near(&self, l: usize) -> bool {
        self.near[l]
    }

    /// Token slots in the whole cache: `pages × page_size`.
    pub fn slots(&self) -> usize {
        self.pages * self.page_size
    }

    /// One layer's key and value buffers.
    pub fn layer(&self, l: usize) -> (&B::Buffer, &B::Buffer) {
        (&self.keys[l], &self.values[l])
    }

    /// Every layer's keys and values of page `from` copied to page `to`,
    /// but for the layers whose pages are apart.
    pub fn copy_page(&mut self, backend: &B, from: u32, to: u32) -> Result<(), BackendError> {
        self.copy(backend, false, from, to)
    }

    /// The same for those: `from` and `to` are near pages.
    pub fn copy_near_page(&mut self, backend: &B, from: u32, to: u32) -> Result<(), BackendError> {
        self.copy(backend, true, from, to)
    }

    fn copy(&mut self, backend: &B, near: bool, from: u32, to: u32) -> Result<(), BackendError> {
        let layers = self.keys.iter_mut().zip(&mut self.values);
        let layers = layers.zip(&self.kv_dims).zip(&self.near);
        for (((keys, values), kv_dim), _) in layers.filter(|(_, n)| **n == near) {
            let page = self.page_size * kv_dim;
            for buffer in [keys, values] {
                backend.copy_within(buffer, from as usize * page, to as usize * page, page)?;
            }
        }
        for buffer in self.blocks.iter_mut().filter(|_| !near) {
            let page = self.block_page;
            backend.copy_within(buffer, from as usize * page, to as usize * page, page)?;
        }
        Ok(())
    }

    /// One layer's key and value buffers, to write into.
    pub fn layer_mut(&mut self, l: usize) -> (&mut B::Buffer, &mut B::Buffer) {
        (&mut self.keys[l], &mut self.values[l])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use attunellm_cpu::CpuBackend;

    #[test]
    fn a_page_copy_moves_each_layers_own_page() {
        // Layers of 2 and 3 values a token (as Gemma 4's differ), 4 pages of
        // 2 tokens: page 1 goes to page 3 in both, nothing else moves.
        let dims = [2, 3];
        let heads = dims.map(|dim| (1, dim));
        let mut c = PagedKvCache::with_layer_heads(&CpuBackend, &heads, 2, 4, Dtype::F32).unwrap();
        let mut want = Vec::new();
        for (l, dim) in dims.into_iter().enumerate() {
            let page = 2 * dim;
            let (k, v) = c.layer_mut(l);
            for (i, x) in k.iter_mut().enumerate() {
                *x = i as f32;
            }
            for (i, x) in v.iter_mut().enumerate() {
                *x = 100.0 + i as f32;
            }
            for mut buffer in [k.clone(), v.clone()] {
                buffer.copy_within(page..2 * page, 3 * page);
                want.push(buffer);
            }
        }
        c.copy_page(&CpuBackend, 1, 3).unwrap();
        for l in 0..2 {
            let (k, v) = c.layer(l);
            assert_eq!((k, v), (&want[2 * l], &want[2 * l + 1]), "layer {l}");
        }
    }

    #[test]
    fn the_keys_of_blocks_go_with_their_page() {
        let index = BlockIndex {
            heads: 2,
            dim: 6,
            rotary: 2,
            block: 2,
            budget: 8,
        };
        let b = CpuBackend;
        let (heads, dtype) = ([(1, 2)], Dtype::F32);
        let make = || PagedKvCache::with_layer_heads(&b, &heads, 4, 3, dtype).unwrap();
        // 4 tokens a page: 2 blocks of 6 values.
        assert_eq!(
            PagedKvCache::<CpuBackend>::block_bytes(&index, 4, dtype),
            2 * 6 * 4
        );
        let cache = make().with_host_pages(&b, &heads, 2).unwrap();
        let mut c = cache.with_blocks(&b, &index).unwrap();
        for (i, v) in c.blocks_mut(0).unwrap().iter_mut().enumerate() {
            *v = i as f32;
        }
        let page: Vec<f32> = (12..24).map(|i| i as f32).collect();
        c.copy_page(&b, 1, 2).unwrap();
        assert_eq!(c.blocks(0).unwrap()[24..], page);
        c.move_page(&b, PageMove::ToHost { page: 1, host: 1 })
            .unwrap();
        c.move_page(&b, PageMove::ToDevice { host: 1, page: 0 })
            .unwrap();
        assert_eq!(c.blocks(0).unwrap()[..12], page);
        let odd = BlockIndex { block: 3, ..index };
        assert!(make().with_blocks(&b, &odd).is_err());
    }

    #[test]
    fn near_layers_have_pages_of_their_own() {
        let (heads, near) = ([(1, 2), (1, 3), (1, 2)], [true, false, true]);
        let b = CpuBackend;
        let mut c = PagedKvCache::with_near(&b, &heads, &near, 2, [5, 3], Dtype::F32).unwrap();
        assert_eq!((c.pages(), c.near_pages()), (5, 3));
        for l in 0..3 {
            let pages = if near[l] { 3 } else { 5 };
            assert_eq!(c.layer(l).0.len(), pages * 2 * heads[l].1, "layer {l}");
            c.layer_mut(l).0[0] = 1.0;
        }
        c.copy_near_page(&b, 0, 2).unwrap();
        let first = |c: &PagedKvCache<CpuBackend>, l: usize| c.layer(l).0[4 * heads[l].1];
        assert_eq!([0, 1, 2].map(|l| first(&c, l)), [1.0, 0.0, 1.0]);
        c.copy_page(&b, 0, 2).unwrap();
        assert_eq!(first(&c, 1), 1.0);
    }

    #[test]
    fn every_layer_gets_room_for_every_page() {
        let cache = PagedKvCache::new(&CpuBackend, 2, 8, 4, 3).unwrap();
        assert_eq!((cache.pages(), cache.slots()), (3, 12));
        let (k, v) = cache.layer(1);
        assert_eq!((k.len(), v.len()), (96, 96));
        assert_eq!(cache.dtype(), Dtype::F32);
    }

    #[test]
    fn a_page_counts_its_scales() {
        // 2 layers, 4 and 1 heads of 64 values, 16 tokens a page.
        let page = |dtype| PagedKvCache::<CpuBackend>::page_bytes(&[(4, 64), (1, 64)], 16, dtype);
        assert_eq!(page(Dtype::F16), 2 * 16 * 5 * 128);
        assert_eq!(page(Dtype::I8), 2 * 16 * 5 * (64 + 4));
        // Values of half a byte, with 4 multipliers a head beside the scale.
        assert_eq!(page(Dtype::I4), 16 * 5 * ((64 + 4) + (32 + 4 + 4)));
    }

    #[test]
    fn a_half_cache_stores_halves() {
        let cache = PagedKvCache::new_as(&CpuBackend, 1, 8, 4, 3, Dtype::F16).unwrap();
        assert_eq!(cache.dtype(), Dtype::F16);
        assert_eq!(cache.layer(0).0.len(), 96);
    }

    #[test]
    fn a_layout_for_a_batch_rounds_each_sequence_up_to_whole_pages() {
        let layout = KvLayout::for_batch(4, 10, 4);
        assert_eq!(layout.pages, 12); // 10 tokens need 3 pages of 4, times 4 sequences
        assert_eq!(layout.max_tokens, 256);
        assert_eq!(KvLayout::for_batch(300, 10, 4).max_tokens, 300);
    }
}
