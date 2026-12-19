//! The paged KV cache: every past token's keys and values, per layer, in one
//! pool of equal pages on the backend. Which page belongs to which sequence
//! is decided outside (`attunellm_core::PagePool`); this only holds the memory.

use attunellm_core::{Backend, BackendError};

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
        }
    }
}

pub struct PagedKvCache<B: Backend> {
    keys: Vec<B::Buffer>,
    values: Vec<B::Buffer>,
    page_size: usize,
    pages: usize,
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
        let len = pages * page_size * kv_dim;
        let mut keys = Vec::with_capacity(n_layers);
        let mut values = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            keys.push(backend.alloc(len)?);
            values.push(backend.alloc(len)?);
        }
        Ok(Self {
            keys,
            values,
            page_size,
            pages,
        })
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn pages(&self) -> usize {
        self.pages
    }

    /// Token slots in the whole cache: `pages × page_size`.
    pub fn slots(&self) -> usize {
        self.pages * self.page_size
    }

    /// One layer's key and value buffers.
    pub fn layer(&self, l: usize) -> (&B::Buffer, &B::Buffer) {
        (&self.keys[l], &self.values[l])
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
    fn every_layer_gets_room_for_every_page() {
        let cache = PagedKvCache::new(&CpuBackend, 2, 8, 4, 3).unwrap();
        assert_eq!((cache.pages(), cache.slots()), (3, 12));
        let (k, v) = cache.layer(1);
        assert_eq!((k.len(), v.len()), (96, 96));
    }

    #[test]
    fn a_layout_for_a_batch_rounds_each_sequence_up_to_whole_pages() {
        let layout = KvLayout::for_batch(4, 10, 4);
        assert_eq!(layout.pages, 12); // 10 tokens need 3 pages of 4, times 4 sequences
        assert_eq!(layout.max_tokens, 256);
        assert_eq!(KvLayout::for_batch(300, 10, 4).max_tokens, 300);
    }
}
