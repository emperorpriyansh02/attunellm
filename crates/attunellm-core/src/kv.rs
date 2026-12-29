//! KV cache pages: the bookkeeping behind paged attention.
//!
//! The KV cache is one pool of equal pages, each holding `page_size` tokens.
//! A sequence takes pages one at a time as it grows and gives them all back
//! when it ends, so sequences of any length share the pool without wasting
//! memory. Only page numbers live here; the pages themselves are on the
//! backend.
//!
//! Pages come from a `PageSource`: the plain `PagePool`, or the prefix cache
//! (`crate::prefix::PrefixCache`), which keeps finished pages for reuse and
//! frees the least recently used when the pool runs dry.

/// Where a sequence gets its pages from and gives them back to.
pub trait PageSource {
    /// A free page, or `None` if there is none.
    fn alloc(&mut self) -> Option<u32>;

    /// Gives a page back.
    fn release(&mut self, page: u32);
}

/// The pool of free pages.
#[derive(Debug)]
pub struct PagePool {
    free: Vec<u32>,
    total: usize,
}

impl PagePool {
    /// `total` pages, all free. They are handed out from page 0 upward.
    pub fn new(total: usize) -> Self {
        Self {
            free: (0..total as u32).rev().collect(),
            total,
        }
    }

    pub fn total(&self) -> usize {
        self.total
    }

    pub fn free_pages(&self) -> usize {
        self.free.len()
    }

    /// A free page, or `None` if the pool is empty.
    pub fn alloc(&mut self) -> Option<u32> {
        self.free.pop()
    }

    /// Gives a page back.
    pub fn release(&mut self, page: u32) {
        debug_assert!(
            (page as usize) < self.total,
            "page {page} is not from this pool"
        );
        self.free.push(page);
    }
}

impl PageSource for PagePool {
    fn alloc(&mut self) -> Option<u32> {
        PagePool::alloc(self)
    }

    fn release(&mut self, page: u32) {
        PagePool::release(self, page)
    }
}

/// The pages one sequence holds, in order: page `i` holds its positions
/// `i * page_size .. (i + 1) * page_size`.
#[derive(Debug, Default)]
pub struct SeqPages {
    pages: Vec<u32>,
}

impl SeqPages {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn pages(&self) -> &[u32] {
        &self.pages
    }

    /// Makes sure position `pos` has a page, taking one from `pool` if it
    /// starts a new page. `false` if the pool is empty.
    pub fn ensure(&mut self, pos: usize, page_size: usize, pool: &mut dyn PageSource) -> bool {
        while self.pages.len() <= pos / page_size {
            match pool.alloc() {
                Some(page) => self.pages.push(page),
                None => return false,
            }
        }
        true
    }

    /// Gives every page back to `pool`.
    pub fn release(&mut self, pool: &mut dyn PageSource) {
        self.truncate(0, pool);
    }

    /// Adds a page the sequence did not take from a source itself: a cached
    /// page found by a prefix lookup.
    pub fn adopt(&mut self, page: u32) {
        self.pages.push(page);
    }

    /// Puts `page` in place of page `i` and returns the page it replaced.
    pub fn replace(&mut self, i: usize, page: u32) -> u32 {
        std::mem::replace(&mut self.pages[i], page)
    }

    /// Keeps the first `len` pages and gives the rest back to `pool`.
    pub fn truncate(&mut self, len: usize, pool: &mut dyn PageSource) {
        for page in self.pages.drain(len.min(self.pages.len())..) {
            pool.release(page);
        }
    }
}

/// The pages one sequence holds for layers with a sliding window, where a
/// model keeps those apart: numbered as `SeqPages` are, but only the ones its
/// window still reaches. The entries before them are 0 and stand for nothing.
#[derive(Debug, Default)]
pub struct NearPages {
    pages: Vec<u32>,
    from: usize,
}

impl NearPages {
    /// None of the first `from` pages, then `held`.
    pub fn after(from: usize, held: impl IntoIterator<Item = u32>) -> Self {
        let mut pages = vec![0; from];
        pages.extend(held);
        Self { pages, from }
    }

    pub fn pages(&self) -> &[u32] {
        &self.pages
    }

    /// Page `i`, if it is held.
    pub fn get(&self, i: usize) -> Option<u32> {
        self.pages.get(i).copied().filter(|_| i >= self.from)
    }

    /// As `SeqPages::ensure`.
    pub fn ensure(&mut self, pos: usize, page_size: usize, pool: &mut dyn PageSource) -> bool {
        while self.pages.len() <= pos / page_size {
            match pool.alloc() {
                Some(page) => self.pages.push(page),
                None => return false,
            }
        }
        true
    }

    pub fn adopt(&mut self, page: u32) {
        self.pages.push(page);
    }

    /// Puts `page` in place of page `i` and returns the page it replaced.
    pub fn replace(&mut self, i: usize, page: u32) -> u32 {
        std::mem::replace(&mut self.pages[i], page)
    }

    /// Gives the pages before `i` back to `pool`.
    pub fn drop_before(&mut self, i: usize, pool: &mut dyn PageSource) {
        let end = i.min(self.pages.len()).max(self.from);
        for page in &mut self.pages[self.from..end] {
            pool.release(std::mem::take(page));
        }
        self.from = end;
    }

    /// Keeps the first `len` entries and gives the rest back to `pool`.
    pub fn truncate(&mut self, len: usize, pool: &mut dyn PageSource) {
        for page in self.pages.drain(len.max(self.from).min(self.pages.len())..) {
            pool.release(page);
        }
    }

    /// Gives every page back to `pool`.
    pub fn release(&mut self, pool: &mut dyn PageSource) {
        self.truncate(0, pool);
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_come_out_in_order_and_go_back() {
        let mut pool = PagePool::new(3);
        assert_eq!((pool.alloc(), pool.alloc()), (Some(0), Some(1)));
        assert_eq!(pool.free_pages(), 1);
        pool.release(0);
        assert_eq!(pool.alloc(), Some(0));
        assert_eq!((pool.alloc(), pool.alloc()), (Some(2), None));
    }

    #[test]
    fn a_sequence_takes_a_page_only_when_it_crosses_into_one() {
        let mut pool = PagePool::new(10);
        let mut seq = SeqPages::new();
        for pos in 0..4 {
            assert!(seq.ensure(pos, 4, &mut pool));
        }
        assert_eq!(seq.pages(), &[0]);
        assert!(seq.ensure(4, 4, &mut pool));
        assert_eq!(seq.pages(), &[0, 1]);
        seq.release(&mut pool);
        assert!(seq.pages().is_empty());
        assert_eq!(pool.free_pages(), 10);
    }

    #[test]
    fn truncate_keeps_the_first_pages_and_returns_the_rest() {
        let mut pool = PagePool::new(4);
        let mut seq = SeqPages::new();
        assert!(seq.ensure(11, 4, &mut pool));
        seq.truncate(1, &mut pool);
        assert_eq!((seq.pages(), pool.free_pages()), (&[0u32][..], 3));
        seq.truncate(5, &mut pool); // more than it has: nothing changes
        assert_eq!(seq.pages(), &[0]);
    }

    #[test]
    fn adopted_and_replaced_pages_stay_in_order() {
        let mut seq = SeqPages::new();
        seq.adopt(7);
        seq.adopt(3);
        assert_eq!(seq.replace(1, 9), 3);
        assert_eq!(seq.pages(), &[7, 9]);
    }

    #[test]
    fn near_pages_behind_the_window_go_back() {
        let mut pool = PagePool::new(4);
        let mut near = NearPages::default();
        assert!(near.ensure(15, 4, &mut pool));
        assert!(!near.ensure(16, 4, &mut pool));
        near.drop_before(2, &mut pool);
        assert_eq!((near.pages(), pool.free_pages()), (&[0, 0, 2, 3][..], 2));
        assert_eq!((near.get(1), near.get(2)), (None, Some(2)));
        near.drop_before(1, &mut pool); // behind already: nothing changes
        assert!(near.ensure(23, 4, &mut pool));
        near.truncate(5, &mut pool);
        assert_eq!((near.pages().len(), pool.free_pages()), (5, 1));
        near.release(&mut pool);
        assert_eq!((near.pages().len(), pool.free_pages()), (0, 4));
        // One that starts after cached pages.
        let mut near = NearPages::after(3, [1]);
        assert_eq!((near.pages(), near.get(2)), (&[0, 0, 0, 1][..], None));
        near.truncate(1, &mut pool);
        assert_eq!(near.pages(), &[0, 0, 0]);
    }

    #[test]
    fn an_empty_pool_is_reported() {
        let mut pool = PagePool::new(1);
        let mut seq = SeqPages::new();
        assert!(seq.ensure(3, 4, &mut pool));
        assert!(!seq.ensure(4, 4, &mut pool));
    }
}
