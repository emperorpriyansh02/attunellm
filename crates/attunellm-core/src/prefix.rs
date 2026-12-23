//! The prefix cache: KV pages kept after use, so a request that starts with
//! tokens seen before skips computing them (SGLang's RadixAttention, at page
//! granularity).
//!
//! The cache is a radix tree over whole pages. Each node is one full page of
//! `page_size` tokens: it is reached from the root by the tokens of every page
//! before it, so a node's keys and values are fully determined by its path
//! (attention is causal and positions start at 0). A node owns its page.
//!
//! Sequences hold a reference to every cached page they use. A node no
//! sequence references stays cached; when the pool runs dry, the least
//! recently used such leaf is evicted and its page reused. A node with
//! children is never evicted first: a sequence using a child also uses its
//! parent, so leaves always go first.

use std::cmp::Reverse;
use std::collections::HashMap;

use crate::kv::{PagePool, PageSource};

/// The root has no page; its children are the first pages of sequences.
const ROOT: usize = 0;

#[derive(Debug)]
struct Node {
    parent: usize,
    /// The page's tokens: this node's key in its parent's `children`.
    tokens: Vec<u32>,
    page: u32,
    children: HashMap<Vec<u32>, usize>,
    /// Sequences using this page.
    refs: usize,
    /// The clock tick of the last use, for least-recently-used eviction.
    last_used: u64,
}

/// Cache counters, for reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Tokens found in the cache by lookups.
    pub hit_tokens: usize,
    /// Pages evicted to make room.
    pub evictions: usize,
}

/// A page pool that keeps used pages in a radix tree for reuse.
#[derive(Debug)]
pub struct PrefixCache {
    pool: PagePool,
    page_size: usize,
    enabled: bool,
    /// Slot 0 is the root; freed nodes are reused from `free_nodes`.
    nodes: Vec<Node>,
    free_nodes: Vec<usize>,
    /// The node that owns each page, if the page is cached.
    owner: Vec<Option<usize>>,
    clock: u64,
    stats: CacheStats,
}

impl PrefixCache {
    /// `total` pages of `page_size` tokens, all free. With `enabled` false it
    /// behaves as a plain pool: nothing is cached and lookups find nothing.
    pub fn new(total: usize, page_size: usize, enabled: bool) -> Self {
        let root = Node {
            parent: ROOT,
            tokens: Vec::new(),
            page: u32::MAX,
            children: HashMap::new(),
            refs: 0,
            last_used: 0,
        };
        Self {
            pool: PagePool::new(total),
            page_size,
            enabled,
            nodes: vec![root],
            free_nodes: Vec::new(),
            owner: vec![None; total],
            clock: 0,
            stats: CacheStats::default(),
        }
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    /// Pages that can be handed out now: free, or cached and unused.
    pub fn available(&self) -> usize {
        self.pool.free_pages()
            + self
                .live_nodes()
                .filter(|&n| self.nodes[n].refs == 0)
                .count()
    }

    /// Pages held by the cache, used or not.
    pub fn cached_pages(&self) -> usize {
        self.live_nodes().count()
    }

    /// The tokens a lookup of `tokens` would find, without taking them.
    pub fn match_len(&self, tokens: &[u32]) -> usize {
        let mut node = ROOT;
        let mut len = 0;
        for page in tokens.chunks_exact(self.page_size) {
            match self.nodes[node].children.get(page) {
                Some(&child) => {
                    node = child;
                    len += self.page_size;
                }
                None => break,
            }
        }
        len
    }

    /// The longest run of whole cached pages that `tokens` starts with. Takes
    /// a reference to each page found; the caller adopts them in order and
    /// gives each back through `release`.
    pub fn lookup(&mut self, tokens: &[u32]) -> Vec<u32> {
        let mut pages = Vec::new();
        if !self.enabled {
            return pages;
        }
        self.clock += 1;
        let mut node = ROOT;
        for page in tokens.chunks_exact(self.page_size) {
            let Some(&child) = self.nodes[node].children.get(page) else {
                break;
            };
            let n = &mut self.nodes[child];
            n.refs += 1;
            n.last_used = self.clock;
            pages.push(n.page);
            node = child;
        }
        self.stats.hit_tokens += pages.len() * self.page_size;
        pages
    }

    /// The cached page after `after` (`None`: a first page) whose tokens
    /// start with the longest run of `tokens`, shorter than a page, and that
    /// run's length: a sequence can copy that page and start that many
    /// tokens further on. Takes a reference to the page, which the caller
    /// gives back through `release` once it has copied it.
    pub fn lookup_partial(&mut self, after: Option<u32>, tokens: &[u32]) -> Option<(u32, usize)> {
        if !self.enabled {
            return None;
        }
        let parent = match after {
            None => ROOT,
            Some(p) => self.owner[p as usize]?,
        };
        let limit = tokens.len().min(self.page_size - 1);
        let (child, len) = self.nodes[parent]
            .children
            .iter()
            .map(|(key, &child)| {
                let len = key
                    .iter()
                    .zip(&tokens[..limit])
                    .take_while(|(a, b)| a == b)
                    .count();
                (child, len)
            })
            .max_by_key(|&(child, len)| (len, Reverse(child)))?;
        if len == 0 {
            return None;
        }
        self.clock += 1;
        let n = &mut self.nodes[child];
        n.refs += 1;
        n.last_used = self.clock;
        self.stats.hit_tokens += len;
        Some((n.page, len))
    }

    /// Caches a full page that a sequence has just computed: `tokens` are the
    /// page's tokens and `after` the cached page before it (`None` for a
    /// sequence's first page). Returns the page the sequence should use from
    /// now on: `page` itself, now owned by the cache, or the page already
    /// cached for these same tokens (the caller then releases its own copy).
    /// The sequence holds a reference either way. With the cache disabled,
    /// returns `page` and leaves it private.
    pub fn insert(&mut self, after: Option<u32>, tokens: &[u32], page: u32) -> u32 {
        debug_assert_eq!(tokens.len(), self.page_size);
        if !self.enabled {
            return page;
        }
        let parent = match after {
            None => ROOT,
            Some(p) => self.owner[p as usize].expect("the page before is cached"),
        };
        self.clock += 1;
        if let Some(&existing) = self.nodes[parent].children.get(tokens) {
            let n = &mut self.nodes[existing];
            n.refs += 1;
            n.last_used = self.clock;
            return n.page;
        }
        let node = Node {
            parent,
            tokens: tokens.to_vec(),
            page,
            children: HashMap::new(),
            refs: 1,
            last_used: self.clock,
        };
        let id = match self.free_nodes.pop() {
            Some(id) => {
                self.nodes[id] = node;
                id
            }
            None => {
                self.nodes.push(node);
                self.nodes.len() - 1
            }
        };
        self.nodes[parent].children.insert(tokens.to_vec(), id);
        self.owner[page as usize] = Some(id);
        page
    }

    /// Frees the least recently used page no sequence holds, if there is one.
    fn evict(&mut self) -> bool {
        let victim = self
            .live_nodes()
            .filter(|&n| self.nodes[n].refs == 0 && self.nodes[n].children.is_empty())
            .min_by_key(|&n| self.nodes[n].last_used);
        let Some(id) = victim else {
            return false;
        };
        let Node {
            parent,
            tokens,
            page,
            ..
        } = std::mem::replace(&mut self.nodes[id], free_node());
        self.nodes[parent].children.remove(&tokens);
        self.owner[page as usize] = None;
        self.free_nodes.push(id);
        self.pool.release(page);
        self.stats.evictions += 1;
        true
    }

    /// Every node in use except the root.
    fn live_nodes(&self) -> impl Iterator<Item = usize> + '_ {
        (1..self.nodes.len()).filter(|&n| self.nodes[n].page != u32::MAX)
    }
}

/// A node slot that holds nothing.
fn free_node() -> Node {
    Node {
        parent: ROOT,
        tokens: Vec::new(),
        page: u32::MAX,
        children: HashMap::new(),
        refs: 0,
        last_used: 0,
    }
}

impl PageSource for PrefixCache {
    /// A free page, evicting the least recently used unheld cached page if
    /// the pool is empty.
    fn alloc(&mut self) -> Option<u32> {
        if let Some(page) = self.pool.alloc() {
            return Some(page);
        }
        if self.evict() {
            self.pool.alloc()
        } else {
            None
        }
    }

    /// A cached page loses one reference and stays cached; a private page
    /// goes back to the pool.
    fn release(&mut self, page: u32) {
        match self.owner[page as usize] {
            Some(id) => {
                self.clock += 1;
                let n = &mut self.nodes[id];
                debug_assert!(n.refs > 0, "page {page} released more often than taken");
                n.refs -= 1;
                n.last_used = self.clock;
            }
            None => self.pool.release(page),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_partial_lookup_finds_the_page_with_the_longest_shared_start() {
        let mut c = PrefixCache::new(6, 4, true);
        let a = cache_sequence(&mut c, &[1, 2, 3, 4, 5, 6, 7, 8]);
        let b = cache_sequence(&mut c, &[1, 2, 3, 4, 5, 6, 9, 9]);
        // After page a[0]: a[1] shares 3 tokens with [5, 6, 7, 0], b[1] two.
        assert_eq!(c.lookup_partial(Some(a[0]), &[5, 6, 7, 0]), Some((a[1], 3)));
        assert_eq!(c.lookup_partial(Some(a[0]), &[5, 6, 9]), Some((b[1], 3)));
        // At most a page less one token, nothing for no shared start.
        assert_eq!(c.lookup_partial(Some(a[0]), &[5, 6, 7, 8]), Some((a[1], 3)));
        assert_eq!(c.lookup_partial(Some(a[0]), &[4]), None);
        assert_eq!(c.lookup_partial(None, &[1, 2]), Some((a[0], 2)));
        // The page found is held until released.
        let mut c2 = PrefixCache::new(2, 2, true);
        let d = cache_sequence(&mut c2, &[1, 2]);
        c2.release(d[0]);
        let (held, 1) = c2.lookup_partial(None, &[1, 5]).unwrap() else {
            panic!("one shared token")
        };
        assert_eq!(held, d[0]);
        // One free page, and the held one cannot be evicted.
        assert!(c2.alloc().is_some());
        assert!(c2.alloc().is_none());
        c2.release(held);
        assert!(c2.alloc().is_some());
    }

    /// Caches `tokens` page by page as a sequence would: takes a page for
    /// each, inserts it, and returns the pages it ends up holding.
    fn cache_sequence(c: &mut PrefixCache, tokens: &[u32]) -> Vec<u32> {
        let mut pages: Vec<u32> = Vec::new();
        for chunk in tokens.chunks_exact(c.page_size()) {
            let mine = c.alloc().unwrap();
            let used = c.insert(pages.last().copied(), chunk, mine);
            if used != mine {
                c.release(mine);
            }
            pages.push(used);
        }
        pages
    }

    #[test]
    fn a_lookup_finds_whole_cached_pages_in_order() {
        let mut c = PrefixCache::new(8, 2, true);
        assert!(c.lookup(&[1, 2, 3, 4]).is_empty());
        let held = cache_sequence(&mut c, &[1, 2, 3, 4, 5]); // 2 whole pages; 5 is not
        assert_eq!(held, vec![0, 1]);
        assert_eq!(c.lookup(&[1, 2, 3, 4, 5, 6]), vec![0, 1]);
        assert_eq!(c.lookup(&[1, 2, 9, 9]), vec![0]); // the second page differs
        assert_eq!(c.lookup(&[1]), Vec::<u32>::new()); // not a whole page
        assert_eq!(c.match_len(&[1, 2, 3, 4, 7, 7]), 4);
        assert_eq!(c.stats().hit_tokens, 6);
    }

    #[test]
    fn caching_the_same_tokens_twice_shares_one_page() {
        let mut c = PrefixCache::new(8, 2, true);
        let first = cache_sequence(&mut c, &[1, 2, 3, 4]);
        let second = cache_sequence(&mut c, &[1, 2, 3, 4]);
        assert_eq!(first, second);
        assert_eq!(c.cached_pages(), 2);
        assert_eq!(c.available(), 6); // the duplicates went back to the pool
    }

    #[test]
    fn released_pages_stay_cached_until_space_is_needed() {
        let mut c = PrefixCache::new(3, 2, true);
        let a = cache_sequence(&mut c, &[1, 2, 3, 4]); // pages 0 and 1
        for &p in &a {
            c.release(p);
        }
        assert_eq!((c.cached_pages(), c.available()), (2, 3));
        assert_eq!(c.lookup(&[1, 2, 3, 4]), a); // still there
        for &p in &a {
            c.release(p);
        }
        // Three allocations: the free page, then the leaf (page 1), then its
        // parent (page 0), which has just become a leaf.
        assert_eq!(
            (c.alloc(), c.alloc(), c.alloc()),
            (Some(2), Some(1), Some(0))
        );
        assert_eq!(c.alloc(), None);
        assert_eq!((c.cached_pages(), c.stats().evictions), (0, 2));
    }

    #[test]
    fn a_page_in_use_is_never_evicted_and_the_oldest_goes_first() {
        let mut c = PrefixCache::new(3, 2, true);
        let a = cache_sequence(&mut c, &[1, 2]); // page 0, held
        let b = cache_sequence(&mut c, &[5, 6]); // page 1
        let d = cache_sequence(&mut c, &[7, 8]); // page 2
        c.release(d[0]);
        c.release(b[0]); // released last, so used more recently than d
        assert_eq!(c.alloc(), Some(2)); // d's page: the least recently used
        assert_eq!(c.alloc(), Some(1));
        assert_eq!(c.alloc(), None); // page 0 is still held
        assert_eq!(c.lookup(&[1, 2]), a);
    }

    #[test]
    fn a_disabled_cache_is_a_plain_pool() {
        let mut c = PrefixCache::new(2, 2, false);
        let held = cache_sequence(&mut c, &[1, 2, 3, 4]);
        assert!(c.lookup(&[1, 2, 3, 4]).is_empty());
        assert_eq!(c.cached_pages(), 0);
        for &p in &held {
            c.release(p);
        }
        assert_eq!(c.available(), 2);
    }
}
