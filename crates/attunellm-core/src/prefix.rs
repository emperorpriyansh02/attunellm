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
//!
//! A recurrent model needs more than pages to start after a prefix: the state
//! its layers had there. For such a model some nodes also have a snapshot of
//! it (as Marconi keeps them, Pan et al. 2024), in one of a fixed number of
//! places the model holds. A lookup then ends at the deepest node with a
//! snapshot, and a new one takes the place of the least recently used, first
//! among those a later one overtook: a conversation's earlier turns, which
//! no other started from.
//!
//! With room for pages in the host's memory (`with_host_pages`), an evicted
//! page goes there, and a lookup that finds it brings it back. It keeps its
//! host copy, so evicting it again costs nothing. The cache only decides:
//! `take_moves` gives the copies to make, in order, before the next step.
//!
//! A model may keep the pages of its layers with a sliding window apart
//! (`with_near_pages`): far fewer, as a sequence needs only those its window
//! still reaches. A node then has a near page beside its page, or had one,
//! and a sequence can start after a node only while the nodes its window
//! reaches back to have theirs. Those a sequence left behind go first.

use std::cmp::Reverse;
use std::collections::HashMap;

use crate::kv::{NearPages, PagePool, PageSource};

/// A node that holds no page of the device (or no near page).
const NO_PAGE: u32 = u32::MAX;

/// A page's contents to copy between the device's cache and the host's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageMove {
    ToHost { page: u32, host: u32 },
    ToDevice { host: u32, page: u32 },
}

/// The root has no page; its children are the first pages of sequences.
const ROOT: usize = 0;

/// A snapshot of a recurrent model's state.
#[derive(Clone, Copy, Debug)]
struct Snapshot {
    /// Which of the model's places holds it.
    place: usize,
    /// The clock tick of its last use.
    used: u64,
    /// The sequences that have started from it.
    starts: usize,
}

#[derive(Debug)]
struct Node {
    parent: usize,
    /// The page's tokens: this node's key in its parent's `children`.
    tokens: Vec<u32>,
    /// The page on the device, `NO_PAGE` if it is only in the host's memory.
    page: u32,
    /// Its copy in the host's memory.
    host: Option<u32>,
    children: HashMap<Vec<u32>, usize>,
    /// Sequences using this page.
    refs: usize,
    /// The clock tick of the last use, for least-recently-used eviction.
    last_used: u64,
    /// The snapshot of the state after this page, if it is kept.
    state: Option<Snapshot>,
    near: NearPage,
}

/// A node's page for the layers with a sliding window.
#[derive(Clone, Copy, Debug)]
struct NearPage {
    /// `NO_PAGE` if it has none.
    page: u32,
    refs: usize,
    last_used: u64,
    /// The last sequence that held it went on past its window, and none has
    /// started within reach of it.
    behind: bool,
    started: bool,
}

impl NearPage {
    const NONE: Self = Self {
        page: NO_PAGE,
        refs: 0,
        last_used: 0,
        behind: false,
        started: false,
    };
}

/// The pool of the pages of layers with a sliding window.
#[derive(Debug)]
struct NearPool {
    pool: PagePool,
    /// The node that owns each page, if one does.
    owner: Vec<Option<usize>>,
    window: usize,
}

/// What a recurrent model can start from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StateHit {
    /// The pages up to the snapshot, each with a reference taken.
    pub pages: Vec<u32>,
    /// The snapshot's place; `None` with no pages.
    pub state: Option<usize>,
    /// Tokens whose pages are cached, with a snapshot after them or not.
    pub matched: usize,
}

/// Cache counters, for reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Tokens found in the cache by lookups.
    pub hit_tokens: usize,
    /// Pages evicted to make room.
    pub evictions: usize,
    /// Of `hit_tokens`, those whose pages came back from the host's memory.
    pub host_hit_tokens: usize,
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
    /// Host pages no node uses; `None` without a host cache.
    free_host: Option<Vec<u32>>,
    /// Copies for the caller to make, in this order.
    moves: Vec<PageMove>,
    /// For a recurrent model: its snapshot places nobody uses.
    free_states: Option<Vec<usize>>,
    near: Option<NearPool>,
}

impl PrefixCache {
    /// `total` pages of `page_size` tokens, all free. With `enabled` false it
    /// behaves as a plain pool: nothing is cached and lookups find nothing.
    pub fn new(total: usize, page_size: usize, enabled: bool) -> Self {
        let root = Node {
            parent: ROOT,
            tokens: Vec::new(),
            page: NO_PAGE,
            host: None,
            children: HashMap::new(),
            refs: 0,
            last_used: 0,
            state: None,
            near: NearPage::NONE,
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
            free_host: None,
            moves: Vec::new(),
            free_states: None,
            near: None,
        }
    }

    /// The same for a model that keeps the pages of its layers with a sliding
    /// window of up to `window` tokens apart, `pages` of them.
    pub fn with_near_pages(mut self, pages: usize, window: usize) -> Self {
        self.near = Some(NearPool {
            pool: PagePool::new(pages),
            owner: vec![None; pages],
            window,
        });
        self
    }

    /// The near pages, if the model has them.
    pub fn near(&mut self) -> Option<NearSource<'_>> {
        self.near.is_some().then_some(NearSource {
            cache: self,
            behind: false,
        })
    }

    /// The same, for giving back those a sequence's window has passed.
    pub fn near_behind(&mut self) -> Option<NearSource<'_>> {
        self.near.is_some().then_some(NearSource {
            cache: self,
            behind: true,
        })
    }

    /// The first near page a sequence needs that goes on at position `pos`.
    pub fn near_from(&self, pos: usize) -> usize {
        let window = self.near.as_ref().map_or(0, |n| n.window);
        (pos + 1).saturating_sub(window) / self.page_size
    }

    /// Near pages that can be handed out now.
    pub fn near_available(&self) -> usize {
        self.near.as_ref().map_or(0, |near| {
            let unheld = near.owner.iter().flatten();
            near.pool.free_pages() + unheld.filter(|&&n| self.nodes[n].near.refs == 0).count()
        })
    }

    /// After how many of the cached pages `path` a sequence can start: all,
    /// or with near pages the most after which its window has them.
    fn start_after(&self, path: &[usize]) -> usize {
        if self.near.is_none() {
            return path.len();
        }
        let (mut run, mut most) = (0, 0);
        for (i, &n) in path.iter().enumerate() {
            let has = self.nodes[n].near.page != NO_PAGE;
            run = if has { run + 1 } else { 0 };
            let pages = i + 1;
            if run >= pages - self.near_from(pages * self.page_size) {
                most = pages;
            }
        }
        most
    }

    /// The near pages of a sequence that starts after `pages`, just looked
    /// up: a reference to each its window reaches.
    pub fn take_near(&mut self, pages: &[u32]) -> NearPages {
        if self.near.is_none() {
            return NearPages::default();
        }
        let from = self.near_from(pages.len() * self.page_size);
        let held: Vec<u32> = (pages.iter().skip(from))
            .filter_map(|&p| self.hold_near(p))
            .collect();
        debug_assert_eq!(held.len(), pages.len().saturating_sub(from));
        NearPages::after(from.min(pages.len()), held)
    }

    /// A reference to the near page beside the cached page `page`, for a
    /// sequence that starts there.
    pub fn hold_near(&mut self, page: u32) -> Option<u32> {
        let id = self.owner[page as usize]?;
        self.clock += 1;
        let near = &mut self.nodes[id].near;
        if near.page == NO_PAGE {
            return None;
        }
        near.refs += 1;
        near.started = true;
        near.last_used = self.clock;
        Some(near.page)
    }

    /// Caches the near page beside `page`, which `insert` has just returned.
    /// Returns the near page to use from now on, as `insert` does.
    pub fn insert_near(&mut self, page: u32, mine: u32) -> u32 {
        let (Some(id), Some(pool)) = (self.owner[page as usize], &mut self.near) else {
            return mine;
        };
        self.clock += 1;
        let near = &mut self.nodes[id].near;
        if near.page == NO_PAGE {
            *near = NearPage {
                page: mine,
                ..NearPage::NONE
            };
            pool.owner[mine as usize] = Some(id);
        }
        near.refs += 1;
        near.last_used = self.clock;
        near.page
    }

    /// Frees the near page no sequence holds that is likely needed last:
    /// first those left behind, then the least recently used.
    fn evict_near(&mut self) -> bool {
        let Some(pool) = &mut self.near else {
            return false;
        };
        let victim = (pool.owner.iter().flatten())
            .copied()
            .filter(|&n| self.nodes[n].near.refs == 0)
            .min_by_key(|&n| {
                let near = &self.nodes[n].near;
                (!near.behind || near.started, near.last_used)
            });
        let Some(id) = victim else {
            return false;
        };
        let gone = std::mem::replace(&mut self.nodes[id].near, NearPage::NONE);
        pool.owner[gone.page as usize] = None;
        pool.pool.release(gone.page);
        true
    }

    /// The same with room for `pages` evicted pages in the host's memory.
    pub fn with_host_pages(mut self, pages: usize) -> Self {
        self.free_host = (pages > 0).then(|| (0..pages as u32).rev().collect());
        self
    }

    /// The copies to make, in order, before a step writes any page.
    pub fn take_moves(&mut self) -> Vec<PageMove> {
        std::mem::take(&mut self.moves)
    }

    /// The same for a recurrent model with these places for snapshots.
    pub fn with_states(mut self, places: std::ops::Range<usize>) -> Self {
        self.free_states = Some(places.rev().collect());
        self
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

    /// Whether `pages` or more are available.
    pub fn has_available(&self, pages: usize) -> bool {
        let short = pages.saturating_sub(self.pool.free_pages());
        let mut unheld = self.live_nodes().filter(|&n| self.nodes[n].refs == 0);
        short == 0 || unheld.nth(short - 1).is_some()
    }

    /// Pages of the device held by the cache, used or not.
    pub fn cached_pages(&self) -> usize {
        self.live_nodes().count()
    }

    /// The tokens a lookup of `tokens` would find, without taking them.
    pub fn match_len(&self, tokens: &[u32]) -> usize {
        if self.near.is_some() {
            return self.start_after(&self.path(tokens)) * self.page_size;
        }
        let mut node = ROOT;
        let (mut len, mut usable) = (0, 0);
        for page in tokens.chunks_exact(self.page_size) {
            match self.nodes[node].children.get(page) {
                Some(&child) => {
                    node = child;
                    len += self.page_size;
                    if self.free_states.is_none() || self.nodes[node].state.is_some() {
                        usable = len;
                    }
                }
                None => break,
            }
        }
        usable
    }

    /// The nodes of the whole pages `tokens` starts with.
    fn path(&self, tokens: &[u32]) -> Vec<usize> {
        let mut node = ROOT;
        (tokens.chunks_exact(self.page_size))
            .map_while(|page| {
                node = *self.nodes[node].children.get(page)?;
                Some(node)
            })
            .collect()
    }

    /// `lookup` for a recurrent model: the pages up to the deepest snapshot
    /// along the cached pages `tokens` starts with.
    pub fn lookup_state(&mut self, tokens: &[u32]) -> StateHit {
        let mut hit = StateHit::default();
        if !self.enabled {
            return hit;
        }
        let path = self.path(tokens);
        hit.matched = path.len() * self.page_size;
        let Some(last) = path.iter().rposition(|&n| self.nodes[n].state.is_some()) else {
            return hit;
        };
        self.clock += 1;
        for &id in &path[..=last] {
            let n = &mut self.nodes[id];
            n.refs += 1;
            n.last_used = self.clock;
            hit.pages.push(n.page);
        }
        if let Some(snapshot) = &mut self.nodes[path[last]].state {
            snapshot.used = self.clock;
            snapshot.starts += 1;
            hit.state = Some(snapshot.place);
        }
        self.stats.hit_tokens += hit.pages.len() * self.page_size;
        hit
    }

    /// A place for the state after the cached page `page`, which the caller
    /// then fills: a free one, or that of the least recently used snapshot,
    /// of those overtaken if there are any. `None` if the page is not cached
    /// or has one already.
    pub fn save_state(&mut self, page: u32) -> Option<usize> {
        let id = self.owner[page as usize]?;
        if self.nodes[id].state.is_some() {
            return None;
        }
        let place = match self.free_states.as_mut()?.pop() {
            Some(place) => place,
            None => {
                let used = |&n: &usize| self.nodes[n].state.map(|s| s.used);
                let kept: Vec<usize> = self
                    .live_nodes()
                    .filter(|&n| self.nodes[n].state.is_some())
                    .collect();
                let goes = self
                    .overtaken(&kept, id)
                    .into_iter()
                    .min_by_key(used)
                    .or_else(|| kept.iter().copied().min_by_key(used))?;
                self.nodes[goes].state.take()?.place
            }
        };
        self.clock += 1;
        self.nodes[id].state = Some(Snapshot {
            place,
            used: self.clock,
            starts: 0,
        });
        Some(place)
    }

    /// The snapshots of `kept` that the one now to be taken at `id`, or
    /// another, overtook: a single one follows, no more than one sequence has
    /// started there, and none is on another way from there now. Pages may
    /// branch off all the same: a chat template that writes an answer
    /// differently once it is part of the conversation leaves the pages of
    /// that answer behind at every turn.
    fn overtaken(&self, kept: &[usize], id: usize) -> Vec<usize> {
        // Per snapshot with others after it: how many, and the last of them.
        let mut next: HashMap<usize, (usize, usize)> = HashMap::new();
        for &n in kept.iter().chain([&id]) {
            let mut at = self.nodes[n].parent;
            while at != ROOT && self.nodes[at].state.is_none() {
                at = self.nodes[at].parent;
            }
            if at != ROOT {
                next.entry(at).or_insert((0, n)).0 += 1;
            }
        }
        next.into_iter()
            .filter(|&(n, (count, after))| {
                count == 1
                    && self.nodes[n].refs == self.nodes[after].refs
                    && self.nodes[n].state.is_some_and(|s| s.starts <= 1)
            })
            .map(|(n, _)| n)
            .collect()
    }

    /// The longest run of whole cached pages that `tokens` starts with and a
    /// sequence can start after. Takes
    /// a reference to each page found; the caller adopts them in order and
    /// gives each back through `release`.
    pub fn lookup(&mut self, tokens: &[u32]) -> Vec<u32> {
        let mut pages = Vec::new();
        if !self.enabled {
            return pages;
        }
        self.clock += 1;
        let most = match self.near {
            Some(_) => self.start_after(&self.path(tokens)),
            None => usize::MAX,
        };
        let mut node = ROOT;
        for page in tokens.chunks_exact(self.page_size).take(most) {
            let Some(&child) = self.nodes[node].children.get(page) else {
                break;
            };
            let n = &mut self.nodes[child];
            n.refs += 1;
            n.last_used = self.clock;
            if n.page == NO_PAGE && !self.bring_back(child) {
                self.nodes[child].refs -= 1;
                break;
            }
            pages.push(self.nodes[child].page);
            node = child;
        }
        self.stats.hit_tokens += pages.len() * self.page_size;
        pages
    }

    /// Gives a node held by a sequence and only in the host's memory a page
    /// of the device, to be filled from there. False if none can be had.
    fn bring_back(&mut self, id: usize) -> bool {
        let Some(host) = self.nodes[id].host else {
            return false;
        };
        let Some(page) = self.alloc() else {
            return false;
        };
        self.moves.push(PageMove::ToDevice { host, page });
        self.nodes[id].page = page;
        self.owner[page as usize] = Some(id);
        self.stats.host_hit_tokens += self.page_size;
        true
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
            .filter(|&(_, &child)| {
                let n = &self.nodes[child];
                n.page != NO_PAGE && (self.near.is_none() || n.near.page != NO_PAGE)
            })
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
            if n.page == NO_PAGE {
                n.page = page; // back on the device, computed again
                self.owner[page as usize] = Some(existing);
            }
            return n.page;
        }
        let node = Node {
            parent,
            tokens: tokens.to_vec(),
            page,
            host: None,
            children: HashMap::new(),
            refs: 1,
            last_used: self.clock,
            state: None,
            near: NearPage::NONE,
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

    /// Frees the least recently used page no sequence holds, if there is one:
    /// to the host's memory if there is room or older pages there to give up.
    fn evict(&mut self) -> bool {
        let on_device = |n: usize| self.nodes[n].page != NO_PAGE;
        let victim = self
            .live_nodes()
            .filter(|&n| {
                let node = &self.nodes[n];
                node.refs == 0 && !node.children.values().any(|&c| on_device(c))
            })
            .min_by_key(|&n| self.nodes[n].last_used);
        let Some(id) = victim else {
            return false;
        };
        self.stats.evictions += 1;
        let page = self.nodes[id].page;
        let host = match self.nodes[id].host {
            Some(host) => Some(host),
            None => {
                let host = self.alloc_host();
                if let Some(host) = host {
                    self.moves.push(PageMove::ToHost { page, host });
                }
                host
            }
        };
        if host.is_some() {
            let n = &mut self.nodes[id];
            n.host = host;
            n.page = NO_PAGE;
            self.owner[page as usize] = None;
            self.pool.release(page);
        } else {
            self.remove(id);
        }
        true
    }

    /// A page of the host's memory: a free one, or the least recently used
    /// that is a second copy or no other page needs.
    fn alloc_host(&mut self) -> Option<u32> {
        if let Some(host) = self.free_host.as_mut()?.pop() {
            return Some(host);
        }
        let oldest = (1..self.nodes.len())
            .filter(|&n| {
                let node = &self.nodes[n];
                node.host.is_some()
                    && (node.page != NO_PAGE || (node.refs == 0 && node.children.is_empty()))
            })
            .min_by_key(|&n| self.nodes[n].last_used)?;
        if self.nodes[oldest].page == NO_PAGE {
            self.remove(oldest);
            self.free_host.as_mut()?.pop()
        } else {
            self.nodes[oldest].host.take()
        }
    }

    /// Forgets a node without children: what it holds is free again.
    fn remove(&mut self, id: usize) {
        debug_assert!(self.nodes[id].children.is_empty());
        let Node {
            parent,
            tokens,
            page,
            host,
            state,
            near,
            ..
        } = std::mem::replace(&mut self.nodes[id], free_node());
        if let (Some(gone), Some(free)) = (state, &mut self.free_states) {
            free.push(gone.place);
        }
        if let (Some(host), Some(free)) = (host, &mut self.free_host) {
            free.push(host);
        }
        if let Some(pool) = self.near.as_mut().filter(|_| near.page != NO_PAGE) {
            debug_assert_eq!(near.refs, 0, "who holds a near page holds its page");
            pool.owner[near.page as usize] = None;
            pool.pool.release(near.page);
        }
        self.nodes[parent].children.remove(&tokens);
        self.free_nodes.push(id);
        if page != NO_PAGE {
            self.owner[page as usize] = None;
            self.pool.release(page);
        }
    }

    /// Every node with a page on the device.
    fn live_nodes(&self) -> impl Iterator<Item = usize> + '_ {
        (1..self.nodes.len()).filter(|&n| self.nodes[n].page != NO_PAGE)
    }
}

/// A node slot that holds nothing.
fn free_node() -> Node {
    Node {
        parent: ROOT,
        tokens: Vec::new(),
        page: NO_PAGE,
        host: None,
        children: HashMap::new(),
        refs: 0,
        last_used: 0,
        state: None,
        near: NearPage::NONE,
    }
}

/// The near pages of a `PrefixCache` as a source.
pub struct NearSource<'a> {
    cache: &'a mut PrefixCache,
    behind: bool,
}

impl PageSource for NearSource<'_> {
    fn alloc(&mut self) -> Option<u32> {
        let free = |c: &mut PrefixCache| c.near.as_mut()?.pool.alloc();
        free(self.cache).or_else(|| {
            if self.cache.evict_near() {
                free(self.cache)
            } else {
                None
            }
        })
    }

    fn release(&mut self, page: u32) {
        let Some(pool) = &mut self.cache.near else {
            return;
        };
        match pool.owner[page as usize] {
            Some(id) => {
                self.cache.clock += 1;
                let near = &mut self.cache.nodes[id].near;
                debug_assert!(near.refs > 0, "near page {page} released twice");
                near.refs -= 1;
                near.behind = self.behind;
                near.last_used = self.cache.clock;
            }
            None => pool.pool.release(page),
        }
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
    fn a_state_lookup_ends_at_the_deepest_snapshot() {
        let mut c = PrefixCache::new(6, 2, true).with_states(10..12);
        let tokens: Vec<u32> = (0..8).collect();
        let pages = cache_sequence(&mut c, &tokens);
        // Pages alone are no start for a recurrent model.
        let none = c.lookup_state(&tokens);
        assert_eq!((none.pages.len(), none.state, none.matched), (0, None, 8));
        assert_eq!(c.match_len(&tokens), 0);
        assert_eq!(c.save_state(pages[1]), Some(10));
        assert_eq!(c.save_state(pages[1]), None, "it has one");
        let hit = c.lookup_state(&tokens);
        assert_eq!((hit.pages.len(), hit.state, hit.matched), (2, Some(10), 8));
        assert_eq!(c.match_len(&tokens), 4);
        // A third takes the place of the least recently used: page 0's.
        assert_eq!(c.save_state(pages[0]), Some(11));
        c.lookup_state(&tokens);
        assert_eq!(c.save_state(pages[3]), Some(11));
        assert_eq!(c.match_len(&tokens), 8);
        assert_eq!(c.match_len(&tokens[..2]), 0);
    }

    #[test]
    fn a_snapshot_a_later_one_overtook_goes_first() {
        // Two chats after one start, a snapshot where they part and one each.
        let mut c = PrefixCache::new(12, 2, true).with_states(0..3);
        let a = cache_sequence(&mut c, &[1, 2, 3, 4, 5, 6, 7, 8]);
        let b = cache_sequence(&mut c, &[1, 2, 9, 9, 9, 8]);
        assert_eq!(c.save_state(a[0]), Some(0));
        assert_eq!(c.save_state(a[1]), Some(1));
        assert_eq!(c.save_state(b[1]), Some(2));
        // The first chat goes on: its own snapshot makes way, though the
        // start's is older; then the second's does.
        assert_eq!(c.save_state(a[3]), Some(1));
        assert_eq!(c.save_state(b[2]), Some(2));
        assert_eq!(c.match_len(&[1, 2, 3, 4, 5, 6, 7, 8]), 8);
        assert_eq!(c.match_len(&[1, 2, 9, 9, 9, 8]), 6);
        assert_eq!(c.match_len(&[1, 2, 0, 0]), 2);
        // None overtaken: the least recently used, the start's.
        let d = cache_sequence(&mut c, &[1, 2, 5, 5]);
        assert_eq!(c.save_state(d[1]), Some(0));
    }

    #[test]
    fn a_start_that_several_took_is_not_overtaken() {
        // A start shared by chats too short to leave a snapshot of their own,
        // and one long chat after it: the long chat's does not replace it.
        let mut c = PrefixCache::new(12, 2, true).with_states(0..2);
        let a = cache_sequence(&mut c, &[1, 2, 3, 4, 5, 6]);
        assert_eq!(c.save_state(a[0]), Some(0));
        for t in [7, 8] {
            for p in c.lookup_state(&[1, 2, t, t]).pages {
                c.release(p);
            }
        }
        assert_eq!(c.save_state(a[2]), Some(1));
        let b = cache_sequence(&mut c, &[8, 8]);
        c.lookup_state(&[1, 2, 9, 9]);
        assert_eq!(c.save_state(b[0]), Some(1), "the long chat's is older");
        assert_eq!(c.match_len(&[1, 2, 9, 9]), 2);
    }

    #[test]
    fn a_snapshot_with_a_sequence_on_another_way_from_it_stays() {
        for reading in [true, false] {
            let mut c = PrefixCache::new(12, 2, true).with_states(0..2);
            let a = cache_sequence(&mut c, &[1, 2, 3, 4]);
            assert_eq!(c.save_state(a[0]), Some(0));
            assert_eq!(c.save_state(a[1]), Some(1));
            // Another starts from the first, and has no snapshot yet.
            let hit = c.lookup_state(&[1, 2, 5, 5]);
            if !reading {
                c.release(hit.pages[0]);
            }
            let b = cache_sequence(&mut c, &[7, 7]);
            let goes = if reading { 1 } else { 0 };
            assert_eq!(c.save_state(b[0]), Some(goes), "reading: {reading}");
        }
    }

    #[test]
    fn an_evicted_page_gives_its_snapshots_place_back() {
        let mut c = PrefixCache::new(1, 2, true).with_states(5..6);
        let pages = cache_sequence(&mut c, &[1, 2]);
        assert_eq!(c.save_state(pages[0]), Some(5));
        c.release(pages[0]);
        let pages = cache_sequence(&mut c, &[3, 4]); // evicts the first
        assert_eq!(c.save_state(pages[0]), Some(5));
        assert_eq!(c.match_len(&[1, 2]), 0);
    }

    /// `cache_sequence` with near pages, given back once the window passed.
    fn cache_near(c: &mut PrefixCache, tokens: &[u32]) -> (Vec<u32>, NearPages) {
        let ps = c.page_size();
        let (mut pages, mut near) = (Vec::new(), NearPages::default());
        for (j, chunk) in tokens.chunks_exact(ps).enumerate() {
            let from = c.near_from(j * ps);
            near.drop_before(from, &mut c.near_behind().unwrap());
            assert!(near.ensure(j * ps, ps, &mut c.near().unwrap()));
            let mine = c.alloc().unwrap();
            let used = c.insert(pages.last().copied(), chunk, mine);
            let kept = c.insert_near(used, near.pages()[j]);
            let own = near.replace(j, kept);
            if used != mine {
                c.release(mine);
            }
            if kept != own {
                c.near().unwrap().release(own);
            }
            pages.push(used);
        }
        (pages, near)
    }

    fn give_back(c: &mut PrefixCache, (pages, mut near): (Vec<u32>, NearPages)) {
        near.release(&mut c.near().unwrap());
        for p in pages {
            c.release(p);
        }
    }

    #[test]
    fn a_sequence_starts_only_where_its_window_has_near_pages() {
        // Pages of 2, a window of 4, 4 near pages for 6 pages of tokens.
        let mut c = PrefixCache::new(12, 2, true).with_near_pages(4, 4);
        let tokens: Vec<u32> = (0..12).collect();
        let held = cache_near(&mut c, &tokens);
        assert_eq!(held.0.len(), 6);
        // To go on at 12 it reads 9 to 11 and itself: pages 4 and 5. The
        // first two went when their room was needed.
        assert_eq!((c.near_from(12), c.near_from(11)), (4, 4));
        assert_eq!(c.match_len(&tokens), 12);
        assert_eq!(c.match_len(&tokens[..8]), 8);
        assert_eq!(c.match_len(&tokens[..6]), 0, "page 1 has no near page");
        assert!(c.lookup(&tokens[..6]).is_empty());
        let pages = c.lookup(&tokens);
        let near = c.take_near(&pages);
        assert_eq!(pages, held.0);
        assert_eq!((near.get(3), near.get(4)), (None, held.1.get(4)));
        give_back(&mut c, held);
        give_back(&mut c, (pages, near));
        assert_eq!((c.available(), c.near_available()), (12, 4));
    }

    #[test]
    fn near_pages_left_behind_make_room_before_those_at_an_end() {
        let mut c = PrefixCache::new(20, 2, true).with_near_pages(6, 4);
        let first: Vec<u32> = (0..6).collect();
        let held = cache_near(&mut c, &first);
        give_back(&mut c, held);
        // The second leaves pages behind; they go, not the first's end.
        let second: Vec<u32> = (50..62).collect();
        let held = cache_near(&mut c, &second);
        assert_eq!(c.match_len(&first), 6);
        assert_eq!(c.match_len(&second), 12);
        // One left behind that a sequence started from stays longer.
        let pages = c.lookup(&second[..10]);
        let near = c.take_near(&pages);
        give_back(&mut c, (pages, near));
        give_back(&mut c, held);
        // A page evicted takes its near page with it.
        while c.alloc().is_some() {}
        assert_eq!((c.cached_pages(), c.near_available()), (0, 6));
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
