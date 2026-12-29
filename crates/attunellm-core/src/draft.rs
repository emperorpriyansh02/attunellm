//! Drafts for speculative decoding from the text itself: where its last
//! tokens stood before, the tokens that followed them then are likely to
//! follow now (code being edited, a document quoted, JSON of one shape).
//!
//! `SuffixAutomaton` finds the longest such end of the text whatever its
//! length, in constant time a token on average (Hu et al., "SAM Decoding:
//! Speculative Decoding via Suffix Automaton", 2024). A state stands for the
//! runs of tokens that end at the same places in the text; its link is the
//! state of their longest end that also stands elsewhere.

use std::collections::HashMap;

const ROOT: u32 = 0;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct State {
    /// The length of its longest run.
    len: u32,
    link: u32,
    /// Where one of its runs ends in the text: the first place, or a later
    /// one once the text has come back to it.
    end: u32,
    /// Its newest edge, in `edges`.
    edge: u32,
}

/// The runs of tokens in a text that grows.
#[derive(Clone, Debug)]
pub struct SuffixAutomaton {
    states: Vec<State>,
    /// By state and next token.
    next: HashMap<(u32, u32), u32>,
    /// Every state's tokens with an edge, a list each: (token, older edge).
    edges: Vec<(u32, u32)>,
    /// The state of the whole text, and the text's length.
    last: u32,
    len: u32,
    /// The longest end of the text that stands earlier in it too: its length,
    /// and where it ends there.
    found: (u32, u32),
}

impl Default for SuffixAutomaton {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixAutomaton {
    pub fn new() -> Self {
        Self {
            states: vec![State {
                len: 0,
                link: NONE,
                end: 0,
                edge: NONE,
            }],
            next: HashMap::new(),
            edges: Vec::new(),
            last: ROOT,
            len: 0,
            found: (0, 0),
        }
    }

    /// Tokens so far.
    pub fn len(&self) -> usize {
        self.len as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The length of the longest end of the text that also stands earlier in
    /// it (the two may overlap).
    pub fn match_len(&self) -> usize {
        self.found.0 as usize
    }

    /// Where what followed the longest matching end begins in the text.
    pub fn follows(&self) -> usize {
        self.found.1 as usize + 1
    }

    /// What followed the longest matching end where it stood before, `max`
    /// tokens at most: nothing for a match shorter than `min_match`. `text`
    /// is the tokens pushed so far.
    pub fn draft<'a>(&self, text: &'a [u32], min_match: usize, max: usize) -> &'a [u32] {
        debug_assert_eq!(text.len(), self.len());
        if self.match_len() == 0 || self.match_len() < min_match {
            return &[];
        }
        let from = self.follows();
        &text[from..(from + max).min(text.len())]
    }

    /// Takes `m`, the longest end of another text that stands in this one,
    /// past that text's next token.
    pub fn follow(&self, m: &mut Match, token: u32) {
        loop {
            if let Some(&to) = self.next.get(&(m.state, token)) {
                m.state = to;
                m.len += 1;
                return;
            }
            if m.state == ROOT {
                m.len = 0;
                return;
            }
            m.state = self.state(m.state).link;
            // The link can be a state made since, for longer runs than `m`.
            m.len = m.len.min(self.state(m.state).len);
        }
    }

    fn state(&self, s: u32) -> State {
        self.states[s as usize]
    }

    fn add_state(&mut self, len: u32, link: u32, end: u32) -> u32 {
        self.states.push(State {
            len,
            link,
            end,
            edge: NONE,
        });
        self.states.len() as u32 - 1
    }

    fn add_edge(&mut self, from: u32, token: u32, to: u32) {
        if self.next.insert((from, token), to).is_none() {
            let older = std::mem::replace(
                &mut self.states[from as usize].edge,
                self.edges.len() as u32,
            );
            self.edges.push((token, older));
        }
    }

    /// Adds the text's next token.
    pub fn push(&mut self, token: u32) {
        let at = self.len;
        self.len += 1;
        let whole = self.add_state(self.len, ROOT, at);
        let mut p = self.last;
        self.last = whole;
        while p != NONE && !self.next.contains_key(&(p, token)) {
            self.add_edge(p, token, whole);
            p = self.state(p).link;
        }
        if p == NONE {
            self.found = (0, 0); // the token is new
            return;
        }
        let q = self.next[&(p, token)];
        let len = self.state(p).len + 1;
        let link = if self.state(q).len == len {
            q
        } else {
            // Only the runs of `q` up to `len` stand here too: a state of
            // their own, with the same ways on.
            let old = self.state(q);
            let part = self.add_state(len, old.link, old.end);
            let mut edge = old.edge;
            while edge != NONE {
                let (t, older) = self.edges[edge as usize];
                let to = self.next[&(q, t)];
                self.add_edge(part, t, to);
                edge = older;
            }
            while p != NONE && self.next.get(&(p, token)) == Some(&q) {
                self.next.insert((p, token), part);
                p = self.state(p).link;
            }
            self.states[q as usize].link = part;
            part
        };
        self.states[whole as usize].link = link;
        self.found = (len, self.state(link).end);
        // The next time the text comes here, what followed this time.
        self.states[link as usize].end = at;
    }
}

/// The longest end of a text that stands in another's automaton. That one may
/// grow in the meantime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Match {
    state: u32,
    len: u32,
}

/// No token: what stands between two texts of a `Store`.
const BETWEEN: u32 = u32::MAX;

/// Texts that may be repeated by others: finished answers. It holds the
/// newest, between one and two times `half` tokens of them, in two books; a
/// full one is closed, and the one before it forgotten.
#[derive(Clone, Debug, Default)]
pub struct Store {
    half: usize,
    books: [Book; 2],
    /// Books closed so far: the open one is `books[closed % 2]`.
    closed: usize,
}

#[derive(Clone, Debug, Default)]
struct Book {
    text: Vec<u32>,
    phrases: SuffixAutomaton,
}

/// How far a text was followed in a `Store`, and what it matches there.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reading {
    /// The text's tokens followed so far.
    pub at: usize,
    closed: usize,
    found: [Match; 2],
}

/// A text followed for the first time, or anew after a book was forgotten,
/// is read from so many tokens before its end.
const LOOK_BACK: usize = 32;

impl Store {
    pub fn new(half: usize) -> Self {
        Self {
            half,
            ..Self::default()
        }
    }

    /// Tokens held.
    pub fn len(&self) -> usize {
        self.books.iter().map(|b| b.text.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Adds a text, of which only the last `half` tokens are kept.
    pub fn add(&mut self, text: &[u32]) {
        if text.is_empty() || self.half == 0 {
            return;
        }
        if self.books[self.closed % 2].text.len() >= self.half {
            self.closed += 1;
            self.books[self.closed % 2] = Book::default();
        }
        let book = &mut self.books[self.closed % 2];
        for &t in text[text.len().saturating_sub(self.half)..]
            .iter()
            .chain(&[BETWEEN])
        {
            book.text.push(t);
            book.phrases.push(t);
        }
    }

    /// Follows `text` to its end.
    pub fn read(&self, r: &mut Reading, text: &[u32]) {
        if r.closed != self.closed || r.at == 0 {
            *r = Reading {
                at: text.len().saturating_sub(LOOK_BACK),
                closed: self.closed,
                ..Reading::default()
            };
        }
        for &t in &text[r.at..] {
            for (m, book) in r.found.iter_mut().zip(&self.books) {
                book.phrases.follow(m, t);
            }
        }
        r.at = text.len();
    }

    /// The length of the longest end of the text followed that stands here,
    /// and what came after it, `max` tokens at most. The newer book's wins.
    pub fn draft(&self, r: &Reading, max: usize) -> (usize, &[u32]) {
        let newest = self.closed % 2;
        let len = |k: usize| (r.found[k].len, k == newest);
        let k = usize::from(len(1) > len(0));
        let (m, book) = (r.found[k], &self.books[k]);
        if m.len == 0 {
            return (0, &[]);
        }
        let from = book.phrases.state(m.state).end as usize + 1;
        let after = &book.text[from..(from + max).min(book.text.len())];
        let ends = after.iter().position(|&t| t == BETWEEN);
        (m.len as usize, &after[..ends.unwrap_or(after.len())])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The longest end of `text` that also ends before its last token.
    fn longest(text: &[u32]) -> usize {
        let n = text.len();
        (0..n - 1)
            .map(|end| {
                (0..=end)
                    .take_while(|&k| text[end - k] == text[n - 1 - k])
                    .count()
            })
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn it_finds_the_longest_end_that_stood_before() {
        let mut seed = 7u64;
        for alphabet in [1, 2, 3, 5, 40] {
            for _ in 0..30 {
                let mut text = Vec::new();
                let mut a = SuffixAutomaton::new();
                for _ in 0..120 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    text.push((seed >> 33) as u32 % alphabet);
                    a.push(text[text.len() - 1]);
                    let len = a.match_len();
                    assert_eq!(len, longest(&text), "{text:?}");
                    if len > 0 {
                        // The draft follows a place where that end stood.
                        let end = a.found.1 as usize;
                        assert!(end + 1 < text.len());
                        assert_eq!(text[end + 1 - len..=end], text[text.len() - len..]);
                        assert_eq!(a.draft(&text, 1, 1), &text[end + 1..end + 2]);
                    }
                }
                assert_eq!(a.len(), 120);
                assert!(a.states.len() <= 2 * text.len());
            }
        }
    }

    #[test]
    fn a_draft_is_what_followed_last_time() {
        let mut a = SuffixAutomaton::new();
        let mut text = Vec::new();
        let mut say = |a: &mut SuffixAutomaton, more: &[u32]| {
            for &t in more {
                text.push(t);
                a.push(t);
            }
            text.clone()
        };
        assert_eq!(a.draft(&[], 1, 4), &[] as &[u32]);
        say(&mut a, &[1, 2, 3, 10, 11, 12, 13]);
        let text = say(&mut a, &[50, 1, 2, 3]);
        assert_eq!(a.match_len(), 3);
        assert_eq!(a.draft(&text, 3, 4), &[10, 11, 12, 13]);
        assert_eq!(a.draft(&text, 3, 2), &[10, 11]);
        assert!(a.draft(&text, 4, 4).is_empty(), "too short a match");
        // Something else follows this time, and that is what comes back.
        say(&mut a, &[20, 21, 60]);
        let text = say(&mut a, &[1, 2, 3]);
        assert_eq!(a.draft(&text, 3, 2), &[20, 21]);
    }

    #[test]
    fn a_draft_of_a_loop_ends_with_the_text() {
        let mut a = SuffixAutomaton::new();
        let text = [7, 8, 7, 8, 7, 8];
        text.iter().for_each(|&t| a.push(t));
        assert_eq!(a.match_len(), 4);
        let draft = a.draft(&text, 2, 40);
        assert!(!draft.is_empty() && draft.len() <= 4 && draft[0] == 7);
    }

    /// Against the longest end of the text that stands in any one of the
    /// texts, by brute force, while texts are added between its tokens.
    #[test]
    fn a_store_finds_the_longest_end_that_stands_in_a_text() {
        let mut state = 7u64;
        let mut random = |n: u32| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32 % n
        };
        for alphabet in [2, 3, 6] {
            for _ in 0..60 {
                let mut store = Store::new(1000);
                let mut texts: Vec<Vec<u32>> = Vec::new();
                let (mut text, mut reading) = (Vec::new(), Reading::default());
                for step in 0..40 {
                    if step % 10 == 0 {
                        let t: Vec<u32> = (0..5 + random(20)).map(|_| random(alphabet)).collect();
                        store.add(&t);
                        texts.push(t);
                    }
                    text.push(random(alphabet));
                    store.read(&mut reading, &text);
                    let (len, after) = store.draft(&reading, 4);
                    let end = &text[text.len() - len..];
                    // It stands there, with that after it.
                    let whole = [end, after].concat();
                    let stands = |t: &Vec<u32>, w: &[u32]| t.windows(w.len()).any(|x| x == w);
                    assert!(len == 0 || texts.iter().any(|t| stands(t, &whole)));
                    // Nothing longer does, of what was there all along: a
                    // text added since is followed from its next token on.
                    if texts.len() == 1 && text.len() > len {
                        let longer = &text[text.len() - len - 1..];
                        assert!(!stands(&texts[0], longer), "{text:?} in {texts:?}: {len}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_store_forgets_its_oldest_texts() {
        let mut store = Store::new(10);
        let draft = |store: &Store, text: &[u32]| {
            let mut r = Reading::default();
            store.read(&mut r, text);
            store.draft(&r, 3).1.to_vec()
        };
        store.add(&[1, 2, 3, 4, 5, 6]);
        store.add(&[11, 12, 13, 14, 15]);
        // Never past a text's end, and the longer match wins.
        assert_eq!(draft(&store, &[9, 4, 5]), [6]);
        assert_eq!(draft(&store, &[6]), []);
        store.add(&[21, 22, 23, 4, 25, 26, 27, 28, 29]);
        assert_eq!(draft(&store, &[3, 4]), [5, 6]);
        assert_eq!(draft(&store, &[4]), [25, 26, 27], "the newer of two");
        store.add(&[31, 32, 33]);
        assert_eq!(draft(&store, &[1, 2]), []);
        assert_eq!(draft(&store, &[31]), [32, 33]);
        assert!(store.len() <= 2 * (10 + 10 + 1));
        let mut none = Store::new(0);
        none.add(&[1, 2]);
        assert!(none.is_empty());
    }
}
