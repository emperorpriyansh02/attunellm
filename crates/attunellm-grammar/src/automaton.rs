//! Running a grammar: which bytes, and from them which tokens, may come
//! next.
//!
//! A position in a grammar is a stack: the symbol to read next, and where to
//! go on once the rule it is in ends. Stacks are kept as linked nodes, each
//! node once, and the set of stacks a text can leave the grammar in is a
//! state, each set once. A state's step for a byte is worked out the first
//! time it is asked for and then looked up, so the grammar turns into a
//! table as it is used. A state's allowed tokens are worked out once, with
//! one walk over the vocabulary in alphabetical order, where neighbours
//! share the steps of the bytes they share.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};

use attunellm_core::{Constraint, TokenText};

use crate::grammar::{Grammar, Symbol};

/// The byte before a special token's text, both in the vocabulary and in a
/// grammar: no UTF-8 text holds it, so text never passes for the token.
pub const SPECIAL: u8 = 0xFF;

/// Every token's bytes, sorted for the walk.
pub struct Vocabulary {
    /// By token id; empty where a token has no text.
    bytes: Vec<Vec<u8>>,
    /// Ids with text, in the order of their bytes.
    order: Vec<u32>,
    /// How many leading bytes each has in common with the one before it.
    shared: Vec<u32>,
}

impl Vocabulary {
    /// From what a tokenizer says of its tokens.
    pub fn of_tokens(tokens: Vec<Option<TokenText>>) -> Self {
        let bytes = tokens.into_iter().map(|t| match t {
            Some(TokenText::Bytes(b)) => b,
            Some(TokenText::Special(s)) => [&[SPECIAL], s.as_bytes()].concat(),
            None => Vec::new(),
        });
        Self::new(bytes.collect())
    }

    /// `bytes` by token id, special tokens with `SPECIAL` in front.
    pub fn new(bytes: Vec<Vec<u8>>) -> Self {
        let mut order: Vec<u32> = (0..bytes.len() as u32)
            .filter(|&t| !bytes[t as usize].is_empty())
            .collect();
        order.sort_unstable_by(|&a, &b| bytes[a as usize].cmp(&bytes[b as usize]));
        let mut before: &[u8] = &[];
        let shared = order
            .iter()
            .map(|&t| {
                let now = &bytes[t as usize];
                let n = before.iter().zip(now).take_while(|(a, b)| a == b).count();
                before = now;
                n as u32
            })
            .collect();
        Self {
            bytes,
            order,
            shared,
        }
    }
}

/// No stack is left: the text broke the grammar.
const DEAD: u32 = 0;
/// A step not worked out yet.
const UNKNOWN: u32 = u32::MAX;
/// The node of the empty stack: the grammar may end here.
const END: u32 = 0;
/// The most states an automaton keeps: past them every new one is `DEAD`,
/// and an answer whose form needs more ends early. Real forms need hundreds;
/// a pattern written to need millions must not take the server's memory.
const MOST_STATES: usize = 100_000;
/// The most states whose allowed tokens are remembered.
const MOST_ALLOWED: usize = 1_000;

#[derive(Default)]
struct Tables {
    /// (symbol to read, node to go on from); node 0 is `END`.
    nodes: Vec<(u32, u32)>,
    node_ids: HashMap<(u32, u32), u32>,
    /// Sorted nodes, by state; state 0 is `DEAD`.
    states: Vec<Arc<[u32]>>,
    state_ids: HashMap<Arc<[u32]>, u32>,
    steps: Vec<[u32; 256]>,
    allowed: HashMap<u32, Arc<[u64]>>,
}

/// A grammar at work on a vocabulary: the core's constraint.
pub struct Automaton {
    grammar: Grammar,
    vocabulary: Arc<Vocabulary>,
    /// Allowed where the grammar may end.
    stop: Vec<u32>,
    start: u32,
    tables: Mutex<Tables>,
}

impl Automaton {
    pub fn new(grammar: Grammar, vocabulary: Arc<Vocabulary>, stop: Vec<u32>) -> Self {
        let mut tables = Tables {
            nodes: vec![(0, END)],
            ..Tables::default()
        };
        tables.state(Vec::new());
        let mut nodes = Vec::new();
        let root = grammar.root;
        tables.open_rule(&grammar, root, END, &mut nodes);
        let start = tables.state(nodes);
        Self {
            grammar,
            vocabulary,
            stop,
            start,
            tables: Mutex::new(tables),
        }
    }

    fn tables(&self) -> MutexGuard<'_, Tables> {
        self.tables.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether `text` is one the grammar describes, whole.
    pub fn accepts(&self, text: &[u8]) -> bool {
        let mut t = self.tables();
        let state = t.read(&self.grammar, self.start, text);
        t.may_end(state)
    }

    /// How many states have come up so far.
    pub fn states(&self) -> usize {
        self.tables().states.len()
    }

    /// Whether `text` is the start of one the grammar describes.
    pub fn accepts_start(&self, text: &[u8]) -> bool {
        self.tables().read(&self.grammar, self.start, text) != DEAD
    }
}

impl Constraint for Automaton {
    fn start(&self) -> u32 {
        self.start
    }

    fn next(&self, state: u32, token: u32) -> u32 {
        match self.vocabulary.bytes.get(token as usize) {
            // An end token, which has no place in the grammar, changes nothing.
            _ if self.stop.contains(&token) => state,
            Some(bytes) => self.tables().read(&self.grammar, state, bytes),
            None => DEAD,
        }
    }

    fn allowed(&self, state: u32) -> Arc<[u64]> {
        let mut t = self.tables();
        if let Some(a) = t.allowed.get(&state) {
            return a.clone();
        }
        let v = &self.vocabulary;
        let len = v
            .bytes
            .len()
            .max(self.stop.iter().max().map_or(0, |&t| t as usize + 1));
        let mut bits = vec![0u64; len.div_ceil(64)];
        // The state after each byte of the token before.
        let mut path = vec![state];
        for (&token, &shared) in v.order.iter().zip(&v.shared) {
            // `path` is shorter where the token before broke off.
            path.truncate(shared as usize + 1);
            let bytes = &v.bytes[token as usize];
            let mut now = path[path.len() - 1];
            for &b in &bytes[path.len() - 1..] {
                if now == DEAD {
                    break;
                }
                now = t.step(&self.grammar, now, b);
                path.push(now);
            }
            if now != DEAD {
                bits[token as usize / 64] |= 1 << (token % 64);
            }
        }
        // Special tokens that end the answer do so only here.
        for &s in &self.stop {
            bits[s as usize / 64] &= !(1 << (s % 64));
        }
        // A dead end cannot come up, since only allowed tokens are taken;
        // should it, the answer ends rather than going on at random.
        if t.may_end(state) || bits.iter().all(|&b| b == 0) {
            for &s in &self.stop {
                bits[s as usize / 64] |= 1 << (s % 64);
            }
        }
        let bits: Arc<[u64]> = bits.into();
        if t.allowed.len() >= MOST_ALLOWED {
            t.allowed.clear();
        }
        t.allowed.insert(state, bits.clone());
        bits
    }
}

impl Tables {
    fn node(&mut self, symbol: u32, after: u32) -> u32 {
        *self.node_ids.entry((symbol, after)).or_insert_with(|| {
            self.nodes.push((symbol, after));
            self.nodes.len() as u32 - 1
        })
    }

    fn state(&mut self, mut nodes: Vec<u32>) -> u32 {
        nodes.sort_unstable();
        nodes.dedup();
        let nodes: Arc<[u32]> = nodes.into();
        if let Some(&id) = self.state_ids.get(&nodes) {
            return id;
        }
        if self.states.len() >= MOST_STATES {
            return DEAD;
        }
        let id = self.states.len() as u32;
        self.states.push(nodes.clone());
        self.state_ids.insert(nodes, id);
        self.steps.push([UNKNOWN; 256]);
        id
    }

    fn may_end(&self, state: u32) -> bool {
        self.states[state as usize].first() == Some(&END)
    }

    fn read(&mut self, g: &Grammar, mut state: u32, bytes: &[u8]) -> u32 {
        for &b in bytes {
            if state == DEAD {
                break;
            }
            state = self.step(g, state, b);
        }
        state
    }

    fn step(&mut self, g: &Grammar, state: u32, byte: u8) -> u32 {
        let known = self.steps[state as usize][byte as usize];
        if known != UNKNOWN {
            return known;
        }
        let mut next = Vec::new();
        for &n in self.states[state as usize].clone().iter() {
            let (symbol, after) = self.nodes[n as usize];
            if n != END
                && let Symbol::Byte(set) = &g.symbols[symbol as usize]
                && set.has(byte)
            {
                self.open(g, vec![(symbol + 1, after)], &mut next);
            }
        }
        let next = self.state(next);
        self.steps[state as usize][byte as usize] = next;
        next
    }

    fn open_rule(&mut self, g: &Grammar, rule: u32, after: u32, out: &mut Vec<u32>) {
        let starts = &g.rules[rule as usize];
        self.open(g, starts.iter().map(|&s| (s, after)).collect(), out);
    }

    /// Adds to `out` every stack that waits for a byte, from these on:
    /// rules are entered, and left where they end.
    fn open(&mut self, g: &Grammar, mut todo: Vec<(u32, u32)>, out: &mut Vec<u32>) {
        let mut seen: HashSet<(u32, u32)> = todo.iter().copied().collect();
        while let Some((symbol, after)) = todo.pop() {
            let mut visit = |to: (u32, u32)| {
                if seen.insert(to) {
                    todo.push(to);
                }
            };
            match &g.symbols[symbol as usize] {
                Symbol::Byte(_) => {
                    let n = self.node(symbol, after);
                    out.push(n);
                }
                Symbol::End if after == END => out.push(END),
                Symbol::End => visit(self.nodes[after as usize]),
                Symbol::Rule(r) => {
                    // The last symbol of a rule needs no way back to it:
                    // a rule that repeats itself so keeps its stack flat.
                    let after = match g.symbols[symbol as usize + 1] {
                        Symbol::End => after,
                        _ => self.node(symbol + 1, after),
                    };
                    for &s in &g.rules[*r as usize] {
                        visit((s, after));
                    }
                }
            }
        }
    }
}
