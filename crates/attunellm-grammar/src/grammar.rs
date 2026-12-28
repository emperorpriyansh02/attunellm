//! A context-free grammar over bytes, and the pieces to build one from.

use regex_syntax::hir::{Class, Hir, HirKind, Look};
use regex_syntax::utf8::Utf8Sequences;

use crate::GrammarError;

/// A set of bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bytes([u64; 4]);

impl Bytes {
    pub fn range(from: u8, to: u8) -> Self {
        let mut s = Self::default();
        for b in from..=to {
            s.0[b as usize / 64] |= 1 << (b % 64);
        }
        s
    }

    pub fn has(&self, b: u8) -> bool {
        self.0[b as usize / 64] >> (b % 64) & 1 == 1
    }

    pub fn or(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] | other.0[i]))
    }

    pub fn is_empty(&self) -> bool {
        self.0 == [0; 4]
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Symbol {
    /// One byte of a set.
    Byte(Bytes),
    /// A whole rule.
    Rule(u32),
    /// The end of an alternative.
    End,
}

/// Symbols one after another.
pub type Seq = Vec<Symbol>;

#[derive(Clone, Debug, Default)]
pub struct Grammar {
    /// Every alternative's symbols, `End` after each.
    pub(crate) symbols: Vec<Symbol>,
    /// Each rule's alternatives: where they start in `symbols`.
    pub(crate) rules: Vec<Vec<u32>>,
    pub(crate) root: u32,
}

/// The longest repetition that is written out; a form with more is refused.
const MOST_REPEATS: u32 = 10_000;

pub fn text(s: &str) -> Seq {
    s.bytes()
        .map(|b| Symbol::Byte(Bytes::range(b, b)))
        .collect()
}

/// A special token.
pub fn special(s: &str) -> Seq {
    let mut seq = vec![Symbol::Byte(Bytes::range(crate::SPECIAL, crate::SPECIAL))];
    seq.extend(text(s));
    seq
}

pub fn join<const N: usize>(parts: [Seq; N]) -> Seq {
    parts.concat()
}

impl Grammar {
    /// A rule to be given its alternatives later, for rules that hold
    /// themselves.
    pub fn declare(&mut self) -> u32 {
        self.rules.push(Vec::new());
        self.rules.len() as u32 - 1
    }

    pub fn define(&mut self, rule: u32, alternatives: impl IntoIterator<Item = Seq>) {
        for a in alternatives {
            self.rules[rule as usize].push(self.symbols.len() as u32);
            self.symbols.extend(a);
            self.symbols.push(Symbol::End);
        }
    }

    pub fn any_of(&mut self, alternatives: impl IntoIterator<Item = Seq>) -> Seq {
        let rule = self.declare();
        self.define(rule, alternatives);
        vec![Symbol::Rule(rule)]
    }

    pub fn optional(&mut self, seq: Seq) -> Seq {
        self.any_of([seq, Vec::new()])
    }

    /// `seq` from `min` to `max` times; None: without end.
    pub fn repeat(&mut self, seq: Seq, min: u32, max: Option<u32>) -> Result<Seq, GrammarError> {
        if min.max(max.unwrap_or(0)) > MOST_REPEATS {
            return Err(GrammarError(format!(
                "more than {MOST_REPEATS} repetitions are not supported"
            )));
        }
        if max.is_some_and(|m| m < min) {
            return Err(GrammarError("a maximum is below its minimum".into()));
        }
        // One symbol, so that a long repetition stays small.
        let one = match seq.as_slice() {
            [] => return Ok(seq),
            [_] => seq,
            _ => self.any_of([seq]),
        };
        let mut rest = match max {
            None => {
                let rule = self.declare();
                let again = [one.clone(), vec![Symbol::Rule(rule)]].concat();
                self.define(rule, [again, Vec::new()]);
                vec![Symbol::Rule(rule)]
            }
            Some(_) => Vec::new(),
        };
        for _ in min..max.unwrap_or(min) {
            let more = [one.clone(), rest].concat();
            rest = self.optional(more);
        }
        let mut out = Vec::with_capacity(min as usize + 1);
        for _ in 0..min {
            out.extend_from_slice(&one);
        }
        out.extend(rest);
        Ok(out)
    }

    /// Any text up to and with the first `end`.
    pub fn until(&mut self, end: &str) -> Seq {
        let end = end.as_bytes();
        // State i: the last i bytes are the first i of `end`.
        let states: Vec<u32> = (0..end.len()).map(|_| self.declare()).collect();
        for i in 0..end.len() {
            let mut to = vec![Bytes::default(); end.len()];
            for b in 0..=0xF4u8 {
                if b == end[i] {
                    continue;
                }
                let mut read = end[..i].to_vec();
                read.push(b);
                let next = (0..=i).rev().find(|&k| read.ends_with(&end[..k]));
                let next = next.unwrap_or(0);
                to[next] = to[next].or(Bytes::range(b, b));
            }
            let mut ways: Vec<Seq> = to
                .into_iter()
                .enumerate()
                .filter(|(_, set)| !set.is_empty())
                .map(|(next, set)| vec![Symbol::Byte(set), Symbol::Rule(states[next])])
                .collect();
            let mut on = vec![Symbol::Byte(Bytes::range(end[i], end[i]))];
            on.extend(states.get(i + 1).map(|&s| Symbol::Rule(s)));
            ways.push(on);
            self.define(states[i], ways);
        }
        vec![Symbol::Rule(states[0])]
    }

    /// Any text; where one of `tags`' triggers comes up in it, that tag's
    /// rest must follow, and then text again. No trigger holds another.
    pub fn tagged(&mut self, tags: &[(&str, Seq)]) -> Seq {
        // A state for each start of a trigger: the text's last bytes.
        let mut starts: Vec<&[u8]> = vec![b""];
        for (trigger, _) in tags {
            for i in 1..trigger.len() {
                let start = &trigger.as_bytes()[..i];
                if !starts.contains(&start) {
                    starts.push(start);
                }
            }
        }
        let states: Vec<u32> = starts.iter().map(|_| self.declare()).collect();
        for (i, start) in starts.iter().enumerate() {
            let mut to = vec![Bytes::default(); starts.len()];
            let mut ways = vec![Seq::new()];
            for b in 0..=0xF4u8 {
                let read = [start, &[b][..]].concat();
                let tag = tags.iter().find(|t| read.ends_with(t.0.as_bytes()));
                if let Some((_, rest)) = tag {
                    let mut way = vec![Symbol::Byte(Bytes::range(b, b))];
                    way.extend_from_slice(rest);
                    way.push(Symbol::Rule(states[0]));
                    ways.push(way);
                    continue;
                }
                let next = (0..starts.len())
                    .filter(|&k| read.ends_with(starts[k]))
                    .max_by_key(|&k| starts[k].len());
                let next = next.unwrap_or(0);
                to[next] = to[next].or(Bytes::range(b, b));
            }
            let on = to
                .into_iter()
                .zip(&states)
                .filter(|(set, _)| !set.is_empty());
            ways.extend(on.map(|(set, &s)| vec![Symbol::Byte(set), Symbol::Rule(s)]));
            self.define(states[i], ways);
        }
        vec![Symbol::Rule(states[0])]
    }

    /// One character from any of `ranges`.
    pub fn char_in(&mut self, ranges: &[(char, char)]) -> Seq {
        let mut ways = Vec::new();
        for &(from, to) in ranges {
            self.chars(from, to, false, &mut ways);
        }
        self.any_of(ways)
    }

    /// Whether some rule can come to itself without reading a byte and with
    /// more to read after it: it would be entered for ever.
    pub fn enters_itself(&self) -> bool {
        let alternative = |start: u32| {
            let all = &self.symbols[start as usize..];
            &all[..all
                .iter()
                .position(|s| matches!(s, Symbol::End))
                .unwrap_or(0)]
        };
        let n = self.rules.len();
        let mut empty = vec![false; n];
        let is_empty =
            |empty: &[bool], s: &Symbol| matches!(s, Symbol::Rule(r) if empty[*r as usize]);
        loop {
            let before = empty.clone();
            for (r, starts) in self.rules.iter().enumerate() {
                empty[r] |=
                    (starts.iter()).any(|&s| alternative(s).iter().all(|s| is_empty(&before, s)));
            }
            if empty == before {
                break;
            }
        }
        // The rules each may begin with, and whether more follows them.
        let mut first: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n];
        for (r, starts) in self.rules.iter().enumerate() {
            for &start in starts {
                let all = alternative(start);
                for (i, s) in all.iter().enumerate() {
                    if let Symbol::Rule(q) = s {
                        first[r].push((*q as usize, i + 1 < all.len()));
                    }
                    if !is_empty(&empty, s) {
                        break;
                    }
                }
            }
        }
        let reaches = |from: usize, to: usize| {
            let (mut seen, mut todo) = (vec![false; n], vec![from]);
            while let Some(r) = todo.pop() {
                if r == to {
                    return true;
                }
                if !std::mem::replace(&mut seen[r], true) {
                    todo.extend(first[r].iter().map(|f| f.0));
                }
            }
            false
        };
        (0..n).any(|r| first[r].iter().any(|&(q, more)| more && reaches(q, r)))
    }

    /// The text a regular expression matches, all of it: `^` and `$` may
    /// stand at its ends. `json`: as it stands inside a JSON string.
    pub fn regex(&mut self, pattern: &str, json: bool) -> Result<Seq, GrammarError> {
        let hir = parse(pattern)?;
        self.hir(&strip_anchors(&hir).0, json)
    }

    /// Any text a regular expression matches somewhere, as a JSON schema's
    /// `pattern` means it.
    pub fn pattern(&mut self, pattern: &str, json: bool) -> Result<Seq, GrammarError> {
        let hir = parse(pattern)?;
        let (inner, start, end) = strip_anchors(&hir);
        let any = parse("(?s).*")?;
        let mut seq = Seq::new();
        if !start {
            seq.extend(self.hir(&any, json)?);
        }
        seq.extend(self.hir(&inner, json)?);
        if !end {
            seq.extend(self.hir(&any, json)?);
        }
        Ok(seq)
    }

    fn hir(&mut self, hir: &Hir, json: bool) -> Result<Seq, GrammarError> {
        Ok(match hir.kind() {
            HirKind::Empty => Seq::new(),
            HirKind::Literal(l) => {
                let l = std::str::from_utf8(&l.0)
                    .map_err(|_| GrammarError("a pattern must match text, not bytes".into()))?;
                match json {
                    true => text(&escaped(l)),
                    false => text(l),
                }
            }
            HirKind::Class(Class::Unicode(class)) => {
                let mut ways = Vec::new();
                for r in class.ranges() {
                    self.chars(r.start(), r.end(), json, &mut ways);
                }
                self.any_of(ways)
            }
            HirKind::Class(Class::Bytes(_)) => {
                return Err(GrammarError("a pattern must match text, not bytes".into()));
            }
            HirKind::Look(_) => {
                return Err(GrammarError(
                    "a pattern may hold ^ and $ only at its ends, and no word boundaries".into(),
                ));
            }
            HirKind::Capture(c) => self.hir(&c.sub, json)?,
            HirKind::Repetition(r) => {
                let one = self.hir(&r.sub, json)?;
                self.repeat(one, r.min, r.max)?
            }
            HirKind::Concat(all) => {
                let mut seq = Seq::new();
                for h in all {
                    seq.extend(self.hir(h, json)?);
                }
                seq
            }
            HirKind::Alternation(all) => {
                let ways = all
                    .iter()
                    .map(|h| self.hir(h, json))
                    .collect::<Result<Vec<_>, _>>()?;
                self.any_of(ways)
            }
        })
    }

    /// The characters from `from` to `to`, a way for each run of bytes;
    /// inside a JSON string those that need it with their escapes.
    fn chars(&mut self, from: char, to: char, json: bool, ways: &mut Vec<Seq>) {
        if !json {
            for s in Utf8Sequences::new(from, to) {
                let bytes = s.as_slice().iter();
                ways.push(
                    bytes
                        .map(|r| Symbol::Byte(Bytes::range(r.start, r.end)))
                        .collect(),
                );
            }
            return;
        }
        let needs = |c: char| (c as u32) < 0x20 || c == '"' || c == '\\';
        for c in (0..=b'\\').map(char::from) {
            if needs(c) && (from..=to).contains(&c) {
                ways.push(text(&escaped(&c.to_string())));
            }
        }
        for (a, b) in [(' ', '!'), ('#', '['), (']', char::MAX)] {
            let (a, b) = (a.max(from), b.min(to));
            if a <= b {
                self.chars(a, b, false, ways);
            }
        }
    }
}

fn parse(pattern: &str) -> Result<Hir, GrammarError> {
    regex_syntax::parse(pattern).map_err(|e| {
        let e = e.to_string();
        let why = e.lines().last().unwrap_or_default();
        GrammarError(format!("the pattern {pattern:?} is not supported: {why}"))
    })
}

/// A pattern without `^` at its start and `$` at its end, and whether they
/// were there.
fn strip_anchors(hir: &Hir) -> (Hir, bool, bool) {
    let is = |h: &Hir, look: Look| matches!(h.kind(), HirKind::Look(l) if *l == look);
    let mut all = match hir.kind() {
        HirKind::Concat(all) => all.clone(),
        _ => vec![hir.clone()],
    };
    let start = all.first().is_some_and(|h| is(h, Look::Start));
    if start {
        all.remove(0);
    }
    let end = all.last().is_some_and(|h| is(h, Look::End));
    if end {
        all.pop();
    }
    (Hir::concat(all), start, end)
}

/// A text as it stands between a JSON string's quotes.
pub fn escaped(s: &str) -> String {
    let quoted = serde_json::Value::from(s).to_string();
    quoted[1..quoted.len() - 1].to_string()
}
