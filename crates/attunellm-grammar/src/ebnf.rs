//! Grammars a client writes itself, in GBNF, the notation of llama.cpp and
//! XGrammar (vLLM's `guided_grammar`, SGLang's `ebnf`):
//!
//! ```text
//! root ::= "yes" | "no" (" because " reason)?   # the answer
//! reason ::= [a-z ]{1,80} "."
//! ```

use std::collections::HashMap;

use crate::GrammarError;
use crate::grammar::{Grammar, Seq, Symbol, text};

/// How deep parentheses may stand in one another.
const DEEPEST: usize = 100;

struct Parser<'a> {
    g: &'a mut Grammar,
    source: Vec<char>,
    at: usize,
    /// Each name's rule, and whether it has been defined.
    names: HashMap<String, (u32, bool)>,
}

/// The rules in `source` added to `g`; what their `root` stands for.
pub fn read(g: &mut Grammar, source: &str) -> Result<Seq, GrammarError> {
    let mut p = Parser {
        g,
        source: source.chars().collect(),
        at: 0,
        names: HashMap::new(),
    };
    p.skip_blank();
    while p.at < p.source.len() {
        let Some(name) = p.rule_start() else {
            return Err(p.wrong("a rule (name ::= ...) was expected"));
        };
        let rule = p.rule(&name);
        if std::mem::replace(&mut p.names.get_mut(&name).expect("just added").1, true) {
            return Err(p.wrong(&format!("the rule `{name}` is there twice")));
        }
        let ways = p.alternatives(0)?;
        p.g.define(rule, ways);
    }
    let mut missing: Vec<&String> = (p.names.iter())
        .filter_map(|(n, (_, defined))| (!defined).then_some(n))
        .collect();
    missing.sort_unstable();
    if let Some(name) = missing.first() {
        return Err(GrammarError(format!("the grammar has no rule `{name}`")));
    }
    let Some(&(root, _)) = p.names.get("root") else {
        return Err(GrammarError("the grammar needs a rule `root`".into()));
    };
    if p.g.enters_itself() {
        return Err(GrammarError(
            "a rule may not begin with itself: write `list ::= item list?`, not `list ::= list item`"
                .into(),
        ));
    }
    Ok(vec![Symbol::Rule(root)])
}

fn in_name(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

impl Parser<'_> {
    fn wrong(&self, what: &str) -> GrammarError {
        let line = self.source[..self.at.min(self.source.len())]
            .iter()
            .filter(|&&c| c == '\n')
            .count();
        GrammarError(format!("the grammar's line {}: {what}", line + 1))
    }

    fn peek(&self) -> Option<char> {
        self.source.get(self.at).copied()
    }

    /// Takes `c` if it is next.
    fn take(&mut self, c: char) -> bool {
        let is = self.peek() == Some(c);
        self.at += is as usize;
        is
    }

    fn next(&mut self) -> Result<char, GrammarError> {
        let c = self.peek().ok_or_else(|| self.wrong("it ends too soon"))?;
        self.at += 1;
        Ok(c)
    }

    /// Past spaces, line ends and comments.
    fn skip_blank(&mut self) {
        while let Some(c) = self.peek() {
            if c == '#' {
                while self.peek().is_some_and(|c| c != '\n') {
                    self.at += 1;
                }
            } else if c.is_whitespace() {
                self.at += 1;
            } else {
                return;
            }
        }
    }

    fn name(&mut self) -> String {
        let from = self.at;
        while self.peek().is_some_and(in_name) {
            self.at += 1;
        }
        self.source[from..self.at].iter().collect()
    }

    /// Takes `name ::=` if it is next.
    fn rule_start(&mut self) -> Option<String> {
        let from = self.at;
        let name = self.name();
        self.skip_blank();
        if !name.is_empty() && self.source[self.at..].starts_with(&[':', ':', '=']) {
            self.at += 3;
            return Some(name);
        }
        self.at = from;
        None
    }

    fn rule(&mut self, name: &str) -> u32 {
        if let Some(&(rule, _)) = self.names.get(name) {
            return rule;
        }
        let rule = self.g.declare();
        self.names.insert(name.to_string(), (rule, false));
        rule
    }

    /// Up to a `)`, the next rule or the end.
    fn alternatives(&mut self, depth: usize) -> Result<Vec<Seq>, GrammarError> {
        if depth > DEEPEST {
            return Err(self.wrong("its parentheses go too deep"));
        }
        let mut ways = vec![Seq::new()];
        loop {
            self.skip_blank();
            let Some(c) = self.peek() else {
                return Ok(ways);
            };
            let one = match c {
                ')' => return Ok(ways),
                '|' => {
                    self.at += 1;
                    ways.push(Seq::new());
                    continue;
                }
                '(' => {
                    self.at += 1;
                    let inner = self.alternatives(depth + 1)?;
                    if !self.take(')') {
                        return Err(self.wrong("a `)` is missing"));
                    }
                    self.g.any_of(inner)
                }
                '"' => self.literal()?,
                '[' => self.class()?,
                '.' => {
                    self.at += 1;
                    self.g.char_in(&[('\0', char::MAX)])
                }
                c if in_name(c) => {
                    let from = self.at;
                    if self.rule_start().is_some() {
                        self.at = from;
                        return Ok(ways);
                    }
                    let name = self.name();
                    vec![Symbol::Rule(self.rule(&name))]
                }
                c => return Err(self.wrong(&format!("`{c}` was not expected"))),
            };
            let one = self.repeated(one)?;
            ways.last_mut().expect("never empty").extend(one);
        }
    }

    /// `one` with the `*`, `+`, `?` or `{m,n}` after it.
    fn repeated(&mut self, one: Seq) -> Result<Seq, GrammarError> {
        let (min, max) = match self.peek() {
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('?') => (0, Some(1)),
            Some('{') => {
                self.at += 1;
                let min = self.number()?.unwrap_or(0);
                let max = if self.take(',') {
                    self.number()?
                } else {
                    Some(min)
                };
                if self.peek() != Some('}') {
                    return Err(self.wrong("a repetition is written {2}, {2,} or {2,5}"));
                }
                (min, max)
            }
            _ => return Ok(one),
        };
        self.at += 1;
        self.g.repeat(one, min, max)
    }

    fn number(&mut self) -> Result<Option<u32>, GrammarError> {
        self.skip_blank();
        let from = self.at;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.at += 1;
        }
        let digits: String = self.source[from..self.at].iter().collect();
        self.skip_blank();
        if digits.is_empty() {
            return Ok(None);
        }
        let n = digits.parse();
        n.map(Some).map_err(|_| self.wrong("the number is too big"))
    }

    fn literal(&mut self) -> Result<Seq, GrammarError> {
        self.at += 1;
        let mut s = String::new();
        loop {
            match self.next()? {
                '"' => return Ok(text(&s)),
                '\\' => s.push(self.escape()?),
                c => s.push(c),
            }
        }
    }

    fn escape(&mut self) -> Result<char, GrammarError> {
        let digits = match self.next()? {
            'n' => return Ok('\n'),
            't' => return Ok('\t'),
            'r' => return Ok('\r'),
            'x' => 2,
            'u' => 4,
            'U' => 8,
            c if c.is_ascii_alphanumeric() => {
                return Err(self.wrong(&format!("`\\{c}` is not known")));
            }
            c => return Ok(c),
        };
        let mut code = 0;
        for _ in 0..digits {
            let d = self.next()?.to_digit(16);
            code = code << 4 | d.ok_or_else(|| self.wrong("a hex digit is missing"))?;
        }
        char::from_u32(code).ok_or_else(|| self.wrong("the escape is no character"))
    }

    /// `[a-z_]` or `[^"\\]`.
    fn class(&mut self) -> Result<Seq, GrammarError> {
        self.at += 1;
        let not = self.take('^');
        let mut ranges = Vec::new();
        let one = |p: &mut Self| match p.next()? {
            '\\' => p.escape(),
            c => Ok(c),
        };
        while !self.take(']') {
            let from = one(self)?;
            let next = self.source.get(self.at + 1);
            let to = if self.peek() == Some('-') && next != Some(&']') {
                self.at += 1;
                one(self)?
            } else {
                from
            };
            if to < from {
                return Err(self.wrong("a range runs backwards"));
            }
            ranges.push((from, to));
        }
        if not {
            ranges = others(ranges);
        }
        if ranges.is_empty() {
            return Err(self.wrong("the brackets leave no character"));
        }
        Ok(self.g.char_in(&ranges))
    }
}

/// Every character in none of `ranges`.
fn others(mut ranges: Vec<(char, char)>) -> Vec<(char, char)> {
    ranges.sort_unstable();
    let mut out = Vec::new();
    // The first character not yet looked at; None past the last.
    let mut from = Some('\0');
    for (a, b) in ranges {
        let Some(f) = from else { break };
        if f < a
            && let Some(before) = (f..a).next_back()
        {
            out.push((f, before));
        }
        if b >= f {
            from = (b..=char::MAX).nth(1);
        }
    }
    out.extend(from.map(|f| (f, char::MAX)));
    out
}
