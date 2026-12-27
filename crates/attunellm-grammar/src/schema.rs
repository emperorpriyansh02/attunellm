//! JSON schemas as grammars.
//!
//! An object's properties come in the schema's order, those not required
//! may be left out, and others come only where `additionalProperties` asks
//! for them, as OpenAI's and vLLM's structured outputs do. Numbers have at
//! most 16 digits, so that a model cannot go on writing one for ever.

use std::collections::HashMap;

use serde_json::{Map, Value};

use crate::GrammarError;
use crate::grammar::{Grammar, Seq, Symbol, join, special, text};

/// How values are written.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Style {
    Json,
    /// Gemma 4's calls: keys without quotes, strings between `<|"|>`, no
    /// spaces.
    Gemma,
}

/// Words of a schema that limit nothing this module could miss.
const REMARKS: [&str; 14] = [
    "$schema",
    "$id",
    "$comment",
    "$defs",
    "definitions",
    "title",
    "description",
    "default",
    "examples",
    "example",
    "deprecated",
    "readOnly",
    "writeOnly",
    "nullable",
];

/// Turns the schemas of one document into rules of a grammar.
pub struct Schemas<'a> {
    pub grammar: &'a mut Grammar,
    /// Where `$ref`s point into.
    root: &'a Value,
    style: Style,
    /// Refuse what cannot be enforced, instead of leaving it to the model.
    strict: bool,
    refs: HashMap<String, u32>,
    shared: HashMap<&'static str, Seq>,
}

type Built = Result<Seq, GrammarError>;

fn refuse<T>(message: impl Into<String>) -> Result<T, GrammarError> {
    Err(GrammarError(message.into()))
}

fn count(o: &Map<String, Value>, key: &str) -> Result<Option<u32>, GrammarError> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_u64().and_then(|n| u32::try_from(n).ok()) {
            Some(n) => Ok(Some(n)),
            None => refuse(format!("{key} must be a whole number from 0")),
        },
    }
}

impl<'a> Schemas<'a> {
    pub fn new(grammar: &'a mut Grammar, root: &'a Value, style: Style, strict: bool) -> Self {
        Self {
            grammar,
            root,
            style,
            strict,
            refs: HashMap::new(),
            shared: HashMap::new(),
        }
    }

    /// A rule used in many places, built once.
    fn once(&mut self, name: &'static str, build: impl FnOnce(&mut Self) -> Built) -> Built {
        if let Some(s) = self.shared.get(name) {
            return Ok(s.clone());
        }
        let seq = build(self)?;
        let seq = self.grammar.any_of([seq]);
        self.shared.insert(name, seq.clone());
        Ok(seq)
    }

    /// Where JSON may be broken into lines: nothing, a space, or up to two
    /// line breaks and an indent. Without a bound a model can write spaces
    /// for ever.
    fn space(&mut self) -> Built {
        if self.style == Style::Gemma {
            return Ok(Seq::new());
        }
        self.once("space", |s| {
            s.grammar.regex("(?: |\n{1,2}[ \t]{0,20})?", false)
        })
    }

    fn colon(&mut self) -> Built {
        Ok([text(":"), self.space()?].concat())
    }

    fn comma(&mut self) -> Built {
        Ok([text(","), self.space()?].concat())
    }

    /// `open`, spaces, `inner`, spaces, `close`.
    fn within(&mut self, open: &str, inner: Seq, close: &str) -> Built {
        let space = self.space()?;
        Ok(join([text(open), space.clone(), inner, space, text(close)]))
    }

    /// A string whose content is `inner`.
    fn quoted(&self, inner: Seq) -> Seq {
        match self.style {
            Style::Json => join([text("\""), inner, text("\"")]),
            Style::Gemma => join([special("<|\"|>"), inner, special("<|\"|>")]),
        }
    }

    fn json(&self) -> bool {
        self.style == Style::Json
    }

    /// One character of a string.
    fn char(&mut self) -> Built {
        let json = self.json();
        self.once("char", |s| {
            if !json {
                return s.grammar.regex("(?s).", false);
            }
            // Any escape is fine, not only those a character needs; one of
            // half a surrogate pair needs its other half.
            const ESCAPE: &str = r#"\\(?:["\\/bfnrt]|u(?:[0-9a-cA-CefEF][0-9a-fA-F]{3}|[dD][0-7][0-9a-fA-F]{2}|[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}))"#;
            let plain = s.grammar.regex(r#"[^"\\\x00-\x1f]"#, false)?;
            let escape = s.grammar.regex(ESCAPE, false)?;
            Ok(s.grammar.any_of([plain, escape]))
        })
    }

    fn any_string(&mut self) -> Built {
        self.once("string", |s| {
            let char = s.char()?;
            let inner = s.grammar.repeat(char, 0, None)?;
            Ok(s.quoted(inner))
        })
    }

    fn integer(&mut self) -> Built {
        self.once("integer", |s| {
            s.grammar.regex("-?(?:0|[1-9][0-9]{0,15})", false)
        })
    }

    fn number(&mut self) -> Built {
        self.once("number", |s| {
            s.grammar.regex(
                r"-?(?:0|[1-9][0-9]{0,15})(?:\.[0-9]{1,16})?(?:[eE][-+]?[0-9]{1,3})?",
                false,
            )
        })
    }

    /// Any value at all.
    fn any(&mut self) -> Built {
        if let Some(s) = self.shared.get("any") {
            return Ok(s.clone());
        }
        // Declared first: it holds itself.
        let rule = self.grammar.declare();
        let any = vec![Symbol::Rule(rule)];
        self.shared.insert("any", any.clone());
        let ways = [
            self.any_object()?,
            self.list(&[], Some(any), 0, None)?,
            self.any_string()?,
            self.number()?,
            text("true"),
            text("false"),
            text("null"),
        ];
        self.grammar.define(rule, ways);
        Ok(vec![Symbol::Rule(rule)])
    }

    /// Any object.
    pub fn any_object(&mut self) -> Built {
        if let Some(s) = self.shared.get("object") {
            return Ok(s.clone());
        }
        let rule = self.grammar.declare();
        self.shared.insert("object", vec![Symbol::Rule(rule)]);
        let any = self.any()?;
        let object = self.fields(Vec::new(), Some(any))?;
        self.grammar.define(rule, [object]);
        Ok(vec![Symbol::Rule(rule)])
    }

    /// `v` as it is written: a constant.
    fn constant(&mut self, v: &Value) -> Built {
        Ok(match v {
            Value::String(s) if self.json() => text(&Value::from(s.as_str()).to_string()),
            Value::String(s) => self.quoted(text(s)),
            Value::Array(items) => {
                let items = items
                    .iter()
                    .map(|i| self.constant(i))
                    .collect::<Result<Vec<_>, _>>()?;
                let n = items.len() as u32;
                self.list(&items, None, n, Some(n))?
            }
            Value::Object(o) => {
                let fields = o
                    .iter()
                    .map(|(k, v)| Ok((self.key(k), self.constant(v)?, true)))
                    .collect::<Result<Vec<_>, GrammarError>>()?;
                self.fields(fields, None)?
            }
            other => text(&other.to_string()),
        })
    }

    fn key(&self, name: &str) -> Seq {
        match self.style {
            Style::Json => text(&Value::from(name).to_string()),
            Style::Gemma => text(name),
        }
    }

    /// An object of `fields` (key, value, whether it must be there), in
    /// their order, then any others whose value is `more`.
    fn fields(&mut self, fields: Vec<(Seq, Seq, bool)>, more: Option<Seq>) -> Built {
        let (colon, comma) = (self.colon()?, self.comma()?);
        // From the last field back: what may follow when something came
        // before (a comma first), and when nothing did.
        let (mut after, mut first) = (Seq::new(), Seq::new());
        if let Some(value) = more {
            let key = match self.style {
                Style::Json => self.any_string()?,
                Style::Gemma => self.grammar.regex("[A-Za-z0-9_.-]{1,64}", false)?,
            };
            let field = join([key, colon.clone(), value]);
            let another = [comma.clone(), field.clone()].concat();
            after = self.grammar.repeat(another, 0, None)?;
            first = self.grammar.optional([field, after.clone()].concat());
        }
        for (key, value, needed) in fields.into_iter().rev() {
            let field = join([key, colon.clone(), value]);
            let here = [field, after.clone()].concat();
            let with_comma = [comma.clone(), here.clone()].concat();
            if needed {
                (after, first) = (self.grammar.any_of([with_comma]), here);
            } else {
                after = self.grammar.any_of([with_comma, after]);
                first = self.grammar.any_of([here, first]);
            }
        }
        self.within("{", first, "}")
    }

    /// A list that starts with `head`, then items of `rest`; `min` to `max`
    /// long.
    fn list(&mut self, head: &[Seq], rest: Option<Seq>, min: u32, max: Option<u32>) -> Built {
        let comma = self.comma()?;
        if max.is_some_and(|m| m < min) {
            return refuse("maxItems is below minItems");
        }
        let known = head.len() as u32;
        let longest = match (&rest, max) {
            (None, m) => Some(m.unwrap_or(known).min(known)),
            (Some(_), m) => m,
        };
        if longest.is_some_and(|l| l < min) {
            return refuse("minItems is more than the list can hold");
        }
        // From the end back, as `fields`.
        let mut after = Seq::new();
        let mut first = Seq::new();
        if let Some(item) = rest
            && longest.is_none_or(|l| l > known)
        {
            let another = [comma.clone(), item.clone()].concat();
            let left = longest.map(|l| l - known);
            let needed = min.saturating_sub(known);
            after = self.grammar.repeat(another.clone(), needed, left)?;
            let more =
                self.grammar
                    .repeat(another, needed.saturating_sub(1), left.map(|l| l - 1))?;
            first = [item, more].concat();
            if needed == 0 {
                first = self.grammar.optional(first);
            }
        }
        for (i, item) in head.iter().enumerate().rev() {
            let i = i as u32;
            if longest.is_some_and(|l| i >= l) {
                continue;
            }
            let here = [item.clone(), after.clone()].concat();
            let with_comma = [comma.clone(), here.clone()].concat();
            if i < min {
                (after, first) = (with_comma, here);
            } else {
                after = self.grammar.optional(with_comma);
                first = self.grammar.optional(here);
            }
        }
        self.within("[", first, "]")
    }

    /// The value a schema describes.
    pub fn value(&mut self, schema: &Value) -> Built {
        let o = match schema {
            Value::Bool(true) => return self.any(),
            Value::Object(o) => o,
            _ => return refuse("a schema must be an object"),
        };
        if let Some(r) = o.get("$ref").and_then(Value::as_str) {
            return self.reference(r);
        }
        if let Some(c) = o.get("const") {
            return self.constant(c);
        }
        if let Some(Value::Array(values)) = o.get("enum") {
            if values.is_empty() {
                return refuse("an enum must have values");
            }
            let ways = values
                .iter()
                .map(|v| self.constant(v))
                .collect::<Result<Vec<_>, _>>()?;
            return Ok(self.grammar.any_of(ways));
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(Value::Array(ways)) = o.get(key) {
                let mut base = o.clone();
                base.shift_remove(key);
                let ways = ways
                    .iter()
                    .map(|w| self.value(&merged(&base, w)))
                    .collect::<Result<Vec<_>, _>>()?;
                return Ok(self.grammar.any_of(ways));
            }
        }
        if let Some(Value::Array(all)) = o.get("allOf") {
            let mut whole = o.clone();
            whole.shift_remove("allOf");
            let mut whole = Value::Object(whole);
            for part in all {
                let part = match part["$ref"].as_str() {
                    Some(r) => self.find(r)?.clone(),
                    None => part.clone(),
                };
                whole = match &whole {
                    Value::Object(w) => merged(w, &part),
                    _ => part,
                };
            }
            return self.value(&whole);
        }
        let mut value = match o.get("type") {
            Some(Value::Array(types)) => {
                let ways = types
                    .iter()
                    .map(|t| self.of_type(t.as_str().unwrap_or_default(), o))
                    .collect::<Result<Vec<_>, _>>()?;
                self.grammar.any_of(ways)
            }
            Some(Value::String(t)) => self.of_type(t, o)?,
            Some(_) => return refuse("a schema's type must be a name or a list of names"),
            // Told by what else it says.
            None => {
                let has = |keys: &[&str]| keys.iter().any(|k| o.contains_key(*k));
                if has(&["properties", "additionalProperties", "required"]) {
                    self.of_type("object", o)?
                } else if has(&["items", "prefixItems", "minItems", "maxItems"]) {
                    self.of_type("array", o)?
                } else if has(&["pattern", "minLength", "maxLength", "format"]) {
                    self.of_type("string", o)?
                } else if has(&["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"]) {
                    self.of_type("number", o)?
                } else {
                    self.known(o, &[])?;
                    self.any()?
                }
            }
        };
        // OpenAPI's way to allow null.
        if o.get("nullable") == Some(&Value::Bool(true)) {
            value = self.grammar.any_of([value, text("null")]);
        }
        Ok(value)
    }

    /// Refuses a word this module does not enforce, when strict.
    fn known(&self, o: &Map<String, Value>, words: &[&str]) -> Result<(), GrammarError> {
        let missed = o.keys().find(|k| {
            let k = k.as_str();
            k != "type" && !words.contains(&k) && !REMARKS.contains(&k)
        });
        match missed {
            Some(k) if self.strict => refuse(format!("the schema's `{k}` is not supported here")),
            _ => Ok(()),
        }
    }

    fn of_type(&mut self, name: &str, o: &Map<String, Value>) -> Built {
        // With several types, words of one are fine beside another.
        let several = o.get("type").is_some_and(Value::is_array);
        let known = |s: &Self, words: &[&str]| match several {
            true => Ok(()),
            false => s.known(o, words),
        };
        match name {
            "object" => {
                known(self, &["properties", "required", "additionalProperties"])?;
                self.object(o)
            }
            "array" => {
                known(self, &["items", "prefixItems", "minItems", "maxItems"])?;
                let head = match o.get("prefixItems") {
                    Some(Value::Array(p)) => p
                        .iter()
                        .map(|s| self.value(s))
                        .collect::<Result<Vec<_>, _>>()?,
                    _ => Vec::new(),
                };
                let rest = match o.get("items") {
                    Some(Value::Bool(false)) => None,
                    Some(s) => Some(self.value(s)?),
                    None if head.is_empty() => Some(self.any()?),
                    None => None,
                };
                let min = count(o, "minItems")?.unwrap_or(0);
                // A tuple is whole unless it says otherwise.
                let min = match rest {
                    None if !o.contains_key("minItems") => head.len() as u32,
                    _ => min,
                };
                self.list(&head, rest, min, count(o, "maxItems")?)
            }
            "string" => {
                known(self, &["pattern", "minLength", "maxLength", "format"])?;
                self.string(o)
            }
            "integer" | "number" => {
                known(
                    self,
                    &[
                        "minimum",
                        "maximum",
                        "exclusiveMinimum",
                        "exclusiveMaximum",
                        "format",
                    ],
                )?;
                self.bounded(name == "integer", o)
            }
            "boolean" => {
                known(self, &[])?;
                Ok(self.grammar.any_of([text("true"), text("false")]))
            }
            "null" => {
                known(self, &[])?;
                Ok(text("null"))
            }
            other => refuse(format!("a schema's type cannot be {other:?}")),
        }
    }

    fn object(&mut self, o: &Map<String, Value>) -> Built {
        let none = Map::new();
        let properties = match o.get("properties") {
            None | Some(Value::Null) => &none,
            Some(Value::Object(p)) => p,
            Some(_) => return refuse("a schema's properties must be an object"),
        };
        let required: Vec<&str> = match o.get("required") {
            Some(Value::Array(r)) => r.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        let more = match o.get("additionalProperties") {
            Some(Value::Bool(true)) => Some(self.any()?),
            Some(s @ Value::Object(_)) => Some(self.value(s)?),
            // An object nothing is said about may hold anything.
            None if properties.is_empty() => Some(self.any()?),
            _ => None,
        };
        let mut fields = Vec::with_capacity(properties.len());
        for (name, schema) in properties {
            let value = self.value(schema)?;
            let value = self.grammar.any_of([value]);
            fields.push((self.key(name), value, required.contains(&name.as_str())));
        }
        // Required without a schema of their own.
        for name in required.iter().filter(|r| !properties.contains_key(**r)) {
            let any = self.any()?;
            fields.push((self.key(name), any, true));
        }
        if fields.is_empty() && more.is_none() {
            return Ok(text("{}"));
        }
        self.fields(fields, more)
    }

    fn string(&mut self, o: &Map<String, Value>) -> Built {
        let json = self.json();
        let (min, max) = (count(o, "minLength")?, count(o, "maxLength")?);
        if let Some(p) = o.get("pattern").and_then(Value::as_str) {
            if self.strict && (min.is_some() || max.is_some()) {
                return refuse("a string's pattern and length cannot be combined here");
            }
            let inner = self.grammar.pattern(p, json)?;
            return Ok(self.quoted(inner));
        }
        const DATE: &str = "[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])";
        const TIME: &str = r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\.[0-9]{1,9})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])";
        const BYTE: &str = "(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])";
        let format = match o.get("format").and_then(Value::as_str).unwrap_or_default() {
            "date" => Some(DATE.to_string()),
            "time" => Some(TIME.to_string()),
            "date-time" => Some(format!("{DATE}T{TIME}")),
            "uuid" => Some("[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}".to_string()),
            "ipv4" => Some(format!(r"{BYTE}(?:\.{BYTE}){{3}}")),
            "email" => Some(
                r"[A-Za-z0-9_%+-]+(?:\.[A-Za-z0-9_%+-]+)*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
                    .to_string(),
            ),
            _ => None, // to JSON schema, a remark
        };
        if let Some(f) = format {
            let inner = self.grammar.regex(&f, json)?;
            return Ok(self.quoted(inner));
        }
        if min.unwrap_or(0) == 0 && max.is_none() {
            return self.any_string();
        }
        let char = self.char()?;
        let inner = self.grammar.repeat(char, min.unwrap_or(0), max)?;
        Ok(self.quoted(inner))
    }

    /// A number, or an integer within its bounds.
    fn bounded(&mut self, integer: bool, o: &Map<String, Value>) -> Built {
        let bound = |key: &str, beyond: &str, step: i64| -> Result<Option<i64>, GrammarError> {
            let whole = |v: &Value, up: bool| -> Option<i64> {
                v.as_i64().or_else(|| {
                    let f = v.as_f64()?;
                    let f = if up { f.ceil() } else { f.floor() };
                    (f.abs() < 1e15).then_some(f as i64)
                })
            };
            let lower = step > 0;
            let at = o.get(key).and_then(|v| whole(v, lower));
            // Exclusive: 2.5 leaves 3, and 3 leaves 4.
            let past = o.get(beyond).and_then(|v| {
                let w = whole(v, lower)?;
                Some(if v.as_f64() == Some(w as f64) {
                    w + step
                } else {
                    w
                })
            });
            Ok(match (at, past) {
                (Some(a), Some(b)) if lower => Some(a.max(b)),
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            })
        };
        let low = bound("minimum", "exclusiveMinimum", 1)?;
        let high = bound("maximum", "exclusiveMaximum", -1)?;
        if low.is_none() && high.is_none() {
            return if integer {
                self.integer()
            } else {
                self.number()
            };
        }
        if !integer {
            return if self.strict {
                refuse("bounds are supported for integers, not for other numbers")
            } else {
                self.number()
            };
        }
        const MOST: i64 = 9_999_999_999_999_999;
        let (low, high) = (low.unwrap_or(-MOST), high.unwrap_or(MOST));
        if low > high || low < -MOST || high > MOST {
            return refuse("an integer's bounds leave no number of at most 16 digits");
        }
        let mut ways = Vec::new();
        if low < 0 {
            for r in digit_ranges((-high).max(1) as u64, (-low) as u64) {
                ways.push([text("-"), r].concat());
            }
        }
        if high >= 0 {
            ways.extend(digit_ranges(low.max(0) as u64, high as u64));
        }
        Ok(self.grammar.any_of(ways))
    }

    fn find(&self, reference: &str) -> Result<&'a Value, GrammarError> {
        let target = match reference.strip_prefix('#') {
            Some("") => Some(self.root),
            Some(pointer) => self.root.pointer(pointer),
            None => None,
        };
        target.ok_or_else(|| GrammarError(format!("the schema has no {reference:?}")))
    }

    fn reference(&mut self, reference: &str) -> Built {
        if let Some(&rule) = self.refs.get(reference) {
            return Ok(vec![Symbol::Rule(rule)]);
        }
        let target = self.find(reference)?;
        let rule = self.grammar.declare();
        self.refs.insert(reference.to_string(), rule);
        let value = self.value(target)?;
        self.grammar.define(rule, [value]);
        Ok(vec![Symbol::Rule(rule)])
    }
}

/// `base` with `other`'s words: properties and required names of both.
fn merged(base: &Map<String, Value>, other: &Value) -> Value {
    let Value::Object(other) = other else {
        return other.clone();
    };
    let mut whole = base.clone();
    for (k, v) in other {
        match (whole.get_mut(k), v) {
            (Some(Value::Object(a)), Value::Object(b)) if k == "properties" => {
                a.extend(b.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
            (Some(Value::Array(a)), Value::Array(b)) if k == "required" => {
                a.extend(b.iter().cloned());
            }
            _ => {
                whole.insert(k.clone(), v.clone());
            }
        }
    }
    Value::Object(whole)
}

/// The numbers from `low` to `high`, as runs of digits.
fn digit_ranges(low: u64, high: u64) -> Vec<Seq> {
    use crate::grammar::Bytes;
    let mut out = Vec::new();
    let mut low = low;
    while low <= high {
        // The longest run from `low` whose last digits go 0 to 9 and whose
        // first differs: 40 to 79 is one run, 47 to 49 another.
        let mut free = 0; // how many last digits may be anything
        while low.is_multiple_of(10u64.pow(free + 1))
            && low > 0
            && low + (10u64.pow(free + 1) - 1) <= high
        {
            free += 1;
        }
        let unit = 10u64.pow(free);
        let digit = (low / unit) % 10;
        let mut last = digit;
        while last < 9 && low + (last - digit + 2) * unit - 1 <= high {
            last += 1;
        }
        let head = low / unit / 10;
        let mut seq = if head > 0 {
            text(&head.to_string())
        } else {
            Seq::new()
        };
        seq.push(Symbol::Byte(Bytes::range(
            b'0' + digit as u8,
            b'0' + last as u8,
        )));
        for _ in 0..free {
            seq.push(Symbol::Byte(Bytes::range(b'0', b'9')));
        }
        out.push(seq);
        low += (last - digit + 1) * unit;
    }
    out
}
