//! JSON values as Python writes them. Chat templates were written for
//! Python's Jinja, and a model reads its tools in the exact text it was
//! trained on: `json.dumps` puts a space after `:` and `,`, `str()` writes
//! `True` and `None`.

use serde_json::Value;

/// `json.dumps(v, ensure_ascii=False, indent=indent, sort_keys=sort)`, as
/// transformers' `tojson`.
pub fn dumps(v: &Value, indent: Option<usize>, sort: bool) -> String {
    let mut out = String::new();
    write_json(&mut out, v, indent, sort, 0);
    out
}

fn write_json(out: &mut String, v: &Value, indent: Option<usize>, sort: bool, depth: usize) {
    let newline = |out: &mut String, depth: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', n * depth));
        }
    };
    // Between two entries: with an indent the line break takes the space's place.
    let comma = if indent.is_some() { "," } else { ", " };
    match v {
        Value::Array(a) if !a.is_empty() => {
            out.push('[');
            for (i, item) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(comma);
                }
                newline(out, depth + 1);
                write_json(out, item, indent, sort, depth + 1);
            }
            newline(out, depth);
            out.push(']');
        }
        Value::Object(o) if !o.is_empty() => {
            let mut entries: Vec<_> = o.iter().collect();
            if sort {
                entries.sort_by_key(|e| e.0);
            }
            out.push('{');
            for (i, (key, item)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(comma);
                }
                newline(out, depth + 1);
                write_string(out, key);
                out.push_str(": ");
                write_json(out, item, indent, sort, depth + 1);
            }
            newline(out, depth);
            out.push('}');
        }
        Value::String(s) => write_string(out, s),
        Value::Number(n) => out.push_str(&number(n)),
        other => out.push_str(&other.to_string()), // null, true, false, [] and {}
    }
}

fn write_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A number as Python prints it: `1e+16` and `1e-05`, not `1e16` and `1e-5`.
fn number(n: &serde_json::Number) -> String {
    let Some(x) = n.as_f64().filter(|_| n.is_f64()) else {
        return n.to_string();
    };
    // Rust's Debug turns to exponents where Python does: from 1e16 and below 1e-4.
    let text = format!("{x:?}");
    match text.split_once('e') {
        None => text,
        Some((digits, exponent)) => {
            let (sign, power) = match exponent.strip_prefix('-') {
                Some(p) => ('-', p),
                None => ('+', exponent),
            };
            format!("{digits}e{sign}{power:0>2}")
        }
    }
}

/// `str(v)` in Python, for a value that came from JSON; a string inside a
/// list or a dict has its quotes.
pub fn repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => number(n),
        Value::String(s) => repr_string(s),
        Value::Array(a) => {
            let items: Vec<String> = a.iter().map(repr).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(o) => {
            let entries: Vec<String> = o
                .iter()
                .map(|(k, v)| format!("{}: {}", repr_string(k), repr(v)))
                .collect();
            format!("{{{}}}", entries.join(", "))
        }
    }
}

/// Python's quotes: single ones, unless the text holds those and no double ones.
fn repr_string(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The expected texts are Python 3's.
    #[test]
    fn json_reads_as_python_dumps_it() {
        let v = json!({"b": [1, 2.0, 1e16, 0.00001, -0.5], "a": {"é<>&'": null, "t": true},
            "s": "a\"\\\n\u{1}", "e": [], "o": {}});
        assert_eq!(
            dumps(&v, None, false),
            r#"{"b": [1, 2.0, 1e+16, 1e-05, -0.5], "a": {"é<>&'": null, "t": true}, "s": "a\"\\\n\u0001", "e": [], "o": {}}"#
        );
        assert_eq!(
            dumps(&json!({"b": [1, 2], "a": {}}), Some(4), true),
            "{\n    \"a\": {},\n    \"b\": [\n        1,\n        2\n    ]\n}"
        );
    }

    #[test]
    fn values_read_as_python_prints_them() {
        let v = json!({"a": [true, null, "it's", "say \"it's\"", "x\n"], "n": 1.5});
        assert_eq!(
            repr(&v),
            r#"{'a': [True, None, "it's", 'say "it\'s"', 'x\n'], 'n': 1.5}"#
        );
    }
}
