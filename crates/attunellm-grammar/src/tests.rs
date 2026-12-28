use std::sync::Arc;

use attunellm_core::{Constraint, Rng};
use serde_json::{Value, json};

use super::*;

const EOS: u32 = 0;

/// The end token, a few special tokens, every byte, and longer pieces that
/// cross the parts of a form.
fn vocabulary() -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = vec![b"\xFF<|end|>".to_vec()];
    for s in [
        "[TOOL_CALLS]",
        "[ARGS]",
        "<|tool_call>",
        "<tool_call|>",
        "<|\"|>",
    ] {
        v.push([&[SPECIAL], s.as_bytes()].concat());
    }
    v.extend((0..=0xF4u8).map(|b| vec![b]));
    for s in [
        "{\"",
        "\":",
        "\": ",
        "\": \"",
        "\", \"",
        "\"}",
        "}}",
        "\"}}",
        "[]",
        "[[",
        "true",
        "false",
        "null",
        "tru",
        "1.5",
        "-1",
        "123",
        "name",
        "\"name\"",
        "ab",
        "abc",
        "\\n",
        "\\u00e9",
        "\\",
        "é",
        "€",
        "<tool_call>",
        "</tool_call>",
        "\n</",
        "parameter>",
        "  ",
        " ",
        "\n",
        "e+",
        "00",
        "日本",
    ] {
        v.push(s.as_bytes().to_vec());
    }
    v
}

fn automaton(form: &Form, before: Before) -> Automaton {
    let grammar = grammar_of(form, before).unwrap();
    Automaton::new(grammar, Arc::new(Vocabulary::new(vocabulary())), vec![EOS])
}

fn schema(s: Value) -> Automaton {
    automaton(&Form::Schema(s), Before::Nothing)
}

fn check(a: &Automaton, good: &[&str], bad: &[&str]) {
    for g in good {
        assert!(a.accepts(g.as_bytes()), "should be accepted: {g}");
    }
    for b in bad {
        assert!(!a.accepts(b.as_bytes()), "should be refused: {b}");
    }
}

fn allows(bits: &[u64], t: usize) -> bool {
    bits[t / 64] >> (t % 64) & 1 == 1
}

/// Texts made of random allowed tokens, until the form ends. Every token's
/// bit is checked against the text it would make.
fn walk(a: &Automaton, seed: u64, most: usize) -> Option<Vec<u8>> {
    let vocab = vocabulary();
    let mut rng = Rng::new(seed);
    let mut state = a.start();
    let mut out = Vec::new();
    for step in 0..most {
        let allowed = a.allowed(state);
        if step < 12 {
            assert_eq!(allows(&allowed, 0), a.accepts(&out));
            for (t, bytes) in vocab.iter().enumerate().skip(1) {
                let longer = [&out[..], bytes].concat();
                assert_eq!(
                    allows(&allowed, t),
                    a.accepts_start(&longer),
                    "{:?} then {:?}",
                    String::from_utf8_lossy(&out),
                    String::from_utf8_lossy(bytes)
                );
            }
        }
        let ways: Vec<usize> = (0..vocab.len()).filter(|&t| allows(&allowed, t)).collect();
        // Towards the end where there is a choice, or few walks would end.
        let ending = |&&t: &&usize| {
            t == 0 || (step > 20 && matches!(vocab[t].as_slice(), b"\"" | b"}" | b"]" | b"\"}"))
        };
        let t = match ways.iter().find(ending) {
            Some(&t) if rng.next_u64().is_multiple_of(2) => t,
            _ => ways[(rng.next_u64() % ways.len() as u64) as usize],
        };
        if t == 0 {
            return Some(out);
        }
        state = a.next(state, t as u32);
        out.extend(&vocab[t]);
    }
    None
}

/// Whole answers from random walks, as JSON.
fn walks(a: &Automaton) -> Vec<Value> {
    let whole: Vec<Value> = (0..60)
        .filter_map(|seed| walk(a, seed, 400))
        .map(|text| {
            serde_json::from_slice(&text)
                .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&text)))
        })
        .collect();
    assert!(whole.len() > 10, "only {} walks ended", whole.len());
    whole
}

#[test]
fn any_object_is_json_and_nothing_else() {
    let a = automaton(&Form::JsonObject, Before::Nothing);
    check(
        &a,
        &[
            "{}",
            "{\"a\": [1, -2.5e+3, {\"b\": null}], \"\": \"é\\n\\u00e9\"}",
            "{\n  \"a\": true\n}",
        ],
        &[
            "",
            "[]",
            "1",
            "{",
            "{\"a\"}",
            "{a: 1}",
            "{\"a\": 01}",
            "{\"a\": \"\n\"}",
            "{} ",
            "{\"a\": 1,}",
        ],
    );
    for v in walks(&a) {
        assert!(v.is_object());
    }
}

#[test]
fn an_escaped_surrogate_comes_with_its_other_half() {
    check(
        &schema(json!({"type": "string"})),
        &["\"\\ud83d\\uDE00\"", "\"\\ud7ff\\ue000\""],
        &["\"\\ud83d\"", "\"\\ude00\"", "\"\\ud83d\\u0041\""],
    );
}

#[test]
fn an_objects_fields_follow_the_schema() {
    let a = schema(json!({"type": "object", "properties": {
        "name": {"type": "string"}, "age": {"type": "integer"}, "tags": {"type": "array", "items": {"enum": ["a", "b"]}, "maxItems": 2}},
        "required": ["name"]}));
    check(
        &a,
        &[
            "{\"name\": \"x\"}",
            "{\"name\":\"x\",\"age\":3}",
            "{\"name\": \"x\", \"tags\": [\"a\", \"b\"]}",
            "{\"name\": \"x\", \"age\": -3, \"tags\": []}",
        ],
        &[
            "{}",
            "{\"age\": 3}",
            "{\"age\": 3, \"name\": \"x\"}",
            "{\"name\": 1}",
            "{\"name\": \"x\", \"age\": 1.5}",
            "{\"name\": \"x\", \"tags\": [\"c\"]}",
            "{\"name\": \"x\", \"tags\": [\"a\", \"a\", \"a\"]}",
            "{\"name\": \"x\", \"other\": 1}",
        ],
    );
    for v in walks(&a) {
        assert!(v["name"].is_string());
        assert!(v.get("age").is_none_or(|a| a.is_i64()));
    }
    // The first field may be left out too, and others may be allowed.
    let a = schema(
        json!({"properties": {"a": {"type": "null"}, "b": {"type": "null"}, "c": {"type": "null"}},
        "required": ["b"], "additionalProperties": {"type": "boolean"}}),
    );
    check(
        &a,
        &[
            "{\"b\": null}",
            "{\"a\": null, \"b\": null, \"x\": true, \"y\": false}",
            "{\"b\": null, \"c\": null}",
        ],
        &[
            "{\"a\": null}",
            "{\"b\": null, \"x\": 1}",
            "{\"x\": true, \"b\": null}",
            "{, \"b\": null}",
        ],
    );
}

#[test]
fn schemas_can_refer_to_themselves() {
    let a = schema(
        json!({"$ref": "#/$defs/node", "$defs": {"node": {"type": "object",
        "properties": {"v": {"type": "integer"}, "next": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}},
        "required": ["v", "next"], "additionalProperties": false}}}),
    );
    check(
        &a,
        &["{\"v\": 1, \"next\": {\"v\": 2, \"next\": null}}"],
        &["{\"v\": 1}", "{\"v\": 1, \"next\": {\"v\": 2}}", "null"],
    );
    // One that never says anything describes nothing, and does not hang.
    let empty = schema(json!({"$ref": "#"}));
    assert!(!empty.accepts_start(b"1"));
}

#[test]
fn lists_keep_their_lengths() {
    let of = |s: Value| {
        schema(
            json!({"type": "array", "items": {"type": "integer"}})
                .as_object()
                .map(|o| {
                    let mut o = o.clone();
                    o.extend(s.as_object().unwrap().clone());
                    Value::Object(o)
                })
                .unwrap(),
        )
    };
    let texts = ["[]", "[1]", "[1, 2]", "[1,2,3]", "[1, 2, 3, 4]"];
    for (min, max) in [(0, 0), (0, 2), (1, 1), (2, 3), (1, 4), (3, 3)] {
        let a = of(json!({"minItems": min, "maxItems": max}));
        for (n, t) in texts.iter().enumerate() {
            assert_eq!(
                a.accepts(t.as_bytes()),
                n >= min && n <= max,
                "{t} {min} {max}"
            );
        }
    }
    check(
        &of(json!({"minItems": 2})),
        &["[1, 2]", "[1, 2, 3, 4]"],
        &["[]", "[1]"],
    );
    let tuple =
        schema(json!({"prefixItems": [{"type": "integer"}, {"type": "string"}], "items": false}));
    check(
        &tuple,
        &["[1, \"a\"]"],
        &["[1]", "[\"a\", 1]", "[1, \"a\", 2]"],
    );
    let more = schema(
        json!({"prefixItems": [{"type": "string"}], "items": {"type": "integer"}, "minItems": 1, "maxItems": 3}),
    );
    check(
        &more,
        &["[\"a\"]", "[\"a\", 1, 2]"],
        &["[]", "[\"a\", \"b\"]", "[\"a\", 1, 2, 3]"],
    );
}

#[test]
fn integers_keep_their_bounds() {
    for (low, high) in [
        (0, 0),
        (0, 9),
        (3, 7),
        (0, 100),
        (47, 1234),
        (99, 101),
        (-5, 5),
        (-120, -7),
        (-1, 0),
        (1000, 2000),
    ] {
        let a = schema(json!({"type": "integer", "minimum": low, "maximum": high}));
        for n in -1300..2100i64 {
            assert_eq!(
                a.accepts(n.to_string().as_bytes()),
                n >= low && n <= high,
                "{n} in {low}..={high}"
            );
        }
        check(&a, &[], &["-0", "00", "01", "", "-"]);
    }
    let a = schema(json!({"type": "integer", "exclusiveMinimum": 2, "maximum": 4.5}));
    check(&a, &["3", "4"], &["2", "5"]);
    let above = schema(json!({"type": "integer", "minimum": 18}));
    check(&above, &["18", "99999", "9999999999999999"], &["17", "-18"]);
}

#[test]
fn strings_keep_lengths_patterns_and_formats() {
    let of = |s: Value| {
        let mut o = s.as_object().unwrap().clone();
        o.insert("type".into(), "string".into());
        schema(Value::Object(o))
    };
    check(
        &of(json!({"minLength": 1, "maxLength": 3})),
        &["\"a\"", "\"é日\\n\""],
        &["\"\"", "\"abcd\""],
    );
    check(
        &of(json!({"pattern": "^[A-Z]{2}-\\d+$"})),
        &["\"AB-12\""],
        &["\"AB-\"", "\"xAB-1\"", "\"AB-1x\""],
    );
    // Without anchors a pattern may match anywhere; quotes are escaped.
    check(
        &of(json!({"pattern": "a\"."})),
        &["\"xxa\\\"byy\"", "\"a\\\"\\\\\""],
        &["\"a\"", "\"ab\""],
    );
    check(
        &of(json!({"format": "date"})),
        &["\"2026-12-27\""],
        &["\"2026-13-27\"", "\"soon\""],
    );
    check(
        &of(json!({"format": "date-time"})),
        &[
            "\"2026-12-27T11:30:00Z\"",
            "\"2026-12-27T11:30:00.5+01:00\"",
        ],
        &["\"2026-12-27\"", "\"2026-12-27T25:00:00Z\""],
    );
    check(
        &of(json!({"format": "ipv4"})),
        &["\"192.168.0.1\""],
        &["\"256.1.1.1\"", "\"1.1.1\""],
    );
}

#[test]
fn choices_of_types_values_and_parts_together() {
    check(
        &schema(json!({"type": ["integer", "null"]})),
        &["1", "null"],
        &["\"a\""],
    );
    check(
        &schema(json!({"enum": ["a\"b", 1, null, {"x": [true]}]})),
        &["\"a\\\"b\"", "1", "null", "{\"x\": [true]}"],
        &["2", "\"a\"", "{\"x\": []}"],
    );
    let all = json!({"allOf": [{"$ref": "#/$defs/a"}, {"properties": {"y": {"type": "integer"}}, "required": ["y"]}],
        "$defs": {"a": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}});
    check(
        &schema(all),
        &["{\"x\": 1, \"y\": 2}"],
        &["{\"x\": 1}", "{\"y\": 2}"],
    );
}

#[test]
fn what_cannot_be_enforced_is_refused() {
    for s in [
        json!({"type": "number", "multipleOf": 0.5}),
        json!({"type": "number", "minimum": 0}),
        json!({"type": "array", "uniqueItems": true}),
        json!({"type": "object", "minProperties": 1}),
        json!({"not": {"type": "string"}}),
        json!({"type": "string", "pattern": "a(?=b)"}),
        json!({"type": "string", "pattern": "\\bword"}),
        json!({"type": "thing"}),
        json!({"$ref": "#/$defs/none"}),
        json!({"type": "integer", "minimum": 5, "maximum": 4}),
        json!({"type": "array", "minItems": 3, "maxItems": 2}),
        json!({"enum": []}),
        json!(5),
    ] {
        let form = Form::Schema(s.clone());
        assert!(grammar_of(&form, Before::Nothing).is_err(), "{s}");
    }
}

#[test]
fn regular_expressions_and_choices() {
    let a = automaton(
        &Form::Regex("^(yes|no)( [a-c]{1,2})?$".into()),
        Before::Nothing,
    );
    check(&a, &["yes", "no ab"], &["", "maybe", "yes ", "yes abc"]);
    let a = automaton(&Form::Regex("(a*)*b".into()), Before::Nothing);
    check(&a, &["b", "aaab"], &["a", "bb"]);
    let a = automaton(
        &Form::Choice(vec!["positive".into(), "neg".into()]),
        Before::Nothing,
    );
    check(&a, &["positive", "neg"], &["pos", "negative"]);
}

fn tools() -> Vec<Value> {
    let tool = |name: &str, parameters: Value| json!({"type": "function", "function": {"name": name, "parameters": parameters}});
    vec![
        tool(
            "add",
            json!({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"},
            "note": {"type": "string"}, "kind": {"type": "string", "enum": ["x", "y"]}}, "required": ["a", "b"]}),
        ),
        // A bound for a number is beyond the grammar, and no reason to refuse a tool.
        tool(
            "wait",
            json!({"type": "object", "properties": {"s": {"type": "number", "minimum": 0}}}),
        ),
        json!({"type": "function", "function": {"name": "now"}}),
    ]
}

fn calling(style: CallStyle, several: bool) -> Automaton {
    automaton(
        &Form::Calls {
            style,
            tools: tools(),
            several,
        },
        Before::Nothing,
    )
}

#[test]
fn calls_follow_each_models_own_form() {
    let a = calling(CallStyle::Hermes, true);
    let add = "<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}\n</tool_call>";
    let now = "<tool_call>\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>";
    check(
        &a,
        &[add, &format!("{add}\n{now}")],
        &[
            "",
            "Hello",
            &format!("{add} and"),
            "<tool_call>\n{\"name\": \"sub\", \"arguments\": {}}\n</tool_call>",
            "<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\": 1}}\n</tool_call>",
        ],
    );
    check(
        &calling(CallStyle::Hermes, false),
        &[now],
        &[&format!("{add}\n{now}")],
    );
    check(
        &calling(CallStyle::QwenXml, true),
        &[
            "<tool_call>\n<function=add>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n-2\n</parameter>\n\
             <parameter=note>\nany <b>\ntext\n</parameter>\n<parameter=kind>\ny\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=now>\n</function>\n</tool_call>",
        ],
        &[
            "<tool_call>\n<function=add>\n<parameter=a>\none\n</parameter>\n</function>\n</tool_call>",
        ],
    );
    check(
        &calling(CallStyle::MistralList, true),
        &["\u{0}"][..0],
        &["[TOOL_CALLS] [{\"name\": \"now\", \"arguments\": {}}]"], // as text, not the token
    );
    let bytes = |s: &str| -> Vec<u8> {
        // `§` stands for the byte before a special token.
        s.replace('§', "\u{1}")
            .bytes()
            .map(|b| if b == 1 { SPECIAL } else { b })
            .collect()
    };
    for (style, text) in [
        (
            CallStyle::MistralList,
            "§[TOOL_CALLS] [{\"name\": \"now\", \"arguments\": {}}, {\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}]",
        ),
        (
            CallStyle::MistralArgs,
            "§[TOOL_CALLS]now§[ARGS]{}§[TOOL_CALLS]add§[ARGS]{\"a\": 1, \"b\": 2}",
        ),
        (
            CallStyle::Llama,
            "{\"name\": \"add\", \"parameters\": {\"a\": 1, \"b\": 2}}",
        ),
        (
            CallStyle::Gemma,
            "§<|tool_call>call:add{a:1,b:2,note:§<|\"|>it's \"5\"\n§<|\"|>}§<tool_call|>§<|tool_call>call:wait{s:1.5}§<tool_call|>",
        ),
    ] {
        assert!(calling(style, true).accepts(&bytes(text)), "{text}");
    }
}

#[test]
fn a_form_waits_for_the_end_of_a_thought() {
    let before = Before::Thought {
        open: None,
        close: "</think>",
        special: false,
    };
    let a = automaton(&Form::JsonObject, before);
    check(
        &a,
        &["so </thin <</think>\n\n{}", "</think>{}"],
        &["{}", "so {}", "</think> no"],
    );
}

#[test]
fn a_thought_of_the_models_own_may_come_first() {
    let before = Before::Thought {
        open: Some("<think>"),
        close: "</think>",
        special: false,
    };
    let forms = vec![Form::Choice(vec!["yes".into()]), Form::JsonObject];
    let a = automaton(&Form::Either(forms), before);
    check(
        &a,
        &[
            "yes",
            "{}",
            "<think>\nhm {\n</think>\n\nyes",
            "<think></think>{}",
        ],
        &["<think>yes", "hm</think>yes", "<think>a</think>no"],
    );
}

/// A pattern that needs 2^20 states ends its answer instead of filling the
/// memory.
#[test]
fn a_pattern_with_too_many_states_is_cut_off() {
    let a = automaton(
        &Form::Regex("(?:a|b)*a(?:a|b){20}c".into()),
        Before::Nothing,
    );
    let mut rng = Rng::new(1);
    let text: Vec<u8> = (0..400_000)
        .map(|_| {
            if rng.next_u64().is_multiple_of(2) {
                b'a'
            } else {
                b'b'
            }
        })
        .collect();
    assert!(!a.accepts_start(&text));
    assert!(a.states() <= 100_000);
}

#[test]
fn a_long_text_keeps_its_states_few() {
    let a = automaton(&Form::JsonObject, Before::Nothing);
    let text = format!(
        "{{\"a\": \"{}\", \"b\": [{}1]}}",
        "word ".repeat(5_000),
        "1, ".repeat(5_000)
    );
    assert!(a.accepts(text.as_bytes()));
    assert!(a.states() < 200, "{} states", a.states());
}

fn gbnf(source: &str) -> Automaton {
    automaton(&Form::Grammar(source.into()), Before::Nothing)
}

#[test]
fn a_grammar_of_the_clients_own() {
    // vLLM's test_guided_generate grammar for SQL, written in GBNF.
    let a = gbnf(
        r#"root ::= select_statement
        select_statement ::= "SELECT " column " from " table " where " condition
        column ::= "col_1 " | "col_2 "
        table ::= "table_1 " | "table_2 "
        condition ::= column "= " number   # a comment
        number ::= "1 " | "2 ""#,
    );
    check(
        &a,
        &["SELECT col_1  from table_1  where col_2 = 1 "],
        &[
            "",
            "SELECT col_3  from table_1  where col_2 = 1 ",
            "SELECT col_1 ",
        ],
    );
    // Rules that hold themselves, sets, escapes, counts.
    let a = gbnf(
        r#"root ::= expr
        expr ::= term (("+" | "-") term)*
        term ::= [0-9]+ | "(" expr ")""#,
    );
    check(&a, &["1", "1+(2-34)", "((7))"], &["1+", "(1", "+1", ")"]);
    let a = gbnf(r#"root ::= [^a-y"\\]{2,3} .? "\n\x41\u00e9" [\]-]"#);
    check(
        &a,
        &["zz\nAé]", "AZ日\nAé-"],
        &["z\nAé]", "za\nAé]", "\"z\nAé-", "zz\nAé"],
    );
    // An empty way, and names used before they are defined.
    let a = gbnf("root ::= opt opt \"b\"\nopt ::= \"a\" |");
    check(&a, &["b", "ab", "aab"], &["aaab", ""]);
    assert!(walk(&a, 1, 50).is_some());
}

#[test]
fn a_grammar_with_a_mistake_is_refused_in_words() {
    for (source, why) in [
        ("", "needs a rule `root`"),
        ("a ::= \"x\"", "needs a rule `root`"),
        ("root ::= b", "no rule `b`"),
        (
            "root ::= \"x\"\nroot ::= \"y\"",
            "line 2: the rule `root` is there twice",
        ),
        ("root ::= (\"x\"", "a `)` is missing"),
        ("root ::= \"x", "ends too soon"),
        ("root ::= [z-a]", "runs backwards"),
        ("root ::= []", "leave no character"),
        ("root ::= \"x\"{3,2}", "below its minimum"),
        ("root ::= \"x\"{99999999999}", "too big"),
        ("root ::= \"\\q\"", "`\\q` is not known"),
        ("start: \"x\"", "a rule (name ::= ...) was expected"),
        // Begins with itself: at once, behind another, behind what may be empty.
        ("root ::= root \"x\" | \"x\"", "may not begin with itself"),
        (
            "root ::= a\na ::= b \"x\"\nb ::= a | \"y\"",
            "may not begin with itself",
        ),
        (
            "root ::= \"x\"? root \"y\" | \"z\"",
            "may not begin with itself",
        ),
    ] {
        let e = grammar_of(&Form::Grammar(source.into()), Before::Nothing).unwrap_err();
        assert!(e.0.contains(why), "{source:?}: {}", e.0);
    }
    let deep = format!("root ::= {}", "(".repeat(100_000));
    assert!(grammar_of(&Form::Grammar(deep), Before::Nothing).is_err());
    // These end: a loop of what may be empty, and a rule that ends in itself.
    let a = gbnf(
        "root ::= (\"a\"*)* tail\ntail ::= \"b\" tail | tail2\ntail2 ::= tail3 |\ntail3 ::= \"c\"",
    );
    check(&a, &["", "aab", "bbc"], &["ca"]);
}

#[test]
fn tags_in_free_text_hold_what_their_schema_says() {
    let tag = |name: &str, field: &str| Tag {
        begin: format!("<function={name}>"),
        schema: json!({"type": "object", "properties": {field: {"type": "integer"}},
            "required": [field], "additionalProperties": false}),
        end: "</function>".into(),
    };
    let form = |triggers: &[&str]| Form::Tags {
        tags: vec![tag("f", "a"), tag("g", "b")],
        triggers: triggers.iter().map(|t| t.to_string()).collect(),
    };
    let a = automaton(&form(&["<function="]), Before::Nothing);
    check(
        &a,
        &[
            "",
            "no call < here <func",
            "one: <function=f>{\"a\": 1}</function> done",
            "<<function=g>{\"b\": 2}</function><function=f>{\"a\": 3}</function>",
        ],
        &[
            "<function=h>",
            "<function=f>{\"b\": 1}</function>",
            "x <function=f>{\"a\": 1}",
            "<function=f>{\"a\": 1}</function><function=",
        ],
    );
    for (triggers, why) in [
        (&[][..], "need triggers"),
        (&["<other"], "no trigger begins"),
        (&["<function=", "<func"], "overlap"),
        (&["<function=", "<b"], "begins no tag"),
    ] {
        let e = grammar_of(&form(triggers), Before::Nothing).unwrap_err();
        assert!(e.0.contains(why), "{}", e.0);
    }
}
