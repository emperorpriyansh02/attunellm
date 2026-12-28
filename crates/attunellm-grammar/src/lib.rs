//! Structured output: a form an answer must follow, as the core's
//! `Constraint` on the next token.
//!
//! A form ([`Form`]) becomes a grammar over bytes ([`grammar`]; JSON schemas
//! in [`schema`]), and the grammar an automaton over the model's tokens
//! ([`automaton`]).

mod automaton;
mod ebnf;
mod grammar;
mod schema;

use serde_json::Value;

pub use automaton::{Automaton, SPECIAL, Vocabulary};
pub use grammar::Grammar;

use grammar::{Seq, Symbol, join, special, text};
use schema::{Schemas, Style};

/// A form that cannot be enforced, and why.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[error("{0}")]
pub struct GrammarError(pub String);

/// How a model writes its calls, as far as a grammar needs to know.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CallStyle {
    /// `<tool_call>\n{"name": …, "arguments": {…}}\n</tool_call>`.
    Hermes,
    /// `<tool_call>\n<function=…>\n<parameter=…>\n…`.
    QwenXml,
    /// `[TOOL_CALLS] [{"name": …, "arguments": {…}}]`.
    MistralList,
    /// `[TOOL_CALLS]name[ARGS]{…}`.
    MistralArgs,
    /// `{"name": …, "parameters": {…}}`.
    Llama,
    /// `<|tool_call>call:name{…}<tool_call|>`.
    Gemma,
}

/// What an answer must look like.
#[derive(Clone, Debug, PartialEq)]
pub enum Form {
    /// Any JSON object.
    JsonObject,
    /// JSON that follows a schema.
    Schema(Value),
    /// Text a regular expression matches whole.
    Regex(String),
    /// One of these texts.
    Choice(Vec<String>),
    /// What the rule `root` of a grammar in GBNF describes.
    Grammar(String),
    /// Free text in which each `triggers` text must be the start of one of
    /// these tags, whole.
    Tags {
        tags: Vec<Tag>,
        triggers: Vec<String>,
    },
    /// One or more calls of these tools (in OpenAI's shape), nothing else.
    Calls {
        style: CallStyle,
        tools: Vec<Value>,
        /// Whether several calls may follow one another.
        several: bool,
    },
    /// Any of these: calls, or an answer of its own form.
    Either(Vec<Form>),
}

/// `begin`, then JSON of `schema`, then `end`.
#[derive(Clone, Debug, PartialEq)]
pub struct Tag {
    pub begin: String,
    pub schema: Value,
    pub end: String,
}

/// What stands before the form.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Before {
    #[default]
    Nothing,
    /// A thought: any text, up to `close`. The markers can be special
    /// tokens. `open`: what begins it, where the model may do without one;
    /// None when the prompt already began it.
    Thought {
        open: Option<&'static str>,
        close: &'static str,
        special: bool,
    },
}

/// The grammar of `form`.
pub fn grammar_of(form: &Form, before: Before) -> Result<Grammar, GrammarError> {
    let mut g = Grammar::default();
    let root = g.declare();
    g.root = root;
    let body = body(&mut g, form)?;
    let ways = match before {
        Before::Nothing => vec![body],
        Before::Thought {
            open,
            close,
            special: s,
        } => {
            let thought = if s {
                // Text cannot hold the special token by chance.
                let any = g.regex("(?s).*", false)?;
                [any, special(close)].concat()
            } else {
                g.until(close)
            };
            let space = g.regex("\n{0,2}", false)?;
            let whole = [thought, space, body.clone()].concat();
            match open {
                None => vec![whole],
                Some(o) => {
                    let o = if s { special(o) } else { text(o) };
                    vec![body, [o, whole].concat()]
                }
            }
        }
    };
    g.define(root, ways);
    Ok(g)
}

fn body(g: &mut Grammar, form: &Form) -> Result<Seq, GrammarError> {
    let null = Value::Null;
    Ok(match form {
        Form::JsonObject => Schemas::new(g, &null, Style::Json, true).any_object()?,
        Form::Schema(schema) => Schemas::new(g, schema, Style::Json, true).value(schema)?,
        Form::Regex(pattern) => g.regex(pattern, false)?,
        Form::Choice(choices) => {
            if choices.iter().all(String::is_empty) {
                return Err(GrammarError("there must be choices, with text".into()));
            }
            g.any_of(choices.iter().map(|c| text(c)))
        }
        Form::Grammar(source) => ebnf::read(g, source)?,
        Form::Tags { tags, triggers } => tagged(g, tags, triggers)?,
        Form::Calls {
            style,
            tools,
            several,
        } => calls(g, *style, tools, *several)?,
        Form::Either(forms) => {
            let ways = forms.iter().map(|f| body(g, f));
            let ways = ways.collect::<Result<Vec<_>, _>>()?;
            g.any_of(ways)
        }
    })
}

fn tagged(g: &mut Grammar, tags: &[Tag], triggers: &[String]) -> Result<Seq, GrammarError> {
    let refuse = |why: String| Err(GrammarError(why));
    if triggers.is_empty() || triggers.iter().any(String::is_empty) {
        return refuse("structural tags need triggers, with text".into());
    }
    for (i, a) in triggers.iter().enumerate() {
        if triggers
            .iter()
            .skip(i + 1)
            .any(|b| a.contains(b.as_str()) || b.contains(a.as_str()))
        {
            return refuse(format!("the trigger {a:?} and another overlap"));
        }
    }
    let begins = |tag: &&Tag| triggers.iter().any(|t| tag.begin.starts_with(t.as_str()));
    if let Some(tag) = tags.iter().find(|t| !begins(t)) {
        return refuse(format!("no trigger begins the tag {:?}", tag.begin));
    }
    let mut rests = Vec::with_capacity(triggers.len());
    for trigger in triggers {
        let mut ways = Vec::new();
        for tag in tags {
            let Some(rest) = tag.begin.strip_prefix(trigger.as_str()) else {
                continue;
            };
            let value = Schemas::new(g, &tag.schema, Style::Json, true).value(&tag.schema)?;
            ways.push([text(rest), value, text(&tag.end)].concat());
        }
        if ways.is_empty() {
            return refuse(format!("the trigger {trigger:?} begins no tag"));
        }
        rests.push((trigger.as_str(), g.any_of(ways)));
    }
    Ok(g.tagged(&rests))
}

fn calls(
    g: &mut Grammar,
    style: CallStyle,
    tools: &[Value],
    several: bool,
) -> Result<Seq, GrammarError> {
    let mut ways = Vec::with_capacity(tools.len());
    for tool in tools {
        let f = &tool["function"];
        let Some(name) = f["name"].as_str() else {
            return Err(GrammarError("a tool needs a name".into()));
        };
        let schema = &f["parameters"];
        let empty = Value::Object(Default::default());
        let schema = if schema.is_null() { &empty } else { schema };
        let quoted = Value::from(name).to_string();
        let one = match style {
            CallStyle::QwenXml => xml_call(g, name, schema)?,
            _ => {
                let values = match style {
                    CallStyle::Gemma => Style::Gemma,
                    _ => Style::Json,
                };
                let arguments = arguments(g, schema, values)?;
                let object = |key: &str, arguments: Seq| {
                    join([
                        text(&format!("{{\"name\": {quoted}, \"{key}\": ")),
                        arguments,
                        text("}"),
                    ])
                };
                match style {
                    CallStyle::Hermes => join([
                        text("<tool_call>\n"),
                        object("arguments", arguments),
                        text("\n</tool_call>"),
                    ]),
                    CallStyle::MistralList => object("arguments", arguments),
                    CallStyle::MistralArgs => join([
                        special("[TOOL_CALLS]"),
                        text(name),
                        special("[ARGS]"),
                        arguments,
                    ]),
                    CallStyle::Gemma => join([
                        special("<|tool_call>"),
                        text(&format!("call:{name}")),
                        arguments,
                        special("<tool_call|>"),
                    ]),
                    CallStyle::Llama | CallStyle::QwenXml => object("parameters", arguments),
                }
            }
        };
        ways.push(one);
    }
    let one = g.any_of(ways);
    let between = match style {
        CallStyle::Hermes | CallStyle::QwenXml => "\n",
        CallStyle::MistralList => ", ",
        _ => "",
    };
    // Llama makes one call at a time.
    let more = if several && style != CallStyle::Llama {
        g.repeat([text(between), one.clone()].concat(), 0, None)?
    } else {
        Seq::new()
    };
    let all = [one, more].concat();
    Ok(match style {
        CallStyle::MistralList => join([special("[TOOL_CALLS]"), text(" ["), all, text("]")]),
        _ => all,
    })
}

/// A call's arguments: an object, whatever the schema calls itself. What a
/// tool's schema asks for beyond this module's reach is left to the model,
/// as it is without `tool_choice`.
fn arguments(g: &mut Grammar, schema: &Value, style: Style) -> Result<Seq, GrammarError> {
    let mut s = Schemas::new(g, schema, style, false);
    match schema.as_object() {
        Some(o) if o.is_empty() => s.any_object(),
        Some(_) => s.value(schema),
        None => Err(GrammarError("a tool's parameters must be a schema".into())),
    }
}

/// Qwen3.5's call: strings as they are, other values as JSON.
fn xml_call(g: &mut Grammar, name: &str, schema: &Value) -> Result<Seq, GrammarError> {
    const CLOSE: &str = "\n</parameter>\n";
    let mut seq = text(&format!("<tool_call>\n<function={name}>\n"));
    let required = schema["required"].as_array();
    for (key, s) in schema["properties"].as_object().into_iter().flatten() {
        let string = s["type"] == "string" && s.get("enum").is_none() && s.get("const").is_none();
        let names = s["enum"].as_array().map(|e| {
            let texts = e.iter().map(Value::as_str);
            texts.collect::<Option<Vec<_>>>()
        });
        let value = if string {
            g.until(CLOSE)
        } else if let Some(Some(names)) = names {
            let ways = names.into_iter().map(text);
            let one = g.any_of(ways.collect::<Vec<_>>());
            [one, text(CLOSE)].concat()
        } else {
            // References in it point into the whole schema.
            let v = Schemas::new(g, schema, Style::Json, false).value(s)?;
            [v, text(CLOSE)].concat()
        };
        let one = [text(&format!("<parameter={key}>\n")), value].concat();
        if required.is_some_and(|r| r.iter().any(|r| r == key)) {
            seq.extend(one);
        } else {
            seq.extend(g.optional(one));
        }
    }
    seq.extend(text("</function>\n</tool_call>"));
    let rule: Vec<Symbol> = seq;
    Ok(rule)
}

#[cfg(test)]
mod tests;
