//! What a chat model writes, told apart: its answer, its thinking, and the
//! tools it calls.
//!
//! A model writes a call as text, in the form it was trained on, and every
//! family has its own ([`ToolFormat`]). [`AnswerParser`] reads that text as
//! it comes, a piece at a time, and hands out [`Part`]s as soon as they are
//! certain: a call's name once it is whole, JSON arguments as they are
//! written. Text that could still become a marker is held back, as for stop
//! strings. Text that starts like a call and is not one comes out as text:
//! nothing the model wrote is lost.

use std::sync::Arc;

use attunellm_core::TextTokenizer;
use attunellm_core::thought::ThoughtLimit;
use attunellm_grammar::{Before, CallStyle};
use serde_json::{Map, Value};

use super::chat::Message;
use super::python;

/// How a model writes a tool call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ToolFormat {
    /// `<tool_call>{"name": …, "arguments": {…}}</tool_call>`: Qwen2.5,
    /// Qwen3, Hermes, SmolLM3; also what a model without tools in its
    /// template is asked for.
    Hermes,
    /// `<tool_call><function=…><parameter=…>…</parameter></function></tool_call>`:
    /// Qwen3.5, Qwen3-Coder.
    QwenXml,
    /// `[TOOL_CALLS][{"name": …, "arguments": {…}}]` or, since 2025,
    /// `[TOOL_CALLS]name[ARGS]{…}`.
    Mistral,
    /// The answer is `{"name": …, "parameters": {…}}`, perhaps after
    /// `<|python_tag|>`: Llama 3.1 and 3.2.
    Llama,
    /// `<|tool_call>call:name{key:<|"|>text<|"|>}<tool_call|>`: Gemma 4.
    Gemma,
}

impl ToolFormat {
    /// The form a chat template teaches; None when it knows no tools.
    pub fn of_template(source: &str) -> Option<Self> {
        let has = |s: &str| source.contains(s);
        if !has("tools") {
            None
        } else if has("<|tool_call>") {
            Some(Self::Gemma)
        } else if has("[TOOL_CALLS]") {
            Some(Self::Mistral)
        } else if has("<tool_call>") && has("<function=") {
            Some(Self::QwenXml)
        } else if has("<tool_call>") {
            Some(Self::Hermes)
        } else if has("<|python_tag|>") || has("\"parameters\"") {
            Some(Self::Llama)
        } else {
            None
        }
    }

    /// The form a call of this model is held to when it must make one.
    pub fn call_style(self, source: &str) -> CallStyle {
        match self {
            Self::Hermes => CallStyle::Hermes,
            Self::QwenXml => CallStyle::QwenXml,
            Self::Mistral if source.contains("[ARGS]") => CallStyle::MistralArgs,
            Self::Mistral => CallStyle::MistralList,
            Self::Llama => CallStyle::Llama,
            Self::Gemma => CallStyle::Gemma,
        }
    }

    /// What opens a call inside an answer.
    fn markers(self) -> &'static [&'static str] {
        match self {
            Self::Hermes => &["<tool_call>"],
            // Qwen3-Coder at times leaves the outer tag out.
            Self::QwenXml => &["<tool_call>", "<function="],
            Self::Mistral => &["[TOOL_CALLS]"],
            Self::Llama => &["<|python_tag|>"],
            Self::Gemma => &["<|tool_call>"],
        }
    }

    /// Whether the markers are special tokens, which text usually leaves out.
    pub fn special_markers(self) -> bool {
        matches!(self, Self::Mistral | Self::Llama | Self::Gemma)
    }
}

/// What a thought that reaches its limit ends with: the sentence Qwen's
/// guide to thinking budgets gives, which its models know what to do after.
const BREAKING_OFF: &str = "\n\nConsidering the limited time by the user, I have to give the \
                            solution based on the thinking directly now.";

/// How much a model may think before it answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    Off,
    /// At most so many tokens.
    Tokens(usize),
    /// As much as it likes.
    Free,
}

impl Effort {
    /// A level by its name (OpenAI's and Ollama's), or a number of tokens.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "none" | "off" => Self::Off,
            "minimal" => Self::Tokens(256),
            "low" => Self::Tokens(1024),
            "medium" => Self::Tokens(4096),
            "high" | "xhigh" | "max" => Self::Free,
            n => Self::of_tokens(n.parse().ok()?),
        })
    }

    pub fn of_tokens(n: usize) -> Self {
        match n {
            0 => Self::Off,
            n => Self::Tokens(n),
        }
    }
}

/// The names of the levels of thinking, the least first: OpenAI's.
const LEVELS: [&str; 6] = ["minimal", "low", "medium", "high", "xhigh", "max"];

/// `level` as a template with `source` knows it. Templates name levels of
/// their own and refuse others (Qwen3.8's has low, medium and xhigh, Qwen4's
/// low, high and xhigh): then the next above, or the highest there is. One
/// that names no two passes on whatever it is told.
pub fn known_level<'a>(source: &str, level: &'a str) -> &'a str {
    let quoted = |name: &str| {
        ["'", "\""]
            .iter()
            .any(|q| source.contains(&format!("{q}{name}{q}")))
    };
    let Some(at) = LEVELS.iter().position(|&l| l == level) else {
        return level;
    };
    let known = LEVELS.map(quoted);
    if known[at] || known.iter().filter(|&&k| k).count() < 2 {
        return level;
    }
    let above = (at..LEVELS.len()).find(|&i| known[i]);
    let near = above.or((0..at).rev().find(|&i| known[i]));
    near.map_or(level, |i| LEVELS[i])
}

/// The markers around a model's thinking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thinking {
    open: &'static str,
    close: &'static str,
    /// Whether the markers are special tokens.
    pub special: bool,
}

impl Thinking {
    const ALL: [Self; 3] = [
        Self {
            open: "<|channel>",
            close: "<channel|>",
            special: true,
        },
        Self {
            open: "[THINK]",
            close: "[/THINK]",
            special: true,
        },
        Self {
            open: "<think>",
            close: "</think>",
            special: false,
        },
    ];

    /// The markers a chat template writes; None when its model does not think.
    pub fn of_template(source: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| source.contains(t.close))
    }

    /// What may stand before an answer's form: the thought `prompt` began,
    /// or, if `free`, one the model begins itself, unless the prompt shows
    /// it is not to think.
    pub fn before(&self, prompt: &str, free: bool) -> Before {
        let open = match self.is_open(prompt) {
            true => None,
            false if free && !prompt.trim_end().ends_with(self.close) => Some(self.open),
            false => return Before::Nothing,
        };
        Before::Thought {
            open,
            close: self.close,
            special: self.special,
        }
    }

    /// `prompt` with the thought its template opened closed again, as Qwen's
    /// own templates write it for `enable_thinking: false`.
    pub fn closed(&self, prompt: String) -> String {
        match self.is_open(&prompt) {
            true if self.special => prompt + self.close,
            true => format!("{prompt}\n{}\n\n", self.close),
            false => prompt,
        }
    }

    /// `effort` as a limit for the scheduler, after `prompt`. None where
    /// there is no limit, or the markers are not a token each: then a thought
    /// cannot be told from the answer in time.
    pub fn limit(
        &self,
        effort: Effort,
        prompt: &str,
        tokenizer: &dyn TextTokenizer,
    ) -> Option<ThoughtLimit> {
        let most = match effort {
            Effort::Free => return None,
            Effort::Off => 0,
            Effort::Tokens(n) => n,
        };
        let ids = |text: &str| tokenizer.encode_rendered(text).ok();
        let one = |text| ids(text).and_then(|ids| <[u32; 1]>::try_from(ids).ok());
        let ([open], [close]) = (one(self.open)?, one(self.close)?);
        let after = if self.special { "" } else { "\n\n" };
        let sentence = if most > 0 { BREAKING_OFF } else { "" };
        let end = ids(&format!("{sentence}\n{}{after}", self.close))?;
        end.contains(&close).then_some(ThoughtLimit {
            most,
            open,
            close,
            inside: self.is_open(prompt),
            end,
        })
    }

    /// Whether `prompt` ends inside a thought: the template opened it.
    pub fn is_open(&self, prompt: &str) -> bool {
        let end = prompt.trim_end();
        end.strip_suffix("thought")
            .unwrap_or(end)
            .ends_with(self.open)
    }
}

/// How to read a request's answers.
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    /// None: no tools, or none to be called.
    pub format: Option<ToolFormat>,
    /// The request's tools; their schemas type Qwen's arguments.
    pub tools: Arc<Vec<Value>>,
    /// Whether an answer may hold several calls; else only the first counts.
    pub parallel: bool,
    pub thinking: Option<Thinking>,
    /// Thinking goes out as `Part::Reasoning`, without its markers.
    pub separate: bool,
    /// The prompt ends inside a thought.
    pub inside: bool,
}

impl Reading {
    /// Whether the text must keep its special tokens for this to work.
    pub fn needs_special_tokens(&self) -> bool {
        self.format.is_some_and(ToolFormat::special_markers)
            || (self.separate && self.thinking.is_some_and(|t| t.special))
    }

    /// A call's id: any text for most models, nine characters for Mistral's.
    pub fn call_id(&self, seed: u64) -> String {
        match self.format {
            Some(ToolFormat::Mistral) => call_id(seed, 9),
            _ => format!("call_{}", call_id(seed, 24)),
        }
    }
}

/// A piece of an answer.
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Text(String),
    Reasoning(String),
    /// The answer's `index`-th call begins.
    Call {
        index: usize,
        name: String,
    },
    /// More of that call's arguments, a JSON text.
    Arguments {
        index: usize,
        text: String,
    },
}

/// Where the parser is.
#[derive(Clone, Debug, PartialEq)]
enum State {
    /// In a thought.
    Thinking,
    Text,
    /// Before a call's JSON object; `bare` when no marker came first.
    Object {
        bare: bool,
    },
    /// In a call's arguments, a JSON object that goes out as it comes;
    /// `inner` when it stands inside the call's own object.
    Arguments {
        scan: JsonScan,
        inner: bool,
    },
    /// After the arguments, before the end of the object they are in.
    Rest(JsonScan),
    /// After `[TOOL_CALLS]`.
    MistralStart,
    /// Between the objects of Mistral's list.
    MistralList,
    /// After Qwen's `<tool_call>`.
    XmlStart,
    /// Between the parameters of Qwen's call `name`, `count` of them read.
    XmlBody {
        name: String,
        count: usize,
    },
    /// After Gemma's `<|tool_call>`.
    Gemma,
    /// After a call: its closing tag, if it has one.
    Close(&'static str),
}

/// Finds where a JSON value ends, a piece at a time.
#[derive(Clone, Debug, Default, PartialEq)]
struct JsonScan {
    depth: usize,
    in_string: bool,
    escaped: bool,
}

impl JsonScan {
    /// How many bytes of `text` belong to the value, and whether it ends there.
    fn take(&mut self, text: &str) -> (usize, bool) {
        for (i, b) in text.bytes().enumerate() {
            if self.in_string {
                match b {
                    _ if self.escaped => self.escaped = false,
                    b'\\' => self.escaped = true,
                    b'"' => self.in_string = false,
                    _ => {}
                }
                continue;
            }
            match b {
                b'"' => self.in_string = true,
                b'{' | b'[' => self.depth += 1,
                b'}' | b']' => {
                    self.depth = self.depth.saturating_sub(1);
                    if self.depth == 0 {
                        return (i + 1, true);
                    }
                }
                _ => {}
            }
        }
        (text.len(), false)
    }
}

/// What the start of a call's JSON object says so far.
#[derive(Debug, PartialEq)]
enum Head {
    /// Too short to tell.
    More,
    /// Not a call.
    NotACall,
    /// The name, and where the arguments' object starts.
    Streaming(String, usize),
    /// The whole object, and its length.
    Whole(String, Value, usize),
}

/// The keys a call's arguments go by.
const ARGUMENTS: [&str; 2] = ["arguments", "parameters"];

/// Reads the start of a call's JSON object: arguments that come after the
/// name go out as written, anything else waits for the whole object.
fn read_head(text: &str) -> Head {
    let start = read_start(text);
    if matches!(start, Head::Streaming(..)) {
        return start;
    }
    let mut scan = JsonScan::default();
    let (len, whole) = scan.take(text);
    if whole {
        let Ok(Value::Object(o)) = serde_json::from_str(&text[..len]) else {
            return Head::NotACall;
        };
        // Some write OpenAI's own shape, or the name as `function`.
        let o = match &o.get("function") {
            Some(Value::Object(inner)) => inner,
            _ => &o,
        };
        let name = o.get("name").or(o.get("function")).and_then(Value::as_str);
        let arguments = ARGUMENTS.iter().find_map(|k| o.get(*k));
        let arguments = match arguments {
            // Arguments as a JSON text, as OpenAI's API has them.
            Some(Value::String(s)) => serde_json::from_str(s).unwrap_or(Value::Null),
            Some(v) => v.clone(),
            None => Value::Null,
        };
        return match name {
            Some(name) if !name.is_empty() => Head::Whole(name.into(), arguments, len),
            _ => Head::NotACall,
        };
    }
    start
}

/// The name, if it comes first, and where the arguments start.
fn read_start(text: &str) -> Head {
    let mut rest = text[1..].trim_start();
    let mut name = None;
    loop {
        if rest.is_empty() {
            return Head::More;
        }
        let mut keys = serde_json::Deserializer::from_str(rest).into_iter::<String>();
        let key = match keys.next() {
            Some(Ok(key)) => key,
            Some(Err(e)) if e.is_eof() => return Head::More,
            _ => return Head::NotACall,
        };
        rest = rest[keys.byte_offset()..].trim_start();
        let Some(value) = rest.strip_prefix(':') else {
            return if rest.is_empty() {
                Head::More
            } else {
                Head::NotACall
            };
        };
        rest = value.trim_start();
        match key.as_str() {
            k if ARGUMENTS.contains(&k) => {
                return match name {
                    Some(name) if rest.starts_with('{') => {
                        Head::Streaming(name, text.len() - rest.len())
                    }
                    _ => Head::More, // wait for the whole object
                };
            }
            "name" | "type" | "id" | "function" => {
                let mut values = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
                match values.next() {
                    Some(Ok(Value::String(s))) if key == "name" || key == "function" => {
                        name = Some(s);
                    }
                    Some(Ok(_)) => {}
                    None => return Head::More,
                    Some(Err(e)) if e.is_eof() => return Head::More,
                    Some(Err(_)) => return Head::NotACall,
                }
                rest = rest[values.byte_offset()..].trim_start();
                match rest.strip_prefix(',') {
                    Some(r) => rest = r.trim_start(),
                    None if rest.is_empty() => return Head::More,
                    None => return Head::NotACall,
                }
            }
            _ => return Head::NotACall,
        }
    }
}

/// Reads one answer's text and tells its parts apart.
pub struct AnswerParser {
    how: Reading,
    state: State,
    /// Text not dealt with yet.
    buffer: String,
    /// What came before the call being read, spaces and marker, to give back
    /// if it is none.
    opened: String,
    /// Calls so far.
    calls: usize,
    /// Whether any text but spaces has gone out since the last call.
    said: bool,
    /// Drop the spaces before the next text: they only set it apart from a
    /// thought or a call.
    skip_spaces: bool,
}

impl AnswerParser {
    pub fn new(how: Reading) -> Self {
        Self {
            state: if how.inside {
                State::Thinking
            } else {
                State::Text
            },
            buffer: String::new(),
            opened: String::new(),
            calls: 0,
            said: false,
            skip_spaces: how.inside && how.separate,
            how,
        }
    }

    /// How many calls the answer has made.
    pub fn calls(&self) -> usize {
        self.calls
    }

    /// Reads more of the answer.
    pub fn push(&mut self, text: &str, out: &mut Vec<Part>) {
        self.buffer.push_str(text);
        while self.step(false, out) {}
    }

    /// The answer has ended: what was held back.
    pub fn finish(&mut self, out: &mut Vec<Part>) {
        while self.step(true, out) {}
    }

    /// Takes one step; false when there is nothing to do until more text
    /// comes. `end`: none will.
    fn step(&mut self, end: bool, out: &mut Vec<Part>) -> bool {
        if self.buffer.is_empty() {
            return false;
        }
        match self.state.clone() {
            State::Thinking => self.think(end, out),
            State::Text => self.text(end, out),
            State::Object { bare } => self.object(bare, end, out),
            State::Arguments { mut scan, inner } => {
                let (len, done) = scan.take(&self.buffer);
                let text = self.take(len);
                self.arguments(text, out);
                self.state = match (done, inner) {
                    (false, _) => State::Arguments { scan, inner },
                    (true, false) => State::Text,
                    // The object around them is one deep.
                    (true, true) => State::Rest(JsonScan {
                        depth: 1,
                        ..JsonScan::default()
                    }),
                };
                done
            }
            State::Rest(mut scan) => {
                let (len, done) = scan.take(&self.buffer);
                self.take(len);
                self.state = if done {
                    self.after_object()
                } else {
                    State::Rest(scan)
                };
                done
            }
            State::MistralStart => self.mistral_start(end, out),
            State::MistralList => {
                self.skip(&[' ', '\n', ',']);
                match self.buffer.chars().next() {
                    None => false,
                    Some('{') => {
                        self.state = State::Object { bare: false };
                        true
                    }
                    Some(c) => {
                        if c == ']' {
                            self.take(1);
                        }
                        self.state = State::Text;
                        true
                    }
                }
            }
            State::XmlStart => self.xml_start(end, out),
            State::XmlBody { name, count } => self.xml_body(&name, count, end, out),
            State::Gemma => self.gemma(end, out),
            State::Close(tag) => {
                self.skip(&[' ', '\n']);
                if self.buffer.starts_with(tag) {
                    self.take(tag.len());
                } else if !end && tag.starts_with(self.buffer.as_str()) {
                    return false;
                }
                self.state = State::Text;
                true
            }
        }
    }

    /// Removes the buffer's first `len` bytes.
    fn take(&mut self, len: usize) -> String {
        let rest = self.buffer.split_off(len);
        std::mem::replace(&mut self.buffer, rest)
    }

    /// Moves the buffer's first spaces to what a false call gives back.
    fn pass_spaces(&mut self) {
        let len = self.buffer.len() - self.buffer.trim_start_matches([' ', '\n']).len();
        let spaces = self.take(len);
        self.opened += &spaces;
    }

    /// Removes these characters from the buffer's start.
    fn skip(&mut self, chars: &[char]) {
        let len = self.buffer.len() - self.buffer.trim_start_matches(chars).len();
        self.take(len);
    }

    /// The first of `markers` in the buffer: where, and which. None and how
    /// much of the buffer's end may yet become one.
    fn find(&self, markers: &[&'static str]) -> Result<(usize, &'static str), usize> {
        markers
            .iter()
            .filter_map(|m| self.buffer.find(m).map(|at| (at, *m)))
            .min_by_key(|f| f.0)
            .ok_or_else(|| {
                let partial = markers
                    .iter()
                    .map(|m| super::text::partial(&self.buffer, m));
                partial.max().unwrap_or(0)
            })
    }

    fn think(&mut self, end: bool, out: &mut Vec<Part>) -> bool {
        let Some(t) = self.how.thinking else {
            self.state = State::Text;
            return true;
        };
        if self.how.separate && self.skip_spaces {
            // Gemma names its channel first; then a line break.
            if t.open == "<|channel>" {
                if self.buffer.starts_with("thought\n") {
                    self.take("thought\n".len());
                } else if !end && "thought\n".starts_with(self.buffer.as_str()) {
                    return false;
                }
            }
            self.skip(&['\n', ' ']);
            if self.buffer.is_empty() {
                return false;
            }
            self.skip_spaces = false;
        }
        match self.find(&[t.close]) {
            Ok((at, close)) => {
                let thought = self.take(at);
                self.take(close.len());
                if self.how.separate {
                    push_reasoning(out, thought.trim_end());
                } else {
                    // A special marker is left out, as other special tokens are.
                    let close = if t.special { "" } else { close };
                    self.say(thought + close, out);
                }
                self.skip_spaces = self.how.separate;
                self.state = State::Text;
                true
            }
            Err(held) => {
                let keep = if end {
                    0
                } else if self.how.separate {
                    // Spaces may be the thought's last.
                    held + spaces_before(&self.buffer, held)
                } else {
                    held
                };
                let text = self.take(self.buffer.len() - keep);
                if self.how.separate {
                    push_reasoning(out, &text);
                } else {
                    self.say(text, out);
                }
                false
            }
        }
    }

    fn say(&mut self, text: String, out: &mut Vec<Part>) {
        self.said |= !text.trim().is_empty();
        if !text.is_empty() {
            out.push(Part::Text(text));
        }
    }

    fn text(&mut self, end: bool, out: &mut Vec<Part>) -> bool {
        if self.skip_spaces {
            self.skip(&[' ', '\n']);
            if self.buffer.is_empty() {
                return false;
            }
            self.skip_spaces = false;
        }
        // Llama answers with the call itself.
        if self.how.format == Some(ToolFormat::Llama) && !self.said {
            // Several calls come with `; ` between them.
            let start = self.buffer.trim_start_matches([' ', '\n', ';']);
            if start.starts_with('{') {
                let spaces = self.buffer.len() - start.len();
                self.opened = self.take(spaces);
                self.state = State::Object { bare: true };
                return true;
            }
            if start.is_empty() && !end {
                return false;
            }
        }
        let mut markers: Vec<&'static str> = Vec::new();
        markers.extend(self.how.format.iter().flat_map(|f| f.markers()));
        markers.extend(self.how.thinking.map(|t| t.open));
        match self.find(&markers) {
            Ok((at, marker)) => {
                let before = self.take(at);
                self.take(marker.len());
                if self.how.thinking.is_some_and(|t| t.open == marker) {
                    let special = self.how.thinking.is_some_and(|t| t.special);
                    let shown = if self.how.separate || special {
                        ""
                    } else {
                        marker
                    };
                    if self.how.separate {
                        self.say(before.trim_end().to_string(), out);
                    } else {
                        self.say(before + shown, out);
                    }
                    self.skip_spaces = self.how.separate;
                    self.state = State::Thinking;
                    return true;
                }
                // The spaces before a call only set it apart.
                let words = before.trim_end().len();
                self.opened = before[words..].to_string() + marker;
                self.say(before[..words].to_string(), out);
                self.state = match self.how.format {
                    Some(ToolFormat::Mistral) => State::MistralStart,
                    Some(ToolFormat::QwenXml) => {
                        if marker == "<function=" {
                            // It is read again, with the name.
                            self.buffer.insert_str(0, marker);
                            self.opened.truncate(self.opened.len() - marker.len());
                        }
                        State::XmlStart
                    }
                    Some(ToolFormat::Gemma) => State::Gemma,
                    _ => State::Object { bare: false },
                };
                true
            }
            Err(held) => {
                let mut keep = if end { 0 } else { held };
                if !end && self.how.format.is_some() {
                    keep += spaces_before(&self.buffer, keep);
                }
                let text = self.take(self.buffer.len() - keep);
                self.say(text, out);
                false
            }
        }
    }

    /// What was read as a call is none: it is text after all.
    fn give_back(&mut self, len: usize, out: &mut Vec<Part>) -> bool {
        let text = std::mem::take(&mut self.opened) + &self.take(len);
        self.say(text, out);
        self.state = State::Text;
        true
    }

    /// Begins a call, unless the client asked for one only.
    fn begin(&mut self, name: String, out: &mut Vec<Part>) {
        self.calls += 1;
        self.opened.clear();
        self.said = false;
        self.skip_spaces = true;
        if self.wanted() {
            out.push(Part::Call {
                index: self.calls - 1,
                name,
            });
        }
    }

    fn wanted(&self) -> bool {
        self.how.parallel || self.calls == 1
    }

    fn arguments(&mut self, text: String, out: &mut Vec<Part>) {
        if self.wanted() && !text.is_empty() {
            out.push(Part::Arguments {
                index: self.calls - 1,
                text,
            });
        }
    }

    fn knows(&self, name: &str) -> bool {
        self.how.tools.iter().any(|t| t["function"]["name"] == name)
    }

    fn object(&mut self, bare: bool, end: bool, out: &mut Vec<Part>) -> bool {
        self.pass_spaces();
        if self.buffer.is_empty() {
            return false;
        }
        if !self.buffer.starts_with('{') {
            return self.give_back(0, out);
        }
        // Without a marker, JSON may be the answer itself: only a known
        // tool's name makes it a call.
        match read_head(&self.buffer) {
            Head::Streaming(name, at) if !bare || self.knows(&name) => {
                self.take(at);
                self.begin(name, out);
                self.state = State::Arguments {
                    scan: JsonScan::default(),
                    inner: true,
                };
                true
            }
            Head::Whole(name, arguments, len) if !bare || self.knows(&name) => {
                self.take(len);
                self.begin(name, out);
                self.arguments(object_text(&arguments), out);
                self.state = self.after_object();
                true
            }
            Head::More if !end => false,
            _ => {
                let len = self.buffer.len();
                if end {
                    return self.give_back(len, out);
                }
                // One character is enough to leave the call's start.
                self.give_back(1, out)
            }
        }
    }

    /// What follows a call's object.
    fn after_object(&self) -> State {
        match self.how.format {
            Some(ToolFormat::Hermes) => State::Close("</tool_call>"),
            Some(ToolFormat::Mistral) => State::MistralList,
            _ => State::Text,
        }
    }

    fn mistral_start(&mut self, end: bool, out: &mut Vec<Part>) -> bool {
        self.pass_spaces();
        match self.buffer.chars().next() {
            None => return false,
            Some('[') => {
                self.take(1);
                self.state = State::MistralList;
                return true;
            }
            Some('{') => {
                self.state = State::Object { bare: false };
                return true;
            }
            _ => {}
        }
        // `name[ARGS]{…}`, with `[CALL_ID]…` between them in some versions.
        match self.buffer.find('{') {
            Some(at) => {
                let head = self.buffer[..at].trim_end();
                let head = head.strip_suffix("[ARGS]").unwrap_or(head);
                let name = head.split("[CALL_ID]").next().unwrap_or("").trim();
                if name.is_empty() || name.contains(char::is_whitespace) {
                    return self.give_back(at, out);
                }
                let name = name.to_string();
                self.take(at);
                self.begin(name, out);
                self.state = State::Arguments {
                    scan: JsonScan::default(),
                    inner: false,
                };
                true
            }
            None if end => {
                let len = self.buffer.len();
                self.give_back(len, out)
            }
            None => false,
        }
    }

    fn xml_start(&mut self, end: bool, out: &mut Vec<Part>) -> bool {
        const OPEN: &str = "<function=";
        self.pass_spaces();
        if let Some(rest) = self.buffer.strip_prefix(OPEN) {
            if let Some(at) = rest.find('>') {
                let name = rest[..at].trim().trim_matches('"').to_string();
                self.take(OPEN.len() + at + 1);
                self.begin(name.clone(), out);
                self.arguments("{".into(), out);
                self.state = State::XmlBody { name, count: 0 };
                return true;
            }
        } else if self.buffer.starts_with('{') {
            // A model may fall back to Qwen3's JSON.
            self.state = State::Object { bare: false };
            return true;
        } else if !OPEN.starts_with(self.buffer.as_str()) {
            return self.give_back(0, out);
        }
        if end {
            let len = self.buffer.len();
            return self.give_back(len, out);
        }
        false
    }

    fn xml_body(&mut self, name: &str, count: usize, end: bool, out: &mut Vec<Part>) -> bool {
        const PARAMETER: &str = "<parameter=";
        const CLOSE: &str = "</parameter>";
        const DONE: &str = "</function>";
        self.skip(&[' ', '\n']);
        if self.buffer.starts_with(DONE) {
            self.take(DONE.len());
            self.arguments("}".into(), out);
            self.state = State::Close("</tool_call>");
            return true;
        }
        let Some(rest) = self.buffer.strip_prefix(PARAMETER) else {
            let partial = |tag: &str| tag.starts_with(self.buffer.as_str());
            if !end && (partial(PARAMETER) || partial(DONE)) {
                return false;
            }
            // Neither a parameter nor the end: close the call here.
            self.arguments("}".into(), out);
            self.state = State::Close("</tool_call>");
            return true;
        };
        // A value ends at its closing tag; at the function's if it has none.
        let found = match (rest.find(CLOSE), rest.find(DONE)) {
            (Some(c), Some(d)) if d < c => Some((d, 0)),
            (Some(c), _) => Some((c, CLOSE.len())),
            (None, Some(d)) => Some((d, 0)),
            (None, None) => None,
        };
        let key_end = rest.find('>');
        let (Some(key_end), Some((value_end, tag))) = (key_end, found) else {
            return false; // cut short: the arguments stay open, as the text did
        };
        let key = rest[..key_end].trim().trim_matches('"').to_string();
        let value = rest.get(key_end + 1..value_end).unwrap_or("");
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let value = typed(value, self.schema(name, &key));
        let comma = if count > 0 { ", " } else { "" };
        let text = format!(
            "{comma}{}: {}",
            python::dumps(&key.into(), None, false),
            python::dumps(&value, None, false)
        );
        self.take(PARAMETER.len() + value_end + tag);
        self.arguments(text, out);
        self.state = State::XmlBody {
            name: name.to_string(),
            count: count + 1,
        };
        true
    }

    /// The schema of one parameter of one tool, or null.
    fn schema(&self, tool: &str, key: &str) -> &Value {
        const NONE: &Value = &Value::Null;
        self.how
            .tools
            .iter()
            .find(|t| t["function"]["name"] == tool)
            .map_or(NONE, |t| &t["function"]["parameters"]["properties"][key])
    }

    fn gemma(&mut self, end: bool, out: &mut Vec<Part>) -> bool {
        const CLOSE: &str = "<tool_call|>";
        let (len, tag) = match self.buffer.find(CLOSE) {
            Some(at) => (at, CLOSE.len()),
            None if end => (self.buffer.len(), 0),
            None => return false,
        };
        let body = self.buffer[..len].trim();
        let call = body.strip_prefix("call:").unwrap_or(body);
        let read = call
            .find('{')
            .and_then(|at| Some((call[..at].trim().to_string(), gemma_object(&call[at..])?)));
        match read {
            Some((name, arguments)) if !name.is_empty() => {
                self.take(len + tag);
                self.begin(name, out);
                self.arguments(object_text(&arguments), out);
                self.state = State::Text;
                true
            }
            _ => self.give_back(len + tag, out),
        }
    }
}

fn push_reasoning(out: &mut Vec<Part>, text: &str) {
    if !text.is_empty() {
        out.push(Part::Reasoning(text.to_string()));
    }
}

/// How many bytes of spaces stand right before `text`'s last `held` bytes.
fn spaces_before(text: &str, held: usize) -> usize {
    let text = &text[..text.len() - held];
    text.len() - text.trim_end().len()
}

/// A call's arguments as text: an object, `{}` for anything else.
fn object_text(v: &Value) -> String {
    match v {
        Value::Object(_) => python::dumps(v, None, false),
        _ => "{}".into(),
    }
}

/// Whether a schema allows `kind`, and whether it says anything of types.
fn allows(schema: &Value, kind: &str) -> bool {
    let is = |t: &Value| t == kind;
    is(&schema["type"])
        || schema["type"].as_array().is_some_and(|a| a.iter().any(is))
        || ["anyOf", "oneOf"].iter().any(|k| {
            schema[*k]
                .as_array()
                .is_some_and(|a| a.iter().any(|s| allows(s, kind)))
        })
}

/// A parameter's text as the type its schema asks for; a string when it
/// does not read as that type, or the schema names none.
fn typed(text: &str, schema: &Value) -> Value {
    let string = || Value::String(text.to_string());
    let kinds = ["integer", "number", "boolean", "array", "object", "null"];
    if !kinds.iter().any(|k| allows(schema, k)) {
        return string();
    }
    let trimmed = text.trim();
    let value = match trimmed {
        // Qwen's template writes values as Python does.
        "True" => Value::Bool(true),
        "False" => Value::Bool(false),
        "None" => Value::Null,
        _ => match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => return string(),
        },
    };
    let fits = match &value {
        Value::Null => allows(schema, "null"),
        Value::Bool(_) => allows(schema, "boolean"),
        Value::Number(_) => allows(schema, "integer") || allows(schema, "number"),
        Value::Array(_) => allows(schema, "array"),
        Value::Object(_) => allows(schema, "object"),
        Value::String(_) => false, // a quoted text for another type
    };
    // The text itself only where a string is allowed too: a client is better
    // served by a wrong type it can see than by a hidden one.
    if fits || !allows(schema, "string") {
        value
    } else {
        string()
    }
}

/// Gemma's marker around a string.
const QUOTE: &str = "<|\"|>";

/// Gemma's `{key:value,…}`; None when it does not read as one.
fn gemma_object(text: &str) -> Option<Value> {
    let mut at = text;
    let v = gemma_value(&mut at, 0)?;
    (at.trim().is_empty() && v.is_object()).then_some(v)
}

fn gemma_value(at: &mut &str, depth: usize) -> Option<Value> {
    if depth > 64 {
        return None;
    }
    *at = at.trim_start();
    if let Some(rest) = at.strip_prefix(QUOTE) {
        let end = rest.find(QUOTE)?;
        *at = &rest[end + QUOTE.len()..];
        return Some(rest[..end].into());
    }
    if at.starts_with('"') {
        let mut strings = serde_json::Deserializer::from_str(at).into_iter::<String>();
        let s = strings.next()?.ok()?;
        *at = &at[strings.byte_offset()..];
        return Some(s.into());
    }
    if let Some(rest) = at.strip_prefix('[') {
        *at = rest.trim_start();
        let mut items = Vec::new();
        loop {
            if let Some(rest) = at.strip_prefix(']') {
                *at = rest;
                return Some(items.into());
            }
            items.push(gemma_value(at, depth + 1)?);
            comma(at, ']')?;
        }
    }
    if let Some(rest) = at.strip_prefix('{') {
        *at = rest.trim_start();
        let mut map = Map::new();
        loop {
            if let Some(rest) = at.strip_prefix('}') {
                *at = rest;
                return Some(map.into());
            }
            let key = if at.starts_with(QUOTE) || at.starts_with('"') {
                gemma_value(at, depth + 1)?.as_str()?.to_string()
            } else {
                let end = at.find(':')?;
                let key = at[..end].trim().to_string();
                *at = &at[end..];
                key
            };
            *at = at.trim_start().strip_prefix(':')?;
            map.insert(key, gemma_value(at, depth + 1)?);
            comma(at, '}')?;
        }
    }
    // A number, true, false or null; anything else is a string without its marks.
    let end = at.find([',', '}', ']']).unwrap_or(at.len());
    let word = at[..end].trim();
    let value = match word {
        "" => return None,
        "None" => Value::Null,
        "True" => true.into(),
        "False" => false.into(),
        _ => serde_json::from_str(word).unwrap_or_else(|_| word.into()),
    };
    *at = &at[end..];
    Some(value)
}

/// After an item: a comma, or `close` still to come.
fn comma(at: &mut &str, close: char) -> Option<()> {
    *at = at.trim_start();
    if let Some(rest) = at.strip_prefix(',') {
        *at = rest.trim_start();
        return Some(());
    }
    at.starts_with(close).then_some(())
}

/// Chats with tools for a model whose template knows none: the tools go
/// into the first message, calls and results are written into the text, in
/// Hermes' form.
pub fn plain_messages(messages: &[Message], tools: &[Value]) -> Vec<Message> {
    let mut out: Vec<Message> = Vec::with_capacity(messages.len());
    for m in messages {
        let answer = m.role == "tool";
        let role = if answer { "user" } else { m.role.as_str() };
        let mut content = if answer {
            format!("<tool_response>\n{}\n</tool_response>", m.content)
        } else {
            m.content.clone()
        };
        for call in &m.tool_calls {
            let f = &call["function"];
            let call = serde_json::json!({"name": f["name"], "arguments": f["arguments"]});
            if !content.is_empty() {
                content.push('\n');
            }
            content += &format!(
                "<tool_call>\n{}\n</tool_call>",
                python::dumps(&call, None, false)
            );
        }
        // Results follow one another, or a user's words follow a result:
        // one message, since templates want the roles to take turns.
        match out.last_mut() {
            Some(last) if last.role == "user" && role == "user" => {
                last.content += "\n";
                last.content += &content;
            }
            _ => out.push(Message::text(role, content)),
        }
    }
    if tools.is_empty() {
        return out;
    }
    let mut about = String::from(
        "You can call functions to help with the request. These are their signatures:\n<tools>\n",
    );
    for t in tools {
        about += &python::dumps(&t["function"], None, false);
        about.push('\n');
    }
    about += "</tools>\n\nTo call a function, reply with a JSON object with its name and arguments \
              inside <tool_call></tool_call> tags, and nothing after it:\n<tool_call>\n\
              {\"name\": \"<function name>\", \"arguments\": {<its arguments>}}\n</tool_call>\n\
              The result then comes inside <tool_response></tool_response> tags. Call a function \
              only when it helps; otherwise answer directly.\n\n";
    match out.first_mut() {
        Some(first) if first.role != "assistant" => first.content.insert_str(0, &about),
        _ => out.insert(0, Message::text("user", about.trim_end())),
    }
    out
}

/// Ids of nine letters and digits, which Mistral's templates insist on: an
/// id of any other form always becomes the same one.
pub fn nine_character_ids(messages: &mut [Message]) {
    let fix = |id: &str| -> String {
        if id.len() == 9 && id.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return id.to_string();
        }
        // FNV-1a.
        let hash = id.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        call_id(hash, 9)
    };
    for m in messages {
        for call in &mut m.tool_calls {
            let id = fix(call["id"].as_str().unwrap_or_default());
            call["id"] = id.into();
        }
        if let Some(id) = &mut m.tool_call_id {
            *id = fix(id);
        }
    }
}

/// `len` letters and digits made from `seed`.
pub fn call_id(seed: u64, len: usize) -> String {
    const LETTERS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    let mut rng = attunellm_core::Rng::new(seed);
    (0..len)
        .map(|_| char::from(LETTERS[(rng.next_u64() % LETTERS.len() as u64) as usize]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> Arc<Vec<Value>> {
        let tool = |name: &str, properties: Value| {
            json!({"type": "function", "function": {"name": name,
                "parameters": {"type": "object", "properties": properties}}})
        };
        Arc::new(vec![
            tool(
                "get_weather",
                json!({"city": {"type": "string"}, "days": {"type": "integer"},
                    "scale": {"type": ["number", "null"]}, "now": {"type": "boolean"},
                    "near": {"anyOf": [{"type": "array"}, {"type": "string"}]},
                    "at": {"type": "object"}}),
            ),
            tool("now", json!({})),
        ])
    }

    fn reading(format: Option<ToolFormat>) -> Reading {
        Reading {
            format,
            tools: tools(),
            parallel: true,
            thinking: None,
            separate: false,
            inside: false,
        }
    }

    /// An answer put together again: its text, its thinking, its calls.
    type Whole = (String, String, Vec<(String, String)>);

    fn read_in(how: &Reading, answer: &str, size: usize) -> Whole {
        let mut p = AnswerParser::new(how.clone());
        let mut parts = Vec::new();
        let chars: Vec<char> = answer.chars().collect();
        for piece in chars.chunks(size) {
            p.push(&piece.iter().collect::<String>(), &mut parts);
        }
        p.finish(&mut parts);
        let mut whole = Whole::default();
        for part in parts {
            match part {
                Part::Text(t) => whole.0 += &t,
                Part::Reasoning(t) => whole.1 += &t,
                Part::Call { index, name } => {
                    assert_eq!(index, whole.2.len());
                    whole.2.push((name, String::new()));
                }
                Part::Arguments { index, text } => whole.2[index].1 += &text,
            }
        }
        whole
    }

    /// The same however the text is cut.
    fn read(how: &Reading, answer: &str) -> Whole {
        let whole = read_in(how, answer, usize::MAX);
        for size in [1, 2, 3, 5, 7, 11, 17] {
            assert_eq!(read_in(how, answer, size), whole, "pieces of {size}");
        }
        whole
    }

    fn check(format: ToolFormat, answer: &str, text: &str, calls: &[(&str, Value)]) {
        let whole = read(&reading(Some(format)), answer);
        assert_eq!(whole.0, text, "{answer}");
        let got: Vec<(&str, Value)> = whole
            .2
            .iter()
            .map(|(n, a)| (n.as_str(), serde_json::from_str(a).expect(a)))
            .collect();
        assert_eq!(got, calls, "{answer}");
    }

    #[test]
    fn a_level_becomes_one_the_template_has() {
        let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat_tools");
        let read = |name: &str| std::fs::read_to_string(format!("{folder}/{name}.jinja")).unwrap();
        let of = |source: &str| LEVELS.map(|l| known_level(source, l));
        let (qwen38, qwen4) = (read("qwen38"), read("qwen4"));
        assert_eq!(
            of(&qwen38),
            ["low", "low", "medium", "xhigh", "xhigh", "xhigh"]
        );
        assert_eq!(of(&qwen4), ["low", "low", "high", "high", "xhigh", "xhigh"]);
        assert_eq!(known_level(&qwen4, "off"), "off");
        // One that only has a default of its own (gpt-oss's) takes any.
        let free = r#"{% set effort = reasoning_effort | default("medium") %}{{ effort }}"#;
        assert_eq!(of(free), LEVELS);
    }

    #[test]
    fn hermes_calls_are_read() {
        use ToolFormat::Hermes;
        let paris = json!({"city": "Paris"});
        for (answer, text) in [
            (
                "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
                "",
            ),
            (
                "I look.\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>",
                "I look.",
            ),
            // Arguments first, as a text, or under Llama's name; the closing tag missing.
            (
                "<tool_call>{\"arguments\": {\"city\": \"Paris\"}, \"name\": \"get_weather\"}</tool_call>",
                "",
            ),
            (
                "<tool_call>{\"name\": \"get_weather\", \"arguments\": \"{\\\"city\\\": \\\"Paris\\\"}\"}</tool_call>",
                "",
            ),
            (
                "<tool_call>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}",
                "",
            ),
            (
                "<tool_call>{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}}</tool_call>",
                "",
            ),
        ] {
            check(Hermes, answer, text, &[("get_weather", paris.clone())]);
        }
        // Several calls, one without arguments, text after them; braces and
        // markers inside a string end nothing.
        check(
            Hermes,
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"}] \\\" </tool_call>é\", \"at\": {\"x\": [1, {}]}}}\n</tool_call>\n\
             <tool_call>\n{\"name\": \"now\"}\n</tool_call>\nThat is  all.",
            "That is  all.",
            &[
                (
                    "get_weather",
                    json!({"city": "}] \" </tool_call>é", "at": {"x": [1, {}]}}),
                ),
                ("now", json!({})),
            ],
        );
    }

    #[test]
    fn what_is_no_call_stays_text() {
        for (format, answer) in [
            (
                ToolFormat::Hermes,
                "A < b, a <tool b and {\"name\": 1} \n\n",
            ),
            (ToolFormat::Hermes, "<tool_call>not json</tool_call> x"),
            (
                ToolFormat::Hermes,
                "<tool_call>{\"city\": \"Paris\"}</tool_call>",
            ),
            (ToolFormat::Hermes, "<tool_call>{\"name\""),
            (ToolFormat::QwenXml, "a  <tool_call> \n hm"),
            (ToolFormat::QwenXml, "see <function=now"),
            (ToolFormat::Mistral, "[TOOL_CALLS]no call here"),
            (
                ToolFormat::Llama,
                "{\"city\": \"Paris\", \"days\": [1]} {\"name\": 2}",
            ),
            (
                ToolFormat::Llama,
                "{\"name\": \"Paris\", \"parameters\": {\"a\": 1}}",
            ),
            (
                ToolFormat::Llama,
                "It is {\"name\": \"now\", \"parameters\": {}}",
            ),
            (ToolFormat::Gemma, "<|tool_call>call:now{x:<tool_call|> y"),
        ] {
            let whole = read(&reading(Some(format)), answer);
            assert_eq!((whole.0.as_str(), whole.2.len()), (answer, 0));
        }
    }

    #[test]
    fn json_arguments_stream_as_they_are_written() {
        let mut p = AnswerParser::new(reading(Some(ToolFormat::Hermes)));
        let mut parts = Vec::new();
        p.push(
            "Hi <tool_call>\n{\"name\": \"now\", \"arguments\": {\"a\"",
            &mut parts,
        );
        assert_eq!(
            parts,
            [
                Part::Text("Hi".into()),
                Part::Call {
                    index: 0,
                    name: "now".into()
                },
                Part::Arguments {
                    index: 0,
                    text: "{\"a\"".into()
                },
            ]
        );
        parts.clear();
        p.push(": 1}}", &mut parts);
        assert_eq!(
            parts,
            [Part::Arguments {
                index: 0,
                text: ": 1}".into()
            }]
        );
    }

    #[test]
    fn qwens_xml_calls_take_their_types_from_the_schema() {
        check(
            ToolFormat::QwenXml,
            "Sure.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNew\n\"York\"\n</parameter>\n\
             <parameter=days>\n3\n</parameter>\n<parameter=scale>\nnull\n</parameter>\n<parameter=now>\nTrue\n</parameter>\n\
             <parameter=near>\n[\"a\"]\n</parameter>\n<parameter=at>\n{\"x\": 1.5}\n</parameter>\n<parameter=other>\n7\n</parameter>\n\
             </function>\n</tool_call>\n<tool_call>\n<function=now>\n</function>\n</tool_call>",
            "Sure.",
            &[
                (
                    "get_weather",
                    json!({"city": "New\n\"York\"", "days": 3, "scale": null, "now": true,
                        "near": ["a"], "at": {"x": 1.5}, "other": "7"}),
                ),
                ("now", json!({})),
            ],
        );
        // Tags left out: the outer one, a parameter's end; a number that is none.
        check(
            ToolFormat::QwenXml,
            "<function=get_weather><parameter=days>soon</parameter><parameter=city>Rome</function></tool_call>",
            "",
            &[("get_weather", json!({"days": "soon", "city": "Rome"}))],
        );
    }

    #[test]
    fn mistrals_two_forms_are_read() {
        let calls = [
            ("get_weather", json!({"city": "Paris"})),
            ("now", json!({})),
        ];
        for answer in [
            "[TOOL_CALLS] [{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}, {\"name\": \"now\", \"arguments\": {}}]",
            "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]now[ARGS]{}",
            "[TOOL_CALLS]get_weather[CALL_ID]abcdef123[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]now{}",
        ] {
            check(ToolFormat::Mistral, answer, "", &calls);
        }
        let id = reading(Some(ToolFormat::Mistral)).call_id(5);
        assert!(id.len() == 9 && id.bytes().all(|b| b.is_ascii_alphanumeric()));
    }

    #[test]
    fn llamas_bare_calls_are_read() {
        let call = ("get_weather", json!({"city": "Paris"}));
        let text = "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}";
        check(ToolFormat::Llama, text, "", std::slice::from_ref(&call));
        let tagged = format!("<|python_tag|>{text}; {text}");
        check(ToolFormat::Llama, &tagged, "", &[call.clone(), call]);
    }

    #[test]
    fn gemmas_calls_are_read() {
        check(
            ToolFormat::Gemma,
            "<|tool_call>call:get_weather{at:{x:[1,-2.5],<|\"|>k<|\"|>:null},city:<|\"|>Paris, {the} \"city\"<|\"|>,days:2,now:true}<tool_call|>\
             <|tool_call>call:now{}<tool_call|>",
            "",
            &[
                (
                    "get_weather",
                    json!({"at": {"x": [1, -2.5], "k": null}, "city": "Paris, {the} \"city\"", "days": 2, "now": true}),
                ),
                ("now", json!({})),
            ],
        );
    }

    #[test]
    fn thinking_is_told_apart_and_its_markers_open_no_call() {
        let source = "tools <think> </think> <tool_call>";
        let mut how = reading(ToolFormat::of_template(source));
        how.thinking = Thinking::of_template(source);
        let call = "<tool_call>{\"name\": \"now\", \"arguments\": {}}</tool_call>";
        let answer = format!("<think>\nI could write {call}.\n</think>\n\n{call}");
        let one = vec![("now".to_string(), "{}".to_string())];
        let together = read(&how, &answer);
        assert_eq!(
            together.0,
            format!("<think>\nI could write {call}.\n</think>")
        );
        assert_eq!(together.2, one);
        how.separate = true;
        let apart = read(&how, &answer);
        assert_eq!(
            apart,
            (String::new(), format!("I could write {call}."), one)
        );
        // The template opened the thought.
        assert!(
            how.thinking
                .unwrap()
                .is_open("<|im_start|>assistant\n<think>\n")
        );
        assert!(!how.thinking.unwrap().is_open("a <think> b"));
        how.inside = true;
        let answer = read(&how, "so it is\n</think>\n\nYes, it is.\n");
        assert_eq!(answer.1, "so it is");
        assert_eq!(answer.0, "Yes, it is.\n");
        // Cut short inside the thought.
        assert_eq!(read(&how, "so it").1, "so it");
    }

    #[test]
    fn gemmas_thinking_loses_its_channel_name() {
        let mut how = reading(None);
        how.thinking = Thinking::of_template("<|channel> <channel|>");
        how.separate = true;
        let whole = read(&how, "<|channel>thought\nHm.\n<channel|>Yes.");
        assert_eq!((whole.0.as_str(), whole.1.as_str()), ("Yes.", "Hm."));
        let none = read(&how, "<|channel>thought\n<channel|>Yes.");
        assert_eq!((none.0.as_str(), none.1.as_str()), ("Yes.", ""));
    }

    #[test]
    fn only_the_first_call_counts_when_the_client_wants_one() {
        let mut how = reading(Some(ToolFormat::Hermes));
        how.parallel = false;
        let call = "<tool_call>{\"name\": \"now\", \"arguments\": {\"a\": 1}}</tool_call>";
        let whole = read(&how, &format!("{call}{call}"));
        assert_eq!(whole.2, [("now".to_string(), "{\"a\": 1}".to_string())]);
    }

    #[test]
    fn a_call_cut_short_gives_what_there_is() {
        let how = reading(Some(ToolFormat::Hermes));
        let whole = read(
            &how,
            "<tool_call>{\"name\": \"now\", \"arguments\": {\"a\": \"b",
        );
        assert_eq!(whole.2, [("now".to_string(), "{\"a\": \"b".to_string())]);
    }

    #[test]
    fn chats_for_a_template_without_tools_take_turns() {
        let call = json!({"id": "1", "type": "function",
            "function": {"name": "now", "arguments": {"a": 1}}});
        let mut messages = vec![
            Message::text("user", "What time is it?"),
            Message::text("assistant", ""),
            Message::text("tool", "12:00"),
            Message::text("user", "Thanks"),
        ];
        messages[1].tool_calls = vec![call];
        let plain = plain_messages(&messages, &tools());
        let roles: Vec<&str> = plain.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant", "user"]);
        assert!(plain[0].content.contains("\"name\": \"get_weather\""));
        assert!(plain[0].content.ends_with("What time is it?"));
        assert_eq!(
            plain[1].content,
            "<tool_call>\n{\"name\": \"now\", \"arguments\": {\"a\": 1}}\n</tool_call>"
        );
        assert_eq!(
            plain[2].content,
            "<tool_response>\n12:00\n</tool_response>\nThanks"
        );
    }

    #[test]
    fn ids_of_other_servers_become_mistrals() {
        let mut messages = vec![Message::text("assistant", ""), Message::text("tool", "x")];
        messages[0].tool_calls = vec![json!({"id": "call_123", "function": {"name": "now"}})];
        messages[1].tool_call_id = Some("call_123".into());
        nine_character_ids(&mut messages);
        let id = messages[1].tool_call_id.clone().unwrap();
        assert_eq!(id.len(), 9);
        assert_eq!(messages[0].tool_calls[0]["id"], *id);
        nine_character_ids(&mut messages);
        assert_eq!(messages[1].tool_call_id, Some(id));
    }
}
