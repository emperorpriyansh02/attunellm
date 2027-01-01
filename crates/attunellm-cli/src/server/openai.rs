//! The OpenAI API's request bodies, checked and turned into what the engine
//! needs. Fields the engine cannot honour are refused with a clear message
//! rather than ignored: a client that asks for `n: 3` and gets one answer
//! has been misled.
//!
//! Extensions that vLLM and SGLang also accept: `top_k`, `min_p`,
//! `ignore_eos`, `repetition_penalty`, `stop_token_ids`,
//! `skip_special_tokens`.

use std::collections::HashMap;
use std::sync::Arc;

use attunellm_core::thought::ThoughtLimit;
use attunellm_grammar::{Form, Tag};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::Written;
use super::chat::Message;
use crate::sight::{Link, Medium, mark, unmarked};

/// A request the server refuses, with OpenAI's error type.
#[derive(Clone, Debug, PartialEq)]
pub struct BadRequest(pub String);

/// Which endpoint a request came through: it decides how some fields read
/// and the response's shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Completion,
    Chat,
}

/// The most log-probabilities per token, as vLLM's default (OpenAI's chat
/// endpoint also stops at 20).
pub const MAX_LOGPROBS: usize = 20;

/// The most answers per prompt, as OpenAI's limit.
pub const MAX_N: usize = 128;

/// A completion's `prompt`: text or token ids, one or several.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Prompts {
    Text(String),
    Texts(Vec<String>),
    Ids(Vec<u32>),
    IdLists(Vec<Vec<u32>>),
}

/// One prompt, as text or as token ids.
#[derive(Clone, Debug, PartialEq)]
pub enum Prompt {
    Text(String),
    Ids(Vec<u32>),
    /// A chat's, which holds the special tokens its template wrote: none are
    /// added to it.
    Chat(Written),
}

/// `stop` can be one string or a list.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
pub struct StreamOptions {
    pub include_usage: Option<bool>,
    /// vLLM's and SGLang's: usage in every chunk.
    pub continuous_usage_stats: Option<bool>,
}

/// What both endpoints share.
#[derive(Clone, Debug, Deserialize)]
pub struct Common {
    pub model: Option<String>,
    pub max_tokens: Option<usize>,
    /// The chat endpoint's newer name for `max_tokens`.
    pub max_completion_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i64>,
    pub min_p: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Option<OneOrMany>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub ignore_eos: bool,
    pub repetition_penalty: Option<f32>,
    pub stop_token_ids: Option<Vec<u32>>,
    pub n: Option<usize>,
    pub logprobs: Option<Value>,
    pub top_logprobs: Option<Value>,
    pub echo: Option<bool>,
    pub best_of: Option<usize>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub logit_bias: Option<Value>,
    pub suffix: Option<String>,
    pub tools: Option<Value>,
    pub response_format: Option<Value>,
    pub skip_special_tokens: Option<bool>,
    /// vLLM's; SGLang calls it `min_new_tokens`.
    #[serde(alias = "min_new_tokens")]
    pub min_tokens: Option<usize>,
    pub include_stop_str_in_output: Option<bool>,
    /// vLLM's: keep the prompt's last tokens, this many; -1: as many as fit.
    pub truncate_prompt_tokens: Option<i64>,
    /// Every other field, so that none is ignored unseen.
    #[serde(flatten)]
    pub other: HashMap<String, Value>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CompletionBody {
    pub prompt: Prompts,
    #[serde(flatten)]
    pub common: Common,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ChatBody {
    pub messages: Vec<ChatMessage>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    /// Values for the model's chat template, such as `enable_thinking`.
    pub chat_template_kwargs: Option<Map<String, Value>>,
    /// SGLang's: the model's thinking apart from its answer.
    pub separate_reasoning: Option<bool>,
    /// `none` turns a thinking model's thoughts off; the others limit them,
    /// unless the model's template says itself what they mean.
    pub reasoning_effort: Option<String>,
    /// The most tokens the model may think (Qwen's name; vLLM calls it
    /// `thinking_token_budget`); 0: none.
    #[serde(alias = "thinking_token_budget")]
    pub thinking_budget: Option<usize>,
    /// `auto`: a chat longer than the context loses its oldest messages.
    pub truncation: Option<String>,
    #[serde(flatten)]
    pub common: Common,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Content>,
    pub tool_calls: Option<Vec<Value>>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
    #[serde(alias = "reasoning")]
    pub reasoning_content: Option<String>,
}

/// Whether the model may, must or must not call a tool.
#[derive(Clone, Debug, PartialEq)]
pub enum ToolChoice {
    None,
    Auto,
    Required,
    /// This one, by its name.
    Named(String),
}

/// The tools of a request, checked.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolUse {
    /// As the client wrote them; each has a function with a name.
    pub tools: Vec<Value>,
    pub choice: ToolChoice,
    /// Whether one answer may hold several calls.
    pub parallel: bool,
}

/// The fields of a part that the server itself reads.
const PART_FIELDS: [&str; 6] = [
    "type",
    "text",
    "image_url",
    "input_audio",
    "audio_url",
    "cache_control",
];

/// The link of a part with sound: OpenAI's `input_audio` (a file in base64),
/// or vLLM's `audio_url`.
fn sound(part: &Value) -> Result<Link, BadRequest> {
    let link = |url: String| {
        Ok(Link {
            medium: Medium::Sound,
            url,
        })
    };
    let (file, url) = (&part["input_audio"], &part["audio_url"]);
    match (file["data"].as_str(), url["url"].as_str().or(url.as_str())) {
        (Some(data), _) => link(format!("data:;base64,{data}")),
        (_, Some(url)) => link(url.to_string()),
        _ => refuse("an input_audio needs `data`, an audio_url a `url`"),
    }
}

/// A message's content: text, or a list of parts, of which text and pictures
/// are read.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<Value>),
}

/// A checked request, before its prompt is tokenized.
#[derive(Clone, Debug, PartialEq)]
pub struct Generation {
    /// None: as many as the context leaves (chat), or 16 (completions).
    pub max_tokens: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    /// 0 keeps every token.
    pub top_k: usize,
    /// 0 keeps every token.
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    /// Tokens that end the request besides end-of-sequence (kept out of the text).
    pub stop_token_ids: Vec<u32>,
    pub stream: bool,
    pub include_usage: bool,
    pub ignore_eos: bool,
    /// Answers per prompt.
    pub n: usize,
    /// (token, value), values from -100 to 100.
    pub logit_bias: Vec<(u32, f32)>,
    /// Log-probabilities of the new tokens, with this many alternatives.
    pub logprobs: Option<usize>,
    /// The prompt's text before the answer's.
    pub echo: bool,
    pub skip_special_tokens: bool,
    /// What the answer must look like.
    pub form: Option<Form>,
    /// No end before this many tokens.
    pub min_tokens: usize,
    /// The stop string that ends the text stays in it.
    pub include_stop: bool,
    pub keep_last: Option<KeepLast>,
    /// `max_tokens` is a limit, not a wish: less is fine where the context
    /// leaves less.
    pub up_to: bool,
    /// How long the model may think.
    pub thought: Option<Arc<ThoughtLimit>>,
}

/// How much of a prompt that is too long is kept: its end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KeepLast {
    Tokens(usize),
    WhatFits,
}

/// What a request gets where it says nothing: the values the model's makers
/// chose (`generation_config.json`), as vLLM and SGLang do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
pub struct Defaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i64>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
}

impl Defaults {
    /// Those of the model in `dir`; none without the file.
    pub fn of_dir(dir: &std::path::Path) -> Result<Self, String> {
        let path = dir.join("generation_config.json");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Ok(Self::default());
        };
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// Fields that change nothing in an answer: read, and left alone.
const HARMLESS: [&str; 9] = [
    "user",
    "metadata",
    "store",
    "service_tier",
    "request_id",
    "safety_identifier",
    "prompt_cache_key",
    "parallel_tool_calls",
    "spaces_between_special_tokens",
];

/// OpenAI's, vLLM's and SGLang's options this engine does not have (or only
/// chat has: `ChatBody` takes those first), which a client may still send
/// switched off.
const UNSUPPORTED: [&str; 34] = [
    "add_generation_prompt",
    "add_special_tokens",
    "allowed_token_ids",
    "bad_words",
    "chat_template",
    "chat_template_kwargs",
    "continue_final_message",
    "documents",
    "ebnf",
    "function_call",
    "functions",
    "guided_choice",
    "guided_grammar",
    "guided_json",
    "guided_regex",
    "json_schema",
    "kv_transfer_params",
    "length_penalty",
    "logits_processors",
    "lora_path",
    "no_stop_trim",
    "priority",
    "prompt_logprobs",
    "reasoning_effort",
    "truncation",
    "regex",
    "return_token_ids",
    "return_tokens_as_token_ids",
    "separate_reasoning",
    "stop_regex",
    "stream_reasoning",
    "structured_outputs",
    "tool_choice",
    "use_beam_search",
];

/// Whether a field this engine does not have asks for nothing: null, or one
/// of `UNSUPPORTED` at its "off" value. Any other name is refused whatever
/// its value: it may be a misspelt one (`temprature: 0`).
fn is_off(name: &str, v: &Value) -> bool {
    if v.is_null() {
        return true;
    }
    UNSUPPORTED.contains(&name)
        && match (name, v) {
            // For these `false` is a choice, not "off".
            (
                "add_special_tokens"
                | "add_generation_prompt"
                | "separate_reasoning"
                | "stream_reasoning",
                v,
            ) => *v == true,
            ("tool_choice", v) => v == "none",
            ("length_penalty", v) => v.as_f64() == Some(1.0),
            // 0 asks for the prompt's log-probabilities.
            ("prompt_logprobs", _) => false,
            (_, Value::Bool(b)) => !b,
            (_, Value::Number(n)) => n.as_f64() == Some(0.0),
            (_, Value::String(s)) => s.is_empty(),
            (_, Value::Array(a)) => a.is_empty(),
            (_, Value::Object(o)) => o.is_empty(),
            (_, Value::Null) => true,
        }
}

/// `logprobs` and `top_logprobs`: a count for completions, a switch and a
/// count for chat.
fn logprobs(c: &Common, kind: Kind) -> Result<Option<usize>, BadRequest> {
    let count = |name: &str, v: &Value| match v.as_u64() {
        Some(k) if k <= MAX_LOGPROBS as u64 => Ok(k as usize),
        _ => refuse(format!(
            "{name} must be an integer from 0 to {MAX_LOGPROBS}"
        )),
    };
    let top = c.top_logprobs.as_ref().filter(|v| !v.is_null());
    let on = c.logprobs.as_ref().filter(|v| !v.is_null() && **v != false);
    match kind {
        Kind::Completion => match (on, top) {
            (_, Some(_)) => {
                refuse("top_logprobs belongs to chat; for completions give logprobs a number")
            }
            (Some(v), None) => count("logprobs", v).map(Some),
            (None, None) => Ok(None),
        },
        Kind::Chat => match (on, top) {
            (Some(Value::Bool(true)), Some(v)) => count("top_logprobs", v).map(Some),
            (Some(Value::Bool(true)), None) => Ok(Some(0)),
            (Some(_), _) => {
                refuse("logprobs must be true or false; give the count in top_logprobs")
            }
            (None, Some(v)) if v.as_u64() == Some(0) => Ok(None),
            (None, Some(_)) => refuse("top_logprobs needs logprobs to be true"),
            (None, None) => Ok(None),
        },
    }
}

/// OpenAI's map from token id (as a string) to a value from -100 to 100.
fn logit_bias(v: Option<&Value>) -> Result<Vec<(u32, f32)>, BadRequest> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok(Vec::new());
    };
    let Some(map) = v.as_object() else {
        return refuse("logit_bias must map token ids to values");
    };
    let mut out = Vec::with_capacity(map.len());
    for (id, value) in map {
        let Ok(token) = id.parse::<u32>() else {
            return refuse(format!("logit_bias: {id:?} is not a token id"));
        };
        match value.as_f64() {
            Some(b) if (-100.0..=100.0).contains(&b) => out.push((token, b as f32)),
            _ => return refuse("logit_bias values must be numbers from -100 to 100"),
        }
    }
    out.sort_unstable_by_key(|b| b.0);
    Ok(out)
}

fn refuse<T>(message: impl Into<String>) -> Result<T, BadRequest> {
    Err(BadRequest(message.into()))
}

/// vLLM's and SGLang's own fields for a structured answer.
const FORMS: [&str; 8] = [
    "ebnf",
    "guided_choice",
    "guided_grammar",
    "guided_json",
    "guided_regex",
    "json_schema",
    "regex",
    "structured_outputs",
];

/// A form by the name vLLM gives it in `structured_outputs`.
fn form_named(name: &str, v: &Value) -> Result<Form, BadRequest> {
    let text = |v: &Value| match v.as_str() {
        Some(s) => Ok(s.to_string()),
        None => refuse(format!("{name} must be a text")),
    };
    Ok(match name {
        "json" => Form::Schema(match v {
            // As a JSON text too.
            Value::String(s) => match serde_json::from_str(s) {
                Ok(schema) => schema,
                Err(e) => return refuse(format!("the JSON schema is not JSON: {e}")),
            },
            schema => schema.clone(),
        }),
        "json_object" => Form::JsonObject,
        "regex" => Form::Regex(text(v)?),
        "grammar" | "ebnf" => Form::Grammar(text(v)?),
        "structural_tag" => match v {
            Value::String(s) => match serde_json::from_str(s) {
                Ok(tags) => structural_tags(&tags)?,
                Err(e) => return refuse(format!("structural_tag is not JSON: {e}")),
            },
            tags => structural_tags(tags)?,
        },
        "choice" => match v.as_array() {
            Some(list) => Form::Choice(list.iter().map(text).collect::<Result<_, _>>()?),
            None => return refuse("choice must be a list of texts"),
        },
        other => return refuse(format!("structured output by `{other}` is not supported")),
    })
}

/// SGLang's and vLLM's `{"structures": [{"begin", "schema", "end"}],
/// "triggers": [...]}`.
fn structural_tags(v: &Value) -> Result<Form, BadRequest> {
    let (Some(structures), Some(triggers)) = (v["structures"].as_array(), v["triggers"].as_array())
    else {
        return refuse("structural tags need `structures` and `triggers`");
    };
    let text = |v: &Value, what: &str| match v.as_str() {
        Some(s) => Ok(s.to_string()),
        None => refuse(format!("a structural tag's {what} must be a text")),
    };
    let tag = |s: &Value| {
        Ok(Tag {
            begin: text(&s["begin"], "begin")?,
            schema: match &s["schema"] {
                Value::Null => Value::Bool(true), // any JSON
                schema => schema.clone(),
            },
            end: text(&s["end"], "end")?,
        })
    };
    Ok(Form::Tags {
        tags: structures.iter().map(tag).collect::<Result<_, _>>()?,
        triggers: (triggers.iter())
            .map(|t| text(t, "trigger"))
            .collect::<Result<_, _>>()?,
    })
}

impl Common {
    /// The model's values for what the request leaves open.
    pub fn fill(&mut self, d: &Defaults) {
        self.temperature = self.temperature.or(d.temperature);
        self.top_p = self.top_p.or(d.top_p);
        self.top_k = self.top_k.or(d.top_k);
        self.min_p = self.min_p.or(d.min_p);
        self.repetition_penalty = self.repetition_penalty.or(d.repetition_penalty);
    }

    /// The form asked for, in OpenAI's, vLLM's or SGLang's words.
    fn form(&self) -> Result<Option<Form>, BadRequest> {
        let mut forms = Vec::new();
        if let Some(f) = self.response_format.as_ref().filter(|f| !f.is_null()) {
            match f["type"].as_str() {
                Some("text") => {}
                Some("json_object") => forms.push(Form::JsonObject),
                Some("json_schema") => match &f["json_schema"]["schema"] {
                    Value::Null => {
                        return refuse("response_format json_schema needs json_schema.schema");
                    }
                    schema => forms.push(form_named("json", schema)?),
                },
                Some("structural_tag") => forms.push(structural_tags(f)?),
                _ => {
                    return refuse(
                        "response_format must be text, json_object, json_schema or structural_tag",
                    );
                }
            }
        }
        for field in FORMS {
            let Some(v) = self.other.get(field).filter(|v| !is_off(field, v)) else {
                continue;
            };
            match field {
                "structured_outputs" => {
                    let Some(all) = v.as_object() else {
                        return refuse("structured_outputs must be an object");
                    };
                    for (name, v) in all {
                        if !v.is_null() && *v != false {
                            forms.push(form_named(name, v)?);
                        }
                    }
                }
                "json_schema" => forms.push(form_named("json", v)?),
                _ => forms.push(form_named(field.trim_start_matches("guided_"), v)?),
            }
        }
        if forms.len() > 1 {
            return refuse("an answer can follow only one form");
        }
        Ok(forms.pop())
    }

    /// Checks every field and keeps what the engine uses. The server checks
    /// `model` itself: a wrong one is "not found", not a bad request.
    pub fn check(&self, kind: Kind) -> Result<Generation, BadRequest> {
        // Sorted, so the same request always gets the same message.
        let mut unknown: Vec<&String> = self
            .other
            .iter()
            .filter(|(name, v)| !HARMLESS.contains(&name.as_str()) && !is_off(name, v))
            .map(|(name, _)| name)
            .collect();
        unknown.retain(|name| !FORMS.contains(&name.as_str()));
        unknown.sort_unstable();
        if let Some(name) = unknown.first() {
            return refuse(format!("`{name}` is not supported"));
        }
        let n = self.n.unwrap_or(1);
        if !(1..=MAX_N).contains(&n) {
            return refuse(format!("n must be from 1 to {MAX_N}"));
        }
        if self.best_of.is_some_and(|b| b != n) {
            return refuse("best_of is supported only when it equals n");
        }
        let logprobs = logprobs(self, kind)?;
        let logit_bias = logit_bias(self.logit_bias.as_ref())?;
        let echo = self.echo == Some(true);
        if echo && kind == Kind::Chat {
            return refuse("echo is not supported for chat");
        }
        if echo && logprobs.is_some() {
            return refuse("echo with logprobs is not supported: the prompt has no logprobs here");
        }
        let options = self.stream_options.unwrap_or_default();
        if self.stream_options.is_some() && !self.stream {
            return refuse("stream_options needs stream to be true");
        }
        if options.continuous_usage_stats == Some(true) {
            return refuse("continuous_usage_stats is not supported");
        }
        if self.suffix.as_ref().is_some_and(|s| !s.is_empty()) {
            return refuse("suffix is not supported");
        }
        if self.tools.as_ref().is_some_and(|t| !t.is_null()) {
            return refuse("tools belong to the chat endpoint");
        }
        let form = self.form()?;
        if form.is_some() && self.ignore_eos {
            return refuse("ignore_eos cannot be combined with a structured answer, which ends");
        }
        let temperature = self.temperature.unwrap_or(1.0);
        if !(0.0..=2.0).contains(&temperature) {
            return refuse("temperature must be between 0 and 2");
        }
        let top_p = self.top_p.unwrap_or(1.0);
        if !(top_p > 0.0 && top_p <= 1.0) {
            return refuse("top_p must be above 0 and at most 1");
        }
        let top_k = match self.top_k.unwrap_or(0) {
            k if k <= 0 => 0, // -1 (vLLM) and 0 both mean every token
            k => k as usize,
        };
        let repetition_penalty = self.repetition_penalty.unwrap_or(1.0);
        if !(repetition_penalty > 0.0 && repetition_penalty.is_finite()) {
            return refuse("repetition_penalty must be above 0");
        }
        let min_p = self.min_p.unwrap_or(0.0);
        if !(0.0..=1.0).contains(&min_p) {
            return refuse("min_p must be between 0 and 1");
        }
        // OpenAI's range for both.
        let presence_penalty = self.presence_penalty.unwrap_or(0.0);
        let frequency_penalty = self.frequency_penalty.unwrap_or(0.0);
        if !(-2.0..=2.0).contains(&presence_penalty) || !(-2.0..=2.0).contains(&frequency_penalty) {
            return refuse("presence_penalty and frequency_penalty must be between -2 and 2");
        }
        let max_tokens = self.max_completion_tokens.or(self.max_tokens);
        if max_tokens == Some(0) {
            return refuse("max_tokens must be at least 1");
        }
        let min_tokens = self.min_tokens.unwrap_or(0);
        if max_tokens.is_some_and(|m| m < min_tokens) {
            return refuse("min_tokens must not be above max_tokens");
        }
        let keep_last = match self.truncate_prompt_tokens {
            None => None,
            Some(-1) => Some(KeepLast::WhatFits),
            Some(n) if n > 0 => Some(KeepLast::Tokens(n as usize)),
            Some(_) => return refuse("truncate_prompt_tokens must be above 0, or -1"),
        };
        if keep_last.is_some() && echo {
            return refuse("echo cannot be combined with truncate_prompt_tokens");
        }
        let stop = match &self.stop {
            None => Vec::new(),
            Some(OneOrMany::One(s)) => vec![s.clone()],
            Some(OneOrMany::Many(list)) => list.clone(),
        };
        Ok(Generation {
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            seed: self.seed,
            stop,
            stop_token_ids: self.stop_token_ids.clone().unwrap_or_default(),
            stream: self.stream,
            include_usage: options.include_usage == Some(true),
            ignore_eos: self.ignore_eos,
            n,
            logit_bias,
            logprobs,
            echo,
            skip_special_tokens: self.skip_special_tokens.unwrap_or(true),
            form,
            min_tokens,
            include_stop: self.include_stop_str_in_output == Some(true),
            keep_last,
            up_to: false,
            thought: None,
        })
    }
}

impl CompletionBody {
    /// Every prompt, in order; at least one.
    pub fn prompts(&self) -> Result<Vec<Prompt>, BadRequest> {
        let prompts: Vec<Prompt> = match &self.prompt {
            Prompts::Text(t) => vec![Prompt::Text(t.clone())],
            Prompts::Texts(list) => list.iter().cloned().map(Prompt::Text).collect(),
            Prompts::Ids(ids) => vec![Prompt::Ids(ids.clone())],
            Prompts::IdLists(lists) => lists.iter().cloned().map(Prompt::Ids).collect(),
        };
        if prompts.is_empty() {
            return refuse("prompt must not be empty");
        }
        Ok(prompts)
    }
}

/// Names a template gets from the server, which a client's values must not
/// replace.
const TEMPLATE_OWN: [&str; 6] = [
    "messages",
    "tools",
    "documents",
    "add_generation_prompt",
    "bos_token",
    "eos_token",
];

/// A tool call from the history with its arguments, which OpenAI writes as a
/// JSON text, as the object templates expect.
fn past_call(call: &Value) -> Result<Value, BadRequest> {
    let mut call = call.clone();
    if !call["function"]["name"].is_string() {
        return refuse("a message's tool_calls need a function with a name");
    }
    let arguments = &mut call["function"]["arguments"];
    let object = match &*arguments {
        Value::Null => Some(Map::new().into()),
        Value::String(s) if s.trim().is_empty() => Some(Map::new().into()),
        Value::String(s) => serde_json::from_str(s).ok(),
        other => Some(other.clone()),
    };
    match object {
        Some(o @ Value::Object(_)) => *arguments = o,
        _ => return refuse("a tool call's arguments must be a JSON object"),
    }
    Ok(call)
}

impl ChatBody {
    /// The tools and how they may be used; none when the list is empty.
    pub fn tool_use(&self) -> Result<ToolUse, BadRequest> {
        let tools = self.tools.clone().unwrap_or_default();
        for t in &tools {
            if t["type"] != "function" {
                return refuse("only tools of type function are supported");
            }
            if t["function"]["name"].as_str().is_none_or(str::is_empty) {
                return refuse("a tool needs a function with a name");
            }
            let schema = &t["function"]["parameters"];
            if !schema.is_null() && !schema.is_object() {
                return refuse("a tool's parameters must be a JSON schema object");
            }
        }
        let choice = match self.tool_choice.as_ref().filter(|v| !v.is_null()) {
            None if tools.is_empty() => ToolChoice::None,
            None => ToolChoice::Auto,
            Some(v) => match (v.as_str(), v["function"]["name"].as_str()) {
                (Some("none"), _) => ToolChoice::None,
                (Some("auto"), _) if tools.is_empty() => ToolChoice::None,
                (Some("auto"), _) => ToolChoice::Auto,
                (Some("required"), _) => ToolChoice::Required,
                (None, Some(name)) if v["type"] == "function" => ToolChoice::Named(name.into()),
                _ => {
                    return refuse("tool_choice must be none, auto, required or a function's name");
                }
            },
        };
        match &choice {
            ToolChoice::Required if tools.is_empty() => {
                return refuse("tool_choice required needs tools");
            }
            ToolChoice::Named(name) if tools.iter().all(|t| t["function"]["name"] != **name) => {
                return refuse(format!("tool_choice names `{name}`, which is not in tools"));
            }
            _ => {}
        }
        Ok(ToolUse {
            tools,
            choice,
            parallel: self.parallel_tool_calls != Some(false),
        })
    }

    /// The client's values for the chat template.
    pub fn template_kwargs(&self) -> Result<Map<String, Value>, BadRequest> {
        let mut kwargs = self.chat_template_kwargs.clone().unwrap_or_default();
        if let Some(effort) = &self.reasoning_effort {
            // Qwen's and SmolLM3's templates know a switch, others a level.
            let thinks = effort != "none";
            (kwargs.entry("enable_thinking")).or_insert(Value::Bool(thinks));
            if thinks {
                (kwargs.entry("reasoning_effort")).or_insert(effort.clone().into());
            }
        }
        match kwargs.keys().find(|k| TEMPLATE_OWN.contains(&k.as_str())) {
            Some(k) => refuse(format!("chat_template_kwargs cannot set `{k}`")),
            None => Ok(kwargs),
        }
    }

    /// Whether a chat too long for the context may lose its oldest messages.
    pub fn trims(&self) -> Result<bool, BadRequest> {
        match self.truncation.as_deref() {
            None | Some("disabled") => Ok(false),
            Some("auto") => Ok(true),
            Some(_) => refuse("truncation must be auto or disabled"),
        }
    }

    /// The messages with their content as text, in which each picture has a
    /// mark (`sight::mark`) as sound has, and their links.
    pub fn messages(&self) -> Result<(Vec<Message>, Vec<Link>), BadRequest> {
        if self.messages.is_empty() {
            return refuse("messages must not be empty");
        }
        let mut links = Vec::new();
        let messages = self
            .messages
            .iter()
            .map(|m| {
                let mut more = Vec::new();
                let content = match &m.content {
                    None => String::new(),
                    Some(Content::Text(t)) => unmarked(t),
                    Some(Content::Parts(parts)) => {
                        let mut text = String::new();
                        for p in parts {
                            match p["type"].as_str() {
                                Some("text") => {
                                    text += &unmarked(p["text"].as_str().unwrap_or_default());
                                }
                                Some("image_url") => {
                                    let url = &p["image_url"];
                                    let Some(url) = url["url"].as_str().or(url.as_str()) else {
                                        return refuse("an image_url needs a `url`");
                                    };
                                    text += &mark(Medium::Picture, links.len());
                                    links.push(Link {
                                        medium: Medium::Picture,
                                        url: url.to_string(),
                                    });
                                }
                                Some("input_audio" | "audio_url") => {
                                    text += &mark(Medium::Sound, links.len());
                                    links.push(sound(p)?);
                                }
                                other => {
                                    return refuse(format!(
                                        "content parts of type {} are not supported",
                                        other.unwrap_or("?")
                                    ));
                                }
                            }
                            let mut fields = p.as_object().cloned().unwrap_or_default();
                            fields.retain(|k, _| !PART_FIELDS.contains(&k.as_str()));
                            more.push(fields);
                        }
                        if more.iter().all(Map::is_empty) {
                            more.clear();
                        }
                        text
                    }
                };
                let calls = m.tool_calls.iter().flatten().map(past_call);
                Ok(Message {
                    role: m.role.clone(),
                    content,
                    tool_calls: calls.collect::<Result<_, _>>()?,
                    tool_call_id: m.tool_call_id.clone(),
                    name: m.name.clone(),
                    reasoning_content: m.reasoning_content.clone(),
                    more,
                })
            })
            .collect::<Result<_, _>>()?;
        Ok((messages, links))
    }

    /// Whether any message has a picture or sound.
    pub fn has_media(&self) -> bool {
        let parts = self.messages.iter().filter_map(|m| match &m.content {
            Some(Content::Parts(parts)) => Some(parts),
            _ => None,
        });
        parts.flatten().any(|p| {
            matches!(
                p["type"].as_str(),
                Some("image_url" | "input_audio" | "audio_url")
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn completion(json: &str) -> CompletionBody {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn defaults_follow_openai() {
        let c = completion(r#"{"model": "m", "prompt": "hi"}"#);
        assert_eq!(c.prompts().unwrap(), [Prompt::Text("hi".into())]);
        let g = c.common.check(Kind::Completion).unwrap();
        assert_eq!(g.max_tokens, None);
        assert_eq!((g.temperature, g.top_p, g.top_k), (1.0, 1.0, 0));
        assert!(!g.stream && !g.ignore_eos && g.stop.is_empty());
    }

    #[test]
    fn extensions_and_both_stop_forms_are_read() {
        let c = completion(
            r#"{"prompt": ["hi"], "max_tokens": 5, "temperature": 0, "top_k": -1, "stop": "\n",
                "ignore_eos": true, "stream": true, "stream_options": {"include_usage": true},
                "seed": 7, "repetition_penalty": 1.1, "logprobs": null, "n": 1}"#,
        );
        let g = c.common.check(Kind::Completion).unwrap();
        assert_eq!(c.prompts().unwrap(), [Prompt::Text("hi".into())]);
        assert_eq!((g.max_tokens, g.temperature, g.top_k), (Some(5), 0.0, 0));
        assert_eq!(g.stop, ["\n"]);
        assert!(g.ignore_eos && g.stream && g.include_usage);
        assert_eq!((g.seed, g.repetition_penalty), (Some(7), 1.1));
        let many = completion(r#"{"prompt": "x", "stop": ["a", "b"], "top_k": 40}"#);
        let g = many.common.check(Kind::Completion).unwrap();
        assert_eq!((g.stop.len(), g.top_k), (2, 40));
    }

    #[test]
    fn penalties_min_p_and_stop_token_ids_are_read() {
        let c = completion(
            r#"{"prompt": "x", "presence_penalty": 0.5, "frequency_penalty": -2, "min_p": 0.05,
                "stop_token_ids": [13, 7]}"#,
        );
        let g = c.common.check(Kind::Completion).unwrap();
        assert_eq!(
            (g.presence_penalty, g.frequency_penalty, g.min_p),
            (0.5, -2.0, 0.05)
        );
        assert_eq!(g.stop_token_ids, [13, 7]);
        let b = completion(
            r#"{"prompt": "x", "n": 3, "logit_bias": {"7": -100, "5": 1.5}, "echo": true,
            "skip_special_tokens": false}"#,
        )
        .common
        .check(Kind::Completion)
        .unwrap();
        assert_eq!((b.n, b.logit_bias), (3, vec![(5, 1.5), (7, -100.0)]));
        assert!(b.echo && !b.skip_special_tokens);
        let d = completion(r#"{"prompt": "x"}"#)
            .common
            .check(Kind::Completion)
            .unwrap();
        assert_eq!(
            (d.presence_penalty, d.frequency_penalty, d.min_p),
            (0.0, 0.0, 0.0)
        );
        assert!(d.stop_token_ids.is_empty());
    }

    #[test]
    fn what_the_engine_cannot_do_is_refused() {
        for body in [
            r#"{"prompt": "x", "temperature": 3}"#,
            r#"{"prompt": "x", "top_p": 0}"#,
            r#"{"prompt": "x", "max_tokens": 0}"#,
            r#"{"prompt": "x", "presence_penalty": 2.5}"#,
            r#"{"prompt": "x", "frequency_penalty": -2.01}"#,
            r#"{"prompt": "x", "min_p": 1.5}"#,
            r#"{"prompt": "x", "min_p": -0.1}"#,
            r#"{"prompt": "x", "n": 0}"#,
            r#"{"prompt": "x", "n": 129}"#,
            r#"{"prompt": "x", "n": 2, "best_of": 3}"#,
            r#"{"prompt": "x", "logprobs": 21}"#,
            r#"{"prompt": "x", "logprobs": -1}"#,
            r#"{"prompt": "x", "logprobs": true}"#,
            r#"{"prompt": "x", "top_logprobs": 2}"#,
            r#"{"prompt": "x", "echo": true, "logprobs": 0}"#,
            r#"{"prompt": "x", "logit_bias": {"5": 101}}"#,
            r#"{"prompt": "x", "logit_bias": {"five": 1}}"#,
            r#"{"prompt": "x", "logit_bias": [5]}"#,
            r#"{"prompt": "x", "stream_options": {"include_usage": true}}"#,
            r#"{"prompt": "x", "stream": true, "stream_options": {"continuous_usage_stats": true}}"#,
            r#"{"prompt": "x", "min_tokens": 5, "max_tokens": 4}"#,
            r#"{"prompt": "x", "truncate_prompt_tokens": 0}"#,
            r#"{"prompt": "x", "guided_grammar": 5}"#,
            r#"{"prompt": "x", "structured_outputs": {"lark": "start: x"}}"#,
            r#"{"prompt": "x", "structured_outputs": {"json_object": true, "regex": "a"}}"#,
            r#"{"prompt": "x", "response_format": {"type": "json_schema"}}"#,
            r#"{"prompt": "x", "response_format": {"type": "structural_tag"}}"#,
            r#"{"prompt": "x", "guided_json": "{", "max_tokens": 5}"#,
            r#"{"prompt": "x", "guided_choice": ["a", 1]}"#,
            r#"{"prompt": "x", "guided_regex": "a", "ignore_eos": true}"#,
            r#"{"prompt": "x", "use_beam_search": true}"#,
            r#"{"prompt": "x", "add_special_tokens": false}"#,
            r#"{"prompt": "x", "temprature": 0.5}"#,
            r#"{"prompt": "x", "temprature": 0}"#,
            r#"{"prompt": "x", "prompt_logprobs": 0}"#,
        ] {
            assert!(
                completion(body).common.check(Kind::Completion).is_err(),
                "{body}"
            );
        }
        // Explicit "nothing" values are fine.
        let ok = r#"{"prompt": "x", "logprobs": false, "logit_bias": {}, "presence_penalty": 0}"#;
        assert!(completion(ok).common.check(Kind::Completion).is_ok());
    }

    #[test]
    fn fields_that_change_nothing_or_ask_for_nothing_are_fine() {
        let c = completion(
            r#"{"prompt": "x", "user": "me", "metadata": {"a": "b"}, "store": true, "min_tokens": 0,
                "guided_json": null, "use_beam_search": false, "length_penalty": 1.0,
                "add_special_tokens": true, "tool_choice": "none", "best_of": 1}"#,
        );
        assert!(c.common.check(Kind::Completion).is_ok());
    }

    fn chat(body: Value) -> ChatBody {
        serde_json::from_value(body).unwrap()
    }

    #[test]
    fn a_form_can_be_asked_for_in_every_servers_words() {
        let schema = json!({"type": "object", "properties": {"a": {"type": "integer"}}});
        let cases = [
            (json!({"response_format": {"type": "text"}}), None),
            (
                json!({"response_format": {"type": "json_object"}}),
                Some(Form::JsonObject),
            ),
            (
                json!({"response_format": {"type": "json_schema",
                "json_schema": {"name": "x", "strict": true, "schema": schema}}}),
                Some(Form::Schema(schema.clone())),
            ),
            (
                json!({"guided_json": schema}),
                Some(Form::Schema(schema.clone())),
            ),
            (
                json!({"json_schema": schema.to_string()}),
                Some(Form::Schema(schema.clone())),
            ),
            (
                json!({"structured_outputs": {"json": schema, "regex": null}}),
                Some(Form::Schema(schema.clone())),
            ),
            (
                json!({"structured_outputs": {"json_object": true}}),
                Some(Form::JsonObject),
            ),
            (
                json!({"guided_choice": ["a", "b"]}),
                Some(Form::Choice(vec!["a".into(), "b".into()])),
            ),
            (
                json!({"guided_regex": "a+", "guided_json": null}),
                Some(Form::Regex("a+".into())),
            ),
            (json!({"regex": "a+"}), Some(Form::Regex("a+".into()))),
        ];
        for (mut body, form) in cases {
            body["prompt"] = json!("x");
            let c = completion(&body.to_string());
            assert_eq!(
                c.common.check(Kind::Completion).unwrap().form,
                form,
                "{body}"
            );
        }
    }

    #[test]
    fn tools_and_tool_choice_are_read() {
        let tool = json!({"type": "function", "function": {"name": "f", "parameters": {}}});
        let with = |choice: Value| {
            chat(json!({"messages": [], "tools": [tool], "tool_choice": choice})).tool_use()
        };
        let choice = |v: Value| with(v).map(|u| u.choice);
        assert_eq!(choice(Value::Null), Ok(ToolChoice::Auto));
        assert_eq!(choice(json!("auto")), Ok(ToolChoice::Auto));
        assert_eq!(choice(json!("none")), Ok(ToolChoice::None));
        assert_eq!(choice(json!("required")), Ok(ToolChoice::Required));
        let named = |n: &str| json!({"type": "function", "function": {"name": n}});
        assert_eq!(choice(named("f")), Ok(ToolChoice::Named("f".into())));
        assert!(choice(named("g")).is_err());
        assert!(choice(json!("always")).is_err());
        let none = chat(json!({"messages": [], "tools": [], "tool_choice": "auto"}));
        assert_eq!(none.tool_use().unwrap().choice, ToolChoice::None);
        for bad in [
            json!({"messages": [], "tools": [{"type": "web_search"}]}),
            json!({"messages": [], "tools": [{"type": "function", "function": {}}]}),
            json!({"messages": [], "tools": [{"type": "function", "function": {"name": "f", "parameters": 1}}]}),
            json!({"messages": [], "tool_choice": "required"}),
        ] {
            assert!(chat(bad.clone()).tool_use().is_err(), "{bad}");
        }
    }

    #[test]
    fn past_calls_give_templates_their_arguments_as_objects() {
        let with = |arguments: Value| {
            chat(json!({"messages": [{"role": "assistant", "content": null, "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "f", "arguments": arguments}}]}]}))
            .messages()
            .map(|(messages, _)| messages)
        };
        for arguments in [json!("{\"a\": 1}"), json!({"a": 1})] {
            let m = with(arguments).unwrap();
            assert_eq!(m[0].tool_calls[0]["function"]["arguments"], json!({"a": 1}));
            assert_eq!(m[0].content, "");
        }
        assert_eq!(
            with(json!("")).unwrap()[0].tool_calls[0]["function"]["arguments"],
            json!({})
        );
        assert!(with(json!("[1]")).is_err());
        assert!(with(json!("{")).is_err());
    }

    #[test]
    fn template_values_cannot_replace_the_servers() {
        let with = |v: Value| chat(json!({"messages": [], "chat_template_kwargs": v}));
        let ok = with(json!({"enable_thinking": false})).template_kwargs();
        assert_eq!(ok.unwrap()["enable_thinking"], false);
        assert!(with(json!({"messages": []})).template_kwargs().is_err());
    }

    #[test]
    fn prompts_can_be_texts_or_token_ids() {
        let prompts = |json: &str| completion(json).prompts();
        let text = |t: &str| Prompt::Text(t.into());
        assert_eq!(
            prompts(r#"{"prompt": ["a", "b"]}"#).unwrap(),
            [text("a"), text("b")]
        );
        assert_eq!(
            prompts(r#"{"prompt": [5, 6]}"#).unwrap(),
            [Prompt::Ids(vec![5, 6])]
        );
        assert_eq!(
            prompts(r#"{"prompt": [[5], [6, 7]]}"#).unwrap(),
            [Prompt::Ids(vec![5]), Prompt::Ids(vec![6, 7])]
        );
        assert!(prompts(r#"{"prompt": []}"#).is_err());
        for bad in [
            r#"{"prompt": [-1]}"#,
            r#"{"prompt": ["a", 5]}"#,
            r#"{"prompt": 7}"#,
        ] {
            assert!(
                serde_json::from_str::<CompletionBody>(bad).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn logprobs_read_as_each_endpoint_has_them() {
        let of = |json: &str, kind| completion(json).common.check(kind).map(|g| g.logprobs);
        let c = Kind::Completion;
        assert_eq!(of(r#"{"prompt": "x", "logprobs": 0}"#, c), Ok(Some(0)));
        assert_eq!(of(r#"{"prompt": "x", "logprobs": 20}"#, c), Ok(Some(20)));
        let chat = |fields: &str| of(&format!(r#"{{"prompt": "x", {fields}}}"#), Kind::Chat);
        assert_eq!(chat(r#""logprobs": true"#), Ok(Some(0)));
        assert_eq!(chat(r#""logprobs": true, "top_logprobs": 5"#), Ok(Some(5)));
        assert_eq!(chat(r#""logprobs": false, "top_logprobs": 0"#), Ok(None));
        for bad in [
            r#""top_logprobs": 5"#,
            r#""logprobs": false, "top_logprobs": 5"#,
            r#""logprobs": true, "top_logprobs": 21"#,
            r#""logprobs": 5"#,
            r#""echo": true"#,
        ] {
            assert!(chat(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn chat_content_can_be_text_or_text_parts() {
        let c: ChatBody = serde_json::from_str(
            r#"{"messages": [{"role": "system", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]}],
                "max_completion_tokens": 9}"#,
        )
        .unwrap();
        let m = c.messages().unwrap().0;
        assert_eq!(m[1].content, "Hi there");
        assert_eq!(c.common.check(Kind::Chat).unwrap().max_tokens, Some(9));
        let image: ChatBody = serde_json::from_str(
            r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]}"#,
        )
        .unwrap();
        assert!(image.messages().is_err()); // no link
        // What a part says besides is the template's to read.
        let translate = json!({"messages": [{"role": "user", "content": [{"type": "text",
            "text": "Hallo", "source_lang_code": "de", "target_lang_code": "en"}]}]});
        let (messages, _) = chat(translate).messages().unwrap();
        let read = super::super::chat::to_json(&messages).unwrap();
        assert_eq!(
            read[0]["content"],
            json!([{"type": "text", "text": "Hallo", "source_lang_code": "de", "target_lang_code": "en"}])
        );
        let empty: ChatBody = serde_json::from_str(r#"{"messages": []}"#).unwrap();
        assert!(empty.messages().is_err());
    }
}
