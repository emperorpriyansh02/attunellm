//! The OpenAI API's request bodies, checked and turned into what the engine
//! needs. Fields the engine cannot honour are refused with a clear message
//! rather than ignored: a client that asks for `n: 3` and gets one answer
//! has been misled.
//!
//! Extensions that vLLM and SGLang also accept: `top_k`, `ignore_eos`,
//! `repetition_penalty`.

use serde::Deserialize;
use serde_json::Value;

use super::chat::Message;

/// A request the server refuses, with OpenAI's error type.
#[derive(Clone, Debug, PartialEq)]
pub struct BadRequest(pub String);

/// `prompt`, `stop` and content parts can each be one string or a list.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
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
    pub seed: Option<u64>,
    pub stop: Option<OneOrMany>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub ignore_eos: bool,
    pub repetition_penalty: Option<f32>,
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
}

#[derive(Clone, Debug, Deserialize)]
pub struct CompletionBody {
    pub prompt: OneOrMany,
    #[serde(flatten)]
    pub common: Common,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ChatBody {
    pub messages: Vec<ChatMessage>,
    #[serde(flatten)]
    pub common: Common,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Content>,
}

/// A message's content: text, or a list of parts of which only text is read.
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
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub stream: bool,
    pub include_usage: bool,
    pub ignore_eos: bool,
}

fn refuse<T>(message: impl Into<String>) -> Result<T, BadRequest> {
    Err(BadRequest(message.into()))
}

impl Common {
    /// Checks every field and keeps what the engine uses. `served` is the
    /// model name this server answers to.
    pub fn check(&self, served: &str) -> Result<Generation, BadRequest> {
        if let Some(m) = &self.model
            && m != served
        {
            return refuse(format!(
                "model `{m}` is not served here; this server serves `{served}`"
            ));
        }
        if self.n.unwrap_or(1) != 1 || self.best_of.unwrap_or(1) != 1 {
            return refuse("only n = 1 (and best_of = 1) is supported");
        }
        let unset = |v: &Option<Value>| v.as_ref().is_none_or(|v| v.is_null() || *v == false);
        if !unset(&self.logprobs) || !unset(&self.top_logprobs) {
            return refuse("logprobs are not supported");
        }
        if self.echo == Some(true) {
            return refuse("echo is not supported");
        }
        if self.presence_penalty.unwrap_or(0.0) != 0.0
            || self.frequency_penalty.unwrap_or(0.0) != 0.0
        {
            return refuse(
                "presence and frequency penalties are not supported; use repetition_penalty",
            );
        }
        if self
            .logit_bias
            .as_ref()
            .is_some_and(|b| !b.is_null() && b.as_object().is_none_or(|o| !o.is_empty()))
        {
            return refuse("logit_bias is not supported");
        }
        if self.suffix.as_ref().is_some_and(|s| !s.is_empty()) {
            return refuse("suffix is not supported");
        }
        if self.tools.as_ref().is_some_and(|t| !t.is_null()) {
            return refuse("tools are not supported");
        }
        if let Some(f) = &self.response_format
            && f["type"].as_str().is_some_and(|t| t != "text")
        {
            return refuse("only the text response format is supported");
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
        let max_tokens = self.max_completion_tokens.or(self.max_tokens);
        if max_tokens == Some(0) {
            return refuse("max_tokens must be at least 1");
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
            repetition_penalty,
            seed: self.seed,
            stop,
            stream: self.stream,
            include_usage: self.stream_options.unwrap_or_default().include_usage,
            ignore_eos: self.ignore_eos,
        })
    }
}

impl CompletionBody {
    /// The one prompt: a string, or a list of one string.
    pub fn prompt(&self) -> Result<&str, BadRequest> {
        match &self.prompt {
            OneOrMany::One(p) => Ok(p),
            OneOrMany::Many(list) if list.len() == 1 => Ok(&list[0]),
            OneOrMany::Many(_) => refuse("only one prompt per request is supported"),
        }
    }
}

impl ChatBody {
    /// The messages with their content as text.
    pub fn messages(&self) -> Result<Vec<Message>, BadRequest> {
        if self.messages.is_empty() {
            return refuse("messages must not be empty");
        }
        self.messages
            .iter()
            .map(|m| {
                let content = match &m.content {
                    None => String::new(),
                    Some(Content::Text(t)) => t.clone(),
                    Some(Content::Parts(parts)) => {
                        let mut text = String::new();
                        for p in parts {
                            match p["type"].as_str() {
                                Some("text") => {
                                    text.push_str(p["text"].as_str().unwrap_or_default())
                                }
                                other => {
                                    return refuse(format!(
                                        "content parts of type {} are not supported",
                                        other.unwrap_or("?")
                                    ));
                                }
                            }
                        }
                        text
                    }
                };
                Ok(Message {
                    role: m.role.clone(),
                    content,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn completion(json: &str) -> CompletionBody {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn defaults_follow_openai() {
        let c = completion(r#"{"model": "m", "prompt": "hi"}"#);
        assert_eq!(c.prompt().unwrap(), "hi");
        let g = c.common.check("m").unwrap();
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
        let g = c.common.check("m").unwrap();
        assert_eq!(c.prompt().unwrap(), "hi");
        assert_eq!((g.max_tokens, g.temperature, g.top_k), (Some(5), 0.0, 0));
        assert_eq!(g.stop, ["\n"]);
        assert!(g.ignore_eos && g.stream && g.include_usage);
        assert_eq!((g.seed, g.repetition_penalty), (Some(7), 1.1));
        let many = completion(r#"{"prompt": "x", "stop": ["a", "b"], "top_k": 40}"#);
        let g = many.common.check("m").unwrap();
        assert_eq!((g.stop.len(), g.top_k), (2, 40));
    }

    #[test]
    fn what_the_engine_cannot_do_is_refused() {
        for body in [
            r#"{"prompt": "x", "n": 2}"#,
            r#"{"prompt": "x", "logprobs": 3}"#,
            r#"{"prompt": "x", "echo": true}"#,
            r#"{"prompt": "x", "presence_penalty": 0.5}"#,
            r#"{"prompt": "x", "logit_bias": {"5": 10}}"#,
            r#"{"prompt": "x", "temperature": 3}"#,
            r#"{"prompt": "x", "top_p": 0}"#,
            r#"{"prompt": "x", "max_tokens": 0}"#,
            r#"{"prompt": "x", "model": "other"}"#,
        ] {
            assert!(completion(body).common.check("m").is_err(), "{body}");
        }
        assert!(completion(r#"{"prompt": ["a", "b"]}"#).prompt().is_err());
        // Explicit "nothing" values are fine.
        let ok = r#"{"prompt": "x", "logprobs": false, "logit_bias": {}, "presence_penalty": 0}"#;
        assert!(completion(ok).common.check("m").is_ok());
    }

    #[test]
    fn chat_content_can_be_text_or_text_parts() {
        let c: ChatBody = serde_json::from_str(
            r#"{"messages": [{"role": "system", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]}],
                "max_completion_tokens": 9}"#,
        )
        .unwrap();
        let m = c.messages().unwrap();
        assert_eq!(m[1].content, "Hi there");
        assert_eq!(c.common.check("m").unwrap().max_tokens, Some(9));
        let image: ChatBody = serde_json::from_str(
            r#"{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]}"#,
        )
        .unwrap();
        assert!(image.messages().is_err());
        let empty: ChatBody = serde_json::from_str(r#"{"messages": []}"#).unwrap();
        assert!(empty.messages().is_err());
    }
}
