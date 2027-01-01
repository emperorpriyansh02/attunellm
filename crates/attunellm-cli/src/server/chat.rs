//! Chat messages to a prompt, with the model's own chat template: the Jinja
//! template Hugging Face ships in `chat_template.jinja` or in
//! `tokenizer_config.json`, rendered as transformers renders it (messages,
//! `add_generation_prompt`, `bos_token`, `eos_token`, `raise_exception`,
//! `strftime_now` (today's date, UTC, as Ministral 3's template asks),
//! Python string methods such as `.strip()`, `{% break %}` and
//! `{% continue %}`, and its whitespace rules: trim_blocks and
//! lstrip_blocks). A model without a template
//! gets ChatML. `tojson`, `string` and printed values read as Python writes
//! them (`{"a": 1}`, `True`, `None`), as the models saw in training.
//!
//! transformers' own tags `{% generation %}` and `{% endgeneration %}`
//! (Qwen3-ASR's template has them) mark the assistant's tokens for training
//! and render what they hold as it is: here they are `{% if true %}` and
//! `{% endif %}`, with the same whitespace control.

use crate::sight;
use std::path::Path;

use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, Error, ErrorKind, context};
use serde::Serialize;
use serde_json::Value as Json;

use super::python;

/// `format` for the UTC time `secs` after the epoch, as Python's strftime
/// writes it for the codes chat templates use: %Y %y %m %d %e %H %M %S %b
/// %B %a %A %j %%.
pub(super) fn strftime(format: &str, secs: u64) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS: [&str; 7] = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ];
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Days to a civil date (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let before = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334][(month - 1) as usize];
    let yday = before + day + i64::from(leap && month > 2);
    // 1970-01-01 was a Thursday.
    let weekday = (days + 3).rem_euclid(7) as usize;
    let (h, m, s) = (rem / 3600, rem % 3600 / 60, rem % 60);
    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('Y') => out.push_str(&year.to_string()),
            Some('y') => out.push_str(&format!("{:02}", year.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{month:02}")),
            Some('d') => out.push_str(&format!("{day:02}")),
            Some('e') => out.push_str(&format!("{day:>2}")),
            Some('H') => out.push_str(&format!("{h:02}")),
            Some('M') => out.push_str(&format!("{m:02}")),
            Some('S') => out.push_str(&format!("{s:02}")),
            Some('b') => out.push_str(&MONTHS[(month - 1) as usize][..3]),
            Some('B') => out.push_str(MONTHS[(month - 1) as usize]),
            Some('a') => out.push_str(&DAYS[weekday][..3]),
            Some('A') => out.push_str(DAYS[weekday]),
            Some('j') => out.push_str(&format!("{yday:03}")),
            Some('%') => out.push('%'),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

/// The template a model gets when it ships none: ChatML.
pub const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n\
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

/// One message, as the template sees it.
/// What a message does not have is not there at all, for templates that ask
/// `'tool_calls' in message`.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Message {
    pub role: String,
    pub content: String,
    /// The calls the assistant made, in OpenAI's shape but with their
    /// arguments as an object.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<Json>,
    /// Which call a tool's message answers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// What else each part of the content says, for a template that reads it
    /// (TranslateGemma's languages).
    #[serde(skip)]
    pub more: Vec<serde_json::Map<String, Json>>,
}

impl Message {
    /// A message of text only.
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            ..Self::default()
        }
    }
}

/// Messages as a template reads them: a content with pictures, or whose parts
/// say more than their text, is a list of its parts.
pub fn to_json(messages: &[Message]) -> Result<Json, String> {
    let mut all = serde_json::to_value(messages).map_err(|e| e.to_string())?;
    for (m, of) in all.as_array_mut().into_iter().flatten().zip(messages) {
        let mut parts = sight::parts(&of.content);
        if parts.len() == of.more.len() {
            for (part, more) in parts.iter_mut().zip(&of.more) {
                let fields = part.as_object_mut().into_iter();
                fields.for_each(|fields| fields.extend(more.clone()));
            }
        } else if !sight::has_pictures(&of.content) {
            continue;
        }
        m["content"] = parts.into();
    }
    Ok(all)
}

/// PaliGemma's prompts, for which its tokenizer has no template: its
/// pictures, `<bos>`, the text and a line's end.
const PALIGEMMA: &str = "{% for m in messages %}{% if m.content is not string %}{% for p in m.content %}\
    {% if p.type == 'image' %}<image>{% endif %}{% endfor %}{% endif %}{% endfor %}{{ bos_token }}\
    {% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}\
    {% if p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}{{ '\n' }}";

pub struct ChatTemplate {
    env: Environment<'static>,
    bos: String,
    eos: String,
    /// The model's own template, or ChatML.
    pub own: bool,
    /// The template as it was written.
    source: String,
}

impl ChatTemplate {
    /// `template` in Jinja, with the tokenizer's BOS and EOS texts.
    pub fn new(template: &str, bos: &str, eos: &str, own: bool) -> Result<Self, String> {
        let mut env = Environment::new();
        // As transformers compiles chat templates: a block tag takes the
        // newline after it and the spaces before it on its line.
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |message: String| -> Result<String, Error> {
                Err(Error::new(ErrorKind::InvalidOperation, message))
            },
        );
        env.add_function("strftime_now", |format: String| -> String {
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            strftime(&format, secs)
        });
        env.add_filter(
            "tojson",
            |v: minijinja::Value, options: Kwargs| -> Result<String, Error> {
                let indent = options.get::<Option<usize>>("indent")?;
                let sort = options.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
                // `ensure_ascii` and `separators` stay at transformers' values.
                Ok(python::dumps(&json(&v)?, indent, sort))
            },
        );
        env.add_filter("string", |v: minijinja::Value| -> Result<String, Error> {
            printed(&v)
        });
        env.set_formatter(|out, state, v| match v.kind() {
            ValueKind::Bool | ValueKind::None | ValueKind::Map | ValueKind::Seq => {
                out.write_str(&printed(v)?).map_err(Error::from)
            }
            _ => minijinja::escape_formatter(out, state, v),
        });
        env.add_template_owned("chat", plain_generation_tags(template))
            .map_err(|e| format!("the chat template does not parse: {e}"))?;
        Ok(Self {
            env,
            bos: bos.to_string(),
            eos: eos.to_string(),
            own,
            source: template.to_string(),
        })
    }

    /// The template's text, which tells how the model writes its tool calls.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// The model folder's template: `chat_template.jinja` (or the older
    /// `chat_template.json` of models that see), else
    /// `tokenizer_config.json`'s `chat_template` (a string, or a list whose
    /// "default" entry is used), else ChatML.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let dir = &crate::tokenizer_dir(dir);
        let config: serde_json::Value = std::fs::read_to_string(dir.join("tokenizer_config.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        let token = |key: &str| -> String {
            match &config[key] {
                serde_json::Value::String(s) => s.clone(),
                v => v["content"].as_str().unwrap_or_default().to_string(),
            }
        };
        let (bos, eos) = (token("bos_token"), token("eos_token"));
        let in_json = || {
            let text = std::fs::read_to_string(dir.join("chat_template.json")).ok()?;
            let json: serde_json::Value = serde_json::from_str(&text).ok()?;
            json["chat_template"].as_str().map(String::from)
        };
        let own = std::fs::read_to_string(dir.join("chat_template.jinja"))
            .ok()
            .or_else(in_json)
            .or_else(|| match &config["chat_template"] {
                serde_json::Value::String(s) => Some(s.clone()),
                serde_json::Value::Array(list) => list
                    .iter()
                    .find(|t| t["name"] == "default")
                    .or(list.first())
                    .and_then(|t| t["template"].as_str())
                    .map(String::from),
                _ => None,
            });
        let model: serde_json::Value = std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        match own {
            Some(t) => Self::new(&t, &bos, &eos, true),
            None if model["model_type"] == "paligemma" => Self::new(PALIGEMMA, &bos, &eos, true),
            None => Self::new(CHATML, &bos, &eos, false),
        }
    }

    /// The prompt for `messages`, ready for the assistant's reply.
    pub fn render(&self, messages: &[Message]) -> Result<String, String> {
        let messages = to_json(messages)?;
        self.render_with(&messages, &[], &serde_json::Map::new())
    }

    /// The prompt for `messages` as JSON, whose content may be a list of
    /// parts (`{"type": "audio"}`), ready for the assistant's reply.
    pub fn render_json(&self, messages: &Json) -> Result<String, String> {
        self.render_with(messages, &[], &serde_json::Map::new())
    }

    /// The prompt for `messages` with the tools the model may call, and the
    /// client's own values for the template (`chat_template_kwargs`).
    pub fn render_with(
        &self,
        messages: &Json,
        tools: &[Json],
        kwargs: &serde_json::Map<String, Json>,
    ) -> Result<String, String> {
        let template = self.env.get_template("chat").map_err(|e| e.to_string())?;
        template
            .render(context! {
                messages => minijinja::Value::from_serialize(messages),
                // None, not undefined, without tools: as transformers.
                tools => (!tools.is_empty()).then(|| minijinja::Value::from_serialize(tools)),
                documents => (),
                add_generation_prompt => true,
                bos_token => &self.bos,
                eos_token => &self.eos,
                ..minijinja::Value::from_serialize(kwargs)
            })
            .map_err(|e| format!("the chat template failed: {e}"))
    }
}

/// A template's value as JSON.
fn json(v: &minijinja::Value) -> Result<Json, Error> {
    serde_json::to_value(v).map_err(|e| Error::new(ErrorKind::BadSerialization, e.to_string()))
}

/// A template's value as Python's `str()` writes it.
fn printed(v: &minijinja::Value) -> Result<String, Error> {
    match v.as_str() {
        Some(s) => Ok(s.to_string()),
        None if v.is_undefined() => Ok(String::new()),
        None => Ok(python::repr(&json(v)?)),
    }
}

/// `template` with transformers' `{% generation %}` and
/// `{% endgeneration %}` as `{% if true %}` and `{% endif %}`, keeping their
/// `-` and `+` markers; everything else as it is.
fn plain_generation_tags(template: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find("{%") {
        out.push_str(&rest[..start]);
        let tag = &rest[start..];
        let Some(end) = tag.find("%}") else {
            out.push_str(tag);
            return out;
        };
        let inner = &tag[2..end];
        let marker = |c: Option<char>| c.filter(|c| matches!(c, '-' | '+'));
        let left = marker(inner.chars().next());
        let inner = &inner[left.map_or(0, char::len_utf8)..];
        let right = marker(inner.chars().last());
        let inner = &inner[..inner.len() - right.map_or(0, char::len_utf8)];
        let plain = match inner.trim() {
            "generation" => Some("if true"),
            "endgeneration" => Some("endif"),
            _ => None,
        };
        match plain {
            Some(statement) => {
                out.push_str("{%");
                out.extend(left);
                out.push(' ');
                out.push_str(statement);
                out.push(' ');
                out.extend(right);
                out.push_str("%}");
            }
            None => out.push_str(&tag[..end + 2]),
        }
        rest = &tag[end + 2..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strftime_writes_dates_as_python_does() {
        // 2026-12-23 14:05:09 UTC, a Wednesday; 2024-03-01, after a leap day
        // (the values Python gives).
        let t = 1_798_034_709;
        assert_eq!(strftime("%Y-%m-%d %H:%M:%S", t), "2026-12-23 14:05:09");
        assert_eq!(
            strftime("%d %b %Y, %A %j %%", t),
            "23 Dec 2026, Wednesday 357 %"
        );
        assert_eq!(
            strftime("%Y-%m-%d %a %j", 1_709_251_200),
            "2024-03-01 Fri 061"
        );
        assert_eq!(strftime("%B %e", 0), "January  1");
    }

    /// The template's output as transformers renders it (its
    /// render_jinja_template, with its generation tags).
    #[test]
    fn generation_tags_render_what_they_hold() {
        let template = "{%- for m in messages -%}\n{{- '<|im_start|>' + m.role + '\\n' -}}\n{%- if m.role == 'assistant' -%}\n    {%- generation -%}\n    {{- m.content | trim -}}\n    {%-endgeneration-%}\n{%- else -%}\n{{- m.content -}}\n{%- endif %}\n<|im_end|>\n{% endfor -%}\n{%- if add_generation_prompt %}<|im_start|>assistant\n{% generation %}{% endgeneration %}{% endif %}";
        let chat = ChatTemplate::new(template, "", "", true).unwrap();
        let messages = [("user", "Hi"), ("assistant", "  Hello!  "), ("user", "Bye")]
            .map(|(role, content)| Message::text(role, content));
        assert_eq!(
            chat.render(&messages).unwrap(),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n"
        );
        // Other statements, and text that only looks like a tag, are kept.
        let kept = "{% if x %}{{ '{%' }} generation {% endif %}{% raw %}%}{% endraw %}";
        assert_eq!(plain_generation_tags(kept), kept);
        assert_eq!(
            plain_generation_tags("{%+ generation -%}a{%endgeneration%}"),
            "{%+ if true -%}a{% endif %}"
        );
    }

    fn messages() -> Vec<Message> {
        vec![
            Message::text("system", "Be brief."),
            Message::text("user", "  Hi!  "),
        ]
    }

    #[test]
    fn content_parts_reach_the_template() {
        let t = ChatTemplate::new(
            "{% for m in messages %}{% for p in m.content %}{% if p.type == 'audio' %}<A>\
             {% else %}{{ p.text }}{% endif %}{% endfor %}{% endfor %}",
            "",
            "",
            true,
        )
        .unwrap();
        let messages = serde_json::json!([{"role": "user", "content": [
            {"type": "text", "text": "hear: "}, {"type": "audio"}]}]);
        assert_eq!(t.render_json(&messages).unwrap(), "hear: <A>");
    }

    #[test]
    fn chatml_is_the_fallback() {
        let t = ChatTemplate::new(CHATML, "", "<|endoftext|>", false).unwrap();
        assert_eq!(
            t.render(&messages()).unwrap(),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n  Hi!  <|im_end|>\n\
             <|im_start|>assistant\n"
        );
    }

    #[test]
    fn hugging_face_templates_get_their_helpers() {
        // In the style of Llama 3's: bos_token, .strip(), raise_exception.
        let source = "{{ bos_token }}{% for m in messages %}\
            {% if m.role not in ['system', 'user', 'assistant'] %}{{ raise_exception('bad role') }}{% endif %}\
            [{{ m.role | upper }}] {{ m.content.strip() }}{{ eos_token }}{% endfor %}\
            {% if add_generation_prompt %}[ASSISTANT] {% endif %}";
        let t = ChatTemplate::new(source, "<s>", "</s>", true).unwrap();
        assert_eq!(
            t.render(&messages()).unwrap(),
            "<s>[SYSTEM] Be brief.</s>[USER] Hi!</s>[ASSISTANT] "
        );
        let bad = vec![Message::text("robot", "x")];
        assert!(t.render(&bad).unwrap_err().contains("bad role"));
    }

    #[test]
    fn a_folder_without_a_template_gets_chatml() {
        let dir = std::env::temp_dir().join(format!("attunellm-chat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"eos_token": {"content": "<|endoftext|>"}}"#,
        )
        .unwrap();
        let t = ChatTemplate::from_dir(&dir).unwrap();
        assert!(!t.own);
        assert!(
            t.render(&messages())
                .unwrap()
                .ends_with("<|im_start|>assistant\n")
        );
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template": [{"name": "default", "template": "{{ messages[0].content }}"}]}"#,
        )
        .unwrap();
        let t = ChatTemplate::from_dir(&dir).unwrap();
        assert!(t.own);
        assert_eq!(t.render(&messages()).unwrap(), "Be brief.");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
