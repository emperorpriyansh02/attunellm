//! Chat messages to a prompt, with the model's own chat template: the Jinja
//! template Hugging Face ships in `chat_template.jinja` or in
//! `tokenizer_config.json`, rendered as transformers renders it (messages,
//! `add_generation_prompt`, `bos_token`, `eos_token`, `raise_exception`,
//! Python string methods such as `.strip()`, `{% break %}` and
//! `{% continue %}`, and its whitespace rules: trim_blocks and
//! lstrip_blocks). A model without a template
//! gets ChatML.
//!
//! transformers' own tags `{% generation %}` and `{% endgeneration %}`
//! (Qwen3-ASR's template has them) mark the assistant's tokens for training
//! and render what they hold as it is: here they are `{% if true %}` and
//! `{% endif %}`, with the same whitespace control.

use std::path::Path;

use minijinja::{Environment, Error, ErrorKind, context};
use serde::Serialize;

/// The template a model gets when it ships none: ChatML.
pub const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n\
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

/// One message, as the template sees it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

pub struct ChatTemplate {
    env: Environment<'static>,
    bos: String,
    eos: String,
    /// The model's own template, or ChatML.
    pub own: bool,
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
        env.add_template_owned("chat", plain_generation_tags(template))
            .map_err(|e| format!("the chat template does not parse: {e}"))?;
        Ok(Self {
            env,
            bos: bos.to_string(),
            eos: eos.to_string(),
            own,
        })
    }

    /// The model folder's template: `chat_template.jinja`, else
    /// `tokenizer_config.json`'s `chat_template` (a string, or a list whose
    /// "default" entry is used), else ChatML.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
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
        let own = std::fs::read_to_string(dir.join("chat_template.jinja"))
            .ok()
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
        match own {
            Some(t) => Self::new(&t, &bos, &eos, true),
            None => Self::new(CHATML, &bos, &eos, false),
        }
    }

    /// The prompt for `messages`, ready for the assistant's reply.
    pub fn render(&self, messages: &[Message]) -> Result<String, String> {
        self.render_json(&serde_json::to_value(messages).map_err(|e| e.to_string())?)
    }

    /// The prompt for `messages` as JSON, whose content may be a list of
    /// parts (`{"type": "audio"}`), ready for the assistant's reply.
    pub fn render_json(&self, messages: &serde_json::Value) -> Result<String, String> {
        let template = self.env.get_template("chat").map_err(|e| e.to_string())?;
        template
            .render(context! {
                messages => minijinja::Value::from_serialize(messages),
                add_generation_prompt => true,
                bos_token => &self.bos,
                eos_token => &self.eos,
            })
            .map_err(|e| format!("the chat template failed: {e}"))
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

    /// The template's output as transformers renders it (its
    /// render_jinja_template, with its generation tags).
    #[test]
    fn generation_tags_render_what_they_hold() {
        let template = "{%- for m in messages -%}\n{{- '<|im_start|>' + m.role + '\\n' -}}\n{%- if m.role == 'assistant' -%}\n    {%- generation -%}\n    {{- m.content | trim -}}\n    {%-endgeneration-%}\n{%- else -%}\n{{- m.content -}}\n{%- endif %}\n<|im_end|>\n{% endfor -%}\n{%- if add_generation_prompt %}<|im_start|>assistant\n{% generation %}{% endgeneration %}{% endif %}";
        let chat = ChatTemplate::new(template, "", "", true).unwrap();
        let messages = [("user", "Hi"), ("assistant", "  Hello!  "), ("user", "Bye")].map(
            |(role, content)| Message {
                role: role.into(),
                content: content.into(),
            },
        );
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
            Message {
                role: "system".into(),
                content: "Be brief.".into(),
            },
            Message {
                role: "user".into(),
                content: "  Hi!  ".into(),
            },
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
        let bad = vec![Message {
            role: "robot".into(),
            content: "x".into(),
        }];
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
