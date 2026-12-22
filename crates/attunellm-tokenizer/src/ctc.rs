//! A character vocabulary for CTC models (wav2vec2's `vocab.json` with
//! `Wav2Vec2CTCTokenizer`): ids to characters, the word delimiter to a
//! space. The ids come already collapsed (repeats merged, blanks dropped by
//! the model's greedy decoding), so nothing is merged again here: "ll" stays.

use std::collections::HashMap;

use attunellm_core::TokenizerError;
use serde_json::Value;

/// One language's characters.
#[derive(Clone, Debug)]
pub struct CtcVocab {
    pieces: Vec<String>,
    pad: Option<u32>,
    delimiter: Option<u32>,
}

impl CtcVocab {
    /// From `vocab.json` (character → id) and `tokenizer_config.json` (its
    /// pad and word delimiter tokens). MMS keeps a vocabulary per language
    /// (language → character → id): `language` picks one ("eng" if none).
    pub fn from_json(
        vocab_json: &str,
        tokenizer_config: Option<&str>,
        language: Option<&str>,
    ) -> Result<Self, TokenizerError> {
        let err = |e: String| TokenizerError(format!("vocab.json: {e}"));
        let v: Value = serde_json::from_str(vocab_json).map_err(|e| err(e.to_string()))?;
        let obj = v
            .as_object()
            .ok_or_else(|| err("not an object".to_string()))?;
        // Nested by language when its values are objects.
        let table = if obj.values().all(Value::is_object) && !obj.is_empty() {
            let lang = language.unwrap_or("eng");
            obj.get(lang)
                .and_then(Value::as_object)
                .ok_or_else(|| err(format!("no vocabulary for the language {lang}")))?
        } else {
            obj
        };
        let mut by_id: HashMap<u32, String> = HashMap::new();
        for (piece, id) in table {
            let id = id
                .as_u64()
                .ok_or_else(|| err(format!("the id of {piece:?} is not a number")))?;
            by_id.insert(id as u32, piece.clone());
        }
        let n = by_id.keys().max().map_or(0, |m| m + 1) as usize;
        let pieces: Vec<String> = (0..n as u32)
            .map(|i| by_id.get(&i).cloned().unwrap_or_default())
            .collect();
        let cfg: Value = tokenizer_config
            .and_then(|t| serde_json::from_str(t).ok())
            .unwrap_or(Value::Null);
        let token = |key: &str, default: &str| {
            let name = match &cfg[key] {
                Value::String(s) => s.clone(),
                Value::Object(o) => o
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or(default)
                    .to_string(),
                _ => default.to_string(),
            };
            pieces.iter().position(|p| *p == name).map(|i| i as u32)
        };
        Ok(Self {
            pad: token("pad_token", "<pad>"),
            delimiter: token("word_delimiter_token", "|"),
            pieces,
        })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// The text of collapsed CTC ids, as `Wav2Vec2CTCTokenizer.decode`
    /// gives it: padding left out, the word delimiter a space, the ends
    /// trimmed.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        for &id in ids {
            if Some(id) == self.pad {
                continue;
            }
            if Some(id) == self.delimiter {
                out.push(' ');
            } else if let Some(p) = self.pieces.get(id as usize) {
                out.push_str(p);
            }
        }
        out.trim().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_collapsed_ids_without_merging_them_again() {
        let v = CtcVocab::from_json(r#"{"<pad>":0,"|":1,"h":2,"e":3,"l":4,"o":5}"#, None, None)
            .unwrap();
        assert_eq!(v.decode(&[2, 3, 4, 4, 5, 1, 2, 5, 1]), "hello ho");
        assert_eq!(v.decode(&[0, 2]), "h");
    }

    #[test]
    fn picks_a_language_of_a_nested_vocabulary() {
        let text = r#"{"eng":{"<pad>":0,"|":1,"a":2},"hin":{"<pad>":0,"|":1,"क":2}}"#;
        assert_eq!(
            CtcVocab::from_json(text, None, None).unwrap().decode(&[2]),
            "a"
        );
        assert_eq!(
            CtcVocab::from_json(text, None, Some("hin"))
                .unwrap()
                .decode(&[2, 1, 2]),
            "क क"
        );
        assert!(CtcVocab::from_json(text, None, Some("xyz")).is_err());
    }
}
