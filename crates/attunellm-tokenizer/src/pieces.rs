//! What each token of a vocabulary adds to a text, as bytes.

use std::collections::HashMap;

use attunellm_core::{TokenText, TokenizerError};
use serde_json::Value;

/// How a vocabulary writes its tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Spelling {
    /// GPT-2's: a printable character for every byte.
    ByteLevel,
    /// SentencePiece's: `▁` for a space, `<0x0A>` for a byte.
    Metaspace,
}

impl Spelling {
    /// From a `tokenizer.json`'s decoder.
    fn of(decoder: &Value) -> Option<Self> {
        match decoder["type"].as_str()? {
            "ByteLevel" => Some(Self::ByteLevel),
            "Metaspace" | "ByteFallback" => Some(Self::Metaspace),
            "Sequence" => decoder["decoders"].as_array()?.iter().find_map(Self::of),
            _ => None,
        }
    }
}

/// GPT-2's table: the byte each character stands for.
fn byte_chars() -> HashMap<char, u8> {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut others = 256u32..;
    (0..=255u8)
        .map(|b| {
            let c = if printable(b) {
                Some(b as char)
            } else {
                others.next().and_then(char::from_u32)
            };
            (c.unwrap_or_default(), b)
        })
        .collect()
}

/// `<0x0A>` as its byte.
fn byte_token(token: &str) -> Option<u8> {
    let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
    (hex.len() == 2).then(|| u8::from_str_radix(hex, 16).ok())?
}

/// Every token's text, from a `tokenizer.json`.
pub fn token_texts(file: &Value) -> Result<Vec<Option<TokenText>>, TokenizerError> {
    let spelling = Spelling::of(&file["decoder"]).ok_or_else(|| {
        TokenizerError("structured output needs a byte-level or SentencePiece vocabulary".into())
    })?;
    let chars = byte_chars();
    let bytes = |token: &str| match spelling {
        // Characters outside the table are not the vocabulary's own.
        Spelling::ByteLevel => token
            .chars()
            .map(|c| chars.get(&c).copied())
            .collect::<Option<Vec<u8>>>()
            .unwrap_or_else(|| token.into()),
        Spelling::Metaspace => match byte_token(token) {
            Some(b) => vec![b],
            None => token.replace('\u{2581}', " ").into_bytes(),
        },
    };
    let mut out = Vec::new();
    let mut put = |id: u64, text: TokenText| {
        let id = id as usize;
        if out.len() <= id {
            out.resize(id + 1, None);
        }
        out[id] = Some(text);
    };
    match &file["model"]["vocab"] {
        Value::Object(vocab) => {
            for (token, id) in vocab {
                if let Some(id) = id.as_u64().filter(|&id| id < u32::MAX.into()) {
                    put(id, TokenText::Bytes(bytes(token)));
                }
            }
        }
        // A unigram model's: (token, score), in the order of the ids.
        Value::Array(vocab) => {
            for (id, entry) in vocab.iter().enumerate() {
                let token = entry[0].as_str().unwrap_or_default();
                put(id as u64, TokenText::Bytes(bytes(token)));
            }
        }
        _ => return Err(TokenizerError("the tokenizer has no vocabulary".into())),
    }
    // Added tokens stand as they are written.
    for token in file["added_tokens"].as_array().into_iter().flatten() {
        let id = token["id"].as_u64().filter(|&id| id < u32::MAX.into());
        let (Some(id), Some(content)) = (id, token["content"].as_str()) else {
            continue;
        };
        put(
            id,
            if token["special"] == true {
                TokenText::Special(content.into())
            } else {
                TokenText::Bytes(content.into())
            },
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HfTokenizer;
    use attunellm_core::TextTokenizer;

    /// The bytes of a text's tokens, put together, are the text.
    #[test]
    fn tokens_bytes_put_together_are_the_text() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        for file in ["tiny_tokenizer.json"] {
            let t = HfTokenizer::from_file(dir.join(file)).unwrap();
            let texts = t.token_texts().unwrap();
            for text in [
                "Hello, world!\n\t x",
                "caf\u{e9} \u{65e5}\u{672c} \u{1f600}",
            ] {
                let mut bytes = Vec::new();
                let ids = t.encode_plain(text).unwrap();
                for &id in &ids {
                    match texts[id as usize].as_ref().unwrap() {
                        TokenText::Bytes(b) => bytes.extend(b),
                        TokenText::Special(s) => bytes.extend(s.bytes()),
                    }
                }
                // What the vocabulary cannot write is lost in decoding too.
                let decoded = t.decode(&ids).unwrap();
                assert_eq!(String::from_utf8_lossy(&bytes), decoded, "{file}");
            }
        }
    }

    #[test]
    fn sentencepiece_writes_spaces_and_bytes_its_own_way() {
        assert_eq!(byte_token("<0x0A>"), Some(10));
        assert_eq!(byte_token("<0x0AB>"), None);
        assert_eq!(byte_token("a"), None);
        let gemma = serde_json::json!({"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"}]});
        assert_eq!(Spelling::of(&gemma), Some(Spelling::Metaspace));
        assert_eq!(
            Spelling::of(&serde_json::json!({"type": "WordPiece"})),
            None
        );
    }

    #[test]
    fn every_byte_has_its_own_character() {
        let table = byte_chars();
        assert_eq!(table.len(), 256);
        assert_eq!(
            (table[&'\u{120}'], table[&'\u{10a}'], table[&'a']),
            (b' ', b'\n', b'a')
        );
    }
}
