//! Pictures in a chat, on the host's side: from what a client sends (a file
//! in base64, or a link where the server may follow it) to the tokens of the
//! prompt and the patches the model's tower reads.
//!
//! Inside the server a picture stands in its message's text as a mark of
//! characters no text has (`mark`). The chat template gets it as a part of
//! type `image` and writes the model's own sign for it, which `prompt` turns
//! into what the model was trained to read around a picture.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use attunellm_core::{Media, Piece, PieceKind, media_token};
use attunellm_image::PictureReader;
use attunellm_model::SiglipConfig;
use serde_json::{Value, json};

/// Around the number of a picture in a text: private characters, which are
/// taken out of what clients write.
const OPEN: char = '\u{F4A01}';
const CLOSE: char = '\u{F4A02}';

/// The most bytes of a picture's file.
const MOST_BYTES: u64 = 64 << 20;
/// How long a server may take to send one.
const PATIENCE: Duration = Duration::from_secs(20);

/// The place of picture `k` of a request in a message's text.
pub fn mark(k: usize) -> String {
    format!("{OPEN}{k}{CLOSE}")
}

/// A client's text, without characters that would be a mark.
pub fn unmarked(text: &str) -> String {
    text.replace([OPEN, CLOSE], "")
}

/// The pictures marked in `text`, in order.
pub fn marked(text: &str) -> Vec<usize> {
    let after = text.split(OPEN).skip(1);
    after
        .filter_map(|t| t.split_once(CLOSE)?.0.parse().ok())
        .collect()
}

/// Whether any picture is marked in `text`.
pub fn has_pictures(text: &str) -> bool {
    text.contains(OPEN)
}

/// A message's content as the parts a chat template reads: its texts and its
/// pictures.
pub fn parts(text: &str) -> Vec<Value> {
    let said = |t: &str| (!t.is_empty()).then(|| json!({"type": "text", "text": t}));
    let mut pieces = text.split(OPEN);
    let mut parts: Vec<Value> = pieces.next().and_then(said).into_iter().collect();
    for piece in pieces {
        parts.push(json!({"type": "image"}));
        parts.extend(piece.split_once(CLOSE).and_then(|(_, after)| said(after)));
    }
    parts
}

/// A picture ready for the model: its patches, and a number its content is
/// known by while the server runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Shown {
    pub kind: PieceKind,
    pub features: Vec<f32>,
    pub rows: usize,
    pub width: usize,
    pub tokens: usize,
    key: u64,
}

/// How a model wants pictures: how to cut them, and what stands around their
/// tokens in a prompt.
#[derive(Clone, Debug)]
pub struct Sight {
    reader: PictureReader,
    /// Patches on each side of the square that is a token.
    pool: usize,
    /// What the chat template writes for a picture.
    sign: String,
    /// What a prompt holds instead, with one `soft` for all of its tokens.
    written: String,
    soft: u32,
    /// `Media::whole_prompt`.
    whole_prompt: bool,
    /// Whether to fetch pictures from `http` links.
    fetches: bool,
}

/// The base64 alphabet's values.
fn base64_value(b: u8) -> Option<u32> {
    Some(u32::from(match b {
        b'A'..=b'Z' => b - b'A',
        b'a'..=b'z' => b - b'a' + 26,
        b'0'..=b'9' => b - b'0' + 52,
        b'+' | b'-' => 62,
        b'/' | b'_' => 63,
        _ => return None,
    }))
}

/// Bytes from base64, of either alphabet, with or without padding.
pub fn from_base64(text: &str) -> Option<Vec<u8>> {
    let text = text.trim_end_matches(['=', '\n', '\r', ' ']);
    let mut out = Vec::with_capacity(text.len() / 4 * 3 + 2);
    let (mut bits, mut held) = (0u32, 0);
    for b in text.bytes().filter(|b| !b.is_ascii_whitespace()) {
        bits = bits << 6 | base64_value(b)?;
        held += 6;
        if held >= 8 {
            held -= 8;
            out.push((bits >> held) as u8);
        }
    }
    (held < 6).then_some(out)
}

/// The file behind an `image_url`.
fn file(url: &str, fetches: bool) -> Result<Vec<u8>, String> {
    if let Some(data) = url.strip_prefix("data:") {
        let (kind, data) = data.split_once(',').unwrap_or(("", data));
        if !kind.is_empty() && !kind.ends_with(";base64") {
            return Err("a data: link must hold base64".to_string());
        }
        return from_base64(data).ok_or_else(|| "the picture's base64 is broken".to_string());
    }
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("a picture must be a data: or http(s): link".to_string());
    }
    if !fetches {
        return Err(
            "this server fetches no pictures: send them as data: links, or start it with --fetch-pictures"
                .to_string(),
        );
    }
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(PATIENCE))
        .build()
        .new_agent();
    let mut answer = (agent.get(url).call()).map_err(|e| format!("fetching the picture: {e}"))?;
    let mut bytes = Vec::new();
    let mut body = answer.body_mut().as_reader().take(MOST_BYTES + 1);
    (body.read_to_end(&mut bytes)).map_err(|e| format!("fetching the picture: {e}"))?;
    if bytes.len() as u64 > MOST_BYTES {
        return Err(format!("a picture of more than {} MB", MOST_BYTES >> 20));
    }
    Ok(bytes)
}

impl Sight {
    /// How the model in `dir` wants pictures; None for one that reads text
    /// alone.
    pub fn open(
        dir: &Path,
        encode: impl Fn(&str) -> Option<Vec<u32>>,
    ) -> Result<Option<Self>, String> {
        let read = |name: &str| std::fs::read_to_string(dir.join(name));
        let config = crate::sight_config(dir).map_err(|e| e.to_string())?;
        let Some(eye) = SiglipConfig::from_json(&config).map_err(|e| e.to_string())? else {
            return Ok(None);
        };
        let settings = read("preprocessor_config.json").or_else(|_| read("processor_config.json"));
        let side = json!({"height": eye.image_size, "width": eye.image_size});
        let settings = match settings {
            Ok(text) => text,
            // What the family's processors do by themselves.
            Err(_) => json!({"size": side, "resample": if eye.normed { 2 } else { 3 }}).to_string(),
        };
        let reader = PictureReader::from_json(&settings, eye.patch_size);
        let reader = reader.map_err(|e| format!("the picture settings: {e}"))?;
        if reader.size != attunellm_image::Size::Square(eye.image_size) {
            return Err(format!(
                "pictures of {:?} for a tower of {} pixels a side",
                reader.size, eye.image_size
            ));
        }
        let (sign, written, soft) = if eye.normed {
            (
                "<start_of_image>",
                "\n\n<start_of_image><image_soft_token><end_of_image>\n\n",
                "<image_soft_token>",
            )
        } else {
            ("<image>", "<image>", "<image>")
        };
        let soft = match encode(soft).as_deref() {
            Some([one]) => *one,
            _ => return Err(format!("the tokenizer has no `{soft}`")),
        };
        Ok(Some(Self {
            reader,
            pool: eye.pool,
            sign: sign.to_string(),
            written: written.to_string(),
            soft,
            whole_prompt: eye.whole_prompt,
            fetches: false,
        }))
    }

    /// The same, which fetches pictures from `http` links if so told.
    pub fn fetching(self, fetches: bool) -> Self {
        Self { fetches, ..self }
    }

    /// The token that stands for a picture's in a vocabulary.
    pub fn soft(&self) -> u32 {
        self.soft
    }

    /// The picture behind an `image_url`, cut for the model.
    pub fn show(&self, url: &str) -> Result<Shown, String> {
        self.read(&file(url, self.fetches)?)
    }

    /// The picture in a file, cut for the model.
    pub fn read(&self, file: &[u8]) -> Result<Shown, String> {
        // Keyed afresh in every process, so that no client can make a picture
        // that takes another's place in the prefix cache.
        static KEY: OnceLock<RandomState> = OnceLock::new();
        let patches = self.reader.read(file).map_err(|e| e.to_string())?;
        let rows = patches.wide * patches.high;
        Ok(Shown {
            kind: PieceKind::Picture {
                wide: patches.wide,
                high: patches.high,
            },
            rows,
            width: patches.values.len() / rows.max(1),
            tokens: rows / (self.pool * self.pool),
            features: patches.values,
            key: KEY.get_or_init(RandomState::new).hash_one(file),
        })
    }

    /// The tokens of a prompt whose text has the template's sign for each of
    /// `pictures`, and the media they stand for.
    pub fn prompt<E: std::fmt::Display>(
        &self,
        text: &str,
        pictures: &[Arc<Shown>],
        encode: impl Fn(&str) -> Result<Vec<u32>, E>,
    ) -> Result<(Vec<u32>, Option<Media>), String> {
        let encode = |text: &str| encode(text).map_err(|e| e.to_string());
        if pictures.is_empty() {
            return Ok((encode(text)?, None));
        }
        let ids = encode(&text.replace(&self.sign, &self.written))?;
        let places = ids.iter().filter(|&&t| t == self.soft).count();
        if places != pictures.len() {
            return Err(format!(
                "{} pictures, and the prompt has places for {places}",
                pictures.len()
            ));
        }
        let more: usize = pictures.iter().map(|p| p.tokens).sum();
        let mut all = Vec::with_capacity(ids.len() + more);
        let mut media = Media {
            whole_prompt: self.whole_prompt,
            ..Media::default()
        };
        let mut next = pictures.iter();
        for id in ids {
            let Some(p) = (id == self.soft).then(|| next.next()).flatten() else {
                all.push(id);
                continue;
            };
            media.pieces.push(Piece {
                kind: p.kind,
                from: media.features.len(),
                rows: p.rows,
                width: p.width,
                at: all.len(),
                tokens: p.tokens,
            });
            media.features.extend_from_slice(&p.features);
            all.extend((0..p.tokens).map(|i| media_token(p.key, i)));
        }
        Ok((all, Some(media)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_keeps_its_place_in_a_text() {
        let said = format!("look {} and {}", mark(0), mark(12));
        assert_eq!(marked(&said), [0, 12]);
        assert_eq!(
            json!(parts(&said)),
            json!([{"type": "text", "text": "look "}, {"type": "image"},
                   {"type": "text", "text": " and "}, {"type": "image"}])
        );
        assert!(has_pictures(&said) && !has_pictures("plain"));
        assert_eq!(unmarked(&said), "look 0 and 12");
        assert!(marked("none").is_empty());
    }

    #[test]
    fn base64_of_both_alphabets_is_read() {
        assert_eq!(from_base64("TWFu").unwrap(), b"Man");
        assert_eq!(from_base64("TWE=").unwrap(), b"Ma");
        assert_eq!(from_base64("TQ").unwrap(), b"M");
        assert_eq!(from_base64("-_+/").unwrap(), from_base64("+/-_").unwrap());
        assert_eq!(from_base64("T!").map(|_| ()), None);
        assert_eq!(from_base64("TWFuT"), None);
    }

    #[test]
    fn links_are_followed_only_where_allowed() {
        assert_eq!(file("data:image/png;base64,TWFu", false).unwrap(), b"Man");
        assert_eq!(file("data:TWFu", false).unwrap(), b"Man");
        assert!(file("data:image/svg+xml,<svg/>", false).is_err());
        assert!(file("file:///etc/passwd", true).is_err());
        let refused = file("http://localhost/a.png", false).unwrap_err();
        assert!(refused.contains("--fetch-pictures"), "{refused}");
    }
}
