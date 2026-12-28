//! Turning a stream of token ids into a stream of text, for the server.
//!
//! Decoding one token at a time is wrong: a character can take several
//! tokens (UTF-8 bytes split across byte-level tokens), and some tokenizers
//! change a token's text depending on the one before. So the text is decoded
//! from a short window of recent tokens and only the part that grew, and
//! ends in a whole character, is handed out.
//!
//! Stop strings end the text where they first appear and are not part of
//! it. Text that could still turn into a stop string is held back until it
//! either does or cannot.

use std::sync::Arc;

use attunellm_core::{TextTokenizer, TokenizerError};

/// Prompt tokens that open a stream's window, as vLLM's detokenizer keeps
/// 5 before the new ones (INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET), one
/// more for a character split over the prompt's last bytes.
const PROMPT_WINDOW: usize = 6;

pub struct TextStream {
    tokenizer: Arc<dyn TextTokenizer + Send + Sync>,
    /// Leave special tokens out of the text.
    skip_special: bool,
    ids: Vec<u32>,
    /// `ids[prefix..read]` is the window decoded last time.
    prefix: usize,
    read: usize,
    /// Every character decoded so far.
    text: String,
    /// How much of `text` has been handed out.
    sent: usize,
    stops: Vec<String>,
    /// The longest stop string, in bytes: how far back a new one can start.
    hold: usize,
    /// The stop string that ended it.
    stopped: Option<usize>,
    /// Leave the stop string in the text.
    include_stop: bool,
    /// Tokens before which no stop string counts, and where in `text` the
    /// search for one begins.
    min_tokens: usize,
    search_from: usize,
}

impl TextStream {
    /// Empty stop strings are ignored.
    pub fn new(tokenizer: Arc<dyn TextTokenizer + Send + Sync>, stops: Vec<String>) -> Self {
        Self::with_prompt(tokenizer, stops, &[])
    }

    /// A stream that continues `prompt`: its last tokens open the window, so
    /// the first new token decodes as it does after them. SentencePiece
    /// decoders strip the space of the first token they see, so a new word
    /// (▁word) decoded alone would lose its space.
    pub fn with_prompt(
        tokenizer: Arc<dyn TextTokenizer + Send + Sync>,
        stops: Vec<String>,
        prompt: &[u32],
    ) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let hold = stops.iter().map(String::len).max().unwrap_or(0);
        let tail = &prompt[prompt.len().saturating_sub(PROMPT_WINDOW)..];
        Self {
            tokenizer,
            skip_special: false,
            ids: tail.to_vec(),
            prefix: 0,
            read: tail.len(),
            text: String::new(),
            sent: 0,
            stops,
            hold,
            stopped: None,
            include_stop: false,
            min_tokens: 0,
            search_from: 0,
        }
    }

    /// The same stream, with special tokens (`<|im_end|>`) left out of the
    /// text or, as at first, kept.
    pub fn skip_special(mut self, skip: bool) -> Self {
        self.skip_special = skip;
        self
    }

    /// The same stream, with the stop string that ends it in its text.
    pub fn include_stop(mut self, include: bool) -> Self {
        self.include_stop = include;
        self
    }

    /// The same stream, whose first `n` tokens no stop string ends.
    pub fn min_tokens(mut self, n: usize) -> Self {
        self.min_tokens = n;
        self
    }

    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        decode(self.tokenizer.as_ref(), ids, self.skip_special)
    }

    /// True once a stop string has appeared: nothing more comes out.
    pub fn stopped(&self) -> bool {
        self.stopped.is_some()
    }

    /// The stop string that ended it, if one did.
    pub fn stop(&self) -> Option<&str> {
        self.stopped.map(|i| self.stops[i].as_str())
    }

    /// Adds one token and returns the text that is now certain, possibly
    /// empty.
    pub fn push(&mut self, token: u32) -> Result<String, TokenizerError> {
        if self.stopped() {
            return Ok(String::new());
        }
        self.ids.push(token);
        let before = self.decode(&self.ids[self.prefix..self.read])?;
        let after = self.decode(&self.ids[self.prefix..])?;
        if self.skip_special && after == before && !before.is_empty() {
            // A special token left out: drop it, or a model that repeats one
            // for ever would make the window longer with each.
            self.ids.pop();
        } else if after.len() > before.len()
            && after.is_char_boundary(before.len())
            && after.starts_with(&before)
            && !after.ends_with('\u{FFFD}')
        {
            self.text.push_str(&after[before.len()..]);
            self.prefix = self.read;
            self.read = self.ids.len();
        }
        if self.min_tokens > 0 {
            self.min_tokens -= 1;
            self.search_from = self.text.len();
        }
        Ok(self.release(false))
    }

    /// Ends the stream: whatever was held back, up to a stop string.
    pub fn finish(&mut self) -> Result<String, TokenizerError> {
        if !self.stopped() && self.read < self.ids.len() {
            // Tokens that never made a whole character: take what they make.
            let before = self.decode(&self.ids[self.prefix..self.read])?;
            let after = self.decode(&self.ids[self.prefix..])?;
            if after.len() > before.len() && after.is_char_boundary(before.len()) {
                self.text.push_str(&after[before.len()..]);
            }
            self.read = self.ids.len();
        }
        Ok(self.release(true))
    }

    /// Hands out the text that can no longer become part of a stop string;
    /// all of it when `all`.
    fn release(&mut self, all: bool) -> String {
        if self.stopped() {
            return String::new();
        }
        // A stop string can only start within `hold` bytes before what is new.
        let from =
            floor_char(&self.text, self.sent.saturating_sub(self.hold)).max(self.search_from);
        let found = self
            .stops
            .iter()
            .enumerate()
            .filter_map(|(i, s)| self.text[from..].find(s.as_str()).map(|at| (from + at, i)))
            .min();
        let end = match found {
            Some((at, i)) => {
                self.stopped = Some(i);
                at + if self.include_stop {
                    self.stops[i].len()
                } else {
                    0
                }
            }
            None if all => self.text.len(),
            None => {
                let keep = self
                    .stops
                    .iter()
                    .map(|s| partial(&self.text[self.search_from..], s))
                    .max()
                    .unwrap_or(0);
                (self.text.len() - keep).max(self.sent)
            }
        };
        let out = self.text[self.sent..end].to_string();
        self.sent = end;
        out
    }
}

fn decode(
    tokenizer: &dyn TextTokenizer,
    ids: &[u32],
    skip_special: bool,
) -> Result<String, TokenizerError> {
    if skip_special {
        tokenizer.decode_text(ids)
    } else {
        tokenizer.decode(ids)
    }
}

/// One token's text as it reads inside a sentence, for log-probabilities.
/// Decoded alone, a SentencePiece word loses its space (`▁true` and `true`
/// would both read "true"), so this is what a second copy of it adds.
pub fn token_text(tokenizer: &dyn TextTokenizer, id: u32) -> Result<String, TokenizerError> {
    let one = tokenizer.decode(&[id])?;
    let two = tokenizer.decode(&[id, id])?;
    Ok(match two.strip_prefix(one.as_str()) {
        Some(added) if !added.is_empty() => added.to_string(),
        _ => one,
    })
}

/// The length of the longest end of `text` that is the start of `stop`
/// (and not all of it): text that may yet become `stop`.
pub(super) fn partial(text: &str, stop: &str) -> usize {
    (1..stop.len())
        .rev()
        .find(|&k| stop.is_char_boundary(k) && text.ends_with(&stop[..k]))
        .unwrap_or(0)
}

/// The largest char boundary at or below `at`.
fn floor_char(s: &str, mut at: usize) -> usize {
    while !s.is_char_boundary(at) {
        at -= 1;
    }
    at
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// One token per byte: ids are bytes, so a character of several UTF-8
    /// bytes takes several tokens, as in byte-level BPE.
    pub(crate) struct Bytes;

    impl TextTokenizer for Bytes {
        fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
            Ok(text.bytes().map(u32::from).collect())
        }
        fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
            let bytes: Vec<u8> = ids.iter().map(|&i| i as u8).collect();
            Ok(String::from_utf8_lossy(&bytes).into_owned())
        }
    }

    fn stream(stops: &[&str]) -> TextStream {
        TextStream::new(
            Arc::new(Bytes),
            stops.iter().map(|s| s.to_string()).collect(),
        )
    }

    /// Feeds `text` byte by byte; returns every piece handed out, then the rest.
    fn feed(s: &mut TextStream, text: &str) -> (Vec<String>, String) {
        let pieces = text.bytes().map(|b| s.push(b as u32).unwrap()).collect();
        (pieces, s.finish().unwrap())
    }

    #[test]
    fn characters_split_over_tokens_come_out_whole() {
        let mut s = stream(&[]);
        let (pieces, rest) = feed(&mut s, "aé€😀b");
        // é is 2 bytes, € 3 and 😀 4: the first bytes give nothing.
        assert_eq!(pieces, ["a", "", "é", "", "", "€", "", "", "", "😀", "b"]);
        assert_eq!(rest, "");
    }

    #[test]
    fn a_stop_string_ends_the_text_before_it() {
        let mut s = stream(&["\n\n", "END"]);
        let (pieces, rest) = feed(&mut s, "one two\n\nthree");
        assert_eq!(pieces.concat() + &rest, "one two");
        assert!(s.stopped());
        // Nothing after the stop, however much is fed.
        assert_eq!(s.push(b'x' as u32).unwrap(), "");
    }

    #[test]
    fn text_that_might_become_a_stop_string_waits() {
        let mut s = stream(&["STOP"]);
        let pieces: Vec<String> = "abST".bytes().map(|b| s.push(b as u32).unwrap()).collect();
        // "S" and then "ST" could be the start of "STOP", so they wait.
        assert_eq!(pieces, ["a", "b", "", ""]);
        assert_eq!(s.push(b'X' as u32).unwrap(), "STX"); // it was not
        assert_eq!(s.finish().unwrap(), "");
    }

    #[test]
    fn the_earliest_stop_string_wins() {
        let mut s = stream(&["cd", "bcd"]);
        let (pieces, rest) = feed(&mut s, "abcde");
        assert_eq!(pieces.concat() + &rest, "a");
    }

    #[test]
    fn a_stop_string_inside_a_multibyte_run_is_found() {
        let mut s = stream(&["€"]);
        let (pieces, rest) = feed(&mut s, "x€y");
        assert_eq!(pieces.concat() + &rest, "x");
        assert!(s.stopped());
    }

    /// vLLM's TRUTH strings (tests/tokenizers_/test_detokenize.py): plain
    /// English, a long sentence, Chinese, Burmese (bytes that split inside
    /// characters), special tokens next to text; and emoji, and runs of spaces.
    const TRUTH: [&str; 7] = [
        "Hello here, this is a simple test",
        "vLLM is a high-throughput and memory-efficient inference and serving engine for LLMs. It is designed to be used in production environments, where inference and serving",
        "我很感谢你的热情",
        "ပုံပြင်လေးပြောပြပါ်",
        "Some text with adjacent special tokens <|endoftext|><|im_end|>other text<|im_end|>",
        "emoji 😀👍🏽 and flags 🇮🇳 mixed with text",
        "spaces   between\twords\n\nand lines ",
    ];

    /// A tokenizer.json written to a fresh folder and loaded as the server
    /// loads one.
    fn load(name: &str, json: serde_json::Value) -> Arc<attunellm_tokenizer::HfTokenizer> {
        // A folder per call: tests run side by side, and one must not read
        // a file another is writing.
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "attunellm-text-{name}-{}-{call}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tokenizer.json");
        std::fs::write(&path, json.to_string()).unwrap();
        let tokenizer = attunellm_tokenizer::HfTokenizer::from_file(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        Arc::new(tokenizer)
    }

    fn special(id: u32, content: &str) -> serde_json::Value {
        serde_json::json!({"id": id, "content": content, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true})
    }

    /// GPT-2's byte-level BPE in small: the 256 byte symbols, a few merges
    /// (so some tokens hold several characters) and two special tokens.
    fn byte_level() -> Arc<attunellm_tokenizer::HfTokenizer> {
        // GPT-2's bytes_to_unicode: printable bytes stand for themselves,
        // the rest map to code points from 256 on.
        let mut symbols = Vec::new();
        let mut extra = 0;
        for b in 0u32..256 {
            let printable =
                (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            symbols.push(if printable {
                char::from_u32(b).unwrap()
            } else {
                extra += 1;
                char::from_u32(255 + extra).unwrap()
            });
        }
        let mut vocab = serde_json::Map::new();
        for (i, c) in symbols.iter().enumerate() {
            vocab.insert(c.to_string(), i.into());
        }
        let merges = ["Ġ t", "h e", "Ġt he", "Ġ a", "i n", "e r", "Ġ s", "Ġ w"];
        for (i, m) in merges.iter().enumerate() {
            vocab.insert(m.replace(' ', ""), (256 + i).into());
        }
        let n = 256 + merges.len() as u32;
        let byte_level = serde_json::json!({"type": "ByteLevel", "add_prefix_space": false,
            "trim_offsets": true, "use_regex": true});
        load(
            "bytelevel",
            serde_json::json!({
                "version": "1.0", "truncation": null, "padding": null,
                "added_tokens": [special(n, "<|endoftext|>"), special(n + 1, "<|im_end|>")],
                "normalizer": null, "pre_tokenizer": byte_level, "post_processor": null,
                "decoder": byte_level,
                "model": {"type": "BPE", "dropout": null, "unk_token": null,
                    "continuing_subword_prefix": null, "end_of_word_suffix": null,
                    "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                    "vocab": vocab, "merges": merges},
            }),
        )
    }

    /// Llama 2's and Mistral's SentencePiece in small: spaces as ▁, unknown
    /// characters as byte tokens (<0xE6>…), and a decoder that strips the
    /// first space of what it decodes.
    fn sentencepiece() -> Arc<attunellm_tokenizer::HfTokenizer> {
        let mut vocab = serde_json::Map::new();
        for (i, t) in ["<unk>", "<s>", "</s>"].iter().enumerate() {
            vocab.insert(t.to_string(), i.into());
        }
        for b in 0..256 {
            vocab.insert(format!("<0x{b:02X}>"), (3 + b).into());
        }
        let mut next = 259;
        for c in std::iter::once('▁').chain((33u8..=126).map(char::from)) {
            vocab.insert(c.to_string(), next.into());
            next += 1;
        }
        let merges = [
            "▁ t", "h e", "▁t he", "▁ a", "i n", "e r", "▁ s", "▁ w", "▁ ▁",
        ];
        for m in merges {
            vocab.insert(m.replace(' ', ""), next.into());
            next += 1;
        }
        load(
            "sentencepiece",
            serde_json::json!({
                "version": "1.0", "truncation": null, "padding": null,
                "added_tokens": [special(0, "<unk>"), special(1, "<s>"), special(2, "</s>"),
                    special(next, "<|endoftext|>"), special(next + 1, "<|im_end|>")],
                "normalizer": {"type": "Sequence", "normalizers": [
                    {"type": "Prepend", "prepend": "▁"},
                    {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]},
                "pre_tokenizer": null, "post_processor": null,
                "decoder": {"type": "Sequence", "decoders": [
                    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                    {"type": "ByteFallback"}, {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
                "model": {"type": "BPE", "dropout": null, "unk_token": "<unk>",
                    "continuing_subword_prefix": null, "end_of_word_suffix": null,
                    "fuse_unk": true, "byte_fallback": true, "ignore_merges": false,
                    "vocab": vocab, "merges": merges},
            }),
        )
    }

    /// vLLM's test_decode_streaming: the text streamed for `ids[prompt..]`,
    /// one token at a time after a prompt of `ids[..prompt]`, is what
    /// decoding the whole and dropping the prompt's text gives.
    fn check_streaming(
        tok: Arc<attunellm_tokenizer::HfTokenizer>,
        what: &str,
        ids: &[u32],
        prompt: usize,
    ) -> bool {
        let whole = tok.decode(ids).unwrap();
        let before = tok.decode(&ids[..prompt]).unwrap();
        if !whole.starts_with(&before) {
            // The prompt ends inside a character (its text ends in U+FFFD):
            // no prompt a person sends does.
            return false;
        }
        let want = &whole[before.len()..];
        let mut s = TextStream::with_prompt(tok.clone(), Vec::new(), &ids[..prompt]);
        let mut got = String::new();
        for &t in &ids[prompt..] {
            got.push_str(&s.push(t).unwrap());
        }
        got.push_str(&s.finish().unwrap());
        assert_eq!(got, want, "{what}, prompt of {prompt} tokens");
        true
    }

    #[test]
    fn streamed_text_is_the_whole_decode_for_every_tokenizer_and_prompt() {
        for (name, tok) in [
            ("byte-level", byte_level()),
            ("sentencepiece", sentencepiece()),
        ] {
            for truth in TRUTH {
                let ids = tok.encode_plain(truth).unwrap();
                assert!(ids.len() > 2, "{name}: {truth}");
                let half = tok
                    .encode_plain(&truth[..truth.floor_char_boundary(truth.len() / 2)])
                    .unwrap()
                    .len();
                let checked = [0, 1, half.min(ids.len() - 1), ids.len() - 1]
                    .into_iter()
                    .filter(|&prompt| {
                        check_streaming(tok.clone(), &format!("{name}: {truth:?}"), &ids, prompt)
                    })
                    .count();
                assert!(
                    checked >= 2,
                    "{name}: {truth:?}: only {checked} prompt cuts"
                );
            }
        }
    }

    /// The case vLLM's test_sentencepiece_leading_space_preserved guards: a
    /// SentencePiece word after the prompt starts with a space (▁word), and
    /// decoding it alone would strip that space.
    #[test]
    fn a_new_word_after_the_prompt_keeps_its_space() {
        let tok = sentencepiece();
        let ids = tok.encode_plain("Say hello world").unwrap();
        let prompt = tok.encode_plain("Say").unwrap().len();
        let mut s = TextStream::with_prompt(tok.clone(), Vec::new(), &ids[..prompt]);
        let mut got = String::new();
        for &t in &ids[prompt..] {
            got.push_str(&s.push(t).unwrap());
        }
        got.push_str(&s.finish().unwrap());
        assert_eq!(got, " hello world");
        // Without the prompt the first word loses its space: what the server
        // streamed before it passed the prompt in.
        let mut alone = TextStream::new(tok.clone(), Vec::new());
        let mut lost = String::new();
        for &t in &ids[prompt..] {
            lost.push_str(&alone.push(t).unwrap());
        }
        lost.push_str(&alone.finish().unwrap());
        assert_eq!(lost, "hello world");
    }

    /// vLLM's test_sentencepiece_leading_space_preserved and
    /// test_whitespace_run_tokens_stay_distinct: tokens that differ only by
    /// their space keep different texts, or they would collide as keys.
    #[test]
    fn a_tokens_own_text_keeps_its_space() {
        for tok in [byte_level(), sentencepiece()] {
            let ids = tok.encode_plain("x the").unwrap();
            let the = *ids.last().unwrap();
            assert_eq!(token_text(tok.as_ref(), the).unwrap(), " the");
            let end = tok.token_id("<|im_end|>").unwrap();
            assert_eq!(token_text(tok.as_ref(), end).unwrap(), "<|im_end|>");
        }
        let tok = sentencepiece();
        let text = |t: &str| token_text(tok.as_ref(), tok.token_id(t).unwrap()).unwrap();
        assert_eq!(
            (text("▁"), text("▁▁"), text("he")),
            (" ".into(), "  ".into(), "he".into())
        );
        // A lone byte of a character reads as the replacement character.
        assert_eq!(text("<0xE2>"), "\u{FFFD}");
    }

    /// vLLM's skip_special_tokens=True: the text is the whole decode without
    /// them, and a run of them does not make the window grow.
    #[test]
    fn special_tokens_are_left_out_when_asked() {
        for tok in [byte_level(), sentencepiece()] {
            let end = tok.token_id("<|im_end|>").unwrap();
            let prompt = tok.encode_plain("Say").unwrap();
            let mut new = tok.encode_plain("x hello").unwrap()[prompt.len().min(1)..].to_vec();
            new.splice(1..1, [end; 50]);
            new.extend([end; 50]);
            let mut s =
                TextStream::with_prompt(tok.clone(), Vec::new(), &prompt).skip_special(true);
            let mut got = String::new();
            for &t in &new {
                got.push_str(&s.push(t).unwrap());
                assert!(s.ids.len() < 25, "the window holds {} tokens", s.ids.len());
            }
            got.push_str(&s.finish().unwrap());
            let all = [prompt.clone(), new.clone()].concat();
            let whole = tok.decode_text(&all).unwrap();
            assert_eq!(got, whole[tok.decode_text(&prompt).unwrap().len()..]);
            assert!(got.ends_with("hello") && !got.contains('<'), "{got:?}");
        }
    }

    /// Real tokenizers, on a machine that has them: a folder per tokenizer
    /// (each with tokenizer.json), joined by `:` in ATTUNELLM_TOKENIZERS.
    #[test]
    #[ignore = "needs ATTUNELLM_TOKENIZERS: folders of real tokenizers"]
    fn streamed_text_is_the_whole_decode_for_real_tokenizers() {
        let dirs = std::env::var("ATTUNELLM_TOKENIZERS").expect("ATTUNELLM_TOKENIZERS");
        for dir in dirs.split(':').filter(|d| !d.is_empty()) {
            let tok = Arc::new(
                attunellm_tokenizer::HfTokenizer::from_file(format!("{dir}/tokenizer.json"))
                    .unwrap(),
            );
            for truth in TRUTH {
                let ids = tok.encode_plain(truth).unwrap();
                let half = tok
                    .encode_plain(&truth[..truth.floor_char_boundary(truth.len() / 2)])
                    .unwrap()
                    .len();
                for prompt in [0, 1, half.min(ids.len() - 1), ids.len() - 1] {
                    check_streaming(tok.clone(), &format!("{dir}: {truth:?}"), &ids, prompt);
                }
            }
            println!("{dir}: {} texts streamed as decoded", TRUTH.len());
        }
    }

    #[test]
    fn unfinished_bytes_at_the_end_come_out_as_replacement() {
        let mut s = stream(&[]);
        assert_eq!(s.push(b'a' as u32).unwrap(), "a");
        assert_eq!(s.push(0xE2).unwrap(), ""); // the first byte of €
        assert_eq!(s.finish().unwrap(), "\u{FFFD}");
    }
}
