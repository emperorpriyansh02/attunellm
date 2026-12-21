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

pub struct TextStream {
    tokenizer: Arc<dyn TextTokenizer + Send + Sync>,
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
    stopped: bool,
}

impl TextStream {
    /// Empty stop strings are ignored.
    pub fn new(tokenizer: Arc<dyn TextTokenizer + Send + Sync>, stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let hold = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            tokenizer,
            ids: Vec::new(),
            prefix: 0,
            read: 0,
            text: String::new(),
            sent: 0,
            stops,
            hold,
            stopped: false,
        }
    }

    /// True once a stop string has appeared: nothing more comes out.
    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// Adds one token and returns the text that is now certain, possibly
    /// empty.
    pub fn push(&mut self, token: u32) -> Result<String, TokenizerError> {
        if self.stopped {
            return Ok(String::new());
        }
        self.ids.push(token);
        let before = self.tokenizer.decode(&self.ids[self.prefix..self.read])?;
        let after = self.tokenizer.decode(&self.ids[self.prefix..])?;
        if after.len() > before.len()
            && after.is_char_boundary(before.len())
            && after.starts_with(&before)
            && !after.ends_with('\u{FFFD}')
        {
            self.text.push_str(&after[before.len()..]);
            self.prefix = self.read;
            self.read = self.ids.len();
        }
        Ok(self.release(false))
    }

    /// Ends the stream: whatever was held back, up to a stop string.
    pub fn finish(&mut self) -> Result<String, TokenizerError> {
        if !self.stopped && self.read < self.ids.len() {
            // Tokens that never made a whole character: take what they make.
            let before = self.tokenizer.decode(&self.ids[self.prefix..self.read])?;
            let after = self.tokenizer.decode(&self.ids[self.prefix..])?;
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
        if self.stopped {
            return String::new();
        }
        // A stop string can only start within `hold` bytes before what is new.
        let from = floor_char(&self.text, self.sent.saturating_sub(self.hold));
        let found = self
            .stops
            .iter()
            .filter_map(|s| self.text[from..].find(s.as_str()).map(|at| from + at))
            .min();
        let end = match found {
            Some(at) => {
                self.stopped = true;
                at
            }
            None if all => self.text.len(),
            None => {
                let keep = self
                    .stops
                    .iter()
                    .map(|s| partial_stop(&self.text, s))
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

/// The length of the longest end of `text` that is the start of `stop`
/// (and not all of it): text that may yet become `stop`.
fn partial_stop(text: &str, stop: &str) -> usize {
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

    #[test]
    fn unfinished_bytes_at_the_end_come_out_as_replacement() {
        let mut s = stream(&[]);
        assert_eq!(s.push(b'a' as u32).unwrap(), "a");
        assert_eq!(s.push(0xE2).unwrap(), ""); // the first byte of €
        assert_eq!(s.finish().unwrap(), "\u{FFFD}");
    }
}
