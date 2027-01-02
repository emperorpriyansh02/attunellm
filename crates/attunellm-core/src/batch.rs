//! Many sequences at once: the `BatchLanguageModel` port and the
//! `generate_batch` use case.
//!
//! Each step feeds a chunk of tokens for every sequence in the batch: one
//! token for a sequence that is generating, several for a prompt being read
//! in (chunked prefill). The model returns one result per chunk, for the
//! position after its last token.

use crate::backend::AttentionKernel;
use crate::generate::GenerateError;
use crate::half::Precision;
use crate::prefix::PageMove;
use crate::rank::{RankPlan, Ranked};
use crate::sampling::SamplingParams;
use crate::scheduler::{Event, Request, Scheduler, SchedulerConfig};
use crate::tune::{AttentionPlan, KernelCheck};

/// Input a model reads besides its tokens, such as an audio clip's
/// features: `frames` rows of `bins` values, frame-major.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Media {
    pub features: Vec<f32>,
    pub frames: usize,
    pub bins: usize,
    /// The pictures and clips of a chat, each in place of tokens of its own
    /// (`media_token`s), in the prompt's order; their features follow one
    /// another in `features`. None: one clip for the whole prompt, which is
    /// then read in one step.
    pub pieces: Vec<Piece>,
    /// Every token of the prompt sees all of it, text too (PaliGemma): it is
    /// read in one step, and no other prompt can use its pages.
    pub whole_prompt: bool,
    /// A piece may be read in parts, by several steps: its tokens see only
    /// those before them (Mistral, whose pictures are longer than a step).
    pub splits: bool,
    /// Pictures take places and not turns (Qwen): a token of one turns by its
    /// place down and across, in squares of so many patches a side, and the
    /// text after it goes on from the longer side. So the sequence's later
    /// steps need the media too. 0: a token after another.
    pub places: usize,
}

impl Media {
    /// The positions rotary turns the sequence's tokens from `from` to `to`
    /// by, for media with `places`: three a token (time, down, across), the
    /// same three for one of a text. Whether any of them differ.
    pub fn place(&self, from: usize, to: usize, out: &mut Vec<u32>) -> bool {
        let (mut less, mut differ) = (0, false);
        let mut pieces = self.pieces.iter().peekable();
        for at in from..to {
            // The pictures behind it take their longer side's places.
            while let Some(p) = pieces.peek().filter(|p| p.end() <= at) {
                less += p.tokens
                    - self
                        .sides(p)
                        .map_or(p.tokens, |[high, wide]| high.max(wide));
                pieces.next();
            }
            let inside = pieces.peek().filter(|p| p.at <= at);
            match inside.and_then(|p| Some((p, self.sides(p)?))) {
                Some((p, [_, wide])) => {
                    let (start, i) = (p.at - less, at - p.at);
                    out.extend([start, start + i / wide, start + i % wide].map(|x| x as u32));
                    differ = true;
                }
                None => out.extend([(at - less) as u32; 3]),
            }
        }
        differ
    }

    /// A picture's squares down and across.
    fn sides(&self, p: &Piece) -> Option<[usize; 2]> {
        match p.kind {
            PieceKind::Picture { wide, high } if self.places > 0 => {
                Some([high, wide].map(|n| (n / self.places).max(1)))
            }
            _ => None,
        }
    }
}

/// What a piece of media is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceKind {
    /// Patches of a picture, `wide` of them across and `high` down.
    Picture { wide: usize, high: usize },
    /// Frames of sound.
    Sound,
}

/// A picture or clip whose rows take the places of `tokens` tokens from
/// position `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub kind: PieceKind,
    /// Its features: `rows` rows of `width` values from `from`.
    pub from: usize,
    pub rows: usize,
    pub width: usize,
    pub at: usize,
    pub tokens: usize,
    /// What its content is known by (`media_token`'s): a tower that made its
    /// rows for the step before need not make them again.
    pub key: u64,
}

impl Piece {
    /// The position after its last token.
    pub fn end(&self) -> usize {
        self.at + self.tokens
    }

    /// Whether any of its tokens is at a position from `from` to before `to`.
    pub fn meets(&self, from: usize, to: usize) -> bool {
        self.at < to && from < self.end()
    }
}

impl Media {
    /// None, for a prompt that is read whole and kept to itself all the same.
    pub fn whole_prompt() -> Self {
        Self {
            features: Vec::new(),
            frames: 0,
            bins: 0,
            pieces: Vec::new(),
            whole_prompt: true,
            splits: false,
            places: 0,
        }
    }

    /// Whether the whole prompt is read in one step and kept to itself.
    pub fn private(&self) -> bool {
        self.whole_prompt || self.pieces.is_empty()
    }

    /// The most of `n` tokens from position `from` that split no piece that
    /// must be whole: 0 if the one there is longer.
    pub fn unsplit(&self, from: usize, n: usize) -> usize {
        let to = from + n;
        if self.splits {
            return n;
        }
        match self.pieces.iter().find(|p| p.at < to && to < p.end()) {
            Some(p) => p.at.max(from) - from,
            None => n,
        }
    }
}

/// The bit that sets a piece's tokens apart from the vocabulary's.
const MEDIA_BIT: u32 = 1 << 31;

/// Token `i` of a piece whose content is known by `key`: no token of any
/// vocabulary, the same for the same content only, so that the prefix cache
/// holds its pages like those of text.
pub fn media_token(key: u64, i: usize) -> u32 {
    // SplitMix64's mixing of the key and the place.
    let mut z = key.wrapping_add((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z >> 33) as u32 | MEDIA_BIT
}

/// Whether `token` stands for part of a piece of media.
pub fn is_media_token(token: u32) -> bool {
    token & MEDIA_BIT != 0
}

/// One sequence's part in a step: `tokens` at positions `pos, pos + 1, …`.
#[derive(Clone, Copy, Debug)]
pub struct SeqChunk<'a> {
    pub tokens: &'a [u32],
    /// The position of the first token in its sequence.
    pub pos: usize,
    /// The sequence's KV pages; they must cover every position of the chunk.
    pub pages: &'a [u32],
    /// Its pages for the layers with a sliding window, for a model that keeps
    /// those apart (`near_pages`): as many entries as `pages`, of which those
    /// the window does not reach stand for nothing. `None`: the model takes
    /// each of `pages` modulo its near pages, which holds for a caller whose
    /// sequences' pages follow one another, with the whole cache to itself.
    pub near: Option<&'a [u32]>,
    /// The sequence's place for state of its own (a recurrent layer's), below
    /// `max_batch`: the same for every chunk of the sequence while it runs,
    /// and no other running sequence's. A chunk at position 0 starts the
    /// state afresh.
    pub slot: usize,
    /// The sequence's media: one without pieces (an encoder-decoder model's
    /// input) with its chunk at position 0 only, one with pieces with every
    /// chunk that holds tokens of any. A chunk holds a piece's last tokens
    /// with any of its tokens: all of them, or those after cached ones.
    pub media: Option<&'a Media>,
    /// How many of the sequence's first tokens are its prompt: the row at
    /// position `prompt_len - 1` gives the first generated token (Whisper
    /// suppresses some tokens there). 0 when not known.
    pub prompt_len: usize,
    /// How many of its last tokens a result is wanted after: 1, or more for a
    /// chunk that ends with a draft (a model that `checks_drafts`).
    pub outs: usize,
}

/// Rows of the model's last step for its head to read, one sequence's, one
/// after another, and how many tokens to guess after them.
#[derive(Clone, Copy, Debug)]
pub struct HeadAsk<'a> {
    /// The first of them among the step's rows.
    pub row: usize,
    /// The token that follows each: as many as rows.
    pub next: &'a [u32],
    /// The first one's position.
    pub pos: usize,
    /// The sequence's pages, with room for the guesses but the last.
    pub pages: &'a [u32],
    /// Its near pages, as in `SeqChunk`.
    pub near: Option<&'a [u32]>,
    /// 0 to read alone.
    pub guesses: usize,
}

/// Pages a model keeps apart for its layers with a sliding window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NearLayout {
    pub pages: usize,
    /// The longest window, in tokens.
    pub window: usize,
}

impl NearLayout {
    /// The most near pages `batch` sequences hold in a step of `tokens` with
    /// this window: what each one's window reaches, with a page begun at
    /// either end and one to copy the start of another from, and the step's
    /// own tokens.
    pub fn for_batch(&self, batch: usize, tokens: usize, page_size: usize) -> usize {
        batch * (self.window / page_size + 3) + tokens.div_ceil(page_size)
    }
}

/// How a block is to be written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockAsk {
    /// With the block's place in its text, what all its random numbers come
    /// from.
    pub seed: u64,
    /// Take the likeliest tokens, not ones drawn.
    pub greedy: bool,
}

/// A model that runs many sequences per step over a paged KV cache.
pub trait BatchLanguageModel {
    fn vocab_size(&self) -> usize;

    /// Tokens per KV page.
    fn page_size(&self) -> usize;

    /// KV pages in the whole cache.
    fn total_pages(&self) -> usize;

    /// The most chunks (sequences) in one step.
    fn max_batch(&self) -> usize;

    /// The most tokens in one step, all chunks together.
    fn max_tokens(&self) -> usize;

    /// The most tokens one sequence can hold.
    fn max_context(&self) -> usize;

    /// Feeds every chunk and returns, for each, the greedy token after its
    /// last token, in the same order: after each of its last `outs` tokens,
    /// for a chunk that wants more. No step wants more than `max_batch` in
    /// all.
    fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], GenerateError>;

    /// Like `step`, but returns each chunk's logits for the position after
    /// its last token: one row of `vocab_size` per chunk (or `outs` rows).
    fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], GenerateError>;

    /// Like `step_logits`, but only the most likely tokens of each row come
    /// back, as `plan` (an ask a row) has it: see
    /// `Backend::rank_rows`. False, having done nothing, for a model that
    /// cannot.
    fn step_ranked(
        &mut self,
        _chunks: &[SeqChunk<'_>],
        _plan: &RankPlan,
        _out: &mut Ranked,
    ) -> Result<bool, GenerateError> {
        Ok(false)
    }

    /// Row `row` of the last `step_ranked`'s logits, the plan's edits made.
    fn row_logits(&mut self, _row: usize) -> Result<&[f32], GenerateError> {
        Err(GenerateError::Model(
            "this model ranks no logits".to_string(),
        ))
    }

    /// Whether a chunk may want more than one result (`SeqChunk::outs`), and
    /// its last tokens be fed again at the same positions with others in
    /// their place: speculative decoding needs both. State that cannot go
    /// back (a recurrent layer's) rules it out.
    fn checks_drafts(&self) -> bool {
        false
    }

    /// Whether the model has a head that drafts for it from its own states
    /// (EAGLE-3's): `draft_ahead` runs it.
    fn has_head(&self) -> bool {
        false
    }

    /// The head reads the asked rows of the last step and guesses what comes
    /// after them: each ask's guesses, one ask after another, go into `out`.
    /// It should read every row whose next token is known, prompts' too: what
    /// it did not read makes its later guesses worse, though nothing else.
    fn draft_ahead(
        &mut self,
        _asks: &[HeadAsk<'_>],
        _out: &mut Vec<u32>,
    ) -> Result<(), GenerateError> {
        Err(GenerateError::Model(
            "this model has no head that drafts".to_string(),
        ))
    }

    /// For a model whose prompt is read by an encoder, in one step: the token
    /// its answer begins after. It follows the prompt, as its last token, and
    /// `max_context` leaves it out.
    fn starts_answer(&self) -> Option<u32> {
        None
    }

    /// Whether the model writes its text a block of tokens at a time, not one
    /// after another (DiffusionGemma): then its steps are `step_blocks`.
    fn writes_blocks(&self) -> bool {
        false
    }

    /// Feeds every chunk, and for each with an ask writes the block of tokens
    /// that follows it: `out` gets one an ask, in the order of the chunks.
    fn step_blocks(
        &mut self,
        _chunks: &[SeqChunk<'_>],
        _asks: &[Option<BlockAsk>],
        _out: &mut Vec<Vec<u32>>,
    ) -> Result<(), GenerateError> {
        Err(GenerateError::Model(
            "this model writes no blocks".to_string(),
        ))
    }

    /// The most chunks carrying media in one step (each runs the model's
    /// encoder): unlimited for a model that takes none.
    fn max_media(&self) -> usize {
        usize::MAX
    }

    /// Whether the model keeps state per sequence besides its KV pages (a
    /// recurrent layer's). Such a model can start a sequence after pages
    /// cached for another only from a snapshot of the state there
    /// (`state_places`); without places, prefix reuse is off for it.
    fn recurrent(&self) -> bool {
        false
    }

    /// Places for snapshots of a sequence's state, numbered from `max_batch`
    /// on, after the slots of running sequences.
    fn state_places(&self) -> usize {
        0
    }

    /// For each `(from, to)` in order, the whole state of slot or place
    /// `from` copied to `to`.
    fn copy_states(&mut self, _pairs: &[(usize, usize)]) -> Result<(), GenerateError> {
        Err(GenerateError::Model(
            "this model has no state to copy".to_string(),
        ))
    }

    /// Whether `copy_pages` works: a sequence may then start from part of a
    /// cached page, copied to a page of its own.
    fn copies_pages(&self) -> bool {
        false
    }

    /// For each `(from, to)`, every layer's keys and values of KV page
    /// `from` copied to page `to`.
    fn copy_pages(&mut self, _pairs: &[(u32, u32)]) -> Result<(), GenerateError> {
        Err(GenerateError::Model(
            "this model cannot copy KV pages".to_string(),
        ))
    }

    /// The pages the model keeps apart for its layers with a sliding window,
    /// if it does: a sequence then needs only those its window reaches.
    fn near_pages(&self) -> Option<NearLayout> {
        None
    }

    /// `copy_pages` for the near pages, which that leaves alone.
    fn copy_near_pages(&mut self, _pairs: &[(u32, u32)]) -> Result<(), GenerateError> {
        Err(GenerateError::Model(
            "this model keeps no near pages".to_string(),
        ))
    }

    /// Pages the model can keep in the host's memory, beside its cache.
    fn host_pages(&self) -> usize {
        0
    }

    /// Makes these copies between the cache and the host's memory, in order.
    fn move_pages(&mut self, _moves: &[PageMove]) -> Result<(), GenerateError> {
        Err(GenerateError::Model(
            "this model keeps no pages in the host's memory".to_string(),
        ))
    }

    /// The attention kernels the model's device offers.
    fn attention_kernels(&self) -> Vec<AttentionKernel> {
        vec![AttentionKernel::Reference]
    }

    /// Which kernel runs decode steps and which runs steps with prompt chunks.
    fn set_attention_plan(&mut self, _plan: AttentionPlan) {}

    fn attention_plan(&self) -> AttentionPlan {
        AttentionPlan::default()
    }

    /// The plan to use without measuring; the tuner leaves it only for a
    /// kernel that is clearly faster.
    fn default_attention_plan(&self) -> AttentionPlan {
        AttentionPlan::default()
    }

    /// The longest sliding window of the model's attention layers, if any
    /// slides.
    fn attention_window(&self) -> Option<usize> {
        None
    }

    /// Feeds `chunks` as `step` does, with the reference attention, and at
    /// every attention layer also runs each of `kernels` on the inputs the
    /// reference had, as a step planned on that kernel would (fallbacks
    /// included). Returns, for each kernel, how far its outputs were from
    /// the reference's: the `worst_head` of all layers. `None` if the model
    /// cannot do this.
    fn compare_attention(
        &mut self,
        _chunks: &[SeqChunk<'_>],
        _kernels: &[AttentionKernel],
    ) -> Result<Option<Vec<KernelCheck>>, GenerateError> {
        Ok(None)
    }

    /// How the model stores its weights and KV cache.
    fn precision(&self) -> Precision {
        Precision::default()
    }

    /// Turns the recording and replay of decode steps as device graphs on
    /// or off, where the device has graphs.
    fn set_graphs(&mut self, _on: bool) {}

    /// Whether decode steps may be replayed from graphs.
    fn graphs_enabled(&self) -> bool {
        false
    }
}

/// Greedy generation for every prompt, many at a time (continuous batching
/// with chunked prefill). Returns each prompt's new tokens, in the order of
/// `prompts`.
pub fn generate_batch(
    model: &mut dyn BatchLanguageModel,
    prompts: &[Vec<u32>],
    max_new: usize,
    stop: &[u32],
) -> Result<Vec<Vec<u32>>, GenerateError> {
    let mut results = vec![Vec::new(); prompts.len()];
    if max_new == 0 {
        return Ok(results);
    }
    let mut scheduler = Scheduler::new(SchedulerConfig::for_model(model));
    for (id, prompt) in prompts.iter().enumerate() {
        scheduler.submit(Request {
            id,
            prompt: prompt.clone(),
            max_new,
            stop: stop.to_vec(),
            sampling: SamplingParams::default(),
            media: None,
        })?;
    }
    while !scheduler.is_idle() {
        for event in scheduler.step(model)? {
            if let Event::Finished { id, tokens, .. } = event {
                results[*id] = tokens.clone();
            }
        }
    }
    Ok(results)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A fake batched model: after token t it predicts (t + 1) mod vocab. It
    /// checks every chunk's pages, and that positions arrive in order.
    pub(crate) struct Counter {
        pub vocab: usize,
        pub max_batch: usize,
        pub max_tokens: usize,
        pub pages: usize,
        pub biggest_batch: usize,
        pub biggest_step: usize,
        pub steps: usize,
        /// Tokens fed over every step.
        pub fed: usize,
        /// Checks slots as a recurrent model needs them: every chunk not at
        /// position 0 continues where its slot's last chunk ended.
        pub recurrent: bool,
        /// Places for snapshots after the slots (`with_places`), which make
        /// the next token depend on the state.
        places: Option<usize>,
        /// Snapshots saved and restored.
        pub saved: usize,
        pub restored: usize,
        /// Per slot and place, how many tokens its state has seen and their
        /// hash, which a recurrent model's next token depends on.
        states: Vec<Option<(usize, u64)>>,
        /// The most chunks with media in a step.
        pub max_media: usize,
        /// Per step, each chunk with media: (position, prompt length, frames).
        pub media_steps: Vec<Vec<(usize, usize, usize)>>,
        /// `step_logits` gives every token a score from 0 to 3 drawn from the
        /// chunk's last token and position, so sampling has real choices and
        /// a sequence's logits depend on nothing else in the batch.
        pub spread: bool,
        /// It ranks its logits, and how many whole rows were asked for since.
        pub ranks: bool,
        pub whole_rows: usize,
        /// With a KV cache, each page slot's token: every chunk writes its
        /// tokens there and predicts from every token before it (read back
        /// through its pages), so a page holding the wrong tokens shows. The
        /// model then copies pages.
        pub kv: Option<Vec<u32>>,
        /// Near pages, with each slot's token: every row must find there the
        /// tokens its window reaches.
        pub near: Option<(NearLayout, Vec<u32>)>,
        out: Vec<u32>,
        logits: Vec<f32>,
    }

    impl Counter {
        pub fn new(max_batch: usize, pages: usize) -> Self {
            Self {
                vocab: 100,
                max_batch,
                max_tokens: max_batch.max(8),
                pages,
                biggest_batch: 0,
                biggest_step: 0,
                steps: 0,
                fed: 0,
                recurrent: false,
                places: None,
                saved: 0,
                restored: 0,
                states: vec![None; max_batch],
                max_media: usize::MAX,
                media_steps: Vec::new(),
                spread: false,
                ranks: false,
                whole_rows: 0,
                kv: None,
                near: None,
                out: Vec::new(),
                logits: Vec::new(),
            }
        }

        /// A recurrent model with `places` for snapshots, whose next token
        /// depends on every token before it.
        pub fn with_places(mut self, places: usize) -> Self {
            self.recurrent = true;
            self.places = Some(places);
            self.states = vec![None; self.max_batch + places];
            self
        }

        fn run(&mut self, chunks: &[SeqChunk<'_>]) {
            let tokens: usize = chunks.iter().map(|c| c.tokens.len()).sum();
            assert!(chunks.len() <= self.max_batch, "batch too large");
            assert!(tokens <= self.max_tokens, "step too large");
            self.biggest_batch = self.biggest_batch.max(chunks.len());
            self.biggest_step = self.biggest_step.max(tokens);
            self.steps += 1;
            self.fed += tokens;
            self.out.clear();
            self.media_steps.push(
                chunks
                    .iter()
                    .filter_map(|c| c.media.map(|m| (c.pos, c.prompt_len, m.frames)))
                    .collect(),
            );
            let mut seen = vec![false; self.max_batch];
            for c in chunks {
                assert!(
                    c.slot < self.max_batch,
                    "slot {} of {}",
                    c.slot,
                    self.max_batch
                );
                assert!(!seen[c.slot], "slot {} twice in a step", c.slot);
                seen[c.slot] = true;
                let before = match self.states[c.slot] {
                    Some((end, hash)) if self.recurrent && c.pos > 0 => {
                        assert_eq!(end, c.pos, "slot {} jumped", c.slot);
                        hash
                    }
                    None if self.recurrent && c.pos > 0 => panic!("slot {} has no state", c.slot),
                    _ => 0,
                };
                let hash = c
                    .tokens
                    .iter()
                    .fold(before, |h, &t| (h * 31 + u64::from(t) + 1) % 1_000_003);
                self.states[c.slot] = Some((c.pos + c.tokens.len(), hash));
                let last = c.pos + c.tokens.len() - 1;
                assert!(c.pages.len() > last / 4, "pages do not cover {last}");
                if let (Some((layout, held)), Some(pages)) = (&mut self.near, c.near) {
                    let slot = |p: usize| pages[p / 4] as usize * 4 + p % 4;
                    for (k, &t) in c.tokens.iter().enumerate() {
                        held[slot(c.pos + k)] = t;
                    }
                    let kv = self.kv.as_mut().expect("near pages beside whole ones");
                    for (k, &t) in c.tokens.iter().enumerate() {
                        kv[c.pages[(c.pos + k) / 4] as usize * 4 + (c.pos + k) % 4] = t;
                    }
                    for p in (c.pos + 1).saturating_sub(layout.window)..=last {
                        let whole = kv[c.pages[p / 4] as usize * 4 + p % 4];
                        assert_eq!(held[slot(p)], whole, "near position {p} of {last}");
                    }
                }
                if let Some(kv) = &mut self.kv {
                    let slot = |p: usize| c.pages[p / 4] as usize * 4 + p % 4;
                    for (k, &t) in c.tokens.iter().enumerate() {
                        kv[slot(c.pos + k)] = t;
                    }
                    let mut sum = 0u64;
                    for p in 0..=last {
                        let t = kv[slot(p)];
                        assert_ne!(t, u32::MAX, "position {p} was never written");
                        sum = (sum * 31 + u64::from(t)) % 1_000_003;
                    }
                    self.out.push((sum % self.vocab as u64) as u32);
                    continue;
                }
                if self.places.is_some() {
                    self.out.push((hash % self.vocab as u64) as u32);
                    continue;
                }
                self.out
                    .push((c.tokens[c.tokens.len() - 1] + 1) % self.vocab as u32);
            }
        }
    }

    impl BatchLanguageModel for Counter {
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn page_size(&self) -> usize {
            4
        }
        fn total_pages(&self) -> usize {
            self.pages
        }
        fn max_batch(&self) -> usize {
            self.max_batch
        }
        fn max_tokens(&self) -> usize {
            self.max_tokens
        }
        fn max_context(&self) -> usize {
            64
        }
        fn max_media(&self) -> usize {
            self.max_media
        }
        fn copies_pages(&self) -> bool {
            self.kv.is_some()
        }
        fn recurrent(&self) -> bool {
            self.recurrent
        }
        fn state_places(&self) -> usize {
            self.places.unwrap_or(0)
        }
        fn copy_states(&mut self, pairs: &[(usize, usize)]) -> Result<(), GenerateError> {
            for &(from, to) in pairs {
                assert!(self.states[from].is_some(), "{from} holds no state");
                self.states[to] = self.states[from];
                match to < self.max_batch {
                    true => self.restored += 1,
                    false => self.saved += 1,
                }
            }
            Ok(())
        }
        fn near_pages(&self) -> Option<NearLayout> {
            self.near.as_ref().map(|n| n.0)
        }
        fn copy_near_pages(&mut self, pairs: &[(u32, u32)]) -> Result<(), GenerateError> {
            let (_, held) = self.near.as_mut().expect("near pages");
            for &(from, to) in pairs {
                let (from, to) = (from as usize * 4, to as usize * 4);
                held.copy_within(from..from + 4, to);
            }
            Ok(())
        }
        fn copy_pages(&mut self, pairs: &[(u32, u32)]) -> Result<(), GenerateError> {
            let kv = self.kv.as_mut().expect("copies only with a KV cache");
            for &(from, to) in pairs {
                let (from, to) = (from as usize * 4, to as usize * 4);
                kv.copy_within(from..from + 4, to);
            }
            Ok(())
        }
        fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], GenerateError> {
            self.run(chunks);
            Ok(&self.out)
        }
        fn step_ranked(
            &mut self,
            chunks: &[SeqChunk<'_>],
            plan: &RankPlan,
            out: &mut Ranked,
        ) -> Result<bool, GenerateError> {
            use crate::rank::{LISTED, rank_row};
            if !self.ranks {
                return Ok(false);
            }
            self.step_logits(chunks)?;
            assert_eq!(plan.asks.len(), chunks.len());
            out.resize(plan.asks.len());
            for e in &plan.edits {
                let x = &mut self.logits[e.at as usize];
                *x = e.apply(*x);
            }
            for (r, a) in plan.asks.iter().enumerate() {
                let mask = plan.mask(r, self.vocab);
                out.heads[r] = rank_row(
                    &self.logits[r * self.vocab..][..self.vocab],
                    a.sharpness,
                    mask,
                    &mut out.lists[r * LISTED..][..LISTED],
                );
            }
            Ok(true)
        }
        fn row_logits(&mut self, row: usize) -> Result<&[f32], GenerateError> {
            self.whole_rows += 1;
            Ok(&self.logits[row * self.vocab..][..self.vocab])
        }
        fn step_logits(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[f32], GenerateError> {
            self.run(chunks);
            self.logits.clear();
            if self.spread {
                for c in chunks {
                    let (last, pos) = (c.tokens[c.tokens.len() - 1], c.pos + c.tokens.len());
                    let mut state = (last as u64) << 32 | pos as u64;
                    for _ in 0..self.vocab {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        self.logits
                            .push((state >> 40) as f32 / (1u64 << 24) as f32 * 3.0);
                    }
                }
                return Ok(&self.logits);
            }
            // Logits that all but certainly pick the token `step` would.
            for &t in &self.out {
                let mut row = vec![0.0; self.vocab];
                row[t as usize] = 100.0;
                self.logits.extend(row);
            }
            Ok(&self.logits)
        }
    }

    #[test]
    fn a_picture_takes_places_and_the_text_goes_on_from_its_longer_side() {
        // Two words, a picture of 2 × 3 squares, a word, one of 2 × 1, a word.
        let picture = |wide: usize, high: usize, at| Piece {
            kind: PieceKind::Picture {
                wide: 2 * wide,
                high: 2 * high,
            },
            from: 0,
            rows: 4 * wide * high,
            width: 1,
            at,
            tokens: wide * high,
            key: 0,
        };
        let media = Media {
            pieces: vec![picture(3, 2, 2), picture(1, 2, 9)],
            places: 2,
            ..Media::default()
        };
        let mut all = Vec::new();
        assert!(media.place(0, 12, &mut all));
        let want = [
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
            [2, 2, 3],
            [2, 2, 4],
            [2, 3, 2],
            [2, 3, 3],
            [2, 3, 4],
            [5, 5, 5],
            [6, 6, 6],
            [6, 7, 6],
            [8, 8, 8],
        ];
        assert_eq!(all, want.concat());
        // A part of it says the same.
        let mut part = Vec::new();
        assert!(media.place(5, 9, &mut part));
        assert_eq!(part, want[5..9].concat());
        part.clear();
        assert!(!media.place(11, 14, &mut part));
        assert_eq!(part, [8, 8, 8, 9, 9, 9, 10, 10, 10]);
    }

    #[test]
    fn each_prompt_gets_its_own_continuation() {
        let mut m = Counter::new(8, 16);
        let out =
            generate_batch(&mut m, &[vec![3, 4], vec![10], vec![50, 51, 52]], 3, &[]).unwrap();
        assert_eq!(out, vec![vec![5, 6, 7], vec![11, 12, 13], vec![53, 54, 55]]);
    }

    #[test]
    fn waiting_prompts_take_the_place_of_finished_ones() {
        let mut m = Counter::new(2, 16);
        let prompts: Vec<Vec<u32>> = (0..5).map(|i| vec![i * 10]).collect();
        let out = generate_batch(&mut m, &prompts, 2, &[]).unwrap();
        assert_eq!(out[4], vec![41, 42]);
        assert_eq!(m.biggest_batch, 2);
    }

    #[test]
    fn a_stop_token_ends_one_sequence_and_keeps_the_token() {
        let mut m = Counter::new(8, 16);
        let out = generate_batch(&mut m, &[vec![7], vec![20]], 4, &[9]).unwrap();
        assert_eq!(out, vec![vec![8, 9], vec![21, 22, 23, 24]]);
    }

    #[test]
    fn a_prompt_is_read_in_chunks_not_one_token_per_step() {
        // 20 prompt tokens in steps of at most 8: 3 steps of prefill (the
        // last gives the first new token), then 2 more steps for 3 tokens.
        let mut m = Counter::new(1, 16);
        let prompt: Vec<u32> = (0..20).collect();
        let out = generate_batch(&mut m, &[prompt], 3, &[]).unwrap();
        assert_eq!(out, vec![vec![20, 21, 22]]);
        assert_eq!((m.steps, m.biggest_step), (5, 8));
    }

    #[test]
    fn bad_prompts_are_refused_before_any_step() {
        let mut m = Counter::new(4, 16);
        assert_eq!(
            generate_batch(&mut m, &[vec![1], vec![]], 2, &[]),
            Err(GenerateError::EmptyPrompt)
        );
        assert_eq!(
            generate_batch(&mut m, &[vec![1; 60]], 8, &[]),
            Err(GenerateError::ContextFull { max: 64 })
        );
        assert_eq!(m.steps, 0);
    }
}
