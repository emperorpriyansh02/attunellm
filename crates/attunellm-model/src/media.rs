//! Pictures and sound inside a chat: what stands between a decoder and the
//! towers that read them. A prompt has a run of tokens for each picture or
//! clip (`attunellm_core::media_token`); in the step that holds the run, the
//! tower encodes the piece, and its rows take the places of the tokens'
//! embeddings. The decoder does the rest as for text, so that everything it
//! can do (cached prefixes, drafts, graphs) it does for such chats too.

use attunellm_core::{Backend, Piece, PieceKind, Precision, SeqChunk, WeightSource};
use attunellm_quant::DequantRegistry;

use crate::error::ModelError;
use crate::gemma3n_sight::{Gemma3nSight, Gemma3nSightConfig, Gemma3nSightWeights};
use crate::gemma4_sight::{Gemma4Sight, Gemma4SightConfig, Gemma4SightWeights};
use crate::pixtral::{Pixtral, PixtralConfig, PixtralWeights};
use crate::qwen_eye::{QwenEye, QwenEyeConfig, QwenEyeWeights};
use crate::siglip::{Siglip, SiglipConfig, SiglipWeights};
use crate::voxtral::{VoxtralConfig, VoxtralEar, VoxtralEarWeights};

/// Which tokens a token of a picture or clip sees in the decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sees {
    /// Those before it, as text does.
    Before,
    /// All of its picture besides.
    Whole,
    /// All of it in the layers whose attention slides, those before it in the
    /// others (the larger Gemma 4s).
    WholeWhereItSlides,
}

/// Encodes pictures, clips or both for a decoder.
pub trait MediaTower<B: Backend> {
    /// `piece`'s rows, one of the decoder's width for each of its tokens,
    /// at the start of the buffer. `features` are the piece's own.
    fn encode(&mut self, b: &B, piece: &Piece, features: &[f32]) -> Result<&B::Buffer, ModelError>;

    /// What `encode` made last, where that stays until it is called again.
    fn made(&self) -> Option<&B::Buffer> {
        None
    }

    /// What the decoder's first layers add to a picture's tokens, a buffer like
    /// `encode`'s for each (Qwen3-VL).
    fn deep(&self) -> &[B::Buffer] {
        &[]
    }

    /// Where a piece's tokens come in lines that each end with one of the
    /// text's (Mistral's pictures): a line's length, with that token, which
    /// has no row. 0: every token has one.
    fn line(&self, _piece: &Piece) -> usize {
        0
    }

    /// What every token of such a piece sees.
    fn sees(&self, kind: PieceKind) -> Sees;

    /// What it is, for the engine's description.
    fn name(&self) -> String;
}

/// A decoder's tower, and the rows of a step that come from it.
pub struct Tower<B: Backend> {
    maker: Box<dyn MediaTower<B>>,
    rows: B::Buffer,
    /// The same of `MediaTower::deep`.
    deep: Vec<B::Buffer>,
    at: B::Indices,
    width: usize,
    /// The piece whose rows the maker holds.
    last: Option<(u64, PieceKind, usize)>,
}

impl<B: Backend> Tower<B> {
    /// With room for steps of up to `tokens` tokens of `width` values.
    pub fn new(
        b: &B,
        maker: Box<dyn MediaTower<B>>,
        tokens: usize,
        width: usize,
    ) -> Result<Self, ModelError> {
        let deep = maker.deep().iter().map(|_| b.alloc(tokens * width));
        Ok(Self {
            deep: deep.collect::<Result<_, _>>()?,
            maker,
            rows: b.alloc(tokens * width)?,
            at: b.alloc_indices(tokens)?,
            width,
            last: None,
        })
    }

    pub fn sees(&self, kind: PieceKind) -> Sees {
        self.maker.sees(kind)
    }

    pub fn name(&self) -> String {
        self.maker.name()
    }

    /// What the tower makes of `piece`: a row for each of its tokens, at the
    /// start of the buffer.
    pub fn make(
        &mut self,
        b: &B,
        piece: &Piece,
        features: &[f32],
    ) -> Result<&B::Buffer, ModelError> {
        self.last = None;
        self.maker.encode(b, piece, features)
    }

    pub(crate) fn rows(&self) -> &B::Buffer {
        &self.rows
    }

    pub(crate) fn deep(&self) -> &[B::Buffer] {
        &self.deep
    }

    pub(crate) fn at(&self) -> &B::Indices {
        &self.at
    }

    /// Encodes the pieces that `chunks` hold tokens of. Their rows (of each,
    /// those of its tokens in the chunk) go to the step's rows `at`, of
    /// `step` in all.
    pub(crate) fn encode(
        &mut self,
        b: &B,
        chunks: &[SeqChunk<'_>],
        at: &[u32],
        step: usize,
    ) -> Result<(), ModelError> {
        let d = self.width;
        let mut made = 0;
        'chunks: for c in chunks {
            let Some(m) = c.media else { continue };
            let to = c.pos + c.tokens.len();
            for piece in m.pieces.iter().filter(|p| p.meets(c.pos, to)) {
                // Those before the chunk are in the cache, and those after it
                // come in the next step.
                let (from, to) = (
                    c.pos.max(piece.at) - piece.at,
                    to.min(piece.end()) - piece.at,
                );
                let line = self.maker.line(piece);
                let rows_before = |i: usize| i - i.checked_div(line).unwrap_or(0);
                let n = rows_before(to) - rows_before(from);
                if made + n > at.len() {
                    break 'chunks; // the check below says so
                }
                let id = Some((piece.key, piece.kind, piece.rows));
                let rows = match self.maker.made().filter(|_| self.last == id) {
                    Some(_) => self.maker.made(),
                    None => {
                        let features = m
                            .features
                            .get(piece.from..piece.from + piece.rows * piece.width)
                            .ok_or_else(|| {
                                ModelError::Batch("a piece without features".to_string())
                            })?;
                        self.last = None;
                        let rows = self.maker.encode(b, piece, features)?;
                        self.last = id;
                        Some(rows)
                    }
                };
                let rows = rows.ok_or_else(|| ModelError::Batch("no rows".to_string()))?;
                let (first, to) = (rows_before(from) * d, made * d);
                b.copy(rows, first, &mut self.rows, to, n * d)?;
                for (rows, deep) in self.maker.deep().iter().zip(&mut self.deep) {
                    b.copy(rows, first, deep, to, n * d)?;
                }
                made += n;
            }
        }
        if made != at.len() {
            return Err(ModelError::Batch(format!(
                "{made} rows or more of pictures and sound for {} tokens",
                at.len()
            )));
        }
        b.write_indices(at, step as u32, &mut self.at)?;
        Ok(())
    }
}

/// The weights of a model's tower, whichever kind it has.
pub enum TowerWeights {
    Siglip(Box<(SiglipConfig, SiglipWeights)>),
    Gemma4(Box<(Gemma4SightConfig, Gemma4SightWeights)>),
    Gemma3n(Box<(Gemma3nSightConfig, Gemma3nSightWeights)>),
    Pixtral(Box<(PixtralConfig, PixtralWeights)>),
    Voxtral(Box<(VoxtralConfig, VoxtralEarWeights)>),
    Qwen(Box<(QwenEyeConfig, QwenEyeWeights)>),
}

impl TowerWeights {
    /// The tower of the model with this `config.json`; None if it has none
    /// (or none that is read here).
    pub fn load(
        source: &dyn WeightSource,
        registry: &DequantRegistry,
        config: &str,
    ) -> Result<Option<Self>, ModelError> {
        // A text-only copy of a model keeps its config.
        if let Some(c) = SiglipConfig::from_json(config)?
            && SiglipWeights::there(source)
        {
            let weights = SiglipWeights::load(source, registry, &c)?;
            return Ok(Some(Self::Siglip(Box::new((c, weights)))));
        }
        if let Some(c) = Gemma4SightConfig::from_json(config)?
            && Gemma4SightWeights::there(source)
        {
            let weights = Gemma4SightWeights::load(source, registry, &c)?;
            return Ok(Some(Self::Gemma4(Box::new((c, weights)))));
        }
        if let Some(c) = Gemma3nSightConfig::from_json(config)?
            && Gemma3nSightWeights::there(source)
        {
            let weights = Gemma3nSightWeights::load(source, registry, &c)?;
            return Ok(Some(Self::Gemma3n(Box::new((c, weights)))));
        }
        if let Some(c) = PixtralConfig::from_json(config)?
            && PixtralWeights::there(source)
        {
            let weights = PixtralWeights::load(source, registry, &c)?;
            return Ok(Some(Self::Pixtral(Box::new((c, weights)))));
        }
        if let Some(c) = QwenEyeConfig::from_json(config)?
            && QwenEyeWeights::there(source)
        {
            let weights = QwenEyeWeights::load(source, registry, &c)?;
            return Ok(Some(Self::Qwen(Box::new((c, weights)))));
        }
        if VoxtralConfig::is_voxtral(config) && VoxtralEarWeights::there(source) {
            let c = VoxtralConfig::from_json(config)?;
            let weights = VoxtralEarWeights::load(source, registry, &c)?;
            return Ok(Some(Self::Voxtral(Box::new((c, weights)))));
        }
        Ok(None)
    }

    /// How many values it has.
    pub fn values(&self) -> usize {
        match self {
            Self::Siglip(both) => both.1.values(),
            Self::Gemma4(both) => both.1.values(),
            Self::Gemma3n(both) => both.1.values(),
            Self::Pixtral(both) => both.1.values(),
            Self::Voxtral(both) => both.1.values(),
            Self::Qwen(both) => both.1.values(),
        }
    }

    /// The tower on `b`, for a decoder that takes steps of `tokens` tokens.
    pub fn build<B: Backend + 'static>(
        &self,
        b: &B,
        precision: Precision,
        tokens: usize,
    ) -> Result<Tower<B>, ModelError> {
        match self {
            Self::Siglip(both) => {
                let (c, w) = both.as_ref();
                let eye = Siglip::new(b, c.clone(), w, precision)?;
                Tower::new(b, Box::new(eye), tokens, c.out)
            }
            Self::Gemma4(both) => {
                let (c, w) = both.as_ref();
                let sight = Gemma4Sight::new(b, c.clone(), w, precision)?;
                Tower::new(b, Box::new(sight), tokens, c.out)
            }
            Self::Gemma3n(both) => {
                let (c, w) = both.as_ref();
                let sight = Gemma3nSight::new(b, c.clone(), w, precision)?;
                Tower::new(b, Box::new(sight), tokens, c.out)
            }
            Self::Pixtral(both) => {
                let (c, w) = both.as_ref();
                let eye = Pixtral::new(b, c.clone(), w, precision)?;
                Tower::new(b, Box::new(eye), tokens, c.out)
            }
            Self::Qwen(both) => {
                let (c, w) = both.as_ref();
                let eye = QwenEye::new(b, c.clone(), w, precision)?;
                Tower::new(b, Box::new(eye), tokens, c.out)
            }
            Self::Voxtral(both) => {
                let (c, w) = both.as_ref();
                let ear = VoxtralEar::new(b, c.clone(), w, precision)?;
                Tower::new(b, Box::new(ear), tokens, c.text.hidden_size)
            }
        }
    }
}
