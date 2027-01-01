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
use crate::siglip::{Siglip, SiglipConfig, SiglipWeights};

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

    /// What every token of such a piece sees.
    fn sees(&self, kind: PieceKind) -> Sees;

    /// What it is, for the engine's description.
    fn name(&self) -> String;
}

/// A decoder's tower, and the rows of a step that come from it.
pub struct Tower<B: Backend> {
    maker: Box<dyn MediaTower<B>>,
    rows: B::Buffer,
    at: B::Indices,
    width: usize,
}

impl<B: Backend> Tower<B> {
    /// With room for steps of up to `tokens` tokens of `width` values.
    pub fn new(
        b: &B,
        maker: Box<dyn MediaTower<B>>,
        tokens: usize,
        width: usize,
    ) -> Result<Self, ModelError> {
        Ok(Self {
            maker,
            rows: b.alloc(tokens * width)?,
            at: b.alloc_indices(tokens)?,
            width,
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
        self.maker.encode(b, piece, features)
    }

    pub(crate) fn rows(&self) -> &B::Buffer {
        &self.rows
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
        for c in chunks {
            let Some(m) = c.media else { continue };
            let to = c.pos + c.tokens.len();
            for piece in m.pieces.iter().filter(|p| p.meets(c.pos, to)) {
                let features = m
                    .features
                    .get(piece.from..piece.from + piece.rows * piece.width)
                    .ok_or_else(|| ModelError::Batch("a piece without features".to_string()))?;
                // Those before the chunk are in the cache.
                let skip = c.pos.saturating_sub(piece.at);
                let n = piece.tokens - skip;
                if made + n > at.len() {
                    break; // the check below says so
                }
                let rows = self.maker.encode(b, piece, features)?;
                b.copy(rows, skip * d, &mut self.rows, made * d, n * d)?;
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
        Ok(None)
    }

    /// How many values it has.
    pub fn values(&self) -> usize {
        match self {
            Self::Siglip(both) => both.1.values(),
            Self::Gemma4(both) => both.1.values(),
            Self::Gemma3n(both) => both.1.values(),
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
        }
    }
}
