//! A decoder that reads its prompt through an encoder (T5Gemma).
//!
//! The encoder reads the prompt in one step, each token seeing all the others.
//! Every layer of the decoder makes keys and values of its states, which go
//! into the KV cache where the prompt's own would stand: positions 0 to
//! `source`. The answer follows in the same cache, with positions of its own
//! from 0 for the rotary embedding. So attention to the encoder's states is
//! attention to the first part of a sequence and attention to the answer that
//! to the rest, by the kernels every model has.
//!
//! The first T5Gemma attends to the two in turn. The second attends to both at
//! once, and where its layers slide, to the last tokens of the answer and the
//! whole prompt: there the answer's keys go round in a ring of as many places
//! as the window has tokens, so that what is seen is one range again.

use attunellm_core::{
    Backend, DeviceBuffer, Dtype, Media, PagedAttention, QkvLayout, QkvPrep, ScoreRules, SeqChunk,
};

use super::{DeviceMixer, Injection, KvLayout, LAYER_FALLBACKS, Llama, Reads};
use crate::cache::PagedKvCache;
use crate::config::{LlamaConfig, SourceConfig};
use crate::error::ModelError;
use crate::matrix::upload_matrix;
use crate::media::Tower;
use crate::stacked::Stacked;
use crate::weights::{CrossWeights, LlamaWeightSet};

/// A layer's attention to the encoder's states, on the device.
struct Cross<T> {
    norm: T,
    post_norm: T,
    wq: T,
    wkv: Stacked<T>,
    wo: T,
}

/// The encoder, and what the decoder's layers have for its states.
pub(super) struct Source<B: Backend> {
    encoder: Box<Llama<B>>,
    /// None where the layers attend to both texts at once.
    cross: Vec<Cross<B::Buffer>>,
    indices: Option<Indices<B::Indices>>,
}

/// A step's indices beside those every model has.
struct Indices<I> {
    /// What each row sees in the layers that do not slide: `ranges` for those.
    whole: I,
    /// Each row's slot in the layers that slide, where that is a ring's.
    ring: I,
    /// The slots of the encoder's rows, and as many zeros: they have no
    /// positions.
    slots: I,
    zeros: I,
}

/// The decoder's buffers that attention to the encoder's states works in.
pub(super) struct Scratch<'a, T> {
    pub x: &'a mut T,
    pub xb: &'a mut T,
    pub q: &'a mut T,
    pub scores: &'a mut T,
    pub att: &'a mut T,
    pub proj: &'a mut T,
}

/// Host-side copies.
#[derive(Default)]
pub(super) struct SourceSteps {
    pub whole_lens: Vec<u32>,
    pub whole_starts: Vec<u32>,
    pub ring: Vec<u32>,
    slots: Vec<u32>,
}

/// The tokens of a chunk's prompt that its encoder reads: all but the one the
/// answer begins after.
pub(super) fn source_len(c: &SeqChunk<'_>) -> usize {
    c.prompt_len.saturating_sub(1)
}

impl<B: Backend> Source<B> {
    /// Uploads the encoder and the layers' attention to it, for steps of as
    /// many tokens as `layout` has.
    pub fn load(
        b: &B,
        c: &LlamaConfig,
        source: &SourceConfig,
        weights: &dyn LlamaWeightSet,
        layout: KvLayout,
        precision: attunellm_core::Precision,
    ) -> Result<Self, ModelError> {
        if precision.kv_cache.has_codes() {
            return Err(ModelError::Unsupported(format!(
                "an {} KV cache for a model with an encoder: use f16",
                precision.kv_cache.name()
            )));
        }
        let Some(part) = weights.encoder()? else {
            return Err(ModelError::Config("a decoder without its encoder".into()));
        };
        let room = KvLayout {
            pages: layout.max_tokens.div_ceil(layout.page_size) + layout.max_batch,
            max_context: layout.max_tokens,
            near_pages: None,
            host_bytes: 0,
            fit: None,
            ..layout
        };
        let encoder = Llama::with_precision(
            b.clone(),
            source.encoder.clone(),
            part.set(),
            room,
            precision,
        )?;
        let (wd, from) = (precision.weights, source.encoder.hidden_size);
        let device = |w: CrossWeights| {
            Ok::<_, ModelError>(Cross {
                norm: b.upload(&w.norm)?,
                post_norm: b.upload(&w.post_norm)?,
                wq: upload_matrix(b, &[&w.wq], wd, c.hidden_size)?,
                wkv: Stacked::upload(b, &[&w.wk, &w.wv], wd, from)?,
                wo: upload_matrix(b, &[&w.wo], wd, c.q_dim())?,
            })
        };
        let cross = (0..c.n_layers).filter_map(|i| weights.cross(i).transpose());
        let cross = cross.map(|w| device(w?)).collect::<Result<Vec<_>, _>>()?;
        if cross.len() != if source.merged { 0 } else { c.n_layers } {
            return Err(ModelError::Config(format!(
                "{} layers of {} attend to the encoder",
                cross.len(),
                c.n_layers
            )));
        }
        Ok(Self {
            encoder: Box::new(encoder),
            cross,
            indices: None,
        })
    }

    /// Room for the indices of steps of `rows` tokens.
    pub fn make_room(&mut self, b: &B, rows: usize) -> Result<(), ModelError> {
        self.indices = Some(Indices {
            whole: b.alloc_indices(2 * rows)?,
            ring: b.alloc_indices(rows)?,
            slots: b.alloc_indices(rows)?,
            zeros: b.alloc_indices(rows)?,
        });
        Ok(())
    }

    fn indices(&self) -> Result<&Indices<B::Indices>, ModelError> {
        (self.indices.as_ref()).ok_or_else(|| ModelError::Batch("no room for a step".into()))
    }

    /// What the rows see in the layers that do not slide.
    pub fn whole(&self) -> Result<&B::Indices, ModelError> {
        Ok(&self.indices()?.whole)
    }

    /// The rows' slots in the layers that slide, if those are a ring's.
    pub fn ring(&self) -> Result<Option<&B::Indices>, ModelError> {
        let indices = self.indices()?;
        Ok((!self.is_apart()).then_some(&indices.ring))
    }

    /// Has `tower` read the pictures in prompts.
    pub fn set_tower(&mut self, tower: Tower<B>) -> Result<(), ModelError> {
        self.encoder.set_tower(tower)
    }

    /// Whether the layers attend to the encoder's states apart from their own.
    pub fn is_apart(&self) -> bool {
        !self.cross.is_empty()
    }

    /// Layer `l`'s attention to the encoder's states over `n` rows, added to the
    /// residual stream `x`. Its keys and values are in `cache`'s layer `at`;
    /// `rows` are the step's page tables, what each row sees and its tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        b: &B,
        c: &LlamaConfig,
        (l, at): (usize, usize),
        n: usize,
        step: &PagedAttention,
        cache: &PagedKvCache<B>,
        rows: [&B::Indices; 3],
        on: Scratch<'_, B::Buffer>,
    ) -> Result<(), ModelError> {
        let Some(w) = self.cross.get(l) else {
            return Ok(());
        };
        let (d, eps) = (c.hidden_size, c.rms_norm_eps);
        b.store_as(on.xb, Dtype::F32)?;
        b.rms_norm(on.x, &w.norm, eps, n, on.xb)?;
        b.matmul(&w.wq, on.xb, n, d, on.q)?;
        // Every row sees the whole prompt: a length, and no range.
        let rules = ScoreRules {
            window: 0,
            ranged: false,
            ..c.score_rules()
        };
        let room = on.scores.len();
        let attn = std::iter::once(step.kernel)
            .chain(LAYER_FALLBACKS)
            .map(|kernel| PagedAttention {
                n_kv_heads: c.kv_heads_of(l),
                head_dim: c.head_dim_of(l),
                rules,
                kernel,
                ..*step
            })
            .find(|p| p.supported() && p.scratch(n).is_some_and(|need| need <= room));
        let Some(attn) = attn else {
            return Err(ModelError::Batch(format!(
                "no attention kernel for {n} rows and a prompt"
            )));
        };
        let (k_cache, v_cache) = cache.layer(at);
        let [table, lens, tiles] = rows;
        b.paged_attention(
            on.q, k_cache, v_cache, &attn, table, lens, tiles, on.scores, on.att,
        )?;
        b.matmul(&w.wo, on.att, n, c.q_dim_of(l), on.proj)?;
        b.rms_norm(on.proj, &w.post_norm, eps, n, on.xb)?;
        b.add_in_place(on.x, on.xb, n * d)?;
        Ok(())
    }

    /// Takes over what `prepare` found for a step.
    pub fn write(
        &mut self,
        b: &B,
        steps: &mut SourceSteps,
        max_len: u32,
        slots: u32,
    ) -> Result<(), ModelError> {
        let Some(i) = &mut self.indices else {
            return Err(ModelError::Batch("no room for a step".into()));
        };
        steps.whole_lens.append(&mut steps.whole_starts);
        b.write_indices(&steps.whole_lens, max_len + 1, &mut i.whole)?;
        b.write_indices(&steps.ring, slots, &mut i.ring)?;
        Ok(())
    }
}

impl<B: Backend> Llama<B> {
    /// Leaves the keys and values that every layer makes of the encoder's states
    /// in the cache, for each chunk that begins a sequence.
    pub(super) fn read_sources(&mut self, chunks: &[SeqChunk<'_>]) -> Result<(), ModelError> {
        for c in chunks.iter().filter(|c| c.pos == 0 || c.pos < c.prompt_len) {
            if c.pos > 0 || c.tokens.len() < c.prompt_len || source_len(c) == 0 {
                return Err(ModelError::Batch(format!(
                    "{} tokens from {} on of a prompt of {} that an encoder reads whole",
                    c.tokens.len(),
                    c.pos,
                    c.prompt_len
                )));
            }
        }
        let begin: Vec<&SeqChunk<'_>> = chunks.iter().filter(|c| c.pos == 0).collect();
        if begin.is_empty() {
            return Ok(());
        }
        // Away while the decoder works with the rest of itself.
        let Some(mut source) = self.source.take() else {
            return Err(ModelError::Batch("a decoder without its encoder".into()));
        };
        let read = self.read_with(&mut source, &begin);
        self.source = Some(source);
        read
    }

    fn read_with(
        &mut self,
        source: &mut Source<B>,
        begin: &[&SeqChunk<'_>],
    ) -> Result<(), ModelError> {
        let texts = begin.iter().map(|c| (&c.tokens[..source_len(c)], c.media));
        let n = source.encoder.states(texts)?;
        if n > self.max_tokens {
            return Err(ModelError::Batch(format!(
                "{n} tokens of prompts in a step, at most {} allowed",
                self.max_tokens
            )));
        }
        let ps = self.cache.page_size();
        let slots = &mut self.host.source.slots;
        slots.clear();
        for c in begin {
            let slot = |pos: usize| c.pages[pos / ps] * ps as u32 + (pos % ps) as u32;
            slots.extend((0..source_len(c)).map(slot));
        }
        let (b, c) = (&self.backend, &self.config);
        let Some(indices) = &mut source.indices else {
            return Err(ModelError::Batch("no room for a step".into()));
        };
        b.write_indices(slots, self.cache.slots() as u32, &mut indices.slots)?;
        slots.fill(0);
        b.write_indices(slots, 1, &mut indices.zeros)?;
        let (states, wide) = (&source.encoder.xb, source.encoder.config.hidden_size);
        for (l, layer) in self.weights.layers.iter().enumerate() {
            let DeviceMixer::Attention {
                cache_layer,
                layout,
                wqkv,
                q_norm,
                k_norm,
                ..
            } = &layer.mixer
            else {
                return Err(ModelError::Config(
                    "a layer with an encoder and no attention".to_string(),
                ));
            };
            let none = QkvPrep::none();
            // No positions: every row turns by nothing.
            let (layout, prep) = match source.cross.get(l) {
                Some(cross) => {
                    cross.wkv.matmul(b, states, n, wide, &mut self.qkv)?;
                    let own = QkvLayout {
                        n_heads: 0,
                        ..*layout
                    };
                    (own, none)
                }
                None => {
                    wqkv.matmul(b, states, n, wide, &mut self.qkv)?;
                    let norms = QkvPrep {
                        q_norm: q_norm.as_ref(),
                        k_norm: k_norm.as_ref(),
                        norm_eps: c.rms_norm_eps,
                        ..none
                    };
                    (*layout, norms)
                }
            };
            let (k_cache, v_cache) = self.cache.layer_mut(*cache_layer);
            b.rope_write_kv(
                &self.qkv,
                layout,
                prep,
                &indices.zeros,
                c.theta(l),
                &indices.slots,
                &mut self.q,
                k_cache,
                v_cache,
                self.precision.kv_cache,
            )?;
        }
        Ok(())
    }

    /// The states of whole texts, with their pictures, after the final norm, a
    /// row a token, in `xb`. Returns their number.
    fn states<'a>(
        &mut self,
        texts: impl Iterator<Item = (&'a [u32], Option<&'a Media>)>,
    ) -> Result<usize, ModelError> {
        let ps = self.cache.page_size();
        let mut next = 0;
        let texts: Vec<(&[u32], Option<&Media>, Vec<u32>)> = texts
            .map(|(tokens, media)| {
                let first = next;
                next += tokens.len().div_ceil(ps) as u32;
                (tokens, media, (first..next).collect())
            })
            .collect();
        if next as usize > self.cache.pages() {
            return Err(ModelError::Batch(format!(
                "{next} pages for an encoder's texts, of {}",
                self.cache.pages()
            )));
        }
        let chunks: Vec<_> = (texts.iter().enumerate())
            .map(|(slot, (tokens, media, pages))| SeqChunk {
                tokens,
                pos: 0,
                pages,
                near: None,
                slot,
                media: *media,
                prompt_len: 0,
                outs: 0,
            })
            .collect();
        let (rows, attn) = self.prepare(&chunks, Reads::Prompt)?;
        if self.host.from_tower.is_empty() {
            self.embed_rows(rows, None)?;
        } else {
            // The tower's own while the encoder takes its rows.
            let Some(mut tower) = self.tower.take() else {
                return Err(ModelError::Batch("no tower".to_string()));
            };
            let encoded = tower.encode(&self.backend, &chunks, &self.host.from_tower, rows);
            let embedded = encoded.and_then(|()| {
                let inject = Injection {
                    rows: tower.rows(),
                    at: tower.at(),
                };
                self.embed_rows(rows, Some(inject))
            });
            self.tower = Some(tower);
            embedded?;
        }
        self.layers(rows, &attn)?;
        let (b, eps) = (&self.backend, self.config.rms_norm_eps);
        b.store_as(&mut self.xb, Dtype::F32)?;
        b.rms_norm(&self.x, &self.weights.final_norm, eps, rows, &mut self.xb)?;
        Ok(rows)
    }
}
