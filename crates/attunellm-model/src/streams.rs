//! What a Qwen4 layer has around its mixer and its feed-forward: the residual
//! streams with their hyper-connections, the indexer that picks which blocks
//! of the text its attention sees, and the n-gram embeddings; their weights
//! on the device, their scratch, and their part of a step.

use std::sync::Arc;

use attunellm_core::{
    Backend, BlockIndex, DeviceBuffer, Dtype, PagedAttention, SeqChunk, Streams, attention_tiles,
    touched_blocks,
};

use crate::config::LlamaConfig;
use crate::error::ModelError;
use crate::llama::HostSteps;
use crate::matrix::{Matrix, upload_matrix};
use crate::ngram::{NgramConfig, NgramTable};
use crate::stacked::Stacked;
use crate::weights::{HyperWeights, IndexWeights, NgramWeights};

/// A hyper-connection's matrices.
pub(crate) struct DeviceHyper<T> {
    /// To the low rank and, with `gains`, to a gain for each stream.
    down: Stacked<T>,
    up: T,
    gains: bool,
}

impl<T: DeviceBuffer> DeviceHyper<T> {
    pub fn upload<B: Backend<Buffer = T>>(
        b: &B,
        w: &HyperWeights<Matrix>,
        wd: Dtype,
        shape: Streams,
    ) -> Result<Self, ModelError> {
        let values = shape.values();
        let down: Vec<&Matrix> = w.down.iter().collect();
        let rows = down.iter().map(|m| m.len()).sum::<usize>() / values;
        let rank = w.up.len() / values;
        Ok(Self {
            down: Stacked::upload(b, &down, wd, values)?,
            up: upload_matrix(b, &[&w.up], wd, rank)?,
            gains: rows > rank,
        })
    }
}

/// The indexer of a layer's attention.
pub(crate) struct DeviceIndex<T> {
    pub qk: Stacked<T>,
    q_norm: T,
    k_norm: T,
}

impl<T: DeviceBuffer> DeviceIndex<T> {
    pub fn upload<B: Backend<Buffer = T>>(
        b: &B,
        w: &IndexWeights<Vec<f32>, Matrix>,
        wd: Dtype,
        hidden: usize,
    ) -> Result<Self, ModelError> {
        let qk: Vec<&Matrix> = w.qk.iter().collect();
        Ok(Self {
            qk: Stacked::upload(b, &qk, wd, hidden)?,
            q_norm: b.upload(&w.q_norm)?,
            k_norm: b.upload(&w.k_norm)?,
        })
    }
}

/// A layer's n-gram embeddings.
pub(crate) struct DeviceNgram<T> {
    /// Its place among the model's tables.
    pub table: usize,
    /// Values of a token's embedding.
    dim: usize,
    key: T,
    value: T,
    key_norm: T,
    query_norm: T,
    conv_norm: T,
    taps: T,
    conv: attunellm_core::CausalConv,
}

impl<T: DeviceBuffer> DeviceNgram<T> {
    pub fn upload<B: Backend<Buffer = T>>(
        b: &B,
        w: &NgramWeights<Vec<f32>, Matrix>,
        wd: Dtype,
        table: usize,
        (c, n): (&LlamaConfig, &NgramConfig),
    ) -> Result<Self, ModelError> {
        Ok(Self {
            table,
            dim: n.dim,
            key: upload_matrix(b, &[&w.key], wd, n.dim)?,
            value: upload_matrix(b, &[&w.value], wd, n.dim)?,
            key_norm: b.upload(&w.key_norm)?,
            query_norm: b.upload(&w.query_norm)?,
            conv_norm: b.upload(&w.conv_norm)?,
            taps: b.upload(&w.conv)?,
            conv: c.ngram_conv(n),
        })
    }
}

/// One step's scratch, a row a token.
pub(crate) struct StreamScratch<B: Backend> {
    pub shape: Streams,
    rank: usize,
    /// The streams after a block's norm, and their gates (also a place for
    /// other rows of streams). They share their memory with what a block
    /// works in, as `key` does.
    pub normed: B::Buffer,
    pub gate: B::Buffer,
    /// A hyper-connection's low rank with the gains after it, and what of it
    /// goes back up. The gains wait there while the block runs.
    low: B::Buffer,
    up: B::Buffer,
    /// Each token's row `streams` times over: the embedding for every stream.
    pub repeat: B::Indices,
    pub index: Option<BlockIndex>,
    /// The indexer's projections, the blocks the step touches with the places
    /// of their keys, its rows in tiles, and each row's table of the blocks
    /// it sees and their length.
    pub qk: B::Buffer,
    touches: B::Indices,
    entries: B::Indices,
    tiles: B::Indices,
    pub table: B::Indices,
    pub lens: B::Indices,
    /// Each table's embeddings of the step's tokens, and their keys.
    ngrams: Vec<B::Buffer>,
    key: B::Buffer,
}

impl<B: Backend> StreamScratch<B> {
    /// Values a row of the buffers that hold nothing while a block runs:
    /// `normed`, `gate` and `key`.
    pub fn in_turns(c: &LlamaConfig) -> [usize; 3] {
        let values = c.hyper.map_or(0, |_| c.streams().values());
        [values, values, if c.ngrams.is_empty() { 0 } else { values }]
    }

    /// For steps of up to `rows` tokens, with the buffers of `in_turns`.
    pub fn new(
        b: &B,
        c: &LlamaConfig,
        rows: usize,
        [normed, gate, key]: [B::Buffer; 3],
    ) -> Result<Self, ModelError> {
        let (shape, rank) = (c.streams(), c.hyper.map_or(0, |h| h.rank));
        let index = c.index;
        Ok(Self {
            shape,
            rank,
            normed,
            gate,
            low: b.alloc(rows * (rank + shape.count))?,
            up: b.alloc(rows * rank)?,
            repeat: b.alloc_indices(rows * shape.count)?,
            index,
            qk: b.alloc(rows * index.map_or(0, |i| i.width()))?,
            touches: b.alloc_indices(rows * attunellm_core::TOUCH)?,
            entries: b.alloc_indices(rows)?,
            tiles: b.alloc_indices(2 * rows)?,
            table: b.alloc_indices(rows * index.map_or(0, |i| i.entries()))?,
            lens: b.alloc_indices(rows)?,
            ngrams: (c.ngrams.iter())
                .map(|n| b.alloc(rows * n.dim))
                .collect::<Result<_, _>>()?,
            key,
        })
    }

    /// Writes the step's indices: `chunks` in a cache of `pages` pages of
    /// `page_size` tokens, their state in one of `slots` slots.
    pub fn prepare(
        &mut self,
        b: &B,
        chunks: &[SeqChunk<'_>],
        [page_size, pages, slots]: [usize; 3],
        h: &mut HostSteps,
    ) -> Result<(), ModelError> {
        let (rows, count) = (h.ids.len() as u32, self.shape.count as u32);
        h.repeat.clear();
        h.repeat.extend((0..rows * count).map(|i| i / count));
        b.write_indices(&h.repeat, rows, &mut self.repeat)?;
        let Some(index) = &self.index else {
            return Ok(());
        };
        let per_page = page_size / index.block;
        touched_blocks(
            chunks.iter().map(|c| (c.pos, c.tokens.len(), c.slot)),
            index.block,
            |chunk, block| {
                chunks[chunk].pages[block / per_page] * per_page as u32 + (block % per_page) as u32
            },
            &mut h.touches,
            &mut h.entries,
        );
        let limit = (rows as usize).max(slots).max(index.block) + 1;
        b.write_indices(&h.touches, limit as u32, &mut self.touches)?;
        b.write_indices(&h.entries, (pages * per_page) as u32, &mut self.entries)?;
        let lens = chunks.iter().map(|c| c.tokens.len());
        attention_tiles(lens, index.tile_rows(), &mut h.tiles);
        b.write_indices(&h.tiles, rows + 1, &mut self.tiles)?;
        Ok(())
    }

    /// Looks up the n-gram embeddings of the step's tokens.
    pub fn look_up(
        &mut self,
        b: &B,
        c: &LlamaConfig,
        tables: &[Arc<NgramTable>],
        chunks: &[SeqChunk<'_>],
        h: &mut HostSteps,
    ) -> Result<(), ModelError> {
        let each = c.ngrams.iter().zip(tables).zip(&mut h.contexts);
        for (((n, table), contexts), on_device) in each.zip(&mut self.ngrams) {
            h.ngram_rows.clear();
            for chunk in chunks {
                let context = &mut contexts[chunk.slot * n.context()..][..n.context()];
                if chunk.pos == 0 {
                    context.fill(n.eos);
                }
                n.rows_of(context, chunk.tokens, &mut h.ngram_rows);
            }
            h.ngrams.resize(h.ngram_rows.len() * n.row_dim(), 0.0);
            table.read(&h.ngram_rows, &mut h.ngrams)?;
            b.write(&h.ngrams, on_device)?;
        }
        Ok(())
    }

    /// A block's input from the streams in `normed`: their gated mean.
    pub fn mix(
        &mut self,
        b: &B,
        w: &DeviceHyper<B::Buffer>,
        rows: usize,
        out: &mut B::Buffer,
    ) -> Result<(), ModelError> {
        let (shape, rank) = (self.shape, self.rank);
        let stride = if w.gains { rank + shape.count } else { rank };
        w.down
            .matmul(b, &self.normed, rows, shape.values(), &mut self.low)?;
        b.stream_rank(&self.low, rank, stride, shape.count, rows, &mut self.up)?;
        b.matmul(&w.up, &self.up, rows, rank, &mut self.gate)?;
        b.mix_streams(&self.gate, &self.normed, shape, rows, out)?;
        Ok(())
    }

    /// Adds what the block that `mix` last fed gave (`y`) to the streams `x`,
    /// and norms them for the next with `norm`, if given.
    pub fn add(
        &mut self,
        b: &B,
        y: &B::Buffer,
        norm: Option<&B::Buffer>,
        eps: f32,
        rows: usize,
        x: &mut B::Buffer,
    ) -> Result<(), ModelError> {
        let (shape, at) = (self.shape, self.rank);
        let (low, stride) = (&self.low, at + shape.count);
        match norm {
            Some(w) => {
                let normed = &mut self.normed;
                b.add_streams_norm(x, y, low, at, stride, shape, w, eps, rows, normed)?;
            }
            None => b.add_streams(x, y, low, at, stride, shape, rows)?,
        }
        Ok(())
    }

    /// Adds a layer's n-gram embeddings to the streams `x`: a value every
    /// stream takes by its own gate, and a convolution of those over the
    /// tokens before. `value` is scratch for a row of one stream.
    #[allow(clippy::too_many_arguments)]
    pub fn add_ngrams(
        &mut self,
        b: &B,
        w: &DeviceNgram<B::Buffer>,
        spans: &B::Indices,
        eps: f32,
        rows: usize,
        state: &mut B::Buffer,
        value: &mut B::Buffer,
        x: &mut B::Buffer,
    ) -> Result<(), ModelError> {
        let shape = self.shape;
        let (gated, normed) = (&mut self.gate, &mut self.normed);
        let (key, tables) = (&mut self.key, &self.ngrams);
        let rows_in = (tables.get(w.table))
            .ok_or_else(|| ModelError::Config("n-grams without a table".to_string()))?;
        b.matmul(&w.key, rows_in, rows, w.dim, gated)?;
        b.stream_norm(gated, shape, &w.key_norm, eps, rows, key)?;
        b.stream_norm(x, shape, &w.query_norm, eps, rows, normed)?;
        b.matmul(&w.value, rows_in, rows, w.dim, value)?;
        b.gate_streams(key, normed, value, shape, rows, gated)?;
        b.stream_norm(gated, shape, &w.conv_norm, eps, rows, normed)?;
        b.add_in_place(x, gated, rows * shape.values())?;
        b.add_causal_conv1d(normed, &w.taps, w.conv, spans, rows, state, x)?;
        Ok(())
    }

    /// Keeps the keys of the blocks the step's rows finish, from `qk`.
    #[allow(clippy::too_many_arguments)]
    pub fn index(
        &mut self,
        b: &B,
        w: &DeviceIndex<B::Buffer>,
        eps: f32,
        theta: f32,
        positions: &B::Indices,
        sums: &mut B::Buffer,
        cache: &mut B::Buffer,
    ) -> Result<(), ModelError> {
        let Some(index) = &self.index else {
            return Ok(());
        };
        b.index_keys(
            &self.qk,
            index,
            &w.k_norm,
            eps,
            theta,
            positions,
            &self.touches,
            &self.entries,
            sums,
            cache,
        )?;
        Ok(())
    }

    /// The indexer, if a step whose attention is `p` may have a text that is
    /// not seen whole. It goes by the page tables' width, as recorded steps do.
    pub fn picks_for(&self, p: &PagedAttention) -> Option<BlockIndex> {
        self.index.filter(|i| p.max_len() > i.whole())
    }

    /// Picks the blocks each row sees, into `table` and `lens`.
    #[allow(clippy::too_many_arguments)]
    pub fn pick(
        &mut self,
        b: &B,
        w: &DeviceIndex<B::Buffer>,
        (eps, theta): (f32, f32),
        p: &PagedAttention,
        positions: &B::Indices,
        [table, lens]: [&B::Indices; 2],
        keys: Option<&B::Buffer>,
        scores: &mut B::Buffer,
    ) -> Result<(), ModelError> {
        let (Some(index), Some(keys)) = (&self.index, keys) else {
            return Err(ModelError::Config("no indexer".to_string()));
        };
        b.pick_blocks(
            &self.qk,
            index,
            &w.q_norm,
            eps,
            theta,
            positions,
            keys,
            p,
            table,
            lens,
            &self.tiles,
            scores,
            &mut self.table,
            &mut self.lens,
        )?;
        Ok(())
    }
}
