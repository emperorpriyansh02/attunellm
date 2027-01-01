//! A Gemma 4 assistant beside its model (see `assistant.rs` for what it
//! computes).
//!
//! Every step of the model leaves what the assistant takes of its last hidden
//! states, for the rows that have results. `Llama::draft` goes on from each
//! sequence's last such row whose next token is known, a token a round. The
//! assistant reads keys and values of the model's and writes none, so a draft
//! leaves nothing behind.

use attunellm_core::{
    Backend, DeviceBuffer, Dtype, HeadAsk, PagedAttention, QkvLayout, QkvPrep, attention_tiles,
};

use super::table_width;
use super::{DeviceMlp, Drafting, HeadRoom, Llama, ScratchRoom, fit_layer, scratch_of, upload_mlp};
use crate::assistant::{AssistantConfig, AssistantWeights};
use crate::error::ModelError;
use crate::matrix::{upload_matrix, upload_values};
use crate::weights::{LayerWeights, Mixer};

struct Layer<T> {
    /// Before and after attention, before and after the feed-forward.
    norms: [T; 4],
    wq: T,
    q_norm: T,
    wo: T,
    mlp: DeviceMlp<T>,
    scalar: Option<f32>,
    /// The layer of the KV cache it reads.
    reads: usize,
}

/// The clusters of a large vocabulary, whose tokens stand together in the
/// table.
struct Clusters<B: Backend> {
    centroids: B::Buffer,
    /// How many there are, how many are chosen, and the tokens of each.
    all: usize,
    chosen: usize,
    each: usize,
    /// The token of each row of the table.
    ids: Vec<u32>,
    scores: B::Buffer,
    logits: B::Buffer,
    picks: B::Indices,
    host: (Vec<f32>, Vec<u32>, Vec<u32>),
}

/// The assistant on the device.
pub(super) struct DeviceAssistant<B: Backend> {
    config: AssistantConfig,
    layers: Vec<Layer<B::Buffer>>,
    final_norm: B::Buffer,
    table: B::Buffer,
    token: B::Buffer,
    state: B::Buffer,
    again: B::Buffer,
    clusters: Option<Clusters<B>>,
    /// What it takes of the states of the last step's results.
    states: B::Buffer,
    h: B::Buffer,
    x: B::Buffer,
    post: B::Buffer,
    from: B::Indices,
    host: Host,
}

/// Host-side copies of a round's indices.
#[derive(Default)]
struct Host {
    from: Vec<u32>,
    ids: Vec<u32>,
    positions: Vec<u32>,
    zeros: Vec<u32>,
    table: Vec<u32>,
    near: Vec<u32>,
    lens: Vec<u32>,
    tiles: Vec<u32>,
    /// The asks still guessing, as indices.
    open: Vec<usize>,
    found: Vec<u32>,
}

impl HeadRoom {
    pub fn of_assistant(c: &AssistantConfig) -> Self {
        Self {
            qkv: c.text.max_q_dim(),
            q: c.text.max_q_dim(),
            ff: c.text.max_intermediate(),
            kv_heads: None,
        }
    }

    pub fn scratch_of_assistant(c: &AssistantConfig, room: ScratchRoom) -> usize {
        let of = |l| (c.text.kv_heads_of(l), c.text.head_dim_of(l));
        let heads: Vec<_> = (0..c.text.n_layers).map(of).collect();
        scratch_of(c.text.n_heads, &heads, room)
    }
}

impl<B: Backend> DeviceAssistant<B> {
    /// Uploads an assistant for a model whose steps have up to `batch`
    /// results, its matrices stored as `wd`. `cache_of`: the KV cache layer
    /// that each of the model's layers writes.
    pub fn new(
        b: &B,
        config: AssistantConfig,
        w: &AssistantWeights,
        batch: usize,
        wd: Dtype,
        cache_of: &[usize],
    ) -> Result<Self, ModelError> {
        let c = &config.text;
        let (d, wide) = (c.hidden_size, config.model_width);
        let values = |w: &[f32], cols| upload_values(b, w, wd, cols);
        let norm = |w: &Option<Vec<f32>>| match w {
            Some(w) => Ok(b.upload(w)?),
            None => Err(ModelError::Config(
                "an assistant without a norm".to_string(),
            )),
        };
        let layer = |(l, w): (usize, &LayerWeights<Vec<f32>, _>)| {
            let (Mixer::Attention(a), Some(mlp)) = (&w.mixer, &w.mlp) else {
                return Err(ModelError::Config(
                    "an assistant's layer of another kind".to_string(),
                ));
            };
            let reads = (c.kv_shared_from[l]).and_then(|from| cache_of.get(from).copied());
            Ok(Layer {
                norms: [
                    b.upload(&w.attn_norm)?,
                    norm(&w.post_attn_norm)?,
                    b.upload(&w.mlp_norm)?,
                    norm(&w.post_mlp_norm)?,
                ],
                wq: upload_matrix(b, &[&a.wq], wd, d)?,
                q_norm: norm(&a.q_norm)?,
                wo: upload_matrix(b, &[&a.wo], wd, c.q_dim_of(l))?,
                mlp: upload_mlp(b, mlp, wd, d)?,
                scalar: w.scalar.as_ref().and_then(|s| s.first().copied()),
                reads: reads.ok_or_else(|| {
                    ModelError::Config(format!("nothing for the assistant's layer {l} to read"))
                })?,
            })
        };
        let clusters = match (&w.clusters, config.clusters) {
            (Some((centroids, ids)), Some((all, chosen))) => {
                let each = c.vocab_size / all;
                Some(Clusters {
                    centroids: values(centroids, d)?,
                    all,
                    chosen,
                    each,
                    ids: ids.clone(),
                    scores: b.alloc(batch * all)?,
                    logits: b.alloc(batch * chosen * each)?,
                    picks: b.alloc_indices(batch * chosen)?,
                    host: Default::default(),
                })
            }
            _ => None,
        };
        let state = values(&w.state, wide)?;
        // Its own state goes through `back` and then `state`: one matrix, made
        // here, as the columns of `back` are like rows of states.
        let columns: Vec<f32> = (0..d)
            .flat_map(|k| w.back.iter().skip(k).step_by(d))
            .copied()
            .collect();
        let mut product = b.alloc(d * d)?;
        b.matmul(&state, &b.upload(&columns)?, d, wide, &mut product)?;
        let mut turned = vec![0.0; d * d];
        b.download(&product, &mut turned)?;
        let again: Vec<f32> = (0..d)
            .flat_map(|k| turned.iter().skip(k).step_by(d))
            .copied()
            .collect();
        Ok(Self {
            layers: w
                .layers
                .iter()
                .enumerate()
                .map(layer)
                .collect::<Result<_, _>>()?,
            final_norm: b.upload(&w.final_norm)?,
            table: values(&w.table, d)?,
            token: values(&w.token, wide)?,
            again: values(&again, d)?,
            state,
            clusters,
            states: b.alloc(batch * d)?,
            h: b.alloc(batch * d)?,
            x: b.alloc(batch * d)?,
            post: b.alloc(batch * d)?,
            from: b.alloc_indices(batch)?,
            host: Host::default(),
            config,
        })
    }

    /// Takes what it needs of the last hidden states of a step's results.
    pub fn read_states(
        &mut self,
        b: &B,
        states: &B::Buffer,
        rows: usize,
    ) -> Result<(), ModelError> {
        b.matmul(
            &self.state,
            states,
            rows,
            self.config.model_width,
            &mut self.states,
        )?;
        Ok(())
    }

    /// The best token for each of the first `n` rows of `x`, into
    /// `host.found`. `logits` and `next`: the model's.
    fn choose(
        &mut self,
        b: &B,
        n: usize,
        logits: &mut B::Buffer,
        next: &mut B::Indices,
    ) -> Result<(), ModelError> {
        let c = &self.config.text;
        let (d, vocab) = (c.hidden_size, c.vocab_size);
        let found = &mut self.host.found;
        found.resize(n, 0);
        b.matmul(&self.table, &self.x, n, d, logits)?;
        let Some(k) = &mut self.clusters else {
            b.argmax_rows(logits, vocab, n, next)?;
            b.read_indices(next, &mut found[..n])?;
            return Ok(());
        };
        b.matmul(&k.centroids, &self.x, n, d, &mut k.scores)?;
        let (scores, order, picks) = &mut k.host;
        scores.resize(n * k.all, 0.0);
        b.download(&k.scores, scores)?;
        picks.clear();
        for (r, scores) in scores.chunks_exact(k.all).enumerate() {
            order.clear();
            order.extend(0..k.all as u32);
            let best = |a: &u32, b: &u32| scores[*b as usize].total_cmp(&scores[*a as usize]);
            if k.chosen < k.all {
                order.select_nth_unstable_by(k.chosen - 1, best);
            }
            picks.extend(order[..k.chosen].iter().map(|p| (r * k.all) as u32 + p));
        }
        // A cluster's tokens stand together, so its logits are a row.
        b.write_indices(picks, (n * k.all) as u32, &mut k.picks)?;
        b.gather_rows(logits, k.each, &k.picks, &mut k.logits)?;
        b.argmax_rows(&k.logits, k.chosen * k.each, n, next)?;
        b.read_indices(next, &mut found[..n])?;
        for (r, found) in found.iter_mut().enumerate() {
            let (at, token) = (*found as usize / k.each, *found as usize % k.each);
            let cluster = picks[r * k.chosen + at] as usize % k.all;
            *found = k.ids[cluster * k.each + token];
        }
        Ok(())
    }
}

impl<B: Backend> Llama<B> {
    /// `draft` by an assistant: the guesses of each ask that wants any, from
    /// its last row.
    pub(super) fn draft_assisted(
        &mut self,
        asks: &[HeadAsk<'_>],
        out: &mut Vec<u32>,
    ) -> Result<(), ModelError> {
        out.clear();
        out.resize(asks.iter().map(|a| a.guesses).sum(), 0);
        let ps = self.cache.page_size();
        let Some(Drafting::Assistant(a)) = &mut self.head else {
            return Ok(());
        };
        let h = &mut a.host;
        h.open.clear();
        h.from.clear();
        h.ids.clear();
        for (k, ask) in asks.iter().enumerate().filter(|(_, a)| a.guesses > 0) {
            let row = (ask.row + ask.next.len()).wrapping_sub(1) as u32;
            let result = self.host.last_rows.iter().position(|&r| r == row);
            let held = ask.pages.len() * ps;
            let (Some(&token), Some(result)) = (ask.next.last(), result) else {
                return Err(ModelError::Batch(format!(
                    "the assistant is asked to go on from row {row}, which has no result"
                )));
            };
            let end = ask.pos + ask.next.len();
            if end > held || end >= self.max_context || ask.pages.len() > self.max_pages {
                return Err(ModelError::Batch(format!(
                    "the assistant is asked to go on from position {end}, in pages for {held}"
                )));
            }
            h.open.push(k);
            h.from.push(result as u32);
            h.ids.push(token);
        }
        if h.open.len() > self.max_batch {
            return Err(ModelError::Batch(format!(
                "{} asks of the assistant, at most {} allowed",
                h.open.len(),
                self.max_batch
            )));
        }
        if h.open.is_empty() {
            return Ok(());
        }
        let b = &self.backend;
        let results = self.host.last_rows.len() as u32;
        b.write_indices(&h.from, results, &mut a.from)?;
        b.gather_rows(&a.states, a.config.text.hidden_size, &a.from, &mut a.h)?;
        let most = asks.iter().map(|a| a.guesses).max().unwrap_or(0);
        let mut width = 0;
        for round in 0..most {
            if round == 0 || self.assistant_narrows(asks, round)? {
                width = self.assistant_rows(asks)?;
            }
            self.assistant_guess(asks, width, round, out)?;
        }
        Ok(())
    }

    /// Before round `round`: the next states, and the guesses they follow, of
    /// the asks that want more. Whether those are fewer than before.
    fn assistant_narrows(
        &mut self,
        asks: &[HeadAsk<'_>],
        round: usize,
    ) -> Result<bool, ModelError> {
        let Some(Drafting::Assistant(a)) = &mut self.head else {
            return Ok(false);
        };
        let (b, d, h) = (&self.backend, a.config.text.hidden_size, &mut a.host);
        let n = h.open.len();
        h.from.clear();
        h.ids.clear();
        let mut kept = 0;
        for i in 0..n {
            if asks[h.open[i]].guesses > round {
                h.from.push(i as u32);
                h.ids.push(h.found[i]);
                h.open[kept] = h.open[i];
                kept += 1;
            }
        }
        h.open.truncate(kept);
        if kept == n {
            b.matmul(&a.again, &a.x, n, d, &mut a.h)?;
            return Ok(false);
        }
        b.write_indices(&h.from, n as u32, &mut a.from)?;
        b.gather_rows(&a.x, d, &a.from, &mut a.post)?;
        b.matmul(&a.again, &a.post, kept, d, &mut a.h)?;
        Ok(true)
    }

    /// Writes where each open ask's query stands and what it sees: all of the
    /// text so far. Returns the pages a row of the table has.
    fn assistant_rows(&mut self, asks: &[HeadAsk<'_>]) -> Result<usize, ModelError> {
        let ps = self.cache.page_size();
        let Some(Drafting::Assistant(a)) = &mut self.head else {
            return Ok(0);
        };
        let h = &mut a.host;
        let n = h.open.len();
        let pages = h.open.iter().map(|&k| asks[k].pages.len());
        let width = table_width(pages, self.max_pages);
        for v in [&mut h.positions, &mut h.table, &mut h.near, &mut h.lens] {
            v.clear();
        }
        for (i, &k) in h.open.iter().enumerate() {
            let ask = &asks[k];
            let end = (ask.pos + ask.next.len()) as u32;
            h.positions.push(end);
            h.lens.push(end);
            h.table.extend_from_slice(ask.pages);
            h.table.resize((i + 1) * width, 0);
            if let Some(near) = &self.near {
                let total = near.layout.pages as u32;
                match ask.near {
                    Some(pages) => h.near.extend_from_slice(pages),
                    None => h.near.extend(ask.pages.iter().map(|p| p % total)),
                }
                h.near.resize((i + 1) * width, 0);
            }
        }
        h.zeros.clear();
        h.zeros.resize(n, 0);
        attention_tiles((0..n).map(|_| 1), 1, &mut h.tiles);
        let b = &self.backend;
        b.write_indices(&h.positions, self.max_context as u32, &mut self.positions)?;
        b.write_indices(&h.zeros, 1, &mut self.slots)?;
        b.write_indices(&h.table, self.cache.pages() as u32, &mut self.table)?;
        b.write_indices(&h.lens, (width * ps) as u32 + 1, &mut self.lens)?;
        b.write_indices(&h.tiles, n as u32 + 1, &mut self.tiles)?;
        if let Some(near) = &mut self.near {
            b.write_indices(&h.near, near.layout.pages as u32, &mut near.table)?;
        }
        Ok(width)
    }

    /// The assistant over the open asks' rows, and their guesses into `out`.
    fn assistant_guess(
        &mut self,
        asks: &[HeadAsk<'_>],
        width: usize,
        round: usize,
        out: &mut [u32],
    ) -> Result<(), ModelError> {
        let ps = self.cache.page_size();
        let kv = self.precision.kv_cache;
        let Some(Drafting::Assistant(a)) = &mut self.head else {
            return Ok(());
        };
        let b = &self.backend;
        let c = &a.config.text;
        let (n, d, eps, wide) = (
            a.host.open.len(),
            c.hidden_size,
            c.rms_norm_eps,
            a.config.model_width,
        );
        for scratch in [&mut self.xb, &mut self.gate_up, &mut self.ffn] {
            b.store_as(scratch, Dtype::F32)?;
        }
        b.write_indices(&a.host.ids, c.vocab_size as u32, &mut self.ids)?;
        b.gather_rows(&self.weights.embed, wide, &self.ids, &mut self.xb)?;
        if let Some(scale) = self.weights.embed_scale {
            b.scale(&mut self.xb, n * wide, scale)?;
        }
        b.matmul(&a.token, &self.xb, n, wide, &mut a.x)?;
        b.add_in_place(&mut a.h, &a.x, n * d)?;
        let step = PagedAttention {
            n_heads: c.n_heads,
            n_kv_heads: c.n_kv_heads,
            head_dim: c.head_dim,
            page_size: ps,
            max_pages: width,
            kernel: self.plan.kernel_for(n, true, width * ps),
            kv_dtype: kv,
            rules: c.score_rules(),
        };
        for (i, l) in a.layers.iter().enumerate() {
            b.rms_norm(&a.h, &l.norms[0], eps, n, &mut a.x)?;
            b.matmul(&l.wq, &a.x, n, d, &mut self.qkv)?;
            let (rotary_dim, rope_pairs) = c.rotary_of(i);
            let prep = QkvPrep {
                q_norm: Some(&l.q_norm),
                norm_eps: eps,
                rotary_dim,
                rope_pairs,
                rope_factor: c.rope_factor_of(i),
                ..QkvPrep::none()
            };
            // Queries alone: the keys and values are there.
            let layout = QkvLayout {
                n_heads: c.n_heads,
                n_kv_heads: 0,
                head_dim: c.head_dim_of(i),
            };
            let (k_cache, v_cache) = self.cache.layer_mut(l.reads);
            b.rope_write_kv(
                &self.qkv,
                layout,
                prep,
                &self.positions,
                c.theta(i),
                &self.slots,
                &mut self.q,
                k_cache,
                v_cache,
                kv,
            )?;
            let (k_cache, v_cache) = self.cache.layer(l.reads);
            let near = (self.near.as_ref()).filter(|_| self.cache.is_near(l.reads));
            b.paged_attention(
                &self.q,
                k_cache,
                v_cache,
                &fit_layer(c, &step, i, n, self.scores.len())?,
                near.map_or(&self.table, |n| &n.table),
                &self.lens,
                &self.tiles,
                &mut self.scores,
                &mut self.att,
            )?;
            b.matmul(&l.wo, &self.att, n, c.q_dim_of(i), &mut a.x)?;
            b.rms_norm(&a.x, &l.norms[1], eps, n, &mut a.post)?;
            b.add_rms_norm(&mut a.h, &a.post, &l.norms[2], eps, n, &mut a.x)?;
            let ff = c.intermediate_of(i);
            l.mlp.gate_up.matmul(b, &a.x, n, d, &mut self.gate_up)?;
            b.geglu(&self.gate_up, ff, n, &mut self.ffn)?;
            b.matmul(&l.mlp.down, &self.ffn, n, ff, &mut a.x)?;
            b.rms_norm(&a.x, &l.norms[3], eps, n, &mut a.post)?;
            b.add_in_place(&mut a.h, &a.post, n * d)?;
            if let Some(s) = l.scalar {
                b.scale(&mut a.h, n * d, s)?;
            }
        }
        b.rms_norm(&a.h, &a.final_norm, eps, n, &mut a.x)?;
        a.choose(b, n, &mut self.logits, &mut self.next)?;
        // Where each ask's guesses start.
        let mut open = a.host.open.iter().zip(&a.host.found).peekable();
        let mut at = 0;
        for (k, ask) in asks.iter().enumerate() {
            if let Some((_, &token)) = open.next_if(|(o, _)| **o == k) {
                out[at + round] = token;
            }
            at += ask.guesses;
        }
        Ok(())
    }
}
