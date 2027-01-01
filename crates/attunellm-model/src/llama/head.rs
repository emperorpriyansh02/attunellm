//! An EAGLE-3 head beside its model (see `eagle.rs` for what it computes).
//!
//! Every step of the model leaves the head's projected states of its rows.
//! `Llama::draft` then reads the rows whose next token is known, all prompts'
//! too, and goes on from each sequence's last one, a token a round. The
//! head's keys and values are one more layer of the model's KV cache, so they
//! share its pages, and a page found in the prefix cache has both. Of such a
//! page the head's last token may have been read before another next token
//! than now: that can make a guess worse, never an answer, which the model
//! checks.

use attunellm_core::{
    AttentionPlan, Backend, DeviceBuffer, Dtype, HeadAsk, PagedAttention, QkvLayout, QkvPrep,
    attention_tiles, int8_cache_fits,
};

use super::{
    Drafting, FusedMlp, LAYER_FALLBACKS, Llama, ScratchRoom, scratch_of, table_width, tiles_for,
};
use crate::drafter::Drafter;
use crate::eagle::{HeadConfig, HeadWeights};
use crate::error::ModelError;
use crate::matrix::{table_dtype, upload_values};

/// The head on the device.
pub(super) struct DeviceHead<B: Backend> {
    pub config: HeadConfig,
    /// The model's token for each of its choices.
    ids: Vec<u32>,
    /// Its layer of the KV cache.
    cache_layer: usize,
    layout: QkvLayout,
    project: Vec<B::Buffer>,
    qkv_token: B::Buffer,
    qkv_state: B::Buffer,
    wo: B::Buffer,
    mlp: FusedMlp<B::Buffer>,
    token_norm: B::Buffer,
    state_norm: B::Buffer,
    mlp_norm: B::Buffer,
    final_norm: B::Buffer,
    lm_head: B::Buffer,
    embed: Option<B::Buffer>,
    /// The projected state of each row of the last step, and how many.
    states: B::Buffer,
    rows: usize,
    /// The rows being read: their states, and scratch.
    h: B::Buffer,
    normed: B::Buffer,
    /// Which rows of the step, or of the round before, they are.
    from: B::Indices,
    host: HostHead,
}

/// Host-side copies of a round's indices, reused every round.
#[derive(Default)]
struct HostHead {
    from: Vec<u32>,
    ids: Vec<u32>,
    positions: Vec<u32>,
    slots: Vec<u32>,
    table: Vec<u32>,
    lens: Vec<u32>,
    last: Vec<u32>,
    tiles: Vec<u32>,
    chunks: Vec<usize>,
    /// The asks still guessing, as indices.
    open: Vec<usize>,
    found: Vec<u32>,
}

impl<B: Backend> DeviceHead<B> {
    /// Uploads a head for a model whose steps have up to `rows` rows, its
    /// matrices stored as `wd`, the KV cache as `kv`.
    pub fn new(
        b: &B,
        config: HeadConfig,
        w: &HeadWeights,
        cache_layer: usize,
        rows: usize,
        (wd, kv): (Dtype, Dtype),
    ) -> Result<Self, ModelError> {
        let c = &config;
        if kv.has_codes() && !int8_cache_fits(c.head_dim) {
            return Err(ModelError::Unsupported(format!(
                "an {} KV cache with an EAGLE-3 head of {} values a head",
                kv.name(),
                c.head_dim
            )));
        }
        let d = c.hidden_size;
        let matrix = |w: &[f32], cols| upload_values(b, w, wd, cols);
        Ok(Self {
            layout: QkvLayout {
                n_heads: c.n_heads,
                n_kv_heads: c.n_kv_heads,
                head_dim: c.head_dim,
            },
            project: (w.project.iter())
                .map(|w| matrix(w, d))
                .collect::<Result<_, _>>()?,
            qkv_token: matrix(&w.qkv_token, d)?,
            qkv_state: matrix(&w.qkv_state, d)?,
            wo: matrix(&w.wo, c.n_heads * c.head_dim)?,
            mlp: FusedMlp {
                gate_up: matrix(&[&w.gate[..], &w.up].concat(), d)?,
                down: matrix(&w.down, c.intermediate_size)?,
            },
            token_norm: b.upload(&w.token_norm)?,
            state_norm: b.upload(&w.state_norm)?,
            mlp_norm: b.upload(&w.mlp_norm)?,
            final_norm: b.upload(&w.final_norm)?,
            lm_head: matrix(&w.lm_head, d)?,
            embed: match &w.embed {
                Some(table) => Some(b.upload_as(table, table_dtype(wd))?),
                None => None,
            },
            states: b.alloc(rows * d)?,
            rows: 0,
            h: b.alloc(rows * d)?,
            normed: b.alloc(rows * d)?,
            from: b.alloc_indices(rows)?,
            ids: w.ids.clone(),
            host: HostHead::default(),
            cache_layer,
            config,
        })
    }

    /// Adds what the head takes of the state `x` of a step's `rows` rows that
    /// layer `layer` is about to read (the last one's output, past them all).
    pub fn read_state(
        &mut self,
        b: &B,
        layer: usize,
        x: &B::Buffer,
        rows: usize,
        scratch: &mut B::Buffer,
    ) -> Result<(), ModelError> {
        let c = &self.config;
        let first = (0..c.states.len()).min_by_key(|&i| c.states[i]);
        for (i, w) in self.project.iter().enumerate() {
            if c.states[i] != layer {
                continue;
            }
            if Some(i) == first {
                b.matmul(w, x, rows, c.hidden_size, &mut self.states)?;
            } else {
                b.matmul(w, x, rows, c.hidden_size, scratch)?;
                b.add_in_place(&mut self.states, scratch, rows * c.hidden_size)?;
            }
        }
        Ok(())
    }

    /// The last step had so many rows.
    pub fn stepped(&mut self, rows: usize) {
        self.rows = rows;
    }

    /// The head's attention: on the plan's kernel for such a step if that
    /// runs its heads, else on one that does.
    fn attention(
        &self,
        plan: AttentionPlan,
        (page_size, max_pages, kv_dtype): (usize, usize, Dtype),
        rows: usize,
        decode: bool,
        room: usize,
    ) -> Result<PagedAttention, ModelError> {
        std::iter::once(plan.kernel_for(rows, decode, max_pages * page_size))
            .chain(LAYER_FALLBACKS)
            .map(|kernel| PagedAttention {
                n_heads: self.config.n_heads,
                n_kv_heads: self.config.n_kv_heads,
                head_dim: self.config.head_dim,
                page_size,
                max_pages,
                kernel,
                kv_dtype,
                rules: Default::default(),
            })
            .find(|p| p.supported() && p.scratch(rows).is_some_and(|need| need <= room))
            .ok_or_else(|| {
                ModelError::Batch(format!(
                    "no attention kernel runs the EAGLE-3 head on {rows} rows"
                ))
            })
    }
}

/// The most values a row of the model's scratch must hold for a head.
pub(super) struct HeadRoom {
    pub qkv: usize,
    pub q: usize,
    pub ff: usize,
    /// The heads of the layer of the KV cache it writes, if it has one.
    pub kv_heads: Option<(usize, usize)>,
}

impl HeadRoom {
    pub fn of(drafter: &Drafter) -> Self {
        let c = match drafter {
            Drafter::Eagle(c, _) => c,
            Drafter::Assistant(both) => return Self::of_assistant(&both.0),
        };
        Self {
            qkv: (c.n_heads + 2 * c.n_kv_heads) * c.head_dim,
            q: c.n_heads * c.head_dim,
            // The second half of the queries, keys and values goes through
            // the feed-forward's buffer, of two such values a row.
            ff: c
                .intermediate_size
                .max((c.n_heads + 2 * c.n_kv_heads) * c.head_dim),
            kv_heads: Some((c.n_kv_heads, c.head_dim)),
        }
    }

    pub fn scratch(drafter: &Drafter, room: ScratchRoom) -> usize {
        let c = match drafter {
            Drafter::Eagle(c, _) => c,
            Drafter::Assistant(both) => return Self::scratch_of_assistant(&both.0, room),
        };
        let heads = [(c.n_kv_heads, c.head_dim)];
        scratch_of(c.n_heads, &heads, room)
    }
}

impl<B: Backend> Llama<B> {
    /// Whether something that drafts for the model was loaded with it.
    pub fn has_head(&self) -> bool {
        self.head.is_some()
    }

    /// The head reads the asked rows of the last step and guesses what comes
    /// after them: each ask's guesses, one ask after another, go into `out`.
    /// The model's steps must not come between a step and its asks.
    pub fn draft(&mut self, asks: &[HeadAsk<'_>], out: &mut Vec<u32>) -> Result<(), ModelError> {
        out.clear();
        if asks.is_empty() {
            return Ok(());
        }
        let ps = self.cache.page_size();
        let (max_pages, max_batch) = (self.max_pages, self.max_batch);
        let head = match &mut self.head {
            Some(Drafting::Eagle(head)) => head,
            Some(Drafting::Assistant(_)) => return self.draft_assisted(asks, out),
            None => {
                return Err(ModelError::Batch(
                    "a model without anything that drafts for it".to_string(),
                ));
            }
        };
        let h = &mut head.host;
        if asks.len() > max_batch {
            return Err(ModelError::Batch(format!(
                "{} asks of the head, at most {max_batch} allowed",
                asks.len()
            )));
        }
        h.from.clear();
        h.ids.clear();
        h.last.clear();
        h.open.clear();
        for (k, a) in asks.iter().enumerate() {
            let end = a.pos + a.next.len() + a.guesses.saturating_sub(1);
            let held = a.pages.len() * ps;
            if a.next.is_empty()
                || a.row + a.next.len() > head.rows
                || end > held
                || a.pages.len() > max_pages
            {
                return Err(ModelError::Batch(format!(
                    "the head is asked for rows {} to {} of {}, up to position {end} in pages for {held}",
                    a.row,
                    a.row + a.next.len(),
                    head.rows
                )));
            }
            h.from
                .extend((a.row..a.row + a.next.len()).map(|r| r as u32));
            h.ids.extend_from_slice(a.next);
            h.last.push(h.ids.len() as u32 - 1);
            if a.guesses > 0 {
                h.open.push(k);
            }
        }
        let rows = h.ids.len();
        if rows > self.max_tokens {
            return Err(ModelError::Batch(format!(
                "{rows} rows for the head, at most {}",
                self.max_tokens
            )));
        }
        let most = asks.iter().map(|a| a.guesses).max().unwrap_or(0);
        out.resize(asks.iter().map(|a| a.guesses).sum(), 0);
        let (b, d) = (&self.backend, head.config.hidden_size);
        b.write_indices(&h.from, head.rows as u32, &mut head.from)?;
        b.gather_rows(&head.states, d, &head.from, &mut head.h)?;
        // The rows to read first, then a guess a round.
        h.chunks.clear();
        h.chunks.extend(asks.iter().map(|a| a.next.len()));
        self.head_rows(asks, 0)?;
        for round in 0..most {
            self.head_guess(asks, round, out)?;
            if round + 1 < most {
                self.head_rows(asks, round + 1)?;
            }
        }
        Ok(())
    }

    /// The layer over a round's rows: `host` has their tokens, `h` their
    /// states, and `h` gets the layer's output. Round 0's are the asked rows
    /// of the step, a later one's the last guess of each open ask.
    fn head_rows(&mut self, asks: &[HeadAsk<'_>], round: usize) -> Result<(), ModelError> {
        let ps = self.cache.page_size();
        let kv = self.precision.kv_cache;
        let Some(Drafting::Eagle(head)) = self.head.as_mut() else {
            return Ok(());
        };
        let rows = head.host.ids.len();
        let short = self.short_chunk;
        let decode = rows <= self.max_batch && head.host.chunks.iter().all(|&n| n <= short);
        let width = table_width(asks.iter().map(|a| a.pages.len()), self.max_pages);
        let shape = (ps, width, kv);
        let attn = head.attention(self.plan, shape, rows, decode, self.scores.len())?;
        let h = &mut head.host;
        for v in [&mut h.positions, &mut h.slots, &mut h.table, &mut h.lens] {
            v.clear();
        }
        let mut row = |a: &HeadAsk<'_>, pos: usize| {
            h.positions.push(pos as u32);
            h.slots
                .push(a.pages[pos / ps] * ps as u32 + (pos % ps) as u32);
            h.table.extend_from_slice(a.pages);
            h.table.resize(h.table.len() + width - a.pages.len(), 0);
            h.lens.push(pos as u32 + 1);
        };
        if round == 0 {
            for a in asks {
                (a.pos..a.pos + a.next.len()).for_each(|pos| row(a, pos));
            }
        } else {
            for &k in &h.open {
                row(&asks[k], asks[k].pos + asks[k].next.len() - 1 + round);
            }
        }
        attention_tiles(h.chunks.iter().copied(), tiles_for(&attn), &mut h.tiles);
        let b = &self.backend;
        let pages = self.cache.pages() as u32;
        b.write_indices(&h.ids, self.config.vocab_size as u32, &mut self.ids)?;
        b.write_indices(&h.positions, self.max_context as u32, &mut self.positions)?;
        b.write_indices(&h.slots, self.cache.slots() as u32, &mut self.slots)?;
        b.write_indices(&h.table, pages, &mut self.table)?;
        let limit = (width * ps) as u32 + 1;
        b.write_indices(&h.lens, limit, &mut self.lens)?;
        b.write_indices(&h.tiles, rows as u32 + 1, &mut self.tiles)?;

        let c = &head.config;
        let (d, eps, width) = (c.hidden_size, c.norm_eps, head.layout.width());
        for scratch in [&mut self.xb, &mut self.gate_up, &mut self.ffn] {
            b.store_as(scratch, Dtype::F32)?;
        }
        // Queries, keys and values: off the token's embedding, off the state.
        let table = head.embed.as_ref().unwrap_or(&self.weights.embed);
        b.gather_rows(table, d, &self.ids, &mut self.xb)?;
        b.rms_norm(&self.xb, &head.token_norm, eps, rows, &mut head.normed)?;
        b.matmul(&head.qkv_token, &head.normed, rows, d, &mut self.qkv)?;
        b.rms_norm(&head.h, &head.state_norm, eps, rows, &mut head.normed)?;
        b.matmul(&head.qkv_state, &head.normed, rows, d, &mut self.gate_up)?;
        b.add_in_place(&mut self.qkv, &self.gate_up, rows * width)?;
        let (k_cache, v_cache) = self.cache.layer_mut(head.cache_layer);
        b.rope_write_kv(
            &self.qkv,
            head.layout,
            QkvPrep {
                norm_eps: eps,
                ..QkvPrep::none()
            },
            &self.positions,
            c.rope_theta,
            &self.slots,
            &mut self.q,
            k_cache,
            v_cache,
            kv,
        )?;
        let (k_cache, v_cache) = self.cache.layer(head.cache_layer);
        b.paged_attention(
            &self.q,
            k_cache,
            v_cache,
            &attn,
            &self.table,
            &self.lens,
            &self.tiles,
            &mut self.scores,
            &mut self.att,
        )?;
        b.matmul(
            &head.wo,
            &self.att,
            rows,
            head.layout.q_dim(),
            &mut self.proj,
        )?;
        if c.norm_before_residual {
            b.copy(&head.normed, 0, &mut head.h, 0, rows * d)?;
        }
        b.add_rms_norm(
            &mut head.h,
            &self.proj,
            &head.mlp_norm,
            eps,
            rows,
            &mut self.xb,
        )?;
        b.matmul(&head.mlp.gate_up, &self.xb, rows, d, &mut self.gate_up)?;
        b.swiglu(&self.gate_up, c.intermediate_size, rows, &mut self.ffn)?;
        b.matmul(
            &head.mlp.down,
            &self.ffn,
            rows,
            c.intermediate_size,
            &mut self.proj,
        )?;
        b.add_in_place(&mut head.h, &self.proj, rows * d)?;
        Ok(())
    }

    /// Each open ask's guess of this round, off the last of its rows, into
    /// `out`; then the next round's rows for those that want more.
    fn head_guess(
        &mut self,
        asks: &[HeadAsk<'_>],
        round: usize,
        out: &mut [u32],
    ) -> Result<(), ModelError> {
        let b = &self.backend;
        let Some(Drafting::Eagle(head)) = self.head.as_mut() else {
            return Ok(());
        };
        let h = &mut head.host;
        let d = head.config.hidden_size;
        let before = h.ids.len() as u32;
        // The last row of each open ask: in round 0 every ask has rows.
        if round == 0 {
            let last = std::mem::take(&mut h.last);
            h.from.clear();
            h.from.extend(h.open.iter().map(|&k| last[k]));
            h.last = last;
        } else {
            h.from.clear();
            h.from.extend(0..h.open.len() as u32);
        }
        let n = h.open.len();
        b.write_indices(&h.from, before, &mut self.last_rows)?;
        b.gather_rows(&head.h, d, &self.last_rows, &mut self.last)?;
        let eps = head.config.norm_eps;
        b.rms_norm(&self.last, &head.final_norm, eps, n, &mut self.last_normed)?;
        b.matmul(&head.lm_head, &self.last_normed, n, d, &mut self.logits)?;
        b.argmax_rows(&self.logits, head.config.draft_vocab, n, &mut self.next)?;
        h.found.resize(n, 0);
        b.read_indices(&self.next, &mut h.found[..n])?;
        let mut at = 0;
        let mut open = h.open.iter().zip(&h.found).peekable();
        for (k, a) in asks.iter().enumerate() {
            if let Some((_, &choice)) = open.next_if(|&(&o, _)| o == k) {
                out[at + round] = head.ids[choice as usize];
            }
            at += a.guesses;
        }
        // The next round: those with more to guess, their guess and state.
        h.from.clear();
        h.ids.clear();
        let mut kept = 0;
        for i in 0..n {
            let k = h.open[i];
            if asks[k].guesses > round + 1 {
                h.from.push(i as u32);
                h.ids.push(head.ids[h.found[i] as usize]);
                h.open[kept] = k;
                kept += 1;
            }
        }
        h.open.truncate(kept);
        h.chunks.clear();
        h.chunks.resize(kept, 1);
        if kept > 0 {
            b.write_indices(&h.from, n as u32, &mut head.from)?;
            b.gather_rows(&self.last, d, &head.from, &mut head.h)?;
        }
        Ok(())
    }
}
