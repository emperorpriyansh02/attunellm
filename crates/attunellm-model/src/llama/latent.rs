//! Latent attention on a device (Mistral Small 4): what makes a step's
//! queries, keys and values, and what makes values of the attention's output.
//! See `attunellm_core::latent`.

use attunellm_core::{Backend, HeadMatmul, LatentPlace};

use crate::config::{LatentAttention, LlamaConfig};
use crate::error::ModelError;
use crate::matrix::{Matrix, upload_matrix};
use crate::weights::{AttentionWeights, LatentWeights};

pub(super) struct DeviceLatent<T> {
    shape: LatentAttention,
    heads: usize,
    hidden: usize,
    /// The queries' matrix, and the one of the latent and what rotary turns.
    wq: T,
    wk: T,
    rest: LatentWeights<T>,
}

/// A step's rows between the products.
pub(super) struct LatentScratch<T> {
    query: [T; 2],
    heads: T,
    latents: T,
    values: T,
}

impl<T> LatentScratch<T> {
    pub fn new<B: Backend<Buffer = T>>(
        b: &B,
        c: &LlamaConfig,
        rows: usize,
    ) -> Result<Option<Self>, ModelError> {
        let Some(a) = c.latent else { return Ok(None) };
        let of = |values: usize| b.alloc(rows * values);
        let query = a.query.unwrap_or(0);
        Ok(Some(Self {
            query: [of(query)?, of(query)?],
            heads: of(c.n_heads * (a.turned + a.still))?,
            latents: of(a.turned + a.latent)?,
            values: of(c.n_heads * a.value)?,
        }))
    }
}

/// RMSNorm's epsilon in front of the latents: transformers leaves the class's
/// own, whatever the config says.
const EPS: f32 = 1e-6;

impl<T> DeviceLatent<T> {
    pub fn upload<B: Backend<Buffer = T>>(
        b: &B,
        c: &LlamaConfig,
        a: &AttentionWeights<Vec<f32>, Matrix>,
        wd: attunellm_core::Dtype,
    ) -> Result<Option<Self>, ModelError> {
        let (Some(shape), Some(l)) = (c.latent, &a.latent) else {
            return Ok(None);
        };
        let hidden = c.hidden_size;
        let query = match &l.query {
            Some((w, norm)) => Some((upload_matrix(b, &[w], wd, hidden)?, b.upload(norm)?)),
            None => None,
        };
        Ok(Some(Self {
            shape,
            heads: c.n_heads,
            hidden,
            wq: upload_matrix(b, &[&a.wq], wd, shape.query.unwrap_or(hidden))?,
            wk: upload_matrix(b, &[&a.wk], wd, hidden)?,
            rest: LatentWeights {
                query,
                norm: b.upload(&l.norm)?,
                keys: b.upload(&l.keys)?,
                values: b.upload(&l.values)?,
            },
        }))
    }

    /// Whether the products with the hidden state take f16 activations.
    pub fn takes_halves<B: Backend<Buffer = T>>(&self, b: &B, rows: usize) -> bool {
        let query = self.rest.query.as_ref().map_or(&self.wq, |(w, _)| w);
        [query, &self.wk]
            .into_iter()
            .all(|w| b.matmul_takes_halves(w, rows))
    }

    /// The step's queries, keys and values of its `n` normed rows `x`, as
    /// `QkvLayout` has them.
    pub fn project<B: Backend<Buffer = T>>(
        &self,
        b: &B,
        x: &T,
        n: usize,
        s: &mut LatentScratch<T>,
        qkv: &mut T,
    ) -> Result<(), ModelError> {
        let a = self.shape;
        let key = a.turned + a.latent;
        let row = (self.heads + 2) * key;
        match (&self.rest.query, a.query) {
            (Some((w, norm)), Some(rank)) => {
                let [made, normed] = &mut s.query;
                b.matmul(w, x, n, self.hidden, made)?;
                b.rms_norm(made, norm, EPS, n, normed)?;
                b.matmul(&self.wq, normed, n, rank, &mut s.heads)?;
            }
            _ => b.matmul(&self.wq, x, n, self.hidden, &mut s.heads)?,
        }
        let keys = HeadMatmul {
            heads: self.heads,
            skip: a.turned,
            keep: true,
            ins: a.still,
            outs: a.latent,
            row,
        };
        b.matmul_heads(&self.rest.keys, &s.heads, n, &keys, qkv)?;
        b.matmul(&self.wk, x, n, self.hidden, &mut s.latents)?;
        let place = LatentPlace {
            turned: a.turned,
            latent: a.latent,
            at: self.heads * key,
            times: 2,
            row,
        };
        b.norm_latents(&s.latents, &self.rest.norm, EPS, n, &place, qkv)?;
        Ok(())
    }

    /// The heads' values of the sums of latents the attention leaves.
    pub fn values<'s, B: Backend<Buffer = T>>(
        &self,
        b: &B,
        att: &T,
        n: usize,
        s: &'s mut LatentScratch<T>,
    ) -> Result<&'s T, ModelError> {
        let a = self.shape;
        let values = HeadMatmul {
            heads: self.heads,
            skip: a.turned,
            keep: false,
            ins: a.latent,
            outs: a.value,
            row: self.heads * a.value,
        };
        b.matmul_heads(&self.rest.values, att, n, &values, &mut s.values)?;
        Ok(&s.values)
    }
}
