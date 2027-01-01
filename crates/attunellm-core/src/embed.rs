//! Embeddings: the `EmbeddingModel` port, pooling, and the `embed_all` use
//! case.
//!
//! An embedding model reads each input whole (no generation) and turns the
//! hidden states of its tokens into one vector: the first token's (CLS),
//! their mean, or the last token's, as the model was trained, usually
//! scaled to unit length. sentence-transformers records the choice next to
//! the weights; the adapter that opens a model reads it from there.

use crate::generate::GenerateError;

/// How a sequence's token vectors become one vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pooling {
    /// The first token's: BERT's `[CLS]` (BGE, Snowflake Arctic).
    #[default]
    Cls,
    /// The mean over every token (all-MiniLM, E5, GTE, Nomic).
    Mean,
    /// The last token's (decoder embedders: Qwen3-Embedding, gte-Qwen2).
    LastToken,
}

impl Pooling {
    pub fn name(self) -> &'static str {
        match self {
            Pooling::Cls => "cls",
            Pooling::Mean => "mean",
            Pooling::LastToken => "last-token",
        }
    }
}

/// What a model's vectors go through after its last layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedSpec {
    pub pooling: Pooling,
    /// Scaled to unit length (cosine similarity is then a dot product).
    pub normalize: bool,
}

impl Default for EmbedSpec {
    fn default() -> Self {
        Self {
            pooling: Pooling::Cls,
            normalize: true,
        }
    }
}

/// Pools the hidden states of one sequence (`rows` rows of `dim`) into `out`.
pub fn pool(hidden: &[f32], dim: usize, spec: EmbedSpec, out: &mut [f32]) {
    let rows = hidden.len() / dim.max(1);
    assert!(
        rows > 0 && out.len() == dim,
        "pool: empty sequence or wrong output size"
    );
    match spec.pooling {
        Pooling::Cls => out.copy_from_slice(&hidden[..dim]),
        Pooling::LastToken => out.copy_from_slice(&hidden[(rows - 1) * dim..rows * dim]),
        Pooling::Mean => {
            out.fill(0.0);
            for row in hidden.chunks_exact(dim) {
                for (o, v) in out.iter_mut().zip(row) {
                    *o += v;
                }
            }
            out.iter_mut().for_each(|o| *o /= rows as f32);
        }
    }
    if spec.normalize {
        normalize(out);
    }
}

/// Scales `v` to unit length, as PyTorch's `F.normalize` (dividing by at
/// least 1e-12).
pub fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= norm);
}

/// The cosine of the angle between two vectors.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-12)
}

/// A model that turns token sequences into vectors.
pub trait EmbeddingModel {
    /// Values per vector.
    fn dim(&self) -> usize;

    /// The most sequences in one call.
    fn max_batch(&self) -> usize;

    /// The most tokens in one call, all sequences together.
    fn max_tokens(&self) -> usize;

    /// The most tokens one sequence may hold.
    fn max_context(&self) -> usize;

    /// One vector per input, `dim` values each, in order: pooled and
    /// (where the model asks) normalized. Every input is non-empty and fits
    /// the limits above.
    fn embed(&mut self, inputs: &[&[u32]]) -> Result<&[f32], GenerateError>;
}

/// What a `Dense` layer does to its sums.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DenseActivation {
    #[default]
    Identity,
    Tanh,
    Relu,
}

/// A layer that some embedders put their pooled vectors through
/// (sentence-transformers' `Dense`): `activation(weight · x + bias)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Dense {
    /// `outs` rows of `ins` values.
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    ins: usize,
    activation: DenseActivation,
}

impl Dense {
    /// A layer from `ins` values to as many as `weight` has rows of them;
    /// `None` if it has no whole rows, or `bias` another length.
    pub fn new(
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        ins: usize,
        activation: DenseActivation,
    ) -> Option<Self> {
        let whole = ins > 0 && !weight.is_empty() && weight.len().is_multiple_of(ins);
        let outs = weight.len() / ins.max(1);
        (whole && bias.as_ref().is_none_or(|b| b.len() == outs)).then_some(Self {
            weight,
            bias,
            ins,
            activation,
        })
    }

    pub fn outs(&self) -> usize {
        self.weight.len() / self.ins
    }

    pub fn ins(&self) -> usize {
        self.ins
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut out: Vec<f32> = (self.weight.chunks_exact(self.ins))
            .map(|row| row.iter().zip(x).map(|(w, x)| w * x).sum())
            .collect();
        for (o, b) in out.iter_mut().zip(self.bias.iter().flatten()) {
            *o += b;
        }
        match self.activation {
            DenseActivation::Identity => {}
            DenseActivation::Tanh => out.iter_mut().for_each(|o| *o = o.tanh()),
            DenseActivation::Relu => out.iter_mut().for_each(|o| *o = o.max(0.0)),
        }
        out
    }

    /// `self` and then `next` as one layer, which two without an activation
    /// between them are (EmbeddingGemma's go by way of four times the values).
    fn then(&self, next: &Dense) -> Option<Dense> {
        if self.activation != DenseActivation::Identity {
            return None;
        }
        let mut weight = vec![0.0; next.outs() * self.ins];
        for (out, by) in (weight.chunks_exact_mut(self.ins)).zip(next.weight.chunks_exact(next.ins))
        {
            for (&w, row) in by.iter().zip(self.weight.chunks_exact(self.ins)) {
                out.iter_mut().zip(row).for_each(|(o, v)| *o += w * v);
            }
        }
        let bias = match (&self.bias, &next.bias) {
            (None, bias) => bias.clone(),
            (Some(first), _) => {
                let mut sums: Vec<f32> = (next.weight.chunks_exact(next.ins))
                    .map(|row| row.iter().zip(first).map(|(w, b)| w * b).sum())
                    .collect();
                let more = next.bias.iter().flatten();
                sums.iter_mut().zip(more).for_each(|(s, b)| *s += b);
                Some(sums)
            }
        };
        Dense::new(weight, bias, self.ins, next.activation)
    }
}

/// An embedding model whose vectors go through layers of their own.
pub struct Projected {
    model: Box<dyn EmbeddingModel>,
    layers: Vec<Dense>,
    normalize: bool,
    out: Vec<f32>,
}

impl Projected {
    /// `layers` after `model`, which gives its vectors unscaled; the results
    /// are scaled to unit length if `normalize`. `None` if a layer does not
    /// take what comes before it.
    pub fn new(
        model: Box<dyn EmbeddingModel>,
        layers: Vec<Dense>,
        normalize: bool,
    ) -> Option<Self> {
        let mut dim = model.dim();
        let mut joined: Vec<Dense> = Vec::new();
        for layer in layers {
            if layer.ins != dim {
                return None;
            }
            dim = layer.outs();
            match joined.last().and_then(|last| last.then(&layer)) {
                Some(both) => *joined.last_mut()? = both,
                None => joined.push(layer),
            }
        }
        Some(Self {
            model,
            layers: joined,
            normalize,
            out: Vec::new(),
        })
    }
}

impl EmbeddingModel for Projected {
    fn dim(&self) -> usize {
        self.layers.last().map_or(self.model.dim(), Dense::outs)
    }

    fn max_batch(&self) -> usize {
        self.model.max_batch()
    }

    fn max_tokens(&self) -> usize {
        self.model.max_tokens()
    }

    fn max_context(&self) -> usize {
        self.model.max_context()
    }

    fn embed(&mut self, inputs: &[&[u32]]) -> Result<&[f32], GenerateError> {
        let dim = self.model.dim();
        self.out.clear();
        for pooled in self.model.embed(inputs)?.chunks_exact(dim) {
            let mut v = pooled.to_vec();
            for layer in &self.layers {
                v = layer.apply(&v);
            }
            if self.normalize {
                normalize(&mut v);
            }
            self.out.extend(v);
        }
        Ok(&self.out)
    }
}

/// `ids` cut to at most `max` tokens, keeping the last one (the `[SEP]` or
/// end-of-sequence a tokenizer adds), as a tokenizer's own truncation does.
pub fn truncate(ids: &[u32], max: usize) -> Vec<u32> {
    if ids.len() <= max || max == 0 {
        return ids.to_vec();
    }
    let mut cut = ids[..max - 1].to_vec();
    cut.push(ids[ids.len() - 1]);
    cut
}

/// Embeds every input, as many per call as the model takes. Inputs longer
/// than the model's context are truncated; an empty input is an error.
pub fn embed_all(
    model: &mut dyn EmbeddingModel,
    inputs: &[Vec<u32>],
) -> Result<Vec<Vec<f32>>, GenerateError> {
    let (max_ctx, max_tokens, max_batch) = (
        model.max_context().min(model.max_tokens()),
        model.max_tokens(),
        model.max_batch(),
    );
    if inputs.iter().any(|i| i.is_empty()) {
        return Err(GenerateError::Model("an empty input".to_string()));
    }
    let cut: Vec<Vec<u32>> = inputs.iter().map(|i| truncate(i, max_ctx)).collect();
    let dim = model.dim();
    let mut out = Vec::with_capacity(inputs.len());
    let mut start = 0;
    while start < cut.len() {
        let (mut end, mut tokens) = (start, 0);
        while end < cut.len() && end - start < max_batch && tokens + cut[end].len() <= max_tokens {
            tokens += cut[end].len();
            end += 1;
        }
        let batch: Vec<&[u32]> = cut[start..end].iter().map(Vec::as_slice).collect();
        let vectors = model.embed(&batch)?;
        out.extend(vectors.chunks_exact(dim).map(<[f32]>::to_vec));
        start = end;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooling_takes_the_first_the_mean_or_the_last() {
        let hidden = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 3 rows of 2
        let mut out = [0.0; 2];
        let raw = |pooling| EmbedSpec {
            pooling,
            normalize: false,
        };
        pool(&hidden, 2, raw(Pooling::Cls), &mut out);
        assert_eq!(out, [1.0, 2.0]);
        pool(&hidden, 2, raw(Pooling::Mean), &mut out);
        assert_eq!(out, [3.0, 4.0]);
        pool(&hidden, 2, raw(Pooling::LastToken), &mut out);
        assert_eq!(out, [5.0, 6.0]);
        pool(&hidden, 2, EmbedSpec::default(), &mut out);
        let n = 5f32.sqrt();
        assert!((out[0] - 1.0 / n).abs() < 1e-6 && (out[1] - 2.0 / n).abs() < 1e-6);
    }

    #[test]
    fn truncation_keeps_the_closing_token() {
        assert_eq!(truncate(&[101, 5, 6, 7, 102], 3), vec![101, 5, 102]);
        assert_eq!(truncate(&[1, 2], 5), vec![1, 2]);
        assert!((cosine(&[1.0, 0.0], &[1.0, 1.0]) - 0.70710677).abs() < 1e-6);
    }

    /// A model whose vector for an input is (its length, its first id).
    struct Lengths {
        calls: Vec<usize>,
        out: Vec<f32>,
    }

    impl EmbeddingModel for Lengths {
        fn dim(&self) -> usize {
            2
        }
        fn max_batch(&self) -> usize {
            2
        }
        fn max_tokens(&self) -> usize {
            6
        }
        fn max_context(&self) -> usize {
            4
        }
        fn embed(&mut self, inputs: &[&[u32]]) -> Result<&[f32], GenerateError> {
            assert!(inputs.len() <= 2 && inputs.iter().map(|i| i.len()).sum::<usize>() <= 6);
            self.calls.push(inputs.len());
            self.out = inputs
                .iter()
                .flat_map(|i| [i.len() as f32, i[0] as f32])
                .collect();
            Ok(&self.out)
        }
    }

    #[test]
    fn layers_after_the_pooling_are_applied_in_order_and_joined_where_they_can_be() {
        let plain = |w: &[f32], b: Option<&[f32]>, ins| {
            Dense::new(
                w.to_vec(),
                b.map(<[f32]>::to_vec),
                ins,
                DenseActivation::Identity,
            )
            .unwrap()
        };
        // 2 values to 3, and those to 2.
        let wide = plain(&[1.0, 0.0, 0.0, 2.0, 1.0, 1.0], Some(&[0.5, 0.0, -1.0]), 2);
        let back = plain(&[1.0, 1.0, 0.0, 0.0, 0.0, 3.0], Some(&[0.0, 10.0]), 3);
        let squashed = Dense {
            activation: DenseActivation::Tanh,
            ..wide.clone()
        };
        let model = || {
            Box::new(Lengths {
                calls: Vec::new(),
                out: Vec::new(),
            })
        };
        let run = |layers: Vec<Dense>, normalize| {
            let mut m = Projected::new(model(), layers, normalize).unwrap();
            let out = m.embed(&[&[7, 7], &[3]]).unwrap().to_vec();
            (m.layers.len(), m.dim(), out)
        };
        // (2, 7): (2.5, 14, 8), then (16.5, 34); (1, 3): (1.5, 6, 3), (7.5, 19).
        let (layers, dim, out) = run(vec![wide.clone(), back.clone()], false);
        assert_eq!(
            (layers, dim, &out[..]),
            (1, 2, &[16.5, 34.0, 7.5, 19.0][..])
        );
        let (layers, _, out) = run(vec![squashed, back.clone()], false);
        let want = 2.5f32.tanh() + 14f32.tanh();
        assert!(layers == 2 && (out[0] - want).abs() < 1e-6, "{out:?}");
        let (_, _, out) = run(vec![wide, back.clone()], true);
        assert!(
            (out[0] - 16.5 / 16.5f32.hypot(34.0)).abs() < 1e-6,
            "{out:?}"
        );
        assert!(Projected::new(model(), vec![back], false).is_none());
        assert!(Dense::new(vec![0.0; 5], None, 2, DenseActivation::Identity).is_none());
    }

    #[test]
    fn embed_all_packs_calls_within_the_limits_and_keeps_the_order() {
        let mut m = Lengths {
            calls: Vec::new(),
            out: Vec::new(),
        };
        let inputs = vec![
            vec![1, 2, 3],
            vec![4],
            vec![5, 6, 7, 8, 9, 10],
            vec![11, 12],
        ];
        let out = embed_all(&mut m, &inputs).unwrap();
        // The third is cut to 4 tokens; calls hold at most 2 inputs and 6 tokens.
        assert_eq!(
            out,
            vec![
                vec![3.0, 1.0],
                vec![1.0, 4.0],
                vec![4.0, 5.0],
                vec![2.0, 11.0]
            ]
        );
        assert_eq!(m.calls, vec![2, 2]);
        assert!(embed_all(&mut m, &[vec![]]).is_err());
    }
}
