//! Qwen4's n-gram embeddings: beside its own, a token has an embedding for
//! the two and the three tokens that end with it. Each such n-gram is hashed
//! into tables of about ten million rows, several times over with as many
//! small vectors side by side (a table for each `head`), so there is no list
//! of n-grams. An end-of-text token starts n-grams anew.
//!
//! The tables are most of the model's file (Qwen4-35B-A3B's have 20 billion
//! values, 41 GB of bf16) and a token reads sixteen rows of 128 values. They
//! stay in the file, mapped into memory: the operating system reads the
//! pages that are asked for and keeps those it has room for.

use attunellm_core::{SharedBytes, WeightError, WeightSource, f8e4m3_to_f32};
use attunellm_quant::{DequantRegistry, NumberFormat};

use crate::error::ModelError;

/// How one layer's n-grams become rows of its table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramConfig {
    /// The layer, from 0, whose input takes them.
    pub layer: usize,
    /// Values of all of a token's rows together.
    pub dim: usize,
    /// Taps of the convolution after them; it skips `order` tokens a tap.
    pub conv_kernel: usize,
    /// The longest n-gram.
    pub order: usize,
    /// Rows for each length of n-gram, from two tokens on.
    pub heads: usize,
    /// Each head's rows, a prime, and where they start in the table.
    pub sizes: Vec<u64>,
    pub offsets: Vec<u64>,
    /// What each token of an n-gram, the last one first, is multiplied by.
    pub multipliers: Vec<u64>,
    /// The token n-grams do not reach across.
    pub eos: u32,
    /// Rows in the table, with its padding.
    pub rows: u64,
}

/// What `NgramConfig::new` goes by: `config.json`'s numbers.
pub(crate) struct NgramSpec {
    pub vocab: usize,
    pub seed: u64,
    pub base: u64,
    pub multiple: u64,
}

impl NgramConfig {
    /// The hashing of the `index`th layer with n-grams, as transformers'
    /// `Qwen4ExpTextNGramEmbedding` works it out.
    pub(crate) fn new(
        [index, layer]: [usize; 2],
        dim: usize,
        conv_kernel: usize,
        [order, heads]: [usize; 2],
        eos: u32,
        spec: &NgramSpec,
    ) -> Result<Self, ModelError> {
        let all = order.saturating_sub(1) * heads;
        if all == 0 || dim == 0 || !dim.is_multiple_of(all) || order > 8 || spec.multiple == 0 {
            return Err(ModelError::Config(format!(
                "n-gram embeddings of {dim} values from {all} rows of n-grams up to {order} tokens"
            )));
        }
        // The primes after the base, in order through every layer's heads.
        let mut primes = primes_from(spec.base).skip(index * all);
        let sizes: Vec<u64> = primes.by_ref().take(all).collect();
        let offsets = sizes
            .iter()
            .scan(0, |at, size| {
                let start = *at;
                *at += size;
                Some(start)
            })
            .collect();
        let total: u64 = sizes.iter().sum();
        let most = (i64::MAX as u64 / spec.vocab.max(1) as u64 / 2).max(1);
        let seed = spec.seed.wrapping_add(10007 * index as u64);
        let multipliers = (1..=order as u64)
            .map(|i| {
                let mixed = splitmix64(seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(i)));
                2 * (mixed % most) + 1
            })
            .collect();
        Ok(Self {
            layer,
            dim,
            conv_kernel,
            order,
            heads,
            sizes,
            offsets,
            multipliers,
            eos,
            rows: total.next_multiple_of(spec.multiple),
        })
    }

    /// Tokens before a chunk its n-grams reach.
    pub fn context(&self) -> usize {
        self.order - 1
    }

    /// Rows a token reads, and values in each.
    pub fn picks(&self) -> usize {
        self.sizes.len()
    }

    pub fn row_dim(&self) -> usize {
        self.dim / self.picks()
    }

    /// Appends each of `tokens`' rows of the table, `picks` a token. `context`
    /// has the `context()` tokens before them; it is left with those before
    /// the next.
    pub fn rows_of(&self, context: &mut [u32], tokens: &[u32], out: &mut Vec<u64>) {
        let n = context.len();
        // The token `back` before number `t` of `tokens`.
        let at = |t: usize, back: usize| match t.checked_sub(back) {
            Some(i) => tokens[i],
            None => context[n + t - back],
        };
        for (t, &token) in tokens.iter().enumerate() {
            let mut mixed = u64::from(token) * self.multipliers[0];
            let mut ended = false;
            for back in 1..self.order {
                ended |= at(t, back) == self.eos;
                let token = if ended { self.eos } else { at(t, back) };
                mixed ^= u64::from(token) * self.multipliers[back];
                let heads = (back - 1) * self.heads..back * self.heads;
                out.extend(heads.map(|h| self.offsets[h] + mixed % self.sizes[h]));
            }
        }
        let kept = tokens.len().min(n);
        context.copy_within(kept.., 0);
        context[n - kept..].copy_from_slice(&tokens[tokens.len() - kept..]);
    }
}

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

fn splitmix64(value: u64) -> u64 {
    let v = value.wrapping_add(SPLITMIX_GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

/// The primes from `start` on.
fn primes_from(start: u64) -> impl Iterator<Item = u64> {
    let prime = |v: &u64| {
        *v == 2
            || (*v > 2
                && !v.is_multiple_of(2)
                && (3..)
                    .step_by(2)
                    .take_while(|d| d * d <= *v)
                    .all(|d| !v.is_multiple_of(d)))
    };
    (start..).filter(prime)
}

/// One layer's table, in the file it came in.
pub struct NgramTable {
    /// The table in pieces of rows (a checkpoint's shards), and the first
    /// row of each.
    parts: Vec<(u64, SharedBytes)>,
    rows: u64,
    dim: usize,
    row_bytes: usize,
    format: RowFormat,
}

enum RowFormat {
    Encoded(NumberFormat, DequantRegistry),
    /// FP8 E4M3 codes, as the values they stand for.
    F8(Box<[f32; 256]>),
}

impl NgramTable {
    /// Finds `c`'s table in `source`: `{name}.shard_0.weight` and so on, or
    /// `{name}.weight` whole; FP8's with one scale in `{name}.weight_scale`.
    pub(crate) fn open(
        source: &dyn WeightSource,
        name: &str,
        c: &NgramConfig,
    ) -> Result<Self, ModelError> {
        let shard = |i: usize| format!("{name}.shard_{i}.weight");
        let has = |n: &str| source.tensor_info(n).is_ok() || source.raw_tensor(n).is_ok();
        let names: Vec<String> = match has(&shard(0)) {
            true => (0..).map(shard).take_while(|n| has(n)).collect(),
            false => vec![format!("{name}.weight")],
        };
        let (dim, mut rows) = (c.row_dim(), 0);
        let mut parts = Vec::with_capacity(names.len());
        let mut kind: Option<Result<NumberFormat, ()>> = None;
        for n in &names {
            // The shape, and the format if it is not FP8.
            let (shape, own) = match source.tensor_info(n) {
                Ok(info) => (info.shape.clone(), Ok(info.format)),
                Err(e) => match source.raw_tensor(n) {
                    Ok(raw) if raw.kind == "F8_E4M3" => (raw.shape.to_vec(), Err(())),
                    Ok(raw) => {
                        return Err(ModelError::Unsupported(format!(
                            "an n-gram table stored as {}",
                            raw.kind
                        )));
                    }
                    Err(_) => return Err(e.into()),
                },
            };
            let [n_rows, d] = shape[..] else {
                return Err(ModelError::Config(format!("{n}: {shape:?}, not a table")));
            };
            if d != dim || *kind.get_or_insert(own) != own {
                return Err(ModelError::Config(format!(
                    "{n}: rows of {d} {own:?}, not of {dim} as the others"
                )));
            }
            parts.push((rows, source.shared_bytes(n)?));
            rows += n_rows as u64;
        }
        if rows != c.rows {
            return Err(ModelError::Config(format!(
                "{name}: {rows} rows, not the {} its hashing needs",
                c.rows
            )));
        }
        let format = match kind {
            Some(Ok(format)) => RowFormat::Encoded(format, DequantRegistry::with_defaults()),
            _ => {
                let scale = attunellm_core::load_f32(
                    source,
                    &DequantRegistry::with_defaults(),
                    &format!("{name}.weight_scale"),
                )?;
                let [scale] = scale[..] else {
                    return Err(ModelError::Unsupported(format!(
                        "{name}: {} scales, not one",
                        scale.len()
                    )));
                };
                RowFormat::F8(Box::new(std::array::from_fn(|c| {
                    f8e4m3_to_f32(c as u8) * scale
                })))
            }
        };
        let row_bytes = match &format {
            RowFormat::Encoded(f, _) => f.bytes_for(dim).ok_or_else(|| {
                ModelError::Unsupported(format!("n-gram rows of {dim} values in {f:?}"))
            })?,
            RowFormat::F8(_) => dim,
        };
        // Where the file says how it was hashed, it must be as here.
        let base = name.rsplit_once('.').map_or(name, |(base, _)| base);
        for (own, want) in [
            ("layer_multipliers", &c.multipliers),
            ("ngram_heads_offsets", &c.offsets),
            ("ngram_heads_vocab_sizes", &c.sizes),
        ] {
            if let Ok(found) = source.int_tensor(&format!("{base}.{own}"))
                && !found.iter().map(|&v| v as u64).eq(want.iter().copied())
            {
                return Err(ModelError::Unsupported(format!(
                    "{base}.{own}: {found:?}, not {want:?}"
                )));
            }
        }
        Ok(Self {
            parts,
            rows,
            dim,
            row_bytes,
            format,
        })
    }

    pub fn values(&self) -> usize {
        self.rows as usize * self.dim
    }

    /// Bytes of it in the file.
    pub fn bytes(&self) -> usize {
        self.rows as usize * self.row_bytes
    }

    /// The piece that holds `row`, and the row's bytes in it.
    fn find(&self, row: u64) -> (&SharedBytes, std::ops::Range<usize>) {
        let part = self.parts.partition_point(|(first, _)| *first <= row) - 1;
        let (first, bytes) = &self.parts[part];
        let at = (row - first) as usize * self.row_bytes;
        (bytes, at..at + self.row_bytes)
    }

    /// Writes `rows` one after another to `out`.
    pub fn read(&self, rows: &[u64], out: &mut [f32]) -> Result<(), WeightError> {
        // A disk serves many readers at once: it hears of every row first.
        for &row in rows {
            let (bytes, at) = self.find(row);
            bytes.will_need(at);
        }
        for (&row, out) in rows.iter().zip(out.chunks_exact_mut(self.dim)) {
            let (bytes, at) = self.find(row);
            match &self.format {
                RowFormat::Encoded(format, registry) => {
                    registry.get(*format)?.dequantize(&bytes[at], out)?;
                }
                RowFormat::F8(values) => {
                    for (o, &c) in out.iter_mut().zip(&bytes[at]) {
                        *o = values[c as usize];
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen4-35B-A3B's own numbers: what its checkpoint holds.
    fn qwen4() -> NgramConfig {
        let spec = NgramSpec {
            vocab: 248320,
            seed: 1234,
            base: 10_000_000,
            multiple: 512,
        };
        NgramConfig::new([0, 1], 2048, 4, [3, 8], 248044, &spec).unwrap()
    }

    #[test]
    fn the_hashing_is_that_of_the_published_model() {
        let c = qwen4();
        assert_eq!(
            c.multipliers,
            [23703573157769, 20109073645365, 8052911324071]
        );
        assert_eq!(c.sizes[..4], [10000019, 10000079, 10000103, 10000121]);
        assert_eq!(c.offsets[..4], [0, 10000019, 20000098, 30000201]);
        assert_eq!((c.picks(), c.row_dim(), c.context()), (16, 128, 2));
        assert_eq!(c.rows, 160003584);
    }

    #[test]
    fn n_grams_start_anew_after_the_end_of_a_text() {
        let c = qwen4();
        let rows = |context: [u32; 2], tokens: &[u32]| {
            let (mut context, mut out) = (context, Vec::new());
            c.rows_of(&mut context, tokens, &mut out);
            (out, context)
        };
        let eos = c.eos;
        let (all, after) = rows([eos, eos], &[5, 6, 7, eos, 8, 9]);
        assert_eq!(after, [8, 9]);
        // By hand: the third token's pairs (6, 7) and triples (5, 6, 7).
        let pair = (7 * c.multipliers[0]) ^ (6 * c.multipliers[1]);
        let triple = pair ^ (5 * c.multipliers[2]);
        assert_eq!(all[2 * 16 + 3], c.offsets[3] + pair % c.sizes[3]);
        assert_eq!(all[2 * 16 + 11], c.offsets[11] + triple % c.sizes[11]);
        // After the end, nothing before it counts: 8 has the rows of a start.
        let (start, _) = rows([eos, eos], &[8, 9]);
        assert_eq!(all[4 * 16..], start);
        // A token before the end does not count either: (4, eos, 8).
        assert_eq!(rows([4, eos], &[8]).0, start[..16]);
        // In pieces it is the same.
        let mut context = [eos, eos];
        let mut parts = Vec::new();
        for piece in [&[5u32][..], &[6, 7, eos], &[8], &[9]] {
            c.rows_of(&mut context, piece, &mut parts);
        }
        assert_eq!((parts, context), (all, [8, 9]));
    }

    #[test]
    fn a_later_layer_takes_the_next_primes() {
        let spec = NgramSpec {
            vocab: 96,
            seed: 1,
            base: 7,
            multiple: 8,
        };
        let of = |index| NgramConfig::new([index, 1], 8, 2, [3, 1], 0, &spec).unwrap();
        assert_eq!(of(0).sizes, [7, 11]);
        assert_eq!(of(1).sizes, [13, 17]);
        assert_eq!(of(1).rows, 32);
        assert_ne!(of(0).multipliers, of(1).multipliers);
        assert!(NgramConfig::new([0, 1], 9, 2, [3, 1], 0, &spec).is_err());
    }
}
