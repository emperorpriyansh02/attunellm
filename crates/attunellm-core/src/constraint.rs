//! The `Constraint` port: which tokens a request may write next, for
//! answers that must follow a form (JSON of a schema, a tool call).

use std::fmt;
use std::sync::Arc;

/// A form an answer must follow, as an automaton over tokens. States are
/// plain numbers, so a sequence that is preempted and read in again, or that
/// shares its form with others, needs nothing else.
pub trait Constraint: Send + Sync {
    /// Before the first token.
    fn start(&self) -> u32;

    /// After `token` in `state`.
    fn next(&self, state: u32, token: u32) -> u32;

    /// The tokens allowed in `state`, token `t` at bit `t % 64` of word
    /// `t / 64`. Never empty: a finished form allows end-of-sequence.
    fn allowed(&self, state: u32) -> Arc<[u64]>;
}

/// A constraint shared by the requests that have the same form.
#[derive(Clone)]
pub struct SharedConstraint(pub Arc<dyn Constraint>);

impl PartialEq for SharedConstraint {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl fmt::Debug for SharedConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SharedConstraint")
    }
}

/// `logits` into `out`, minus infinity for every token not in `allowed`.
pub fn keep_allowed(logits: &[f32], allowed: &[u64], out: &mut Vec<f32>) {
    out.clear();
    out.resize(logits.len(), f32::NEG_INFINITY);
    for (word, &bits) in allowed.iter().enumerate() {
        let mut bits = bits;
        while bits != 0 {
            let token = word * 64 + bits.trailing_zeros() as usize;
            if let Some(&l) = logits.get(token) {
                out[token] = l;
            }
            bits &= bits - 1;
        }
    }
}

/// Minus infinity for each of `tokens` in `logits`, unless that leaves none.
pub fn drop_tokens(logits: &mut [f32], tokens: &[u32]) {
    let others = (logits.iter().enumerate())
        .any(|(t, &l)| l > f32::NEG_INFINITY && !tokens.contains(&(t as u32)));
    if others {
        for &t in tokens {
            if let Some(l) = logits.get_mut(t as usize) {
                *l = f32::NEG_INFINITY;
            }
        }
    }
}
