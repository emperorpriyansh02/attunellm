//! The `LanguageModel` port and the greedy `generate` use case.

/// What can go wrong while generating.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GenerateError {
    #[error("the prompt has no tokens")]
    EmptyPrompt,

    #[error("the context is full: the model holds at most {max} tokens")]
    ContextFull { max: usize },

    #[error("model error: {0}")]
    Model(String),
}

/// Anything that, given one token and its position, returns the scores
/// (logits) for every possible next token. Tokens must be fed in order,
/// starting at position 0; the model remembers the earlier ones.
pub trait LanguageModel {
    fn vocab_size(&self) -> usize;

    /// The most tokens the model can hold.
    fn max_context(&self) -> usize;

    /// Forgets every token, so the next call starts again at position 0.
    fn reset(&mut self);

    /// Feeds `token` at `pos` and returns one logit per vocabulary entry.
    fn forward(&mut self, token: u32, pos: usize) -> Result<&[f32], GenerateError>;
}

/// The index of the largest logit: greedy decoding. On a tie the first wins,
/// as in PyTorch's `argmax`. NaN never wins.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] || logits[best].is_nan() {
            best = i;
        }
    }
    best as u32
}

/// Greedy generation: feeds the prompt, then repeatedly picks the most likely
/// token, until `max_new` tokens or a token in `stop` (which is kept, as
/// Hugging Face does). Returns only the new tokens.
pub fn generate(
    model: &mut dyn LanguageModel,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
) -> Result<Vec<u32>, GenerateError> {
    if prompt.is_empty() {
        return Err(GenerateError::EmptyPrompt);
    }
    model.reset();
    let mut next = 0;
    for (pos, &token) in prompt.iter().enumerate() {
        next = argmax(model.forward(token, pos)?);
    }
    let mut generated = Vec::new();
    let mut pos = prompt.len();
    while generated.len() < max_new {
        generated.push(next);
        if stop.contains(&next) || generated.len() == max_new {
            break;
        }
        next = argmax(model.forward(next, pos)?);
        pos += 1;
    }
    Ok(generated)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fake model: after token t it always predicts (t + 1) mod vocab.
    struct Counter {
        vocab: usize,
        max: usize,
        seen: Vec<u32>,
        logits: Vec<f32>,
    }

    impl Counter {
        fn new(vocab: usize, max: usize) -> Self {
            Self {
                vocab,
                max,
                seen: Vec::new(),
                logits: vec![0.0; vocab],
            }
        }
    }

    impl LanguageModel for Counter {
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn max_context(&self) -> usize {
            self.max
        }
        fn reset(&mut self) {
            self.seen.clear();
        }
        fn forward(&mut self, token: u32, pos: usize) -> Result<&[f32], GenerateError> {
            if pos >= self.max {
                return Err(GenerateError::ContextFull { max: self.max });
            }
            assert_eq!(pos, self.seen.len(), "tokens fed out of order");
            self.seen.push(token);
            self.logits.fill(0.0);
            self.logits[(token as usize + 1) % self.vocab] = 1.0;
            Ok(&self.logits)
        }
    }

    #[test]
    fn argmax_picks_the_largest() {
        assert_eq!(argmax(&[0.1, 3.0, -2.0, 2.9]), 1);
    }

    #[test]
    fn argmax_ties_go_to_the_first() {
        assert_eq!(argmax(&[1.0, 5.0, 5.0]), 1);
    }

    #[test]
    fn argmax_ignores_nan() {
        assert_eq!(argmax(&[f32::NAN, 1.0, 0.5]), 1);
    }

    #[test]
    fn generates_until_max_new() {
        let mut model = Counter::new(10, 64);
        assert_eq!(
            generate(&mut model, &[3, 4], 3, &[]).unwrap(),
            vec![5, 6, 7]
        );
        assert_eq!(model.seen, vec![3, 4, 5, 6]); // the last token is never fed back
    }

    #[test]
    fn stops_at_a_stop_token_and_keeps_it() {
        let mut model = Counter::new(10, 64);
        assert_eq!(generate(&mut model, &[7], 10, &[9]).unwrap(), vec![8, 9]);
    }

    #[test]
    fn each_call_starts_from_a_clean_model() {
        let mut model = Counter::new(10, 64);
        generate(&mut model, &[1, 2], 2, &[]).unwrap();
        assert_eq!(generate(&mut model, &[5], 1, &[]).unwrap(), vec![6]);
        assert_eq!(model.seen, vec![5]);
    }

    #[test]
    fn an_empty_prompt_is_an_error() {
        let mut model = Counter::new(10, 64);
        assert_eq!(
            generate(&mut model, &[], 5, &[]),
            Err(GenerateError::EmptyPrompt)
        );
    }

    #[test]
    fn a_full_context_is_reported() {
        let mut model = Counter::new(10, 4);
        assert_eq!(
            generate(&mut model, &[0, 1], 10, &[]),
            Err(GenerateError::ContextFull { max: 4 })
        );
    }
}
