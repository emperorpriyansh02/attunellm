//! The forms answers must follow, ready for the engine.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

use attunellm_core::{SharedConstraint, TextTokenizer};
use attunellm_grammar::{Automaton, Before, Form, Vocabulary, grammar_of};

/// How many forms are kept with what they have worked out: a client mostly
/// sends the same one again.
const KEPT: usize = 32;

type Kept = (Form, Before, Arc<Automaton>);

#[derive(Default)]
pub struct Forms {
    /// Sorted at the first form asked for; an error is the tokenizer's.
    vocabulary: OnceLock<Result<Arc<Vocabulary>, String>>,
    /// The latest used last.
    kept: Mutex<VecDeque<Kept>>,
}

impl Forms {
    /// `form` as a constraint for the engine, which `stop` ends.
    pub fn constraint(
        &self,
        form: Form,
        before: Before,
        tokenizer: &(dyn TextTokenizer + Send + Sync),
        stop: &[u32],
    ) -> Result<SharedConstraint, String> {
        if stop.is_empty() {
            return Err("a structured answer needs an end-of-sequence token".into());
        }
        let vocabulary = self.vocabulary.get_or_init(|| {
            let tokens = tokenizer.token_texts().map_err(|e| e.to_string())?;
            Ok(Arc::new(Vocabulary::of_tokens(tokens)))
        });
        let vocabulary = vocabulary.clone()?;
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        let found = kept.iter().position(|k| k.0 == form && k.1 == before);
        let entry = match found.and_then(|i| kept.remove(i)) {
            Some(entry) => entry,
            None => {
                let grammar = grammar_of(&form, before).map_err(|e| e.to_string())?;
                let automaton = Automaton::new(grammar, vocabulary, stop.to_vec());
                (form, before, Arc::new(automaton))
            }
        };
        let constraint = SharedConstraint(entry.2.clone());
        kept.push_back(entry);
        if kept.len() > KEPT {
            kept.pop_front();
        }
        Ok(constraint)
    }
}
