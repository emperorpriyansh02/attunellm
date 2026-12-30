//! A limit on how long a model thinks before it answers.
//!
//! The scheduler counts the tokens of a thought. When it has as many as the
//! request allows, the next tokens are not the model's but `end`: a sentence
//! that breaks off, and the token that closes the thought. The model then
//! answers from what it has (Qwen's "thinking budget"). It needs nothing of
//! the model's template, so it works where that knows no levels of effort.

/// A request's limit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThoughtLimit {
    /// The most tokens of its thoughts together.
    pub most: usize,
    /// The tokens a thought begins and ends with.
    pub open: u32,
    pub close: u32,
    /// The prompt ends inside a thought.
    pub inside: bool,
    /// What the model is made to write at the limit; `close` is among it.
    pub end: Vec<u32>,
}

/// Where a request's new tokens are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Thought {
    inside: bool,
    /// Tokens of thoughts so far.
    used: usize,
    /// How many tokens of `end` are written, once the first is due.
    ending: Option<usize>,
}

impl ThoughtLimit {
    pub fn start(&self) -> Thought {
        self.checked(Thought {
            inside: self.inside,
            ..Thought::default()
        })
    }

    /// After `token` in `at`.
    pub fn next(&self, at: Thought, token: u32) -> Thought {
        let next = match at.ending {
            Some(n) if n + 1 < self.end.len() => Thought {
                ending: Some(n + 1),
                ..at
            },
            Some(_) => Thought {
                inside: false,
                ending: None,
                ..at
            },
            None if at.inside && token == self.close => Thought {
                inside: false,
                ..at
            },
            None if at.inside => Thought {
                used: at.used + 1,
                ..at
            },
            None if token == self.open => Thought { inside: true, ..at },
            None => at,
        };
        self.checked(next)
    }

    /// The only token that may come next, if the limit is reached.
    pub fn forced(&self, at: Thought) -> Option<u32> {
        self.end.get(at.ending?).copied()
    }

    fn checked(&self, at: Thought) -> Thought {
        let due = at.inside && at.ending.is_none() && at.used >= self.most && !self.end.is_empty();
        Thought {
            ending: if due { Some(0) } else { at.ending },
            ..at
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPEN: u32 = 90;
    const CLOSE: u32 = 91;

    /// What comes of `writes`, the model's own next tokens, under a limit.
    fn written(limit: &ThoughtLimit, writes: &[u32]) -> Vec<u32> {
        let mut at = limit.start();
        let mut own = writes.iter();
        let mut out = Vec::new();
        loop {
            let token = match limit.forced(at) {
                Some(t) => t,
                None => match own.next() {
                    Some(&t) => t,
                    None => return out,
                },
            };
            at = limit.next(at, token);
            out.push(token);
        }
    }

    fn limit(most: usize, inside: bool) -> ThoughtLimit {
        ThoughtLimit {
            most,
            open: OPEN,
            close: CLOSE,
            inside,
            end: vec![7, CLOSE, 8],
        }
    }

    #[test]
    fn a_thought_that_reaches_the_limit_is_closed_and_the_answer_is_free() {
        let answer = [1, 2, 3, 4, 5, 6];
        assert_eq!(
            written(&limit(3, true), &answer),
            [1, 2, 3, 7, CLOSE, 8, 4, 5, 6]
        );
        // One the model opens itself.
        let own = [OPEN, 1, 2, 3, 4];
        assert_eq!(
            written(&limit(2, false), &own),
            [OPEN, 1, 2, 7, CLOSE, 8, 3, 4]
        );
        // No thought, or one that ends in time, is left alone.
        assert_eq!(written(&limit(3, false), &answer), answer);
        let short = [1, 2, CLOSE, 3, 4, 5, 6];
        assert_eq!(written(&limit(3, true), &short), short);
    }

    #[test]
    fn thoughts_count_together_and_none_at_all_is_a_limit() {
        let two = [OPEN, 1, CLOSE, 2, OPEN, 3, 4];
        assert_eq!(
            written(&limit(2, false), &two),
            [OPEN, 1, CLOSE, 2, OPEN, 3, 7, CLOSE, 8, 4]
        );
        assert_eq!(written(&limit(0, true), &[1]), [7, CLOSE, 8, 1]);
    }
}
