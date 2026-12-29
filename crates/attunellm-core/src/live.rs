//! Serving requests as they come, for as long as the caller wants: the use
//! case behind an HTTP server. Requests and cancellations arrive through the
//! `LiveIo` port, and every token goes back through it as soon as a step
//! makes it. Between steps, whatever has arrived joins the batch; with
//! nothing to run, the loop waits for the next command.

use crate::batch::BatchLanguageModel;
use crate::generate::GenerateError;
use crate::scheduler::{DraftStats, Event, Request, Scheduler, SchedulerConfig, StepCosts};

/// What the outside asks of the serving loop.
#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    /// A new request. Its id must not be one that is still open.
    Submit(Request),
    /// Drop a request, waiting or running: its client left, or a stop
    /// string ended it.
    Abort(usize),
    /// Finish: drop every open request and return.
    Stop,
}

/// Where commands come from and events go: a driving adapter, such as the
/// HTTP server's channels.
pub trait LiveIo {
    /// Moves every command that has arrived into `into`. When `wait` is true
    /// there is nothing to run, so it blocks until at least one arrives (a
    /// closed source should answer `Stop`).
    fn receive(&mut self, wait: bool, into: &mut Vec<Command>);

    /// Passes on one event. Returns false when nobody listens for that
    /// request any more; the loop then aborts it.
    fn emit(&mut self, event: &Event) -> bool;

    /// Request `id` was refused: it can never be served as it was asked.
    /// Nothing more comes for it.
    fn reject(&mut self, id: usize, error: GenerateError);

    /// A step failed, and with it every open request: the engine's fault,
    /// not theirs. Nothing more comes for them.
    fn fail(&mut self, ids: &[usize], error: GenerateError);

    /// Everything asked is answered, some of it with drafts: what they did
    /// since the start, and what steps cost.
    fn drafted(&mut self, _stats: DraftStats, _costs: StepCosts) {}
}

/// Serves commands from `io` on `model` until a `Stop` comes. A request the
/// scheduler refuses is rejected alone; a failed step fails every open
/// request with its error and starts again from an empty scheduler, so one
/// bad step does not end the server.
pub fn serve_live(
    model: &mut dyn BatchLanguageModel,
    config: SchedulerConfig,
    io: &mut dyn LiveIo,
) {
    let mut scheduler = Scheduler::new(config);
    let mut commands = Vec::new();
    let mut gone = Vec::new();
    let mut told = DraftStats::default();
    loop {
        if scheduler.is_idle() && scheduler.draft_stats() != told {
            told = scheduler.draft_stats();
            io.drafted(told, scheduler.step_costs());
        }
        io.receive(scheduler.is_idle(), &mut commands);
        for command in commands.drain(..) {
            match command {
                Command::Submit(request) => {
                    let id = request.id;
                    if let Err(e) = scheduler.submit(request) {
                        io.reject(id, e);
                    }
                }
                Command::Abort(id) => {
                    scheduler.abort(id);
                }
                Command::Stop => return,
            }
        }
        if scheduler.is_idle() {
            continue;
        }
        match scheduler.step(model) {
            Ok(events) => {
                for event in events {
                    let (Event::Token { id, .. } | Event::Finished { id, .. }) = event;
                    // A step can have several events of one request.
                    if !gone.contains(id) && !io.emit(event) {
                        gone.push(*id);
                    }
                }
            }
            Err(e) => {
                io.fail(&scheduler.open_ids().collect::<Vec<_>>(), e);
                scheduler = Scheduler::new(config);
            }
        }
        for id in gone.drain(..) {
            scheduler.abort(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::tests::Counter;
    use crate::sampling::SamplingParams;
    use std::collections::VecDeque;

    /// Hands out one batch of commands per `receive`, and records the rest.
    #[derive(Default)]
    struct Script {
        batches: VecDeque<Vec<Command>>,
        waited: usize,
        events: Vec<Event>,
        rejected: Vec<(usize, GenerateError)>,
        failed: Vec<usize>,
        /// Requests whose listener has gone.
        deaf: Vec<usize>,
    }

    impl LiveIo for Script {
        fn receive(&mut self, wait: bool, into: &mut Vec<Command>) {
            if wait {
                self.waited += 1;
            }
            match self.batches.pop_front() {
                Some(batch) => into.extend(batch),
                None if wait => into.push(Command::Stop),
                None => {}
            }
        }
        fn emit(&mut self, event: &Event) -> bool {
            let id = match event {
                Event::Token { id, .. } | Event::Finished { id, .. } => *id,
            };
            self.events.push(event.clone());
            !self.deaf.contains(&id)
        }
        fn reject(&mut self, id: usize, error: GenerateError) {
            self.rejected.push((id, error));
        }
        fn fail(&mut self, ids: &[usize], _: GenerateError) {
            self.failed.extend(ids);
        }
    }

    fn submit(id: usize, prompt: Vec<u32>, max_new: usize) -> Command {
        Command::Submit(Request {
            id,
            prompt,
            max_new,
            stop: Vec::new(),
            sampling: SamplingParams::default(),
            media: None,
        })
    }

    fn tokens_of(events: &[Event], want: usize) -> Vec<u32> {
        events
            .iter()
            .filter_map(|e| match e {
                Event::Token { id, token, .. } if *id == want => Some(*token),
                _ => None,
            })
            .collect()
    }

    fn finished(events: &[Event]) -> Vec<usize> {
        events
            .iter()
            .filter_map(|e| match e {
                Event::Finished { id, .. } => Some(*id),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn requests_join_while_others_run_and_every_token_streams_out() {
        let mut m = Counter::new(4, 16);
        let config = SchedulerConfig::for_model(&m);
        let mut io = Script::default();
        io.batches.push_back(vec![submit(0, vec![10], 4)]);
        io.batches.push_back(vec![]); // one step alone
        io.batches.push_back(vec![submit(1, vec![50, 51], 2)]);
        serve_live(&mut m, config, &mut io);
        assert_eq!(tokens_of(&io.events, 0), vec![11, 12, 13, 14]);
        assert_eq!(tokens_of(&io.events, 1), vec![52, 53]);
        assert_eq!(finished(&io.events), vec![0, 1]); // both end in the same step
        assert_eq!(io.waited, 2); // at the start, and once both were done
        assert!(io.rejected.is_empty());
    }

    #[test]
    fn an_abort_or_a_gone_listener_ends_a_request_early() {
        let mut m = Counter::new(4, 16);
        let config = SchedulerConfig::for_model(&m);
        let mut io = Script {
            deaf: vec![1],
            ..Script::default()
        };
        io.batches
            .push_back(vec![submit(0, vec![10], 50), submit(1, vec![20], 50)]);
        io.batches.push_back(vec![]);
        io.batches
            .push_back(vec![Command::Abort(0), submit(2, vec![30], 2)]);
        serve_live(&mut m, config, &mut io);
        assert_eq!(tokens_of(&io.events, 0), vec![11, 12]); // two steps, then aborted
        assert_eq!(tokens_of(&io.events, 1), vec![21]); // deaf after its first token
        assert_eq!(tokens_of(&io.events, 2), vec![31, 32]);
        assert_eq!(finished(&io.events), vec![2]);
    }

    #[test]
    fn a_refused_request_is_rejected_alone() {
        let mut m = Counter::new(4, 16);
        let config = SchedulerConfig::for_model(&m);
        let mut io = Script::default();
        io.batches
            .push_back(vec![submit(0, vec![], 2), submit(1, vec![5], 1)]);
        serve_live(&mut m, config, &mut io);
        assert_eq!(io.rejected, vec![(0, GenerateError::EmptyPrompt)]);
        assert_eq!(tokens_of(&io.events, 1), vec![6]);
    }

    /// Fails every step after the first `ok` ones.
    struct Failing {
        inner: Counter,
        ok: usize,
    }

    impl BatchLanguageModel for Failing {
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }
        fn page_size(&self) -> usize {
            self.inner.page_size()
        }
        fn total_pages(&self) -> usize {
            self.inner.total_pages()
        }
        fn max_batch(&self) -> usize {
            self.inner.max_batch()
        }
        fn max_tokens(&self) -> usize {
            self.inner.max_tokens()
        }
        fn max_context(&self) -> usize {
            self.inner.max_context()
        }
        fn step(&mut self, chunks: &[crate::batch::SeqChunk<'_>]) -> Result<&[u32], GenerateError> {
            if self.ok == 0 {
                return Err(GenerateError::Model("the device fell over".to_string()));
            }
            self.ok -= 1;
            self.inner.step(chunks)
        }
        fn step_logits(
            &mut self,
            chunks: &[crate::batch::SeqChunk<'_>],
        ) -> Result<&[f32], GenerateError> {
            self.inner.step_logits(chunks)
        }
    }

    #[test]
    fn a_failed_step_fails_the_open_requests_and_the_server_goes_on() {
        let mut m = Failing {
            inner: Counter::new(4, 16),
            ok: 1,
        };
        let config = SchedulerConfig::for_model(&m);
        let mut io = Script::default();
        io.batches
            .push_back(vec![submit(0, vec![10], 5), submit(1, vec![20], 5)]);
        io.batches.push_back(vec![]); // the second step fails
        serve_live(&mut m, config, &mut io);
        assert_eq!(io.failed, vec![0, 1]);
        assert!(io.rejected.is_empty());
        assert_eq!(tokens_of(&io.events, 0), vec![11]);
        m.ok = 10;
        let mut io = Script::default();
        io.batches.push_back(vec![submit(2, vec![30], 1)]);
        serve_live(&mut m, config, &mut io);
        assert_eq!(tokens_of(&io.events, 2), vec![31]);
    }

    #[test]
    fn a_reader_that_left_gets_no_more_of_the_same_step() {
        // The last token and the end come in one step.
        let mut io = Script {
            batches: VecDeque::from([vec![submit(0, vec![1], 1), submit(1, vec![5], 1)]]),
            deaf: vec![0],
            ..Script::default()
        };
        let mut m = Counter::new(2, 16);
        let config = SchedulerConfig::for_model(&m);
        serve_live(&mut m, config, &mut io);
        let of = |want| {
            let ids = io.events.iter().map(|e| match e {
                Event::Token { id, .. } | Event::Finished { id, .. } => *id,
            });
            ids.filter(|&id| id == want).count()
        };
        assert_eq!((of(0), of(1)), (1, 2));
    }
}
