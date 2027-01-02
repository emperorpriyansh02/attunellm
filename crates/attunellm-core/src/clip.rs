//! Speech models that read all of a clip at once and give its pieces in one
//! call (CTC and transducers: FastConformer, Parakeet TDT, wav2vec2): no
//! prompt and no KV cache shared with the scheduler. Requests carry their
//! clip as `Media` (features frame by frame, real frames only) and get their
//! pieces back in one `Finished` event. Clips are batched by encoder rows.

use std::collections::VecDeque;

use crate::batch::Media;
use crate::generate::GenerateError;
use crate::live::{Command, LiveIo};
use crate::scheduler::{Event, Request};

/// The port a CTC model implements.
pub trait ClipModel {
    /// The most frames one clip may have.
    fn max_frames(&self) -> usize;
    /// The most encoder rows one call may hold, every clip together.
    fn max_rows(&self) -> usize;
    /// The most clips one call may hold.
    fn max_clips(&self) -> usize {
        usize::MAX
    }
    /// Encoder rows for a clip of `frames` frames.
    fn rows(&self, frames: usize) -> usize;
    /// The pieces of each clip, in order.
    fn transcribe(&mut self, clips: &[&Media]) -> Result<Vec<Vec<u32>>, String>;
}

/// Why a clip cannot run at all.
fn refuse(model: &dyn ClipModel, media: Option<&Media>) -> Option<GenerateError> {
    match media {
        None => Some(GenerateError::Model("a request without audio".to_string())),
        Some(m) if m.frames == 0 => Some(GenerateError::EmptyPrompt),
        Some(m) if m.frames > model.max_frames() || model.rows(m.frames) > model.max_rows() => {
            Some(GenerateError::ContextFull {
                max: model.max_frames(),
            })
        }
        Some(_) => None,
    }
}

/// How many of `waiting`, from the first, fit in one call (at least one).
fn fitting(model: &dyn ClipModel, waiting: &VecDeque<Request>) -> usize {
    let mut rows = 0;
    let mut n = 0;
    for r in waiting {
        let need = r.media.as_ref().map_or(0, |m| model.rows(m.frames));
        if n > 0 && (rows + need > model.max_rows() || n == model.max_clips()) {
            break;
        }
        rows += need;
        n += 1;
    }
    n
}

/// Every request's pieces, in order, batched as rows allow.
pub fn transcribe_all(
    model: &mut dyn ClipModel,
    requests: &[Request],
) -> Result<Vec<Vec<u32>>, GenerateError> {
    let mut out = Vec::with_capacity(requests.len());
    let mut waiting: VecDeque<Request> = requests.iter().cloned().collect();
    for r in requests {
        if let Some(e) = refuse(model, r.media.as_deref()) {
            return Err(e);
        }
    }
    while !waiting.is_empty() {
        let n = fitting(model, &waiting);
        let batch: Vec<Request> = waiting.drain(..n).collect();
        let clips: Vec<&Media> = batch.iter().filter_map(|r| r.media.as_deref()).collect();
        out.extend(model.transcribe(&clips).map_err(GenerateError::Model)?);
    }
    Ok(out)
}

/// Serves commands from `io` on `model` until a `Stop` comes: whatever has
/// arrived runs together, as many clips as the rows allow.
pub fn serve_clip_live(model: &mut dyn ClipModel, io: &mut dyn LiveIo) {
    let mut waiting: VecDeque<Request> = VecDeque::new();
    let mut commands = Vec::new();
    loop {
        io.receive(waiting.is_empty(), &mut commands);
        for command in commands.drain(..) {
            match command {
                Command::Submit(request) => match refuse(model, request.media.as_deref()) {
                    Some(e) => io.reject(request.id, e),
                    None => waiting.push_back(request),
                },
                Command::Abort(id) => waiting.retain(|r| r.id != id),
                Command::Stop => return,
            }
        }
        if waiting.is_empty() {
            continue;
        }
        let n = fitting(model, &waiting);
        let batch: Vec<Request> = waiting.drain(..n).collect();
        let clips: Vec<&Media> = batch.iter().filter_map(|r| r.media.as_deref()).collect();
        match model.transcribe(&clips) {
            Ok(pieces) => {
                for (r, tokens) in batch.iter().zip(pieces) {
                    let mut listening = true;
                    for &token in &tokens {
                        listening = listening
                            && io.emit(&Event::Token {
                                id: r.id,
                                token,
                                logprobs: None,
                            });
                    }
                    io.emit(&Event::Finished {
                        id: r.id,
                        tokens,
                        preemptions: 0,
                        cached_tokens: 0,
                    });
                }
            }
            Err(e) => {
                for r in &batch {
                    io.reject(r.id, GenerateError::Model(e.clone()));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::SamplingParams;
    use std::sync::Arc;

    /// Rows = frames; a clip's pieces are its frames' first values; records
    /// each call's clip count.
    struct Fake {
        calls: Vec<usize>,
    }

    impl ClipModel for Fake {
        fn max_frames(&self) -> usize {
            10
        }
        fn max_rows(&self) -> usize {
            12
        }
        fn rows(&self, frames: usize) -> usize {
            frames
        }
        fn transcribe(&mut self, clips: &[&Media]) -> Result<Vec<Vec<u32>>, String> {
            self.calls.push(clips.len());
            Ok(clips
                .iter()
                .map(|m| m.features.iter().map(|&x| x as u32).collect())
                .collect())
        }
    }

    fn request(id: usize, frames: usize) -> Request {
        Request {
            id,
            prompt: Vec::new(),
            max_new: 0,
            stop: Vec::new(),
            sampling: SamplingParams::default(),
            media: Some(Arc::new(Media {
                features: vec![id as f32; frames],
                frames,
                bins: 1,
                pieces: Vec::new(),
                whole_prompt: false,
                splits: false,
                places: 0,
            })),
        }
    }

    #[test]
    fn clips_run_together_as_rows_allow() {
        let mut m = Fake { calls: Vec::new() };
        let rs = [request(1, 5), request(2, 6), request(3, 4), request(4, 10)];
        let out = transcribe_all(&mut m, &rs).unwrap();
        assert_eq!(out, [vec![1; 5], vec![2; 6], vec![3; 4], vec![4; 10]]);
        assert_eq!(m.calls, [2, 1, 1]);
    }

    #[test]
    fn a_clip_too_long_is_refused() {
        let mut m = Fake { calls: Vec::new() };
        assert!(matches!(
            transcribe_all(&mut m, &[request(1, 11)]),
            Err(GenerateError::ContextFull { max: 10 })
        ));
    }

    struct Io {
        commands: Vec<Vec<Command>>,
        events: Vec<Event>,
        rejected: Vec<usize>,
    }

    impl LiveIo for Io {
        fn receive(&mut self, _wait: bool, into: &mut Vec<Command>) {
            into.extend(if self.commands.is_empty() {
                vec![Command::Stop]
            } else {
                self.commands.remove(0)
            });
        }
        fn emit(&mut self, event: &Event) -> bool {
            self.events.push(event.clone());
            true
        }
        fn reject(&mut self, id: usize, _error: GenerateError) {
            self.rejected.push(id);
        }
        fn fail(&mut self, ids: &[usize], _error: GenerateError) {
            self.rejected.extend(ids);
        }
    }

    #[test]
    fn the_live_loop_answers_each_request_with_its_pieces() {
        let mut m = Fake { calls: Vec::new() };
        let mut io = Io {
            commands: vec![
                vec![
                    Command::Submit(request(1, 2)),
                    Command::Submit(request(2, 20)),
                    Command::Submit(request(3, 1)),
                    Command::Submit(request(4, 1)),
                    Command::Abort(4),
                ],
                vec![],
            ],
            events: Vec::new(),
            rejected: Vec::new(),
        };
        serve_clip_live(&mut m, &mut io);
        assert_eq!(io.rejected, [2]);
        let finished: Vec<(usize, Vec<u32>)> = io
            .events
            .iter()
            .filter_map(|e| match e {
                Event::Finished { id, tokens, .. } => Some((*id, tokens.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(finished, [(1, vec![1, 1]), (3, vec![3])]);
        assert_eq!(m.calls, [2]);
    }
}
