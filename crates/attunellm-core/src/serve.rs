//! Serving requests that arrive over time, and measuring how each one was
//! served: time to first token (TTFT), time per output token (TPOT) and
//! total latency. Time comes through the `Clock` port, so tests run on a
//! fake clock and the load generator on the real one.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::batch::BatchLanguageModel;
use crate::generate::GenerateError;
use crate::sampling::Rng;
use crate::scheduler::{Event, Request, Scheduler, SchedulerConfig};

/// Where time comes from, in seconds since the start of the run.
pub trait Clock {
    fn now(&self) -> f64;

    /// Waits until `now() >= t`.
    fn wait_until(&mut self, t: f64);
}

/// The real clock.
pub struct SystemClock {
    start: Instant,
}

impl SystemClock {
    /// Time 0 is now.
    pub fn start() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

impl Clock for SystemClock {
    fn now(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    fn wait_until(&mut self, t: f64) {
        let wait = t - self.now();
        if wait > 0.0 {
            std::thread::sleep(Duration::from_secs_f64(wait));
        }
    }
}

/// A request and when it arrives, in seconds from the start.
#[derive(Clone, Debug, PartialEq)]
pub struct Arrival {
    pub at: f64,
    pub request: Request,
}

/// How one request was served. Times are seconds from the start of the run.
#[derive(Clone, Debug, PartialEq)]
pub struct RequestStats {
    pub id: usize,
    pub arrival: f64,
    pub first_token: f64,
    pub finished: f64,
    pub tokens: Vec<u32>,
    pub preemptions: usize,
    pub prompt_tokens: usize,
    /// Prompt tokens found in the prefix cache.
    pub cached_tokens: usize,
}

impl RequestStats {
    /// Time to first token: waiting in the queue plus reading the prompt.
    pub fn ttft(&self) -> f64 {
        self.first_token - self.arrival
    }

    /// Mean time between output tokens after the first; 0 with one token.
    pub fn tpot(&self) -> f64 {
        if self.tokens.len() > 1 {
            (self.finished - self.first_token) / (self.tokens.len() - 1) as f64
        } else {
            0.0
        }
    }

    /// From arrival to the last token.
    pub fn latency(&self) -> f64 {
        self.finished - self.arrival
    }
}

/// Serves every arrival on `model`, admitting each request once its time has
/// come, until all are finished. Returns their stats, ordered by id.
pub fn serve(
    model: &mut dyn BatchLanguageModel,
    config: SchedulerConfig,
    mut arrivals: Vec<Arrival>,
    clock: &mut dyn Clock,
) -> Result<Vec<RequestStats>, GenerateError> {
    arrivals.sort_by(|a, b| a.at.total_cmp(&b.at));
    let mut scheduler = Scheduler::new(config);
    let mut open: HashMap<usize, RequestStats> = HashMap::with_capacity(arrivals.len());
    let mut done = Vec::with_capacity(arrivals.len());
    let mut pending = arrivals.into_iter().peekable();
    loop {
        let now = clock.now();
        while let Some(a) = pending.next_if(|a| a.at <= now) {
            let id = a.request.id;
            let prompt_tokens = a.request.prompt.len();
            scheduler.submit(a.request)?;
            open.insert(
                id,
                RequestStats {
                    id,
                    arrival: a.at,
                    first_token: f64::NAN,
                    finished: f64::NAN,
                    tokens: Vec::new(),
                    preemptions: 0,
                    prompt_tokens,
                    cached_tokens: 0,
                },
            );
        }
        if scheduler.is_idle() {
            match pending.peek() {
                Some(next) => clock.wait_until(next.at),
                None => break,
            }
            continue;
        }
        let events = scheduler.step(model)?;
        let t = clock.now();
        for e in events {
            match e {
                Event::Token { id, .. } => {
                    let s = open.get_mut(id).expect("a token for an open request");
                    if s.first_token.is_nan() {
                        s.first_token = t;
                    }
                }
                Event::Finished {
                    id,
                    tokens,
                    preemptions,
                    cached_tokens,
                } => {
                    let mut s = open.remove(id).expect("an open request finished");
                    s.finished = t;
                    s.tokens = tokens.clone();
                    s.preemptions = *preemptions;
                    s.cached_tokens = *cached_tokens;
                    done.push(s);
                }
            }
        }
    }
    done.sort_by_key(|s| s.id);
    Ok(done)
}

/// Arrival times for `n` requests at `rate` per second on average, spaced
/// at random as a Poisson process (each gap drawn from an exponential
/// distribution). A rate of 0 or less means all arrive at once, at time 0.
pub fn poisson_arrivals(n: usize, rate: f64, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    let mut t = 0.0;
    (0..n)
        .map(|_| {
            if rate > 0.0 {
                t += -(1.0 - rng.next_f32() as f64).ln() / rate;
            }
            t
        })
        .collect()
}

/// The 50th, 90th and 99th percentiles and the mean of some times, in seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Percentiles {
    pub mean: f64,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
}

impl Percentiles {
    pub fn of(values: &[f64]) -> Self {
        if values.is_empty() {
            return Self::default();
        }
        let mut v = values.to_vec();
        v.sort_by(f64::total_cmp);
        Self {
            mean: v.iter().sum::<f64>() / v.len() as f64,
            p50: percentile(&v, 0.50),
            p90: percentile(&v, 0.90),
            p99: percentile(&v, 0.99),
        }
    }
}

/// The `q` quantile (0 to 1) of sorted values, interpolating linearly
/// between neighbours (as NumPy's default does).
pub fn percentile(sorted: &[f64], q: f64) -> f64 {
    let at = q * (sorted.len() - 1) as f64;
    let (lo, hi) = (at.floor() as usize, at.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo as f64)
}

/// A whole run under load, summed up.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadReport {
    pub requests: usize,
    /// New tokens across every request.
    pub tokens: usize,
    /// From the first arrival to the last finish.
    pub seconds: f64,
    pub tokens_per_second: f64,
    pub ttft: Percentiles,
    pub tpot: Percentiles,
    pub latency: Percentiles,
    pub preemptions: usize,
    pub prompt_tokens: usize,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: usize,
}

impl LoadReport {
    pub fn from_stats(stats: &[RequestStats]) -> Self {
        let tokens = stats.iter().map(|s| s.tokens.len()).sum();
        let start = stats
            .iter()
            .map(|s| s.arrival)
            .fold(f64::INFINITY, f64::min);
        let end = stats.iter().map(|s| s.finished).fold(0.0, f64::max);
        let seconds = if stats.is_empty() { 0.0 } else { end - start };
        let times = |f: fn(&RequestStats) -> f64| -> Vec<f64> { stats.iter().map(f).collect() };
        Self {
            requests: stats.len(),
            tokens,
            seconds,
            tokens_per_second: if seconds > 0.0 {
                tokens as f64 / seconds
            } else {
                0.0
            },
            ttft: Percentiles::of(&times(RequestStats::ttft)),
            tpot: Percentiles::of(&times(RequestStats::tpot)),
            latency: Percentiles::of(&times(RequestStats::latency)),
            preemptions: stats.iter().map(|s| s.preemptions).sum(),
            prompt_tokens: stats.iter().map(|s| s.prompt_tokens).sum(),
            cached_tokens: stats.iter().map(|s| s.cached_tokens).sum(),
        }
    }

    /// The share of prompt tokens served from the prefix cache, 0 to 1.
    pub fn cache_hit_rate(&self) -> f64 {
        if self.prompt_tokens == 0 {
            0.0
        } else {
            self.cached_tokens as f64 / self.prompt_tokens as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use super::*;
    use crate::batch::SeqChunk;
    use crate::sampling::SamplingParams;

    /// A model whose every step takes `t0 + a × tokens` seconds of fake time.
    struct Timed {
        time: Rc<Cell<f64>>,
        t0: f64,
        a: f64,
        out: Vec<u32>,
    }

    impl BatchLanguageModel for Timed {
        fn vocab_size(&self) -> usize {
            100
        }
        fn page_size(&self) -> usize {
            4
        }
        fn total_pages(&self) -> usize {
            64
        }
        fn max_batch(&self) -> usize {
            4
        }
        fn max_tokens(&self) -> usize {
            16
        }
        fn max_context(&self) -> usize {
            64
        }
        fn step(&mut self, chunks: &[SeqChunk<'_>]) -> Result<&[u32], GenerateError> {
            let tokens: usize = chunks.iter().map(|c| c.tokens.len()).sum();
            self.time
                .set(self.time.get() + self.t0 + self.a * tokens as f64);
            self.out.clear();
            self.out
                .extend(chunks.iter().map(|c| c.tokens[c.tokens.len() - 1] + 1));
            Ok(&self.out)
        }
        fn step_logits(&mut self, _: &[SeqChunk<'_>]) -> Result<&[f32], GenerateError> {
            unreachable!("every request here is greedy")
        }
    }

    /// Reads the same fake time; waiting just moves it forward.
    struct FakeClock(Rc<Cell<f64>>);

    impl Clock for FakeClock {
        fn now(&self) -> f64 {
            self.0.get()
        }
        fn wait_until(&mut self, t: f64) {
            self.0.set(self.0.get().max(t));
        }
    }

    fn arrival(at: f64, id: usize, prompt_len: usize, max_new: usize) -> Arrival {
        Arrival {
            at,
            request: Request {
                id,
                prompt: vec![1; prompt_len],
                max_new,
                stop: Vec::new(),
                sampling: SamplingParams::default(),
                media: None,
            },
        }
    }

    fn setup() -> (Timed, FakeClock, SchedulerConfig) {
        let time = Rc::new(Cell::new(0.0));
        let model = Timed {
            time: time.clone(),
            t0: 0.010,
            a: 0.001,
            out: Vec::new(),
        };
        let config = SchedulerConfig::for_model(&model);
        (model, FakeClock(time), config)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn one_request_alone_has_the_step_times_of_the_model() {
        // 8 prompt tokens in one 18 ms step, then 3 steps of 11 ms.
        let (mut m, mut clock, config) = setup();
        let stats = serve(&mut m, config, vec![arrival(0.0, 0, 8, 4)], &mut clock).unwrap();
        let s = &stats[0];
        assert_eq!(s.tokens, vec![2, 3, 4, 5]);
        assert!(close(s.ttft(), 0.018) && close(s.tpot(), 0.011) && close(s.latency(), 0.051));
    }

    #[test]
    fn a_request_waits_for_its_arrival_and_queues_behind_a_busy_step() {
        // Request 1 arrives at 5 ms, during request 0's first step (0 to 14
        // ms), so it starts at 14 ms; request 2 arrives after an idle gap.
        let (mut m, mut clock, config) = setup();
        let arrivals = vec![
            arrival(1.0, 2, 2, 1),
            arrival(0.0, 0, 4, 2),
            arrival(0.005, 1, 2, 1),
        ];
        let stats = serve(&mut m, config, arrivals, &mut clock).unwrap();
        assert_eq!(stats.iter().map(|s| s.id).collect::<Vec<_>>(), [0, 1, 2]);
        assert!(close(stats[0].first_token, 0.014));
        assert!(close(stats[1].first_token, 0.014 + 0.013)); // with request 0's decode
        assert!(close(stats[2].first_token, 1.012));
    }

    #[test]
    fn poisson_arrivals_have_the_asked_rate_and_zero_means_at_once() {
        let times = poisson_arrivals(10_000, 4.0, 1);
        assert!(times.windows(2).all(|w| w[0] <= w[1]));
        let rate = 10_000.0 / times[9_999];
        assert!((rate - 4.0).abs() < 0.15, "rate {rate}");
        assert_eq!(poisson_arrivals(3, 0.0, 1), vec![0.0; 3]);
    }

    #[test]
    fn percentiles_interpolate_between_values() {
        let p = Percentiles::of(&[4.0, 1.0, 3.0, 2.0, 5.0]);
        assert_eq!((p.mean, p.p50), (3.0, 3.0));
        assert!(close(p.p90, 4.6) && close(p.p99, 4.96));
        assert_eq!(Percentiles::of(&[]), Percentiles::default());
    }

    #[test]
    fn a_report_sums_up_tokens_time_and_latencies() {
        let stats = vec![
            RequestStats {
                id: 0,
                arrival: 0.0,
                first_token: 0.1,
                finished: 0.5,
                tokens: vec![1; 5],
                preemptions: 0,
                prompt_tokens: 10,
                cached_tokens: 4,
            },
            RequestStats {
                id: 1,
                arrival: 0.2,
                first_token: 0.4,
                finished: 1.0,
                tokens: vec![1; 3],
                preemptions: 1,
                prompt_tokens: 6,
                cached_tokens: 0,
            },
        ];
        let r = LoadReport::from_stats(&stats);
        assert_eq!((r.requests, r.tokens, r.preemptions), (2, 8, 1));
        assert_eq!(
            (r.prompt_tokens, r.cached_tokens, r.cache_hit_rate()),
            (16, 4, 0.25)
        );
        assert!(close(r.seconds, 1.0) && close(r.tokens_per_second, 8.0));
        assert!(close(r.ttft.mean, 0.15) && close(r.tpot.p50, 0.2));
    }
}
