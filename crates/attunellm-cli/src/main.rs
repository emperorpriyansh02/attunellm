//! The `attunellm` command.
//!
//! ```text
//! attunellm --model-dir DIR --prompt TEXT [--prompt TEXT ...] [options]
//! attunellm bench --model-dir DIR --prompt TEXT [...] --rate R --requests N [options]
//! attunellm calibrate --model-dir DIR [options]
//! ```
//!
//! Generates text from a Hugging Face model folder on the CPU or a CUDA GPU,
//! for one prompt or many served together; runs a load test with requests
//! arriving over time (`bench`); or measures the device's step time against
//! the batch size (`calibrate`).

// Slice 6 skeleton: delete this comment and the next line once every todo!() is filled in.
#![allow(unused)]

use std::process::ExitCode;

use attunellm_cli::{BatchCompletion, Device, Engine, EngineError, GenOptions, Limits, LoadSpec};
use attunellm_core::{Percentiles, SamplingParams};

const USAGE: &str = "\
usage: attunellm --model-dir DIR --prompt TEXT [--prompt TEXT ...] [options]
       attunellm bench --model-dir DIR --prompt TEXT [...] [options]
       attunellm calibrate --model-dir DIR [options]

options:
  --device cpu|cuda      where the model runs (default cpu)
  --max-new-tokens N     new tokens per request (default 32)
  --users N              serve N requests at once, cycling through the prompts
                         (default: one per prompt)
  --max-batch N|auto     most sequences in one step (default: the requests;
                         64 for bench and calibrate). auto: the largest batch
                         whose step stays within --target-ms, from calibration
  --target-ms T          the step time auto aims for (default 10)
  --max-tokens N         most tokens in one step, prompt chunks included (default 256)
  --max-context N        most tokens per sequence (default 2048)
  --page-size N          tokens per KV cache page (default 16)
  --kv-pages N           KV cache pages (default: max-batch full sequences)
  --temperature T        0 is greedy (default 0)
  --top-k N              keep the N most likely tokens (default: all)
  --top-p P              keep the most likely tokens up to probability P (default 1)
  --repetition-penalty R above 1 discourages repeats (default 1)
  --seed N               random seed of request 0; request i uses seed + i
  --ignore-eos           always generate --max-new-tokens tokens
  --json                 print one JSON line per request, then a summary
  --requests N           bench: requests in the run (default 64)
  --rate R               bench: requests per second, Poisson (default 0: all at once)
  --context N            calibrate: tokens already in each sequence (default 128)
  --steps N              calibrate: steps timed per batch size (default 16)";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Command {
    Generate,
    Bench,
    Calibrate,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BatchChoice {
    Fixed(usize),
    Auto,
}

#[derive(Debug)]
struct Args {
    command: Command,
    dir: Option<String>,
    prompts: Vec<String>,
    device: Device,
    max_new: usize,
    users: Option<usize>,
    max_batch: Option<BatchChoice>,
    target_ms: f64,
    max_tokens: usize,
    max_context: usize,
    page_size: usize,
    kv_pages: Option<usize>,
    sampling: SamplingParams,
    ignore_eos: bool,
    json: bool,
    requests: usize,
    rate: f64,
    context: usize,
    steps: usize,
}

fn number(flag: &str, value: Option<String>) -> Result<usize, String> {
    value
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("{flag} needs a positive number"))
}

fn real(flag: &str, value: Option<String>) -> Result<f64, String> {
    todo!("step 13")
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    todo!("step 13")
}

/// `users` requests, cycling through the prompts.
fn requests(prompts: &[String], users: usize) -> Vec<String> {
    prompts.iter().cycle().take(users).cloned().collect()
}

/// Batch sizes 1, 2, 4, … up to and including `max`.
fn batch_sizes(max: usize) -> Vec<usize> {
    let mut sizes: Vec<usize> = std::iter::successors(Some(1), |&b| Some(b * 2))
        .take_while(|&b| b < max)
        .collect();
    sizes.push(max);
    sizes
}

/// Opens the engine with `batch` as the batch size, or, for auto, with 64
/// and then the batch the step-time line allows within `--target-ms`.
fn open(a: &Args, batch: usize) -> Result<Engine, EngineError> {
    todo!("step 13")
}

fn options(a: &Args) -> GenOptions {
    todo!("step 13")
}

fn generate(a: &Args) -> Result<(), EngineError> {
    todo!("step 13")
}

fn bench(a: &Args) -> Result<(), EngineError> {
    todo!("step 13")
}

fn ms(p: &Percentiles) -> serde_json::Value {
    todo!("step 13")
}

fn report(a: &Args, engine: &Engine, requests: &[String], done: &BatchCompletion) {
    todo!("step 13")
}

fn calibrate(a: &Args) -> Result<(), EngineError> {
    todo!("step 13")
}

fn main() -> ExitCode {
    let a = match parse(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    let result = match a.command {
        Command::Generate => generate(&a),
        Command::Bench => bench(&a),
        Command::Calibrate => calibrate(&a),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(line: &str) -> Result<Args, String> {
        parse(line.split_whitespace().map(String::from))
    }

    #[test]
    fn reads_repeated_prompts_and_batch_options() {
        let a = args("--model-dir m --prompt a --prompt b --users 5 --max-batch 4 --ignore-eos")
            .unwrap();
        assert_eq!(a.prompts, ["a", "b"]);
        assert_eq!(a.users, Some(5));
        assert_eq!(a.max_batch, Some(BatchChoice::Fixed(4)));
        assert!(a.ignore_eos);
        assert_eq!(requests(&a.prompts, 5), ["a", "b", "a", "b", "a"]);
    }

    #[test]
    fn reads_bench_sampling_and_auto_batch() {
        let a = args(
            "bench --model-dir m --prompt a --rate 2.5 --requests 10 --max-batch auto \
             --target-ms 20 --temperature 0.7 --top-k 40 --top-p 0.9 --seed 3 --max-tokens 64",
        )
        .unwrap();
        assert_eq!(a.command, Command::Bench);
        assert_eq!((a.rate, a.requests, a.target_ms), (2.5, 10, 20.0));
        assert_eq!(a.max_batch, Some(BatchChoice::Auto));
        assert_eq!(a.max_tokens, 64);
        let s = a.sampling;
        assert_eq!((s.temperature, s.top_k, s.top_p, s.seed), (0.7, 40, 0.9, 3));
    }

    #[test]
    fn calibrate_needs_no_prompt_but_generation_does() {
        assert_eq!(
            args("calibrate --model-dir m --context 64")
                .unwrap()
                .command,
            Command::Calibrate
        );
        assert!(args("--model-dir m").is_err());
        assert!(args("bench --model-dir m").is_err());
        assert!(args("--prompt a").is_err()); // no folder
        assert!(args("--model-dir m --prompt a calibrate").is_err()); // only first
        assert!(args("--model-dir m --prompt a --users 0").is_err());
        assert!(args("--model-dir m --prompt a --rate -1").is_err());
    }

    #[test]
    fn batch_sizes_double_up_to_the_maximum() {
        assert_eq!(batch_sizes(1), [1]);
        assert_eq!(batch_sizes(64), [1, 2, 4, 8, 16, 32, 64]);
        assert_eq!(batch_sizes(48), [1, 2, 4, 8, 16, 32, 48]);
    }
}
