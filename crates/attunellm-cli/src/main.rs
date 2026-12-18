//! The `attunellm` command.
//!
//! ```text
//! attunellm --model-dir DIR --prompt TEXT [--prompt TEXT ...] [options]
//! attunellm calibrate --model-dir DIR [options]
//! ```
//!
//! Generates text from a Hugging Face model folder on the CPU or a CUDA GPU,
//! for one prompt or many served together, or measures the device's step
//! time against the batch size (`calibrate`).

use std::process::ExitCode;

use attunellm_cli::{BatchCompletion, Device, Engine, EngineError, Limits};

const USAGE: &str = "\
usage: attunellm --model-dir DIR --prompt TEXT [--prompt TEXT ...] [options]
       attunellm calibrate --model-dir DIR [options]

options:
  --device cpu|cuda      where the model runs (default cpu)
  --max-new-tokens N     new tokens per prompt (default 32)
  --users N              serve N requests, cycling through the prompts
                         (default: one per prompt)
  --max-batch N          most sequences in one step (default: the requests,
                         or 64 for calibrate)
  --max-context N        most tokens per sequence (default 2048)
  --page-size N          tokens per KV cache page (default 16)
  --ignore-eos           always generate --max-new-tokens tokens
  --json                 print one JSON line per request, then a summary
  --context N            calibrate: tokens already in each sequence (default 128)
  --steps N              calibrate: steps timed per batch size (default 16)";

#[derive(Debug)]
struct Args {
    calibrate: bool,
    dir: Option<String>,
    prompts: Vec<String>,
    device: Device,
    max_new: usize,
    users: Option<usize>,
    max_batch: Option<usize>,
    max_context: usize,
    page_size: usize,
    ignore_eos: bool,
    json: bool,
    context: usize,
    steps: usize,
}

fn number(flag: &str, value: Option<String>) -> Result<usize, String> {
    value
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("{flag} needs a positive number"))
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut a = Args {
        calibrate: false,
        dir: None,
        prompts: Vec::new(),
        device: Device::Cpu,
        max_new: 32,
        users: None,
        max_batch: None,
        max_context: 2048,
        page_size: 16,
        ignore_eos: false,
        json: false,
        context: 128,
        steps: 16,
    };
    let mut first = true;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "calibrate" if first => a.calibrate = true,
            "--model-dir" => a.dir = Some(args.next().ok_or("--model-dir needs a folder")?),
            "--prompt" => a.prompts.push(args.next().ok_or("--prompt needs text")?),
            "--device" => {
                let name = args.next().ok_or("--device needs cpu or cuda")?;
                a.device = name.parse().map_err(|e: EngineError| e.to_string())?;
            }
            "--max-new-tokens" => a.max_new = number(&arg, args.next())?,
            "--users" => a.users = Some(number(&arg, args.next())?),
            "--max-batch" => a.max_batch = Some(number(&arg, args.next())?),
            "--max-context" => a.max_context = number(&arg, args.next())?,
            "--page-size" => a.page_size = number(&arg, args.next())?,
            "--context" => a.context = number(&arg, args.next())?,
            "--steps" => a.steps = number(&arg, args.next())?,
            "--ignore-eos" => a.ignore_eos = true,
            "--json" => a.json = true,
            _ => return Err(format!("unknown argument `{arg}`")),
        }
        first = false;
    }
    if a.dir.is_none() {
        return Err("--model-dir is required".to_string());
    }
    if !a.calibrate && a.prompts.is_empty() {
        return Err("give at least one --prompt".to_string());
    }
    Ok(a)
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

fn generate(a: &Args) -> Result<(), EngineError> {
    let requests = requests(&a.prompts, a.users.unwrap_or(a.prompts.len()));
    let limits = Limits {
        max_context: a.max_context,
        max_batch: a.max_batch.unwrap_or(requests.len()),
        page_size: a.page_size,
    };
    let mut engine = Engine::open(a.dir.as_deref().unwrap_or_default(), limits, a.device)?;
    let done = engine.complete_batch(&requests, a.max_new, a.ignore_eos)?;
    report(a, &engine, &requests, &done);
    Ok(())
}

fn report(a: &Args, engine: &Engine, requests: &[String], done: &BatchCompletion) {
    let tokens = done.tokens();
    let rate = tokens as f64 / done.seconds.max(1e-9);
    if a.json {
        for (prompt, c) in requests.iter().zip(&done.completions) {
            let line = serde_json::json!({"prompt": prompt, "ids": c.ids, "text": c.text});
            println!("{line}");
        }
        let summary = serde_json::json!({
            "device": engine.device(),
            "requests": requests.len(),
            "max_batch": engine.limits().max_batch,
            "tokens": tokens,
            "seconds": done.seconds,
            "tokens_per_second": rate,
        });
        println!("{summary}");
    } else {
        for (prompt, c) in requests.iter().zip(&done.completions) {
            println!("{prompt}{}", c.text);
        }
    }
    eprintln!(
        "{tokens} tokens for {} requests in {:.2} s ({rate:.1} tokens/s) on {}, at most {} at a time",
        requests.len(),
        done.seconds,
        engine.device(),
        engine.limits().max_batch,
    );
}

fn calibrate(a: &Args) -> Result<(), EngineError> {
    let max_batch = a.max_batch.unwrap_or(64);
    let limits = Limits {
        max_context: a.context + a.steps,
        max_batch,
        page_size: a.page_size,
    };
    let mut engine = Engine::open(a.dir.as_deref().unwrap_or_default(), limits, a.device)?;
    let c = engine.calibrate(&batch_sizes(max_batch), a.context, a.steps)?;
    println!("on {}, {} tokens of context:", engine.device(), a.context);
    println!("{:>6} {:>12} {:>14}", "batch", "ms/step", "tokens/s");
    for &(b, t) in &c.points {
        println!("{b:>6} {:>12.3} {:>14.1}", t * 1e3, b as f64 / t);
    }
    match (c.fit, c.model()) {
        (Some(fit), Some(m)) => {
            println!(
                "T(B) = {:.3} ms + {:.4} ms × B   (r² = {:.4})",
                m.t0 * 1e3,
                m.a * 1e3,
                fit.r2
            );
            println!(
                "ceiling 1/a = {:.0} tokens/s; balanced batch T0/a = {:.1}",
                m.max_throughput(),
                m.balanced_batch()
            );
        }
        _ => println!("too few batch sizes to fit a line"),
    }
    Ok(())
}

fn main() -> ExitCode {
    let a = match parse(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    let result = if a.calibrate {
        calibrate(&a)
    } else {
        generate(&a)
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
        assert_eq!(
            (a.users, a.max_batch, a.ignore_eos),
            (Some(5), Some(4), true)
        );
        assert_eq!(requests(&a.prompts, 5), ["a", "b", "a", "b", "a"]);
    }

    #[test]
    fn calibrate_needs_no_prompt_but_generation_does() {
        assert!(
            args("calibrate --model-dir m --context 64")
                .unwrap()
                .calibrate
        );
        assert!(args("--model-dir m").is_err());
        assert!(args("--prompt a").is_err()); // no folder
        assert!(args("--model-dir m --prompt a calibrate").is_err()); // only first
        assert!(args("--model-dir m --prompt a --users 0").is_err());
    }

    #[test]
    fn batch_sizes_double_up_to_the_maximum() {
        assert_eq!(batch_sizes(1), [1]);
        assert_eq!(batch_sizes(64), [1, 2, 4, 8, 16, 32, 64]);
        assert_eq!(batch_sizes(48), [1, 2, 4, 8, 16, 32, 48]);
    }
}
