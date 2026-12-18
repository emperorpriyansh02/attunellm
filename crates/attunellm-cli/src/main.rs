//! `attunellm --model-dir DIR --prompt TEXT [--max-new-tokens N] [--device cpu|cuda]`
//!
//! Generates text from a Hugging Face model folder on the CPU or a CUDA GPU.

// Slice 4 skeleton: delete this comment and the next line once every todo!() is filled in.
#![allow(unused)]

use std::process::ExitCode;

use attunellm_cli::{Device, Engine};

const USAGE: &str =
    "usage: attunellm --model-dir DIR --prompt TEXT [--max-new-tokens N] [--device cpu|cuda]";

fn main() -> ExitCode {
    let mut dir = None;
    let mut prompt = None;
    let mut max_new = 32;
    let mut device = Device::Cpu;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" => dir = args.next(),
            "--prompt" => prompt = args.next(),
            "--max-new-tokens" => match args.next().and_then(|v| v.parse().ok()) {
                Some(n) => max_new = n,
                None => {
                    eprintln!("--max-new-tokens needs a number\n{USAGE}");
                    return ExitCode::FAILURE;
                }
            },
            "--device" => match args.next().map(|v| v.parse()) {
                Some(Ok(d)) => device = d,
                Some(Err(e)) => {
                    eprintln!("{e}\n{USAGE}");
                    return ExitCode::FAILURE;
                }
                None => {
                    eprintln!("--device needs cpu or cuda\n{USAGE}");
                    return ExitCode::FAILURE;
                }
            },
            _ => {
                eprintln!("unknown argument `{arg}`\n{USAGE}");
                return ExitCode::FAILURE;
            }
        }
    }
    let (Some(dir), Some(prompt)) = (dir, prompt) else {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    };

    let result = Engine::open(&dir, 2048, device).and_then(|mut engine| {
        let c = engine.complete(&prompt, max_new)?;
        Ok((engine.device().to_string(), c))
    });
    match result {
        Ok((device, c)) => {
            println!("{prompt}{}", c.text);
            eprintln!(
                "{} tokens in {:.2} s ({:.1} tokens/s) on {device}",
                c.ids.len(),
                c.seconds,
                c.ids.len() as f64 / c.seconds.max(1e-9)
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
