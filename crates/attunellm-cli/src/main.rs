//! `attunellm --model-dir DIR --prompt TEXT [--max-new-tokens N]`
//!
//! Generates text from a Hugging Face model folder on the CPU.

// Slice 3 skeleton: delete this comment and the next line once every todo!() is filled in.
#![allow(unused)]

use std::process::ExitCode;

use attunellm_cli::Engine;

const USAGE: &str = "usage: attunellm --model-dir DIR --prompt TEXT [--max-new-tokens N]";

fn main() -> ExitCode {
    todo!("step 11: parse the arguments, run the engine, print the text")
}
