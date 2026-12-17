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
    todo!("step 6: parse the arguments (now with --device), run the engine, print")
}
