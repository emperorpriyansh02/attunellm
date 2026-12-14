//! Number formats for AttuneLLM.
//!
//! This crate is the definition of every weight format the engine supports:
//! what the bytes mean, and a plain CPU decoder for each. GPU kernels are
//! tested against these decoders, so correctness here comes before speed.
//!
//! It is part of the hexagonal core: no files, no GPU, no network.

// Slice 1 skeleton: delete this line once every todo!() is filled in.
#![allow(unused)]

pub mod block;
pub mod codec;
pub mod dequant;
pub mod error;
pub mod format;
pub mod registry;

pub use dequant::Dequantize;
pub use error::QuantError;
pub use format::{FormatInfo, NumberFormat};
pub use registry::DequantRegistry;
