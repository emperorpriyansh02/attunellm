//! The CUDA backend for AttuneLLM: kernels written in CUDA C++ (`kernels/`),
//! called through one C ABI (`kernels/attunellm.h`), and served through the
//! core's `Backend` port by `CudaBackend`.
//!
//! Everything here needs the `cuda` feature; without it the crate is empty, so
//! the workspace still builds on machines without CUDA. The unsafe code is
//! confined to the calls across the C ABI, and each one runs only after the
//! core's `check_*` functions have proved its buffer sizes.

// Slice 4 skeleton: delete this comment and the next line once every todo!() is filled in.
#![allow(unused)]
#![cfg(feature = "cuda")]

mod backend;
mod buffer;
mod ffi;

pub use backend::CudaBackend;
pub use buffer::CudaBuffer;
