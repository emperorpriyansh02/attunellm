//! CPU reference kernels for AttuneLLM.
//!
//! Plain, readable `f32` loops, one function per operation of a Llama layer.
//! They are the definition of what each operation computes: the GPU kernels
//! of a later slice are tested against them. Each function works on one
//! token (a vector), because the model processes one token at a time.
//! Lengths are checked with `assert!`: a mismatch is a programming error.
//! `CpuBackend` serves these kernels through the core's `Backend` port.

pub mod activation;
pub mod attention;
pub mod backend;
pub mod batch;
pub mod blocks;
pub mod conformer;
pub mod conv;
pub mod deltanet;
pub mod griffin;
pub mod latent;
pub mod matvec;
pub mod moe;
pub mod norm;
pub mod rope;
pub mod soften;
pub mod streams;

pub use activation::{silu_mul, softmax_in_place};
pub use attention::attention;
pub use backend::CpuBackend;
pub use matvec::matvec;
pub use norm::{add_in_place, rms_norm};
pub use rope::rope;
