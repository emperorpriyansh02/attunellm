//! Compiles the CUDA kernels with nvcc and links them, only when the `cuda`
//! feature is on.
//!
//! `nvcc` must be on `PATH` (the `cc` crate finds it there and knows which
//! flags it takes). `CUDA_PATH` names the CUDA toolkit for linking (default
//! `/usr/local/cuda`), and `ATTUNELLM_CUDA_ARCH` the GPU to build for
//! (default `native`, the GPU in this machine; `sm_75` for a T4, `sm_100`
//! for a B200).

const KERNELS: [&str; 8] = [
    "memory",
    "elementwise",
    "rows",
    "matmul",
    "attention",
    "deltanet",
    "encoder",
    "conformer",
];

fn main() {
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=ATTUNELLM_CUDA_ARCH");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let cuda = std::env::var("CUDA_PATH").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let arch = std::env::var("ATTUNELLM_CUDA_ARCH").unwrap_or_else(|_| "native".to_string());

    let mut build = cc::Build::new();
    build
        .cuda(true)
        .flag(format!("-arch={arch}"))
        .flag("-std=c++17")
        .include("kernels");
    for kernel in KERNELS {
        build.file(format!("kernels/{kernel}.cu"));
    }
    // Also links the CUDA runtime (statically); it only needs to be found.
    build.compile("attunellm_kernels");
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    // cuBLAS for the batched matmul, linked dynamically: the loader finds
    // libcublas.so.12 through LD_LIBRARY_PATH (the CUDA toolkit's lib64).
    println!("cargo:rustc-link-lib=dylib=cublas");
}
