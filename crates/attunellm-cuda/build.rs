//! Compiles the CUDA kernels with nvcc and links them, only when the `cuda`
//! feature is on.
//!
//! `nvcc` must be on `PATH` (the `cc` crate finds it there and knows which
//! flags it takes). `CUDA_PATH` names the CUDA toolkit for linking (default
//! `/usr/local/cuda`), and `ATTUNELLM_CUDA_ARCH` the GPUs to build for:
//! `native` (the default: the GPU in this machine), one (`sm_75` for a T4,
//! `sm_89` for an L4 or L40, `sm_120` for an RTX PRO 6000), a list
//! (`sm_75,sm_89,sm_120`) or `all` (Turing to Blackwell; CUDA 12.8 or newer).
//! A list builds machine code for each GPU and PTX for the newest, so one
//! binary runs on all of them.

include!("build_arch.rs");

const KERNELS: [&str; 16] = [
    "memory",
    "elementwise",
    "rows",
    "rank",
    "soften",
    "matmul",
    "packed",
    "moe",
    "attention",
    "griffin",
    "deltanet",
    "streams",
    "blocks",
    "kv_int8",
    "encoder",
    "conformer",
];

fn main() {
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=build_arch.rs");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=ATTUNELLM_CUDA_ARCH");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let cuda = std::env::var("CUDA_PATH").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let arch = std::env::var("ATTUNELLM_CUDA_ARCH").unwrap_or_else(|_| "native".to_string());
    let arch_flags = match nvcc_arch_flags(&arch) {
        Ok(flags) => flags,
        Err(e) => panic!("{e}"),
    };
    // What the kernels were built for, for the error a GPU outside it gets.
    println!("cargo:rustc-env=ATTUNELLM_CUDA_ARCH_BUILT={}", arch.trim());

    let mut build = cc::Build::new();
    build.cuda(true);
    for flag in &arch_flags {
        build.flag(flag);
    }
    build.flag("-std=c++17").include("kernels");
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
