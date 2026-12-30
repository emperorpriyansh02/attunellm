# Running AttuneLLM on a GPU

One build runs on every NVIDIA GPU from Turing (T4) to Blackwell (RTX PRO 6000).
The kernels use f16 tensor cores (`mma`, `ldmatrix`) and nothing newer. From Ampere on they take
16 inner values in one `mma` where Turing takes two of 8: the T4 tests all but that instruction.

## Build

`ATTUNELLM_CUDA_ARCH` says which GPUs the kernels are built for:

| Value | Builds for | Use |
| --- | --- | --- |
| `native` (default) | the GPU in this machine | building where it runs |
| `sm_75` | T4 | Kaggle |
| `sm_89` | L4, L40, L40S, RTX 40 | |
| `sm_90` | H100, H200 | |
| `sm_120` | RTX PRO 6000 Blackwell, RTX 50 | CUDA 12.8 or newer |
| `sm_75,sm_89,sm_120` | each listed GPU, plus PTX for the newest | one binary for several GPUs |
| `all` | sm_75, 80, 86, 89, 90, 100, 120 | a release build; CUDA 12.8 or newer |

```bash
ATTUNELLM_CUDA_ARCH=all cargo build --release -p attunellm-cli --features attunellm-cli/cuda,attunellm-cuda/cuda
```

A binary started on a GPU it was not built for stops at start-up and says what it
was built for and how to rebuild.

## Needs

- CUDA toolkit 11.8 or newer for the T4, L4 and L40; 12.8 or newer for Blackwell
  (`sm_100`, `sm_120`). `nvcc` on `PATH`; `CUDA_PATH` the toolkit (default `/usr/local/cuda`).
- cuBLAS 12 at run time (`libcublas.so.12` on `LD_LIBRARY_PATH`): 12.8 or newer on Blackwell.
- An NVIDIA driver that supports the toolkit (570 or newer for CUDA 12.8).
- Hugging Face access for gated models (Gemma, SraVaani): a token, and the licence accepted.

## Check a new GPU

Run the GPU tests first: each kernel is checked against the CPU, so they show the GPU gives the same answers.

```bash
cargo test --release -p attunellm-cuda --features cuda --no-fail-fast -- --ignored --test-threads=1
```

Three of them fail in 0.1.0 (seen on an L4): `qwen_with_an_int8_or_int4_cache_matches_the_cpu` and the two
`an_int8_cache_…` and `an_int4_cache_written_moved_and_read_matches_the_cpu`. With such a cache the prompt kernel
rounds queries and weights to f16, up to 2.6e-3 away from the reference where the tests allow 1e-3.
Gemma 4 12B answers 92 of 100 maths questions right with it, as before.

The other crates' ignored tests compare whole models with files on disk (`ATTUNELLM_MODEL_DIR`) and do not use the GPU.

Keep `--test-threads=1`: the kernels share one stream and one scratch buffer, as the engine uses the GPU from one thread. Tests side by side overwrite each other's inputs and fail falsely.

Then the speed: compare with vLLM and SGLang on the same GPU, not with T4 numbers.
The KV cache is capped by the GPU's free memory; on a 48 GB L40 or a 96 GB RTX PRO 6000
raise `--max-batch` and `--max-context` (or `--kv-pages`) to use the room.
`--max-context auto` finds the longest context that fits.
