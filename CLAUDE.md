# AttuneLLM

An LLM inference engine that tunes itself to each model and GPU pair: at startup it checks the model's correctness and finds the concurrency with the most throughput within the latency targets.

- Rust for the control plane: server, scheduler, KV cache bookkeeping, config, calibration.
- C++/CUDA for kernels and the GPU executor, behind one C ABI. Rust calls C++; never the other way.
- Hexagonal architecture (ports and adapters), SOLID, test-driven.

## How we work

- The owner writes the implementation code. Claude designs each slice (LLD plus a test table), reviews pushed code, explains, and runs the tests.
- Do not write implementation code unless the owner asks. In a review, give the file and line, what is wrong, why, and the command that checks the fix.
- Each slice starts from its LLD and test table in the architecture doc, written test-first, one row at a time.

## Design docs

- Architecture, HLD and LLD (current): https://claude.ai/artifact/6StckdTEQYU732r1Mah98n
- Self-tuning HLD: https://claude.ai/artifact/NWw6nYYxLyN4f7NvC9spLs
- Stage 0/1 HLD and LLD: https://claude.ai/artifact/D8xfsEfwocQo2PzALVpjTa
- Gap analysis and build plan: https://claude.ai/artifact/2jcDPTDbTb7Au85xuvMm1m

## Before every review

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

## Rules

- Core crates never depend on CUDA, HTTP or a file format. Adapters implement traits the core defines.
- Crates are named `attunellm-<part>`, e.g. `attunellm-quant`.
- No allocation and no string lookups on the per-token hot path.
- GPU tests are `#[ignore]` and behind the `cuda` Cargo feature. They run on a Kaggle T4 or a RunPod Blackwell rental, never in CI.
- Every GPU kernel is checked against the CPU reference implementation before it is tuned.
- Never commit model weights (`*.safetensors`, `*.gguf`, `models/`).
