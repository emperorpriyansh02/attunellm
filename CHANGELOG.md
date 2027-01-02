# Changes

## 0.1.1

Every published Qwen.

- **Qwen4:** Qwen4-35B-A3B and Qwen3.8-Flash-Next, with their residual streams, sparse attention and n-gram embeddings. The table of n-grams stays in the file, so the 35B runs on a 24 GB GPU from a GGUF.
- **Qwen3.8, Qwen3-Next and Qwen3-Coder-Next**, from safetensors, FP8 and GGUF.
- **GGUF files in several parts:** `attunellm serve owner/name:UD-Q4_K_M` downloads them all.
- **Thinking levels:** `reasoning_effort` becomes the nearest level the model has. Qwen3.8 refuses "high" and Qwen4 "medium", and such requests failed.
- **Fixed:** with an int8 or int4 KV cache, long prompts were read slightly less exactly than they should be (up to 2.6e-3 of an output, where our tests allow 1e-3).
- **Corrected:** the README of 0.1.0 compared speculative decoding unfairly. AttuneLLM guessed in two ways at once, vLLM and SGLang in one. One user editing code gets 153 tokens a second against 144 and 144, not against 86 and 72. [How it was measured](docs/SPEED.md).
- Less GPU memory for the work buffers of mixtures of experts.
- `ATTUNELLM_GUARD=1` puts a guard around every GPU buffer, and `attunellm profile --prefill` times a prompt's step deep in a real text.

Not in it yet: pictures for Qwen, and drafting with Qwen4's own drafting layers.

## 0.1.0

The first release: Qwen, Llama, Mistral and Gemma, embeddings and speech to text, on NVIDIA GPUs from Turing to Blackwell.
