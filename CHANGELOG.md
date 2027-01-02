# Changes

## 0.1.2

Every published Gemma.

- **Pictures and sound** in chats, over every API and with `attunellm run MODEL "a question" --image FILE`: Gemma 3, 3n and 4, MedGemma, TranslateGemma, ShieldGemma 2, PaliGemma and T5Gemma 2 see; Gemma 3n and the smaller Gemma 4s hear. GGUF models do with their `mmproj` file beside them (not Gemma 3n).
- **Drafts by Gemma 4's assistants:** `--draft-model google/gemma-4-31B-it-assistant`.
- **DiffusionGemma,** which writes 256 tokens at once.
- **T5Gemma 1 and 2,** which read a prompt by an encoder.
- **RecurrentGemma,** whose memory does not grow with the chat.
- **EmbeddingGemma 1 and 2** at `/v1/embeddings`.
- Google's own 4-bit Gemma 4, VaultGemma, and Gemma 3n from GGUF.

Not in it yet: video, and pictures or sound in EmbeddingGemma 2.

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
