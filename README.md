# AttuneLLM

An LLM inference engine that tunes itself to your model and your GPU. The control plane is Rust, the kernels are C++/CUDA, and it speaks the OpenAI, Anthropic and Ollama APIs.

```bash
pip install attunellm
```
```bash
attunellm serve Qwen/Qwen3-4B
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
answer = client.chat.completions.create(model="Qwen/Qwen3-4B", messages=[{"role": "user", "content": "Hello!"}])
print(answer.choices[0].message.content)
```

Or chat in the terminal:

```bash
attunellm run Qwen/Qwen3-4B
```

Or from Python, without a server of your own:

```python
from attunellm import LLM, SamplingParams

llm = LLM("Qwen/Qwen3-4B")
for out in llm.generate(["The capital of France is", "Water boils at"], SamplingParams(max_tokens=32)):
    print(out.outputs[0].text)
```

You need Linux on x86-64, Python 3.10 or newer, and an NVIDIA GPU from Turing (T4) to Blackwell (RTX PRO 6000) with driver 525 or newer (570 for Blackwell). There is nothing to compile, and PyTorch is not needed. Without a GPU everything runs on the CPU, slowly.

## What it does

- **Tunes itself:** at start-up it checks and times its attention kernels on your GPU with your model, and takes the fastest that agree with the reference.
- **Many users at once:** continuous batching, a prefix cache that reuses what prompts share, and paged keys and values in f16, int8 or int4.
- **Speculative decoding:** guesses from the text itself (`--draft-tokens 16`), or from the text and a small model made for yours together (`--draft-model NAME`): an EAGLE-3 model, or Google's assistant for a Gemma 4. It times its own steps and guesses only where that pays.
- **As long a chat as your GPU can hold:** `--max-context auto` finds it.
- **Thinking levels:** off, low, medium, high or a number of tokens, for any model that thinks.
- **Tools and structured output:** tool calls, JSON schemas, regular expressions and grammars.
- **Formats:** safetensors in f32, f16 and bf16; quantized checkpoints in NVFP4, FP8, AWQ, GPTQ, compressed-tensors, ModelOpt and MLX; GGUF files from 2 to 8 bits. [The full list](https://github.com/priyanshbhatnagar02/attunellm/blob/main/docs/FORMATS.md).
- **More than chat:** pictures and sound in a chat, embeddings, and speech to text.

## Speed

Tokens per second on one NVIDIA L4 (24 GB) with Qwen3-4B-Instruct-2507 in f16, 28 and 29 December 2026, against vLLM and SGLang on the same machine:

| Load | AttuneLLM | vLLM | SGLang |
| --- | --- | --- | --- |
| One chat | 30.9 | 30.3 | 30.4 |
| 64 chats, short prompts | 1,394 | 1,404 | 1,395 |
| 64 chats, prompts of about 1,300 tokens | 306 | 286 | 284 |

With Qwen3.5-0.8B and 64 long prompts, vLLM is ahead: 1,374 against 1,206.

With speculative decoding, same model and machine:

| Load | AttuneLLM | vLLM | SGLang |
| --- | --- | --- | --- |
| One user, editing code | 153 | 144 | 144 |
| One user, maths | 65 | 64 | 59 |
| One user, chat | 41 | 41 | 41 |
| 8 users, editing code | 822 | 628 | 953 |
| 8 users, maths | 315 | 322 | 286 |
| 64 users, maths | 1,285 | 1,195 | 1,169 |
| 64 users, quoting a document | 901 | 927 | 973 |

AttuneLLM guesses from the text and with an EAGLE-3 model at once. vLLM and SGLang ran with one of the two at a time, and each row shows their faster one. These are single runs. [Every number, the settings, and a correction to the README of 0.1.0](https://github.com/priyanshbhatnagar02/attunellm/blob/main/docs/SPEED.md).

One chat of about 129,000 tokens on the same L4, 30 December 2026, against Ollama with the same GGUF files:

| Model | Reading, tokens/s | Writing, tokens/s | GPU memory |
| --- | --- | --- | --- |
| Gemma 4 12B, room for 4 such chats | 643 (Ollama 844) | 20.6 (Ollama 18.7) | 13.8 GB (Ollama 13.8) |
| A 27B on Qwen3.5 | 422 (Ollama 327) | 9.6 (Ollama 8.3) | 21.6 GB (Ollama 20.6) |

## Models

| Family | Models |
| --- | --- |
| Qwen | Qwen 1.5, 2, 2.5, 3, 3-Next, 3.5, 3.6, 3.8 and 4 (text), and their mixtures of experts |
| Llama | Llama 2 and 3, SmolLM2 and other models of `model_type` `llama` (RoPE scaling of Llama 3.1 and later is not supported yet) |
| Mistral | Mistral 7B, Ministral, Ministral 3, Mixtral |
| Gemma | Every one: Gemma 1 to 4 and 3n, with pictures and sound where they have them, and PaliGemma, MedGemma, CodeGemma, DiffusionGemma, T5Gemma, RecurrentGemma and the rest. [Model by model](https://github.com/priyanshbhatnagar02/attunellm/blob/main/docs/GUIDE.md#gemma-model-by-model) |
| Embeddings | BERT, XLM-RoBERTa (bge-m3), NomicBERT, Qwen3-Embedding, EmbeddingGemma |
| Speech | Whisper, Qwen3-ASR, Parakeet, wav2vec 2 |

## More

- [User guide](https://github.com/priyanshbhatnagar02/attunellm/blob/main/docs/GUIDE.md): commands, options, choosing settings, common errors.
- [Speed](https://github.com/priyanshbhatnagar02/attunellm/blob/main/docs/SPEED.md): how the comparisons were measured, and every number with speculative decoding.
- [GPUs](https://github.com/priyanshbhatnagar02/attunellm/blob/main/docs/GPUS.md): building it yourself, and checking a new GPU.

## Licence

[Apache 2.0](https://github.com/priyanshbhatnagar02/attunellm/blob/main/LICENSE). The pip package also holds libraries under their own licences, listed in its `THIRD_PARTY_LICENSES.txt`. Models have licences of their own: check yours.
