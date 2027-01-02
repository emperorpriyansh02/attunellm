# User guide

## Install

```bash
pip install attunellm
```

To update to the newest version:

```bash
pip install -U attunellm
```

The package brings the engine, already built for every GPU from Turing to Blackwell, and NVIDIA's cuBLAS library (about 580 MB). You need the NVIDIA driver, not the CUDA toolkit.

With Docker:

```bash
docker run --gpus all -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface ghcr.io/priyanshbhatnagar02/attunellm serve Qwen/Qwen3-4B --host 0.0.0.0
```

## Name a model

| You write | It is |
| --- | --- |
| `Qwen/Qwen3-4B` | a repository on Hugging Face, downloaded once |
| `Qwen/Qwen3-4B-GGUF:Q4_K_M` | one GGUF file of a repository |
| `nvidia/Qwen3.6-27B-NVFP4` | a quantized model: its format is found by itself ([all formats](FORMATS.md)) |
| `./my-model` | a folder on this computer |
| `./model.gguf` | a GGUF file on this computer |

Some models ask you to accept a licence. Do that on the model's page, then sign in once:

```bash
hf auth login
```

`attunellm pull NAME` downloads a model without starting it.

## Commands

| Command | What it does |
| --- | --- |
| `attunellm serve MODEL` | serves the model on `http://127.0.0.1:8000` |
| `attunellm run MODEL` | chats in the terminal; `attunellm run MODEL "a question"` answers once |
| `attunellm pull MODEL` | downloads the model |
| `attunellm bench MODEL --prompt TEXT` | measures speed and latency |
| `attunellm calibrate MODEL` | times steps by batch size, to choose `--max-batch` |
| `attunellm embed MODEL --prompt TEXT` | embeds texts |
| `attunellm transcribe MODEL --audio FILE` | writes down speech |
| `attunellm help` | lists every option |

## Use the server

Point any client of these APIs at `http://localhost:8000`:

| API | Paths |
| --- | --- |
| OpenAI | `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/models` |
| Anthropic | `/v1/messages`, `/v1/messages/count_tokens` |
| Ollama | `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps` |

The `model` a client sends is the name you served; `--served-model-name` changes it. The server listens on this computer only: `--host 0.0.0.0` opens it to your network. It has no passwords, so put it behind something that does before you open it to others.

## Choose settings

| You want | Use |
| --- | --- |
| Longer chats | `--max-context 8192`: the most tokens of a prompt and its answer (default 2048) |
| The longest chat your GPU can hold | `--max-context auto`: one chat at a time, or `--max-batch 4` for four such |
| Shorter thinking before an answer | `--thinking low` (or `off`, `medium`, `high`, or a number of tokens); [per request](#how-much-a-model-thinks) |
| Fewer users, longer chats | `--max-batch 8`: the most requests in one step (default 256) |
| Twice the chats in the same memory | `--kv-cache int8` |
| Faster code edits and quotes | `--draft-tokens 16` |
| Faster answers of every kind, for few users | `--draft-model` with an EAGLE-3 model trained for yours, or for a Gemma 4 its assistant: `attunellm serve google/gemma-4-31B-it --draft-model google/gemma-4-31B-it-assistant`. It guesses from the text too; [how it compares](SPEED.md) |
| A model too large for the GPU | [a quantized version of it](FORMATS.md) |
| Steps no longer than 20 ms | `--max-batch auto --target-ms 20` |

## How much a model thinks

| | OpenAI | Anthropic | Ollama |
| --- | --- | --- | --- |
| Off | `"reasoning_effort": "none"` | leave `thinking` out | `"think": false` |
| At most 1,024 tokens | `"reasoning_effort": "low"` | `"thinking": {"type": "enabled", "budget_tokens": 1024}` | `"think": "low"` |
| At most 4,096 tokens | `"reasoning_effort": "medium"` | `"budget_tokens": 4096` | `"think": "medium"` |
| As long as it likes | `"reasoning_effort": "high"` | `"thinking": {"type": "adaptive"}` | `"think": "high"` |
| Another limit | `"thinking_budget": 500` | `"budget_tokens": 500` | |

At the limit the model writes that its time is up, closes its thought and answers. This works for every model that marks its thoughts with one token at each end (Qwen, Gemma 4, Mistral), whether or not its chat template knows such a setting. Where the template knows levels itself, it gets the level and no limit is set.

## Pictures and sound

A model that sees or hears takes files in a chat, as OpenAI's, Anthropic's and Ollama's clients send them. From the command line:

```bash
attunellm run google/gemma-4-E2B-it "What is in this picture?" --image photo.jpg
```

```bash
attunellm run google/gemma-4-E2B-it "Write down what is said." --sound talk.wav
```

- The server takes files as data. With `--fetch-media` it also fetches links.
- For a GGUF model, put the `mmproj` file in the same folder.
- `--no-pictures` leaves out what sees and hears, and saves the memory it takes.

## Gemma, model by model

| Model | Takes | Good to know |
| --- | --- | --- |
| Gemma 1 and 2, Gemma 3 270M and 1B, CodeGemma, FunctionGemma, VaultGemma | text | |
| Gemma 3 4B to 27B, MedGemma, TranslateGemma, ShieldGemma 2 | text, pictures | |
| PaliGemma | a picture with a text | made to be tuned for one task, not to chat |
| Gemma 3n | text, pictures, sound | text alone from a GGUF file |
| Gemma 4 E2B, E4B, 12B | text, pictures, sound | faster for few users with its assistant as `--draft-model` |
| Gemma 4 26B and 31B | text, pictures | the same |
| DiffusionGemma | text, pictures | writes 256 tokens at once, so an answer comes in blocks; no JSON schemas, grammars or log-probabilities |
| T5Gemma, T5Gemma 2 | text; the second pictures too | a prompt must fit in one step (`--max-tokens`, 2,048 unless set); no int8 or int4 KV cache |
| RecurrentGemma | text | a long chat takes no more memory than a short one |
| EmbeddingGemma 1 and 2 | text | vectors, at `/v1/embeddings` |

## Common errors

| Message | What to do |
| --- | --- |
| `built for sm_…` | this build does not know your GPU: update, or [build it yourself](GPUS.md) |
| `asks you to accept its licence` | accept it on the model's page, then `hf auth login` |
| `libcublas.so.12: cannot open shared object file` | run `attunellm` from the pip package, which finds the library, or set `LD_LIBRARY_PATH` |
| out of memory at start-up | lower `--max-batch` and `--max-context`, or take a 4-bit version of the model |
| a prompt is too long | raise `--max-context`, or `--max-context auto` |

## Python

```python
from attunellm import LLM, SamplingParams

with LLM("Qwen/Qwen3-4B", max_context=8192, draft_tokens=16) as llm:
    params = SamplingParams(temperature=0.7, max_tokens=200)
    for out in llm.generate(["Write a haiku.", "Name three rivers."], params):
        print(out.outputs[0].text)
    print(llm.chat([{"role": "user", "content": "Hello!"}])[0].outputs[0].text)
```

`LLM` takes `serve`'s options with underscores. It starts the engine beside your program and stops it with it. `max_tokens` is 16 if you do not set it, as in vLLM.
