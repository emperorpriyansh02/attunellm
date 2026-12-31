# Weight formats

AttuneLLM finds a model's format by itself. Each matrix stays in the format its file has it in, also when one model mixes several.

## Safetensors

| Format | Made by | Bits |
| --- | --- | --- |
| f32, f16, bf16 | the model's makers | 32, 16 |
| NVFP4 | NVIDIA ModelOpt, llm-compressor | 4 |
| FP8 (E4M3) | Qwen and others, ModelOpt, llm-compressor; a scale per block, per output or per matrix | 8 |
| AWQ | AutoAWQ and others | 4 |
| GPTQ | GPTQModel, AutoGPTQ; not with reordered groups (`desc_act`) | 4, 8 |
| Packed integers | compressed-tensors: with or without zero points | 2 to 8 |
| int8 | compressed-tensors, `int-quantized` | 8 |
| MLX | `mlx_lm`, mode `affine` | 2 to 6, 8 |

Activations stay in 16 bits. A checkpoint made to round them too (NVFP4, FP8, "W4A4") runs with its weights alone rounded, which is closer to the original model.

Not read: MXFP4 and MXFP8, sparse weights, weights under a transform (SpinQuant, QuIP), bitsandbytes, MLX's own `nvfp4` mode.

## GGUF

`Q2_K`, `Q3_K`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `NVFP4`, `F16`, `BF16` and `F32`, in any mix: also the files whose names have `_S`, `_M`, `_L` or `UD-`.

Not read: `IQ1`, `TQ1`, `TQ2`, `Q1_0` and `Q2_0`. A model in several files (`-00001-of-00002`) opens by any of them, if all are in one folder.

## Qwen3.6 27B on a 24 GB GPU

Sizes of the weights on the GPU. The rest of the memory holds the chats.

| Model | Weights |
| --- | --- |
| `unsloth/Qwen3.6-27B-GGUF:IQ4_XS` | 16.1 GB |
| `cyankiwi/Qwen3.6-27B-AWQ-INT4` | 17.0 GB |
| `unsloth/Qwen3.6-27B-GGUF:Q4_K_M` | 17.1 GB |
| `nvidia/Qwen3.6-27B-NVFP4`, `QuantTrio/Qwen3.6-27B-AWQ` | 17.6 GB |
| `unsloth/Qwen3.6-27B-GGUF:UD-Q4_K_XL` | 17.9 GB |
| `unsloth/Qwen3.6-27B-NVFP4` | 19.1 GB |
| `unsloth/Qwen3.6-27B-GGUF:Q5_K_M` | 19.8 GB |

`Q6_K` (22.5 GB), `Qwen/Qwen3.6-27B-FP8` (27.3 GB) and `Q8_0` need a larger GPU. When an embedding table would take more than a quarter of the memory left, it stays in the computer's memory, and the GPU reads the few rows a step needs from there.

## Qwen4 35B on a 24 GB GPU

Beside its 35 billion weights Qwen4-35B-A3B has a table of 20 billion more, embeddings of two- and three-token n-grams. The table stays in the model's file: each token reads sixteen short rows of it, so the file should be on an SSD, and what memory the computer has to spare keeps the rows read lately. Only the rest goes to the GPU:

| Model | On the GPU | Table, on the disk |
| --- | --- | --- |
| `unsloth/Qwen4-35B-A3B-GGUF:UD-Q3_K_XL` | 19.4 GB | 11.5 GB |
| `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` | 20.5 GB | 11.5 GB |
| `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | 23.7 GB | 11.5 GB |
| `Qwen/Qwen4-35B-A3B-FP8` | 39.7 GB | 20.5 GB |

Experts the GPU has no room for wait in the computer's memory, and a step that needs one brings it over. These GGUF models are in two files; the name above downloads both.
