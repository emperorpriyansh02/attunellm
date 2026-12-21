"""Slice 12 references: tiny random Qwen2 and Qwen3 models made and run by
Hugging Face transformers (CPU, float32), saved next to this script.

  tiny_qwen2/                     Qwen2ForCausalLM: biases on q, k and v; an
                                  untied output layer
  tiny_qwen3/                     Qwen3ForCausalLM: QK-norm, no biases, and a
                                  head size (64) set apart from hidden / heads
  tiny_<name>_ref.safetensors     logits for every position of a fixed input
  tiny_<name>_ref.json            the input, 16 greedy tokens, versions

Run with any Python that has torch, transformers and safetensors:
    python make_qwen_fixtures.py
"""

import json
import os

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False)
versions = {"torch": torch.__version__, "transformers": transformers.__version__}

COMMON = dict(vocab_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
              max_position_embeddings=64, rms_norm_eps=1e-6, hidden_act="silu",
              bos_token_id=1, eos_token_id=2)

MODELS = {
    "qwen2": (Qwen2ForCausalLM, Qwen2Config(hidden_size=64, intermediate_size=128,
                                            rope_theta=1_000_000.0, tie_word_embeddings=False,
                                            use_sliding_window=False, **COMMON)),
    "qwen3": (Qwen3ForCausalLM, Qwen3Config(hidden_size=64, intermediate_size=128, head_dim=64,
                                            rope_theta=1_000_000.0, tie_word_embeddings=True,
                                            attention_bias=False, use_sliding_window=False,
                                            **COMMON)),
}

for name, (cls, cfg) in MODELS.items():
    torch.manual_seed(0)
    model = cls(cfg)
    for pname, param in model.named_parameters():
        if "norm" in pname:
            torch.nn.init.normal_(param, mean=1.0, std=0.1)
        else:
            torch.nn.init.normal_(param, mean=0.0, std=0.3)
    model = model.float().eval()
    model.config._attn_implementation = "eager"
    model.save_pretrained(os.path.join(HERE, f"tiny_{name}"), safe_serialization=True)

    ids = torch.tensor([[1, 5, 17, 42, 9, 63, 3, 30]])
    logits = model(ids).logits[0].numpy().astype(np.float32)  # [8, 96]
    gen = model.generate(ids, max_new_tokens=16, do_sample=False, num_beams=1,
                         eos_token_id=None, pad_token_id=0)[0, ids.shape[1]:].tolist()
    save_file({"logits": logits}, os.path.join(HERE, f"tiny_{name}_ref.safetensors"))
    with open(os.path.join(HERE, f"tiny_{name}_ref.json"), "w") as f:
        json.dump({"versions": versions, "input_ids": ids[0].tolist(), "greedy_16": gen}, f, indent=1)
    names = sorted(n for n, _ in model.named_parameters())
    print(name, "greedy:", gen)
    print(name, "tensors:", [n for n in names if "layers.0." in n or "layers" not in n])
