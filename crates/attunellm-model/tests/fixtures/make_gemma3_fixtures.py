"""Gemma 3 references: a tiny random Gemma3ForCausalLM made and run by
Hugging Face transformers (CPU, float32).

  tiny_gemma3/                 6 layers (5 sliding-window, 1 global), 2 query heads and
                               1 key/value head of 32, a window of 64
  tiny_gemma3_ref.safetensors  every position's logits for three prompts
  tiny_gemma3_ref.json         the prompts, greedy tokens

Every sequence stays within the window, where sliding-window and global
attention agree. Run with any Python that has torch, transformers and
safetensors.
"""

import json
import os

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False)
cfg = Gemma3TextConfig(vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                       num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                       query_pre_attn_scalar=32, sliding_window=64, max_position_embeddings=512,
                       rms_norm_eps=1e-6, hidden_activation="gelu_pytorch_tanh",
                       bos_token_id=2, eos_token_id=1, pad_token_id=0, tie_word_embeddings=True,
                       final_logit_softcapping=None, attn_logit_softcapping=None)
torch.manual_seed(0)
model = Gemma3ForCausalLM(cfg)
for name, p in model.named_parameters():
    if "norm" in name:
        torch.nn.init.normal_(p, mean=0.0, std=0.3)   # stored as offsets from 1
    elif "embed" in name:
        torch.nn.init.normal_(p, mean=0.0, std=0.05)  # scaled by sqrt(64) when looked up
    else:
        torch.nn.init.normal_(p, mean=0.0, std=0.2)
model = model.float().eval()
model.config._attn_implementation = "eager"
model.save_pretrained(os.path.join(HERE, "tiny_gemma3"), safe_serialization=True)

prompts = [[2, 17, 42, 9], [2, 5], [2, 63, 30, 11, 77, 24, 58, 13, 8, 40]]
out, greedy = {}, []
for i, p in enumerate(prompts):
    logits = model(torch.tensor([p])).logits[0]
    out[f"logits_{i}"] = logits.numpy().astype(np.float32)
    ids = list(p)
    for _ in range(12):
        ids.append(int(model(torch.tensor([ids])).logits[0, -1].argmax()))
    greedy.append(ids[len(p):])
save_file(out, os.path.join(HERE, "tiny_gemma3_ref.safetensors"))
with open(os.path.join(HERE, "tiny_gemma3_ref.json"), "w") as f:
    json.dump({"versions": {"torch": torch.__version__, "transformers": transformers.__version__},
               "prompts": prompts, "greedy_12": greedy}, f, indent=1)
print(greedy)
print(json.dumps(json.load(open(os.path.join(HERE, "tiny_gemma3", "config.json"))))[:1500])
