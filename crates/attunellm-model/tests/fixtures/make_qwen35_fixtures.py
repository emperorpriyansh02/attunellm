"""Slice 13 reference: a tiny random Qwen3.5 made and run by Hugging Face
transformers (CPU, float32), saved next to this script.

  tiny_qwen35/                Qwen3_5ForConditionalGeneration: a tiny vision
                              tower (which the engine skips) and a text model
                              of 3 Gated DeltaNet layers and 1 gated attention
                              layer (partial rotary over a quarter of the head)
  tiny_qwen35_ref.safetensors logits for every position of a fixed input
  tiny_qwen35_ref.json        the input, 16 greedy tokens, versions

Run with any Python that has torch, transformers and safetensors:
    python make_qwen35_fixtures.py
"""

import json
import os

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False)
versions = {"torch": torch.__version__, "transformers": transformers.__version__}

text = dict(
    vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=64,
    rms_norm_eps=1e-6, hidden_act="silu", bos_token_id=1, eos_token_id=2,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
    linear_num_key_heads=2, linear_num_value_heads=4,
    rope_parameters={"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [2, 1, 1], "mrope_interleaved": True},
)
vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
              patch_size=16, num_position_embeddings=16)
cfg = Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=True)

torch.manual_seed(0)
model = Qwen3_5ForConditionalGeneration(cfg)
for pname, param in model.named_parameters():
    if pname.endswith("linear_attn.norm.weight"):
        torch.nn.init.normal_(param, mean=1.0, std=0.1)  # a plain RMSNorm weight
    elif "norm" in pname:
        torch.nn.init.normal_(param, mean=0.0, std=0.1)  # zero-centred: scales by 1 + w
    elif pname.endswith("A_log"):
        torch.nn.init.normal_(param, mean=0.0, std=0.5)
    else:
        torch.nn.init.normal_(param, mean=0.0, std=0.3)
model = model.float().eval()
model.config._attn_implementation = "eager"
model.config.text_config._attn_implementation = "eager"
out = os.path.join(HERE, "tiny_qwen35")
model.save_pretrained(out, safe_serialization=True)

ids = torch.tensor([[1, 5, 17, 42, 9, 63, 3, 30, 11, 77, 24, 58]])
logits = model(input_ids=ids).logits[0].numpy().astype(np.float32)  # [12, 96]
gen = model.generate(input_ids=ids, max_new_tokens=16, do_sample=False, num_beams=1,
                     eos_token_id=None, pad_token_id=0)[0, ids.shape[1]:].tolist()
save_file({"logits": logits}, os.path.join(HERE, "tiny_qwen35_ref.safetensors"))
with open(os.path.join(HERE, "tiny_qwen35_ref.json"), "w") as f:
    json.dump({"versions": versions, "input_ids": ids[0].tolist(), "greedy_16": gen}, f, indent=1)
names = sorted(n for n, _ in model.named_parameters())
print("greedy:", gen)
print("text tensors:", [n for n in names if "visual" not in n and ("layers.0." in n or "layers.3." in n or "layers" not in n)])
