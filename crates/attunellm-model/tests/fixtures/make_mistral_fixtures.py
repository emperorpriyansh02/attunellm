"""Mistral references: tiny random models made and run by Hugging Face
transformers (CPU, float32).

  tiny_mistral/      MistralForCausalLM: 3 layers, 4 query heads and 2
                     key/value heads of 16, a sliding window of 16 on every
                     layer (Mistral 7B v0.1's layout)
  tiny_ministral3/   Mistral 3 (image and text): a tiny Pixtral tower
                     beside a ministral3 text model with YaRN RoPE (factor 4,
                     original length 8) and Llama 4's query scale (beta 0.1),
                     so both act within these prompts (the scale from
                     position 8, YaRN's interpolation on its slow pairs)
  tiny_mistral_ref.safetensors   every position's logits for each prompt
  tiny_mistral_ref.json          the prompts, greedy tokens

The third Mistral prompt (40 tokens, then 12 more) runs well past the
window. Run with any Python that has torch, transformers 5 and safetensors.
"""

import json
import os
import shutil

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import (AutoModelForImageTextToText, Ministral3Config, Mistral3Config, MistralConfig,
                          MistralForCausalLM, PixtralVisionConfig)

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False)
VOCAB = 96


def init(model, seed):
    torch.manual_seed(seed)
    for name, p in model.named_parameters():
        if "norm" in name:
            torch.nn.init.normal_(p, mean=1.0, std=0.2)
        elif "embed" in name:
            torch.nn.init.normal_(p, mean=0.0, std=0.5)
        else:
            torch.nn.init.normal_(p, mean=0.0, std=0.15)
    model = model.float().eval()
    model.config._attn_implementation = "eager"
    return model


def save(model, name):
    folder = os.path.join(HERE, name)
    if os.path.exists(folder):
        shutil.rmtree(folder)
    model.save_pretrained(folder, safe_serialization=True)


mistral = init(MistralForCausalLM(MistralConfig(
    vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, sliding_window=16, max_position_embeddings=256, rms_norm_eps=1e-5,
    rope_theta=10000.0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False)), 1)
save(mistral, "tiny_mistral")

text = Ministral3Config(
    vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, max_position_embeddings=512, rms_norm_eps=1e-5,
    sliding_window=None, tie_word_embeddings=True, bos_token_id=1, eos_token_id=2,
    rope_parameters={"rope_type": "yarn", "type": "yarn", "rope_theta": 10000.0, "factor": 4.0,
                     "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0,
                     "original_max_position_embeddings": 8, "llama_4_scaling_beta": 0.1})
vision = PixtralVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                             head_dim=8, image_size=32, patch_size=16, num_channels=3)
ministral3 = init(AutoModelForImageTextToText.from_config(Mistral3Config(
    vision_config=vision, text_config=text, image_token_index=10, spatial_merge_size=2,
    projector_hidden_act="gelu", multimodal_projector_bias=False, tie_word_embeddings=True)), 2)
save(ministral3, "tiny_ministral3")

rng = np.random.default_rng(3)
prompts = {
    "mistral": [[1, 17, 42, 9], [1, 5], [1] + rng.integers(3, VOCAB, 40).tolist()],
    "ministral3": [[1, 17, 42, 9], [1] + rng.integers(3, VOCAB, 12).tolist(), [1] + rng.integers(3, VOCAB, 40).tolist()],
}
out, meta = {}, {"versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
for name, model in [("mistral", mistral), ("ministral3", ministral3)]:
    greedy = []
    for i, p in enumerate(prompts[name]):
        logits = model(input_ids=torch.tensor([p])).logits[0]
        out[f"{name}_logits_{i}"] = logits.numpy().astype(np.float32)
        ids = list(p)
        for _ in range(12):
            ids.append(int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax()))
        greedy.append(ids[len(p):])
    meta[name] = {"prompts": prompts[name], "greedy_12": greedy}
save_file(out, os.path.join(HERE, "tiny_mistral_ref.safetensors"))
with open(os.path.join(HERE, "tiny_mistral_ref.json"), "w") as f:
    json.dump(meta, f, indent=1)
print({k: v["greedy_12"] for k, v in meta.items() if k != "versions"})
from safetensors import safe_open
with safe_open(os.path.join(HERE, "tiny_ministral3", "model.safetensors"), "np") as fh:
    print(sorted(k for k in fh.keys() if "layers.1" not in k and "layers.2" not in k and "vision" not in k))
print(json.load(open(os.path.join(HERE, "tiny_ministral3", "config.json")))["text_config"]["rope_parameters"])
