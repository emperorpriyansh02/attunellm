"""Gemma 3n references: a tiny random Gemma3nForCausalLM made and run by
Hugging Face transformers (CPU, float32, eager attention).

  tiny_gemma3n/      6 layers (window 8; layer 3 and 6 global), the last 2
                     reusing earlier keys and values; AltUp over 4 streams;
                     LAuReL of rank 8; activation sparsity 0.95 in the first
                     3 layers; per-layer feed-forward widths; per-layer
                     inputs of 16 over a token table of 90 rows (ids past it
                     read row 0); final soft-capping at 3
  tiny_gemma3n_ref.safetensors / .json   every position's logits for three
                     prompts, and 12 greedy tokens each

    python make_gemma3n_fixtures.py   (torch, transformers 5, safetensors)
"""
import json, os, shutil
import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import Gemma3nForCausalLM, Gemma3nTextConfig

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False)
V = 96
cfg = Gemma3nTextConfig(vocab_size=V, vocab_size_per_layer_input=90, hidden_size=64, num_hidden_layers=6,
                        intermediate_size=[96, 96, 128, 128, 96, 64], num_attention_heads=2, num_key_value_heads=1,
                        head_dim=32, hidden_size_per_layer_input=16, laurel_rank=8,
                        activation_sparsity_pattern=[0.95, 0.95, 0.95, 0.0, 0.0, 0.0],
                        layer_types=["sliding_attention", "sliding_attention", "full_attention"] * 2,
                        num_kv_shared_layers=2, sliding_window=8, max_position_embeddings=512,
                        final_logit_softcapping=3.0, rms_norm_eps=1e-6, altup_num_inputs=4,
                        bos_token_id=2, eos_token_id=1, pad_token_id=0, tie_word_embeddings=True)
model = Gemma3nForCausalLM(cfg)
torch.manual_seed(0)
for name, p in model.named_parameters():
    if "norm" in name:
        torch.nn.init.normal_(p, mean=1.0, std=0.3)   # Gemma 3n scales by w, not 1 + w
    elif "embed" in name:
        torch.nn.init.normal_(p, mean=0.0, std=0.05)
    elif "correct_output_scale" in name:
        torch.nn.init.normal_(p, mean=0.5, std=0.3)
    elif "coefs" in name or "modality_router" in name:
        torch.nn.init.normal_(p, mean=0.0, std=0.5)
    else:
        torch.nn.init.normal_(p, mean=0.0, std=0.2)
model = model.float().eval()
model.config._attn_implementation = "eager"
folder = os.path.join(HERE, "tiny_gemma3n")
if os.path.exists(folder):
    shutil.rmtree(folder)
model.save_pretrained(folder)

prompts = [[2, 17, 42, 9], [2] + [(7 * i + 3) % 90 + 3 for i in range(23)],
           [2, 63, 30, 11, 77, 24, 58, 13, 92, 40, 5, 95]]   # 92 and 95: past the per-layer table
out, greedy = {}, []
for i, p in enumerate(prompts):
    logits = model(input_ids=torch.tensor([p])).logits[0]
    out[f"logits_{i}"] = np.ascontiguousarray(logits.numpy(), dtype=np.float32)
    ids = list(p)
    for _ in range(12):
        ids.append(int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax()))
    greedy.append(ids[len(p):])
save_file(out, os.path.join(HERE, "tiny_gemma3n_ref.safetensors"))
json.dump({"versions": {"torch": torch.__version__, "transformers": transformers.__version__},
           "prompts": prompts, "greedy_12": greedy}, open(os.path.join(HERE, "tiny_gemma3n_ref.json"), "w"), indent=1)
print(greedy)
from safetensors import safe_open
with safe_open(os.path.join(folder, "model.safetensors"), "np") as fh:
    keys = sorted(fh.keys())
    print(len(keys))
    print({k: fh.get_tensor(k).shape for k in keys if "layers." not in k})
    print({k: fh.get_tensor(k).shape for k in keys if "layers.5." in k})
print(json.dumps(json.load(open(os.path.join(folder, "config.json")))))
