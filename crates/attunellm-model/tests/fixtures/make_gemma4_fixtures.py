"""Gemma 4 references: tiny random models made and run by Hugging Face
transformers (CPU, float32, eager attention), with prompts longer than the
sliding window.

  tiny_gemma4/       Gemma4ForConditionalGeneration's language model (the
                     layout of gemma-4-E2B/E4B, under model.language_model.,
                     beside tiny vision and audio towers): 6 layers (two
                     sliding, one full, twice), heads of 32 on the sliding
                     layers and 64 on the full ones, the last 3 layers
                     reusing the keys and values of layers 1 and 2 with
                     double-wide feed-forwards, per-layer inputs of 16,
                     random layer scalars, proportional rotary on the full
                     layers, a window of 8 and final soft-capping at 3
  tiny_gemma4_ref.safetensors / .json   every position's logits for three
                     prompts, and 12 greedy tokens each

    python make_gemma4_fixtures.py   (torch, transformers 5, safetensors)
"""
import json, os, shutil
import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import Gemma4Config, Gemma4ForConditionalGeneration

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False)
V = 96
text = dict(vocab_size=V, hidden_size=64, intermediate_size=96, num_hidden_layers=6, num_attention_heads=2,
            num_key_value_heads=1, head_dim=32, global_head_dim=64, max_position_embeddings=512, rms_norm_eps=1e-6,
            hidden_activation="gelu_pytorch_tanh", sliding_window=8,
            layer_types=["sliding_attention", "sliding_attention", "full_attention"] * 2,
            num_kv_shared_layers=3, hidden_size_per_layer_input=16, vocab_size_per_layer_input=V,
            use_double_wide_mlp=True, attention_k_eq_v=False, final_logit_softcapping=3.0,
            bos_token_id=2, eos_token_id=1, pad_token_id=0, tie_word_embeddings=True)
config = Gemma4Config(text_config=text,
                      vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=2, head_dim=16,
                                         position_embedding_size=64, patch_size=4),
                      audio_config=None, tie_word_embeddings=True)
model = Gemma4ForConditionalGeneration(config)
torch.manual_seed(0)
for name, p in model.named_parameters():
    if "norm" in name:
        torch.nn.init.normal_(p, mean=1.0, std=0.3)   # Gemma 4 scales by w, not 1 + w
    elif "embed" in name:
        torch.nn.init.normal_(p, mean=0.0, std=0.05)
    else:
        torch.nn.init.normal_(p, mean=0.0, std=0.2)
for i, layer in enumerate(model.model.language_model.layers):
    layer.layer_scalar.fill_(0.6 + 0.15 * i)
model = model.float().eval()
model.config._attn_implementation = "eager"
model.config.text_config._attn_implementation = "eager"
folder = os.path.join(HERE, "tiny_gemma4")
if os.path.exists(folder):
    shutil.rmtree(folder)
model.save_pretrained(folder)

prompts = [[2, 17, 42, 9], [2] + [(7 * i + 3) % 90 + 3 for i in range(23)],
           [2, 63, 30, 11, 77, 24, 58, 13, 8, 40, 5, 66]]
out, greedy = {}, []
for i, p in enumerate(prompts):
    logits = model(input_ids=torch.tensor([p])).logits[0]
    out[f"logits_{i}"] = np.ascontiguousarray(logits.numpy(), dtype=np.float32)
    ids = list(p)
    for _ in range(12):
        ids.append(int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax()))
    greedy.append(ids[len(p):])
# The same with the KV cache, one token at a time (as a server runs it).
cached = []
for p in prompts:
    o = model(input_ids=torch.tensor([p]), use_cache=True)
    cache, ids = o.past_key_values, []
    nxt = int(o.logits[0, -1].argmax())
    for _ in range(12):
        ids.append(nxt)
        o = model(input_ids=torch.tensor([[nxt]]), past_key_values=cache, use_cache=True)
        cache, nxt = o.past_key_values, int(o.logits[0, -1].argmax())
    cached.append(ids)
assert cached == greedy, (cached, greedy)
save_file(out, os.path.join(HERE, "tiny_gemma4_ref.safetensors"))
json.dump({"versions": {"torch": torch.__version__, "transformers": transformers.__version__},
           "prompts": prompts, "greedy_12": greedy}, open(os.path.join(HERE, "tiny_gemma4_ref.json"), "w"), indent=1)
print(greedy)
from safetensors import safe_open
with safe_open(os.path.join(folder, "model.safetensors"), "np") as fh:
    keys = sorted(fh.keys())
    print(len(keys), [k for k in keys if "language_model" in k and ("layers.3." in k or "layers." not in k)])
    print({k: fh.get_tensor(k).shape for k in keys if "layers.5." in k and "language" in k})
print(json.dumps(json.load(open(os.path.join(folder, "config.json")))["text_config"])[:1500])
