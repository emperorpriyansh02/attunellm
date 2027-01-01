"""RecurrentGemma references: a tiny random one made and run by Hugging Face
transformers (CPU, float32, eager attention).

  tiny_recurrentgemma/   6 layers: two with RG-LRUs (a causal convolution of 4
                         taps, gates in 2 blocks), then one of attention within
                         a window of 8, twice
  tiny_recurrentgemma_ref.safetensors / .json   every position's logits for
                         three prompts, and 12 greedy tokens each

    python make_recurrentgemma_fixtures.py   (torch, transformers 5)
"""

import json
import pathlib
import shutil

import torch
import transformers
from safetensors.torch import save_file

HERE = pathlib.Path(__file__).parent
torch.set_grad_enabled(False)
config = transformers.RecurrentGemmaConfig(
    vocab_size=96, hidden_size=48, lru_width=48, intermediate_size=128, num_hidden_layers=6, num_attention_heads=2,
    num_key_value_heads=1, head_dim=16, sliding_window=8, attention_window_size=8, conv1d_width=4,
    logits_soft_cap=3.0, block_types=["recurrent", "recurrent", "attention"], bos_token_id=2, eos_token_id=1,
    pad_token_id=0, attn_implementation="eager")
model = transformers.RecurrentGemmaForCausalLM(config)
torch.manual_seed(2)
for name, p in model.named_parameters():
    if "norm" in name:
        torch.nn.init.normal_(p, std=0.3)  # scales by 1 + w
    elif name.endswith("recurrent_param"):
        torch.nn.init.uniform_(p, -6.0, -1.0)  # slow and fast channels
    else:
        torch.nn.init.normal_(p, std=0.02 if "embed" in name else 0.3)
model = model.float().eval()
out = HERE / "tiny_recurrentgemma"
shutil.rmtree(out, ignore_errors=True)
model.save_pretrained(out)
(out / "generation_config.json").unlink(missing_ok=True)

prompts = [[2, 17, 42, 9], [2] + [(7 * i + 3) % 90 + 3 for i in range(23)], [2, 63, 30, 11, 77, 24, 58, 13, 92, 40, 5, 95]]
made, greedy = {}, []
for i, prompt in enumerate(prompts):
    def logits(ids):
        # Without a cache: the whole text every time.
        return model(input_ids=torch.tensor([ids]), use_cache=False).logits[0]
    made[f"logits_{i}"] = logits(prompt).contiguous()
    ids = list(prompt)
    for _ in range(12):
        ids.append(int(logits(ids)[-1].argmax()))
    greedy.append(ids[len(prompt):])
save_file(made, HERE / "tiny_recurrentgemma_ref.safetensors")
(HERE / "tiny_recurrentgemma_ref.json").write_text(json.dumps(
    {"versions": {m.__name__: m.__version__ for m in (torch, transformers)}, "prompts": prompts, "greedy_12": greedy},
    indent=1))
print(greedy, {k: tuple(v.shape) for k, v in model.state_dict().items() if "layers.0" in k or "layers.2" in k or "layers" not in k})
