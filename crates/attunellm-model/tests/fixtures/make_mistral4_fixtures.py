"""Mistral 4 references: a tiny random model made and run by Hugging Face
transformers (CPU, float32).

  tiny_mistral4/       Mistral4ForCausalLM: latent attention (4 heads that read
                       one latent of 48 values, 16 turned by rotary and 16 not,
                       values of 24, queries of 32), a dense first layer, then
                       two of 8 experts of which a token takes 2, and one more
                       every token goes to. YaRN and Llama 4's scale of the
                       queries both act within the prompts
  tiny_mistral4_fp8/   the same in the 8 bits Mistral publishes: E4M3 with one
                       scale a matrix, the experts stacked
  tiny_mistral4_ref.safetensors / .json   logits, prompts, greedy tokens

Run with any Python that has torch, transformers 5 and safetensors.
"""

import json
import pathlib
import shutil

import numpy as np
import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers import Mistral4Config, Mistral4ForCausalLM

HERE = pathlib.Path(__file__).resolve().parent
torch.set_grad_enabled(False)
VOCAB = 96

config = Mistral4Config(
    vocab_size=VOCAB, hidden_size=64, intermediate_size=128, moe_intermediate_size=32, num_hidden_layers=3,
    num_attention_heads=4, num_key_value_heads=4, n_shared_experts=1, n_routed_experts=8, num_experts_per_tok=2,
    kv_lora_rank=48, q_lora_rank=32, qk_rope_head_dim=16, v_head_dim=24, qk_nope_head_dim=16, n_group=1,
    topk_group=1, first_k_dense_replace=1, norm_topk_prob=True, routed_scaling_factor=1.0, rope_interleave=True,
    max_position_embeddings=512, rms_norm_eps=1e-5, tie_word_embeddings=False, bos_token_id=1, eos_token_id=2,
    rope_parameters={"rope_type": "yarn", "type": "yarn", "rope_theta": 10000.0, "factor": 4.0, "beta_fast": 32.0,
                     "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0, "original_max_position_embeddings": 8,
                     "llama_4_scaling_beta": 0.1})
torch.manual_seed(4)
model = Mistral4ForCausalLM(config)
for name, p in model.named_parameters():
    norm = "norm" in name
    torch.nn.init.normal_(p, mean=float(norm), std=0.2 if norm else 0.5 if "embed" in name else 0.15)
model = model.float().eval()
model.config._attn_implementation = "eager"

plain, eight = HERE / "tiny_mistral4", HERE / "tiny_mistral4_fp8"
for folder in (plain, eight):
    shutil.rmtree(folder, ignore_errors=True)
model.save_pretrained(plain)
eight.mkdir()

stored, values = {}, {}
for name, w in load_file(plain / "model.safetensors").items():
    values[name] = w
    if not any(part in name for part in ("_proj", "proj_with_mqa")):
        stored[name] = w.to(torch.bfloat16)
        values[name] = stored[name].float()
        continue
    over = tuple(range(1, w.ndim)) if ".experts." in name else tuple(range(w.ndim))
    scale = (w.abs().amax(over, keepdim=w.ndim == 3) / 448).to(torch.bfloat16)
    codes = (w / scale.float()).to(torch.float8_e4m3fn)
    stored[name], stored[name + "_scale_inv"] = codes, scale
    aside = name + "_activation_scale" if w.ndim == 3 else name.removesuffix("weight") + "activation_scale"
    stored[aside] = torch.full((w.shape[0],) if w.ndim == 3 else (), 0.02, dtype=torch.bfloat16)
    values[name] = codes.float() * scale.float()
save_file(stored, eight / "model.safetensors", metadata={"format": "pt"})
said = json.loads((plain / "config.json").read_text())
said["quantization_config"] = {"activation_scheme": "static", "dequantize": False, "quant_method": "fp8",
                               "weight_block_size": None, "modules_to_not_convert": ["lm_head"]}
(eight / "config.json").write_text(json.dumps(said, indent=2))

rng = np.random.default_rng(5)
prompts = [[1, 17, 42, 9], [1] + rng.integers(3, VOCAB, 12).tolist(), [1] + rng.integers(3, VOCAB, 40).tolist()]
out, meta = {}, {"versions": {"torch": torch.__version__, "transformers": transformers.__version__}}


def run(key):
    greedy = []
    for i, p in enumerate(prompts):
        out[f"{key}_logits_{i}"] = model(input_ids=torch.tensor([p])).logits[0].contiguous().clone()
        ids = list(p)
        for _ in range(12):
            ids.append(int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax()))
        greedy.append(ids[len(p):])
    meta[key] = {"prompts": prompts, "greedy_12": greedy}


run("mistral4")
missing, unexpected = model.load_state_dict({k: v for k, v in values.items()}, strict=False)
if missing or unexpected:  # the file names the experts as the module does
    raise SystemExit((missing, unexpected))
run("mistral4_fp8")
save_file(out, HERE / "tiny_mistral4_ref.safetensors")
(HERE / "tiny_mistral4_ref.json").write_text(json.dumps(meta, indent=1))
print({k: v["greedy_12"] for k, v in meta.items() if k != "versions"})
print({k: tuple(v.shape) for k, v in stored.items() if "layers.1." in k})
