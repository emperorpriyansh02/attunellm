"""Slice 19 references: tiny random mixture-of-experts models made and run by
Hugging Face transformers (CPU, float32), saved next to this script.

  tiny_qwen3_moe/    8 experts, 3 a token; layer 1 dense (`mlp_only_layers`);
                     the kept probabilities as they are (`norm_topk_prob` off)
  tiny_qwen2_moe/    6 experts, 2 a token, and a gated shared expert
  tiny_qwen35_moe/   Gated DeltaNet and gated attention layers, 8 experts, 2 a
                     token, normalized, and a shared expert; its experts
                     stacked in one tensor a kind, as Qwen3.5's files are
  tiny_mixtral/      4 experts, 2 a token, normalized; Mixtral's tensor names
  tiny_gemma4_moe/   Gemma 4 26B-A4B's layer: 8 experts, 3 a token, beside a
                     dense feed-forward, with their own norms and scales;
                     fewer key heads in the full-attention layers, whose
                     values are their keys; a window of 8
  tiny_moe_ref.safetensors  {name}_logits_{i}: every position's logits
  tiny_moe_ref.json         the prompts, 12 greedy tokens each, versions

Heads of 32 values or more where keys are normed: the GPU's kernels norm no
smaller ones.

    python make_moe_fixtures.py        (torch, transformers, safetensors)
"""

import json
import os

import numpy as np
import torch
import transformers
from safetensors.numpy import load_file, save_file
from transformers import (
    Gemma4ForCausalLM, Gemma4TextConfig,
    MixtralConfig, MixtralForCausalLM, Qwen2MoeConfig, Qwen2MoeForCausalLM, Qwen3_5MoeForCausalLM,
    Qwen3_5MoeTextConfig, Qwen3MoeConfig, Qwen3MoeForCausalLM,
)

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False)
common = dict(vocab_size=96, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
              max_position_embeddings=64, rms_norm_eps=1e-6, hidden_act="silu", bos_token_id=1,
              eos_token_id=2, tie_word_embeddings=False)
models = {
    "qwen3_moe": (Qwen3MoeForCausalLM, Qwen3MoeConfig(
        **common, num_hidden_layers=3, intermediate_size=128, moe_intermediate_size=32, head_dim=32,
        num_experts=8, num_experts_per_tok=3, norm_topk_prob=False, mlp_only_layers=[1])),
    "qwen2_moe": (Qwen2MoeForCausalLM, Qwen2MoeConfig(
        **common, num_hidden_layers=2, intermediate_size=128, moe_intermediate_size=32,
        shared_expert_intermediate_size=96, num_experts=6, num_experts_per_tok=2)),
    "qwen35_moe": (Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig(
        **common, num_hidden_layers=4, moe_intermediate_size=32, shared_expert_intermediate_size=64,
        head_dim=32, num_experts=8, num_experts_per_tok=2,
        layer_types=["linear_attention"] * 3 + ["full_attention"], linear_conv_kernel_dim=4,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True})),
    "mixtral": (MixtralForCausalLM, MixtralConfig(
        **common, num_hidden_layers=2, intermediate_size=64, num_local_experts=4, num_experts_per_tok=2,
        sliding_window=None)),
    "gemma4_moe": (Gemma4ForCausalLM, Gemma4TextConfig(
        **{**common, "tie_word_embeddings": True, "hidden_act": None}, num_hidden_layers=4, intermediate_size=96,
        head_dim=32, global_head_dim=64, num_global_key_value_heads=1, attention_k_eq_v=True,
        hidden_activation="gelu_pytorch_tanh", sliding_window=8, layer_types=["sliding_attention", "full_attention"] * 2,
        num_kv_shared_layers=0, hidden_size_per_layer_input=0, vocab_size_per_layer_input=96, enable_moe_block=True,
        moe_intermediate_size=32, num_experts=8, top_k_experts=3, final_logit_softcapping=30.0,
        use_bidirectional_attention="vision")),
}
prompts = [[1, 5, 17, 42, 9, 63, 3, 30, 11, 77, 24, 58], [1, 90, 4, 4, 61], [1, 33]]
ref, tensors = {"versions": {"torch": torch.__version__, "transformers": transformers.__version__}}, {}
for name, (cls, cfg) in models.items():
    torch.manual_seed(0)
    cfg._attn_implementation = "eager"
    model = cls(cfg)
    zero_centred = name == "qwen35_moe"
    for pname, p in model.named_parameters():
        if "norm" in pname:
            plain = not zero_centred or pname.endswith("linear_attn.norm.weight")
            torch.nn.init.normal_(p, mean=1.0 if plain else 0.0, std=0.1)
        elif pname.endswith("scale"):
            torch.nn.init.normal_(p, mean=1.0, std=0.3)
        else:
            torch.nn.init.normal_(p, mean=0.0, std=0.5 if pname.endswith("A_log") else 0.3)
    if name == "gemma4_moe":
        for i, layer in enumerate(model.model.layers):
            layer.layer_scalar.fill_(0.6 + 0.15 * i)
    model = model.float().eval()
    out = os.path.join(HERE, f"tiny_{name}")
    model.save_pretrained(out)
    if name == "qwen35_moe":
        path = os.path.join(out, "model.safetensors")
        w = load_file(path)
        for l in range(cfg.num_hidden_layers):
            at = f"model.layers.{l}.mlp.experts"
            take = lambda kind: [w.pop(f"{at}.{e}.{kind}_proj.weight") for e in range(cfg.num_experts)]
            w[f"{at}.gate_up_proj"] = np.stack([np.concatenate(p) for p in zip(take("gate"), take("up"))])
            w[f"{at}.down_proj"] = np.stack(take("down"))
        save_file(w, path)
    gen = os.path.join(out, "generation_config.json")
    if os.path.exists(gen):
        os.remove(gen)
    ref[name] = {"prompts": prompts, "greedy_12": []}
    for i, prompt in enumerate(prompts):
        ids = torch.tensor([prompt])
        tensors[f"{name}_logits_{i}"] = model(input_ids=ids).logits[0].numpy().astype(np.float32)
        ref[name]["greedy_12"].append(model.generate(
            input_ids=ids, max_new_tokens=12, do_sample=False, num_beams=1, eos_token_id=None,
            pad_token_id=0)[0, len(prompt):].tolist())
    print(name, [k for k in load_file(os.path.join(out, "model.safetensors")) if "layers.0." in k and "attn" not in k][:12])
save_file(tensors, os.path.join(HERE, "tiny_moe_ref.safetensors"))
with open(os.path.join(HERE, "tiny_moe_ref.json"), "w") as f:
    json.dump(ref, f, indent=1)
