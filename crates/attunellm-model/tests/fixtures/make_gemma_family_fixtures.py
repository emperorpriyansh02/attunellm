"""Gemma 1, 2 and 3 references: tiny random models made and run by Hugging
Face transformers (CPU, float32, eager attention), with prompts longer than
their sliding windows.

  tiny_gemma/          Gemma 1: one KV head, GeGLU from the legacy
                       hidden_act "gelu"
  tiny_gemma2/         Gemma 2: every other layer slides (window 8),
                       attention scores soft-capped at 2 and logits at 3 (so
                       that the caps bite), query_pre_attn_scalar 20 on heads
                       of 32
  tiny_vaultgemma/     VaultGemma: Gemma 2's caps and windows with two norms a
                       layer
  tiny_gemma3_long/    Gemma 3: a window of 8, five of six layers slide
  tiny_gemma3_scaled/  Gemma 3 with linear RoPE scaling (factor 8) in its
                       global layers, as gemma-3-4b and up; its config.json
                       rewritten as transformers 4 wrote them (rope_scaling,
                       rope_local_base_freq, no tie_word_embeddings: unsloth's)
  tiny_gemma3_vlm/     Gemma3ForConditionalGeneration (the layout of
                       gemma-3-4b): its language model beside a tiny vision
                       tower, under model.language_model.
  tiny_gemma_family_ref.safetensors   every position's logits, per model
                                      and prompt
  tiny_gemma_family_ref.json          the prompts and 12 greedy tokens each

    python make_gemma_family_fixtures.py   (torch, transformers 5, safetensors)
"""
import json, os, shutil
import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import (Gemma2Config, Gemma2ForCausalLM, Gemma3Config, Gemma3ForCausalLM,
                          Gemma3ForConditionalGeneration, Gemma3TextConfig, GemmaConfig,
                          GemmaForCausalLM, SiglipVisionConfig, VaultGemmaConfig, VaultGemmaForCausalLM)

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False)
V = 96
common = dict(vocab_size=V, hidden_size=64, intermediate_size=128, num_attention_heads=2, head_dim=32,
              max_position_embeddings=512, rms_norm_eps=1e-6, bos_token_id=2, eos_token_id=1,
              pad_token_id=0, tie_word_embeddings=True)

def init(model, seed):
    torch.manual_seed(seed)
    for name, p in model.named_parameters():
        if "norm" in name:
            torch.nn.init.normal_(p, mean=0.0, std=0.3)
        elif "embed" in name:
            torch.nn.init.normal_(p, mean=0.0, std=0.05)
        else:
            torch.nn.init.normal_(p, mean=0.0, std=0.2)
    return model.float().eval()

models = {
    "tiny_gemma": init(GemmaForCausalLM(GemmaConfig(**common, num_hidden_layers=3, num_key_value_heads=1,
                                                    hidden_act="gelu")), 1),
    "tiny_gemma2": init(Gemma2ForCausalLM(Gemma2Config(**common, num_hidden_layers=4, num_key_value_heads=1,
                                                       hidden_activation="gelu_pytorch_tanh",
                                                       query_pre_attn_scalar=20, sliding_window=8,
                                                       attn_logit_softcapping=2.0,
                                                       final_logit_softcapping=3.0)), 2),
    "tiny_gemma3_long": init(Gemma3ForCausalLM(Gemma3TextConfig(**common, num_hidden_layers=6,
                                                                num_key_value_heads=1,
                                                                query_pre_attn_scalar=32, sliding_window=8,
                                                                hidden_activation="gelu_pytorch_tanh",
                                                                final_logit_softcapping=None,
                                                                attn_logit_softcapping=None)), 3),
    "tiny_gemma3_scaled": init(Gemma3ForCausalLM(Gemma3TextConfig(
        **common, num_hidden_layers=6, num_key_value_heads=1, query_pre_attn_scalar=32, sliding_window=8,
        hidden_activation="gelu_pytorch_tanh", final_logit_softcapping=None, attn_logit_softcapping=None,
        rope_parameters={"full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1_000_000.0},
                         "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0}})), 5),
}
models["tiny_vaultgemma"] = init(VaultGemmaForCausalLM(VaultGemmaConfig(
    **common, num_hidden_layers=4, num_key_value_heads=2, hidden_activation="gelu_pytorch_tanh",
    query_pre_attn_scalar=20, sliding_window=8, attn_logit_softcapping=2.0, final_logit_softcapping=3.0)), 6)
text = Gemma3TextConfig(**common, num_hidden_layers=2, num_key_value_heads=1, query_pre_attn_scalar=32,
                        sliding_window=8, hidden_activation="gelu_pytorch_tanh",
                        final_logit_softcapping=None, attn_logit_softcapping=None)
vision = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                            image_size=28, patch_size=14)
vlm = Gemma3ForConditionalGeneration(Gemma3Config(text_config=text.to_dict(), vision_config=vision.to_dict(),
                                                  mm_tokens_per_image=4, image_token_index=95,
                                                  boi_token_index=93, eoi_token_index=94))
models["tiny_gemma3_vlm"] = init(vlm, 4)
for m in models.values():
    m.config._attn_implementation = "eager"
    if hasattr(m.config, "text_config"):
        m.config.text_config._attn_implementation = "eager"

# Prompts past the windows of 8 (and one inside).
prompts = [[2, 17, 42, 9], [2] + [(7 * i + 3) % 90 + 3 for i in range(23)], [2, 63, 30, 11, 77, 24, 58, 13, 8, 40, 5, 66]]
out, meta = {}, {"versions": {"torch": torch.__version__, "transformers": transformers.__version__}, "prompts": prompts}
for name, model in models.items():
    folder = os.path.join(HERE, name)
    if os.path.exists(folder):
        shutil.rmtree(folder)
    model.save_pretrained(folder)
    greedy = []
    for i, p in enumerate(prompts):
        logits = model(input_ids=torch.tensor([p])).logits[0]
        out[f"{name}_logits_{i}"] = np.ascontiguousarray(logits.numpy(), dtype=np.float32)
        ids = list(p)
        for _ in range(12):
            ids.append(int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax()))
        greedy.append(ids[len(p):])
    meta[name] = {"greedy_12": greedy}
    print(name, greedy)
    if name == "tiny_gemma3_scaled":
        # As transformers 4 wrote it (unsloth's gemma-3-4b-it).
        path = os.path.join(folder, "config.json")
        cfg = json.load(open(path))
        cfg.pop("rope_parameters")
        cfg.pop("tie_word_embeddings")
        cfg.update({"rope_theta": 1_000_000.0, "rope_local_base_freq": 10_000.0,
                    "rope_scaling": {"factor": 8.0, "rope_type": "linear"}})
        json.dump(cfg, open(path, "w"), indent=2)
save_file(out, os.path.join(HERE, "tiny_gemma_family_ref.safetensors"))
json.dump(meta, open(os.path.join(HERE, "tiny_gemma_family_ref.json"), "w"), indent=1)
from safetensors import safe_open
with safe_open(os.path.join(HERE, "tiny_gemma3_vlm", "model.safetensors"), "np") as fh:
    print(sorted(k for k in fh.keys() if "layers.1" not in k)[:40])
print(json.load(open(os.path.join(HERE, "tiny_gemma2", "config.json"))))
