"""Slice 26 reference: tiny random Qwen4 models made and run by Hugging Face
transformers (CPU, float32), saved next to this script.

  tiny_qwen4_moe/   Qwen4MoeForConditionalGeneration (Qwen4-35B-A3B's design;
                    Qwen3.8-Flash-Next's `qwen4_exp` has the same): four
                    residual streams with hyper-connections, three Gated
                    DeltaNet layers of four, attention to the few blocks of
                    keys an indexer picks, hashed n-gram embeddings at layer 2
                    from a table in shards, a mixture of experts everywhere
  tiny_qwen4/       Qwen4ForConditionalGeneration: the same with dense
                    feed-forwards, no n-grams, two streams, blocks of two
                    tokens and SiLU for the DeltaNet's output gate
  tiny_qwen3_next/  Qwen3NextForCausalLM (Qwen3-Next, Qwen3-Coder-Next): one
                    residual, plain attention, and a DeltaNet's projections
                    interleaved by key head
  <name>_ref.safetensors  logits for every position of a fixed input
  <name>_ref.json         the input, 16 greedy tokens, versions

The input is longer than the indexer's budget, so most rows attend to a part
of the text only, and has an end-of-text token in it, at which n-grams start
anew. Blocks whose scores tie (a ReLU makes zeros) are picked first ones
first, transformers' `deterministic` choice.

Run with any Python that has torch, transformers (5.27+) and safetensors:
    python make_qwen4_fixtures.py
"""

import functools
import json
import os
import shutil

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers.models.qwen4 import modeling_qwen4
from transformers.models.qwen4_moe import modeling_qwen4_moe

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False)
versions = {"torch": torch.__version__, "transformers": transformers.__version__}
for m in (modeling_qwen4, modeling_qwen4_moe):
    m.select_topk_indices = functools.partial(m.select_topk_indices, deterministic=True)

shared = dict(
    vocab_size=96, hidden_size=32, num_hidden_layers=4, num_attention_heads=4,
    num_key_value_heads=2, head_dim=32, max_position_embeddings=128, rms_norm_eps=1e-6,
    hidden_act="silu", bos_token_id=1, eos_token_id=2, tie_word_embeddings=False,
    linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
    linear_num_key_heads=2, linear_num_value_heads=4,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    rope_parameters={"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [2, 1, 1], "mrope_interleaved": True},
)
moe = dict(
    shared, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
    shared_expert_intermediate_size=16, output_gate_type="sigmoid", hc_count=4, hc_lowrank=8,
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=12,
    indexer_compress_ratio=4, ple_layer_ids=[2], ple_embed_dim=128, ple_conv_kernel_size=3,
    ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=60,
    make_ngram_vocab_size_divisible_by=8, split_ngram_parts=4,
)
dense = dict(
    shared, intermediate_size=48, hc_count=2, hc_lowrank=8, indexer_n_heads=4, indexer_kv_heads=1,
    indexer_head_dim=8, indexer_budget=8, indexer_compress_ratio=2,
)
vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32,
              patch_size=16, num_position_embeddings=16)

ids = torch.tensor([[1, 5, 17, 42, 9, 63, 3, 30, 11, 77, 24, 58, 5, 17, 42, 88, 2, 7, 5, 17, 42, 61,
                     13, 13, 13, 90, 34, 5, 17, 71, 6, 29, 54, 9, 63, 3, 48, 12, 80, 2, 19, 25]])


def make(name, config, model_class, text):
    nested = "vision_config" in config.sub_configs
    cfg = config(text_config=text, vision_config=vision, tie_word_embeddings=False) if nested else config(**text)
    torch.manual_seed(0)
    model = model_class(cfg)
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
    if nested:
        model.config.text_config._attn_implementation = "eager"
    out = os.path.join(HERE, name)
    shutil.rmtree(out, ignore_errors=True)
    model.save_pretrained(out, safe_serialization=True)
    logits = model(input_ids=ids).logits[0].numpy().astype(np.float32)
    gen = model.generate(input_ids=ids, max_new_tokens=16, do_sample=False, num_beams=1,
                         eos_token_id=None, pad_token_id=0)[0, ids.shape[1]:].tolist()
    save_file({"logits": logits}, os.path.join(HERE, f"{name}_ref.safetensors"))
    with open(os.path.join(HERE, f"{name}_ref.json"), "w") as f:
        json.dump({"versions": versions, "input_ids": ids[0].tolist(), "greedy_16": gen}, f, indent=1)
    print(name, "greedy:", gen)
    if not nested:
        return
    # What the choice of blocks is worth: the same input seen whole.
    text_config = model.config.text_config
    budget, text_config.indexer_budget = text_config.indexer_budget, 64
    for layer in model.model.language_model.layers:
        if hasattr(layer, "self_attn"):
            layer.self_attn.indexer.token_budget = 64
    whole = model(input_ids=ids).logits[0].numpy().astype(np.float32)
    first = budget + text_config.indexer_compress_ratio - 1
    assert np.abs(whole[:first] - logits[:first]).max() < 1e-4
    assert np.abs(whole[first + 4:] - logits[first + 4:]).max() > 1e-2, "the budget changes nothing"


make("tiny_qwen4_moe", transformers.Qwen4MoeConfig, transformers.Qwen4MoeForConditionalGeneration, moe)
make("tiny_qwen4", transformers.Qwen4Config, transformers.Qwen4ForConditionalGeneration, dense)
next_ = {k: v for k, v in dict(shared, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
                               shared_expert_intermediate_size=16, intermediate_size=48).items()
         if k != "layer_types"}
next_["rope_parameters"] = {"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.25}
make("tiny_qwen3_next", transformers.Qwen3NextConfig, transformers.Qwen3NextForCausalLM, next_)
