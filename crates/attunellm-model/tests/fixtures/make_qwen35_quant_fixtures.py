"""Slice 24: tiny Qwen3.5s (tiny_qwen35, tiny_qwen35_moe) stored as the
published quantized Qwen3.5 and Qwen3.6 are, each packed by its format's own
library, for tests/qwen35_formats.rs.

    pip install torch transformers safetensors compressed-tensors "mlx[cpu]"
    python make_qwen35_quant_fixtures.py

tiny_qwen35_quant/<format>/ has the config with its `quantization_config` and
the text model's tensors (matrices as the format stores them, the rest bf16);
tiny_qwen35_quant/ref.safetensors, for each format, the logits transformers
computes with the matrices dequantized by the format's own arithmetic, in f32.
The matrices are rounded to nearest: layouts are what is tested.

What is quantized where, and what is left as values, is as in the models named:

- awq          QuantTrio/Qwen3.6-27B-AWQ: 4 bits, zeros; in_proj_a and _b values
- gptq4        Qwen/Qwen3.5-27B-GPTQ-Int4: the feed-forward alone
- fp8          Qwen/Qwen3.6-27B-FP8: a scale a block of 32 x 32 (theirs 128)
- ct_int4      cyankiwi/Qwen3.5-9B-AWQ-4bit: symmetric, groups of 32
- ct_int4a     cyankiwi/Qwen3.6-27B-AWQ-INT4: with zero points
- ct_int8a     cyankiwi/Qwen3.6-27B-AWQ-BF16-INT8: 8 bits, zeros, no linear_attn
- ct_int8_int4 cyankiwi/Qwen3.5-4B-AWQ-INT8-INT4: linear attention in 8 bits
- ct_int5, ct_int6  5 and 6 bits, packed without gaps
- ct_int5_gaps 5 bits as compressed-tensors packed them before 0.15: 6 a word
- ct_int8c     int-quantized: an int8 a byte, a scale an output
- ct_fp8       RedHatAI's FP8-dynamic: fp8 with a scale an output
- ct_nvfp4     RedHatAI/Qwen3.5-9B-NVFP4: every matrix, in_proj_a and _b too
- ct_mixed     unsloth/Qwen3.6-27B-NVFP4: fp8 attention, NVFP4 feed-forward
- modelopt     nvidia/Qwen3.6-27B-NVFP4: the same with a scale a tensor
- mlx4, mlx5, mlx6, mlx8  lmstudio-community's MLX conversions, the embedding
               table quantized too
- moe_modelopt, moe_ct_nvfp4, moe_fp8, moe_gptq4  the mixture, a matrix an
               expert (nvidia/Qwen3.6-35B-A3B-NVFP4 and the others)
"""

import json
import os
import re
import shutil

import mlx.core as mx
import numpy as np
import torch
from compressed_tensors.compressors.nvfp4.helpers import pack_fp4_to_uint8, unpack_fp4_from_uint8
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32, unpack_from_int32
from safetensors.torch import load_file, save_file
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

from make_quant_fixtures import awq_dequantize, awq_pack, fp8_dequantize, fp8_pack, gptq_dequantize, gptq_pack

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tiny_qwen35_quant")
PROMPT = [1, 5, 17, 42, 9, 63, 3, 30, 11, 77, 24, 58]
GROUP = 32
E4M3 = torch.float8_e4m3fn
torch.set_grad_enabled(False)


# Each: values [out, in] -> (the tensors after the matrix's name, dequantized).

def ints(bits, sym, group=GROUP, gaps=False):
    def pack(w):
        out, inp = w.shape
        g = w.reshape(out, inp // group, group)
        half = 1 << (bits - 1)
        if sym:
            scale = (g.abs().amax(-1).clamp(min=1e-8) / (half - 0.5)).to(torch.bfloat16).float()
            zero = torch.zeros_like(scale)
        else:
            lo, hi = g.amin(-1).clamp(max=0), g.amax(-1).clamp(min=0)
            scale = ((hi - lo).clamp(min=1e-8) / (2 * half - 1)).to(torch.bfloat16).float()
            zero = torch.clamp(torch.round(-lo / scale) - half, -half, half - 1)
        q = torch.clamp(torch.round(g / scale[..., None]) + zero[..., None], -half, half - 1)
        q8 = q.reshape(out, inp).to(torch.int8)
        if gaps:
            per = 32 // bits
            v = torch.nn.functional.pad(q8.to(torch.int64) + half, (0, -inp % per)).reshape(out, -1, per)
            word = sum(v[..., k] << (bits * k) for k in range(per))
            packed = (word - ((word >> 31) << 32)).to(torch.int32)
        else:
            packed = pack_to_int32(q8, bits)
            assert torch.equal(unpack_from_int32(packed, bits, torch.Size([out, inp])), q8)
        parts = {"weight_packed": packed, "weight_scale": scale.to(torch.bfloat16),
                 "weight_shape": torch.tensor([out, inp])}
        if not sym:
            parts["weight_zero_point"] = pack_to_int32(zero.to(torch.int8), bits, packed_dim=0)
        return parts, ((q - zero[..., None]) * scale[..., None]).reshape(out, inp)
    return pack


def int8_rows(w):
    scale = (w.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127).to(torch.bfloat16)
    q = torch.clamp(torch.round(w / scale.float()), -128, 127)
    return {"weight": q.to(torch.int8), "weight_scale": scale}, q * scale.float()


def fp8_rows(w):
    scale = (w.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 448).to(torch.bfloat16)
    q = (w / scale.float()).to(E4M3)
    return {"weight": q, "weight_scale": scale}, q.float() * scale.float()


def fp8_tensor(w):
    scale = w.abs().amax() / 448
    q = (w / scale).to(E4M3)
    return {"weight": q, "weight_scale": scale, "input_scale": torch.tensor(0.1)}, q.float() * scale


def to_fp4(x):
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    return values[(x.abs()[..., None] - values).abs().argmin(-1)] * torch.where(x < 0, -1.0, 1.0)


def nvfp4(w):
    """Scales in e4m3, times or over one f32 for the whole matrix."""
    out, inp = w.shape
    g = w.reshape(out, inp // 16, 16)
    over = 448 * 6 / w.abs().amax()  # compressed-tensors' weight_global_scale
    scale = (g.abs().amax(-1) / 6 * over).clamp(min=0.125).to(E4M3)
    real = scale.float() / over
    q = to_fp4(g / real[..., None]).reshape(out, inp)
    packed = pack_fp4_to_uint8(q)
    assert torch.equal(unpack_fp4_from_uint8(packed, out, inp, dtype=torch.float32), q)
    return packed, scale, over, q * real.repeat_interleave(16, 1)


def nvfp4_ct(w):
    packed, scale, over, back = nvfp4(w)
    return {"weight_packed": packed, "weight_scale": scale, "weight_global_scale": over.reshape(1),
            "input_global_scale": torch.tensor([20.0])}, back


def nvfp4_modelopt(w):
    packed, scale, over, back = nvfp4(w)
    return {"weight": packed, "weight_scale": scale, "weight_scale_2": 1 / over, "input_scale": torch.tensor(0.1)}, back


def mlx(bits):
    def pack(w):
        q, scales, biases = mx.quantize(mx.array(w.numpy()), 64, bits)
        scales, biases = scales.astype(mx.bfloat16), biases.astype(mx.bfloat16)
        back = mx.dequantize(q, scales.astype(mx.float32), biases.astype(mx.float32), 64, bits)
        half = lambda x: torch.tensor(np.array(x.astype(mx.float32))).to(torch.bfloat16)
        words = torch.tensor(np.array(q).astype(np.uint32))
        return {"weight": words, "scales": half(scales), "biases": half(biases)}, torch.tensor(np.array(back))
    return pack


def old(pack, dequantize):
    def both(w):
        parts = pack(w)
        return parts, dequantize(parts).float()
    return both


awq = old(awq_pack, awq_dequantize)
gptq4 = old(lambda w: gptq_pack(w, 4, True), lambda t: gptq_dequantize(t, 4))
fp8 = old(lambda w: fp8_pack(w, (32, 32)), lambda t: fp8_dequantize(t, (32, 32)))


def ct(fmt, *groups):
    def weights(bits, kind, strategy, sym=True, group=None):
        return {"num_bits": bits, "type": kind, "strategy": strategy, "symmetric": sym, "group_size": group}
    return {"quant_method": "compressed-tensors", "format": fmt, "quantization_status": "compressed",
            "sparsity_config": {}, "transform_config": {}, "kv_cache_scheme": None,
            "config_groups": {f"group_{i}": {"format": f, "targets": t, "weights": weights(*w)}
                              for i, (f, t, w) in enumerate(groups)}}


ALL = r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$|self_attn\.|mlp\."
MLP = r"mlp\."
packed_int = lambda bits, sym: ct("pack-quantized", ("pack-quantized", ["Linear"], (bits, "int", "group", sym, GROUP)))
fp4_group = ("nvfp4-pack-quantized", ["re:.*mlp.*"], (4, "float", "tensor_group", True, 16))
MODELOPT = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "producer": {"name": "modelopt"}}
# format: (which matrices and how, the config's part).
FORMATS = {
    "awq": ([(ALL, awq)], {"quant_method": "awq", "bits": 4, "group_size": GROUP, "version": "gemm", "zero_point": True}),
    "gptq4": ([(MLP, gptq4)], {"quant_method": "gptq", "bits": 4, "group_size": GROUP, "sym": True, "desc_act": False}),
    "fp8": ([(ALL, fp8)], {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [32, 32]}),
    "ct_int4": ([(ALL, ints(4, True))], packed_int(4, True)),
    "ct_int4a": ([(ALL, ints(4, False))], packed_int(4, False)),
    "ct_int8a": ([(r"self_attn\.|mlp\.", ints(8, False))], packed_int(8, False)),
    "ct_int8_int4": ([(r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$", ints(8, True)), (ALL, ints(4, True))],
                     ct("pack-quantized", ("pack-quantized", ["re:.*linear_attn.*"], (8, "int", "group", True, GROUP)),
                        ("pack-quantized", ["re:.*self_attn", "re:.*mlp.*"], (4, "int", "group", True, GROUP)))),
    "ct_int5": ([(ALL, ints(5, False))], packed_int(5, False)),
    "ct_int6": ([(ALL, ints(6, True))], packed_int(6, True)),
    "ct_int5_gaps": ([(ALL, ints(5, True, gaps=True))], packed_int(5, True)),
    "ct_int8c": ([(ALL, int8_rows)], ct("int-quantized", ("int-quantized", ["Linear"], (8, "int", "channel")))),
    "ct_fp8": ([(ALL, fp8_rows)], ct("float-quantized", ("float-quantized", ["Linear"], (8, "float", "channel")))),
    "ct_nvfp4": ([(ALL + r"|in_proj_[ab]$", nvfp4_ct)], ct("nvfp4-pack-quantized", fp4_group)),
    "ct_mixed": ([(MLP, nvfp4_ct), (ALL, fp8_rows)],
                 ct("mixed-precision", ("float-quantized", ["re:.*attn.*"], (8, "float", "channel")), fp4_group)),
    "modelopt": ([(MLP, nvfp4_modelopt), (ALL, fp8_tensor)], MODELOPT),
    "mlx4": ([(ALL + r"|in_proj_[ab]$|embed_tokens$", mlx(4))], {"group_size": 64, "bits": 4, "mode": "affine"}),
    "mlx5": ([(ALL + r"|in_proj_[ab]$|embed_tokens$", mlx(5))], {"group_size": 64, "bits": 5, "mode": "affine"}),
    "mlx6": ([(ALL + r"|in_proj_[ab]$|embed_tokens$", mlx(6))], {"group_size": 64, "bits": 6, "mode": "affine"}),
    "mlx8": ([(ALL + r"|in_proj_[ab]$|embed_tokens$", mlx(8))], {"group_size": 64, "bits": 8, "mode": "affine"}),
}
EXPERTS = r"mlp\.(experts\.\d+|shared_expert)\."
MOE_FORMATS = {
    "moe_modelopt": ([(EXPERTS, nvfp4_modelopt), (ALL, fp8_tensor)], MODELOPT),
    "moe_ct_nvfp4": ([(EXPERTS + r"|self_attn\.", nvfp4_ct)], ct("nvfp4-pack-quantized", fp4_group)),
    "moe_fp8": ([(EXPERTS + r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$|self_attn\.", fp8)],
                {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [32, 32]}),
    "moe_gptq4": ([(r"mlp\.experts\.\d+\.", gptq4)],
                  {"quant_method": "gptq", "bits": 4, "group_size": GROUP, "sym": True, "desc_act": False}),
}


def write(name, config, tensors, rules, quant, load, logits):
    is_mlx = name.startswith("mlx")
    stored, values = {}, {}
    for key, t in tensors.items():
        if "visual" in key:
            continue
        base = key.removesuffix(".weight")
        pack = next((p for rule, p in rules if t.ndim == 2 and re.search(rule, base) and "mlp.gate" != base[-8:]
                     and "shared_expert_gate" not in base), None)
        file_key = re.sub(r"^model\.language_model\.", "language_model.model.", key) if is_mlx else key
        if pack:
            parts, values[key] = pack(t.float())
            for k, v in parts.items():
                stored[f"{file_key.removesuffix('.weight')}.{k}"] = v.contiguous()
            continue
        half = t.to(torch.bfloat16)
        values[key] = half.float()
        if is_mlx and key.endswith("conv1d.weight"):
            half = half.transpose(1, 2)
        elif is_mlx and "norm" in key and not key.endswith("linear_attn.norm.weight"):
            half = (1 + half.float()).to(torch.bfloat16)  # its RMSNorm has no 1 of its own
            values[key] = half.float() - 1
        stored[file_key] = half.contiguous().clone()
    d = os.path.join(OUT, name)
    os.makedirs(d)
    config = dict(config, quantization_config=quant)
    if is_mlx:
        config["quantization"] = quant
    json.dump(config, open(os.path.join(d, "config.json"), "w"), indent=1)
    save_file(stored, os.path.join(d, "model.safetensors"))
    logits[name] = load(values)(input_ids=torch.tensor([PROMPT])).logits[0].float().contiguous()
    print(name, os.path.getsize(os.path.join(d, "model.safetensors")), "bytes")


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    logits = {}

    config = json.load(open(os.path.join(HERE, "tiny_qwen35", "config.json")))
    tensors = load_file(os.path.join(HERE, "tiny_qwen35", "model.safetensors"))

    def dense(values):
        cfg = Qwen3_5Config(**{k: v for k, v in config.items() if k not in ("architectures", "model_type")})
        cfg._attn_implementation = cfg.text_config._attn_implementation = "eager"
        model = Qwen3_5ForConditionalGeneration(cfg).float().eval()
        missing = model.load_state_dict(values, strict=False)
        assert not missing.unexpected_keys and all("visual" in k or "lm_head" in k for k in missing.missing_keys), missing
        model.tie_weights()
        return model
    for name, (rules, quant) in FORMATS.items():
        write(name, config, tensors, rules, quant, dense, logits)

    moe_config = json.load(open(os.path.join(HERE, "tiny_qwen35_moe", "config.json")))
    fused = load_file(os.path.join(HERE, "tiny_qwen35_moe", "model.safetensors"))
    tensors = {}
    for key, t in fused.items():
        if ".experts." not in key:
            tensors[key] = t
            continue
        for e, m in enumerate(t):
            at = f"{key.rpartition('.')[0]}.{e}"
            if key.endswith("gate_up_proj"):
                tensors[f"{at}.gate_proj.weight"], tensors[f"{at}.up_proj.weight"] = m.chunk(2)
            else:
                tensors[f"{at}.down_proj.weight"] = m

    def moe(values):
        cfg = Qwen3_5MoeTextConfig(**{k: v for k, v in moe_config.items() if k not in ("architectures", "model_type")})
        cfg._attn_implementation = "eager"
        d = os.path.join(OUT, "tmp")
        os.makedirs(d)
        cfg.architectures = ["Qwen3_5MoeForCausalLM"]
        cfg.save_pretrained(d)
        save_file({k: v.contiguous().clone() for k, v in values.items()}, os.path.join(d, "model.safetensors"))
        model, info = Qwen3_5MoeForCausalLM.from_pretrained(d, dtype=torch.float32, output_loading_info=True)
        assert not info["missing_keys"] and not info["unexpected_keys"], info
        shutil.rmtree(d)
        return model.eval()
    for name, (rules, quant) in MOE_FORMATS.items():
        write(name, moe_config, tensors, rules, quant, moe, logits)
    save_file(logits, os.path.join(OUT, "ref.safetensors"))


if __name__ == "__main__":
    main()
