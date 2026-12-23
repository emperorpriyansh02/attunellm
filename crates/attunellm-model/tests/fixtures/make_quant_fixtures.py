"""Quantized checkpoints of the tiny models, for tests/quantized.rs.

    python make_quant_fixtures.py

For each family (tiny_llama, tiny_qwen3, tiny_gemma3, tiny_gemma, tiny_gemma2,
tiny_gemma4, tiny_gemma3n) and format (awq,
gptq4 and fp8 for all; gptq8 and fp8t for qwen3 only), writes tiny_quant/<family>_<format>/ with the family's config.json plus its
`quantization_config`, and a model.safetensors whose weight matrices are
stored as that format stores them (everything else as in the family's own
fixture). Formats:

- awq: AutoAWQ's GEMM packing, 4-bit, groups of 32, zero points;
- gptq4: GPTQ (v1: zeros stored less one), 4-bit, symmetric, groups of 32;
- gptq8: GPTQ (v1), 8-bit, asymmetric, groups of 32;
- fp8: E4M3 with a scale per 32 x 32 block (`weight_scale_inv`);
- fp8t: E4M3 with one scale per tensor (`weight_scale`).

The matrices are quantized round-to-nearest (the formats' layouts are what is
tested, not their quantizers). For tiny_qwen3, tiny_quant/qwen3_<format>_ref
.safetensors holds layer 0's k_proj, o_proj and down_proj dequantized here, by each format's own
reference arithmetic (transformers' dequantize_gemm for AWQ, AutoGPTQ's for
GPTQ, transformers' block dequantization for FP8), as AttuneLLM must read them.
"""

import json
import os
import shutil

import numpy as np
import torch
from safetensors.torch import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tiny_quant")
FAMILIES = ["llama", "qwen3", "gemma3", "gemma", "gemma2", "gemma4", "gemma3n"]
GROUP = 32
BLOCK = 32
MATRICES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]  # packed nibble i holds output AWQ_ORDER[i]
AWQ_REVERSE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


def is_matrix(name):
    return name.endswith(".weight") and any(f".{m}." in name for m in MATRICES)


# ---------- round-to-nearest quantizers ----------

def rtn(w, bits, group, sym):
    """w [out, in] -> integer codes [out, in], scales and zeros [out, in/group]."""
    out, inp = w.shape
    g = w.reshape(out, inp // group, group)
    top = 2 ** bits - 1
    if sym:
        amax = g.abs().amax(-1).clamp(min=1e-8)
        scale = (amax / (2 ** (bits - 1) - 1)).half().float()
        zero = torch.full_like(scale, 2 ** (bits - 1))
    else:
        lo, hi = g.amin(-1), g.amax(-1)
        scale = ((hi - lo).clamp(min=1e-8) / top).half().float()
        zero = torch.clamp(torch.round(-lo / scale), 0, top)
    q = torch.clamp(torch.round(g / scale[..., None]) + zero[..., None], 0, top)
    return q.reshape(out, inp).to(torch.int64), scale, zero.to(torch.int64)


def pack_rows_of_words(values, bits):
    """[rows, n] small ints -> int32 [rows, n * bits / 32], value k of a word at bits * k."""
    per = 32 // bits
    rows, n = values.shape
    v = values.reshape(rows, n // per, per).to(torch.int64)
    word = torch.zeros(rows, n // per, dtype=torch.int64)
    for k in range(per):
        word |= (v[..., k] & (2 ** bits - 1)) << (bits * k)
    return word.to(torch.int64).apply_(lambda x: x - (1 << 32) if x >= (1 << 31) else x).to(torch.int32)


# ---------- AWQ (GEMM) ----------

def awq_pack(w):
    q, scale, zero = rtn(w, 4, GROUP, sym=False)  # [out, in], [out, groups]
    qt = q.t().contiguous()  # [in, out]
    zt = zero.t().contiguous()  # [groups, out]
    # Interleave each 8 outputs into AWQ's order before packing.
    order = torch.arange(qt.shape[1]).view(-1, 8)[:, AWQ_ORDER].reshape(-1)
    qweight = pack_rows_of_words(qt[:, order], 4)
    qzeros = pack_rows_of_words(zt[:, order], 4)
    return {"qweight": qweight, "qzeros": qzeros, "scales": scale.t().contiguous().half()}


def awq_dequantize(t):
    """transformers' awq dequantize_gemm: unpack, reverse AWQ's order, (q - z) * s; -> [out, in]."""
    qweight, qzeros, scales = t["qweight"], t["qzeros"], t["scales"]
    shifts = torch.arange(0, 32, 4)
    iweights = torch.bitwise_right_shift(qweight[:, :, None], shifts[None, None, :]).to(torch.int8)
    iweights = iweights.view(iweights.shape[0], -1)
    izeros = torch.bitwise_right_shift(qzeros[:, :, None], shifts[None, None, :]).to(torch.int8)
    izeros = izeros.view(izeros.shape[0], -1)
    reverse = torch.arange(iweights.shape[-1], dtype=torch.int32).view(-1, 8)[:, AWQ_REVERSE_ORDER].view(-1)
    iweights = torch.bitwise_and(iweights[:, reverse], 15)
    izeros = torch.bitwise_and(izeros[:, reverse], 15)
    s = scales.float().repeat_interleave(GROUP, dim=0)
    z = izeros.repeat_interleave(GROUP, dim=0)
    return ((iweights.float() - z.float()) * s).t().contiguous()


# ---------- GPTQ (v1) ----------

def gptq_pack(w, bits, sym):
    q, scale, zero = rtn(w, bits, GROUP, sym=sym)
    out, inp = q.shape
    # qweight [in / per, out]: consecutive inputs in a word.
    per = 32 // bits
    qt = q.t().contiguous()  # [in, out]
    words = torch.zeros(inp // per, out, dtype=torch.int64)
    for k in range(per):
        words |= (qt[k::per, :] & (2 ** bits - 1)) << (bits * k)
    qweight = words.apply_(lambda x: x - (1 << 32) if x >= (1 << 31) else x).to(torch.int32)
    # qzeros [groups, out / per]: consecutive outputs, stored less one (v1).
    qzeros = pack_rows_of_words((zero.t().contiguous() - 1) & (2 ** bits - 1), bits)
    g_idx = torch.tensor([i // GROUP for i in range(inp)], dtype=torch.int32)
    return {"qweight": qweight, "qzeros": qzeros, "scales": scale.t().contiguous().half(), "g_idx": g_idx}


def gptq_dequantize(t, bits):
    """AutoGPTQ's (v1) dequantization; -> [out, in]."""
    qweight, qzeros, scales, g_idx = t["qweight"], t["qzeros"], t["scales"], t["g_idx"]
    wf = torch.tensor(list(range(0, 32, bits)), dtype=torch.int32).unsqueeze(0)
    zeros = torch.bitwise_right_shift(torch.unsqueeze(qzeros, 2).expand(-1, -1, 32 // bits),
                                      wf.unsqueeze(0)).to(torch.int16 if bits == 8 else torch.int8)
    zeros = torch.bitwise_and(zeros, (2 ** bits) - 1)
    zeros = zeros + 1
    zeros = torch.bitwise_and(zeros, (2 ** bits) - 1)  # v1's zero - 1 wraps for a zero of 0
    zeros = zeros.reshape(-1, zeros.shape[1] * zeros.shape[2])
    weight = torch.bitwise_right_shift(torch.unsqueeze(qweight, 1).expand(-1, 32 // bits, -1),
                                       wf.unsqueeze(-1)).to(torch.int16 if bits == 8 else torch.int8)
    weight = torch.bitwise_and(weight, (2 ** bits) - 1)
    weight = weight.reshape(-1, weight.shape[2])
    g = g_idx.long()
    w = scales.float()[g] * (weight.float() - zeros.float()[g])
    return w.t().contiguous()


# ---------- FP8 ----------

def fp8_pack(w, block):
    out, inp = w.shape
    if block is None:
        scale = (w.abs().amax().clamp(min=1e-8) / 448.0).reshape(1)
        q = (w / scale).to(torch.float8_e4m3fn)
        return {"weight": q, "weight_scale": scale.float()}
    r, c = block
    br, bc = -(-out // r), -(-inp // c)
    scale = torch.zeros(br, bc)
    for i in range(br):
        for j in range(bc):
            scale[i, j] = w[i * r:(i + 1) * r, j * c:(j + 1) * c].abs().amax().clamp(min=1e-8) / 448.0
    full = scale.repeat_interleave(r, 0)[:out].repeat_interleave(c, 1)[:, :inp]
    q = (w / full).to(torch.float8_e4m3fn)
    return {"weight": q, "weight_scale_inv": scale.float()}


def fp8_dequantize(t, block):
    q = t["weight"].float()
    out, inp = q.shape
    if block is None:
        return q * t["weight_scale"].float().reshape(())
    r, c = block
    s = t["weight_scale_inv"].float().repeat_interleave(r, 0)[:out].repeat_interleave(c, 1)[:, :inp]
    return q * s


FORMATS = {
    "awq": ({"quant_method": "awq", "bits": 4, "group_size": GROUP, "zero_point": True, "version": "gemm"},
            awq_pack, awq_dequantize),
    "gptq4": ({"quant_method": "gptq", "bits": 4, "group_size": GROUP, "sym": True, "desc_act": False},
              lambda w: gptq_pack(w, 4, True), lambda t: gptq_dequantize(t, 4)),
    "gptq8": ({"quant_method": "gptq", "bits": 8, "group_size": GROUP, "sym": False, "desc_act": False},
              lambda w: gptq_pack(w, 8, False), lambda t: gptq_dequantize(t, 8)),
    "fp8": ({"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [BLOCK, BLOCK]},
            lambda w: fp8_pack(w, (BLOCK, BLOCK)), lambda t: fp8_dequantize(t, (BLOCK, BLOCK))),
    "fp8t": ({"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic"},
             lambda w: fp8_pack(w, None), lambda t: fp8_dequantize(t, None)),
}


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    for family in FAMILIES:
        src = os.path.join(HERE, f"tiny_{family}")
        config = json.load(open(os.path.join(src, "config.json")))
        tensors = load_file(os.path.join(src, "model.safetensors"))
        for fmt, (qconfig, pack, dequantize) in FORMATS.items():
            if family != "qwen3" and fmt in ("gptq8", "fp8t"):
                continue
            out = {}
            ref = {}
            for name, t in tensors.items():
                if not is_matrix(name):
                    out[name] = t
                    continue
                base = name[: -len(".weight")]
                parts = pack(t.float())
                for k, v in parts.items():
                    out[f"{base}.{k}"] = v.contiguous()
                if family == "qwen3" and ".layers.0." in name and any(
                        f".{m}." in name for m in ("k_proj", "o_proj", "down_proj")):
                    ref[name] = dequantize(parts).float().contiguous()
            d = os.path.join(OUT, f"{family}_{fmt}")
            os.makedirs(d)
            json.dump(dict(config, quantization_config=qconfig), open(os.path.join(d, "config.json"), "w"), indent=1)
            save_file(out, os.path.join(d, "model.safetensors"))
            if ref:
                save_file(ref, os.path.join(OUT, f"qwen3_{fmt}_ref.safetensors"))
            print(family, fmt, sum(v.numel() * v.element_size() for v in out.values()), "bytes")
    # An act-order GPTQ checkpoint (groups not contiguous): refused at load.
    d = os.path.join(OUT, "qwen3_gptq4_actorder")
    shutil.copytree(os.path.join(OUT, "qwen3_gptq4"), d)
    t = load_file(os.path.join(d, "model.safetensors"))
    for k in t:
        if k.endswith(".g_idx"):
            n = t[k].numel()
            t[k] = torch.tensor([(i * 7) % (n // GROUP) for i in range(n)], dtype=torch.int32)
    save_file(t, os.path.join(d, "model.safetensors"))
    cfg = json.load(open(os.path.join(d, "config.json")))
    cfg["quantization_config"]["desc_act"] = True
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=1)


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)
    main()
