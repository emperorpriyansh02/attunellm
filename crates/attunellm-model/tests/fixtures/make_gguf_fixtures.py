"""GGUF files of the tiny models, for tests/gguf.rs.

    pip install gguf && python make_gguf_fixtures.py

For each family (Llama, Qwen 2 and 3, Gemma 1 to 4), tiny_gguf/<name>.gguf holds the family's tiny model as
llama.cpp's converter writes it (q and k rows permuted for `llama`, Gemma's
norms with 1 added), its matrices quantized to the block types listed, with
llama.cpp's metadata and a byte-level BPE tokenizer of the fixtures' 96
tokens. tiny_gguf/<name>_ref/ is a Hugging Face checkpoint of what those
blocks decode to (by gguf-py, llama.cpp's own decoder), rows put back in
Hugging Face's order: a model read from the GGUF must match it.

The mixture-of-experts families (Mixtral under `llama`, Qwen 2 and 3 MoE)
have their experts stacked in one tensor a kind (`ffn_gate_exps`), as the
converter writes them; their references keep a matrix an expert.

qwen3k is a wider Qwen3 (hidden 256, one layer) of random blocks of the five
k-quants, whose rows of 256 the tiny models' widths do not fill; it has no
reference (tests/gguf.rs reads it both ways: its blocks are checked against
gguf-py one by one in attunellm-quant).
"""

import json
import os
import sys

import numpy as np
from gguf import GGUFWriter, GGMLQuantizationType as T, quants
from safetensors.numpy import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tiny_gguf")
# Byte-level BPE: "!" .. "}" stand for themselves, "!\"" is their one merge.
TOKENS = [chr(c) for c in range(ord("!"), ord("!") + 93)] + ["!\"", "<|im_start|>", "<|im_end|>"]

# family -> (source fixture, gguf architecture, block type per matrix kind)
FAMILIES = {
    "llama": ("tiny_llama", "llama", {"attn": T.Q4_0, "ffn": T.Q8_0, "output": T.Q8_0}),
    "qwen2": ("tiny_qwen2", "qwen2", {"attn": T.Q5_1, "ffn": T.Q4_1, "output": T.Q8_0}),
    "qwen3": ("tiny_qwen3", "qwen3", {"attn": T.Q5_0, "ffn": T.Q4_0, "output": T.Q8_0}),
    "gemma3": ("tiny_gemma3", "gemma3", {"attn": T.Q8_0, "ffn": T.Q4_1, "output": T.Q8_0}),
    "gemma": ("tiny_gemma", "gemma", {"attn": T.Q8_0, "ffn": T.Q5_0, "output": T.Q8_0}),
    "mixtral": ("tiny_mixtral", "llama", {"attn": T.Q8_0, "ffn": T.Q4_0, "output": T.Q8_0}),
    "qwen2moe": ("tiny_qwen2_moe", "qwen2moe", {"attn": T.Q8_0, "ffn": T.Q5_0, "output": T.Q8_0}),
    "qwen3moe": ("tiny_qwen3_moe", "qwen3moe", {"attn": T.Q8_0, "ffn": T.Q8_0, "output": T.Q8_0}),
    "gemma2": ("tiny_gemma2", "gemma2", {"attn": T.Q4_0, "ffn": T.Q8_0, "output": T.Q8_0}),
    "gemma4": ("tiny_gemma4", "gemma4", {"attn": T.Q8_0, "ffn": T.Q5_1, "output": T.Q8_0}),
    "gemma4moe": ("tiny_gemma4_moe", "gemma4", {"attn": T.Q8_0, "ffn": T.Q5_1, "output": T.Q8_0}),
}

GGUF_NAMES = {
    "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down", "input_layernorm": "attn_norm",
    "mlp.experts.gate_proj": "ffn_gate_exps", "mlp.experts.up_proj": "ffn_up_exps",
    "mlp.experts.down_proj": "ffn_down_exps", "mlp.gate": "ffn_gate_inp",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp", "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_expert.down_proj": "ffn_down_shexp", "mlp.shared_expert_gate": "ffn_gate_inp_shexp",
}
GEMMA4 = {
    "layer_scalar": "layer_output_scale.weight", "router.scale": "ffn_gate_inp.scale",
    "router.per_expert_scale": "ffn_down_exps.scale", "router.proj.weight": "ffn_gate_inp.weight",
    "experts.gate_up_proj": "ffn_gate_up_exps.weight", "experts.down_proj": "ffn_down_exps.weight",
    "post_feedforward_layernorm_1.weight": "post_ffw_norm_1.weight",
    "post_feedforward_layernorm_2.weight": "post_ffw_norm_2.weight",
    "pre_feedforward_layernorm_2.weight": "pre_ffw_norm_2.weight",
    "per_layer_input_gate.weight": "inp_gate.weight", "per_layer_projection.weight": "proj.weight",
    "post_per_layer_input_norm.weight": "post_norm.weight",
}
PER_LAYER = {"model.embed_tokens_per_layer.weight": "per_layer_token_embd.weight",
             "model.per_layer_model_projection.weight": "per_layer_model_proj.weight",
             "model.per_layer_projection_norm.weight": "per_layer_proj_norm.weight"}
MIXTRAL = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}


def stack_experts(tensors):
    """Each layer's experts in one tensor a kind, under Qwen's names; and the
    names the stacked matrices had."""
    out, names = {}, {}
    for hf, w in tensors.items():
        hf_q = hf.replace("block_sparse_moe", "mlp")
        if ".mlp.experts." not in hf_q:
            out[hf_q], names[hf_q] = w, hf
            continue
        at, rest = hf_q.split(".mlp.experts.")
        expert, kind, _ = rest.split(".")
        name = f"{at}.mlp.experts.{MIXTRAL.get(kind, kind)}.weight"
        names.setdefault(name, {})[int(expert)] = hf
        out.setdefault(name, {})[int(expert)] = w
    return {n: np.stack([w[e] for e in range(len(w))]) if isinstance(w, dict) else w for n, w in out.items()}, names


def gguf_name(arch, hf):
    if hf == "model.embed_tokens.weight":
        return "token_embd.weight"
    if hf == "model.norm.weight":
        return "output_norm.weight"
    if hf == "lm_head.weight":
        return "output.weight"
    if hf in PER_LAYER:
        return PER_LAYER[hf]
    _, _, layer, rest = hf.split(".", 3)
    if arch == "gemma4" and rest in GEMMA4:
        return f"blk.{layer}.{GEMMA4[rest]}"
    part, kind = rest.rsplit(".", 1)
    gemma = arch.startswith("gemma")
    extra = {
        "post_attention_layernorm": "post_attention_norm" if gemma else "ffn_norm",
        "pre_feedforward_layernorm": "ffn_norm",
        "post_feedforward_layernorm": "post_ffw_norm",
    }
    return f"blk.{layer}.{GGUF_NAMES.get(part) or extra[part]}.{kind}"


def permute(w, n_head, n_head_kv):
    """llama.cpp's convert_hf_to_gguf.LlamaModel.permute."""
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def unpermute(w, n_head):
    return w.reshape(n_head, w.shape[0] // n_head // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def gemma4_metadata(writer, c):
    """As convert_hf_to_gguf's Gemma4Model writes it, its rope_freqs tensor with it."""
    sliding = [t == "sliding_attention" for t in c["layer_types"]]
    full = next(v for v in c["per_layer_config"].values())
    kv = c["num_key_value_heads"]
    if full.get("num_key_value_heads", kv) != kv:
        writer.add_head_count_kv([kv if s else full["num_key_value_heads"] for s in sliding])
    else:
        writer.add_head_count_kv(kv)
    writer.add_sliding_window(c["sliding_window"])
    writer.add_sliding_window_pattern(sliding)
    writer.add_shared_kv_layers(c["num_kv_shared_layers"])
    writer.add_embedding_length_per_layer_input(c["hidden_size_per_layer_input"] or 0)
    writer.add_final_logit_softcapping(c["final_logit_softcapping"])
    writer.add_key_length(full["head_dim"])
    writer.add_value_length(full["head_dim"])
    writer.add_key_length_swa(c["head_dim"])
    writer.add_value_length_swa(c["head_dim"])
    rope = c["rope_parameters"]
    writer.add_rope_freq_base_swa(rope["sliding_attention"]["rope_theta"])
    pairs = full["head_dim"] // 2
    turning = int(full["head_dim"] * rope["full_attention"]["partial_rotary_factor"] / 2)
    writer.add_tensor("rope_freqs.weight", np.array([1.0] * turning + [1e30] * (pairs - turning), dtype=np.float32))


def metadata(writer, arch, c, n_layers):
    writer.add_name(f"tiny {arch}")
    writer.add_context_length(c.get("max_position_embeddings", 64))
    writer.add_embedding_length(c["hidden_size"])
    writer.add_block_count(n_layers)
    if c.get("use_double_wide_mlp"):
        own = n_layers - c["num_kv_shared_layers"]
        writer.add_feed_forward_length([c["intermediate_size"] * (1 if l < own else 2) for l in range(n_layers)])
    else:
        if c.get("intermediate_size"):  # Qwen3.5's mixtures have no dense layer
            writer.add_feed_forward_length(c["intermediate_size"])
    experts = c.get("num_local_experts") or c.get("num_experts")
    if experts:
        writer.add_expert_count(experts)
        writer.add_expert_used_count(c.get("num_experts_per_tok") or c["top_k_experts"])
    # Files of 2024 leave the widths of Qwen 2's experts out.
    if c.get("moe_intermediate_size") and arch != "qwen2moe":
        writer.add_expert_feed_forward_length(c["moe_intermediate_size"])
    writer.add_head_count(c["num_attention_heads"])
    if arch != "gemma4":
        writer.add_head_count_kv(c.get("num_key_value_heads", c["num_attention_heads"]))
    writer.add_layer_norm_rms_eps(c.get("rms_norm_eps", 1e-6))
    params = c.get("rope_parameters", {})
    params = params.get("full_attention", params)  # Gemma 3: the global layers'
    rope = c.get("rope_theta") or params.get("rope_theta", 10000.0)
    writer.add_rope_freq_base(rope)
    if arch == "gemma4":
        gemma4_metadata(writer, c)
    elif c.get("head_dim"):
        writer.add_key_length(c["head_dim"])
        writer.add_value_length(c["head_dim"])
    if arch in ("gemma2", "gemma3"):
        writer.add_sliding_window(c["sliding_window"])
    if arch == "gemma2":
        writer.add_attn_logit_softcapping(c["attn_logit_softcapping"])
        writer.add_final_logit_softcapping(c["final_logit_softcapping"])
    writer.add_file_type(15)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen2")
    writer.add_token_list(TOKENS)
    writer.add_token_types([1] * 94 + [3, 3])
    writer.add_token_merges(["! \""])
    writer.add_eos_token_id(95)
    writer.add_chat_template("{% for m in messages %}<|im_start|>{{ m.content }}<|im_end|>{% endfor %}")


def write(name, arch, config, tensors, types):
    """tensors: HF name -> float32 array in HF order. Writes the GGUF and its reference."""
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.gguf")
    writer = GGUFWriter(path, arch)
    metadata(writer, arch, config, config["num_hidden_layers"])
    tensors, names = stack_experts(tensors)
    ref = {}
    heads, kv = config["num_attention_heads"], config.get("num_key_value_heads", config["num_attention_heads"])
    for hf, w in tensors.items():
        w = w.astype(np.float32)
        g = w
        if arch == "llama" and hf.endswith("q_proj.weight"):
            g = permute(w, heads, heads)
        elif arch == "llama" and hf.endswith("k_proj.weight"):
            g = permute(w, heads, kv)
        shifted = arch.startswith("gemma") and arch != "gemma4" and hf.endswith("norm.weight")
        if shifted:
            g = w + 1.0
        if hf.endswith("shared_expert_gate.weight"):
            g = w[0]  # the converter drops dimensions of 1
        kind = "attn" if "self_attn" in hf else "ffn" if ("mlp" in hf or ".experts." in hf) and not hf.endswith("gate.weight") else "output" if hf == "lm_head.weight" else None
        qtype = types.get(kind) if w.ndim >= 2 and kind is not None and not hf.endswith("norm.weight") else None
        if qtype is None:
            writer.add_tensor(gguf_name(arch, hf), g)
            back = g
        else:
            q = quants.quantize(g, qtype)
            writer.add_tensor(gguf_name(arch, hf), q, raw_dtype=qtype)
            back = quants.dequantize(q, qtype).reshape(g.shape)
        # Back to Hugging Face's order and values.
        if arch == "llama" and hf.endswith("q_proj.weight"):
            back = unpermute(back, heads)
        elif arch == "llama" and hf.endswith("k_proj.weight"):
            back = unpermute(back, kv)
        if shifted:
            back = back - 1.0
        back = np.ascontiguousarray(back.reshape(w.shape).astype(np.float32))
        if isinstance(names[hf], dict):
            ref.update({names[hf][e]: back[e].copy() for e in names[hf]})
        else:
            ref[names[hf]] = back
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    d = os.path.join(OUT, f"{name}_ref")
    os.makedirs(d, exist_ok=True)
    save_file(ref, os.path.join(d, "model.safetensors"))
    json.dump(config, open(os.path.join(d, "config.json"), "w"), indent=1)
    print(name, os.path.getsize(path), "bytes")


def random_kquant_blocks(rng, rows, cols, qtype):
    """Random blocks of a k-quant with finite, small f16 scales; their values by gguf-py."""
    halves = {T.Q2_K: [80, 82], T.Q3_K: [108], T.Q4_K: [0, 2], T.Q5_K: [0, 2], T.Q6_K: [208]}[qtype]
    values, size = 256, {T.Q2_K: 84, T.Q3_K: 110, T.Q4_K: 144, T.Q5_K: 176, T.Q6_K: 210}[qtype]
    n = rows * cols // values
    raw = rng.integers(0, 256, size=(n, size), dtype=np.uint8)
    for at in halves:
        raw[:, at:at + 2] = rng.uniform(-0.02, 0.02, size=n).astype(np.float16).view(np.uint8).reshape(n, 2)
    return raw.reshape(rows, cols // values * size)


def qwen3k():
    """A Qwen3 with rows of 256, its matrices random k-quant blocks."""
    rng = np.random.default_rng(3)
    d, ff, heads, kv, hd, vocab = 256, 512, 4, 2, 64, 96
    config = {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "vocab_size": vocab,
              "hidden_size": d, "intermediate_size": ff, "num_hidden_layers": 1, "num_attention_heads": heads,
              "num_key_value_heads": kv, "head_dim": hd, "rms_norm_eps": 1e-6, "max_position_embeddings": 64,
              "rope_theta": 1000000.0, "tie_word_embeddings": False, "hidden_act": "silu"}
    path = os.path.join(OUT, "qwen3k.gguf")
    writer = GGUFWriter(path, "qwen3")
    metadata(writer, "qwen3", config, 1)
    types = [T.Q2_K, T.Q3_K, T.Q4_K, T.Q5_K, T.Q6_K]
    shapes = {"self_attn.q_proj": (heads * hd, d), "self_attn.k_proj": (kv * hd, d), "self_attn.v_proj": (kv * hd, d),
              "self_attn.o_proj": (d, heads * hd), "mlp.gate_proj": (ff, d), "mlp.up_proj": (ff, d),
              "mlp.down_proj": (d, ff)}
    k = 0
    tensors = {"model.embed_tokens.weight": (rng.standard_normal((vocab, d)) * 0.5).astype(np.float16)}
    for layer in range(1):
        for part, (r, c) in shapes.items():
            tensors[f"model.layers.{layer}.{part}.weight"] = (types[k % 5], r, c)
            k += 1
        for norm, n in [("input_layernorm", d), ("post_attention_layernorm", d), ("self_attn.q_norm", hd),
                        ("self_attn.k_norm", hd)]:
            tensors[f"model.layers.{layer}.{norm}.weight"] = (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)
    tensors["model.norm.weight"] = (1.0 + 0.1 * rng.standard_normal(d)).astype(np.float32)
    tensors["lm_head.weight"] = (T.Q6_K, vocab, d)
    for hf, t in tensors.items():
        if isinstance(t, tuple):
            qtype, r, c = t
            writer.add_tensor(gguf_name("qwen3", hf), random_kquant_blocks(rng, r, c, qtype), raw_dtype=qtype)
        else:
            writer.add_tensor(gguf_name("qwen3", hf), t)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print("qwen3k", os.path.getsize(path), "bytes")


QWEN35 = {
    "linear_attn.in_proj_qkv.weight": "attn_qkv.weight", "linear_attn.in_proj_z.weight": "attn_gate.weight",
    "linear_attn.in_proj_b.weight": "ssm_beta.weight", "linear_attn.in_proj_a.weight": "ssm_alpha.weight",
    "linear_attn.conv1d.weight": "ssm_conv1d.weight", "linear_attn.A_log": "ssm_a",
    "linear_attn.dt_bias": "ssm_dt.bias", "linear_attn.norm.weight": "ssm_norm.weight",
    "linear_attn.out_proj.weight": "ssm_out.weight", "post_attention_layernorm.weight": "post_attention_norm.weight",
    "mlp.experts.gate_proj": "ffn_gate_exps.weight", "mlp.experts.up_proj": "ffn_up_exps.weight",
    "mlp.experts.down_proj": "ffn_down_exps.weight",
}


def quantize(w, t):
    """gguf-py's quantizers, and IQ4_NL's and NVFP4's layouts rounded to nearest."""
    runs = lambda n: w.reshape(-1, n)
    if t == T.IQ4_NL:
        table = np.array(quants.IQ4_NL.kvalues, dtype=np.float32)
        g = runs(32)
        d = (np.abs(g).max(-1, keepdims=True) / 113).astype(np.float16)
        q = np.abs(g[..., None] / d[..., None].astype(np.float32) - table).argmin(-1).astype(np.uint8)
        return np.concatenate([d.view(np.uint8), q[:, :16] | q[:, 16:] << 4], axis=1).reshape(w.shape[0], -1)
    if t == T.NVFP4:
        values = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
        g = w.reshape(-1, 4, 16)
        code = quants.NVFP4.fp32_to_ue4m3(np.abs(g).max(-1) / 6)
        d = quants.NVFP4.ue4m3_to_fp32(code) * 2  # half of it is there for doubled values
        q = np.abs(np.abs(g)[..., None] / d[..., None, None] - values).argmin(-1).astype(np.uint8)
        q |= np.where(g < 0, 8, 0).astype(np.uint8)
        return np.concatenate([code, (q[..., :8] | q[..., 8:] << 4).reshape(-1, 32)], axis=1).reshape(w.shape[0], -1)
    return quants.quantize(w, t)


def qwen35(name, src, arch, types, merged):
    """Qwen3.5 as llama.cpp's _LinearAttentionVReorderBase writes it: the value heads of its linear layers from
    [key head 0's, key head 1's, ...] to [the first of each, the second of each, ...], -exp(A_log), norms with 1
    added but the linear layers' own; `merged` as newer converters do, q, k and v over the gate and b over a."""
    config = json.load(open(os.path.join(HERE, src, "config.json")))
    tied = config.get("tie_word_embeddings", False)
    config = {**config.get("text_config", config), "tie_word_embeddings": tied}
    at = "model.language_model."
    tensors = {k.replace(at, "model."): v for k, v in load_file(os.path.join(HERE, src, "model.safetensors")).items()
               if "visual" not in k}
    nk, nv = config["linear_num_key_heads"], config["linear_num_value_heads"]
    dk, dv = config["linear_key_head_dim"], config["linear_value_head_dim"]

    def order(n, head):
        """The rows (or columns) in llama.cpp's order, past the first ones that are no value heads'."""
        first = n - nv * head
        tiled = np.arange(nv * head).reshape(nk, nv // nk, head).swapaxes(0, 1).reshape(-1)
        return np.concatenate([np.arange(first), first + tiled])

    path = os.path.join(OUT, f"{name}.gguf")
    writer = GGUFWriter(path, arch)
    metadata(writer, arch, config, config["num_hidden_layers"])
    writer.add_ssm_conv_kernel(config["linear_conv_kernel_dim"])
    writer.add_ssm_state_size(dk)
    writer.add_ssm_group_count(nk)
    writer.add_ssm_time_step_rank(nv)
    writer.add_ssm_inner_size(nv * dv)
    writer.add_full_attention_interval(4)
    writer.add_rope_dimension_count(int(config["head_dim"] * config["rope_parameters"]["partial_rotary_factor"]))
    ref, out = {}, {}
    for hf, w in tensors.items():
        w = w.astype(np.float32)
        rest = hf.split(".", 3)[-1]
        gguf = f"blk.{hf.split('.')[2]}.{QWEN35[rest]}" if rest in QWEN35 else None
        if rest == "mlp.experts.gate_up_proj":  # two tensors there
            half = w.shape[1] // 2
            parts = [(f"blk.{hf.split('.')[2]}.ffn_{k}_exps.weight", v) for k, v in (("gate", w[:, :half]), ("up", w[:, half:]))]
        else:
            parts = [(gguf or gguf_name(arch, hf), w)]
        backs = []
        for gguf, g in parts:
            rows = cols = None
            if "linear_attn" in rest and not rest.endswith("norm.weight"):
                if rest.endswith("out_proj.weight"):
                    cols = order(g.shape[1], dv)
                else:
                    rows = order(g.shape[0], dv if g.shape[0] >= nv * dv else 1)
            g = g[rows] if rows is not None else g[:, cols] if cols is not None else g
            shifted = hf.endswith("norm.weight") and "linear_attn" not in hf
            if rest.endswith("A_log"):
                g = -np.exp(g)
            elif rest.endswith("conv1d.weight"):
                g = g.squeeze(1)
            elif shifted:
                g = g + 1.0
            elif hf.endswith("shared_expert_gate.weight"):
                g = g[0]
            kind = next((k for k in types if k in gguf), None) if g.ndim >= 2 and "conv1d" not in gguf else None
            if kind is None or "gate_inp" in gguf:
                out[gguf], back = (g, None), g
            else:
                q = quantize(g, types[kind])
                out[gguf], back = (q, types[kind]), quants.dequantize(q, types[kind]).reshape(g.shape)
            if rest.endswith("A_log"):
                back = np.log(-back)
            elif shifted:
                back = back - 1.0
            back = back.reshape(w.shape if len(parts) == 1 else (w.shape[0], -1, w.shape[2]))
            if rows is not None:
                back = back[np.argsort(rows)]
            elif cols is not None:
                back = back[:, np.argsort(cols)]
            backs.append(back)
        ref[hf] = np.ascontiguousarray(np.concatenate(backs, axis=1) if len(backs) > 1 else backs[0]).astype(np.float32)
    if merged:
        for gguf in [g for g in out if g.endswith(("attn_qkv.weight", "ssm_beta.weight"))]:
            layer = gguf.rsplit(".", 2)[0]
            second, both = ("attn_gate", "attn_qkv_gate") if "qkv" in gguf else ("ssm_alpha", "ssm_beta_alpha")
            (a, t), (b, _) = out.pop(gguf), out.pop(f"{layer}.{second}.weight")
            out[f"{layer}.{both}.weight"] = (np.concatenate([a, b]), t)
    for gguf, (g, t) in out.items():
        writer.add_tensor(gguf, g) if t is None else writer.add_tensor(gguf, g, raw_dtype=t)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    d = os.path.join(OUT, f"{name}_ref")
    os.makedirs(d, exist_ok=True)
    save_file(ref, os.path.join(d, "model.safetensors"))
    json.dump(config, open(os.path.join(d, "config.json"), "w"), indent=1)
    print(name, os.path.getsize(path), "bytes")


def main():
    # One type for each matrix a layer's stack is made of, and two.
    qwen35("qwen35", "tiny_qwen35", "qwen35", {"attn_qkv": T.Q5_0, "attn_gate": T.Q8_0, "ssm_out": T.Q4_0, "attn": T.Q8_0, "ffn": T.Q5_1}, False)
    qwen35("qwen35merged", "tiny_qwen35", "qwen35", {"attn": T.Q8_0, "ssm": T.Q8_0, "ffn": T.Q4_0}, True)
    qwen35("qwen35moe", "tiny_qwen35_moe", "qwen35moe", {"attn": T.Q8_0, "ssm": T.Q8_0, "ffn": T.Q8_0, "output": T.Q8_0}, False)
    # As the published Q4_K_M and "UD" files: no two matrices of a stack alike, alpha and beta as values.
    qwen35("qwen35mixed", "tiny_qwen35", "qwen35", {
        "attn_qkv": T.Q5_1, "attn_gate": T.IQ4_NL, "attn_q": T.Q8_0, "attn_k": T.NVFP4, "attn_v": T.Q5_0,
        "attn_output": T.Q4_0, "ssm_out": T.IQ4_NL, "ffn_gate": T.IQ4_NL, "ffn_up": T.NVFP4, "ffn_down": T.Q4_1}, False)
    if sys.argv[1:] == ["qwen35"]:
        return
    for name, (src, arch, types) in FAMILIES.items():
        config = json.load(open(os.path.join(HERE, src, "config.json")))
        config = config.get("text_config", config)
        if arch == "gemma2":
            # llama.cpp scales Gemma 2's queries by the head size (27B's by
            # hidden / heads): the reference is the model the GGUF holds.
            config["query_pre_attn_scalar"] = config["head_dim"]
        if arch == "qwen3moe":
            # llama.cpp normalizes the kept probabilities whatever the model.
            config["norm_topk_prob"] = True
        tensors = load_file(os.path.join(HERE, src, "model.safetensors"))
        if name == "gemma4":  # the language model alone
            at = "model.language_model."
            tensors = {k.replace(at, "model."): v for k, v in tensors.items() if k.startswith(at)}
        write(name, arch, config, tensors, types)
    qwen3k()


if __name__ == "__main__":
    main()
