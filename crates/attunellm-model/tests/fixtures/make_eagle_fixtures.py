"""Slice 21 references: a tiny random EAGLE-3 head for tiny_llama, and what it
drafts, worked out with plain PyTorch (CPU, float32) after vLLM's
llama_eagle3.py.

  tiny_eagle/          the head: config.json, model.safetensors
  tiny_eagle_ref.json  a text, and for each place in it that has a token after
                       it, the four tokens the head drafts there

Run with any Python that has torch, transformers and safetensors, after
make_fixtures.py:
    python make_eagle_fixtures.py
"""

import json
import os

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False)
torch.manual_seed(21)
model = AutoModelForCausalLM.from_pretrained(os.path.join(HERE, "tiny_llama"), dtype=torch.float32)
D, V, LAYERS = model.config.hidden_size, model.config.vocab_size, model.config.num_hidden_layers
HEADS, KV_HEADS, DIM, FF, CHOICES, EPS, THETA = 4, 2, 8, 48, 40, 1e-6, 10_000.0
STATES = [0, 1, LAYERS]
DRAFT = 4

config = {
    "architectures": ["LlamaForCausalLMEagle3"], "model_type": "llama", "hidden_size": D,
    "intermediate_size": FF, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS,
    "head_dim": DIM, "num_hidden_layers": 1, "rms_norm_eps": EPS, "rope_theta": THETA,
    "vocab_size": V, "draft_vocab_size": CHOICES,
    "eagle_config": {"eagle_aux_hidden_state_layer_ids": STATES},
}
rand = lambda *shape: torch.randn(shape) / shape[-1] ** 0.5
L = "midlayer."
chosen = torch.randperm(V)[:CHOICES].sort().values
w = {
    "fc.weight": rand(D, 3 * D), "norm.weight": torch.rand(D) + 0.5, "lm_head.weight": rand(CHOICES, D) * 4,
    L + "self_attn.q_proj.weight": rand(HEADS * DIM, 2 * D), L + "self_attn.k_proj.weight": rand(KV_HEADS * DIM, 2 * D),
    L + "self_attn.v_proj.weight": rand(KV_HEADS * DIM, 2 * D), L + "self_attn.o_proj.weight": rand(D, HEADS * DIM),
    L + "mlp.gate_proj.weight": rand(FF, D), L + "mlp.up_proj.weight": rand(FF, D), L + "mlp.down_proj.weight": rand(D, FF),
    L + "input_layernorm.weight": torch.rand(D) + 0.5, L + "hidden_norm.weight": torch.rand(D) + 0.5,
    L + "post_attention_layernorm.weight": torch.rand(D) + 0.5,
    "d2t": chosen - torch.arange(CHOICES),
}


def norm(x, name):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS) * w[name + ".weight"]


def linear(x, name):
    return F.linear(x, w[name + ".weight"])


def rotate(x, positions):  # heads, rows, DIM
    angle = positions[:, None].float() / THETA ** (torch.arange(0, DIM, 2).float() / DIM)
    angle = torch.cat([angle, angle], -1)
    half = DIM // 2
    return x * angle.cos() + torch.cat([-x[..., half:], x[..., :half]], -1) * angle.sin()


def layer(e, h, positions, cache, before):
    rows = len(positions)
    state = norm(h, L + "hidden_norm")
    residual = state if before else h
    x = torch.cat([norm(e, L + "input_layernorm"), state], -1)
    part = lambda name, n: linear(x, L + "self_attn." + name).view(rows, n, DIM).transpose(0, 1)
    q = rotate(part("q_proj", HEADS), positions)
    k = torch.cat([cache[0], rotate(part("k_proj", KV_HEADS), positions)], 1)
    v = torch.cat([cache[1], part("v_proj", KV_HEADS)], 1)
    many = lambda t: t.repeat_interleave(HEADS // KV_HEADS, 0)
    total = k.shape[1]
    mask = torch.ones(rows, total, dtype=torch.bool).tril(total - rows)
    a = F.scaled_dot_product_attention(q[None], many(k)[None], many(v)[None], attn_mask=mask)[0]
    h = residual + linear(a.transpose(0, 1).reshape(rows, -1), L + "self_attn.o_proj")
    y = norm(h, L + "post_attention_layernorm")
    y = F.silu(linear(y, L + "mlp.gate_proj")) * linear(y, L + "mlp.up_proj")
    return h + linear(y, L + "mlp.down_proj"), (k, v)


def pick(h):
    return chosen[linear(norm(h, "norm"), "lm_head").argmax(-1)]


text = [int(t) for t in torch.randint(0, V, (24,))]
embed = model.model.embed_tokens.weight
# What layer i reads; the last one's output before the final norm comes from a hook.
seen = {}
model.model.norm.register_forward_pre_hook(lambda _, x: seen.update(last=x[0][0]))
states = model(torch.tensor([text]), output_hidden_states=True).hidden_states
states = [seen["last"] if i == LAYERS else states[i][0] for i in STATES]


def drafts(before):
    h = linear(torch.cat(states, -1), "fc")
    empty = torch.zeros(KV_HEADS, 0, DIM)
    n = len(text) - 1
    out, cache = layer(embed[text[1:]], h[:n], torch.arange(n), (empty, empty), before)
    found = []
    for t in range(n):
        guess, state, c = [int(pick(out[t : t + 1])[0])], out[t : t + 1], (cache[0][:, : t + 1], cache[1][:, : t + 1])
        for j in range(1, DRAFT):
            state, c = layer(embed[guess[-1:]], state, torch.tensor([t + j]), c, before)
            guess.append(int(pick(state)[0]))
        found.append(guess)
    return found


os.makedirs(os.path.join(HERE, "tiny_eagle"), exist_ok=True)
save_file({k: v.contiguous() for k, v in w.items()}, os.path.join(HERE, "tiny_eagle", "model.safetensors"))
with open(os.path.join(HERE, "tiny_eagle", "config.json"), "w") as f:
    json.dump(config, f, indent=1)
ref = {"text": text, "drafts": drafts(False), "drafts_norm_before_residual": drafts(True), "torch": torch.__version__}
with open(os.path.join(HERE, "tiny_eagle_ref.json"), "w") as f:
    json.dump(ref, f)
print(ref["drafts"][:4], len({t for d in ref["drafts"] for t in d}), "different tokens;",
      sum(a != b for a, b in zip(ref["drafts"], ref["drafts_norm_before_residual"])), "of", len(ref["drafts"]), "change with the norm")
