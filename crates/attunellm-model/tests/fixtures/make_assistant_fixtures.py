"""Gemma 4's assistants: two tiny models with one each, and what transformers'
SinglePositionMultiTokenCandidateGenerator drafts after every token of a text
(CPU, float32, eager attention).

  tiny_assisted_small/   as E2B: shared keys and values, per-layer inputs
  tiny_assistant_small/  which chooses among the tokens of 3 of 12 clusters
  tiny_assisted_large/   as 31B: fewer key heads in the full-attention layers,
                         whose values are their keys
  tiny_assistant_large/  which chooses among all tokens
  tiny_assistant_ref.json   the text, and 4 drafted tokens after each place

    python make_assistant_fixtures.py   (torch, transformers 5)
"""

import json
import pathlib
import shutil

import torch
import transformers
from transformers.generation.candidate_generator import SinglePositionMultiTokenCandidateGenerator

HERE = pathlib.Path(__file__).parent
WINDOW, GUESSES = 8, 4
torch.set_grad_enabled(False)


def text(hidden, layers, **more):
    full = dict(
        vocab_size=96, hidden_size=hidden, intermediate_size=64, num_hidden_layers=len(layers), num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=128, rms_norm_eps=1e-6, bos_token_id=2,
        hidden_activation="gelu_pytorch_tanh", eos_token_id=1, pad_token_id=0, sliding_window=WINDOW,
        layer_types=[dict(s="sliding_attention", f="full_attention")[t] for t in layers], global_head_dim=32,
        final_logit_softcapping=None, hidden_size_per_layer_input=0, vocab_size_per_layer_input=0)
    return transformers.Gemma4TextConfig(**{**full, **more})


def init(model, seed):
    torch.manual_seed(seed)
    for name, p in model.named_parameters():
        if "norm" in name:
            torch.nn.init.normal_(p, 1.0, 0.3)
        else:
            torch.nn.init.normal_(p, std=0.05 if "embed_tokens" in name else 0.2)
    for name, b in model.named_buffers():
        if name.endswith("layer_scalar"):
            b.fill_(0.8)
        if name.endswith("token_ordering"):
            b.copy_(torch.randperm(len(b)))
    return model.float().eval()


def save(model, name):
    out = HERE / name
    shutil.rmtree(out, ignore_errors=True)
    model.save_pretrained(out)
    (out / "generation_config.json").unlink(missing_ok=True)


def drafts(target, assistant, ids):
    """After each token but the last, which the next one of `ids` follows."""
    made = []
    for t in range(len(ids) - 1):
        # As it goes while answering: the last token by itself, so that the
        # layers that slide give a window of keys and values.
        cache = transformers.DynamicCache(config=target.config)
        if t:
            target(input_ids=torch.tensor([ids[:t]]), cache=cache)
        out = target(input_ids=torch.tensor([ids[t:t + 1]]), cache=cache, output_hidden_states=True,
                     return_shared_kv_states=True)
        settings = transformers.GenerationConfig(max_length=1000)
        assistant.generation_config.num_assistant_tokens = GUESSES
        g = SinglePositionMultiTokenCandidateGenerator(assistant, target.get_input_embeddings(), settings)
        found, _ = g.get_candidates(torch.tensor([ids[:t + 2]]), {}, out, False, 0)
        made.append(found[0, t + 2:].tolist())
    return made


def main():
    eager = dict(attn_implementation="eager")
    ids = [2] + [(11 * i + 5) % 90 + 3 for i in range(20)]
    ref = dict(versions={m.__name__: m.__version__ for m in (torch, transformers)}, text=ids)
    small = text(48, "ssfssfssf", num_key_value_heads=1, num_kv_shared_layers=3, hidden_size_per_layer_input=16,
                 vocab_size_per_layer_input=96)
    large = text(48, "ssfssf", num_global_key_value_heads=1, attention_k_eq_v=True)
    for name, config, more, own in [
            ("small", small, dict(use_ordered_embeddings=True, num_centroids=12, centroid_intermediate_top_k=3),
             dict(num_key_value_heads=1)),
            ("large", large, {}, dict(num_global_key_value_heads=1, attention_k_eq_v=True))]:
        target = init(transformers.Gemma4ForCausalLM._from_config(config, **eager), 3)
        assistant = init(transformers.Gemma4AssistantForCausalLM._from_config(transformers.Gemma4AssistantConfig(
            text_config=text(32, "ssf", num_kv_shared_layers=3, **own), backbone_hidden_size=48, **more), **eager), 4)
        save(target, f"tiny_assisted_{name}")
        save(assistant, f"tiny_assistant_{name}")
        ref[name] = drafts(target, assistant, ids)
        print(name, ref[name])
    (HERE / "tiny_assistant_ref.json").write_text(json.dumps(ref, indent=1))


main()
