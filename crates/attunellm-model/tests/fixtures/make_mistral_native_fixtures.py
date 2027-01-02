"""The tiny Ministral 3 that sees of make_pixtral_fixtures.py in Mistral's own
format, for attunellm-cli's tests/sight_folder.rs.

tiny_mistral3_sight_native/   params.json, consolidated.safetensors in two
                              files with their index, and the tokenizer's files

Queries and keys have the two values rotary turns together in rows side by
side, as in every file Mistral publishes. Needs torch and safetensors.
"""

import json
import re
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
FROM, OUT = HERE / "tiny_mistral3_sight", HERE / "tiny_mistral3_sight_native"
PARTS = {"q_proj": "wq", "k_proj": "wk", "v_proj": "wv", "o_proj": "wo", "gate_proj": "w1", "down_proj": "w2",
         "up_proj": "w3", "self_attn": "attention", "mlp": "feed_forward", "input_layernorm": "attention_norm",
         "post_attention_layernorm": "ffn_norm"}
WHOLE = {"multi_modal_projector.linear_1": "vision_language_adapter.w_in",
         "multi_modal_projector.linear_2": "vision_language_adapter.w_out",
         "multi_modal_projector.norm": "pre_mm_projector_norm",
         "multi_modal_projector.patch_merger.merging_layer": "patch_merger.merging_layer",
         "language_model.model.embed_tokens": "tok_embeddings", "language_model.model.norm": "norm"}


def side_by_side(w, heads):
    rows, cols = w.shape
    return w.view(heads, 2, rows // heads // 2, cols).transpose(1, 2).reshape(rows, cols).contiguous()


shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir()
config = json.loads((FROM / "config.json").read_text())
text, eye = config["text_config"], config["vision_config"]
tensors = {}
for name, w in load_file(FROM / "model.safetensors").items():
    stem = name.removesuffix(".weight")
    heads = eye["num_attention_heads"] if "vision_tower" in name else text["num_attention_heads"]
    if stem.endswith("k_proj") and "vision_tower" not in name:
        heads = text["num_key_value_heads"]
    if stem.endswith(("q_proj", "k_proj")):
        w = side_by_side(w, heads)
    own = WHOLE.get(stem) or ".".join(PARTS.get(p, p) for p in re.sub(
        "^vision_tower", "vision_encoder", stem.removeprefix("language_model.model.")).split("."))
    tensors[own + ".weight"] = w
rope = text["rope_parameters"]
params = {
    "dim": text["hidden_size"], "n_layers": text["num_hidden_layers"], "head_dim": text["head_dim"],
    "hidden_dim": text["intermediate_size"], "n_heads": text["num_attention_heads"],
    "n_kv_heads": text["num_key_value_heads"], "rope_theta": rope["rope_theta"], "norm_eps": text["rms_norm_eps"],
    "vocab_size": text["vocab_size"], "tied_embeddings": True,
    "max_position_embeddings": text["max_position_embeddings"],
    "llama_4_scaling": {"original_max_position_embeddings": rope["original_max_position_embeddings"],
                        "beta": rope["llama_4_scaling_beta"]},
    "yarn": {"original_max_position_embeddings": rope["original_max_position_embeddings"], "factor": rope["factor"],
             "apply_scale": False, "beta": rope["beta_fast"], "alpha": rope["beta_slow"]},
    "vision_encoder": {
        "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
        "intermediate_size": eye["intermediate_size"], "num_hidden_layers": eye["num_hidden_layers"],
        "num_attention_heads": eye["num_attention_heads"], "mm_projector_id": "patch_merge",
        "spatial_merge_size": config["spatial_merge_size"], "hidden_size": eye["hidden_size"], "num_channels": 3,
        "image_size": eye["image_size"], "max_image_size": eye["image_size"], "patch_size": eye["patch_size"],
        "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": True, "adapter_bias": False},
}
(OUT / "params.json").write_text(json.dumps(params, indent=1))
half, files = len(tensors) // 2, {}
for i, names in enumerate([sorted(tensors)[:half], sorted(tensors)[half:]], 1):
    file = f"consolidated-{i:05}-of-00002.safetensors"
    save_file({n: tensors[n] for n in names}, OUT / file)
    files |= dict.fromkeys(names, file)
(OUT / "consolidated.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": files}))
for file in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"):
    shutil.copy(FROM / file, OUT)
print(sorted(tensors))
