"""A Hima checkpoint (github.com/Prahaladha-Reddy/hima, Prahaladha/hima on
Hugging Face) as a model folder AttuneLLM reads.

    python tools/convert_hima.py OUT_DIR                       # the newest checkpoint
    python tools/convert_hima.py OUT_DIR --step 140000         # a chosen one
    python tools/convert_hima.py OUT_DIR --checkpoint DIR      # model.pt, config.json, pieces.json

A Hima checkpoint is a PyTorch state dict (model.pt) of the ears (Qwen3-ASR's
audio tower), the bridge, the learned "now write" vector and the writer
(Gemma 3 270M), with the run's config.json. The folder written has:

  config.json        model_type "hima": the ears' audio_config (from
                     Qwen/Qwen3-ASR-1.7B-hf), the writer's text_config, and
                     how Hima writes (bridge width, pieces per frame, ...)
  model.safetensors  audio_tower.*, bridge.linear_1/linear_2/norm.*,
                     now_write, language_model.* (vote.* kept, unused)
  tokenizer.json     the writer's

Needs torch, safetensors and huggingface_hub; no GPU.
"""
import argparse
import json
import os
import re
import shutil

REPO = "Prahaladha/hima"
RUN = "full"
EARS = "Qwen/Qwen3-ASR-1.7B-hf"


def rename(key):
    """A Hima state-dict key -> AttuneLLM's, or None to leave it out."""
    rules = [
        (r"^ears\.", "audio_tower."),
        (r"^head\.bridge\.layers\.0\.", "bridge.linear_1."),
        (r"^head\.bridge\.layers\.2\.", "bridge.linear_2."),
        (r"^head\.bridge\.layers\.3\.", "bridge.norm."),
        (r"^head\.now_write$", "now_write"),
        (r"^head\.writer\.model\.", "language_model."),
        (r"^head\.writer\.lm_head\.weight$", "lm_head.weight"),
        (r"^vote\.", "vote."),
    ]
    for pattern, new in rules:
        if re.search(pattern, key):
            return re.sub(pattern, new, key)
    raise KeyError(f"unexpected key {key}")


def convert(state, ears_config, writer_config, train, out_dir, tokenizer_json=None, source=None):
    """Writes the folder from a state dict and the two models' configs."""
    import torch
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    tensors = {}
    for key, value in state.items():
        new = rename(key)
        if new == "lm_head.weight" and writer_config.get("tie_word_embeddings", True):
            continue  # the same numbers as the token table
        tensors[new] = value.detach().to(torch.float32).contiguous().clone()
    save_file(tensors, os.path.join(out_dir, "model.safetensors"))
    config = {
        "model_type": "hima",
        "audio_config": ears_config,
        "text_config": writer_config,
        "bridge_hidden": train.get("bridge_hidden", 1024),
        "pieces_per_frame": 1.5,
        "most_pieces": 512,
        # Rows of the prompt that the sound fills: the writer's padding token,
        # replaced before the writer reads it.
        "audio_token_id": writer_config.get("pad_token_id", 0),
        "bos_token_id": writer_config["bos_token_id"],
        "eos_token_id": writer_config["eos_token_id"],
        "source": source or {},
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    if tokenizer_json:
        shutil.copy(tokenizer_json, os.path.join(out_dir, "tokenizer.json"))
    return config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--step", type=int, help="checkpoint step (default: the newest)")
    ap.add_argument("--checkpoint", help="a folder with model.pt, config.json and pieces.json")
    args = ap.parse_args()
    import torch
    from huggingface_hub import hf_hub_download

    if args.checkpoint:
        files = {f: os.path.join(args.checkpoint, f) for f in ("config.json", "model.pt")}
        step = None
    else:
        step = args.step
        if step is None:
            with open(hf_hub_download(REPO, "config.json"), encoding="utf-8") as f:
                step = int(json.load(f)["newest_step"])
        files = {f: hf_hub_download(REPO, f"{RUN}/step_{step}/{f}") for f in ("config.json", "model.pt")}
    run = json.load(open(files["config.json"], encoding="utf-8"))
    ears = json.load(open(hf_hub_download(EARS, "config.json")))["audio_config"]
    writer = run["writer"]
    writer_config = json.load(open(hf_hub_download(writer, "config.json")))
    tokenizer = hf_hub_download(writer, "tokenizer.json")
    state = torch.load(files["model.pt"], map_location="cpu", weights_only=True)
    config = convert(state, ears, writer_config, run["train"], args.out_dir, tokenizer,
                     {"repo": REPO, "run": RUN, "step": step, "ears": EARS, "writer": writer})
    print("wrote", args.out_dir, "with", len(config["audio_config"]), "audio settings")


if __name__ == "__main__":
    main()
