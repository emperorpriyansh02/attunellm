"""A greedy reference for any model folder, from Hugging Face transformers in
float32, for tests/reference_model.rs.

    python make_reference.py MODEL_DIR OUT.json [--device cpu|cuda] [--new 32]

Each prompt is tokenized as transformers does, then extended one token at a
time by the most likely next token (a plain loop over the model with its
KV cache, so end-of-sequence is chosen like any other token and never
stops it). Writes the model name, versions, and per prompt its ids and the
new ids.
"""

import argparse
import json
import os
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time,",
    "The three primary colors are",
    "1, 2, 3, 4,",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--new", type=int, default=32)
    ap.add_argument("--name", default=None)
    ap.add_argument("--raw-tokenizer", action="store_true",
                    help="read tokenizer.json as-is (for hand-made test tokenizers), not the "
                         "tokenizer class transformers picks for the model type")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    if a.raw_tokenizer:
        tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(a.model_dir, "tokenizer.json"))
    else:
        tok = AutoTokenizer.from_pretrained(a.model_dir)
    # A model with a vision tower (Qwen3.5) runs as a whole: its text model
    # alone would read the text config's tie_word_embeddings, not the top
    # level's that the checkpoint was saved with.
    with open(os.path.join(a.model_dir, "config.json")) as f:
        vision = "vision_config" in json.load(f)
    if vision:
        from transformers import AutoModelForImageTextToText as Auto
    else:
        Auto = AutoModelForCausalLM
    model = Auto.from_pretrained(a.model_dir, dtype=torch.float32,
                                 attn_implementation="eager").to(a.device).eval()
    items = []
    start = time.time()
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt").input_ids.to(a.device)
        out = model(ids, use_cache=True)
        cache = out.past_key_values
        new = []
        nxt = int(out.logits[0, -1].argmax())
        for _ in range(a.new):
            new.append(nxt)
            out = model(torch.tensor([[nxt]], device=a.device), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
        items.append({"prompt": p, "prompt_ids": ids[0].tolist(), "generated_ids": new,
                      "text": tok.decode(new)})
        print(repr(p), "->", repr(tok.decode(new)), flush=True)
    ref = {"model": a.name or os.path.basename(os.path.normpath(a.model_dir)), "dtype": "float32",
           "device": a.device, "max_new_tokens": a.new, "seconds": round(time.time() - start, 1),
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
           "items": items}
    with open(a.out, "w") as f:
        json.dump(ref, f, indent=1)


if __name__ == "__main__":
    main()
