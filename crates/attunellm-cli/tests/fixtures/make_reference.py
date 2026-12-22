"""A greedy reference for any model folder, from Hugging Face transformers in
float32, for tests/reference_model.rs.

    python make_reference.py MODEL_DIR OUT.json [--device cpu|cuda|auto] [--new 32]
        [--chat] [--dtype float32|float16|bfloat16]

--chat uses real chat questions through the model's own chat template
(thinking off where the template has the switch) in place of the plain
prompts; the rendered text is the prompt. --device auto spreads the model
over every GPU (and the CPU if need be), for a model one GPU cannot hold;
--dtype float16 is for a model whose float32 copy no machine here holds.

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

# Real questions: general knowledge, code, arithmetic, explanation, Hindi.
CHAT = [
    "What causes the seasons on Earth? Answer in three sentences.",
    "Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation.",
    "A train travels 180 km in 2.5 hours. What is its average speed in km/h? Show the calculation.",
    "Explain the difference between TCP and UDP to a beginner.",
    "भारत की राजधानी क्या है और वह किस नदी के किनारे बसी है?",
    "Give three tips for writing clear technical documentation.",
    "Summarize the plot of Romeo and Juliet in two sentences.",
]


def chat_text(tok, question):
    messages = [{"role": "user", "content": question}]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--new", type=int, default=32)
    ap.add_argument("--name", default=None)
    ap.add_argument("--chat", action="store_true", help="chat questions through the chat template")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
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
    dtype = getattr(torch, a.dtype)
    if a.device == "auto":
        model = Auto.from_pretrained(a.model_dir, dtype=dtype, attn_implementation="eager",
                                     device_map="auto").eval()
        first = next(model.parameters()).device
    else:
        model = Auto.from_pretrained(a.model_dir, dtype=dtype,
                                     attn_implementation="eager").to(a.device).eval()
        first = a.device
    prompts = [chat_text(tok, q) for q in CHAT] if a.chat else PROMPTS
    items = []
    start = time.time()
    for p in prompts:
        # The chat template's text already holds its special tokens.
        ids = tok(p, return_tensors="pt", add_special_tokens=not a.chat).input_ids.to(first)
        out = model(ids, use_cache=True)
        cache = out.past_key_values
        new = []
        nxt = int(out.logits[0, -1].argmax())
        for _ in range(a.new):
            new.append(nxt)
            out = model(torch.tensor([[nxt]], device=first), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
        items.append({"prompt": p, "prompt_ids": ids[0].tolist(), "generated_ids": new,
                      "text": tok.decode(new)})
        print(repr(p), "->", repr(tok.decode(new)), flush=True)
    ref = {"model": a.name or os.path.basename(os.path.normpath(a.model_dir)), "dtype": a.dtype,
           "chat": a.chat,
           "device": a.device, "max_new_tokens": a.new, "seconds": round(time.time() - start, 1),
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
           "items": items}
    with open(a.out, "w") as f:
        json.dump(ref, f, indent=1)


if __name__ == "__main__":
    main()
