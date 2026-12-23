"""A greedy reference for any model folder, from Hugging Face transformers in
float32, for tests/reference_model.rs.

    python make_reference.py MODEL_DIR OUT.json [--device cpu|cuda|auto] [--new 32]
        [--chat [--long-tokens 1200]] [--dtype float32|float16|bfloat16]

--device auto spreads the model over every GPU (and the CPU if need be), for
a model one GPU cannot hold; --dtype float16 or bfloat16 is for a model
whose float32 copy no machine here holds.

Each prompt is tokenized as transformers does, then extended one token at a
time by the most likely next token (a plain loop over the model with its
KV cache, so end-of-sequence is chosen like any other token and never
stops it). Writes the model name, versions, and per prompt its ids and the
new ids.

With --chat the prompts are chat messages through the model's chat template
(apply_chat_template, no special tokens added): an English question, code,
maths, Hindi, and a long prompt of about --long-tokens tokens (past a
sliding window) that asks about one of its first lines.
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

def chat_text(tok, messages):
    """The chat template's text for `messages`, thinking off where the
    template has the switch (Qwen3)."""
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


CHAT = [
    ("english", "Why is the sky blue? Answer in three sentences."),
    ("code", "Write a Python function is_palindrome(s) that ignores case, spaces and punctuation, "
             "and show two example calls."),
    ("maths", "A shop sells pencils at 7 rupees each and notebooks at 45 rupees each. Riya buys 6 "
              "pencils and 3 notebooks and pays with a 500 rupee note. How much change does she get? "
              "Show each step."),
    ("hindi", "भारत में मानसून का मौसम किसानों के लिए क्यों महत्वपूर्ण है? तीन वाक्यों में उत्तर दीजिए।"),
]
NAMES = ["Asha", "Ravi", "Meera", "John", "Fatima", "Wei", "Lucia", "Kofi", "Anil", "Sara", "Tomas", "Priya"]
TITLES = ["The Blue Lantern", "Rivers of Salt", "A Quiet Engine", "The Glass Orchard", "Seven Winters",
          "Paper Moons", "The Last Ferry", "Songs of the Delta", "Iron and Ivy", "The Silent Map"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def long_prompt(tok, tokens):
    """Library records until the text has about `tokens` tokens, then a
    question about the third record (far behind a sliding window)."""
    lines, i = [], 0
    while True:
        i += 1
        name, title = NAMES[(i * 7) % len(NAMES)], TITLES[(i * 3) % len(TITLES)]
        line = (f"Record {i}: {name} borrowed \"{title}\" from shelf {chr(65 + i % 6)}{i % 9 + 1} on "
                f"{i % 28 + 1} {MONTHS[i % 12]} and returned it after {i % 19 + 2} days.")
        lines.append(line)
        if len(tok("\n".join(lines)).input_ids) >= tokens:
            break
    return ("Here are a library's lending records.\n\n" + "\n".join(lines) +
            "\n\nAccording to Record 3, who borrowed which book, from which shelf, and for how many days?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--new", type=int, default=32)
    ap.add_argument("--name", default=None)
    ap.add_argument("--chat", action="store_true", help="chat prompts through the chat template")
    ap.add_argument("--long-tokens", type=int, default=1200)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--text-only", action="store_true",
                    help="a model with other towers (Gemma 3 4B, Gemma 4): its language model alone, "
                         "read from model.language_model.* (what AttuneLLM runs; less memory)")
    ap.add_argument("--prompts-only", action="store_true",
                    help="write the prompts and their ids, without a model (tests/chat_template.rs)")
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
    if a.prompts_only:
        model, first = None, a.device
    elif a.text_only and vision:
        from transformers import AutoConfig
        top = AutoConfig.from_pretrained(a.model_dir)
        text = top.text_config
        text.tie_word_embeddings = getattr(top, "tie_word_embeddings", text.tie_word_embeddings)
        model = AutoModelForCausalLM.from_pretrained(
            a.model_dir, config=text, dtype=dtype, attn_implementation="eager",
            key_mapping={r"^model\.language_model\.": "model.", r"^language_model\.model\.": "model."},
            **({"device_map": "auto"} if a.device == "auto" else {}),
        ).eval()
        if a.device != "auto":
            model = model.to(a.device)
        first = next(model.parameters()).device
    elif a.device == "auto":
        model = Auto.from_pretrained(a.model_dir, dtype=dtype, attn_implementation="eager",
                                     device_map="auto").eval()
        first = next(model.parameters()).device
    else:
        model = Auto.from_pretrained(a.model_dir, dtype=dtype,
                                     attn_implementation="eager").to(a.device).eval()
        first = a.device
    if a.chat:
        prompts = [(name, [{"role": "user", "content": text}]) for name, text in CHAT]
        prompts.append(("long", [{"role": "user", "content": long_prompt(tok, a.long_tokens)}]))
    else:
        prompts = [(None, p) for p in PROMPTS]
    items = []
    start = time.time()
    for name, p in prompts:
        item = {}
        if a.chat:
            item = {"name": name, "messages": p}
            p = chat_text(tok, p)
            # The chat template's text already holds its special tokens.
            ids = tok(p, add_special_tokens=False, return_tensors="pt").input_ids.to(first)
        else:
            ids = tok(p, return_tensors="pt").input_ids.to(first)
        if model is None:
            item.update({"prompt": p, "prompt_ids": ids[0].tolist()})
            items.append(item)
            continue
        # Only the last position's logits: a 4,600-token prompt's whole logits
        # over 256k tokens would take 4.4 GB.
        out = model(ids, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        new = []
        nxt = int(out.logits[0, -1].argmax())
        for _ in range(a.new):
            new.append(nxt)
            out = model(torch.tensor([[nxt]], device=first), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
        item.update({"prompt": p, "prompt_ids": ids[0].tolist(), "generated_ids": new,
                     "text": tok.decode(new)})
        items.append(item)
        print(name, len(item["prompt_ids"]), repr(p[-80:]), "->", repr(tok.decode(new)), flush=True)
    ref = {"model": a.name or os.path.basename(os.path.normpath(a.model_dir)), "dtype": a.dtype,
           "chat": a.chat,
           "device": a.device, "max_new_tokens": a.new, "seconds": round(time.time() - start, 1),
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
           "items": items}
    with open(a.out, "w") as f:
        json.dump(ref, f, indent=1)


if __name__ == "__main__":
    main()
