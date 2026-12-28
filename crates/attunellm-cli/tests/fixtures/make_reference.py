"""A greedy reference for any model folder, from Hugging Face transformers in
float32, for tests/reference_model.rs.

    python make_reference.py MODEL_DIR OUT.json [--device cpu|cuda|auto] [--new 32]
        [--chat [--long N] | --prompts FILE] [--prompts-only] [--dtype float32|float16|bfloat16]
        [--gpu-memory 10GiB] [--attn eager|sdpa]

Each prompt is tokenized as transformers does, then extended one token at a
time by the most likely next token (a plain loop over the model with its
KV cache, so end-of-sequence is chosen like any other token and never
stops it). Writes the model name, versions, and per prompt its ids and the
new ids.

With --chat the prompts are chats (English questions, code, maths, Hindi,
two turns) put through the model's own chat template, as
`apply_chat_template(add_generation_prompt=True)` writes and tokenizes
them; each item also keeps the messages and the text. --long N adds a chat
of a document over N tokens and a question about it (for sliding-window
attention). --prompts takes a prompt a line from a file instead (such as
vLLM's tests/prompts/example.txt). --prompts-only writes the prompts without loading the model
(to check a template and tokenizer alone). --device auto spreads the model
over every GPU (and the CPU if need be), for a model one GPU cannot hold;
--dtype float16 is for a model whose float32 copy no machine here holds.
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

CHATS = [
    [{"role": "user", "content": "What is the capital of Australia, and why was it chosen over Sydney and Melbourne?"}],
    [{"role": "user", "content": "Write a Python function that checks whether a string is a palindrome, "
                                 "ignoring case, spaces and punctuation."}],
    [{"role": "user", "content": "A train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. "
                                 "What is its average speed for the whole journey? Show your working."}],
    [{"role": "user", "content": "भारत की राजधानी क्या है? दो वाक्यों में उत्तर दीजिए।"}],
    [{"role": "user", "content": "Give me one word that rhymes with 'light'."},
     {"role": "assistant", "content": "Night."},
     {"role": "user", "content": "Now use both words in a short sentence."}],
]


def long_chat(tok, tokens):
    """A chat over `tokens` tokens: numbered facts about a made-up town, and a
    question whose answer is near the start (beyond a short window)."""
    names = ["Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Ginkgo", "Hazel", "Ivy", "Juniper"]
    facts = ["The town of Lindenford keeps its spare bridge keys in the clock tower, behind the third bell."]
    i = 0
    while len(tok(" ".join(facts)).input_ids) < tokens:
        street = names[i % len(names)]
        facts.append(f"Fact {i + 1}: house {i * 7 % 97 + 1} on {street} Street was painted "
                     f"{['blue', 'green', 'ochre', 'white', 'grey'][i % 5]} in {1900 + i % 120}, "
                     f"and its garden has {i % 13 + 2} apple trees.")
        i += 1
    text = "Read these notes about the town of Lindenford.\n\n" + "\n".join(facts)
    return [{"role": "user", "content": text + "\n\nQuestion: where does Lindenford keep its spare bridge keys, "
                                        "and how many apple trees does house 8 on Birch Street have?"}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--new", type=int, default=32)
    ap.add_argument("--name", default=None)
    ap.add_argument("--chat", action="store_true", help="chats through the model's chat template")
    ap.add_argument("--long", type=int, default=0, help="with --chat, add a chat over this many tokens")
    ap.add_argument("--prompts", default=None, help="a file of prompts, one a line")
    ap.add_argument("--prompts-only", action="store_true", help="write the prompts without running the model")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--attn", default="eager", choices=["eager", "sdpa"],
                    help="sdpa: attention without the whole score matrix, for a prompt too long for "
                         "eager attention's memory (Mistral 7B v0.1's 5,000-token chat)")
    ap.add_argument("--gpu-memory", default=None,
                    help="with --device auto, the most weights per GPU (e.g. 10GiB), the rest on the CPU: "
                         "room for eager attention over a long prompt")
    ap.add_argument("--text-only", action="store_true",
                    help="a model with other towers (Gemma 3 4B, Gemma 4): its language model alone, "
                         "read from model.language_model.* (what AttuneLLM runs; less memory)")
    ap.add_argument("--raw-tokenizer", action="store_true",
                    help="read tokenizer.json as-is (for hand-made test tokenizers), not the "
                         "tokenizer class transformers picks for the model type")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    if a.raw_tokenizer:
        tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(a.model_dir, "tokenizer.json"))
    else:
        tok = AutoTokenizer.from_pretrained(a.model_dir)
    if a.chat:
        chats = CHATS + ([long_chat(tok, a.long)] if a.long else [])
        prompts = []
        for messages in chats:
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          return_dict=True)["input_ids"]
            prompts.append({"messages": messages, "prompt": text, "prompt_ids": list(ids)})
    else:
        texts = PROMPTS
        if a.prompts:
            with open(a.prompts, encoding="utf-8") as f:
                texts = [line.rstrip("\n") for line in f if line.strip()]
        prompts = [{"prompt": p, "prompt_ids": tok(p).input_ids} for p in texts]
    if a.prompts_only:
        with open(a.out, "w") as f:
            json.dump({"model": a.name or os.path.basename(os.path.normpath(a.model_dir)),
                       "versions": {"transformers": transformers.__version__},
                       "items": prompts}, f, indent=1, ensure_ascii=False)
        return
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
    if a.text_only and vision:
        from transformers import AutoConfig
        top = AutoConfig.from_pretrained(a.model_dir)
        text = top.text_config
        text.tie_word_embeddings = getattr(top, "tie_word_embeddings", text.tie_word_embeddings)
        model = AutoModelForCausalLM.from_pretrained(
            a.model_dir, config=text, dtype=dtype, attn_implementation=a.attn,
            key_mapping={r"^model\.language_model\.": "model.", r"^language_model\.model\.": "model."},
            **({"device_map": "auto"} if a.device == "auto" else {}),
        ).eval()
        if a.device != "auto":
            model = model.to(a.device)
        first = next(model.parameters()).device
    elif a.device == "auto":
        limits = None
        if a.gpu_memory:
            limits = {i: a.gpu_memory for i in range(torch.cuda.device_count())}
            limits["cpu"] = "200GiB"
        model = Auto.from_pretrained(a.model_dir, dtype=dtype, attn_implementation=a.attn,
                                     device_map="auto", max_memory=limits).eval()
        first = next(model.parameters()).device
    else:
        model = Auto.from_pretrained(a.model_dir, dtype=dtype,
                                     attn_implementation=a.attn).to(a.device).eval()
        first = a.device
    items = []
    start = time.time()
    for item in prompts:
        ids = torch.tensor([item["prompt_ids"]], device=first)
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
        items.append(dict(item, generated_ids=new, text=tok.decode(new)))
        print(repr(item["prompt"][-80:]), len(item["prompt_ids"]), "->", repr(tok.decode(new)), flush=True)
    ref = {"model": a.name or os.path.basename(os.path.normpath(a.model_dir)), "dtype": a.dtype,
           "chat": a.chat, "attention": a.attn,
           "device": a.device, "max_new_tokens": a.new, "seconds": round(time.time() - start, 1),
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
           "items": items}
    with open(a.out, "w") as f:
        json.dump(ref, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
