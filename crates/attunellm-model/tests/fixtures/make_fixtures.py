"""AttuneLLM slice 3 references, made with the official Hugging Face code (CPU only).

Outputs, all in /kaggle/working:
  smollm2_facts.json       SmolLM2-135M config, generation config, tokenizer facts
  smollm2_ref.json         greedy token ids from transformers for 5 prompts
  tiny_llama/              a tiny random Llama saved by transformers (config + weights)
  tiny_llama_ref.safetensors / tiny_llama_ref.json   its logits, hidden states, greedy ids
  tiny_tokenizer.json, tiny_tokenizer_ref.json       a tiny trained BPE tokenizer + encodings
The script ends on its own; a 20-minute budget stops it early.
"""

import json
import os
import signal
import time

signal.alarm(20 * 60)  # hard stop: the Kaggle session never idles
START = time.time()
W = "/kaggle/working"

import numpy as np
import tokenizers
import torch
import transformers
from huggingface_hub import hf_hub_download
from safetensors.numpy import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM

torch.set_grad_enabled(False)
versions = {"torch": torch.__version__, "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__}
print(versions, flush=True)


def dump(name, obj):
    with open(os.path.join(W, name), "w") as f:
        json.dump(obj, f, indent=1)


# 1. SmolLM2-135M facts and greedy references.
REPO = "HuggingFaceTB/SmolLM2-135M"
config = json.load(open(hf_hub_download(REPO, "config.json")))
gen_cfg_path = None
try:
    gen_cfg_path = hf_hub_download(REPO, "generation_config.json")
except Exception as e:
    print("no generation_config.json:", e)
tok = AutoTokenizer.from_pretrained(REPO)
tok_path = hf_hub_download(REPO, "tokenizer.json")
facts = {
    "versions": versions,
    "config": config,
    "generation_config": json.load(open(gen_cfg_path)) if gen_cfg_path else None,
    "tokenizer": {
        "class": type(tok).__name__,
        "bos": [tok.bos_token, tok.bos_token_id],
        "eos": [tok.eos_token, tok.eos_token_id],
        "pad": [tok.pad_token, tok.pad_token_id],
        "vocab_size": tok.vocab_size,
        "len": len(tok),
        "tokenizer_json_bytes": os.path.getsize(tok_path),
        "adds_bos": tok("hi").input_ids[:1] == [tok.bos_token_id],
        "hello_ids": tok("Hello, world!").input_ids,
    },
}
dump("smollm2_facts.json", facts)
print(json.dumps(facts, indent=1)[:4000], flush=True)

model = AutoModelForCausalLM.from_pretrained(REPO, torch_dtype=torch.float32,
                                             attn_implementation="eager").eval()
PROMPTS = ["The capital of France is", "def fibonacci(n):", "Once upon a time,",
           "The three primary colors are", "1, 2, 3, 4,"]
ref = {"versions": versions, "dtype": "float32", "attn": "eager", "max_new_tokens": 32, "items": []}
for p in PROMPTS:
    ids = tok(p, return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=32, do_sample=False, num_beams=1,
                         pad_token_id=tok.eos_token_id)
    new = out[0, ids.shape[1]:].tolist()
    first_logits = model(ids).logits[0, -1]
    top = torch.topk(first_logits, 5)
    ref["items"].append({"prompt": p, "prompt_ids": ids[0].tolist(), "generated_ids": new,
                         "text": tok.decode(new),
                         "first_step_top5": [[int(i), float(v)] for v, i in zip(top.values, top.indices)]})
    print(repr(p), "->", repr(tok.decode(new)), flush=True)
dump("smollm2_ref.json", ref)
del model

# 2. A tiny random Llama, saved by transformers, with exact references.
torch.manual_seed(0)
tiny_cfg = LlamaConfig(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                       rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
                       hidden_act="silu", attention_bias=False, mlp_bias=False,
                       bos_token_id=1, eos_token_id=2)
tiny = LlamaForCausalLM(tiny_cfg)
for name, param in tiny.named_parameters():
    if "norm" in name:
        torch.nn.init.normal_(param, mean=1.0, std=0.1)
    else:
        torch.nn.init.normal_(param, mean=0.0, std=0.3)
tiny = tiny.float().eval()
tiny.config._attn_implementation = "eager"
tiny.save_pretrained(os.path.join(W, "tiny_llama"), safe_serialization=True)

ids = torch.tensor([[1, 5, 17, 42, 9, 63, 3, 30]])
out = tiny(ids, output_hidden_states=True)
logits = out.logits[0].numpy().astype(np.float32)                       # [8, 96]
hidden = torch.stack(out.hidden_states)[:, 0].numpy().astype(np.float32)  # [3, 8, 32]
gen = tiny.generate(ids, max_new_tokens=16, do_sample=False, num_beams=1,
                    eos_token_id=None, pad_token_id=0)[0, ids.shape[1]:].tolist()
save_file({"logits": logits, "hidden_states": hidden}, os.path.join(W, "tiny_llama_ref.safetensors"))
dump("tiny_llama_ref.json", {"versions": versions, "input_ids": ids[0].tolist(),
                             "greedy_16": gen, "argmax_per_position": logits.argmax(-1).tolist(),
                             "notes": "hidden_states[0] is the embedding output; "
                                      "hidden_states[2] is after the final norm"})
print("tiny greedy:", gen, flush=True)
print("weights:", sorted(os.listdir(os.path.join(W, "tiny_llama"))), flush=True)

# 3. A tiny trained byte-level BPE tokenizer with reference encodings.
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

text = ("The quick brown fox jumps over the lazy dog. " * 20 +
        "def add(a, b):\n    return a + b\n" * 10 +
        "Once upon a time, there was a tiny language model. " * 10)
bpe = Tokenizer(models.BPE())
bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
bpe.decoder = decoders.ByteLevel()
bpe.train_from_iterator([text], trainers.BpeTrainer(vocab_size=300, special_tokens=["<|endoftext|>"],
                                                    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
bpe.save(os.path.join(W, "tiny_tokenizer.json"))
samples = ["The quick brown fox", "def add(a, b):\n    return a + b", "Once upon a time,",
           "naïve café — 東京", "   spaces   and\ttabs"]
enc = [{"text": s, "ids": bpe.encode(s).ids, "decoded": bpe.decode(bpe.encode(s).ids)} for s in samples]
dump("tiny_tokenizer_ref.json", {"versions": versions, "vocab_size": bpe.get_vocab_size(), "samples": enc})
print(json.dumps(enc, ensure_ascii=False)[:2000], flush=True)

print("DONE in", round(time.time() - START, 1), "s", flush=True)
