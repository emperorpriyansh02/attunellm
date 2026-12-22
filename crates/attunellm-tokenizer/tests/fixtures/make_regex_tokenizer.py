"""A tokenizer whose pre-tokenizer and normalizer use regular expressions,
as Qwen's (a regex Split) and XLM-RoBERTa's (a regex Replace) do, with the
ids the Python `tokenizers` library gives for a few texts.

    python make_regex_tokenizer.py   # writes regex_tokenizer.json, padded_tokenizer.json
                                     # and regex_tokenizer_ref.json
"""

import json
import os

import tokenizers
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers

HERE = os.path.dirname(os.path.abspath(__file__))
# Qwen2's pre-tokenizer pattern.
QWEN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+|\s+(?!\S)|\s+")
words = ["Hello", " world", "'s", "1", "2", "3", " ", "!", "\n", " big", " cats", "dog", "  "]
vocab = {"[UNK]": 0}
for w in words:
    vocab.setdefault(w, len(vocab))
tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
tok.normalizer = normalizers.Sequence([normalizers.Replace(Regex(" {3,}"), "  ")])
tok.pre_tokenizer = pre_tokenizers.Split(Regex(QWEN), behavior="isolated")
tok.save(os.path.join(HERE, "regex_tokenizer.json"))
# The same tokenizer saved with padding and truncation, as some models ship
# theirs (sentence-transformers' all-MiniLM-L6-v2 pads to 128): a library
# call applies neither unless asked, so the ids must not change.
padded = Tokenizer.from_str(tok.to_str())
padded.enable_padding(length=32, pad_id=0, pad_token="[UNK]")
padded.enable_truncation(max_length=3)
padded.save(os.path.join(HERE, "padded_tokenizer.json"))
texts = ["Hello world's 123!", "dog\n big cats", "Hello     world", "unknown words!"]
ref = [{"text": t, "ids": tok.encode(t).ids} for t in texts]
with open(os.path.join(HERE, "regex_tokenizer_ref.json"), "w") as f:
    json.dump({"tokenizers": tokenizers.__version__, "samples": ref}, f, indent=1)
print(ref)
