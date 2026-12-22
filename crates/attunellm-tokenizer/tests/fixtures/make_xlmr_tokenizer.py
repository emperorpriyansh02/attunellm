"""An XLM-RoBERTa tokenizer as the hub stores it (tokenizer.json from the
2020-2023 converter: Replace(" {2,}") then Metaspace) and the ids
transformers 5 gives for it. transformers 5's XLMRobertaTokenizer keeps only
the vocabulary (and a precompiled charsmap, when there is one) from that
file and builds its own pipeline: WhitespaceSplit, then Metaspace.

A small SentencePiece Unigram model with the identity normalization (no
charsmap, to keep the file small) on a corpus of the texts below.

    python make_xlmr_tokenizer.py     (needs sentencepiece, protobuf, tokenizers 0.2x, transformers 5)
"""
import json, os, random
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as pb
from tokenizers import Tokenizer, normalizers, pre_tokenizers, processors, Regex
from tokenizers.models import Unigram

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "xlmr")
TEXTS = [
    "The cat sat on the mat.",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1)",
    "Der schnelle braune Fuchs springt über den faulen Hund.",
    "A very short one",
    "Photosynthesis converts light energy into chemical energy. " * 2,
    "  leading,  double  spaces and a tab\there ",
    "line\nbreak and\r\ncarriage",
]
random.seed(0)
words = " ".join(TEXTS).split()
os.makedirs(OUT, exist_ok=True)
corpus = os.path.join(OUT, "_corpus.txt")
with open(corpus, "w") as f:
    for _ in range(3000):
        f.write(" ".join(random.choice(words) for _ in range(random.randint(2, 12))) + "\n")
spm.SentencePieceTrainer.train(input=corpus, model_prefix=os.path.join(OUT, "_m"), vocab_size=200, hard_vocab_limit=False,
                               model_type="unigram", normalization_rule_name="identity", minloglevel=2)
m = pb.ModelProto()
m.ParseFromString(open(os.path.join(OUT, "_m.model"), "rb").read())
vocab = [("<s>", 0.0), ("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0)] + [(p.piece, p.score) for p in m.pieces[3:]] + [("<mask>", 0.0)]
tok = Tokenizer(Unigram(vocab, unk_id=3, byte_fallback=False))
tok.normalizer = normalizers.Sequence([normalizers.Replace(Regex(" {2,}"), " ")])
tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always")
tok.post_processor = processors.TemplateProcessing(single="<s> $A </s>", pair="<s> $A </s> </s> $B </s>",
                                                   special_tokens=[("<s>", 0), ("</s>", 2)])
tok.save(os.path.join(OUT, "tokenizer.json"))
# The hub's files carry the legacy Metaspace fields.
t = json.load(open(os.path.join(OUT, "tokenizer.json")))
t["pre_tokenizer"] = {"type": "Metaspace", "replacement": "\u2581", "add_prefix_space": True}
json.dump(t, open(os.path.join(OUT, "tokenizer.json"), "w"), ensure_ascii=False)
json.dump({"tokenizer_class": "XLMRobertaTokenizer", "model_max_length": 512}, open(os.path.join(OUT, "tokenizer_config.json"), "w"))
for f in ("_corpus.txt", "_m.model", "_m.vocab"):
    os.remove(os.path.join(OUT, f))

import transformers
from transformers import AutoTokenizer
auto = AutoTokenizer.from_pretrained(OUT)
as_file = Tokenizer.from_file(os.path.join(OUT, "tokenizer.json"))
cases = []
for text in TEXTS:
    ids = auto(text)["input_ids"]
    cases.append({"text": text, "ids": ids, "file_ids": as_file.encode(text).ids})
json.dump({"transformers": transformers.__version__, "class": type(auto).__name__, "cases": cases},
          open(os.path.join(OUT, "expected.json"), "w"), indent=1, ensure_ascii=False)
print(type(auto).__name__, [c["ids"] != c["file_ids"] for c in cases])
