"""A Mistral model folder's tekken.json as the tokenizer.json AttuneLLM reads.

    python tools/convert_tekken.py MODEL_DIR

Mistral ships its tokenizer as tekken.json (mistral_common's format; Voxtral,
Ministral, Mistral Small). transformers converts it with its own
MistralConverter, which keeps mistral_common's vocabulary and special
tokens (<s>, [INST], [/INST], [AUDIO], [BEGIN_AUDIO], [TRANSCRIBE], ...);
this writes that converter's result as MODEL_DIR/tokenizer.json.

Needs transformers 5.
"""
import os
import sys

from transformers.integrations.mistral.tokenizer import MistralConverter


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = sys.argv[1]
    tekken = os.path.join(folder, "tekken.json")
    if not os.path.isfile(tekken):
        sys.exit(f"no tekken.json in {folder}")
    tokenizer = MistralConverter(tekken).converted()
    out = os.path.join(folder, "tokenizer.json")
    tokenizer.save(out)
    names = ["<s>", "</s>", "[INST]", "[/INST]", "[AUDIO]", "[BEGIN_AUDIO]", "[TRANSCRIBE]"]
    print("wrote", out, {n: tokenizer.token_to_id(n) for n in names})


if __name__ == "__main__":
    main()
