"""The tiny Ministral 3 that sees of make_pixtral_fixtures.py as llama.cpp's own
converter writes it, for attunellm-cli's tests/sight_folder.rs.

    python make_pixtral_gguf_fixtures.py <a checkout of llama.cpp>

tiny_mistral3_sight_gguf/   model-F16.gguf, its eye mmproj-F16.gguf and the
                            tokenizer's files beside them

Needs torch, transformers (5.27+) and what convert_hf_to_gguf.py needs.
"""

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "tiny_mistral3_sight_gguf"


def set_vocab(self):
    w = self.gguf_writer
    w.add_tokenizer_model("llama")
    w.add_token_list(["<unk>", "<s>", "</s>", *(chr(c) for c in range(ord("!"), ord("!") + 93))])
    w.add_token_scores([-float(i) for i in range(96)])
    w.add_token_types([2, 3, 3] + [1] * 93)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)


if __name__ == "__main__":
    llama_cpp = Path(sys.argv[1]).resolve()
    sys.path[:0] = [str(llama_cpp / "gguf-py"), str(llama_cpp)]
    import convert_hf_to_gguf
    from conversion.mistral3 import Mistral3Model

    Mistral3Model.set_vocab = set_vocab
    Mistral3Model.Ministral3Model.set_vocab = set_vocab
    model = HERE / "tiny_mistral3_sight"
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir()
    for file, more in (("model-F16.gguf", []), ("mmproj-F16.gguf", ["--mmproj"])):
        sys.argv = ["convert", str(model), "--outtype", "f16", "--outfile", str(OUT / file), "--model-name",
                    "tiny mistral 3", *more]
        convert_hf_to_gguf.main()
    for file in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(model / file, OUT)
    print([(f.name, f.stat().st_size) for f in sorted(OUT.iterdir())])
