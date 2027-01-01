"""The tiny Gemma 3n of make_gemma3n_fixtures.py as llama.cpp's own converter
writes it, for tests/gemma3n.rs.

    python make_gemma_format_fixtures.py <a checkout of llama.cpp>

tiny_gemma_formats/gemma3n.gguf   in 32 bits; its tokenizer, which the tiny
                                  model has none of, is a list of 96 tokens

Needs torch, transformers (5.27+) and what convert_hf_to_gguf.py needs.
"""

import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "tiny_gemma_formats"


def set_vocab(self):
    w = self.gguf_writer
    w.add_tokenizer_model("llama")
    w.add_token_list(["<pad>", "<eos>", "<bos>", *(chr(c) for c in range(ord("!"), ord("!") + 93))])
    w.add_token_scores([-float(i) for i in range(96)])
    w.add_token_types([3, 3, 3] + [1] * 93)
    w.add_bos_token_id(2)
    w.add_eos_token_id(1)


if __name__ == "__main__":
    llama_cpp = Path(sys.argv[1]).resolve()
    sys.path[:0] = [str(llama_cpp / "gguf-py"), str(llama_cpp)]
    import convert_hf_to_gguf
    from conversion.gemma import Gemma3NModel

    Gemma3NModel.set_vocab = set_vocab
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir()
    with tempfile.TemporaryDirectory() as d:
        sys.argv = ["convert", str(HERE / "tiny_gemma3n"), "--outtype", "f32", "--outfile", f"{d}/gemma3n.gguf",
                    "--model-name", "tiny gemma 3n"]
        convert_hf_to_gguf.main()
        shutil.copy(f"{d}/gemma3n.gguf", OUT)
    print((OUT / "gemma3n.gguf").stat().st_size)
