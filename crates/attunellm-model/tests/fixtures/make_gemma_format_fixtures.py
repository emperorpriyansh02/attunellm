"""The tiny Gemma 3n of make_gemma3n_fixtures.py and the Gemma 3 that sees of
make_gemma_vision_fixtures.py as llama.cpp's own converter writes them, for
tests/gemma3n.rs and attunellm-cli's tests/sight_folder.rs.

    python make_gemma_format_fixtures.py <a checkout of llama.cpp>

tiny_gemma_formats/gemma3n.gguf   in 32 bits; its tokenizer, which the tiny
                                  model has none of, is a list of 96 tokens
tiny_gemma3_vision_gguf/          gemma3-F16.gguf, its tower mmproj-F16.gguf
                                  and the tokenizer's files beside them

Needs torch, transformers (5.27+) and what convert_hf_to_gguf.py needs.
"""

import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "tiny_gemma_formats"
SIGHT = HERE / "tiny_gemma3_vision_gguf"


def set_vocab(self):
    w = self.gguf_writer
    w.add_tokenizer_model("llama")
    w.add_token_list(["<pad>", "<eos>", "<bos>", *(chr(c) for c in range(ord("!"), ord("!") + 93))])
    w.add_token_scores([-float(i) for i in range(96)])
    w.add_token_types([3, 3, 3] + [1] * 93)
    w.add_bos_token_id(2)
    w.add_eos_token_id(1)


def sight(d, convert):
    """The model in the names of the hub's files, which the converter reads."""
    from conversion.gemma import Gemma3Model
    from safetensors.torch import load_file, save_file

    Gemma3Model.set_vocab = set_vocab
    shutil.copytree(HERE / "tiny_gemma3_vision", d / "model")
    tensors = {}
    for name, t in load_file(d / "model" / "model.safetensors").items():
        name = name.removeprefix("model.").replace("vision_tower.", "vision_tower.vision_model.", 1)
        tensors[name] = t
    save_file(tensors, d / "model" / "model.safetensors", metadata={"format": "pt"})
    shutil.rmtree(SIGHT, ignore_errors=True)
    SIGHT.mkdir()
    for file, more in (("gemma3-F16.gguf", []), ("mmproj-F16.gguf", ["--mmproj"])):
        sys.argv = ["convert", str(d / "model"), "--outtype", "f16", "--outfile", str(SIGHT / file),
                    "--model-name", "tiny gemma 3", *more]
        convert()
    for file in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(HERE / "tiny_gemma3_vision" / file, SIGHT)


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
        sight(Path(d), convert_hf_to_gguf.main)
    print([(f.name, f.stat().st_size) for o in (OUT, SIGHT) for f in sorted(o.iterdir())])
