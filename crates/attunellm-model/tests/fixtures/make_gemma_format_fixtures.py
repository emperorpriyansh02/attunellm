"""The tiny Gemma 3n of make_gemma3n_fixtures.py and the models that see of
make_gemma_vision_fixtures.py and make_gemma4_sight_fixtures.py as llama.cpp's own converter writes them, for
tests/gemma3n.rs and attunellm-cli's tests/sight_folder.rs.

    python make_gemma_format_fixtures.py <a checkout of llama.cpp>

tiny_gemma_formats/gemma3n.gguf   in 32 bits; its tokenizer, which the tiny
                                  model has none of, is a list of 96 tokens
tiny_gemma3_vision_gguf/, tiny_gemma4_small_gguf/, tiny_gemma4_unified_gguf/
                                  model-F16.gguf, its tower mmproj-F16.gguf
                                  and the tokenizer's files beside them

Needs torch, transformers (5.27+) and what convert_hf_to_gguf.py needs.
"""

import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "tiny_gemma_formats"
SIGHT = ("gemma3_vision", "gemma4_small", "gemma4_unified")


def set_vocab(self):
    w = self.gguf_writer
    w.add_tokenizer_model("llama")
    w.add_token_list(["<pad>", "<eos>", "<bos>", *(chr(c) for c in range(ord("!"), ord("!") + 93))])
    w.add_token_scores([-float(i) for i in range(96)])
    w.add_token_types([3, 3, 3] + [1] * 93)
    w.add_bos_token_id(2)
    w.add_eos_token_id(1)


def sight(d, convert):
    """The models that see as a decoder's file and a tower's."""
    from conversion.gemma import Gemma3Model, Gemma4Model
    from safetensors.torch import load_file, save_file

    Gemma3Model.set_vocab = Gemma4Model.set_vocab = set_vocab
    for name in SIGHT:
        model, out = d / name, HERE / f"tiny_{name}_gguf"
        shutil.copytree(HERE / f"tiny_{name}", model)
        if name == "gemma3_vision":  # in the names of the hub's files, which the converter reads
            tensors = {}
            for key, t in load_file(model / "model.safetensors").items():
                tensors[key.removeprefix("model.").replace("vision_tower.", "vision_tower.vision_model.", 1)] = t
            save_file(tensors, model / "model.safetensors", metadata={"format": "pt"})
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir()
        for file, more in (("model-F16.gguf", []), ("mmproj-F16.gguf", ["--mmproj"])):
            sys.argv = ["convert", str(model), "--outtype", "f16", "--outfile", str(out / file),
                        "--model-name", f"tiny {name}", *more]
            convert()
        for file in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            shutil.copy(model / file, out)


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
    print([(f.name, f.stat().st_size) for o in (OUT, *(HERE / f"tiny_{n}_gguf" for n in SIGHT)) for f in sorted(o.glob("*.gguf"))])
