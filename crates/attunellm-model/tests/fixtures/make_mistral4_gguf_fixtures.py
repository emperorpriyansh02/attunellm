"""The tiny Mistral 4 of make_mistral4_fixtures.py as llama.cpp's own converter
writes it: tiny_mistral4.gguf.

    python make_mistral4_gguf_fixtures.py <a checkout of llama.cpp>

Needs torch, transformers (5.27+) and what convert_hf_to_gguf.py needs.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent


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
    Mistral3Model.Mistral4Model.set_vocab = set_vocab
    with tempfile.TemporaryDirectory() as folder:
        # As Mistral publishes it: a text model inside one that sees.
        model = Path(folder)
        text = json.loads((HERE / "tiny_mistral4" / "config.json").read_text())
        del text["architectures"]
        (model / "config.json").write_text(json.dumps({
            "architectures": ["Mistral3ForConditionalGeneration"], "model_type": "mistral3", "text_config": text}))
        weights = load_file(HERE / "tiny_mistral4" / "model.safetensors")
        save_file({f"language_model.{k}": v for k, v in weights.items()}, model / "model.safetensors")
        sys.argv = ["convert", str(model), "--outtype", "f32", "--outfile", str(HERE / "tiny_mistral4.gguf"),
                    "--model-name", "tiny mistral 4"]
        convert_hf_to_gguf.main()
