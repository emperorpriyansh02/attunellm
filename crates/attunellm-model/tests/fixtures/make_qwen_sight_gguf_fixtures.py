"""The tiny Qwens that see of make_qwen_sight_fixtures.py as llama.cpp's own
converter writes them, for attunellm-cli's tests/sight_folder.rs.

    python make_qwen_sight_gguf_fixtures.py <a checkout of llama.cpp>

tiny_qwen3_vl_gguf/, tiny_qwen25_vl_gguf/
    model-F16.gguf, its eye mmproj-F16.gguf and the tokenizer's files beside
    them. The eye's file also says how many pixels a picture may have, as
    those of other families do: the tiny models take smaller ones than any.

Needs torch, transformers (5.27+) and what convert_hf_to_gguf.py needs.
"""

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def set_vocab(self):
    w = self.gguf_writer
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list([*(f"t{i}" for i in range(93)), "a", "b", "ab"])
    w.add_token_types([1] * 96)
    w.add_token_merges(["a b"])
    w.add_eos_token_id(2)


if __name__ == "__main__":
    llama_cpp = Path(sys.argv[1]).resolve()
    sys.path[:0] = [str(llama_cpp / "gguf-py"), str(llama_cpp)]
    import convert_hf_to_gguf
    from conversion.qwen3vl import Qwen3VLTextModel, Qwen3VLVisionModel
    from conversion.qwenvl import Qwen2VLModel, Qwen2VLVisionModel

    for text, eye in ((Qwen3VLTextModel, Qwen3VLVisionModel), (Qwen2VLModel, Qwen2VLVisionModel)):
        text.set_vocab = set_vocab

        def with_pixels(self, before=eye.set_gguf_parameters):
            before(self)
            size = self.preprocessor_config["size"]
            self.gguf_writer.add_vision_min_pixels(size["shortest_edge"])
            self.gguf_writer.add_vision_max_pixels(size["longest_edge"])

        eye.set_gguf_parameters = with_pixels
    for name in ("tiny_qwen3_vl", "tiny_qwen25_vl"):
        model, out = HERE / name, HERE / f"{name}_gguf"
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(model, out / "from")
        # The converter reads what transformers 5 keeps in the processor's file under its older name.
        processor = json.loads((model / "processor_config.json").read_text())["image_processor"]
        (out / "from/preprocessor_config.json").write_text(json.dumps(processor))
        for file, more in (("model-F16.gguf", []), ("mmproj-F16.gguf", ["--mmproj"])):
            sys.argv = ["convert", str(out / "from"), "--outtype", "f16", "--outfile", str(out / file), "--model-name",
                        name, *more]
            convert_hf_to_gguf.main()
        shutil.rmtree(out / "from")
        for file in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            shutil.copy(model / file, out)
        print([(f.name, f.stat().st_size) for f in sorted(out.iterdir())])
