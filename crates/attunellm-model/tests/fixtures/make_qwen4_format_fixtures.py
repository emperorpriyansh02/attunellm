"""The tiny Qwen4 of make_qwen4_fixtures.py as its published checkpoints are
stored, for tests/qwen4_formats.rs.

    python make_qwen4_format_fixtures.py <a checkout of llama.cpp>

tiny_qwen4_formats/
  fp8/             Qwen/Qwen4-35B-A3B-FP8's layout: a matrix an expert in FP8
                   E4M3 with a scale a block, the n-gram table's shards in FP8
                   with one scale for all of them, the rest in bf16
  f32-0000?-of-00002.gguf, q8_0.gguf
                   written by llama.cpp's own converter (its reading of the
                   tokenizer, which the tiny model has none of, replaced by a
                   list of 96 tokens): the first in two files and exact, the
                   other with the matrices whose rows it can in blocks
  next.gguf        the tiny Qwen3-Next, by the same converter, exact
  ref.safetensors  transformers' logits for `fp8`, computed with its matrices
                   dequantized

Needs torch, transformers (5.27+), safetensors, and what llama.cpp's
convert_hf_to_gguf.py needs.
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers.models.qwen4_moe import modeling_qwen4_moe

from make_quant_fixtures import fp8_dequantize, fp8_pack

HERE = Path(__file__).resolve().parent
SOURCE, OUT = HERE / "tiny_qwen4_moe", HERE / "tiny_qwen4_formats"
torch.set_grad_enabled(False)


def fp8():
    config = json.load(open(SOURCE / "config.json"))
    tensors = {k: v for k, v in load_file(SOURCE / "model.safetensors").items() if "visual" not in k}
    stored, values = {}, {}
    shards = [k for k in tensors if ".ngram_embedding.shard_" in k]
    scale = (max(tensors[k].abs().max() for k in shards) / 448.0).to(torch.bfloat16).reshape(1)
    for key, t in tensors.items():
        if key in shards:
            stored[key] = (t / scale.float()).to(torch.float8_e4m3fn)
            values[key] = stored[key].float() * scale.float()
        elif ".experts." in key:  # transformers saved a matrix an expert
            parts = fp8_pack(t.float(), (128, 128))
            values[key] = fp8_dequantize(parts, (128, 128))
            stored.update({f"{key.removesuffix('.weight')}.{k}": v for k, v in parts.items()})
        elif t.is_floating_point():
            stored[key] = t.to(torch.bfloat16)
            values[key] = stored[key].float()
        else:
            stored[key] = values[key] = t  # the hashing's constants
    base = next(k for k in shards).split(".shard_")[0]
    stored[f"{base}.weight_scale"] = scale
    config["quantization_config"] = {
        "quant_method": "fp8", "weight_per_tensor": False, "act_per_tensor": False,
        "activation_scheme": "dynamic", "weight_block_size": [128, 128],
        "modules_to_not_convert": ["lm_head", "model.language_model.embed_tokens"],
        "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
    }
    os.makedirs(OUT / "fp8")
    json.dump(config, open(OUT / "fp8" / "config.json", "w"), indent=1)
    save_file({k: v.contiguous().clone() for k, v in stored.items()}, OUT / "fp8" / "model.safetensors")

    with tempfile.TemporaryDirectory() as d:
        shutil.copy(SOURCE / "config.json", d)
        everything = load_file(SOURCE / "model.safetensors")
        save_file({k: values.get(k, v).contiguous().clone() for k, v in everything.items()}, Path(d) / "model.safetensors")
        model = transformers.Qwen4MoeForConditionalGeneration.from_pretrained(
            d, dtype=torch.float32, attn_implementation="eager").eval()
    ids = json.load(open(HERE / "tiny_qwen4_moe_ref.json"))["input_ids"]
    save_file({"fp8": model(input_ids=torch.tensor([ids])).logits[0].contiguous()}, OUT / "ref.safetensors")


def gguf(llama_cpp):
    sys.path[:0] = [str(llama_cpp / "gguf-py"), str(llama_cpp)]
    import convert_hf_to_gguf
    from conversion.qwen import Qwen3NextModel
    from conversion.qwen4exp import Qwen4ExpTextModel

    tokens = [chr(c) for c in range(ord("!"), ord("!") + 93)] + ["!\"", "<|im_start|>", "<|im_end|>"]

    def set_vocab(self):
        w = self.gguf_writer
        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre("qwen4")
        w.add_token_list(tokens)
        w.add_token_types([1] * 94 + [3, 3])
        w.add_token_merges(["! \""])
        w.add_eos_token_id(95)

    Qwen4ExpTextModel.set_vocab = Qwen3NextModel.set_vocab = set_vocab
    for name, source, outtype, more in [("f32", SOURCE, "f32", ["--split-max-tensors", "60"]),
                                        ("q8_0", SOURCE, "q8_0", []), ("next", HERE / "tiny_qwen3_next", "f32", [])]:
        with tempfile.TemporaryDirectory() as d:
            sys.argv = ["convert", str(source), "--outtype", outtype, "--outfile", f"{d}/{name}.gguf",
                        "--model-name", "tiny qwen4", "--no-mtp", *more]
            convert_hf_to_gguf.main()
            for f in os.listdir(d):
                shutil.copy(Path(d) / f, OUT / f)


if __name__ == "__main__":
    import functools

    modeling_qwen4_moe.select_topk_indices = functools.partial(modeling_qwen4_moe.select_topk_indices, deterministic=True)
    shutil.rmtree(OUT, ignore_errors=True)
    fp8()
    gguf(Path(sys.argv[1]).resolve())
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f.relative_to(OUT), f.stat().st_size)
