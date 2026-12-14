"""Writes the two test fixtures with the formats' official Python libraries.

Both files hold the same three tensors, so the contract tests can check that
the safetensors and GGUF readers agree. Run from this folder:

    pip install safetensors gguf numpy
    python make_fixtures.py
"""

import gguf
import numpy as np
from safetensors.numpy import save_file

embed = (np.arange(32, dtype=np.float32) * 0.25).reshape(4, 8)
norm = (np.arange(8, dtype=np.float32) * 0.5 + 1.0).astype(np.float16)
up = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(2, 32)

save_file(
    {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": norm,
        "model.layers.0.mlp.up_proj.weight": up,
    },
    "tiny.safetensors",
    metadata={"format": "pt"},
)

writer = gguf.GGUFWriter("tiny.gguf", "llama")
writer.add_block_count(1)
writer.add_rope_freq_base(100000.0)
writer.add_array("tokenizer.ggml.tokens", ["<s>", "hello", "world"])
writer.add_tensor("model.embed_tokens.weight", embed)
writer.add_tensor("model.norm.weight", norm)
q8 = gguf.quants.quantize(up, gguf.GGMLQuantizationType.Q8_0)
writer.add_tensor(
    "model.layers.0.mlp.up_proj.weight", q8, raw_dtype=gguf.GGMLQuantizationType.Q8_0
)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
