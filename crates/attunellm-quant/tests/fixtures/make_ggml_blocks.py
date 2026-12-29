"""Random GGUF blocks of every block format AttuneLLM reads, with the values
llama.cpp's gguf-py (`gguf.quants.dequantize`) decodes them to, for
tests/ggml_blocks.rs.

    pip install gguf && python make_ggml_blocks.py
"""

import json
import os

import numpy as np
from gguf import GGML_QUANT_SIZES, quants
from gguf import GGMLQuantizationType as T

# Offsets of each block's f16 scale fields (set to finite values).
HALVES = {
    T.Q4_0: [0], T.Q4_1: [0, 2], T.Q5_0: [0], T.Q5_1: [0, 2], T.Q8_0: [0],
    T.Q2_K: [80, 82], T.Q3_K: [108], T.Q4_K: [0, 2], T.Q5_K: [0, 2], T.Q6_K: [208],
    T.NVFP4: [], T.IQ4_NL: [0], T.IQ4_XS: [0], T.IQ3_XXS: [0], T.IQ3_S: [0], T.IQ2_XXS: [0], T.IQ2_XS: [0], T.IQ2_S: [0],
}


def main():
    rng = np.random.default_rng(16)
    out = {"gguf_version": __import__("gguf").__version__ if hasattr(__import__("gguf"), "__version__") else "?",
           "formats": {}}
    for t, halves in HALVES.items():
        values, size = GGML_QUANT_SIZES[t]
        n = 3 if values == 256 else 6
        raw = rng.integers(0, 256, size=(n, size), dtype=np.uint8)
        for at in halves:
            h = rng.uniform(-2.0, 2.0, size=n).astype(np.float16)
            raw[:, at:at + 2] = h.view(np.uint8).reshape(n, 2)
        if t == T.NVFP4:  # its scales are E4M3 above 0, and not NaN
            raw[:, :4] %= 0x7F
        v = quants.dequantize(raw.reshape(-1), t).astype(np.float32)
        out["formats"][t.name] = {"blocks": raw.reshape(-1).tobytes().hex(),
                                  "values": [float(x) for x in v]}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ggml_blocks.json")
    json.dump(out, open(path, "w"))


if __name__ == "__main__":
    main()
